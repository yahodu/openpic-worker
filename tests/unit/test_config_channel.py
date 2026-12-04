"""U2, U3, U5, U6 and U11 — the live configuration and the pause switch.

Contract: `docs/API Contract.md` §5.1.1 (``leaseMinutes`` is 1-60) and §10.3.2 (the
heartbeat answer is the worker's **config channel**: ``activeSpaceKey``,
``leaseMinutes``, ``maxAttempts``, ``pauseRequested``), and
`docs/CONVENTIONS.md` §7, which names those four values as matching decisions that
come from the config channel and never from the environment.

The module under test is ``openpic_worker.runtime.config_channel``, and the
contract it pins is:

- ``LiveConfig`` is a frozen model of exactly the four channel values;
  ``lease_minutes`` is bounded by the contract's 1-60 and ``max_attempts`` by 1;
- ``ConfigChannel(*, logger)`` starts with **no** configuration
  (``current is None``, ``generation == 0``). There is deliberately no default:
  a boot that fell back to an environment value or a literal would be the one
  thing the channel exists to prevent, so until the first answer arrives the
  worker holds no lease length, no attempt ceiling, no space and no pause state;
- ``await apply(answer)`` validates the four values, publishes a changed space key
  to every subscribed reloader **before** the swap, replaces ``current`` whole
  (never field by field), increments ``generation`` once and answers ``True``;
  an unchanged answer changes nothing and answers ``False``;
- a value outside its bound is refused: ``current`` and ``generation`` are
  untouched, one ``error contract.upstream_drift`` names the refused key and
  ``apply`` answers ``False`` — never a guessed or clamped value;
- a failed reload keeps the previous configuration, logs one
  ``error worker.config.reload_failed`` and answers ``False``, so the promotion is
  retried on the next beat instead of half-applied;
- a pause transition logs exactly one ``info worker.paused`` (and one
  ``info worker.resumed`` when it goes back), so a transition is an event and a
  steady state is silence;
- any change logs exactly one ``info worker.config.applied`` naming each changed
  key under its wire spelling with its new value; an unchanged tick logs nothing.

U11 is the structural half: no shipped module may read one of the four from
``Settings``, and the environment spellings may appear only in the settings
loader's refusal list, which is where they are turned away.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import ast
from datetime import timedelta
from typing import TYPE_CHECKING, cast

import pytest
from fakes.space_reloader import ProbeReloader
from fixtures.api_values import FIXED_INSTANT, TRACE_ID, WORKER_ID
from fixtures.ast_guard import Violation, canonical_name, import_aliases
from fixtures.heartbeat_builders import (
    INITIAL_LEASE_MINUTES,
    INITIAL_MAX_ATTEMPTS,
    SPACE_A,
    SPACE_B,
    config_answer,
    records_for,
)
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.heartbeat import HeartbeatResponse
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime import retry as retry_module
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from openpic_worker.runtime.retry import RetryPolicy

pytestmark = pytest.mark.unit

#: The four values the configuration channel owns (conventions §7).
MATCHING_DECISIONS = ("active_space_key", "lease_minutes", "max_attempts", "pause_requested")

#: The same four in their wire spelling, which a log line names them by.
WIRE_SPELLINGS = ("activeSpaceKey", "leaseMinutes", "maxAttempts", "pauseRequested")

#: The environment spellings the settings loader must keep refusing (conventions §7).
ENVIRONMENT_SPELLINGS = frozenset(
    {"ACTIVE_SPACE_KEY", "LEASE_MINUTES", "MAX_ATTEMPTS", "PAUSE_REQUESTED"}
)

#: The one shipped module allowed to name an environment spelling: the refusal list.
SETTINGS_MODULE = "config/settings.py"

#: The shipped tree every structural rule walks.
SOURCE_ROOT = "src/openpic_worker"

#: The fewest shipped modules the guard must have scanned, so a wrong root cannot
#: pass every rule vacuously.
MINIMUM_SOURCE_MODULES = 10


def _hub() -> tuple[ConfigChannel, MemorySink]:
    """Build a channel with no configuration, and the sink it logs to.

    Returns:
        The channel under test and the recording sink its port writes to.

    """
    sink = MemorySink()
    logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    return ConfigChannel(logger=logger), sink


def _live_answer(
    *,
    active_space_key: str = SPACE_A,
    lease_minutes: int = INITIAL_LEASE_MINUTES,
    max_attempts: int = INITIAL_MAX_ATTEMPTS,
    pause_requested: bool = False,
) -> HeartbeatResponse:
    """Build the validated answer one ``apply`` call takes.

    Args:
        active_space_key: The space the answer promotes the worker to.
        lease_minutes: The lease length the answer sets.
        max_attempts: The attempt ceiling the answer sets.
        pause_requested: The operator's pause switch.

    Returns:
        The read model a heartbeat answer parses into.

    """
    return HeartbeatResponse.model_validate(
        config_answer(
            active_space_key=active_space_key,
            lease_minutes=lease_minutes,
            max_attempts=max_attempts,
            pause_requested=pause_requested,
        )
    )


def _refused_answer(
    mutate: Callable[[dict[str, object]], dict[str, object]],
) -> HeartbeatResponse:
    """Build an answer the wire model accepts but the channel must refuse.

    Args:
        mutate: The change that moves one value outside its documented bound.

    Returns:
        The parsed answer, which is a valid read model with an unusable value.

    """
    return HeartbeatResponse.model_validate(mutate(config_answer()))


def _stage_policy(*, live: LiveConfig, settings: Settings) -> RetryPolicy:
    """Build the stage budget the way a pipeline arm must: through the one factory.

    Args:
        live: The configuration the channel published.
        settings: The boot settings carrying the two timing knobs.

    Returns:
        The policy the stage boundary spends.

    """
    factory = getattr(retry_module, "build_retry_policy", None)
    assert factory is not None, (
        "a pipeline arm must build its stage budget through "
        "runtime.retry.build_retry_policy(*, live, settings), so a change to the "
        "channel reaches the very next item"
    )
    return cast("Callable[..., RetryPolicy]", factory)(live=live, settings=settings)


class TestBeforeTheFirstAnswer:
    """The channel has no default: the first answer is the first configuration."""

    async def test_no_configuration_exists_before_the_first_answer(self) -> None:
        """An unconfigured channel holds nothing, so the claim path can claim nothing."""
        channel, _ = _hub()

        assert channel.current is None
        assert channel.generation == 0

    async def test_the_first_answer_becomes_the_configuration(self) -> None:
        """One accepted answer supplies all four values and counts as one change."""
        channel, _ = _hub()

        changed = await channel.apply(_live_answer())

        assert changed is True
        assert channel.generation == 1
        assert isinstance(channel.current, LiveConfig)
        assert channel.current.active_space_key == SPACE_A
        assert channel.current.lease_minutes == INITIAL_LEASE_MINUTES
        assert channel.current.max_attempts == INITIAL_MAX_ATTEMPTS
        assert channel.current.pause_requested is False


class TestAppliedConfiguration:
    """U2 — the answer reaches the next claim's lease and the next attempt budget."""

    async def test_a_changed_lease_minutes_changes_the_next_claim_lease(self) -> None:
        """The claim path takes the lease length from the channel, not from a literal."""
        channel, _ = _hub()
        await channel.apply(_live_answer())
        clock_now = FIXED_INSTANT

        await channel.apply(_live_answer(lease_minutes=20))

        current = channel.current
        assert current is not None
        assert current.lease_minutes == 20
        assert clock_now + timedelta(minutes=current.lease_minutes) == (
            FIXED_INSTANT + timedelta(minutes=20)
        )

    async def test_a_changed_max_attempts_becomes_the_next_attempt_budget(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The retry seam is built from the channel, so a change reaches the very next item."""
        channel, _ = _hub()
        await channel.apply(_live_answer())

        await channel.apply(_live_answer(max_attempts=9))

        current = channel.current
        assert current is not None
        assert current.max_attempts == 9
        budget = _stage_policy(live=current, settings=load_settings(worker_environment))
        assert budget.max_attempts == 9

    async def test_a_new_answer_replaces_the_configuration_instead_of_mutating_it(self) -> None:
        """A reader that kept the previous snapshot never observes a half-swapped answer."""
        channel, _ = _hub()
        await channel.apply(_live_answer())
        previous = channel.current

        await channel.apply(_live_answer(lease_minutes=20))

        assert previous is not None
        assert previous.lease_minutes == INITIAL_LEASE_MINUTES
        assert channel.current is not previous
        current = channel.current
        assert current is not None
        assert current.lease_minutes == 20

    async def test_an_unchanged_answer_changes_nothing(self) -> None:
        """A steady-state tick is silent: the same answer is not a change."""
        channel, sink = _hub()
        await channel.apply(_live_answer())
        applied_before = len(records_for(sink, "worker.config.applied"))
        generation_before = channel.generation

        changed = await channel.apply(_live_answer())

        assert changed is False
        assert channel.generation == generation_before
        assert len(records_for(sink, "worker.config.applied")) == applied_before

    async def test_an_applied_change_names_each_changed_key_and_its_new_value(self) -> None:
        """One info line states what moved, under the wire spelling the operator reads."""
        channel, sink = _hub()
        await channel.apply(_live_answer())
        applied_before = len(records_for(sink, "worker.config.applied"))

        await channel.apply(_live_answer(lease_minutes=25, max_attempts=9))

        applied = records_for(sink, "worker.config.applied")
        assert len(applied) == applied_before + 1
        record = applied[-1].model_dump(mode="json")
        assert applied[-1].level == "info"
        assert record["changed"] == ["leaseMinutes", "maxAttempts"]
        assert record["leaseMinutes"] == 25
        assert record["maxAttempts"] == 9


class TestThePauseSwitch:
    """U3 — pause is a transition event, and the value the claim path reads."""

    async def test_pausing_flips_the_signal_and_logs_exactly_once(self) -> None:
        """A paused fleet claims nothing new, and the operator sees one line for it."""
        channel, sink = _hub()
        await channel.apply(_live_answer())

        await channel.apply(_live_answer(pause_requested=True))

        assert channel.current is not None
        assert channel.current.pause_requested is True
        paused = records_for(sink, "worker.paused")
        assert len(paused) == 1
        assert paused[0].level == "info"

    async def test_a_second_pause_answer_logs_nothing(self) -> None:
        """A steady pause is silence: the transition is the event, not the state."""
        channel, sink = _hub()
        await channel.apply(_live_answer())
        await channel.apply(_live_answer(pause_requested=True))

        await channel.apply(_live_answer(pause_requested=True, lease_minutes=15))

        assert len(records_for(sink, "worker.paused")) == 1
        assert channel.current is not None
        assert channel.current.lease_minutes == 15

    async def test_resuming_logs_once_and_reopens_the_signal(self) -> None:
        """A resume is the other transition, and it reopens the claim path."""
        channel, sink = _hub()
        await channel.apply(_live_answer(pause_requested=True))
        paused_before = len(records_for(sink, "worker.paused"))

        await channel.apply(_live_answer(pause_requested=False))

        assert channel.current is not None
        assert channel.current.pause_requested is False
        resumed = records_for(sink, "worker.resumed")
        assert len(resumed) == 1
        assert resumed[0].level == "info"
        assert len(records_for(sink, "worker.paused")) == paused_before


class TestRefusedAnswer:
    """U5 — an answer outside the pinned bounds is refused, never clamped or guessed."""

    @pytest.mark.parametrize(
        ("mutate", "label"),
        [
            (lambda payload: {**payload, "leaseMinutes": 0}, "lease-below"),
            (lambda payload: {**payload, "leaseMinutes": 61}, "lease-above"),
            (lambda payload: {**payload, "maxAttempts": 0}, "attempts-below"),
        ],
        ids=["lease-below", "lease-above", "attempts-below"],
    )
    async def test_an_out_of_bounds_answer_keeps_the_previous_configuration(
        self,
        mutate: Callable[[dict[str, object]], dict[str, object]],
        label: str,
    ) -> None:
        """The last known configuration survives, and the drift is one error line."""
        channel, sink = _hub()
        await channel.apply(_live_answer())
        generation_before = channel.generation
        applied_before = len(records_for(sink, "worker.config.applied"))

        changed = await channel.apply(_refused_answer(mutate))

        assert changed is False, f"{label} was applied"
        assert channel.generation == generation_before
        current = channel.current
        assert current is not None
        assert current.lease_minutes == INITIAL_LEASE_MINUTES
        assert current.max_attempts == INITIAL_MAX_ATTEMPTS
        assert len(records_for(sink, "worker.config.applied")) == applied_before
        drift = records_for(sink, "contract.upstream_drift")
        assert len(drift) == 1, f"{label} produced {len(drift)} drift lines"
        assert drift[0].level == "error"

    async def test_an_out_of_bounds_answer_before_the_first_one_invents_nothing(self) -> None:
        """With no previous configuration the refusal leaves the worker unconfigured."""
        channel, _ = _hub()

        changed = await channel.apply(
            _refused_answer(lambda payload: {**payload, "leaseMinutes": 0})
        )

        assert changed is False
        assert channel.current is None
        assert channel.generation == 0


class TestTheSpacePromotionPath:
    """U6 — a changed ``activeSpaceKey`` reloads the model before the next item."""

    async def test_a_changed_space_key_reloads_before_the_configuration_is_swapped(self) -> None:
        """The reload sees the old generation: no item can be processed under a stale model."""
        channel, _ = _hub()
        await channel.apply(_live_answer())
        reloader = ProbeReloader(channel=channel)
        channel.subscribe(reloader)

        changed = await channel.apply(_live_answer(active_space_key=SPACE_B))

        assert channel.current is not None
        assert channel.current.active_space_key == SPACE_B
        assert reloader.space_keys == [SPACE_B]
        assert reloader.generations == [1]
        assert channel.generation == 2
        assert changed is True

    async def test_a_changed_space_key_before_the_first_answer_still_reloads_first(self) -> None:
        """A promotion on the very first answer is loaded before the worker is configured."""
        channel, _ = _hub()
        reloader = ProbeReloader(channel=channel)
        channel.subscribe(reloader)

        await channel.apply(_live_answer(active_space_key=SPACE_B))

        assert reloader.space_keys == [SPACE_B]
        assert reloader.generations == [0]
        assert channel.generation == 1

    async def test_an_unchanged_space_key_reloads_nothing(self) -> None:
        """A tick that changes only the lease must not reload a model."""
        channel, _ = _hub()
        await channel.apply(_live_answer())
        reloader = ProbeReloader(channel=channel)
        channel.subscribe(reloader)

        await channel.apply(_live_answer(lease_minutes=20))

        assert reloader.space_keys == []
        assert channel.current is not None
        assert channel.current.active_space_key == SPACE_A

    async def test_a_failed_reload_keeps_the_previous_space_and_is_retried(self) -> None:
        """A model that cannot load must not leave the worker half-promoted."""
        channel, sink = _hub()
        await channel.apply(_live_answer())
        reloader = ProbeReloader(channel=channel, failure=RuntimeError("model cache is cold"))
        channel.subscribe(reloader)

        changed = await channel.apply(_live_answer(active_space_key=SPACE_B))

        assert changed is False
        assert channel.current is not None
        assert channel.current.active_space_key == SPACE_A
        assert channel.generation == 1
        failed = records_for(sink, "worker.config.reload_failed")
        assert len(failed) == 1
        assert failed[0].level == "error"
        error = failed[0].model_dump(mode="json")["err"]
        assert isinstance(error, dict)
        assert error["type"] == "RuntimeError"

    async def test_a_promotion_retries_on_the_next_answer_after_a_reload_failure(self) -> None:
        """The failed promotion is not lost: the next beat repeats it."""
        channel, _ = _hub()
        await channel.apply(_live_answer())
        reloader = ProbeReloader(channel=channel, failure=RuntimeError("cold"))
        channel.subscribe(reloader)
        await channel.apply(_live_answer(active_space_key=SPACE_B))
        reloader.failure = None

        changed = await channel.apply(_live_answer(active_space_key=SPACE_B))

        assert changed is True
        assert reloader.space_keys == [SPACE_B, SPACE_B]
        assert channel.current is not None
        assert channel.current.active_space_key == SPACE_B


def _shipped_modules(root: Path) -> tuple[tuple[str, Path], ...]:
    """Return every shipped module under a root, with its root-relative path.

    Args:
        root: The tree to walk.

    Returns:
        The ``(relpath, path)`` pairs in a stable order.

    """
    return tuple((path.relative_to(root).as_posix(), path) for path in sorted(root.rglob("*.py")))


def _attribute_path(node: ast.expr) -> str | None:
    """Return the dotted name an attribute expression reads, when it has one.

    Args:
        node: The expression to resolve.

    Returns:
        The dotted path, e.g. ``self._settings.lease_minutes``, or ``None`` when
        the base is not a plain name chain.

    """
    parts: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    return ".".join(reversed(parts))


#: The names an environment-model object is conventionally bound to. The rule is
#: deliberately exact: the ``platformSettings`` document (``platform_settings``)
#: is the sanctioned source of the same four values, so a segment that merely
#: contains the word must not be reported.
SETTINGS_OWNERS = frozenset({"settings", "_settings"})

#: The loader whose result carries the environment model.
SETTINGS_LOADER = "openpic_worker.config.settings.load_settings"


def _reads_settings(owner: str | None, expression: ast.expr, aliases: dict[str, str]) -> bool:
    """Return whether an expression names the environment model.

    Args:
        owner: The dotted owner path of the read, when it is a plain name chain.
        expression: The owner expression, which may instead be a call.
        aliases: The module's import map, so an aliased loader still resolves.

    Returns:
        True for ``settings.<key>``, ``self._settings.<key>`` and
        ``load_settings(...).<key>``; False for a work-item document read.

    """
    if owner is not None and any(part in SETTINGS_OWNERS for part in owner.split(".")):
        return True
    return (
        isinstance(expression, ast.Call)
        and canonical_name(expression.func, aliases) == SETTINGS_LOADER
    )


def _decision_names() -> frozenset[str]:
    """Return the snake and wire spellings a settings read could use.

    Returns:
        The eight names, so neither spelling dodges the rule.

    """
    return frozenset(MATCHING_DECISIONS) | frozenset(WIRE_SPELLINGS)


def _settings_reads(root: Path) -> list[Violation]:
    """Report every matching decision a module reads from the environment model.

    Three shapes are caught, because a plain attribute is not the only way to
    reach one: ``settings.lease_minutes``, ``getattr(settings, "leaseMinutes")``
    and ``settings["pause_requested"]``, plus a read off ``load_settings(...)``.

    Args:
        root: The tree to scan.

    Returns:
        One violation per read, naming the module, the line and the path.

    """
    wanted = _decision_names()
    violations: list[Violation] = []
    for relpath, path in _shipped_modules(root):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr not in wanted:
                    continue
                owner = _attribute_path(node.value)
                if _reads_settings(owner, node.value, aliases):
                    label = (
                        f"{owner}.{node.attr}"
                        if owner is not None
                        else f"load_settings(...).{node.attr}"
                    )
                    violations.append(Violation(relpath, node.lineno, label))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id != "getattr" or len(node.args) != 2:
                    continue
                owner = _attribute_path(node.args[0])
                key = node.args[1]
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and key.value in wanted
                    and _reads_settings(owner, node.args[0], aliases)
                ):
                    violations.append(Violation(relpath, node.lineno, f"{owner}.{key.value}"))
            elif isinstance(node, ast.Subscript):
                owner = _attribute_path(node.value)
                key = node.slice
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and key.value in wanted
                    and _reads_settings(owner, node.value, aliases)
                ):
                    violations.append(Violation(relpath, node.lineno, f"{owner}[{key.value!r}]"))
    return violations


def _environment_literals(root: Path) -> list[Violation]:
    """Report every environment spelling named outside the settings refusal list.

    Args:
        root: The tree to scan.

    Returns:
        One violation per literal, naming the module and the line.

    """
    violations: list[Violation] = []
    for relpath, path in _shipped_modules(root):
        if relpath == SETTINGS_MODULE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        violations.extend(
            Violation(relpath, node.lineno, node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in ENVIRONMENT_SPELLINGS
        )
    return violations


def _write_probe(root: Path, source: str) -> Path:
    """Write one probe module under a throwaway root.

    Args:
        root: The throwaway tree.
        source: The module source.

    Returns:
        The written path.

    """
    path = root / "probe_module.py"
    path.write_text(source, encoding="utf-8")
    return path


class TestTheChannelIsTheOnlySource:
    """U11 — a matching decision cannot be read from the environment or from Settings."""

    def test_settings_declares_none_of_the_four(self) -> None:
        """The environment model carries none of the four, so nothing can read one from it."""
        assert set(Settings.model_fields) & set(MATCHING_DECISIONS) == set()

    def test_the_channel_owns_all_four(self) -> None:
        """Every one of the four lives in the live configuration, and nowhere else."""
        assert set(MATCHING_DECISIONS) <= set(LiveConfig.model_fields)

    def test_no_shipped_module_reads_a_matching_decision_from_settings(
        self, repo_root: Path
    ) -> None:
        """The real tree is clean, so the guard is a ratchet over shipped code today."""
        modules = _shipped_modules(repo_root / SOURCE_ROOT)
        assert len(modules) >= MINIMUM_SOURCE_MODULES

        violations = _settings_reads(repo_root / SOURCE_ROOT)

        report = [f"{item.relpath}:{item.lineno} {item.call}" for item in violations]
        assert violations == [], report

    @pytest.mark.parametrize(
        "source",
        [
            "def lease(settings: object) -> int:\n    return settings.lease_minutes\n",
            (
                "def attempts(settings: object) -> int:\n"
                '    return getattr(settings, "maxAttempts")\n'
            ),
            (
                "def paused(settings: dict[str, bool]) -> bool:\n"
                "    return settings['pauseRequested']\n"
            ),
            ("def space(config: object) -> str:\n    return config.settings.active_space_key\n"),
            (
                "from openpic_worker.config.settings import load_settings\n"
                "def lease(environ: dict[str, str]) -> int:\n"
                "    return load_settings(environ).lease_minutes\n"
            ),
        ],
        ids=["attribute", "getattr", "subscript", "nested-attribute", "loader-result"],
    )
    def test_the_guard_bites_on_a_planted_settings_read(self, tmp_path: Path, source: str) -> None:
        """Each shape a lazy implementation could use is reported, so the guard discriminates."""
        _write_probe(tmp_path, source)

        violations = _settings_reads(tmp_path)

        assert len(violations) == 1
        assert violations[0].relpath == "probe_module.py"

    @pytest.mark.parametrize(
        "source",
        [
            "def lease(channel: object) -> int:\n    return channel.current.lease_minutes\n",
            ("def lease(document: object) -> int:\n    return document.pipeline.lease_minutes\n"),
            (
                "def attempts(document: object) -> int:\n"
                "    return document.platform_settings.pipeline.max_attempts\n"
            ),
        ],
        ids=["live-config", "settings-document", "platform-settings-document"],
    )
    def test_the_guard_accepts_the_channel_and_the_document(
        self, tmp_path: Path, source: str
    ) -> None:
        """A read from the channel or from the settings document is the sanctioned path."""
        _write_probe(tmp_path, source)

        assert _settings_reads(tmp_path) == []

    def test_no_shipped_module_names_a_matching_decision_environment_key(
        self, repo_root: Path
    ) -> None:
        """The refusal list in the loader is the only place an env spelling may appear."""
        violations = _environment_literals(repo_root / SOURCE_ROOT)

        report = [f"{item.relpath}:{item.lineno} {item.call}" for item in violations]
        assert violations == [], report

    def test_the_environment_literal_guard_bites_outside_the_refusal_list(
        self, tmp_path: Path
    ) -> None:
        """The same rule is measured over a probe, so it cannot pass vacuously."""
        _write_probe(tmp_path, 'LEASE = "LEASE_MINUTES"\n')

        violations = _environment_literals(tmp_path)

        assert len(violations) == 1
        assert violations[0].call == "LEASE_MINUTES"

    def test_the_refusal_list_itself_is_exempt(self, tmp_path: Path) -> None:
        """The loader is where the spellings are turned away, so it must keep them."""
        probe_root = tmp_path / "config"
        probe_root.mkdir()
        (probe_root / "settings.py").write_text('NAMES = {"LEASE_MINUTES": "LEASE_MINUTES"}\n')

        assert _environment_literals(tmp_path) == []
