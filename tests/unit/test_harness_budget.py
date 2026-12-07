"""U8 — the default suite holds itself to 60 seconds and says what is slow.

Contract: `docs/CONVENTIONS.md` §3 — "the default ``pytest`` run is
``-m "not gpu and not e2e"`` and must stay under 60 s."

A budget that nobody measures is a wish, so the harness ships a pytest plugin
(``tests/fixtures/budget.py``) that sums every test's ``call`` duration and fails
the session at exit when the total passes the limit, naming the slowest test. The
limit is a documented constant with an environment override, because a developer
machine running the compose-backed integration layer is legitimately slower than
CI and must be able to say so without editing the harness:

- ``DEFAULT_UNIT_BUDGET_SECONDS`` — 60.0, the documented ceiling;
- ``UNIT_BUDGET_ENV_VAR`` — ``OPENPIC_UNIT_BUDGET_SECONDS``, the override;
- ``budget_applies_to(markexpr)`` — whether the ceiling governs this run at all: the
  default selection (and an expression that was not narrowed) only, never
  ``-m integration`` (the job legitimately runs for 20 minutes), ``-m e2e`` or
  ``-m unit``;
- ``budget_violation(durations, limit_seconds)`` — ``None`` inside the budget, a
  message naming the total, the limit and the slowest test outside it. Equal
  durations break on the lexicographically first node id, so the report is stable
  across runs.

The plugin is registered by the root ``conftest.py`` and is measured here twice:
live (it is loaded in this session) and end to end (a nested run over one node
with a tiny budget exits non-zero and names that node).

The scope rule is measured twice as well, because a correct predicate that the
hook never consults is the defect this layer exists to catch: as a pure function
(``TestBudgetScope``) and at the call site (``TestBudgetScopeEndToEnd``), which
runs the same integration-marked probe under ``-m integration`` and then under
the shipped default selection. The first run must stay green — the compose job
legitimately runs for 20 minutes — and the second must be failed by the ceiling.
A hook that ignores the predicate fails the first arm; a dead plugin fails the
second, so neither arm can pass vacuously. The probe body spends a fixed 0.2 s of
measured work so the in-scope arm is deterministically over budget: the plugin
sums ``call`` durations, and an empty body measures ~0.1 ms, which straddles the
tiny ceiling and makes the arm flaky. ``TestPluginWiring`` proves separately that
the shipped ceiling fires a slow run in this checkout.

A second ceiling governs the coverage-instrumented run (conventions §3, ADR-0027).
The 60 s ceiling is measured on an uninstrumented run; the CI ``Tests`` step runs
``pytest --cov``, where coverage's tracer inflates every measured ``call`` phase,
and that is the run that went over on `main` (63.1 s) and on PR #297 (61.6 s) with
every test green. ``TestInstrumentAwareCeiling`` pins the selection — 60 s plain,
90 s instrumented, ``OPENPIC_UNIT_BUDGET_SECONDS`` over whichever applies — and
``TestInstrumentAwareCeilingEndToEnd`` runs the plugin under ``--cov`` and without
it, so a hook that never looks at the instrument cannot pass both arms.
The selection itself is one pure function, because a ceiling chosen by an expression
inside the hook is a ceiling no spec can read.

The selection is pinned at the hook as well (``TestTheHookSelectsTheCeiling``). The
two nested arms above run with ``OPENPIC_UNIT_BUDGET_SECONDS`` lowered to an
impossible value, and the override wins under *either* ceiling, so those arms prove
the label and not the choice: reverting the hook to the pre-ADR-0027 single ceiling
left the whole module green. A 70 s duration table called straight into
``pytest_sessionfinish`` — no nested interpreter, no override — fits the 90 s
instrumented ceiling and breaks the 60 s plain one, so a hook that ignores the
instrument fails the first arm and a hook that applies 90 s to every run fails the
second.

``TestTheSuiteDurationContract`` keeps the three statements of the same number
honest: the standard (conventions §3), the harness constants, and the CI step that
runs the instrumented command. Without it the harness and the document drift, which
is exactly the failure this layer was written for.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING, cast

import pytest
from fixtures import budget
from fixtures.budget import (
    DEFAULT_UNIT_BUDGET_SECONDS,
    UNIT_BUDGET_ENV_VAR,
    budget_applies_to,
    budget_violation,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit

#: A duration table that is 70 s of work, 10 s over the documented ceiling.
OVER_BUDGET = {
    "tests/unit/test_alpha.py::test_one": 45.0,
    "tests/unit/test_beta.py::test_two": 20.0,
    "tests/unit/test_gamma.py::test_three": 5.0,
}

#: The slowest node id in :data:`OVER_BUDGET`.
SLOWEST = "tests/unit/test_alpha.py::test_one"

#: The duration table of the instrumented ceiling: 105.2 s, the total this host measured
#: on a loaded 2-core runner, over the 90 s instrumented ceiling by design.
INSTRUMENTED_OVER_BUDGET = {
    "tests/unit/test_alpha.py::test_one": 60.0,
    "tests/unit/test_beta.py::test_two": 35.0,
    "tests/unit/test_gamma.py::test_three": 10.2,
}

#: Two tests of equal duration: the tie must break on the node id, not on insertion.
TIED = {
    "tests/unit/test_beta.py::test_two": 30.0,
    "tests/unit/test_alpha.py::test_one": 30.0,
}

#: The marker expressions the ceiling must and must not govern, with the verdict.
#: The shipped default and its whitespace variants are the default run; an expression
#: that names a layer narrows the run to a layer conventions §3 does not bound. The
#: empty expression stays in the default set: the plugin cannot tell an option the
#: caller cleared from one the ini file never set.
BUDGET_SCOPES = [
    ("not gpu and not e2e", True),
    ("", True),
    ("not  gpu and not e2e", True),
    (" not gpu and not e2e", True),
    ("not gpu and not e2e ", True),
    ("integration", False),
    ("e2e", False),
    ("unit", False),
]

BUDGET_SCOPE_IDS = [
    "default",
    "empty",
    "double-space",
    "leading-space",
    "trailing-space",
    "integration",
    "e2e",
    "unit",
]

#: The one node the end-to-end probe runs; it holds a single test, so the slowest
#: test the plugin names is known in advance.
PROBE_NODE = "tests/unit/test_package_import.py::test_the_package_imports_inside_the_test_session"

#: A budget no interpreter start can meet, used to force the violation.
IMPOSSIBLE_BUDGET = "0.0001"

#: The measured work the probe body spends, in seconds. The plugin sums every test's
#: ``call`` duration, and an empty body measures ~0.1 ms, which straddles
#: :data:`IMPOSSIBLE_BUDGET` and made the in-scope arm nondeterministic. 0.2 s is
#: 2000x the ceiling — the margin the pre-existing ``PROBE_NODE`` run relies on — so
#: the same item is over budget on every run, on any clock.
PROBE_WORK_SECONDS = 0.2

#: One nested run starts a full interpreter; 120 s only bounds a hung one.
_PROBE_TIMEOUT_SECONDS = 120

#: The integration-marked probe. It holds one item and requests no fixture, so an
#: ``-m integration`` run over it is an interpreter start, not the compose job. The
#: body spends :data:`PROBE_WORK_SECONDS` of measured work, so the in-scope arm is
#: over the ceiling by a wide margin instead of by whatever an empty body happens to
#: measure.
INTEGRATION_PROBE = f'''"""Integration probe: the ceiling's scope decides this run's outcome."""

from __future__ import annotations

import time

import pytest

pytestmark = pytest.mark.integration

#: Measured work, so an in-scope run is over budget on any clock.
PROBE_WORK_SECONDS = {PROBE_WORK_SECONDS!r}


def test_an_out_of_scope_item_is_never_failed_by_the_default_ceiling() -> None:
    """Spend {PROBE_WORK_SECONDS!r} s: only the ceiling's scope can fail this run."""
    time.sleep(PROBE_WORK_SECONDS)
'''

#: The probe module's file name. It deliberately avoids the word "budget", so the
#: control arm's message assertion cannot pass on the file name alone.
PROBE_MODULE_NAME = "test_scope_probe.py"

#: The single test the probe module holds, and therefore the slowest test of a run.
PROBE_TEST_NAME = "test_an_out_of_scope_item_is_never_failed_by_the_default_ceiling"


class TestBudgetArithmetic:
    """U8 — the documented ceiling, its override and the report it produces."""

    def test_the_documented_ceiling_is_sixty_seconds(self) -> None:
        """The constant must be the number conventions §3 states."""
        assert DEFAULT_UNIT_BUDGET_SECONDS == 60.0, (
            "the default suite budget must be 60 s (conventions §3), "
            f"got {DEFAULT_UNIT_BUDGET_SECONDS!r}"
        )

    def test_the_override_is_a_documented_environment_variable(self) -> None:
        """A slower developer machine must be able to raise the ceiling from the shell."""
        assert UNIT_BUDGET_ENV_VAR == "OPENPIC_UNIT_BUDGET_SECONDS"

    def test_an_over_budget_run_names_the_slowest_test(self) -> None:
        """The failure must point at the test to fix, not just at the total."""
        message = budget_violation(OVER_BUDGET, DEFAULT_UNIT_BUDGET_SECONDS)

        assert message is not None, (
            f"70 s of measured work must break the {DEFAULT_UNIT_BUDGET_SECONDS} s budget"
        )
        assert SLOWEST in message, (
            f"the report must name the slowest test {SLOWEST!r}, got {message!r}"
        )
        assert "60" in message, f"the report must name the ceiling it broke, got {message!r}"

    def test_an_in_budget_run_reports_nothing(self) -> None:
        """A fast suite must not be reported as a violation."""
        assert budget_violation(OVER_BUDGET, 120.0) is None, (
            "70 s of work must fit a 120 s budget, so no violation may be reported"
        )

    def test_a_tie_breaks_on_the_node_id(self) -> None:
        """Equal durations must report the same test on every run."""
        message = budget_violation(TIED, 10.0)

        assert message is not None, "60 s of tied work must break a 10 s budget"
        assert "tests/unit/test_alpha.py::test_one" in message, (
            "a tie must break on the lexicographically first node id so the report is "
            f"stable, got {message!r}"
        )


class TestBudgetScope:
    """U8 — the 60 s ceiling belongs to the default run, not to every run."""

    @pytest.mark.parametrize(("markexpr", "expected"), BUDGET_SCOPES, ids=BUDGET_SCOPE_IDS)
    def test_the_ceiling_governs_the_default_run_only(self, markexpr: str, expected: bool) -> None:
        """A layer-scoped run must not be failed by the default suite's ceiling.

        Args:
            markexpr: The ``-m`` expression the session ran under.
            expected: Whether the budget must be enforced for that expression.

        """
        assert budget_applies_to(markexpr) is expected, (
            f"budget_applies_to({markexpr!r}) must be {expected}: conventions §3 binds the "
            "default run ('not gpu and not e2e'), while '-m integration' is the 20-minute job "
            "with the compose stack up and '-m e2e' is not the default run either"
        )


class TestBudgetScopeEndToEnd:
    """U8 — the hook that runs consults the scope rule, not only the public predicate."""

    def test_the_hook_honours_the_scope_rule_in_a_run(
        self, probe_directory: Path, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """Two runs over one integration-marked probe: out of scope, then in scope.

        The predicate alone does not close the finding: a ``pytest_sessionfinish``
        that never asks it is green against every ``TestBudgetScope`` row, while
        reddening the compose job the rule exists to protect.

        The probe body spends :data:`PROBE_WORK_SECONDS` of measured work rather than
        a bare ``assert True``: the plugin sums ``call`` durations, an empty body
        measures ~0.1 ms, and that straddles a 0.0001 s ceiling — measured at 5 above
        and 5 below in 10 runs, so the in-scope arm passed or failed by chance. At
        0.2 s the same item is over budget on every run, and the out-of-scope arm is
        still decided by the scope rule alone.

        Args:
            probe_directory: The throwaway package the probe is written to.
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        (probe_directory / PROBE_MODULE_NAME).write_text(INTEGRATION_PROBE, encoding="utf-8")
        node_id = (
            f"{probe_directory.relative_to(repo_root).as_posix()}/"
            f"{PROBE_MODULE_NAME}::{PROBE_TEST_NAME}"
        )
        environment = {
            **tool_environment,
            UNIT_BUDGET_ENV_VAR: IMPOSSIBLE_BUDGET,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [
            "uv",
            "run",
            "--frozen",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-header",
        ]

        out_of_scope = subprocess.run(
            [*command, "-m", "integration", str(probe_directory)],
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        out_of_scope_output = f"{out_of_scope.stdout}\n{out_of_scope.stderr}"

        assert out_of_scope.returncode == 0, (
            "an '-m integration' run must not be failed by the default suite's ceiling: "
            "conventions §3 bounds the default selection only, and the compose job legitimately "
            "runs for 20 minutes. A hook that measures the suite without consulting "
            "budget_applies_to fails here, which is the defect this pin names; "
            f"exit={out_of_scope.returncode}\n{out_of_scope_output}"
        )
        assert "1 passed" in out_of_scope_output, (
            "the integration-marked probe must really run, or the arm above proves nothing "
            f"about an out-of-scope item:\n{out_of_scope_output}"
        )

        in_scope = subprocess.run(
            [*command, str(probe_directory)],
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        in_scope_output = f"{in_scope.stdout}\n{in_scope.stderr}"

        assert in_scope.returncode != 0, (
            "the shipped default selection is what the ceiling governs (conventions §3), so an "
            "out-of-budget run of the same module must fail; a plugin that never fires would "
            f"pass the out-of-scope arm vacuously; exit={in_scope.returncode}\n{in_scope_output}"
        )
        assert node_id in in_scope_output, (
            "the budget failure must name the slowest test of that run, so the reader knows "
            f"where to look; {node_id!r} is missing from:\n{in_scope_output}"
        )
        assert "budget" in in_scope_output.lower(), (
            "the failure must be the budget report, not an unrelated collection error; "
            f"no budget message in:\n{in_scope_output}"
        )


class TestPluginWiring:
    """U8 — the budget hooks are registered by this session and fail a slow run."""

    def test_the_budget_hooks_are_registered(self, pytestconfig: pytest.Config) -> None:
        """The hooks must be wired, whatever mechanism the harness uses to load them."""
        implementations = pytestconfig.pluginmanager.hook.pytest_runtest_logreport.get_hookimpls()
        registered = [implementation.function for implementation in implementations]

        assert budget.pytest_runtest_logreport in registered, (
            "the session must register fixtures.budget's pytest_runtest_logreport, or a bare "
            "'pytest' run never measures itself (conventions §3)"
        )
        implementations = pytestconfig.pluginmanager.hook.pytest_sessionfinish.get_hookimpls()
        registered = [implementation.function for implementation in implementations]

        assert budget.pytest_sessionfinish in registered, (
            "the session must register fixtures.budget's pytest_sessionfinish, which is where "
            "an over-budget run is turned into a failure"
        )

    def test_an_over_budget_suite_fails_at_exit(
        self, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """The end of a slow run must be a failure that names the slow test.

        Args:
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        environment = {
            **tool_environment,
            UNIT_BUDGET_ENV_VAR: IMPOSSIBLE_BUDGET,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [
            "uv",
            "run",
            "--frozen",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-header",
            PROBE_NODE,
        ]

        result = subprocess.run(
            command,
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        output = f"{result.stdout}\n{result.stderr}"

        assert result.returncode != 0, (
            "a run over the budget must exit non-zero (conventions §3), "
            f"exit={result.returncode}\n{output}"
        )
        assert PROBE_NODE in output, (
            "the budget failure must name the slowest test of that run, so the reader knows "
            f"where to look; {PROBE_NODE!r} is missing from:\n{output}"
        )


#: The fragment every coverage-instrumented violation must carry. The ceiling a run
#: carries is larger because coverage's tracer inflates the measured phases, so the
#: report says which instrument it measured or the reader cannot tell the two
#: ceilings apart (conventions §3, ADR-0027).
COVERAGE_INSTRUMENT_FRAGMENT = "coverage-instrumented"

#: What pytest-cov leaves on the parsed config. `--cov` appends its argument to
#: ``cov_source``, so a bare flag is ``[True]`` and no flag at all is ``[]``; the
#: option is absent from the config when the plugin is not installed, which is the
#: ``None`` row.
COVERAGE_OPTIONS = [
    ([], False),
    (None, False),
    ((), False),
    ([True], True),
    (["src/openpic_worker"], True),
]

COVERAGE_OPTION_IDS = ["no-flag", "plugin-absent", "empty", "bare-flag", "sourced"]

#: The ceiling pair the selector must return, keyed by the instrument.
CEILING_BY_INSTRUMENT = [(False, DEFAULT_UNIT_BUDGET_SECONDS), (True, 90.0)]

CEILING_BY_INSTRUMENT_IDS = ["plain", "coverage-instrumented"]

#: The ceiling an override carries. It is above both documented ceilings on purpose:
#: the point of the row is that the shell wins whichever instrument is in place.
OVERRIDE_SECONDS = "150"

#: The CI step whose command the instrumented ceiling governs.
CI_TESTS_STEP_NAME = "Run tests"

#: The variable a CI step would use to declare its own ceiling. The step may omit it —
#: the harness selects the coverage ceiling from the command line — but it may never
#: declare one below the ceiling the instrumented command needs.
DECLARED_CEILING = re.compile(rf"{UNIT_BUDGET_ENV_VAR}:\s*[\"']?(?P<value>[0-9]+(?:\.[0-9]+)?)")


def _coverage_ceiling() -> float:
    """Return the ceiling the harness applies to a coverage-instrumented run.

    Returns:
        The instrumented ceiling, as the harness exports it.

    """
    value = getattr(budget, "COVERAGE_UNIT_BUDGET_SECONDS", None)

    assert isinstance(value, float), (
        "fixtures.budget must export COVERAGE_UNIT_BUDGET_SECONDS: coverage's tracer "
        "inflates every measured call phase, so the instrumented run carries a ceiling of "
        "its own (conventions §3, ADR-0027); the module exported "
        f"{value!r} instead"
    )

    return value


def _unit_budget_seconds() -> Callable[..., float]:
    """Return the harness's ceiling selector.

    Returns:
        The callable taking ``coverage_instrumented`` and ``environ``.

    """
    function = getattr(budget, "unit_budget_seconds", None)

    assert callable(function), (
        "fixtures.budget must export unit_budget_seconds(*, coverage_instrumented, "
        "environ) — one pure function the hook cannot bypass, so the ceiling a run "
        f"carries is a value a spec can read; the module exported {function!r}"
    )

    return cast("Callable[..., float]", function)


def _coverage_requested() -> Callable[..., bool]:
    """Return the harness's predicate over the parsed ``--cov`` option.

    Returns:
        The callable taking the ``cov_source`` value pytest-cov left on the config.

    """
    function = getattr(budget, "coverage_requested", None)

    assert callable(function), (
        "fixtures.budget must export coverage_requested(cov_sources): the instrument a "
        "run asked for is what selects its ceiling, and it must be readable from the "
        f"option alone; the module exported {function!r}"
    )

    return cast("Callable[..., bool]", function)


def _instrument_label() -> str:
    """Return the label the report carries for an instrumented run.

    Returns:
        The label, containing :data:`COVERAGE_INSTRUMENT_FRAGMENT`.

    """
    value = getattr(budget, "COVERAGE_INSTRUMENT_LABEL", None)

    assert isinstance(value, str), (
        "fixtures.budget must export COVERAGE_INSTRUMENT_LABEL: the violation line names "
        "the instrument it measured, so a 90 s report cannot be read as a plain run "
        f"having regressed; the module exported {value!r}"
    )

    return value


def _nested_run(
    repo_root: Path,
    environment: dict[str, str],
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    """Run the shipped plugin over :data:`PROBE_NODE` in a nested interpreter.

    Args:
        repo_root: The checkout to run in.
        environment: The environment of the nested run.
        *arguments: Extra pytest arguments, appended in order after the options.

    Returns:
        The completed nested run.

    """
    command = ["uv", "run", "--frozen", "pytest", "-q", "-p", "no:cacheprovider", "--no-header"]

    return subprocess.run(
        [*command, *arguments, PROBE_NODE],
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=_PROBE_TIMEOUT_SECONDS,
        check=False,
    )


class TestInstrumentAwareCeiling:
    """U8 — the coverage-instrumented run carries its own ceiling, and reports it."""

    def test_the_coverage_ceiling_is_ninety_seconds(self) -> None:
        """The instrumented ceiling must be the number conventions §3 states."""
        assert _coverage_ceiling() == 90.0, (
            "the coverage-instrumented ceiling must be 90 s: the instrumented suite "
            "measured 61.6 s on PR #297, 63.1 s on main and 62.7 s locally, and a ceiling "
            "that close to the measurement is a gate that flakes; got "
            f"{_coverage_ceiling()!r}"
        )

    def test_the_coverage_ceiling_is_above_the_plain_ceiling(self) -> None:
        """The instrumented run must not be held to the uninstrumented number."""
        assert _coverage_ceiling() > DEFAULT_UNIT_BUDGET_SECONDS, (
            "the coverage ceiling exists because instrumentation inflates every measured "
            f"call phase, so it must exceed the plain {DEFAULT_UNIT_BUDGET_SECONDS:g} s; "
            f"got {_coverage_ceiling()!r}"
        )

    @pytest.mark.parametrize(
        ("coverage_instrumented", "expected"),
        CEILING_BY_INSTRUMENT,
        ids=CEILING_BY_INSTRUMENT_IDS,
    )
    def test_the_ceiling_follows_the_instrument(
        self,
        coverage_instrumented: bool,
        expected: float,
    ) -> None:
        """The selection must be the instrument's ceiling, not a single number.

        Args:
            coverage_instrumented: Whether the run asked for coverage.
            expected: The ceiling that instrument must carry.

        """
        ceiling = _unit_budget_seconds()(
            coverage_instrumented=coverage_instrumented,
            environ={},
        )

        assert ceiling == expected, (
            f"a run with coverage_instrumented={coverage_instrumented} must carry the "
            f"{expected:g} s ceiling (conventions §3, ADR-0027); the selector returned "
            f"{ceiling!r}"
        )

    @pytest.mark.parametrize("coverage_instrumented", [False, True])
    def test_the_environment_override_wins_over_both_ceilings(
        self,
        coverage_instrumented: bool,
    ) -> None:
        """A slower machine must be able to raise whichever ceiling applies.

        Args:
            coverage_instrumented: Whether the run asked for coverage.

        """
        ceiling = _unit_budget_seconds()(
            coverage_instrumented=coverage_instrumented,
            environ={UNIT_BUDGET_ENV_VAR: OVERRIDE_SECONDS},
        )

        assert ceiling == float(OVERRIDE_SECONDS), (
            f"{UNIT_BUDGET_ENV_VAR}={OVERRIDE_SECONDS} must govern a run with "
            f"coverage_instrumented={coverage_instrumented}, or the documented override "
            f"silently stops working when coverage is on; the selector returned {ceiling!r}"
        )

    @pytest.mark.parametrize(("cov_sources", "expected"), COVERAGE_OPTIONS, ids=COVERAGE_OPTION_IDS)
    def test_coverage_requested_reads_the_cov_option(
        self, cov_sources: object, expected: bool
    ) -> None:
        """The instrument is the parsed ``--cov`` option, never a guess.

        Args:
            cov_sources: The ``cov_source`` value pytest-cov left on the config.
            expected: Whether that value means coverage was requested.

        """
        requested = _coverage_requested()(cov_sources)

        assert requested is expected, (
            f"coverage_requested({cov_sources!r}) must be {expected}: pytest-cov appends "
            "each --cov argument to cov_source, so a bare flag is [True], no flag is [] and "
            f"an absent plugin omits the option; got {requested!r}"
        )

    def test_an_instrumented_violation_names_the_instrument(self) -> None:
        """The report must say why this run's ceiling is not 60 s."""
        message = budget_violation(
            INSTRUMENTED_OVER_BUDGET,
            _coverage_ceiling(),
            instrument=_instrument_label(),
        )

        assert message is not None, (
            f"105.2 s of measured work must break the {_coverage_ceiling():g} s instrumented "
            "ceiling, or the larger ceiling is no gate at all"
        )
        assert COVERAGE_INSTRUMENT_FRAGMENT in message, (
            "the report must name the instrument it measured, so a reader cannot mistake an "
            f"instrumented 90 s report for a regression against 60 s; got {message!r}"
        )
        assert SLOWEST in message, (
            f"the report must still name the slowest test {SLOWEST!r}, got {message!r}"
        )

    def test_a_plain_violation_names_no_instrument(self) -> None:
        """An uninstrumented report must not carry the coverage label."""
        message = budget_violation(OVER_BUDGET, DEFAULT_UNIT_BUDGET_SECONDS)

        assert message is not None, "70 s of measured work must break the 60 s plain ceiling"
        assert COVERAGE_INSTRUMENT_FRAGMENT not in message, (
            f"a plain run's violation must not claim coverage instrumentation; got {message!r}"
        )


class TestInstrumentAwareCeilingEndToEnd:
    """U8 — the hook that fires names the instrument it measured the run under."""

    def test_a_coverage_instrumented_run_reports_the_instrument(
        self,
        repo_root: Path,
        tool_environment: dict[str, str],
    ) -> None:
        """A ``--cov`` run that breaks its ceiling must say it was instrumented.

        The ceiling the run actually carries is 90 s, which no spec can spend; the
        override lowers it so the report is reachable in a second, and the label is what
        proves the hook read the instrument at all. A hook that hardcodes the plain
        ceiling passes every pure row above and fails this arm.

        Args:
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        environment = {
            **tool_environment,
            UNIT_BUDGET_ENV_VAR: IMPOSSIBLE_BUDGET,
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        result = _nested_run(
            repo_root,
            environment,
            "--cov",
            "--cov-report=",
            "--cov-fail-under=0",
        )
        output = f"{result.stdout}\n{result.stderr}"

        assert result.returncode != 0, (
            "an instrumented run over its ceiling must exit non-zero; "
            f"exit={result.returncode}\n{output}"
        )
        assert PROBE_NODE in output, (
            "the instrumented report must name the slowest test, so the reader knows where "
            f"to look; {PROBE_NODE!r} is missing from:\n{output}"
        )
        assert IMPOSSIBLE_BUDGET in output, (
            f"the {UNIT_BUDGET_ENV_VAR} override must still govern an instrumented run, so "
            f"the report must name {IMPOSSIBLE_BUDGET!r} as the ceiling it broke; got:\n{output}"
        )
        assert COVERAGE_INSTRUMENT_FRAGMENT in output, (
            "the hook must name the instrument it measured, or the reader cannot tell a 90 s "
            f"instrumented ceiling from the plain 60 s one; no "
            f"{COVERAGE_INSTRUMENT_FRAGMENT!r} in:\n{output}"
        )

    def test_a_plain_run_reports_no_instrument(
        self,
        repo_root: Path,
        tool_environment: dict[str, str],
    ) -> None:
        """The same node without ``--cov`` must report a plain run.

        This is the control arm: the label is driven by the command line, so a harness
        that always claims instrumentation fails here.

        Args:
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        environment = {
            **tool_environment,
            UNIT_BUDGET_ENV_VAR: IMPOSSIBLE_BUDGET,
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        result = _nested_run(repo_root, environment)
        output = f"{result.stdout}\n{result.stderr}"

        assert result.returncode != 0, (
            f"a plain run over its ceiling must exit non-zero; exit={result.returncode}\n{output}"
        )
        assert PROBE_NODE in output, (
            "the plain report must name the slowest test; "
            f"{PROBE_NODE!r} is missing from:\n{output}"
        )
        assert COVERAGE_INSTRUMENT_FRAGMENT not in output, (
            "an uninstrumented run must not claim coverage instrumentation, or the label "
            f"carries no information; got:\n{output}"
        )


#: The node id the hook-level pin reports as the slowest test. It is made up on
#: purpose: the spec supplies the duration table, so it never depends on a real
#: test's measured time.
HOOK_PIN_SLOWEST = "tests/unit/test_alpha.py::test_one"

#: The one duration the hook-level pin feeds the hook. 70 s sits between the two
#: documented ceilings, so the selection — and nothing else — decides the verdict:
#: 70 s fits 90 s and breaks 60 s.
BETWEEN_THE_CEILINGS_SECONDS = 70.0


class _FakePluginManager:
    """The plugin registry ``pytest_sessionfinish`` asks for a terminal reporter."""

    def get_plugin(self, _name: str) -> None:
        """Return ``None``, so the violation is observable only through the exit status.

        Args:
            _name: The plugin name the hook asked for. Unused, and underscored so the
                unused-argument rule reads it as deliberate.

        Returns:
            ``None``, because the fake session has no terminal reporter to write to.

        """
        return None


class _FakeConfig:
    """The parsed options and the plugin registry the ceiling hook reads."""

    def __init__(self, options: Mapping[str, object]) -> None:
        """Wrap the parsed option table in the two attributes the hook consults.

        Args:
            options: The value each parsed option name carries for this fake run.

        """
        self.pluginmanager = _FakePluginManager()
        self._options = options

    def getoption(self, name: str, default: object = None) -> object:
        """Return the parsed option ``name``, or ``default`` when it was not parsed.

        Args:
            name: The option name the hook asked for.
            default: The value to return when the option is absent.

        Returns:
            The option's value, or ``default``.

        """
        return self._options.get(name, default)


class _FakeSession:
    """The session surface the ceiling hook reads, with nothing else behind it."""

    def __init__(self, *, markexpr: str, cov_source: Sequence[object] | None) -> None:
        """Build a session whose exit status starts at ``OK``.

        Args:
            markexpr: The ``-m`` expression the session ran under.
            cov_source: The ``cov_source`` value pytest-cov leaves on the config.

        """
        options: dict[str, object] = {"markexpr": markexpr, "cov_source": cov_source}
        # `pytest.Config` is final, so a stand-in for it can only be reached through
        # `object`; the two-step cast is what says "this stands in for the real one".
        self.config = cast("pytest.Config", cast("object", _FakeConfig(options)))
        self.exitstatus = pytest.ExitCode.OK


def _fake_session(*, markexpr: str, cov_source: Sequence[object] | None) -> pytest.Session:
    """Return a session the ceiling hook can be called with directly.

    No interpreter starts and no option is overridden, so the ceiling the hook
    selects from the parsed command line is the only thing a caller can observe.

    Args:
        markexpr: The ``-m`` expression the session ran under.
        cov_source: The ``cov_source`` value pytest-cov leaves on the config —
            ``[True]`` for a bare ``--cov``, ``[]`` when the flag was not passed.

    Returns:
        The fake, typed as the session the hook declares, so no cast sits at the call
        site and the exit status the hook sets is read back off the same object.

    """
    return cast(
        "pytest.Session",
        cast("object", _FakeSession(markexpr=markexpr, cov_source=cov_source)),
    )


class TestTheHookSelectsTheCeiling:
    """U8 — the hook picks 90 s under ``--cov`` and 60 s without it."""

    def test_seventy_seconds_fits_the_instrumented_ceiling_and_breaks_the_plain_one(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """One duration, two command lines, two verdicts: only the instrument decides.

        The nested arms of ``TestInstrumentAwareCeilingEndToEnd`` both override the
        ceiling, and the override wins whichever ceiling the hook picks, so they
        cannot tell 90 s from 60 s. This arm removes the override and gives the hook
        a duration table that straddles the pair.

        Args:
            monkeypatch: Used to remove the override and to plant the duration table.

        """
        monkeypatch.delenv(UNIT_BUDGET_ENV_VAR, raising=False)
        monkeypatch.setattr(budget, "_durations", {HOOK_PIN_SLOWEST: BETWEEN_THE_CEILINGS_SECONDS})

        instrumented = _fake_session(markexpr="", cov_source=[True])
        budget.pytest_sessionfinish(instrumented)

        assert instrumented.exitstatus == pytest.ExitCode.OK, (
            f"{BETWEEN_THE_CEILINGS_SECONDS:g} s of measured work must fit the 90 s "
            "coverage-instrumented ceiling: a hook that applies the plain 60 s ceiling "
            "to every run (the pre-ADR-0027 line) fails here, and that is the regression "
            f"that reddened CI / Tests; exitstatus={instrumented.exitstatus!r}"
        )

        plain = _fake_session(markexpr="", cov_source=[])
        budget.pytest_sessionfinish(plain)

        assert plain.exitstatus == pytest.ExitCode.TESTS_FAILED, (
            f"{BETWEEN_THE_CEILINGS_SECONDS:g} s of measured work must break the plain "
            "60 s ceiling: a hook that applies 90 s to every run never fails this arm, "
            f"so the selection is not pinned; exitstatus={plain.exitstatus!r}"
        )


def _declared_ceiling(step: str) -> float | None:
    """Return the ceiling a CI step declares, or ``None`` when it declares none.

    Args:
        step: The step's YAML text.

    Returns:
        The declared ceiling in seconds, or ``None``.

    """
    match = DECLARED_CEILING.search(step)

    return None if match is None else float(match.group("value"))


def _ci_step(repo_root: Path, name: str) -> str:
    """Return the YAML text of one CI step, up to the next step or job.

    Args:
        repo_root: The repository root.
        name: The step's ``name:`` value.

    Returns:
        The step's text.

    """
    workflow = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    marker = f"      - name: {name}\n"

    assert marker in workflow, (
        f".github/workflows/ci.yml must keep a step named {name!r}: it is the command the "
        "instrumented ceiling governs (conventions §3, ADR-0027)"
    )

    body = workflow.split(marker, 1)[1]
    boundary = re.search(r"\n  [a-z#]|\n      - name: ", body)

    return body if boundary is None else body[: boundary.start()]


def _markers_bullet(repo_root: Path) -> str:
    """Return the §3 ``Markers are enforced`` bullet with its continuation lines.

    Args:
        repo_root: The repository root.

    Returns:
        The bullet's text.

    """
    conventions = (repo_root / "docs" / "CONVENTIONS.md").read_text(encoding="utf-8")
    bullet: list[str] = []
    for line in conventions.splitlines():
        if bullet and line.startswith("- **"):
            break
        if bullet or line.startswith("- **Markers are enforced.**"):
            bullet.append(line)

    assert bullet, (
        "docs/CONVENTIONS.md §3 must keep its 'Markers are enforced' bullet: it is where the "
        "suite-duration contract is stated (§3, ADR-0027)"
    )

    return "\n".join(bullet)


class TestTheSuiteDurationContract:
    """U8 — the standard, the harness and the CI step state the ceilings together."""

    def test_section_three_states_the_ceilings_the_harness_enforces(self, repo_root: Path) -> None:
        """The document must name both numbers the harness applies.

        Args:
            repo_root: The repository root.

        """
        bullet = _markers_bullet(repo_root)

        assert f"under {DEFAULT_UNIT_BUDGET_SECONDS:g} s" in bullet, (
            f"conventions §3 must still state the plain default run's ceiling; got:\n{bullet}"
        )
        assert f"under {_coverage_ceiling():g} s" in bullet, (
            "conventions §3 must state the coverage-instrumented ceiling the harness "
            f"enforces, or the document and the gate disagree; got:\n{bullet}"
        )
        assert "coverage" in bullet, (
            f"§3 must say which run the larger ceiling governs; got:\n{bullet}"
        )
        assert UNIT_BUDGET_ENV_VAR in bullet, (
            f"§3 must name the override {UNIT_BUDGET_ENV_VAR} that raises either ceiling; got:\n"
            f"{bullet}"
        )

    def test_the_ci_tests_step_runs_the_instrumented_command(self, repo_root: Path) -> None:
        """The step the ceiling bounds must be the coverage command.

        Args:
            repo_root: The repository root.

        """
        step = _ci_step(repo_root, CI_TESTS_STEP_NAME)

        assert "--cov" in step, (
            "the CI 'Run tests' step must run the coverage command: it is the instrumented "
            f"run whose ceiling conventions §3 states; got:\n{step}"
        )

    def test_the_ci_tests_step_declares_no_ceiling_below_the_coverage_one(
        self,
        repo_root: Path,
    ) -> None:
        """A CI ceiling below the instrumented one is the regression this card fixes.

        Args:
            repo_root: The repository root.

        """
        step = _ci_step(repo_root, CI_TESTS_STEP_NAME)
        declared = _declared_ceiling(step)

        assert declared is None or declared >= _coverage_ceiling(), (
            f"the CI 'Run tests' step must not pin {UNIT_BUDGET_ENV_VAR} below the "
            f"{_coverage_ceiling():g} s instrumented ceiling: 60 s is measured on an "
            "uninstrumented run and failed on every head (61.6 s on PR #297, 63.1 s on "
            f"main); the step declares {declared!r}"
        )
