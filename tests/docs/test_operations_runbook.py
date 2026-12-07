"""D1 — the operations runbook: start, stop, scale, and the failure-mode table.

The card requires a failure-mode table that maps a symptom to `the log event to
grep` and `the action to take`, with each entry naming the contract section it
comes from. A table is only useful if every event in it is an event the worker
actually emits, so this module also asserts that every dotted event name in the
runbook appears as a string literal in `src/`: a runbook that sends an operator
after a name no code logs is worse than no runbook at all.

Contract: `docs/CONVENTIONS.md` §6.4 (event names), §6.2 (the level each one is
logged at), §7 (disposability and the two writable mounts) and §9 (least
privilege).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from fixtures.entry_point_modes import entry_point_mode_flags
from fixtures.runbook_docs import (
    HEALTHCHECK_WORD,
    OPERATIONS_RUNBOOK,
    Table,
    event_tokens,
    healthcheck_paragraphs,
    read_document,
    section_containing,
    sentences,
    tables,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.docs

#: The eight events the runbook's failure table must cover, verbatim from the
#: card. Each is a real event name of conventions §6.4.
REQUIRED_FAILURE_EVENTS = (
    "pipeline.lease_lost",
    "queue.poison_message",
    "logging.sink_dropped",
    "pipeline.backpressure",
    "contract.unknown_enum",
    "contract.upstream_drift",
    "inference.cpu_fallback",
    "pipeline.spool_full",
)

#: The header substrings a table needs to be the failure-mode table: the event,
#: the recipe that finds it, and the action that follows.
_EVENT_HEADER = "event"
_GREP_HEADER = "grep"
_ACTION_HEADERS = ("action", "do", "then")

#: The token groups each operating procedure must name, so the procedure is a
#: procedure and not a paragraph. Every token is a real variable, event or file.
OPERATING_TOPICS = (
    pytest.param(
        ("SIGTERM", "SHUTDOWN_GRACE_SECONDS", "worker.shutdown_drained"),
        id="graceful-shutdown",
    ),
    pytest.param(("docker compose up", "worker.boot.ready"), id="start"),
    pytest.param(("SPOOL_DIR", "MODEL_CACHE_DIR", "docker-compose.yml"), id="writable-mounts"),
    pytest.param(("pauseRequested", "worker.paused"), id="pause-switch"),
    pytest.param(("HEARTBEAT_SECONDS", "worker.config.applied"), id="config-channel"),
    pytest.param(("MAX_CONCURRENCY", "replicas"), id="scale"),
)

#: The heading of the start procedure the boot preconditions belong to.
START_SECTION = "Start, stop, scale and rolling restart"

#: The tokens §1 must name before it says to start the stack. Each is a real
#: precondition of the boot path: an absent `platformSettings` singleton is
#: `worker.boot.failed` keys `["platformSettings"]` (`runtime/service.py`), a
#: missing `faceModels` role is a fatal `inference.model_load_failed`
#: (`inference/registry.py`), a cold `MODEL_CACHE_DIR` is the same fatal event
#: (`runtime/service.py::_NoModelSource`), `WATERMARK_ASSET_PATH` is required
#: whenever `WATERMARK_MODE` is `event` (`media/thumbnail.py`), and
#: `tests/e2e/seeding.py` is the worked example that writes them.
START_PRECONDITIONS = (
    "platformSettings",
    "faceModels",
    "MODEL_CACHE_DIR",
    "WATERMARK_ASSET_PATH",
    "tests/e2e/seeding.py",
)

#: A worker event emitted as a string literal in `src/`.
_EMITTED_EVENT = re.compile(r'"([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+)"')

#: The tokens with which a healthcheck paragraph describes *what the probe runs*:
#: the module the container invokes, or the words the runbook uses for it. Such
#: a paragraph tells an operator how to reproduce the probe, so it must name the
#: mode; leaving one without a mode sends an operator to a command the probe does
#: not run, even when another paragraph names the mode.
_PROBE_DESCRIPTION_TOKENS = ("openpic_worker", "entry point")


def stale_healthcheck_sentences(text: str, implemented: tuple[str, ...]) -> tuple[str, ...]:
    """Return the healthcheck sentences that describe the probe and name no mode.

    The unit is the sentence, not the paragraph: a paragraph that names the
    mode still carries a stale sentence beside it ("the healthcheck runs that
    same entry point. Separately, `python -m openpic_worker --plan` ..."), and
    that sentence tells an operator to run a command the probe does not run. The
    token list is the same one the pin uses, so a sentence that only describes a
    symptom of the probe ("Docker kills the probe at its 10 s timeout") is not
    read as a command to reproduce it.

    Args:
        text: The operations runbook.
        implemented: The mode flags `src/openpic_worker/__main__.py` implements.

    Returns:
        One string per stale sentence, in document order; empty when every
        describing sentence names a mode.

    """
    return tuple(
        sentence
        for paragraph in healthcheck_paragraphs(text)
        for sentence in sentences(paragraph)
        if any(token in sentence.lower() for token in _PROBE_DESCRIPTION_TOKENS)
        and not any(flag in sentence for flag in implemented)
    )


def _emitted_events(root: Path) -> set[str]:
    """Return every dotted string literal `src/` contains.

    Args:
        root: The checkout root.

    Returns:
        The emitted event names, gathered from the shipped modules.

    """
    names: set[str] = set()

    for module in sorted((root / "src").rglob("*.py")):
        names.update(_EMITTED_EVENT.findall(module.read_text(encoding="utf-8")))

    return names


def _failure_row(text: str, event: str) -> tuple[Table, tuple[str, ...]] | None:
    """Return the failure-mode table and the row that carries `event`.

    Args:
        text: The operations runbook.
        event: The event name the row must name.

    Returns:
        The table and its matching row, or ``None`` when no table row carries the
        event under a table with the required columns.

    """
    for table in tables(text):
        if table.column(_EVENT_HEADER) is None or table.column(_GREP_HEADER) is None:
            continue
        for row in table.rows:
            if event in (table.cell(row, _EVENT_HEADER) or ""):
                return table, row
    return None


def _action_cell(table: Table, row: tuple[str, ...]) -> str | None:
    """Return the row's action cell, under whichever action header names it.

    Args:
        table: The failure-mode table.
        row: The row being read.

    Returns:
        The action text, or ``None`` when the table declares no action column.

    """
    for header in _ACTION_HEADERS:
        cell = table.cell(row, header)
        if cell is not None:
            return cell
    return None


class TestFailureModeTable:
    """D1 — every failure mode names its event, its grep and its action."""

    @pytest.mark.parametrize("event", REQUIRED_FAILURE_EVENTS)
    def test_the_failure_table_carries_the_event_under_a_grep_and_action_column(
        self, repo_root: Path, event: str
    ) -> None:
        """A row an operator cannot grep and act on is not a failure-mode entry."""
        text = read_document(repo_root, OPERATIONS_RUNBOOK)
        found = _failure_row(text, event)

        assert found is not None, (
            f"{OPERATIONS_RUNBOOK} needs a markdown table with an Event column, a Grep "
            f"column and an Action column, and a row naming `{event}`"
        )
        table, row = found
        grep = table.cell(row, _GREP_HEADER)
        action = _action_cell(table, row)

        assert (grep or "").strip() not in {"", "-", "—"}, (
            f"the `{event}` row must carry the grep recipe that finds the line; the "
            f"table header is {table.header}"
        )
        assert (action or "").strip() not in {"", "-", "—"}, (
            f"the `{event}` row must carry the action to take; the table header is {table.header}"
        )

    @pytest.mark.parametrize("event", REQUIRED_FAILURE_EVENTS)
    def test_the_failure_row_cites_the_contract_section_it_comes_from(
        self, repo_root: Path, event: str
    ) -> None:
        """An entry that cannot be checked against the contract is folklore."""
        text = read_document(repo_root, OPERATIONS_RUNBOOK)
        found = _failure_row(text, event)

        assert found is not None, (
            f"{OPERATIONS_RUNBOOK} needs a failure-mode table row naming `{event}`"
        )
        _, row = found

        assert any("§" in cell for cell in row), (
            f"the `{event}` row must name the contract section it comes from (a `§` "
            f"token); the row reads {row}"
        )

    def test_every_event_the_runbook_names_is_an_event_the_worker_emits(
        self, repo_root: Path
    ) -> None:
        """A runbook entry for an invented event sends an operator after nothing."""
        text = read_document(repo_root, OPERATIONS_RUNBOOK)
        emitted = _emitted_events(repo_root)
        unknown = sorted({event for event in event_tokens(text) if event not in emitted})

        assert unknown == [], (
            f"{OPERATIONS_RUNBOOK} names events no module in src/ emits: {unknown}; an "
            "operator greps for these, so every one must be a real event name "
            "(conventions §6.4)"
        )


class TestOperatingProcedures:
    """D1 — start, stop, scale, restart and the two switches are documented."""

    @pytest.mark.parametrize("tokens", OPERATING_TOPICS)
    def test_the_operating_section_names_its_variable_module_or_event(
        self, repo_root: Path, tokens: tuple[str, ...]
    ) -> None:
        """A procedure that omits the knob it turns is an investigation, not a runbook."""
        text = read_document(repo_root, OPERATIONS_RUNBOOK)
        missing = [token for token in tokens if token not in text]

        assert missing == [], (
            f"{OPERATIONS_RUNBOOK} must document this operating procedure by naming "
            f"{list(tokens)}; missing: {missing}. The exact variable, module or event is "
            "the deliverable, not a description of it"
        )


class TestBootPreconditions:
    """D1 — §1 states what the stack must already hold before it can boot."""

    @pytest.mark.parametrize("token", START_PRECONDITIONS)
    def test_the_start_procedure_names_the_precondition(self, repo_root: Path, token: str) -> None:
        """A start procedure that omits a precondition sends an operator after a crash."""
        text = read_document(repo_root, OPERATIONS_RUNBOOK)
        start = section_containing(text, START_SECTION)

        assert start, (
            f"{OPERATIONS_RUNBOOK} must keep a section headed {START_SECTION!r}; the boot "
            "preconditions live there"
        )
        assert token in start, (
            f"{OPERATIONS_RUNBOOK} §1 ({START_SECTION!r}) must name `{token}`: a fresh "
            "database exits 2 with `worker.boot.failed` keys [\"platformSettings\"], a "
            "missing registry row or a cold model cache exits 2 with "
            "`inference.model_load_failed`, and `WATERMARK_ASSET_PATH` is required while "
            "WATERMARK_MODE is event. The start procedure must state them before it says "
            "`docker compose up`"
        )


class TestHealthcheckMode:
    """D1 — §1 names the entry point mode the container healthcheck runs."""

    def test_every_healthcheck_sentence_that_describes_the_probe_names_the_mode(
        self, repo_root: Path
    ) -> None:
        """`the same entry point the healthcheck runs` is not reproducible by hand.

        The container probe must not run the serving entry point: a probe that
        serves is killed at its 10 s timeout, so the container never reports
        healthy and every probe boots a second worker. The sentence an operator
        reads must therefore name the mode the probe passes, and the modes are
        read from `src/openpic_worker/__main__.py`, so the runbook cannot name a
        flag the entry point does not implement.

        Naming the mode in *a* sentence is not enough: a second sentence that
        describes what the probe runs and names no mode still tells an operator
        to run a command the probe does not run, so the rule is scoped to the
        sentences of every healthcheck paragraph, not to the paragraph as a
        whole.
        """
        text = read_document(repo_root, OPERATIONS_RUNBOOK)
        implemented = entry_point_mode_flags(repo_root)
        paragraphs = healthcheck_paragraphs(text)

        assert implemented, (
            "src/openpic_worker/__main__.py must implement at least one non-serving "
            f"mode for {OPERATIONS_RUNBOOK} to name"
        )
        assert paragraphs, (
            f"{OPERATIONS_RUNBOOK} must keep a sentence naming the container "
            f"`{HEALTHCHECK_WORD}`: the probe's mode is documented there"
        )

        named = [flag for flag in implemented if any(flag in block for block in paragraphs)]

        assert named, (
            f"the {OPERATIONS_RUNBOOK} sentence about the healthcheck must name the entry "
            f"point mode the probe runs; src/openpic_worker/__main__.py implements "
            f"{list(implemented)} and the healthcheck sentence names none of them, so an "
            "operator cannot reproduce the probe — `python -m openpic_worker` alone "
            "serves until SIGTERM"
        )

        stale = stale_healthcheck_sentences(text, implemented)

        assert stale == (), (
            f"every {OPERATIONS_RUNBOOK} sentence that describes what the container "
            "healthcheck runs must name the entry point mode it passes. These describe "
            f"the probe and name none of {list(implemented)}, so an operator following "
            f"them runs `python -m openpic_worker` and serves until SIGTERM: {stale}"
        )


#: The mode the trunk's entry point implements, fixed here so the synthetic rows
#: below stay true when the entry point grows a second mode.
_IMPLEMENTED_MODE = ("--plan",)

#: The reviewer's shape: the describing sentence loses its mode, and the mode
#: survives in a second sentence of the *same* paragraph. A paragraph-scoped rule
#: reads that paragraph as compliant and reports nothing.
_STALE_BESIDE_THE_MODE = (
    "The healthcheck runs that same entry point. Separately, "
    "`python -m openpic_worker --plan` prints the compute plan and exits, which is "
    "how an operator reproduces the probe."
)


class TestHealthcheckSentenceScope:
    """D1 — the stale-probe rule is scoped to sentences, not to paragraphs.

    The pin above reports when the shipped runbook carries a stale sentence.
    These rows hand the same rule a document shaped like the one the reviewer's
    probe built, so the scope itself is pinned by rows that do not depend on the
    runbook's current wording.
    """

    def test_a_stale_sentence_beside_the_mode_is_reported(self) -> None:
        """The paragraph names the mode, so only a sentence-scoped rule sees this."""
        stale = stale_healthcheck_sentences(_STALE_BESIDE_THE_MODE, _IMPLEMENTED_MODE)

        assert len(stale) == 1, (
            "the first sentence describes what the probe runs and names no mode, while "
            "the mode survives in a second sentence of the same paragraph; a rule "
            f"scoped to sentences must report exactly that sentence, got {list(stale)}"
        )
        assert "entry point" in stale[0]
        assert "--plan" not in stale[0]

    def test_a_describing_sentence_that_names_the_mode_is_not_reported(self) -> None:
        """The accepted shape: the sentence telling an operator what to run names the mode."""
        paragraph = (
            "The healthcheck runs that same entry point in its `--plan` mode. "
            "Docker kills it at the 10 s timeout."
        )

        assert stale_healthcheck_sentences(paragraph, _IMPLEMENTED_MODE) == ()

    def test_a_probe_symptom_sentence_without_a_description_token_is_not_reported(self) -> None:
        """A sentence about the probe's symptom names no command, so the tokens stay narrow."""
        paragraph = "Docker kills the healthcheck probe at its 10 s timeout."

        assert stale_healthcheck_sentences(paragraph, _IMPLEMENTED_MODE) == ()

    def test_the_reader_keeps_a_backticked_path_inside_one_sentence(self) -> None:
        """A dot inside `.../test_boot.py` is not a sentence end; only a space after one is."""
        sentence = "The healthcheck mirrors `tests/integration/test_boot.py` and prints a plan."

        assert sentences(sentence) == (sentence,)

    def test_the_reader_folds_a_hard_wrapped_sentence_onto_one_line(self) -> None:
        """The wraps of the markdown paragraph are not part of the sentence a report quotes."""
        wrapped = "The healthcheck\nruns that same entry point. It prints\na plan."

        assert sentences(wrapped) == (
            "The healthcheck runs that same entry point.",
            "It prints a plan.",
        )
