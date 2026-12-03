"""U5 and U6 — the local outcome mapper, a mirror of the server's own reducer.

Contract: `docs/API Contract.md` §10.3.3 (the taxonomy table: ``done`` is
terminal and zero faces is still ``done``; a retryable failure returns the item to
``queued`` while ``attempts < maxAttempts`` and lands on ``failed`` at the budget;
a non-retryable failure is ``failed`` immediately) and §10.3.1's watermark rule
(the selfie arm carries the run's **own** start instant), plus
`docs/CONVENTIONS.md` §1.3 (the report route decides the stored status) and §3
(no wall clock inside a pure mapper).

The shipped control plane reduces a report item with one pure function
(``openpic-webapp`` ``apps/web/src/server/internal/worker-report.ts``). The worker
needs the same verdict locally, for two reasons: it must know what to log and
whether anything more will happen to the item, and a divergence between the two
reducers would make the worker's own state disagree with the row the server
writes. So the mapping is pinned here against the same table.

The module under test is ``openpic_worker.pipeline.outcome``. The contract it
pins:

- ``ItemResult`` is one pipeline verdict before it crosses the boundary: ``kind``
  (``event_image | selfie``), ``id``, and the stage's own facts — ``code:
  ErrorCode | None``, ``message: str``, ``retryable: bool``, ``face_count``,
  ``duration_ms``, ``model_keys``, ``quality``, ``liveness``, ``matches_created``
  and ``match_run_started_at``. ``code is None`` means the stage produced a
  verdict rather than a failure.
- ``PipelineStatus`` is the reducer's own vocabulary: ``done``, ``failed``,
  ``skipped``, ``queued``.
- ``ItemOutcome(item, status, retry)`` is the decision: the ``ReportItem`` to
  send, the status the server will store, and whether the server will re-queue.
- ``reduce_result(result, *, attempts, max_attempts) -> ItemOutcome`` is a pure
  function and mirrors ``reduceReportItem`` exactly: ``no_faces_detected`` is
  ``done`` with ``faceCount: 0`` and no error object; ``liveness_failed`` is
  terminal even when the stage marks it retryable, on the wire as well as
  locally; a retryable failure with budget left is ``queued`` and is left to the
  sweep, because the worker never re-enqueues an item itself.
- The module imports no adapter, no port, no transport and no event loop, and
  takes no clock: ``matchRunStartedAt`` is copied from the result, so it is the
  run's start instant and never the report instant.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

import pytest
from factories import (
    build_selfie_report_liveness,
    build_selfie_report_quality,
)
from fixtures.api_values import FIXED_INSTANT
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.report import (
    EventImageReportItem,
    ReportOutcome,
    SelfieReportItem,
)
from openpic_worker.pipeline.outcome import (
    ItemResult,
    PipelineStatus,
    reduce_result,
)

pytestmark = pytest.mark.unit

#: Two work-item ids the mapper copies onto the item it builds.
ITEM_ONE = "6704aa000000000000000201"
ITEM_TWO = "6704aa000000000000000202"

#: The instant the run started, seven seconds before the fixed clock's report
#: instant; the mapper must carry this value and never the clock's.
RUN_STARTED_AT = datetime(2026, 9, 25, 9, 11, 53, tzinfo=UTC)

#: The exact wire spelling of ``RUN_STARTED_AT`` (contract §4: RFC 3339, ms, ``Z``).
RUN_STARTED_AT_WIRE = "2026-09-25T09:11:53.000Z"

#: The attempt accounting a healthy lease carries; every row overrides what it needs.
ATTEMPT_ONE = 1
MAX_ATTEMPTS = 5

#: The module whose purity is pinned: the mapper owns no I/O seam at all.
OUTCOME_MODULE = Path("src/openpic_worker/pipeline/outcome.py")

#: The imports a pure mapper may not carry, as module prefixes.
FORBIDDEN_MODULE_PREFIXES = (
    "asyncio",
    "httpx",
    "openpic_worker.adapters",
    "openpic_worker.ports",
)


def _image_result(
    *,
    item_id: str = ITEM_ONE,
    code: ErrorCode | None = None,
    retryable: bool = False,
    face_count: int | None = None,
) -> ItemResult:
    """Build one ``event_image`` verdict.

    Args:
        item_id: The work-item id the result answers.
        code: The taxonomy code the stage concluded, or ``None`` for a verdict.
        retryable: The stage's own retry classification.
        face_count: How many faces the detection stage found.

    Returns:
        The validated result.

    """
    return ItemResult(
        kind="event_image",
        id=item_id,
        code=code,
        retryable=retryable,
        face_count=face_count,
    )


def _selfie_result(
    *,
    item_id: str = ITEM_TWO,
    code: ErrorCode | None = None,
    retryable: bool = False,
) -> ItemResult:
    """Build one ``selfie`` verdict carrying every fact the matching arm produces.

    Args:
        item_id: The work-item id the result answers.
        code: The taxonomy code the stage concluded, or ``None`` for a verdict.
        retryable: The stage's own retry classification.

    Returns:
        The validated result.

    """
    return ItemResult(
        kind="selfie",
        id=item_id,
        code=code,
        retryable=retryable,
        quality=build_selfie_report_quality(face_count=1, accepted=True),
        liveness=build_selfie_report_liveness(passed=True, score=0.91),
        matches_created=38,
        match_run_started_at=RUN_STARTED_AT,
        duration_ms=2100,
    )


def _imported_modules(tree: ast.Module) -> set[str]:
    """Return every module a parsed module imports.

    Args:
        tree: The parsed module.

    Returns:
        The imported module names, ``from`` imports included.

    """
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def _io_imports(modules: set[str]) -> list[str]:
    """Return the imports that would give the mapper an I/O seam.

    Args:
        modules: The imported module names.

    Returns:
        The offending imports, sorted, so a failure message is stable.

    """
    return sorted(
        module
        for module in modules
        if any(
            module == prefix or module.startswith(f"{prefix}.")
            for prefix in FORBIDDEN_MODULE_PREFIXES
        )
    )


class TestOutcomeMapping:
    """U5 — the local verdict mirrors the server reducer, row for row.

    The server's table is the authority: ``done`` and ``skipped`` are terminal,
    zero faces is a ``done`` result, ``liveness_failed`` is terminal whatever the
    worker says, and a retryable failure is re-queued by the server's sweep rather
    than by the worker.
    """

    def test_a_clean_result_is_done_and_never_retried(self) -> None:
        """No code means the stage produced a verdict, so the item is done."""
        outcome = reduce_result(_image_result(face_count=3), attempts=0, max_attempts=MAX_ATTEMPTS)

        assert outcome.status is PipelineStatus.done
        assert outcome.retry is False
        assert outcome.item.outcome is ReportOutcome.done

    def test_zero_faces_is_done_with_a_zero_face_count(self) -> None:
        """``no_faces_detected`` is a valid result, not a failure (contract §10.3.3)."""
        outcome = reduce_result(
            _image_result(code=ErrorCode.no_faces_detected),
            attempts=0,
            max_attempts=MAX_ATTEMPTS,
        )

        item = outcome.item
        assert isinstance(item, EventImageReportItem)
        assert outcome.status is PipelineStatus.done
        assert outcome.retry is False
        assert item.outcome is ReportOutcome.done
        assert item.face_count == 0
        assert item.error is None

    def test_liveness_failure_is_terminal_even_when_marked_retryable(self) -> None:
        """A liveness verdict is a property of the photograph, not of the run."""
        outcome = reduce_result(
            _selfie_result(code=ErrorCode.liveness_failed, retryable=True),
            attempts=1,
            max_attempts=MAX_ATTEMPTS,
        )

        item = outcome.item
        assert isinstance(item, SelfieReportItem)
        assert outcome.status is PipelineStatus.failed
        assert outcome.retry is False
        assert item.outcome is ReportOutcome.failed
        assert item.error is not None
        assert item.error.code is ErrorCode.liveness_failed
        assert item.error.retryable is False, (
            "the wire must not claim a retry for a terminal code, even when the stage reported one"
        )

    def test_a_retryable_failure_with_budget_left_is_left_to_the_sweep(self) -> None:
        """The server re-queues it; the worker re-enqueues nothing itself."""
        outcome = reduce_result(
            _image_result(code=ErrorCode.download_failed, retryable=True),
            attempts=ATTEMPT_ONE,
            max_attempts=MAX_ATTEMPTS,
        )

        item = outcome.item
        assert isinstance(item, EventImageReportItem)
        assert outcome.status is PipelineStatus.queued
        assert outcome.retry is True
        assert item.outcome is ReportOutcome.failed
        assert item.error is not None
        assert item.error.code is ErrorCode.download_failed
        assert item.error.retryable is True

    def test_a_retryable_failure_at_the_budget_is_failed(self) -> None:
        """At the attempt ceiling the item is terminal, whatever its code says."""
        outcome = reduce_result(
            _image_result(code=ErrorCode.download_failed, retryable=True),
            attempts=MAX_ATTEMPTS,
            max_attempts=MAX_ATTEMPTS,
        )

        assert outcome.status is PipelineStatus.failed
        assert outcome.retry is False

    def test_a_non_retryable_failure_is_failed_on_the_first_attempt(self) -> None:
        """A terminal code never waits for the attempt budget to run out."""
        outcome = reduce_result(
            _image_result(code=ErrorCode.corrupt_image),
            attempts=0,
            max_attempts=MAX_ATTEMPTS,
        )

        item = outcome.item
        assert isinstance(item, EventImageReportItem)
        assert outcome.status is PipelineStatus.failed
        assert outcome.retry is False
        assert item.error is not None
        assert item.error.code is ErrorCode.corrupt_image

    def test_the_verdict_carries_the_work_item_it_answers(self) -> None:
        """The item keeps the id and kind of the result, so the report cannot drift."""
        outcome = reduce_result(_selfie_result(), attempts=0, max_attempts=MAX_ATTEMPTS)

        assert outcome.item.id == ITEM_TWO
        assert isinstance(outcome.item, SelfieReportItem)

    def test_the_mapper_holds_no_io_seam(self) -> None:
        """A pure mapper cannot re-enqueue, write, or read a clock."""
        assert OUTCOME_MODULE.is_file(), (
            f"{OUTCOME_MODULE} does not exist: the outcome mapper is the module this spec pins"
        )
        tree = ast.parse(OUTCOME_MODULE.read_text(encoding="utf-8"))

        offenders = _io_imports(_imported_modules(tree))

        assert offenders == [], (
            "the outcome mapper must stay a pure function of its inputs; these imports "
            f"would give it an I/O seam: {offenders}"
        )


class TestRunInstant:
    """U6 — the selfie arm carries the run's start instant, never the report instant.

    The sweep advances its watermark before it enqueues (§11.1 Q2b), so the run
    start is the only instant that makes a later incremental query overlap the
    run's own trigger. A mapper that read the clock at report time would move the
    watermark past faces it has not scored.
    """

    def test_the_selfie_item_carries_the_run_start_instant(self) -> None:
        """The value is copied from the result, second for second."""
        outcome = reduce_result(_selfie_result(), attempts=0, max_attempts=MAX_ATTEMPTS)

        item = outcome.item
        assert isinstance(item, SelfieReportItem)
        assert item.match_run_started_at == RUN_STARTED_AT
        assert item.match_run_started_at != FIXED_INSTANT, (
            "the run start instant is captured before the query, so it is never the "
            "instant the report is sent"
        )

    def test_the_selfie_item_serialises_the_run_start_as_rfc_3339_utc(self) -> None:
        """The wire spelling is the contract's, so the server parses one instant shape."""
        outcome = reduce_result(_selfie_result(), attempts=0, max_attempts=MAX_ATTEMPTS)

        dumped = outcome.item.model_dump(mode="json", by_alias=True)

        assert dumped["matchRunStartedAt"] == RUN_STARTED_AT_WIRE
