"""U4 — the space coverage report, and the arithmetic the promotion guard shares.

Contract: `docs/CONVENTIONS.md` §7 (admin processes are one-off scripts) and the
database design's §17.3 (``imageFaces.spaceKeys`` is what a backfill query reads)
with §21. The percentage is the promotion gate's own number: the webapp's
``backfillCoveragePercent`` rounds half-up to two decimals, answers ``100`` for an
empty collection, and promotes at ``>= 99.9`` (`openpic-webapp ADR-1015`,
contract §9.6). The worker needs the same function so the report an operator reads
before a promotion and the refusal the gate answers can never disagree.

Two behaviours are pinned separately on purpose:

* the arithmetic is one pure function, so every rounding boundary is a row;
* the report's counts come from the collection, so the fake is seeded with rows
  that carry the space and rows that do not, and the report is compared with the
  arithmetic over the same two counts.
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, cast

import pytest
from bson import ObjectId
from factories import mongo as documents
from fakes.mongo_store import StoreDatabase
from fixtures.log_records import records_for
from openpic_worker.admin.coverage import (
    PROMOTION_COVERAGE_THRESHOLD_PERCENT,
    backfill_coverage_percent,
    meets_promotion_coverage,
)
from openpic_worker.admin.models import SpaceCoverageArguments
from openpic_worker.admin.space_coverage import run_space_coverage
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.repositories.collections import IMAGE_FACES
from pydantic import ValidationError

if TYPE_CHECKING:
    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: The trace id every line the command emits must carry (conventions §6.3).
TRACE_ID = "trace-under-test"

#: The worker id the admin process mints for itself (conventions §6.3).
WORKER_ID = "admin-under-test"

#: The embedding space the report is about.
SPACE_KEY = "arcface_r100_512"

#: The event the scoped rows belong to.
EVENT_ID = documents.EVENT_ID


def _logger(sink: MemorySink) -> Logger:
    """Return a logger that records into ``sink`` with the process context.

    Args:
        sink: The recording sink a spec reads back.

    Returns:
        The port the command logs through.

    """
    return Logger(sink, "info", {"traceId": TRACE_ID, "workerId": WORKER_ID})


def _seed_faces(
    store: StoreDatabase,
    *,
    total: int,
    covered: int,
    event_id: str = EVENT_ID,
    space_key: str = SPACE_KEY,
) -> None:
    """Seed ``total`` face rows of which ``covered`` carry the space.

    Args:
        store: The store to seed.
        total: How many ``imageFaces`` documents to write.
        covered: How many of them carry the embedding space.
        event_id: The 24-hex event every row belongs to.
        space_key: The embedding space the covered rows carry.

    """
    store.seed(
        IMAGE_FACES,
        *[
            documents.build_image_face_document(
                _id=ObjectId(documents.hex_id(f"coverage-face-{position}")),
                eventId=ObjectId(event_id),
                spaceKeys=[space_key] if position < covered else [],
                vectors={space_key: [0.1] * 8} if position < covered else {},
            )
            for position in range(total)
        ],
    )


async def _run(
    store: StoreDatabase, arguments: SpaceCoverageArguments
) -> tuple[int, dict[str, object], MemorySink]:
    """Run the report once and answer its exit code, JSON and log sink.

    Args:
        store: The database the counts run on.
        arguments: The validated command arguments.

    Returns:
        The exit code, the parsed JSON report and the recording sink.

    """
    sink = MemorySink()
    out = io.StringIO()
    code = await run_space_coverage(
        database=store, arguments=arguments, logger=_logger(sink), out=out
    )
    lines = out.getvalue().splitlines()
    assert len(lines) == 1, f"the command prints one JSON line, got {lines!r}"
    return code, cast("dict[str, object]", json.loads(lines[0])), sink


class TestTheCoverageArithmeticIsThePromotionGuard:
    """U4 — one percentage, computed as the webapp's guard computes it."""

    @pytest.mark.parametrize(
        ("covered", "total", "expected"),
        [
            pytest.param(999, 1000, 99.9, id="exactly-the-threshold"),
            pytest.param(998, 1000, 99.8, id="one-row-short"),
            pytest.param(0, 0, 100.0, id="empty-collection-is-fully-covered"),
            pytest.param(5, 10, 50.0, id="half"),
            pytest.param(1, 3, 33.33, id="rounded-down"),
            pytest.param(2, 3, 66.67, id="rounded-up"),
            pytest.param(19997, 20000, 99.99, id="half-up-not-bankers"),
        ],
    )
    def test_the_percentage_rounds_half_up_to_two_decimals(
        self, covered: int, total: int, expected: float
    ) -> None:
        """The guard's rounding is half-up, and an empty collection answers 100."""
        assert backfill_coverage_percent(covered, total) == expected


class TestThePromotionBoundaryIsInclusive:
    """U4 — exactly 99.9 % promotes; 99.89 % does not."""

    def test_the_threshold_is_the_contracts_99_9(self) -> None:
        """The threshold is one value, and it is the one §9.6 names."""
        assert PROMOTION_COVERAGE_THRESHOLD_PERCENT == 99.9

    @pytest.mark.parametrize(
        ("percent", "expected"),
        [
            pytest.param(99.9, True, id="at-the-threshold"),
            pytest.param(99.89, False, id="just-below"),
            pytest.param(100.0, True, id="fully-covered"),
            pytest.param(0.0, False, id="not-started"),
        ],
    )
    def test_the_comparison_is_inclusive(self, percent: float, expected: bool) -> None:
        """A value equal to the threshold promotes; one hundredth below does not."""
        assert meets_promotion_coverage(percent) is expected

    def test_the_boundary_of_the_computed_percentage_promotes(self) -> None:
        """The measured percentage at the boundary is the one the guard accepts."""
        percent = backfill_coverage_percent(999, 1000)

        assert percent == 99.9
        assert meets_promotion_coverage(percent) is True
        assert meets_promotion_coverage(backfill_coverage_percent(998, 1000)) is False


class TestTheReportCountsTheRowsThatCarryTheSpace:
    """U4 — covered over total, over the whole collection."""

    async def test_the_report_is_the_arithmetic_over_the_two_counts(self) -> None:
        """Covered rows over every face row, as a percentage."""
        store = StoreDatabase()
        _seed_faces(store, total=1000, covered=999)

        code, report, _ = await _run(store, SpaceCoverageArguments(space_key=SPACE_KEY))

        assert code == 0, f"a coverage report succeeds whatever the percentage: {report}"
        assert report["spaceKey"] == SPACE_KEY
        assert report["covered"] == 999
        assert report["total"] == 1000
        assert report["coveragePercent"] == backfill_coverage_percent(999, 1000)
        assert report["required"] == PROMOTION_COVERAGE_THRESHOLD_PERCENT
        assert report["meetsPromotionCoverage"] is True

    async def test_a_below_threshold_report_still_exits_zero(self) -> None:
        """The report measures; the promotion gate refuses. The report is not the gate."""
        store = StoreDatabase()
        _seed_faces(store, total=1000, covered=998)

        code, report, _ = await _run(store, SpaceCoverageArguments(space_key=SPACE_KEY))

        assert code == 0, f"a measurement is not a failure, got {code}: {report}"
        assert report["coveragePercent"] == 99.8
        assert report["meetsPromotionCoverage"] is False

    async def test_an_empty_collection_reports_full_coverage(self) -> None:
        """Nothing is left to backfill, so an empty platform is not reported as 0 %."""
        store = StoreDatabase()

        code, report, _ = await _run(store, SpaceCoverageArguments(space_key=SPACE_KEY))

        assert code == 0
        assert report["total"] == 0
        assert report["coveragePercent"] == 100.0
        assert report["meetsPromotionCoverage"] is True

    async def test_an_event_scope_counts_only_that_events_rows(self) -> None:
        """A per-event answer scopes both counts to the event and keeps the arithmetic."""
        store = StoreDatabase()
        _seed_faces(store, total=10, covered=10, event_id=EVENT_ID)
        _seed_faces(store, total=10, covered=0, event_id=documents.hex_id("other-event"))

        _, report, _ = await _run(
            store, SpaceCoverageArguments(space_key=SPACE_KEY, event_id=EVENT_ID)
        )

        assert report["covered"] == 10
        assert report["total"] == 10
        assert report["coveragePercent"] == 100.0

    async def test_it_logs_one_done_line_with_the_measured_percentage(self) -> None:
        """One info line states the outcome, and every line carries the trace id."""
        store = StoreDatabase()
        _seed_faces(store, total=1000, covered=999)

        _, _, sink = await _run(store, SpaceCoverageArguments(space_key=SPACE_KEY))

        done: list[LogRecord] = records_for(sink, "admin.space_coverage.done")
        assert len(done) == 1, f"one done line per run, got {[r.event for r in sink.records]}"
        assert done[0].level == "info"
        assert done[0].model_dump().get("coveragePercent") == 99.9, (
            f"the done line states the measured percentage, got {done[0].model_dump()}"
        )
        assert {record.trace_id for record in sink.records} == {TRACE_ID}, (
            "every admin line carries the traceId (conventions §6.3)"
        )


class TestTheArgumentsAreValidated:
    """U10 — the command's arguments are contract values, not free strings."""

    def test_a_space_that_is_not_a_snake_key_is_refused(self) -> None:
        """A space key is the ``SpaceKey`` the whole worker uses."""
        with pytest.raises(ValidationError) as excinfo:
            SpaceCoverageArguments(space_key="Not A Space")

        assert [tuple(error["loc"]) for error in excinfo.value.errors()] == [("space_key",)]

    def test_an_event_that_is_not_an_object_id_is_refused(self) -> None:
        """An event id is 24 lowercase hexadecimal characters."""
        with pytest.raises(ValidationError) as excinfo:
            SpaceCoverageArguments(space_key=SPACE_KEY, event_id="not-an-object-id")

        assert [tuple(error["loc"]) for error in excinfo.value.errors()] == [("event_id",)]

    def test_the_event_scope_defaults_to_every_event(self) -> None:
        """An operator who names no event gets the platform-wide answer."""
        arguments = SpaceCoverageArguments(space_key=SPACE_KEY)

        assert arguments.event_id is None
