"""U5 to U7 — the bounded, resumable, idempotent vector backfill (OP-179).

Contract: `docs/CONVENTIONS.md` §7 (admin processes are one-off scripts), the
database design's §17.2 (model swap step 3: "backfill: worker writes
``vectors.<newSpace>`` alongside ``vectors.<oldSpace>``") and §17.3
(``spaceKeys`` is the string list the backfill query reads, and
``{imageId, faceIndex}`` is the documented unique key).

The row effect is the specification, and each half of it fails on its own:

* the new vector path is written and the old one is **still there** (U6);
* ``spaceKeys`` gains the space and is never replaced, because a ``$set`` of the
  whole list would erase the spaces a promotion is holding open (U5, U6);
* one invocation touches at most ``limit`` rows, a cursor resumes after the last
  row scanned, and a second complete run finds nothing left to write (U5). The
  cursor is answered only when a further candidate exists beyond the batch, so
  the run reads one row past its bound to decide: a batch that exactly fills the
  bound and exhausts the set answers ``nextCursor: null`` rather than a cursor
  that would lead to an empty run;
* a mutating run needs ``--confirm``, and ``--dry-run`` prints the plan and
  writes nothing (U7).

Re-embedding itself is an injected seam: the command is about *what it writes to
the collection*, not about how a face crop becomes a vector, so the spec supplies
a deterministic re-embedder and asserts only the stored effect.
"""

from __future__ import annotations

import io
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import cast

import pytest
from bson import ObjectId
from factories import mongo as documents
from fakes.mongo_store import StoreDatabase, WriteRecord
from fixtures.log_records import records_for
from openpic_worker.admin.models import VectorBackfillArguments
from openpic_worker.admin.vector_backfill import run_vector_backfill
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.repositories.collections import IMAGE_FACES
from pydantic import ValidationError

pytestmark = pytest.mark.unit

#: The trace id every line the command emits must carry (conventions §6.3).
TRACE_ID = "trace-under-test"

#: The worker id the admin process mints for itself (conventions §6.3).
WORKER_ID = "admin-under-test"

#: The space every seeded row already carries, and its vector path (schema §17.3).
OLD_SPACE = "arcface_r100_512"

#: The space being backfilled: the one a promotion is holding in ``shadow``.
NEW_SPACE = "arcface_r50_512"

#: A third space a row already carries, so a replaced list loses it observably.
THIRD_SPACE = "arcface_r34_128"

#: The width of the recognition embedding the schema documents.
DIMENSIONS = 512

#: The number of face rows a bounded run is measured over.
ROW_COUNT = 100

#: The bound one invocation is given when the spec is about the row effect.
FULL_RUN = 100

#: The bound the bounded-run spec uses, so two batches never cover the set.
PARTIAL_RUN = 40

#: The re-embedding seam the command takes: one stored row in, one vector out.
ReembedFace = Callable[[Mapping[str, object]], Awaitable[Sequence[float]]]

#: The vector every re-embed answers; its values are not the property under test.
VECTOR = tuple(0.5 for _ in range(DIMENSIONS))

#: The vector a seeded row already holds for the old space.
OLD_VECTOR = tuple(0.25 for _ in range(DIMENSIONS))

#: The operators that would remove an entry from the space list (schema §17.2
#: step 6 is the operator's, after the hold period, never this run's).
REMOVAL_OPERATORS = ("$unset", "$pull", "$pullAll")


class DeterministicReembed:
    """A re-embedder that answers one fixed vector and records the rows it saw."""

    def __init__(self) -> None:
        """Start with an empty row log."""
        self.rows: list[Mapping[str, object]] = []

    async def __call__(self, row: Mapping[str, object]) -> Sequence[float]:
        """Answer the fixed vector for one stored face row.

        Args:
            row: The ``imageFaces`` document the backfill read.

        Returns:
            The vector the new space would have stored for that face.

        """
        self.rows.append(dict(row))
        return VECTOR


def _logger(sink: MemorySink) -> Logger:
    """Return a logger that records into ``sink`` with the process context.

    Args:
        sink: The recording sink a spec reads back.

    Returns:
        The port the command logs through.

    """
    return Logger(sink, "info", {"traceId": TRACE_ID, "workerId": WORKER_ID})


def _row_id(position: int) -> ObjectId:
    """Return the deterministic ``_id`` of the row at one position.

    Args:
        position: The row's position in the seeded set.

    Returns:
        The row's BSON identifier, so the seeded order is fixed and the expected
        ``_id``-ascending order is computable.

    """
    return ObjectId(documents.hex_id(f"backfill-face-{position:03d}"))


def _seed_rows(
    store: StoreDatabase, *, count: int = ROW_COUNT, space_key: str = OLD_SPACE
) -> tuple[ObjectId, ...]:
    """Seed ``count`` face rows that carry only the old space.

    Args:
        store: The store to seed.
        count: How many rows to write.
        space_key: The space every row already carries.

    Returns:
        The rows' identifiers in seeded order.

    """
    identifiers = tuple(_row_id(position) for position in range(count))
    store.seed(
        IMAGE_FACES,
        *[
            documents.build_image_face_document(
                _id=identifier,
                imageId=identifier,
                faceIndex=0,
                vectors={space_key: list(OLD_VECTOR)},
                spaceKeys=[space_key],
            )
            for identifier in identifiers
        ],
    )
    return identifiers


def _arguments(**overrides: object) -> VectorBackfillArguments:
    """Return the validated arguments of one mutating run.

    Args:
        **overrides: Argument fields to replace.

    Returns:
        The arguments, confirmed unless a spec overrides that.

    """
    return VectorBackfillArguments(
        space_key=NEW_SPACE,
        limit=cast("int", overrides.get("limit", FULL_RUN)),
        cursor=cast("str | None", overrides.get("cursor")),
        confirm=cast("bool", overrides.get("confirm", True)),
        dry_run=cast("bool", overrides.get("dry_run", False)),
    )


async def _run(
    store: StoreDatabase, arguments: VectorBackfillArguments
) -> tuple[int, dict[str, object] | None, MemorySink]:
    """Run the backfill once and answer its exit code, JSON and log sink.

    Args:
        store: The database the run writes through.
        arguments: The validated command arguments.

    Returns:
        The exit code, the parsed JSON report (``None`` when the run printed
        none) and the recording sink.

    """
    sink = MemorySink()
    out = io.StringIO()
    code = await run_vector_backfill(
        database=store,
        arguments=arguments,
        reembed=DeterministicReembed(),
        logger=_logger(sink),
        out=out,
    )
    lines = out.getvalue().splitlines()
    assert len(lines) <= 1, f"the command prints at most one JSON line, got {lines!r}"
    report = None if not lines else cast("dict[str, object]", json.loads(lines[0]))
    return code, report, sink


def _stored(store: StoreDatabase) -> dict[str, Mapping[str, object]]:
    """Return the stored face rows keyed by their identifier.

    Args:
        store: The store the run wrote through.

    Returns:
        The rows by ``str(_id)``.

    """
    return {str(document["_id"]): document for document in store.documents(IMAGE_FACES)}


def _operators(record: WriteRecord) -> dict[str, Mapping[str, object]]:
    """Return the update operators one recorded write carries.

    Args:
        record: One write the store applied.

    Returns:
        The operator name to its payload, for the mapping-shaped operators only.

    """
    return {
        str(operator): payload
        for operator, payload in record.update.items()
        if isinstance(payload, Mapping)
    }


def _removals(record: WriteRecord) -> list[tuple[str, object]]:
    """Return every operator on one write that would remove or replace the space list.

    Args:
        record: One write the store applied.

    Returns:
        The offending ``(operator, payload)`` pairs, empty when the write only adds.

    """
    operators = _operators(record)
    removals = [(name, operators[name]) for name in REMOVAL_OPERATORS if name in operators]
    assigned = operators.get("$set", {})
    replaced = [("$set spaceKeys", assigned["spaceKeys"])] if "spaceKeys" in assigned else []
    return [*removals, *replaced]


class TestTheBackfillAddsTheSpaceAlongsideTheOldOne:
    """U5 — the new path and the new space key, with the old ones intact."""

    async def test_every_seeded_row_gains_the_new_vector_and_the_new_space_key(self) -> None:
        """One hundred rows, one hundred new paths, and the old ones still stored."""
        store = StoreDatabase()
        identifiers = _seed_rows(store)

        code, report, _ = await _run(store, _arguments())

        assert code == 0, f"a completed run exits zero, got {code}: {report}"
        stored = _stored(store)
        assert len(stored) == ROW_COUNT
        for identifier in identifiers:
            row = stored[str(identifier)]
            vectors = cast("Mapping[str, object]", row["vectors"])
            assert list(cast("Sequence[float]", vectors[NEW_SPACE])) == list(VECTOR), (
                f"row {identifier} must carry the new space's vector"
            )
            assert list(cast("Sequence[float]", vectors[OLD_SPACE])) == list(OLD_VECTOR), (
                f"row {identifier} must keep the old space's vector unchanged"
            )
            assert list(cast("Sequence[str]", row["spaceKeys"])) == [OLD_SPACE, NEW_SPACE], (
                "the space list accumulates: the old space stays first and the new "
                f"space is appended, got {row['spaceKeys']} on row {identifier}"
            )

    async def test_a_row_that_already_carries_another_space_keeps_it(self) -> None:
        """The list is accumulated, not replaced: a second space a promotion holds stays."""
        store = StoreDatabase()
        identifier = _row_id(0)
        store.seed(
            IMAGE_FACES,
            documents.build_image_face_document(
                _id=identifier,
                imageId=identifier,
                faceIndex=0,
                vectors={OLD_SPACE: list(OLD_VECTOR), THIRD_SPACE: list(OLD_VECTOR)},
                spaceKeys=[OLD_SPACE, THIRD_SPACE],
            ),
        )

        await _run(store, _arguments())

        stored = _stored(store)
        assert list(cast("Sequence[str]", stored[str(identifier)]["spaceKeys"])) == [
            OLD_SPACE,
            THIRD_SPACE,
            NEW_SPACE,
        ], (
            "the backfill appends the space it fills; replacing the list would drop the "
            "space a promotion is already holding open"
        )

    async def test_the_row_identity_and_its_tenant_are_untouched(self) -> None:
        """A backfill adds a vector; it never rewrites the row's identity or tenant."""
        store = StoreDatabase()
        identifiers = _seed_rows(store)
        before = _stored(store)

        await _run(store, _arguments())

        after = _stored(store)
        for identifier in identifiers:
            key = str(identifier)
            for field in ("tenantId", "eventId", "imageId", "faceIndex", "bbox", "detScore"):
                assert after[key][field] == before[key][field], (
                    f"the backfill must not touch {field} on row {key}"
                )

    async def test_the_report_states_what_the_run_wrote(self) -> None:
        """The JSON says how many rows were scanned and written, and where to resume."""
        store = StoreDatabase()
        _seed_rows(store)

        _, report, _ = await _run(store, _arguments())

        assert report is not None
        assert set(report) == {"spaceKey", "scanned", "written", "nextCursor"}, (
            f"the run's report carries the documented keys, got {sorted(report)}"
        )
        assert report["spaceKey"] == NEW_SPACE
        assert report["scanned"] == ROW_COUNT
        assert report["written"] == ROW_COUNT
        assert report["nextCursor"] is None, (
            "a run that exhausted the candidate set answers no cursor"
        )

    async def test_it_logs_the_run_with_its_events_and_trace_id(self) -> None:
        """One started line and one done line, every line carrying the trace id."""
        store = StoreDatabase()
        _seed_rows(store)

        _, _, sink = await _run(store, _arguments())

        assert len(records_for(sink, "admin.backfill.started")) == 1, (
            f"one started line per run, got {[r.event for r in sink.records]}"
        )
        done = records_for(sink, "admin.backfill.done")
        assert len(done) == 1, f"one done line per run, got {[r.event for r in sink.records]}"
        assert done[0].model_dump().get("written") == ROW_COUNT, (
            f"the done line states the written count, got {done[0].model_dump()}"
        )
        assert {record.trace_id for record in sink.records} == {TRACE_ID}, (
            "every admin line carries the traceId (conventions §6.3)"
        )


class TestTheRunIsBoundedAndResumable:
    """U5 — a bound per invocation, and a cursor that resumes after the last row."""

    async def test_one_invocation_writes_at_most_the_limit(self) -> None:
        """Forty rows out of a hundred, and the rest untouched."""
        store = StoreDatabase()
        identifiers = _seed_rows(store)
        ordered = tuple(sorted(identifiers))

        code, report, _ = await _run(store, _arguments(limit=PARTIAL_RUN))

        assert code == 0
        assert report is not None
        assert report["written"] == PARTIAL_RUN
        assert report["nextCursor"] == str(ordered[PARTIAL_RUN - 1]), (
            "the cursor is the last row the bounded scan reached, in _id order, so the "
            f"next run resumes after it; got {report['nextCursor']} for {ordered[PARTIAL_RUN - 1]}"
        )
        stored = _stored(store)
        carrying = [
            identifier
            for identifier in identifiers
            if NEW_SPACE in cast("Sequence[str]", stored[str(identifier)]["spaceKeys"])
        ]
        assert len(carrying) == PARTIAL_RUN, (
            f"exactly the bounded batch is written, got {len(carrying)}"
        )

    async def test_a_cursor_resumes_where_the_previous_run_stopped(self) -> None:
        """Two batches of forty and one of twenty cover all hundred rows."""
        store = StoreDatabase()
        identifiers = _seed_rows(store)
        ordered = tuple(sorted(identifiers))

        _, first, _ = await _run(store, _arguments(limit=PARTIAL_RUN))
        assert first is not None
        _, second, _ = await _run(
            store, _arguments(limit=PARTIAL_RUN, cursor=cast("str", first["nextCursor"]))
        )
        assert second is not None
        assert second["written"] == PARTIAL_RUN
        assert second["nextCursor"] == str(ordered[2 * PARTIAL_RUN - 1])
        _, third, _ = await _run(
            store, _arguments(limit=PARTIAL_RUN, cursor=cast("str", second["nextCursor"]))
        )

        assert third is not None
        assert third["written"] == ROW_COUNT - 2 * PARTIAL_RUN
        assert third["nextCursor"] is None, "the last batch exhausts the candidate set"
        stored = _stored(store)
        assert all(
            NEW_SPACE in cast("Sequence[str]", stored[str(identifier)]["spaceKeys"])
            for identifier in identifiers
        ), "every row is backfilled after the three resumable runs"

    async def test_the_backfill_queries_the_index_the_schema_declares_for_it(self) -> None:
        """``{eventId, spaceKeys}`` is the backfill index (schema §17.3); the filter uses it."""
        store = StoreDatabase()
        _seed_rows(store, count=1)
        collection = store.get_collection(IMAGE_FACES)

        await _run(store, _arguments())

        filters = [dict(criteria) for criteria in collection.reads]
        assert any("spaceKeys" in criteria for criteria in filters), (
            "the candidate query is scoped by spaceKeys, which is why the schema "
            f"declares the backfill index; read filters were {filters}"
        )


class TestTheBackfillNeverRemovesTheOldSpace:
    """U6 — retirement is an operator action after the hold period, not a side effect."""

    async def test_no_write_unsets_or_replaces_the_space_list(self) -> None:
        """No ``$unset``, no ``$pull``, and no full ``spaceKeys`` assignment."""
        store = StoreDatabase()
        _seed_rows(store)

        await _run(store, _arguments())

        offenders = [offence for record in store.writes for offence in _removals(record)]
        assert offenders == [], (
            "the backfill adds the space with $addToSet and never removes or replaces "
            f"the list; it issued {len(offenders)} offending writes, first {offenders[:1]}"
        )

    async def test_no_index_is_dropped_or_created(self) -> None:
        """Dropping the old index is the post-hold-period operator step, not this run."""
        store = StoreDatabase()
        _seed_rows(store)

        await _run(store, _arguments())

        index_operations = [
            record.operation
            for record in store.writes
            if record.operation
            in {
                "create_index",
                "drop_index",
                "drop_indexes",
                "create_search_index",
                "drop_search_index",
            }
        ]
        assert index_operations == [], (
            f"the backfill writes vectors, never indexes; it issued {index_operations}"
        )

    async def test_the_old_vector_is_still_stored_on_every_row(self) -> None:
        """A promoted space keeps serving reads while the new one fills up."""
        store = StoreDatabase()
        identifiers = _seed_rows(store)

        await _run(store, _arguments())

        stored = _stored(store)
        for identifier in identifiers:
            vectors = cast("Mapping[str, object]", stored[str(identifier)]["vectors"])
            assert OLD_SPACE in vectors, (
                f"row {identifier} lost the old space's vector, which is a retirement"
            )


class TestACompletedRunIsIdempotent:
    """U5 — a second complete run finds nothing left to write."""

    async def test_a_second_run_writes_nothing(self) -> None:
        """Rerunning the command after it finished is a no-op, not a second write."""
        store = StoreDatabase()
        _seed_rows(store)
        await _run(store, _arguments())
        after_first = len(store.writes)

        code, report, _ = await _run(store, _arguments())

        assert code == 0
        assert report is not None
        assert report["written"] == 0, f"nothing is left to backfill, got {report}"
        assert len(store.writes) == after_first, (
            "the second run wrote again, so a rerun is not idempotent: "
            f"{len(store.writes) - after_first} extra writes"
        )

    async def test_a_second_run_leaves_one_entry_per_space(self) -> None:
        """``$addToSet`` keeps one entry per space however many runs happen."""
        store = StoreDatabase()
        identifiers = _seed_rows(store)

        await _run(store, _arguments())
        await _run(store, _arguments())

        stored = _stored(store)
        for identifier in identifiers:
            assert list(cast("Sequence[str]", stored[str(identifier)]["spaceKeys"])) == [
                OLD_SPACE,
                NEW_SPACE,
            ], f"row {identifier} duplicated a space key on the second run"


class TestTheMutatingCommandNeedsConfirmation:
    """U7 — a mutating run refuses without ``--confirm``, and a dry run never writes."""

    async def test_without_confirmation_the_run_refuses_and_writes_nothing(self) -> None:
        """The refusal is loud, and the collection is untouched."""
        store = StoreDatabase()
        _seed_rows(store)

        code, _, sink = await _run(store, _arguments(confirm=False))

        assert code == 1, f"an unconfirmed mutating run fails, got {code}"
        assert store.writes == [], (
            "an unconfirmed run must not write one row: "
            f"{[(w.collection, w.operation) for w in store.writes]}"
        )
        refused = records_for(sink, "admin.backfill.confirmation_required")
        assert len(refused) == 1, (
            f"one refusal line states why nothing ran, got {[r.event for r in sink.records]}"
        )
        assert refused[0].level == "error", (
            f"the refusal is an error, not a warning, got {refused[0].level}"
        )

    async def test_a_dry_run_prints_the_plan_and_writes_nothing(self) -> None:
        """The operator can see the blast radius before confirming it."""
        store = StoreDatabase()
        _seed_rows(store)

        code, report, _ = await _run(store, _arguments(confirm=False, dry_run=True))

        assert code == 0, f"a dry run succeeds, got {code}"
        assert report is not None
        assert report["scanned"] == ROW_COUNT, (
            f"the plan states how many rows the run would touch, got {report}"
        )
        assert report["written"] == 0, f"a dry run writes nothing, got {report}"
        written = [(write.collection, write.operation) for write in store.writes]
        assert store.writes == [], f"a dry run wrote to the collection: {written}"

    async def test_a_dry_run_wins_over_a_confirmation(self) -> None:
        """Confirmation never turns a dry run into a write."""
        store = StoreDatabase()
        _seed_rows(store)

        code, report, _ = await _run(store, _arguments(confirm=True, dry_run=True))

        assert code == 0
        assert report is not None
        assert report["written"] == 0
        assert store.writes == [], "the dry-run flag is the last word on writing"


class TestTheArgumentsAreValidated:
    """U10 — a bound and an identifier are contract values, not free strings."""

    @pytest.mark.parametrize(
        ("limit", "expected_loc"),
        [
            pytest.param(0, ("limit",), id="zero"),
            pytest.param(1001, ("limit",), id="above-the-maximum"),
        ],
    )
    def test_a_bound_outside_the_documented_range_is_refused(
        self, limit: int, expected_loc: tuple[str, ...]
    ) -> None:
        """The per-invocation bound is 1..1000, so a run can never be unbounded."""
        with pytest.raises(ValidationError) as excinfo:
            _arguments(limit=limit)

        assert expected_loc in {tuple(error["loc"]) for error in excinfo.value.errors()}, (
            f"the bound is refused with its field named, got {excinfo.value.errors()}"
        )

    def test_the_bound_defaults_to_one_hundred(self) -> None:
        """An operator who passes no bound gets the documented default."""
        arguments = VectorBackfillArguments(space_key=NEW_SPACE, confirm=True)

        assert arguments.limit == 100

    def test_a_cursor_that_is_not_an_object_id_is_refused(self) -> None:
        """A resume point is a stored row's identifier."""
        with pytest.raises(ValidationError) as excinfo:
            _arguments(cursor="not-an-object-id")

        assert [tuple(error["loc"]) for error in excinfo.value.errors()] == [("cursor",)]
