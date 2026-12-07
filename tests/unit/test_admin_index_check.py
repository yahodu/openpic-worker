"""U1 to U3 — the read-only index check and its drift report (OP-179).

Contract: `docs/CONVENTIONS.md` §7 ("admin processes (index check, model
backfill, coverage report) are one-off ``python -m openpic_worker.admin.<name>``
scripts. They never run at boot") and the database design's §17.3 (the
``imageFaces`` regular index set, plus one Atlas vector index per embedding space)
with §21's index summary.

The command is specified through its two seams: the driver-shaped database the
reads go through, and the ``faceModels`` documents that declare one vector index
per space. A spec seeds the fake with the driver documents a real cluster answers,
so the comparison under test is the one an operator runs, and every write of any
kind lands in the fake's write log. That log is what pins U2: the check may not
create, repair or drop an index, and it may not write a document.
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, Any, cast

import pytest
from factories import mongo as documents
from fakes.mongo_store import StoreDatabase
from fixtures.log_records import records_for
from openpic_worker.admin.index_check import DECLARED_REGULAR_INDEXES, run_index_check
from openpic_worker.admin.models import IndexSpec
from openpic_worker.contracts.work_items import FaceModelDoc
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.repositories.collections import IMAGE_FACES
from pymongo.errors import OperationFailure

if TYPE_CHECKING:
    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: The trace id every line the command emits must carry (conventions §6.3).
TRACE_ID = "trace-under-test"

#: The worker id the admin process mints for itself (conventions §6.3).
WORKER_ID = "admin-under-test"

#: The four regular indexes schema §17.3 declares on ``imageFaces``, in order.
#: A name is the one MongoDB generates from the keys, so the declaration may be
#: compared with a live catalogue by name.
SCHEMA_REGULAR_INDEXES: tuple[tuple[str, tuple[tuple[str, int], ...], bool], ...] = (
    ("imageId_1_faceIndex_1", (("imageId", 1), ("faceIndex", 1)), True),
    ("eventId_1_createdAt_1", (("eventId", 1), ("createdAt", 1)), False),
    ("tenantId_1_eventId_1", (("tenantId", 1), ("eventId", 1)), False),
    ("eventId_1_spaceKeys_1", (("eventId", 1), ("spaceKeys", 1)), False),
)

#: The ``_id_`` index every real collection carries and no declaration lists.
PRIMARY_KEY_INDEX = ("_id_", (("_id", 1),), False)

#: The non-Atlas refusal the driver reports for an unknown aggregation stage;
#: ``mongod`` rejects ``$listSearchIndexes`` with code 40324.
UNSUPPORTED_STAGE_CODE = 40324

#: The message a non-Atlas deployment answers, spelled as mongod spells it.
UNSUPPORTED_STAGE_MESSAGE = "Unrecognized pipeline stage name: '$listSearchIndexes'"


def _logger(sink: MemorySink) -> Logger:
    """Return a logger that records into ``sink`` with the process context.

    Args:
        sink: The recording sink a spec reads back.

    Returns:
        The port the command logs through.

    """
    return Logger(sink, "info", {"traceId": TRACE_ID, "workerId": WORKER_ID})


def _face_model(**overrides: object) -> FaceModelDoc:
    """Return the recognition model document that declares one vector index.

    Args:
        **overrides: Model fields to replace, e.g. ``spaceKey``.

    Returns:
        The validated ``faceModels`` document (schema §17.2).

    """
    return FaceModelDoc.model_validate(documents.build_face_model_document(**overrides))


def _index_documents(
    *declared: tuple[str, tuple[tuple[str, int], ...], bool],
) -> tuple[dict[str, Any], ...]:
    """Return the driver's index documents for one declaration set.

    Args:
        *declared: ``(name, keys, unique)`` triples.

    Returns:
        One ``listIndexes`` document per declaration, ``_id_`` first.

    """
    return tuple(
        documents.build_index_document(name, keys, unique=unique) for name, keys, unique in declared
    )


def _clean_store() -> StoreDatabase:
    """Return a store whose ``imageFaces`` catalogue is exactly the declaration.

    Returns:
        The seeded store, with the ``_id_`` index a real cluster always reports.

    """
    store = StoreDatabase()
    store.get_collection(IMAGE_FACES).seed_indexes(
        *_index_documents(PRIMARY_KEY_INDEX, *SCHEMA_REGULAR_INDEXES)
    )
    return store


def _seed_search_index(store: StoreDatabase, model: FaceModelDoc) -> None:
    """Seed the Atlas search index one model declares.

    Args:
        store: The store to seed.
        model: The model whose ``vectorIndexName`` the index carries.

    """
    store.get_collection(IMAGE_FACES).seed_search_indexes(
        documents.build_search_index_document(model.vector_index_name, path=model.vector_path)
    )


async def _run(
    store: StoreDatabase, *models: FaceModelDoc
) -> tuple[int, dict[str, object], MemorySink]:
    """Run the command once and answer its exit code, report and log sink.

    Args:
        store: The database the reads go through.
        *models: The declared model documents.

    Returns:
        The exit code, the parsed JSON report and the recording sink.

    """
    sink = MemorySink()
    out = io.StringIO()
    code = await run_index_check(
        database=store, face_models=list(models), logger=_logger(sink), out=out
    )
    lines = out.getvalue().splitlines()
    assert len(lines) == 1, f"the command prints one JSON line, got {lines!r}"
    report = cast("dict[str, object]", json.loads(lines[0]))
    return code, report, sink


class TestTheDeclaredIndexSpecificationIsTheSchema:
    """U1 — the declaration the check compares against is the schema's index set."""

    def test_the_declared_regular_indexes_are_the_schema_set(self) -> None:
        """Four index specs, in schema order, with their unique flags."""
        declared = tuple((spec.name, spec.keys, spec.unique) for spec in DECLARED_REGULAR_INDEXES)

        assert declared == SCHEMA_REGULAR_INDEXES, (
            "the check must compare against exactly the indexes schema §17.3 "
            f"declares on imageFaces, got {declared}"
        )

    def test_an_index_specification_defaults_to_not_unique(self) -> None:
        """A spec that says nothing about uniqueness declares a plain index."""
        spec = IndexSpec(name="eventId_1_createdAt_1", keys=(("eventId", 1), ("createdAt", 1)))

        assert spec.unique is False
        assert spec.model_dump() == {
            "name": "eventId_1_createdAt_1",
            "keys": (("eventId", 1), ("createdAt", 1)),
            "unique": False,
        }


class TestACleanClusterReportsOk:
    """U1 — a cluster that matches the declaration answers ok, and exits zero."""

    async def test_the_report_is_ok_and_counts_every_compared_index(self) -> None:
        """Four regular indexes and one vector index are compared, none drifts."""
        store = _clean_store()
        model = _face_model()
        _seed_search_index(store, model)

        code, report, _ = await _run(store, model)

        assert code == 0, f"a clean cluster exits zero, got {code}: {report}"
        assert report["ok"] is True
        assert report["checked"] == 5, (
            f"four regular indexes and one vector index are checked, got {report}"
        )
        assert report["missing"] == []
        assert report["mismatched"] == []
        assert report["unsupported"] == []

    async def test_the_report_carries_exactly_the_documented_keys(self) -> None:
        """The JSON shape is the contract: ok, checked, missing, mismatched, unsupported."""
        store = _clean_store()
        model = _face_model()
        _seed_search_index(store, model)

        _, report, _ = await _run(store, model)

        assert set(report) == {"ok", "checked", "missing", "mismatched", "unsupported"}, (
            f"the report's keys are the documented ones, got {sorted(report)}"
        )

    async def test_it_logs_one_done_line_with_the_verified_count(self) -> None:
        """One info line names the outcome, and every line carries the trace id."""
        store = _clean_store()
        model = _face_model()
        _seed_search_index(store, model)
        sink = MemorySink()

        await run_index_check(
            database=store,
            face_models=[model],
            logger=_logger(sink),
            out=io.StringIO(),
        )

        done: list[LogRecord] = records_for(sink, "admin.index_check.done")
        assert len(done) == 1, f"one done line per run, got {[r.event for r in sink.records]}"
        assert done[0].level == "info"
        assert done[0].model_dump().get("checked") == 5, (
            "the done line carries the number of indexes the run compared, "
            f"got {done[0].model_dump()}"
        )
        assert {record.trace_id for record in sink.records} == {TRACE_ID}, (
            "every admin line carries the traceId, so the run is correlatable (conventions §6.3)"
        )


class TestDriftIsReportedPerIndex:
    """U1 — each drifted index is named, and the run exits non-zero."""

    async def test_a_missing_regular_index_is_named_and_the_exit_code_is_one(self) -> None:
        """The backfill index is absent from the live cluster."""
        store = StoreDatabase()
        store.get_collection(IMAGE_FACES).seed_indexes(
            *_index_documents(
                PRIMARY_KEY_INDEX,
                *SCHEMA_REGULAR_INDEXES[:3],
            )
        )
        model = _face_model()
        _seed_search_index(store, model)

        code, report, _ = await _run(store, model)

        assert code == 1, f"drift exits one, got {code}: {report}"
        assert report["ok"] is False
        assert report["missing"] == ["eventId_1_spaceKeys_1"], (
            f"the absent index is named by its own index name, got {report['missing']}"
        )
        assert report["mismatched"] == []

    async def test_a_unique_index_without_the_unique_flag_is_mismatched(self) -> None:
        """A live index with the declared name but the wrong option is drift."""
        store = StoreDatabase()
        store.get_collection(IMAGE_FACES).seed_indexes(
            *_index_documents(
                PRIMARY_KEY_INDEX,
                ("imageId_1_faceIndex_1", (("imageId", 1), ("faceIndex", 1)), False),
                *SCHEMA_REGULAR_INDEXES[1:],
            )
        )
        model = _face_model()
        _seed_search_index(store, model)

        code, report, _ = await _run(store, model)

        assert code == 1, f"drift exits one, got {code}: {report}"
        assert report["mismatched"] == ["imageId_1_faceIndex_1"], (
            f"the index whose options drifted is named, got {report['mismatched']}"
        )
        assert report["missing"] == []

    async def test_a_missing_vector_index_is_named_and_the_exit_code_is_one(self) -> None:
        """Dropping a promoted space's vector index is the drift this check exists for."""
        store = _clean_store()
        model = _face_model()

        code, report, _ = await _run(store, model)

        assert code == 1, f"drift exits one, got {code}: {report}"
        assert report["missing"] == [model.vector_index_name], (
            f"the missing vector index is named, got {report['missing']}"
        )

    async def test_a_vector_index_with_the_wrong_dimensions_is_mismatched(self) -> None:
        """A rebuilt index with another width silently degrades every search."""
        store = _clean_store()
        model = _face_model()
        store.get_collection(IMAGE_FACES).seed_search_indexes(
            documents.build_search_index_document(
                model.vector_index_name, path=model.vector_path, dimensions=128
            )
        )

        code, report, _ = await _run(store, model)

        assert code == 1, f"drift exits one, got {code}: {report}"
        assert report["mismatched"] == [model.vector_index_name], (
            f"the drifted vector index is named, got {report['mismatched']}"
        )


class TestTheIndexCheckIsReadOnly:
    """U2 — the whole run writes nothing, clean or drifted."""

    async def test_a_clean_run_writes_nothing(self) -> None:
        """No index is created, dropped or repaired by a check."""
        store = _clean_store()
        model = _face_model()
        _seed_search_index(store, model)

        await _run(store, model)

        assert store.writes == [], (
            "the index check is read-only: it may not create, drop or repair an index, "
            f"nor write a document; it issued {[(w.collection, w.operation) for w in store.writes]}"
        )

    async def test_a_drifted_run_writes_nothing(self) -> None:
        """A repair temptation is strongest when drift is found, and still refused."""
        store = _clean_store()
        model = _face_model()

        await _run(store, model)

        assert store.writes == [], (
            "a drifted run reports; it does not repair. The write log must stay empty, "
            f"got {[(w.collection, w.operation) for w in store.writes]}"
        )


class TestANonAtlasDeployment:
    """U3 — an unreadable vector index is unsupported, never a crash and never drift."""

    async def test_the_vector_index_is_reported_unsupported_and_not_as_drift(self) -> None:
        """``$listSearchIndexes`` is refused, so the report says so and stays ok."""
        store = _clean_store()
        model = _face_model()
        store.get_collection(IMAGE_FACES).fail_search_indexes(
            OperationFailure(UNSUPPORTED_STAGE_MESSAGE, code=UNSUPPORTED_STAGE_CODE)
        )

        code, report, _ = await _run(store, model)

        assert code == 0, f"an unsupported index is not drift, so the exit code is zero: {report}"
        assert report["ok"] is True
        assert report["unsupported"] == [model.vector_index_name], (
            f"the unreadable index is reported as unsupported, got {report}"
        )
        assert report["missing"] == [], "an unreadable index is not a missing one"
        assert report["mismatched"] == []
        assert report["checked"] == 4, (
            f"only the four readable regular indexes are compared, got {report['checked']}"
        )

    async def test_the_unsupported_line_states_that_the_deployment_cannot_report_it(self) -> None:
        """One warn line names the index and says the deployment is not Atlas."""
        store = _clean_store()
        model = _face_model()
        store.get_collection(IMAGE_FACES).fail_search_indexes(
            OperationFailure(UNSUPPORTED_STAGE_MESSAGE, code=UNSUPPORTED_STAGE_CODE)
        )
        sink = MemorySink()

        await run_index_check(
            database=store,
            face_models=[model],
            logger=_logger(sink),
            out=io.StringIO(),
        )

        unsupported: list[LogRecord] = records_for(sink, "admin.index_check.unsupported")
        assert len(unsupported) == 1, (
            f"one warn line per unreadable index, got {[r.event for r in sink.records]}"
        )
        assert unsupported[0].level == "warn"
        rendered = json.dumps(unsupported[0].model_dump(mode="json"), default=str)
        assert model.vector_index_name in rendered, (
            f"the warn line names the index it could not read, got {rendered}"
        )
        assert "Atlas" in rendered, (
            f"the reason states that the deployment cannot serve the index, got {rendered}"
        )
