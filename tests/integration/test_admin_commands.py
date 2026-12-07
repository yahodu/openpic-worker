"""I1 and I2 — the admin commands against the compose replica set (OP-179).

Contract: `docs/CONVENTIONS.md` §3 — "MongoDB integration tests run against a real
replica set, never a mock". Two properties cannot be measured on a fake:

* a real ``mongod`` is **not** Atlas, so it refuses ``$listSearchIndexes``; I1 is
  the proof that the index check degrades to "unsupported" instead of crashing on
  the deployment the worker actually targets.
* the backfill's ``$addToSet`` and its ``{imageId, faceIndex}`` targeting are the
  server's semantics; I2 is the proof that a hundred seeded rows come out with the
  new path beside the old one, and that a second run writes nothing.

The compose fixtures empty every collection before and after each test, so the
hundred rows are this test's own; the commands are the shipped functions with a
recording log sink and a string buffer for the JSON.
"""

from __future__ import annotations

import io
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import pytest
from bson import ObjectId
from factories import mongo as documents
from fixtures.services import mint_identities, replica_set_uri
from openpic_worker.admin.index_check import run_index_check
from openpic_worker.admin.models import VectorBackfillArguments
from openpic_worker.admin.vector_backfill import run_vector_backfill
from openpic_worker.contracts.work_items import FaceModelDoc
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.repositories.collections import IMAGE_FACES
from pymongo import ASCENDING, AsyncMongoClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.services import Identities
    from pymongo.asynchronous.database import AsyncDatabase

pytestmark = pytest.mark.integration

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: The trace id every line the commands emit must carry (conventions §6.3).
TRACE_ID = "trace-under-test"

#: The worker id the admin process mints for itself (conventions §6.3).
WORKER_ID = "admin-under-test"

#: The four regular indexes schema §17.3 declares on ``imageFaces``, with the name
#: MongoDB generates for them.
SCHEMA_REGULAR_INDEXES: tuple[tuple[str, tuple[tuple[str, int], ...], bool], ...] = (
    ("imageId_1_faceIndex_1", (("imageId", 1), ("faceIndex", 1)), True),
    ("eventId_1_createdAt_1", (("eventId", 1), ("createdAt", 1)), False),
    ("tenantId_1_eventId_1", (("tenantId", 1), ("eventId", 1)), False),
    ("eventId_1_spaceKeys_1", (("eventId", 1), ("spaceKeys", 1)), False),
)

#: The space the seeded rows already carry, and the one being backfilled.
OLD_SPACE = "arcface_r100_512"
NEW_SPACE = "arcface_r50_512"

#: The width of the recognition embedding the schema documents.
DIMENSIONS = 512

#: The number of rows I2 seeds and expects to see backfilled.
ROW_COUNT = 100

#: The vector every re-embed answers.
VECTOR = tuple(0.5 for _ in range(DIMENSIONS))

#: The vector a seeded row already holds for the old space.
OLD_VECTOR = tuple(0.25 for _ in range(DIMENSIONS))

#: The re-embedding seam the backfill takes: one stored row in, one vector out.
ReembedFace = Callable[[Mapping[str, object]], Awaitable[Sequence[float]]]


class FixedReembed:
    """A re-embedder that answers one fixed vector without touching a model."""

    async def __call__(self, row: Mapping[str, object]) -> Sequence[float]:
        """Answer the fixed vector for one stored face row.

        Args:
            row: The ``imageFaces`` document the backfill read.

        Returns:
            The vector the new space would have stored for that face.

        """
        del row
        return VECTOR


@pytest.fixture
async def database() -> AsyncIterator[AsyncDatabase[dict[str, object]]]:
    """Open the worker's own async client against the compose replica set.

    Yields:
        The database handle the commands run on.

    """
    client: AsyncMongoClient[dict[str, object]] = AsyncMongoClient(
        replica_set_uri(), serverSelectionTimeoutMS=5000, tz_aware=True
    )

    try:
        yield client[MONGO_DATABASE]
    finally:
        await client.close()


@pytest.fixture
def identities() -> Identities:
    """Return a fresh tenant/event pair, so no test reaches another's documents.

    Returns:
        The minted pair.

    """
    return mint_identities()


def _logger(sink: MemorySink) -> Logger:
    """Return a logger that records into ``sink`` with the process context.

    Args:
        sink: The recording sink a spec reads back.

    Returns:
        The port the commands log through.

    """
    return Logger(sink, "info", {"traceId": TRACE_ID, "workerId": WORKER_ID})


def _report(out: io.StringIO) -> dict[str, object]:
    """Return the one JSON line a command printed.

    Args:
        out: The buffer the command wrote to.

    Returns:
        The parsed report.

    """
    lines = out.getvalue().splitlines()
    assert len(lines) == 1, f"the command prints one JSON line, got {lines!r}"
    return cast("dict[str, object]", json.loads(lines[0]))


async def _declared_indexes(database: AsyncDatabase[dict[str, object]]) -> None:
    """Create the index set schema §17.3 declares, on a collection with no others.

    The check is read-only, so the deployment creates the indexes; a backfill
    never does. The collection is dropped first because the suite's truncation
    keeps indexes, and a re-run of this module must start from the same state.

    Args:
        database: The database handle.

    """
    await database.drop_collection(IMAGE_FACES)
    for name, keys, unique in SCHEMA_REGULAR_INDEXES:
        await database[IMAGE_FACES].create_index(
            [(field, ASCENDING) for field, _ in keys], name=name, unique=unique
        )


class TestTheIndexCheckAgainstARealDeployment:
    """I1 — the regular indexes are present, and the vector index is unsupported."""

    async def test_the_regular_indexes_are_present_and_the_vector_index_is_unsupported(
        self, database: AsyncDatabase[dict[str, object]]
    ) -> None:
        """A replica set serves the regular indexes and refuses the Atlas stage."""
        await _declared_indexes(database)
        model = FaceModelDoc.model_validate(documents.build_face_model_document())
        out = io.StringIO()

        code = await run_index_check(
            database=database,
            face_models=[model],
            logger=_logger(MemorySink()),
            out=out,
        )

        report = _report(out)
        assert code == 0, f"a declared, readable index set is not drift: {report}"
        assert report["ok"] is True, f"the regular indexes all match the declaration: {report}"
        assert report["checked"] == 4, (
            f"the four regular indexes are compared, the vector one is not readable: {report}"
        )
        assert report["missing"] == []
        assert report["mismatched"] == []
        assert report["unsupported"] == [model.vector_index_name], (
            "a replica set is not Atlas, so the vector index is unsupported rather "
            f"than missing, got {report['unsupported']}"
        )

    async def test_a_missing_regular_index_is_drift_on_a_real_catalogue(
        self, database: AsyncDatabase[dict[str, object]]
    ) -> None:
        """The comparison runs against the server's own catalogue, not a fixture."""
        await _declared_indexes(database)
        await database[IMAGE_FACES].drop_index("eventId_1_spaceKeys_1")
        model = FaceModelDoc.model_validate(documents.build_face_model_document())
        out = io.StringIO()

        code = await run_index_check(
            database=database,
            face_models=[model],
            logger=_logger(MemorySink()),
            out=out,
        )

        report = _report(out)
        assert code == 1, f"a dropped index is drift, got {code}: {report}"
        assert report["missing"] == ["eventId_1_spaceKeys_1"], (
            f"the missing index is named from the live catalogue, got {report['missing']}"
        )


class TestTheBackfillAgainstARealCollection:
    """I2 — a hundred rows gain the new path, and a second run is a no-op."""

    async def _seed(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """Insert a hundred face rows carrying only the old space.

        Args:
            database: The database handle.
            identities: The tenant/event pair the rows belong to.

        """
        event = ObjectId(identities.event_id)
        await database[IMAGE_FACES].insert_many(
            [
                documents.build_image_face_document(
                    _id=ObjectId(documents.hex_id(f"backfill-face-{position:03d}")),
                    tenantId=identities.tenant_id,
                    eventId=event,
                    imageId=ObjectId(documents.hex_id(f"backfill-image-{position:03d}")),
                    faceIndex=0,
                    vectors={OLD_SPACE: list(OLD_VECTOR)},
                    spaceKeys=[OLD_SPACE],
                )
                for position in range(ROW_COUNT)
            ]
        )

    async def test_a_hundred_rows_gain_the_new_path_beside_the_old_one(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """The stored effect is the whole specification of the backfill."""
        await self._seed(database, identities)
        out = io.StringIO()
        reembed: ReembedFace = FixedReembed()

        code = await run_vector_backfill(
            database=database,
            arguments=VectorBackfillArguments(space_key=NEW_SPACE, limit=ROW_COUNT, confirm=True),
            reembed=reembed,
            logger=_logger(MemorySink()),
            out=out,
        )

        report = _report(out)
        assert code == 0, f"a completed run exits zero, got {code}: {report}"
        assert report["written"] == ROW_COUNT
        assert await database[IMAGE_FACES].count_documents({"spaceKeys": NEW_SPACE}) == ROW_COUNT
        assert await database[IMAGE_FACES].count_documents({"spaceKeys": OLD_SPACE}) == ROW_COUNT, (
            "the old space is still on every row: retirement is an operator action"
        )
        rows = await database[IMAGE_FACES].find({}).to_list(length=None)
        for row in rows:
            vectors = cast("Mapping[str, object]", row["vectors"])
            assert len(cast("Sequence[float]", vectors[NEW_SPACE])) == DIMENSIONS, (
                "every row stores the new space's vector at its declared width"
            )
            assert row["spaceKeys"] == [OLD_SPACE, NEW_SPACE], (
                f"the space list accumulates beside the old one, got {row['spaceKeys']}"
            )

    async def test_a_second_run_writes_nothing(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """Rerunning the command after it completed is a no-op on the real server."""
        await self._seed(database, identities)
        arguments = VectorBackfillArguments(space_key=NEW_SPACE, limit=ROW_COUNT, confirm=True)
        reembed: ReembedFace = FixedReembed()
        await run_vector_backfill(
            database=database,
            arguments=arguments,
            reembed=reembed,
            logger=_logger(MemorySink()),
            out=io.StringIO(),
        )
        before = await database[IMAGE_FACES].find({}).sort("_id", ASCENDING).to_list(length=None)
        out = io.StringIO()

        code = await run_vector_backfill(
            database=database,
            arguments=arguments,
            reembed=reembed,
            logger=_logger(MemorySink()),
            out=out,
        )

        after = await database[IMAGE_FACES].find({}).sort("_id", ASCENDING).to_list(length=None)
        report = _report(out)
        assert code == 0
        assert report["written"] == 0, f"nothing is left to backfill, got {report}"
        assert after == before, "a second run must leave every document byte-identical"
