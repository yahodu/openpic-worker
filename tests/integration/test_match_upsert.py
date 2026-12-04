"""I1, I2 and I3 — the match run's pipeline and writes against the real driver.

Contract: `docs/CONVENTIONS.md` §3 ("MongoDB integration tests run against a real
replica set, never a mock") and §3's marker rule, the schema's §17.4 and §17.5, and
`docs/API Contract.md` §10.3.1 (a non-Atlas ``mongod`` rejects a ``$vectorSearch``
stage, so the assertion is on the pipeline the driver would send, not on a live
search) and §10.3.3.

- **I1** executes the aggregation the worker builds on a real replica set through a
  command listener and asserts the document the driver put on the wire — the index,
  the path, the BinData query vector and the two post-filters, in order. The server
  refuses the stage (it is Atlas-only), so the test asserts the refusal *and* the
  sent command, never a live search.
- **I2** asserts the upsert idempotency and the watermark advance against the real
  replica set, with pre-seeded face rows and a stubbed search result: the decision
  rows the search would have answered are handed to the repository write path.
- **I3** is the Atlas-backed lane. It is marked and skipped unless
  ``OPENPIC_ATLAS_URI`` is set, and no workflow file names that variable, so it
  cannot run on a pull request; `tests/unit/test_match_pipeline.py` owns that guard.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast, override

import pytest
from bson import ObjectId
from factories import build_face_model, build_face_settings, build_thresholds
from factories import mongo as documents
from fakes.mongo import FixedInstantClock
from fixtures.services import replica_set_uri
from openpic_worker.contracts.face_match import FaceMatchDoc, MatchConfidence
from openpic_worker.contracts.faces import encode_embedding
from openpic_worker.contracts.work_items import (
    FaceModelDoc,
    ProfileStatus,
    Subject,
    SubjectKind,
)
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.match import build_match_pipeline
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    FACE_MATCHES,
    IMAGE_FACES,
)
from openpic_worker.repositories.face_matches import FaceMatchesRepository, upsert_matches
from openpic_worker.repositories.profiles import ProfilesRepository
from pymongo import AsyncMongoClient
from pymongo.errors import OperationFailure
from pymongo.monitoring import CommandListener

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pymongo.asynchronous.database import AsyncDatabase

pytestmark = pytest.mark.integration

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: The tenant, the event, the profile and the selfie these rows belong to.
TENANT_ID = documents.TENANT_ID
EVENT_ID = documents.EVENT_ID
PROFILE_ID = documents.hex_id("profile")
SELFIE_ID = documents.hex_id("selfie")

#: A second selfie, so a superseded projection can be told from a live one.
OTHER_SELFIE_ID = documents.hex_id("other-selfie")

#: The event images the stubbed decisions name.
FIRST_IMAGE_ID = documents.hex_id("event-image")
SECOND_IMAGE_ID = documents.hex_id("second-event-image")

#: The embedding space, its width and the registry row's cuts.
SPACE_KEY = documents.SPACE_KEY
DIMENSIONS = 512
THRESHOLD = 0.38
STRONG_MATCH = 0.55
MIN_DET_SCORE = 0.5
MATCH_LIMIT = 100

#: The instant the run started at, and the watermark it moves to.
RUN_INSTANT = datetime(2026, 12, 4, 11, 0, tzinfo=UTC)
WATERMARK = RUN_INSTANT - timedelta(hours=2)

#: The dedicated variable the Atlas lane reads, which no workflow may set.
ATLAS_URI_VARIABLE = "OPENPIC_ATLAS_URI"

#: The vector the search uses: the stored form, float32 BinData subtype 9.
QUERY_VECTOR = encode_embedding(
    tuple(position / DIMENSIONS for position in range(DIMENSIONS)), dimensions=DIMENSIONS
)


class CommandRecorder(CommandListener):
    """Record every command the driver sends, so the wire document is observable."""

    def __init__(self) -> None:
        """Start with no command recorded."""
        self.commands: list[dict[str, object]] = []

    @override
    def started(self, event: object) -> None:
        """Record the command a call sent.

        Args:
            event: The driver's ``CommandStartedEvent``.

        """
        command = getattr(event, "command", None)
        if isinstance(command, dict):
            self.commands.append(command)

    @override
    def succeeded(self, event: object) -> None:
        """Accept a succeeded event, which this module never asserts on.

        Args:
            event: The driver's ``CommandSucceededEvent``.

        """

    @override
    def failed(self, event: object) -> None:
        """Accept a failed event; ``I1`` asserts the escaped failure instead.

        Args:
            event: The driver's ``CommandFailedEvent``.

        """


@pytest.fixture
async def client() -> AsyncIterator[AsyncMongoClient[dict[str, object]]]:
    """Open a client against the compose replica set, with command monitoring.

    ``tz_aware`` is on, as the worker's own client has it: without it the driver
    answers a naive ``datetime`` for a stored instant, and the watermark
    comparison would pit a naive value against an aware one.

    Yields:
        The client, closed when the test ends.

    """
    opened: AsyncMongoClient[dict[str, object]] = AsyncMongoClient(replica_set_uri(), tz_aware=True)
    try:
        yield opened
    finally:
        await opened.close()


def _model() -> FaceModelDoc:
    """Return the registry row the pipeline is built from.

    Returns:
        A validated ``FaceModelDoc``.

    """
    return build_face_model(
        model_key="arcface_r100_512",
        role="recognition",
        space_key=SPACE_KEY,
        vector_path=f"vectors.{SPACE_KEY}",
        dimensions=DIMENSIONS,
        similarity="dotProduct",
        vector_index_name=f"imageFaces_vec_{SPACE_KEY}",
        thresholds=build_thresholds(match=THRESHOLD, strong_match=STRONG_MATCH, review_floor=0.3),
        status="active",
    )


def _pipeline() -> list[dict[str, object]]:
    """Return the aggregation the worker sends for one selfie.

    Returns:
        The five stages, as the builder produced them.

    """
    return cast(
        "list[dict[str, object]]",
        build_match_pipeline(
            model=_model(),
            face_settings=build_face_settings(
                active_space_key=SPACE_KEY,
                match_limit=MATCH_LIMIT,
                min_det_score=MIN_DET_SCORE,
                exact_search=False,
            ),
            event_id=EVENT_ID,
            query_vector=QUERY_VECTOR,
            lower_bound=WATERMARK,
        ),
    )


def _row(*, image_id: str, face_index: int, cosine: float) -> FaceMatchDoc:
    """Build one ``face_matches`` row, as the run hands it to the writer.

    Args:
        image_id: The event image the face was found in.
        face_index: The face's index within that image.
        cosine: The recovered cosine the search answered.

    Returns:
        The validated row.

    """
    return FaceMatchDoc(
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        profile_id=PROFILE_ID,
        subject=Subject(
            kind=SubjectKind.anonymous, attendee_session_id=documents.hex_id("session")
        ),
        image_id=image_id,
        face_index=face_index,
        selfie_id=SELFIE_ID,
        similarity=cosine,
        confidence=MatchConfidence.strong if cosine >= STRONG_MATCH else MatchConfidence.normal,
        space_key=SPACE_KEY,
        model_key="arcface_r100_512",
        created_at=RUN_INSTANT,
    )


def _handle(database: AsyncDatabase[dict[str, object]]) -> object:
    """Build the tenant-scoped handle these writes go through.

    Args:
        database: The real database handle.

    Returns:
        The tenant handle, with a fixed clock and a memory logger.

    """
    logger = Logger(MemorySink(), "trace", {"traceId": "trace-under-test", "workerId": "w"})
    return tenant_repo(TENANT_ID, database, clock=FixedInstantClock(RUN_INSTANT), logger=logger)


class TestTheDriverSendsTheDecisionPipeline:
    """I1 — the command on the wire is the pipeline, and the server may refuse it."""

    async def test_the_aggregate_command_carries_the_built_pipeline(self) -> None:
        """The driver puts the exact five stages on the wire, in order."""
        recorder = CommandRecorder()
        monitored: AsyncMongoClient[dict[str, object]] = AsyncMongoClient(
            replica_set_uri(), event_listeners=[recorder]
        )
        pipeline = _pipeline()
        try:
            with pytest.raises(OperationFailure) as refused:
                cursor = await monitored[MONGO_DATABASE][IMAGE_FACES].aggregate(pipeline)
                await cursor.to_list(length=None)
        finally:
            await monitored.close()

        assert "Atlas" in str(refused.value), (
            "a non-Atlas mongod must refuse the stage, so the assertion is on the "
            f"pipeline and not on a live search; got {refused.value}"
        )
        sent = [command for command in recorder.commands if command.get("aggregate") == IMAGE_FACES]
        assert len(sent) == 1, f"one aggregate command is sent, got {len(sent)}"
        on_the_wire = cast("list[dict[str, object]]", sent[0]["pipeline"])
        assert on_the_wire == pipeline, (
            "the driver must send the pipeline the builder produced; "
            f"sent {on_the_wire!r} for built {pipeline!r}"
        )
        search = on_the_wire[0]["$vectorSearch"]
        assert isinstance(search, Mapping), f"the first stage is not a vector search: {search!r}"
        event_filter = search["filter"]
        assert isinstance(event_filter, Mapping), (
            f"the search filter is not a mapping: {event_filter!r}"
        )
        assert search["queryVector"] == QUERY_VECTOR, "the query vector must survive encoding"
        assert event_filter["eventId"] == ObjectId(EVENT_ID), (
            "the event filter must be a BSON ObjectId on the wire"
        )
        assert [next(iter(stage)) for stage in on_the_wire] == [
            "$vectorSearch",
            "$set",
            "$set",
            "$match",
            "$project",
        ]


class TestTheWritesAreIdempotentOnTheReplicaSet:
    """I2 — the upsert and the watermark against a real server, not a fake."""

    async def test_a_second_write_of_the_same_rows_inserts_nothing(
        self, client: AsyncMongoClient[dict[str, object]]
    ) -> None:
        """The documented unique key makes the second bulk a no-op.

        Args:
            client: The session client.

        """
        database = client[MONGO_DATABASE]
        await database[FACE_MATCHES].create_index(
            [("profileId", 1), ("imageId", 1), ("faceIndex", 1)], unique=True
        )
        await database[IMAGE_FACES].insert_many(
            [
                documents.build_image_face_document(
                    _id=ObjectId(documents.hex_id("first-image-face")),
                    imageId=ObjectId(FIRST_IMAGE_ID),
                    vectors={SPACE_KEY: [0.1] * DIMENSIONS},
                    spaceKeys=[SPACE_KEY],
                    createdAt=WATERMARK,
                ),
                documents.build_image_face_document(
                    _id=ObjectId(documents.hex_id("second-image-face")),
                    imageId=ObjectId(SECOND_IMAGE_ID),
                    faceIndex=1,
                    vectors={SPACE_KEY: [0.2] * DIMENSIONS},
                    spaceKeys=[SPACE_KEY],
                    createdAt=WATERMARK,
                ),
            ]
        )
        repository = FaceMatchesRepository(_handle(database))
        rows = [
            _row(image_id=FIRST_IMAGE_ID, face_index=0, cosine=0.8),
            _row(image_id=SECOND_IMAGE_ID, face_index=1, cosine=0.6),
        ]

        first = await upsert_matches(repository, rows)
        second = await upsert_matches(repository, rows)

        assert (first, second) == (2, 0), (
            f"the first write inserts both rows and the re-run none, got ({first}, {second})"
        )
        stored = await database[FACE_MATCHES].count_documents({"profileId": ObjectId(PROFILE_ID)})
        assert stored == 2, f"the re-run duplicated a row, count is {stored}"
        row = await database[FACE_MATCHES].find_one({"faceIndex": 1})
        assert row is not None and row["similarity"] == pytest.approx(0.6), (
            "the stored similarity must be the recovered cosine"
        )

    async def test_the_watermark_advances_only_while_the_selfie_is_active(
        self, client: AsyncMongoClient[dict[str, object]]
    ) -> None:
        """The projection moves the watermark once, and never after a supersede.

        Args:
            client: The session client.

        """
        database = client[MONGO_DATABASE]
        await database[ATTENDEE_EVENT_PROFILES].insert_one(
            documents.build_attendee_event_profile_document(
                _id=ObjectId(PROFILE_ID),
                status="ready",
                activeSelfieId=ObjectId(SELFIE_ID),
                matchCount=0,
                lastMatchRunAt=None,
            )
        )
        repository = ProfilesRepository(_handle(database))

        moved = await repository.write_match_projection(
            PROFILE_ID,
            event_id=EVENT_ID,
            active_selfie_id=SELFIE_ID,
            status=ProfileStatus.ready,
            match_count=2,
            last_match_run_at=RUN_INSTANT,
        )

        assert moved is True, "the write must report that the row still pointed at the selfie"
        stored = await database[ATTENDEE_EVENT_PROFILES].find_one({"_id": ObjectId(PROFILE_ID)})
        assert stored is not None
        assert stored["lastMatchRunAt"] == RUN_INSTANT, (
            f"the watermark must be the run start instant, got {stored['lastMatchRunAt']!r}"
        )
        assert stored["matchCount"] == 2

        stale = await repository.write_match_projection(
            PROFILE_ID,
            event_id=EVENT_ID,
            active_selfie_id=OTHER_SELFIE_ID,
            status=ProfileStatus.ready,
            match_count=99,
            last_match_run_at=RUN_INSTANT + timedelta(hours=1),
        )

        assert stale is False, "a superseded selfie must not move a live profile"
        unchanged = await database[ATTENDEE_EVENT_PROFILES].find_one({"_id": ObjectId(PROFILE_ID)})
        assert unchanged is not None
        assert unchanged["matchCount"] == 2
        assert unchanged["lastMatchRunAt"] == RUN_INSTANT


@pytest.mark.skipif(
    os.environ.get(ATLAS_URI_VARIABLE) is None,
    reason=f"{ATLAS_URI_VARIABLE} is not configured, so the Atlas lane stays skipped",
)
class TestTheAtlasLane:
    """I3 — an Atlas-backed run, only when a dedicated test URI is configured."""

    async def test_an_atlas_cluster_answers_decisions(self) -> None:
        """A real Atlas cluster must answer projected rows, never a candidate set."""
        uri = os.environ[ATLAS_URI_VARIABLE]
        client: AsyncMongoClient[dict[str, object]] = AsyncMongoClient[dict[str, object]](uri)
        try:
            cursor = await client[MONGO_DATABASE][IMAGE_FACES].aggregate(_pipeline())
            rows = await cursor.to_list(length=None)
        finally:
            await client.close()

        assert isinstance(rows, list), "the Atlas lane must answer projected decision rows"
        for row in rows:
            assert set(row) <= {"imageId", "faceIndex", "cosine", "bbox"}, (
                f"a decision row must carry no vector: {sorted(row)}"
            )
