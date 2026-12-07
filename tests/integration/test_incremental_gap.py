"""I1 and I2 — the incremental arm's gap proof and its pointer guard, on the replica set.

Contract: `docs/CONVENTIONS.md` §3 ("MongoDB integration tests run against a real
replica set, never a mock") and §11.1 Q2b (the sweep advances the profile watermark
before it enqueues, so the arm queries from ``lastMatchRunAt -
INCREMENTAL_LOOKBACK_SECONDS``), the schema's §15.3 (the pointer-guarded profile
projection) and §17.4 (the run-start watermark), and `docs/API Contract.md`
§10.3.1 (a non-Atlas ``mongod`` rejects a ``$vectorSearch`` stage, so the
assertion is on the pipeline the driver would send) and §10.4 (a
``match_incremental`` envelope carries the ``profileId``).

- **I1** is the gap-case proof: the stored profile watermark is the instant the
  sweep wrote before enqueueing. A face created between the previous run and that
  instant is only inside the arm's bound because the configured lookback is
  subtracted; the test reads the real profile and selfie rows, runs the arm, and
  asserts the bound the driver put on the wire against the real face rows.
- **I2** switches the profile's active selfie between the run's read and its write
  and asserts the projection is a no-op that leaves the row byte-identical.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast, override

import pytest
from bson import ObjectId
from factories import build_queue_envelope
from factories import mongo as documents
from fakes.mongo import FixedInstantClock
from fixtures.determinism import seeded_random
from fixtures.match_run import RETRY_SEED, RunClock
from fixtures.services import replica_set_uri
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.faces import encode_embedding
from openpic_worker.contracts.work_items import ProfileStatus
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.arms.match_incremental import (
    MatchIncrementalArmWiring,
    run_match_incremental_item,
)
from openpic_worker.pipeline.match import MatchWiring
from openpic_worker.repositories.base import platform_repo, tenant_repo
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    FACE_MODELS,
    IMAGE_FACES,
    PLATFORM_SETTINGS,
    SELFIES,
)
from openpic_worker.repositories.face_matches import FaceMatchesRepository
from openpic_worker.repositories.face_models import FaceModelsRepository
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.platform_settings import PlatformSettingsRepository
from openpic_worker.repositories.profiles import ProfilesRepository
from openpic_worker.repositories.selfies import SelfiesRepository
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
from openpic_worker.runtime.errors import ClassifiedError
from pymongo import AsyncMongoClient
from pymongo.monitoring import CommandListener

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pymongo.asynchronous.database import AsyncDatabase

pytestmark = pytest.mark.integration

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: The tenant, event, profile and the two selfies these rows belong to.
TENANT_ID = documents.TENANT_ID
EVENT_ID = documents.EVENT_ID
PROFILE_ID = documents.hex_id("profile")
SELFIE_ID = documents.hex_id("selfie")
OTHER_SELFIE_ID = documents.hex_id("other-selfie")

#: The embedding space, its width and the registry row's cuts.
SPACE_KEY = documents.SPACE_KEY
DIMENSIONS = 512
THRESHOLD = 0.38
STRONG_MATCH = 0.55
MIN_DET_SCORE = 0.5
MATCH_LIMIT = 100
VECTOR_PATH = f"vectors.{SPACE_KEY}"
VECTOR_INDEX_NAME = f"imageFaces_vec_{SPACE_KEY}"

#: The instant the run starts at, and the two watermarks around the trigger face.
RUN_INSTANT = datetime(2026, 12, 6, 11, 0, tzinfo=UTC)
PREVIOUS_RUN = RUN_INSTANT - timedelta(days=1)
SWEEP_INSTANT = RUN_INSTANT - timedelta(minutes=1)
TRIGGER_FACE_AT = SWEEP_INSTANT - timedelta(seconds=30)
OLD_FACE_AT = PREVIOUS_RUN - timedelta(hours=2)
LOOKBACK_SECONDS = 300

#: The trace the envelope names. The file's boot-shaped logger carries another, so
#: only the envelope can explain a line that names this one (ADR-0029).
ENVELOPE_TRACE_ID = "trace-from-the-envelope"

#: The stored query vector, in the form the selfie arm wrote it.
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
        """Accept a failed event; the escaped classification is asserted instead.

        Args:
            event: The driver's ``CommandFailedEvent``.

        """


@pytest.fixture
async def client() -> AsyncIterator[AsyncMongoClient[dict[str, object]]]:
    """Open an async client against the compose replica set, with monitoring.

    Yields:
        The client, closed when the test ends.

    """
    opened: AsyncMongoClient[dict[str, object]] = AsyncMongoClient(replica_set_uri(), tz_aware=True)
    try:
        yield opened
    finally:
        await opened.close()


def _logger() -> tuple[Logger, MemorySink]:
    """Build a logger and its recording sink.

    Returns:
        The logger and the sink it writes through.

    """
    sink = MemorySink()
    return Logger(sink, "trace", {"traceId": "trace-under-test", "workerId": "worker"}), sink


def _wiring(
    database: AsyncDatabase[dict[str, object]],
    *,
    settings: dict[str, str],
    clock: RunClock,
    logger: Logger | None = None,
) -> tuple[MatchWiring, Logger]:
    """Build the match wiring over the real database.

    Args:
        database: The real database handle.
        settings: The validated worker environment.
        clock: The run clock.
        logger: The process logger every seam is built on; the file's own
            boot-shaped one when unset, so a spec that reads the sink supplies it.

    Returns:
        The wiring and the logger it writes through.

    """
    process_logger = logger if logger is not None else _logger()[0]
    tenant = tenant_repo(
        TENANT_ID, database, clock=FixedInstantClock(RUN_INSTANT), logger=process_logger
    )
    platform = platform_repo(database, logger=process_logger)
    channel = ConfigChannel(logger=process_logger)
    channel.current = LiveConfig(
        active_space_key=SPACE_KEY,
        lease_minutes=7,
        max_attempts=1,
        pause_requested=False,
    )
    wiring = MatchWiring(
        face_models=FaceModelsRepository(platform),
        platform_settings=PlatformSettingsRepository(platform),
        image_faces=ImageFacesRepository(tenant),
        face_matches=FaceMatchesRepository(tenant),
        profiles=ProfilesRepository(tenant),
        channel=channel,
        clock=clock,
        rng=seeded_random(RETRY_SEED),
        settings=load_settings(
            {
                **settings,
                "RETRY_BASE_DELAY_MS": "250",
                "RETRY_JITTER_MS": "0",
                "INCREMENTAL_LOOKBACK_SECONDS": str(LOOKBACK_SECONDS),
            }
        ),
        logger=process_logger,
    )
    return wiring, process_logger


def _arm_wiring(
    wiring: MatchWiring, logger: Logger, database: AsyncDatabase[dict[str, object]]
) -> MatchIncrementalArmWiring:
    """Build the incremental arm's wiring over the real database.

    Args:
        wiring: The match wiring the run is driven with.
        logger: The logger the run writes through.
        database: The real database handle.

    Returns:
        The arm's wiring.

    """
    selfies = SelfiesRepository(
        tenant_repo(TENANT_ID, database, clock=FixedInstantClock(RUN_INSTANT), logger=logger)
    )
    return MatchIncrementalArmWiring(
        profiles=wiring.profiles,
        selfies=selfies,
        match=wiring,
        logger=logger,
    )


async def _seeded(
    database: AsyncDatabase[dict[str, object]],
    *,
    profile_watermark: datetime,
    active_selfie_id: str = SELFIE_ID,
    profile_status: str = ProfileStatus.ready.value,
) -> None:
    """Seed the registry, the profile, the selfie and the two face rows.

    Args:
        database: The real database handle.
        profile_watermark: The ``lastMatchRunAt`` the sweep wrote.
        active_selfie_id: The selfie the profile points at.
        profile_status: The stored participation state.

    """
    await database[FACE_MODELS].insert_one(
        documents.build_face_model_document(
            modelKey="arcface_r100_512",
            role="recognition",
            spaceKey=SPACE_KEY,
            vectorPath=VECTOR_PATH,
            dimensions=DIMENSIONS,
            vectorIndexName=VECTOR_INDEX_NAME,
            thresholds={
                "match": THRESHOLD,
                "strongMatch": STRONG_MATCH,
                "reviewFloor": 0.3,
            },
            status="active",
        )
    )
    await database[PLATFORM_SETTINGS].insert_one(
        documents.build_platform_settings_document(
            face={
                "activeSpaceKey": SPACE_KEY,
                "matchLimit": MATCH_LIMIT,
                "minDetScore": MIN_DET_SCORE,
                "exactSearch": False,
            }
        )
    )
    await database[ATTENDEE_EVENT_PROFILES].insert_one(
        documents.build_attendee_event_profile_document(
            _id=ObjectId(PROFILE_ID),
            status=profile_status,
            activeSelfieId=ObjectId(active_selfie_id),
            matchCount=0,
            lastMatchRunAt=profile_watermark,
            createdAt=PREVIOUS_RUN,
            updatedAt=profile_watermark,
        )
    )
    await database[SELFIES].insert_one(
        documents.build_selfie_document(
            _id=ObjectId(SELFIE_ID),
            profileId=ObjectId(PROFILE_ID),
            spaceKey=SPACE_KEY,
            isActive=True,
            embedding=QUERY_VECTOR,
            createdAt=PREVIOUS_RUN,
        )
    )
    await database[IMAGE_FACES].insert_many(
        [
            documents.build_image_face_document(
                _id=ObjectId(documents.hex_id("trigger-face")),
                imageId=ObjectId(documents.hex_id("trigger-image")),
                faceIndex=0,
                vectors={SPACE_KEY: [0.1] * DIMENSIONS},
                spaceKeys=[SPACE_KEY],
                createdAt=TRIGGER_FACE_AT,
            ),
            documents.build_image_face_document(
                _id=ObjectId(documents.hex_id("old-face")),
                imageId=ObjectId(documents.hex_id("old-image")),
                faceIndex=0,
                vectors={SPACE_KEY: [0.1] * DIMENSIONS},
                spaceKeys=[SPACE_KEY],
                createdAt=OLD_FACE_AT,
            ),
        ]
    )


def _bound(commands: list[dict[str, object]]) -> datetime:
    """Return the ``createdAt`` lower bound the driver put on the wire.

    Args:
        commands: Every command the monitored driver recorded.

    Returns:
        The bound carried by the last ``imageFaces`` aggregation.

    """
    sent = [
        command
        for command in commands
        if command.get("aggregate") == IMAGE_FACES and isinstance(command.get("pipeline"), list)
    ]
    assert sent, f"the arm must issue one aggregation, got {commands!r}"
    pipeline = cast("list[dict[str, object]]", sent[-1]["pipeline"])
    search = cast("dict[str, object]", pipeline[0]["$vectorSearch"])
    event_filter = cast("dict[str, object]", search["filter"])
    created_at = cast("dict[str, object]", event_filter["createdAt"])
    bound = created_at["$gt"]
    assert isinstance(bound, datetime), f"the bound is not a datetime: {bound!r}"
    return bound


class TestTheLookbackClosesTheSweepGap:
    """I1 — the face created before the sweep's claim is still inside the bound."""

    async def test_a_face_created_between_the_previous_run_and_the_sweep_is_scored(
        self,
        client: AsyncMongoClient[dict[str, object]],
        worker_environment: dict[str, str],
    ) -> None:
        """The real profile watermark, the real bound and the real face row agree.

        Args:
            client: The monitored async client.
            worker_environment: The validated worker environment.

        """
        recorder = CommandRecorder()
        monitored: AsyncMongoClient[dict[str, object]] = AsyncMongoClient(
            replica_set_uri(), tz_aware=True, event_listeners=[recorder]
        )
        database = monitored[MONGO_DATABASE]
        clock = RunClock(RUN_INSTANT)
        wiring, logger = _wiring(
            database,
            settings=worker_environment,
            clock=clock,
        )
        await _seeded(
            database,
            profile_watermark=SWEEP_INSTANT,
        )
        profile = await wiring.profiles.get(PROFILE_ID, event_id=EVENT_ID)
        assert profile is not None
        envelope = build_queue_envelope(
            kind=QueueKind.match_incremental,
            id=PROFILE_ID,
            tenant_id=TENANT_ID,
            event_id=EVENT_ID,
            space_key=SPACE_KEY,
            trace_id="trace-under-test",
            attempt=0,
        )
        arm = _arm_wiring(wiring, logger, database)

        try:
            with pytest.raises(ClassifiedError) as refused:
                await run_match_incremental_item(envelope, wiring=arm)
        finally:
            await monitored.close()

        assert refused.value.code is ErrorCode.vector_search_failed, (
            f"the non-Atlas server refuses the stage, got {refused.value.code!r}"
        )
        assert profile.last_match_run_at == SWEEP_INSTANT, (
            "the sweep advanced the stored watermark before it enqueued, got "
            f"{profile.last_match_run_at!r}"
        )
        bound = _bound(recorder.commands)
        assert bound == SWEEP_INSTANT - timedelta(seconds=LOOKBACK_SECONDS), (
            f"the arm must query from the stored watermark minus the lookback, got {bound!r}"
        )
        assert bound < TRIGGER_FACE_AT, (
            "the face that triggered the run must stay above the bound, otherwise it "
            f"is never scored: face {TRIGGER_FACE_AT!r}, bound {bound!r}"
        )
        assert bound > OLD_FACE_AT, (
            "the control face below the previous run must stay below the bound: "
            f"face {OLD_FACE_AT!r}, bound {bound!r}"
        )
        scored = await client[MONGO_DATABASE][IMAGE_FACES].count_documents(
            {"eventId": ObjectId(EVENT_ID), "createdAt": {"$gt": bound}}
        )
        assert scored == 1, (
            f"the server-side bound must select the trigger face alone, got {scored}"
        )


class TestThePointerGuardSurvivesASelfieSwitch:
    """I2 — a switch between the read and the write leaves the profile untouched."""

    async def test_an_active_selfie_change_makes_the_projection_a_no_op(
        self,
        client: AsyncMongoClient[dict[str, object]],
        worker_environment: dict[str, str],
    ) -> None:
        """The row is byte-identical after the guarded write matched nothing.

        Args:
            client: The async client.
            worker_environment: The validated worker environment.

        """
        database = client[MONGO_DATABASE]
        clock = RunClock(RUN_INSTANT)
        wiring, _ = _wiring(
            database,
            settings=worker_environment,
            clock=clock,
        )
        await _seeded(
            database,
            profile_watermark=PREVIOUS_RUN,
        )
        read = await wiring.profiles.get(PROFILE_ID, event_id=EVENT_ID)
        assert read is not None
        assert read.active_selfie_id == SELFIE_ID, "the run read the selfie it guards on"

        await database[ATTENDEE_EVENT_PROFILES].update_one(
            {"_id": ObjectId(PROFILE_ID)},
            {"$set": {"activeSelfieId": ObjectId(OTHER_SELFIE_ID)}},
        )
        before = await database[ATTENDEE_EVENT_PROFILES].find_one({"_id": ObjectId(PROFILE_ID)})
        assert before is not None

        moved = await wiring.profiles.write_match_projection(
            PROFILE_ID,
            event_id=EVENT_ID,
            active_selfie_id=SELFIE_ID,
            status=ProfileStatus.ready,
            match_count=1,
            last_match_run_at=RUN_INSTANT,
        )

        after = await database[ATTENDEE_EVENT_PROFILES].find_one({"_id": ObjectId(PROFILE_ID)})
        assert moved is False, "the switched pointer must refuse the projection"
        assert after == before, (
            f"a refused projection must leave the row byte-identical, got {after!r} for {before!r}"
        )
        assert after["activeSelfieId"] == ObjectId(OTHER_SELFIE_ID)


class TestTheAbsentProfileSkipNamesItsEnvelope:
    """P6 (ADR-0029) — the incremental skip on the real database names the envelope.

    ``TestTheLookbackClosesTheSweepGap`` seeds a profile and reaches the vector
    search, so it never covered the skip. This row drives the absent profile the
    sweep can also enqueue — the profile was deleted between the sweep and the
    delivery — with the file's boot-shaped process logger and reads the line it
    emits.
    """

    async def test_an_absent_profile_is_skipped_and_the_line_names_the_envelope(
        self,
        client: AsyncMongoClient[dict[str, object]],
        worker_environment: dict[str, str],
    ) -> None:
        """No row is seeded, so the read is absent and the one debug line names the envelope.

        Args:
            client: The async client.
            worker_environment: The validated worker environment.

        """
        database = client[MONGO_DATABASE]
        logger, sink = _logger()
        wiring, _ = _wiring(
            database,
            settings=worker_environment,
            clock=RunClock(RUN_INSTANT),
            logger=logger,
        )
        envelope = build_queue_envelope(
            kind=QueueKind.match_incremental,
            id=PROFILE_ID,
            tenant_id=TENANT_ID,
            event_id=EVENT_ID,
            space_key=SPACE_KEY,
            trace_id=ENVELOPE_TRACE_ID,
            attempt=0,
        )
        arm = _arm_wiring(wiring, logger, database)

        outcome = await run_match_incremental_item(envelope, wiring=arm)

        assert outcome is None, "an absent profile is a skipped run, never an exception"
        skipped = [record for record in sink.records if record.event == "pipeline.item.skipped"]
        assert len(skipped) == 1, (
            f"one skipped line is required, got {[record.event for record in sink.records]}"
        )
        line = skipped[0]
        assert line.level == "debug", (
            f"a skip is a scheduler decision, not a warn; got {line.level!r}"
        )
        assert line.kind == "match_incremental"
        assert line.item_id == PROFILE_ID
        assert line.tenant_id == TENANT_ID, (
            f"the line names the envelope's tenant; got {line.tenant_id!r}"
        )
        assert line.event_id == EVENT_ID, (
            f"the line names the envelope's event; got {line.event_id!r}"
        )
        assert line.trace_id == ENVELOPE_TRACE_ID, (
            "the line names the envelope's trace, not the boot logger's; got "
            f"{line.trace_id!r} for {ENVELOPE_TRACE_ID!r}"
        )
        assert (line.model_extra or {}).get("reason") == "absent"
