"""I1, I2 and E1 — the scheduler over the compose stack: fifty items, then mixed.

Contract: `docs/CONVENTIONS.md` §3 ("MongoDB integration tests run against a real
replica set, never a mock") and `docs/API Contract.md` §10.3.1 (the claim, the
idempotent face upsert on ``{imageId, faceIndex}`` and "the message is a
pointer"), §10.4 (two queues drained in priority order) and §10.3.2 (the report).

The scheduler module and the state/dispatch pair it reads do not exist yet; this
file is the specification they are written against (conventions §2, RED). The
``event_image`` handler is the shipped arm, driven over the real repositories, so
I1's "no face row duplicated" is measured on the server's unique key and not on a
fake. The ``selfie`` handler is a recording double: the selfie arm is OP-175, a
different card on a branch this one must not depend on, and the drain order I2
asserts is the scheduler's property, not that arm's.

E1 ("enqueue, claim, process, report and observable state, both kinds") is
delivered here rather than under ``tests/e2e`` because in this repository the
``e2e`` marker is the toolchain-gate layer and never runs the compose stack: a
compose journey marked ``e2e`` would never execute in CI.

Three harness decisions follow from running a *drain loop* against *real* services:

- the client is ``tz_aware=True``, as in every sibling module, because the shipped
  ``EventImageDoc`` validator refuses a naive ``processing.queued_at``;
- the arm's collaborators get a logger bound to the batch's one tenant/event pair,
  because every arm line is item-scoped (conventions §6.3);
- ``throughputPerMin`` is read off a metrics clock the spec alone advances. The
  window is 60 s of real time and this harness compresses time — the lease renewal
  and the idle back-off move the loop's clock by the full delay while the awaiting
  task resumes at once — so a virtual run crosses minutes of "clock time" in a few
  loop turns and would age a completion out of a window no real time entered. E1
  therefore pins that both completions are recorded and read back; the window's
  arithmetic is pinned in ``tests/unit/test_heartbeat.py`` on the same hand-driven
  clock. The wait helper is ``fixtures.awaiting.wait_until`` — a bounded deadline,
  not a turn budget, because turns run out in microseconds while a real mongod is
  still answering.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from bson import ObjectId
from factories import build_face_settings, build_queue_envelope
from factories import mongo as documents
from factories.images import solid_png
from factories.inference import DIMENSIONS, SPACE_A
from fakes.clock import RecordingClock, YieldingClock
from fakes.mongo import FixedInstantClock
from fakes.recording_storage import RecordingStorage
from fakes.scheduler_queue import SchedulerQueue
from fixtures.api_builders import internal_api
from fixtures.awaiting import wait_until
from fixtures.event_image_arm import ArmEngine, FakeThumbnails, StageTransport
from fixtures.inference_contract import build_model_set
from fixtures.report_builders import answer
from fixtures.scheduler_scenario import TRACE_ID
from fixtures.services import Identities, mint_identities, replica_set_uri
from openpic_worker.adapters.api.report import ReportBatcher, ReportClient
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.arms.event_image import ArmWiring, run_event_image_item
from openpic_worker.pipeline.scheduler import Scheduler
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.collections import EVENT_IMAGES, IMAGE_FACES, MEDIA_ASSETS
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.media_assets import MediaAssetsRepository
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
from openpic_worker.runtime.metrics import WorkerMetrics
from openpic_worker.runtime.random import seeded_random
from pymongo import AsyncMongoClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from pathlib import Path

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.ports.queue import ClaimedMessage
    from pymongo.asynchronous.database import AsyncDatabase

pytestmark = pytest.mark.integration

#: The database the worker is scoped to, and the instant every injected clock answers.
MONGO_DATABASE = "openpic"
INSTANT = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
WORKER_ID = "worker-under-test"
SPACE_KEY = SPACE_A
LEASE_MINUTES = 10
MAX_ATTEMPTS = 5
BATCH_SEED = 20_261_206

#: I1's batch: fifty items, one face each, so one face row per item is the total.
BATCH_SIZE = 50
FACES_PER_IMAGE = 1

#: How long a condition may take to hold before it is a failure, and how long a
#: driven loop may take to stop once it was asked to. The compose layer talks to a
#: real mongod, so the wait is the deadline-based ``fixtures.awaiting.wait_until``
#: and not the unit layer's event-loop-turn budget: thousands of turns pass in
#: microseconds while one cold pymongo handshake is still in flight.
WAIT_TIMEOUT_SECONDS = 60.0
STOP_TIMEOUT_SECONDS = 30.0

#: The payload every fixture original holds: a decodable PNG the guards admit.
ORIGINAL_PAYLOAD = solid_png(64, 64, (10, 20, 30))
ORIGINAL_KEY = f"images/{'cd' * 32}.png"
ASSET_ID = "6704bb000000000000000001"

#: The two broker keys of contract §10.4.
SELFIE_QUEUE = "q:selfie"
IMAGE_QUEUE = "q:image"


@pytest.fixture
async def client() -> AsyncIterator[AsyncMongoClient[dict[str, object]]]:
    """Open the worker's own async client against the compose replica set.

    ``tz_aware=True`` as in every sibling integration module
    (``test_match_upsert.py``, ``test_incremental_gap.py``,
    ``test_repository_mongo.py``, ``test_claim_race.py``): without it pymongo
    returns naive datetimes, and the shipped ``EventImageDoc`` validator refuses a
    row whose ``processing.queued_at`` is not an aware UTC instant.

    Yields:
        The client, closed when the test ends.

    """
    opened: AsyncMongoClient[dict[str, object]] = AsyncMongoClient(replica_set_uri(), tz_aware=True)
    try:
        yield opened
    finally:
        await opened.close()


@pytest.fixture
def identities() -> Identities:
    """Return a fresh tenant/event pair, so no test reaches another's documents.

    Returns:
        The minted pair.

    """
    return mint_identities()


class Batch:
    """One scheduler run over the real repositories and the recording broker.

    ``handle`` is the scheduler's handler: an ``event_image`` claim runs the
    shipped arm over the real repositories, and a ``selfie`` claim records the
    item (its arm belongs to another card). ``timeline`` is the terminal order,
    ``report_items`` is what the control plane received, and ``queue`` is the
    recording broker.
    """

    def __init__(
        self,
        *,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        environ: Mapping[str, str],
        tmp_path: Path,
        images: int,
        selfies: int,
    ) -> None:
        """Seed nothing, wire everything, and enqueue the batch's envelopes.

        Args:
            database: The real database handle the rows were seeded into.
            identities: The tenant/event pair every row belongs to.
            environ: The worker environment the ``Settings`` are validated from.
            tmp_path: The spool the recording storage downloads into.
            images: How many ``event_image`` envelopes to enqueue.
            selfies: How many ``selfie`` envelopes to enqueue.

        """
        self.database = database
        self.sink = MemorySink()
        self.logger = Logger(self.sink, "trace", {"traceId": TRACE_ID, "workerId": WORKER_ID})
        #: The arm's lines are item-scoped, so they name the envelope's tenant and
        #: event (conventions §6.3); a batch holds exactly one pair, so binding the
        #: shared logger once is the whole arm's context.
        self.item_logger = self.logger.bind(
            tenantId=identities.tenant_id, eventId=identities.event_id
        )
        self.clock = YieldingClock(INSTANT)
        #: ``throughputPerMin`` is a window of real time, and this harness compresses
        #: time: the lease renewal's interval and the idle back-off move the loop's
        #: clock by the full delay while the awaiting task resumes at once, so a run
        #: crosses minutes of "clock time" in a few loop turns. The window is
        #: therefore measured on a clock only the spec advances, which makes the
        #: reading the count of recorded completions; the window arithmetic itself is
        #: pinned in ``tests/unit/test_heartbeat.py`` (``TestTheThroughputWindow``).
        self.metrics_clock = RecordingClock(INSTANT)
        self.settings: Settings = load_settings(dict(environ))
        self.storage = RecordingStorage(spool_dir=tmp_path, timeline=[])
        self.storage.seed("originals", ORIGINAL_KEY, ORIGINAL_PAYLOAD)
        self.engine = ArmEngine(faces=FACES_PER_IMAGE, timeline=[])
        self.timeline: list[tuple[str, str]] = []
        self.selfie_items: list[str] = []
        self.transport = StageTransport([])
        for _ in range(images):
            self.transport.answer(answer(applied=1))
        self.queue = SchedulerQueue()
        self.metrics = WorkerMetrics(
            capacity=self.settings.max_concurrency,
            queue=self.queue,
            clock=self.metrics_clock,
            logger=self.logger,
        )
        self.channel = ConfigChannel(logger=self.logger)
        self.channel.current = LiveConfig(
            active_space_key=SPACE_KEY,
            lease_minutes=LEASE_MINUTES,
            max_attempts=MAX_ATTEMPTS,
            pause_requested=False,
        )
        self.wiring = self._wiring(database, identities)
        self.scheduler = Scheduler(
            queue=self.queue,
            handlers={kind: self.handle for kind in QueueKind},
            channel=self.channel,
            settings=self.settings,
            metrics=self.metrics,
            clock=self.clock,
            rng=seeded_random(BATCH_SEED),
            logger=self.logger,
        )
        for envelope in self._envelopes(identities, images=images, selfies=selfies):
            key = IMAGE_QUEUE if envelope.kind is QueueKind.event_image else SELFIE_QUEUE
            self.queue.enqueue(envelope, key)

    async def handle(self, message: ClaimedMessage) -> None:
        """Run one claimed item, recording where it reached a terminal state.

        Args:
            message: The claim the scheduler dispatched.

        """
        envelope = message.envelope
        if envelope.kind is QueueKind.event_image:
            await run_event_image_item(envelope, wiring=self.wiring)
            self.timeline.append((envelope.kind.value, envelope.id))
            return
        self.selfie_items.append(envelope.id)
        self.timeline.append((envelope.kind.value, envelope.id))

    def report_items(self) -> list[Mapping[str, object]]:
        """Return every report item the control plane received, in order.

        Returns:
            The items of every posted body, flattened.

        """
        items: list[Mapping[str, object]] = []
        for request in self.transport.requests:
            decoded = json.loads(request.content)
            assert isinstance(decoded, dict)
            items.extend(cast("list[Mapping[str, object]]", decoded.get("items", [])))
        return items

    def claims_for(self, queue_key: str) -> int:
        """Return how many productive claims one key answered.

        Args:
            queue_key: The key to count.

        Returns:
            The number of claims that came back with payloads.

        """
        return sum(1 for key, _ in self.queue.productive if key == queue_key)

    def _wiring(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> ArmWiring:
        """Build the arm's wiring over the real repositories.

        Args:
            database: The real database handle.
            identities: The tenant/event pair every row belongs to.

        Returns:
            The wiring the image arm is driven with.

        """
        handle = tenant_repo(
            identities.tenant_id,
            database,
            clock=FixedInstantClock(INSTANT),
            logger=self.item_logger,
        )
        api = internal_api(
            httpx.MockTransport(self.transport), logger=self.item_logger, clock=self.clock
        )
        batcher = ReportBatcher(
            client=ReportClient(client=api, logger=self.item_logger), worker_id=WORKER_ID
        )
        return ArmWiring(
            storage=self.storage,
            engine=self.engine,
            model_set=build_model_set(space_key=SPACE_KEY, dimensions=DIMENSIONS),
            face_settings=build_face_settings(active_space_key=SPACE_KEY, min_det_score=0.5),
            event_images=EventImagesRepository(handle),
            image_faces=ImageFacesRepository(handle),
            media_assets=MediaAssetsRepository(handle),
            thumbnails=FakeThumbnails(None),
            reports=batcher,
            channel=self.channel,
            clock=self.clock,
            rng=seeded_random(BATCH_SEED),
            settings=self.settings,
            logger=self.item_logger,
            worker_id=WORKER_ID,
        )

    def _envelopes(
        self, identities: Identities, *, images: int, selfies: int
    ) -> list[QueueEnvelope]:
        """Build the batch's validated envelopes, images first.

        Args:
            identities: The tenant/event pair.
            images: How many image envelopes.
            selfies: How many selfie envelopes.

        Returns:
            The envelopes, each carrying the id of the row or profile it names.

        """
        built = [
            build_queue_envelope(
                kind=QueueKind.event_image,
                id=f"6704aa{index:018d}",
                tenant_id=identities.tenant_id,
                event_id=identities.event_id,
                trace_id=TRACE_ID,
                space_key=SPACE_KEY,
                attempt=0,
            )
            for index in range(images)
        ]
        built.extend(
            build_queue_envelope(
                kind=QueueKind.selfie,
                id=f"6706dd{index:018d}",
                tenant_id=identities.tenant_id,
                event_id=identities.event_id,
                trace_id=TRACE_ID,
                space_key=SPACE_KEY,
                attempt=0,
            )
            for index in range(selfies)
        )
        return built


async def seed_batch(
    database: AsyncDatabase[dict[str, object]], *, identities: Identities, images: int
) -> None:
    """Seed the media asset once and one queued row per image.

    Args:
        database: The real database handle.
        identities: The tenant/event pair the rows belong to.
        images: How many image rows to seed.

    """
    await database[MEDIA_ASSETS].insert_one(
        documents.build_media_asset_document(
            _id=ObjectId(ASSET_ID),
            tenantId=identities.tenant_id,
            eventId=ObjectId(identities.event_id),
            storage={
                "objectKey": ORIGINAL_KEY,
                "bytes": len(ORIGINAL_PAYLOAD),
                "contentType": "image/png",
            },
            refCount=max(1, images),
        )
    )
    for index in range(images):
        await database[EVENT_IMAGES].insert_one(
            documents.build_event_image_document(
                _id=ObjectId(f"6704aa{index:018d}"),
                tenantId=identities.tenant_id,
                eventId=ObjectId(identities.event_id),
                assetId=ObjectId(ASSET_ID),
            )
        )


async def drive(batch: Batch, until: Callable[[], bool], *, what: str) -> None:
    """Run the scheduler until ``until`` holds, then stop it and wait for the end.

    Args:
        batch: The batch to drive.
        until: The condition that ends the observation window.
        what: The clause a failure message names.

    """
    stop = asyncio.Event()
    task = asyncio.create_task(batch.scheduler.run(stop=stop), name="scheduler")
    reached = await wait_until(until, deadline_seconds=WAIT_TIMEOUT_SECONDS)
    stop.set()
    await asyncio.wait_for(task, timeout=STOP_TIMEOUT_SECONDS)
    if not reached:
        pytest.fail(f"the scheduler never {what}")


class TestTheFiftyItemBatch:
    """I1 — fifty items, none lost, no duplicated face row."""

    async def test_fifty_enqueued_items_all_reach_a_terminal_state(
        self,
        client: AsyncMongoClient[dict[str, object]],
        identities: Identities,
        worker_environment: dict[str, str],
        tmp_path: Path,
    ) -> None:
        """Every item reports once, every row stores its face count, no row repeats."""
        database = client[MONGO_DATABASE]
        await seed_batch(database, identities=identities, images=BATCH_SIZE)
        batch = Batch(
            database=database,
            identities=identities,
            environ=worker_environment,
            tmp_path=tmp_path,
            images=BATCH_SIZE,
            selfies=0,
        )

        await drive(
            batch, lambda: len(batch.report_items()) == BATCH_SIZE, what="reported fifty items"
        )

        items = batch.report_items()
        assert len(items) == BATCH_SIZE, (
            f"every enqueued item must report once; got {len(items)} of {BATCH_SIZE}"
        )
        distinct = {str(item["id"]) for item in items}
        assert len(distinct) == BATCH_SIZE, (
            "a lost or repeated item shows as a duplicate id in the report; got "
            f"{len(distinct)} distinct ids"
        )
        faces = await database[IMAGE_FACES].find({}).to_list(length=None)
        keys = {(face["imageId"], face["faceIndex"]) for face in faces}
        assert len(faces) == BATCH_SIZE * FACES_PER_IMAGE, (
            f"one face per item is {BATCH_SIZE * FACES_PER_IMAGE} rows; got {len(faces)}"
        )
        assert len(keys) == len(faces), (
            "a re-processed item must not duplicate a face row; "
            f"{len(faces) - len(keys)} keys repeat"
        )
        stored = await database[EVENT_IMAGES].find({}).to_list(length=None)
        missing = [row["faceCount"] for row in stored if row["faceCount"] != FACES_PER_IMAGE]
        assert not missing, (
            f"the arm writes the face count it stored; rows that disagree: {missing}"
        )


class TestThePriorityDrain:
    """I2 — a mixed batch drains selfies before images, in terminal order."""

    async def test_the_selfies_reach_a_terminal_state_before_the_first_image(
        self,
        client: AsyncMongoClient[dict[str, object]],
        identities: Identities,
        worker_environment: dict[str, str],
        tmp_path: Path,
    ) -> None:
        """All five selfies finish before the first image is processed."""
        database = client[MONGO_DATABASE]
        await seed_batch(database, identities=identities, images=5)
        batch = Batch(
            database=database,
            identities=identities,
            environ=worker_environment,
            tmp_path=tmp_path,
            images=5,
            selfies=5,
        )

        await drive(
            batch,
            lambda: len(batch.selfie_items) == 5 and len(batch.report_items()) == 5,
            what="finished both kinds",
        )

        kinds = [kind for kind, _ in batch.timeline]
        first_image = kinds.index(QueueKind.event_image.value)
        assert kinds[:first_image] == [QueueKind.selfie.value] * 5, (
            "while a selfie waits, no image may be processed, because the attendee is the one "
            f"watching a spinner; the terminal order was {kinds}"
        )
        assert batch.claims_for(SELFIE_QUEUE) >= 1


class TestTheWholeJourney:
    """E1 — one item of each kind: enqueue, claim, process, report, observable state."""

    async def test_both_kinds_complete_and_their_state_is_reported(
        self,
        client: AsyncMongoClient[dict[str, object]],
        identities: Identities,
        worker_environment: dict[str, str],
        tmp_path: Path,
    ) -> None:
        """The image reports, the selfie is processed, and the metrics agree."""
        database = client[MONGO_DATABASE]
        await seed_batch(database, identities=identities, images=1)
        batch = Batch(
            database=database,
            identities=identities,
            environ=worker_environment,
            tmp_path=tmp_path,
            images=1,
            selfies=1,
        )

        await drive(
            batch,
            lambda: len(batch.selfie_items) == 1 and len(batch.report_items()) == 1,
            what="completed both kinds",
        )

        assert len(batch.report_items()) == 1, "the image's report must reach the control plane"
        assert len(batch.selfie_items) == 1, "the selfie must be processed"
        assert batch.metrics.in_flight == 0
        assert batch.scheduler.state.completed == 2, (
            "both items settled as completions, so the state counts two; got "
            f"{batch.scheduler.state}"
        )
        assert batch.scheduler.state.failed == 0
        assert batch.metrics.throughput_per_min == 2, (
            "the heartbeat's throughput is the completions the scheduler recorded, so both "
            "count; got "
            f"{batch.metrics.throughput_per_min} (the window's arithmetic is pinned in "
            "tests/unit/test_heartbeat.py on a clock the spec advances)"
        )
        assert batch.queue.nacks == [], f"nothing failed; got {batch.queue.nacks}"
