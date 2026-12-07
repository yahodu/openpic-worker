"""I1-I2 — SIGTERM during a batch, and a restart that recovers through the sweep.

Contract: `docs/CONVENTIONS.md` §7 ("SIGTERM → stop claiming → drain → flush →
exit 0 within the grace period. Crash-only: a second signal exits immediately."
and "Processes are stateless. Nothing that cannot be rebuilt matters."),
`docs/API Contract.md` §10.3.1 ("A renewal whose filter includes
``processing.workerId == self`` and matches zero documents means **the lease was
reclaimed by the sweep** … Writing results after losing a lease is how duplicate
faces appear.") and §10.4 ("the message is a pointer").

This is the crash-recovery proof of the lifecycle card, and it runs against the
real services of the compose stack:

- a real ``mongod`` replica set for the claim, the lease and the idempotent
  ``{imageId, faceIndex}`` face upsert;
- a real MinIO store, downloaded through the shipped SigV4 adapter, because a
  fake would not prove the bytes a resumed item reads;
- the recording broker of ``fakes.scheduler_queue`` for the delivery surface.
  The sweep that re-queues an abandoned row is the **control plane's**, not the
  worker's, so this file performs the sweep's one durable effect itself: the
  lease is expired and the same envelope is delivered again. That is exactly the
  state the server's sweep leaves behind.

I1 kills the item before any result write (its download is held), so "no row
half-written" is measured as "no faces and no face count on the abandoned row".
I2 kills it **after** the faces and the face count were written and before the
report flushed, which is the state a restart must repair without duplicating a
face row: the second run re-upserts the same keys and reports once.

An abrupt kill is represented by the drain deadline cancelling the item: for the
worker's writes the two are the same event — the item's task stops before its
next write — and no in-process test can SIGKILL its own interpreter.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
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
from fakes.scheduler_queue import SchedulerQueue
from fixtures.api_builders import internal_api
from fixtures.awaiting import wait_until
from fixtures.event_image_arm import ArmEngine, FakeThumbnails, StageTransport
from fixtures.inference_contract import build_model_set
from fixtures.report_builders import answer
from fixtures.services import mint_identities, replica_set_uri
from fixtures.shutdown import JournalSink, drained_payload, shutdown_logger
from fixtures.storage_builders import s3_storage
from openpic_worker.adapters.api.report import ReportBatcher, ReportClient
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.envelope import QueueEnvelope, QueueKind
from openpic_worker.pipeline.arms.event_image import ArmWiring, run_event_image_item
from openpic_worker.pipeline.scheduler import Scheduler
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.collections import EVENT_IMAGES, IMAGE_FACES, MEDIA_ASSETS
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.media_assets import MediaAssetsRepository
from openpic_worker.runtime.clock import FixedClock, system_clock
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
from openpic_worker.runtime.lifecycle import (
    DRAINED_EVENT,
    EXIT_DRAINED,
    ShutdownSignal,
    WorkerLifecycle,
)
from openpic_worker.runtime.metrics import WorkerMetrics
from openpic_worker.runtime.random import seeded_random
from openpic_worker.runtime.spool import Spool
from pymongo import AsyncMongoClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from pathlib import Path

    from botocore.client import BaseClient
    from fixtures.services import Identities
    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.adapters.storage.s3 import S3Storage
    from openpic_worker.contracts.report import EventImageReportItem, SelfieReportItem
    from openpic_worker.ports.queue import ClaimedMessage
    from pymongo.asynchronous.database import AsyncDatabase

pytestmark = pytest.mark.integration


@pytest.fixture
async def client() -> AsyncIterator[AsyncMongoClient[dict[str, object]]]:
    """Open the worker's own async client against the compose replica set.

    ``tz_aware=True`` as in every sibling integration module: without it pymongo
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


#: The database the worker is scoped to, and the instant every injected clock answers.
MONGO_DATABASE = "openpic"
INSTANT = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
WORKER_ID = "worker-under-test"
TRACE_ID = "trace-restart-recovery"
SPACE_KEY = SPACE_A
LEASE_MINUTES = 10
MAX_ATTEMPTS = 5
SEED = 20_261_206
FACES_PER_IMAGE = 1

#: The one envelope of I2, and the three of I1.
SINGLE_ITEM = 1
BATCH_SIZE = 3

#: ``SHUTDOWN_GRACE_SECONDS`` allows 1-300, so one second is the shortest real
#: deadline a spec can configure; the drain itself returns at once.
GRACE_SECONDS = 1.0

#: A condition against a real service gets a wall-clock deadline, never a turn
#: budget: thousands of turns pass in microseconds while a handshake is in flight.
WAIT_TIMEOUT_SECONDS = 60.0
STOP_TIMEOUT_SECONDS = 30.0

#: The MinIO service of ``docker-compose.yml``.
MINIO_ENDPOINT = "http://127.0.0.1:9000"
MINIO_HOST = "127.0.0.1"
MINIO_REGION = "us-east-1"
STORAGE_LOCATIONS = {"originals": "originals", "thumbnails": "thumbnails"}

#: The payload every seeded original holds: a decodable PNG the guards admit.
ORIGINAL_PAYLOAD = solid_png(64, 64, (10, 20, 30))

#: The two broker keys of contract §10.4.
IMAGE_QUEUE = "q:image"


def object_key(index: int) -> str:
    """Return one seeded original's content-addressed key.

    Args:
        index: The item's ordinal, so two items never share one object.

    Returns:
        The key the object is stored under, e.g. ``images/01cd…cd.png``.

    """
    return f"images/{index:02x}{'cd' * 31}.png"


def asset_id(index: int) -> str:
    """Return one seeded media asset's id.

    Args:
        index: The item's ordinal.

    Returns:
        The 24-hex id of the asset that item's row points at.

    """
    return f"6704bb{index:018d}"


def image_id(index: int) -> str:
    """Return one seeded event-image row's id, and the envelope's item id.

    Args:
        index: The item's ordinal.

    Returns:
        The 24-hex id of the row and of the envelope that names it.

    """
    return f"6704aa{index:018d}"


class GatedStorage:
    """The real store, with one object's download parked until released."""

    def __init__(self, inner: S3Storage, *, held_key: str) -> None:
        """Bind the adapter and the one key whose download is held.

        Args:
            inner: The shipped S3 adapter, already configured.
            held_key: The object key whose download waits for the spec.

        """
        self._inner = inner
        self._held_key = held_key
        self.provider = inner.provider
        #: Set once the held download is inside the call, i.e. the claim exists.
        self.entered = asyncio.Event()
        #: Opened by the spec to let the held download finish.
        self.release = asyncio.Event()
        self.downloads: list[str] = []

    async def get_object(self, location_key: str, object_key: str, destination: str | Path) -> Path:
        """Stream one object, holding the one key the spec parked.

        Args:
            location_key: The logical location the object lives in.
            object_key: The validated object key.
            destination: A spool-relative name or an absolute spool path.

        Returns:
            The resolved path inside the spool.

        """
        self.downloads.append(object_key)
        if object_key == self._held_key:
            self.entered.set()
            await self.release.wait()
        return await self._inner.get_object(location_key, object_key, destination)

    async def put_object(
        self,
        location_key: str,
        object_key: str,
        source: bytes | Path,
        content_type: str,
        *,
        variant: str | None = None,
    ) -> str:
        """Store one object through the real adapter.

        Args:
            location_key: The logical location to write into.
            object_key: The validated object key.
            source: The bytes, or a spooled file, to upload.
            content_type: The MIME type the store records.
            variant: The derivative variant, for the upload log line.

        Returns:
            The store's ETag.

        """
        return await self._inner.put_object(
            location_key, object_key, source, content_type, variant=variant
        )

    async def aclose(self) -> None:
        """Drain the adapter."""
        await self._inner.aclose()


class GatedReports:
    """The per-envelope batcher, holding its flush until the spec releases it."""

    def __init__(self, inner: ReportBatcher) -> None:
        """Bind the batcher and the gate.

        Args:
            inner: The shipped batcher the item reports through.

        """
        self._inner = inner
        #: Set once the item reached its flush, i.e. every result write is done.
        self.entered = asyncio.Event()
        #: Opened by the spec to let the flush post.
        self.release = asyncio.Event()

    def add(self, item: EventImageReportItem | SelfieReportItem) -> None:
        """Queue one report item on the real batcher.

        Args:
            item: The validated report item.

        """
        self._inner.add(item)

    async def flush(self) -> object:
        """Hold the flush until the spec releases it, then post for real.

        Returns:
            The batcher's own answer.

        """
        self.entered.set()
        await self.release.wait()
        return await self._inner.flush()


class Batch:
    """One lifecycle run over the real repositories, the real store and the broker."""

    def __init__(
        self,
        *,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        environ: Mapping[str, str],
        spool_dir: Path,
        credentials: Mapping[str, str],
        images: int,
        held_key: str | None = None,
        hold_reports: bool = False,
    ) -> None:
        """Wire the arm, the scheduler, the shutdown path and the batch's envelopes.

        Args:
            database: The real database handle.
            identities: The tenant/event pair every row belongs to.
            environ: The worker environment the ``Settings`` are validated from.
            spool_dir: The spool the real store downloads into.
            credentials: The resolve compose credentials of the MinIO service.
            images: How many ``event_image`` envelopes to enqueue.
            held_key: The object key whose download the spec gates; ``None`` holds
                no download.
            hold_reports: Whether the report flush is gated instead.

        """
        self.database = database
        self.sink = JournalSink([])
        self.logger = shutdown_logger(self.sink)
        self.item_logger = self.logger.bind(
            tenantId=identities.tenant_id, eventId=identities.event_id
        )
        self.identities = identities
        self.clock = YieldingClock(INSTANT)
        self.settings: Settings = load_settings(dict(environ))
        self.storage = GatedStorage(
            s3_storage(
                spool_dir,
                endpoint=MINIO_ENDPOINT,
                region=MINIO_REGION,
                allowed_hosts=(MINIO_HOST,),
                locations=STORAGE_LOCATIONS,
                access_key_id=credentials["MINIO_ROOT_USER"],
                secret_access_key=credentials["MINIO_ROOT_PASSWORD"],
                logger=self.logger,
                # A real store refuses a stale signature, so this one seam reads
                # the system clock: the layer measures the wire, not determinism.
                clock=system_clock(),
            ),
            held_key=held_key if held_key is not None else "",
        )
        self.engine = ArmEngine(faces=FACES_PER_IMAGE, timeline=[])
        self.transport = StageTransport([])
        for _ in range(images):
            self.transport.answer(answer(applied=1))
        self.batcher = ReportBatcher(
            client=ReportClient(client=self._api(), logger=self.item_logger), worker_id=WORKER_ID
        )
        self.reports = GatedReports(self.batcher) if hold_reports else self.batcher
        self.queue = SchedulerQueue()
        self.channel = ConfigChannel(logger=self.logger)
        self.channel.current = LiveConfig(
            active_space_key=SPACE_KEY,
            lease_minutes=LEASE_MINUTES,
            max_attempts=MAX_ATTEMPTS,
            pause_requested=False,
        )
        self.metrics = WorkerMetrics(
            capacity=self.settings.max_concurrency,
            queue=self.queue,
            clock=RecordingClock(INSTANT),
            logger=self.logger,
        )
        self.scheduler = Scheduler(
            queue=self.queue,
            handlers={kind: self.handle for kind in QueueKind},
            channel=self.channel,
            settings=self.settings,
            metrics=self.metrics,
            clock=self.clock,
            rng=seeded_random(SEED),
            logger=self.logger,
        )
        self.trigger = ShutdownSignal()
        self.lifecycle = WorkerLifecycle(
            drain=self.scheduler,
            trigger=self.trigger,
            auxiliary=(),
            sink=self.sink,
            clients=(self.queue, self.storage),
            grace_seconds=GRACE_SECONDS,
            clock=self.clock,
            logger=self.logger,
        )
        #: The ids of the items the arm processed to a verdict.
        self.handled: list[str] = []
        self.envelopes = self._envelopes(identities, images=images)
        for envelope in self.envelopes:
            self.queue.enqueue(envelope, IMAGE_QUEUE)

    def _api(self) -> InternalApiClient:
        """Return the signed client the report batcher posts through.

        Returns:
            The internal API client over the scripted transport.

        """
        return internal_api(
            httpx.MockTransport(self.transport), logger=self.item_logger, clock=self.clock
        )

    def _wiring(self) -> ArmWiring:
        """Build the arm's wiring over the real repositories and store.

        Returns:
            The wiring the image arm is driven with.

        """
        handle = tenant_repo(
            self.identities.tenant_id,
            self.database,
            clock=FixedInstantClock(INSTANT),
            logger=self.item_logger,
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
            reports=self.reports,
            channel=self.channel,
            clock=self.clock,
            rng=seeded_random(SEED),
            settings=self.settings,
            logger=self.item_logger,
            worker_id=WORKER_ID,
        )

    async def handle(self, message: ClaimedMessage) -> None:
        """Run one claimed item through the shipped arm.

        Args:
            message: The claim the scheduler dispatched.

        """
        await run_event_image_item(message.envelope, wiring=self._wiring())
        self.handled.append(message.envelope.id)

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

    @staticmethod
    def _envelopes(identities: Identities, *, images: int) -> list[QueueEnvelope]:
        """Build the batch's validated envelopes.

        Args:
            identities: The tenant/event pair.
            images: How many envelopes.

        Returns:
            The envelopes, each naming the row it points at.

        """
        return [
            build_queue_envelope(
                kind=QueueKind.event_image,
                id=image_id(index),
                tenant_id=identities.tenant_id,
                event_id=identities.event_id,
                trace_id=TRACE_ID,
                space_key=SPACE_KEY,
                attempt=0,
            )
            for index in range(images)
        ]


async def seed_batch(
    database: AsyncDatabase[dict[str, object]],
    *,
    identities: Identities,
    store: BaseClient,
    images: int,
) -> None:
    """Seed one media asset and one queued row per image, and upload each original.

    Args:
        database: The real database handle.
        identities: The tenant/event pair the rows belong to.
        store: The boto3 client of the compose MinIO service.
        images: How many rows to seed.

    """
    for index in range(images):
        key = object_key(index)
        store.put_object(Bucket="originals", Key=key, Body=ORIGINAL_PAYLOAD)
        await database[MEDIA_ASSETS].insert_one(
            documents.build_media_asset_document(
                _id=ObjectId(asset_id(index)),
                tenantId=identities.tenant_id,
                eventId=ObjectId(identities.event_id),
                storage={
                    "objectKey": key,
                    "bytes": len(ORIGINAL_PAYLOAD),
                    "contentType": "image/png",
                },
                refCount=1,
            )
        )
        await database[EVENT_IMAGES].insert_one(
            documents.build_event_image_document(
                _id=ObjectId(image_id(index)),
                tenantId=identities.tenant_id,
                eventId=ObjectId(identities.event_id),
                assetId=ObjectId(asset_id(index)),
            )
        )


async def run_until_signal(batch: Batch, *, until: Callable[[], bool]) -> None:
    """Start the lifecycle, wait for the gated stage, signal, and await the exit.

    Args:
        batch: The batch whose lifecycle is driven.
        until: The condition that says the item is in hand at the gated stage.

    """
    run = asyncio.create_task(batch.lifecycle.run(), name="lifecycle")
    reached = await wait_until(until, deadline_seconds=WAIT_TIMEOUT_SECONDS)
    assert reached, "the item never reached the gated stage"
    batch.trigger.handle_signal()
    code = await asyncio.wait_for(run, timeout=WAIT_TIMEOUT_SECONDS)

    assert code == EXIT_DRAINED, (
        f"the shutdown exits 0 in both cases; got {code} with {batch.sink.records}"
    )
    assert drained_payload(batch.sink, DRAINED_EVENT), "the shutdown emits its one drain line"


async def face_rows(
    database: AsyncDatabase[dict[str, object]],
) -> list[dict[str, object]]:
    """Return every face row in the database.

    Args:
        database: The real database handle.

    Returns:
        The stored ``imageFaces`` rows.

    """
    return await database[IMAGE_FACES].find({}).to_list(length=None)


class TestASigtermDuringABatch:
    """I1 — every in-flight item is finished and reported, or abandoned with a lease."""

    async def test_three_in_flight_items_end_finished_or_abandoned_with_no_half_written_row(
        self,
        client: AsyncMongoClient[dict[str, object]],
        identities: Identities,
        worker_environment: dict[str, str],
        credentials: dict[str, str],
        s3_client: BaseClient,
        tmp_path: Path,
    ) -> None:
        """Two items report and one keeps an expiring lease with no result written."""
        database = client[MONGO_DATABASE]
        await seed_batch(database, identities=identities, store=s3_client, images=BATCH_SIZE)
        batch = Batch(
            database=database,
            identities=identities,
            environ=worker_environment,
            spool_dir=tmp_path,
            credentials=credentials,
            images=BATCH_SIZE,
            held_key=object_key(0),
        )

        await run_until_signal(
            batch,
            until=lambda: batch.storage.entered.is_set() and len(batch.handled) == BATCH_SIZE - 1,
        )

        rows = await database[EVENT_IMAGES].find({}).to_list(length=None)
        stored = {str(row["_id"]): row for row in rows}
        faces = await face_rows(database)
        keys = {(str(face["imageId"]), face["faceIndex"]) for face in faces}
        abandoned = stored[image_id(0)]
        finished = [stored[image_id(index)] for index in range(1, BATCH_SIZE)]

        assert len(batch.report_items()) == BATCH_SIZE - 1, (
            f"every item that was not abandoned reports exactly once; got {batch.report_items()}"
        )
        assert len(faces) == (BATCH_SIZE - 1) * FACES_PER_IMAGE, (
            f"two finished items write one face each; got {len(faces)}"
        )
        assert len(keys) == len(faces), (
            "a re-processed item must not duplicate a face row; "
            f"{len(faces) - len(keys)} keys repeat"
        )
        assert [row["faceCount"] for row in finished] == [FACES_PER_IMAGE] * (BATCH_SIZE - 1), (
            "a reported row carries the face count it stored; got "
            f"{[row['faceCount'] for row in finished]}"
        )
        assert abandoned["faceCount"] == 0, (
            "the abandoned item was killed before any result write, so its count is untouched; "
            f"got {abandoned['faceCount']}"
        )
        assert not [key for key in keys if key[0] == image_id(0)], (
            "the abandoned item wrote no face row after the deadline"
        )
        processing = cast("Mapping[str, object]", abandoned["processing"])
        assert processing["workerId"] == WORKER_ID, (
            "the abandoned row still names the worker that held it, until the lease expires"
        )
        assert cast("datetime", processing["leaseExpiresAt"]) > INSTANT, (
            "the abandoned row keeps a live lease, so the item is not lost: the sweep owns it "
            f"when the lease expires; got {processing['leaseExpiresAt']}"
        )
        retired = sorted(batch.queue.acks)
        finished_ids = sorted(
            message.message_id for message in batch.queue.claimed if _is_finished(message, batch)
        )
        assert retired == finished_ids, (
            "only the finished items retire their claim; an abandoned one is left to the sweep"
        )
        assert not list(await asyncio.to_thread(lambda: sorted(tmp_path.rglob("*.tmp")))), (
            "the abandoned download leaves no staging file behind for the next process"
        )


def _is_finished(message: ClaimedMessage, batch: Batch) -> bool:
    """Return whether one claim's envelope was processed to a verdict.

    Args:
        message: The claim the broker handed the scheduler.
        batch: The batch it was dispatched by.

    Returns:
        ``True`` when the arm reached the end of the item.

    """
    return message.envelope.id in batch.handled


class TestARestartAfterAKill:
    """I2 — the crash-recovery proof: the sweep's re-delivery duplicates nothing."""

    async def test_a_restart_reprocesses_the_abandoned_item_without_duplicating_a_face_row(
        self,
        client: AsyncMongoClient[dict[str, object]],
        identities: Identities,
        worker_environment: dict[str, str],
        credentials: dict[str, str],
        s3_client: BaseClient,
        tmp_path: Path,
    ) -> None:
        """The killed item resumes from the server's state, not from a local file."""
        database = client[MONGO_DATABASE]
        await seed_batch(database, identities=identities, store=s3_client, images=SINGLE_ITEM)
        first = Batch(
            database=database,
            identities=identities,
            environ=worker_environment,
            spool_dir=tmp_path,
            credentials=credentials,
            images=SINGLE_ITEM,
            hold_reports=True,
        )

        await run_until_signal(
            first,
            until=lambda: (
                isinstance(first.reports, GatedReports) and first.reports.entered.is_set()
            ),
        )

        after_kill = await database[EVENT_IMAGES].find_one({"_id": ObjectId(image_id(0))})
        assert after_kill is not None
        killed_faces = await face_rows(database)
        processing = cast("Mapping[str, object]", after_kill["processing"])

        assert first.report_items() == [], "the kill lands before the report flushed"
        assert len(killed_faces) == FACES_PER_IMAGE, (
            "the kill lands after the face upsert, which is the state a restart must repair; "
            f"got {len(killed_faces)} face rows"
        )
        assert after_kill["faceCount"] == FACES_PER_IMAGE
        assert processing["workerId"] == WORKER_ID
        assert cast("datetime", processing["leaseExpiresAt"]) > INSTANT, (
            f"the row still holds the worker's lease; got {processing['leaseExpiresAt']}"
        )

        # The next process starts on an empty spool: nothing local is a resume source.
        Spool(
            root=tmp_path,
            max_bytes=len(ORIGINAL_PAYLOAD) * 4,
            max_age_seconds=3_600,
            clock=FixedClock(INSTANT),
            logger=shutdown_logger(first.sink),
        ).clear()
        # The server's sweep: the lease is expired and the same pointer is delivered
        # again. Nothing else is written, which is the whole statelessness claim.
        await database[EVENT_IMAGES].update_one(
            {"_id": ObjectId(image_id(0))},
            {"$set": {"processing.leaseExpiresAt": INSTANT - timedelta(minutes=1)}},
        )

        second = Batch(
            database=database,
            identities=identities,
            environ=worker_environment,
            spool_dir=tmp_path,
            credentials=credentials,
            images=SINGLE_ITEM,
        )

        async def handled() -> None:
            """Release the observer as soon as the resumed item is in hand."""
            assert await wait_until(
                lambda: second.handled != [], deadline_seconds=WAIT_TIMEOUT_SECONDS
            ), "the resumed item never reached a verdict"

        run = asyncio.create_task(second.lifecycle.run(), name="lifecycle")
        await handled()
        second.trigger.handle_signal()
        code = await asyncio.wait_for(run, timeout=WAIT_TIMEOUT_SECONDS)

        recovered = await database[EVENT_IMAGES].find_one({"_id": ObjectId(image_id(0))})
        assert recovered is not None
        resumed = cast("Mapping[str, object]", recovered["processing"])
        recovered_faces = await face_rows(database)
        recovered_keys = {(str(face["imageId"]), face["faceIndex"]) for face in recovered_faces}

        assert code == EXIT_DRAINED
        assert len(second.report_items()) == 1, (
            f"the resumed item reports once; got {second.report_items()}"
        )
        assert recovered["faceCount"] == FACES_PER_IMAGE, (
            f"the re-run stores the face count it measured; got {recovered['faceCount']}"
        )
        assert len(recovered_faces) == FACES_PER_IMAGE, (
            "a restart must not duplicate a face row: the first run wrote one, and the second "
            f"upserts the same key; got {len(recovered_faces)} rows"
        )
        assert len(recovered_keys) == len(recovered_faces), (
            f"the keys repeat, so one face row was written twice: {recovered_faces}"
        )
        assert cast("int", resumed["attempts"]) > cast("int", processing["attempts"]), (
            "a resumed item is the sweep's next attempt, not a fresh first one; "
            f"attempts went {processing['attempts']} -> {resumed['attempts']}"
        )
