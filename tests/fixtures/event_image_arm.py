"""One ``event_image`` item, wired for the arm: every seam injected, every stage seen.

Contract: `docs/API Contract.md` §10.3.1 (the claim, the lease renewal and the
idempotent upsert), §10.3.2 (the report body) and §10.3.3, the schema's §16.1,
§16.3, §17.3 and §18.2, and `docs/CONVENTIONS.md` §1.2 (the closed write
surface), §6.2 (one ``info`` line per item completion), §6.3 (an item-scoped line
names its own envelope) and §7 (every seam is injected).

The harness is one item, and it carries the instrumented doubles the card asks
for:

- ``store`` — the applying in-memory MongoDB of ``fakes.mongo_store``, so a write
  is measured as a stored document and as a touched path;
- ``storage`` — the recording object store, whose ``timeline`` is the shared one;
- ``engine`` — the process engine seam: async ``detect`` and one async
  ``embed_batch`` per image, each appending its stage to the shared timeline;
- ``transport`` — the control plane behind the signed client, so the report item
  is read off the wire and never off an implementation detail.

``timeline`` is one list every double appends to, which is what makes "the stage
order is fixed" a measured property: no single double can describe the order on
its own.

The asset read is part of the item: the row names an ``assetId``, and the
``media_assets`` document is the only place the original's object key lives, so a
download that does not read the asset cannot address the original at all.

The thumbnail stage is a sibling the arm supervises. Its double appends nothing to
the timeline, so the pipeline order stays deterministic, and it answers the
outcome a spec binds — success, or the classified failure the arm must not turn
into an item failure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast, override

import httpx
from bson import ObjectId
from factories import build_face_settings, build_queue_envelope
from factories import mongo as documents
from factories.images import solid_png
from factories.inference import DIMENSIONS, SPACE_A
from fakes.api_control_plane import FakeControlPlane
from fakes.item_clock import CadenceClock
from fakes.mongo import FixedInstantClock
from fakes.mongo_store import StoreDatabase
from fakes.recording_storage import RecordingStorage
from openpic_worker.adapters.api.report import ReportBatcher, ReportClient
from openpic_worker.adapters.storage.keys import build_object_key
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.envelope import QueueEnvelope
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.contracts.work_items import EventImageDoc
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.arms.event_image import ArmWiring
from openpic_worker.pipeline.derivative import DerivativeOutcome
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.collections import EVENT_IMAGES, IMAGE_FACES, MEDIA_ASSETS
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.media_assets import MediaAssetsRepository
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig

from fixtures.api_builders import internal_api
from fixtures.determinism import seeded_random
from fixtures.inference_contract import build_model_set

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.work_items import EventImageDoc
    from openpic_worker.inference.registry import ModelSet

__all__ = [
    "ARM_INSTANT",
    "ASSET_ID",
    "ITEM_ID",
    "LEASE_MINUTES",
    "MAX_ATTEMPTS",
    "ORIGINAL_KEY",
    "RETRY_BASE_DELAY_MS",
    "RETRY_JITTER_MS",
    "SPACE_KEY",
    "TRACE_ID",
    "WORKER_ID",
    "ArmEngine",
    "ArmHarness",
    "FakeThumbnails",
    "StageTransport",
    "arm_harness",
    "report_bodies",
]

#: The instant every injected clock answers, so a lease instant is exact.
ARM_INSTANT = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)

#: The worker id the handle, the envelope and every line agree on.
WORKER_ID = "worker-under-test"

#: The trace id every recorded line carries (conventions §6.3).
TRACE_ID = "trace-under-test"

#: The lease window the live configuration carries; never a literal in the arm.
LEASE_MINUTES = 7

#: The attempt ceiling the live configuration carries (schema §18.2).
MAX_ATTEMPTS = 3

#: The two host timing knobs the stage budget spends: 250 ms doubling, no jitter,
#: so the awaited delays are the literal ``[0.25, 0.5]``.
RETRY_BASE_DELAY_MS = 250
RETRY_JITTER_MS = 0

#: The seed the jitter draws from, fixed so one run replays value for value.
RETRY_SEED = 20261204

#: The embedding space the fixture registry serves.
SPACE_KEY = SPACE_A

#: The event image the envelope points at, and the asset the row names.
ITEM_ID = documents.hex_id("event-image")
ASSET_ID = documents.hex_id("asset")

#: The content-addressed key the fixture original lives under (ADR-0013 grammar:
#: ``images/<64-hex>.<ext>``). Derived from the builder, which is the only
#: spelling of the grammar, so a change there cannot silently break a spec.
ORIGINAL_KEY = build_object_key("ab" * 32, "png")

#: The payload every fixture original holds: a decodable PNG, so the media guards
#: admit it and the stage reaches inference.
ORIGINAL_PAYLOAD = solid_png(64, 64, (12, 34, 56))


class ArmEngine:
    """The process engine seam: scripted faces, recorded stages, bindable failures."""

    def __init__(
        self,
        *,
        faces: int,
        timeline: list[str],
        space_key: str = SPACE_KEY,
        dimensions: int = DIMENSIONS,
        detect_failure: BaseException | None = None,
        embed_failure: BaseException | None = None,
        quality: bool = True,
    ) -> None:
        """Bind the face count, the shared timeline and the optional failures.

        Args:
            faces: How many faces every ``detect`` answers.
            timeline: The shared stage timeline.
            space_key: The space the answered vectors name.
            dimensions: The width of the answered vectors.
            detect_failure: The failure ``detect`` raises instead of answering.
            embed_failure: The failure ``embed_batch`` raises instead of answering.
            quality: Whether the detector measured the three quality signals; a
                detector that measured nothing answers ``None`` (ADR-0014).

        """
        self.faces = faces
        self.timeline = timeline
        self.space_key = space_key
        self.dimensions = dimensions
        self.detect_failure = detect_failure
        self.embed_failure = embed_failure
        self.quality = quality
        self.detects = 0
        self.embeds = 0

    async def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Return the scripted faces, after recording the stage.

        Args:
            image: The decoded image bytes.

        Returns:
            One detection per scripted face, largest first.

        Raises:
            BaseException: The bound detection failure, unchanged.

        """
        del image
        self.timeline.append("detect")
        self.detects += 1
        if self.detect_failure is not None:
            raise self.detect_failure
        return tuple(_detection(index, quality=self.quality) for index in range(self.faces))

    async def embed_batch(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Return one deterministic vector per detection, after recording the stage.

        Args:
            image: The decoded image bytes.
            detections: Every kept face of this image, at once.

        Returns:
            One embedding per detection, in the order they were given.

        Raises:
            BaseException: The bound embedding failure, unchanged.

        """
        del image
        self.timeline.append("embed")
        self.embeds += 1
        if self.embed_failure is not None:
            raise self.embed_failure
        return tuple(
            FaceEmbedding(vector=_vector(self.dimensions, index), space_key=self.space_key)
            for index, _ in enumerate(detections)
        )


def _detection(index: int, *, quality: bool = True) -> FaceDetection:
    """Return the ``index``-th scripted detection, ordered largest first.

    Args:
        index: The face's position in the scripted answer.
        quality: Whether the detector measured the three quality signals.

    Returns:
        A detection whose area strictly decreases with ``index``, so the stage's
        deterministic ordering leaves it where the script put it.

    """
    side = 64.0 - index * 8.0
    return FaceDetection(
        box=BoundingBox(x=float(index) * 4.0, y=0.0, width=side, height=side),
        score=0.95 - index * 0.01,
        landmark_quality=0.9 if quality else None,
        blur_score=0.1 if quality else None,
        yaw_pitch_roll=(0.0, 0.0, 0.0) if quality else None,
    )


def _vector(dimensions: int, index: int) -> tuple[float, ...]:
    """Return a deterministic, un-normalised vector for one face.

    Args:
        dimensions: The model's embedding width.
        index: The face's position, so two faces never share a vector.

    Returns:
        The raw vector the engine answers.

    """
    return tuple(0.1 + ((position + index) % 7) / 8.0 for position in range(dimensions))


class FakeThumbnails:
    """The sibling derivative stage: one bound outcome, recorded calls."""

    def __init__(self, outcome: DerivativeOutcome | None = None) -> None:
        """Bind the outcome every call answers.

        Args:
            outcome: The classified outcome; success when unset.

        """
        self.outcome = outcome if outcome is not None else DerivativeOutcome(asset_id=ASSET_ID)
        #: Every item id the stage was asked for, in call order.
        self.calls: list[str] = []

    async def run(self, item: EventImageDoc) -> DerivativeOutcome:
        """Answer the bound outcome for one item.

        Args:
            item: The event image whose derivative is generated.

        Returns:
            The bound outcome: the item's own verdict never depends on it.

        """
        self.calls.append(item.id)
        return self.outcome


class StageTransport(FakeControlPlane):
    """The control plane, recording the report stage into the shared timeline."""

    def __init__(self, timeline: list[str]) -> None:
        """Bind the shared stage timeline.

        Args:
            timeline: The list every stage appends to.

        """
        super().__init__()
        self.timeline = timeline

    @override
    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the stage and answer from the script.

        Args:
            request: The request the client sent.

        Returns:
            The scripted response.

        """
        self.timeline.append("report")
        return await super().__call__(request)


@dataclass(frozen=True)
class ArmHarness:
    """One item: its stored row, its seams and the wiring the arm is given."""

    store: StoreDatabase
    storage: RecordingStorage
    engine: ArmEngine
    thumbnails: FakeThumbnails
    transport: StageTransport
    batcher: ReportBatcher
    channel: ConfigChannel
    clock: CadenceClock
    settings: Settings
    sink: MemorySink
    logger: Logger
    model_set: ModelSet
    envelopes: tuple[QueueEnvelope, ...]
    event_images: EventImagesRepository
    image_faces: ImageFacesRepository
    media_assets: MediaAssetsRepository
    wiring: ArmWiring
    timeline: list[str]

    @property
    def envelope(self) -> QueueEnvelope:
        """Return the first (or only) envelope of the harness.

        Returns:
            The envelope a single-item spec drives.

        """
        return self.envelopes[0]

    def requeue(self) -> None:
        """Re-queue every row as the sweep would, so a second delivery claims it."""
        for document in self.store.get_collection(EVENT_IMAGES).documents:
            processing = document.get("processing")
            if isinstance(processing, dict):
                cast("dict[str, object]", processing)["status"] = "queued"
                cast("dict[str, object]", processing)["leaseExpiresAt"] = None
                cast("dict[str, object]", processing)["workerId"] = None

    def stored_item(self) -> Mapping[str, object]:
        """Return the one stored ``event_images`` document.

        Returns:
            The stored row, read back after the write.

        """
        stored = self.store.documents(EVENT_IMAGES)
        assert len(stored) == 1, f"one item is seeded, got {len(stored)} rows"
        return stored[0]

    def faces(self) -> tuple[Mapping[str, object], ...]:
        """Return every stored ``imageFaces`` document, in insertion order.

        Returns:
            The rows the arm wrote.

        """
        return self.store.documents(IMAGE_FACES)

    def set_max_attempts(self, max_attempts: int) -> None:
        """Replace the live configuration, as one heartbeat answer does.

        Args:
            max_attempts: The attempt ceiling the next item's stage budget spends.

        """
        current = self.channel.current
        assert current is not None, "the harness applies one configuration first"
        self.channel.current = LiveConfig(
            active_space_key=current.active_space_key,
            lease_minutes=current.lease_minutes,
            max_attempts=max_attempts,
            pause_requested=current.pause_requested,
        )


def report_bodies(harness: ArmHarness) -> list[Mapping[str, object]]:
    """Return every report body the control plane received, decoded.

    Args:
        harness: The item under test.

    Returns:
        One decoded body per POST, in the order they were sent.

    """
    bodies: list[Mapping[str, object]] = []
    for request in harness.transport.requests:
        decoded = json.loads(request.content)
        assert isinstance(decoded, dict)
        bodies.append(cast("Mapping[str, object]", decoded))
    return bodies


def _stored_row(item_id: str, **overrides: object) -> dict[str, object]:
    """Return the stored ``event_images`` row an envelope points at.

    Args:
        item_id: The row's 24-hex id, which the envelope also carries.
        **overrides: Fields to replace, as the driver stores them.

    Returns:
        A valid stored row, queued with no lease unless overridden.

    """
    fields: dict[str, object] = {"_id": ObjectId(item_id)}
    fields.update(overrides)
    return cast("dict[str, object]", documents.build_event_image_document(**fields))


def arm_harness(
    *,
    spool_dir: Path,
    environ: Mapping[str, str],
    faces: int = 1,
    item_overrides: Mapping[str, object] | None = None,
    outcome: DerivativeOutcome | None = None,
    detect_failure: BaseException | None = None,
    embed_failure: BaseException | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    item_ids: Sequence[str] | None = None,
    asset_object_key: str = ORIGINAL_KEY,
    quality: bool = True,
) -> ArmHarness:
    """Build one item (or a batch of them) and every seam the arm is driven with.

    Args:
        spool_dir: The one writable directory the storage fake downloads into.
        environ: The worker environment the ``Settings`` are validated from.
        faces: How many faces the engine answers.
        item_overrides: Fields to replace on every stored row.
        outcome: The derivative outcome the sibling stage answers.
        detect_failure: The failure the engine's ``detect`` raises.
        embed_failure: The failure the engine's ``embed_batch`` raises.
        max_attempts: The attempt ceiling the live configuration carries.
        item_ids: The rows to seed; the fixture item when unset.
        asset_object_key: The object key the seeded asset names.
        quality: Whether the detector measured the three quality signals.

    Returns:
        The harness every spec drives.

    """
    timeline: list[str] = []
    store = StoreDatabase(timeline=timeline)
    storage = RecordingStorage(spool_dir=spool_dir, timeline=timeline)
    engine = ArmEngine(
        faces=faces,
        timeline=timeline,
        detect_failure=detect_failure,
        embed_failure=embed_failure,
        quality=quality,
    )
    thumbnails = FakeThumbnails(outcome)
    transport = StageTransport(timeline)
    model_set = build_model_set(space_key=SPACE_A, dimensions=DIMENSIONS)

    sink = MemorySink()
    logger = Logger(
        sink,
        "trace",
        {
            "traceId": TRACE_ID,
            "workerId": WORKER_ID,
            "tenantId": documents.TENANT_ID,
            "eventId": documents.EVENT_ID,
        },
    )
    handle_clock = FixedInstantClock(ARM_INSTANT)
    handle = tenant_repo(documents.TENANT_ID, store, clock=handle_clock, logger=logger)
    event_images = EventImagesRepository(handle)
    image_faces = ImageFacesRepository(handle)
    media_assets = MediaAssetsRepository(handle)

    channel = ConfigChannel(logger=logger)
    channel.current = LiveConfig(
        active_space_key=SPACE_A,
        lease_minutes=LEASE_MINUTES,
        max_attempts=max_attempts,
        pause_requested=False,
    )
    clock = CadenceClock(ARM_INSTANT, cadence_seconds=LEASE_MINUTES * 60 / 3)
    settings = load_settings(
        {
            **dict(environ),
            "RETRY_BASE_DELAY_MS": str(RETRY_BASE_DELAY_MS),
            "RETRY_JITTER_MS": str(RETRY_JITTER_MS),
        }
    )
    api = internal_api(httpx.MockTransport(transport), logger=logger, clock=handle_clock)
    batcher = ReportBatcher(client=ReportClient(client=api, logger=logger), worker_id=WORKER_ID)

    ids = tuple(item_ids) if item_ids is not None else (ITEM_ID,)
    for item_id in ids:
        store.seed(EVENT_IMAGES, _stored_row(item_id, **dict(item_overrides or {})))
    store.seed(
        MEDIA_ASSETS,
        documents.build_media_asset_document(
            _id=ObjectId(ASSET_ID),
            storage={
                "objectKey": asset_object_key,
                "bytes": len(ORIGINAL_PAYLOAD),
                "contentType": "image/png",
            },
        ),
    )
    storage.seed("originals", asset_object_key, ORIGINAL_PAYLOAD)

    envelopes = tuple(
        build_queue_envelope(
            kind="event_image",
            id=item_id,
            tenant_id=documents.TENANT_ID,
            event_id=documents.EVENT_ID,
            trace_id=TRACE_ID,
            space_key=SPACE_A,
            attempt=0,
        )
        for item_id in ids
    )
    wiring = ArmWiring(
        storage=storage,
        engine=engine,
        model_set=model_set,
        face_settings=build_face_settings(active_space_key=SPACE_A, min_det_score=0.5),
        event_images=event_images,
        image_faces=image_faces,
        media_assets=media_assets,
        thumbnails=thumbnails,
        reports=batcher,
        channel=channel,
        clock=clock,
        rng=seeded_random(RETRY_SEED),
        settings=settings,
        logger=logger,
        worker_id=WORKER_ID,
    )
    return ArmHarness(
        store=store,
        storage=storage,
        engine=engine,
        thumbnails=thumbnails,
        transport=transport,
        batcher=batcher,
        channel=channel,
        clock=clock,
        settings=settings,
        sink=sink,
        logger=logger,
        model_set=model_set,
        envelopes=envelopes,
        event_images=event_images,
        image_faces=image_faces,
        media_assets=media_assets,
        wiring=wiring,
        timeline=timeline,
    )
