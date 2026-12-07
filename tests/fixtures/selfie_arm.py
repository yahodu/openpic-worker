"""One ``selfie`` item, wired for the arm: every seam injected, every stage seen.

Contract: `docs/CONVENTIONS.md` §1.2 (the closed write surface), §6.2 (one
``info`` line per item completion), §6.3 (one report client and batcher per
claimed envelope, on a logger bound to that envelope), §7 (every seam injected)
and §9 (an embedding is biometric data), the schema's §16.4 (the selfie
document), §17.2/§17.4 (the registry row and the query vector) and §18.2 (the
durable ``processing`` state), and `docs/API Contract.md` §10.3.1 (the claim),
§10.3.2 (the report item) and §10.4 (``q:selfie`` drains first).

The harness is one item, or several, and it carries the instrumented doubles the
card asks for:

- ``store`` — the applying in-memory MongoDB of ``fakes.mongo_store``, so a write
  is measured as a stored document and as a touched path;
- ``storage`` — the recording object store, whose ``timeline`` is the shared one;
- ``engine`` — the process engine seam: async ``detect`` and one async
  ``embed_batch`` per image, each appending its stage to the shared timeline;
- ``liveness`` — the liveness seam: one scripted verdict per run, its call
  recorded in the same timeline;
- ``transport`` — the control plane behind the signed client, so the report item
  and its answer are read off the wire and never off an implementation detail.

``timeline`` is one list every double appends to, which is what makes "the stage
order is fixed" a measured property: no single double can describe the order on
its own.

``SelfieScript`` is the one value a spec varies: how many faces the detector
answers, the largest face's side, its blur score, the uploaded image's colour and
the liveness verdict or the failure its seam raises. A solid-colour PNG is the
upload, so the gate's brightness
band is measured on a real decoded image and never on a scripted number; a dark,
a mid-grey and a blown-out upload make "outside the band" the photograph's own
property (schema §16.4 ``quality.brightnessScore``).

Every case carries its own tenant, event, selfie, profile and asset, and its own
report batcher built by ``pipeline.stages.reporter_for_envelope`` over one
process-wide ``InternalApiClient`` and one process logger, so the per-envelope
binding of conventions §6.3 is measured rather than assumed.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, cast, override

import httpx
from bson import ObjectId
from factories import build_decision_row, build_face_settings, build_queue_envelope
from factories import mongo as documents
from factories.images import solid_png
from factories.inference import DIMENSIONS, SPACE_A
from fakes.api_control_plane import FakeControlPlane
from fakes.mongo import FixedInstantClock
from fakes.mongo_store import StoreDatabase
from fakes.recording_storage import RecordingStorage
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.contracts.report import SelfieReportLiveness
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.arms.selfie import SelfieArmWiring
from openpic_worker.pipeline.match import MatchWiring
from openpic_worker.pipeline.stages import reporter_for_envelope
from openpic_worker.repositories.base import platform_repo, tenant_repo
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    FACE_MATCHES,
    FACE_MODELS,
    IMAGE_FACES,
    MEDIA_ASSETS,
    PLATFORM_SETTINGS,
    SELFIES,
)
from openpic_worker.repositories.face_matches import FaceMatchesRepository
from openpic_worker.repositories.face_models import FaceModelsRepository
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.media_assets import MediaAssetsRepository
from openpic_worker.repositories.platform_settings import PlatformSettingsRepository
from openpic_worker.repositories.profiles import ProfilesRepository
from openpic_worker.repositories.selfies import SelfiesRepository
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig

from fixtures import selfie_constants as _constants
from fixtures.api_builders import internal_api
from fixtures.determinism import seeded_random
from fixtures.inference_contract import build_model_set

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from openpic_worker.adapters.api.report import ReportBatcher
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.inference.registry import ModelSet

__all__ = [
    "ARM_INSTANT",
    "BRIGHT_RGB",
    "DARK_RGB",
    "INSIDE_BAND_RGB",
    "LEASE_MINUTES",
    "MAX_ATTEMPTS",
    "ORIGINAL_KEY",
    "QUALITY_ENV",
    "RETRY_BASE_DELAY_MS",
    "RETRY_JITTER_MS",
    "SELFIE_VECTOR_SENTINEL",
    "SPACE_KEY",
    "TRACE_ID",
    "WORKER_ID",
    "FakeLiveness",
    "SelfieCase",
    "SelfieClock",
    "SelfieEngine",
    "SelfieHarness",
    "SelfieScript",
    "StageTransport",
    "report_bodies",
    "selfie_case",
    "selfie_harness",
]

#: The instant every injected clock answers, so a lease instant is exact.
ARM_INSTANT = _constants.ARM_INSTANT

#: The worker id the handle, the envelope and every line agree on.
WORKER_ID = _constants.WORKER_ID

#: The trace id every recorded line carries (conventions §6.3).
TRACE_ID = _constants.TRACE_ID

#: The lease window the live configuration carries; never a literal in the arm.
LEASE_MINUTES = _constants.LEASE_MINUTES

#: The attempt ceiling the live configuration carries (schema §18.2).
MAX_ATTEMPTS = _constants.MAX_ATTEMPTS

#: The two host timing knobs the stage budget spends: 250 ms doubling, no jitter,
#: so the awaited delays are the literal ``[0.25, 0.5]``.
RETRY_BASE_DELAY_MS = _constants.RETRY_BASE_DELAY_MS
RETRY_JITTER_MS = _constants.RETRY_JITTER_MS

#: The seed the jitter draws from, fixed so one run replays value for value.
RETRY_SEED = _constants.RETRY_SEED

#: The embedding space the fixture registry serves.
SPACE_KEY = _constants.SPACE_KEY

#: The content-addressed key the fixture original lives under (ADR-0013 grammar).
ORIGINAL_KEY = _constants.ORIGINAL_KEY

#: An unmistakable element the stored vector carries, so a spec can prove the
#: embedding (or any form of it) never reached a log line (§6.5).
SELFIE_VECTOR_SENTINEL = _constants.SELFIE_VECTOR_SENTINEL

#: The three solid uploads the gate's brightness band is measured on.
DARK_RGB = _constants.DARK_RGB

#: A mid-grey upload, inside the configured band.
INSIDE_BAND_RGB = _constants.INSIDE_BAND_RGB

#: A blown-out upload, above the configured band.
BRIGHT_RGB = _constants.BRIGHT_RGB

#: The quality-gate knobs every spec configures, so no spec depends on a default:
#: a 100-pixel minimum face, a 0.3 blur floor and a 0.2-0.9 brightness band.
QUALITY_ENV: dict[str, str] = _constants.QUALITY_ENV


@dataclass(frozen=True)
class SelfieCase:
    """One selfie item: its tenant, event, selfie, profile and asset ids."""

    tenant_id: str
    event_id: str
    selfie_id: str
    profile_id: str
    asset_id: str


def selfie_case(label: str) -> SelfieCase:
    """Return one case whose every identifier is derived from ``label``.

    Args:
        label: A short, unique case label.

    Returns:
        The five 24-hex ids the case's documents and envelope share.

    """
    return SelfieCase(
        tenant_id=documents.hex_id(f"tenant-{label}"),
        event_id=documents.hex_id(f"event-{label}"),
        selfie_id=documents.hex_id(f"selfie-{label}"),
        profile_id=documents.hex_id(f"profile-{label}"),
        asset_id=documents.hex_id(f"selfie-asset-{label}"),
    )


#: The one-item case every single-item spec drives, matching the factory ids.
DEFAULT_CASE = SelfieCase(
    tenant_id=documents.TENANT_ID,
    event_id=documents.EVENT_ID,
    selfie_id=documents.hex_id("selfie"),
    profile_id=documents.hex_id("profile"),
    asset_id=documents.hex_id("selfie-asset"),
)


@dataclass(frozen=True)
class SelfieScript:
    """What one item's seams are scripted to answer, as one value."""

    faces: int = 1
    face_side: float = 200.0
    blur: float | None = 0.9
    image_rgb: tuple[int, int, int] = INSIDE_BAND_RGB
    verdict: SelfieReportLiveness | None = None
    liveness_failure: BaseException | None = None
    detect_failure: BaseException | None = None
    embed_failure: BaseException | None = None


class SelfieClock:
    """The injected clock: it parks the lease cadence and can step its instant.

    Contract: `docs/CONVENTIONS.md` §3 — time comes from an injected ``Clock``.
    The lease renewal parks for the whole item, the retry backoff returns so the
    attempt count is observable, and ``step_seconds`` makes ``now()`` advance on
    every read, so "the report carries the match's own start instant" is a
    measured property: a second read answers a later instant.
    """

    def __init__(
        self, start: datetime, *, cadence_seconds: float, step_seconds: float = 0.0
    ) -> None:
        """Bind the base instant, the delay that parks and the per-read step.

        Args:
            start: The instant the first ``now()`` read answers.
            cadence_seconds: The lease renewal interval the guard will ask for.
            step_seconds: How far each ``now()`` read moves the answered instant.

        """
        self._start = start
        self._cadence = cadence_seconds
        self._step = timedelta(seconds=step_seconds)
        self._elapsed = timedelta(0)
        #: The wait the lease cadence parks on; never set, so only a cancellation ends it.
        self._parked = asyncio.Event()
        #: Every delay a caller asked for, in the order it asked.
        self.sleeps: list[float] = []
        #: How many times ``now()`` was read, so a spec knows the step applied.
        self.now_reads = 0

    def now(self) -> datetime:
        """Return the base instant moved by the reads already served.

        Returns:
            The instant this read answers; the next read is ``step_seconds`` later.

        """
        instant = self._start + self._step * self.now_reads
        self.now_reads += 1
        return instant

    def monotonic(self) -> float:
        """Return the virtual seconds the awaited backoffs advanced.

        Returns:
            The seconds every non-cadence delay has advanced the virtual clock by.

        """
        return self._elapsed.total_seconds()

    async def sleep(self, seconds: float) -> None:
        """Record the delay and either park on it or advance the virtual clock.

        Args:
            seconds: The delay the caller asked for; the lease cadence parks.

        """
        self.sleeps.append(seconds)
        if self._cadence and abs(seconds - self._cadence) <= 1e-9:
            # The lease cadence parks until the item's stop signal cancels the
            # guard, exactly as the production clock's sleep would: the guard must
            # not spin, and no renewal may be observed before the item is done.
            await self._parked.wait()
            return
        self._elapsed += timedelta(seconds=seconds)

    def backoff_seconds(self) -> list[float]:
        """Return every delay except the parked lease cadence.

        Returns:
            The retry delays the item's stages asked for, in order.

        """
        return [delay for delay in self.sleeps if abs(delay - self._cadence) > 1e-9]


def _detection(index: int, *, side: float, blur: float | None) -> FaceDetection:
    """Return the ``index``-th scripted detection, largest first.

    Args:
        index: The face's position in the scripted answer.
        side: The largest face's side, in source pixels; each following face is
            a quarter smaller, so the area order is the scripted order.
        blur: The measured blur score, or ``None`` when nothing was measured.

    Returns:
        A detection whose box is square, so the "minimum pixel size" reading is
        the same whichever side a reader measures.

    """
    extent = side / (4**index)
    return FaceDetection(
        box=BoundingBox(x=float(index) * 4.0, y=0.0, width=extent, height=extent),
        score=0.95 - index * 0.01,
        landmark_quality=0.9 if blur is not None else None,
        blur_score=blur,
        yaw_pitch_roll=(0.0, 0.0, 0.0) if blur is not None else None,
    )


def _vector(dimensions: int, index: int) -> tuple[float, ...]:
    """Return a deterministic, un-normalised vector with a known sentinel.

    Args:
        dimensions: The model's embedding width.
        index: The face's position, so two faces never share a vector.

    Returns:
        The raw vector the engine answers; its last element is
        ``SELFIE_VECTOR_SENTINEL``.

    """
    body = tuple(0.001 * (position + index + 1) for position in range(dimensions - 1))
    return (*body, SELFIE_VECTOR_SENTINEL)


class SelfieEngine:
    """The process engine seam: scripted faces, recorded stages, bindable failures."""

    def __init__(
        self,
        *,
        faces: int,
        side: float,
        blur: float | None,
        timeline: list[str],
        space_key: str = SPACE_KEY,
        dimensions: int = DIMENSIONS,
        detect_failure: BaseException | None = None,
        embed_failure: BaseException | None = None,
    ) -> None:
        """Bind the scripted faces, the shared timeline and the optional failures.

        Args:
            faces: How many faces every ``detect`` answers.
            side: The largest face's side in source pixels.
            blur: The measured blur score, or ``None`` when nothing was measured.
            timeline: The shared stage timeline.
            space_key: The space the answered vectors name.
            dimensions: The width of the answered vectors.
            detect_failure: The failure ``detect`` raises instead of answering.
            embed_failure: The failure ``embed_batch`` raises instead of answering.

        """
        self.faces = faces
        self.side = side
        self.blur = blur
        self.timeline = timeline
        self.space_key = space_key
        self.dimensions = dimensions
        self.detect_failure = detect_failure
        self.embed_failure = embed_failure
        self.detects = 0
        self.embeds = 0
        #: How many detections each ``embed_batch`` call was given, in call order.
        self.embedded_counts: list[int] = []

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
        return tuple(
            _detection(index, side=self.side, blur=self.blur) for index in range(self.faces)
        )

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
        self.embedded_counts.append(len(detections))
        if self.embed_failure is not None:
            raise self.embed_failure
        return tuple(
            FaceEmbedding(vector=_vector(self.dimensions, index), space_key=self.space_key)
            for index, _ in enumerate(detections)
        )


class FakeLiveness:
    """The liveness seam: one scripted verdict, its calls recorded in the timeline."""

    def __init__(
        self,
        *,
        verdict: SelfieReportLiveness | None = None,
        timeline: list[str] | None = None,
        failure: BaseException | None = None,
    ) -> None:
        """Bind the verdict every call answers and the optional failure.

        Args:
            verdict: The verdict every check answers; a pass at 0.91 by default.
            timeline: The shared stage timeline.
            failure: The failure ``check`` raises instead of answering.

        """
        self.verdict = (
            verdict if verdict is not None else SelfieReportLiveness(passed=True, score=0.91)
        )
        self.timeline: list[str] = timeline if timeline is not None else []
        self.failure = failure
        #: How many times the check was asked, so a refusal proves it was skipped.
        self.calls = 0

    async def check(self, image: bytes) -> SelfieReportLiveness:
        """Answer the bound verdict for one image, after recording the stage.

        Args:
            image: The decoded image bytes.

        Returns:
            The bound liveness verdict.

        Raises:
            BaseException: The bound failure, unchanged.

        """
        del image
        self.timeline.append("liveness")
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        return self.verdict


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
class SelfieHarness:
    """Every item's stored rows, seams and wiring, and the one process around them."""

    store: StoreDatabase
    storage: RecordingStorage
    engine: SelfieEngine
    liveness: FakeLiveness
    transport: StageTransport
    sink: MemorySink
    process_logger: Logger
    settings: Settings
    channel: ConfigChannel
    clock: SelfieClock
    model_set: ModelSet
    cases: tuple[SelfieCase, ...]
    envelopes: tuple[QueueEnvelope, ...]
    batchers: tuple[ReportBatcher, ...]
    wirings: tuple[SelfieArmWiring, ...]
    timeline: list[str]

    @property
    def envelope(self) -> QueueEnvelope:
        """Return the first (or only) envelope of the harness.

        Returns:
            The envelope a single-item spec drives.

        """
        return self.envelopes[0]

    @property
    def wiring(self) -> SelfieArmWiring:
        """Return the first (or only) item's wiring.

        Returns:
            The wiring a single-item spec drives.

        """
        return self.wirings[0]

    def stored_selfie(self, index: int = 0) -> Mapping[str, object]:
        """Return one stored ``selfies`` document, read back after the write.

        Args:
            index: The case whose row is read.

        Returns:
            The stored row.

        """
        case = self.cases[index]
        for document in self.store.documents(SELFIES):
            if str(document.get("_id")) == case.selfie_id:
                return document
        message = f"the case's selfie {case.selfie_id} is not stored"
        raise AssertionError(message)

    def matches(self) -> tuple[Mapping[str, object], ...]:
        """Return every stored ``face_matches`` document, in insertion order.

        Returns:
            The rows the match wrote.

        """
        return self.store.documents(FACE_MATCHES)

    def requeue(self, index: int = 0) -> None:
        """Re-queue one row as the sweep would, so a second delivery claims it.

        Args:
            index: The case whose row is re-queued.

        """
        case = self.cases[index]
        for document in self.store.get_collection(SELFIES).documents:
            if str(document.get("_id")) != case.selfie_id:
                continue
            processing = document.get("processing")
            if isinstance(processing, dict):
                fields = cast("dict[str, object]", processing)
                fields["status"] = "queued"
                fields["leaseExpiresAt"] = None
                fields["workerId"] = None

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


def report_bodies(harness: SelfieHarness) -> list[Mapping[str, object]]:
    """Return every report body the control plane received, decoded.

    Args:
        harness: The items under test.

    Returns:
        One decoded body per POST, in the order they were sent.

    """
    bodies: list[Mapping[str, object]] = []
    for request in harness.transport.requests:
        decoded = json.loads(request.content)
        assert isinstance(decoded, dict)
        bodies.append(cast("Mapping[str, object]", decoded))
    return bodies


def selfie_harness(
    *,
    spool_dir: Path,
    environ: Mapping[str, str],
    cases: Sequence[SelfieCase] | None = None,
    script: SelfieScript | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    clock_step_seconds: float = 0.0,
    quality_thresholds: Mapping[str, str] | None = None,
    item_overrides: Mapping[str, object] | None = None,
) -> SelfieHarness:
    """Build one item (or several) and every seam the arm is driven with.

    Args:
        spool_dir: The one writable directory the storage fake downloads into.
        environ: The worker environment the ``Settings`` are validated from.
        cases: The items to seed; the single default case when unset.
        script: What the engine and the liveness seam answer; one accepted face
            with a passing check when unset.
        max_attempts: The attempt ceiling the live configuration carries.
        clock_step_seconds: How far each ``now()`` read moves the answered instant.
        quality_thresholds: Environment overrides for the quality-gate knobs; the
            fixture's configured set when unset.
        item_overrides: Fields to replace on every stored selfie row.

    Returns:
        The harness every spec drives.

    """
    acted = script if script is not None else SelfieScript()
    payload = solid_png(64, 64, acted.image_rgb)
    timeline: list[str] = []
    store = StoreDatabase(timeline=timeline)
    storage = RecordingStorage(spool_dir=spool_dir, timeline=timeline)
    engine = SelfieEngine(
        faces=acted.faces,
        side=acted.face_side,
        blur=acted.blur,
        timeline=timeline,
        detect_failure=acted.detect_failure,
        embed_failure=acted.embed_failure,
    )
    liveness = FakeLiveness(
        verdict=acted.verdict, timeline=timeline, failure=acted.liveness_failure
    )
    transport = StageTransport(timeline)
    model_set = build_model_set(space_key=SPACE_A, dimensions=DIMENSIONS)

    sink = MemorySink()
    process_logger = Logger(sink, "trace", {"traceId": TRACE_ID, "workerId": WORKER_ID})
    handle_clock = FixedInstantClock(ARM_INSTANT)

    channel = ConfigChannel(logger=process_logger)
    channel.current = LiveConfig(
        active_space_key=SPACE_A,
        lease_minutes=LEASE_MINUTES,
        max_attempts=max_attempts,
        pause_requested=False,
    )
    clock = SelfieClock(
        ARM_INSTANT, cadence_seconds=LEASE_MINUTES * 60 / 3, step_seconds=clock_step_seconds
    )
    thresholds = QUALITY_ENV if quality_thresholds is None else quality_thresholds
    settings = load_settings(
        {
            **dict(environ),
            "RETRY_BASE_DELAY_MS": str(RETRY_BASE_DELAY_MS),
            "RETRY_JITTER_MS": str(RETRY_JITTER_MS),
            **dict(thresholds),
        }
    )
    api = internal_api(httpx.MockTransport(transport), logger=process_logger, clock=handle_clock)

    platform = platform_repo(store, logger=process_logger)
    face_models = FaceModelsRepository(platform)
    platform_settings = PlatformSettingsRepository(platform)
    store.seed(
        FACE_MODELS,
        documents.build_face_model_document(
            spaceKey=SPACE_A,
            modelKey=model_set.recognition_key,
            vectorPath=model_set.vector_path,
            dimensions=model_set.dimensions,
            vectorIndexName=model_set.vector_index_name,
            status="active",
        ),
    )
    store.seed(
        PLATFORM_SETTINGS,
        documents.build_platform_settings_document(
            face={
                "activeSpaceKey": SPACE_A,
                "matchLimit": 100,
                "minDetScore": 0.5,
                "exactSearch": False,
            },
            pipeline={
                "leaseMinutes": LEASE_MINUTES,
                "maxAttempts": max_attempts,
                "sweepIntervalSeconds": 120,
            },
        ),
    )
    store.get_collection(IMAGE_FACES).answer_aggregate(
        build_decision_row(image_id=documents.hex_id("event-image"), cosine=0.91)
    )

    seeded = tuple(cases) if cases is not None else (DEFAULT_CASE,)
    envelopes: list[QueueEnvelope] = []
    batchers: list[ReportBatcher] = []
    wirings: list[SelfieArmWiring] = []
    for case in seeded:
        bound = process_logger.bind(tenantId=case.tenant_id, eventId=case.event_id)
        handle = tenant_repo(case.tenant_id, store, clock=handle_clock, logger=bound)
        selfies = SelfiesRepository(handle)
        media_assets = MediaAssetsRepository(handle)
        profiles = ProfilesRepository(handle)
        image_faces = ImageFacesRepository(handle)
        face_matches = FaceMatchesRepository(handle)

        store.seed(
            SELFIES,
            documents.build_selfie_document(
                _id=ObjectId(case.selfie_id),
                tenantId=case.tenant_id,
                eventId=ObjectId(case.event_id),
                profileId=ObjectId(case.profile_id),
                assetId=ObjectId(case.asset_id),
                **dict(item_overrides or {}),
            ),
        )
        store.seed(
            ATTENDEE_EVENT_PROFILES,
            documents.build_attendee_event_profile_document(
                _id=ObjectId(case.profile_id),
                tenantId=case.tenant_id,
                eventId=ObjectId(case.event_id),
                activeSelfieId=ObjectId(case.selfie_id),
            ),
        )
        store.seed(
            MEDIA_ASSETS,
            documents.build_media_asset_document(
                _id=ObjectId(case.asset_id),
                tenantId=case.tenant_id,
                storage={
                    "objectKey": ORIGINAL_KEY,
                    "bytes": len(payload),
                    "contentType": "image/png",
                },
            ),
        )
        storage.seed("originals", ORIGINAL_KEY, payload)

        envelope = build_queue_envelope(
            kind="selfie",
            id=case.selfie_id,
            tenant_id=case.tenant_id,
            event_id=case.event_id,
            trace_id=TRACE_ID,
            space_key=SPACE_A,
            attempt=0,
        )
        envelopes.append(envelope)
        batcher = reporter_for_envelope(
            envelope, client=api, logger=process_logger, worker_id=WORKER_ID
        )
        batchers.append(batcher)
        wirings.append(
            SelfieArmWiring(
                storage=storage,
                engine=engine,
                liveness=liveness,
                model_set=model_set,
                face_settings=build_face_settings(active_space_key=SPACE_A, min_det_score=0.5),
                selfies=selfies,
                media_assets=media_assets,
                profiles=profiles,
                match=MatchWiring(
                    face_models=face_models,
                    platform_settings=platform_settings,
                    image_faces=image_faces,
                    face_matches=face_matches,
                    profiles=profiles,
                    channel=channel,
                    clock=clock,
                    rng=seeded_random(RETRY_SEED),
                    settings=settings,
                    logger=bound,
                ),
                reports=batcher,
                channel=channel,
                clock=clock,
                rng=seeded_random(RETRY_SEED),
                settings=settings,
                logger=bound,
                worker_id=WORKER_ID,
            )
        )

    return SelfieHarness(
        store=store,
        storage=storage,
        engine=engine,
        liveness=liveness,
        transport=transport,
        sink=sink,
        process_logger=process_logger,
        settings=settings,
        channel=channel,
        clock=clock,
        model_set=model_set,
        cases=seeded,
        envelopes=tuple(envelopes),
        batchers=tuple(batchers),
        wirings=tuple(wirings),
        timeline=timeline,
    )
