"""One match run, wired for the pipeline: every seam injected, every row stored.

Contract: `docs/Notification and Database Design.md` §17.2 (the registry row that
fixes the index, the path, the width and the thresholds), §17.4 (the one
``$vectorSearch`` pipeline, the recovered cosine and the run-start watermark),
§17.5 (the ``face_matches`` document and its unique key) and §20.4 (the platform
singleton), `docs/API Contract.md` §10.3.1 (constraint C3: the search runs inside
MongoDB and the worker receives decisions, not candidate sets) and §10.4 (the
envelope's ``match_incremental`` kind carries the ``profileId``), and
`docs/CONVENTIONS.md` §1.2 (the closed write surface), §1.3 (every filter carries
the tenant) and §7 (every seam is injected).

The harness carries the doubles the card asks for:

- ``store`` — the applying in-memory MongoDB of ``fakes.mongo_store``, so the
  aggregation is read back as the pipeline the repository sent, the upsert is read
  back as stored documents, and ``reads`` proves no candidate set was loaded;
- ``clock`` — a clock that stamps every ``now()`` read into the shared timeline and
  advances by a fixed step, which is what makes "the run start instant is captured
  before the query" measurable and what makes a run-end watermark distinguishable
  from a run-start one;
- ``channel`` — the live configuration, so the attempt cap is read per run.

The seeded documents are the registry row, the platform singleton, the attendee
profile and the selfie; the answered rows are the projected decisions the search
would return, which at this layer is the only thing a search can hand back.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

from bson import ObjectId
from factories import (
    build_attendee_event_profile,
    build_decision_row,
    build_face_model,
    build_face_settings,
    build_platform_settings,
    build_queue_envelope,
    build_selfie,
    build_thresholds,
)
from factories import mongo as documents
from fakes.mongo import FixedInstantClock
from fakes.mongo_store import StoreCollection, StoreDatabase
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.envelope import QueueEnvelope, QueueKind
from openpic_worker.contracts.faces import encode_embedding
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.match import MatchWiring
from openpic_worker.repositories.base import platform_repo, tenant_repo
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    FACE_MATCHES,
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

from fixtures.determinism import seeded_random

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from openpic_worker.contracts.work_items import (
        AttendeeEventProfileDoc,
        FaceModelDoc,
        PlatformSettingsDoc,
        SelfieDoc,
    )
    from openpic_worker.repositories.bson_types import Binary

__all__ = [
    "ARM_INSTANT",
    "EVENT_ID",
    "ITEM_IMAGE_ID",
    "LOOKBACK_SECONDS",
    "MATCH_LIMIT",
    "MAX_ATTEMPTS",
    "MIN_DET_SCORE",
    "PROFILE_ID",
    "RETRY_BASE_DELAY_MS",
    "RETRY_SEED",
    "SELFIE_ID",
    "SPACE_KEY",
    "STRONG_MATCH",
    "TENANT_ID",
    "THRESHOLD",
    "VECTOR",
    "MatchHarness",
    "ProfileCase",
    "RunClock",
    "decision_row",
    "incremental_harness",
    "match_harness",
]

#: The instant every run starts at; the clock's first ``now()`` answers it.
ARM_INSTANT = datetime(2026, 12, 4, 11, 0, tzinfo=UTC)

#: The tenant and the event the handle, the envelope and every row agree on.
TENANT_ID = documents.TENANT_ID
EVENT_ID = documents.EVENT_ID

#: The attendee profile the run projects and the selfie it searches with.
PROFILE_ID = documents.hex_id("profile")
SELFIE_ID = documents.hex_id("selfie")

#: The selfie a superseded profile points at instead of the run's own.
SUPERSEDING_SELFIE_ID = documents.hex_id("superseding-selfie")

#: The event image every answered decision names.
ITEM_IMAGE_ID = documents.hex_id("event-image")

#: The embedding space, its width and the derived vector path (schema §17.2).
SPACE_KEY = documents.SPACE_KEY
DIMENSIONS = 512
VECTOR_PATH = f"vectors.{SPACE_KEY}"
VECTOR_INDEX_NAME = f"imageFaces_vec_{SPACE_KEY}"

#: The registry row's match threshold and the detector floor the platform sets.
THRESHOLD = 0.38
STRONG_MATCH = 0.55
MIN_DET_SCORE = 0.5

#: The hard cap on decisions per query (schema §17.4).
MATCH_LIMIT = 100

#: The attempt ceiling the live configuration carries (schema §18.2).
MAX_ATTEMPTS = 3

#: The two host timing knobs the stage budget spends: 250 ms doubling, no jitter.
RETRY_BASE_DELAY_MS = 250
RETRY_JITTER_MS = 0

#: The seed the jitter draws from, fixed so one run replays value for value.
RETRY_SEED = 20261204

#: The lookback the incremental arm subtracts from the profile watermark (Q2b).
LOOKBACK_SECONDS = 300

#: The query vector: a 512-wide float32 BinData, the form the index accepts.
VECTOR = encode_embedding(
    tuple(position / 512 for position in range(DIMENSIONS)), dimensions=DIMENSIONS
)


def decision_row(
    *,
    image_id: str = ITEM_IMAGE_ID,
    face_index: int = 0,
    cosine: float = 0.8123,
    box: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Return one projected decision row, as the aggregation's ``$project`` answers it.

    The mapping itself is the factories package's, so this module projects a
    decision instead of writing one (conventions §4).

    Args:
        image_id: The event image the face was found in, as an ``ObjectId``.
        face_index: The face's index within that image.
        cosine: The recovered cosine the pipeline computed.
        box: The bounding box, ``{x, y, w, h}``, when the spec wants one.

    Returns:
        The four projected fields and nothing else.

    """
    return build_decision_row(image_id=image_id, cosine=cosine, face_index=face_index, box=box)


class RunClock:
    """A clock that records every read in the shared timeline and advances.

    ``now()`` appends ``"now"`` to the timeline **and** answers the next instant
    of a fixed sequence, so a spec can measure both things the watermark contract
    needs: that the run-start instant is read before the query is issued, and that
    it is not the instant the run ends at. ``sleep`` records the delay and
    advances, so a retry backoff never waits for real.
    """

    def __init__(
        self,
        start: datetime,
        *,
        step_seconds: float = 1.0,
        timeline: list[str] | None = None,
    ) -> None:
        """Bind the first instant, the per-read step and the shared timeline.

        Args:
            start: The instant the first ``now()`` answers.
            step_seconds: How far each ``now()`` read advances the clock.
            timeline: The shared stage timeline, when order is measured.

        """
        self._start = start
        self._step = timedelta(seconds=step_seconds)
        self._elapsed = timedelta(0)
        self.timeline = timeline if timeline is not None else []
        #: Every instant this clock answered, in read order.
        self.instants: list[datetime] = []
        #: Every delay a caller asked for, in the order it asked.
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        """Return the next instant and record the read.

        Returns:
            The cursor's instant before this read advanced it.

        """
        instant = self._start + self._elapsed
        self.instants.append(instant)
        self.timeline.append("now")
        self._elapsed += self._step
        return instant

    def monotonic(self) -> float:
        """Return the virtual seconds elapsed since the start, without advancing.

        Returns:
            The elapsed seconds.

        """
        return self._elapsed.total_seconds()

    async def sleep(self, seconds: float) -> None:
        """Record the delay and advance the virtual clock instead of waiting.

        Args:
            seconds: The delay to record.

        """
        self.sleeps.append(seconds)
        self._elapsed += timedelta(seconds=seconds)


@dataclass(frozen=True)
class MatchHarness:
    """One run: its stored rows, its seams and the wiring the run is given."""

    store: StoreDatabase
    clock: RunClock
    channel: ConfigChannel
    settings: Settings
    sink: MemorySink
    logger: Logger
    wiring: MatchWiring
    envelope: QueueEnvelope
    profile: AttendeeEventProfileDoc
    selfie: SelfieDoc
    model: FaceModelDoc
    platform: PlatformSettingsDoc
    query_vector: Binary
    selfies: SelfiesRepository
    timeline: list[str]

    @property
    def face_collection(self) -> StoreCollection:
        """Return the ``imageFaces`` collection the search was issued on.

        Returns:
            The applying collection, which records every pipeline and every read.

        """
        return self.store.get_collection(IMAGE_FACES)

    @property
    def pipelines(self) -> tuple[list[dict[str, object]], ...]:
        """Return every aggregation the run issued, in issue order.

        Returns:
            The recorded pipelines.

        """
        return tuple(cast("list[dict[str, object]]", p) for p in self.face_collection.aggregates)

    @property
    def pipeline(self) -> list[dict[str, object]]:
        """Return the single aggregation a completed run issued.

        Returns:
            The recorded pipeline.

        """
        pipelines = self.pipelines
        assert len(pipelines) == 1, f"one run issues one aggregation, got {len(pipelines)}"
        return pipelines[0]

    def stored_matches(self) -> tuple[Mapping[str, object], ...]:
        """Return every stored ``face_matches`` document, in insertion order.

        Returns:
            The rows the run wrote.

        """
        return self.store.documents(FACE_MATCHES)

    def stored_profile(self) -> Mapping[str, object]:
        """Return the one stored ``attendee_event_profiles`` document.

        Returns:
            The profile, read back after the run.

        """
        stored = self.store.documents(ATTENDEE_EVENT_PROFILES)
        assert len(stored) == 1, f"one profile is seeded, got {len(stored)} rows"
        return stored[0]

    def set_max_attempts(self, max_attempts: int) -> None:
        """Replace the live configuration, as one heartbeat answer does.

        Args:
            max_attempts: The attempt ceiling the next run's stage budget spends.

        """
        current = self.channel.current
        assert current is not None, "the harness applies one configuration first"
        self.channel.current = LiveConfig(
            active_space_key=current.active_space_key,
            lease_minutes=current.lease_minutes,
            max_attempts=max_attempts,
            pause_requested=current.pause_requested,
        )


def _profile(
    *,
    match_count: int,
    watermark: datetime | None,
    active_selfie_id: str | None,
) -> AttendeeEventProfileDoc:
    """Build the attendee profile the run reads its watermark from.

    Args:
        match_count: The stored number of matches before the run.
        watermark: The profile's last match run instant, or ``None``.
        active_selfie_id: The selfie the profile currently points at.

    Returns:
        The validated profile.

    """
    return build_attendee_event_profile(
        id=PROFILE_ID,
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        status="ready",
        active_selfie_id=active_selfie_id,
        match_count=match_count,
        last_match_run_at=watermark,
        created_at=ARM_INSTANT - timedelta(days=1),
        updated_at=ARM_INSTANT - timedelta(days=1),
    )


def _pointer(*, selfie_state: str, active_selfie_pointer: str) -> str | None:
    """Return the profile's stored ``activeSelfieId`` for the harness's knobs.

    Args:
        selfie_state: The selfie row's state; ``superseded`` implies a pointer at
            the superseding selfie.
        active_selfie_pointer: ``selfie``, ``none`` or ``other``.

    Returns:
        The selfie id the profile points at, or ``None``.

    """
    if active_selfie_pointer == "none":
        return None
    if selfie_state == "superseded" or active_selfie_pointer == "other":
        return SUPERSEDING_SELFIE_ID
    return SELFIE_ID


def _selfie(*, is_active: bool) -> SelfieDoc:
    """Build the selfie whose stored vector is the query and whose subject is the match.

    Args:
        is_active: Whether the selfie is still the profile's active one.

    Returns:
        The validated selfie.

    """
    return build_selfie(
        id=SELFIE_ID,
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        profile_id=PROFILE_ID,
        space_key=SPACE_KEY,
        is_active=is_active,
        created_at=ARM_INSTANT - timedelta(hours=1),
    )


def match_harness(
    *,
    environ: Mapping[str, str],
    kind: QueueKind = QueueKind.selfie,
    decisions: Sequence[Mapping[str, object]] = (),
    match_count: int = 0,
    watermark: datetime | None = None,
    selfie_state: str = "active",
    model_overrides: Mapping[str, object] | None = None,
    platform_overrides: Mapping[str, object] | None = None,
    query_vector: Binary | None = None,
    seeded_faces: Sequence[Mapping[str, object]] = (),
    start: datetime = ARM_INSTANT,
) -> MatchHarness:
    """Build one run: its rows, its seams and the wiring the run is given.

    Args:
        environ: The worker environment the ``Settings`` are validated from.
        kind: The envelope's work kind; it selects the watermark rule.
        decisions: The projected rows the search answers.
        match_count: The stored matches before the run.
        watermark: The profile's ``lastMatchRunAt``, or ``None`` on a first run.
        selfie_state: ``active`` for a live selfie, ``inactive`` for a withdrawn
            one, or ``superseded`` when the profile points at another selfie.
        model_overrides: Fields to replace on the registry row.
        platform_overrides: Fields to replace on the platform singleton.
        query_vector: The vector the run searches with; the fixture's own when unset.
        seeded_faces: ``imageFaces`` documents to store, so a spec can prove none
            of them is read into Python.
        start: The instant the run starts at, so a later run can be told from an
            earlier one.

    Returns:
        The harness every spec drives.

    """
    timeline: list[str] = []
    store = StoreDatabase(timeline=timeline)
    sink = MemorySink()
    # Boot-shaped on purpose (ADR-0029): the process logger carries no item scope,
    # so every item-scoped line only exists because the item's entry binds it.
    logger = Logger(
        sink,
        "trace",
        {
            "traceId": "trace-under-test",
            "workerId": "worker-under-test",
        },
    )
    clock = RunClock(start, timeline=timeline)
    handle_clock = FixedInstantClock(start)
    settings = load_settings(
        {
            **dict(environ),
            "RETRY_BASE_DELAY_MS": str(RETRY_BASE_DELAY_MS),
            "RETRY_JITTER_MS": str(RETRY_JITTER_MS),
            "INCREMENTAL_LOOKBACK_SECONDS": str(LOOKBACK_SECONDS),
        }
    )
    channel = ConfigChannel(logger=logger)
    channel.current = LiveConfig(
        active_space_key=SPACE_KEY,
        lease_minutes=7,
        max_attempts=MAX_ATTEMPTS,
        pause_requested=False,
    )

    profile = _profile(
        match_count=match_count,
        watermark=watermark,
        active_selfie_id=(SELFIE_ID if selfie_state != "superseded" else SUPERSEDING_SELFIE_ID),
    )
    selfie = _selfie(is_active=selfie_state != "inactive")
    model = build_face_model(
        model_key="arcface_r100_512",
        role="recognition",
        space_key=SPACE_KEY,
        vector_path=VECTOR_PATH,
        dimensions=DIMENSIONS,
        similarity="dotProduct",
        vector_index_name=VECTOR_INDEX_NAME,
        thresholds=build_thresholds(match=THRESHOLD, strong_match=STRONG_MATCH, review_floor=0.3),
        status="active",
    ).model_copy(update=dict(model_overrides or {}))
    platform = build_platform_settings(
        face=build_face_settings(
            active_space_key=SPACE_KEY,
            match_limit=MATCH_LIMIT,
            min_det_score=MIN_DET_SCORE,
            exact_search=False,
        )
    ).model_copy(update=dict(platform_overrides or {}))

    store.seed(
        FACE_MODELS,
        documents.build_face_model_document(
            modelKey=model.model_key,
            spaceKey=model.space_key,
            vectorPath=model.vector_path,
            dimensions=model.dimensions,
            vectorIndexName=model.vector_index_name,
            thresholds={
                "match": model.thresholds.match,
                "strongMatch": model.thresholds.strong_match,
                "reviewFloor": model.thresholds.review_floor,
            },
            status="active",
        ),
    )
    store.seed(
        PLATFORM_SETTINGS,
        documents.build_platform_settings_document(
            face={
                "activeSpaceKey": platform.face.active_space_key,
                "matchLimit": platform.face.match_limit,
                "minDetScore": platform.face.min_det_score,
                "exactSearch": platform.face.exact_search,
            }
        ),
    )
    store.seed(
        ATTENDEE_EVENT_PROFILES,
        documents.build_attendee_event_profile_document(
            _id=ObjectId(PROFILE_ID),
            status="ready",
            activeSelfieId=ObjectId(profile.active_selfie_id or SELFIE_ID),
            matchCount=match_count,
            lastMatchRunAt=watermark,
        ),
    )
    store.seed(
        SELFIES,
        documents.build_selfie_document(
            _id=ObjectId(SELFIE_ID),
            profileId=ObjectId(PROFILE_ID),
            spaceKey=SPACE_KEY,
            isActive=selfie.is_active,
        ),
    )
    for face in seeded_faces:
        store.seed(IMAGE_FACES, face)
    store.get_collection(IMAGE_FACES).answer_aggregate(*decisions)

    tenant = tenant_repo(TENANT_ID, store, clock=handle_clock, logger=logger)
    platform_handle = platform_repo(store, logger=logger)
    selfies = SelfiesRepository(tenant)
    wiring = MatchWiring(
        face_models=FaceModelsRepository(platform_handle),
        platform_settings=PlatformSettingsRepository(platform_handle),
        image_faces=ImageFacesRepository(tenant),
        face_matches=FaceMatchesRepository(tenant),
        profiles=ProfilesRepository(tenant),
        channel=channel,
        clock=clock,
        rng=seeded_random(RETRY_SEED),
        settings=settings,
        logger=logger,
    )
    envelope = build_queue_envelope(
        kind=kind,
        id=PROFILE_ID if kind is QueueKind.match_incremental else SELFIE_ID,
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        space_key=SPACE_KEY,
        trace_id="trace-under-test",
        attempt=0,
    )
    return MatchHarness(
        store=store,
        clock=clock,
        channel=channel,
        settings=settings,
        sink=sink,
        logger=logger,
        wiring=wiring,
        envelope=envelope,
        profile=profile,
        selfie=selfie,
        model=model,
        platform=platform,
        query_vector=query_vector if query_vector is not None else VECTOR,
        selfies=selfies,
        timeline=timeline,
    )


@dataclass(frozen=True)
class ProfileCase:
    """The stored profile, selfie and vector state one incremental spec seeds.

    The defaults are the healthy case: a seeded ``ready`` profile pointing at an
    ``active`` selfie that carries its stored vector.
    """

    profile_state: str = "present"
    profile_status: str = "ready"
    active_selfie_pointer: str = "selfie"
    selfie_state: str = "active"
    vector_state: str = "stored"


def _applied(harness: MatchHarness, *, case: ProfileCase) -> None:
    """Apply one :class:`ProfileCase` to the harness's stored documents.

    The rows are still the factories' output; the case replaces only the fields
    the incremental arm resolves — the profile's state and pointer, the selfie's
    liveness and the presence of its vector — so a spec can seed a state the
    ``match_harness`` knobs do not cover.

    Args:
        harness: The run under test.
        case: The stored state the run must see.

    """
    profiles = harness.store.get_collection(ATTENDEE_EVENT_PROFILES).documents
    if case.profile_state == "absent":
        profiles.clear()
    elif profiles:
        profile = cast("dict[str, object]", profiles[0])
        profile["status"] = case.profile_status
        pointer = _pointer(
            selfie_state=case.selfie_state,
            active_selfie_pointer=case.active_selfie_pointer,
        )
        profile["activeSelfieId"] = ObjectId(pointer) if pointer is not None else None
    selfies = harness.store.get_collection(SELFIES).documents
    if case.selfie_state == "absent":
        selfies.clear()
    elif selfies:
        selfie = cast("dict[str, object]", selfies[0])
        selfie["isActive"] = case.selfie_state != "inactive"
        if case.vector_state == "stored":
            selfie["embedding"] = VECTOR
        else:
            selfie.pop("embedding", None)


def incremental_harness(
    *,
    environ: Mapping[str, str],
    decisions: Sequence[Mapping[str, object]] = (),
    match_count: int = 0,
    watermark: datetime | None = None,
    case: ProfileCase | None = None,
    lookback_seconds: int = LOOKBACK_SECONDS,
    start: datetime = ARM_INSTANT,
) -> MatchHarness:
    """Build one ``match_incremental`` run over a full :class:`ProfileCase`.

    Args:
        environ: The worker environment the ``Settings`` are validated from.
        decisions: The projected rows the search answers.
        match_count: The stored matches before the run.
        watermark: The profile's stored ``lastMatchRunAt``.
        case: The stored profile, selfie and vector state; the healthy one when
            unset.
        lookback_seconds: The configured lookback; a value other than the
            documented default rebuilds the ``Settings`` the run is given.
        start: The instant the run starts at.

    Returns:
        The harness whose envelope names the profile.

    """
    harness = match_harness(
        environ=environ,
        kind=QueueKind.match_incremental,
        decisions=decisions,
        match_count=match_count,
        watermark=watermark,
        start=start,
    )
    _applied(harness, case=case if case is not None else ProfileCase())
    if lookback_seconds == LOOKBACK_SECONDS:
        return harness
    settings = load_settings(
        {
            **dict(environ),
            "RETRY_BASE_DELAY_MS": str(RETRY_BASE_DELAY_MS),
            "RETRY_JITTER_MS": str(RETRY_JITTER_MS),
            "INCREMENTAL_LOOKBACK_SECONDS": str(lookback_seconds),
        }
    )
    return replace(harness, settings=settings, wiring=replace(harness.wiring, settings=settings))
