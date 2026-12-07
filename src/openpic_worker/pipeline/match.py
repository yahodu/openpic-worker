"""The match run: one vector search, one bulk upsert and one watermark write.

Contract: `docs/Notification and Database Design.md` §17.2 (the registry row that
fixes the index, the path, the width and the thresholds), §17.4 (the one
``$vectorSearch`` aggregation, the post-filters in the same pipeline and the
run-start watermark), §17.5 (``face_matches`` and its unique key) and §15.3 (the
profile projection and its pointer guard), `docs/API Contract.md` §10.3.1
(constraint C3: the search runs inside MongoDB and the worker receives decisions,
not candidate sets), §10.3.3 (``vector_search_failed`` is retryable) and §10.4
(``match_incremental`` carries the ``profileId``), and `docs/CONVENTIONS.md` §1.2
(the closed write surface), §1.3 (every query carries the event), §6.2 (one
``info`` line per run, the counts at ``debug``), §6.5 (an embedding never reaches
a log line), §7 (every seam is injected) and §8 (a failure is classified, never
swallowed), plus ADR-0014 (an unmeasured value is absent) and §11.1 Q2b (the
incremental arm subtracts the configured lookback).

The builder is a pure function of the registry row and the settings, so the
aggregation's shape is asserted without a database. The runner issues that one
aggregation, converts its projected rows into validated match rows, writes them
through one unordered bulk, and advances the watermark to the instant read
**before** the query — never after it, or a face written during the query would
fall into the gap.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.face_match import FaceMatchDoc, MatchConfidence
from openpic_worker.contracts.work_items import ProfileStatus
from openpic_worker.pipeline.item_scope import item_logger
from openpic_worker.repositories.base import _object_id
from openpic_worker.repositories.face_matches import upsert_matches
from openpic_worker.repositories.image_faces import search_decisions
from openpic_worker.runtime.errors import ClassifiedError
from openpic_worker.runtime.retry import build_retry_policy, retry

if TYPE_CHECKING:
    import random
    from collections.abc import Mapping, Sequence

    from openpic_worker.config.settings import Settings
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.work_items import (
        AttendeeEventProfileDoc,
        FaceModelDoc,
        FaceSettings,
        SelfieDoc,
    )
    from openpic_worker.logging.port import Logger
    from openpic_worker.repositories.bson_types import Binary
    from openpic_worker.repositories.face_matches import FaceMatchesRepository
    from openpic_worker.repositories.face_models import FaceModelsRepository
    from openpic_worker.repositories.image_faces import ImageFacesRepository
    from openpic_worker.repositories.platform_settings import PlatformSettingsRepository
    from openpic_worker.repositories.profiles import ProfilesRepository
    from openpic_worker.runtime.clock import Clock
    from openpic_worker.runtime.config_channel import ConfigChannel
    from openpic_worker.runtime.retry import RetryPolicy

__all__ = [
    "MatchConfigError",
    "MatchOutcome",
    "MatchWiring",
    "build_match_pipeline",
    "run_match",
]

#: The one ``info`` line a completed run emits.
DONE_EVENT = "pipeline.match.done"

#: The one ``error`` line a failed search emits, carrying the taxonomy code.
FAILED_EVENT = "pipeline.match.failed"

#: The one ``debug`` line that makes a silent run diagnosable.
CANDIDATES_EVENT = "pipeline.match.candidates"

#: The one ``warn`` line a projection whose guard matched nothing emits (Q2a).
DISCARDED_EVENT = "pipeline.match_run_discarded"

#: The reason a discarded projection carries when the active selfie moved.
SUPERSEDED_REASON = "superseded_selfie"

#: The epoch a first run searches from (schema §17.4: ``?? new Date(0)``).
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

#: The stored vector is float32 BinData, so its byte width is four per dimension.
_FLOAT32_BYTES = 4


class MatchConfigError(Exception):
    """A registry row or an embedding the match stage cannot search with."""


@dataclass(frozen=True, slots=True)
class MatchWiring:
    """Every collaborator one match run is driven with (conventions §7)."""

    face_models: FaceModelsRepository
    platform_settings: PlatformSettingsRepository
    image_faces: ImageFacesRepository
    face_matches: FaceMatchesRepository
    profiles: ProfilesRepository
    channel: ConfigChannel
    clock: Clock
    rng: random.Random
    settings: Settings
    logger: Logger


@dataclass(frozen=True)
class MatchOutcome:
    """What one run did: the decisions, the inserted count and the bounds.

    No similarity scalar is carried: the cosine lands in the stored row and is
    never handed back to a caller as a value.
    """

    matched: tuple[Mapping[str, object], ...]
    inserted: int
    skipped: bool
    lower_bound: datetime
    run_started_at: datetime


def build_match_pipeline(
    *,
    model: FaceModelDoc,
    face_settings: FaceSettings,
    event_id: str,
    query_vector: Binary,
    lower_bound: datetime,
) -> Sequence[dict[str, object]]:
    """Build the one ``$vectorSearch`` aggregation a match run sends (schema §17.4).

    The search returns the normalised score ``s = (1 + cos) / 2``, while the
    registry's threshold is a cosine, so the third stage recovers
    ``cos = 2s - 1`` at the point of use; the fourth applies the threshold and
    the detector floor **after** the search, so a threshold change is a data
    change and never an index rebuild. The last stage projects the four decision
    fields only, so no vector and no candidate document crosses into Python
    (contract §10.3.1, constraint C3).

    Args:
        model: The active recognition model's registry row.
        face_settings: The platform singleton's matching tunables.
        event_id: The event the envelope names, as its 24-hex id.
        query_vector: The selfie's stored float32 BinData vector, unchanged.
        lower_bound: The exclusive ``createdAt`` bound the arm selected.

    Returns:
        The five stages, in the documented order.

    """
    return [
        {
            "$vectorSearch": {
                "index": model.vector_index_name,
                "path": model.vector_path,
                "queryVector": query_vector,
                "exact": face_settings.exact_search,
                "limit": face_settings.match_limit,
                "filter": {
                    "eventId": _object_id(event_id),
                    "createdAt": {"$gt": lower_bound},
                },
            }
        },
        {"$set": {"score": {"$meta": "vectorSearchScore"}}},
        {"$set": {"cosine": {"$subtract": [{"$multiply": ["$score", 2]}, 1]}}},
        {
            "$match": {
                "cosine": {"$gte": model.thresholds.match},
                "detScore": {"$gte": face_settings.min_det_score},
            }
        },
        {"$project": {"_id": 0, "imageId": 1, "faceIndex": 1, "cosine": 1, "bbox": 1}},
    ]


async def run_match(
    envelope: QueueEnvelope,
    *,
    profile: AttendeeEventProfileDoc,
    selfie: SelfieDoc,
    query_vector: Binary,
    wiring: MatchWiring,
) -> MatchOutcome:
    """Run one match and answer what it wrote (contract §10.3.1, schema §17.4).

    The run start instant is read before the query and stored as the watermark,
    so a face written during the query is still above the next run's bound. A
    selfie that is no longer the profile's active one is skipped without a query
    and without a write. Each MongoDB operation retries through one policy built
    from the live answer, so a changed attempt cap applies to the next run and a
    retried upsert never repeats the search.

    Args:
        envelope: The pointer message naming the selfie or the profile.
        profile: The attendee profile the run projects.
        selfie: The selfie whose vector is the query.
        query_vector: The selfie's stored float32 BinData vector.
        wiring: Every collaborator, injected rather than imported.

    Returns:
        The decisions the run consumed, the rows it inserted, whether it was
        skipped, the bound it searched from and the instant it started at.

    Raises:
        MatchConfigError: When the registry row or the embedding cannot be
            searched with, before any aggregation is issued.
        ClassifiedError: When the search or the bulk write fails; a search
            failure carries the retryable ``vector_search_failed`` code.

    """
    wiring = replace(wiring, logger=item_logger(wiring.logger, envelope))
    run_started_at = wiring.clock.now()
    if not selfie.is_active or profile.active_selfie_id != selfie.id:
        return MatchOutcome((), 0, True, EPOCH, run_started_at)

    model = await wiring.face_models.active_recognition_model(envelope.space_key)
    platform = await wiring.platform_settings.read()
    if model is None:
        message = "no active recognition model serves the envelope's space"
        raise MatchConfigError(message)
    if platform is None:
        message = "the platform settings singleton is absent"
        raise MatchConfigError(message)
    _checked(model, query_vector)

    lower_bound = _lower_bound(
        envelope.kind, profile.last_match_run_at, wiring.settings.incremental_lookback_seconds
    )
    pipeline = build_match_pipeline(
        model=model,
        face_settings=platform.face,
        event_id=envelope.event_id,
        query_vector=query_vector,
        lower_bound=lower_bound,
    )
    live = wiring.channel.current
    if live is None:
        message = "no configuration has been applied to the channel"
        raise MatchConfigError(message)
    policy = build_retry_policy(live=live, settings=wiring.settings)

    started = wiring.clock.monotonic()
    decisions = await _searched(wiring, pipeline, index_name=model.vector_index_name, policy=policy)
    wiring.logger.debug(
        CANDIDATES_EVENT, threshold=model.thresholds.match, candidateCount=len(decisions)
    )

    rows = _rows(
        decisions,
        envelope=envelope,
        profile=profile,
        selfie=selfie,
        model=model,
        created_at=run_started_at,
    )
    inserted = await retry(
        lambda: upsert_matches(wiring.face_matches, rows),
        policy,
        clock=wiring.clock,
        rng=wiring.rng,
        logger=wiring.logger,
    )

    if envelope.kind is QueueKind.match_incremental:
        projected = await wiring.profiles.write_match_projection(
            profile.id,
            event_id=envelope.event_id,
            active_selfie_id=selfie.id,
            status=ProfileStatus.ready,
            match_count=profile.match_count + inserted,
            last_match_run_at=run_started_at,
        )
        if not projected:
            wiring.logger.log(
                "warn",
                DISCARDED_EVENT,
                kind=envelope.kind.value,
                itemId=envelope.id,
                reason=SUPERSEDED_REASON,
            )

    wiring.logger.info(
        DONE_EVENT,
        kind=envelope.kind.value,
        itemId=envelope.id,
        durationMs=_elapsed_ms(wiring, started),
        matchCount=inserted,
    )
    return MatchOutcome(tuple(decisions), inserted, False, lower_bound, run_started_at)


async def _searched(
    wiring: MatchWiring,
    pipeline: Sequence[Mapping[str, object]],
    *,
    index_name: str,
    policy: RetryPolicy,
) -> list[dict[str, object]]:
    """Issue the one search, logging the failure once with its code and index.

    Args:
        wiring: Every collaborator.
        pipeline: The aggregation the builder produced.
        index_name: The index the search names, for the error line.
        policy: The one stage budget the run spends.

    Returns:
        The projected decision rows.

    Raises:
        ClassifiedError: When the driver refuses the search.

    """
    try:
        return await retry(
            lambda: search_decisions(wiring.image_faces, pipeline),
            policy,
            clock=wiring.clock,
            rng=wiring.rng,
            logger=wiring.logger,
        )
    except ClassifiedError as failure:
        _logged_failure(failure, index_name=index_name, wiring=wiring)
        raise


def _logged_failure(failure: ClassifiedError, *, index_name: str, wiring: MatchWiring) -> None:
    """Write the one error line a failed search owns, naming its code and index.

    Args:
        failure: The classified failure the search escaped with.
        index_name: The index the search named.
        wiring: Every collaborator, whose logger the line is written through.

    """
    wiring.logger.error(FAILED_EVENT, code=failure.code.value, indexName=index_name)


def _checked(model: FaceModelDoc, query_vector: Binary) -> None:
    """Refuse a registry row or an embedding the search cannot be built with.

    Args:
        model: The active recognition model's registry row.
        query_vector: The selfie's stored vector.

    Raises:
        MatchConfigError: When the row names no index or no path, or the vector's
            width is not the row's ``dimensions``.

    """
    if not model.vector_index_name:
        message = "the registry row names no vector index"
        raise MatchConfigError(message)
    if not model.vector_path:
        message = "the registry row names no vector path"
        raise MatchConfigError(message)
    if model.dimensions < 1 or len(query_vector) != model.dimensions * _FLOAT32_BYTES:
        message = (
            f"the query vector is {len(query_vector)} wide, the registry row expects "
            f"{model.dimensions}"
        )
        raise MatchConfigError(message)


def _lower_bound(kind: QueueKind, watermark: datetime | None, lookback_seconds: int) -> datetime:
    """Return the exclusive ``createdAt`` bound the envelope's kind implies.

    The sweep advances the profile watermark before it enqueues (Q2b), so the
    incremental arm searches from the watermark minus the configured lookback;
    the selfie arm searches from the watermark itself, and a first run from the
    epoch.

    Args:
        kind: The envelope's work kind.
        watermark: The profile's ``lastMatchRunAt``, or ``None`` on a first run.
        lookback_seconds: The configured lookback the incremental arm subtracts.

    Returns:
        The bound the search filter carries.

    """
    if watermark is None:
        return EPOCH
    if kind is QueueKind.match_incremental:
        return watermark - timedelta(seconds=lookback_seconds)
    return watermark


def _rows(
    decisions: Sequence[Mapping[str, object]],
    *,
    envelope: QueueEnvelope,
    profile: AttendeeEventProfileDoc,
    selfie: SelfieDoc,
    model: FaceModelDoc,
    created_at: datetime,
) -> list[FaceMatchDoc]:
    """Turn the projected decision rows into validated match rows (schema §17.5).

    Args:
        decisions: The rows the search answered.
        envelope: The pointer message, which supplies the tenant and the event.
        profile: The attendee profile the matches belong to.
        selfie: The selfie the matches were computed from.
        model: The registry row, whose strong-match cut sets the bucket.
        created_at: The run start instant the rows are stamped with.

    Returns:
        One validated row per decision.

    Raises:
        ClassifiedError: When a row drifts from the projected shape; the drift is
            terminal, so the delivery is not spent retrying it.

    """
    strong_match = model.thresholds.strong_match
    try:
        return [
            _row(
                decision,
                envelope=envelope,
                profile=profile,
                selfie=selfie,
                model=model,
                strong_match=strong_match,
                created_at=created_at,
            )
            for decision in decisions
        ]
    except (KeyError, TypeError, ValueError) as failure:
        message = "the search answered a row this worker cannot read"
        raise ClassifiedError(ErrorCode.internal_error, message, retryable=False) from failure


def _row(
    decision: Mapping[str, object],
    *,
    envelope: QueueEnvelope,
    profile: AttendeeEventProfileDoc,
    selfie: SelfieDoc,
    model: FaceModelDoc,
    strong_match: float,
    created_at: datetime,
) -> FaceMatchDoc:
    """Build one validated match row from one projected decision.

    Args:
        decision: The projected row: ``imageId``, ``faceIndex``, ``cosine`` and
            ``bbox``.
        envelope: The pointer message, which supplies the tenant and the event.
        profile: The attendee profile the match belongs to.
        selfie: The selfie the match was computed from.
        model: The registry row, whose space and key the row records.
        strong_match: The registry row's strong-match cut.
        created_at: The run start instant the row is stamped with.

    Returns:
        The validated row, bucketed by the registry's own cut.

    """
    cosine = float(cast("float", decision["cosine"]))
    return FaceMatchDoc(
        tenant_id=envelope.tenant_id,
        event_id=envelope.event_id,
        profile_id=profile.id,
        subject=profile.subject,
        image_id=str(decision["imageId"]),
        face_index=cast("int", decision["faceIndex"]),
        selfie_id=selfie.id,
        similarity=cosine,
        confidence=(MatchConfidence.strong if cosine >= strong_match else MatchConfidence.normal),
        space_key=model.space_key,
        model_key=model.model_key,
        created_at=created_at,
    )


def _elapsed_ms(wiring: MatchWiring, started: float) -> int:
    """Return the milliseconds elapsed on the injected clock since ``started``.

    Args:
        wiring: Every collaborator, whose clock the reading comes from.
        started: The clock reading the measured span began at.

    Returns:
        The elapsed milliseconds, never negative.

    """
    return max(int((wiring.clock.monotonic() - started) * 1000), 0)
