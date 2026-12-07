"""The selfie arm: claim, read, detect, gate, live, embed, match and report.

Contract: `docs/API Contract.md` §6.3 (one report client and batcher per envelope,
on a logger bound to that envelope), §10.3.1 (the claim, the lease renewal, the
query vector as the one ``$vectorSearch`` input and "the message is a pointer")
and §10.3.3 (the taxonomy, where ``quality_rejected`` and ``liveness_failed`` are
terminal), the schema's §16.4 (the selfie document and its quality block), §17.3
(the stored vector is BSON subtype 9, L2-normalised on write) and §18.2 (the
durable ``processing`` state), and `docs/CONVENTIONS.md` §1.2 (the closed write
surface), §1.3 (the report route decides the terminal status), §6.2 (one ``info``
line per item completion, none per stage), §6.5 (an embedding never reaches a
line), §7 (every seam is injected and the attempt cap is the channel's) and §8
(a failure is classified, never swallowed), plus ADR-0026 (the quality refusal
and its three reasons) and ADR-0014 (an unmeasured value is absent).

The claimed document is the authority: the envelope only points at the row, so
tenant, event, asset and processing state are read back from the store. The
quality gate sits between detection and any further inference, so a refused photo
spends no embedding, no liveness check, no vector write and no match. The verdict
goes through ``pipeline.outcome.reduce_result``, so the worker and the server
agree, and the arm never writes ``processing.status`` or ``quality``.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.faces import encode_embedding
from openpic_worker.contracts.report import (
    SelfieReportItem,
    SelfieReportLiveness,
    SelfieReportQuality,
)
from openpic_worker.contracts.work_items import SelfieDoc
from openpic_worker.media.decode import decode_image
from openpic_worker.pipeline.claim import claim_item
from openpic_worker.pipeline.derivative import ORIGINAL_LOCATION
from openpic_worker.pipeline.item_scope import item_logger
from openpic_worker.pipeline.lease import LeaseGuard, LeaseLostError
from openpic_worker.pipeline.liveness import check_liveness
from openpic_worker.pipeline.match import MatchOutcome, MatchWiring, run_match
from openpic_worker.pipeline.outcome import (
    ItemOutcome,
    ItemResult,
    PipelineStatus,
    reduce_result,
)
from openpic_worker.pipeline.quality import (
    LOW_QUALITY,
    MULTIPLE_FACES,
    NO_FACE_DETECTED,
    QualityVerdict,
    evaluate_quality,
)
from openpic_worker.repositories.media_assets import get_asset
from openpic_worker.runtime.errors import ClassifiedError
from openpic_worker.runtime.retry import build_retry_policy, retry

if TYPE_CHECKING:
    import random
    from collections.abc import Awaitable, Callable

    from openpic_worker.config.settings import Settings
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger
    from openpic_worker.pipeline.faces import FaceStageEngine
    from openpic_worker.pipeline.liveness import LivenessSeam
    from openpic_worker.ports.storage import StoragePort
    from openpic_worker.repositories.media_assets import MediaAssetsRepository
    from openpic_worker.repositories.profiles import ProfilesRepository
    from openpic_worker.repositories.selfies import SelfiesRepository
    from openpic_worker.runtime.clock import Clock
    from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
    from openpic_worker.runtime.retry import RetryPolicy

__all__ = ["DONE_EVENT", "FAILED_EVENT", "REFUSED_EVENT", "SelfieArmWiring", "run_selfie_item"]

#: The one ``info`` line a completed selfie emits (conventions §6.4).
DONE_EVENT = "pipeline.selfie.done"

#: The one ``info`` line a quality refusal emits (ADR-0026): a verdict, not a fault.
REFUSED_EVENT = "pipeline.selfie.refused"

#: The one ``info`` line a selfie whose liveness check failed emits (ADR-0026).
FAILED_EVENT = "pipeline.selfie.failed"

#: The one ``debug`` line a stage emits its timing on (conventions §6.2).
STAGE_EVENT = "pipeline.selfie.stage"

#: The one sentence each refusal reason is reported with; no score or geometry.
_REFUSAL_MESSAGES = {
    NO_FACE_DETECTED: "no face was detected in the photograph",
    MULTIPLE_FACES: "more than one face was detected in the photograph",
    LOW_QUALITY: "the photograph did not pass the quality check",
}

#: The one sentence a liveness verdict failure is reported with; no score.
_LIVENESS_FAILED_MESSAGE = "the photograph did not pass the liveness check"

#: The operator-facing message an absent media asset is reported with.
_ABSENT_ASSET = "the media asset the selfie names is absent"

#: The operator-facing message a profile the selfie names is absent with.
_ABSENT_PROFILE = "the attendee profile the selfie names is absent"

#: The spool name an original is downloaded into; the spool file never survives.
_DOWNLOAD_NAME = "{item_id}.original"


class SelfieReportSink(Protocol):
    """The per-envelope report batcher: accumulate one item, then flush it."""

    def add(self, item: SelfieReportItem) -> None:
        """Queue one selfie report item for the next flush.

        Args:
            item: The validated report item.

        """
        ...

    async def flush(self) -> object:
        """Post every pending item and answer one decision per posted chunk."""
        ...


@dataclass(frozen=True, slots=True)
class SelfieArmWiring:
    """Every collaborator one ``selfie`` item is driven with (conventions §7)."""

    storage: StoragePort
    engine: FaceStageEngine
    liveness: LivenessSeam
    model_set: ModelSet
    face_settings: FaceSettings
    selfies: SelfiesRepository
    media_assets: MediaAssetsRepository
    profiles: ProfilesRepository
    match: MatchWiring
    reports: SelfieReportSink
    channel: ConfigChannel
    clock: Clock
    rng: random.Random
    settings: Settings
    logger: Logger
    worker_id: str


async def run_selfie_item(
    envelope: QueueEnvelope, *, wiring: SelfieArmWiring
) -> ItemOutcome | None:
    """Process one ``selfie`` envelope, or answer ``None`` for a lost claim.

    Contract §10.3.1: the claim is one atomic take; a lost claim is silent, exactly
    as ``pipeline/claim.py`` documents. The lease renewal is supervised for the
    whole item and a lost lease abandons the item before any result write. The
    stage budget is rebuilt from the live answer for every item, so a changed
    ``maxAttempts`` applies to the next item and never to one in flight.

    The stage order is fixed: claim, read the selfie, download the original,
    detect, the quality gate, embed the accepted face, the liveness check, write
    the vector and the space key, run the match and flush the report. A refused
    photo stops at the gate: it writes no vector and runs no match (ADR-0026).

    Args:
        envelope: The pointer message naming the item.
        wiring: Every collaborator, injected rather than imported.

    Returns:
        The verdict the server reducer will reach, or ``None`` when the claim was
        lost and nothing is reported.

    Raises:
        asyncio.CancelledError: When the item is cancelled; nothing is reported.
        LeaseLostError: When the sweep reclaimed the lease mid-item.

    """
    wiring = replace(wiring, logger=item_logger(wiring.logger, envelope))
    live = wiring.channel.current
    if live is None:
        return None
    claimed = await claim_item(
        wiring.selfies,
        envelope,
        config=live,
        worker_id=wiring.worker_id,
        logger=wiring.logger,
    )
    if not isinstance(claimed, SelfieDoc):
        return None
    selfie = await _stage(
        wiring, "read", lambda: wiring.selfies.get(claimed.id, event_id=envelope.event_id)
    )
    if selfie is None:
        return None
    policy = build_retry_policy(live=live, settings=wiring.settings)
    started = wiring.clock.monotonic()
    stop = asyncio.Event()
    guard = LeaseGuard(
        repository=wiring.selfies,
        envelope=envelope,
        worker_id=wiring.worker_id,
        attempt=selfie.processing.attempts,
        clock=wiring.clock,
        config=live,
        logger=wiring.logger,
    )
    work = asyncio.create_task(
        _process(
            envelope,
            selfie=selfie,
            wiring=wiring,
            policy=policy,
            live=live,
            started=started,
        ),
        name="selfie-item",
    )
    supervisor = asyncio.create_task(guard.run(stop=stop), name="selfie-lease")
    try:
        done, _ = await asyncio.wait({work, supervisor}, return_when=asyncio.FIRST_COMPLETED)
        if supervisor in done:
            supervisor.result()
        return work.result()
    finally:
        stop.set()
        work.cancel()
        supervisor.cancel()
        with suppress(asyncio.CancelledError):
            await work
        with suppress(asyncio.CancelledError):
            await supervisor


async def _process(
    envelope: QueueEnvelope,
    *,
    selfie: SelfieDoc,
    wiring: SelfieArmWiring,
    policy: RetryPolicy,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Run the item's stages, build its verdict, then flush its one report item.

    Args:
        envelope: The pointer message naming the item.
        selfie: The read document, the authority for the item's state.
        wiring: Every collaborator.
        policy: The stage budget built from the live answer for this item.
        live: The applied configuration the item runs under.
        started: The clock reading the item started at.

    Returns:
        The verdict, after its report item was flushed.

    """
    try:
        verdict = await _measure(
            envelope, selfie=selfie, wiring=wiring, policy=policy, live=live, started=started
        )
    except ClassifiedError as failure:
        verdict = _failed(selfie, failure=failure, wiring=wiring, live=live, started=started)
    wiring.reports.add(_as_selfie_item(verdict))
    await wiring.reports.flush()
    if verdict.status is PipelineStatus.done:
        _log_done(selfie, verdict=verdict, wiring=wiring, started=started)
    return verdict


async def _measure(
    envelope: QueueEnvelope,
    *,
    selfie: SelfieDoc,
    wiring: SelfieArmWiring,
    policy: RetryPolicy,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Download, detect, gate, embed, check liveness, publish and match one selfie.

    Args:
        envelope: The pointer message naming the item.
        selfie: The read document.
        wiring: Every collaborator.
        policy: The stage budget built from the live answer for this item.
        live: The applied configuration the item runs under.
        started: The clock reading the item started at.

    Returns:
        The done verdict, or the terminal refusal/liveness verdict the gate or
        the check produced.

    Raises:
        ClassifiedError: When a stage fails; the caller turns it into a verdict.
        LeaseLostError: When the vector write matches no row, so the sweep owns
            the item and nothing may be written or reported.

    """
    asset = await get_asset(wiring.media_assets, selfie.asset_id)
    if asset is None:
        raise ClassifiedError(ErrorCode.download_failed, _ABSENT_ASSET, retryable=True)
    download_started = wiring.clock.monotonic()
    downloaded = await retry(
        lambda: wiring.storage.get_object(
            ORIGINAL_LOCATION, asset.storage.object_key, _DOWNLOAD_NAME.format(item_id=selfie.id)
        ),
        policy,
        clock=wiring.clock,
        rng=wiring.rng,
        logger=wiring.logger,
    )
    _debug_stage(wiring, "download", download_started)
    try:
        payload = await asyncio.to_thread(downloaded.read_bytes)
        decode_started = wiring.clock.monotonic()
        decoded = await retry(
            lambda: asyncio.to_thread(decode_image, payload),
            policy,
            clock=wiring.clock,
            rng=wiring.rng,
            logger=wiring.logger,
        )
        _debug_stage(wiring, "decode", decode_started)
        detect_started = wiring.clock.monotonic()
        detections = await retry(
            lambda: wiring.engine.detect(decoded.data),
            policy,
            clock=wiring.clock,
            rng=wiring.rng,
            logger=wiring.logger,
        )
        _debug_stage(wiring, "detect", detect_started)
    finally:
        downloaded.unlink(missing_ok=True)

    gate_started = wiring.clock.monotonic()
    # The gate re-decodes the working copy for its brightness histogram, so it
    # runs off the loop (conventions §7).
    gate = await asyncio.to_thread(
        evaluate_quality,
        detections,
        decoded.data,
        face_settings=wiring.face_settings,
        settings=wiring.settings,
    )
    _debug_stage(wiring, "quality", gate_started)
    if not gate.accepted:
        return _refused(selfie, gate=gate, wiring=wiring, live=live, started=started)
    face = gate.face
    if face is None:
        message = "the quality gate accepted a photograph without a face"
        raise ClassifiedError(ErrorCode.internal_error, message, retryable=False)

    embed_started = wiring.clock.monotonic()
    embeddings = await retry(
        lambda: wiring.engine.embed_batch(decoded.data, (face,)),
        policy,
        clock=wiring.clock,
        rng=wiring.rng,
        logger=wiring.logger,
    )
    _debug_stage(wiring, "embed", embed_started)
    encoded = encode_embedding(embeddings[0].vector, dimensions=wiring.model_set.dimensions)

    liveness_started = wiring.clock.monotonic()
    try:
        liveness = await check_liveness(wiring.liveness, decoded.data)
    except ClassifiedError as failure:
        _debug_stage(wiring, "liveness", liveness_started)
        return _liveness_adapter_failed(
            selfie, failure=failure, wiring=wiring, live=live, started=started
        )
    _debug_stage(wiring, "liveness", liveness_started)
    if not liveness.passed:
        return _liveness_verdict_failed(
            selfie, liveness=liveness, wiring=wiring, live=live, started=started
        )

    store_started = wiring.clock.monotonic()
    stored = await retry(
        lambda: wiring.selfies.store_embedding(
            selfie.id,
            event_id=envelope.event_id,
            worker_id=wiring.worker_id,
            embedding=encoded,
            space_key=wiring.model_set.space_key,
        ),
        policy,
        clock=wiring.clock,
        rng=wiring.rng,
        logger=wiring.logger,
    )
    _debug_stage(wiring, "embedding", store_started)
    if not stored:
        raise LeaseLostError(selfie.id)

    profile = await wiring.profiles.get(selfie.profile_id, event_id=envelope.event_id)
    if profile is None:
        raise ClassifiedError(ErrorCode.internal_error, _ABSENT_PROFILE, retryable=False)
    match_started = wiring.clock.monotonic()
    matched = await run_match(
        envelope,
        profile=profile,
        selfie=selfie,
        query_vector=encoded,
        wiring=wiring.match,
    )
    _debug_stage(wiring, "search", match_started)
    return _done(
        selfie, liveness=liveness, matched=matched, wiring=wiring, live=live, started=started
    )


def _as_selfie_item(verdict: ItemOutcome) -> SelfieReportItem:
    """Return the verdict's item, insisting the arm only builds selfie items.

    Args:
        verdict: The verdict the arm reached.

    Returns:
        The selfie report item.

    Raises:
        TypeError: When the verdict carries another arm's item, which is a bug.

    """
    item = verdict.item
    if not isinstance(item, SelfieReportItem):
        message = "the selfie arm produced an event-image report item"
        raise TypeError(message)
    return item


def _quality(face_count: int, *, accepted: bool) -> SelfieReportQuality:
    """Build one quality block for the report item.

    Args:
        face_count: The measured face count.
        accepted: Whether the gate accepted the photo.

    Returns:
        The validated quality block.

    """
    return SelfieReportQuality(face_count=face_count, accepted=accepted)


def _done(
    selfie: SelfieDoc,
    *,
    liveness: SelfieReportLiveness,
    matched: MatchOutcome,
    wiring: SelfieArmWiring,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Build the done verdict for an accepted, live, matched selfie.

    Args:
        selfie: The matched selfie.
        liveness: The measured liveness verdict.
        matched: What the match run wrote.
        wiring: Every collaborator.
        live: The applied configuration, whose attempt cap reduces the verdict.
        started: The clock reading the item started at.

    Returns:
        The done verdict, through the server's own reducer.

    """
    result = ItemResult(
        kind="selfie",
        id=selfie.id,
        quality=_quality(1, accepted=True),
        liveness=liveness,
        matches_created=matched.inserted,
        match_run_started_at=matched.run_started_at,
        duration_ms=_elapsed_ms(wiring, started),
    )
    return reduce_result(
        result, attempts=selfie.processing.attempts, max_attempts=live.max_attempts
    )


def _refused(
    selfie: SelfieDoc,
    *,
    gate: QualityVerdict,
    wiring: SelfieArmWiring,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Build the terminal refusal verdict for a photo the gate rejected.

    The refused item names its quality block and one error code, and carries no
    liveness, no match count and no run start: none of them was measured
    (ADR-0014, ADR-0026). One ``info`` line names the derived reason; a refusal is
    a verdict, so it is never an error line.

    Args:
        selfie: The refused selfie.
        gate: The gate's verdict.
        wiring: Every collaborator.
        live: The applied configuration, whose attempt cap reduces the verdict.
        started: The clock reading the item started at.

    Returns:
        The failed verdict, through the server's own reducer.

    Raises:
        ClassifiedError: When the gate refused without a reason, which is a bug.

    """
    reason = gate.reason
    if reason is None:
        message = "the quality gate refused a photograph without a reason"
        raise ClassifiedError(ErrorCode.internal_error, message, retryable=False)
    result = ItemResult(
        kind="selfie",
        id=selfie.id,
        code=ErrorCode.quality_rejected,
        message=_REFUSAL_MESSAGES[reason],
        retryable=False,
        quality=_quality(gate.face_count, accepted=False),
        duration_ms=_elapsed_ms(wiring, started),
    )
    _log_refused(selfie, reason=reason, face_count=gate.face_count, wiring=wiring, started=started)
    return reduce_result(
        result, attempts=selfie.processing.attempts, max_attempts=live.max_attempts
    )


def _liveness_verdict_failed(
    selfie: SelfieDoc,
    *,
    liveness: SelfieReportLiveness,
    wiring: SelfieArmWiring,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Build the terminal verdict for a measured liveness failure.

    Args:
        selfie: The selfie whose check failed.
        liveness: The measured verdict.
        wiring: Every collaborator.
        live: The applied configuration, whose attempt cap reduces the verdict.
        started: The clock reading the item started at.

    Returns:
        The failed verdict, through the server's own reducer.

    """
    result = ItemResult(
        kind="selfie",
        id=selfie.id,
        code=ErrorCode.liveness_failed,
        message=_LIVENESS_FAILED_MESSAGE,
        retryable=False,
        quality=_quality(1, accepted=True),
        liveness=liveness,
        duration_ms=_elapsed_ms(wiring, started),
    )
    _log_failed(selfie, code=ErrorCode.liveness_failed, wiring=wiring, started=started)
    return reduce_result(
        result, attempts=selfie.processing.attempts, max_attempts=live.max_attempts
    )


def _liveness_adapter_failed(
    selfie: SelfieDoc,
    *,
    failure: ClassifiedError,
    wiring: SelfieArmWiring,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Build the failed verdict for a liveness seam that raised instead of answering.

    The measured quality verdict is still reported, because the gate ran before
    the check; no liveness object is invented (ADR-0014). The code is the
    taxonomy's, so the scheduler's retryable flag reaches the server unchanged.

    Args:
        selfie: The selfie whose check raised.
        failure: The classified seam failure.
        wiring: Every collaborator.
        live: The applied configuration, whose attempt cap reduces the verdict.
        started: The clock reading the item started at.

    Returns:
        The failed or queued verdict, through the server's own reducer.

    """
    result = ItemResult(
        kind="selfie",
        id=selfie.id,
        code=failure.code,
        message=str(failure),
        retryable=failure.retryable,
        quality=_quality(1, accepted=True),
        duration_ms=_elapsed_ms(wiring, started),
    )
    _log_failed(selfie, code=failure.code, wiring=wiring, started=started)
    return reduce_result(
        result, attempts=selfie.processing.attempts, max_attempts=live.max_attempts
    )


def _failed(
    selfie: SelfieDoc,
    *,
    failure: ClassifiedError,
    wiring: SelfieArmWiring,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Build the failed verdict for a classified stage failure.

    The escaped classification is kept as it is, so the taxonomy's ``code`` and
    ``retryable`` flag reach the server unchanged and ``reduce_result`` owns the
    delivery budget (conventions §8.1).

    Args:
        selfie: The selfie the failure belongs to.
        failure: The classified failure a stage escaped.
        wiring: Every collaborator.
        live: The applied configuration, whose attempt cap reduces the verdict.
        started: The clock reading the item started at.

    Returns:
        The failed or queued verdict, through the server's own reducer.

    """
    result = ItemResult(
        kind="selfie",
        id=selfie.id,
        code=failure.code,
        message=str(failure),
        retryable=failure.retryable,
        duration_ms=_elapsed_ms(wiring, started),
    )
    return reduce_result(
        result, attempts=selfie.processing.attempts, max_attempts=live.max_attempts
    )


async def _stage[Value](
    wiring: SelfieArmWiring,
    stage: str,
    operation: Callable[[], Awaitable[Value]],
) -> Value:
    """Await one stage and write its timing at ``debug`` (conventions §6.2).

    Args:
        wiring: Every collaborator, whose logger and clock the line reads.
        stage: The stage name, e.g. ``read``.
        operation: The coroutine factory the stage runs.

    Returns:
        The stage's own value, unchanged.

    """
    stage_started = wiring.clock.monotonic()
    value = await operation()
    _debug_stage(wiring, stage, stage_started)
    return value


def _debug_stage(wiring: SelfieArmWiring, stage: str, started: float) -> None:
    """Write the one ``debug`` timing line a stage owns.

    Args:
        wiring: Every collaborator, whose logger and clock the line reads.
        stage: The stage name, e.g. ``download``.
        started: The clock reading the stage began at.

    """
    wiring.logger.debug(STAGE_EVENT, stage=stage, durationMs=_elapsed_ms(wiring, started))


def _elapsed_ms(wiring: SelfieArmWiring, started: float) -> int:
    """Return the milliseconds elapsed on the injected clock since ``started``.

    Args:
        wiring: Every collaborator, whose clock the reading comes from.
        started: The clock reading the measured span began at.

    Returns:
        The elapsed milliseconds, never negative.

    """
    return max(int((wiring.clock.monotonic() - started) * 1000), 0)


def _log_done(
    selfie: SelfieDoc,
    *,
    verdict: ItemOutcome,
    wiring: SelfieArmWiring,
    started: float,
) -> None:
    """Write the one ``info`` line a completed selfie emits.

    Args:
        selfie: The matched selfie, whose attempt count the line names.
        verdict: The done verdict, whose quality block carries the face count.
        wiring: Every collaborator, whose bound logger names the envelope.
        started: The clock reading the item started at.

    """
    item = _as_selfie_item(verdict)
    face_count = item.quality.face_count if item.quality is not None else 1
    wiring.logger.info(
        DONE_EVENT,
        kind="selfie",
        itemId=selfie.id,
        attempt=selfie.processing.attempts,
        durationMs=_elapsed_ms(wiring, started),
        faceCount=face_count,
    )


def _log_refused(
    selfie: SelfieDoc,
    *,
    reason: str,
    face_count: int,
    wiring: SelfieArmWiring,
    started: float,
) -> None:
    """Write the one ``info`` line a quality refusal emits (ADR-0026).

    Args:
        selfie: The refused selfie.
        reason: The derived reason token.
        face_count: The measured face count.
        wiring: Every collaborator, whose bound logger names the envelope.
        started: The clock reading the item started at.

    """
    wiring.logger.info(
        REFUSED_EVENT,
        kind="selfie",
        itemId=selfie.id,
        attempt=selfie.processing.attempts,
        reason=reason,
        faceCount=face_count,
        durationMs=_elapsed_ms(wiring, started),
    )


def _log_failed(
    selfie: SelfieDoc,
    *,
    code: ErrorCode,
    wiring: SelfieArmWiring,
    started: float,
) -> None:
    """Write the one ``info`` line a liveness failure emits; no score or geometry.

    Args:
        selfie: The selfie whose check failed.
        code: The taxonomy code the failure was classified with.
        wiring: Every collaborator, whose bound logger names the envelope.
        started: The clock reading the item started at.

    """
    wiring.logger.info(
        FAILED_EVENT,
        kind="selfie",
        itemId=selfie.id,
        attempt=selfie.processing.attempts,
        code=code.value,
        durationMs=_elapsed_ms(wiring, started),
    )
