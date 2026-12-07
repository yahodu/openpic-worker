"""The event-image arm: claim, read, download, infer, upsert, count and report.

Contract: `docs/API Contract.md` §10.3.1 (the claim, the lease renewal, the
idempotent upsert on ``{imageId, faceIndex}`` and "the message is a pointer"),
§10.3.2 (the report item shape) and §10.3.3 (the taxonomy, where zero faces is a
valid ``done``), the schema's §16.3, §17.3 and §18.2, and `docs/CONVENTIONS.md`
§1.2 (the closed write surface), §1.3 (the report route decides the terminal
status), §6.2 (one ``info`` line per item completion, none per stage), §6.4 (the
event names), §7 (every seam is injected, and the attempt ceiling comes from the
config channel) and §8 (an unexpected exception is classified, never swallowed),
plus ADR-0014 (an unmeasured value is absent) and ADR-0018 D1 (the face numbering
a re-run reproduces).

The claimed document is the authority: the envelope only points at the row, so
tenant, event, asset and processing state are read back from the store. The
verdict goes through ``pipeline.outcome.reduce_result``, so the worker and the
server agree, and the arm never writes ``processing.status``. The thumbnail is a
sibling stage whose failure is logged and dropped, never folded into the verdict.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from openpic_worker.contracts.errors import ErrorCode, classify_exception
from openpic_worker.contracts.report import EventImageReportItem, ReportOutcome
from openpic_worker.contracts.work_items import EventImageDoc, ModelKeys, Visibility
from openpic_worker.pipeline.claim import claim_item
from openpic_worker.pipeline.derivative import ORIGINAL_LOCATION, DerivativeOutcome
from openpic_worker.pipeline.faces import detect_and_embed
from openpic_worker.pipeline.item_scope import item_logger
from openpic_worker.pipeline.lease import LeaseGuard
from openpic_worker.pipeline.outcome import ItemOutcome, ItemResult, PipelineStatus, reduce_result
from openpic_worker.repositories.image_faces import upsert_faces
from openpic_worker.repositories.media_assets import get_asset
from openpic_worker.runtime.errors import ClassifiedError
from openpic_worker.runtime.retry import build_retry_policy, retry

if TYPE_CHECKING:
    import random
    from collections.abc import Awaitable, Callable, Sequence

    from openpic_worker.config.settings import Settings
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.report import SelfieReportItem
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger
    from openpic_worker.pipeline.faces import FaceStageEngine
    from openpic_worker.ports.storage import StoragePort
    from openpic_worker.repositories.event_images import EventImagesRepository
    from openpic_worker.repositories.image_faces import ImageFacesRepository
    from openpic_worker.repositories.media_assets import MediaAssetsRepository
    from openpic_worker.runtime.clock import Clock
    from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
    from openpic_worker.runtime.retry import RetryPolicy

__all__ = ["ArmWiring", "ThumbnailStage", "run_event_image_item"]

#: The one ``info`` line a completed item emits (conventions §6.4).
DONE_EVENT = "pipeline.image.done"

#: The one ``info`` line a hidden, deleted or absent row emits.
SKIPPED_EVENT = "pipeline.item.skipped"

#: The one ``debug`` line a stage emits its timing on (conventions §6.2).
STAGE_EVENT = "pipeline.image.stage"

#: The derivative stage's failure line, which the sibling never raises past.
DERIVATIVE_FAILED_EVENT = "media.derivative.failed"

#: The operator-facing message an absent media asset is reported with.
_ABSENT_ASSET = "the media asset the row names is absent"

#: The spool name an original is downloaded into; the spool file never survives.
_DOWNLOAD_NAME = "{item_id}.original"


class ThumbnailStage(Protocol):
    """The sibling derivative seam: one classified outcome per item, never raises."""

    async def run(self, item: EventImageDoc) -> DerivativeOutcome:
        """Generate one item's derivative and answer its classified outcome.

        Args:
            item: The event image whose derivative is generated.

        Returns:
            The classified outcome; a failure carries its taxonomy code.

        """
        ...


class ReportSink(Protocol):
    """The per-envelope report batcher: accumulate one item, then flush it."""

    def add(self, item: EventImageReportItem | SelfieReportItem) -> None:
        """Queue one report item for the next flush.

        Args:
            item: The validated report item.

        """
        ...

    async def flush(self) -> object:
        """Post every pending item and answer one decision per posted chunk."""
        ...


@dataclass(frozen=True, slots=True)
class ArmWiring:
    """Every collaborator one ``event_image`` item is driven with."""

    storage: StoragePort
    engine: FaceStageEngine
    model_set: ModelSet
    face_settings: FaceSettings
    event_images: EventImagesRepository
    image_faces: ImageFacesRepository
    media_assets: MediaAssetsRepository
    thumbnails: ThumbnailStage
    reports: ReportSink
    channel: ConfigChannel
    clock: Clock
    rng: random.Random
    settings: Settings
    logger: Logger
    worker_id: str


async def run_event_image_item(envelope: QueueEnvelope, *, wiring: ArmWiring) -> ItemOutcome | None:
    """Process one ``event_image`` envelope, or answer ``None`` for a lost claim.

    Contract §10.3.1: the claim is one atomic take; a lost claim is silent, exactly
    as ``pipeline/claim.py`` documents. The lease renewal is supervised for the
    whole item and a lost lease abandons the item before any result write. The
    stage budget is rebuilt from the live answer for every item, so a changed
    ``maxAttempts`` applies to the next item and never to one in flight.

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
    policy = build_retry_policy(live=live, settings=wiring.settings)
    claimed = await claim_item(
        wiring.event_images,
        envelope,
        config=live,
        worker_id=wiring.worker_id,
        logger=wiring.logger,
    )
    if claimed is None:
        return None
    if not isinstance(claimed, EventImageDoc):
        return None
    started = wiring.clock.monotonic()
    stop = asyncio.Event()
    guard = LeaseGuard(
        repository=wiring.event_images,
        envelope=envelope,
        worker_id=wiring.worker_id,
        attempt=claimed.processing.attempts,
        clock=wiring.clock,
        config=live,
        logger=wiring.logger,
    )
    work = asyncio.create_task(
        _process(
            envelope,
            claimed=claimed,
            wiring=wiring,
            policy=policy,
            live=live,
            started=started,
        ),
        name="event-image-item",
    )
    supervisor = asyncio.create_task(guard.run(stop=stop), name="event-image-lease")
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
    claimed: EventImageDoc,
    wiring: ArmWiring,
    policy: RetryPolicy,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Run the item's stages, build its verdict, then flush its one report item.

    Args:
        envelope: The pointer message naming the item.
        claimed: The claimed row the claim answered.
        wiring: Every collaborator.
        policy: The stage budget built from the live answer for this item.
        live: The applied configuration the item runs under.
        started: The clock reading the item started at.

    Returns:
        The verdict, after its report item was flushed.

    """
    image = await _stage(
        wiring,
        "read",
        lambda: wiring.event_images.get(claimed.id, event_id=envelope.event_id),
    )
    if image is None or image.visibility is not Visibility.visible or image.deleted_at is not None:
        verdict = _skipped(image_id=claimed.id, image=image, wiring=wiring, started=started)
    else:
        try:
            verdict = await _measure(
                image, envelope=envelope, wiring=wiring, policy=policy, live=live, started=started
            )
        except ClassifiedError as failure:
            verdict = _failed(image, failure=failure, wiring=wiring, live=live, started=started)
    wiring.reports.add(verdict.item)
    await wiring.reports.flush()
    if verdict.status is PipelineStatus.done:
        _log_done(
            claimed,
            face_count=_face_count(verdict),
            wiring=wiring,
            started=started,
        )
    return verdict


def _face_count(verdict: ItemOutcome) -> int:
    """Return the face count a verdict carries, which the done item always does.

    Args:
        verdict: The verdict the reducer answered.

    Returns:
        The measured count, or 0 for a verdict that carries no event-image item.

    """
    item = verdict.item
    count = item.face_count if isinstance(item, EventImageReportItem) else None
    return 0 if count is None else count


async def _measure(
    image: EventImageDoc,
    *,
    envelope: QueueEnvelope,
    wiring: ArmWiring,
    policy: RetryPolicy,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Download, infer, upsert, count and run the sibling derivative for one image.

    Every stage that reaches an external system retries through the one policy the
    item built, so a retryable fault spends the live cap inside the delivery and a
    terminal one is attempted once. The face count is written before the report so
    the reported value is the stored value.

    Args:
        image: The read document, the authority for the item's state.
        envelope: The pointer message naming the item.
        wiring: Every collaborator.
        policy: The stage budget built from the live answer for this item.
        live: The applied configuration the item runs under.
        started: The clock reading the item started at.

    Returns:
        The done verdict for the measured face count.

    Raises:
        ClassifiedError: When a stage fails; the caller turns it into a verdict.

    """
    asset = await get_asset(wiring.media_assets, image.asset_id)
    if asset is None:
        raise ClassifiedError(ErrorCode.download_failed, _ABSENT_ASSET, retryable=True)
    download_started = wiring.clock.monotonic()
    downloaded = await retry(
        lambda: wiring.storage.get_object(
            ORIGINAL_LOCATION, asset.storage.object_key, _DOWNLOAD_NAME.format(item_id=image.id)
        ),
        policy,
        clock=wiring.clock,
        rng=wiring.rng,
        logger=wiring.logger,
    )
    _debug_stage(wiring, "download", download_started)
    try:
        payload = await asyncio.to_thread(downloaded.read_bytes)
        infer_started = wiring.clock.monotonic()
        faces = await retry(
            lambda: detect_and_embed(
                wiring.engine,
                payload,
                model_set=wiring.model_set,
                settings=wiring.face_settings,
                logger=wiring.logger,
            ),
            policy,
            clock=wiring.clock,
            rng=wiring.rng,
            logger=wiring.logger,
        )
        _debug_stage(wiring, "infer", infer_started)
    finally:
        downloaded.unlink(missing_ok=True)

    upsert_started = wiring.clock.monotonic()
    await upsert_faces(
        wiring.image_faces,
        image.id,
        event_id=envelope.event_id,
        asset_id=image.asset_id,
        faces=faces,
        model_keys=_model_keys(wiring),
    )
    _debug_stage(wiring, "upsert", upsert_started)

    count_started = wiring.clock.monotonic()
    await wiring.event_images.set_face_count(
        image.id,
        event_id=envelope.event_id,
        face_count=len(faces),
        worker_id=wiring.worker_id,
    )
    _debug_stage(wiring, "face_count", count_started)

    await _thumbnail(image, wiring)
    return _done(image, faces=faces, wiring=wiring, live=live, started=started)


async def _thumbnail(image: EventImageDoc, wiring: ArmWiring) -> None:
    """Run the sibling derivative stage, dropping a failure it could not classify.

    The faces are the product and the thumbnail is an optimisation, so nothing this
    stage does may change the item's verdict (contract §10.3.2, `pipeline/derivative.py`).

    Args:
        image: The event image whose derivative is generated.
        wiring: Every collaborator.

    """
    try:
        outcome = await wiring.thumbnails.run(image)
    except Exception as failure:  # best effort by contract: log it, then drop it
        _log_derivative_failure(image, failure, wiring)
        return
    if outcome.code is not None:
        # The derivative stage logged its own classified line; the verdict stands.
        return


def _log_derivative_failure(
    image: EventImageDoc, failure: BaseException, wiring: ArmWiring
) -> None:
    """Log one derivative failure the sibling raised, and keep the verdict.

    Args:
        image: The event image whose derivative failed.
        failure: The exception the sibling escaped with.
        wiring: Every collaborator, whose logger the line is written through.

    """
    code = classify_exception(failure)
    wiring.logger.error(
        DERIVATIVE_FAILED_EVENT,
        assetId=image.asset_id,
        err={"type": type(failure).__name__, "code": code.value, "message": str(failure)},
    )


def _model_keys(wiring: ArmWiring) -> ModelKeys:
    """Return the model pair the row and the report record (schema §18.2).

    Args:
        wiring: Every collaborator, whose resolved model set names the pair.

    Returns:
        The detection and recognition model keys.

    """
    return ModelKeys(
        detection=wiring.model_set.detection_key,
        recognition=wiring.model_set.recognition_key,
    )


def _done(
    image: EventImageDoc,
    *,
    faces: Sequence[FaceResult],
    wiring: ArmWiring,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Build the done verdict for one measured image.

    Zero faces is a valid ``done`` result with a face count of 0 (contract §10.3.3),
    so the row, the wire and the gallery never disagree.

    Args:
        image: The measured image.
        faces: The measured results; an empty tuple is a valid, measured zero.
        wiring: Every collaborator.
        live: The applied configuration, whose attempt cap reduces the verdict.
        started: The clock reading the item started at.

    Returns:
        The done verdict, through the server's own reducer.

    """
    result = ItemResult(
        kind="event_image",
        id=image.id,
        code=None if faces else ErrorCode.no_faces_detected,
        face_count=len(faces),
        duration_ms=_elapsed_ms(wiring, started),
        model_keys=_model_keys(wiring),
    )
    return reduce_result(result, attempts=image.processing.attempts, max_attempts=live.max_attempts)


def _skipped(
    *,
    image_id: str,
    image: EventImageDoc | None,
    wiring: ArmWiring,
    started: float,
) -> ItemOutcome:
    """Build the skipped verdict for a hidden, soft-deleted or absent row.

    A state the organizer hid or deleted is reported exactly as if the row were
    absent (contract §10.3.2 ``outcome: skipped``): no inference, no face rows and
    no face count, and one ``info`` line naming the reason.

    Args:
        image_id: The id the envelope named.
        image: The read document, or ``None`` when it is absent or foreign.
        wiring: Every collaborator.
        started: The clock reading the item started at.

    Returns:
        The skipped verdict.

    """
    reason = _skip_reason(image)
    wiring.logger.info(SKIPPED_EVENT, kind="event_image", itemId=image_id, reason=reason)
    item = EventImageReportItem(
        kind="event_image",
        id=image_id,
        outcome=ReportOutcome.skipped,
        duration_ms=_elapsed_ms(wiring, started),
    )
    return ItemOutcome(item, PipelineStatus.skipped, False)


def _skip_reason(image: EventImageDoc | None) -> str:
    """Return the reason a row is skipped, for the one skipped line.

    Args:
        image: The read document, or ``None`` when it was absent or foreign.

    Returns:
        ``absent``, ``hidden`` or ``deleted``.

    """
    if image is None:
        return "absent"
    if image.deleted_at is not None:
        return "deleted"
    return "hidden"


def _failed(
    image: EventImageDoc,
    *,
    failure: ClassifiedError,
    wiring: ArmWiring,
    live: LiveConfig,
    started: float,
) -> ItemOutcome:
    """Build the failed verdict for a classified stage failure.

    The escaped classification is kept as it is, so the taxonomy's ``code`` and
    ``retryable`` flag reach the server unchanged and ``reduce_result`` owns the
    delivery budget (conventions §8.1).

    Args:
        image: The image the failure belongs to.
        failure: The classified failure a stage escaped.
        wiring: Every collaborator.
        live: The applied configuration, whose attempt cap reduces the verdict.
        started: The clock reading the item started at.

    Returns:
        The failed or queued verdict, through the server's own reducer.

    """
    result = ItemResult(
        kind="event_image",
        id=image.id,
        code=failure.code,
        message=str(failure),
        retryable=failure.retryable,
        duration_ms=_elapsed_ms(wiring, started),
    )
    return reduce_result(result, attempts=image.processing.attempts, max_attempts=live.max_attempts)


async def _stage[Value](
    wiring: ArmWiring, stage: str, operation: Callable[[], Awaitable[Value]]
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


def _debug_stage(wiring: ArmWiring, stage: str, started: float) -> None:
    """Write the one ``debug`` timing line a stage owns.

    Args:
        wiring: Every collaborator, whose logger and clock the line reads.
        stage: The stage name, e.g. ``download``.
        started: The clock reading the stage began at.

    """
    wiring.logger.debug(STAGE_EVENT, stage=stage, durationMs=_elapsed_ms(wiring, started))


def _elapsed_ms(wiring: ArmWiring, started: float) -> int:
    """Return the milliseconds elapsed on the injected clock since ``started``.

    Args:
        wiring: Every collaborator, whose clock the reading comes from.
        started: The clock reading the measured span began at.

    Returns:
        The elapsed milliseconds, never negative.

    """
    return max(int((wiring.clock.monotonic() - started) * 1000), 0)


def _log_done(
    image: EventImageDoc,
    *,
    face_count: int,
    wiring: ArmWiring,
    started: float,
) -> None:
    """Write the one ``info`` line a completed item emits (conventions §6.4).

    Args:
        image: The measured image, whose attempt count the line names.
        face_count: The measured face count, the same value the row stores.
        wiring: Every collaborator, whose bound logger names the envelope.
        started: The clock reading the item started at.

    """
    wiring.logger.info(
        DONE_EVENT,
        kind="event_image",
        itemId=image.id,
        attempt=image.processing.attempts,
        durationMs=_elapsed_ms(wiring, started),
        faceCount=face_count,
    )
