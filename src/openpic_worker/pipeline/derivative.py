"""The thumbnail derivative stage: download, render, upload, then report.

Contract: `docs/API Contract.md` §10.3.2 (the derivative-complete route, its
strict body and the WebP-only format), §0.15 (an object key never crosses the
wire) and §10.3.3 (the taxonomy), and the schema's §16.1 (``media_assets``: the
stored derivative and the two version numbers the report stamps), plus
`docs/CONVENTIONS.md` §1.2 (the report is the only way a result leaves the
worker), §6.2 (one line per lifecycle fact), §6.4 (the event names) and §6.5 (an
object key and a signed URL never reach a line), §7 (every seam is injected), §8.1
(the taxonomy) and §9 (an object key is derived from a validated hash), with
ADR-0013 D2 (the key grammar) and ADR-0022 (the orientation the media guards
already applied).

The key is built from the asset's **own** content hash before any I/O, so a hash
outside the grammar costs nothing and a re-run overwrites the same object instead
of adding a second one. The upload precedes the report because a report without
an object is a lie. A derivative failure is best effort: it is classified and
returned, never raised past the caller, because the faces are the product and the
thumbnail is an optimisation — the item's verdict belongs to the event_image arm.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from openpic_worker.adapters.storage.keys import build_derivative_key
from openpic_worker.contracts.derivative import DerivativeFormat, DerivativeKind
from openpic_worker.contracts.errors import ErrorCode, classify_exception
from openpic_worker.media.guards import MediaRefused
from openpic_worker.ports.storage import StorageError

if TYPE_CHECKING:
    from openpic_worker.logging.port import Logger
    from openpic_worker.media.thumbnail import ThumbnailPreset, ThumbnailRenderer
    from openpic_worker.ports.storage import StoragePort

__all__ = [
    "DERIVATIVE_LOCATION",
    "ORIGINAL_LOCATION",
    "DerivativeOutcome",
    "DerivativeReporter",
    "generate_thumbnail",
]

#: The logical location the original lives in (schema §11.2).
ORIGINAL_LOCATION = "originals"

#: The logical location a derivative is written into (schema §11.2).
DERIVATIVE_LOCATION = "thumbnails"

#: The MIME type a stored derivative carries (contract §10.3.2).
_CONTENT_TYPE_WEBP = "image/webp"

#: The one debug line a completed encode emits: the quality explains a size miss.
_ENCODED_EVENT = "media.derivative.encoded"

#: The one warn line a classified derivative failure emits.
_FAILED_EVENT = "media.derivative.failed"

#: The spool name an original is downloaded into; the spool file never survives.
_DOWNLOAD_NAME = "{asset_id}.original"


@dataclass(frozen=True, slots=True)
class DerivativeOutcome:
    """One derivative attempt's classified result.

    Attributes:
        asset_id: The media asset the derivative belongs to.
        code: The taxonomy member on failure, ``None`` when the derivative landed.
        retryable: Whether another attempt may succeed.
        byte_count: The stored object's size, ``None`` when nothing was uploaded.

    """

    asset_id: str
    code: ErrorCode | None = None
    retryable: bool = False
    byte_count: int | None = None


class DerivativeReporter(Protocol):
    """The seam the completion is posted through; ``DerivativeClient`` satisfies it."""

    async def report(
        self,
        *,
        asset_id: str,
        derivative: DerivativeKind,
        object_key: str,
        content_hash: str,
        byte_count: int,
        width: int,
        height: int,
        format: DerivativeFormat,
        processor_version: int,
        watermark_version: int,
    ) -> None:
        """Post one derivative completion.

        Args:
            asset_id: The media asset the derivative belongs to.
            derivative: The derivative variant that was generated.
            object_key: The key the worker wrote to; it stays server-side.
            content_hash: The asset's own hash, which the server re-derives the
                key from.
            byte_count: The stored derivative's size in bytes.
            width: The derivative's width in pixels.
            height: The derivative's height in pixels.
            format: The encoding, closed on the route's allow-list.
            processor_version: The thumbnail processor's version.
            watermark_version: The watermark version that was applied.

        """
        ...


async def generate_thumbnail(
    *,
    asset_id: str,
    content_hash: str,
    original_key: str,
    storage: StoragePort,
    derivatives: DerivativeReporter,
    renderer: ThumbnailRenderer,
    preset: ThumbnailPreset,
    logger: Logger,
) -> DerivativeOutcome:
    """Generate, store and report one thumbnail derivative.

    The steps run in the order the product depends on: the content-addressed key is
    derived (so a bad hash is refused before any I/O), the original is downloaded
    into the spool, the renderer produces the WebP, the object is uploaded, and
    only then is the completion reported. The spool file is removed whatever
    happens.

    Args:
        asset_id: The media asset the derivative belongs to.
        content_hash: The asset's own 64-lowercase-hex content hash.
        original_key: The key the original is stored under.
        storage: The object store port.
        derivatives: The completion seam.
        renderer: The render seam.
        preset: The preset every render honours, carrying the two versions.
        logger: The log port.

    Returns:
        The classified outcome; a success carries the stored object's size.

    Raises:
        ObjectKeyRefused: When the content hash is outside the key grammar.

    """
    object_key = build_derivative_key(
        DERIVATIVE_LOCATION, content_hash, DerivativeFormat.webp.value
    )
    try:
        downloaded = await storage.get_object(
            ORIGINAL_LOCATION, original_key, _DOWNLOAD_NAME.format(asset_id=asset_id)
        )
        try:
            payload = await asyncio.to_thread(downloaded.read_bytes)
            thumbnail = await asyncio.to_thread(renderer.render, payload)
            await storage.put_object(
                DERIVATIVE_LOCATION,
                object_key,
                thumbnail.data,
                _CONTENT_TYPE_WEBP,
                variant=DerivativeKind.thumbnail.value,
            )
            logger.debug(
                _ENCODED_EVENT,
                assetId=asset_id,
                derivative=DerivativeKind.thumbnail.value,
                bytes=thumbnail.byte_count,
                quality=thumbnail.quality,
            )
            await derivatives.report(
                asset_id=asset_id,
                derivative=DerivativeKind.thumbnail,
                object_key=object_key,
                content_hash=content_hash,
                byte_count=thumbnail.byte_count,
                width=thumbnail.width,
                height=thumbnail.height,
                format=DerivativeFormat.webp,
                processor_version=preset.processor_version,
                watermark_version=preset.watermark_version,
            )
        finally:
            downloaded.unlink(missing_ok=True)
    except StorageError as failure:
        return _failed(logger, asset_id, failure.code, failure.retryable)
    except MediaRefused as refusal:
        return _failed(logger, asset_id, refusal.code, refusal.retryable)
    except Exception as failure:  # an unmodelled failure is the taxonomy's internal_error
        return _unexpected(logger, asset_id, failure)
    return DerivativeOutcome(asset_id=asset_id, byte_count=thumbnail.byte_count)


def _failed(logger: Logger, asset_id: str, code: ErrorCode, retryable: bool) -> DerivativeOutcome:
    """Log one classified derivative failure and build its outcome.

    Args:
        logger: The log port.
        asset_id: The media asset the derivative belongs to.
        code: The taxonomy member the failure was classified with.
        retryable: Whether another attempt may succeed.

    Returns:
        The classified outcome, which the caller treats as best effort.

    """
    # The port names the level ``warn`` (conventions §6.2); ``log`` avoids G010,
    # which reads a ``.warn`` method name as the standard library's alias.
    logger.log(
        "warn",
        _FAILED_EVENT,
        assetId=asset_id,
        derivative=DerivativeKind.thumbnail.value,
        code=code.value,
    )
    return DerivativeOutcome(asset_id=asset_id, code=code, retryable=retryable)


def _unexpected(logger: Logger, asset_id: str, failure: BaseException) -> DerivativeOutcome:
    """Log one unmodelled failure with the ``err`` object and classify it.

    Args:
        logger: The log port.
        asset_id: The media asset the derivative belongs to.
        failure: The exception no stage modelled.

    Returns:
        The retryable ``internal_error`` outcome.

    """
    code = classify_exception(failure)
    logger.error(
        _FAILED_EVENT,
        assetId=asset_id,
        derivative=DerivativeKind.thumbnail.value,
        err={"type": type(failure).__name__, "code": code.value, "message": str(failure)},
    )
    return DerivativeOutcome(asset_id=asset_id, code=code, retryable=code.retryable is True)
