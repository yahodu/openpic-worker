"""The event-image arm's sibling stage: resolve the asset, then generate the derivative.

Contract: `docs/CONVENTIONS.md` §1.2 (``media_assets`` is read-only for the worker)
and §1.3 (the derivative route publishes the completion), `docs/API Contract.md`
§10.3.2 (the derivative-complete body and the WebP-only format) and the schema's
§16.1 and §16.3 (the asset names the content hash and the original key the event
image's ``assetId`` points at).

``pipeline.derivative.generate_thumbnail`` is the work; this module only joins it
to the arm. The arm hands over the claimed ``EventImageDoc``, whose ``assetId`` is
the only storage reference it carries, so the asset's own content hash and object
key are read here — the key never reaches a log line (conventions §6.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.pipeline.derivative import DerivativeOutcome, generate_thumbnail
from openpic_worker.repositories.media_assets import MediaAssetsRepository, get_asset

if TYPE_CHECKING:
    from openpic_worker.contracts.work_items import EventImageDoc
    from openpic_worker.logging.port import Logger
    from openpic_worker.media.thumbnail import ThumbnailPreset, ThumbnailRenderer
    from openpic_worker.pipeline.derivative import DerivativeReporter
    from openpic_worker.ports.storage import StoragePort

__all__ = ["MediaThumbnailStage"]

#: The operator-facing message an absent media asset is answered with.
_ABSENT_ASSET = "the media asset the image names is absent"


@dataclass(frozen=True, slots=True)
class MediaThumbnailStage:
    """The ``ThumbnailStage`` the arm is wired with: one item in, one outcome out."""

    media_assets: MediaAssetsRepository
    storage: StoragePort
    derivatives: DerivativeReporter
    renderer: ThumbnailRenderer
    preset: ThumbnailPreset
    logger: Logger

    async def run(self, item: EventImageDoc) -> DerivativeOutcome:
        """Generate and report one event image's thumbnail, never raising.

        Args:
            item: The claimed event image, whose ``asset_id`` names the asset.

        Returns:
            The classified outcome; an absent asset is a retryable
            ``download_failed`` rather than a crash, because the row may be
            racing the control plane's own cleanup.

        """
        asset = await get_asset(self.media_assets, item.asset_id)
        if asset is None:
            return DerivativeOutcome(
                asset_id=item.asset_id, code=ErrorCode.download_failed, retryable=True
            )
        return await generate_thumbnail(
            asset_id=item.asset_id,
            content_hash=asset.content_hash,
            original_key=asset.storage.object_key,
            storage=self.storage,
            derivatives=self.derivatives,
            renderer=self.renderer,
            preset=self.preset,
            logger=self.logger,
        )
