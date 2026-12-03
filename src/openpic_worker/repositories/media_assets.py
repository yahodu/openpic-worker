"""The content-addressed media-asset reader (schema §16.1).

Contract: `docs/CONVENTIONS.md` §1.2 leaves ``media_assets`` read-only for the
worker, so this module exposes one read and no write. The lookup is keyed by the
tenant and the content hash, so an asset another tenant uploaded is invisible
even when the bytes are identical.
"""

from __future__ import annotations

from openpic_worker.contracts.work_items import MediaAssetDoc
from openpic_worker.repositories.base import _Repository
from openpic_worker.repositories.collections import MEDIA_ASSETS

__all__ = ["MediaAssetsRepository"]

#: The kind a tenant mismatch is logged with.
_KIND = "media_asset"


class MediaAssetsRepository(_Repository):
    """The repository over ``media_assets`` (schema §16.1)."""

    async def get_by_content_hash(self, content_hash: str) -> MediaAssetDoc | None:
        """Read the asset this tenant stored under one content hash.

        Args:
            content_hash: The SHA-256 digest naming the asset.

        Returns:
            The validated document, or ``None`` when this tenant has no such asset.

        """
        return await self._read(
            MEDIA_ASSETS,
            {"contentHash": content_hash},
            model=MediaAssetDoc,
            kind=_KIND,
            item_id=content_hash,
        )
