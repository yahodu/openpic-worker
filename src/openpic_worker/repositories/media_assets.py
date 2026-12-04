"""The content-addressed media-asset reader (schema §16.1).

Contract: `docs/CONVENTIONS.md` §1.2 leaves ``media_assets`` read-only for the
worker, so this module exposes reads and no write. The lookup is keyed by the
tenant and either the content hash or the document id, so an asset another
tenant uploaded is invisible even when the bytes are identical.

``get_asset`` is a module function for the same reason ``upsert_faces`` is: the
enumerated repository surface of ``tests/unit/test_repository_isolation.py`` is
the authority on what a repository class exposes.
"""

from __future__ import annotations

from openpic_worker.contracts.work_items import MediaAssetDoc
from openpic_worker.repositories.base import _object_id, _Repository
from openpic_worker.repositories.collections import MEDIA_ASSETS

__all__ = ["MediaAssetsRepository", "get_asset"]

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


async def get_asset(repository: MediaAssetsRepository, asset_id: str) -> MediaAssetDoc | None:
    """Read one media asset by its id, refusing a foreign tenant as absent.

    Args:
        repository: The media-assets repository the read goes through.
        asset_id: The asset's 24-hex document id, named by the event image row.

    Returns:
        The validated document, or ``None`` when it is absent or foreign.

    """
    return await repository._read(
        MEDIA_ASSETS,
        {"_id": _object_id(asset_id)},
        model=MediaAssetDoc,
        kind=_KIND,
        item_id=asset_id,
    )
