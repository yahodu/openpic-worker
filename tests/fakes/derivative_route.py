"""The shipped derivative-complete route, in memory, for the journey specs.

Contract: measured against `openpic-webapp`
``apps/web/src/app/api/v1/internal/media/derivative-complete/route.ts`` on
2026-12-04. The route takes a strict ten-field body, answers `not_found` for an
unknown asset, refuses a body whose `contentHash` disagrees with the stored asset
*before* any write, derives the stored key from **the asset's own** hash and the
requested format (`<variant>s/<contentHash>.<format>`), stores it under
`derivatives.<variant>` and advances the asset to `derivatives_ready`.

The fake is a fake and not a mock: it holds the asset state and applies the
transition, so a spec measures that the report the worker sent is a report this
server would have accepted, and reads the resulting state back. It answers no
secret, opens no socket and never resolves the opaque handle.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import httpx

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["AssetState", "DerivativeRoute"]

#: The status an accepted report advances the asset to (the route's own literal).
READY = "derivatives_ready"

#: The stored status a seeded asset starts at.
PROCESSING = "processing"


@dataclass
class AssetState:
    """One ``media_assets`` document, as far as the derivative route reads it."""

    asset_id: str
    content_hash: str
    status: str = PROCESSING
    derivatives: dict[str, str] = field(default_factory=dict)


class DerivativeRoute:
    """The route's reducer over one asset map, with the requests it saw."""

    def __init__(self, assets: Mapping[str, AssetState]) -> None:
        """Bind the asset map.

        Args:
            assets: The asset id to document map this server holds.

        """
        self.assets = assets
        self.requests: list[httpx.Request] = []
        self.accepted: list[Mapping[str, object]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Apply one completion, or answer the refusal the route would give.

        Args:
            request: The signed completion request.

        Returns:
            The route's answer: the new status, or the refusal.

        """
        self.requests.append(request)
        body = json.loads(request.content)
        assert isinstance(body, dict), "the completion body is one JSON object"
        record = cast("Mapping[str, object]", body)
        asset = self.assets.get(str(record.get("assetId", "")))
        if asset is None:
            return httpx.Response(404, json={"error": {"code": "not_found"}})
        if record.get("contentHash") != asset.content_hash:
            return httpx.Response(422, json={"error": {"code": "validation_failed"}})

        variant = str(record["derivative"])
        asset.derivatives[variant] = f"{variant}s/{asset.content_hash}.{record['format']}"
        asset.status = READY
        self.accepted.append(record)
        return httpx.Response(200, json={"status": READY})
