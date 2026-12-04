"""The derivative-complete client: ten strict fields and an opaque handle.

Contract: `docs/API Contract.md` §10.3.2 (``POST
/internal/media/derivative-complete``: ``assetId``, ``derivative``,
``objectKeyRef``, ``bytes``, ``width``, ``height``, ``format``,
``processorVersion``, ``watermarkVersion`` and ``contentHash``), §0.15 (an object
key never crosses the wire: the stored key is derived server-side from the
asset's own hash) and §10.3.3, plus `docs/CONVENTIONS.md` §6.4/§6.5 (the event
name, and an object key or a handle never reaching a line) and ADR-0004 (the
report and derivative routes are the only ways a result leaves the worker).

``objectKeyRef`` is a correlation id drawn from the injected generator: it is not
the key, it is not derived from the key, and it never reaches a log line. The
``contentHash`` sent is the asset's own hash, because the server derives the
stored key from it and refuses a body that disagrees.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.derivative import (
    DerivativeCompleteRequest,
    DerivativeFormat,
    DerivativeKind,
)

if TYPE_CHECKING:
    from random import Random

    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.logging.port import Logger

__all__ = ["DerivativeClient"]

#: The route name this module owns; a module constant, so the guard can read it.
_ROUTE = "derivative_complete"

_REPORTED_EVENT = "media.derivative.reported"

#: The width of the drawn handle, in bits; 32 hex characters identify one report.
_HANDLE_BITS = 128


class DerivativeClient:
    """The derivative-complete route over the signed transport."""

    def __init__(self, *, client: InternalApiClient, logger: Logger, refs: Random) -> None:
        """Bind the transport, the log port and the handle generator.

        Args:
            client: The signed client the completion is posted through.
            logger: The port the one completion line is emitted on.
            refs: The injected generator the opaque handle is drawn from.

        """
        self._client = client
        self._logger = logger
        self._refs = refs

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
        """Post one derivative completion and log the asset and the variant.

        Args:
            asset_id: The media asset the derivative belongs to.
            derivative: The derivative variant the worker generated.
            object_key: The key the worker wrote to; it stays server-side.
            content_hash: The asset's own hash; the server derives the key from it.
            byte_count: The derivative's size in bytes.
            width: The derivative's width in pixels.
            height: The derivative's height in pixels.
            format: The encoding, closed on the route's allow-list.
            processor_version: The thumbnail processor's version.
            watermark_version: The watermark version applied.

        Raises:
            ValidationError: When a field is outside the strict body.
            InternalApiError: When the call is refused or no answer arrived.

        """
        del object_key
        request = DerivativeCompleteRequest(
            asset_id=asset_id,
            derivative=derivative,
            object_key_ref=f"{self._refs.getrandbits(_HANDLE_BITS):032x}",
            bytes=byte_count,
            width=width,
            height=height,
            format=format,
            processor_version=processor_version,
            watermark_version=watermark_version,
            content_hash=content_hash,
        )
        await self._client.post_signed(_ROUTE, request)
        self._logger.info(
            _REPORTED_EVENT,
            assetId=asset_id,
            derivative=derivative.value,
            bytes=byte_count,
        )
