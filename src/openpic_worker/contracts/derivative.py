"""The derivative-complete request body, strict and carrying no raw object key.

Contract: `docs/API Contract.md` §10.3.2. The worker reports a generated
derivative through this body; the storage key is an opaque server-issued handle,
so a body-supplied ``objectKey`` is refused locally (conventions §9) and the
format is closed on the one value the route's allow-list accepts.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from openpic_worker.contracts._base import WriteModel
from openpic_worker.contracts.ids import ObjectIdHex, Sha256Hex

__all__ = ["DerivativeCompleteRequest", "DerivativeFormat", "DerivativeKind"]


class DerivativeKind(StrEnum):
    """The derivative names the worker reports (contract §10.3.2)."""

    thumbnail = "thumbnail"


class DerivativeFormat(StrEnum):
    """The route's WebP-only format allow-list (contract §10.3.2)."""

    webp = "webp"


class DerivativeCompleteRequest(WriteModel):
    """The derivative-complete body, shape-exact and without a storage key (contract §10.3.2)."""

    asset_id: ObjectIdHex
    derivative: DerivativeKind
    object_key_ref: str
    bytes: int = Field(ge=0)
    width: int
    height: int
    format: DerivativeFormat
    processor_version: int
    watermark_version: int
    content_hash: Sha256Hex
