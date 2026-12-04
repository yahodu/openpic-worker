"""One face's measured result, and the encoder that makes it index-ready.

Contract: `docs/Notification and Database Design.md` §17.3 (``imageFaces``: the
``faceIndex``, the geometry, the quality signals and ``vectors.<spaceKey>`` as
**BinData subtype 9, FLOAT32, L2-normalised on write**), §17.2 (the recognition row
fixes the width and the space) and `docs/CONVENTIONS.md` §9 (an embedding is
biometric data and never reaches a log line), plus ADR-0014 (an unmeasured value is
absent, never a default) and ADR-0018 D2 and D7 (the encoding and the quality
signals).

``FaceResult`` is a frozen ``BaseModel``, not a boundary ``ContractModel``: it
carries a ``bson.Binary``, which has no JSON wire form, so it never crosses the
report boundary (ADR-0018, rejected alternative). The ``Binary`` type is imported
from the repository boundary, which is the only package OP-166's driver-import
guard lets name it.
"""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, field_validator

from openpic_worker.contracts.inference import BoundingBox
from openpic_worker.repositories.bson_types import Binary

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["EMBEDDING_SUBTYPE", "EmbeddingRefused", "FaceResult", "encode_embedding"]

#: The BSON binary subtype MongoDB's float32 vector index accepts (§17.3).
EMBEDDING_SUBTYPE = 9

#: How close to one a stored vector's L2 norm must be (§17.3, "normalised on write").
NORM_TOLERANCE = 1e-5

#: The bytes one IEEE-754 float32 element occupies.
_FLOAT32_BYTES = 4


class EmbeddingRefused(Exception):
    """A vector cannot be stored: wrong width, non-finite, or all-zero (§17.3)."""


def encode_embedding(vector: Sequence[float], *, dimensions: int) -> Binary:
    """Encode one model vector in the exact form the vector index accepts.

    The values are cast to little-endian IEEE-754 float32 **first**, then
    L2-normalised on the float32 values, then packed, so the stored vector's norm
    is one and the index dot product equals cosine (ADR-0018 D2).

    Args:
        vector: The raw vector an engine answered; it need not be normalised.
        dimensions: The model set's embedding width, which the vector must match.

    Returns:
        The payload as ``bson.Binary`` subtype 9, exactly ``4 * dimensions`` bytes.

    Raises:
        EmbeddingRefused: When the vector's width is wrong, an element is not
            finite, or every element is zero.

    """
    if len(vector) != dimensions:
        message = f"a {dimensions}-dimensional space cannot store a {len(vector)}-element vector"
        raise EmbeddingRefused(message)
    try:
        cast = struct.unpack(f"<{dimensions}f", struct.pack(f"<{dimensions}f", *vector))
    except (OverflowError, struct.error) as failure:
        message = "a vector element is outside the float32 range"
        raise EmbeddingRefused(message) from failure
    if not all(math.isfinite(element) for element in cast):
        message = "a vector must be finite in every element"
        raise EmbeddingRefused(message)
    norm = math.sqrt(sum(element * element for element in cast))
    if norm == 0.0:
        message = "an all-zero vector has no direction and cannot be normalised"
        raise EmbeddingRefused(message)
    payload = struct.pack(f"<{dimensions}f", *(element / norm for element in cast))
    return Binary(payload, subtype=EMBEDDING_SUBTYPE)


class FaceResult(BaseModel):
    """One face of one image, in the shape the ``imageFaces`` upsert writes (§17.3)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    face_index: int
    bbox: BoundingBox
    det_score: float
    landmark_quality: float | None = None
    blur_score: float | None = None
    yaw_pitch_roll: tuple[float, float, float] | None = None
    space_key: str
    embedding: Binary

    @field_validator("embedding")
    @classmethod
    def _the_embedding_is_index_ready(cls, value: Binary) -> Binary:
        """Refuse a payload the vector index cannot read or compare (§17.3).

        Args:
            value: The encoded embedding.

        Returns:
            The unchanged payload once it is subtype 9 and L2-normalised.

        Raises:
            ValueError: When the subtype is wrong, the width is not a float32
                multiple, or the decoded norm is not one within ``NORM_TOLERANCE``.

        """
        if value.subtype != EMBEDDING_SUBTYPE:
            message = "an embedding must be BSON binary subtype 9 (float32)"
            raise ValueError(message)
        if len(value) == 0 or len(value) % _FLOAT32_BYTES:
            message = "an embedding payload must be a non-empty multiple of four bytes"
            raise ValueError(message)
        values = struct.unpack(f"<{len(value) // _FLOAT32_BYTES}f", value)
        norm = math.sqrt(sum(element * element for element in values))
        if not math.isfinite(norm) or abs(norm - 1.0) > NORM_TOLERANCE:
            message = f"an embedding must be L2-normalised on write, got a norm of {norm!r}"
            raise ValueError(message)
        return value
