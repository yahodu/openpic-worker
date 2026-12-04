"""The bounded adaptive quality loop: encode WebP until the file fits.

Contract: `docs/API Contract.md` §10.3.2 (the WebP-only derivative) and the
schema's §16.1 (``media_assets``: the derivative's byte size is a stored fact),
plus `docs/Thumbnail Generation and Cache flow.md` §41 (start high, step down,
stop at a floor and accept the larger file when the ceiling is impossible) and
`docs/CONVENTIONS.md` §7 (the start, the step, the floor and the ceiling are the
validated settings).

The loop is bounded by construction: every attempt strictly lowers the quality
and the floor is the last attempt, so it cannot run forever. A preset whose start
is below its floor is refused at boot by
`openpic_worker.media.thumbnail.build_thumbnail_preset` instead of looping here.
The chosen quality is returned so the caller can log why a file is larger than
the target without re-running the encode.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

__all__ = ["WEBP_FORMAT", "encode_bounded"]

#: The one container a derivative is written in (contract §10.3.2).
WEBP_FORMAT = "WEBP"

#: The smallest decrement, so a zero step is still a strictly lower quality.
_MINIMUM_STEP = 1


def encode_bounded(
    image: Image.Image,
    *,
    start_quality: int,
    min_quality: int,
    quality_step: int,
    target_max_bytes: int,
) -> tuple[bytes, int]:
    """Encode one image as WebP within a byte ceiling, or at the quality floor.

    The first attempt uses ``start_quality``. While the encoded file exceeds
    ``target_max_bytes`` the quality drops by ``quality_step``, clamped to
    ``min_quality``, and the floor's output is accepted even when it is still over
    the ceiling: the target is a target, not a guarantee (§41).

    Args:
        image: The resized, watermarked derivative.
        start_quality: The quality the first attempt uses.
        min_quality: The floor the loop never goes below.
        quality_step: The quality reduction per attempt.
        target_max_bytes: The byte ceiling the loop aims for.

    Returns:
        The encoded bytes and the quality that produced them.

    """
    quality = start_quality
    data = _encoded(image, quality)
    while len(data) > target_max_bytes and quality > min_quality:
        quality = max(quality - max(quality_step, _MINIMUM_STEP), min_quality)
        data = _encoded(image, quality)
    return data, quality


def _encoded(image: Image.Image, quality: int) -> bytes:
    """Encode one image as WebP at one quality.

    Args:
        image: The pixels to encode.
        quality: The WebP quality, 1-100.

    Returns:
        The encoded WebP bytes.

    """
    buffer = io.BytesIO()
    image.save(buffer, format=WEBP_FORMAT, quality=quality)
    return buffer.getvalue()
