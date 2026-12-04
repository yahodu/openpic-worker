"""The watermark: one deterministic mark, blended from a boot-loaded asset.

Contract: `docs/API Contract.md` §10.3.2 (the derivative the completion route
accepts) and the schema's §16.1 (``media_assets``: a derivative carries its
format, its dimensions and its two version numbers), plus
`docs/Thumbnail Generation and Cache flow.md` §42 (a fixed asset, deterministic
placement, a visible opacity, baked into the stored WebP) and
`docs/CONVENTIONS.md` §7 (no hard-coded tunable: the anchor, the opacity and the
scale are validated settings fields).

The asset is read once at boot into the immutable :class:`Watermark` value, so no
event, request or queue message can select the mark. Placement is a pure function
of the derivative's own geometry, so one payload and one preset produce
byte-identical output — which is what the content-addressed key requires.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

from PIL import Image

__all__ = ["Watermark", "WatermarkAnchor", "place_watermark"]

#: The five closed placements a configured anchor may name (conventions §7).
WatermarkAnchor = Literal["bottom-right", "bottom-left", "top-right", "top-left", "center"]

#: The scale and opacity denominator: both are integer percents.
_PERCENT = 100

#: The 256 alpha levels an eight-bit band holds.
_ALPHA_LEVELS = 256


@dataclass(frozen=True, slots=True)
class Watermark:
    """One configured mark: the asset's bytes and where the blend puts it.

    Attributes:
        asset: The asset's encoded bytes, read once at boot.
        anchor: The corner or centre the mark is placed at.
        opacity: The blend percent, 1-100.
        scale: The mark's width as a percent of the derivative's long side.

    """

    asset: bytes
    anchor: WatermarkAnchor
    opacity: int
    scale: int


def place_watermark(image: Image.Image, *, watermark: Watermark, long_edge: int) -> Image.Image:
    """Blend one configured mark into a resized derivative.

    The mark's width is ``scale`` percent of the derivative's long side, and its
    height keeps the asset's own aspect ratio, so the placement is a pure function
    of the geometry. The asset's alpha is scaled by ``opacity``; the photo is never
    cropped and the mark never moves, so two runs over one preset agree exactly.

    Args:
        image: The resized derivative.
        watermark: The configured mark.
        long_edge: The derivative's long side, in pixels.

    Returns:
        The marked derivative, in RGB.

    """
    width = max(1, round(long_edge * watermark.scale / _PERCENT))
    with Image.open(io.BytesIO(watermark.asset)) as asset:
        height = max(1, round(width * asset.height / asset.width))
        mark = asset.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    mark.putalpha(
        mark.getchannel("A").point(
            [level * watermark.opacity // _PERCENT for level in range(_ALPHA_LEVELS)]
        )
    )
    base = image.convert("RGBA")
    base.alpha_composite(mark, _origin(base.size, mark.size, watermark.anchor))
    return base.convert("RGB")


def _origin(
    derivative: tuple[int, int], mark: tuple[int, int], anchor: WatermarkAnchor
) -> tuple[int, int]:
    """Return the mark's top-left corner for one configured anchor.

    Args:
        derivative: The derivative's ``(width, height)``.
        mark: The mark's ``(width, height)``.
        anchor: The configured placement.

    Returns:
        The ``(x, y)`` the mark is composited at, which is never negative.

    """
    width, height = derivative
    mark_width, mark_height = mark
    if anchor == "center":
        return ((width - mark_width) // 2, (height - mark_height) // 2)
    left = 0 if anchor in {"top-left", "bottom-left"} else width - mark_width
    top = 0 if anchor in {"top-left", "top-right"} else height - mark_height
    return (left, top)
