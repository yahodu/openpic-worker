"""The derivative's pixels: decode under guard, resize by long edge, encode WebP.

Contract: `docs/API Contract.md` §10.3.2 (the derivative-complete body and its
WebP-only format) and the schema's §16.1 (``media_assets``: a derivative carries
its format, its dimensions, its byte size and the processor and watermark
versions), plus `docs/Thumbnail Generation and Cache flow.md` §4.3 (WebP, around
600 px on the long side, watermark included, 30-70 KB as a target and not a
guarantee), §41 (the adaptive loop and the orientation rule: a portrait must not
become a landscape) and §42 (the mark is baked into the stored file), and
`docs/CONVENTIONS.md` §9 (the guards run before any derivative pixel is written),
§8.1 (a refusal is a taxonomy code) and §7 (every tunable is a validated setting),
with ADR-0018 D3 and ADR-0022 (the orientation is applied to the stripped pixels
by ``media.decode``).

`PillowRenderer` consumes `decode_image`'s working copy rather than opening the
payload again, so the byte cap, the pixel cap, the metadata strip and the
orientation are the guards' single decision and never a second opinion.
`build_thumbnail_preset` is the one place configuration becomes a preset, so a
preset no derivative can honour is a boot error naming the environment key.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from PIL import Image

from openpic_worker.config.errors import ConfigError
from openpic_worker.media.decode import DEFAULT_DECODER, ImageDecoder, decode_image
from openpic_worker.media.encode import encode_bounded
from openpic_worker.media.guards import DEFAULT_MEDIA_LIMITS, MediaLimits
from openpic_worker.media.watermark import Watermark, WatermarkAnchor, place_watermark

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings

__all__ = [
    "PillowRenderer",
    "Thumbnail",
    "ThumbnailPreset",
    "ThumbnailRenderer",
    "Watermark",
    "WatermarkAnchor",
    "build_thumbnail_preset",
]


@dataclass(frozen=True, slots=True)
class ThumbnailPreset:
    """Every knob one derivative honours, validated and frozen at boot.

    Attributes:
        long_edge: The long side of the derivative, in pixels.
        start_quality: The WebP quality the adaptive loop starts at.
        min_quality: The quality floor the loop never goes below.
        quality_step: The quality reduction per attempt.
        target_max_bytes: The byte ceiling the loop aims for.
        processor_version: The version stamped on the derivative.
        watermark_version: The watermark version stamped on the derivative.
        watermark: The configured mark, or ``None`` for an unwatermarked preset.

    """

    long_edge: int
    start_quality: int
    min_quality: int
    quality_step: int
    target_max_bytes: int
    processor_version: int
    watermark_version: int
    watermark: Watermark | None = None


@dataclass(frozen=True, slots=True)
class Thumbnail:
    """One rendered derivative: the encoded file and the facts it reports.

    Attributes:
        data: The encoded WebP bytes.
        width: The width the encoded file decodes to.
        height: The height the encoded file decodes to.
        quality: The WebP quality that produced the accepted file.

    """

    data: bytes
    width: int
    height: int
    quality: int

    @property
    def byte_count(self) -> int:
        """Return the encoded file's length, which is what the store holds.

        Returns:
            ``len(data)``, never a pre-encode estimate.

        """
        return len(self.data)


class ThumbnailRenderer(Protocol):
    """The render seam: one untrusted payload in, one encoded derivative out."""

    def render(self, raw: bytes) -> Thumbnail:
        """Render one payload into a WebP derivative.

        Args:
            raw: The bytes the media guards already accepted.

        Returns:
            The encoded derivative and the facts it reports.

        """
        ...


class PillowRenderer:
    """The Pillow renderer: guard, resize by long edge, watermark, encode.

    The preset is bound at construction, so the renderer and the pipeline cannot
    disagree about the edge or the two version numbers.
    """

    def __init__(
        self,
        *,
        preset: ThumbnailPreset,
        limits: MediaLimits = DEFAULT_MEDIA_LIMITS,
        decoder: ImageDecoder = DEFAULT_DECODER,
    ) -> None:
        """Bind the preset and the two guard seams.

        Args:
            preset: The derivative preset every render honours.
            limits: The byte and pixel caps the guards apply.
            decoder: The decode seam; production uses Pillow.

        """
        self._preset = preset
        self._limits = limits
        self._decoder = decoder

    def render(self, raw: bytes) -> Thumbnail:
        """Render one payload into a WebP derivative.

        The payload is decoded through `decode_image`, so a refused container or a
        cap breach is the guards' refusal and not a second decision here; only the
        stripped, oriented working copy reaches the resize.

        Args:
            raw: The untrusted payload the stage received.

        Returns:
            The encoded derivative, whose reported facts are the encoded file's.

        Raises:
            MediaRefused: When the media guards refuse the payload.

        """
        decoded = decode_image(raw, limits=self._limits, decoder=self._decoder)
        with Image.open(io.BytesIO(decoded.data)) as opened:
            image = _resized(opened, self._preset.long_edge)
        if self._preset.watermark is not None:
            image = place_watermark(
                image, watermark=self._preset.watermark, long_edge=self._preset.long_edge
            )
        data, quality = encode_bounded(
            image,
            start_quality=self._preset.start_quality,
            min_quality=self._preset.min_quality,
            quality_step=self._preset.quality_step,
            target_max_bytes=self._preset.target_max_bytes,
        )
        with Image.open(io.BytesIO(data)) as encoded:
            width, height = encoded.size
        return Thumbnail(data=data, width=width, height=height, quality=quality)


def build_thumbnail_preset(settings: Settings) -> ThumbnailPreset:
    """Map the validated configuration onto the preset one derivative honours.

    The watermark asset is read here, once per process, so an event or a request
    can never choose the mark. A ``none`` preset never reads the asset, so a
    deployment without one still produces derivatives.

    Args:
        settings: The validated settings the boot built.

    Returns:
        The preset every render of this process uses.

    Raises:
        ConfigError: When the floor is above the start (the loop could never
            reduce) or a watermarked preset names no readable asset. The error
            names the environment key an operator fixes.

    """
    if settings.thumbnail_start_quality < settings.thumbnail_min_quality:
        reason = "must not exceed THUMBNAIL_START_QUALITY: the loop could never reduce"
        raise ConfigError([("THUMBNAIL_MIN_QUALITY", reason)])
    return ThumbnailPreset(
        long_edge=settings.thumbnail_long_edge,
        start_quality=settings.thumbnail_start_quality,
        min_quality=settings.thumbnail_min_quality,
        quality_step=settings.thumbnail_quality_step,
        target_max_bytes=settings.thumbnail_target_max_bytes,
        processor_version=settings.thumbnail_processor_version,
        watermark_version=settings.watermark_version,
        watermark=_watermark(settings),
    )


def _watermark(settings: Settings) -> Watermark | None:
    """Return the configured mark, or ``None`` for the ``none`` mode.

    Args:
        settings: The validated settings the boot built.

    Returns:
        The mark over the asset's bytes, or ``None``.

    Raises:
        ConfigError: When the mode is ``event`` and the path names no readable
            file, naming ``WATERMARK_ASSET_PATH``.

    """
    if settings.watermark_mode == "none":
        return None
    path = settings.watermark_asset_path
    if path is None or not path.is_file():
        reason = "must name a readable watermark asset when WATERMARK_MODE is event"
        raise ConfigError([("WATERMARK_ASSET_PATH", reason)])
    return Watermark(
        asset=path.read_bytes(),
        anchor=settings.watermark_anchor,
        opacity=settings.watermark_opacity,
        scale=settings.watermark_scale,
    )


def _resized(image: Image.Image, long_edge: int) -> Image.Image:
    """Scale one working copy so its long side lands on the configured edge.

    The scale factor comes from the long side alone and is applied to both, so the
    aspect ratio survives and a portrait stays portrait; no crop is taken.

    Args:
        image: The stripped, oriented working copy.
        long_edge: The configured long side, in pixels.

    Returns:
        The resized RGB image, whose long side is ``long_edge``.

    """
    width, height = image.size
    scale = long_edge / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
