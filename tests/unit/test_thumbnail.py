"""U1-U9 — the derivative's pixels, its metadata, its size target and its preset.

Contract: `docs/Thumbnail Generation and Cache flow.md` §4.3 (WebP, around 600 px on
the long side, watermark included, a 30-70 KB target treated as a target and not a
guarantee), §41 (the adaptive quality loop and the orientation rule: a portrait must
not become a landscape), §42 (the watermark is baked in, deterministically placed,
from a fixed asset), §39 (the stored derivative's metadata) and §40 (the processor
and watermark versions are stored so a stale derivative is identifiable). Plus
`docs/CONVENTIONS.md` §9 (untrusted media: the OP-169 guards cap the bytes and the
pixels and strip the metadata before any derivative is written), §8.1 (a refusal is
a taxonomy code) and §7 (no hard-coded tunable), ADR-0018 D3 (the guard order),
ADR-0020 D2 (a strip is a byte rewrite) and ADR-0022 (the EXIF orientation is applied
to the stripped pixels before anything else reads them).

The module under test is ``openpic_worker.media.thumbnail``. The contract:

- ``Watermark`` is a frozen value: the asset's bytes, the anchor, the opacity in
  percent and the scale as a percent of the derivative's long side.
- ``ThumbnailPreset`` is a frozen value: the long edge, the start quality, the floor,
  the step, the byte ceiling, the two versions and the optional watermark.
- ``Thumbnail`` is a frozen value: the encoded bytes, the width and height the
  encoder produced, the quality actually used, and ``byte_count`` (``len(data)``).
- ``ThumbnailRenderer`` is the render seam (``render(raw) -> Thumbnail``), and
  ``PillowRenderer(*, preset, limits=..., decoder=...)`` is the Pillow one.
- ``build_thumbnail_preset(settings) -> ThumbnailPreset`` maps the validated
  configuration onto the preset, refusing a configuration no derivative can honour
  with a ``ConfigError`` that names the environment key.

The renderer receives the bytes the OP-169 pipeline already accepted: it decodes
through ``decode_image`` rather than opening the payload itself, so the byte cap, the
pixel cap, the strip and the orientation are the guards' and never a second opinion.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pytest
from factories.images import (
    ARTIST_MARKER,
    CAMERA_MAKE,
    CAMERA_MODEL,
    garbage_jpeg,
    marker_png,
    pixel_bomb_png,
    solid_png,
    tagged_jpeg,
    tagged_png,
    texture_jpeg,
    unreadable_jpeg,
    watermark_png,
)
from fixtures.thumbnail_builders import (
    LONG_EDGE,
    MIN_QUALITY,
    QUALITY_STEP,
    START_QUALITY,
    TARGET_MAX_BYTES,
    thumbnail_preset,
)
from openpic_worker.config.errors import ConfigError
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.media.guards import MediaRefused
from openpic_worker.media.thumbnail import (
    PillowRenderer,
    Thumbnail,
    ThumbnailPreset,
    Watermark,
    build_thumbnail_preset,
)
from PIL import Image, ImageStat

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from openpic_worker.media.thumbnail import WatermarkAnchor


pytestmark = pytest.mark.unit

#: The two colours a marker or a watermark fixture is built from.
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

#: The TIFF/Exif tags a derivative must not carry.
ORIENTATION_TAG = 0x0112
MAKE_TAG = 0x010F
GPS_IFD = 0x8825

#: The eight-byte Exif identifier a JPEG `APP1` payload opens with.
EXIF_IDENTIFIER = b"Exif\x00\x00"

#: The WebP chunk that would carry an Exif block.
WEBP_EXIF_CHUNK = b"EXIF"

#: The portrait marker geometry: a square in the displayed image's top-left corner,
#: far enough from every edge that a resize leaves it unambiguous.
MARKER_LEFT = 60
MARKER_TOP = 60
MARKER_SIDE = 240

#: The block sampled inside the marker, in the derivative's pixels, and the box
#: sampled where the marker must never appear.
MARKER_BOX = (30, 30, 90, 90)
OPPOSITE_BOX = (300, 500, 380, 580)

#: A grey value at or above this is the bright marker, not compression noise.
BRIGHT = 200

#: A grey value at or below this is the dark field around the marker.
DARK = 60

#: A watermark sample box inside the bottom-right corner, and one in the same rows
#: but far enough left that only a watermark wider than half the frame covers it.
WATERMARK_BOX = (520, 520, 580, 580)
BESIDE_WATERMARK_BOX = (300, 520, 420, 580)

#: The top-left sample box, which neither the bottom-right anchor nor a full-width
#: band may cover.
TOP_LEFT_BOX = (20, 20, 80, 80)

#: The grey value a black asset blended at 50 percent over white leaves behind.
HALF_OPACITY = 127.5

#: How far a lossy WebP encode may move a flat region, in grey levels.
ENCODE_TOLERANCE = 6

#: A ceiling no fixture reaches, and one no encoder can meet: the loop's two ends.
FITS = TARGET_MAX_BYTES
IMPOSSIBLE = 1024

#: The four anchors the preset accepts, of which one is exercised here as the
#: bottom-right default; the others differ only in where the same rectangle lands.
BOTTOM_RIGHT = "bottom-right"
CENTER = "center"

#: The scale a 600 px edge turns into a 120 px watermark, and one a quarter of the
#: frame's width, plus the opacity a half blend is named by.
SMALL_SCALE = 20
QUARTER = 25
HALF = 50
OPAQUE = 100


def _render(payload: bytes, *, preset: ThumbnailPreset) -> Thumbnail:
    """Render one payload through the Pillow seam.

    Args:
        payload: The untrusted bytes the stage receives.
        preset: The derivative preset to render with.

    Returns:
        The rendered derivative.

    """
    return PillowRenderer(preset=preset).render(payload)


def _mean(encoded: bytes, box: tuple[int, int, int, int]) -> float:
    """Return the mean grey level of one box of an encoded derivative.

    Args:
        encoded: The derivative's bytes.
        box: The ``(left, top, right, bottom)`` box to measure.

    Returns:
        The mean grey level, ``0`` for black and ``255`` for white.

    """
    with Image.open(io.BytesIO(encoded)) as image:
        return ImageStat.Stat(image.convert("L").crop(box)).mean[0]


def _exif_tags(encoded: bytes) -> Mapping[int, object]:
    """Return the Exif tags one encoded derivative carries.

    Args:
        encoded: The derivative's bytes.

    Returns:
        The tags; empty when the derivative carries no Exif block.

    """
    with Image.open(io.BytesIO(encoded)) as image:
        return dict(image.getexif())


def _gps_tags(encoded: bytes) -> Mapping[int, object]:
    """Return the GPS block one encoded derivative carries.

    Args:
        encoded: The derivative's bytes.

    Returns:
        The GPS tags; empty when the derivative carries none.

    """
    with Image.open(io.BytesIO(encoded)) as image:
        return dict(image.getexif().get_ifd(GPS_IFD))


def _size(encoded: bytes) -> tuple[int, int]:
    """Return the pixel size one encoded derivative decodes to.

    Args:
        encoded: The derivative's bytes.

    Returns:
        The ``(width, height)`` the encoder produced.

    """
    with Image.open(io.BytesIO(encoded)) as image:
        return image.size


def _stored_sideways(orientation: int) -> Image.Image:
    """Return the pixels a file with one orientation tag stores.

    The tag names the rotation that turns the stored pixels into the displayed ones,
    so the stored image is the displayed image turned the other way (the inverse map
    ADR-0022's `ImageOps.exif_transpose` applies).

    Args:
        orientation: The Exif orientation value, ``6`` or ``8``.

    Returns:
        The stored image: the displayed marker image, turned.

    """
    rotation = {
        6: Image.Transpose.ROTATE_90,
        8: Image.Transpose.ROTATE_270,
    }[orientation]
    with Image.open(
        io.BytesIO(
            marker_png(
                1200,
                1800,
                left=MARKER_LEFT,
                top=MARKER_TOP,
                side=MARKER_SIDE,
                background=BLACK,
                colour=WHITE,
            )
        )
    ) as displayed:
        return displayed.transpose(rotation)


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        pytest.param(1200, 1800, (400, 600), id="portrait"),
        pytest.param(1800, 1200, (600, 400), id="landscape"),
        pytest.param(900, 900, (600, 600), id="square"),
    ],
)
class TestTheResizeKeepsTheOrientation:
    """U1 — the long side lands on the edge and the shape it had is the shape it keeps.

    The design document is explicit that a portrait resized into landscape geometry
    "would look bad" (§41), so the frame's shape is part of the derivative's contract
    rather than a side effect of one resize call.
    """

    def test_the_long_side_lands_on_the_configured_edge(
        self, width: int, height: int, expected: tuple[int, int]
    ) -> None:
        """A 1200 px-wide frame and a 900 px one both end at the same long edge."""
        result = _render(solid_png(width, height, WHITE), preset=thumbnail_preset())

        assert (result.width, result.height) == expected, (
            f"a {width}x{height} frame must land at {expected} on a {LONG_EDGE} px edge, "
            f"got {(result.width, result.height)}"
        )
        assert max(result.width, result.height) == LONG_EDGE

    def test_the_pixels_it_reports_are_the_encoded_file(
        self, width: int, height: int, expected: tuple[int, int]
    ) -> None:
        """The reported size is the decoder's size, not the resize's arithmetic."""
        result = _render(solid_png(width, height, WHITE), preset=thumbnail_preset())

        assert _size(result.data) == expected
        assert (result.width, result.height) == _size(result.data)


class TestTheResizePreservesTheAspectRatio:
    """U1 — the ratio survives within one pixel, on a frame no divisor fits."""

    def test_the_aspect_ratio_is_preserved_within_one_pixel(self) -> None:
        """A 1001x751 frame keeps its ratio to within the rounding of one edge."""
        result = _render(solid_png(1001, 751, WHITE), preset=thumbnail_preset())
        expected_height = round(751 * LONG_EDGE / 1001)

        assert abs(result.width - LONG_EDGE) <= 1, (
            f"the long side must be {LONG_EDGE} within one pixel, got {result.width}"
        )
        assert abs(result.height - expected_height) <= 1, (
            f"the short side must be {expected_height} within one pixel, got {result.height}"
        )

    def test_a_portrait_never_becomes_a_landscape(self) -> None:
        """The 1200x1800 portrait frame stays taller than it is wide."""
        result = _render(solid_png(1200, 1800, WHITE), preset=thumbnail_preset())

        assert result.height > result.width, (
            "a portrait frame must stay portrait; got "
            f"{result.width}x{result.height}, which the gallery would letterbox"
        )


@pytest.mark.parametrize("orientation", [pytest.param(6, id="tag-6"), pytest.param(8, id="tag-8")])
class TestTheExifOrientationReachesTheDerivative:
    """U2 — the displayed geometry wins, and no orientation tag is written out.

    ADR-0022 applies the tag to the stripped pixels inside the media guards, so the
    renderer already holds upright, tag-free bytes. A renderer that opened the
    original again, or that resized the stored pixels, would bring back the sideways
    frame this file rejects.
    """

    def test_a_tagged_portrait_arrives_as_a_portrait(self, orientation: int) -> None:
        """The stored 1800x1200 frame displays as 1200x1800 and renders 400x600."""
        payload = tagged_png(_stored_sideways(orientation), orientation=orientation)

        result = _render(payload, preset=thumbnail_preset())

        assert _size(result.data) == (400, 600), (
            "the phone's own orientation must decide the derivative's geometry: the "
            f"stored frame is landscape, the displayed one is portrait; got {_size(result.data)}"
        )

    def test_the_marker_lands_where_the_displayed_image_puts_it(self, orientation: int) -> None:
        """The bright block is in the derivative's top-left corner, as it is displayed."""
        payload = tagged_png(_stored_sideways(orientation), orientation=orientation)

        result = _render(payload, preset=thumbnail_preset())

        assert _mean(result.data, MARKER_BOX) >= BRIGHT, (
            "the marker sits in the displayed image's top-left corner, so it must land "
            f"there in the derivative; got a mean of {_mean(result.data, MARKER_BOX):.1f}"
        )
        assert _mean(result.data, OPPOSITE_BOX) <= DARK

    def test_the_orientation_tag_is_not_written(self, orientation: int) -> None:
        """The derivative carries no orientation tag, so no viewer can turn it twice."""
        payload = tagged_png(_stored_sideways(orientation), orientation=orientation)

        result = _render(payload, preset=thumbnail_preset())

        assert ORIENTATION_TAG not in _exif_tags(result.data), (
            "the orientation was applied to the pixels; writing the tag again would "
            "turn a viewer's copy a second time (ADR-0022)"
        )
        assert EXIF_IDENTIFIER not in result.data


class TestTheMetadataIsStripped:
    """U3 — no Exif block, no GPS field and no camera field survives the derivative.

    Conventions §9 strips EXIF before any derivative is written; this class is the
    measurement that the derivative is the stripped working copy and not the original.
    """

    def test_no_exif_block_survives(self) -> None:
        """The tagged JPEG's whole Exif segment is gone from the encoded WebP."""
        payload = tagged_jpeg(_stored_sideways(6), orientation=6)
        assert EXIF_IDENTIFIER in payload, "the fixture must carry the block the strip removes"

        result = _render(payload, preset=thumbnail_preset())

        assert EXIF_IDENTIFIER not in result.data, "the derivative carries no Exif segment"
        assert WEBP_EXIF_CHUNK not in result.data, "the derivative carries no WebP EXIF chunk"

    def test_no_camera_field_survives(self) -> None:
        """The make, model and artist the original declared are absent, in every form."""
        payload = tagged_jpeg(_stored_sideways(6), orientation=6)

        result = _render(payload, preset=thumbnail_preset())
        exif = _exif_tags(result.data)

        assert exif.get(MAKE_TAG) is None
        for marker in (CAMERA_MAKE, CAMERA_MODEL, ARTIST_MARKER):
            assert marker.encode() not in result.data, f"{marker!r} survived into the derivative"

    def test_no_gps_field_survives(self) -> None:
        """The GPS block is empty: the location never reaches a public derivative."""
        payload = tagged_jpeg(_stored_sideways(6), orientation=6)

        result = _render(payload, preset=thumbnail_preset())

        assert _gps_tags(result.data) == {}, (
            "a gallery thumbnail must not publish where the photo was taken"
        )


class TestTheQualityLoopIsAdaptive:
    """U4 — start quality, step down, stop at the floor, accept the larger file.

    §41's loop is a target, not a guarantee: a detailed frame that cannot meet the
    ceiling at the floor is stored anyway. The floor is also what bounds the loop, so
    a preset whose start is below its floor is refused before the first encode.
    """

    def test_the_first_encode_is_accepted_when_it_fits_the_ceiling(self) -> None:
        """A ceiling the start quality meets is not reduced."""
        result = _render(texture_jpeg(1200, 1200), preset=thumbnail_preset(target_max_bytes=FITS))

        assert result.quality == START_QUALITY, (
            f"the loop must start at {START_QUALITY} and stop as soon as the ceiling is "
            f"met; it reported quality {result.quality}"
        )

    @pytest.mark.parametrize(
        ("step", "expected"),
        [
            pytest.param(QUALITY_STEP, 45, id="step-5-reaches-45"),
            pytest.param(15, MIN_QUALITY, id="step-15-clamps-to-the-floor"),
        ],
    )
    def test_the_loop_reduces_by_the_configured_step_until_the_output_fits(
        self, step: int, expected: int
    ) -> None:
        """The accepted quality is the first step that meets the ceiling.

        The ceiling is derived from the encoder's own output at 45, so the case does
        not pin a libwebp byte count: at a step of 5 the loop lands on 45, and at 15
        the next step is below the floor, which is where it stops.
        """
        payload = texture_jpeg(1200, 1200)
        generous = _render(payload, preset=thumbnail_preset())
        middle = _render(payload, preset=thumbnail_preset(start_quality=45))
        assert middle.quality == 45, "the fixture needs the encoder's own size at 45"
        assert generous.byte_count > middle.byte_count, (
            "the fixture texture must shrink as quality drops, otherwise the ceiling "
            "cannot separate two qualities"
        )

        result = _render(
            payload,
            preset=thumbnail_preset(quality_step=step, target_max_bytes=middle.byte_count),
        )

        assert result.byte_count <= middle.byte_count, (
            f"the accepted file is {result.byte_count} bytes at quality {result.quality} "
            f"against a {middle.byte_count} byte ceiling, so the loop stopped above it"
        )
        assert result.quality == expected, (
            f"a step of {step} from {START_QUALITY} with a floor of {MIN_QUALITY} must "
            f"accept at {expected}; it accepted at {result.quality}"
        )

    def test_the_loop_stops_at_the_floor_and_accepts_the_larger_file(self) -> None:
        """An impossible ceiling ends at the floor with a file over the ceiling."""
        result = _render(
            texture_jpeg(1200, 1200), preset=thumbnail_preset(target_max_bytes=IMPOSSIBLE)
        )

        assert result.quality == MIN_QUALITY, (
            f"the loop must stop at the floor of {MIN_QUALITY}; it reported "
            f"{result.quality}, so it either ran past the floor or gave up above it"
        )
        assert result.byte_count > IMPOSSIBLE, (
            "the floor's output is accepted even though it exceeds the ceiling; a file "
            f"of {result.byte_count} bytes cannot be under a {IMPOSSIBLE} byte ceiling"
        )

    def test_a_start_quality_below_the_floor_is_refused_at_boot(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A preset that could never terminate is a configuration error, not a loop."""
        worker_environment["WATERMARK_MODE"] = "none"
        worker_environment["THUMBNAIL_START_QUALITY"] = str(MIN_QUALITY)
        worker_environment["THUMBNAIL_MIN_QUALITY"] = str(START_QUALITY)

        with pytest.raises(ConfigError) as error:
            build_thumbnail_preset(load_settings(worker_environment))

        assert "THUMBNAIL_MIN_QUALITY" in error.value.keys, (
            f"the refusal must name the key an operator fixes; got {sorted(error.value.keys)}"
        )


class TestTheWatermark:
    """U5 — a deterministic mark, at the configured anchor, opacity and scale.

    §42 pre-generates the mark into the file: fixed asset, deterministic placement,
    visible opacity, resistant to a crop. The asset is configuration
    (``WATERMARK_ASSET_PATH``), and the ``none`` mode is a no-op rather than a
    missing-file error.
    """

    def test_the_mark_lands_at_the_configured_anchor(self) -> None:
        """A bottom-right mark darkens that corner and leaves the others white."""
        watermark = _watermark(anchor=BOTTOM_RIGHT, opacity=OPAQUE, scale=QUARTER)

        result = _render(solid_png(1200, 1200, WHITE), preset=thumbnail_preset(watermark=watermark))

        assert _mean(result.data, WATERMARK_BOX) <= DARK, "the mark must be at the anchor"
        assert _mean(result.data, TOP_LEFT_BOX) >= BRIGHT
        assert _mean(result.data, BESIDE_WATERMARK_BOX) >= BRIGHT, (
            "a bottom-right mark of half the frame's width must not cover the left side"
        )

    def test_the_mark_is_scaled_to_the_configured_fraction(self) -> None:
        """A 20 percent mark on a 600 px edge occupies 120 px and no more."""
        watermark = _watermark(anchor=BOTTOM_RIGHT, opacity=OPAQUE, scale=SMALL_SCALE)

        result = _render(solid_png(1200, 1200, WHITE), preset=thumbnail_preset(watermark=watermark))

        assert _mean(result.data, WATERMARK_BOX) <= DARK, "a 20 percent mark covers the corner"
        assert _mean(result.data, BESIDE_WATERMARK_BOX) >= BRIGHT, (
            "a 120 px mark cannot reach 300 px from the right edge; a mark scaled to the "
            "whole frame would darken that box"
        )

    @pytest.mark.parametrize(
        ("opacity", "expected"),
        [
            pytest.param(OPAQUE, 0.0, id="opaque"),
            pytest.param(HALF, HALF_OPACITY, id="half"),
        ],
    )
    def test_the_opacity_blends_the_asset_over_the_photo(
        self, opacity: int, expected: float
    ) -> None:
        """A black asset at 50 percent over white lands halfway, not at either end."""
        watermark = _watermark(anchor=BOTTOM_RIGHT, opacity=opacity, scale=SMALL_SCALE)

        result = _render(solid_png(1200, 1200, WHITE), preset=thumbnail_preset(watermark=watermark))

        observed = _mean(result.data, WATERMARK_BOX)
        assert observed == pytest.approx(expected, abs=ENCODE_TOLERANCE), (
            f"a {opacity} percent mark over white must read about {expected:.0f}; "
            f"the corner reads {observed:.1f}"
        )
        assert _mean(result.data, TOP_LEFT_BOX) >= BRIGHT

    def test_the_same_inputs_render_identical_bytes(self) -> None:
        """Two renders of one payload and one preset are byte for byte the same."""
        payload = texture_jpeg(900, 600)
        preset = thumbnail_preset(
            watermark=_watermark(anchor=BOTTOM_RIGHT, opacity=HALF, scale=SMALL_SCALE)
        )

        first = _render(payload, preset=preset)
        second = _render(payload, preset=preset)

        assert first.data == second.data, (
            "a deterministic mark and a content-addressed key require the same bytes; "
            f"the two renders differ ({len(first.data)} and {len(second.data)} bytes)"
        )

    def test_a_missing_asset_is_a_config_error_for_the_watermarked_preset(
        self, worker_environment: dict[str, str], tmp_path: Path
    ) -> None:
        """A watermarked preset whose asset is absent fails at boot, naming the key."""
        worker_environment["WATERMARK_MODE"] = "event"
        worker_environment["WATERMARK_ASSET_PATH"] = str(_absent_asset(tmp_path))

        with pytest.raises(ConfigError) as error:
            build_thumbnail_preset(load_settings(worker_environment))

        assert "WATERMARK_ASSET_PATH" in error.value.keys

    def test_the_none_preset_is_a_no_op_for_a_missing_asset(
        self, worker_environment: dict[str, str], tmp_path: Path
    ) -> None:
        """The ``none`` mode never reads the asset, so its absence is not an error."""
        worker_environment["WATERMARK_MODE"] = "none"
        worker_environment["WATERMARK_ASSET_PATH"] = str(_absent_asset(tmp_path))

        preset = build_thumbnail_preset(load_settings(worker_environment))
        result = _render(solid_png(1200, 1200, WHITE), preset=preset)

        assert preset.watermark is None
        assert _mean(result.data, WATERMARK_BOX) >= BRIGHT, (
            "the unwatermarked preset must leave the corner untouched"
        )


class TestTheEncodedOutput:
    """U6 — WebP, and the reported facts are the encoded file's own."""

    def test_the_output_is_a_webp(self) -> None:
        """The container is WebP, which is the route's only accepted format."""
        result = _render(solid_png(1200, 900, WHITE), preset=thumbnail_preset())

        with Image.open(io.BytesIO(result.data)) as image:
            assert image.format == "WEBP"

    def test_the_reported_size_is_the_encoded_file(self) -> None:
        """``byte_count`` is the file's length, and the dimensions are its own."""
        result = _render(texture_jpeg(1200, 900), preset=thumbnail_preset())

        assert result.byte_count == len(result.data)
        assert (result.width, result.height) == _size(result.data), (
            "a pre-encode estimate would disagree with the file the store holds; "
            f"reported {(result.width, result.height)}, encoded {_size(result.data)}"
        )


class TestTheDecodeGuardsApply:
    """U8 — the OP-169 guards run here too, and a huge frame is bounded.

    The renderer consumes ``decode_image``'s working copy, so a payload the guards
    refuse is refused once, before a single derivative pixel is computed. The caps are
    the guards' own: this class re-uses them instead of re-deciding them.
    """

    def test_a_pixel_bomb_is_refused_before_the_resize(self) -> None:
        """A header declaring 144 megapixels is a terminal ``corrupt_image``."""
        with pytest.raises(MediaRefused) as error:
            _render(pixel_bomb_png(), preset=thumbnail_preset())

        assert error.value.code is ErrorCode.corrupt_image
        assert error.value.retryable is False

    def test_an_unreadable_body_is_refused_as_corrupt_image(self) -> None:
        """Allow-listed magic and an unreadable body is terminal."""
        with pytest.raises(MediaRefused) as error:
            _render(unreadable_jpeg(), preset=thumbnail_preset())

        assert error.value.code is ErrorCode.corrupt_image

    def test_a_payload_outside_the_allow_list_is_unsupported_format(self) -> None:
        """An unrecognised container is refused by the sniffer, before any parse."""
        with pytest.raises(MediaRefused) as error:
            _render(garbage_jpeg(), preset=thumbnail_preset())

        assert error.value.code is ErrorCode.unsupported_format

    def test_a_multi_megapixel_original_is_downscaled_to_the_edge(self) -> None:
        """A 3000x2000 frame yields the bounded 600x400 derivative, not the original."""
        result = _render(texture_jpeg(3000, 2000), preset=thumbnail_preset())

        assert _size(result.data) == (600, 400), (
            "the stored derivative is the bounded frame; a renderer that wrote the "
            f"decoded 3000x2000 frame would be a memory spike, got {_size(result.data)}"
        )


class TestThePresetFromConfiguration:
    """U9 — the versions and every tunable are stamped from configuration.

    §40 stores ``processorVersion`` and ``watermarkVersion`` so a future change can
    identify a stale derivative; conventions §7 keeps every tunable in the validated
    settings rather than in a module constant.
    """

    def test_the_versions_come_from_configuration(self, worker_environment: dict[str, str]) -> None:
        """The two version numbers the preset reports are the configured ones."""
        worker_environment["WATERMARK_MODE"] = "none"
        worker_environment["THUMBNAIL_PROCESSOR_VERSION"] = "7"
        worker_environment["WATERMARK_VERSION"] = "4"

        preset = build_thumbnail_preset(load_settings(worker_environment))

        assert preset.processor_version == 7
        assert preset.watermark_version == 4

    def test_the_geometry_and_the_loop_come_from_configuration(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The edge, the qualities, the step and the ceiling are the configured ones."""
        worker_environment["WATERMARK_MODE"] = "none"
        worker_environment["THUMBNAIL_LONG_EDGE"] = "800"
        worker_environment["THUMBNAIL_START_QUALITY"] = "60"
        worker_environment["THUMBNAIL_MIN_QUALITY"] = "45"
        worker_environment["THUMBNAIL_QUALITY_STEP"] = "10"
        worker_environment["THUMBNAIL_TARGET_MAX_BYTES"] = "51200"

        preset = build_thumbnail_preset(load_settings(worker_environment))

        assert (preset.long_edge, preset.start_quality, preset.min_quality) == (800, 60, 45)
        assert (preset.quality_step, preset.target_max_bytes) == (10, 51200)

    def test_the_watermark_comes_from_configuration(
        self, worker_environment: dict[str, str], tmp_path: Path
    ) -> None:
        """The asset, the anchor, the opacity and the scale are the configured ones."""
        asset = _asset_path(tmp_path)
        asset.write_bytes(watermark_png(256, BLACK))
        worker_environment["WATERMARK_MODE"] = "event"
        worker_environment["WATERMARK_ASSET_PATH"] = str(asset)
        worker_environment["WATERMARK_ANCHOR"] = CENTER
        worker_environment["WATERMARK_OPACITY"] = "35"
        worker_environment["WATERMARK_SCALE"] = "25"

        preset = build_thumbnail_preset(load_settings(worker_environment))

        assert preset.watermark is not None
        assert preset.watermark.asset == asset.read_bytes()
        assert preset.watermark.anchor == CENTER
        assert preset.watermark.opacity == 35
        assert preset.watermark.scale == 25


def _watermark(*, anchor: WatermarkAnchor, opacity: int, scale: int) -> Watermark:
    """Build one watermark value over a black square asset.

    Args:
        anchor: The corner or centre the mark is placed at.
        opacity: The blend percent.
        scale: The mark's width as a percent of the long side.

    Returns:
        The watermark value.

    """
    return Watermark(asset=watermark_png(256, BLACK), anchor=anchor, opacity=opacity, scale=scale)


def _asset_path(tmp_path: Path) -> Path:
    """Return the watermark asset's path inside one test's temporary directory.

    Args:
        tmp_path: The ``tmp_path`` fixture value.

    Returns:
        The path the asset is written to.

    """
    return tmp_path / "watermark.png"


def _absent_asset(tmp_path: Path) -> Path:
    """Return a path inside the temporary directory that holds no file.

    Args:
        tmp_path: The ``tmp_path`` fixture value.

    Returns:
        The absent path.

    """
    return tmp_path / "absent-watermark.png"
