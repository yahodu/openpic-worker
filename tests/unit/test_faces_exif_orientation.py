"""The EXIF orientation must survive the media strip, or the engine analyses a sideways image.

Contract: ADR-0017 §5 ("decode each image once with Pillow, **apply EXIF orientation**,
and produce RGB float32 NCHW, batch-first"), ADR-0018 D3 (the guard order is byte cap →
pixel cap → `strip_exif` → decode, and only the stripped working copy is handed to the
engine), `docs/CONVENTIONS.md` §9 (strip EXIF before any derivative or analysis) and
`docs/API Contract.md` §5.1.1 (a phone JPEG is an allow-listed container).

The gap this file pins, measured on the merged tree:

- `openpic_worker.media.guards.strip_exif` removes a JPEG's `APP1` Exif segment, and the
  `Orientation` tag lives in that segment, so the working copy no longer says how its
  pixels are meant to be displayed;
- `openpic_worker.pipeline.faces.detect_and_embed` hands that stripped working copy
  (`decoded.data`) to the engine;
- `openpic_worker.adapters.inference.preprocess.decode_frame` calls
  `ImageOps.exif_transpose`, but on bytes with no orientation tag the call is a no-op,
  so the branch exists and can never fire in production.

The consequence is silent: a phone JPEG with `Orientation = 6` is letterboxed, detected
and cropped sideways, so every box and every vector describes an image the phone never
showed. ADR-0017 §5 is not honoured, and no existing spec rotates an image.

The spec drives the real seam, `detect_and_embed`, with a pixel-reporting engine double:
the double decodes the bytes it is handed with the same `decode_frame` the shipped engine
uses (so a forwarded tag would still be honoured) and answers the box where the bright
block actually sits and a vector taken from a coarse grid of the frame's cell means. The
double therefore answers identically if and only if the engine is handed the displayed
pixels.

The honest option is pinned: the orientation is applied **before** the engine sees the
bytes, and the working copy carries no orientation tag. The alternative — forwarding the
tag inside the working copy — contradicts ADR-0018 D3 and the strip's whole purpose, so it
is not what this file accepts.

The GREEN landed in ADR-0022: the media layer applies the orientation to the stripped
working copy with `ImageOps.exif_transpose`, so the pins below characterize the matrix
instead of demanding code. They cover every value a tag can name, 2 to 8: 3 is the half
turn, 6 and 8 are the quarter turns, 5 and 7 are the transpose/transverse pairs, and 2
and 4 are the mirror and the vertical flip. A literal map of the two rotations the first
version pinned (3 and 6) therefore reddens the other five rows.

The fixture's 8x8 marker block sits off both centre lines of the 32x16 frame, so no flip
is a symmetry of it: each row pins the direction of its own transform, not merely "the
frame is upright at this value". Measured against hand-written tables, substituting
`ROTATE_90`/`ROTATE_270` for the 5 and 7 pairs reddens exactly those two rows, and
dropping the flips reddens exactly the 2 and 4 rows, while `ImageOps.exif_transpose`
keeps all seven green.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pytest
from factories import build_face_settings
from fixtures.inference_contract import build_model_set, memory_logger
from openpic_worker.adapters.inference.preprocess import decode_frame
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.pipeline.faces import detect_and_embed
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The TIFF/Exif tag id that carries the display orientation (orientation lives in APP1).
ORIENTATION_TAG = 0x0112

#: The JPEG quality both payloads are encoded at, so neither is the noisy one.
JPEG_QUALITY = 95

#: The detector score the double reports, above any fixture floor.
DETECTION_SCORE = 0.93

#: The detector floor every case runs with.
MIN_DET_SCORE = 0.5

#: The displayed image's size: the geometry the phone shows its owner.
DISPLAY_WIDTH = 32
DISPLAY_HEIGHT = 16

#: Where the bright block sits in the displayed image: the "face" the double reports.
#: It sits off both centre lines of the frame, so no flip of it is a symmetry of the
#: frame and every orientation row pins the direction of its own transform.
MARKER_LEFT = 20
MARKER_TOP = 2
MARKER_SIDE = 8

#: The pixel a channel at or above this value is the marker, not compression noise.
MARKER_THRESHOLD = 128

#: ADR-0017 §5: a returned box is in source-image pixels within one pixel.
BOX_TOLERANCE = 1.0

#: The pixel fingerprint the double embeds: a grid of cell means, row-major.
FINGERPRINT_GRID = 4

#: A re-encode nudges a cell mean by a fraction of a level: a fixed working copy lands
#: within 1e-5 of its twin, while the sideways layout already differs by 1.9e-2.
VECTOR_TOLERANCE = 5e-3

#: The eight-byte Exif identifier an APP1 payload opens with.
EXIF_IDENTIFIER = b"Exif\x00\x00"


def _stored_pixels(orientation: int) -> Image.Image:
    """Return the pixels a file with this orientation tag must store.

    An orientation tag names the rotation that turns the stored pixels into the
    displayed ones, so the stored image is the displayed image turned the other way:
    ``6`` means "rotate 90 degrees clockwise to display", hence a stored image that is
    the display rotated 90 degrees counter-clockwise. The map is the inverse of the
    table ``ImageOps.exif_transpose`` applies, which is why the rotation pair is
    ``ROTATE_90`` here for a tag ``6`` whose display rotation is ``ROTATE_270``, and
    ``ROTATE_270`` here for a tag ``8``. The mirror (``2``), the half turn (``3``) and
    the vertical flip (``4``) are their own inverse too, and so are the transpose
    (``5``) and the transverse (``7``), so those stored images carry the same
    transform their tag names.

    Args:
        orientation: The Exif orientation value, e.g. ``6``.

    Returns:
        The stored image, before any EXIF processing.

    Raises:
        KeyError: When the case names an orientation this file does not build.

    """
    stored_rotation = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_90,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_270,
    }[orientation]
    return _displayed().transpose(stored_rotation)


def _displayed() -> Image.Image:
    """Return the honest image: a black card with one bright square on its right.

    Returns:
        The displayed image, ``(DISPLAY_WIDTH, DISPLAY_HEIGHT)``, RGB.

    """
    image = Image.new("RGB", (DISPLAY_WIDTH, DISPLAY_HEIGHT), (0, 0, 0))
    for y in range(MARKER_TOP, MARKER_TOP + MARKER_SIDE):
        for x in range(MARKER_LEFT, MARKER_LEFT + MARKER_SIDE):
            image.putpixel((x, y), (255, 255, 255))
    return image


def _jpeg(image: Image.Image, *, orientation: int | None) -> bytes:
    """Encode one image as a JPEG, carrying an orientation tag only when asked.

    Args:
        image: The pixels to encode.
        orientation: The Exif orientation to write, or ``None`` for a tag-free JPEG.

    Returns:
        A JPEG payload the media guards accept.

    """
    buffer = io.BytesIO()
    if orientation is None:
        image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    else:
        exif = Image.Exif()
        exif[ORIENTATION_TAG] = orientation
        image.save(buffer, format="JPEG", quality=JPEG_QUALITY, exif=exif)
    return buffer.getvalue()


def _tagged_payload(orientation: int) -> bytes:
    """Return the stored pixels of one orientation, tagged so a viewer turns them back.

    Args:
        orientation: The Exif orientation value the payload declares.

    Returns:
        The JPEG a phone writes: un-rotated pixels plus the tag that says how to show
        them.

    """
    return _jpeg(_stored_pixels(orientation), orientation=orientation)


def _twin_payload() -> bytes:
    """Return the same image with its pixels physically rotated and no EXIF at all.

    Returns:
        The JPEG a careful editor writes, which needs no orientation tag.

    """
    return _jpeg(_displayed(), orientation=None)


def _bright_box(frame: np.ndarray) -> BoundingBox | None:
    """Return the box around the bright block of a decoded frame.

    Args:
        frame: The engine's decoded frame, ``(height, width, 3)``.

    Returns:
        The marker's box in frame pixels, or ``None`` when the frame holds no marker.

    """
    mask = np.asarray(frame).max(axis=2) >= MARKER_THRESHOLD
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return None
    return BoundingBox(
        x=float(columns.min()),
        y=float(rows.min()),
        width=float(columns.max() - columns.min() + 1),
        height=float(rows.max() - rows.min() + 1),
    )


def _grid_values(frame: np.ndarray) -> tuple[float, ...]:
    """Return the mean of each cell and channel: a coarse fingerprint of the frame.

    A layout difference moves the bright mass into other cells, so the fingerprint
    separates a sideways frame from the upright one; a re-encode only nudges the means.

    Args:
        frame: The engine's decoded frame, ``(height, width, 3)``.

    Returns:
        One mean per cell and channel, row-major.

    """
    height, width = int(frame.shape[0]), int(frame.shape[1])
    values: list[float] = []
    for row in range(FINGERPRINT_GRID):
        top = height * row // FINGERPRINT_GRID
        bottom = height * (row + 1) // FINGERPRINT_GRID
        for column in range(FINGERPRINT_GRID):
            left = width * column // FINGERPRINT_GRID
            right = width * (column + 1) // FINGERPRINT_GRID
            cell = np.asarray(frame)[top:bottom, left:right].reshape(-1, 3)
            values.extend(float(mean) for mean in cell.mean(axis=0))
    return tuple(values)


def _vector(values: Sequence[float], *, dimensions: int) -> tuple[float, ...]:
    """Turn a frame fingerprint into a full-width, strictly positive model vector.

    Args:
        values: The frame's cell means, ``0..255``.
        dimensions: The model's embedding width.

    Returns:
        A deterministic vector of the model's width; the encoder normalises it later.

    """
    return tuple(1.0 + values[index % len(values)] / 255.0 for index in range(dimensions))


@dataclass(slots=True)
class PixelReportEngine:
    """The engine double: it answers the pixels it is handed, not what a spec scripted.

    Args:
        space_key: The space the answered embeddings name.
        dimensions: The width of the answered vectors.
        handed: Every payload the stage passed to ``detect``, in call order.

    """

    space_key: str
    dimensions: int
    handed: list[bytes] = field(default_factory=list)

    async def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Report the bright block's box in the frame the engine decodes.

        The decode is the shipped `decode_frame`, so an orientation tag that survived
        the strip would still be honoured here: the case measures the pixels, not a tag.

        Args:
            image: The stripped image bytes the stage hands over.

        Returns:
            One detection around the marker, or an empty tuple when there is none.

        """
        self.handed.append(image)
        box = _bright_box(decode_frame(image))
        if box is None:
            return ()
        return (FaceDetection(box=box, score=DETECTION_SCORE),)

    async def embed_batch(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Answer one vector per detection, derived from the frame's own pixels.

        Args:
            image: The stripped image bytes the stage hands over.
            detections: Every kept face of this image, at once.

        Returns:
            One embedding per detection, in the order they were given.

        """
        values = _grid_values(decode_frame(image))
        vector = _vector(values, dimensions=self.dimensions)
        return tuple(FaceEmbedding(vector=vector, space_key=self.space_key) for _ in detections)


def _engine(model_set: ModelSet) -> PixelReportEngine:
    """Build the double against one resolved model set.

    Args:
        model_set: The resolved model set, for the space and the width.

    Returns:
        The engine double, with nothing handed to it yet.

    """
    return PixelReportEngine(space_key=model_set.space_key, dimensions=model_set.dimensions)


def _settings() -> FaceSettings:
    """Return the face tunables every case shares.

    Returns:
        The validated settings, with the fixture detector floor.

    """
    return build_face_settings(min_det_score=MIN_DET_SCORE)


async def _run(
    engine: PixelReportEngine,
    payload: bytes,
    *,
    model_set: ModelSet,
    logger: Logger,
) -> tuple[FaceResult, ...]:
    """Run the stage once over one payload.

    Args:
        engine: The engine double.
        payload: The untrusted JPEG.
        model_set: The resolved model set.
        logger: The recording logger.

    Returns:
        The stage's face results.

    """
    return await detect_and_embed(
        engine,
        payload,
        model_set=model_set,
        settings=_settings(),
        logger=logger,
    )


def _decoded_orientation(payload: bytes) -> int:
    """Return the orientation tag a payload carries, defaulting to ``1`` (upright).

    Args:
        payload: The bytes the engine was handed.

    Returns:
        The tag's value, or ``1`` when the payload carries none.

    """
    with Image.open(io.BytesIO(payload)) as handed:
        return int(handed.getexif().get(ORIENTATION_TAG, 1))


def _floats(result: FaceResult) -> tuple[float, ...]:
    """Return one result's encoded vector as float32 values.

    Args:
        result: The stage result.

    Returns:
        The stored vector, element by element.

    """
    return tuple(
        float(value)
        for value in struct.unpack(f"<{len(result.embedding) // 4}f", bytes(result.embedding))
    )


@pytest.mark.parametrize(
    "orientation",
    [
        pytest.param(6, id="orientation-6"),
        pytest.param(3, id="orientation-3"),
        pytest.param(8, id="orientation-8"),
        pytest.param(5, id="orientation-5"),
        pytest.param(7, id="orientation-7"),
        pytest.param(2, id="orientation-2"),
        pytest.param(4, id="orientation-4"),
    ],
)
class TestTheOrientationAcrossTheStrip:
    """A tag must not change the geometry or the vector the engine reports."""

    async def test_the_engine_finds_the_face_where_the_displayed_image_puts_it(
        self, orientation: int
    ) -> None:
        """The box is in displayed pixels, whether the payload stores them rotated or not.

        The tagged payload and its physically rotated twin describe the same picture, so
        both must yield the marker's displayed box, and the working copy the engine gets
        must carry no orientation tag to do it.
        """
        logger, _sink = memory_logger()
        model_set = build_model_set()
        tagged_engine = _engine(model_set)
        twin_engine = _engine(model_set)

        tagged = await _run(
            tagged_engine, _tagged_payload(orientation), model_set=model_set, logger=logger
        )
        twin = await _run(twin_engine, _twin_payload(), model_set=model_set, logger=logger)

        assert len(tagged) == 1, (
            "the bright block is the only face in the fixture, so the stage must report "
            f"exactly one, got {len(tagged)}"
        )
        assert len(twin) == 1
        expected = BoundingBox(
            x=float(MARKER_LEFT),
            y=float(MARKER_TOP),
            width=float(MARKER_SIDE),
            height=float(MARKER_SIDE),
        )
        found = tagged[0].bbox
        assert found == pytest.approx(expected, abs=BOX_TOLERANCE), (
            "the engine must be handed the displayed pixels: an orientation tag does not "
            f"move the face, expected {expected.model_dump()}, got {found.model_dump()}"
        )
        assert found == pytest.approx(twin[0].bbox, abs=BOX_TOLERANCE), (
            "a tagged payload and its physically rotated twin describe the same picture, "
            f"so the boxes must match; tagged {found.model_dump()}, twin "
            f"{twin[0].bbox.model_dump()}"
        )
        assert _decoded_orientation(tagged_engine.handed[0]) == 1, (
            "the working copy must have had its orientation applied, not forwarded: the "
            "engine must receive no orientation tag (ADR-0018 D3)"
        )
        assert EXIF_IDENTIFIER not in tagged_engine.handed[0], (
            "the stripped working copy must carry no APP1 Exif segment"
        )

    async def test_the_engine_embeds_the_same_vector_for_both_payloads(
        self, orientation: int
    ) -> None:
        """The vector describes the displayed face, not the way the file stores it."""
        logger, _sink = memory_logger()
        model_set = build_model_set()

        tagged = await _run(
            _engine(model_set), _tagged_payload(orientation), model_set=model_set, logger=logger
        )
        twin = await _run(_engine(model_set), _twin_payload(), model_set=model_set, logger=logger)

        assert len(tagged) == 1, (
            f"the tagged payload holds one face, got {len(tagged)}; its vector cannot be compared"
        )
        assert len(twin) == 1, (
            f"the physically rotated twin holds one face, got {len(twin)}; "
            "the comparison needs both"
        )
        one = _floats(tagged[0])
        two = _floats(twin[0])
        difference = max(abs(left - right) for left, right in zip(one, two, strict=True))

        assert difference <= VECTOR_TOLERANCE, (
            "the same displayed image must embed to the same vector, whatever orientation "
            f"tag its file carried; the largest element difference is {difference:.4f}"
        )
