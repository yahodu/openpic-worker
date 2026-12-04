"""The orientation residuals the PR #266 review recorded, pinned so they cannot drift.

Contract: ADR-0022 (the EXIF orientation the strip removes is applied to the stripped
working copy) and its Consequences section, `docs/CONVENTIONS.md` §8.1 (a refusal is a
taxonomy code, never a bare exception) and §9 (strip metadata before any analysis).

Three residuals are pinned here, all measured on the fixed trunk ``8c03c24``:

1. An ``Orientation`` entry whose TIFF field type is not the conforming SHORT one
   (type 7 UNDEFINED, type 1 BYTE) makes Pillow's ``getexif()`` answer ``bytes``. On
   the pre-fix head ``4f7f5a7`` that value reached ``int(...)`` and ``decode_image``
   raised ``ValueError``, a defect that escaped the refusal taxonomy (§8.1). The fix
   treats such a value as upright, which ADR-0022 Consequences records as "the pixels
   are left alone and the payload still decodes": that stated outcome is pinned by
   ``test_a_non_conforming_orientation_type_still_decodes_upright``, while the row
   beside it keeps the taxonomy guard, so nothing escapes as a bare exception.
2. A TIFF keeps its ``Orientation`` tag through ``strip_exif`` because the tag is not
   one of the metadata tags that strip removes. ``decode_image`` therefore leaves the
   pixels alone (it must not turn them twice), and ``decode_frame`` applies the tag
   once, so the engine still finds the face where the display puts it.
3. ``DecodedImage.width`` and ``height`` stay the stored-layout dimensions the pixel
   cap was measured on, while ``data`` holds the displayed pixels. ADR-0022
   Consequences records this residual deliberately; a change that swaps the two must
   fail the pin loudly.

All three pass on the fixed trunk: they are characterization pins for behaviour the
lane chose, not a RED specification. This file mints no ADR — the card that asked for
it consumes none. ``Orientation`` values 2-8 belong to
``tests/unit/test_faces_exif_orientation.py`` and are not re-pinned here.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from factories import build_face_settings
from fixtures.inference_contract import build_model_set, memory_logger
from openpic_worker.adapters.inference.preprocess import decode_frame
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.media.decode import DecodedImage, decode_image
from openpic_worker.media.guards import MediaRefused, strip_exif
from openpic_worker.pipeline.faces import detect_and_embed
from PIL import Image

if TYPE_CHECKING:
    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The TIFF/Exif tag id that carries the display orientation.
ORIENTATION_TAG = 0x0112

#: The eight-byte Exif identifier an APP1 payload opens with.
EXIF_IDENTIFIER = b"Exif\x00\x00"

#: The little-endian TIFF header a hand-built IFD0 follows.
TIFF_HEADER = b"II*\x00"

#: Where IFD0 starts in the hand-built Exif block.
IFD0_OFFSET = 8

#: The one entry the hand-built IFD0 holds, and the one value that entry carries.
IFD0_ENTRY_COUNT = 1
VALUE_COUNT = 1

#: A TIFF field's inline value field is four bytes wide.
INLINE_VALUE_BYTES = 4

#: No further IFD follows the hand-built one.
NEXT_IFD_OFFSET = 0

#: TIFF field types a file may declare for the Orientation tag: UNDEFINED and BYTE.
UNDEFINED_FIELD_TYPE = 7
BYTE_FIELD_TYPE = 1

#: The byte the malformed entries carry; as SHORT it would mean "rotate 90 clockwise".
ORIENTATION_VALUE_BYTES = b"\x06"

#: The Orientation value a phone writes: rotate 90 degrees clockwise to display.
DISPLAY_ORIENTATION = 6

#: The JPEG quality every payload is encoded at.
JPEG_QUALITY = 95

#: The displayed image the fixtures describe: a black card with one bright square.
DISPLAY_WIDTH = 32
DISPLAY_HEIGHT = 16

#: Where the bright block sits in the displayed image: the "face" the double reports.
MARKER_LEFT = 20
MARKER_TOP = 4
MARKER_SIDE = 8

#: The stored layout of the displayed image turned 90 degrees for an orientation tag.
STORED_WIDTH = 16
STORED_HEIGHT = 32

#: A channel at or above this value is the marker, not compression noise.
MARKER_THRESHOLD = 128

#: The detector score the double reports, above the fixture floor.
DETECTION_SCORE = 0.93

#: The detector floor every case runs with.
MIN_DET_SCORE = 0.5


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


def _stored() -> Image.Image:
    """Return the pixels a file with orientation 6 must store.

    Orientation 6 means "rotate 90 degrees clockwise to display", so the stored image
    is the displayed one turned 90 degrees the other way: ``(STORED_WIDTH,
    STORED_HEIGHT)``.

    Returns:
        The stored image, before any EXIF processing.

    """
    return _displayed().transpose(Image.Transpose.ROTATE_90)


def _expected_box() -> BoundingBox:
    """Return the bright block's box in displayed pixels.

    Returns:
        The marker's box, which every upright decode must report.

    """
    return BoundingBox(
        x=float(MARKER_LEFT),
        y=float(MARKER_TOP),
        width=float(MARKER_SIDE),
        height=float(MARKER_SIDE),
    )


def _bright_box(frame: np.ndarray) -> BoundingBox | None:
    """Return the box around the bright block of a decoded frame.

    Args:
        frame: The decoded frame, ``(height, width, 3)``.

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


def _tagged_jpeg() -> bytes:
    """Return the stored pixels of orientation 6, tagged so a viewer turns them back.

    Returns:
        A JPEG whose header is ``(STORED_WIDTH, STORED_HEIGHT)`` and whose displayed
        layout is ``(DISPLAY_WIDTH, DISPLAY_HEIGHT)``.

    """
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = DISPLAY_ORIENTATION
    buffer = io.BytesIO()
    _stored().save(buffer, format="JPEG", quality=JPEG_QUALITY, exif=exif)
    return buffer.getvalue()


def _tagged_tiff() -> bytes:
    """Return the same picture as a TIFF, whose strip keeps the ``Orientation`` tag.

    Returns:
        A TIFF whose IFD0 holds ``Orientation = 6``, a tag ``strip_exif`` does not
        remove.

    """
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = DISPLAY_ORIENTATION
    buffer = io.BytesIO()
    _stored().save(buffer, format="TIFF", exif=exif)
    return buffer.getvalue()


def _malformed_exif(field_type: int) -> bytes:
    """Build one Exif block whose IFD0 declares a non-conforming Orientation type.

    The IFD0 is written by hand because Pillow's ``Image.Exif`` always writes the
    conforming SHORT type, so it cannot produce the shape this residual is about.

    Args:
        field_type: The TIFF field type to declare: ``7`` (UNDEFINED) or ``1`` (BYTE).

    Returns:
        The APP1 payload, identifier included.

    """
    ifd0 = (
        TIFF_HEADER
        + struct.pack("<I", IFD0_OFFSET)
        + struct.pack("<H", IFD0_ENTRY_COUNT)
        + struct.pack("<HHI", ORIENTATION_TAG, field_type, VALUE_COUNT)
        + ORIENTATION_VALUE_BYTES.ljust(INLINE_VALUE_BYTES, b"\x00")
        + struct.pack("<I", NEXT_IFD_OFFSET)
    )
    return EXIF_IDENTIFIER + ifd0


def _malformed_payload(field_type: int) -> bytes:
    """Encode the displayed image as a JPEG carrying one malformed Orientation entry.

    Args:
        field_type: The TIFF field type the entry declares.

    Returns:
        A JPEG payload whose stored pixels are the displayed ones.

    """
    buffer = io.BytesIO()
    _displayed().save(
        buffer,
        format="JPEG",
        quality=JPEG_QUALITY,
        exif=_malformed_exif(field_type),
    )
    return buffer.getvalue()


def _orientation_tag(payload: bytes) -> int | bytes:
    """Return the raw ``Orientation`` value a payload declares.

    Args:
        payload: The encoded payload.

    Returns:
        What Pillow's ``getexif()`` answers for the tag: an ``int`` for a conforming
        entry, ``bytes`` for a BYTE- or UNDEFINED-typed one.

    """
    with Image.open(io.BytesIO(payload)) as opened:
        value = cast("int | bytes", opened.getexif().get(ORIENTATION_TAG, 1))
    return value


@dataclass(slots=True)
class PixelBoxEngine:
    """The engine double: it answers the bright block of the bytes it is handed.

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

        The decode is the shipped `decode_frame`, so a tag that survived the strip
        would still be honoured here: the case measures the pixels, not the tag.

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
        mean = float(np.asarray(decode_frame(image), dtype=np.float64).mean()) / 255.0
        vector = tuple(1.0 + mean for _ in range(self.dimensions))
        return tuple(FaceEmbedding(vector=vector, space_key=self.space_key) for _ in detections)


def _engine(model_set: ModelSet) -> PixelBoxEngine:
    """Build the double against one resolved model set.

    Args:
        model_set: The resolved model set, for the space and the width.

    Returns:
        The engine double, with nothing handed to it yet.

    """
    return PixelBoxEngine(space_key=model_set.space_key, dimensions=model_set.dimensions)


def _settings() -> FaceSettings:
    """Return the face tunables every case shares.

    Returns:
        The validated settings, with the fixture detector floor.

    """
    return build_face_settings(min_det_score=MIN_DET_SCORE)


async def _run(
    engine: PixelBoxEngine,
    payload: bytes,
    *,
    model_set: ModelSet,
    logger: Logger,
) -> tuple[FaceResult, ...]:
    """Run the stage once over one payload.

    Args:
        engine: The engine double.
        payload: The untrusted payload.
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


@pytest.mark.parametrize(
    "field_type",
    [
        pytest.param(UNDEFINED_FIELD_TYPE, id="undefined"),
        pytest.param(BYTE_FIELD_TYPE, id="byte"),
    ],
)
def test_a_non_conforming_orientation_type_is_decoded_upright_or_refused(
    field_type: int,
) -> None:
    r"""A malformed Orientation type must not escape the taxonomy as a bare exception.

    Two outcomes are admitted: a decoded working copy holding the un-rotated stored
    pixels, or ``MediaRefused``. Every other exception is the pre-fix defect (a
    ``ValueError`` out of ``int(b"\x06")``) and fails this test by escaping it.
    """
    payload = _malformed_payload(field_type)

    assert isinstance(_orientation_tag(payload), bytes), (
        "the fixture must stay malformed: Pillow answers bytes for a BYTE/UNDEFINED "
        "Orientation entry, and an int here means the hand-built IFD0 is no longer the "
        "shape this residual is about"
    )

    try:
        decoded = decode_image(payload)
    except MediaRefused:
        # The refusal is the other admitted outcome; the taxonomy code is not pinned
        # here because the card leaves the choice to the fix.
        return

    with Image.open(io.BytesIO(decoded.data)) as handed:
        assert handed.size == (DISPLAY_WIDTH, DISPLAY_HEIGHT), (
            "a non-conforming Orientation type must be treated as upright, so the "
            f"working copy keeps the stored pixels; got {handed.size}"
        )
        assert _bright_box(np.asarray(handed.convert("RGB"))) == _expected_box(), (
            "the working copy must hold the stored pixels un-rotated: a malformed tag "
            "is not a reason to turn the image"
        )


@pytest.mark.parametrize(
    "field_type",
    [
        pytest.param(UNDEFINED_FIELD_TYPE, id="undefined"),
        pytest.param(BYTE_FIELD_TYPE, id="byte"),
    ],
)
def test_a_non_conforming_orientation_type_still_decodes_upright(field_type: int) -> None:
    """A non-conforming Orientation type names no rotation, so the payload decodes.

    ADR-0022 Consequences states this outcome: an ``Orientation`` entry whose
    declared type is not an integer "names no rotation, so it is treated as upright:
    the pixels are left alone and the payload still decodes". This pin states that
    one outcome, where the row above keeps the taxonomy guard — a refusal is
    admitted there so nothing escapes as a bare exception. Refusing the payload
    instead (``MediaRefused(corrupt_image)``) passes the guard row and must fail
    here.
    """
    payload = _malformed_payload(field_type)

    assert isinstance(_orientation_tag(payload), bytes), (
        "the fixture must stay malformed: Pillow answers bytes for a BYTE/UNDEFINED "
        "Orientation entry, and an int here means the hand-built IFD0 is no longer the "
        "shape this residual is about"
    )

    decoded = decode_image(payload)

    assert isinstance(decoded, DecodedImage), (
        f"a malformed Orientation type must still decode, got {type(decoded).__name__}"
    )
    assert (decoded.width, decoded.height) == (DISPLAY_WIDTH, DISPLAY_HEIGHT), (
        "the reported dimensions stay the stored layout of the fixture, so the "
        f"payload was not turned; got {(decoded.width, decoded.height)}"
    )
    with Image.open(io.BytesIO(decoded.data)) as handed:
        assert handed.size == (DISPLAY_WIDTH, DISPLAY_HEIGHT), (
            "a malformed Orientation type names no rotation, so the working copy "
            f"keeps the pixels the file stored; got {handed.size}"
        )
        assert _bright_box(np.asarray(handed.convert("RGB"))) == _expected_box(), (
            "the working copy must hold the stored pixels un-rotated: a tag Pillow "
            "cannot read as an integer is not a reason to turn the image"
        )


async def test_a_tiff_orientation_tag_that_survives_the_strip_is_applied_once() -> None:
    """A TIFF tag the strip keeps is honoured by ``decode_frame`` and never applied twice.

    ``strip_exif`` does not remove the ``Orientation`` entry from a TIFF IFD0, so the
    media layer must hand the strip's own bytes on and the engine's single
    ``exif_transpose`` must place the face where the display puts it.
    """
    payload = _tagged_tiff()
    logger, _sink = memory_logger()
    model_set = build_model_set()
    engine = _engine(model_set)

    results = await _run(engine, payload, model_set=model_set, logger=logger)

    assert _orientation_tag(strip_exif(payload)) == DISPLAY_ORIENTATION, (
        "the pin is about a tag that survives the strip; this TIFF lost it"
    )
    assert len(results) == 1, (
        "the bright block is the only face in the fixture, so the stage must report "
        f"exactly one, got {len(results)}"
    )
    assert results[0].bbox == _expected_box(), (
        "the engine's own decode_frame must place the face where the display puts it, "
        f"or a sideways hand-off moves it; got {results[0].bbox.model_dump()}"
    )
    assert decode_image(payload).data == strip_exif(payload), (
        "the media layer must not rotate a TIFF whose tag survives the strip: the "
        "handed bytes must be the strip's own bytes"
    )
    assert engine.handed[0] == strip_exif(payload), (
        "the engine must receive the strip's own bytes, so it applies the surviving "
        "tag once and never twice"
    )


def test_a_jpeg_width_and_height_are_the_stored_layout_not_the_handed_bytes() -> None:
    """``DecodedImage.width``/``height`` stay the dimensions the pixel cap measured.

    ADR-0022 Consequences records this residual deliberately: the working copy's
    bytes are displayed, while the reported dimensions are the header's stored
    layout, so a change that swaps the two must fail here.
    """
    payload = _tagged_jpeg()

    decoded = decode_image(payload)

    with Image.open(io.BytesIO(payload)) as stored:
        assert stored.size == (STORED_WIDTH, STORED_HEIGHT), (
            f"the fixture must store the display rotated, got {stored.size}"
        )
    with Image.open(io.BytesIO(decoded.data)) as handed:
        assert handed.size == (DISPLAY_WIDTH, DISPLAY_HEIGHT), (
            "the working copy must hold the displayed pixels, so the orientation was "
            f"applied to it; got {handed.size}"
        )
    assert (decoded.width, decoded.height) == (STORED_WIDTH, STORED_HEIGHT), (
        "DecodedImage.width/height must stay the stored-layout dimensions the pixel "
        f"cap was measured on; got {(decoded.width, decoded.height)}"
    )
