"""U4-U5 — a WebP is sanitised or refused before the engine, and a clean one is never corrupt.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes
before decode, cap decoded pixels and bytes, strip EXIF before any derivative is
written") — the strip rule carries **no container qualifier** — §8.1
(`unsupported_format` is an upload-guard gap and is logged `warn
media.validation_gap`; `corrupt_image` means unreadable bytes) and
`docs/API Contract.md` §5.1.1, whose `supportedMimeTypes` row advertises
`image/webp` beside the six other containers. The `media.validation_gap` name
itself is recorded in ADR-0018 D4 and D8 and in ADR-0016 D6 and its Consequences.

This module is the residual of OP-169 F1 (`tests/unit/test_media_allow_list.py`,
labels U1-U3): that module pins TIFF, AVIF, HEIC and HEIF, so WebP was left
outside the allow-list sweep. Measured on the merged trunk `49bde82`: a 1x1 WebP
saved with the fixture's GPS Exif block is 212 bytes, `getexif().keys()` is
`[272, 34853, 271]` (`34853` is `0x8825`, the GPS IFD pointer), `decode_image`
answers a working copy **byte-identical to the input**, and `detect_and_embed`
hands that copy to both the detector and the embedder with the GPS and camera
markers present. The container is contract-legal, so the invariant of U1 applies
with no new decision: **no allow-listed container reaches the engine with
metadata**.

A refused WebP is a **passing** arm of both U4 pins: `decode_image` answers
`MediaRefused(unsupported_format)` before any inference is spent, and the stage
logs exactly one `warn media.validation_gap`. The other accepted arm is a working
copy with the metadata structurally gone, parsed back out of the bytes rather
than inferred from the fixture: the ASCII `GPSLatitude`/`ACME Camera` markers,
the GPS IFD pointer (`0x8825`) and its sub-IFD must all be absent. The pointer is
judged by parsing the Exif block and never by scanning for its two bytes:
measured on the pinned Pillow, the VP8 bitstream of a 1x1 WebP carries the pair
0x25 0x88 by coincidence — a WebP saved with no Exif at all carries it at offset
33 — so a raw byte scan would refuse a correct strip.

``U5`` is the honesty row: a WebP that never carried Exif is decoded or refused
as ``unsupported_format``, never ``corrupt_image``.

The card reserves no ADR number (`Consumes: none`): these pins restate a rule an
accepted record already carries and mint no new decision.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
from factories import build_face_settings
from fixtures.inference_contract import build_model_set, memory_logger
from fixtures.log_records import records_for
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.media.decode import decode_image
from openpic_worker.media.guards import MediaFormat, MediaRefused, sniff_magic
from openpic_worker.pipeline.faces import detect_and_embed
from PIL import Image

if TYPE_CHECKING:
    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.memory_sink import MemorySink
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The GPS field a crafted WebP carries and a working copy must not.
GPS_MARKER = b"GPSLatitude"

#: The camera field every crafted WebP carries beside it.
CAMERA_MARKER = b"ACME Camera"

#: The one event a refused container is reported under (ADR-0018 D4, ADR-0016 D6).
GAP_EVENT = "media.validation_gap"

#: The detector floor the scripted face survives, so the embed call is reached too.
MIN_DET_SCORE = 0.5

#: The TIFF tag that points at the GPS sub-IFD (Exif 2.3, tag ``0x8825``).
GPS_INFO_TAG = 0x8825

#: The TIFF tag ids and field types the fixture uses.
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_GPS_LATITUDE_REF = 0x0001
_TAG_GPS_LATITUDE = 0x0002
_TYPE_ASCII = 2
_TYPE_LONG = 4
_TYPE_RATIONAL = 5


def _ifd_entry(tag: int, kind: int, count: int, value: int) -> bytes:
    """Return one 12-byte little-endian TIFF IFD entry.

    Args:
        tag: The TIFF tag id, e.g. ``0x8825`` for the GPS IFD pointer.
        kind: The TIFF field type: ``2`` ASCII, ``4`` LONG or ``5`` RATIONAL.
        count: The number of values the entry declares.
        value: The inline value, or the offset the values start at.

    Returns:
        The packed entry, which is the same shape a camera writes.

    """
    return struct.pack("<HHII", tag, kind, count, value)


def _gps_rationals() -> bytes:
    """Return the three latitude rationals ``52/1, 31/1, 0/1``.

    Returns:
        The packed ``GPSLatitude`` value a GPS IFD points at.

    """
    return struct.pack("<II", 52, 1) + struct.pack("<II", 31, 1) + struct.pack("<II", 0, 1)


def _gps_ifd(rational_offset: int) -> bytes:
    """Return a two-entry GPS sub-IFD carrying ``GPSLatitudeRef`` and ``GPSLatitude``.

    Args:
        rational_offset: The offset the three latitude rationals start at.

    Returns:
        The packed GPS IFD, terminated by a zero next-IFD offset.

    """
    ifd = struct.pack("<H", 2)
    ifd += _ifd_entry(_TAG_GPS_LATITUDE_REF, _TYPE_ASCII, 2, int.from_bytes(b"N\x00", "little"))
    ifd += _ifd_entry(_TAG_GPS_LATITUDE, _TYPE_RATIONAL, 3, rational_offset)
    return ifd + struct.pack("<I", 0)


def _exif_with_gps() -> bytes:
    r"""Return an Exif block in the TIFF shape a WebP ``EXIF`` chunk carries.

    IFD0 holds the ASCII ``Make`` and ``Model`` the fixture plants and tag
    ``0x8825`` pointing at a GPS IFD, so the block is a metadata attachment a
    camera could write rather than an arbitrary string.

    Returns:
        The Exif block, without the JPEG ``Exif\x00\x00`` prefix: the chunk form
        Pillow writes into a WebP.

    """
    entries = 3
    ifd0_size = 2 + entries * 12 + 4
    make_offset = 8 + ifd0_size
    model_offset = make_offset + len(CAMERA_MARKER) + 1
    gps_ifd_offset = model_offset + len(GPS_MARKER) + 1
    rational_offset = gps_ifd_offset + 2 + 2 * 12 + 4

    ifd0 = struct.pack("<H", entries)
    ifd0 += _ifd_entry(_TAG_MAKE, _TYPE_ASCII, len(CAMERA_MARKER) + 1, make_offset)
    ifd0 += _ifd_entry(_TAG_MODEL, _TYPE_ASCII, len(GPS_MARKER) + 1, model_offset)
    ifd0 += _ifd_entry(GPS_INFO_TAG, _TYPE_LONG, 1, gps_ifd_offset)
    ifd0 += struct.pack("<I", 0)

    return (
        b"II*\x00"
        + struct.pack("<I", 8)
        + ifd0
        + CAMERA_MARKER
        + b"\x00"
        + GPS_MARKER
        + b"\x00"
        + _gps_ifd(rational_offset)
        + _gps_rationals()
    )


def _webp_with_exif() -> bytes:
    """Return a decodable 1x1 WebP whose ``EXIF`` chunk carries the GPS block.

    The pinned Pillow build encodes WebP, so the payload is a real image: the
    stage reaches its inference calls and the metadata is the only subject.

    Returns:
        The crafted WebP, 212 bytes on the pinned wheel.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (16, 64, 32)).save(buffer, format="WEBP", exif=_exif_with_gps())
    return buffer.getvalue()


def _webp_without_exif() -> bytes:
    """Return the same 1x1 WebP saved with no Exif argument at all.

    This is the honesty fixture: it never carried metadata, so no arm of the
    contract may call it corrupt.

    Returns:
        The clean WebP, 58 bytes on the pinned wheel.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (16, 64, 32)).save(buffer, format="WEBP")
    return buffer.getvalue()


def _detection() -> FaceDetection:
    """Return one detected face, so the stage also reaches its embed call.

    Returns:
        A detection well above the fixture detector floor.

    """
    return FaceDetection(box=BoundingBox(x=0.0, y=0.0, width=10.0, height=10.0), score=0.9)


@dataclass
class ScriptedEngine:
    """The process engine a spec drives: one scripted face and the recorded arguments.

    Args:
        space_key: The space the answered embeddings name.
        dimensions: The width of the answered vector.
        detections: The faces every ``detect`` call answers.
        detect_calls: Every payload ``detect`` was given, in call order.
        embed_calls: Every payload ``embed_batch`` was given, in call order.

    """

    space_key: str
    dimensions: int
    detections: tuple[FaceDetection, ...] = ()
    detect_calls: list[bytes] = field(default_factory=list)
    embed_calls: list[bytes] = field(default_factory=list)

    async def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Record the detection call and answer the scripted faces.

        Args:
            image: The working copy the stage hands over.

        Returns:
            The scripted detections.

        """
        self.detect_calls.append(image)
        return self.detections

    async def embed_batch(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Record the batched embedding call and answer one vector per face.

        Args:
            image: The working copy the stage hands over.
            detections: Every kept face of this image, at once.

        Returns:
            One embedding per detection, in the order they were given.

        """
        self.embed_calls.append(image)
        return tuple(
            FaceEmbedding(vector=(0.5,) * self.dimensions, space_key=self.space_key)
            for _detection in detections
        )


def _engine(model_set: ModelSet) -> ScriptedEngine:
    """Return an engine that answers one face in the resolved space.

    Args:
        model_set: The resolved model set, for the space and the vector width.

    Returns:
        The scripted engine, ready for one stage run.

    """
    return ScriptedEngine(
        space_key=model_set.space_key,
        dimensions=model_set.dimensions,
        detections=(_detection(),),
    )


def _settings() -> FaceSettings:
    """Return the face tunables the stage reads, with a known detector floor.

    Returns:
        The validated face settings.

    """
    return build_face_settings(min_det_score=MIN_DET_SCORE)


async def _run_stage(
    engine: ScriptedEngine,
    raw: bytes,
    *,
    logger: Logger,
    model_set: ModelSet,
) -> tuple[FaceResult, ...]:
    """Run the face stage once over one untrusted payload.

    Args:
        engine: The scripted engine.
        raw: The untrusted payload.
        logger: The recording logger.
        model_set: The resolved model set.

    Returns:
        The stage's face results.

    """
    return await detect_and_embed(
        engine,
        raw,
        model_set=model_set,
        settings=_settings(),
        logger=logger,
    )


def _assert_no_metadata(data: bytes, *, subject: str) -> None:
    """Assert one payload carries neither the GPS nor the camera marker.

    Args:
        data: The bytes that would reach a derivative or the engine.
        subject: The seam the bytes were read from, so a failure says where the
            leak was observed.

    """
    assert GPS_MARKER not in data, f"{subject} must not carry the GPS marker {GPS_MARKER!r}"
    assert CAMERA_MARKER not in data, (
        f"{subject} must not carry the camera marker {CAMERA_MARKER!r}"
    )


def _assert_webp_is_stripped(data: bytes, *, subject: str) -> None:
    """Assert one WebP payload keeps its 1x1 image and carries no GPS metadata.

    ``0x8825`` is judged by parsing the Exif block, not by scanning for its two
    bytes: the VP8 bitstream of a clean 1x1 WebP carries that pair by
    coincidence, so a byte scan would reject a correct strip.

    Args:
        data: The bytes that would reach a derivative or the engine.
        subject: The seam the bytes were read from, so a failure says where the
            leak was observed.

    """
    _assert_no_metadata(data, subject=subject)
    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (1, 1), f"{subject} must stay the 1x1 image it was, got {image.size}"
        exif = image.getexif()
        pointer = exif.get(GPS_INFO_TAG)
        assert pointer is None, (
            f"{subject} must not carry the GPS IFD pointer 0x{GPS_INFO_TAG:04x}, got {pointer!r}"
        )
        sub_ifd = exif.get_ifd(GPS_INFO_TAG)
        assert sub_ifd == {}, f"{subject} must not carry a GPS sub-IFD, got {sub_ifd!r}"


def _assert_one_gap_line(sink: MemorySink) -> None:
    """Assert one refusal was reported as exactly one ``warn`` validation gap.

    Args:
        sink: The sink the stage wrote to.

    """
    records = records_for(sink, GAP_EVENT)
    assert len(records) == 1, f"a refused container is one warn line, got {len(records)}"
    assert records[0].level == "warn"
    assert records[0].model_dump()["code"] == ErrorCode.unsupported_format.value, (
        "the gap line must name the code it was refused with, got "
        f"{records[0].model_dump().get('code')!r}"
    )


class TestAWebpReachesTheEngineWithoutMetadata:
    """U4 — a WebP is sanitised or refused, never handed on with its GPS fields.

    Conventions §9 states the strip rule with no container qualifier, and the API
    contract allow-lists `image/webp`, so the container is measured at the two
    seams that can leak it: ``decode_image``, which builds the working copy every
    consumer reads, and ``detect_and_embed``, whose payload is the argument the
    engine actually receives. A refusal is ``unsupported_format`` with
    ``retryable`` false and one ``warn media.validation_gap``; a decoded working
    copy must still be the 1x1 image and must carry no marker, no ``0x8825``
    pointer and no GPS sub-IFD.
    """

    def test_the_working_copy_a_webp_becomes_carries_no_gps_marker(self) -> None:
        """A WebP's GPS pointer, its GPS sub-IFD and its camera fields must not survive."""
        raw = _webp_with_exif()
        assert sniff_magic(raw) is MediaFormat.webp, (
            "the fixture must be a contract-legal WebP, got "
            f"{sniff_magic(raw)!r}; the API contract allow-lists image/webp"
        )
        assert GPS_MARKER in raw and CAMERA_MARKER in raw, "the fixture must carry metadata"

        try:
            decoded = decode_image(raw)
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a container whose metadata cannot be stripped is an upload guard gap, "
                f"got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
        else:
            assert decoded.format is MediaFormat.webp, (
                f"the bytes decide the container, got {decoded.format!r}"
            )
            _assert_webp_is_stripped(decoded.data, subject="the WebP working copy")

    async def test_the_stage_hands_the_engine_a_webp_without_its_gps_marker(self) -> None:
        """Neither the detector nor the embedder may see the WebP's metadata."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)
        raw = _webp_with_exif()
        assert GPS_MARKER in raw and CAMERA_MARKER in raw, "the fixture must carry metadata"

        try:
            await _run_stage(engine, raw, logger=logger, model_set=model_set)
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a container whose metadata cannot be stripped is an upload guard gap, "
                f"got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
            assert engine.detect_calls == [], "a refused container must spend no inference"
            _assert_one_gap_line(sink)
        else:
            assert len(engine.detect_calls) == 1, "one detection call per image"
            _assert_webp_is_stripped(engine.detect_calls[0], subject="the bytes detect received")
            assert len(engine.embed_calls) == 1, "one embedding call per image"
            _assert_webp_is_stripped(
                engine.embed_calls[0], subject="the bytes embed_batch received"
            )
            assert records_for(sink, GAP_EVENT) == [], "a decoded container is not a gap"


class TestAWebpWithoutExifIsNeverClassifiedAsCorrupt:
    """U5 — a WebP that never carried Exif is decoded or refused, never corrupt.

    ``corrupt_image`` means unreadable bytes (conventions §8.1). A WebP carrying
    no Exif is an ordinary, contract-legal upload, so the only terminal refusal it
    may receive is ``unsupported_format`` — the upload-guard gap, with one ``warn
    media.validation_gap`` at the stage. Checking the code keeps a refusal honest:
    classifying a clean WebP as corrupt would silently discard an allowed upload.
    """

    def test_decode_image_never_classifies_a_webp_without_exif_as_corrupt(self) -> None:
        """The decoder's answer is a working copy or a terminal unsupported refusal."""
        raw = _webp_without_exif()
        assert GPS_MARKER not in raw and CAMERA_MARKER not in raw, (
            "the fixture must carry no metadata"
        )

        try:
            decoded = decode_image(raw)
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a contract-legal WebP upload is an upload guard gap, not corrupt "
                f"bytes; got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
        else:
            assert decoded.format is MediaFormat.webp, (
                f"the bytes decide the container, got {decoded.format!r}"
            )
            _assert_webp_is_stripped(decoded.data, subject="the clean WebP working copy")

    async def test_the_stage_reports_a_webp_without_exif_as_a_gap_never_as_corrupt(self) -> None:
        """The stage says ``unsupported_format`` at warn, or hands on stripped bytes."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)

        try:
            await _run_stage(engine, _webp_without_exif(), logger=logger, model_set=model_set)
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a contract-legal WebP upload is an upload guard gap, not corrupt "
                f"bytes; got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
            assert engine.detect_calls == [], "a refused container must spend no inference"
            _assert_one_gap_line(sink)
        else:
            assert len(engine.detect_calls) == 1, "one detection call per image"
            _assert_webp_is_stripped(engine.detect_calls[0], subject="the bytes detect received")
            assert records_for(sink, GAP_EVENT) == [], "a decoded container is not a gap"
