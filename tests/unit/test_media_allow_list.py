"""U1-U2 — no allow-listed container reaches the engine with metadata, and HEIF is never corrupt.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes before
decode, cap decoded pixels and bytes, strip EXIF before any derivative is
written") — the strip rule carries **no container qualifier** — §8.1
(`unsupported_format` is an upload-guard gap and is logged `warn
media.validation_gap`; `corrupt_image` means unreadable bytes) and
`docs/API Contract.md` §5.1.1 (the container allow-list). The
`media.validation_gap` name itself is recorded in ADR-0018 D4 and D8 and in
ADR-0016 D6 and its Consequences: the §6.4 event list does not carry it. Two
accepted records are what these pins measure:

- ADR-0016 D6: HEIC/HEIF are recognised by the magic sniff and cannot be decoded
  by the pinned Pillow build, so such an upload is "**reported as an unsupported
  format, never as corrupt bytes**" until a HEIF plugin is provisioned.
- ADR-0018 D3/D4 and its Consequences: `strip_exif` covers JPEG and PNG only, so
  an allow-listed TIFF, AVIF or HEIC/HEIF upload keeps its GPS and camera fields
  into the engine — "a known, stated limitation ... [that] need[s] their own
  card". This module is that card's RED.

A refused container is a **passing** arm of both pins: `decode_image` answers
`MediaRefused(unsupported_format)` before any inference is spent, and the stage
logs exactly one `warn media.validation_gap`. Handing a marker into inference is
not a pass. The other accepted arm is a working copy with the metadata stripped:
"stripped" is structural, so the pin re-parses the bytes and requires the ASCII
markers, the GPS IFD pointer (`0x8825`), the GPS sub-IFD and — for an AVIF —
the GPS block inside its `Exif` item to be gone. Zeroing the two ASCII values the
fixture plants while leaving the IFDs intact is not a pass.

``U3`` is a non-action pin: the existing JPEG `APP1` and PNG
`eXIf`/`tEXt`/`iTXt` strip assertions stay exactly where they are
(`tests/unit/test_decode_guards.py::TestTheExifStrip` and
`tests/unit/test_faces.py::TestTheGuardsBeforeInference`). This module adds no
second copy of them, so U3 is measured by running those two classes unchanged.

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
from openpic_worker.media.guards import MediaFormat, MediaRefused
from openpic_worker.pipeline.faces import detect_and_embed
from PIL import Image

if TYPE_CHECKING:
    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.memory_sink import MemorySink
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The GPS field a crafted container carries and a working copy must not.
GPS_MARKER = b"GPSLatitude"

#: The camera field every crafted container carries beside it.
CAMERA_MARKER = b"ACME Camera"

#: The one event a refused container is reported under (ADR-0018 D4, ADR-0016 D6).
GAP_EVENT = "media.validation_gap"

#: The detector floor the scripted face survives, so the embed call is reached too.
MIN_DET_SCORE = 0.5

#: The TIFF tag that points at the GPS sub-IFD (Exif 2.3, tag ``0x8825``).
GPS_INFO_TAG = 0x8825

#: The TIFF tag ids and field types the fixtures use.
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_ORIENTATION = 0x0112
_TAG_GPS_LATITUDE_REF = 0x0001
_TAG_GPS_LATITUDE = 0x0002
_TYPE_ASCII = 2
_TYPE_SHORT = 3
_TYPE_LONG = 4
_TYPE_RATIONAL = 5


def _ifd_entry(tag: int, kind: int, count: int, value: int) -> bytes:
    """Return one 12-byte little-endian TIFF IFD entry.

    Args:
        tag: The TIFF tag id, e.g. ``0x8825`` for the GPS IFD pointer.
        kind: The TIFF field type: ``2`` ASCII, ``3`` SHORT, ``4`` LONG or ``5``
            RATIONAL.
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


def _tiff_with_gps() -> bytes:
    """Return a decodable 1x1 TIFF carrying a camera Make and a GPS sub-IFD.

    The layout is the one a camera writes: IFD0 holds the image tags, an ASCII
    ``Make``/``Model`` and tag ``0x8825`` pointing at a GPS IFD that holds
    ``GPSLatitudeRef`` and ``GPSLatitude``. The pixel strip is one grey byte, so
    the pinned decoder opens the file and the metadata is the only subject.

    Returns:
        The crafted TIFF.

    """
    entries = 12
    ifd0_size = 2 + entries * 12 + 4
    make_offset = 8 + ifd0_size
    model_offset = make_offset + len(CAMERA_MARKER) + 1
    gps_ifd_offset = model_offset + len(GPS_MARKER) + 1
    rational_offset = gps_ifd_offset + 2 + 2 * 12 + 4
    pixel_offset = rational_offset + 24

    ifd0 = struct.pack("<H", entries)
    ifd0 += _ifd_entry(0x0100, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0101, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0102, _TYPE_SHORT, 1, 8)
    ifd0 += _ifd_entry(0x0103, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0106, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(_TAG_MAKE, _TYPE_ASCII, len(CAMERA_MARKER) + 1, make_offset)
    ifd0 += _ifd_entry(_TAG_MODEL, _TYPE_ASCII, len(GPS_MARKER) + 1, model_offset)
    ifd0 += _ifd_entry(0x0111, _TYPE_LONG, 1, pixel_offset)
    ifd0 += _ifd_entry(0x0115, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0116, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0117, _TYPE_SHORT, 1, 1)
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
        + b"\x40"
    )


def _exif_with_gps() -> bytes:
    r"""Return an Exif block in the TIFF shape an AVIF ``Exif`` item carries.

    IFD0 holds the ASCII ``Make`` and ``Model`` the fixture plants and tag
    ``0x8825`` pointing at a GPS IFD, so the item is a metadata attachment a camera
    could write rather than an arbitrary string.

    Returns:
        The Exif block, without the JPEG ``Exif\\x00\\x00`` prefix: the AVIF item
        form.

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


def _avif_with_exif() -> bytes:
    """Return a decodable 1x1 AVIF whose ``Exif`` item carries the GPS block.

    The pinned Pillow build encodes AVIF (measured on 13.0.0), so the payload is a
    real image: the stage reaches its inference calls and the metadata is the only
    subject.

    Returns:
        The crafted AVIF.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (16, 64, 32)).save(buffer, format="AVIF", exif=_exif_with_gps())
    return buffer.getvalue()


def _avif_with_gps_pointer_severed() -> bytes:
    """Return the AVIF with its GPS IFD pointer replaced but its GPS block kept.

    The mutation a scrub can make while leaving the coordinates in place: the two
    ASCII values are zeroed and the IFD0 entry for ``0x8825`` is rewritten as a
    benign ``Orientation`` entry, and nothing else moves. The GPS IFD and the
    three latitude rationals stay at their offsets, so the container still holds
    the GPS block even though Pillow answers ``get_ifd(0x8825) == {}`` and no
    ASCII marker survives.

    Returns:
        The crafted AVIF: a container that still carries the GPS block.

    """
    data = _avif_with_exif()
    pointer = struct.pack("<HHI", GPS_INFO_TAG, _TYPE_LONG, 1)
    assert data.count(pointer) == 1, "the fixture must carry exactly one GPS IFD pointer"
    start = data.index(pointer)
    severed = data[:start] + _ifd_entry(_TAG_ORIENTATION, _TYPE_SHORT, 1, 1) + data[start + 12 :]
    return severed.replace(GPS_MARKER, b" " * len(GPS_MARKER)).replace(
        CAMERA_MARKER, b" " * len(CAMERA_MARKER)
    )


def _isobmff(brand: bytes) -> bytes:
    """Return a minimal ISO-BMFF payload whose ``ftyp`` box declares one brand.

    Args:
        brand: The four-byte brand, e.g. ``b"heic"`` or ``b"mif1"``.

    Returns:
        The payload the magic sniff reads. It carries no image data, so a decoder
        that cannot open the brand has nothing else to fail on.

    """
    payload = brand + struct.pack(">I", 0) + brand + b"mif1"
    return struct.pack(">I", 8 + len(payload)) + b"ftyp" + payload


@dataclass
class ScriptedDecoder:
    """The decode seam a spec drives when the body's pixels are not the subject.

    Args:
        size: The header dimensions ``measure`` answers.
        measured: Every payload ``measure`` was given, in call order.
        decoded: Every payload ``decode`` was given, in call order.

    """

    size: tuple[int, int] = (10, 10)
    measured: list[bytes] = field(default_factory=list)
    decoded: list[bytes] = field(default_factory=list)

    def measure(self, raw: bytes) -> tuple[int, int]:
        """Record the header measurement and answer the scripted dimensions.

        Args:
            raw: The payload that would be measured.

        Returns:
            The scripted ``(width, height)``.

        """
        self.measured.append(raw)
        return self.size

    def decode(self, raw: bytes) -> None:
        """Record the pixel decode and succeed without parsing the body.

        Args:
            raw: The working copy that would be decoded.

        """
        self.decoded.append(raw)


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


def _assert_no_gps_fields(exif: Image.Exif, *, subject: str) -> None:
    """Assert one parsed Exif block carries neither the GPS pointer nor its sub-IFD.

    ``0x8825`` is the structural claim, not the marker: a payload that only zeroes
    the ASCII values the fixture plants still carries the pointer and the latitude
    rationals, so Pillow can still read the coordinates out of it.

    Args:
        exif: The Exif block Pillow parsed from the payload.
        subject: The seam the bytes were read from, so a failure says where the
            leak was observed.

    """
    pointer = exif.get(GPS_INFO_TAG)
    assert pointer is None, (
        f"{subject} must not carry the GPS IFD pointer 0x{GPS_INFO_TAG:04x}, got {pointer!r}"
    )
    sub_ifd = exif.get_ifd(GPS_INFO_TAG)
    assert sub_ifd == {}, f"{subject} must not carry a GPS sub-IFD, got {sub_ifd!r}"


def _assert_tiff_is_stripped(data: bytes, *, subject: str) -> None:
    """Assert one TIFF payload carries no marker, no GPS pointer and no GPS sub-IFD.

    The payload must still open, because stripping metadata may not cost the image,
    and the Exif block must not reach the coordinates: ``GPSLatitude`` is a
    sub-IFD of ``0x8825``, which is where a camera writes the latitude.

    Args:
        data: The bytes that would reach a derivative or the engine.
        subject: The seam the bytes were read from.

    """
    _assert_no_metadata(data, subject=subject)
    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (1, 1), f"{subject} must stay the 1x1 image it was, got {image.size}"
        _assert_no_gps_fields(image.getexif(), subject=subject)


def _assert_avif_is_stripped(data: bytes, *, subject: str) -> None:
    """Assert one AVIF payload carries no marker and no tag in its ``Exif`` item.

    The ``Exif`` item is the container's metadata attachment, so it is judged by
    what it holds, not by whether it exists: a payload that zeroes the two ASCII
    values and rewrites the ``0x8825`` entry still carries the GPS IFD and the
    three latitude rationals, and Pillow then answers ``get_ifd(0x8825) == {}``.
    A surviving item is therefore accepted only when it parses to zero tags; a
    bare header item passes and an item holding any IFD0 tag fails.

    That arm is not a concession to an empty item. On the pinned Pillow every
    measured save-time shape leaves no ``Exif`` item at all — no ``exif``
    argument, ``exif=b""``, a cleared ``Image.Exif()``, an empty ``Image.Exif()``
    instance, and an ``Exif`` holding only ``Orientation``.

    Args:
        data: The bytes that would reach a derivative or the engine.
        subject: The seam the bytes were read from.

    """
    _assert_no_metadata(data, subject=subject)
    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (1, 1), f"{subject} must stay the 1x1 image it was, got {image.size}"
        item = image.info.get("exif", b"")
        assert not item or (
            GPS_MARKER not in item and struct.pack("<H", GPS_INFO_TAG) not in item
        ), f"{subject} must carry no AVIF Exif metadata, got an item of {len(item)} bytes"
        exif = image.getexif()
        _assert_no_gps_fields(exif, subject=subject)
        tags = list(exif.keys())
        assert tags == [], (
            f"{subject} must carry an Exif item with no tags, got {len(tags)}: {tags}"
        )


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


class TestNoAllowListedContainerReachesTheEngineWithMetadata:
    """U1 — every allow-listed container is sanitised or refused, never leaked.

    Conventions §9 states the strip rule with no container qualifier, so a TIFF
    carrying a GPS sub-IFD (tag ``0x8825``) and an AVIF carrying an ``Exif`` item
    are each measured at the two seams that can leak them: ``decode_image``, which
    builds the working copy every consumer reads, and ``detect_and_embed``, whose
    payload is the argument the engine actually receives. A refusal is
    ``unsupported_format`` with ``retryable`` false and one ``warn
    media.validation_gap``; a decoded working copy must carry no marker **and** no
    GPS metadata, which is parsed back out of the bytes: the ``0x8825`` pointer,
    the GPS sub-IFD and, for an AVIF, the GPS block inside its ``Exif`` item must
    all be gone. A stage that decodes the container and hands the marker or the GPS
    block to the engine fails, and so does a stage that misclassifies the container
    as ``corrupt_image``.

    The existing JPEG and PNG pins are untouched (U3).
    """

    def test_the_working_copy_a_tiff_becomes_carries_no_gps_marker(self) -> None:
        """A TIFF's GPS pointer, its GPS sub-IFD and its Make tag must not survive."""
        raw = _tiff_with_gps()
        assert GPS_MARKER in raw and CAMERA_MARKER in raw, "the fixture must carry metadata"
        assert struct.pack("<H", GPS_INFO_TAG) in raw, (
            "the fixture TIFF must carry a GPSInfo IFD (tag 0x8825)"
        )

        try:
            decoded = decode_image(raw, decoder=ScriptedDecoder())
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a container whose metadata cannot be stripped is an upload guard gap, "
                f"got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
        else:
            assert decoded.format is MediaFormat.tiff, (
                f"the bytes decide the container, got {decoded.format!r}"
            )
            _assert_tiff_is_stripped(decoded.data, subject="the TIFF working copy")

    async def test_the_stage_hands_the_engine_a_tiff_without_its_gps_marker(self) -> None:
        """Neither the detector nor the embedder may see the TIFF's metadata."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)
        raw = _tiff_with_gps()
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
            _assert_tiff_is_stripped(engine.detect_calls[0], subject="the bytes detect received")
            assert len(engine.embed_calls) == 1, "one embedding call per image"
            _assert_tiff_is_stripped(
                engine.embed_calls[0], subject="the bytes embed_batch received"
            )
            assert records_for(sink, GAP_EVENT) == [], "a decoded container is not a gap"

    def test_the_working_copy_an_avif_becomes_carries_no_exif_item(self) -> None:
        """An AVIF's Exif item must not survive into the working copy."""
        raw = _avif_with_exif()
        assert GPS_MARKER in raw and CAMERA_MARKER in raw, "the fixture must carry metadata"

        try:
            decoded = decode_image(raw, decoder=ScriptedDecoder())
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a container whose metadata cannot be stripped is an upload guard gap, "
                f"got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
        else:
            assert decoded.format is MediaFormat.avif, (
                f"the bytes decide the container, got {decoded.format!r}"
            )
            _assert_avif_is_stripped(decoded.data, subject="the AVIF working copy")

    async def test_the_stage_hands_the_engine_an_avif_without_its_exif_item(self) -> None:
        """Neither the detector nor the embedder may see the AVIF's Exif item."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)
        raw = _avif_with_exif()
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
            _assert_avif_is_stripped(engine.detect_calls[0], subject="the bytes detect received")
            assert len(engine.embed_calls) == 1, "one embedding call per image"
            _assert_avif_is_stripped(
                engine.embed_calls[0], subject="the bytes embed_batch received"
            )
            assert records_for(sink, GAP_EVENT) == [], "a decoded container is not a gap"

    def test_the_stripped_arm_rejects_an_avif_that_still_holds_the_gps_block(self) -> None:
        """An Exif item whose pointer is severed but whose GPS block survives is not stripped.

        Both marker and GPS-accessor scans pass on this shape: the two ASCII values
        are zeroed, the ``0x8825`` entry is rewritten as ``Orientation``, and the GPS
        IFD with its three latitude rationals stays at its offset. The surviving item
        still parses to a tag, so the stripped arm must refuse it rather than measure
        the item by the markers it no longer spells.
        """
        raw = _avif_with_gps_pointer_severed()
        assert GPS_MARKER not in raw and CAMERA_MARKER not in raw, (
            "the mutation must zero the markers, or this case only re-measures the marker scan"
        )
        with Image.open(io.BytesIO(raw)) as image:
            assert image.size == (1, 1), "the mutated payload must stay the 1x1 image it was"
            exif = image.getexif()
            assert exif.get(GPS_INFO_TAG) is None, "the pointer must be severed"
            assert exif.get_ifd(GPS_INFO_TAG) == {}, "the GPS block must be unreachable"
            parsed = list(exif.keys())
        assert parsed and GPS_INFO_TAG not in parsed, (
            f"the surviving item must still parse to tags without the pointer, got {parsed}"
        )
        assert _TAG_ORIENTATION in parsed, f"the mutation must write its benign tag, got {parsed}"

        with pytest.raises(AssertionError):
            _assert_avif_is_stripped(raw, subject="the pointer-severed AVIF")


class TestAHeifContainerIsNeverClassifiedAsCorrupt:
    """U2 — a HEIC/HEIF payload is decoded or refused as unsupported, never corrupt.

    ADR-0016 D6 records the live arm: the pinned Pillow build's
    ``Image.registered_extensions()`` maps ``.png/.jpg/.jpeg/.webp/.tiff/.avif``
    and returns nothing for ``.heic`` and ``.heif`` (measured on 13.0.0), so such
    an upload cannot be decoded today and must be reported as
    ``unsupported_format`` with one ``warn media.validation_gap`` — an upload the
    contract allows, not unreadable bytes. ``corrupt_image`` is terminal and silent
    about the gap, so it is the one classification this pin forbids.

    The decoded arm is written out as well: when a HEIF decoder is provisioned, the
    payload is decoded and stripped like any other allow-listed container, and this
    pin must be re-expressed against that decoder rather than deleted.
    """

    @pytest.mark.parametrize(
        ("brand", "expected"),
        [(b"heic", MediaFormat.heic), (b"mif1", MediaFormat.heif)],
        ids=["heic", "heif"],
    )
    def test_decode_image_never_classifies_a_heif_container_as_corrupt(
        self, brand: bytes, expected: MediaFormat
    ) -> None:
        """The decoder's answer is a working copy or a terminal unsupported refusal."""
        payload = _isobmff(brand)

        try:
            decoded = decode_image(payload)
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a contract-legal HEIC/HEIF upload is an upload guard gap, not corrupt "
                f"bytes; got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
        else:
            assert decoded.format is expected, (
                f"the brand decides the format, got {decoded.format!r}"
            )
            _assert_no_metadata(decoded.data, subject=f"the {expected.value} working copy")

    @pytest.mark.parametrize("brand", [b"heic", b"mif1"], ids=["heic", "heif"])
    async def test_the_stage_reports_a_heif_container_as_a_gap_never_as_corrupt(
        self, brand: bytes
    ) -> None:
        """The stage says ``unsupported_format`` at warn, or hands on stripped bytes."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)

        try:
            await _run_stage(engine, _isobmff(brand), logger=logger, model_set=model_set)
        except MediaRefused as refusal:
            assert refusal.code is ErrorCode.unsupported_format, (
                "a contract-legal HEIC/HEIF upload is an upload guard gap, not corrupt "
                f"bytes; got {refusal.code.value}: {refusal.reason}"
            )
            assert refusal.retryable is False
            assert engine.detect_calls == [], "a refused container must spend no inference"
            _assert_one_gap_line(sink)
        else:
            assert len(engine.detect_calls) == 1, "one detection call per image"
            _assert_no_metadata(engine.detect_calls[0], subject="the bytes detect received")
            assert records_for(sink, GAP_EVENT) == [], "a decoded container is not a gap"
