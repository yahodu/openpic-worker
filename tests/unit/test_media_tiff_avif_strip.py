"""U10-U11 — a TIFF and an AVIF are stripped byte-level, so the refusal shrinks to HEIC/HEIF.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes before
decode, cap decoded pixels and bytes, strip EXIF before any derivative is written")
— the strip rule carries **no container qualifier** — §8.1 (`unsupported_format` is
an upload-guard gap, `corrupt_image` means unreadable bytes) and `docs/API
Contract.md` §5.1.1, whose `supportedMimeTypes` row advertises `image/tiff` and
`image/avif` beside the five other containers. Decision card `t_bfb598e5` ruled
option (c): WebP, TIFF and AVIF are stripped byte-level, and **HEIC/HEIF alone keep
the refusal**, which ADR-0016 D6 already records. ADR-0018 §Alternatives bars the
`Pillow.save()` re-encode, so the strip is a byte rewrite that keeps the pixels.

This module is the TIFF/AVIF lane of that decision (WebP has its own landed lane,
`tests/unit/test_media_webp_allow_list.py`, PR #242). It differs from the landed
sweep in `tests/unit/test_media_allow_list.py` in one deliberate way: that module
accepts a refusal as a passing arm, because when it was written no strip existed.
These pins **do not**: the decision is that a TIFF and an AVIF are decoded and
sanitised, so a `MediaRefused(unsupported_format)` is a failing arm here. That is
the whole RED state this file measures on `origin/main` `cfc6a55`: both formats are
in `_UNSTRIPPABLE_FORMATS`, so `decode_image` answers
`unsupported_format: the container is allow-listed but its metadata cannot be
stripped`, and `strip_exif` returns the input unchanged with the markers intact.

"Stripped" is structural, so every pin re-parses the bytes rather than trusting a
marker scan alone:

* A TIFF is judged by its IFD0: the GPS pointer (`0x8825`), the Exif pointer
  (`0x8769`) and the XMP tag (`0x02BC`) must be absent, and `get_ifd(0x8825)` /
  `get_ifd(0x8769)` must answer nothing. Removing the pointers without removing the
  blocks they point at is not a strip: the ASCII markers the blocks carry
  (`GPSLatitude`, `ACME Camera`, `ACME Model X`, `MakerNote secret`, the XMP
  packet) must not survive in the bytes either.
* An AVIF is judged by its ISO-BMFF `meta` box: the `iinf` item of type `Exif` and
  its `iloc` entry must be gone, which is re-walked out of the written bytes and
  never inferred from the fixture.

Both pin a measured fixture and a measured claim. On the pinned Pillow 13.0.0 the
crafted TIFF is 362 bytes (a 2x2 grey strip, five ASCII markers, one GPS IFD, one
Exif IFD, one XMP packet) and a byte-level strip is 126 bytes with the same four
pixels; the crafted AVIF is 535 bytes (Pillow writes the `Exif` item first in
`mdat`, the coded pixels second) and a byte-level strip is 314 bytes with the same
decoded pixels. Both numbers are prototypes, not assertions: the pins assert a
removal happened, not a size.

``U12`` is the honesty pair. A TIFF or AVIF that never carried metadata is not
refused and not corrupted — the pixels decode identically and the payload never
grows — and a HEIC/HEIF payload still answers `unsupported_format` with the exact
reason `"the container is allow-listed but its metadata cannot be stripped"`, so
the refusal set cannot silently widen to a supported container or vanish.

The card reserves no ADR number (`Consumes: none`): these pins restate a rule an
accepted record already carries (`ADR-0018`'s amendment of 2026-12-04 records the
posture; `ADR-0020` landed as Accepted at 964237a) and mint no new decision.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
from factories import build_face_settings
from fixtures.inference_contract import build_model_set, memory_logger
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.media.decode import decode_image
from openpic_worker.media.guards import MediaFormat, MediaRefused, strip_exif
from openpic_worker.pipeline.faces import detect_and_embed
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Callable

    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The camera Make the crafted containers carry and a working copy must not.
CAMERA_MARKER = b"ACME Camera"

#: The camera Model, a second IFD0 ASCII value that is metadata and nothing else.
MODEL_MARKER = b"ACME Model X"

#: The ASCII payload of the GPS sub-IFD (``GPSProcessingMethod``, tag ``0x001B``).
GPS_MARKER = b"GPSLatitude"

#: The ASCII payload of the Exif sub-IFD's MakerNote (tag ``0x927C``).
MAKERNOTE_MARKER = b"MakerNote secret"

#: The payload of the XMP tag (``0x02BC``), planted as a camera would write it.
XMP_MARKER = b"<x:xmpmeta>captured-at-52.5N</x:xmpmeta>"

#: The exact reason the two containers that keep the refusal answer with (ADR-0016 D6).
UNSTRIPPABLE_REASON = "the container is allow-listed but its metadata cannot be stripped"

#: The detector floor the scripted face survives, so the embed call is reached too.
MIN_DET_SCORE = 0.5

#: The TIFF tags this pin measures: the GPS and Exif pointers and the XMP packet.
GPS_INFO_TAG = 0x8825
EXIF_INFO_TAG = 0x8769
MAKERNOTE_TAG = 0x927C
XMP_TAG = 0x02BC

#: The TIFF tag ids and field types the fixtures use.
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_STRIP_OFFSETS = 0x0111
_TAG_STRIP_BYTE_COUNTS = 0x0117
_TAG_GPS_LATITUDE_REF = 0x0001
_TAG_GPS_LATITUDE = 0x0002
_TAG_GPS_PROCESSING_METHOD = 0x001B
_TYPE_BYTE = 1
_TYPE_ASCII = 2
_TYPE_SHORT = 3
_TYPE_LONG = 4
_TYPE_RATIONAL = 5
_TYPE_UNDEFINED = 7

#: The IFD0 tags a TIFF strip drops whole: Make, Model, the XMP packet and the Exif
#: and GPS pointers (ADR-0020 D2). Every other tag is the input's own entry.
_TIFF_DROPPED_TAGS = frozenset({_TAG_MAKE, _TAG_MODEL, XMP_TAG, EXIF_INFO_TAG, GPS_INFO_TAG})

#: The IFD0 tags whose value is an offset the rebuild moves with the payload it names,
#: so their four value bytes are the one place a byte-level strip must differ.
_TIFF_RELOCATED_TAGS = frozenset({_TAG_STRIP_OFFSETS, 0x0144, 0x0201})

#: The struct codes of the inline integer field types a strip offset or count uses.
_INLINE_INTEGER_CODES = {3: "H", 4: "I"}

#: One TIFF IFD entry is 12 bytes: tag, field type, value count, four value bytes.
_TIFF_ENTRY_BYTES = 12

#: The 2x2 grey strip both TIFF fixtures carry, so pixel equality has four values.
_PIXELS = bytes((16, 64, 96, 200))

#: The markers a TIFF working copy must not carry, one per planted block.
_TIFF_MARKERS = (CAMERA_MARKER, MODEL_MARKER, GPS_MARKER, MAKERNOTE_MARKER, XMP_MARKER)

#: The markers an AVIF working copy must not carry, one per planted block.
_AVIF_MARKERS = (CAMERA_MARKER, MODEL_MARKER, GPS_MARKER)


def _ifd_entry(tag: int, kind: int, count: int, value: int) -> bytes:
    """Return one 12-byte little-endian TIFF IFD entry.

    Args:
        tag: The TIFF tag id, e.g. ``0x8825`` for the GPS IFD pointer.
        kind: The TIFF field type: ``1`` BYTE, ``2`` ASCII, ``3`` SHORT, ``4``
            LONG, ``5`` RATIONAL or ``7`` UNDEFINED.
        count: The number of values the entry declares.
        value: The inline value, or the offset the values start at.

    Returns:
        The packed entry, which is the same shape a camera writes.

    """
    return struct.pack("<HHII", tag, kind, count, value)


def _gps_rationals() -> bytes:
    """Return the three latitude rationals ``52/1, 31/1, 0/1``.

    Returns:
        The packed ``GPSLatitude`` value the GPS IFD points at.

    """
    return struct.pack("<II", 52, 1) + struct.pack("<II", 31, 1) + struct.pack("<II", 0, 1)


def _gps_ifd(rational_offset: int, payload_offset: int) -> bytes:
    """Return the GPS sub-IFD: the latitude reference, the latitude and a marker.

    Args:
        rational_offset: The offset the three latitude rationals start at.
        payload_offset: The offset the ``GPSProcessingMethod`` marker starts at.

    Returns:
        The packed three-entry GPS IFD, terminated by a zero next-IFD offset.

    """
    ifd = struct.pack("<H", 3)
    ifd += _ifd_entry(_TAG_GPS_LATITUDE_REF, _TYPE_ASCII, 2, int.from_bytes(b"N\x00", "little"))
    ifd += _ifd_entry(_TAG_GPS_LATITUDE, _TYPE_RATIONAL, 3, rational_offset)
    ifd += _ifd_entry(_TAG_GPS_PROCESSING_METHOD, _TYPE_UNDEFINED, len(GPS_MARKER), payload_offset)
    return ifd + struct.pack("<I", 0)


def _exif_ifd(maker_offset: int) -> bytes:
    """Return the Exif sub-IFD holding the MakerNote a camera writes.

    Args:
        maker_offset: The offset the MakerNote payload starts at.

    Returns:
        The packed one-entry Exif IFD, terminated by a zero next-IFD offset.

    """
    ifd = struct.pack("<H", 1)
    ifd += _ifd_entry(MAKERNOTE_TAG, _TYPE_UNDEFINED, len(MAKERNOTE_MARKER), maker_offset)
    return ifd + struct.pack("<I", 0)


def _tiff_with_metadata() -> bytes:
    """Return a decodable 2x2 TIFF carrying a GPS IFD, an Exif IFD and an XMP packet.

    The layout is the one a camera writes: IFD0 holds the image tags, two ASCII
    values and the three metadata pointers (``0x8825``, ``0x8769``, ``0x02BC``);
    the pointed-at blocks hold the ASCII markers this pin measures. The pixel strip
    is four grey bytes, so the pinned decoder opens the file and the metadata is
    the only subject.

    Returns:
        The crafted TIFF, 362 bytes on the pinned Pillow 13.0.0.

    """
    entries = 14
    ifd0_size = 2 + entries * 12 + 4
    cursor = 8 + ifd0_size
    make_offset = cursor
    cursor += len(CAMERA_MARKER) + 1
    model_offset = cursor
    cursor += len(MODEL_MARKER) + 1
    xmp_offset = cursor
    cursor += len(XMP_MARKER)
    gps_offset = cursor
    cursor += 2 + 3 * 12 + 4
    rational_offset = cursor
    cursor += 24
    gps_payload_offset = cursor
    cursor += len(GPS_MARKER)
    exif_offset = cursor
    cursor += 2 + 1 * 12 + 4
    maker_offset = cursor
    cursor += len(MAKERNOTE_MARKER)
    pixel_offset = cursor

    ifd0 = struct.pack("<H", entries)
    ifd0 += _ifd_entry(0x0100, _TYPE_SHORT, 1, 2)
    ifd0 += _ifd_entry(0x0101, _TYPE_SHORT, 1, 2)
    ifd0 += _ifd_entry(0x0102, _TYPE_SHORT, 1, 8)
    ifd0 += _ifd_entry(0x0103, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0106, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(_TAG_MAKE, _TYPE_ASCII, len(CAMERA_MARKER) + 1, make_offset)
    ifd0 += _ifd_entry(_TAG_MODEL, _TYPE_ASCII, len(MODEL_MARKER) + 1, model_offset)
    ifd0 += _ifd_entry(_TAG_STRIP_OFFSETS, _TYPE_LONG, 1, pixel_offset)
    ifd0 += _ifd_entry(0x0115, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0116, _TYPE_SHORT, 1, 2)
    ifd0 += _ifd_entry(0x0117, _TYPE_SHORT, 1, len(_PIXELS))
    ifd0 += _ifd_entry(XMP_TAG, _TYPE_BYTE, len(XMP_MARKER), xmp_offset)
    ifd0 += _ifd_entry(EXIF_INFO_TAG, _TYPE_LONG, 1, exif_offset)
    ifd0 += _ifd_entry(GPS_INFO_TAG, _TYPE_LONG, 1, gps_offset)
    ifd0 += struct.pack("<I", 0)

    return (
        b"II*\x00"
        + struct.pack("<I", 8)
        + ifd0
        + CAMERA_MARKER
        + b"\x00"
        + MODEL_MARKER
        + b"\x00"
        + XMP_MARKER
        + _gps_ifd(rational_offset, gps_payload_offset)
        + _gps_rationals()
        + GPS_MARKER
        + _exif_ifd(maker_offset)
        + MAKERNOTE_MARKER
        + _PIXELS
    )


def _tiff_without_metadata() -> bytes:
    """Return the same 2x2 grey strip saved as a TIFF that never carried metadata.

    This is the honesty fixture: no pointer, no ASCII value and no packet, so no
    arm of the contract may call it corrupt and no strip may cost its pixels.

    Returns:
        The clean TIFF.

    """
    entries = 9
    ifd0_size = 2 + entries * 12 + 4
    pixel_offset = 8 + ifd0_size

    ifd0 = struct.pack("<H", entries)
    ifd0 += _ifd_entry(0x0100, _TYPE_SHORT, 1, 2)
    ifd0 += _ifd_entry(0x0101, _TYPE_SHORT, 1, 2)
    ifd0 += _ifd_entry(0x0102, _TYPE_SHORT, 1, 8)
    ifd0 += _ifd_entry(0x0103, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0106, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(_TAG_STRIP_OFFSETS, _TYPE_LONG, 1, pixel_offset)
    ifd0 += _ifd_entry(0x0115, _TYPE_SHORT, 1, 1)
    ifd0 += _ifd_entry(0x0116, _TYPE_SHORT, 1, 2)
    ifd0 += _ifd_entry(0x0117, _TYPE_SHORT, 1, len(_PIXELS))
    ifd0 += struct.pack("<I", 0)

    return b"II*\x00" + struct.pack("<I", 8) + ifd0 + _PIXELS


def _exif_with_gps() -> bytes:
    r"""Return an Exif block in the TIFF shape an AVIF ``Exif`` item carries.

    IFD0 holds the ASCII ``Make`` and ``Model`` the fixture plants and tag
    ``0x8825`` pointing at the same GPS sub-IFD the TIFF fixture carries, so the
    item is a metadata attachment a camera could write rather than a string.

    Returns:
        The Exif block, without the JPEG ``Exif\x00\x00`` prefix: the AVIF item form.

    """
    entries = 3
    ifd0_size = 2 + entries * 12 + 4
    make_offset = 8 + ifd0_size
    model_offset = make_offset + len(CAMERA_MARKER) + 1
    gps_ifd_offset = model_offset + len(MODEL_MARKER) + 1
    rational_offset = gps_ifd_offset + 2 + 3 * 12 + 4
    gps_payload_offset = rational_offset + 24

    ifd0 = struct.pack("<H", entries)
    ifd0 += _ifd_entry(_TAG_MAKE, _TYPE_ASCII, len(CAMERA_MARKER) + 1, make_offset)
    ifd0 += _ifd_entry(_TAG_MODEL, _TYPE_ASCII, len(MODEL_MARKER) + 1, model_offset)
    ifd0 += _ifd_entry(GPS_INFO_TAG, _TYPE_LONG, 1, gps_ifd_offset)
    ifd0 += struct.pack("<I", 0)

    return (
        b"II*\x00"
        + struct.pack("<I", 8)
        + ifd0
        + CAMERA_MARKER
        + b"\x00"
        + MODEL_MARKER
        + b"\x00"
        + _gps_ifd(rational_offset, gps_payload_offset)
        + _gps_rationals()
        + GPS_MARKER
    )


def _avif_with_exif() -> bytes:
    """Return a decodable 2x2 AVIF whose ``Exif`` item carries the GPS block.

    The pinned Pillow build encodes AVIF (measured on 13.0.0), so the payload is a
    real image: the stage reaches its inference calls and the metadata is the only
    subject. Pillow writes the ``Exif`` item first in ``mdat`` and the coded pixels
    second, which is the shape a byte-level strip has to rewrite.

    Returns:
        The crafted AVIF, 535 bytes on the pinned Pillow 13.0.0.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (16, 64, 32)).save(buffer, format="AVIF", exif=_exif_with_gps())
    return buffer.getvalue()


def _avif_without_exif() -> bytes:
    """Return the same 2x2 AVIF saved with no ``exif`` argument at all.

    This is the honesty fixture: Pillow writes no ``Exif`` item, so no arm of the
    contract may call it corrupt and no strip may cost its pixels.

    Returns:
        The clean AVIF.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (16, 64, 32)).save(buffer, format="AVIF")
    return buffer.getvalue()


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


def _boxes(data: bytes, start: int, end: int) -> list[tuple[bytes, int, int, int]]:
    """Walk the ISO-BMFF boxes one range of bytes holds.

    Args:
        data: The payload to walk.
        start: The first byte of the range.
        end: One past the last byte of the range.

    Returns:
        One ``(type, offset, size, header_size)`` tuple per box, in file order.

    """
    boxes: list[tuple[bytes, int, int, int]] = []
    position = start
    while position + 8 <= end:
        size = struct.unpack_from(">I", data, position)[0]
        kind = data[position + 4 : position + 8]
        header = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, position + 8)[0]
            header = 16
        elif size == 0:
            size = end - position
        assert size >= header, f"the {kind!r} box at {position} declares {size} bytes"
        assert position + size <= end, f"the {kind!r} box at {position} runs past its parent"
        boxes.append((kind, position, size, header))
        position += size
    assert position == end, f"the box walk ended at {position}, not at {end}"
    return boxes


def _meta_children(data: bytes) -> list[tuple[bytes, int, int, int]]:
    """Return the child boxes of the AVIF ``meta`` box, which opens with 4 flag bytes.

    Args:
        data: The AVIF payload.

    Returns:
        One ``(type, offset, size, header_size)`` tuple per meta child.

    """
    for kind, offset, size, header in _boxes(data, 0, len(data)):
        if kind == b"meta":
            return _boxes(data, offset + header + 4, offset + size)
    message = "the AVIF carries no meta box, so it cannot be a real image"
    raise AssertionError(message)


def _avif_items(data: bytes) -> dict[int, bytes]:
    """Return every item the AVIF ``iinf`` box declares, keyed by item id.

    Args:
        data: The AVIF payload.

    Returns:
        The item id mapped to its four-byte item type, e.g. ``b"Exif"``.

    """
    children = {kind: (offset, size, header) for kind, offset, size, header in _meta_children(data)}
    assert b"iinf" in children, "the AVIF meta box must carry an item-info box"
    offset, _size, header = children[b"iinf"]
    position = offset + header
    version = data[position]
    position += 4
    if version == 0:
        count = struct.unpack_from(">H", data, position)[0]
        position += 2
    else:
        count = struct.unpack_from(">I", data, position)[0]
        position += 4

    items: dict[int, bytes] = {}
    for _entry in range(count):
        entry_size = struct.unpack_from(">I", data, position)[0]
        entry_version = data[position + 8]
        item_id_size = 2 if entry_version < 3 else 4
        id_format = ">H" if item_id_size == 2 else ">I"
        item_id = struct.unpack_from(id_format, data, position + 12)[0]
        type_at = position + 12 + item_id_size + 2
        items[item_id] = data[type_at : type_at + 4]
        position += entry_size
    return items


def _avif_extents(data: bytes) -> dict[int, tuple[tuple[int, int], ...]]:
    """Return every item the AVIF ``iloc`` box locates, keyed by item id.

    Args:
        data: The AVIF payload.

    Returns:
        The item id mapped to its ``(offset, length)`` extents.

    """
    children = {kind: (offset, size, header) for kind, offset, size, header in _meta_children(data)}
    assert b"iloc" in children, "the AVIF meta box must carry an item-location box"
    offset, _size, header = children[b"iloc"]
    position = offset + header
    version = data[position]
    position += 4
    sizes = data[position]
    position += 1
    offset_size, length_size = sizes >> 4, sizes & 0xF
    bases = data[position]
    position += 1
    base_size = bases >> 4
    if version < 2:
        count = struct.unpack_from(">H", data, position)[0]
        position += 2
    else:
        count = struct.unpack_from(">I", data, position)[0]
        position += 4

    located: dict[int, tuple[tuple[int, int], ...]] = {}
    for _entry in range(count):
        if version < 2:
            item_id = struct.unpack_from(">H", data, position)[0]
            position += 2
        else:
            item_id = struct.unpack_from(">I", data, position)[0]
            position += 4
        if version in (1, 2):
            position += 2
        position += 2
        position += base_size
        extent_count = struct.unpack_from(">H", data, position)[0]
        position += 2
        rows: list[tuple[int, int]] = []
        for _extent in range(extent_count):
            extent_offset = int.from_bytes(data[position : position + offset_size], "big")
            position += offset_size
            length = int.from_bytes(data[position : position + length_size], "big")
            position += length_size
            rows.append((extent_offset, length))
        located[item_id] = tuple(rows)
    return located


def _exif_item_id(data: bytes) -> int:
    """Return the id of the one ``Exif`` item the crafted AVIF declares.

    Args:
        data: The AVIF payload.

    Returns:
        The item id Pillow assigned to the ``Exif`` item.

    """
    items = _avif_items(data)
    ids = [item_id for item_id, item_type in items.items() if item_type == b"Exif"]
    assert len(ids) == 1, f"the fixture must carry exactly one Exif item, got {items}"
    return ids[0]


def _decoded_pixels(data: bytes) -> tuple[tuple[int, int], bytes]:
    """Return one payload's dimensions and decoded pixels.

    Args:
        data: The bytes to decode.

    Returns:
        The ``(width, height)`` and the raw pixel bytes.

    """
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.size, image.tobytes()


@dataclass(frozen=True)
class _Ifd0Entry:
    """One 12-byte IFD0 entry, kept as the file stores it.

    Args:
        tag: The TIFF tag id.
        kind: The TIFF field type.
        count: The number of values the entry declares.
        field: The entry's four value bytes: an inline value or an offset.
        raw: The whole 12-byte entry, so the pin can compare the input's own bytes.

    """

    tag: int
    kind: int
    count: int
    field: bytes
    raw: bytes


def _ifd0_entries(data: bytes) -> tuple[str, list[_Ifd0Entry]]:
    """Return one TIFF's IFD0 entries in the order the file stores them.

    Args:
        data: The TIFF payload to re-parse.

    Returns:
        The struct byte-order character the header declares, and the entry list.

    """
    order = "<" if data[:2] == b"II" else ">"
    offset = struct.unpack(order + "I", data[4:8])[0]
    count = struct.unpack(order + "H", data[offset : offset + 2])[0]
    entries: list[_Ifd0Entry] = []
    for index in range(count):
        position = offset + 2 + index * _TIFF_ENTRY_BYTES
        raw = data[position : position + _TIFF_ENTRY_BYTES]
        tag, kind, value_count = struct.unpack(order + "HHI", raw[:8])
        entries.append(_Ifd0Entry(tag=tag, kind=kind, count=value_count, field=raw[8:12], raw=raw))
    return order, entries


def _inline_integer(entry: _Ifd0Entry, order: str) -> int:
    """Return the integer one IFD0 entry holds inline.

    Args:
        entry: The entry, whose value must fit the four value bytes.
        order: The struct byte-order character the file declares.

    Returns:
        The value the entry's four value bytes hold.

    """
    code = _INLINE_INTEGER_CODES.get(entry.kind)
    assert code is not None, (
        f"tag {entry.tag:#06x} must hold an inline integer, got field type {entry.kind}"
    )
    value = struct.unpack(order + code, entry.field[: struct.calcsize(code)])[0]
    assert isinstance(value, int), f"tag {entry.tag:#06x} must hold an integer value"
    return value


def _located_strip(data: bytes, order: str, entries: list[_Ifd0Entry]) -> bytes:
    """Return the strip payload one TIFF's IFD0 offset and byte count locate.

    Args:
        data: The TIFF payload the offset indexes in, stripped or not.
        order: The struct byte-order character the file declares.
        entries: The payload's IFD0 entries.

    Returns:
        The strip bytes a decoder reads, so two files can be compared by payload.

    """
    by_tag = {entry.tag: entry for entry in entries}
    offset = _inline_integer(by_tag[_TAG_STRIP_OFFSETS], order)
    length = _inline_integer(by_tag[_TAG_STRIP_BYTE_COUNTS], order)
    return data[offset : offset + length]


@dataclass
class _RecordingDecoder:
    """The decode seam that records the bytes it is handed, so the guard order shows.

    Args:
        size: The header dimensions ``measure`` answers.
        measured: Every payload ``measure`` was given, in call order.
        decoded: Every payload ``decode`` was given, in call order.

    """

    size: tuple[int, int]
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


def _detection() -> FaceDetection:
    """Return one detected face, so the stage also reaches its embed call.

    Returns:
        A detection well above the fixture detector floor.

    """
    return FaceDetection(box=BoundingBox(x=0.0, y=0.0, width=10.0, height=10.0), score=0.9)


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


def _assert_markers_present(data: bytes, markers: tuple[bytes, ...], *, subject: str) -> None:
    """Assert one payload carries every ASCII marker the fixture plants.

    Args:
        data: The crafted payload, before any strip.
        markers: The planted ASCII payloads the pin measures.
        subject: The fixture the bytes came from.

    """
    for marker in markers:
        assert marker in data, (
            f"{subject} must carry the planted marker {marker!r}, or the pin measures nothing"
        )


def _assert_no_markers(data: bytes, markers: tuple[bytes, ...], *, subject: str) -> None:
    """Assert one payload carries none of the ASCII markers the fixture plants.

    Args:
        data: The bytes that would reach a derivative or the engine.
        markers: The planted ASCII payloads that must be gone.
        subject: The seam the bytes were read from, so a failure names where the
            leak was observed.

    """
    for marker in markers:
        assert marker not in data, f"{subject} must not carry the planted marker {marker!r}"


def _assert_tiff_is_stripped(data: bytes, *, subject: str) -> None:
    """Assert one TIFF carries no GPS IFD, no Exif IFD, no XMP packet and no marker.

    The pointers are the structural claim, not the marker scan: a payload that only
    zeroes the ASCII values still carries the GPS IFD and its latitude rationals,
    so Pillow can still read the coordinates out of it.

    Args:
        data: The bytes that would reach a derivative or the engine.
        subject: The seam the bytes were read from.

    """
    _assert_no_markers(data, _TIFF_MARKERS, subject=subject)
    with Image.open(io.BytesIO(data)) as image:
        exif = image.getexif()
        for tag, name in (
            (GPS_INFO_TAG, "GPS IFD"),
            (EXIF_INFO_TAG, "Exif IFD"),
            (XMP_TAG, "XMP"),
        ):
            assert tag not in exif, (
                f"{subject} must not carry the {name} tag 0x{tag:04x}, got {exif.get(tag)!r}"
            )
        for tag, name in ((GPS_INFO_TAG, "GPS"), (EXIF_INFO_TAG, "Exif")):
            sub_ifd = exif.get_ifd(tag)
            assert sub_ifd == {}, f"{subject} must not carry a {name} sub-IFD, got {sub_ifd!r}"


def _assert_avif_has_no_exif_item(data: bytes, *, exif_id: int, subject: str) -> None:
    """Assert one AVIF declares no ``Exif`` item and locates none of its bytes.

    Args:
        data: The bytes that would reach a derivative or the engine.
        exif_id: The item id the crafted input gave its ``Exif`` item.
        subject: The seam the bytes were read from.

    """
    _assert_no_markers(data, _AVIF_MARKERS, subject=subject)
    items = _avif_items(data)
    assert b"Exif" not in items.values(), f"{subject} must declare no Exif item, got {items}"
    assert exif_id not in items, (
        f"{subject} must not declare the removed Exif item {exif_id}, got {items}"
    )
    extents = _avif_extents(data)
    assert exif_id not in extents, (
        f"{subject} must not locate the removed Exif item {exif_id}, got {extents}"
    )


def _assert_same_pixels(raw: bytes, stripped: bytes, *, subject: str) -> None:
    """Assert one stripped payload decodes to the same dimensions and pixels.

    Args:
        raw: The input payload.
        stripped: The working copy the strip answered.
        subject: The seam the bytes were read from.

    """
    before = _decoded_pixels(raw)
    after = _decoded_pixels(stripped)
    assert after[0] == before[0], f"{subject} must keep the {before[0]} dimensions, got {after[0]}"
    assert after[1] == before[1], f"{subject} must keep the pixels the input decoded to"


class TestATiffIsStrippedNotRefused:
    """U10 — a TIFF's GPS, Exif and XMP blocks are removed byte-level, never leaked.

    Decision `t_bfb598e5` supports TIFF rather than refusing it: the webapp accepts
    camera RAW as `image/tiff`, the face pipeline reads the original object, and
    Pillow 13 decodes it. The refusal is therefore a failing arm here — the strip
    is the requirement — and the working copy is measured by re-parsing its IFDs,
    by the ASCII markers the blocks carry, and by the pixels it still decodes to.
    """

    def test_the_working_copy_a_tiff_becomes_carries_no_metadata(self) -> None:
        """A stripped TIFF keeps its pixels and loses its GPS, Exif and XMP blocks."""
        raw = _tiff_with_metadata()
        _assert_markers_present(raw, _TIFF_MARKERS, subject="the crafted TIFF")
        assert struct.pack("<H", GPS_INFO_TAG) in raw, "the fixture must carry tag 0x8825"
        assert struct.pack("<H", EXIF_INFO_TAG) in raw, "the fixture must carry tag 0x8769"

        try:
            decoded = decode_image(raw)
        except MediaRefused as refusal:
            pytest.fail(
                "a TIFF must be stripped, not refused; the payload still carries "
                f"{GPS_MARKER!r}, {MAKERNOTE_MARKER!r} and {XMP_MARKER!r} and the strip "
                f"returned it unchanged ({refusal.code.value}: {refusal.reason})"
            )
        else:
            assert decoded.format is MediaFormat.tiff, (
                f"the bytes decide the container, got {decoded.format!r}"
            )
            _assert_tiff_is_stripped(decoded.data, subject="the TIFF working copy")
            _assert_same_pixels(raw, decoded.data, subject="the TIFF working copy")
            assert len(decoded.data) < len(raw), (
                "the strip must remove the metadata blocks, so the working copy is shorter; "
                f"got {len(decoded.data)} bytes from {len(raw)}"
            )

    def test_the_decoder_is_only_handed_the_stripped_tiff(self) -> None:
        """The pixels are decoded from the stripped copy, never from the original."""
        raw = _tiff_with_metadata()
        decoder = _RecordingDecoder(size=_decoded_pixels(raw)[0])

        decoded = decode_image(raw, decoder=decoder)

        assert len(decoder.decoded) == 1, "the pixel decode runs exactly once"
        _assert_tiff_is_stripped(decoder.decoded[0], subject="the bytes the decoder decoded")
        assert decoded.data == decoder.decoded[0], (
            "the working copy the stage reads must be the bytes that were decoded"
        )


class TestAnAvifIsStrippedNotRefused:
    """U11 — an AVIF's ``Exif`` item is removed from the ``meta`` box, never leaked.

    The item is judged structurally: the `iinf` entry of type ``Exif`` and its
    `iloc` extent must be absent from the written bytes, which no marker scan can
    prove on its own. The coded pixels are a separate item, so a correct strip
    leaves them byte-identical and decodes to the same frame.
    """

    def test_the_working_copy_an_avif_becomes_declares_no_exif_item(self) -> None:
        """A stripped AVIF keeps its pixels and loses the Exif item and its extent."""
        raw = _avif_with_exif()
        _assert_markers_present(raw, _AVIF_MARKERS, subject="the crafted AVIF")
        exif_id = _exif_item_id(raw)
        assert exif_id in _avif_extents(raw), "the fixture must locate the Exif item"

        try:
            decoded = decode_image(raw)
        except MediaRefused as refusal:
            pytest.fail(
                "an AVIF must be stripped, not refused; the payload still carries the "
                f"Exif item {exif_id} with {GPS_MARKER!r} and the strip returned it "
                f"unchanged ({refusal.code.value}: {refusal.reason})"
            )
        else:
            assert decoded.format is MediaFormat.avif, (
                f"the bytes decide the container, got {decoded.format!r}"
            )
            _assert_avif_has_no_exif_item(
                decoded.data, exif_id=exif_id, subject="the AVIF working copy"
            )
            _assert_same_pixels(raw, decoded.data, subject="the AVIF working copy")
            assert len(decoded.data) < len(raw), (
                "the strip must remove the Exif item, so the working copy is shorter; "
                f"got {len(decoded.data)} bytes from {len(raw)}"
            )


class TestTheStageHandsTheEngineAStrippedPayload:
    """U10-U11 at the stage seam — no metadata reaches the detector or the embedder.

    `detect_and_embed` is where a leak becomes an inference input, so each payload
    is driven through the real stage wiring and the bytes the engine received are
    re-parsed. A refusal is a failure: the decision says these two containers are
    supported, and the stage must reach its detection and embedding calls.
    """

    async def test_the_engine_receives_a_tiff_without_its_metadata(self) -> None:
        """Neither the detector nor the embedder sees the TIFF's GPS, Exif or XMP."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)
        raw = _tiff_with_metadata()

        try:
            results = await _run_stage(engine, raw, logger=logger, model_set=model_set)
        except MediaRefused as refusal:
            pytest.fail(
                "the stage must strip a TIFF, not refuse it; the payload still carries "
                f"{GPS_MARKER!r}, {MAKERNOTE_MARKER!r} and {XMP_MARKER!r} "
                f"({refusal.code.value}: {refusal.reason})"
            )
        else:
            assert len(results) == 1, "the scripted face must survive the detector floor"
            assert len(engine.detect_calls) == 1, "one detection call per image"
            _assert_tiff_is_stripped(engine.detect_calls[0], subject="the bytes detect received")
            assert len(engine.embed_calls) == 1, "one embedding call per image"
            _assert_tiff_is_stripped(
                engine.embed_calls[0], subject="the bytes embed_batch received"
            )

    async def test_the_engine_receives_an_avif_without_its_exif_item(self) -> None:
        """Neither the detector nor the embedder sees the AVIF's Exif item."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)
        raw = _avif_with_exif()
        exif_id = _exif_item_id(raw)

        try:
            results = await _run_stage(engine, raw, logger=logger, model_set=model_set)
        except MediaRefused as refusal:
            pytest.fail(
                "the stage must strip an AVIF, not refuse it; the payload still carries "
                f"the Exif item {exif_id} with {GPS_MARKER!r} "
                f"({refusal.code.value}: {refusal.reason})"
            )
        else:
            assert len(results) == 1, "the scripted face must survive the detector floor"
            assert len(engine.detect_calls) == 1, "one detection call per image"
            _assert_avif_has_no_exif_item(
                engine.detect_calls[0], exif_id=exif_id, subject="the bytes detect received"
            )
            assert len(engine.embed_calls) == 1, "one embedding call per image"
            _assert_avif_has_no_exif_item(
                engine.embed_calls[0], exif_id=exif_id, subject="the bytes embed_batch received"
            )


class TestTheStripDoesNotReEncodeThePixels:
    """U10-U11 pin 5 — the strip is a removal, never a `Pillow.save()` re-encode.

    ADR-0018 §Alternatives bars re-encoding the pixels: it needs a full decode
    before the strip and it destroys the digest the report and the storage key are
    built on. The parametrized pair therefore requires the working copy to be
    **shorter** than the input and to decode to the same pixels. That pair alone
    does not bar a *lossless* re-encode — the crafted TIFF shrinks to 126 bytes
    either way — so the TIFF also carries the IFD0 pin below, which a
    `Pillow.save()` cannot pass.
    """

    @pytest.mark.parametrize(
        ("builder", "subject"),
        [(_tiff_with_metadata, "TIFF"), (_avif_with_exif, "AVIF")],
        ids=["tiff", "avif"],
    )
    def test_the_strip_shrinks_the_payload_and_keeps_the_pixels(
        self, builder: Callable[[], bytes], subject: str
    ) -> None:
        """Removing metadata must shorten the payload without costing a pixel."""
        raw = builder()
        stripped = strip_exif(raw)

        assert len(stripped) < len(raw), (
            f"the {subject} strip must remove bytes, got {len(stripped)} from {len(raw)}"
        )
        _assert_same_pixels(raw, stripped, subject=f"the stripped {subject}")

    def test_a_tiff_strip_keeps_every_surviving_ifd0_entry_byte_for_byte(self) -> None:
        """A byte-level TIFF strip re-serialises IFD0; a `Pillow.save()` rewrites it.

        The pair above cannot tell the two apart on this fixture:
        ``Image.frombytes("L", (2, 2), _PIXELS).save(format="TIFF")`` also answers
        126 bytes from 362 with the same four pixels, yet it drops tag ``0x0115``,
        retypes four entries and adds the Predictor tag ``0x011C``. The tag order
        and the surviving entry bytes are the discriminator (ADR-0018
        §Alternatives, ADR-0020).
        """
        raw = _tiff_with_metadata()
        working = strip_exif(raw)

        source_order, source = _ifd0_entries(raw)
        target_order, target = _ifd0_entries(working)
        source_tags = [entry.tag for entry in source]
        for tag in sorted(_TIFF_DROPPED_TAGS):
            assert tag in source_tags, (
                f"the crafted TIFF must carry tag {tag:#06x}, or the pin measures nothing"
            )

        expected = [tag for tag in source_tags if tag not in _TIFF_DROPPED_TAGS]
        assert [entry.tag for entry in target] == expected, (
            "a byte-level strip keeps the input's IFD0 order and adds no tag, a re-encode "
            f"rewrites it; expected {[f'{tag:#06x}' for tag in expected]}, got "
            f"{[f'{entry.tag:#06x}' for entry in target]}"
        )

        source_by_tag = {entry.tag: entry for entry in source}
        for entry in target:
            original = source_by_tag[entry.tag]
            assert (entry.kind, entry.count) == (original.kind, original.count), (
                f"tag {entry.tag:#06x} must keep the input's field type and value count, "
                f"expected {(original.kind, original.count)}, got {(entry.kind, entry.count)}"
            )
            if entry.tag in _TIFF_RELOCATED_TAGS:
                # The rebuild moves the payload, so its offset must change; the pixel
                # run asserted below proves the entry still names the input's bytes.
                continue
            assert entry.raw == original.raw, (
                f"the surviving {entry.tag:#06x} entry must be the input's own twelve "
                f"bytes, expected {original.raw.hex()}, got {entry.raw.hex()}"
            )

        before = _located_strip(raw, source_order, source)
        after = _located_strip(working, target_order, target)
        assert before == _PIXELS, f"the crafted TIFF must locate its four pixels, got {before!r}"
        assert after == before, (
            "the relocated strip must still name the input's own pixel bytes, a re-encode "
            f"rewrites them; expected {before!r}, got {after!r}"
        )


class TestATiffOrAvifWithoutMetadataIsNeverCorrupt:
    """U12 — a clean TIFF or AVIF is decoded, never refused and never damaged.

    `corrupt_image` means unreadable bytes, and `unsupported_format` is an
    upload-guard gap. A container that never carried metadata is neither: it is an
    ordinary upload, so the only accepted answer is a working copy whose pixels are
    the ones the input decoded to and which is never larger than the input.
    """

    @pytest.mark.parametrize(
        ("builder", "expected"),
        [(_tiff_without_metadata, MediaFormat.tiff), (_avif_without_exif, MediaFormat.avif)],
        ids=["tiff", "avif"],
    )
    def test_a_clean_container_is_decoded_and_keeps_its_pixels(
        self, builder: Callable[[], bytes], expected: MediaFormat
    ) -> None:
        """A payload with no metadata decodes to the same image, not a refusal."""
        raw = builder()
        _assert_no_markers(raw, _TIFF_MARKERS + _AVIF_MARKERS, subject="the clean fixture")

        try:
            decoded = decode_image(raw)
        except MediaRefused as refusal:
            pytest.fail(
                f"a clean {expected.value} upload must be decoded, not refused "
                f"({refusal.code.value}: {refusal.reason})"
            )
        else:
            assert decoded.format is expected, (
                f"the bytes decide the container, got {decoded.format!r}"
            )
            _assert_same_pixels(
                raw, decoded.data, subject=f"the clean {expected.value} working copy"
            )
            assert len(decoded.data) <= len(raw), (
                f"a strip must never grow the payload, got {len(decoded.data)} from {len(raw)}"
            )


class TestTheHeifContainersKeepTheirRefusal:
    """U12 — HEIC/HEIF alone keep `unsupported_format`, with the exact recorded reason.

    ADR-0016 D6 records the live arm: the pinned Pillow build cannot decode HEIC or
    HEIF, so such an upload is an allow-list gap, not corrupt bytes. This pin keeps
    the refusal from vanishing out of the set when TIFF and AVIF gain their strips.
    """

    @pytest.mark.parametrize(
        ("brand", "expected"),
        [(b"heic", MediaFormat.heic), (b"mif1", MediaFormat.heif)],
        ids=["heic", "heif"],
    )
    def test_a_heif_payload_is_refused_as_an_unstrippable_container(
        self, brand: bytes, expected: MediaFormat
    ) -> None:
        """The refusal is terminal and its reason is the one ADR-0016 D6 records."""
        payload = _isobmff(brand)

        with pytest.raises(MediaRefused) as refusal:
            decode_image(payload)

        assert refusal.value.code is ErrorCode.unsupported_format, (
            f"a contract-legal {expected.value} upload is an upload guard gap, got "
            f"{refusal.value.code.value}"
        )
        assert refusal.value.reason == UNSTRIPPABLE_REASON, (
            f"the {expected.value} refusal must keep the recorded reason, got "
            f"{refusal.value.reason!r}"
        )
        assert refusal.value.retryable is False
