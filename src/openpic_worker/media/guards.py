"""The untrusted-media guards: sniff the container, cap the work, strip the metadata.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes before
decode, cap decoded pixels and bytes, strip EXIF before any derivative is written,
never ``pickle``, never ``eval``, never ``subprocess`` with ``shell=True``") and
§8.1 (the refusal taxonomy), `docs/API Contract.md` §5.1.1 (the container
allow-list and ``maxFileBytes``), plus ADR-0018 D3-D5 (the guard order, the refusal
codes and the caps as security constants) and ADR-0020 D2 (a TIFF and an AVIF are
rewritten byte-level, never re-encoded).

The module is deliberately pure: it reads bytes and returns a verdict. The one place
they become an image is `openpic_worker.media.decode`, so no arm can decode without
these bounds applied first.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import StrEnum

from openpic_worker.contracts.errors import ErrorCode

__all__ = [
    "DEFAULT_MEDIA_LIMITS",
    "MediaFormat",
    "MediaLimits",
    "MediaRefused",
    "enforce_limits",
    "sniff_magic",
    "strip_exif",
]

#: The PNG signature: the eight bytes every decoder identifies first.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: The shortest ISO-BMFF prefix that carries an ``ftyp`` box and its brand.
_SNIFF_MIN_BYTES = 12

#: The byte offsets of the ISO-BMFF box type and the brand that follows it.
_FTYP_OFFSET = 4
_BRAND_OFFSET = 8

#: The contract's `maxFileBytes` for an original (`docs/API Contract.md` §5.1.1).
CONTRACT_MAX_FILE_BYTES = 104_857_600

#: The JPEG start-of-image marker, which opens every JPEG file.
_JPEG_SOI = b"\xff\xd8"

#: The bytes of a JPEG segment's big-endian length field, which for some tools
#: also counts its own two bytes, so a segment shorter than this is malformed.
_SEGMENT_LENGTH_BYTES = 2

#: The JPEG marker bytes this stripper walks: APP1 carries Exif, SOS opens the scan.
_MARKER_PREFIX = 0xFF
_MARKER_APP1 = 0xE1
_MARKER_SOS = 0xDA
_MARKER_EOI = 0xD9
_STANDALONE_MARKERS = frozenset({0xD8, 0xD9, 0x01, *range(0xD0, 0xD8)})

#: The Exif identifier an APP1 segment's payload opens with.
_EXIF_IDENTIFIER = b"Exif\x00\x00"

#: The PNG chunks that carry metadata, never pixels (ADR-0018 D3).
_PNG_METADATA_CHUNKS = frozenset({b"eXIf", b"tEXt", b"zTXt", b"iTXt"})

#: The WebP chunk codes that carry metadata, never pixels (WebP container spec).
_WEBP_METADATA_CHUNKS = frozenset({b"EXIF", b"XMP "})

#: The WebP ``VP8X`` chunk code and the flag bits that announce the metadata chunks.
_WEBP_VP8X = b"VP8X"
_WEBP_EXIF_FLAG = 0x08
_WEBP_XMP_FLAG = 0x04

#: The TIFF header width: the byte-order mark, the magic and the IFD0 offset.
_TIFF_HEADER_BYTES = 8

#: One TIFF IFD entry is 12 bytes: tag, field type, value count, four value bytes.
_TIFF_ENTRY_BYTES = 12

#: The largest value a TIFF entry field holds inline; a longer value lives elsewhere.
_TIFF_INLINE_BYTES = 4

#: The TIFF field type widths in bytes, for the types a real file may carry.
_TIFF_TYPE_SIZES = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
    13: 4,
    16: 8,
    17: 8,
    18: 8,
}

#: The TIFF integer field types the strip offsets and counts use, and their struct codes.
_TIFF_INTEGER_CODES = {3: "H", 4: "I", 16: "Q"}

#: The TIFF metadata tags the strip drops whole (ADR-0020 D2). Dropping the pointer
#: tags drops the sub-IFDs they point at, so a MakerNote is removed, never parsed.
_TIFF_METADATA_TAGS = frozenset(
    {
        0x010E,  # ImageDescription
        0x010F,  # Make
        0x0110,  # Model
        0x0131,  # Software
        0x0132,  # DateTime
        0x013B,  # Artist
        0x02BC,  # XMP packet
        0x8298,  # Copyright
        0x830E,  # GeoTIFF ModelPixelScale
        0x83BB,  # IPTC
        0x8482,  # GeoTIFF ModelTiepoint
        0x8649,  # Photoshop
        0x8769,  # Exif sub-IFD
        0x8825,  # GPS sub-IFD
        0x927C,  # MakerNote
        0xA005,  # Interoperability sub-IFD
    }
)

#: The TIFF data-offset tags the rebuild relocates, each mapped to its byte-count tag.
_TIFF_DATA_TAGS = {0x0111: 0x0117, 0x0144: 0x0145, 0x0201: 0x0202}

#: The ISO-BMFF ``meta`` box's four version/flag bytes before its first child.
_FULL_BOX_BYTES = 4

#: An ISO-BMFF box header, and the wider one a 64-bit size field uses.
_BOX_HEADER_BYTES = 8
_BOX_LARGE_HEADER_BYTES = 16

#: The shortest ``infe`` entry: header, version/flags, id, protection and item type.
_INFE_MIN_BYTES = 16

#: The ``infe`` version that carries a 4-byte item id, and the ``iloc`` version that
#: carries 4-byte item ids and an item count.
_INFE_WIDE_ID_VERSION = 3
_ILOC_WIDE_VERSION = 2

#: The ISO-BMFF item types that carry metadata, never pixels (ADR-0020 D2).
_BMFF_METADATA_ITEMS = frozenset({b"Exif", b"XMP "})


class MediaFormat(StrEnum):
    """The supported containers, as sniffed from the bytes (contract §5.1.1)."""

    png = "png"
    jpeg = "jpeg"
    webp = "webp"
    tiff = "tiff"
    avif = "avif"
    heic = "heic"
    heif = "heif"


#: The ISO-BMFF brands the contract allow-lists, mapped to their sniffed format.
_ISO_BMFF_BRANDS: dict[bytes, MediaFormat] = {
    b"avif": MediaFormat.avif,
    b"avis": MediaFormat.avif,
    b"heic": MediaFormat.heic,
    b"heix": MediaFormat.heic,
    b"hevc": MediaFormat.heic,
    b"hevx": MediaFormat.heic,
    b"mif1": MediaFormat.heif,
    b"msf1": MediaFormat.heif,
}


@dataclass(frozen=True, slots=True)
class MediaLimits:
    """The caps every payload is measured against (ADR-0018 D5)."""

    max_bytes: int
    max_pixels: int

    def __post_init__(self) -> None:
        """Refuse a non-positive cap, so ``0`` cannot spell "no limit".

        Raises:
            ValueError: When either cap is zero or negative.

        """
        if self.max_bytes <= 0 or self.max_pixels <= 0:
            message = "a media cap must be positive: 0 is not the spelling of no limit"
            raise ValueError(message)


#: The shipped caps: the contract maximum, and a pixel bound below a 12000x12000 header.
DEFAULT_MEDIA_LIMITS = MediaLimits(
    max_bytes=CONTRACT_MAX_FILE_BYTES,
    max_pixels=50_000_000,
)


class MediaRefused(Exception):
    """One untrusted-media refusal: the taxonomy code, the one-line reason, the container."""

    def __init__(self, code: ErrorCode, reason: str, *, format: MediaFormat | None = None) -> None:
        """Name the taxonomy member and why the payload was refused.

        Args:
            code: The §8.1 taxonomy member the refusal maps to.
            reason: A one-line explanation, naming the breached cap when there is one.
            format: The container ``sniff_magic`` identified, or ``None`` when it
                identified none, so a caller can tell an unknown container from an
                allow-listed one.

        """
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.format = format

    @property
    def retryable(self) -> bool:
        """Return the taxonomy's retryable flag for this refusal.

        Returns:
            ``True`` for the transient codes, ``False`` for a terminal refusal.

        """
        return self.code.retryable is True


def sniff_magic(data: bytes) -> MediaFormat | None:
    """Return the container the bytes are, or ``None`` when it is not allow-listed.

    The bytes decide, never a file name or a declared MIME type, so a PNG renamed
    ``.jpg`` is still decoded as a PNG (contract §5.1).

    Args:
        data: The untrusted payload.

    Returns:
        The sniffed format, or ``None`` for an unknown container or an empty payload.

    """
    if data.startswith(PNG_SIGNATURE):
        return MediaFormat.png
    if data.startswith(b"\xff\xd8\xff"):
        return MediaFormat.jpeg
    if len(data) >= _SNIFF_MIN_BYTES and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return MediaFormat.webp
    if data.startswith(b"II*\x00") or data.startswith(b"MM\x00*"):
        return MediaFormat.tiff
    if len(data) >= _SNIFF_MIN_BYTES and data[_FTYP_OFFSET:_BRAND_OFFSET] == b"ftyp":
        return _ISO_BMFF_BRANDS.get(data[_BRAND_OFFSET:_SNIFF_MIN_BYTES])
    return None


def enforce_limits(
    raw: bytes,
    decoded_pixels: int,
    *,
    limits: MediaLimits = DEFAULT_MEDIA_LIMITS,
) -> None:
    """Refuse a payload over the byte cap or over the decoded-pixel cap.

    Both caps are inclusive, so an upload at the documented maximum passes.

    Args:
        raw: The untrusted payload.
        decoded_pixels: The pixel count the header declared, or ``0`` before a header
            was measured.
        limits: The caps to apply.

    Raises:
        MediaRefused: With ``corrupt_image``, naming the breached cap in its reason.

    """
    if len(raw) > limits.max_bytes:
        reason = f"the payload is {len(raw)} bytes, over the {limits.max_bytes}-byte cap"
        raise MediaRefused(ErrorCode.corrupt_image, reason)
    if decoded_pixels > limits.max_pixels:
        reason = (
            f"the image declares {decoded_pixels} pixels, over the {limits.max_pixels}-pixel cap"
        )
        raise MediaRefused(ErrorCode.corrupt_image, reason)


def strip_exif(raw: bytes) -> bytes:
    """Remove a container's metadata blocks without re-encoding a single pixel.

    A JPEG loses its APP1 Exif segment, a PNG its ``eXIf``/text chunks, a WebP its
    ``EXIF``/``XMP `` chunks, a TIFF its metadata IFD entries (the GPS, Exif,
    Interoperability and GeoTIFF blocks they point at are dropped whole, never
    parsed) and an AVIF its ``Exif``/``XMP `` items with their ``mdat`` payload.
    Every strip is a byte rewrite: the pixels decode identically and the working
    copy is never larger than the input (ADR-0020 D2; ADR-0018 §Alternatives
    rejects an encode).

    The residual is deliberate: a MakerNote or XMP packet is dropped as opaque
    bytes, never inspected, so a nested payload inside it is gone rather than
    sanitised; a TIFF whose pixel data is not located by a strip, tile or
    JPEG-interchange tag, and an AVIF whose indexed item data lives outside
    ``mdat``, are returned unchanged because relocating them is not safe. HEIC and
    HEIF are refused by `decode_image` before this function is reached.

    Args:
        raw: The untrusted payload.

    Returns:
        The stripped payload; an idempotent result, and the input when it carries no
        metadata this module can remove.

    """
    if raw.startswith(PNG_SIGNATURE):
        return _strip_png(raw)
    if raw.startswith(_JPEG_SOI):
        return _strip_jpeg(raw)
    if len(raw) >= _SNIFF_MIN_BYTES and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return _strip_webp(raw)
    if raw.startswith(b"II*\x00") or raw.startswith(b"MM\x00*"):
        return _strip_tiff(raw)
    if len(raw) >= _SNIFF_MIN_BYTES and sniff_magic(raw) is MediaFormat.avif:
        return _strip_avif(raw)
    return raw


def _strip_png(raw: bytes) -> bytes:
    """Drop the PNG metadata chunks and keep every image chunk byte-identical.

    Args:
        raw: A PNG payload.

    Returns:
        The stripped PNG; the input unchanged when its chunk walk is malformed, so a
        corrupt body still reaches the decoder and is refused there.

    """
    out = bytearray(PNG_SIGNATURE)
    position = len(PNG_SIGNATURE)
    while position < len(raw):
        if position + 8 > len(raw):
            return raw
        length = struct.unpack(">I", raw[position : position + 4])[0]
        end = position + 12 + length
        if end > len(raw):
            return raw
        kind = raw[position + 4 : position + 8]
        if kind not in _PNG_METADATA_CHUNKS:
            out += raw[position:end]
        position = end
    return bytes(out)


def _strip_jpeg(raw: bytes) -> bytes:
    """Drop the JPEG APP1 Exif segment and keep every other segment untouched.

    Args:
        raw: A JPEG payload.

    Returns:
        The stripped JPEG; the input unchanged when its segment walk is malformed.

    """
    out = bytearray(raw[:2])
    position = len(_JPEG_SOI)
    while position < len(raw):
        if position + len(_JPEG_SOI) > len(raw) or raw[position] != _MARKER_PREFIX:
            return raw
        marker = raw[position + 1]
        if marker in _STANDALONE_MARKERS:
            out += raw[position : position + 2]
            position += 2
            continue
        if marker == _MARKER_SOS:
            out += raw[position:]
            return bytes(out)
        if position + _SEGMENT_LENGTH_BYTES > len(raw):
            return raw
        length = struct.unpack(
            ">H", raw[position + _SEGMENT_LENGTH_BYTES : position + 2 * _SEGMENT_LENGTH_BYTES]
        )[0]
        end = position + _SEGMENT_LENGTH_BYTES + length
        if length < _SEGMENT_LENGTH_BYTES or end > len(raw):
            return raw
        segment = raw[position:end]
        is_exif = marker == _MARKER_APP1 and segment[4:].startswith(_EXIF_IDENTIFIER)
        if not is_exif:
            out += segment
        position = end
    return bytes(out)


def _strip_webp(raw: bytes) -> bytes:
    """Drop the WebP ``EXIF``/``XMP `` chunks and clear their ``VP8X`` flag bits.

    This is a RIFF chunk rewrite, never a re-encode: every other byte survives, so
    the pixels and the image are unchanged (ADR-0018 rejects re-encoding the pixels
    to drop metadata).

    Args:
        raw: A RIFF/WEBP payload.

    Returns:
        The stripped WebP; the input unchanged when its RIFF walk is malformed, so a
        corrupt body still reaches the decoder and is refused there.

    """
    out = bytearray(raw[:12])
    position = len(out)
    while position < len(raw):
        if position + 8 > len(raw):
            return raw
        length = struct.unpack("<I", raw[position + 4 : position + 8])[0]
        end = position + 8 + length + length % 2
        if end > len(raw):
            return raw
        kind = raw[position : position + 4]
        chunk = bytearray(raw[position:end])
        if kind == _WEBP_VP8X and length >= 1:
            chunk[8] &= ~(_WEBP_EXIF_FLAG | _WEBP_XMP_FLAG)
        if kind not in _WEBP_METADATA_CHUNKS:
            out += chunk
        position = end
    struct.pack_into("<I", out, 4, len(out) - 8)
    return bytes(out)


class _MalformedContainerError(Exception):
    """A container walk could not continue, so the strip returns the input unchanged."""


def _strip_tiff(raw: bytes) -> bytes:
    """Rebuild a TIFF from its IFD0 image entries, dropping every metadata entry.

    The new file keeps the byte order, the inline image entries and their
    out-of-line values, and relocates the strip, tile or JPEG-interchange payload
    so every offset stays valid. Metadata sub-IFDs are never copied, so the GPS
    block, the Exif block and its MakerNote are dropped whole (ADR-0020 D2).

    Args:
        raw: A TIFF payload.

    Returns:
        The stripped TIFF; the input unchanged when it carries no metadata tag the
        strip removes, or when its pixel location cannot be relocated safely.

    """
    try:
        return _rewrite_tiff(raw)
    except _MalformedContainerError:
        return raw


def _rewrite_tiff(raw: bytes) -> bytes:
    """Rewrite one TIFF, or return ``raw`` when there is nothing to drop.

    Args:
        raw: A TIFF payload.

    Returns:
        The rewritten TIFF, or the input when its IFD0 carries no metadata tag.

    Raises:
        _MalformedContainerError: When the header, an IFD entry or a value offset
            does not fit the payload.

    """
    order = _tiff_byte_order(raw)
    ifd_offset = struct.unpack(order + "I", raw[4:_TIFF_HEADER_BYTES])[0]
    if ifd_offset + 2 > len(raw):
        raise _MalformedContainerError
    count = struct.unpack(order + "H", raw[ifd_offset : ifd_offset + 2])[0]
    entries = _tiff_entries(raw, order, ifd_offset, count)
    kept = [entry for entry in entries if entry[0] not in _TIFF_METADATA_TAGS]
    if len(kept) == len(entries):
        return raw
    by_tag = {tag: (kind, value_count, field) for tag, kind, value_count, field in entries}
    slots, pixels_start = _tiff_slots(kept)
    relocated, pixels = _tiff_relocate(raw, order, by_tag, pixels_start)
    if not relocated:
        return raw
    auxiliaries = _tiff_auxiliaries(raw, order, kept, slots, relocated)
    table = _tiff_table(order, kept, slots, relocated)

    out = bytearray(raw[:4] + struct.pack(order + "I", _TIFF_HEADER_BYTES))
    out += struct.pack(order + "H", len(kept)) + table + struct.pack(order + "I", 0)
    out += auxiliaries
    out += pixels
    return bytes(out)


def _tiff_slots(kept: list[tuple[int, int, int, bytes]]) -> tuple[dict[int, int], int]:
    """Allocate the new offset of every out-of-line value in the rebuilt IFD0.

    Args:
        kept: The IFD0 entries that survive the strip.

    Returns:
        The slot offset per tag, and where the relocated pixel payload starts.

    """
    slots: dict[int, int] = {}
    cursor = _TIFF_HEADER_BYTES + 2 + len(kept) * _TIFF_ENTRY_BYTES + 4
    for tag, kind, value_count, _field in kept:
        size = _TIFF_TYPE_SIZES[kind] * value_count
        if size > _TIFF_INLINE_BYTES:
            slots[tag] = cursor
            cursor += size
    return slots, cursor


def _tiff_relocate(
    raw: bytes, order: str, by_tag: dict[int, tuple[int, int, bytes]], pixels_start: int
) -> tuple[dict[int, list[int]], bytearray]:
    """Read every strip, tile or JPEG payload and assign it a new offset.

    Args:
        raw: The TIFF payload.
        order: The struct byte-order character.
        by_tag: Each IFD0 entry keyed by its tag.
        pixels_start: Where the relocated payload starts in the output.

    Returns:
        The new offsets per data tag, and the concatenated payload bytes.

    Raises:
        _MalformedContainerError: When a data tag has no matching byte count, or a
            payload runs past the input.

    """
    relocated: dict[int, list[int]] = {}
    pixels = bytearray()
    for tag, byte_counts_tag in _TIFF_DATA_TAGS.items():
        entry = by_tag.get(tag)
        if entry is None:
            continue
        kind, value_count, field = entry
        offsets = _tiff_integers(raw, order, kind, value_count, field)
        counts = by_tag.get(byte_counts_tag)
        if counts is None:
            raise _MalformedContainerError
        lengths = _tiff_integers(raw, order, counts[0], counts[1], counts[2])
        if len(lengths) != len(offsets):
            raise _MalformedContainerError
        new_offsets: list[int] = []
        for offset, length in zip(offsets, lengths, strict=True):
            if offset + length > len(raw):
                raise _MalformedContainerError
            new_offsets.append(pixels_start + len(pixels))
            pixels += raw[offset : offset + length]
        relocated[tag] = new_offsets
    return relocated, pixels


def _tiff_auxiliaries(
    raw: bytes,
    order: str,
    kept: list[tuple[int, int, int, bytes]],
    slots: dict[int, int],
    relocated: dict[int, list[int]],
) -> bytes:
    """Copy every kept out-of-line value into its new slot, in allocation order.

    Args:
        raw: The TIFF payload.
        order: The struct byte-order character.
        kept: The IFD0 entries that survive the strip.
        slots: The new slot offset per tag.
        relocated: The rewritten data offsets per data tag.

    Returns:
        The concatenated out-of-line values, ready to append after the IFD0.

    """
    out = bytearray()
    for tag, kind, value_count, field in kept:
        if tag not in slots:
            continue
        if tag in relocated:
            out += _tiff_integer_field(order, kind, relocated[tag])
        else:
            out += _tiff_value(raw, order, kind, value_count, field)
    return bytes(out)


def _tiff_table(
    order: str,
    kept: list[tuple[int, int, int, bytes]],
    slots: dict[int, int],
    relocated: dict[int, list[int]],
) -> bytes:
    """Build the IFD0 entry table, rewriting the offsets the rebuild moved.

    Args:
        order: The struct byte-order character.
        kept: The IFD0 entries that survive the strip.
        slots: The new slot offset per tag.
        relocated: The rewritten data offsets per data tag.

    Returns:
        The packed 12-byte entries.

    """
    table = bytearray()
    for tag, kind, value_count, value_field in kept:
        size = _TIFF_TYPE_SIZES[kind] * value_count
        entry_field = value_field
        if tag in relocated:
            packed = _tiff_integer_field(order, kind, relocated[tag])
            entry_field = (
                packed.ljust(_TIFF_INLINE_BYTES, b"\x00")
                if size <= _TIFF_INLINE_BYTES
                else struct.pack(order + "I", slots[tag])
            )
        elif size > _TIFF_INLINE_BYTES:
            entry_field = struct.pack(order + "I", slots[tag])
        table += struct.pack(order + "HHI", tag, kind, value_count) + entry_field
    return bytes(table)


def _tiff_byte_order(raw: bytes) -> str:
    """Return the struct byte-order character the TIFF header declares.

    Args:
        raw: A TIFF payload.

    Returns:
        ``"<"`` for a little-endian file, ``">"`` for a big-endian one.

    Raises:
        _MalformedContainerError: When the header is neither of the two order marks.

    """
    if raw[:4] == b"II*\x00":
        return "<"
    if raw[:4] == b"MM\x00*":
        return ">"
    raise _MalformedContainerError


def _tiff_entries(
    raw: bytes, order: str, ifd_offset: int, count: int
) -> list[tuple[int, int, int, bytes]]:
    """Return IFD0's entries as ``(tag, field type, value count, value field)``.

    Args:
        raw: A TIFF payload.
        order: The struct byte-order character.
        ifd_offset: Where IFD0 starts.
        count: The entry count IFD0 declares.

    Returns:
        One tuple per entry, in the order the file holds them.

    Raises:
        _MalformedContainerError: When the table or a field type does not fit.

    """
    entry_base = ifd_offset + 2
    if entry_base + count * _TIFF_ENTRY_BYTES + 4 > len(raw):
        raise _MalformedContainerError
    entries: list[tuple[int, int, int, bytes]] = []
    for index in range(count):
        position = entry_base + index * _TIFF_ENTRY_BYTES
        tag, kind, value_count = struct.unpack(order + "HHI", raw[position : position + 8])
        if kind not in _TIFF_TYPE_SIZES:
            raise _MalformedContainerError
        entries.append((tag, kind, value_count, raw[position + 8 : position + _TIFF_ENTRY_BYTES]))
    return entries


def _tiff_value(raw: bytes, order: str, kind: int, value_count: int, field: bytes) -> bytes:
    """Return one entry's value bytes, read inline or from the offset it names.

    Args:
        raw: A TIFF payload.
        order: The struct byte-order character.
        kind: The TIFF field type.
        value_count: The number of values.
        field: The entry's four value bytes.

    Returns:
        The ``value_count`` values as raw bytes.

    Raises:
        _MalformedContainerError: When an out-of-line value runs past the payload.

    """
    size = _TIFF_TYPE_SIZES[kind] * value_count
    if size <= _TIFF_INLINE_BYTES:
        return field[:size]
    offset = struct.unpack(order + "I", field)[0]
    if offset + size > len(raw):
        raise _MalformedContainerError
    return raw[offset : offset + size]


def _tiff_integers(raw: bytes, order: str, kind: int, value_count: int, field: bytes) -> list[int]:
    """Return one entry's values as integers, for an offset or byte-count tag.

    Args:
        raw: A TIFF payload.
        order: The struct byte-order character.
        kind: The TIFF field type; it must be an integer type.
        value_count: The number of values.
        field: The entry's four value bytes.

    Returns:
        The values as a list of integers.

    Raises:
        _MalformedContainerError: When the field type is not an integer type.

    """
    code = _TIFF_INTEGER_CODES.get(kind)
    if code is None:
        raise _MalformedContainerError
    value = _tiff_value(raw, order, kind, value_count, field)
    return [int(item) for item in struct.unpack(order + code * value_count, value)]


def _tiff_integer_field(order: str, kind: int, values: list[int]) -> bytes:
    """Pack integer values in their own field type, for a rewritten IFD entry.

    Args:
        order: The struct byte-order character.
        kind: The TIFF integer field type.
        values: The values to pack.

    Returns:
        The packed value bytes.

    """
    code = _TIFF_INTEGER_CODES[kind]
    return struct.pack(order + code * len(values), *values)


def _strip_avif(raw: bytes) -> bytes:
    """Remove an AVIF's ``Exif``/``XMP `` items and their ``mdat`` payload.

    The ``infe`` entry, the ``iloc`` extent, the ``iref`` reference and the payload
    bytes go; the coded image item is never touched and every surviving extent is
    shifted for the shrink, so the decoded pixels are identical (ADR-0020 D2).

    Args:
        raw: An AVIF payload.

    Returns:
        The stripped AVIF; the input unchanged when it declares no metadata item or
        its box walk cannot be rewritten safely.

    """
    try:
        return _rewrite_avif(raw)
    except _MalformedContainerError:
        return raw


def _rewrite_avif(raw: bytes) -> bytes:
    """Rewrite one AVIF's ``meta`` and ``mdat`` boxes, or return ``raw`` unchanged.

    Args:
        raw: An AVIF payload.

    Returns:
        The rewritten AVIF, or the input when it declares no metadata item.

    Raises:
        _MalformedContainerError: When a box, an item or an extent does not fit.

    """
    top = _bmff_boxes(raw, 0, len(raw))
    boxes = {kind: (offset, size, header) for kind, offset, size, header in top}
    if b"meta" not in boxes or b"mdat" not in boxes:
        return raw
    meta_offset, meta_size, meta_header = boxes[b"meta"]
    mdat_offset, mdat_size, mdat_header = boxes[b"mdat"]
    children = _bmff_boxes(
        raw, meta_offset + meta_header + _FULL_BOX_BYTES, meta_offset + meta_size
    )
    specs = {kind: (offset, size, header) for kind, offset, size, header in children}
    if b"iinf" not in specs or b"iloc" not in specs:
        return raw

    iinf_prefix, iinf_width, items = _bmff_items(raw, specs[b"iinf"])
    removed = {item_id for item_id, item_type, _ in items if item_type in _BMFF_METADATA_ITEMS}
    if not removed:
        return raw
    iloc_prefix, iloc_width, offset_width, length_width, locations = _bmff_locations(
        raw, specs[b"iloc"]
    )

    payload_start = mdat_offset + mdat_header
    payload_end = mdat_offset + mdat_size
    ranges = _bmff_removed_ranges(locations, removed, payload_start, payload_end)
    payload = _bmff_without(raw[payload_start:payload_end], ranges)

    kept_items = [blob for item_id, _item_type, blob in items if item_id not in removed]
    new_iinf = _box(
        b"iinf",
        iinf_prefix[:-iinf_width]
        + len(kept_items).to_bytes(iinf_width, "big")
        + b"".join(kept_items),
    )
    iref = specs.get(b"iref")
    new_iref = _bmff_iref(raw, iref, removed) if iref is not None else b""

    kept_locations = [entry for entry in locations if entry[0] not in removed]
    iloc_length = (
        _BOX_HEADER_BYTES
        + len(iloc_prefix)
        + sum(
            len(prefix) + len(extents) * (offset_width + length_width)
            for _item_id, extents, prefix in kept_locations
        )
    )
    children_bytes = _avif_children(raw, children, new_iinf, new_iref, iloc_length)
    new_meta_size = _FULL_BOX_BYTES + sum(len(blob) for _, blob in children_bytes)
    shrink = meta_size - (_BOX_HEADER_BYTES + new_meta_size)
    shift = (
        payload_start,
        payload_end,
        mdat_offset - shrink + mdat_header,
        ranges,
        shrink,
        len(raw[payload_start:payload_end]) - len(payload),
    )
    new_iloc = _avif_iloc(
        iloc_prefix, iloc_width, (offset_width, length_width), kept_locations, shift
    )
    children_bytes = [
        (kind, new_iloc if kind == b"iloc" else blob) for kind, blob in children_bytes
    ]

    meta_body = raw[meta_offset + meta_header : meta_offset + meta_header + _FULL_BOX_BYTES]
    meta_body += b"".join(blob for _, blob in children_bytes)
    new_meta = _box(b"meta", meta_body)
    new_mdat = _box(b"mdat", payload)

    out = bytearray()
    for kind, offset, size, _header in top:
        if kind == b"meta":
            out += new_meta
        elif kind == b"mdat":
            out += new_mdat
        else:
            out += raw[offset : offset + size]
    return bytes(out)


def _avif_children(
    raw: bytes,
    children: list[tuple[bytes, int, int, int]],
    new_iinf: bytes,
    new_iref: bytes,
    iloc_length: int,
) -> list[tuple[bytes, bytes]]:
    """Lay out the ``meta`` children with the rebuilt boxes in place.

    Args:
        raw: The AVIF payload.
        children: The original ``meta`` children.
        new_iinf: The rebuilt ``iinf`` box.
        new_iref: The rebuilt ``iref`` box, or ``b""`` when every reference is gone.
        iloc_length: The rebuilt ``iloc`` box's exact length.

    Returns:
        One ``(type, bytes)`` per surviving child, in the original order.

    """
    result: list[tuple[bytes, bytes]] = []
    for kind, offset, size, _header in children:
        if kind == b"iinf":
            blob = new_iinf
        elif kind == b"iloc":
            blob = bytes(iloc_length)
        elif kind == b"iref":
            if not new_iref:
                continue
            blob = new_iref
        else:
            blob = raw[offset : offset + size]
        result.append((kind, blob))
    return result


def _avif_iloc(
    prefix: bytes,
    count_width: int,
    widths: tuple[int, int],
    locations: list[tuple[int, tuple[tuple[int, int], ...], bytes]],
    shift: tuple[int, int, int, list[tuple[int, int]], int, int],
) -> bytes:
    """Rebuild the ``iloc`` box with the surviving extents shifted.

    Args:
        prefix: The bytes up to and including the original item count.
        count_width: The item-count field width.
        widths: The ``(offset width, length width)`` of an extent.
        locations: The surviving ``(id, extents, entry prefix)`` entries.
        shift: The ``(payload start, payload end, new payload start, removed
            ranges, meta shrink, removed total)`` the extents are shifted by.

    Returns:
        The rebuilt ``iloc`` box.

    """
    offset_width, length_width = widths
    payload_start, payload_end, new_payload_start, ranges, shrink, removed_total = shift
    body = bytearray(prefix[:-count_width])
    body += len(locations).to_bytes(count_width, "big")
    for _item_id, extents, entry_prefix in locations:
        body += entry_prefix
        for start, length in extents:
            body += _shifted_offset(
                start,
                length,
                payload_start,
                payload_end,
                new_payload_start,
                ranges,
                shrink,
                removed_total,
            ).to_bytes(offset_width, "big")
            body += length.to_bytes(length_width, "big")
    return _box(b"iloc", bytes(body))


def _bmff_boxes(raw: bytes, start: int, end: int) -> list[tuple[bytes, int, int, int]]:
    """Walk the ISO-BMFF boxes one byte range holds.

    Args:
        raw: The payload to walk.
        start: The first byte of the range.
        end: One past the last byte of the range.

    Returns:
        One ``(type, offset, size, header size)`` tuple per box, in file order.

    Raises:
        _MalformedContainerError: When a box overruns its parent or the walk ends
            before the range does.

    """
    boxes: list[tuple[bytes, int, int, int]] = []
    position = start
    while position + _BOX_HEADER_BYTES <= end:
        size = struct.unpack_from(">I", raw, position)[0]
        kind = raw[position + 4 : position + 8]
        header = _BOX_HEADER_BYTES
        if size == 1:
            size = struct.unpack_from(">Q", raw, position + 8)[0]
            header = _BOX_LARGE_HEADER_BYTES
        elif size == 0:
            size = end - position
        if size < header or position + size > end:
            raise _MalformedContainerError
        boxes.append((kind, position, size, header))
        position += size
    if position != end:
        raise _MalformedContainerError
    return boxes


def _bmff_items(
    raw: bytes, spec: tuple[int, int, int]
) -> tuple[bytes, int, list[tuple[int, bytes, bytes]]]:
    """Return an ``iinf`` box's items as ``(id, item type, entry bytes)``.

    Args:
        raw: The AVIF payload.
        spec: The ``iinf`` box's ``(offset, size, header size)``.

    Returns:
        The bytes up to the entry count, the count field width, and the items.

    Raises:
        _MalformedContainerError: When the count or an entry does not fit the box.

    """
    offset, size, header = spec
    position = offset + header
    version = raw[position]
    count_width = 4 if version >= 1 else 2
    entries_at = position + _FULL_BOX_BYTES + count_width
    count = int.from_bytes(raw[position + _FULL_BOX_BYTES : entries_at], "big")
    items: list[tuple[int, bytes, bytes]] = []
    cursor = entries_at
    for _ in range(count):
        if cursor + _INFE_MIN_BYTES > offset + size:
            raise _MalformedContainerError
        entry_size = struct.unpack_from(">I", raw, cursor)[0]
        id_width = 2 if raw[cursor + 8] < _INFE_WIDE_ID_VERSION else 4
        item_id = int.from_bytes(raw[cursor + 12 : cursor + 12 + id_width], "big")
        type_at = cursor + 12 + id_width + 2
        if cursor + entry_size > offset + size or entry_size < type_at - cursor + 4:
            raise _MalformedContainerError
        items.append((item_id, raw[type_at : type_at + 4], raw[cursor : cursor + entry_size]))
        cursor += entry_size
    if cursor != offset + size:
        raise _MalformedContainerError
    return raw[position:entries_at], count_width, items


def _bmff_locations(
    raw: bytes, spec: tuple[int, int, int]
) -> tuple[bytes, int, int, int, list[tuple[int, tuple[tuple[int, int], ...], bytes]]]:
    """Return an ``iloc`` box's located items.

    Args:
        raw: The AVIF payload.
        spec: The ``iloc`` box's ``(offset, size, header size)``.

    Returns:
        The bytes up to the item count, the count field width, the offset width,
        the length width, and one ``(id, extents, entry prefix)`` per item.

    Raises:
        _MalformedContainerError: When an entry or extent does not fit, or the box
            uses a base offset or an index width this rewrite cannot shift.

    """
    offset, size, header = spec
    position = offset + header
    version = raw[position]
    position += _FULL_BOX_BYTES
    widths = raw[position]
    offset_width, length_width = widths >> 4, widths & 0x0F
    position += 1
    bases = raw[position]
    base_width, index_width = bases >> 4, bases & 0x0F
    position += 1
    if index_width:
        raise _MalformedContainerError
    count_width = 4 if version >= _ILOC_WIDE_VERSION else 2
    count = int.from_bytes(raw[position : position + count_width], "big")
    position += count_width
    prefix = raw[offset + header : position]
    id_width = 4 if version >= _ILOC_WIDE_VERSION else 2
    entries: list[tuple[int, tuple[tuple[int, int], ...], bytes]] = []
    for _ in range(count):
        entry_start = position
        item_id = int.from_bytes(raw[position : position + id_width], "big")
        position += id_width
        if version in (1, 2):
            position += 2
        position += 2
        base = int.from_bytes(raw[position : position + base_width], "big") if base_width else 0
        if base:
            raise _MalformedContainerError
        position += base_width
        extent_count = struct.unpack_from(">H", raw, position)[0]
        position += 2
        entry_prefix = raw[entry_start:position]
        extents: list[tuple[int, int]] = []
        for _extent in range(extent_count):
            start = int.from_bytes(raw[position : position + offset_width], "big")
            position += offset_width
            length = int.from_bytes(raw[position : position + length_width], "big")
            position += length_width
            extents.append((start, length))
        if position > offset + size:
            raise _MalformedContainerError
        entries.append((item_id, tuple(extents), entry_prefix))
    if position != offset + size:
        raise _MalformedContainerError
    return prefix, count_width, offset_width, length_width, entries


def _bmff_iref(raw: bytes, spec: tuple[int, int, int], removed: set[int]) -> bytes:
    """Rebuild an ``iref`` box without the references to a removed item.

    Args:
        raw: The AVIF payload.
        spec: The ``iref`` box's ``(offset, size, header size)``.
        removed: The item ids the strip dropped.

    Returns:
        The rebuilt box, or ``b""`` when every reference is gone.

    Raises:
        _MalformedContainerError: When a reference box does not fit.

    """
    offset, size, header = spec
    references = _bmff_boxes(raw, offset + header + _FULL_BOX_BYTES, offset + size)
    kept: list[bytes] = []
    for kind, ref_offset, _ref_size, ref_header in references:
        from_id = struct.unpack_from(">H", raw, ref_offset + ref_header)[0]
        count = struct.unpack_from(">H", raw, ref_offset + ref_header + 2)[0]
        to_ids = [
            struct.unpack_from(">H", raw, ref_offset + ref_header + 4 + 2 * index)[0]
            for index in range(count)
        ]
        if from_id in removed:
            continue
        survivors = [item_id for item_id in to_ids if item_id not in removed]
        if not survivors:
            continue
        body = struct.pack(">HH", from_id, len(survivors))
        body += b"".join(struct.pack(">H", item_id) for item_id in survivors)
        kept.append(_box(kind, body))
    if not kept:
        return b""
    prefix = raw[offset + header : offset + header + _FULL_BOX_BYTES]
    return _box(b"iref", prefix + b"".join(kept))


def _bmff_removed_ranges(
    locations: list[tuple[int, tuple[tuple[int, int], ...], bytes]],
    removed: set[int],
    payload_start: int,
    payload_end: int,
) -> list[tuple[int, int]]:
    """Return the ``mdat`` ranges the removed items occupy, merged and sorted.

    Args:
        locations: The located items.
        removed: The item ids the strip drops.
        payload_start: The first byte of the ``mdat`` payload.
        payload_end: One past the last byte of the ``mdat`` payload.

    Returns:
        Non-overlapping ``(start, end)`` ranges relative to the payload.

    Raises:
        _MalformedContainerError: When a removed extent is not inside ``mdat``.

    """
    ranges: list[tuple[int, int]] = []
    for item_id, extents, _prefix in locations:
        if item_id not in removed:
            continue
        for start, length in extents:
            if not payload_start <= start or start + length > payload_end:
                raise _MalformedContainerError
            ranges.append((start - payload_start, start + length - payload_start))
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _bmff_without(payload: bytes, ranges: list[tuple[int, int]]) -> bytes:
    """Return one payload with the given ``(start, end)`` ranges deleted.

    Args:
        payload: The ``mdat`` payload.
        ranges: The merged, sorted ranges to remove.

    Returns:
        The payload without those bytes.

    """
    out = bytearray()
    cursor = 0
    for start, end in ranges:
        out += payload[cursor:start]
        cursor = end
    out += payload[cursor:]
    return bytes(out)


def _shifted_offset(
    start: int,
    length: int,
    payload_start: int,
    payload_end: int,
    new_payload_start: int,
    ranges: list[tuple[int, int]],
    shrink: int,
    removed_total: int,
) -> int:
    """Return where one surviving extent's bytes land after the rewrite.

    Args:
        start: The extent's absolute offset in the input.
        length: The extent's length.
        payload_start: The first byte of the old ``mdat`` payload.
        payload_end: One past the last byte of the old ``mdat`` payload.
        new_payload_start: The first byte of the new ``mdat`` payload.
        ranges: The merged ranges removed from the payload.
        shrink: How many bytes the ``meta`` box lost.
        removed_total: How many payload bytes were removed.

    Returns:
        The extent's absolute offset in the output.

    Raises:
        _MalformedContainerError: When the extent points into the rebuilt ``meta``
            box, which this rewrite does not relocate.

    """
    if payload_start <= start and start + length <= payload_end:
        relative = start - payload_start
        removed_before = sum(end - up_to for up_to, end in ranges if end <= relative)
        return new_payload_start + relative - removed_before
    if start >= payload_end:
        return start - shrink - removed_total
    if start + length <= payload_start:
        return start
    raise _MalformedContainerError


def _box(kind: bytes, payload: bytes) -> bytes:
    """Return one ISO-BMFF box with a 32-bit size field.

    Args:
        kind: The four-byte box type.
        payload: The box body, without its header.

    Returns:
        The framed box.

    """
    return struct.pack(">I", _BOX_HEADER_BYTES + len(payload)) + kind + payload
