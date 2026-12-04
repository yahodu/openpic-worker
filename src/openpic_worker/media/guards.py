"""The untrusted-media guards: sniff the container, cap the work, strip the metadata.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes before
decode, cap decoded pixels and bytes, strip EXIF before any derivative is written,
never ``pickle``, never ``eval``, never ``subprocess`` with ``shell=True``") and
§8.1 (the refusal taxonomy), `docs/API Contract.md` §5.1.1 (the container
allow-list and ``maxFileBytes``), plus ADR-0018 D3-D5 (the guard order, the refusal
codes and the caps as security constants).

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
    """One untrusted-media refusal: the taxonomy code and the one-line reason."""

    def __init__(self, code: ErrorCode, reason: str) -> None:
        """Name the taxonomy member and why the payload was refused.

        Args:
            code: The §8.1 taxonomy member the refusal maps to.
            reason: A one-line explanation, naming the breached cap when there is one.

        """
        super().__init__(reason)
        self.code = code
        self.reason = reason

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
    """Remove the JPEG Exif segment, the PNG metadata chunks or the WebP metadata.

    The working copy cannot carry GPS or camera fields into a derivative or an
    engine (conventions §9), and every other byte survives, so the image digest
    and the pixels are unchanged. A container this stripper does not cover
    (TIFF, AVIF, HEIC, HEIF) is returned unchanged; `decode_image` refuses those
    bytes before this function is reached.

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
