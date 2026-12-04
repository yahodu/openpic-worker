"""U6-U9 — the untrusted-media guards: sniff, cap, strip, and classify a refusal.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes before
decode, cap decoded pixels and bytes, strip EXIF before any derivative is written,
never `pickle`, never `eval`, never `subprocess` with `shell=True`"), §8.1 (the
taxonomy: `corrupt_image` and `unsupported_format` are terminal, `oom` and
`inference_timeout` are retryable) and §6.4/§6.5 (a validation gap is a `warn`,
and a vector never reaches a log line). `docs/API Contract.md` §5.1.1 fixes the
container allow-list (`image/jpeg`, `image/png`, `image/webp`, `image/avif`,
`image/heic`, `image/heif`, `image/tiff`) and `maxFileBytes` = 104 857 600.

The module under test is `openpic_worker.media.guards` and
`openpic_worker.media.decode`. Their contract:

- `sniff_magic(data) -> MediaFormat | None` reads the **bytes**, never a file name
  or a declared MIME type, so a PNG renamed to `jpg` is still a PNG.
- `enforce_limits(raw, decoded_pixels, *, limits=DEFAULT_MEDIA_LIMITS)` refuses a
  payload over the byte cap or over the decoded-pixel cap with one
  `MediaRefused`, whose `code` is the taxonomy member and whose `reason` names the
  breached cap (`bytes` or `pixels`).
- `MediaLimits(max_bytes, max_pixels)` refuses a non-positive cap, so "no limit"
  cannot be spelled `0`. `DEFAULT_MEDIA_LIMITS.max_bytes` is the contract's
  `maxFileBytes`; the pixel cap is a security constant (ADR-0016).
- `strip_exif(raw) -> bytes` removes the JPEG `APP1` Exif segment and the PNG
  ancillary metadata chunks **without decoding the pixels**, so the working copy
  cannot carry GPS or camera fields into a derivative or an engine.
- `decode_image(raw, *, declared_mime=None, limits=DEFAULT_MEDIA_LIMITS,
  decoder=DEFAULT_DECODER) -> DecodedImage` is the only place bytes become an
  image. It sniffs the magic (an unknown container is `unsupported_format`),
  applies the byte cap **before any parse**, measures the header, applies the
  pixel cap **before the pixel decode**, strips the metadata, then decodes.
  `ImageDecoder` is the seam that lets a spec prove that order and inject a
  transient failure without a real bomb; `MemoryError` maps to the retryable
  `oom` and `TimeoutError` to the retryable `inference_timeout`, so neither is
  misclassified as terminal. `ImageDecoder` is why the rule is unit-testable at
  all: a real 3-gigapixel bomb is the attack, not a fixture.

``U8`` (the structural guard on `pickle`, `eval`, `exec` and a shell invocation)
lives in `tests/unit/test_untrusted_media_guard.py`: it imports nothing from the
media package, so its planted-violation proof runs before that package exists.

The two modules do not exist yet: this file is the specification the
implementation is written against (conventions §2, RED).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

import pytest
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.media.decode import DecodedImage, decode_image
from openpic_worker.media.guards import (
    DEFAULT_MEDIA_LIMITS,
    MediaFormat,
    MediaLimits,
    MediaRefused,
    enforce_limits,
    sniff_magic,
    strip_exif,
)

pytestmark = pytest.mark.unit

#: The PNG signature, which is the eight bytes every decoder identifies first.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: The contract's `maxFileBytes` for an original (`docs/API Contract.md` §5.1.1).
CONTRACT_MAX_FILE_BYTES = 104_857_600

#: The metadata markers a crafted image carries and a stripped copy must not.
GPS_MARKER = b"GPSLatitude"
CAMERA_MARKER = b"ACME Camera"

#: The small caps a spec injects, so a breach needs a tiny payload and no bomb.
SMALL_LIMITS = MediaLimits(max_bytes=4096, max_pixels=1024)

#: The shipped package the structural guard must scan, and its media sub-package.
SRC_ROOT = "src"
MEDIA_PACKAGE = "openpic_worker/media/"


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    """Return one PNG chunk: its length, type, payload and CRC.

    Args:
        kind: The four-byte chunk type, e.g. ``b"IHDR"``.
        payload: The chunk's data.

    Returns:
        The chunk bytes, CRC included, so a stripped copy can be checked again.

    """
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def _png(width: int = 1, height: int = 1, chunks: tuple[tuple[bytes, bytes], ...] = ()) -> bytes:
    """Build a real, decodable PNG, with the chunks a spec adds in front of IDAT.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        chunks: The extra ``(type, payload)`` chunks to insert after IHDR.

    Returns:
        A PNG payload every decoder can open; metadata chunks are the caller's.

    """
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    row = b"\x00" + b"\x20\x40\x60\xff" * width
    pixels = zlib.compress(row * height)
    extra = b"".join(_png_chunk(kind, payload) for kind, payload in chunks)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + extra
        + _png_chunk(b"IDAT", pixels)
        + _png_chunk(b"IEND", b"")
    )


def _exif_jpeg() -> tuple[bytes, bytes]:
    """Build a JPEG carrying an Exif APP1 segment, and the copy a strip must answer.

    The structure is the one a real encoder writes: SOI, the APP1 segment, a
    quantisation table, the scan header, the scan data and EOI. Only the APP1
    segment is metadata, so every other byte must survive unchanged.

    Returns:
        The crafted JPEG and the exact bytes `strip_exif` must answer.

    """
    payload = (
        b"Exif\x00\x00"
        + b"MM\x00*"
        + struct.pack(">I", 8)
        + b"\x00\x00"
        + struct.pack(">I", 0)
        + GPS_MARKER
        + CAMERA_MARKER
    )
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    table = b"\xff\xdb" + struct.pack(">H", 4) + b"\x00\x01"
    scan_header = b"\xff\xda" + struct.pack(">H", 2)
    scan = b"\x12\x34\x56\x78"
    end = b"\xff\xd9"
    return b"\xff\xd8" + app1 + table + scan_header + scan + end, (
        b"\xff\xd8" + table + scan_header + scan + end
    )


def _png_with_metadata() -> bytes:
    """Build a decodable PNG carrying an EXIF chunk and two text chunks.

    Returns:
        The crafted PNG; every metadata marker it holds is a payload of a chunk
        a strip must drop.

    """
    tiff_header = b"II*\x00" + struct.pack("<I", 8) + b"\x00\x00" + struct.pack("<I", 0)
    return _png(
        width=2,
        height=2,
        chunks=(
            (b"eXIf", tiff_header + GPS_MARKER),
            (b"tEXt", b"Make\x00" + CAMERA_MARKER),
            (b"iTXt", b"Comment\x00\x00\x00\x00\x00" + GPS_MARKER),
        ),
    )


@dataclass
class ScriptedDecoder:
    """The decoder seam a spec drives: it records both calls and answers the script.

    Args:
        size: The header dimensions `measure` answers.
        measure_failure: The exception `measure` raises instead of answering.
        decode_failure: The exception `decode` raises instead of succeeding.

    """

    size: tuple[int, int] = (10, 10)
    measure_failure: BaseException | None = None
    decode_failure: BaseException | None = None
    measured: list[bytes] = field(default_factory=list)
    decoded: list[bytes] = field(default_factory=list)

    def measure(self, raw: bytes) -> tuple[int, int]:
        """Record the header measurement and answer, or raise the scripted failure.

        Args:
            raw: The image payload.

        Returns:
            The scripted ``(width, height)``.

        Raises:
            BaseException: The scripted measure failure, unchanged.

        """
        self.measured.append(raw)
        if self.measure_failure is not None:
            raise self.measure_failure
        return self.size

    def decode(self, raw: bytes) -> None:
        """Record the pixel decode and succeed, or raise the scripted failure.

        Args:
            raw: The image payload.

        Raises:
            BaseException: The scripted decode failure, unchanged.

        """
        self.decoded.append(raw)
        if self.decode_failure is not None:
            raise self.decode_failure


class TestTheMagicSniff:
    """U6 — the container is read from the bytes, never from a name or a header."""

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (_png(), MediaFormat.png),
            (b"\xff\xd8\xff\xe0" + b"jpeg", MediaFormat.jpeg),
            (b"RIFF" + struct.pack("<I", 64) + b"WEBPVP8 " + b"\x00" * 8, MediaFormat.webp),
            (b"II*\x00" + b"\x08\x00\x00\x00", MediaFormat.tiff),
            (b"MM\x00*" + b"\x00\x00\x00\x08", MediaFormat.tiff),
            (b"\x00\x00\x00\x18ftypavif" + b"\x00" * 8, MediaFormat.avif),
            (b"\x00\x00\x00\x18ftypheic" + b"\x00" * 8, MediaFormat.heic),
            (b"\x00\x00\x00\x18ftypmif1" + b"\x00" * 8, MediaFormat.heif),
        ],
        ids=["png", "jpeg", "webp", "tiff-le", "tiff-be", "avif", "heic", "heif"],
    )
    def test_a_supported_container_is_sniffed_from_its_magic(
        self, payload: bytes, expected: MediaFormat
    ) -> None:
        """Each container in the contract's allow-list has one sniffed format."""
        assert sniff_magic(payload) is expected

    @pytest.mark.parametrize(
        "payload",
        [
            b"",
            b"GIF89a" + b"\x00" * 8,
            b"%PDF-1.7\n",
            b"RIFF" + struct.pack("<I", 64) + b"AVI " + b"\x00" * 8,
            b"\x00\x00\x00\x18ftypqt  " + b"\x00" * 8,
        ],
        ids=["empty", "gif", "pdf", "riff-avi", "isobmff-mov"],
    )
    def test_a_container_outside_the_allow_list_has_no_format(self, payload: bytes) -> None:
        """An unknown container is not guessed into a supported one."""
        assert sniff_magic(payload) is None


class TestTheMediaLimits:
    """U6 — the caps are positive, documented, and the breached one is named."""

    def test_the_default_byte_cap_is_the_contract_maximum_file_size(self) -> None:
        """The contract fixes `maxFileBytes`; a default below it refuses a legal upload."""
        assert DEFAULT_MEDIA_LIMITS.max_bytes == CONTRACT_MAX_FILE_BYTES

    def test_the_default_pixel_cap_is_below_a_hundred_and_forty_megapixels(self) -> None:
        """A 12000x12000 header must be refused by default (ADR-0016)."""
        assert DEFAULT_MEDIA_LIMITS.max_pixels < 144_000_000, (
            "the decoded-pixel cap must refuse a 12000x12000 header (ADR-0016), got "
            f"{DEFAULT_MEDIA_LIMITS.max_pixels}"
        )

    @pytest.mark.parametrize(
        ("max_bytes", "max_pixels"),
        [(0, 1), (1, 0), (-1, 1)],
        ids=["zero-bytes", "zero-pixels", "negative-bytes"],
    )
    def test_a_non_positive_cap_is_refused(self, max_bytes: int, max_pixels: int) -> None:
        """`0` must never be the spelling of "no cap" on untrusted media."""
        with pytest.raises(ValueError):
            MediaLimits(max_bytes=max_bytes, max_pixels=max_pixels)

    def test_a_payload_within_both_caps_is_accepted(self) -> None:
        """The guard is a bound, not a ban: a legal payload passes silently."""
        assert enforce_limits(b"\x00" * 16, 10, limits=SMALL_LIMITS) is None

    def test_a_payload_exactly_at_each_cap_is_accepted(self) -> None:
        """The caps are inclusive, so an upload at the documented maximum passes."""
        payload = b"\x00" * SMALL_LIMITS.max_bytes

        assert enforce_limits(payload, SMALL_LIMITS.max_pixels, limits=SMALL_LIMITS) is None

    def test_a_payload_over_the_byte_cap_is_terminal_and_names_bytes(self) -> None:
        """Too many bytes is unreadable media, and the reason names the cap."""
        with pytest.raises(MediaRefused) as refusal:
            enforce_limits(b"\x00" * (SMALL_LIMITS.max_bytes + 1), 1, limits=SMALL_LIMITS)

        assert refusal.value.code is ErrorCode.corrupt_image
        assert refusal.value.retryable is False
        assert "bytes" in refusal.value.reason

    def test_a_payload_over_the_pixel_cap_is_terminal_and_names_pixels(self) -> None:
        """A decompression bomb is refused on its declared dimensions, not decoded."""
        with pytest.raises(MediaRefused) as refusal:
            enforce_limits(b"\x00", SMALL_LIMITS.max_pixels + 1, limits=SMALL_LIMITS)

        assert refusal.value.code is ErrorCode.corrupt_image
        assert refusal.value.retryable is False
        assert "pixels" in refusal.value.reason


class TestTheDecodeGuards:
    """U6 and U9 — the caps run before the work, and every refusal has its code."""

    def test_a_png_declared_as_a_jpeg_is_still_decoded_as_a_png(self) -> None:
        """The declared MIME type is audit data, never identity (contract §5.1)."""
        decoder = ScriptedDecoder(size=(3, 2))

        decoded = decode_image(_png(), declared_mime="image/jpeg", decoder=decoder)

        assert decoded.format is MediaFormat.png, (
            f"the magic bytes decide the container, got {decoded.format!r}"
        )

    def test_a_decoded_image_carries_its_dimensions_and_pixel_count(self) -> None:
        """The pixel count the cap was measured on is the one the stage reports."""
        decoder = ScriptedDecoder(size=(4, 3))

        decoded = decode_image(_png(), decoder=decoder)

        assert isinstance(decoded, DecodedImage)
        assert (decoded.width, decoded.height, decoded.pixel_count) == (4, 3, 12)

    def test_the_byte_cap_runs_before_the_payload_is_measured(self) -> None:
        """A 200 MB body must not reach a parser, so `measure` is never called."""
        decoder = ScriptedDecoder()
        payload = _png() + b"\x00" * SMALL_LIMITS.max_bytes

        with pytest.raises(MediaRefused) as refusal:
            decode_image(payload, limits=SMALL_LIMITS, decoder=decoder)

        assert refusal.value.code is ErrorCode.corrupt_image
        assert decoder.measured == [], "the byte cap must run before any parse"

    def test_the_pixel_cap_runs_before_the_pixels_are_decoded(self) -> None:
        """The bomb is refused on the header, so `decode` never runs (conventions §9)."""
        decoder = ScriptedDecoder(size=(12000, 12000))

        with pytest.raises(MediaRefused) as refusal:
            decode_image(_png(), limits=SMALL_LIMITS, decoder=decoder)

        assert refusal.value.code is ErrorCode.corrupt_image
        assert len(decoder.measured) == 1, "the header is measured once"
        assert decoder.decoded == [], "the pixel decode must not run past the cap"

    def test_an_unsupported_container_is_terminal_and_never_measured(self) -> None:
        """A GIF is an upload guard gap: it is refused before any decoder sees it."""
        decoder = ScriptedDecoder()

        with pytest.raises(MediaRefused) as refusal:
            decode_image(b"GIF89a" + b"\x00" * 16, decoder=decoder)

        assert refusal.value.code is ErrorCode.unsupported_format
        assert refusal.value.retryable is False
        assert decoder.measured == [], "an unsupported container is never parsed"

    def test_an_unreadable_header_is_corrupt_image_and_terminal(self) -> None:
        """A truncated header cannot be measured, so the bytes are not an image."""
        decoder = ScriptedDecoder(measure_failure=OSError("cannot identify image file"))

        with pytest.raises(MediaRefused) as refusal:
            decode_image(PNG_SIGNATURE + b"\x00" * 8, decoder=decoder)

        assert refusal.value.code is ErrorCode.corrupt_image
        assert refusal.value.retryable is False

    def test_a_truncated_pixel_stream_is_corrupt_image_and_terminal(self) -> None:
        """A body that claims pixels it cannot supply is unreadable, not retryable."""
        decoder = ScriptedDecoder(decode_failure=OSError("image file is truncated"))

        with pytest.raises(MediaRefused) as refusal:
            decode_image(_png(), decoder=decoder)

        assert refusal.value.code is ErrorCode.corrupt_image
        assert refusal.value.retryable is False

    def test_a_decode_timeout_is_retryable_and_not_corrupt_image(self) -> None:
        """`TimeoutError` is an `OSError`, so the order of the mapping is the rule."""
        decoder = ScriptedDecoder(decode_failure=TimeoutError("decode budget exhausted"))

        with pytest.raises(MediaRefused) as refusal:
            decode_image(_png(), decoder=decoder)

        assert refusal.value.code is ErrorCode.inference_timeout
        assert refusal.value.retryable is True

    def test_an_exhausted_memory_is_retryable_and_not_corrupt_image(self) -> None:
        """A transient allocation failure must not terminal the item (§8.1)."""
        decoder = ScriptedDecoder(decode_failure=MemoryError("cannot allocate pixel buffer"))

        with pytest.raises(MediaRefused) as refusal:
            decode_image(_png(), decoder=decoder)

        assert refusal.value.code is ErrorCode.oom
        assert refusal.value.retryable is True


class TestTheExifStrip:
    """U7 — the working copy carries no GPS or camera field (conventions §9)."""

    def test_the_jpeg_exif_segment_is_removed_and_every_other_byte_survives(self) -> None:
        """A strip is a segment removal, not a re-encode, so the pixels are intact."""
        raw, expected = _exif_jpeg()

        assert b"Exif" in raw and GPS_MARKER in raw and CAMERA_MARKER in raw

        assert strip_exif(raw) == expected

    def test_the_png_metadata_chunks_are_removed_and_the_image_chunks_survive(self) -> None:
        """`eXIf` and the text chunks go; IHDR, IDAT and IEND stay byte-identical."""
        raw = _png_with_metadata()
        stripped = strip_exif(raw)

        assert b"eXIf" not in stripped
        assert GPS_MARKER not in stripped
        assert CAMERA_MARKER not in stripped
        assert PNG_SIGNATURE in stripped
        for kept in (b"IHDR", b"IDAT", b"IEND"):
            assert kept in stripped, f"the {kept!r} chunk is image data and must survive"
        assert len(stripped) < len(raw)

    def test_a_strip_is_idempotent(self) -> None:
        """Stripping a stripped copy changes nothing, so a retry is harmless."""
        raw = _png_with_metadata()

        assert strip_exif(strip_exif(raw)) == strip_exif(raw)

    def test_a_clean_jpeg_is_returned_unchanged(self) -> None:
        """A payload with no metadata is not rewritten, so its digest is stable."""
        raw, _expected = _exif_jpeg()
        length = struct.unpack(">H", raw[4:6])[0]
        clean = raw[:2] + raw[2 + 2 + length :]

        assert strip_exif(clean) == clean
