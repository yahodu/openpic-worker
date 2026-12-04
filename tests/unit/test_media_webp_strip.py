"""A WebP decodes with its metadata gone: the byte-level RIFF strip is the mandate.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes before
decode, cap decoded pixels and bytes, strip EXIF before any derivative is
written") — the strip rule carries **no container qualifier** — §8.1
(`unsupported_format` is a terminal upload-guard gap, `corrupt_image` means
unreadable bytes) and `docs/API Contract.md` §5.1.1, whose `supportedMimeTypes`
row advertises `image/webp` beside the six other containers. ADR-0018 D3 fixes the
guard order (sniff, cap, strip, then decode) and its rejected alternative
"Re-encode the pixels to drop the metadata" is why the strip is a RIFF chunk
rewrite: the original digest and the pixels survive it.

The board decided the arm this module pins: decision card `t_bfb598e5` option (c)
and the orchestrator on GREEN `t_7075446b` (comment 3165) make the **byte-level
RIFF strip** the mandated arm and **withdraw the refusal arm**, because a refused
`image/webp` is a silently dropped upload the API contract advertises. The sibling
module `tests/unit/test_media_webp_allow_list.py` is decision-free by design: its
refusal arm accepts `unsupported_format`, and it never reads the `VP8X` flags byte,
so a GREEN that refuses WebP — or one that drops the `EXIF` chunk but leaves its
announcement set — satisfies every pin there. This module closes both halves.

Measured on the trunk that carries the strip (`cfc6a55`): the fixture is 220 bytes
and its working copy is 84, the `EXIF` chunk and both ASCII markers are gone, the
`VP8X` flags byte goes `0x08` to `0x00`, the `VP8 ` bitstream is byte-identical,
the pixels are equal, and a WebP saved with no Exif at all (66 bytes) is unchanged
and decodes. The fixture is saved at quality 95 rather than the encoder default on
purpose: a default-quality re-encode of a default-quality file reproduces the
bitstream byte for byte on the pinned wheel, so the anti-re-encode row would be
blind to it. The GPS pointer (`0x8825`) is judged by parsing the Exif block and
never by scanning for its two bytes: the VP8 bitstream of a clean 1x1 WebP carries
that pair at offset 33 by coincidence, so a byte scan would reject a correct strip.

The card reserves no ADR number (`Consumes: none`): these pins restate a decision
already recorded by ADR-0018 and the board, and mint no new one.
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
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.media.decode import decode_image
from openpic_worker.media.guards import MediaFormat, MediaRefused, sniff_magic
from openpic_worker.pipeline.faces import GAP_EVENT, detect_and_embed
from PIL import Image

if TYPE_CHECKING:
    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger
    from openpic_worker.media.decode import DecodedImage

pytestmark = pytest.mark.unit

#: The GPS field a crafted WebP carries and a working copy must not.
GPS_MARKER = b"GPSLatitude"

#: The camera field every crafted WebP carries beside it.
CAMERA_MARKER = b"ACME Camera"

#: The detector floor the scripted face survives, so the embed call is reached too.
MIN_DET_SCORE = 0.5

#: The TIFF tag that points at the GPS sub-IFD (Exif 2.3, tag ``0x8825``).
GPS_INFO_TAG = 0x8825

#: The RIFF chunk codes and the ``VP8X`` flag bits the WebP container spec names.
_VP8X = b"VP8X"
_METADATA_CHUNKS = (b"EXIF", b"XMP ")
_PIXEL_CHUNKS = (b"VP8 ", b"VP8L")
_EXIF_FLAG = 0x08
_XMP_FLAG = 0x04
_ALPHA_FLAG = 0x10

#: The byte counts of the RIFF file header and of one chunk header.
_RIFF_HEADER_BYTES = 12
_CHUNK_HEADER_BYTES = 8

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


#: The save quality the fixture uses. It is **not** the encoder's default on
#: purpose: a default-quality re-encode of a default-quality file is byte-identical
#: on the pinned wheel (measured), so the anti-re-encode row would be blind to it.
_FIXTURE_QUALITY = 95


def _webp_with_exif() -> bytes:
    """Return a decodable 1x1 WebP whose ``EXIF`` chunk carries the GPS block.

    ``VP8X``, ``VP8 `` and ``EXIF`` are the chunks the pinned wheel writes, so the
    payload is a real image: the stage reaches its inference calls and the metadata
    is the only subject.

    Returns:
        The crafted WebP, 220 bytes on the pinned wheel.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (16, 64, 32)).save(
        buffer, format="WEBP", exif=_exif_with_gps(), quality=_FIXTURE_QUALITY
    )
    return buffer.getvalue()


def _webp_without_exif() -> bytes:
    """Return the same 1x1 WebP saved with no Exif argument at all.

    This is the honesty fixture: it never carried metadata, so no arm of the
    contract may call it corrupt.

    Returns:
        The clean WebP, 66 bytes on the pinned wheel, holding only a ``VP8 `` chunk.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (16, 64, 32)).save(buffer, format="WEBP", quality=_FIXTURE_QUALITY)
    return buffer.getvalue()


def _riff_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """Return the ``(kind, payload)`` pair of every RIFF chunk in one WebP payload.

    The walk is strict on purpose: a malformed body would answer fewer chunks than
    it declares, and every caller's absence claim would then pass vacuously.

    Args:
        data: A RIFF/WEBP payload.

    Returns:
        The chunk kind and its payload, in file order, pad bytes excluded.

    """
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP", (
        f"a WebP payload must open with a RIFF/WEBP header, got {data[:12]!r}"
    )
    chunks: list[tuple[bytes, bytes]] = []
    position = _RIFF_HEADER_BYTES
    while position < len(data):
        assert position + _CHUNK_HEADER_BYTES <= len(data), (
            f"a chunk header must fit inside the payload; {len(data)} bytes end at {position}"
        )
        kind = data[position : position + 4]
        length = struct.unpack("<I", data[position + 4 : position + _CHUNK_HEADER_BYTES])[0]
        start = position + _CHUNK_HEADER_BYTES
        end = start + length
        assert end <= len(data), (
            f"the {kind!r} chunk declares {length} bytes but the payload ends at {end}"
        )
        chunks.append((kind, data[start:end]))
        position = end + length % 2
    return chunks


def _chunk_kinds(data: bytes) -> list[bytes]:
    """Return the chunk kind of every RIFF chunk, in file order.

    Args:
        data: A RIFF/WEBP payload.

    Returns:
        One kind per chunk, so a caller can assert on membership.

    """
    return [kind for kind, _payload in _riff_chunks(data)]


def _vp8x_flags(data: bytes) -> int | None:
    """Return the ``VP8X`` flags byte, or ``None`` when the payload carries no ``VP8X``.

    Args:
        data: A RIFF/WEBP payload.

    Returns:
        The first byte of the ``VP8X`` chunk, which is where the container announces
        its ``EXIF``/``XMP `` chunks; ``None`` for a payload without one.

    """
    for kind, payload in _riff_chunks(data):
        if kind == _VP8X:
            assert payload, "a VP8X chunk must carry at least its flags byte"
            return payload[0]
    return None


def _pixel_bitstream(data: bytes) -> bytes:
    """Return the compressed pixel chunk of one WebP payload.

    Args:
        data: A RIFF/WEBP payload.

    Returns:
        The ``VP8 `` (lossy) or ``VP8L`` (lossless) chunk payload.

    """
    for kind, payload in _riff_chunks(data):
        if kind in _PIXEL_CHUNKS:
            return payload
    message = f"a WebP payload must carry a pixel chunk, got the chunks {_chunk_kinds(data)}"
    raise AssertionError(message)


def _decoded(raw: bytes, *, subject: str) -> DecodedImage:
    """Decode one payload, failing the row by name when the container is refused.

    Args:
        raw: The untrusted payload.
        subject: What the payload is, so the failure says which fixture was refused.

    Returns:
        The decoded working copy.

    """
    try:
        return decode_image(raw)
    except MediaRefused as refusal:
        message = (
            f"{subject} must decode: image/webp is allow-listed and the byte-level RIFF "
            "strip is the mandated arm, so a refusal is the withdrawn arm; got "
            f"{refusal.code.value}: {refusal.reason}"
        )
        raise AssertionError(message) from refusal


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
    """Assert one WebP payload keeps its 1x1 image and carries no metadata chunk.

    ``0x8825`` is judged by parsing the Exif block, not by scanning for its two
    bytes: the VP8 bitstream of a clean 1x1 WebP carries that pair by coincidence,
    so a byte scan would reject a correct strip.

    Args:
        data: The bytes that would reach a derivative or the engine.
        subject: The seam the bytes were read from, so a failure says where the
            leak was observed.

    """
    _assert_no_metadata(data, subject=subject)

    kinds = _chunk_kinds(data)
    for metadata_chunk in _METADATA_CHUNKS:
        assert metadata_chunk not in kinds, (
            f"{subject} must not carry a {metadata_chunk!r} chunk, got {kinds}"
        )

    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (1, 1), f"{subject} must stay the 1x1 image it was, got {image.size}"
        exif = image.getexif()
        pointer = exif.get(GPS_INFO_TAG)
        assert pointer is None, (
            f"{subject} must not carry the GPS IFD pointer 0x{GPS_INFO_TAG:04x}, got {pointer!r}"
        )
        sub_ifd = exif.get_ifd(GPS_INFO_TAG)
        assert sub_ifd == {}, f"{subject} must not carry a GPS sub-IFD, got {sub_ifd!r}"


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


class TestTheWebpStripIsTheMandatedArm:
    """U6 — a WebP decodes with its metadata gone, and is never refused for that.

    Decision card `t_bfb598e5` option (c) withdrew the refusal arm: `image/webp` is
    advertised by `docs/API Contract.md` §5.1.1, and `unsupported_format` is not
    retryable, so a refusal is a silently dropped upload. The strip is a RIFF chunk
    rewrite (ADR-0018 rejects re-encoding the pixels to drop the metadata), so it
    must drop the `EXIF`/`XMP ` chunks, clear their `VP8X` announcement, and leave
    the image itself byte-identical.
    """

    def test_decode_image_decodes_a_webp_with_exif_instead_of_refusing_it(self) -> None:
        """The container is decoded, whatever metadata it carries."""
        raw = _webp_with_exif()
        assert sniff_magic(raw) is MediaFormat.webp, (
            "the fixture must be a contract-legal WebP, got "
            f"{sniff_magic(raw)!r}; the API contract allow-lists image/webp"
        )

        decoded = _decoded(raw, subject="a WebP carrying Exif")

        assert decoded.format is MediaFormat.webp, (
            f"the bytes decide the container, got {decoded.format!r}"
        )
        assert (decoded.width, decoded.height) == (1, 1), (
            "the decoded working copy must keep the 1x1 image, got "
            f"{decoded.width}x{decoded.height}"
        )

    def test_the_working_copy_carries_no_exif_or_xmp_chunk_and_no_gps_pointer(self) -> None:
        """The strip is structural: the metadata chunk, the pointer and the sub-IFD are gone."""
        raw = _webp_with_exif()
        assert GPS_MARKER in raw and CAMERA_MARKER in raw, "the fixture must carry metadata"
        assert b"EXIF" in _chunk_kinds(raw), (
            "the fixture must carry a RIFF EXIF chunk, or this row measures nothing"
        )

        working = _decoded(raw, subject="a WebP carrying Exif").data

        _assert_webp_is_stripped(working, subject="the WebP working copy")

    def test_the_working_copy_clears_the_vp8x_exif_and_xmp_announcement(self) -> None:
        """A surviving ``VP8X`` chunk must not keep announcing a chunk that is gone."""
        raw = _webp_with_exif()
        input_flags = _vp8x_flags(raw)
        assert input_flags is not None and input_flags & _EXIF_FLAG, (
            "the fixture must announce its EXIF chunk through the VP8X flags byte, or this "
            f"row measures nothing; got {input_flags!r}"
        )

        working = _decoded(raw, subject="a WebP carrying Exif").data

        flags = _vp8x_flags(working)
        announced = 0 if flags is None else flags & (_EXIF_FLAG | _XMP_FLAG)
        assert announced == 0, (
            "the working copy must not announce an EXIF or XMP chunk it no longer carries "
            f"(flags 0x{_EXIF_FLAG:02x} and 0x{_XMP_FLAG:02x} must be clear), got the VP8X "
            f"flags byte {flags!r}"
        )

    def test_the_working_copy_keeps_the_input_pixels_and_the_bitstream_bytes(self) -> None:
        """A byte-level strip rewrites the container, never the image."""
        raw = _webp_with_exif()
        working = _decoded(raw, subject="a WebP carrying Exif").data

        with (
            Image.open(io.BytesIO(raw)) as original,
            Image.open(io.BytesIO(working)) as copy,
        ):
            assert copy.size == (1, 1), f"the working copy must stay 1x1, got {copy.size}"
            assert copy.convert("RGB").tobytes() == original.convert("RGB").tobytes(), (
                "a byte-level strip must not change a pixel, got "
                f"{copy.convert('RGB').tobytes()!r} for an input of "
                f"{original.convert('RGB').tobytes()!r}"
            )

        assert _pixel_bitstream(working) == _pixel_bitstream(raw), (
            "the strip must be a RIFF chunk rewrite, never a re-encode: ADR-0018 rejects "
            "re-encoding the pixels to drop the metadata, so the VP8 bitstream must stay "
            "byte-identical to the input's"
        )

    async def test_the_stage_hands_the_engine_stripped_bytes_and_writes_no_gap_line(self) -> None:
        """Both engine calls receive the stripped copy, and a decoded WebP is not a gap."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = _engine(model_set)
        raw = _webp_with_exif()

        try:
            results = await _run_stage(engine, raw, logger=logger, model_set=model_set)
        except MediaRefused as refusal:
            message = (
                "the stage must not refuse a WebP: the byte-level RIFF strip is the mandated "
                f"arm; got {refusal.code.value}: {refusal.reason}"
            )
            raise AssertionError(message) from refusal

        assert len(results) == 1, "one detection is one face result"
        assert len(engine.detect_calls) == 1, "one detection call per image"
        _assert_webp_is_stripped(engine.detect_calls[0], subject="the bytes detect received")
        assert len(engine.embed_calls) == 1, "one embedding call per image"
        _assert_webp_is_stripped(engine.embed_calls[0], subject="the bytes embed_batch received")
        assert records_for(sink, GAP_EVENT) == [], "a decoded container is not a gap"


class TestAWebpWithoutExifIsNeverBroken:
    """U7 — the strip is honest about a WebP that never carried metadata.

    A strip that corrupts a clean WebP would classify a contract-legal upload as
    ``corrupt_image`` (conventions §8.1: unreadable bytes), so the honesty fixture
    must decode to ``MediaFormat.webp`` and must never be refused as corrupt.
    """

    def test_a_webp_saved_without_exif_still_decodes(self) -> None:
        """A clean WebP is decoded as a WebP, never refused as corrupt bytes."""
        raw = _webp_without_exif()
        assert GPS_MARKER not in raw and CAMERA_MARKER not in raw, (
            "the fixture must carry no metadata"
        )
        assert sniff_magic(raw) is MediaFormat.webp, (
            f"the fixture must be a WebP, got {sniff_magic(raw)!r}"
        )

        decoded = _decoded(raw, subject="a WebP saved with no Exif")

        assert decoded.format is MediaFormat.webp, (
            f"a clean WebP must decode as a WebP, got {decoded.format!r}"
        )


# --- The XMP arm and the odd-length chunk pad -------------------------------

#: The XMP packet a camera writes beside its Exif block: the same GPS latitude and
#: the same make, inside RDF, which is the second metadata vector conventions §9
#: names. ``XMP `` is a chunk code of its own, so dropping only ``EXIF`` leaves it.
XMP_PACKET = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
    b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description rdf:about=""'
    b' xmlns:tiff="http://ns.adobe.com/tiff/1.0/"'
    b' xmlns:exif="http://ns.adobe.com/exif/1.0/"'
    b' tiff:Make="ACME Camera" exif:GPSLatitude="52,31.0N"/>'
    b"</rdf:RDF></x:xmpmeta>"
)

#: The odd payload lengths the crafted fixture uses, so both metadata chunks force
#: the one pad byte a RIFF chunk header does not count.
_XMP_PAD_LENGTH = 53
_EXIF_PAD_LENGTH = 29


def _webp_with_exif_and_xmp() -> bytes:
    """Return a decodable 1x1 WebP whose ``EXIF`` and ``XMP `` chunks both carry the leak.

    The pinned wheel writes ``VP8X``, ``VP8 ``, ``EXIF`` and ``XMP `` when both
    keyword arguments are given, and sets both metadata flag bits, so this is the
    fixture the XMP chunk arm and the ``0x04`` bit need to be measurable at all.

    Returns:
        The crafted WebP, 520 bytes on the pinned Pillow 13.0.0 wheel.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (16, 64, 32)).save(
        buffer,
        format="WEBP",
        exif=_exif_with_gps(),
        xmp=XMP_PACKET,
        quality=_FIXTURE_QUALITY,
    )
    return buffer.getvalue()


def _webp_rgba_with_exif_and_xmp() -> bytes:
    """Return a decodable 4x4 **RGBA** WebP carrying both metadata chunks.

    The alpha plane makes the container write an ``ALPH`` chunk and announce it
    through the ``VP8X`` alpha flag, so this fixture is the one where clearing the
    metadata bits and keeping the rest of the flags byte are separable. A strip
    that drops the whole ``VP8X`` chunk, or zeroes its whole flags byte, loses the
    canvas size or the alpha announcement and corrupts the image.

    Returns:
        The crafted WebP, 538 bytes on the pinned Pillow 13.0.0 wheel: the chunks
        ``VP8X``, ``ALPH``, ``VP8 ``, ``EXIF`` and ``XMP ``, with the ``VP8X``
        flags byte ``0x1c``. Its working copy is 102 bytes with flags ``0x10``.

    """
    buffer = io.BytesIO()
    Image.new("RGBA", (4, 4), (16, 64, 32, 128)).save(
        buffer,
        format="WEBP",
        exif=_exif_with_gps(),
        xmp=XMP_PACKET,
        quality=_FIXTURE_QUALITY,
    )
    return buffer.getvalue()


def _vp8x_chunk(flags: int) -> bytes:
    """Return one 10-byte ``VP8X`` chunk announcing a 1x1 canvas with the given flags.

    Args:
        flags: The metadata announcement bits the chunk carries.

    Returns:
        The chunk code, its length and its payload, as the container spec lays them out.

    """
    payload = bytes([flags, 0, 0, 0]) + (0).to_bytes(3, "little") + (0).to_bytes(3, "little")
    return _VP8X + struct.pack("<I", len(payload)) + payload


def _pixel_chunk(data: bytes) -> tuple[bytes, bytes]:
    """Return the ``(kind, payload)`` pair of one WebP payload's pixel chunk.

    Args:
        data: A RIFF/WEBP payload.

    Returns:
        The ``VP8 `` or ``VP8L`` chunk, so a crafted file reuses a real bitstream
        instead of inventing one.

    """
    for kind, payload in _riff_chunks(data):
        if kind in _PIXEL_CHUNKS:
            return kind, payload
    message = f"a WebP payload must carry a pixel chunk, got the chunks {_chunk_kinds(data)}"
    raise AssertionError(message)


def _webp_with_padded_metadata_chunks() -> bytes:
    """Return a 1x1 WebP whose odd-length metadata chunks precede the pixel chunk.

    A RIFF payload pads every odd-length chunk with one byte the chunk length does
    not count, so a walk that steps straight to the next header reads it one byte
    early. Both metadata chunks here are odd-length and sit **before** the pixel
    chunk, which is the only order in which that slip can misread the image.

    Returns:
        The crafted WebP, 184 bytes for the pinned wheel's 46-byte ``VP8 `` chunk.

    """
    pixel_kind, pixel_payload = _pixel_chunk(_webp_without_exif())
    metadata = (
        (b"XMP ", XMP_PACKET[:_XMP_PAD_LENGTH]),
        (b"EXIF", _exif_with_gps()[:_EXIF_PAD_LENGTH]),
    )
    body = bytearray(b"WEBP")
    body += _vp8x_chunk(_EXIF_FLAG | _XMP_FLAG)
    for kind, payload in metadata:
        body += kind + struct.pack("<I", len(payload)) + payload
        body += b"\x00" * (len(payload) % 2)
    body += pixel_kind + struct.pack("<I", len(pixel_payload)) + pixel_payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


class TestTheWebpStripCoversXmp:
    """U9 — the XMP arm and the odd-length chunk pad are strip behaviour, not luck.

    ``_strip_webp`` names two metadata chunks, ``EXIF`` and ``XMP ``, and clears two
    ``VP8X`` bits, ``0x08`` and ``0x04``. The U6 fixture carries only ``EXIF`` and
    announces only ``0x08``, so the XMP half of both rules was unmeasured: dropping
    ``XMP `` from the chunk set left every U6 row green, and so did clearing only the
    EXIF bit. A RIFF chunk whose length is odd is followed by a pad byte the header
    does not count; no U6 row carried one before the pixel chunk, so a walk that
    ignores the pad was unmeasured too. Each row here owns one of those properties.
    """

    def test_the_working_copy_drops_the_xmp_chunk_as_well_as_the_exif_chunk(self) -> None:
        """XMP carries the same GPS and camera fields in RDF, so the strip must drop it."""
        raw = _webp_with_exif_and_xmp()
        assert GPS_MARKER in raw and CAMERA_MARKER in raw, (
            "the fixture must carry the GPS and camera markers, or this row measures nothing"
        )
        input_kinds = _chunk_kinds(raw)
        for metadata_chunk in _METADATA_CHUNKS:
            assert metadata_chunk in input_kinds, (
                f"the fixture must carry the {metadata_chunk!r} chunk, or this row measures "
                f"nothing; got {input_kinds}"
            )

        decoded = _decoded(raw, subject="a WebP carrying Exif and XMP")

        assert decoded.format is MediaFormat.webp, (
            f"the bytes decide the container, got {decoded.format!r}"
        )
        assert (decoded.width, decoded.height) == (1, 1), (
            "the decoded working copy must keep the 1x1 image, got "
            f"{decoded.width}x{decoded.height}"
        )
        working = decoded.data
        _assert_no_metadata(working, subject="the WebP working copy")
        working_kinds = _chunk_kinds(working)
        for metadata_chunk in _METADATA_CHUNKS:
            assert metadata_chunk not in working_kinds, (
                "the working copy must drop every metadata chunk the strip names, not only "
                f"one of them; the {metadata_chunk!r} chunk survived in {working_kinds}"
            )
        with Image.open(io.BytesIO(working)) as image:
            exif = image.getexif()
            pointer = exif.get(GPS_INFO_TAG)
            assert pointer is None, (
                "the working copy must not carry the GPS IFD pointer "
                f"0x{GPS_INFO_TAG:04x}, got {pointer!r}"
            )
            sub_ifd = exif.get_ifd(GPS_INFO_TAG)
            assert sub_ifd == {}, f"the working copy must not carry a GPS sub-IFD, got {sub_ifd!r}"

    def test_the_working_copy_clears_both_vp8x_metadata_bits(self) -> None:
        """A ``VP8X`` chunk announces EXIF through ``0x08`` and XMP through ``0x04``."""
        raw = _webp_with_exif_and_xmp()
        input_flags = _vp8x_flags(raw)
        assert input_flags is not None, "the fixture must carry a VP8X chunk"
        for bit in (_EXIF_FLAG, _XMP_FLAG):
            assert input_flags & bit, (
                f"the fixture must set the 0x{bit:02x} metadata flag, or this row measures "
                f"nothing; got the VP8X flags byte 0x{input_flags:02x}"
            )

        working = _decoded(raw, subject="a WebP carrying Exif and XMP").data

        flags = _vp8x_flags(working)
        announced = 0 if flags is None else flags & (_EXIF_FLAG | _XMP_FLAG)
        shown = "absent" if flags is None else f"0x{flags:02x}"
        assert announced == 0, (
            "the working copy must clear both metadata bits the fixture set "
            f"(0x{_EXIF_FLAG:02x} and 0x{_XMP_FLAG:02x}), got the VP8X flags byte {shown}"
        )

    def test_the_working_copy_keeps_its_vp8x_chunk_and_the_alpha_flag(self) -> None:
        """A ``VP8X`` chunk carries the canvas size and the announcements: keep both.

        Clearing the metadata bits is the whole edit. Dropping the chunk loses the
        canvas size, and zeroing the flags byte loses the alpha, ICC and animation
        announcements, so both are over-strips of an image that has any of them.
        """
        raw = _webp_rgba_with_exif_and_xmp()
        input_kinds = _chunk_kinds(raw)
        assert b"ALPH" in input_kinds, (
            "the fixture must carry an alpha plane, or the alpha flag is vacuous; got "
            f"{input_kinds}"
        )
        input_flags = _vp8x_flags(raw)
        assert input_flags is not None, "the fixture must carry a VP8X chunk"
        for bit in (_ALPHA_FLAG, _EXIF_FLAG, _XMP_FLAG):
            assert input_flags & bit, (
                f"the fixture must set the 0x{bit:02x} flag, or this row measures nothing; "
                f"got the VP8X flags byte 0x{input_flags:02x}"
            )

        decoded = _decoded(raw, subject="an RGBA WebP carrying Exif and XMP")
        assert (decoded.width, decoded.height) == (4, 4), (
            "the decoded working copy must keep the 4x4 image, got "
            f"{decoded.width}x{decoded.height}"
        )
        working = decoded.data

        _assert_no_metadata(working, subject="the RGBA WebP working copy")
        working_flags = _vp8x_flags(working)
        assert working_flags is not None, (
            "the working copy must keep its VP8X chunk: it carries the canvas size and the "
            f"alpha announcement, got the chunks {_chunk_kinds(working)}"
        )
        assert working_flags == _ALPHA_FLAG, (
            "the working copy must clear both metadata bits and keep every other flag bit: "
            f"expected exactly 0x{_ALPHA_FLAG:02x}, got 0x{working_flags:02x}"
        )
        pixel_kind = _pixel_chunk(raw)[0]
        assert _chunk_kinds(working) == [_VP8X, b"ALPH", pixel_kind], (
            "the working copy must drop only the metadata chunks: the VP8X chunk and the "
            f"alpha plane stay, got {_chunk_kinds(working)}"
        )
        with Image.open(io.BytesIO(working)) as image:
            assert image.size == (4, 4), (
                f"the stripped payload must still open as 4x4, got {image.size}"
            )
            assert image.mode == "RGBA", (
                f"the alpha plane must survive the strip, got the mode {image.mode}"
            )

    def test_the_odd_length_pad_keeps_the_pixel_chunk_intact(self) -> None:
        """A metadata chunk of odd length pads one byte; the walk must skip it."""
        raw = _webp_with_padded_metadata_chunks()
        pixel_kind = _pixel_chunk(raw)[0]
        input_kinds = _chunk_kinds(raw)
        assert input_kinds == [_VP8X, b"XMP ", b"EXIF", pixel_kind], (
            "the fixture must put both metadata chunks before the pixel chunk, or a "
            f"misread pad cannot corrupt the image; got {input_kinds}"
        )
        metadata_lengths = [
            len(payload) for kind, payload in _riff_chunks(raw) if kind in _METADATA_CHUNKS
        ]
        assert len(metadata_lengths) == 2 and all(length % 2 for length in metadata_lengths), (
            "both metadata chunks must be odd-length, or the pad path is not exercised; "
            f"got the lengths {metadata_lengths}"
        )

        working = _decoded(raw, subject="a WebP with padded metadata chunks").data

        working_kinds = _chunk_kinds(working)
        for metadata_chunk in _METADATA_CHUNKS:
            assert metadata_chunk not in working_kinds, (
                f"the working copy must carry no {metadata_chunk!r} chunk, got {working_kinds}"
            )
        with Image.open(io.BytesIO(working)) as image:
            assert image.size == (1, 1), (
                f"the stripped payload must still open as 1x1, got {image.size}"
            )
        assert _pixel_bitstream(working) == _pixel_bitstream(raw), (
            "a pad-blind walk misreads the chunk headers, so the pixel chunk must survive "
            "byte-identical to the crafted input's"
        )
        declared = struct.unpack("<I", working[4:8])[0]
        assert declared == len(working) - 8, (
            "the working copy must rewrite the RIFF size field it shortened, got "
            f"{declared} for a {len(working)}-byte payload"
        )
