"""Deterministic image payloads the thumbnail specs are built from.

Contract: `docs/CONVENTIONS.md` §3 (a fixture is deterministic: fixed pixels, no
wall clock and no unseeded entropy) and §9 (untrusted media: the payloads here are
the container shapes the upload route allow-lists). The derivative's starting
geometry and the orientation rule come from
`docs/Thumbnail Generation and Cache flow.md` §4.3 and §41, and ADR-0022 fixes how
the orientation tag is honoured.

Every pixel is written from integer arithmetic instead of a random stream, so a
payload is byte-identical across runs; a size the adaptive quality loop observes is
therefore stable for one libwebp build. The tagged payloads carry a distinctive
camera make, model, artist and a GPS block, so a spec can prove that none of them
survives into a derivative.
"""

from __future__ import annotations

import io
import struct
import zlib

from PIL import Image

__all__ = [
    "ARTIST_MARKER",
    "CAMERA_MAKE",
    "CAMERA_MODEL",
    "GPS_LATITUDE",
    "GPS_LONGITUDE",
    "JPEG_QUALITY",
    "ORIENTATION_TAG",
    "PIXEL_BOMB_SIDE",
    "garbage_jpeg",
    "marker_png",
    "pixel_bomb_png",
    "solid_jpeg",
    "solid_png",
    "tagged_jpeg",
    "tagged_png",
    "texture_jpeg",
    "texture_png",
    "unreadable_jpeg",
    "watermark_png",
]

#: The TIFF/Exif tag ids the tagged payloads carry (orientation lives in `APP1`).
ORIENTATION_TAG = 0x0112
_MAKE_TAG = 0x010F
_MODEL_TAG = 0x0110
_ARTIST_TAG = 0x013B
_GPS_IFD = 0x8825

#: The camera and author values a derivative must not carry, in any spelling.
CAMERA_MAKE = "OpenPicSpecCam"
CAMERA_MODEL = "OpenPicSpecModel"
ARTIST_MARKER = "Spec Artist"

#: The GPS position the tagged payloads declare.
GPS_LATITUDE = (52.0, 30.0, 12.0)
GPS_LONGITUDE = (13.0, 24.0, 36.0)

#: The JPEG quality every lossless-agnostic fixture is encoded at.
JPEG_QUALITY = 95

#: The PNG signature every crafted PNG opens with.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: The header a pixel bomb declares: 144 megapixels, four times the shipped cap.
PIXEL_BOMB_SIDE = 12_000


def texture(width: int, height: int) -> Image.Image:
    """Return a deterministic high-frequency RGB texture.

    A solid colour compresses to almost nothing at any quality, so a spec that
    measures the adaptive quality loop needs pixels a WebP encoder cannot flatten.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.

    Returns:
        The texture, RGB, with every pixel derived from its own coordinates.

    """
    pixels = bytearray()
    for y in range(height):
        for x in range(width):
            pixels.extend(
                ((x * 37 + y * 61) % 256, (x * 91 + y * 17) % 256, (x * 13 + y * 47) % 256)
            )
    return Image.frombytes("RGB", (width, height), bytes(pixels))


def texture_jpeg(width: int, height: int, *, quality: int = JPEG_QUALITY) -> bytes:
    """Return the texture encoded as a JPEG.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        quality: The JPEG quality to encode at.

    Returns:
        The encoded payload.

    """
    return _encode(texture(width, height), "JPEG", quality)


def texture_png(width: int, height: int) -> bytes:
    """Return the texture encoded as a PNG.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.

    Returns:
        The encoded payload.

    """
    return _encode(texture(width, height), "PNG")


def solid_jpeg(
    width: int, height: int, colour: tuple[int, int, int], *, quality: int = JPEG_QUALITY
) -> bytes:
    """Return one solid colour, encoded as a JPEG.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        colour: The RGB value every pixel carries.
        quality: The JPEG quality to encode at.

    Returns:
        The encoded payload.

    """
    return _encode(Image.new("RGB", (width, height), colour), "JPEG", quality)


def solid_png(width: int, height: int, colour: tuple[int, int, int]) -> bytes:
    """Return one solid colour, encoded as a lossless PNG.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        colour: The RGB value every pixel carries.

    Returns:
        The encoded payload, whose decoded pixels are exactly the colour.

    """
    return _encode(Image.new("RGB", (width, height), colour), "PNG")


def marker_png(
    width: int,
    height: int,
    *,
    left: int,
    top: int,
    side: int,
    background: tuple[int, int, int] = (0, 0, 0),
    colour: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    """Return a lossless image with one bright square on a dark background.

    The square is how a spec observes which way the pixels ended up: a lossless
    container keeps its edges exact, so a mean over a block inside it is either the
    marker or the background.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        left: The marker's left edge.
        top: The marker's top edge.
        side: The marker's side, in pixels.
        background: The RGB value of the field around the marker.
        colour: The RGB value of the marker.

    Returns:
        The encoded PNG payload.

    """
    image = Image.new("RGB", (width, height), background)
    patch = Image.new("RGB", (side, side), colour)
    image.paste(patch, (left, top))
    return _encode(image, "PNG")


def tagged_png(image: Image.Image, *, orientation: int) -> bytes:
    """Return one image as a PNG carrying the camera, GPS and orientation tags.

    Args:
        image: The pixels to encode.
        orientation: The Exif orientation the file declares.

    Returns:
        The encoded payload, lossless, so a marker's edges stay exact.

    """
    return _tagged(image, "PNG", None, orientation=orientation)


def tagged_jpeg(image: Image.Image, *, orientation: int) -> bytes:
    """Return one image as a JPEG carrying the camera, GPS and orientation tags.

    Args:
        image: The pixels to encode.
        orientation: The Exif orientation the file declares.

    Returns:
        The encoded payload, in the container a phone writes.

    """
    return _tagged(image, "JPEG", JPEG_QUALITY, orientation=orientation)


def watermark_png(side: int, colour: tuple[int, int, int] = (0, 0, 0)) -> bytes:
    """Return a square, opaque watermark asset.

    Args:
        side: The asset's side in pixels.
        colour: The RGB value every asset pixel carries.

    Returns:
        The encoded PNG payload.

    """
    return _encode(Image.new("RGB", (side, side), colour), "PNG")


def pixel_bomb_png(*, side: int = PIXEL_BOMB_SIDE) -> bytes:
    """Return a PNG whose header declares a rectangle no cap admits.

    The body is one row, so only a decoder that allocates before it measures the
    header ever pays for the declared size.

    Args:
        side: The declared side, in pixels; the square is ``side`` on each side.

    Returns:
        The crafted payload, with a valid signature, IHDR and one IDAT row.

    """
    header = struct.pack(">IIBBBBB", side, side, 8, 6, 0, 0, 0)
    one_row = zlib.compress(b"\x00" + b"\x10\x20\x30\xff")
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", one_row)
        + _png_chunk(b"IEND", b"")
    )


def unreadable_jpeg() -> bytes:
    """Return a payload the sniffer accepts and the decoder cannot read.

    Returns:
        The bytes, which open with the JPEG start-of-image marker and then stop.

    """
    return b"\xff\xd8\xff\xe0openpic-thumbnail-spec-not-an-image"


def garbage_jpeg() -> bytes:
    """Return a payload no allow-listed container describes.

    Returns:
        The bytes, which carry no recognisable signature at all.

    """
    return b"openpic-thumbnail-spec-garbage"


def _tagged(
    image: Image.Image,
    image_format: str,
    quality: int | None,
    *,
    orientation: int,
) -> bytes:
    """Encode one image with the camera, GPS and orientation tags attached.

    Args:
        image: The pixels to encode.
        image_format: The Pillow format name to write.
        quality: The JPEG quality, or ``None`` for a lossless container.
        orientation: The Exif orientation the file declares.

    Returns:
        The encoded payload.

    """
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    exif[_MAKE_TAG] = CAMERA_MAKE
    exif[_MODEL_TAG] = CAMERA_MODEL
    exif[_ARTIST_TAG] = ARTIST_MARKER
    gps = exif.get_ifd(_GPS_IFD)
    gps[1] = "N"
    gps[2] = GPS_LATITUDE
    gps[3] = "E"
    gps[4] = GPS_LONGITUDE
    buffer = io.BytesIO()
    if quality is None:
        image.save(buffer, format=image_format, exif=exif)
    else:
        image.save(buffer, format=image_format, quality=quality, exif=exif)
    return buffer.getvalue()


def _encode(image: Image.Image, image_format: str, quality: int | None = None) -> bytes:
    """Encode one image in one container.

    Args:
        image: The pixels to encode.
        image_format: The Pillow format name to write.
        quality: The JPEG quality, or ``None`` for a lossless container.

    Returns:
        The encoded payload.

    """
    buffer = io.BytesIO()
    if quality is None:
        image.save(buffer, format=image_format)
    else:
        image.save(buffer, format=image_format, quality=quality)
    return buffer.getvalue()


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    """Return one PNG chunk, CRC included.

    Args:
        kind: The four-byte chunk type, e.g. ``b"IHDR"``.
        payload: The chunk's data.

    Returns:
        The chunk bytes, so the crafted payload stays a legal PNG to a header reader.

    """
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)
