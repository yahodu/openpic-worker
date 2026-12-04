"""The one place untrusted bytes become an image: sniff, cap, strip, then decode.

Contract: `docs/CONVENTIONS.md` §9 (sniff the magic, cap the bytes and the pixels,
strip EXIF before any analysis) and §8.1 (a refusal is a taxonomy code), plus
`docs/API Contract.md` §5.1.1 (the allow-list and ``maxFileBytes``) and ADR-0018 D3
(the guard order) and D4 (the code mapping).

The order is the security property, not an implementation detail: ``sniff_magic``
identifies the container first, and a payload whose magic it does not recognise is
``unsupported_format`` whatever its size. An allow-listed payload then meets the
byte cap **before any parse** and before the unstrippable-container refusal, so one
over the byte cap is a ``corrupt_image`` cap breach even when it is HEIC/HEIF; the
pixel cap runs on the measured header **before the pixel decode**, and only the
stripped working copy is decoded. A container the strip cannot cover (HEIC/HEIF,
whose metadata needs a HEIF plugin to strip) is refused as ``unsupported_format``
once the byte cap has admitted it, because no stripped working copy of it exists and
its GPS fields must not reach the engine (conventions §9, ADR-0016 D6 and its
amendment of 2026-12-04). Every refusal raised after the sniff carries the
container it identified. `ImageDecoder` is the seam that lets a spec prove that
order and inject a transient failure without a real bomb; a real 3-gigapixel
payload is the attack, not a fixture.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import NoReturn, Protocol

from PIL import Image

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.media.guards import (
    DEFAULT_MEDIA_LIMITS,
    MediaFormat,
    MediaLimits,
    MediaRefused,
    enforce_limits,
    sniff_magic,
    strip_exif,
)

__all__ = [
    "DEFAULT_DECODER",
    "DecodedImage",
    "ImageDecoder",
    "PillowDecoder",
    "decode_image",
]

#: The one-line reasons the code mapping answers with (ADR-0018 D4).
_UNSUPPORTED_CONTAINER = "the payload is not a container the upload allow-list names"
_UNSTRIPPABLE_CONTAINER = "the container is allow-listed but its metadata cannot be stripped"
_UNREADABLE_HEADER = "the image header cannot be read"
_UNREADABLE_PIXELS = "the image pixels cannot be decoded"
_HEADER_TIMEOUT = "the decoder timed out while measuring the image header"
_HEADER_OOM = "the decoder ran out of memory while measuring the image header"
_PIXEL_TIMEOUT = "the decoder timed out while decoding the image pixels"
_PIXEL_OOM = "the decoder ran out of memory while decoding the image pixels"

#: Allow-listed containers no stripped working copy exists for: JPEG, PNG, WebP,
#: TIFF and AVIF all have a byte-level strip, so only the HEIF pair is refused
#: rather than handed on with GPS (ADR-0016 D6, ADR-0020 D2).
_UNSTRIPPABLE_FORMATS = frozenset({MediaFormat.heic, MediaFormat.heif})


class ImageDecoder(Protocol):
    """The decode seam: a header measurement, then the pixel decode (ADR-0018 D3)."""

    def measure(self, raw: bytes) -> tuple[int, int]:
        """Return the ``(width, height)`` the container header declares.

        Args:
            raw: The payload to measure; it must not allocate the pixel buffer.

        Returns:
            The declared dimensions in pixels.

        """
        ...

    def decode(self, raw: bytes) -> None:
        """Decode the pixel buffer, so a truncated stream is refused here.

        Args:
            raw: The payload to decode.

        """
        ...


class PillowDecoder:
    """The Pillow decoder: ``Image.open`` reads the header, then ``load`` decodes."""

    def measure(self, raw: bytes) -> tuple[int, int]:
        """Return the dimensions Pillow reads from the header alone.

        Args:
            raw: The payload to measure.

        Returns:
            The declared ``(width, height)``.

        """
        with Image.open(io.BytesIO(raw)) as image:
            return image.size

    def decode(self, raw: bytes) -> None:
        """Decode the pixel buffer, so a truncated stream raises from Pillow.

        Args:
            raw: The payload to decode.

        """
        with Image.open(io.BytesIO(raw)) as image:
            image.load()


#: The decoder production uses; a spec injects its own seam instead.
DEFAULT_DECODER: ImageDecoder = PillowDecoder()


@dataclass(frozen=True, slots=True)
class DecodedImage:
    """One decoded working copy: its container, dimensions and stripped bytes."""

    format: MediaFormat
    width: int
    height: int
    data: bytes

    @property
    def pixel_count(self) -> int:
        """Return the pixel count the cap was measured on.

        Returns:
            ``width * height``.

        """
        return self.width * self.height


def decode_image(
    raw: bytes,
    *,
    declared_mime: str | None = None,
    limits: MediaLimits = DEFAULT_MEDIA_LIMITS,
    decoder: ImageDecoder = DEFAULT_DECODER,
) -> DecodedImage:
    """Turn untrusted bytes into a stripped, bounded working copy.

    ``sniff_magic`` identifies the container first, so an unrecognised payload is
    ``unsupported_format`` whatever its size. An allow-listed payload then meets the
    byte cap before any parse and before the unstrippable-container refusal, so an
    over-cap one is a ``corrupt_image`` cap breach (HEIC/HEIF included); the pixel
    cap runs on the measured header before the pixel decode, and the strip runs
    before the decode, so the returned bytes carry no metadata. A HEIC/HEIF payload
    the caps admit is refused instead, because its metadata cannot be stripped
    without a HEIF plugin, so it never yields a working copy (ADR-0016 D6 and its
    amendment of 2026-12-04).

    Args:
        raw: The untrusted payload.
        declared_mime: The MIME type a caller declared; audit data only, never
            identity, so it is not consulted.
        limits: The caps to apply.
        decoder: The decode seam; production uses Pillow.

    Returns:
        The decoded working copy, with the stripped bytes the engine must receive.

    Raises:
        MediaRefused: ``unsupported_format`` for a container outside the allow-list
            or an in-cap HEIC/HEIF payload, ``corrupt_image`` for an unreadable body
            or a cap breach (an over-cap HEIC/HEIF included), ``inference_timeout``
            for a timeout and ``oom`` for an exhausted memory. A refusal raised after
            the sniff carries the container it identified in ``format``.

    """
    del declared_mime
    media_format = sniff_magic(raw)
    if media_format is None:
        raise MediaRefused(ErrorCode.unsupported_format, _UNSUPPORTED_CONTAINER)
    try:
        enforce_limits(raw, 0, limits=limits)
        if media_format in _UNSTRIPPABLE_FORMATS:
            _refuse_unstrippable()
        width, height = _measure(decoder, raw)
        enforce_limits(raw, width * height, limits=limits)
        working_copy = strip_exif(raw)
        _decode(decoder, working_copy)
    except MediaRefused as refusal:
        refusal.format = media_format
        raise
    return DecodedImage(format=media_format, width=width, height=height, data=working_copy)


def _refuse_unstrippable() -> NoReturn:
    """Refuse an allow-listed container no byte-level strip can sanitise.

    Raises:
        MediaRefused: ``unsupported_format`` with the contracted one-line reason.

    """
    raise MediaRefused(ErrorCode.unsupported_format, _UNSTRIPPABLE_CONTAINER)


def _measure(decoder: ImageDecoder, raw: bytes) -> tuple[int, int]:
    """Measure the header, mapping a failure onto the taxonomy.

    Args:
        decoder: The decode seam.
        raw: The payload to measure.

    Returns:
        The declared ``(width, height)``.

    Raises:
        MediaRefused: The mapped refusal.

    """
    try:
        return decoder.measure(raw)
    except TimeoutError as failure:
        raise MediaRefused(ErrorCode.inference_timeout, _HEADER_TIMEOUT) from failure
    except MemoryError as failure:
        raise MediaRefused(ErrorCode.oom, _HEADER_OOM) from failure
    except OSError as failure:
        raise MediaRefused(ErrorCode.corrupt_image, _UNREADABLE_HEADER) from failure


def _decode(decoder: ImageDecoder, raw: bytes) -> None:
    """Decode the pixels, mapping a failure onto the taxonomy.

    ``TimeoutError`` is an ``OSError``, so it is mapped before the ``OSError`` arm
    (ADR-0018 D4).

    Args:
        decoder: The decode seam.
        raw: The stripped payload to decode.

    Raises:
        MediaRefused: The mapped refusal.

    """
    try:
        decoder.decode(raw)
    except TimeoutError as failure:
        raise MediaRefused(ErrorCode.inference_timeout, _PIXEL_TIMEOUT) from failure
    except MemoryError as failure:
        raise MediaRefused(ErrorCode.oom, _PIXEL_OOM) from failure
    except OSError as failure:
        raise MediaRefused(ErrorCode.corrupt_image, _UNREADABLE_PIXELS) from failure
