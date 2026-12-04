"""OP-169 F4 — the byte cap classifies a payload before the unstrippable refusal.

Contract: `docs/CONVENTIONS.md` §9 ("cap decoded pixels and bytes" — the byte cap
runs **before any parse**), §8.1 (`unsupported_format` is an upload-guard gap,
`corrupt_image` is the payload), ADR-0018 D3 (the guard order: `enforce_limits`
applies the byte cap before any parse), D4 (a byte-cap breach is
`corrupt_image`, and an unsupported container is one `warn
media.validation_gap`), D8 (the telemetry split), ADR-0016 D6 (a HEIC/HEIF upload
is reported as an unsupported format, never as corrupt bytes) and ADR-0020 D2
(only HEIC/HEIF stay refused, because WebP, TIFF and AVIF now have a byte-level
strip).

Two defects are pinned here, both measured on the merged trunk:

1. **The order.** `decode_image` consults `_UNSTRIPPABLE_FORMATS` before
   `enforce_limits`, so a HEIC/HEIF payload one byte over the cap answers
   `unsupported_format` — an upload-guard gap, logged `warn
   media.validation_gap` — instead of `corrupt_image`. D3 puts the cap before
   any parse of the container, so for an allow-listed payload a byte-cap breach
   answers `corrupt_image`; an unrecognised magic is still `unsupported_format`
   whatever its size, because the sniff — the container question — is what runs
   first. An over-cap PNG and an over-cap TIFF are the controls: both answer
   `corrupt_image` today, so within the allow-list the cap is the discriminator
   and the container is not. (The TIFF control also proves the refusal set no
   longer contains TIFF, which ADR-0020 D2 made a supported container.)

2. **The signal.** The refusal does not name the container, and the gap line
   carries only `code` (`src/openpic_worker/pipeline/faces.py`), so "not
   allow-listed" and "allow-listed but unstrippable" are indistinguishable to an
   operator. Decision card `t_bfb598e5` gives `MediaRefused` an optional
   `format: MediaFormat | None`, set by `decode_image` whenever `sniff_magic`
   identified the container, and the gap line logs it.

Scope note, so this module is not re-scoped by accident: ADR-0016 D6's live arm is
pinned unchanged — an **in-cap** HEIC is `unsupported_format` with the exact
reason below. This module reads that sentence as scoped to a payload the caps
admit, because ADR-0018 D3/D4 (the later record) classify a payload over the byte
cap as `corrupt_image` whatever allow-listed container it sniffs as; an
unrecognised magic is `unsupported_format` whatever its size (see defect 1). A
literal reading of D6 forbids the over-cap arm; the GREEN that lands this
behaviour owes ADR-0016 a dated amendment. This module mints no record: the card
carries `Consumes: none`.

The landed allow-list, WebP and TIFF/AVIF specs are not edited or duplicated
here; this module only adds the arms those specs do not own.
"""

from __future__ import annotations

import io
import struct
from typing import TYPE_CHECKING

import pytest
from factories import build_face_settings
from fixtures.inference_contract import build_model_set, memory_logger
from fixtures.log_records import records_for
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.media.decode import decode_image
from openpic_worker.media.guards import (
    DEFAULT_MEDIA_LIMITS,
    MediaFormat,
    MediaLimits,
    MediaRefused,
    sniff_magic,
)
from openpic_worker.pipeline.faces import GAP_EVENT, detect_and_embed
from PIL import Image

if TYPE_CHECKING:
    from openpic_worker.contracts.inference import FaceDetection, FaceEmbedding
    from openpic_worker.logging.memory_sink import MemorySink

pytestmark = pytest.mark.unit

#: The one-line reason an allow-listed container that cannot be stripped answers with.
UNSTRIPPABLE_REASON = "the container is allow-listed but its metadata cannot be stripped"

#: The pixel cap the over-cap rows admit: the breach under test is the byte cap.
ADMITTED_MAX_PIXELS = 50_000_000

#: The "the attribute is absent" sentinel, so a missing field fails as an assertion.
_ABSENT: object = object()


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


def _pillow_image(fmt: str) -> bytes:
    """Return a real 1x1 image in one container Pillow writes.

    Args:
        fmt: The Pillow format name, e.g. ``"PNG"`` or ``"TIFF"``.

    Returns:
        The encoded payload, so the control rows measure a genuine image rather
        than a header-shaped stub.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (16, 64, 32)).save(buffer, format=fmt)
    return buffer.getvalue()


def _cap_one_byte_short(raw: bytes) -> MediaLimits:
    """Return the caps that refuse ``raw`` on its length and admit its pixels.

    Args:
        raw: The payload the cap is measured against.

    Returns:
        The caps whose byte cap ``raw`` breaches by exactly one byte.

    """
    return MediaLimits(max_bytes=len(raw) - 1, max_pixels=ADMITTED_MAX_PIXELS)


class _UnusedEngine:
    """A stage engine that fails the spec if a refused payload reaches inference."""

    async def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Fail: a refused payload must spend no inference.

        Args:
            image: The working copy that reached the detector.

        Raises:
            AssertionError: Always, because a refused payload has no working copy.

        """
        message = f"a refused payload must spend no inference, got {len(image)} bytes"
        raise AssertionError(message)

    async def embed_batch(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Fail: a refused payload must spend no inference.

        Args:
            image: The working copy that reached the embedder.
            detections: The faces that would have been embedded.

        Raises:
            AssertionError: Always, because a refused payload has no working copy.

        """
        message = (
            f"a refused payload must spend no inference, got {len(image)} bytes "
            f"and {len(detections)} faces"
        )
        raise AssertionError(message)


async def _refuse_at_the_stage(
    raw: bytes, *, limits: MediaLimits = DEFAULT_MEDIA_LIMITS
) -> tuple[MediaRefused, MemorySink]:
    """Run the face stage over a payload it must refuse, and return what it reported.

    Args:
        raw: The untrusted payload.
        limits: The caps the stage applies.

    Returns:
        The refusal the stage raised, and the sink the stage logged to.

    """
    logger, sink = memory_logger()
    with pytest.raises(MediaRefused) as caught:
        await detect_and_embed(
            _UnusedEngine(),
            raw,
            model_set=build_model_set(),
            settings=build_face_settings(),
            logger=logger,
            limits=limits,
        )
    return caught.value, sink


class TestTheByteCapClassifiesBeforeTheContainerIsConsulted:
    """D3 — for an allow-listed container, a payload over the byte cap is a cap breach.

    The two HEIC/HEIF rows are the defect; the PNG and TIFF rows are the controls
    that prove that, within the allow-list, the cap and not the container is what
    the answer discriminates on.
    """

    def test_an_over_cap_heic_is_refused_as_corrupt_image(self) -> None:
        """A HEIC one byte over the cap is unreadable bytes, not an upload-guard gap."""
        raw = _isobmff(b"heic")
        assert sniff_magic(raw) is MediaFormat.heic, "the fixture must sniff as a HEIC container"

        with pytest.raises(MediaRefused) as caught:
            decode_image(raw, limits=_cap_one_byte_short(raw))

        assert caught.value.code is ErrorCode.corrupt_image, (
            "the byte cap runs before any parse (ADR-0018 D3), so an over-cap HEIC is "
            f"corrupt_image, got {caught.value.code.value}: {caught.value.reason}"
        )
        assert "byte cap" in caught.value.reason, (
            f"the refusal must name the byte cap it breached, got {caught.value.reason!r}"
        )

    def test_an_over_cap_heif_is_refused_as_corrupt_image(self) -> None:
        """A HEIF one byte over the cap is unreadable bytes, not an upload-guard gap."""
        raw = _isobmff(b"mif1")
        assert sniff_magic(raw) is MediaFormat.heif, "the fixture must sniff as a HEIF container"

        with pytest.raises(MediaRefused) as caught:
            decode_image(raw, limits=_cap_one_byte_short(raw))

        assert caught.value.code is ErrorCode.corrupt_image, (
            "the byte cap runs before any parse (ADR-0018 D3), so an over-cap HEIF is "
            f"corrupt_image, got {caught.value.code.value}: {caught.value.reason}"
        )
        assert "byte cap" in caught.value.reason, (
            f"the refusal must name the byte cap it breached, got {caught.value.reason!r}"
        )

    def test_an_over_cap_png_is_refused_as_corrupt_image(self) -> None:
        """Control: a container nothing refuses on metadata still answers the cap."""
        raw = _pillow_image("PNG")
        assert sniff_magic(raw) is MediaFormat.png, "the fixture must sniff as a PNG container"

        with pytest.raises(MediaRefused) as caught:
            decode_image(raw, limits=_cap_one_byte_short(raw))

        assert caught.value.code is ErrorCode.corrupt_image, (
            "the byte cap is the discriminator for a container with a working strip, got "
            f"{caught.value.code.value}: {caught.value.reason}"
        )

    def test_an_over_cap_tiff_is_refused_as_corrupt_image(self) -> None:
        """Control: TIFF left the refusal set, so the cap classifies it like a PNG."""
        raw = _pillow_image("TIFF")
        assert sniff_magic(raw) is MediaFormat.tiff, "the fixture must sniff as a TIFF container"

        with pytest.raises(MediaRefused) as caught:
            decode_image(raw, limits=_cap_one_byte_short(raw))

        assert caught.value.code is ErrorCode.corrupt_image, (
            "a TIFF is a supported container (ADR-0020 D2), so an over-cap TIFF is a cap "
            f"breach, got {caught.value.code.value}: {caught.value.reason}"
        )

    async def test_an_over_cap_heic_is_not_reported_as_a_validation_gap(self) -> None:
        """A cap breach is not an upload-guard gap, so the warn gap line must not appear."""
        raw = _isobmff(b"heic")

        refusal, sink = await _refuse_at_the_stage(raw, limits=_cap_one_byte_short(raw))

        assert refusal.code is ErrorCode.corrupt_image, (
            f"an over-cap HEIC is a cap breach, got {refusal.code.value}: {refusal.reason}"
        )
        gap_lines = [record.model_dump() for record in records_for(sink, GAP_EVENT)]
        assert gap_lines == [], (
            "a cap breach is not an upload-guard gap, so `warn media.validation_gap` must "
            f"not be emitted; the sink carried {gap_lines}"
        )


class TestTheInCapRefusalStillNamesAnAllowListedContainer:
    """D6 — a HEIC the caps admit stays an upload-guard gap, and it names the container."""

    def test_an_in_cap_heic_is_refused_as_an_unsupported_format(self) -> None:
        """The contracted reason text is pinned, so the gap stays greppable."""
        raw = _isobmff(b"heic")

        with pytest.raises(MediaRefused) as caught:
            decode_image(raw)

        assert caught.value.code is ErrorCode.unsupported_format, (
            "a contract-legal HEIC upload is an upload-guard gap, got "
            f"{caught.value.code.value}: {caught.value.reason}"
        )
        assert caught.value.reason == UNSTRIPPABLE_REASON, (
            "the refusal must answer the one-line reason the taxonomy maps to, got "
            f"{caught.value.reason!r}"
        )

    def test_the_in_cap_heic_refusal_names_the_container(self) -> None:
        """The refusal carries the container `sniff_magic` identified."""
        raw = _isobmff(b"heic")

        with pytest.raises(MediaRefused) as caught:
            decode_image(raw)

        named = getattr(caught.value, "format", _ABSENT)
        assert named is MediaFormat.heic, (
            "the refusal must name the container it refused so the two gap causes stay "
            f"distinguishable, got {named!r}"
        )


class TestTheValidationGapLineTellsTheTwoCausesApart:
    """D4/D8 — the one warn line carries the container, or carries none."""

    @pytest.mark.parametrize(
        ("brand", "container"),
        [(b"heic", "heic"), (b"mif1", "heif")],
        ids=["heic", "heif"],
    )
    async def test_the_gap_line_names_an_unstrippable_container(
        self, brand: bytes, container: str
    ) -> None:
        """An allow-listed container that cannot be stripped is named on the warn line."""
        refusal, sink = await _refuse_at_the_stage(_isobmff(brand))

        assert refusal.code is ErrorCode.unsupported_format, (
            f"an in-cap HEIC/HEIF upload is a gap, got {refusal.code.value}: {refusal.reason}"
        )
        lines = records_for(sink, GAP_EVENT)
        assert len(lines) == 1, f"a refused container is one warn line, got {len(lines)}"
        assert lines[0].level == "warn"
        dumped = lines[0].model_dump()
        assert dumped.get("code") == ErrorCode.unsupported_format.value, (
            f"the gap line must name the code it was refused with, got {dumped.get('code')!r}"
        )
        assert dumped.get("format") == container, (
            "the gap line must name the allow-listed container that cannot be stripped, so an "
            f"operator can tell it from an unknown container, got {dumped.get('format')!r}"
        )

    def test_an_unknown_container_refusal_names_no_format(self) -> None:
        """A container the allow-list does not name carries no format on the refusal."""
        with pytest.raises(MediaRefused) as caught:
            decode_image(b"\x00\x01\x02\x03")

        assert caught.value.code is ErrorCode.unsupported_format, (
            "an unnamed container is an upload-guard gap, got "
            f"{caught.value.code.value}: {caught.value.reason}"
        )
        named = getattr(caught.value, "format", _ABSENT)
        assert named is None, f"an unidentified container has no format to name, got {named!r}"

    async def test_the_gap_line_for_an_unknown_container_names_no_format(self) -> None:
        """The warn line for an unknown container carries no container field."""
        refusal, sink = await _refuse_at_the_stage(b"\x00\x01\x02\x03")

        assert refusal.code is ErrorCode.unsupported_format, (
            "an unnamed container is an upload-guard gap, got "
            f"{refusal.code.value}: {refusal.reason}"
        )
        lines = records_for(sink, GAP_EVENT)
        assert len(lines) == 1, f"a refused container is one warn line, got {len(lines)}"
        assert lines[0].level == "warn"
        dumped = lines[0].model_dump()
        assert dumped.get("code") == ErrorCode.unsupported_format.value, (
            f"the gap line must name the code it was refused with, got {dumped.get('code')!r}"
        )
        assert dumped.get("format", None) is None, (
            "a container the allow-list does not name has no format to carry, so the line must "
            f"omit it or hold None, got {dumped.get('format')!r}"
        )
