"""The selfie quality gate: one pure verdict over the detections and the pixels.

Contract: `docs/API Contract.md` §10.3.3 (a refusal is a taxonomy verdict, not an
exception), `docs/Notification and Database Design.md` §16.4 (the selfie's
``quality`` block and the brightness signal) and §17.3 (the detector's quality
signals), and `docs/CONVENTIONS.md` §7 (every bound is a configured knob) and
§8.1, plus ADR-0026 (the quality refusal and the attendee reason) and ADR-0014
(an unmeasured value is absent, so an unmeasured blur is a refusal and never a
pass).

The gate is a pure function of the detector's answer and the decoded pixels, so
"this photograph is refused" is unit-testable without a model. The reason it
returns is the wire vocabulary the server derives the attendee-facing detail
from: ``no_face_detected``, ``multiple_faces`` or ``low_quality``. The gate adds
no third wire fact.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openpic_worker.config.settings import Settings
    from openpic_worker.contracts.inference import FaceDetection
    from openpic_worker.contracts.work_items import FaceSettings

__all__ = [
    "LOW_QUALITY",
    "MULTIPLE_FACES",
    "NO_FACE_DETECTED",
    "QualityVerdict",
    "evaluate_quality",
    "mean_luminance",
]

#: The reason tokens ADR-0026 fixes: the server derives the same three.
NO_FACE_DETECTED = "no_face_detected"
MULTIPLE_FACES = "multiple_faces"
LOW_QUALITY = "low_quality"

#: The top of the 8-bit luminance scale, so the mean becomes a 0..1 score.
_LUMINANCE_MAX = 255.0


@dataclass(frozen=True, slots=True)
class QualityVerdict:
    """What the gate decided about one photograph."""

    face_count: int
    accepted: bool
    reason: str | None
    face: FaceDetection | None


def evaluate_quality(
    detections: Sequence[FaceDetection],
    image: bytes,
    *,
    face_settings: FaceSettings,
    settings: Settings,
) -> QualityVerdict:
    """Decide whether one selfie may be embedded and matched.

    The detector floor is the platform's, so a face below it is not a candidate.
    Zero candidates is a refusal with reason ``no_face_detected``; more than one
    is ``multiple_faces``; exactly one is measured against the configured face
    size, blur floor and brightness band, and a miss is ``low_quality``.

    Args:
        detections: Every face the detector found in the image.
        image: The decoded, stripped working copy the brightness is measured on.
        face_settings: The platform tunables, whose ``min_det_score`` is the floor.
        settings: The boot settings carrying the gate's four bounds.

    Returns:
        The verdict, with the accepted face when the gate accepted the photo.

    """
    kept = tuple(face for face in detections if face.score >= face_settings.min_det_score)
    if not kept:
        return QualityVerdict(face_count=0, accepted=False, reason=NO_FACE_DETECTED, face=None)
    if len(kept) > 1:
        return QualityVerdict(
            face_count=len(kept), accepted=False, reason=MULTIPLE_FACES, face=None
        )
    face = kept[0]
    if not _face_is_usable(face, image, settings=settings):
        return QualityVerdict(face_count=1, accepted=False, reason=LOW_QUALITY, face=None)
    return QualityVerdict(face_count=1, accepted=True, reason=None, face=face)


def mean_luminance(image: bytes) -> float:
    """Return one decoded image's mean luminance as a fraction of one.

    Args:
        image: The decoded, stripped working copy.

    Returns:
        The mean of the luminance channel, in ``0.0``-``1.0``.

    """
    with Image.open(io.BytesIO(image)) as opened:
        histogram = opened.convert("L").histogram()
    pixels = sum(histogram)
    if pixels == 0:
        return 0.0
    total = sum(value * count for value, count in enumerate(histogram))
    return total / (pixels * _LUMINANCE_MAX)


def _face_is_usable(face: FaceDetection, image: bytes, *, settings: Settings) -> bool:
    """Return whether the one face meets the configured size, blur and brightness.

    Args:
        face: The single detected face.
        image: The decoded working copy.
        settings: The boot settings carrying the gate's bounds.

    Returns:
        ``True`` when every bound accepts the face.

    """
    box = face.box
    if min(box.width, box.height) < settings.selfie_min_face_pixels:
        return False
    if face.blur_score is None or face.blur_score < settings.selfie_min_blur_score:
        return False
    brightness = mean_luminance(image)
    return settings.selfie_brightness_min <= brightness <= settings.selfie_brightness_max
