"""The preprocessing profiles: one per shipped role, selected by role and registry source.

Contract: ADR-0017 §2 (a profile is selected by ``(role, source.repo)``, and a missing or
unknown source is refused before a session exists), §4 (four profiles, one per shipped
role, and every numeric constant carries a citation to the pack's own preprocessing) and
§7 (the session options the profiles inform). The numbers are the vendor's, taken from the
pack's public model-zoo modules — ``scrfd.py`` (``input_mean = 127.5``,
``input_std = 128.0``, the top-left letterbox, ``nms_thresh = 0.4``, ``det_thresh =
0.5``, ``fmc == 3`` with two anchors on strides 8/16/32), ``landmark.py`` and
``attribute.py`` (``input_mean = 127.5``, ``input_std = 128.0``,
``_scale = input_size / (max(w, h) * 1.5)``) and ``arcface_onnx.py``
(``input_mean = 127.5``, ``input_std = 127.5``).

A guessed constant silently degrades every embedding, so each one is a citation rather
than a default (ADR-0017 §4). Nothing here imports a vendor runtime: a profile is data,
and the merge gate reads it without the extra (ADR-0016).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openpic_worker.contracts.work_items import FaceModelRole
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.contracts.work_items import ModelSource

__all__ = [
    "ANTELOPEV2_REPO",
    "MODEL_PROFILES",
    "CropProfile",
    "DetectionProfile",
    "select_profile",
]

#: The pack repository the four shipped profiles belong to (schema §17.2,
#: ``source.repo``; `docs/Notification and Database Design.md`).
ANTELOPEV2_REPO = "hf://openpic/antelopev2"

#: The vendor module each role's preprocessing is documented in, all in the public
#: ``insightface`` model zoo the pack was exported from.
_SCRFD = "insightface/model_zoo/scrfd.py"
_LANDMARK = "insightface/model_zoo/landmark.py"
_ATTRIBUTE = "insightface/model_zoo/attribute.py"
_ARCFACE = "insightface/model_zoo/arcface_onnx.py"

#: The detection profile's citations: the shipped ``scrfd_10g_bnkps`` artifact.
_DETECTION_CITATIONS: Mapping[str, str] = {
    "mean": f"{_SCRFD}: input_mean = 127.5",
    "std": f"{_SCRFD}: input_std = 128.0",
    "input_height": f"{_SCRFD}: the scrfd_10g_bnkps artifact takes 640x640",
    "input_width": f"{_SCRFD}: the scrfd_10g_bnkps artifact takes 640x640",
    "crop_margin": f"{_LANDMARK}: _scale = input_size / (max(w, h) * 1.5)",
    "score_threshold": f"{_SCRFD}: det_thresh = 0.5",
    "nms_iou_threshold": f"{_SCRFD}: nms_thresh = 0.4",
    "strides": f"{_SCRFD}: _feat_stride_fpn = [8, 16, 32] (fmc = 3)",
    "anchors_per_cell": f"{_SCRFD}: _num_anchors = 2 for the nine-output detector",
}


def _crop_citations(module: str, *, input_side: int, std: float) -> Mapping[str, str]:
    """Return one crop role's citations: the pack's own mean, side and margin.

    Args:
        module: The vendor module the profile's preprocessing is documented in.
        input_side: The square input side the artifact declares.
        std: The standard deviation the vendor normalises by.

    Returns:
        One citation per numeric constant the crop profile carries.

    """
    return {
        "mean": f"{module}: input_mean = 127.5",
        "std": f"{module}: input_std = {std}",
        "input_height": f"{module}: the artifact takes a {input_side}x{input_side} input",
        "input_width": f"{module}: the artifact takes a {input_side}x{input_side} input",
        "crop_margin": f"{module}: _scale = input_size / (max(w, h) * 1.5)",
    }


@dataclass(frozen=True, slots=True)
class CropProfile:
    """One crop model's preprocessing: a square face crop, resized and normalised."""

    role: FaceModelRole
    repo: str
    input_height: int
    input_width: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    crop_margin: float
    citations: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class DetectionProfile(CropProfile):
    """The detector's preprocessing: a letterboxed whole image, decoded with NMS.

    It shares the four roles' normalisation and geometry fields and adds the detector's
    own decode constants, so one profile shape covers every role (ADR-0017 §4).
    """

    score_threshold: float
    nms_iou_threshold: float
    strides: tuple[int, ...]
    anchors_per_cell: int


#: Every profile the shipped pack needs, keyed by the pair that selects it (ADR-0017 §2).
MODEL_PROFILES: dict[tuple[FaceModelRole, str], DetectionProfile | CropProfile] = {
    (FaceModelRole.detection, ANTELOPEV2_REPO): DetectionProfile(
        role=FaceModelRole.detection,
        repo=ANTELOPEV2_REPO,
        input_height=640,
        input_width=640,
        mean=(127.5, 127.5, 127.5),
        std=(128.0, 128.0, 128.0),
        crop_margin=1.5,
        citations=_DETECTION_CITATIONS,
        score_threshold=0.5,
        nms_iou_threshold=0.4,
        strides=(8, 16, 32),
        anchors_per_cell=2,
    ),
    (FaceModelRole.landmark2d, ANTELOPEV2_REPO): CropProfile(
        role=FaceModelRole.landmark2d,
        repo=ANTELOPEV2_REPO,
        input_height=192,
        input_width=192,
        mean=(127.5, 127.5, 127.5),
        std=(128.0, 128.0, 128.0),
        crop_margin=1.5,
        citations=_crop_citations(_LANDMARK, input_side=192, std=128.0),
    ),
    (FaceModelRole.attribute, ANTELOPEV2_REPO): CropProfile(
        role=FaceModelRole.attribute,
        repo=ANTELOPEV2_REPO,
        input_height=96,
        input_width=96,
        mean=(127.5, 127.5, 127.5),
        std=(128.0, 128.0, 128.0),
        crop_margin=1.5,
        citations=_crop_citations(_ATTRIBUTE, input_side=96, std=128.0),
    ),
    (FaceModelRole.recognition, ANTELOPEV2_REPO): CropProfile(
        role=FaceModelRole.recognition,
        repo=ANTELOPEV2_REPO,
        input_height=112,
        input_width=112,
        mean=(127.5, 127.5, 127.5),
        std=(127.5, 127.5, 127.5),
        crop_margin=1.5,
        citations=_crop_citations(_ARCFACE, input_side=112, std=127.5),
    ),
}


def select_profile(
    *, role: FaceModelRole, source: ModelSource | None
) -> DetectionProfile | CropProfile:
    """Return the preprocessing one role's registry row opts into.

    The selection is data: the role and the row's ``source.repo`` are the whole key, so a
    promoted pack without a profile fails the load instead of loading with a guess
    (ADR-0017 §2). The refusal names the role and the source, and the caller makes it
    before any session exists.

    Args:
        role: The sub-model role whose preprocessing is selected.
        source: The registry row's provenance; ``None`` for a row that names none.

    Returns:
        The profile for that pair.

    Raises:
        ModelLoadFailed: When the row names no source, or the source has no profile for
            this role.

    """
    if source is None:
        message = (
            f"no preprocessing profile for role {role.value!r}: the registry row names no source"
        )
        raise ModelLoadFailed(message)
    profile = MODEL_PROFILES.get((role, source.repo))
    if profile is None:
        message = f"no preprocessing profile for role {role.value!r} from source {source.repo!r}"
        raise ModelLoadFailed(message)
    return profile
