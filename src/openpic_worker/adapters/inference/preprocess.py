"""The model preprocessing: one Pillow decode, the detector's letterbox and the crop batch.

Contract: ADR-0017 §5 (decode each image once with Pillow, apply EXIF orientation, produce
RGB float32 NCHW batch-first, letterbox with the scale and pad recorded and inverted so a
returned box is in source-image pixels within 1 px, scores in ``[0, 1]`` after NMS), §6
(the crops of one image travel in one batch) and §7 (the same bytes produce identical
tensors).

The detector's geometry is the shipped pack's own (`insightface/model_zoo/scrfd.py`): the
image is resized by aspect ratio, placed at the top-left of a zero-filled canvas, and
``det_scale = new_height / image_height`` is recorded so every decoded box divides back to
source pixels. The decode follows the same module: nine outputs in three groups of three
(scores, stride-scaled distances, keypoints), anchors at ``cell * stride`` with no
half-cell offset, and greedy NMS.

Nothing here imports a vendor runtime, so the merge gate measures the geometry without the
extra (ADR-0016).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageOps

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.inference import BoundingBox, FaceDetection
from openpic_worker.media.guards import MediaRefused
from openpic_worker.ports.inference import InferenceContractError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from openpic_worker.adapters.inference.profiles import CropProfile, DetectionProfile

__all__ = ["Letterboxed", "crop_batch", "decode_detections", "decode_frame", "letterbox"]

#: A decoded frame: RGB, one byte per channel, row-major.
type Frame = NDArray[np.uint8]

#: A normalised model input: RGB float32, channel-first, batch-first.
type Tensor = NDArray[np.float32]

#: The three channels every profile normalises, in RGB order.
_CHANNELS = 3


@dataclass(frozen=True, slots=True)
class Letterboxed:
    """One letterboxed frame, with the geometry its decoded boxes are inverted by."""

    tensor: Tensor
    scale: float
    pad_x: int
    pad_y: int

    def to_source(self, box: BoundingBox) -> BoundingBox:
        """Return a letterboxed box in source-image pixels.

        Args:
            box: The box in the letterboxed canvas.

        Returns:
            The same box in source pixels; the zero pad makes the inverse one scale.

        """
        return BoundingBox(
            x=(box.x - self.pad_x) / self.scale,
            y=(box.y - self.pad_y) / self.scale,
            width=box.width / self.scale,
            height=box.height / self.scale,
        )


def decode_frame(payload: bytes) -> Frame:
    """Decode one image payload to an RGB frame, honouring its EXIF orientation.

    A frame is decoded exactly once per image and every role reads that one decode, so a
    re-run of the same bytes starts from the same pixels (ADR-0017 §5, §7).

    Args:
        payload: The encoded image bytes.

    Returns:
        The frame: RGB, ``(height, width, 3)``, one byte per channel.

    """
    with Image.open(io.BytesIO(payload)) as opened:
        oriented = ImageOps.exif_transpose(opened) or opened
        return np.asarray(oriented.convert("RGB"), dtype=np.uint8)


def letterbox(frame: Frame, profile: DetectionProfile) -> Letterboxed:
    """Fit one frame into the detector's square input and record the inverse geometry.

    The vendor's rule: keep the aspect ratio, fit the target on the long side, place the
    result at the top-left and zero-fill the rest, then record
    ``scale = new_height / source_height`` (`insightface/model_zoo/scrfd.py`).

    Args:
        frame: The decoded RGB frame.
        profile: The detector's profile.

    Returns:
        The normalised one-batch tensor and the geometry a box is inverted by.

    Raises:
        MediaRefused: When the aspect ratio scales the short side to zero pixels,
            which no square letterbox can fit (ADR-0023 D1).

    """
    height = int(frame.shape[0])
    width = int(frame.shape[1])
    target_height = profile.input_height
    target_width = profile.input_width
    image_ratio = height / width
    model_ratio = target_height / target_width
    if image_ratio > model_ratio:
        new_height = target_height
        new_width = int(new_height / image_ratio)
    else:
        new_width = target_width
        new_height = int(new_width * image_ratio)
    if new_width <= 0 or new_height <= 0:
        message = (
            f"a {width}x{height} image's aspect ratio leaves a zero-pixel short side, "
            "which no square letterbox can fit"
        )
        raise MediaRefused(ErrorCode.corrupt_image, message)
    resized = _resize(frame, new_width, new_height)
    canvas = np.zeros((target_height, target_width, _CHANNELS), dtype=np.uint8)
    canvas[:new_height, :new_width] = resized
    tensor = np.ascontiguousarray(_normalise(canvas, profile)[np.newaxis, ...])
    return Letterboxed(tensor=tensor, scale=new_height / height, pad_x=0, pad_y=0)


def crop_batch(frame: Frame, detections: Sequence[FaceDetection], profile: CropProfile) -> Tensor:
    """Return one normalised crop per face, as the batch a crop model takes.

    Each crop is the detection's long side times the profile's margin, centred on the
    detection, resized to the profile's input and normalised with the profile's own mean
    and standard deviation (`landmark.py`, `attribute.py`, `arcface_onnx.py` for the
    scale and the normalisation). The vendor's ``face_align.transform`` also aligns and
    rotates the crop from the detector's five keypoints; this path does not, because the
    contract carries no keypoints (ADR-0017, amendment 2026-12-04).

    Args:
        frame: The decoded RGB frame.
        detections: The faces the crops are taken around.
        profile: The crop model's profile.

    Returns:
        The batch: ``(len(detections), 3, input_height, input_width)``, float32.

    """
    rows = [
        _normalise(
            _resize(
                _crop_square(frame, detection.box, profile.crop_margin),
                profile.input_width,
                profile.input_height,
            ),
            profile,
        )
        for detection in detections
    ]
    if not rows:
        return np.zeros((0, _CHANNELS, profile.input_height, profile.input_width), dtype=np.float32)
    return np.ascontiguousarray(np.stack(rows), dtype=np.float32)


def decode_detections(
    outputs: Sequence[NDArray[np.floating]],
    *,
    profile: DetectionProfile,
    letterboxed: Letterboxed,
    max_faces: int | None,
) -> tuple[FaceDetection, ...]:
    """Turn the detector's raw outputs into source-pixel faces, deduplicated and capped.

    The layout is the shipped nine-output SCRFD result: per feature level one score group,
    one stride-scaled distance group and one keypoint group, in level order. A score at or
    above the profile's threshold is a candidate; greedy NMS at the profile's IoU drops the
    overlapping weaker boxes, and the cap keeps the highest-scoring faces.

    Args:
        outputs: The nine output arrays, in the order the model declares them.
        profile: The detector's profile.
        letterboxed: The geometry the boxes are inverted by.
        max_faces: The most faces one image may report, or ``None`` for no cap.

    Returns:
        One detection per kept face, in descending score order, each score in ``[0, 1]``.

    Raises:
        InferenceContractError: When the result's array count is not the three groups
            of ``len(profile.strides)`` arrays the profile declares (ADR-0024).

    """
    levels = len(profile.strides)
    declared = 3 * levels
    if len(outputs) != declared:
        message = f"the detector profile declares {declared} output arrays, got {len(outputs)}"
        raise InferenceContractError(message)
    candidates: list[tuple[float, BoundingBox]] = []
    for level, stride in enumerate(profile.strides):
        scores = np.asarray(outputs[level])[:, 0]
        distances = np.asarray(outputs[level + levels], dtype=np.float64) * stride
        cells_wide = profile.input_width // stride
        for index in np.nonzero(scores >= profile.score_threshold)[0]:
            position = int(index)
            cell = position // profile.anchors_per_cell
            centre_x = (cell % cells_wide) * stride
            centre_y = (cell // cells_wide) * stride
            x1, y1, x2, y2 = distances[position]
            box = BoundingBox(
                x=float(centre_x - x1),
                y=float(centre_y - y1),
                width=float(x1 + x2),
                height=float(y1 + y2),
            )
            candidates.append(
                (min(max(float(scores[position]), 0.0), 1.0), letterboxed.to_source(box))
            )
    kept = _nms(candidates, profile.nms_iou_threshold)
    if max_faces is not None:
        kept = kept[:max_faces]
    return tuple(FaceDetection(box=box, score=score) for score, box in kept)


def _normalise(frame: Frame, profile: DetectionProfile | CropProfile) -> Tensor:
    """Return one RGB frame normalised per channel and laid out channel-first.

    Args:
        frame: The RGB frame, whatever its size.
        profile: The profile whose mean and standard deviation apply.

    Returns:
        The frame as ``(3, height, width)`` float32, ``(pixel - mean) / std`` per channel.

    """
    values = np.asarray(frame, dtype=np.float32)
    mean = np.asarray(profile.mean, dtype=np.float32)
    std = np.asarray(profile.std, dtype=np.float32)
    return np.ascontiguousarray(((values - mean) / std).transpose(2, 0, 1))


def _resize(frame: Frame, width: int, height: int) -> Frame:
    """Resize one frame to the given size, leaving an already-sized frame untouched.

    Args:
        frame: The RGB frame.
        width: The target width in pixels.
        height: The target height in pixels.

    Returns:
        The resized frame.

    """
    if (int(frame.shape[1]), int(frame.shape[0])) == (width, height):
        return frame
    image = Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def _crop_square(frame: Frame, box: BoundingBox, margin: float) -> Frame:
    """Return the square crop around one face, zero-filled where it leaves the frame.

    Args:
        frame: The RGB frame.
        box: The face's rectangle in source pixels.
        margin: How much the box's long side is grown by, as a multiple.

    Returns:
        A square RGB crop of side ``max(width, height) * margin``.

    """
    side = max(box.width, box.height) * margin
    size = max(round(side), 1)
    left = round(box.x + box.width / 2 - side / 2)
    top = round(box.y + box.height / 2 - side / 2)
    crop = np.zeros((size, size, _CHANNELS), dtype=np.uint8)
    x0 = max(left, 0)
    y0 = max(top, 0)
    x1 = min(left + size, int(frame.shape[1]))
    y1 = min(top + size, int(frame.shape[0]))
    if x1 > x0 and y1 > y0:
        crop[y0 - top : y1 - top, x0 - left : x1 - left] = frame[y0:y1, x0:x1]
    return crop


def _nms(
    candidates: Sequence[tuple[float, BoundingBox]], iou_threshold: float
) -> list[tuple[float, BoundingBox]]:
    """Drop every box that overlaps a better-scored box beyond the IoU threshold.

    Args:
        candidates: The scored boxes, in decode order.
        iou_threshold: The largest intersection-over-union two faces may share.

    Returns:
        The kept boxes, in descending score order.

    """
    kept: list[tuple[float, BoundingBox]] = []
    for score, box in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
        if all(_iou(box, other) <= iou_threshold for _score, other in kept):
            kept.append((score, box))
    return kept


def _iou(first: BoundingBox, second: BoundingBox) -> float:
    """Return the intersection-over-union of two boxes.

    Args:
        first: One box.
        second: The other box.

    Returns:
        The IoU in ``[0, 1]``; zero for boxes that do not overlap.

    """
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.width, second.x + second.width)
    bottom = min(first.y + first.height, second.y + second.height)
    overlap = max(right - left, 0.0) * max(bottom - top, 0.0)
    union = first.width * first.height + second.width * second.height - overlap
    return overlap / union if union > 0 else 0.0
