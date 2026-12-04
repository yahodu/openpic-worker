"""The inference boundary models: a device, a face rectangle, a detection, a vector.

Contract: `docs/API Contract.md` §17.2 (the active ``faceModels`` row fixes the
embedding width, the vector path and the index the worker queries) and §17.3 (the
detection geometry), and `docs/CONVENTIONS.md` §4 — every boundary has a model, a
read model ignores a field it does not know, and each one is built through a
``build_x`` factory.

The embedding is a value the port answers; it never crosses a log line, an API body
or a report item (conventions §9), which carry counts and model keys only.
"""

from __future__ import annotations

from enum import StrEnum

from openpic_worker.contracts._base import ReadModel

__all__ = ["BoundingBox", "Device", "FaceDetection", "FaceEmbedding"]


class Device(StrEnum):
    """The devices an inference backend runs on (conventions §6.2, ``gpu.present``)."""

    cuda = "cuda"
    cpu = "cpu"


class BoundingBox(ReadModel):
    """A face rectangle in source-image pixels (schema §17.3)."""

    x: float
    y: float
    width: float
    height: float


class FaceDetection(ReadModel):
    """One detected face: its rectangle, the detector's score and the quality signals.

    The three quality signals are what the engine measured, or ``None`` when it
    measured nothing: an unmeasured value is reported absent, never as a plausible
    default (ADR-0014, ADR-0018 D7).
    """

    box: BoundingBox
    score: float
    landmark_quality: float | None = None
    blur_score: float | None = None
    yaw_pitch_roll: tuple[float, float, float] | None = None


class FaceEmbedding(ReadModel):
    """One recognition vector and the space it is comparable inside (schema §17.2)."""

    vector: tuple[float, ...]
    space_key: str
