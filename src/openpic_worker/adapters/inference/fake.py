"""The fake inference backend: deterministic answers derived from the image bytes.

Contract: `docs/CONVENTIONS.md` §3 ("every test exercises the inference port through a
fake backend") and §7 (the backend is selected by the environment), the card's U10
(the fake "satisfies the same conformance suite as the real engine, with identical
observable behaviour for the pipeline arms"), and `docs/API Contract.md` §17.2 with
§10.3.1 (the set is data the worker reads from the registry, so the fake serves it
without a vendor).

The answers are derived from the payload's own digest, so a redelivered item lands on
the same vector and no generator state leaks between items. Nothing here imports a
vendor SDK and nothing touches a device, so the hermetic suite can drive the whole
pipeline without a GPU.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

from openpic_worker.adapters.inference.onnx import providers_for
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.contracts.work_items import ModelKeys
from openpic_worker.runtime.random import seeded_random

if TYPE_CHECKING:
    from openpic_worker.contracts.inference import Device
    from openpic_worker.inference.model_cache import ModelCache
    from openpic_worker.inference.registry import ModelSet

__all__ = ["FakeInferenceEngine"]

#: The side of the square box the fake reports, in source-image pixels.
DETECTION_SIDE = 64.0

#: The detector score the fake reports, inside the contract's ``[0, 1]`` range.
DETECTION_SCORE = 0.93


class FakeInferenceEngine:
    """The hermetic engine: one square face per non-empty image, one digest vector."""

    def __init__(self, *, device: Device) -> None:
        """Bind the device the fake reports and start unloaded.

        Args:
            device: The device the host selected for this process.

        """
        self.device = device
        self.requested_providers = providers_for(device)
        self.model_keys = ModelKeys(detection="", recognition="")
        self._model_set: ModelSet | None = None
        self._closed = False

    async def load(self, model_set: ModelSet, *, cache: ModelCache) -> None:
        """Adopt the resolved set without fetching a model file.

        The fake backend reads no artifact, so a load through the cache would
        download four files the engine never opens. The ``cache`` parameter stays
        in the signature because `InferencePort` fixes it for every backend
        (conventions §7), and a fake must be drop-in for the real one.

        Args:
            model_set: The resolved set this process serves.
            cache: The model cache every sub-model is fetched through; unused.

        """
        del cache
        self._model_set = model_set

        self.model_keys = ModelKeys(
            detection=model_set.detection_key,
            recognition=model_set.recognition_key,
        )

    def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Return the one face a non-empty image holds.

        Args:
            image: The decoded image bytes.

        Returns:
            One detection; an empty payload holds none.

        """
        self._open()
        if not image:
            return ()
        box = BoundingBox(x=0.0, y=0.0, width=DETECTION_SIDE, height=DETECTION_SIDE)
        return (FaceDetection(box=box, score=DETECTION_SCORE),)

    def embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Return one deterministic, L2-normalised vector for a detected face.

        Args:
            image: The decoded image bytes the face was found in.
            detection: The face the vector is measured for.

        Returns:
            The embedding, of the loaded set's width and naming its space.

        """
        model_set = self._open()
        raw = tuple(
            seeded_random(_seed(image, detection)).uniform(-1.0, 1.0)
            for _ in range(model_set.dimensions)
        )
        norm = math.sqrt(sum(value * value for value in raw)) or 1.0
        return FaceEmbedding(
            vector=tuple(value / norm for value in raw),
            space_key=model_set.space_key,
        )

    def close(self) -> None:
        """Release the engine; idempotent, so the host may close it twice."""
        self._closed = True

    def _open(self) -> ModelSet:
        """Return the loaded set, refusing work on an engine that cannot serve it.

        Returns:
            The loaded model set.

        Raises:
            RuntimeError: When the engine was never loaded or was closed.

        """
        if self._model_set is None or self._closed:
            message = "the fake engine is not loaded, or it is already closed"
            raise RuntimeError(message)
        return self._model_set


def _seed(image: bytes, detection: FaceDetection) -> int:
    """Return a seed drawn from the image bytes and the face geometry.

    Args:
        image: The decoded image bytes.
        detection: The face the vector is measured for.

    Returns:
        The seed, derived from the payload's digest so no generator state leaks.

    """
    box = detection.box
    geometry = f"{box.x},{box.y},{box.width},{box.height}".encode()
    return int.from_bytes(hashlib.sha256(image + geometry).digest()[:4], "little")
