"""The vendor-backed engine: the GPU image provisions it, and a plain host refuses it.

Contract: `docs/CONVENTIONS.md` §3 (a GPU-bound backend never runs in CI; the unit run
merely imports it), §7 (the inference backend sits behind the port and is selected by
``INFERENCE_BACKEND``) and §8 (a vendor name lives only in an adapter, and inference
never blocks the loop), plus `docs/API Contract.md` §17.2 (the model set a load is
given) and §10.3.1 (the set is read from the registry, not supplied by a caller).

The vendor runtime and the model-specific preprocessing are provisions of the GPU
image, not of the worker wheel: neither is a declared dependency, so this adapter
cannot construct a session on the hosts this repository builds for. ``load`` therefore
refuses with ``ModelLoadFailed`` — the taxonomy's retryable infrastructure code — so
the boot is fatal and a mid-run promotion is retried elsewhere. It never answers a
detection or a vector it did not compute.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.work_items import ModelKeys
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from openpic_worker.contracts.inference import Device, FaceDetection, FaceEmbedding
    from openpic_worker.inference.model_cache import ModelCache
    from openpic_worker.inference.registry import ModelSet

__all__ = ["OnnxInferenceEngine"]

#: The one statement an unprovisioned host is refused with.
_BACKEND_UNAVAILABLE = (
    "the onnxruntime backend is not provisioned in this worker image: it needs the "
    "vendor runtime and its model preprocessing, which the GPU image supplies"
)

#: The one statement an unloaded engine refuses work with.
_NOT_LOADED = "the onnxruntime backend was never provisioned with a model set"


class OnnxInferenceEngine:
    """The GPU-image engine; it refuses a host the worker wheel cannot provision."""

    def __init__(self, *, device: Device) -> None:
        """Bind the device the host selected and start unloaded.

        Args:
            device: The device the host selected for this process.

        """
        self.device = device
        self.model_keys = ModelKeys(detection="", recognition="")

    async def load(self, model_set: ModelSet, *, cache: ModelCache) -> None:
        """Fetch each model through the cache, then refuse an unprovisioned backend.

        The fetch runs first so a GPU runner with a cold cache is told which model it
        lacks, exactly as it would be by a provisioned backend.

        Args:
            model_set: The resolved set this process serves.
            cache: The model cache every sub-model is fetched through.

        Raises:
            ModelLoadFailed: When the backend is not provisioned on this host.

        """
        for model_key in (
            model_set.detection_key,
            model_set.landmark_key,
            model_set.attribute_key,
            model_set.recognition_key,
        ):
            await cache.ensure(model_key)
        raise ModelLoadFailed(_BACKEND_UNAVAILABLE)

    def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Refuse to answer, because this host never loaded a model set.

        Args:
            image: The decoded image bytes.

        Returns:
            Never: the engine has no provisioned model set.

        Raises:
            RuntimeError: Always.

        """
        del image
        raise RuntimeError(_NOT_LOADED)

    def embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Refuse to answer, because this host never loaded a model set.

        Args:
            image: The decoded image bytes the face was found in.
            detection: The face the vector would be measured for.

        Returns:
            Never: the engine has no provisioned model set.

        Raises:
            RuntimeError: Always.

        """
        del image, detection
        raise RuntimeError(_NOT_LOADED)

    def close(self) -> None:
        """Release the engine; idempotent and stateless, so there is nothing to free."""
