"""The inference port: the engine surface every backend satisfies, and its failures.

Contract: `docs/CONVENTIONS.md` §7 (the inference backend sits behind a port selected
by the environment, so swapping a vendor touches one adapter and one ``Settings``
field) and §8 (no vendor name in a domain vocabulary; no blocking call on the loop),
plus `docs/API Contract.md` §17.2 (the model set a load is given), §10.3.1 (the worker
reads that registry from MongoDB itself, not through a proxy) and §10.3.2 (the two
model keys the heartbeat and the report carry).

The port is deliberately synchronous for ``detect``, ``embed`` and ``close``: the
adapter's own methods block, and the host that owns the engine moves them off the
event loop (conventions §8). ``load`` is async because it fetches through the model
cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from openpic_worker.contracts.errors import ErrorCode

if TYPE_CHECKING:
    from openpic_worker.contracts.inference import Device, FaceDetection, FaceEmbedding
    from openpic_worker.contracts.work_items import ModelKeys
    from openpic_worker.inference.model_cache import ModelCache
    from openpic_worker.inference.registry import ModelSet

__all__ = [
    "DeviceProbe",
    "InferenceContractError",
    "InferencePort",
    "InferenceTimeout",
    "ModelLoadFailed",
    "OutOfMemory",
]


@runtime_checkable
class DeviceProbe(Protocol):
    """The devices the host presents, which is what the fallback decision reads."""

    def available_devices(self) -> frozenset[Device]:
        """Return the devices this host can run an engine on.

        Returns:
            The present devices; an empty set when the host has no accelerator.

        """
        ...


@runtime_checkable
class InferencePort(Protocol):
    """The engine surface: load once, detect, embed, close, and report its three facts."""

    device: Device
    model_keys: ModelKeys
    requested_providers: tuple[str, ...]

    async def load(self, model_set: ModelSet, *, cache: ModelCache) -> None:
        """Load the models this process serves, fetching each through the cache.

        Args:
            model_set: The resolved set, read from the configuration channel.
            cache: The model cache every sub-model is fetched through.

        Raises:
            ModelLoadFailed: When the set cannot be loaded.

        """
        ...

    def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Return the faces one image holds.

        Args:
            image: The decoded image bytes.

        Returns:
            One detection per face; an empty image holds none.

        Raises:
            InferenceContractError: When the engine answers something the port forbids,
                such as a result that is not the profile's declared layout (ADR-0024).

        """
        ...

    def embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Return the recognition vector for one detected face.

        Args:
            image: The decoded image bytes the face was found in.
            detection: The face the vector is measured for.

        Returns:
            The vector, of the loaded set's width and naming its space.

        Raises:
            InferenceContractError: When the engine answers something the port forbids,
                such as a degenerate recognition row or a face this image's ``detect``
                did not return (ADR-0024).

        """
        ...

    def close(self) -> None:
        """Release the engine; idempotent, so the host may close it twice."""
        ...


class InferenceTimeout(TimeoutError):
    """The engine did not answer in time; the taxonomy makes it retryable (§8.1)."""


class OutOfMemory(MemoryError):
    """The device memory is exhausted; retrying elsewhere is the recovery (§8.1)."""


class ModelLoadFailed(Exception):
    """The engine could not load its model set; retryable infrastructure (§8.1)."""

    code: ErrorCode = ErrorCode.model_load_failed
    retryable: bool = True


class InferenceContractError(Exception):
    """The engine answered what the port forbids; reproducible, so terminal (ADR-0024)."""

    code: ErrorCode = ErrorCode.internal_error
    retryable: bool = False
