"""The engine lifecycle: load the model set once per process, and run work off the loop.

Contract: `docs/CONVENTIONS.md` §7 ("concurrency is one process per GPU"; the only
local state is a bounded spool) and §8 ("no blocking call on the loop — decode,
inference and file I/O go through ``asyncio.to_thread``"), §6.2 (a startup model-load
failure is ``fatal``), §6.4 (``inference.model_loaded`` and
``inference.model_load_failed`` are the documented events) and §8.1 (a model load
failure, an inference timeout and an exhausted memory are retryable). `docs/API
Contract.md` §10.3.2 carries the two model keys on the heartbeat.

The host is the one object that owns the loaded models: it resolves the set once,
loads it once, and moves every blocking call to a worker thread. A blocked detection
therefore never stalls the event loop, and a failed item never costs the process its
models.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from openpic_worker.inference.registry import REQUIRED_ROLES, ModelSetIncomplete
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from openpic_worker.contracts.inference import FaceDetection, FaceEmbedding
    from openpic_worker.contracts.work_items import ModelKeys
    from openpic_worker.inference.model_cache import ModelCache
    from openpic_worker.inference.registry import ModelResolver, ModelSet
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.inference import InferencePort

__all__ = [
    "MODEL_LOADED_EVENT",
    "MODEL_LOAD_FAILED_EVENT",
    "EngineHost",
    "EngineStartupError",
    "start_engine",
]

#: The one line a successful load writes (conventions §6.4).
MODEL_LOADED_EVENT = "inference.model_loaded"

#: The one line a load failure writes; ``fatal`` at startup, ``error`` mid-run.
MODEL_LOAD_FAILED_EVENT = "inference.model_load_failed"


class EngineStartupError(Exception):
    """The process cannot serve inference: its model set did not load at startup."""


class EngineHost:
    """The owner of the loaded models: one resolve, one load, every call off the loop."""

    def __init__(
        self,
        *,
        engine: InferencePort,
        resolver: ModelResolver,
        cache: ModelCache,
        logger: Logger,
    ) -> None:
        """Bind the engine, the resolver, the model cache and the lifecycle logger.

        Args:
            engine: The backend this process runs.
            resolver: The registry that resolves the set to load.
            cache: The model cache every sub-model is fetched through.
            logger: The port the one load line is written on.

        """
        self._engine = engine
        self._resolver = resolver
        self._cache = cache
        self._logger = logger
        self._model_set: ModelSet | None = None
        self._loaded = False

    @property
    def model_set(self) -> ModelSet:
        """Return the set this process loaded, which the arms are wired with.

        Returns:
            The resolved set the one load adopted.

        Raises:
            RuntimeError: When no set was loaded yet; a caller reads it after
                ``start_engine``, never before.

        """
        if self._model_set is None:
            message = "the engine host has not loaded a model set"
            raise RuntimeError(message)
        return self._model_set

    @property
    def model_keys(self) -> ModelKeys:
        """Return the keys of the loaded set, which the heartbeat and report carry.

        Returns:
            The detection and recognition model keys.

        """
        return self._engine.model_keys

    async def load(self) -> None:
        """Load the model set once; a second load of the same process is a no-op."""
        if self._loaded:
            return
        await self._load(None)

    async def reload(self, space_key: str) -> None:
        """Load the set of a promoted space, keeping the previous one if it fails.

        A promotion to the space this process already serves is a no-op, so the
        first heartbeat answer cannot load the same set a second time.

        Args:
            space_key: The space the control plane promoted the worker to.

        Raises:
            ModelLoadFailed: When the promoted set cannot be loaded; the engine then
                keeps serving the previous set.

        """
        if self._model_set is not None and self._model_set.space_key == space_key:
            return
        await self._load(space_key)

    async def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Detect the faces of one image on a worker thread.

        Args:
            image: The decoded image bytes.

        Returns:
            One detection per face; an empty image holds none.

        """
        return await asyncio.to_thread(self._engine.detect, image)

    async def embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Embed one detected face on a worker thread.

        Args:
            image: The decoded image bytes the face was found in.
            detection: The face the vector is measured for.

        Returns:
            The embedding for that face.

        """
        return await asyncio.to_thread(self._engine.embed, image, detection)

    async def embed_batch(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Embed every kept face of one image in one off-loop batch call.

        ADR-0018 D6 adds this pipeline-facing batch seam: the pipeline asks once per
        image, and this host fans the call out to the port's per-face ``embed``, so
        ``InferencePort`` and its adapters keep the surface ADR-0015 pins.

        Args:
            image: The decoded image bytes the faces were found in.
            detections: Every kept face of this image, at once.

        Returns:
            One embedding per detection, in the order they were given.

        """
        return await asyncio.to_thread(self._embed_all, image, detections)

    def _embed_all(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Fan one batched call out to the port's per-face embeddings (ADR-0018 D6).

        Args:
            image: The decoded image bytes the faces were found in.
            detections: Every kept face of this image.

        Returns:
            One embedding per detection, in the order they were given.

        """
        return tuple(self._engine.embed(image, detection) for detection in detections)

    def close(self) -> None:
        """Release the engine; idempotent, so the boot may close it twice."""
        self._engine.close()

    async def _load(self, space_key: str | None) -> None:
        """Resolve the set, load it, and write the one lifecycle line.

        Args:
            space_key: The space to load, or ``None`` for the stored singleton's.

        """
        started = time.perf_counter()
        model_set = await self._resolver.resolve(space_key)
        await self._engine.load(model_set, cache=self._cache)
        self._model_set = model_set
        self._loaded = True
        self._logger.info(
            MODEL_LOADED_EVENT,
            spaceKey=model_set.space_key,
            executionProviders=list(self._engine.requested_providers),
            packs=_packs_of(model_set),
            models=_model_keys_of(model_set),
            device=self._engine.device.value,
            dimensions=model_set.dimensions,
            duration_ms=round((time.perf_counter() - started) * 1000),
        )


def _packs_of(model_set: ModelSet) -> dict[str, dict[str, str | None]]:
    """Return each role's own pack provenance, for the lifecycle line.

    A role with no source cannot load (``select_profile`` refuses it), so only the
    roles that name one appear (ADR-0017 §3, ADR-0023 D3).

    Args:
        model_set: The set that was loaded.

    Returns:
        The ``ModelRole.value`` to ``{repo, revision}`` mapping.

    """
    packs: dict[str, dict[str, str | None]] = {}
    for role in REQUIRED_ROLES:
        source = model_set.sources.get(role)
        if source is None:
            continue
        packs[role.value] = {"repo": source.repo, "revision": source.revision}
    return packs


def _model_keys_of(model_set: ModelSet) -> dict[str, str]:
    """Return the four role keys of a model set, for the lifecycle line.

    Args:
        model_set: The set that was loaded.

    Returns:
        The role name to model key mapping.

    """
    return {
        "detection": model_set.detection_key,
        "landmark": model_set.landmark_key,
        "attribute": model_set.attribute_key,
        "recognition": model_set.recognition_key,
    }


async def start_engine(host: EngineHost, logger: Logger) -> None:
    """Load the model set before the first claim, and refuse to serve without it.

    Args:
        host: The engine host the process will serve from.
        logger: The boot's logger, which the fatal line is written on.

    Raises:
        EngineStartupError: When the set cannot be resolved or loaded; the one
            ``fatal`` line naming the failure has already been written.

    """
    try:
        await host.load()
    except (ModelLoadFailed, ModelSetIncomplete) as failure:
        logger.fatal(
            MODEL_LOAD_FAILED_EVENT,
            err={"type": type(failure).__name__, "message": str(failure)},
        )
        raise EngineStartupError(str(failure)) from failure
