"""The vendor-backed engine: four sessions, one executor, one run per role per image.

Contract: ADR-0017 §2 (the profile is selected per role before a session exists), §6 (one
session per role, one ``session.run`` per role per image, the crops of one image in one
call, and one single-thread executor created with the engine), §7 (``ORT_SEQUENTIAL``, one
intra-op and one inter-op thread, and the provider order per device) and §8
(``onnxruntime`` is imported inside ``load``, never at module scope), plus ADR-0015 (one
engine per process; ``detect`` and ``embed`` stay synchronous and the host owns the
``asyncio.to_thread`` hop).

The vendor runtime and the four artifacts are provisions of the GPU image, not of the
worker wheel (ADR-0016): this module must import on a host that installed no extra, so the
session factory is a seam and the vendor is reached only when a real load runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import importlib
import math
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from openpic_worker.adapters.inference.preprocess import (
    crop_batch,
    decode_detections,
    decode_frame,
    letterbox,
)
from openpic_worker.adapters.inference.profiles import select_profile
from openpic_worker.contracts.inference import Device, FaceEmbedding
from openpic_worker.contracts.work_items import FaceModelRole, ModelKeys
from openpic_worker.inference.registry import REQUIRED_ROLES
from openpic_worker.ports.inference import InferenceContractError, ModelLoadFailed

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from openpic_worker.adapters.inference.preprocess import Frame
    from openpic_worker.adapters.inference.profiles import CropProfile, DetectionProfile
    from openpic_worker.contracts.inference import FaceDetection
    from openpic_worker.inference.model_cache import ModelCache
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger

__all__ = ["OnnxInferenceEngine", "providers_for"]

#: The word the adapter pins for ``ORT_SEQUENTIAL``; the real factory maps it to the vendor
#: constant, so no vendor value enters a spec or a caller (ADR-0017 §7).
_SEQUENTIAL = "sequential"

#: The other execution-mode word the adapter names; the factory maps it by name too.
_PARALLEL = "parallel"

#: The thread counts ADR-0017 §7 pins: one intra-op and one inter-op thread per session.
_INTRA_OP_THREADS = 1
_INTER_OP_THREADS = 1

#: The provider order ADR-0017 §7 pins per device.
_CUDA_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")
_CPU_PROVIDERS = ("CPUExecutionProvider",)

#: The refusal a host without the optional extra gets; the fix is the one fact it names.
_VENDOR_MISSING = "the inference runtime onnxruntime is not installed for this worker"

#: The event one replaced session's failed release is reported under (ADR-0025).
_RELEASE_FAILED_EVENT = "inference.session.release_failed"

#: The most faces one image may report.
#: shortcut: a fixed decode bound until the config channel carries a cap, raise it there.
DEFAULT_MAX_FACES = 64

#: The model-set attribute holding each role's cache key, in the order ``load`` builds.
_KEY_ATTRIBUTES: dict[FaceModelRole, str] = {
    FaceModelRole.detection: "detection_key",
    FaceModelRole.landmark2d: "landmark_key",
    FaceModelRole.attribute: "attribute_key",
    FaceModelRole.recognition: "recognition_key",
}

#: The roles that see one crop per detected face, in the order they run (ADR-0017 §6).
_CROP_ROLES = (
    FaceModelRole.landmark2d,
    FaceModelRole.attribute,
    FaceModelRole.recognition,
)


class Session(Protocol):
    """The surface of one loaded model session, as the adapter uses it."""

    def run(
        self, output_names: Sequence[str], input_feed: dict[str, NDArray[np.float32]]
    ) -> Sequence[NDArray[np.floating]]:
        """Run one batch and return the requested outputs.

        Args:
            output_names: The outputs the session declares.
            input_feed: The input name and its blob.

        Returns:
            The output arrays, in the order they were asked for.

        """
        ...

    def get_inputs(self) -> Sequence[object]:
        """Return the session's declared inputs.

        Returns:
            The declared inputs, of which the adapter feeds the first.

        """
        ...

    def get_outputs(self) -> Sequence[object]:
        """Return the session's declared outputs.

        Returns:
            The declared outputs, whose names the adapter asks for.

        """
        ...

    def get_modelmeta(self) -> object:
        """Return the model metadata block.

        Returns:
            The metadata, which the adapter never reads a constant from.

        """
        ...

    def get_providers(self) -> Sequence[str]:
        """Return the providers the session reports as active.

        Returns:
            The provider names, in the order they were requested.

        """
        ...

    def close(self) -> None:
        """Release the session's threads and mappings."""


class SessionFactory(Protocol):
    """The one call that builds a session, so the merge gate injects a double."""

    def __call__(
        self,
        path: Path,
        *,
        providers: Sequence[str],
        execution_mode: str,
        intra_op_num_threads: int,
        inter_op_num_threads: int,
    ) -> Session:
        """Build one session over a cached model file.

        Args:
            path: The cached model file.
            providers: The provider names, in the order they are requested.
            execution_mode: The execution mode, as the adapter's own word.
            intra_op_num_threads: The intra-op thread count.
            inter_op_num_threads: The inter-op thread count.

        Returns:
            The loaded session.

        """
        ...


class OnnxInferenceEngine:
    """The GPU-image engine: one session per role, one single-thread executor."""

    def __init__(
        self,
        *,
        device: Device,
        session_factory: SessionFactory | None = None,
        max_faces: int = DEFAULT_MAX_FACES,
        logger: Logger | None = None,
    ) -> None:
        """Bind the device, the session seam, the decode bound and the logger; build the executor.

        Args:
            device: The device the host selected for this process.
            session_factory: The session seam; the vendor runtime is used when omitted.
            max_faces: The most faces one image may report.
            logger: The port a failed release is warned on; ``None`` keeps the engine
                silent (ADR-0025).

        """
        self.device = device
        self.requested_providers = providers_for(device)
        self.model_keys = ModelKeys(detection="", recognition="")
        self._session_factory = session_factory
        self._max_faces = max_faces
        self._logger = logger
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._sessions: dict[FaceModelRole, Session] = {}
        self._profiles: dict[FaceModelRole, DetectionProfile | CropProfile] = {}
        self._model_set: ModelSet | None = None
        self._closed = False
        self._reset_image_cache()

    async def load(self, model_set: ModelSet, *, cache: ModelCache) -> None:
        """Select every role's profile, fetch its model and build its one session.

        A role with no source, or a source no profile knows, is refused here before any
        session exists (ADR-0017 §2): a promoted pack without a profile is a visible code
        change, never a silent guess.

        The session init is blocking vendor work, so the factory call runs on the engine's
        one executor instead of the event loop: a reload must leave the heartbeat and the
        lease renewal running (ADR-0015, conventions §8).

        A successful load releases the sessions it replaces, exactly once and only after
        the new set is installed; a failed one leaves the previous set open and serving
        (ADR-0015 Consequences). The release is blocking vendor work too, so it runs on
        the same one executor — behind any run already queued there — and a release that
        raises is best effort: the promotion stands and only that session leaks. The
        warn that names the leak is best effort for the same reason, so a sink that
        raises there cannot fail the load or skip the releases after it (ADR-0025).

        Args:
            model_set: The resolved set this process serves.
            cache: The model cache every sub-model is fetched through.

        Raises:
            ModelLoadFailed: When a profile is missing or a session cannot be built.

        """
        profiles = {
            role: select_profile(role=role, source=model_set.sources.get(role))
            for role in REQUIRED_ROLES
        }
        loop = asyncio.get_running_loop()
        factory = self._session_factory
        if factory is None:
            try:
                factory = await loop.run_in_executor(self._executor, _vendor_factory)
            except ImportError as error:
                # A host without the optional extra is a load failure like any other
                # (ADR-0015, ADR-0016), so it stays inside the port's taxonomy.
                raise ModelLoadFailed(_VENDOR_MISSING) from error
        sessions: dict[FaceModelRole, Session] = {}
        try:
            for role in REQUIRED_ROLES:
                model_key = cast("str", getattr(model_set, _KEY_ATTRIBUTES[role]))
                path = await cache.ensure(model_key)
                sessions[role] = await loop.run_in_executor(
                    self._executor,
                    functools.partial(
                        factory,
                        path,
                        providers=self.requested_providers,
                        execution_mode=_SEQUENTIAL,
                        intra_op_num_threads=_INTRA_OP_THREADS,
                        inter_op_num_threads=_INTER_OP_THREADS,
                    ),
                )
        except Exception as error:
            for session in sessions.values():
                session.close()
            message = f"the model set for space {model_set.space_key!r} could not be loaded"
            raise ModelLoadFailed(message) from error
        replaced = tuple(self._sessions.items())
        self._profiles = dict(profiles)
        self._sessions = sessions
        self._model_set = model_set
        self._reset_image_cache()
        self.model_keys = ModelKeys(
            detection=model_set.detection_key,
            recognition=model_set.recognition_key,
        )
        if replaced:
            await loop.run_in_executor(self._executor, functools.partial(self._release, replaced))

    def _release(self, replaced: Sequence[tuple[FaceModelRole, Session]]) -> None:
        """Release every session the load replaced, one failure not stopping the rest.

        The promoted set is already installed when this runs, so a retired session whose
        vendor release raises is a degraded release, never a failed load: the promotion
        stands, the engine keeps serving it and the failed session is the only leak. The
        leak is named on one ``warn`` per failed close, carrying the role and the
        failure's type only — never the vendor's text, which may hold the model path
        (ADR-0025, conventions §6.5).

        Args:
            replaced: The role and session of every session this load replaced, in the
                order they were built.

        """
        for role, session in replaced:
            # Best effort (ADR-0015): the promoted set already serves, so nothing here
            # may fail the load — not the close, and not the warn that names it
            # (ADR-0025, conventions §6.1).
            try:
                session.close()
            except Exception as error:
                if self._logger is not None:
                    with contextlib.suppress(Exception):
                        self._logger.log(
                            "warn",
                            _RELEASE_FAILED_EVENT,
                            role=role.value,
                            err={"type": type(error).__name__},
                        )

    def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Return the faces one image holds, letterboxed and decoded in source pixels.

        Args:
            image: The decoded image bytes.

        Returns:
            One detection per face; an empty answer for an image with no face.

        Raises:
            MediaRefused: When the bytes do not decode to an image the engine can read.
            InferenceContractError: When the detector's result is not the three groups
                of ``len(profile.strides)`` arrays the profile declares (ADR-0024).

        """
        self._require_loaded()
        return self._executor.submit(self._detect, image).result()

    def embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Return the recognition vector for one detected face.

        The crops of one image travel in one batch: the first call for an image runs every
        crop role once over every detected face, and the later calls for the same image
        reuse that batch (ADR-0017 §6). The port stays per-face (ADR-0015).

        Args:
            image: The decoded image bytes the face was found in.
            detection: The face the vector is measured for.

        Returns:
            The vector, of the loaded set's width and naming its space.

        Raises:
            InferenceContractError: When the face did not come from this image's
                ``detect`` call, or its recognition row is zero or non-finite (ADR-0024).
            ModelLoadFailed: When the recognition result carries no vector at all.

        """
        self._require_loaded()
        return self._executor.submit(self._embed, image, detection).result()

    def close(self) -> None:
        """Stop the one executor, then release every session; idempotent.

        The executor is joined before a session is released, so an in-flight run leaves
        the model first instead of having its session closed underneath it (M3).
        """
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
        self._reset_image_cache()

    def _reset_image_cache(self) -> None:
        """Forget the last image, its frame, its faces and their vectors.

        One decode, one crop batch and one set of vectors live only as long as the
        image they belong to (ADR-0017 §5, §6), so every place that ends that image
        drops all four together.
        """
        self._image: bytes | None = None
        self._frame: Frame | None = None
        self._detections: tuple[FaceDetection, ...] = ()
        self._vectors: tuple[tuple[float, ...], ...] | None = None

    def _detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Run the detector once over one letterboxed image.

        The decode is kept beside the detections, so the crop roles of the same image read
        the same frame instead of decoding the payload a second time (ADR-0017 §5).

        Args:
            image: The decoded image bytes.

        Returns:
            The decoded faces, cached for the embedding calls that follow.

        """
        profile = cast("DetectionProfile", self._profiles[FaceModelRole.detection])
        frame = decode_frame(image)
        letterboxed = letterbox(frame, profile)
        session = self._sessions[FaceModelRole.detection]
        outputs = session.run(_output_names(session), {_input_name(session): letterboxed.tensor})
        detections = decode_detections(
            outputs, profile=profile, letterboxed=letterboxed, max_faces=self._max_faces
        )
        self._image = image
        self._frame = frame
        self._detections = detections
        self._vectors = None
        return detections

    def _embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Run the crop roles once over the batch of one face or of the whole image.

        Args:
            image: The decoded image bytes the face was found in.
            detection: The face the vector is measured for.

        Returns:
            The face's own row of the normalised recognition result.

        Raises:
            InferenceContractError: When the face did not come from this image's
                ``detect`` call, so it has no row in that image's crop batch.

        """
        model_set = self._require_loaded()
        known = self._image == image and bool(self._detections)
        index = 0
        if known:
            try:
                index = self._detections.index(detection)
            except ValueError as error:
                message = "the face was not returned by this image's detect call"
                raise InferenceContractError(message) from error
        if known and self._vectors is not None:
            return FaceEmbedding(
                vector=self._vectors[index],
                space_key=model_set.space_key,
            )
        detections = self._detections if known else (detection,)
        frame = cast("Frame", self._frame) if known else decode_frame(image)
        vectors: tuple[tuple[float, ...], ...] | None = None
        for role in _CROP_ROLES:
            crops = crop_batch(frame, detections, self._profiles[role])
            session = self._sessions[role]
            outputs = session.run(_output_names(session), {_input_name(session): crops})
            if role is FaceModelRole.recognition:
                vectors = tuple(_unit(row) for row in outputs[0])
        if vectors is None:
            message = "the recognition session was not run, so no vector exists"
            raise ModelLoadFailed(message)
        if known:
            self._vectors = vectors
        return FaceEmbedding(vector=vectors[index], space_key=model_set.space_key)

    def _require_loaded(self) -> ModelSet:
        """Return the loaded set, refusing work on an engine that cannot serve it.

        Returns:
            The loaded model set.

        Raises:
            RuntimeError: When the engine was never loaded or was closed.

        """
        if self._model_set is None or self._closed:
            message = "the onnxruntime engine is not loaded, or it is already closed"
            raise RuntimeError(message)
        return self._model_set


def providers_for(device: Device) -> tuple[str, ...]:
    """Return the execution-provider order ADR-0017 §7 pins for a device.

    Args:
        device: The device the engine runs on.

    Returns:
        CUDA first with a CPU fallback on an accelerator, or the CPU alone.

    """
    return _CUDA_PROVIDERS if device is Device.cuda else _CPU_PROVIDERS


def _execution_mode(execution_mode: str) -> str:
    """Return the adapter's execution-mode word, refusing one it does not name.

    ADR-0017 §7 pins single-threading, so an unknown word is refused instead of
    silently falling through to ``ORT_PARALLEL``.

    Args:
        execution_mode: The adapter's own word for the execution mode.

    Returns:
        The unchanged word: ``"sequential"`` or ``"parallel"``.

    Raises:
        ValueError: When the word is neither of the two the adapter names.

    """
    if execution_mode not in (_SEQUENTIAL, _PARALLEL):
        message = (
            f"unknown execution mode {execution_mode!r}: expected {_SEQUENTIAL!r} or {_PARALLEL!r}"
        )
        raise ValueError(message)
    return execution_mode


def _vendor_factory() -> SessionFactory:
    """Return the real session factory, importing the vendor runtime on first use.

    ADR-0017 §8: ``onnxruntime`` is imported inside ``load`` and never at module scope, so
    a host that installed no extra can still import this module and build a fake engine.

    Returns:
        The factory ``onnxruntime.InferenceSession`` behind the adapter's own options.

    """
    runtime = importlib.import_module("onnxruntime")

    def factory(
        path: Path,
        *,
        providers: Sequence[str],
        execution_mode: str,
        intra_op_num_threads: int,
        inter_op_num_threads: int,
    ) -> Session:
        options = runtime.SessionOptions()
        options.execution_mode = getattr(
            runtime.ExecutionMode, f"ORT_{_execution_mode(execution_mode).upper()}"
        )
        options.intra_op_num_threads = intra_op_num_threads
        options.inter_op_num_threads = inter_op_num_threads
        return cast(
            "Session",
            runtime.InferenceSession(str(path), sess_options=options, providers=list(providers)),
        )

    return factory


def _input_name(session: Session) -> str:
    """Return the name of the input a session declares.

    Args:
        session: The loaded session.

    Returns:
        The declared input name.

    """
    return str(cast("_Node", session.get_inputs()[0]).name)


def _output_names(session: Session) -> tuple[str, ...]:
    """Return the names of the outputs a session declares.

    Args:
        session: The loaded session.

    Returns:
        The declared output names, in the order the model lists them.

    """
    return tuple(str(cast("_Node", node).name) for node in session.get_outputs())


def _unit(row: NDArray[np.floating]) -> tuple[float, ...]:
    """Return one model output row L2-normalised and stored as float32.

    A zero row normalises to a zero "unit" vector and a non-finite row normalises to
    NaN, both of which make every later cosine similarity meaningless (ADR-0024).

    Args:
        row: The raw recognition row.

    Returns:
        The unit vector, every component a float32 value.

    Raises:
        InferenceContractError: When the row's norm is zero or non-finite.

    """
    values = np.asarray(row, dtype=np.float32)
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm == 0.0:
        role = FaceModelRole.recognition.value
        message = f"the {role} model answered a row whose norm is zero or non-finite"
        raise InferenceContractError(message)
    return tuple(float(value) for value in values / np.float32(norm))


class _Node(Protocol):
    """The ``name`` attribute every declared model input and output carries."""

    name: str
