"""G1 — the real engine on a CUDA device, held to the fake's own conformance suite.

Contract: `docs/CONVENTIONS.md` §3 ("No GPU in CI. GitHub-hosted runners have no CUDA
device. Every test exercises the inference port through a fake backend. Anything that
genuinely needs a GPU carries ``@pytest.mark.gpu`` and runs only on a self-hosted
runner through ``workflow_dispatch`` — never on ``pull_request``"), §7 (the backend is
selected by the environment) and §9 (the model cache is one of exactly two writable
mounts).

The layer is excluded from the default run twice over: ``tests/gpu`` maps to the
``gpu`` marker (``fixtures/markers.py``) and ``addopts`` carries
``-m 'not gpu and not e2e'``. Nothing here may import a vendor SDK at module scope:
pytest imports this module during the default collection even when it deselects the
items, so a module-level ``import onnxruntime`` would break the unit run on a machine
that cannot host the backend. The vendor is reached through ``importlib`` inside the
fixture, and the case skips when the backend or its device is absent — the skip the
card asks for, and the reason this module is not part of the merge gate.

The layer measures two different things, and only the second one proves CUDA ran. The
device assertion proves the engine obeyed the probe; a session opened with the engine's
own options over the cached detection model then reports the providers it actually
attached. A probe and the wheel's advertised provider list both answer ``cuda`` on a host
whose CUDA libraries cannot load — the wheel lists ``CUDAExecutionProvider`` while
``ldd`` cannot resolve ``libcudart.so`` — so ``get_providers()`` is the measurement that
separates a GPU lane from a CPU lane that looks like one
(``docs/GPU Runner Provisioning.md``, ADR-0016).

The two prerequisites this module does not provision are the fixture image
(``tests/gpu/assets/face.jpg``: one consenting face, no EXIF) and a warm model cache
whose files are named by the fixture registry rows. A cold cache or a missing image
fails the case with a statement naming what the runner lacks; it is never papered
over.
"""

from __future__ import annotations

import importlib
import math
import struct
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from factories.inference import DIMENSIONS, SPACE_A
from fakes.inference_engine import ProbeDevice
from fixtures.inference_contract import (
    NORM_TOLERANCE,
    InferenceHarness,
    InferencePortConformance,
    build_model_set,
    memory_logger,
)
from openpic_worker.adapters.inference.get_engine import build_engine
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.inference import Device
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from collections.abc import Callable

#: The provider the real engine must report to run this layer (card G1).
CUDA_PROVIDER = "CUDAExecutionProvider"

#: The fallback every onnxruntime build ships: a session that attaches only this one
#: serves from the CPU while the wheel still advertises the CUDA provider.
CPU_PROVIDER = "CPUExecutionProvider"

#: The one faced image this layer reads; a GPU runner supplies it.
FACE_IMAGE = "assets/face.jpg"

#: The vector width G1 pins, which is also the fixture registry row's width.
G1_DIMENSIONS = 512


class _ColdCacheDownloader:
    """Refuse every download: the GPU runner's model cache is expected to be warm."""

    def __init__(self, *, cache_dir: Path) -> None:
        """Bind the cache directory a missing model is reported against.

        Args:
            cache_dir: The mounted cache the models must already be in.

        """
        self._cache_dir = cache_dir
        #: Every model a download was asked for, so a cold cache is diagnosable.
        self.downloads: list[str] = []

    async def download(self, model_key: str, destination: Path) -> None:
        """Refuse to fetch a model over the network on a GPU runner.

        Args:
            model_key: The model the cache does not hold.
            destination: Where the bytes would have been written.

        Raises:
            ModelLoadFailed: Always, naming the absent model and the cache.

        """
        del destination
        self.downloads.append(model_key)
        message = (
            f"the model cache at {self._cache_dir} holds no {model_key!r}: a GPU runner "
            "provisions the cache before the layer runs"
        )
        raise ModelLoadFailed(message)


def _faced_image() -> bytes:
    """Return the fixture image, or fail naming the file the runner must supply.

    Returns:
        The image bytes.

    """
    path = Path(__file__).resolve().parent / FACE_IMAGE
    assert path.is_file(), (
        f"the GPU layer needs the fixture image at {path}: one consenting face, no "
        "EXIF, supplied by the runner that owns this layer"
    )
    return path.read_bytes()


def _cuda_providers() -> tuple[str, ...]:
    """Return the providers the installed backend offers.

    Returns:
        The provider names, empty when the backend is not installed.

    """
    runtime = importlib.import_module("onnxruntime")
    return tuple(str(provider) for provider in runtime.get_available_providers())


def _session_providers(model_path: Path) -> tuple[str, ...]:
    """Open one session over a cached model and report the providers it attached.

    ``get_available_providers()`` says what the wheel *advertises*, and it answers
    ``CUDAExecutionProvider`` on a host where ``libcudart`` cannot load. Only
    ``get_providers()`` on a session built from the engine's own options says what this
    process can *execute*, so it is the measurement this layer needs: a runner with the
    wrong CUDA/cuDNN major passes the preflight and then serves every request from the
    CPU (`docs/GPU Runner Provisioning.md`, ADR-0016).

    The options are the engine's pinned ones (ADR-0017 item 7), so the probe cannot pass
    by opening an easier session than the engine opens, and they are reproduced here
    because the adapter is still a stub.

    Args:
        model_path: The cached detection model, named by the fixture registry row.

    Returns:
        The attached providers, in the order the session will try them.

    """
    runtime = importlib.import_module("onnxruntime")
    options = runtime.SessionOptions()
    options.execution_mode = runtime.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = runtime.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=[CUDA_PROVIDER, CPU_PROVIDER],
    )
    try:
        return tuple(str(provider) for provider in session.get_providers())
    finally:
        # Dropping the last reference releases the native session and its CUDA
        # context, before the engine opens a session of its own.
        del session


@pytest.fixture
def build(worker_environment: dict[str, str]) -> Callable[[], InferenceHarness]:
    """Build one real-engine harness over the runner's warm model cache.

    Args:
        worker_environment: The valid environment from the shared fixture.

    Returns:
        The builder the shared suite opens and closes.

    """
    try:
        providers = _cuda_providers()
    except ModuleNotFoundError:
        pytest.skip("the onnxruntime backend is not installed on this runner")
    if CUDA_PROVIDER not in providers:
        pytest.skip("no CUDA device is present: the gpu layer runs on a self-hosted runner")

    settings = load_settings(
        {
            **worker_environment,
            "INFERENCE_BACKEND": "onnxruntime",
            "COMPUTE_PROVIDER": "cuda",
        }
    )
    logger, sink = memory_logger()
    downloader = _ColdCacheDownloader(cache_dir=settings.model_cache_dir)
    cache = ModelCache(cache_dir=settings.model_cache_dir, downloader=downloader)
    engine = build_engine(
        settings,
        logger=logger,
        probe=ProbeDevice(available=frozenset({Device.cuda})),
    )
    model_set = build_model_set(space_key=SPACE_A, dimensions=G1_DIMENSIONS)

    return lambda: InferenceHarness(
        engine=engine,
        model_set=model_set,
        cache=cache,
        image=_faced_image(),
        logger=logger,
        sink=sink,
    )


def _float32(value: float) -> float:
    """Return the value as it survives a float32 round trip.

    Args:
        value: The vector component.

    Returns:
        The same value after being stored as one float32.

    """
    return struct.unpack("<f", struct.pack("<f", value))[0]


class TestOnnxEngineConformance(InferencePortConformance):
    """G1 — the real backend, held to the contract the fake backend also meets."""


async def test_g1_a_cuda_engine_embeds_a_face_as_a_normalised_float32_vector(
    build: Callable[[], InferenceHarness],
) -> None:
    """On a CUDA device: load, detect a face, and embed it as a 512-value unit vector."""
    async with build() as harness:
        assert harness.engine.device is Device.cuda, (
            f"the real engine must run on CUDA here, got {harness.engine.device!r}"
        )
        detection_model = await harness.cache.ensure(harness.model_set.detection_key)
        attached = _session_providers(detection_model)
        assert attached[:1] == (CUDA_PROVIDER,), (
            f"a session over {detection_model.name} must attach {CUDA_PROVIDER} first, and "
            f"the runtime attached {list(attached)}: the wheel advertises the provider even "
            "when its libraries cannot load, so a CPU-only list means the host's CUDA/cuDNN "
            "major does not match the wheel (docs/GPU Runner Provisioning.md)"
        )
        await harness.engine.load(harness.model_set, cache=harness.cache)
        detections = harness.engine.detect(harness.image)
        embedding = harness.engine.embed(harness.image, detections[0])
        expected = harness.model_set.dimensions

    assert detections, "the fixture image holds a face, so the real engine must find it"
    assert expected == G1_DIMENSIONS == DIMENSIONS, (
        f"the registry row pins {G1_DIMENSIONS} dimensions, got {expected}"
    )
    assert len(embedding.vector) == G1_DIMENSIONS, (
        f"the vector must carry {G1_DIMENSIONS} values, got {len(embedding.vector)}"
    )
    assert all(_float32(value) == value for value in embedding.vector), (
        "every component must survive a float32 round trip, so the stored vector is "
        "the computed one"
    )
    norm = math.sqrt(sum(value * value for value in embedding.vector))
    assert abs(norm - 1.0) <= NORM_TOLERANCE, (
        f"the vector must be L2-normalised for cosine similarity, got a norm of {norm!r}"
    )
