"""The inference port's conformance suite: one port, every backend.

Contract: `docs/API Contract.md` §17.2 (the active ``faceModels`` row fixes the
embedding width, the vector path, the similarity function and the index name) and
`docs/CONVENTIONS.md` §7 (a backing service sits behind a port selected by the
environment, so swapping a vendor touches one adapter and one ``Settings`` field).

The suite is the deliverable that makes the backend swap safe. It drives an engine
only through the port — ``load``, ``detect``, ``embed``, ``close`` and the two
reported facts ``device`` and ``model_keys`` — and asserts only what a caller can
observe. The specs live here so they run **unchanged** against every backend: the
hermetic module collects them over the fake engine, and the GPU module collects the
same class over the real ``onnxruntime`` engine.

What a harness must supply, and nothing else:

- an engine, built the way the boot builds it and not loaded yet;
- the resolved model set the engine is loaded with, and the cache it loads through;
- one image that holds a face, and the logger the host would hand the engine.

The cache is part of the harness because a load is only meaningful against a real
model store: the hermetic module serves it from an in-memory downloader into a
throw-away directory, and the GPU module serves it from the runner's warm model
cache. "One download per model per process" is pinned through the host instead
(`tests/unit/test_inference_lifecycle.py`), where a batch of fifty items makes a
per-item fetch visible.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from factories.inference import (
    DIMENSIONS,
    SPACE_A,
    build_model_documents,
    build_platform_settings_for,
)
from openpic_worker.contracts.work_items import ModelKeys
from openpic_worker.inference.registry import resolve_model_set
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from PIL import Image

from fixtures.api_values import TRACE_ID, WORKER_ID

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from openpic_worker.contracts.work_items import FaceModelRole
    from openpic_worker.inference.model_cache import ModelCache
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.ports.inference import InferencePort

__all__ = [
    "FACE_PAYLOAD",
    "InferenceHarness",
    "InferencePortConformance",
    "boxed_image_png",
    "build_model_set",
    "memory_logger",
    "solid_image_png",
]

#: The bytes the fake backend reads as one image holding a face. The real backend
#: reads the fixture image the GPU module supplies instead.
FACE_PAYLOAD = b"\xff\xd8\xff\xe0openpic-inference-spec-image"

#: How close to one an L2 norm must be, loose enough for a float32 round trip.
NORM_TOLERANCE = 1e-5


def build_model_set(
    *,
    space_key: str = SPACE_A,
    suffix: str = "",
    dimensions: int = DIMENSIONS,
    repos: Mapping[FaceModelRole, str] | None = None,
    unsourced: tuple[FaceModelRole, ...] = (),
) -> ModelSet:
    """Build the resolved model set the engine is loaded with.

    The set is resolved from the same registry rows the other specs read, so its
    provenance is the resolver's own copy and never a second literal here (ADR-0017 §1:
    ``resolve_model_set`` copies each role's ``source``).

    Args:
        space_key: The embedding space the set serves.
        suffix: The suffix every sentinel carries, so a promoted set differs.
        dimensions: The embedding width the set declares.
        repos: The pack repo one role's row should name, overriding the shipped one.
        unsourced: The roles whose row names no provenance at all.

    Returns:
        The frozen model set the resolver produces for the same data.

    """
    return resolve_model_set(
        build_platform_settings_for(space_key),
        build_model_documents(
            space_key=space_key,
            suffix=suffix,
            dimensions=dimensions,
            repos=repos,
            unsourced=unsourced,
        ),
    )


def memory_logger(level: str = "trace") -> tuple[Logger, MemorySink]:
    """Build the logger the host would be given, over a recording sink.

    Args:
        level: The threshold to configure.

    Returns:
        The logger and the sink it writes to.

    """
    sink = MemorySink()
    logger = Logger(sink, level=level, context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    return logger, sink


def solid_image_png(width: int, height: int, colour: tuple[int, int, int]) -> bytes:
    """Return a PNG of one solid colour at one size.

    A preprocessing spec needs bytes that decode to known pixels, not a photograph: the
    colour fixes what every channel of the tensor must become.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        colour: The RGB value every pixel carries.

    Returns:
        The encoded PNG bytes.

    """
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def boxed_image_png(width: int, height: int, *, box: tuple[int, int, int, int]) -> bytes:
    """Return a white rectangle on a black field, as a PNG.

    The rectangle is a face's bounding box: a crop spec can then read how much of the crop
    the box covers, which is the margin the profile declares.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        box: The rectangle, as ``(left, top, right, bottom)``.

    Returns:
        The encoded PNG bytes.

    """
    image = Image.new("RGB", (width, height), (0, 0, 0))
    image.paste((255, 255, 255), box)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass(frozen=True)
class InferenceHarness:
    """One backend, its resolved set, its cache and the image a spec feeds it."""

    engine: InferencePort
    model_set: ModelSet
    cache: ModelCache
    image: bytes
    logger: Logger
    sink: MemorySink

    async def __aenter__(self) -> InferenceHarness:
        """Return the built harness, so a spec drives it with ``async with``.

        Returns:
            This harness.

        """
        return self

    async def __aexit__(self, *_exception: object) -> None:
        """Release the engine, so no spec leaves one open.

        Args:
            *_exception: The exception triplet pytest passes; unused.

        """
        self.engine.close()


class InferencePortConformance:
    """The contract every inference backend satisfies, driven through one harness."""

    async def test_load_reports_the_detection_and_recognition_keys(
        self, build: Callable[[], InferenceHarness]
    ) -> None:
        """The heartbeat and the report carry these two keys, so ``load`` sets them."""
        async with build() as harness:
            before = harness.engine.model_keys
            await harness.engine.load(harness.model_set, cache=harness.cache)
            after = harness.engine.model_keys

        assert before == ModelKeys(detection="", recognition=""), (
            f"an engine that has loaded nothing must report no model keys, got {before!r}"
        )
        assert after == ModelKeys(
            detection=harness.model_set.detection_key,
            recognition=harness.model_set.recognition_key,
        ), f"load must report the loaded set's keys, got {after!r}"

    async def test_a_non_empty_image_yields_at_least_one_detection(
        self, build: Callable[[], InferenceHarness]
    ) -> None:
        """The pipeline's whole job depends on a face in the image being found."""
        async with build() as harness:
            await harness.engine.load(harness.model_set, cache=harness.cache)
            detections = harness.engine.detect(harness.image)

        assert isinstance(detections, tuple), (
            f"detect must answer an immutable sequence, got {type(detections).__name__}"
        )
        assert len(detections) >= 1, "the fixture image holds a face, so detect must find one"
        for detection in detections:
            assert 0.0 <= detection.score <= 1.0, (
                f"a detector score is a probability, got {detection.score!r}"
            )
            assert detection.box.width > 0 and detection.box.height > 0, (
                f"a detection must have a positive box, got {detection.box!r}"
            )

    async def test_an_embedding_has_the_resolved_width(
        self, build: Callable[[], InferenceHarness]
    ) -> None:
        """The width comes from the registry row, so a wrong model is a wrong vector."""
        async with build() as harness:
            await harness.engine.load(harness.model_set, cache=harness.cache)
            detection = harness.engine.detect(harness.image)[0]
            embedding = harness.engine.embed(harness.image, detection)

        assert len(embedding.vector) == harness.model_set.dimensions, (
            "the vector width must be the model set's own "
            f"{harness.model_set.dimensions}, got {len(embedding.vector)}"
        )

    async def test_an_embedding_is_l2_normalised(
        self, build: Callable[[], InferenceHarness]
    ) -> None:
        """Cosine similarity holds only if both sides carry a unit vector."""
        async with build() as harness:
            await harness.engine.load(harness.model_set, cache=harness.cache)
            detection = harness.engine.detect(harness.image)[0]
            embedding = harness.engine.embed(harness.image, detection)

        norm = math.sqrt(sum(value * value for value in embedding.vector))
        assert abs(norm - 1.0) <= NORM_TOLERANCE, (
            f"the embedding must be L2-normalised, got a norm of {norm!r}"
        )

    async def test_the_embedding_names_the_space_that_produced_it(
        self, build: Callable[[], InferenceHarness]
    ) -> None:
        """A vector is only comparable inside its own space (schema §17.2)."""
        async with build() as harness:
            await harness.engine.load(harness.model_set, cache=harness.cache)
            detection = harness.engine.detect(harness.image)[0]
            embedding = harness.engine.embed(harness.image, detection)

        assert embedding.space_key == harness.model_set.space_key, (
            "the embedding must name the loaded space "
            f"{harness.model_set.space_key!r}, got {embedding.space_key!r}"
        )

    async def test_two_embeddings_of_the_same_face_are_equal(
        self, build: Callable[[], InferenceHarness]
    ) -> None:
        """A redelivered item must land on the same vector, or a retry is a mismatch."""
        async with build() as harness:
            await harness.engine.load(harness.model_set, cache=harness.cache)
            detection = harness.engine.detect(harness.image)[0]
            first = harness.engine.embed(harness.image, detection)
            second = harness.engine.embed(harness.image, detection)

        assert first == second, "the same image and face must embed identically"

    async def test_close_is_idempotent(self, build: Callable[[], InferenceHarness]) -> None:
        """The boot may close what it already closed, and must not raise for it."""
        async with build() as harness:
            await harness.engine.load(harness.model_set, cache=harness.cache)
            harness.engine.close()
            harness.engine.close()

        assert harness.engine.model_keys.detection, (
            "the idempotent close must follow a real load, or the spec proves nothing"
        )
