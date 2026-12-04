"""The inference doubles: a recording engine, a device probe, a downloader, a resolver.

Contract: `docs/CONVENTIONS.md` §3 (a unit spec substitutes an in-memory fake, never
a backing service) and §8 (blocking work does not run on the event loop, so the
engine's own methods block and the host moves them to a thread).

A fake here has behaviour, not only a call log: the engine answers the detection
and the embedding the spec bound to it, blocks for the interval the spec names,
and counts what the outside world can observe — loads, detections, embeddings and
closes. ``block_seconds`` is a real ``time.sleep`` on purpose: the claim under test
is "a blocking inference call does not stall the loop", and a fake that awaited
would prove nothing. It is the work under test, never a synchronisation delay.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import threading
import time
from typing import TYPE_CHECKING

from factories import build_embedding
from openpic_worker.contracts.inference import BoundingBox, Device, FaceDetection, FaceEmbedding
from openpic_worker.contracts.work_items import ModelKeys
from openpic_worker.inference.registry import ModelSetIncomplete

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from openpic_worker.inference.model_cache import ModelCache
    from openpic_worker.inference.registry import ModelSet

__all__ = ["CountingDownloader", "ProbeDevice", "RecordingEngine", "ScriptedResolver"]

#: The four values a full model set names, in the order the card lists them.
MODEL_KEYS_IN_SET = 4

#: The side of the square box the fake reports, in source-image pixels.
DETECTION_SIDE = 64.0

#: The detector score the fake reports, inside the contract's ``[0, 1]`` range.
DETECTION_SCORE = 0.93


def _sha_seed(payload: bytes) -> int:
    """Return the first four digest bytes of a payload as a seed.

    Args:
        payload: The bytes the embedding must be deterministic for.

    Returns:
        The seed, drawn from the payload's own digest so no generator leaks.

    """
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _write_payload(destination: Path, payload: bytes) -> None:
    """Write one model body to its destination, creating the parent directory.

    The write runs on a worker thread, because a fake stands in for the adapter that
    would download over the network and must not block the loop either.

    Args:
        destination: The file the body is written to.
        payload: The bytes to write.

    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


class RecordingEngine:
    """The inference port double: bound answers, bound failures, observable counts.

    Every method the port declares is implemented with the port's own signature,
    so ``isinstance`` against a runtime-checkable port holds and the conformance
    suite can drive it unchanged.
    """

    def __init__(
        self,
        *,
        device: Device = Device.cuda,
        load_failure: BaseException | None = None,
        detect_failure: BaseException | None = None,
        embed_failure: BaseException | None = None,
        block_seconds: float = 0.0,
        detections_per_image: int = 1,
        requested_providers: tuple[str, ...] = (),
    ) -> None:
        """Bind the device, the failures and the interval each call blocks for.

        Args:
            device: The device the engine reports.
            load_failure: The failure ``load`` raises instead of loading.
            detect_failure: The failure ``detect`` raises instead of detecting.
            embed_failure: The failure ``embed`` raises instead of embedding.
            block_seconds: How long one ``detect`` blocks its thread.
            detections_per_image: How many faces one non-empty image holds.
            requested_providers: The provider order this engine asked its runtime
                for; a fake runs no runtime, so the spec binds the fact.

        """
        self.device = device
        self.requested_providers = requested_providers
        self.model_keys = ModelKeys(detection="", recognition="")
        self.loads = 0
        self.detects = 0
        self.embeds = 0
        self.closes = 0
        self.loaded_sets: list[ModelSet] = []
        self.load_threads: list[int] = []
        self.detect_threads: list[int] = []
        self.closed = False
        #: The failures a spec binds or clears between items; mutable on purpose.
        self.load_failure = load_failure
        self.detect_failure = detect_failure
        self.embed_failure = embed_failure
        self._block_seconds = block_seconds
        self._detections_per_image = detections_per_image
        self._model_set: ModelSet | None = None

    async def load(self, model_set: ModelSet, *, cache: ModelCache) -> None:
        """Fetch each model through the cache and adopt the set, counting the load.

        Args:
            model_set: The resolved set this process serves.
            cache: The model cache every sub-model is fetched through.

        Raises:
            BaseException: The bound load failure, unchanged.

        """
        self.loads += 1
        self.load_threads.append(threading.get_ident())
        if self.load_failure is not None:
            raise self.load_failure
        for model_key in (
            model_set.detection_key,
            model_set.landmark_key,
            model_set.attribute_key,
            model_set.recognition_key,
        ):
            await cache.ensure(model_key)
        self._model_set = model_set
        self.loaded_sets.append(model_set)
        self.model_keys = ModelKeys(
            detection=model_set.detection_key,
            recognition=model_set.recognition_key,
        )

    def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Return the faces the bound image holds, after the bound block.

        Args:
            image: The decoded image bytes.

        Returns:
            One detection per face; an empty payload holds none.

        Raises:
            RuntimeError: When the engine was never loaded or was closed.
            BaseException: The bound detection failure, unchanged.

        """
        self.detects += 1
        self.detect_threads.append(threading.get_ident())
        self._require_open()
        if self._block_seconds:
            time.sleep(self._block_seconds)
        if self.detect_failure is not None:
            raise self.detect_failure
        if not image:
            return ()
        box = BoundingBox(x=0.0, y=0.0, width=DETECTION_SIDE, height=DETECTION_SIDE)
        return tuple(
            FaceDetection(box=box, score=DETECTION_SCORE) for _ in range(self._detections_per_image)
        )

    def embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Return one deterministic L2-normalised vector for a detected face.

        Args:
            image: The decoded image bytes the face was found in.
            detection: The face the vector is measured for.

        Returns:
            The embedding, of the loaded set's width and naming its space.

        Raises:
            RuntimeError: When the engine was never loaded or was closed.
            BaseException: The bound embedding failure, unchanged.

        """
        self.embeds += 1
        self._require_open()
        if self.embed_failure is not None:
            raise self.embed_failure
        model_set = self._model_set
        if model_set is None:
            message = "the engine has no model set loaded"
            raise RuntimeError(message)
        seed = _sha_seed(
            image
            + repr(
                (
                    detection.box.x,
                    detection.box.y,
                    detection.box.width,
                    detection.box.height,
                )
            ).encode()
        )
        raw = build_embedding(dimensions=model_set.dimensions, seed=seed)
        norm = math.sqrt(sum(value * value for value in raw)) or 1.0
        return FaceEmbedding(
            vector=tuple(value / norm for value in raw),
            space_key=model_set.space_key,
        )

    def close(self) -> None:
        """Release the engine; idempotent, so the host may close it twice."""
        self.closes += 1
        self.closed = True

    def _require_open(self) -> None:
        """Refuse work on an engine that was never loaded or was closed.

        Raises:
            RuntimeError: When there is no loaded set or the engine is closed.

        """
        if self._model_set is None or self.closed:
            message = "the engine is not loaded, or it is already closed"
            raise RuntimeError(message)


class ProbeDevice:
    """The device probe double: the devices the spec says the host has."""

    def __init__(self, *, available: frozenset[Device] = frozenset({Device.cuda})) -> None:
        """Bind the available device set.

        Args:
            available: The devices the probe reports as present.

        """
        self._available = available
        self.probes = 0

    def available_devices(self) -> frozenset[Device]:
        """Return the bound set.

        Returns:
            The present devices.

        """
        self.probes += 1
        return self._available


class CountingDownloader:
    """The model downloader double: one deterministic body per requested key."""

    def __init__(
        self, *, payload: bytes = b"model-weights-spec", failure: BaseException | None = None
    ) -> None:
        """Bind the body every download writes and the failure it may raise.

        Args:
            payload: The bytes written to the destination.
            failure: The failure a download raises instead of writing.

        """
        self._payload = payload
        self._failure = failure
        #: Every model key a download was asked for, in call order.
        self.downloads: list[str] = []

    async def download(self, model_key: str, destination: Path) -> None:
        """Write the bound payload to the destination, recording the request.

        Args:
            model_key: The model being fetched.
            destination: The file the bytes are written to.

        Raises:
            BaseException: The bound failure, unchanged.

        """
        self.downloads.append(model_key)
        if self._failure is not None:
            raise self._failure
        await asyncio.to_thread(_write_payload, destination, self._payload)

    def count(self, model_key: str) -> int:
        """Return how often one model was downloaded.

        Args:
            model_key: The model to count.

        Returns:
            The number of download calls for that model.

        """
        return self.downloads.count(model_key)


class ScriptedResolver:
    """The model-resolver double: one set per space, recording what it was asked."""

    def __init__(
        self,
        *,
        by_space: Mapping[str, ModelSet],
        default: ModelSet | None = None,
        failure: BaseException | None = None,
    ) -> None:
        """Bind the sets per space, the no-space answer and an optional failure.

        Args:
            by_space: The set each named space resolves to.
            default: The set the resolver answers when no space is named, as the
                first load before an answer arrives.
            failure: The failure every resolve raises instead.

        """
        self._by_space = dict(by_space)
        self._default = default
        self._failure = failure
        #: Every space key a resolve was asked for, in call order.
        self.asked: list[str | None] = []

    async def resolve(self, space_key: str | None = None) -> ModelSet:
        """Return the set for a space, recording the question.

        Args:
            space_key: The space to resolve, or ``None`` before an answer.

        Returns:
            The bound set.

        Raises:
            ModelSetIncomplete: When the space has no set bound.
            BaseException: The bound failure, unchanged.

        """
        self.asked.append(space_key)
        if self._failure is not None:
            raise self._failure
        if space_key is None:
            if self._default is None:
                raise ModelSetIncomplete(space_key="", missing_roles=("recognition",))
            return self._default
        try:
            return self._by_space[space_key]
        except KeyError:
            raise ModelSetIncomplete(space_key=space_key, missing_roles=("recognition",)) from None
