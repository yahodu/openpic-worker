"""ADR-0017 U7-U14 — the engine: four sessions, one executor, one run per role per image.

Contract: ADR-0017 §2 (the profile is selected per role before a session exists), §6 (one
``session.run`` per role per image, the crops of one image in one call, and one
single-thread executor built with the engine), §7 (``ORT_SEQUENTIAL``, one intra-op and one
inter-op thread, and the provider order per device) and §8 (``onnxruntime`` is imported
inside ``load``, never at module scope). ADR-0015 pins the port surface, so this is the
adapter that satisfies it.

The session is injected (``session_factory``), so the merge gate never imports the vendor
runtime (ADR-0016) and every claim above is measurable through the double in
``fakes/inference_onnx.py``: the options it was called with, the order the four sessions
were built in, the shape of each blob and the thread that ran it.

The frames and the synthetic detector result are built by the spec, so no ONNX file and no
model cache are needed; G1 remains the real-artifact measurement.

Two findings of the PR #235 review are pinned here: ``load`` built its four sessions
inline on the event loop (H1), and ``close`` released a session before it joined the one
executor (M3). The same double measures both — the factory records the thread it ran on
and can hold one build, or one ``run``, on an event.

Two findings of the PR #261 review are pinned here too: a successful reload dropped the
four sessions it replaced without closing any of them (F1), and the vendor factory's own
resolution ran off the loop with no spec observing it (F2). ``RecordingSessionFactory``
therefore also counts the closes of the sessions it built and can be told to fail after a
first successful load, which is what separates the two halves of a reload.

The execution-mode word is pinned last (card ``t_e948ac9e``): ``_execution_mode`` is pure
and refuses a word the adapter does not name, and ``_vendor_factory`` maps the word to the
vendor constant by name. ``FakeOnnxRuntime`` doubles the lazily imported module, so both
claims are measured on a host that installed no extra — a typo can no longer select
``ORT_PARALLEL`` and drop ADR-0017 §7's single-threading unnoticed.

Two findings of the PR #265 review extend the same release: it ran its four vendor closes
on the event loop, starving the heartbeat for the length of the release (F1 residual,
conventions §8 and ADR-0015 §Decision), and a raising close escaped ``load`` as a bare
``RuntimeError``, leaking the four freshly built sessions (F2 residual).
``InferenceSessionDouble`` therefore records the thread of every close attempt and can be
told to fail one, so both arms are observable without a clock.

F2b pins the release that fails inside a *successful* load: the promotion stands and the
retired session is leaked with no line anywhere, because ``load`` returns normally. The
ruling is ``ADR-0025`` (minted by card ``t_f2dec013``): exactly one ``warn`` per failed
``session.close()``, event ``inference.session.release_failed``, naming the role and the
failure's type only — never the cache path, a model key, the image the engine served or
the vendor's own text (conventions §6.5, §6.6). ``TestTheReleaseFailureWarn`` measures
that record and ``TestTheEngineLoggerSeam`` measures that ``build_engine`` hands the
engine the logger the boot owns, so no host has to guess a leak from silence.

The warn added there is itself the release path's first failure channel, and ``load``
awaits it, so the residual the PR #282 review measured is pinned here too: a sink whose
``emit`` raises cannot fail a load whose promoted set is already installed, and cannot
skip the releases that follow the failing one
(``TestTheReleaseWarnNeverFailsTheLoad``).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest
from factories.inference import PROMOTED_SUFFIX, SPACE_B
from fakes.inference_engine import CountingDownloader, ProbeDevice
from fakes.inference_onnx import (
    INPUT_NAME,
    RUN_EXITED,
    SESSION_CLOSED,
    DetectionBox,
    FakeOnnxRuntime,
    GatedSessionFactory,
    RecordingSessionFactory,
    RunGate,
    SessionPlan,
    scrfd_outputs,
)
from fixtures.api_values import TRACE_ID, WORKER_ID
from fixtures.inference_contract import build_model_set, memory_logger, solid_image_png
from openpic_worker.adapters.inference.get_engine import build_engine
from openpic_worker.adapters.inference.onnx import (
    OnnxInferenceEngine,
    _execution_mode,
    _vendor_factory,
)
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.inference import Device
from openpic_worker.contracts.work_items import FaceModelRole, ModelKeys
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.inference.registry import REQUIRED_ROLES
from openpic_worker.logging.port import Logger
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: The detector layout the synthetic result is built with: the shipped model's three
#: feature levels and its two anchors per cell (the profiles spec pins the citation).
DETECTION_STRIDES = (8, 16, 32)
DETECTION_ANCHORS = 2

#: The nine output names a SCRFD detector declares: scores, then distances, then keypoints.
DETECTION_OUTPUT_NAMES = tuple(f"det_{index}" for index in range(9))

#: The provider order ADR-0017 §7 pins per device.
PROVIDERS_FOR = {
    Device.cuda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    Device.cpu: ("CPUExecutionProvider",),
}

#: The model-set attributes naming each role's key, in the order ``load`` builds sessions.
SESSION_KEYS = (
    "detection_key",
    "landmark_key",
    "attribute_key",
    "recognition_key",
)

#: The token the adapter pins for ``ORT_SEQUENTIAL``. It is a word rather than the vendor's
#: constant so the spec never imports the runtime; the real factory maps one to the other.
SEQUENTIAL = "sequential"

#: A face cap far above every synthetic face count, so only the cap spec measures one.
UNCAPPED = 128

#: The face cap the cap spec would enforce, below the number of boxes that spec feeds.
#: Kept as one value so a reader sees it is not the engine's own default.
CAPPED_FACES = 2

#: The width the promoted set declares: its own, so a vector the engine serves names the
#: set that produced it (schema §17.2, ``dimensions``).
PROMOTED_DIMENSIONS = 768

#: The event one replaced session's failed release is reported under (ADR-0025, minted by
#: card ``t_f2dec013``): one line per failed ``session.close()``, naming the role.
RELEASE_FAILED_EVENT = "inference.session.release_failed"

#: The unique text one armed replaced session raises, which no record may carry: a vendor
#: message may hold the model path (conventions §6.5, §6.6).
RELEASE_FAILURE_TEXT = "close exploded: sentinel-6f3a1c"

#: The side of every synthetic frame: the detector profile's own input side, so a decoded
#: box is already in source pixels (the profiles spec pins that size).
IMAGE_SIDE = 640

#: How close to one an L2 norm must be, loose enough for a float32 round trip.
NORM_TOLERANCE = 1e-5

#: How close a vector component must be to the normalised synthetic row.
VECTOR_TOLERANCE = 1e-5

#: The probe's timeout, in seconds: a fresh interpreter imports the package and prints.
PROBE_TIMEOUT_SECONDS = 60

#: How long one scripted session build blocks its thread. A real session init is
#: seconds; four builds only have to outlast the tick period of the measuring task.
SESSION_BUILD_SECONDS = 0.05

#: The tick period of the independent coroutine that measures the loop during a load.
TICK_INTERVAL_SECONDS = 0.01

#: The fewest ticks that must complete while load builds four 50 ms sessions. A
#: blocked loop completes at most a handful, one per cache fetch; a free one completes
#: nearly twenty.
MINIMUM_TICKS_DURING_THE_BUILD = 5

#: The bound on one spec thread. The spec releases the gate itself, so this only fires
#: when the fake or the implementation deadlocks.
THREAD_JOIN_SECONDS = 10.0

#: The bound on the wait for a session close that must not happen at all. The current
#: ordering reaches the session within microseconds of the thread starting; the bound
#: only removes the race, so the spec never waits for a clock to say "not yet".
CLOSE_ORDER_WINDOW_SECONDS = 2.0

#: The mark the closing thread appends once ``close`` returns, completing the order.
CLOSE_RETURNED = "close returned"

#: The probe that imports every module on the adapter's import path and reports whether
#: the vendor module loaded.
PROBE_IMPORT = """
import json
import sys

import openpic_worker.adapters.inference.onnx
import openpic_worker.adapters.inference.preprocess
import openpic_worker.adapters.inference.profiles

print(
    json.dumps(
        sorted(
            name
            for name in sys.modules
            if name == "onnxruntime" or name.startswith("onnxruntime.")
        )
    )
)
"""

#: The probe that constructs the real adapter with an injected factory and builds the fake
#: engine through the factory, then reports whether the vendor module loaded.
PROBE_FACTORY = """
import json
import sys

from openpic_worker.adapters.inference.get_engine import build_engine
from openpic_worker.adapters.inference.onnx import OnnxInferenceEngine
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.inference import Device
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger


class ProbedDevice:
    def available_devices(self):
        return frozenset({Device.cpu})


class ProbedSessionFactory:
    def __call__(self, path, **options):
        raise AssertionError("the probe never loads a model")


with open(sys.argv[1], encoding="utf-8") as handle:
    environment = json.load(handle)

logger = Logger(
    MemorySink(),
    level="trace",
    context={"traceId": "0" * 32, "workerId": "probe"},
)
OnnxInferenceEngine(device=Device.cpu, session_factory=ProbedSessionFactory())
build_engine(
    load_settings({**environment, "INFERENCE_BACKEND": "fake"}),
    logger=logger,
    probe=ProbedDevice(),
)

print(
    json.dumps(
        sorted(
            name
            for name in sys.modules
            if name == "onnxruntime" or name.startswith("onnxruntime.")
        )
    )
)
"""


@dataclass(frozen=True)
class EngineHarness:
    """The engine under test, with every seam it was built from."""

    engine: OnnxInferenceEngine
    factory: RecordingSessionFactory
    model_set: ModelSet
    cache: ModelCache
    downloader: CountingDownloader


@dataclass(frozen=True)
class CloseHandshake:
    """The record of one close that arrived while a detection was inside ``run``."""

    events: tuple[str, ...]
    closed_under_the_run: bool
    failures: tuple[BaseException, ...]
    unfinished: tuple[str, ...]


class EngineWithLoggerSeam(Protocol):
    """The engine constructor ADR-0025 (card ``t_f2dec013``) specifies.

    The shipped class takes no ``logger`` yet, so this module declares the constructor
    the ruling requires and casts the class to it: the seam is stated where a spec
    reads it instead of hidden behind a loose call or a suppression, and on the shipped
    code the named keyword is still the ``TypeError`` that proves the seam is absent.
    """

    def __call__(
        self,
        *,
        device: Device,
        session_factory: object | None = None,
        max_faces: int = UNCAPPED,
        logger: Logger | None = None,
    ) -> OnnxInferenceEngine:
        """Build one engine over the seams the boot supplies.

        Args:
            device: The device the host selected for this process.
            session_factory: The session seam; the vendor runtime is used when omitted.
            max_faces: The most faces one image may report.
            logger: The logger the engine warns on; ``None`` keeps it silent.

        Returns:
            The engine, ready for ``load``.

        """
        ...


def _engine_for(
    *,
    device: Device,
    factory: RecordingSessionFactory,
    max_faces: int,
    logger: Logger | None,
) -> OnnxInferenceEngine:
    """Build the engine, naming the optional logger seam only when a spec supplies one.

    The seam is optional, so a spec that measures something else builds the engine
    without naming it: the shipped constructor takes no ``logger`` argument at all, and
    every pre-existing spec must keep building the engine the way it always has.

    Args:
        device: The device the engine reports and configures for.
        factory: The session factory double the engine builds its sessions from.
        max_faces: The face cap the engine applies.
        logger: The logger the engine warns on, or ``None`` to leave the seam unnamed.

    Returns:
        The engine, built the way the boot builds it.

    """
    constructor = cast("EngineWithLoggerSeam", OnnxInferenceEngine)
    if logger is None:
        return constructor(device=device, session_factory=factory, max_faces=max_faces)
    return constructor(device=device, session_factory=factory, max_faces=max_faces, logger=logger)


def _box(column: int, row: int, score: float, *, size: float = 10.0) -> DetectionBox:
    """Return one synthetic anchor on the first feature level.

    Args:
        column: The grid column the anchor sits on.
        row: The grid row the anchor sits on.
        score: The probability the detector reports for it.
        size: The box's half-extent in stride units.

    Returns:
        The synthetic anchor.

    """
    return DetectionBox(level=0, cell=(column, row), distance=(0.0, 0.0, size, size), score=score)


def _detection_script(
    boxes: Sequence[DetectionBox],
) -> Callable[[np.ndarray], Sequence[np.ndarray]]:
    """Return the detector script that answers one blob with the bound anchors.

    Args:
        boxes: The anchors the synthetic result carries.

    Returns:
        The script, which sizes the grid from the blob it is fed.

    """

    def script(blob: np.ndarray) -> Sequence[np.ndarray]:
        return scrfd_outputs(
            input_height=int(blob.shape[2]),
            input_width=int(blob.shape[3]),
            strides=DETECTION_STRIDES,
            anchors_per_cell=DETECTION_ANCHORS,
            boxes=boxes,
        )

    return script


def _recognition_script(model_set: ModelSet) -> Callable[[np.ndarray], Sequence[np.ndarray]]:
    """Return the recognition script: one distinguishable row per face in the batch.

    Args:
        model_set: The set whose width the rows carry.

    Returns:
        The script.

    """

    def script(blob: np.ndarray) -> Sequence[np.ndarray]:
        base = np.arange(model_set.dimensions, dtype=np.float32)
        rows = np.stack([base + np.float32(index) for index in range(blob.shape[0])])
        return (rows,)

    return script


def _plans(model_set: ModelSet, boxes: Sequence[DetectionBox]) -> dict[str, SessionPlan]:
    """Return one scripted plan per model key, shaped as each model really answers.

    Args:
        model_set: The set whose keys name the plans.
        boxes: The anchors the detector's result carries.

    Returns:
        The plan for each of the four model keys.

    """
    return {
        model_set.detection_key: SessionPlan(
            output_names=DETECTION_OUTPUT_NAMES,
            script=_detection_script(boxes),
        ),
        model_set.landmark_key: SessionPlan(
            output_names=("landmark_2d",),
            script=lambda blob: (np.zeros((blob.shape[0], 212), dtype=np.float32),),
        ),
        model_set.attribute_key: SessionPlan(
            output_names=("genderage",),
            script=lambda blob: (np.zeros((blob.shape[0], 3), dtype=np.float32),),
        ),
        model_set.recognition_key: SessionPlan(
            output_names=("embedding",),
            script=_recognition_script(model_set),
        ),
    }


def _current_and_promoted() -> tuple[ModelSet, ModelSet]:
    """Return the set a process serves and the set a promotion moves it to.

    The promoted set carries its own space key, its own suffix and its own width, so a
    vector the engine serves after the reload names the set that produced it.

    Returns:
        The current set and the promoted one.

    """
    return (
        build_model_set(),
        build_model_set(
            space_key=SPACE_B,
            suffix=PROMOTED_SUFFIX,
            dimensions=PROMOTED_DIMENSIONS,
        ),
    )


def _harness(
    tmp_path: Path,
    *,
    device: Device = Device.cpu,
    boxes: Sequence[DetectionBox] = (),
    model_set: ModelSet | None = None,
    reload_sets: Sequence[ModelSet] = (),
    factory_failure: BaseException | None = None,
    max_faces: int = UNCAPPED,
    delay_seconds: float = 0.0,
    gate: RunGate | None = None,
    logger: Logger | None = None,
) -> EngineHarness:
    """Build the engine over the session factory double and a throw-away model cache.

    Args:
        tmp_path: The one writable directory this cache may use.
        device: The device the engine reports and configures for.
        boxes: The anchors the detector's result carries.
        model_set: The set to load; the shipped one when omitted.
        reload_sets: The sets a later load in this spec will load, so the factory is
            scripted for each of them too.
        factory_failure: The failure the factory raises instead of building a session.
        max_faces: The face cap the engine applies.
        delay_seconds: How long one session build blocks its thread.
        gate: The barrier the detection session's one run holds; when given, the
            detection session is the gated double and ``delay_seconds`` is unused.
        logger: The logger the engine warns on (ADR-0025). It is an optional seam, so
            an omitted one is passed nothing and the engine stays silent.

    Returns:
        The engine and every seam it was built from.

    """
    resolved = model_set if model_set is not None else build_model_set()
    plans: dict[str, SessionPlan] = {}
    for served in (resolved, *reload_sets):
        plans.update(_plans(served, boxes))
    factory: RecordingSessionFactory
    if gate is None:
        factory = RecordingSessionFactory(
            plans=plans, failure=factory_failure, delay_seconds=delay_seconds
        )
    else:
        factory = GatedSessionFactory(plans=plans, gate=gate, gated_key=resolved.detection_key)
    downloader = CountingDownloader()
    cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=downloader)
    engine = _engine_for(device=device, factory=factory, max_faces=max_faces, logger=logger)
    return EngineHarness(
        engine=engine,
        factory=factory,
        model_set=resolved,
        cache=cache,
        downloader=downloader,
    )


def _keys_of(model_set: ModelSet) -> tuple[str, ...]:
    """Return the four model keys of a set, in the order a load must create them.

    Args:
        model_set: The set to read.

    Returns:
        The four model keys.

    """
    return cast("tuple[str, ...]", tuple(getattr(model_set, name) for name in SESSION_KEYS))


def _session_keys(harness: EngineHarness) -> tuple[str, ...]:
    """Return the four model keys the harness's set is served by.

    Args:
        harness: The harness to read.

    Returns:
        The four model keys.

    """
    return _keys_of(harness.model_set)


def _image(side: int = IMAGE_SIDE) -> bytes:
    """Return one solid PNG at the given side.

    Args:
        side: The frame's width and height in pixels.

    Returns:
        The encoded PNG bytes.

    """
    return solid_image_png(side, side, (10, 20, 30))


def _image_renderings(image: bytes) -> tuple[str, ...]:
    """Return every form in which a serialised record could carry an image payload.

    A record is text, so an image that reached one arrived as decoded text, as the
    escaped body of a JSON string, as base64 or as hex. Each rendering is returned so
    one substring check per form rules all of them out.

    Args:
        image: The encoded image bytes the engine was serving.

    Returns:
        The renderings that a serialised record must not contain.

    """
    text = image.decode("latin-1")
    return (
        text,
        json.dumps(text)[1:-1],
        base64.b64encode(image).decode("ascii"),
        image.hex(),
    )


def _float32(value: float) -> float:
    """Return the value as it survives a float32 round trip.

    Args:
        value: A vector component.

    Returns:
        The same value after being stored as one float32.

    """
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _expectation(index: int, dimensions: int) -> tuple[float, ...]:
    """Return the unit vector the recognition script's row ``index`` normalises to.

    Args:
        index: The face's position in the crop batch.
        dimensions: The set's embedding width.

    Returns:
        The expected components.

    """
    raw = np.arange(dimensions, dtype=np.float32) + np.float32(index)
    unit = raw / np.linalg.norm(raw)
    return tuple(float(value) for value in unit)


async def _loaded(harness: EngineHarness) -> EngineHarness:
    """Load the harness's model set.

    Args:
        harness: The harness to load.

    Returns:
        The same harness, loaded.

    """
    await harness.engine.load(harness.model_set, cache=harness.cache)
    return harness


async def _warmed(harness: EngineHarness) -> EngineHarness:
    """Fetch every model once, so a later measurement sees only the session builds.

    A cold load awaits the downloader once per model, which hands the loop control and
    would let the ticker of an off-loop measurement count a fetch instead of a build.

    Args:
        harness: The harness whose cache is filled.

    Returns:
        The same harness, with its four model files present.

    """
    for name in SESSION_KEYS:
        await harness.cache.ensure(cast("str", getattr(harness.model_set, name)))
    return harness


async def _tick(completed: list[int]) -> None:
    """Count the ticks that complete while another task runs.

    Args:
        completed: The list one entry is appended to per tick.

    """
    while True:
        await asyncio.sleep(TICK_INTERVAL_SECONDS)
        completed.append(1)


def _start(
    name: str, target: Callable[[], object], failures: list[BaseException]
) -> threading.Thread:
    """Start one spec thread and keep the failure it raises instead of losing it.

    Args:
        name: The thread's name, so a thread that never finishes names itself.
        target: The call the thread makes.
        failures: The list the thread appends its failure to.

    Returns:
        The started thread.

    """

    def body() -> None:
        try:
            target()
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=body, name=name, daemon=True)
    thread.start()
    return thread


def _close_engine(engine: OnnxInferenceEngine, gate: RunGate) -> None:
    """Close the engine and mark the gate's log, so the order stays readable.

    Args:
        engine: The engine the spec closes from the second thread.
        gate: The barrier the gated run holds on, and the log it appends to.

    """
    engine.close()
    gate.events.append(CLOSE_RETURNED)


def _close_while_the_model_runs(
    harness: EngineHarness, image: bytes, gate: RunGate
) -> CloseHandshake:
    """Close the engine from a second thread while a detection is inside ``run``.

    The gate is released whether or not the close reached a session, so no spec leaves a
    thread blocked behind a failed assertion.

    Args:
        harness: The loaded harness whose engine is closed.
        image: The image the gated detection decodes.
        gate: The barrier the scripted detection holds on.

    Returns:
        What the two threads and the gate recorded.

    """
    failures: list[BaseException] = []
    detecting = _start("onnx-engine-detect", lambda: harness.engine.detect(image), failures)
    assert gate.entered.wait(timeout=THREAD_JOIN_SECONDS), (
        "the scripted detection never reached the model's run"
    )
    closing = _start("onnx-engine-close", lambda: _close_engine(harness.engine, gate), failures)
    try:
        closed_under_the_run = gate.closed.wait(timeout=CLOSE_ORDER_WINDOW_SECONDS)
    finally:
        gate.release.set()
    for thread in (detecting, closing):
        thread.join(timeout=THREAD_JOIN_SECONDS)
    return CloseHandshake(
        events=tuple(gate.events),
        closed_under_the_run=closed_under_the_run,
        failures=tuple(failures),
        unfinished=tuple(thread.name for thread in (detecting, closing) if thread.is_alive()),
    )


class TestTheLoad:
    """U7 — four sessions, four fetches, and the two keys the heartbeat reports."""

    async def test_load_creates_one_session_per_role_in_pipeline_order(
        self, tmp_path: Path
    ) -> None:
        """A mis-ordered load would serve one model's output as another's (ADR-0017 §6).

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path)

        await _loaded(harness)

        created = [call.model_key for call in harness.factory.calls]
        assert created == list(_session_keys(harness)), (
            "load must build one session per role, in detection/landmark/attribute/"
            f"recognition order: got {created}"
        )

    async def test_load_fetches_each_of_the_four_models_through_the_cache(
        self, tmp_path: Path
    ) -> None:
        """Every model is fetched once through the cache, in the role order.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path)

        await _loaded(harness)

        assert harness.downloader.downloads == list(_session_keys(harness)), (
            "load must fetch each of the four models through the cache once, in role "
            f"order; got {harness.downloader.downloads}"
        )

    async def test_load_reports_the_detection_and_recognition_keys(self, tmp_path: Path) -> None:
        """The heartbeat and the report carry exactly those two keys (schema §18.2).

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path)

        await _loaded(harness)

        assert harness.engine.model_keys == ModelKeys(
            detection=harness.model_set.detection_key,
            recognition=harness.model_set.recognition_key,
        ), f"load must report the loaded pair, got {harness.engine.model_keys!r}"

    async def test_a_factory_failure_is_a_model_load_failed(self, tmp_path: Path) -> None:
        """A session that cannot be built is retryable infrastructure, not a crash.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(
            tmp_path,
            factory_failure=RuntimeError("the session could not be initialised"),
        )

        with pytest.raises(ModelLoadFailed):
            await harness.engine.load(harness.model_set, cache=harness.cache)

    async def test_an_unknown_source_is_refused_before_a_session_is_created(
        self, tmp_path: Path
    ) -> None:
        """A promoted row no profile knows must fail the load, not load with a guess.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        model_set = build_model_set(repos={FaceModelRole.recognition: "hf://other/pack"})
        harness = _harness(tmp_path, model_set=model_set)

        with pytest.raises(ModelLoadFailed):
            await harness.engine.load(harness.model_set, cache=harness.cache)

        assert harness.factory.calls == [], (
            "ADR-0017 §2 refuses an unknown source before any session exists, but the "
            f"factory was called {len(harness.factory.calls)} times"
        )

    async def test_a_role_without_a_source_is_refused_before_a_session_is_created(
        self, tmp_path: Path
    ) -> None:
        """A v1 row with no provenance is refused at load, naming the role.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        model_set = build_model_set(unsourced=(FaceModelRole.attribute,))
        harness = _harness(tmp_path, model_set=model_set)

        with pytest.raises(ModelLoadFailed) as refusal:
            await harness.engine.load(harness.model_set, cache=harness.cache)

        assert FaceModelRole.attribute.value in str(refusal.value), (
            f"the refusal must name the unsourced role, got {str(refusal.value)!r}"
        )
        assert harness.factory.calls == [], (
            "the missing source must be refused before any session exists"
        )


class TestTheLoadOffTheLoop:
    """H1 — the four vendor session inits run on the engine's thread, never on the loop.

    ADR-0015 pins one dedicated single-thread executor created with the engine, and the
    vendor work runs there "never on the loop"; conventions §8 forbids a blocking call on
    the loop. A ``load`` that builds four sessions inline freezes the heartbeat and the
    lease renewal for the whole init, so both halves are pinned: the thread that builds,
    and the loop that must keep ticking while it builds.
    """

    async def test_load_builds_the_sessions_off_the_event_loop_thread(self, tmp_path: Path) -> None:
        """A session built on the loop's thread is a blocking call on the loop.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path)
        loop_thread = threading.get_ident()

        await _loaded(harness)

        builders = {call.thread_id for call in harness.factory.calls}
        assert builders, "load never asked the factory for a session"
        assert loop_thread not in builders, (
            "load must not build a session on the event loop's thread: the factory ran "
            f"on {sorted(builders)} and the loop is thread {loop_thread}"
        )

    async def test_the_loop_keeps_ticking_while_load_builds_the_sessions(
        self, tmp_path: Path
    ) -> None:
        """A reload mid-run must leave the heartbeat and the lease alive.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, delay_seconds=SESSION_BUILD_SECONDS)
        await _warmed(harness)
        completed: list[int] = []
        ticker = asyncio.create_task(_tick(completed))

        try:
            await _loaded(harness)
            during_the_build = len(completed)
        finally:
            ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ticker

        assert during_the_build >= MINIMUM_TICKS_DURING_THE_BUILD, (
            "building four "
            f"{SESSION_BUILD_SECONDS * 1000:.0f} ms sessions must not hold the event loop: "
            f"an independent coroutine completed only {during_the_build} ticks while load ran"
        )


class TestTheVendorFactory:
    """F2 — resolving the vendor factory is blocking work, so it runs on the executor.

    ``load`` imports ``onnxruntime`` through ``_vendor_factory`` on first use (ADR-0017
    §8), which is the one blocking call no other spec reaches: they all inject a session
    factory. This one replaces the module's own resolver with a recorder and reads the
    thread it ran on, so no vendor runtime and no network are touched.
    """

    async def test_load_resolves_the_vendor_factory_off_the_event_loop_thread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A vendor import on the loop stalls the heartbeat for the length of the import.

        Args:
            tmp_path: The one writable directory the cache may use.
            monkeypatch: The seam that replaces the module's own resolver.

        """
        model_set = build_model_set()
        factory = RecordingSessionFactory(plans=_plans(model_set, ()))
        threads: list[int] = []

        def recorded_factory() -> RecordingSessionFactory:
            """Record the thread the adapter resolves the vendor factory on.

            Returns:
                The scripted factory the adapter builds its four sessions with.

            """
            threads.append(threading.get_ident())
            return factory

        monkeypatch.setattr(
            "openpic_worker.adapters.inference.onnx._vendor_factory", recorded_factory
        )
        cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=CountingDownloader())
        engine = OnnxInferenceEngine(device=Device.cpu)

        await engine.load(model_set, cache=cache)

        built = [call.model_key for call in factory.calls]
        assert built == list(_keys_of(model_set)), (
            "load without an injected factory must build its four sessions through the "
            f"resolved vendor factory, in role order; got {built}"
        )
        assert len(threads) == 1, (
            f"load must resolve the vendor factory once, got {len(threads)} resolutions"
        )
        loop_thread = threading.get_ident()
        assert threads[0] != loop_thread, (
            "resolving the vendor factory imports the runtime, which is blocking work: it "
            "must run on the engine's executor, never on the event loop's thread "
            f"(ADR-0015, conventions §8); it ran on {threads[0]}, the loop is {loop_thread}"
        )


class TestTheSessionOptions:
    """U8 — the options and the provider order ADR-0017 §7 pins."""

    async def test_the_session_options_are_the_decided_ones(self, tmp_path: Path) -> None:
        """One sequential session, one thread each way: the device is shared by processes.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path)

        await _loaded(harness)

        options = {
            (call.execution_mode, call.intra_op_num_threads, call.inter_op_num_threads)
            for call in harness.factory.calls
        }
        assert options == {(SEQUENTIAL, 1, 1)}, (
            "every session must be sequential with one intra-op and one inter-op thread; "
            f"got {sorted(options)}"
        )

    @pytest.mark.parametrize(
        ("device", "expected"),
        [(Device.cuda, PROVIDERS_FOR[Device.cuda]), (Device.cpu, PROVIDERS_FOR[Device.cpu])],
        ids=["cuda", "cpu"],
    )
    async def test_the_provider_order_follows_the_device(
        self, tmp_path: Path, device: Device, expected: tuple[str, ...]
    ) -> None:
        """CUDA first with a CPU fallback, and the CPU alone on a CPU host (ADR-0017 §7).

        Args:
            tmp_path: The one writable directory the cache may use.
            device: The device the engine reports and configures for.
            expected: The provider order that device owes.

        """
        harness = _harness(tmp_path, device=device)

        await _loaded(harness)

        orders = {call.providers for call in harness.factory.calls}
        assert orders == {expected}, (
            f"a {device.value} engine must ask for {list(expected)}, got {sorted(orders)}"
        )


class TestTheRunsPerImage:
    """U9 — one run per role per image, and the crops of one image in one call."""

    async def test_a_five_face_image_is_one_run_per_role(self, tmp_path: Path) -> None:
        """Five faces are five crops in one call, never five calls (ADR-0017 §6).

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        boxes = tuple(
            _box(column, row, 0.9) for column, row in ((4, 4), (20, 4), (40, 4), (60, 4), (4, 20))
        )
        harness = _harness(tmp_path, boxes=boxes)
        await _loaded(harness)

        detections = harness.engine.detect(_image())
        for detection in detections:
            harness.engine.embed(_image(), detection)

        runs = {
            key: (
                len(harness.factory.session(key).runs),
                harness.factory.session(key).runs[0].blob.shape[0],
            )
            for key in _session_keys(harness)
        }
        assert len(detections) == 5, f"the synthetic result holds five faces, got {len(detections)}"
        assert runs == {
            harness.model_set.detection_key: (1, 1),
            harness.model_set.landmark_key: (1, 5),
            harness.model_set.attribute_key: (1, 5),
            harness.model_set.recognition_key: (1, 5),
        }, (
            "one detection run and one run per secondary role carrying all five crops; "
            f"got (runs, batch) = {runs}"
        )

    async def test_a_run_asks_for_the_names_the_session_declares(self, tmp_path: Path) -> None:
        """A hardcoded input or output name would break on the next artifact.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_box(10, 20, 0.9),))
        await _loaded(harness)

        harness.engine.detect(_image())

        record = harness.factory.session(harness.model_set.detection_key).runs[0]
        assert record.input_name == INPUT_NAME, (
            f"the run must feed the input the session declares, got {record.input_name!r}"
        )
        assert record.output_names == DETECTION_OUTPUT_NAMES, (
            f"the run must ask for the outputs the session declares, got {record.output_names!r}"
        )


class TestDetect:
    """U10 — every face, in source pixels, at a probability; and no face is no error."""

    async def test_detect_returns_every_face_in_source_pixels(self, tmp_path: Path) -> None:
        """The pipeline orders and stores these boxes, so they must be source pixels.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_box(10, 20, 0.9), _box(40, 30, 0.6, size=5.0)))
        await _loaded(harness)

        detections = harness.engine.detect(_image())

        assert len(detections) == 2, f"two anchors above the floor are two faces, got {detections}"
        actual = sorted(
            (detection.box.x, detection.box.y, detection.box.width, detection.box.height)
            for detection in detections
        )
        expected = [(80.0, 160.0, 80.0, 80.0), (320.0, 240.0, 40.0, 40.0)]
        for got, want in zip(actual, expected, strict=True):
            assert got == pytest.approx(want, abs=1.0), (
                f"the boxes must map back to source pixels: got {actual}, want {expected}"
            )
        assert sorted(detection.score for detection in detections) == pytest.approx([0.6, 0.9]), (
            f"every score must be the model's, got {[d.score for d in detections]}"
        )
        assert all(0.0 <= detection.score <= 1.0 for detection in detections), (
            "a detector score is a probability"
        )

    async def test_an_image_with_no_face_returns_an_empty_tuple(self, tmp_path: Path) -> None:
        """Nothing above the floor is an empty answer, never an exception.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=())
        await _loaded(harness)

        detections = harness.engine.detect(_image())

        assert detections == (), f"an image with no face is no detection, got {detections}"

    async def test_the_face_cap_is_applied_to_the_detected_faces(self, tmp_path: Path) -> None:
        """The cap is the engine's own bound, so it must reach the decode it configures.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        boxes = (_box(4, 4, 0.9), _box(20, 4, 0.8), _box(40, 4, 0.7))
        harness = _harness(tmp_path, boxes=boxes, max_faces=CAPPED_FACES)
        await _loaded(harness)

        detections = harness.engine.detect(_image())

        assert len(detections) == CAPPED_FACES, (
            f"a cap of {CAPPED_FACES} must bound three faces, got {len(detections)}"
        )
        assert sorted(detection.score for detection in detections) == pytest.approx([0.8, 0.9]), (
            f"the cap must keep the best faces, got "
            f"{sorted(detection.score for detection in detections)}"
        )


class TestEmbed:
    """U11 — one unit vector per face, of the set's width, naming its space."""

    async def test_embed_returns_a_normalised_float32_vector_of_the_set_width(
        self, tmp_path: Path
    ) -> None:
        """Cosine similarity holds only if the stored vector is unit length.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_box(10, 20, 0.9),))
        await _loaded(harness)
        detections = harness.engine.detect(_image())

        embedding = harness.engine.embed(_image(), detections[0])

        assert len(embedding.vector) == harness.model_set.dimensions, (
            f"the vector must be {harness.model_set.dimensions} wide, got {len(embedding.vector)}"
        )
        assert embedding.space_key == harness.model_set.space_key, (
            f"the embedding must name the loaded space, got {embedding.space_key!r}"
        )
        assert all(_float32(value) == value for value in embedding.vector), (
            "every component must survive a float32 round trip"
        )
        norm = math.sqrt(sum(value * value for value in embedding.vector))
        assert abs(norm - 1.0) <= NORM_TOLERANCE, (
            f"the vector must be L2-normalised, got a norm of {norm!r}"
        )

    async def test_embed_returns_the_vector_of_the_requested_face(self, tmp_path: Path) -> None:
        """The crops are one batch, so the caller must still get its own face back.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        boxes = (_box(4, 4, 0.9), _box(20, 4, 0.9), _box(40, 4, 0.9))
        harness = _harness(tmp_path, boxes=boxes)
        await _loaded(harness)
        detections = harness.engine.detect(_image())

        vectors = [harness.engine.embed(_image(), detection).vector for detection in detections]

        assert [list(vector) for vector in vectors] == [
            pytest.approx(_expectation(index, harness.model_set.dimensions), rel=VECTOR_TOLERANCE)
            for index in range(3)
        ], "each face must receive the row its own crop produced"


class TestClose:
    """U12 — every session released, the one executor stopped first, close idempotent."""

    async def test_close_closes_every_session(self, tmp_path: Path) -> None:
        """A session left open holds its threads and its mappings for the process's life.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path)
        await _loaded(harness)

        harness.engine.close()

        closed = [session.closes for session in harness.factory.sessions.values()]
        assert closed == [1, 1, 1, 1], (
            f"close must release each of the four sessions exactly once, got {closed}"
        )

    async def test_close_is_idempotent(self, tmp_path: Path) -> None:
        """The boot may close what it already closed, and must not raise for it.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path)
        await _loaded(harness)

        harness.engine.close()
        harness.engine.close()

        closed = [session.closes for session in harness.factory.sessions.values()]
        assert closed == [1, 1, 1, 1], (
            f"a second close must not close a session twice, got {closed}"
        )

    async def test_close_stops_the_one_executor_thread(self, tmp_path: Path) -> None:
        """A leaked executor thread keeps the process alive and the device busy.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_box(10, 20, 0.9),))
        await _loaded(harness)
        harness.engine.detect(_image())
        thread = harness.factory.session(harness.model_set.detection_key).runs[0].thread_id

        harness.engine.close()

        assert thread not in {live.ident for live in threading.enumerate()}, (
            f"the executor thread {thread} is still alive after close"
        )

    async def test_close_does_not_close_a_session_under_an_in_flight_run(
        self, tmp_path: Path
    ) -> None:
        """A session closed under a running call is a vendor crash, not a shutdown (M3).

        The one executor is joined first, so the run leaves ``run`` and only then is any
        session released. The gate's log proves that order without sampling a clock; the
        bounded wait only removes the race against the closing thread, which under the
        current ordering reaches the session within microseconds.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        gate = RunGate(wait_seconds=THREAD_JOIN_SECONDS)
        harness = _harness(tmp_path, gate=gate)
        await _loaded(harness)

        handshake = _close_while_the_model_runs(harness, _image(), gate)

        assert not handshake.closed_under_the_run, (
            "close must join the one executor before it releases a session: the detection "
            "was still inside the model's run and a session was closed anyway, with "
            f"{list(handshake.events)} recorded"
        )
        assert handshake.unfinished == (), (
            f"the detection and close must both finish, still running: {list(handshake.unfinished)}"
        )
        assert handshake.failures == (), f"neither thread may fail, got {list(handshake.failures)}"
        assert handshake.events == (RUN_EXITED, SESSION_CLOSED, CLOSE_RETURNED), (
            "the run must leave run, then the session must close, then close must return; "
            f"got {list(handshake.events)}"
        )


class TestTheReload:
    """F1 — a successful reload closes what it replaces; a failed one closes nothing.

    ADR-0015 makes a promotion "the one other load in a process" and pins that a failed
    reload keeps serving the previous set. ``load`` builds the new sessions into a local
    dict, so the sessions it replaces are reachable only through the factory that built
    them: the same factory proves the pair — released on success, untouched on failure —
    and the promoted set's own space and width prove which set serves afterwards.

    Two findings of the PR #265 review extend that release: it must run its vendor closes
    on the engine's one executor rather than the event loop (conventions §8, ADR-0015
    §Decision), and a raising close must neither take the promotion down nor leak the set
    it promoted. ``InferenceSessionDouble.close_threads`` and ``fail_close`` are the two
    observations those arms need; neither reads a clock.
    """

    async def test_a_successful_reload_closes_the_sessions_it_replaces(
        self, tmp_path: Path
    ) -> None:
        """A session left open holds its threads and its mappings for the process's life.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,))
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]

        await harness.engine.load(promoted, cache=harness.cache)

        closed = [session.closes for session in replaced]
        assert closed == [1, 1, 1, 1], (
            "a successful reload must release each of the four sessions it replaces "
            f"exactly once, got {closed}"
        )

    async def test_a_successful_reload_serves_the_promoted_set(self, tmp_path: Path) -> None:
        """Releasing the replaced set must not leave the engine on the old one.

        The promoted set carries its own space and width, so a vector the engine serves
        after the reload proves which sessions ran it.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(
            tmp_path,
            boxes=(_box(10, 20, 0.9),),
            model_set=current,
            reload_sets=(promoted,),
        )
        await _loaded(harness)

        await harness.engine.load(promoted, cache=harness.cache)
        detections = harness.engine.detect(_image())
        embedding = harness.engine.embed(_image(), detections[0])

        assert embedding.space_key == promoted.space_key, (
            "after a successful reload the engine must serve the promoted set "
            f"{promoted.space_key!r}, got {embedding.space_key!r}"
        )
        assert len(embedding.vector) == promoted.dimensions, (
            f"the promoted set is {promoted.dimensions} wide, so its vector must be; "
            f"got {len(embedding.vector)}"
        )

    async def test_a_third_load_does_not_close_a_replaced_session_twice(
        self, tmp_path: Path
    ) -> None:
        """A close of a close is a vendor double free, not a second release.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,))
        await _loaded(harness)
        first = [harness.factory.session(key) for key in _session_keys(harness)]

        await harness.engine.load(promoted, cache=harness.cache)
        second = [harness.factory.session(key) for key in _keys_of(promoted)]
        await harness.engine.load(promoted, cache=harness.cache)

        first_closes = [session.closes for session in first]
        second_closes = [session.closes for session in second]
        assert first_closes == [1, 1, 1, 1], (
            "a third load must not close the sessions the second load already released "
            f"exactly once, got {first_closes}"
        )
        assert second_closes == [1, 1, 1, 1], (
            "the sessions the second load built must be released exactly once by the "
            f"third load, got {second_closes}"
        )

    async def test_a_failed_reload_keeps_the_previous_sessions_open_and_serving(
        self, tmp_path: Path
    ) -> None:
        """Closing the old set before the new one exists would drop a serving engine.

        ADR-0015 Consequences: a failed reload keeps serving the previous set.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(
            tmp_path,
            boxes=(_box(10, 20, 0.9),),
            model_set=current,
            reload_sets=(promoted,),
        )
        await _loaded(harness)
        previous = [harness.factory.session(key) for key in _session_keys(harness)]
        detections = harness.engine.detect(_image())
        harness.factory.fail(RuntimeError("the promoted session could not be initialised"))

        with pytest.raises(ModelLoadFailed):
            await harness.engine.load(promoted, cache=harness.cache)

        opened = [session.closes for session in previous]
        assert opened == [0, 0, 0, 0], (
            "a failed reload must leave the four sessions it was replacing open, so the "
            f"process keeps serving the previous set; got {opened}"
        )
        embedding = harness.engine.embed(_image(), detections[0])
        assert embedding.space_key == current.space_key, (
            "a failed reload must keep serving the previous set, so the embedding must "
            f"name {current.space_key!r}, got {embedding.space_key!r}"
        )
        assert embedding.vector == pytest.approx(
            _expectation(0, current.dimensions), rel=VECTOR_TOLERANCE
        ), "a failed reload must keep serving the previous set's vector"

    async def test_a_reload_releases_the_replaced_sessions_on_the_executor_thread(
        self, tmp_path: Path
    ) -> None:
        """A vendor close on the loop stalls the heartbeat for the length of the release.

        ADR-0015 §Decision runs the vendor adapter on the engine's one executor, "never on
        the loop", and conventions §8 forbids a blocking call on the loop: the PR #265
        review measured four closes on the loop's thread and a 0.603 s inter-tick gap.
        This pin reads the thread of every close, never a clock.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,))
        loop_thread = threading.get_ident()
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]

        await harness.engine.load(promoted, cache=harness.cache)

        builders = {call.thread_id for call in harness.factory.calls}
        released = [session.closes for session in replaced]
        attempts = [session.close_threads for session in replaced]
        assert released == [1, 1, 1, 1], (
            "a successful reload must release each of the four sessions it replaces "
            f"exactly once, got {released}"
        )
        assert all(len(threads) == 1 for threads in attempts), (
            "each replaced session must be released once, so one close attempt each; "
            f"got {attempts}"
        )
        released_on = {threads[0] for threads in attempts}
        assert loop_thread not in released_on, (
            "the release must not run a vendor close on the event loop's thread: the loop "
            f"is thread {loop_thread} and the closes ran on {sorted(released_on)}"
        )
        assert released_on <= builders, (
            "the release is blocking vendor work, so every close must run on a thread the "
            f"engine's one executor built a session on; the closes ran on "
            f"{sorted(released_on)} and the builds on {sorted(builders)}"
        )

    @pytest.mark.parametrize(
        ("raising_index", "replaced_releases"),
        [
            (0, (0, 1, 1, 1)),
            (2, (1, 1, 0, 1)),
        ],
        ids=["the-first-replaced-session", "a-middle-replaced-session"],
    )
    async def test_a_raising_close_still_promotes_the_set_and_leaks_nothing(
        self, tmp_path: Path, raising_index: int, replaced_releases: tuple[int, ...]
    ) -> None:
        """A vendor release that throws must not undo the promotion it came after.

        The engine has already built the whole new set when it releases the old one, so a
        raising close is a failed release of a retired session: ``load`` must return, the
        promoted set must serve, none of its four sessions may be closed, and the other
        three replaced sessions must still be released. The release runs only after the
        promotion is decided, so a retired session's failure cannot undo it.

        Args:
            tmp_path: The one writable directory the cache may use.
            raising_index: The position of the replaced session whose close raises.
            replaced_releases: How many releases of the replaced set must return, in the
                order the four sessions were built.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(
            tmp_path,
            boxes=(_box(10, 20, 0.9),),
            model_set=current,
            reload_sets=(promoted,),
        )
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]
        replaced[raising_index].fail_close(RuntimeError("the replaced session failed to release"))

        await harness.engine.load(promoted, cache=harness.cache)

        promoted_sessions = [harness.factory.session(key) for key in _keys_of(promoted)]
        detections = harness.engine.detect(_image())
        embedding = harness.engine.embed(_image(), detections[0])
        releases = tuple(session.closes for session in replaced)
        leaks = [session.closes for session in promoted_sessions]
        assert embedding.space_key == promoted.space_key, (
            "a replaced session that fails to release must not take the promotion down: "
            f"the engine must serve {promoted.space_key!r}, got {embedding.space_key!r}"
        )
        assert len(embedding.vector) == promoted.dimensions, (
            f"the promoted set is {promoted.dimensions} wide, so its vector must be; "
            f"got {len(embedding.vector)}"
        )
        assert leaks == [0, 0, 0, 0], (
            "a raising close must not release any of the four sessions the reload "
            f"promoted, got {leaks}"
        )
        assert releases == replaced_releases, (
            "a raising close must not stop the release of the other replaced sessions: "
            f"the replaced set must show {list(replaced_releases)}, got {list(releases)}"
        )

    async def test_a_reload_installs_the_promoted_set_before_it_releases_the_replaced_sessions(
        self, tmp_path: Path
    ) -> None:
        """Forbids the release-before-install ordering of a reload.

        ADR-0015 §Decision runs the replaced set's release on the engine's one executor,
        so an awaited release is a window in which a ``detect`` may be queued behind it.
        The promotion must already be installed when that release starts, otherwise such
        a ``detect`` reads ``self._sessions`` as the set being closed. A released
        session therefore reads the engine's public ``model_keys`` at the moment it is
        released: every read must already name the promoted pair. Awaiting the release
        before the install lines makes every read the previous pair, because an ``await``
        cannot return before the awaited work is done.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,))
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]

        def served() -> ModelKeys:
            """Return the model pair the engine serves right now.

            Returns:
                The engine's public ``model_keys`` at the moment of the read.

            """
            return harness.engine.model_keys

        for session in replaced:
            session.watch_model_keys(served)

        await harness.engine.load(promoted, cache=harness.cache)

        expected = ModelKeys(
            detection=promoted.detection_key,
            recognition=promoted.recognition_key,
        )
        observed = [session.close_model_keys for session in replaced]
        assert observed == [[expected], [expected], [expected], [expected]], (
            "a reload must install the promoted set before it releases the replaced "
            "sessions, otherwise a detect submitted during the release runs on the "
            "sessions being closed: each of the four releases must already read "
            f"{expected!r} from the engine's model_keys, got {observed!r}"
        )

    async def test_a_reload_installs_the_promoted_session_set_before_the_release(
        self, tmp_path: Path
    ) -> None:
        """Forbids installing ``self._sessions`` itself after the awaited release.

        ``load`` installs five things before it releases the replaced set — the profiles,
        the sessions, the model set, the image cache and the public ``model_keys`` — and
        the ``model_keys`` pin observes only the last of them. An install that leaves
        ``self._sessions = sessions`` until after the awaited release still reads the
        promoted keys during the release, so that pin stays green while the release runs
        on the engine's one executor with the old sessions installed: a ``detect``
        queued behind it would then be served by the sessions being closed, which is the
        defect ADR-0015 §Decision forbids. The probe here records the sessions the engine
        actually serves at every close — the cache key of each session in the installed
        set, which is the dict a queued ``detect`` reads — so each of the four releases
        must already find the whole promoted set installed.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,))
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]

        def served() -> tuple[str, ...]:
            """Return the model keys of the sessions the engine serves right now.

            Returns:
                The cache key of every session in the engine's installed set, in the
                order ``load`` built them.

            """
            key_of = {id(session): key for key, session in harness.factory.sessions.items()}
            return tuple(key_of[id(session)] for session in harness.engine._sessions.values())

        for session in replaced:
            session.watch_model_keys(served)

        await harness.engine.load(promoted, cache=harness.cache)

        expected = _keys_of(promoted)
        observed = [session.close_model_keys for session in replaced]
        assert observed == [[expected]] * len(replaced), (
            "a reload must install the promoted session set before it releases the "
            "replaced sessions, otherwise a detect queued behind the release runs on the "
            "sessions being closed: each release must already find the promoted set "
            f"{expected!r} serving, got {observed!r}"
        )


class TestTheReleaseFailureWarn:
    """F2b — a failed release of a replaced session is one warn naming its role.

    ADR-0025 (minted by card ``t_f2dec013``) scopes ADR-0023's rejection of the
    constructor ``logger`` seam to the load line: the release path is different, because
    ``load`` returns normally after it, so the host never observes the failure and about
    a gigabyte of mappings and threads would be held for the process's life with no line
    anywhere. The warn is per failed ``session.close()`` — not per replaced session and
    not per reload — and carries the role and the failure's type only, never the cache
    path, a model key, the image or the vendor's own text (conventions §6.5, §6.6).
    """

    @pytest.mark.parametrize(
        ("raising_index", "replaced_releases"),
        [
            (0, (0, 1, 1, 1)),
            (2, (1, 1, 0, 1)),
        ],
        ids=["the-first-replaced-session", "a-middle-replaced-session"],
    )
    async def test_a_failed_release_warns_once_naming_its_role_and_the_promotion_serves(
        self, tmp_path: Path, raising_index: int, replaced_releases: tuple[int, ...]
    ) -> None:
        """The failing role is what the host must act on, so the warn must name it.

        The reload has already installed the promoted set when the release runs, so the
        warn is the only trace of the leak: exactly one record, at ``warn``, naming the
        role whose close raised and the failure's type only. The promotion must still
        answer, and the other three replaced sessions must still be released.

        Args:
            tmp_path: The one writable directory the cache may use.
            raising_index: The position of the replaced session whose close raises.
            replaced_releases: How many releases the replaced set must report, in the
                order the four sessions were built.

        """
        current, promoted = _current_and_promoted()
        logger, sink = memory_logger()
        harness = _harness(
            tmp_path,
            boxes=(_box(10, 20, 0.9),),
            model_set=current,
            reload_sets=(promoted,),
            logger=logger,
        )
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]
        replaced[raising_index].fail_close(RuntimeError(RELEASE_FAILURE_TEXT))

        await harness.engine.load(promoted, cache=harness.cache)

        warnings = [record for record in sink.records if record.event == RELEASE_FAILED_EVENT]
        assert len(warnings) == 1, (
            "one failed session.close() must emit exactly one "
            f"{RELEASE_FAILED_EVENT!r} line, not one per replaced session; the engine "
            f"wrote {[record.event for record in sink.records]}"
        )
        warning = warnings[0]
        assert warning.level == "warn", (
            "a retired session that fails to release is degraded but continuing, so the "
            f"line is 'warn'; got {warning.level!r}"
        )
        failed_role = REQUIRED_ROLES[raising_index]
        assert warning.model_dump().get("role") == failed_role.value, (
            "the warn must name the role whose close raised, otherwise the host cannot "
            f"tell which model leaked: expected {failed_role.value!r}, got "
            f"{warning.model_dump().get('role')!r}"
        )
        assert warning.err == {"type": "RuntimeError"}, (
            "the warn must carry the failure's type and nothing else, so the vendor's "
            f"own text cannot leak; got {warning.err!r}"
        )
        detections = harness.engine.detect(_image())
        embedding = harness.engine.embed(_image(), detections[0])
        releases = tuple(session.closes for session in replaced)
        assert embedding.space_key == promoted.space_key, (
            "a replaced session that fails to release must not take the promotion down: "
            f"the engine must serve {promoted.space_key!r}, got {embedding.space_key!r}"
        )
        assert len(embedding.vector) == promoted.dimensions, (
            f"the promoted set is {promoted.dimensions} wide, so its vector must be; "
            f"got {len(embedding.vector)}"
        )
        assert releases == replaced_releases, (
            "a failed release is reported, never swallowed into a skipped release: the "
            f"replaced set must show {list(replaced_releases)}, got {list(releases)}"
        )

    async def test_each_failed_release_warns_for_its_own_role(self, tmp_path: Path) -> None:
        """Two failed closes are two warns, one per role: the count is per close.

        ADR-0025 makes the line per failed ``session.close()``, so a reload that fails
        two releases must name both roles. One record for the reload would leave the
        second leak unobserved.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        logger, sink = memory_logger()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,), logger=logger)
        await _loaded(harness)
        failed = (FaceModelRole.detection, FaceModelRole.recognition)
        key_for_role = dict(zip(REQUIRED_ROLES, _session_keys(harness), strict=True))
        for role in failed:
            harness.factory.session(key_for_role[role]).fail_close(
                RuntimeError(RELEASE_FAILURE_TEXT)
            )

        await harness.engine.load(promoted, cache=harness.cache)

        warnings = [record for record in sink.records if record.event == RELEASE_FAILED_EVENT]
        named = tuple(str(record.model_dump().get("role")) for record in warnings)
        assert len(warnings) == len(failed), (
            f"two failed session.close() calls must emit two {RELEASE_FAILED_EVENT!r} "
            f"lines, got {len(warnings)}"
        )
        assert sorted(named) == sorted(role.value for role in failed), (
            "each failed release must warn for its own role: expected "
            f"{sorted(role.value for role in failed)}, got {sorted(named)}"
        )
        assert all(record.err == {"type": "RuntimeError"} for record in warnings), (
            f"every warn must carry the failure's type alone, got {[r.err for r in warnings]!r}"
        )

    async def test_a_clean_reload_emits_no_release_failed_warn(self, tmp_path: Path) -> None:
        """A release that raises is the only reason to warn; a clean reload is silent.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        logger, sink = memory_logger()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,), logger=logger)
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]

        await harness.engine.load(promoted, cache=harness.cache)

        warnings = [record for record in sink.records if record.event == RELEASE_FAILED_EVENT]
        releases = tuple(session.closes for session in replaced)
        assert releases == (1, 1, 1, 1), (
            "this spec is only meaningful if the reload really released the four "
            f"sessions it replaced, got {list(releases)}"
        )
        assert warnings == [], (
            "a reload whose every close returned failed no release, so it must write no "
            f"{RELEASE_FAILED_EVENT!r} line; got {[record.model_dump() for record in warnings]}"
        )

    async def test_the_release_failed_warn_carries_no_path_key_image_or_vendor_text(
        self, tmp_path: Path
    ) -> None:
        """The vendor's message may carry the model path, so only its type may travel.

        Conventions §6.5 and §6.6: a line never carries a cache path, a model key, an
        image payload or an untrusted message. The failed release is exactly where a
        vendor's own text would arrive, so the record is serialised and checked whole.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        logger, sink = memory_logger()
        harness = _harness(
            tmp_path,
            boxes=(_box(10, 20, 0.9),),
            model_set=current,
            reload_sets=(promoted,),
            logger=logger,
        )
        await _loaded(harness)
        image = _image()
        detections = harness.engine.detect(image)
        harness.engine.embed(image, detections[0])
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]
        replaced[0].fail_close(RuntimeError(RELEASE_FAILURE_TEXT))

        await harness.engine.load(promoted, cache=harness.cache)

        warnings = [record for record in sink.records if record.event == RELEASE_FAILED_EVENT]
        assert len(warnings) == 1, f"this spec reads one failed-release line, got {len(warnings)}"
        warning = warnings[0]
        serialised = warning.model_dump_json()
        forbidden = (
            str(tmp_path),
            *_session_keys(harness),
            *_keys_of(promoted),
            RELEASE_FAILURE_TEXT,
            *_image_renderings(image),
        )
        leaked = [token for token in forbidden if token in serialised]
        assert leaked == [], (
            "the failed-release line must name the role and the failure's type, never "
            "the cache directory, a model key, the image it served or the vendor's own "
            f"text (conventions §6.5, §6.6): got {leaked!r} in {serialised}"
        )
        assert warning.err is not None, (
            "the failed-release line must carry the failure's type in err"
        )
        assert "message" not in warning.err, (
            "the vendor's message may hold the model path, so err must carry the "
            f"failure's type alone; got {warning.err!r}"
        )


class BrokenSink:
    """A sink whose every ``emit`` raises, like a process whose own stdout is closed.

    Conventions §6.1 promises that a sink never raises into its caller, and
    ``tests/conformance/test_log_sink.py`` pins that promise, but ``StdoutSink`` guards
    only its own write and flush (PR #333, and the flush leg in the same lane, PR #336),
    so the double models a sink that still breaks the promise — any adapter, a future
    sink, or a shape that guard does not cover. The release path must stay safe anyway,
    because ADR-0025's Decision says a failed close neither stops the remaining releases
    nor fails ``load``; this double is that broken promise, handed to the engine as the
    sink of a real ``Logger``.
    """

    def __init__(self, error: BaseException) -> None:
        """Bind the failure every later emit raises, after recording the line.

        Args:
            error: The failure the sink raises, unchanged.

        """
        self._error = error
        self.attempts: list[LogRecord] = []

    def emit(self, record: LogRecord) -> None:
        """Record the line, then fail the way a closed stdout does.

        Args:
            record: The checked line the logger built.

        Raises:
            BaseException: The bound failure, unchanged.

        """
        self.attempts.append(record)
        raise self._error

    def flush(self) -> None:
        """Do nothing: this sink holds no buffer."""

    def close(self) -> None:
        """Do nothing: this sink holds no resource."""


def _broken_logger(error: BaseException) -> tuple[Logger, BrokenSink]:
    """Build the logger a host with a closed stdout would hand the engine.

    Args:
        error: The failure every emit raises.

    Returns:
        The logger and the sink that fails it.

    """
    sink = BrokenSink(error)
    logger = Logger(sink, context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    return logger, sink


class TestTheReleaseWarnNeverFailsTheLoad:
    """F2b residual — a raise from the release warn cannot fail the load nor skip a close.

    ADR-0025's Decision says "a failed close still does not stop the remaining releases,
    still does not fail ``load``". The warn it added is the release path's first failure
    channel and ``load`` awaits it, so a sink whose ``emit`` raises (a closed stdout in a
    container) can turn the report of a degraded release into a failed load after the
    promoted set is already installed, and can skip every release that follows the
    failing one — a silent second leak, the class ADR-0025 exists to name.

    Conventions §6.1 says a sink never raises into its caller, and
    ``tests/conformance/test_log_sink.py`` pins that a sink "may never fail it", but
    ``StdoutSink`` guards only its own two legs (PR #333, and the flush leg in the same
    lane, PR #336), and an adapter, a future sink or a shape that guard does not cover
    can still break the promise. That promise is the sink's, not the engine's: the
    release path must be safe regardless, so these specs hand the engine a sink that
    breaks it. The control spec keeps the record itself alive, so a fix cannot satisfy
    the two failure arms by silencing the warn.
    """

    async def test_a_raising_sink_does_not_fail_the_load(self, tmp_path: Path) -> None:
        """The promoted set is installed before the release, so the load must return.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        logger, sink = _broken_logger(BrokenPipeError("stdout stream is closed"))
        harness = _harness(
            tmp_path,
            boxes=(_box(10, 20, 0.9),),
            model_set=current,
            reload_sets=(promoted,),
            logger=logger,
        )
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]
        replaced[0].fail_close(RuntimeError(RELEASE_FAILURE_TEXT))

        await harness.engine.load(promoted, cache=harness.cache)

        detections = harness.engine.detect(_image())
        embedding = harness.engine.embed(_image(), detections[0])
        assert [record.event for record in sink.attempts] == [RELEASE_FAILED_EVENT], (
            "this spec is only meaningful if the release really reached the sink, so the "
            f"engine must attempt one {RELEASE_FAILED_EVENT!r} line; it attempted "
            f"{[record.event for record in sink.attempts]}"
        )
        assert embedding.space_key == promoted.space_key, (
            "a sink that raises while the release is reported must not take the "
            f"promotion down: the engine must serve {promoted.space_key!r}, got "
            f"{embedding.space_key!r}"
        )
        assert len(embedding.vector) == promoted.dimensions, (
            f"the promoted set is {promoted.dimensions} wide, so its vector must be; "
            f"got {len(embedding.vector)}"
        )

    async def test_a_raising_sink_does_not_skip_the_remaining_releases(
        self, tmp_path: Path
    ) -> None:
        """The warn is written inside the release loop, so it must not end the loop.

        Two of the four replaced sessions fail their close, and both are the first two
        the loop reaches: the warn of the first must not stop the second from being
        attempted, and it must not stop the two clean releases after them. A raising
        close can never increment ``closes`` — the double counts only the releases that
        returned — so ``close_threads``, its documented attempt counter, is what "the
        release still ran" means for a session whose close failed: both failing sessions
        keep zero returned closes and exactly one attempt, and the two clean sessions
        after them must still be released.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        logger, _sink = _broken_logger(BrokenPipeError("stdout stream is closed"))
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,), logger=logger)
        await _loaded(harness)
        replaced = [harness.factory.session(key) for key in _session_keys(harness)]
        failure = RuntimeError(RELEASE_FAILURE_TEXT)
        replaced[0].fail_close(failure)
        replaced[1].fail_close(failure)

        await harness.engine.load(promoted, cache=harness.cache)

        attempts = [len(session.close_threads) for session in replaced]
        releases = tuple(session.closes for session in replaced)
        assert attempts == [1, 1, 1, 1], (
            "a warn that raises must not skip a release: every replaced session must "
            f"still have exactly one close attempted, got {attempts}"
        )
        assert releases == (0, 0, 1, 1), (
            "the failed releases are reported, never swallowed into a skipped release: "
            "both failing sessions keep zero returned closes and the two clean sessions "
            f"after them must be released, got {list(releases)}"
        )

    async def test_two_failed_releases_over_a_working_sink_still_warn_for_their_roles(
        self, tmp_path: Path
    ) -> None:
        """The control: a sink that works still gets one warn per failed close.

        Without this arm a fix could swallow the warn — a bare ``except`` around the sink
        call, or a skipped emit — and satisfy both failure arms while ADR-0025's line
        disappeared. This spec is green before the fix and must stay green after it.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        current, promoted = _current_and_promoted()
        logger, sink = memory_logger()
        harness = _harness(tmp_path, model_set=current, reload_sets=(promoted,), logger=logger)
        await _loaded(harness)
        failed = (FaceModelRole.landmark2d, FaceModelRole.attribute)
        key_for_role = dict(zip(REQUIRED_ROLES, _session_keys(harness), strict=True))
        for role in failed:
            harness.factory.session(key_for_role[role]).fail_close(
                RuntimeError(RELEASE_FAILURE_TEXT)
            )

        await harness.engine.load(promoted, cache=harness.cache)

        warnings = [record for record in sink.records if record.event == RELEASE_FAILED_EVENT]
        named = sorted(str(record.model_dump().get("role")) for record in warnings)
        assert len(warnings) == len(failed), (
            f"two failed session.close() calls must emit two {RELEASE_FAILED_EVENT!r} "
            f"lines, got {len(warnings)}"
        )
        assert named == sorted(role.value for role in failed), (
            "each failed release must still warn for its own role: expected "
            f"{sorted(role.value for role in failed)}, got {named}"
        )
        assert all(record.level == "warn" for record in warnings), (
            f"every failed release is degraded but continuing, so each line is 'warn'; "
            f"got {[record.level for record in warnings]}"
        )
        assert [record.err for record in warnings] == [{"type": "RuntimeError"}] * len(failed), (
            "every warn must carry the failure's type alone, got "
            f"{[record.err for record in warnings]!r}"
        )


class TestTheEngineLoggerSeam:
    """F2b — the boot's logger reaches the onnx engine, so a failed release can warn.

    ADR-0025 puts the failed-release warn on an optional ``logger`` seam of
    ``OnnxInferenceEngine``. The engine is built once, in ``build_engine``, which already
    holds the boot's logger for the CPU-fallback line, so the wiring is measured by the
    object the factory hands on and never by the engine's internals.
    """

    def test_build_engine_wires_the_release_failed_logger_into_the_onnx_engine(
        self, worker_environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unwired logger is a leak the host can never see: the engine has no line.

        Args:
            worker_environment: A valid worker environment.
            monkeypatch: The seam that replaces the engine class the factory builds.

        """
        logger, _sink = memory_logger()
        received: list[object] = []

        class RecordingEngine:
            """The engine double: record the logger the factory hands it."""

            def __init__(self, *, device: Device, logger: Logger | None = None) -> None:
                """Record the device and the logger.

                Args:
                    device: The device the factory selected for this process.
                    logger: The logger the factory passed, when it passed one.

                """
                del device
                received.append(logger)

        monkeypatch.setattr(
            "openpic_worker.adapters.inference.get_engine.OnnxInferenceEngine",
            RecordingEngine,
        )

        build_engine(
            load_settings({**worker_environment, "INFERENCE_BACKEND": "onnxruntime"}),
            logger=logger,
            probe=ProbeDevice(available=frozenset({Device.cpu})),
        )

        assert len(received) == 1, (
            f"INFERENCE_BACKEND=onnxruntime must build exactly one onnx engine, got {len(received)}"
        )
        assert received[0] is logger, (
            "build_engine must hand the onnx engine the logger the boot owns, otherwise "
            "a release that fails has nowhere to warn (ADR-0025): expected the boot's "
            f"logger, got {received[0]!r}"
        )


class TestTheExecutor:
    """U13 — one executor, built with the engine, and the work runs on its one thread."""

    async def test_detect_and_embed_run_on_the_one_executor_thread(self, tmp_path: Path) -> None:
        """A blocking call runs off the loop, but the adapter must not fan out.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_box(10, 20, 0.9),))
        await _loaded(harness)
        detections = harness.engine.detect(_image())
        harness.engine.embed(_image(), detections[0])

        threads = {
            record.thread_id
            for key in _session_keys(harness)
            for record in harness.factory.session(key).runs
        }
        assert threads, "no session was ever asked to run"
        assert len(threads) == 1, (
            f"every run must happen on the one executor thread, got {sorted(threads)}"
        )
        assert next(iter(threads)) != threading.get_ident(), (
            "the run must not happen on the caller's thread"
        )


class TestTheLazyImport:
    """U14 — the adapter module imports no vendor runtime; only ``load`` may (ADR-0017 §8)."""

    def test_importing_the_adapter_does_not_import_onnxruntime(self, tmp_path: Path) -> None:
        """A module-scope vendor import breaks every host that installed no extra.

        The adapter and the two modules it imports are all on the boot's import path, so
        none of them may reach the vendor runtime.

        Args:
            tmp_path: The one writable directory the probe is written to.

        """
        modules = _probe(tmp_path, PROBE_IMPORT)

        assert modules == [], (
            "importing the inference adapter modules must not import the vendor runtime, "
            f"but these modules were loaded: {modules}"
        )

    def test_building_the_fake_engine_does_not_import_onnxruntime(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """``INFERENCE_BACKEND=fake`` must build an engine on a host with no extra.

        Constructing the real adapter with an injected factory is part of the same claim:
        a boot on a host without the extra must reach ``load`` before it needs the vendor.

        Args:
            tmp_path: The one writable directory the probe and its env file live in.
            worker_environment: A valid worker environment.

        """
        env_path = tmp_path / "worker-env.json"
        env_path.write_text(json.dumps(worker_environment), encoding="utf-8")

        modules = _probe(tmp_path, PROBE_FACTORY, argument=env_path)

        assert modules == [], (
            "build_engine with INFERENCE_BACKEND=fake must not import the vendor runtime, "
            f"but these modules were loaded: {modules}"
        )


class TestTheExecutionModeWord:
    """ADR-0017 §7 — the adapter's two words pass, any other word is refused.

    ``_execution_mode`` is pure and imports no runtime, so the refusal is measurable on a
    host that installed no extra (ADR-0016). The defect this class exists to catch is the
    silent fall-through: before the helper existed, every word but ``"sequential"`` mapped
    to ``ORT_PARALLEL``, which drops §7's single-threading with no error anywhere.
    """

    @pytest.mark.parametrize("word", ["sequential", "parallel"], ids=["sequential", "parallel"])
    def test_the_adapter_own_words_pass_through_unchanged(self, word: str) -> None:
        """A word the adapter names comes back as it was given.

        Args:
            word: One of the two words the adapter names.

        """
        assert _execution_mode(word) == word, (
            f"the adapter names {word!r}, so the helper must return it unchanged"
        )

    @pytest.mark.parametrize(
        "word",
        ["sequental", "", "Sequential", "sequential "],
        ids=["misspelt", "empty", "capitalised", "trailing-space"],
    )
    def test_a_word_the_adapter_does_not_name_is_refused(self, word: str) -> None:
        """Every other word is a caller defect, so it must not reach the vendor mapping.

        Args:
            word: A word the adapter does not name.

        """
        with pytest.raises(ValueError) as refusal:
            _execution_mode(word)

        message = str(refusal.value)
        assert repr(word) in message, f"the refusal must name the word it rejected; got {message!r}"
        assert "sequential" in message, (
            f"the refusal must name the accepted word 'sequential'; got {message!r}"
        )
        assert "parallel" in message, (
            f"the refusal must name the accepted word 'parallel'; got {message!r}"
        )

    @pytest.mark.parametrize("word", ["sequental", ""], ids=["misspelt", "empty"])
    def test_the_refusal_is_not_a_retried_taxonomy_failure(self, word: str) -> None:
        """A caller's typo is a code defect, so it must not carry a retryable verdict.

        ``ModelLoadFailed`` is retryable (§8.1), which would loop the queue on a word that
        can never become valid; the refusal must stay outside the taxonomy.

        Args:
            word: A word the adapter does not name.

        """
        with pytest.raises(ValueError) as refusal:
            _execution_mode(word)

        assert not getattr(refusal.value, "retryable", False), (
            "an unknown execution-mode word is a caller defect, not infrastructure, so the "
            f"refusal must not be retried; got {refusal.value!r}"
        )
        assert not isinstance(refusal.value, ModelLoadFailed), (
            "the load-time failure is retryable infrastructure and must not stand for a "
            f"caller's typo; got {refusal.value!r}"
        )


class TestTheVendorExecutionModeMapping:
    """ADR-0017 §7 — the factory asks the runtime for the constant the word names.

    ``_vendor_factory`` is the helper's only production caller and imports the vendor
    lazily (ADR-0017 §8), so the module's ``importlib`` is replaced with
    ``FakeOnnxRuntime``: each named word must select its own constant, and an unknown word
    must refuse before ``InferenceSession`` is constructed at all.
    """

    @pytest.fixture()
    def vendor_runtime(self, monkeypatch: pytest.MonkeyPatch) -> FakeOnnxRuntime:
        """Install the runtime double the factory's lazy import returns.

        Args:
            monkeypatch: The seam that replaces the module's own ``importlib``.

        Returns:
            The double every spec in this class reads.

        """
        runtime = FakeOnnxRuntime()
        monkeypatch.setattr("openpic_worker.adapters.inference.onnx.importlib", runtime)
        return runtime

    @pytest.mark.parametrize(
        ("word", "constant"),
        [("sequential", "ORT_SEQUENTIAL"), ("parallel", "ORT_PARALLEL")],
        ids=["sequential", "parallel"],
    )
    def test_the_word_selects_the_vendor_constant_by_name(
        self, tmp_path: Path, vendor_runtime: FakeOnnxRuntime, word: str, constant: str
    ) -> None:
        """One constant per word, so neither can be hardcoded for both.

        Args:
            tmp_path: The directory the model file is named in.
            vendor_runtime: The runtime double and its recorded constructions.
            word: The adapter word the factory is asked to map.
            constant: The ``ExecutionMode`` name that word must select.

        """
        factory = _vendor_factory()

        factory(
            tmp_path / "detection.onnx",
            providers=("CPUExecutionProvider",),
            execution_mode=word,
            intra_op_num_threads=1,
            inter_op_num_threads=1,
        )

        assert vendor_runtime.imported == ["onnxruntime"], (
            f"the factory must import the vendor module once, got {vendor_runtime.imported}"
        )
        selected = [call.options.execution_mode for call in vendor_runtime.sessions]
        assert selected == [getattr(vendor_runtime.ExecutionMode, constant)], (
            f"the word {word!r} must select {constant}, got {selected}"
        )

    @pytest.mark.parametrize("word", ["sequental", ""], ids=["misspelt", "empty"])
    def test_an_unknown_word_refuses_before_a_session_is_constructed(
        self, tmp_path: Path, vendor_runtime: FakeOnnxRuntime, word: str
    ) -> None:
        """The defect this pin exists for: an unknown word opened a parallel session.

        Args:
            tmp_path: The directory the model file is named in.
            vendor_runtime: The runtime double and its recorded constructions.
            word: A word the adapter does not name.

        """
        factory = _vendor_factory()

        with pytest.raises(ValueError) as refusal:
            factory(
                tmp_path / "detection.onnx",
                providers=("CPUExecutionProvider",),
                execution_mode=word,
                intra_op_num_threads=1,
                inter_op_num_threads=1,
            )

        assert vendor_runtime.sessions == [], (
            "an unknown execution-mode word must refuse before the vendor session is "
            f"constructed; got {vendor_runtime.sessions}"
        )
        assert repr(word) in str(refusal.value), (
            f"the refusal must name the word it rejected, got {str(refusal.value)!r}"
        )


def _probe(tmp_path: Path, source: str, *, argument: Path | None = None) -> list[str]:
    """Run one probe in a fresh interpreter and return the vendor modules it printed.

    Args:
        tmp_path: The one writable directory the probe file is written to.
        source: The probe's own source.
        argument: The one argument the probe reads, if it takes one.

    Returns:
        The vendor modules the probe found in ``sys.modules``.

    """
    probe_path = tmp_path / "probe.py"
    probe_path.write_text(source, encoding="utf-8")
    command = [sys.executable, str(probe_path)]
    if argument is not None:
        command.append(str(argument))

    result = subprocess.run(
        command,
        cwd=_checkout(),
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_SECONDS,
        check=False,
    )

    assert result.returncode == 0, (
        f"the probe failed with {result.returncode}:\n{result.stderr}\n{result.stdout}"
    )
    return cast("list[str]", json.loads(result.stdout))


def _checkout() -> Path:
    """Return the checkout root the probe runs from.

    Returns:
        The directory holding ``src`` and ``tests``, so the probe cannot shadow it.

    """
    return Path(__file__).resolve().parents[2]
