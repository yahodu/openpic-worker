"""The onnxruntime doubles: a scripted session, its factory and a synthetic detector result.

Contract: `docs/CONVENTIONS.md` §3 (a unit spec substitutes an in-memory fake, never a
backing service) and ADR-0017 — §6 pins one ``session.run`` per role per image, §7 the
session options and the provider order, and §8 the lazy vendor import. ADR-0016 keeps the
vendor runtime out of the merge gate, so the adapter takes its session from an injected
factory and this module is that factory's double: it scripts the outputs, records every
call, and needs no ONNX file and no vendor import.

``scrfd_outputs`` builds a synthetic SCRFD result set — one score group, one distance group
and one keypoint group per feature level, in the order the shipped ``scrfd_10g_bnkps``
model emits them (`insightface/model_zoo/scrfd.py`: scores at ``idx``, scaled distances at
``idx + fmc`` and keypoints at ``idx + fmc * 2``, with ``fmc == 3`` and two anchors per
cell). A spec therefore measures the decode against the layout its profile declares rather
than against one invented here.

The thread a run happened on is recorded with the run: ADR-0017 §6 and ADR-0015 make the
adapter's work happen on its one executor, and a thread id is the only way the outside
world can observe that.

The thread a close ran on is recorded the same way, and ``fail_close`` arms one session's
release to raise before it counts: the release runs only after the whole promoted set is
built, so a retired session that fails to release must not undo a promotion already decided.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

__all__ = [
    "INPUT_NAME",
    "RUN_EXITED",
    "SESSION_CLOSED",
    "DetectionBox",
    "FakeOnnxRuntime",
    "GatedSession",
    "GatedSessionFactory",
    "InferenceSessionDouble",
    "ModelInput",
    "ModelMeta",
    "ModelOutput",
    "RecordingSessionFactory",
    "RunGate",
    "RunRecord",
    "SessionCall",
    "SessionPlan",
    "VendorExecutionMode",
    "VendorSessionCall",
    "VendorSessionOptions",
    "scrfd_outputs",
]

#: The one input name a double declares, as the shipped detector's does not matter: the
#: adapter must ask the session for it instead of spelling one in source.
INPUT_NAME = "images"

#: The values one SCRFD keypoint group carries: five points, an ``x`` and a ``y`` each.
KEYPOINT_VALUES = 10

#: The corners one SCRFD distance group carries: left, top, right and bottom.
DISTANCE_VALUES = 4

#: The two marks a gated session appends to its gate's log. A spec reads them in
#: order to prove what happened before what without sampling a clock.
RUN_EXITED = "run exited"
SESSION_CLOSED = "session closed"


@dataclass(frozen=True, slots=True)
class ModelInput:
    """One declared model input, shaped like ``onnxruntime.NodeArg``."""

    name: str
    shape: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """One declared model output, shaped like ``onnxruntime.NodeArg``."""

    name: str
    shape: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class ModelMeta:
    """The metadata block a session reports, which the adapter must not read constants from."""

    producer_name: str = "openpic-spec"
    custom_metadata_map: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One ``run`` call: the thread that made it, the input it fed and the names it asked."""

    thread_id: int
    input_name: str
    blob: np.ndarray
    output_names: tuple[str, ...]


class InferenceSessionDouble:
    """A scripted stand-in for ``onnxruntime.InferenceSession``.

    It answers the one input the adapter feeds with whatever the script returns for that
    blob, so a spec controls the detector's geometry and each crop model's per-face rows.
    """

    def __init__(
        self,
        *,
        model_key: str,
        output_names: Sequence[str],
        script: Callable[[np.ndarray], Sequence[np.ndarray]],
        providers: Sequence[str] = (),
        input_shape: tuple[object, ...] = (None, 3, None, None),
    ) -> None:
        """Bind the model, the script and the providers the session reports.

        Args:
            model_key: The cache key this session was built from.
            output_names: The output names the adapter must ask the session for.
            script: The function that answers one input blob with the output arrays.
            providers: The providers the session reports as active.
            input_shape: The declared input shape, batch and channels included.

        """
        self.model_key = model_key
        self.input_name = INPUT_NAME
        self.runs: list[RunRecord] = []
        self.closes = 0
        #: The thread of every close attempt, in the order they arrived. ADR-0015
        #: §Decision puts the vendor adapter's work on the engine's one executor, and
        #: the thread a close ran on is the only way the outside world can observe it.
        self.close_threads: list[int] = []
        #: What the ``watch_model_keys`` probe answered at each close attempt, in the
        #: order they arrived. A reload spec arms it with the engine's public
        #: ``model_keys``, which makes the promotion's ordering against the release
        #: observable without a clock: the promoted pair must already be installed
        #: when the first replaced session is released.
        self.close_model_keys: list[object] = []
        self._model_keys_probe: Callable[[], object] | None = None
        self._close_error: BaseException | None = None
        self._output_names = tuple(output_names)
        self._script = script
        self._providers = tuple(providers)
        self._input_shape = input_shape

    def run(
        self, output_names: Sequence[str], input_feed: Mapping[str, np.ndarray]
    ) -> list[np.ndarray]:
        """Record the call and answer it from the script.

        Args:
            output_names: The outputs the caller asked for.
            input_feed: The input name and its blob.

        Returns:
            The scripted output arrays.

        """
        input_name, blob = next(iter(input_feed.items()))
        self.runs.append(
            RunRecord(
                thread_id=threading.get_ident(),
                input_name=input_name,
                blob=blob,
                output_names=tuple(output_names),
            )
        )
        return list(self._script(blob))

    def get_inputs(self) -> list[ModelInput]:
        """Return the one input the model declares.

        Returns:
            The declared input, named and shaped.

        """
        return [ModelInput(name=self.input_name, shape=self._input_shape)]

    def get_outputs(self) -> list[ModelOutput]:
        """Return the outputs the model declares.

        Returns:
            One entry per declared output.

        """
        return [ModelOutput(name=name, shape=()) for name in self._output_names]

    def get_modelmeta(self) -> ModelMeta:
        """Return the metadata block.

        Returns:
            The metadata; a profile never reads a constant from it (ADR-0017 §2).

        """
        return ModelMeta()

    def get_providers(self) -> list[str]:
        """Return the providers the session reports as active.

        Returns:
            The provider names, in the order they were asked for.

        """
        return list(self._providers)

    def close(self) -> None:
        """Record the thread, then release the session; a bound failure is raised instead.

        ``closes`` counts the releases that returned, so a spec can prove one release
        happened; ``close_threads`` records every attempt, so the thread is observable
        even when the vendor release failed; ``close_model_keys`` records what the armed
        probe answered, so a reload spec can prove what the engine already served when
        the release began.

        Raises:
            BaseException: The failure bound with ``fail_close``, unchanged.

        """
        self.close_threads.append(threading.get_ident())
        if self._model_keys_probe is not None:
            self.close_model_keys.append(self._model_keys_probe())
        if self._close_error is not None:
            raise self._close_error
        self.closes += 1

    def watch_model_keys(self, probe: Callable[[], object]) -> None:
        """Record what the probe answers at every later ``close``, before it releases.

        A reload spec needs to know what the engine already served when the replaced set
        was released: the promoted pair must be installed before the first close, or a
        ``detect`` submitted during the release reads the sessions being closed.

        Args:
            probe: The callable that answers the state to record; called once per close.

        """
        self._model_keys_probe = probe

    def fail_close(self, error: BaseException) -> None:
        """Make every later ``close`` raise the given failure before it releases.

        A reload spec needs one replaced session whose vendor release fails after the
        promotion is already decided: the failure must neither leak the set that was
        promoted nor stop the other replaced sessions from being released.

        Args:
            error: The failure every later close raises, unchanged.

        """
        self._close_error = error


@dataclass
class RunGate:
    """The barrier one scripted run holds, and the ordered log every stop appends to.

    ``entered`` is set once the run is inside ``run``, ``closed`` once the session's
    ``close`` was called, and ``release`` lets the spec end the run. ``events`` keeps
    the order, so a spec proves that the executor was joined before a session closed
    without measuring a clock.
    """

    entered: threading.Event = field(default_factory=threading.Event)
    closed: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    events: list[str] = field(default_factory=list)
    wait_seconds: float = 10.0


class GatedSession(InferenceSessionDouble):
    """A scripted session whose one run holds its thread until the spec releases it."""

    def __init__(
        self,
        *,
        model_key: str,
        output_names: Sequence[str],
        script: Callable[[np.ndarray], Sequence[np.ndarray]],
        providers: Sequence[str],
        gate: RunGate,
    ) -> None:
        """Bind the scripted session and the gate its run and its close report to.

        Args:
            model_key: The cache key this session was built from.
            output_names: The output names the adapter must ask the session for.
            script: The function that answers one input blob with the output arrays.
            providers: The providers the session reports as active.
            gate: The barrier the run holds on and the log it appends to.

        """
        super().__init__(
            model_key=model_key,
            output_names=output_names,
            script=script,
            providers=providers,
        )
        self._gate = gate

    @override
    def run(
        self, output_names: Sequence[str], input_feed: Mapping[str, np.ndarray]
    ) -> list[np.ndarray]:
        """Announce the entry, wait for the release, answer, then log the exit.

        Args:
            output_names: The outputs the caller asked for.
            input_feed: The input name and its blob.

        Returns:
            The scripted output arrays.

        Raises:
            TimeoutError: When the spec never releases the run.

        """
        self._gate.entered.set()
        released = self._gate.release.wait(self._gate.wait_seconds)
        try:
            if not released:
                message = (
                    f"the gated run waited {self._gate.wait_seconds}s for the spec to release it"
                )
                raise TimeoutError(message)
            return super().run(output_names, input_feed)
        finally:
            self._gate.events.append(RUN_EXITED)

    @override
    def close(self) -> None:
        """Mark the gate, log the close, then release the session."""
        self._gate.closed.set()
        self._gate.events.append(SESSION_CLOSED)
        super().close()


@dataclass(frozen=True, slots=True)
class SessionPlan:
    """The script one model key answers with."""

    output_names: tuple[str, ...]
    script: Callable[[np.ndarray], Sequence[np.ndarray]]


@dataclass(frozen=True, slots=True)
class SessionCall:
    """One factory call: the thread that made it, the model file and the pinned options."""

    model_key: str
    thread_id: int
    providers: tuple[str, ...]
    execution_mode: str
    intra_op_num_threads: int
    inter_op_num_threads: int


class RecordingSessionFactory:
    """The session factory double: one scripted session per model key, every call recorded.

    The adapter is given this object instead of ``onnxruntime.InferenceSession``, so the
    merge gate never imports the vendor runtime (ADR-0016) and a spec can assert the
    options, the provider order, the call order and the session count.
    """

    def __init__(
        self,
        *,
        plans: Mapping[str, SessionPlan],
        failure: BaseException | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        """Bind one script per model key, an optional failure and a build delay.

        Args:
            plans: The script each model key is built with.
            failure: The failure every call raises instead of building a session.
            delay_seconds: How long one build blocks its thread; the vendor's own
                session init is real work, so a spec that measures the loop must
                reproduce it with a real block, never with an await.

        """
        self._plans = dict(plans)
        self._failure = failure
        self._delay_seconds = delay_seconds
        #: Every call, in the order the adapter made it.
        self.calls: list[SessionCall] = []
        #: Every session built, by the model key it serves.
        self.sessions: dict[str, InferenceSessionDouble] = {}

    def __call__(
        self,
        path: Path,
        *,
        providers: Sequence[str],
        execution_mode: str,
        intra_op_num_threads: int,
        inter_op_num_threads: int,
    ) -> InferenceSessionDouble:
        """Record the call and build the session the model key's plan describes.

        Args:
            path: The cached model file the session would be built from.
            providers: The provider names, in the order they were requested.
            execution_mode: The execution mode the adapter pinned.
            intra_op_num_threads: The intra-op thread count the adapter pinned.
            inter_op_num_threads: The inter-op thread count the adapter pinned.

        Returns:
            The scripted session for that model key.

        Raises:
            BaseException: The bound failure, unchanged.
            AssertionError: When the adapter asks for a model key no plan covers.

        """
        model_key = path.name
        self.calls.append(
            SessionCall(
                model_key=model_key,
                thread_id=threading.get_ident(),
                providers=tuple(providers),
                execution_mode=execution_mode,
                intra_op_num_threads=intra_op_num_threads,
                inter_op_num_threads=inter_op_num_threads,
            )
        )
        if self._failure is not None:
            raise self._failure
        if self._delay_seconds:
            time.sleep(self._delay_seconds)
        plan = self._plans.get(model_key)
        assert plan is not None, (
            f"the adapter built a session for {model_key!r}, which the spec scripted "
            f"nothing for: it must load exactly {sorted(self._plans)}"
        )
        session = self._build(
            model_key=model_key,
            output_names=plan.output_names,
            script=plan.script,
            providers=tuple(providers),
        )
        self.sessions[model_key] = session
        return session

    def fail(self, error: BaseException) -> None:
        """Make every later session build raise the given failure.

        A reload spec needs a factory that succeeds once and fails afterwards: that is
        the shape of a promoted pack whose artifact cannot be built, and the only way
        to observe what the engine does with the sessions it was already serving.

        Args:
            error: The failure every later call raises, unchanged.

        """
        self._failure = error

    def _build(
        self,
        *,
        model_key: str,
        output_names: Sequence[str],
        script: Callable[[np.ndarray], Sequence[np.ndarray]],
        providers: tuple[str, ...],
    ) -> InferenceSessionDouble:
        """Return the session one model key's plan describes.

        Args:
            model_key: The cache key this session was built from.
            output_names: The output names the adapter must ask the session for.
            script: The function that answers one input blob with the output arrays.
            providers: The providers the session reports as active.

        Returns:
            The scripted session.

        """
        return InferenceSessionDouble(
            model_key=model_key,
            output_names=output_names,
            script=script,
            providers=providers,
        )

    def session(self, model_key: str) -> InferenceSessionDouble:
        """Return the session one model key was built as.

        Args:
            model_key: The cache key the session serves.

        Returns:
            The session, so a spec can read its runs.

        """
        return self.sessions[model_key]


class GatedSessionFactory(RecordingSessionFactory):
    """The factory double that lets a spec hold one model key's single run.

    Every key builds the plain scripted session except ``gated_key``, whose session
    blocks inside its one ``run`` until the spec releases the gate (ADR-0015: one
    run at a time on the engine's one executor, so a close that arrives mid-run must
    wait for it).
    """

    def __init__(self, *, plans: Mapping[str, SessionPlan], gate: RunGate, gated_key: str) -> None:
        """Bind the plans, the gate and the one model key whose run holds it.

        Args:
            plans: The script each model key is built with.
            gate: The barrier the gated session's run holds on.
            gated_key: The model key whose one run holds the gate.

        """
        super().__init__(plans=plans)
        self._gate = gate
        self._gated_key = gated_key

    @override
    def _build(
        self,
        *,
        model_key: str,
        output_names: Sequence[str],
        script: Callable[[np.ndarray], Sequence[np.ndarray]],
        providers: tuple[str, ...],
    ) -> InferenceSessionDouble:
        """Return a gated session for the named key and the plain double for the rest.

        Args:
            model_key: The cache key this session was built from.
            output_names: The output names the adapter must ask the session for.
            script: The function that answers one input blob with the output arrays.
            providers: The providers the session reports as active.

        Returns:
            The gated session, or the plain scripted one.

        """
        if model_key != self._gated_key:
            return super()._build(
                model_key=model_key,
                output_names=output_names,
                script=script,
                providers=providers,
            )
        return GatedSession(
            model_key=model_key,
            output_names=output_names,
            script=script,
            providers=providers,
            gate=self._gate,
        )


@dataclass(frozen=True, slots=True)
class DetectionBox:
    """One synthetic anchor: the level and cell it sits on, its distance and its score."""

    level: int
    cell: tuple[int, int]
    distance: tuple[float, float, float, float]
    score: float
    anchor: int = 0


def scrfd_outputs(
    *,
    input_height: int,
    input_width: int,
    strides: Sequence[int],
    anchors_per_cell: int,
    boxes: Sequence[DetectionBox],
) -> tuple[np.ndarray, ...]:
    """Build the nine SCRFD output arrays the profile's layout declares.

    The layout is the shipped detector's: per feature level one score group shaped
    ``(rows, 1)``, one distance group shaped ``(rows, 4)`` in stride units and one keypoint
    group shaped ``(rows, 10)``, all concatenated level by level and each group in level
    order, so the flat order is three score groups, three distance groups, three keypoint
    groups (`insightface/model_zoo/scrfd.py`, ``fmc == 3``).

    Args:
        input_height: The letterboxed input height in pixels.
        input_width: The letterboxed input width in pixels.
        strides: The feature strides, one per level.
        anchors_per_cell: How many anchors each grid cell carries.
        boxes: The anchors that score above zero.

    Returns:
        The nine output arrays, every anchor not named in ``boxes`` scored zero.

    """
    cells = [(input_height // stride, input_width // stride) for stride in strides]
    counts = [height * width * anchors_per_cell for height, width in cells]
    score_groups = [np.zeros((count, 1), dtype=np.float32) for count in counts]
    distance_groups = [np.zeros((count, DISTANCE_VALUES), dtype=np.float32) for count in counts]
    keypoint_groups = [np.zeros((count, KEYPOINT_VALUES), dtype=np.float32) for count in counts]
    for box in boxes:
        _level_height, level_width = cells[box.level]
        column, row = box.cell
        index = row * level_width * anchors_per_cell + column * anchors_per_cell + box.anchor
        score_groups[box.level][index, 0] = box.score
        distance_groups[box.level][index, :] = box.distance
    return (*score_groups, *distance_groups, *keypoint_groups)


def detection_cell(
    *, stride: int, level_height: int, level_width: int, x: float, y: float
) -> tuple[int, int]:
    """Return the grid cell whose anchor centre is nearest a letterboxed point.

    The centres the shipped detector decodes against are ``cell * stride`` (no half-cell
    offset), so a spec that wants a box at a known place asks for the cell that holds it.

    Args:
        stride: The feature stride of the level.
        level_height: The cell rows of that level.
        level_width: The cell columns of that level.
        x: The letterboxed ``x`` the anchor should sit on.
        y: The letterboxed ``y`` the anchor should sit on.

    Returns:
        The ``(column, row)`` cell.

    """
    column = round(x / stride)
    row = round(y / stride)
    assert 0 <= column < level_width and 0 <= row < level_height, (
        f"the cell ({column}, {row}) is outside a {level_width}x{level_height} grid"
    )
    return column, row


class VendorExecutionMode:
    """The two ``ExecutionMode`` constants the adapter looks up by name.

    The values are the constant names, not the vendor's integers: a spec reads which
    constant the adapter asked for, and a hardcoded lookup for the other word is visible.
    """

    ORT_SEQUENTIAL = "ORT_SEQUENTIAL"
    ORT_PARALLEL = "ORT_PARALLEL"


@dataclass(slots=True)
class VendorSessionOptions:
    """The options one session is opened with: the three fields the adapter pins."""

    execution_mode: str | None = None
    intra_op_num_threads: int | None = None
    inter_op_num_threads: int | None = None


@dataclass(frozen=True, slots=True)
class VendorSessionCall:
    """One vendor session construction: the model file, its options and the providers."""

    path: str
    options: VendorSessionOptions
    providers: tuple[str, ...]


class FakeOnnxRuntime:
    """The vendor module as the adapter's lazy ``importlib`` call hands it over.

    ADR-0017 §8 makes ``onnxruntime`` a load-time import and ADR-0016 keeps it out of the
    merge gate, so the adapter opens its session through ``importlib.import_module``. A spec
    that replaces that call with this double measures the constant the adapter selected and
    whether a session was constructed at all, without installing the vendor extra.
    """

    def __init__(self) -> None:
        """Start with no recorded import and no constructed session."""
        #: Every module name the adapter asked ``importlib`` for, in order.
        self.imported: list[str] = []
        #: Every session construction, in order.
        self.sessions: list[VendorSessionCall] = []
        # The vendor's two namespaces, reached the way ``_vendor_factory`` reaches them.
        self.ExecutionMode = VendorExecutionMode
        self.SessionOptions = VendorSessionOptions
        self.InferenceSession = self._record_session

    def import_module(self, name: str) -> FakeOnnxRuntime:
        """Record the requested module and stand in for it.

        Args:
            name: The module the adapter asked ``importlib`` for.

        Returns:
            This double, in place of ``onnxruntime``.

        """
        self.imported.append(name)
        return self

    def _record_session(
        self, path: str, *, sess_options: VendorSessionOptions, providers: list[str]
    ) -> object:
        """Record one construction and return an opaque session.

        Args:
            path: The model file the adapter asked for.
            sess_options: The options the adapter pinned, already written.
            providers: The execution providers the adapter asked for.

        Returns:
            A placeholder session; a spec reads this call, never the object.

        """
        self.sessions.append(
            VendorSessionCall(path=path, options=sess_options, providers=tuple(providers))
        )
        return object()
