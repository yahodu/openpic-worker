"""U3, U4, U6, U7, U9, U11 and U12 — the engine host: load once, off the loop, classified.

Contract: `docs/CONVENTIONS.md` §7 ("Concurrency is one process per GPU"; "Processes
are stateless ... the only local state is a bounded spool directory"; the model cache
is the second writable mount, §9), §8 ("no blocking call on the loop — decode,
inference and file I/O go through ``asyncio.to_thread``"; every I/O call has a
timeout), §8.1 (the taxonomy: ``model_load_failed``, ``inference_timeout`` and ``oom``
are retryable, and ``liveness_failed`` is the one terminal code) and §6.2/§6.4 (a
startup model-load failure is ``fatal``; ``inference.model_loaded`` and
``inference.cpu_fallback`` are the documented events). `docs/API Contract.md` §10.3.2
carries the two model keys on the heartbeat, and §10.3.3 the report.

The host is the one object that owns the loaded models, so the load-once rule, the
thread hop, the classification and the reported keys are all measured through it and
not through an adapter. The engine behind it is the double in
``tests/fakes/inference_engine.py``: it counts loads, detections and embeddings, it
blocks its thread for the interval a spec names, and it raises the failure a spec
bound.

These modules do not exist yet: this file is the specification the implementation is
written against (conventions §2, RED).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest
from factories import build_heartbeat_request
from factories.inference import (
    ATTRIBUTE_KEY,
    DETECTION_KEY,
    LANDMARK_KEY,
    PACK_REPO,
    PROMOTED_SUFFIX,
    RECOGNITION_KEY,
    SPACE_A,
    SPACE_B,
)
from fakes.inference_engine import CountingDownloader, RecordingEngine, ScriptedResolver
from fixtures.inference_contract import FACE_PAYLOAD, build_model_set, memory_logger
from fixtures.log_records import records_for
from openpic_worker.adapters.inference.onnx import OnnxInferenceEngine
from openpic_worker.boot import main
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.inference import Device
from openpic_worker.contracts.work_items import ModelKeys, ModelSource
from openpic_worker.inference.lifecycle import EngineHost, EngineStartupError, start_engine
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.inference.registry import REQUIRED_ROLES
from openpic_worker.pipeline.outcome import ItemResult, PipelineStatus, reduce_result
from openpic_worker.ports.inference import InferenceTimeout, ModelLoadFailed, OutOfMemory
from openpic_worker.runtime.errors import to_taxonomy

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.memory_sink import MemorySink
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The item count the load-once rule is measured across (card U4).
BATCH_SIZE = 50

#: The one line a successful load writes (conventions §6.4).
MODEL_LOADED_EVENT = "inference.model_loaded"

#: The one line a startup load failure writes, at ``fatal`` (conventions §6.2).
MODEL_LOAD_FAILED_EVENT = "inference.model_load_failed"

#: The provider order ADR-0017 §7 pins per device, which the load line must carry.
PROVIDERS_FOR = {
    Device.cuda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    Device.cpu: ("CPUExecutionProvider",),
}

#: The §6.5 shapes a log line may never carry: presigned-URL query keys and a secret.
_SECRET_MARKERS = ("X-Amz-Signature", "sig=", "token=", "exp=")

#: The work-item id every failure row is reported for; a fixed 24-hex ObjectId.
ITEM_ID = "0123456789abcdef01234567"

#: How long one blocked detection holds its thread (card U6).
BLOCK_SECONDS = 0.2

#: The tick period and count of the independent coroutine that measures the block.
TICK_INTERVAL_SECONDS = 0.01
TICKS = 20

#: The fewest ticks that must complete inside a 200 ms block. A blocked loop
#: completes at most one; a thread hop completes nearly all of them.
MINIMUM_TICKS_DURING_THE_BLOCK = 5

#: The exit code a process that cannot continue returns (conventions §6.2, U7).
STARTUP_FAILURE_EXIT_CODE = 2


@dataclass(frozen=True)
class HostHarness:
    """One engine host and every seam it was built from."""

    host: EngineHost
    engine: RecordingEngine
    resolver: ScriptedResolver
    cache: ModelCache
    downloader: CountingDownloader
    logger: Logger
    sink: MemorySink


def _harness(
    tmp_path: Path,
    *,
    device: Device = Device.cuda,
    requested_providers: tuple[str, ...] = PROVIDERS_FOR[Device.cuda],
    default_set: ModelSet | None = None,
    block_seconds: float = 0.0,
    load_failure: BaseException | None = None,
    detect_failure: BaseException | None = None,
) -> HostHarness:
    """Build one engine host over the double engine and a throw-away cache.

    Args:
        tmp_path: The one writable directory the model cache may use.
        device: The device the double engine reports.
        requested_providers: The provider order the double engine asked its runtime
            for, which the load line must carry (ADR-0017 §7).
        default_set: The set the resolver answers when no space is named.
        block_seconds: How long one detection blocks its thread.
        load_failure: The failure a load raises instead of loading.
        detect_failure: The failure a detection raises instead of detecting.

    Returns:
        The host and every seam it was built from.

    """
    served = build_model_set() if default_set is None else default_set
    resolver = ScriptedResolver(
        by_space={
            SPACE_A: build_model_set(),
            SPACE_B: build_model_set(space_key=SPACE_B, suffix=PROMOTED_SUFFIX),
        },
        default=served,
    )
    downloader = CountingDownloader()
    logger, sink = memory_logger()
    cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=downloader)
    engine = RecordingEngine(
        device=device,
        block_seconds=block_seconds,
        load_failure=load_failure,
        detect_failure=detect_failure,
        requested_providers=requested_providers,
    )
    host = EngineHost(engine=engine, resolver=resolver, cache=cache, logger=logger)
    return HostHarness(
        host=host,
        engine=engine,
        resolver=resolver,
        cache=cache,
        downloader=downloader,
        logger=logger,
        sink=sink,
    )


def _startup(host: EngineHost) -> Callable[[Logger], Awaitable[None]]:
    """Return the boot's startup hook for one host.

    Args:
        host: The host the boot must load before the first claim.

    Returns:
        The hook, taking the logger the boot owns.

    """

    async def start(logger: Logger) -> None:
        """Load the model set on the boot's logger."""
        await start_engine(host, logger)

    return start


def _served_set() -> ModelSet:
    """Return the shipped set with one distinct revision per role.

    The shipped fixture names one revision on all four rows, so a load line that copied
    one role's provenance four times would pass a weaker pin. Moving each role's revision
    makes "each role's own revision" measurable (ADR-0017 §3).

    Returns:
        The resolved set, its rows naming the shipped pack at a per-role revision.

    """
    sources = {
        role: ModelSource(repo=PACK_REPO, revision=f"rev-{role.value}") for role in REQUIRED_ROLES
    }
    return replace(build_model_set(), sources=sources)


def _model_keys(model_set: ModelSet) -> tuple[str, ...]:
    """Return the four model keys the set carries, in the load order.

    Args:
        model_set: The resolved set whose keys are read.

    Returns:
        The four cache keys.

    """
    return (
        model_set.detection_key,
        model_set.landmark_key,
        model_set.attribute_key,
        model_set.recognition_key,
    )


class TestTheLoadOnceRule:
    """U4 — the models load once per process, never once per item."""

    async def test_a_batch_of_fifty_items_loads_the_models_once(self, tmp_path: Path) -> None:
        """One load, fifty detections: the difference between keeping up and reloading."""
        harness = _harness(tmp_path)
        await harness.host.load()

        for _ in range(BATCH_SIZE):
            await harness.host.detect(FACE_PAYLOAD)

        assert harness.engine.loads == 1, (
            f"a process must load its models once, got {harness.engine.loads} loads "
            f"across {BATCH_SIZE} items"
        )
        assert harness.engine.detects == BATCH_SIZE, (
            f"every item must run inference, got {harness.engine.detects} of {BATCH_SIZE}"
        )
        assert harness.resolver.asked == [None], (
            "the model set is resolved once per process, not once per item: the "
            f"resolver was asked {len(harness.resolver.asked)} times across {BATCH_SIZE} items"
        )
        assert len(records_for(harness.sink, MODEL_LOADED_EVENT)) == 1, (
            "one load is one lifecycle line, not one per item"
        )

    async def test_a_second_explicit_load_does_not_reload(self, tmp_path: Path) -> None:
        """The load is idempotent, so a caller cannot turn "once" into "per batch"."""
        harness = _harness(tmp_path)

        await harness.host.load()
        await harness.host.load()

        assert harness.engine.loads == 1, (
            f"a second load of the same process must be a no-op, got {harness.engine.loads}"
        )

    async def test_a_promotion_reloads_exactly_once(self, tmp_path: Path) -> None:
        """A new space is the one reason to load again (card U3)."""
        harness = _harness(tmp_path)
        await harness.host.load()

        await harness.host.reload(SPACE_B)

        assert harness.engine.loads == 2, (
            f"one promotion is one reload, got {harness.engine.loads} loads"
        )
        assert harness.engine.loaded_sets[-1].space_key == SPACE_B, (
            f"the promoted space must be loaded, got {harness.engine.loaded_sets[-1].space_key!r}"
        )
        assert len(records_for(harness.sink, MODEL_LOADED_EVENT)) == 2, (
            "each load is one lifecycle line"
        )


class TestTheLoadLine:
    """U-C — the documented load line names the space, every role's pack and the providers.

    ADR-0017 §3 makes ``revision`` provenance that is carried into logs, and §7 fixes the
    provider order per device. Conventions §6.4 documents exactly one load event,
    ``inference.model_loaded``, which the host already writes; the provenance is added to
    that line instead of emitting a second ``info`` event for the same lifecycle fact
    (§6.2). The fields avoid the two names already spoken for: ``models`` is role -> model
    key on this line, and ``providers`` is the five service providers on the ready line
    (``boot.py``).
    """

    async def test_the_load_line_names_the_space_it_serves(self, tmp_path: Path) -> None:
        """One load is one ``info`` line, and it names the space it serves.

        Args:
            tmp_path: The one writable directory the model cache may use.

        """
        harness = _harness(tmp_path)

        await harness.host.load()

        events = [record.event for record in harness.sink.records if record.level == "info"]
        assert events == [MODEL_LOADED_EVENT], (
            "one lifecycle fact is one info line (conventions §6.2): a load must not add "
            f"a second load event beside {MODEL_LOADED_EVENT}, got {events}"
        )
        payload = records_for(harness.sink, MODEL_LOADED_EVENT)[0].model_dump(mode="json")
        assert payload.get("spaceKey") == SPACE_A, (
            f"the load line must name the space it serves, got {payload.get('spaceKey')!r}"
        )

    @pytest.mark.parametrize(
        ("device", "expected"),
        [(Device.cuda, PROVIDERS_FOR[Device.cuda]), (Device.cpu, PROVIDERS_FOR[Device.cpu])],
        ids=["cuda", "cpu"],
    )
    async def test_the_load_line_names_the_provider_order_the_engine_requested(
        self, tmp_path: Path, device: Device, expected: tuple[str, ...]
    ) -> None:
        """An operator must be able to tell which execution providers served.

        Args:
            tmp_path: The one writable directory the model cache may use.
            device: The device the double engine reports.
            expected: The provider order that device owes (ADR-0017 §7).

        """
        harness = _harness(tmp_path, device=device, requested_providers=expected)

        await harness.host.load()

        records = records_for(harness.sink, MODEL_LOADED_EVENT)
        assert len(records) == 1, (
            f"load must write exactly one {MODEL_LOADED_EVENT!r} line, got "
            f"{[record.event for record in harness.sink.records]}"
        )
        payload = records[0].model_dump(mode="json")
        assert payload.get("executionProviders") == list(expected), (
            f"the load line must carry the {device.value} engine's provider order "
            f"{list(expected)} under 'executionProviders' (ADR-0017 §7), got "
            f"{payload.get('executionProviders')!r}"
        )

    async def test_the_load_line_names_each_roles_own_pack_and_revision(
        self, tmp_path: Path
    ) -> None:
        """Every role's own ``repo`` and ``revision`` must reach the operator (ADR-0017 §3).

        Each role carries a distinct revision, so a line that copies one role's provenance
        four times fails here instead of reading as plausible.

        Args:
            tmp_path: The one writable directory the model cache may use.

        """
        harness = _harness(tmp_path, default_set=_served_set())

        await harness.host.load()

        records = records_for(harness.sink, MODEL_LOADED_EVENT)
        assert len(records) == 1, (
            f"load must write exactly one {MODEL_LOADED_EVENT!r} line, got "
            f"{[record.event for record in harness.sink.records]}"
        )
        payload = records[0].model_dump(mode="json")
        assert payload.get("packs") == {
            role.value: {"repo": PACK_REPO, "revision": f"rev-{role.value}"}
            for role in REQUIRED_ROLES
        }, (
            "the load line must name each role's own repo and revision under 'packs' "
            f"(ADR-0017 §3), got {payload.get('packs')!r}"
        )

    async def test_the_load_line_names_no_cache_path_and_no_secret_marker(
        self, tmp_path: Path
    ) -> None:
        """The line reaches the operator's sink, so it may carry no path and no secret.

        The four registry model keys are **not** forbidden: the delivered line already
        names them as ``models`` (role -> model key), and conventions §6.5, the
        authoritative redaction list, does not list them. What §6.5 does forbid is a
        cache path, a presigned URL query string and a secret, so those are what this
        spec measures — beside a positive check that the delivered ``models`` fact
        survives.

        Args:
            tmp_path: The one writable directory the model cache may use.

        """
        model_set = _served_set()
        harness = _harness(tmp_path, default_set=model_set)

        await harness.host.load()

        records = records_for(harness.sink, MODEL_LOADED_EVENT)
        assert len(records) == 1, (
            f"load must write exactly one {MODEL_LOADED_EVENT!r} line, got "
            f"{[record.event for record in harness.sink.records]}"
        )
        payload = records[0].model_dump(mode="json")
        assert payload.get("packs") is not None, (
            "this spec judges the provenance the line adds, so the line must carry the "
            f"'packs' fact first; got fields {sorted(payload)}"
        )
        assert payload.get("models") == dict(
            zip(
                # The delivered field spells the landmark role ``landmark`` (its
                # ``ModelRole`` value is ``landmark2d``), so the delivered names are
                # pinned as they are: a rename would break an operator's query.
                ("detection", "landmark", "attribute", "recognition"),
                _model_keys(model_set),
                strict=True,
            )
        ), (
            "the delivered 'models' fact (role -> model key) must survive the provenance "
            f"addition, got {payload.get('models')!r}"
        )
        serialized = json.dumps(payload)
        forbidden = (str(tmp_path), *_SECRET_MARKERS)
        leaked = [token for token in forbidden if token in serialized]
        assert leaked == [], (
            "the load line must name provenance, never a cache path, a presigned URL or "
            f"a secret (conventions §6.5): got {leaked} in {serialized}"
        )

    async def test_the_load_line_carries_the_engines_answer_not_a_host_side_guess(
        self, tmp_path: Path
    ) -> None:
        """The provider order comes from the engine, not from a device table in the host.

        A host-side ``device -> providers`` mapping would answer
        ``["CUDAExecutionProvider", "CPUExecutionProvider"]`` for a CUDA device. This
        engine asked its runtime for the CPU provider only, so a line carrying anything
        but ``["CPUExecutionProvider"]`` was re-derived rather than read (ADR-0017 §7).

        Args:
            tmp_path: The one writable directory the model cache may use.

        """
        harness = _harness(
            tmp_path, device=Device.cuda, requested_providers=("CPUExecutionProvider",)
        )

        await harness.host.load()

        records = records_for(harness.sink, MODEL_LOADED_EVENT)
        assert len(records) == 1, (
            f"load must write exactly one {MODEL_LOADED_EVENT!r} line, got "
            f"{[record.event for record in harness.sink.records]}"
        )
        payload = records[0].model_dump(mode="json")
        assert payload.get("executionProviders") == ["CPUExecutionProvider"], (
            "the load line must carry the engine's own answer, not the order a "
            f"host-side table would infer for {Device.cuda.value}: got "
            f"{payload.get('executionProviders')!r}"
        )


class TestTheProviderOrderTheEngineReports:
    """ADR-0017 §7 — the adapter owns the provider order the load line carries."""

    @pytest.mark.parametrize(
        ("device", "expected"),
        [(Device.cuda, PROVIDERS_FOR[Device.cuda]), (Device.cpu, PROVIDERS_FOR[Device.cpu])],
        ids=["cuda", "cpu"],
    )
    def test_the_engine_reports_the_provider_order_its_device_owes(
        self, device: Device, expected: tuple[str, ...]
    ) -> None:
        """The host reads the order from the engine, so the engine must report it.

        Args:
            device: The device the engine is built for.
            expected: The provider order that device owes (ADR-0017 §7).

        """
        engine = OnnxInferenceEngine(device=device)
        try:
            # A probe, not an attribute read: the member this pin asks for does not exist
            # yet, and a missing seam must fail as a named assertion rather than as a type
            # error in an otherwise typable spec.
            order = getattr(engine, "requested_providers", None)
        finally:
            engine.close()

        assert order == expected, (
            "the load line reads the provider order from the engine, so the engine must "
            f"report the order its {device.value} device owes (ADR-0017 §7): expected "
            f"{expected}, got {order!r}"
        )


class TestThePromotionThroughTheChannel:
    """U3 — changing ``activeSpaceKey`` changes what the next load resolves."""

    async def test_the_host_follows_the_space_the_answer_names(self, tmp_path: Path) -> None:
        """The reload asks the resolver for the promoted space, not the stored one."""
        harness = _harness(tmp_path)
        await harness.host.load()

        await harness.host.reload(SPACE_B)

        assert harness.resolver.asked == [None, SPACE_B], (
            f"the promotion must resolve the new space, got {harness.resolver.asked}"
        )
        assert harness.host.model_keys.recognition == f"{RECOGNITION_KEY}{PROMOTED_SUFFIX}", (
            "the heartbeat must report the promoted model, got "
            f"{harness.host.model_keys.recognition!r}"
        )


class TestTheOffLoopGuarantee:
    """U6 — blocking inference runs off the event loop."""

    async def test_a_detection_runs_on_a_worker_thread(self, tmp_path: Path) -> None:
        """The loop thread must not be the thread that runs the model."""
        harness = _harness(tmp_path)
        await harness.host.load()
        loop_thread = threading.get_ident()

        await harness.host.detect(FACE_PAYLOAD)

        assert harness.engine.detect_threads, "the engine was never asked to detect"
        assert harness.engine.detect_threads[0] != loop_thread, (
            f"a blocking detect must not run on the loop's thread; both ran on {loop_thread}"
        )

    async def test_a_blocking_engine_does_not_delay_a_concurrent_coroutine(
        self, tmp_path: Path
    ) -> None:
        """A 200 ms block must leave the loop free to run other work."""
        harness = _harness(tmp_path, block_seconds=BLOCK_SECONDS)
        await harness.host.load()
        completed: list[int] = []
        ticker = asyncio.create_task(_tick(completed))

        try:
            await harness.host.detect(FACE_PAYLOAD)
            during_the_block = len(completed)
        finally:
            ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ticker

        assert during_the_block >= MINIMUM_TICKS_DURING_THE_BLOCK, (
            f"a {BLOCK_SECONDS * 1000:.0f} ms blocking detect must not hold the event "
            f"loop: an independent coroutine completed {during_the_block} of {TICKS} "
            f"ticks while it ran"
        )


async def _tick(completed: list[int]) -> None:
    """Count the ticks that complete while another task runs.

    Args:
        completed: The list one entry is appended to per tick.

    """
    while True:
        await asyncio.sleep(TICK_INTERVAL_SECONDS)
        completed.append(1)


class TestTheStartupLoad:
    """U7 — a startup load failure is fatal; a mid-run one is retryable."""

    async def test_a_load_failure_at_startup_writes_one_fatal_line(self, tmp_path: Path) -> None:
        """The process cannot serve, so the operator gets exactly one ``fatal`` line."""
        harness = _harness(tmp_path, load_failure=ModelLoadFailed("the model file is absent"))

        with pytest.raises(EngineStartupError):
            await start_engine(harness.host, harness.logger)

        lines = harness.sink.records
        assert [line.level for line in lines] == ["fatal"], (
            f"a startup load failure owes exactly one fatal line, got "
            f"{[(line.level, line.event) for line in lines]}"
        )
        assert lines[0].event == MODEL_LOAD_FAILED_EVENT, (
            f"the fatal line must be {MODEL_LOAD_FAILED_EVENT}, got {lines[0].event!r}"
        )
        assert records_for(harness.sink, MODEL_LOADED_EVENT) == [], (
            "a failed startup never loaded a model set"
        )

    def test_the_boot_exits_non_zero_when_the_engine_cannot_load(
        self,
        monkeypatch: pytest.MonkeyPatch,
        worker_environment: dict[str, str],
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A worker that cannot load its models must not claim a single item."""
        harness = _harness(tmp_path, load_failure=ModelLoadFailed("the model file is absent"))
        environment = {**worker_environment, "LOG_SINK": "stdout"}
        for name, value in environment.items():
            monkeypatch.setenv(name, value)

        code = main(startup=_startup(harness.host))

        captured = capsys.readouterr()
        lines = [json.loads(line) for line in captured.out.splitlines() if line.strip()]
        assert code == STARTUP_FAILURE_EXIT_CODE, (
            f"a failed startup must exit {STARTUP_FAILURE_EXIT_CODE}, got {code}\n"
            f"STDOUT:\n{captured.out}\nSTDERR:\n{captured.err}"
        )
        assert [line["level"] for line in lines] == ["fatal"], (
            f"the failed startup owes exactly one fatal line, got {lines}"
        )
        assert lines[0]["event"] == MODEL_LOAD_FAILED_EVENT, (
            f"the fatal line must be {MODEL_LOAD_FAILED_EVENT}, got {lines[0]['event']!r}"
        )
        assert all(line["event"] != "worker.boot.ready" for line in lines), (
            "a worker that cannot serve inference must not report itself ready"
        )
        assert captured.err == "", f"a failed startup must not raise a traceback: {captured.err!r}"

    async def test_a_load_failure_mid_run_is_classified_model_load_failed(
        self, tmp_path: Path
    ) -> None:
        """A promotion that cannot load is a retryable infrastructure failure."""
        harness = _harness(tmp_path)
        await harness.host.load()
        before = harness.host.model_keys
        harness.engine.load_failure = ModelLoadFailed("the promoted model is unavailable")

        with pytest.raises(ModelLoadFailed) as raised:
            await harness.host.reload(SPACE_B)

        code = to_taxonomy(raised.value, logger=harness.logger)
        assert code is ErrorCode.model_load_failed, (
            f"a mid-run load failure is {ErrorCode.model_load_failed}, got {code}"
        )
        assert code.retryable is True, "§8.1 makes a model load failure retryable"
        assert harness.host.model_keys == before, (
            "a failed promotion must keep serving the previous model set, got "
            f"{harness.host.model_keys!r}"
        )

    async def test_a_failed_promotion_is_retryable_for_the_item(self, tmp_path: Path) -> None:
        """The server re-queues the item: the failure is classified, not swallowed."""
        harness = _harness(tmp_path)
        await harness.host.load()
        harness.engine.load_failure = ModelLoadFailed("the promoted model is unavailable")
        with pytest.raises(ModelLoadFailed) as raised:
            await harness.host.reload(SPACE_B)

        code = to_taxonomy(raised.value, logger=harness.logger)
        outcome = reduce_result(
            ItemResult(kind="event_image", id=ITEM_ID, code=code, retryable=code.retryable is True),
            attempts=0,
            max_attempts=3,
        )

        assert outcome.retry is True, "a retryable failure with budget left must be re-queued"
        assert outcome.status is PipelineStatus.queued, (
            f"a retryable failure stores 'queued', got {outcome.status!r}"
        )


class TestTheFailureClassification:
    """U9 — a timeout and an exhausted memory are classified and retryable."""

    @pytest.mark.parametrize(
        ("failure", "expected"),
        [
            (InferenceTimeout("the engine did not answer"), ErrorCode.inference_timeout),
            (OutOfMemory("the device memory is exhausted"), ErrorCode.oom),
        ],
        ids=["timeout", "out-of-memory"],
    )
    async def test_an_inference_failure_is_classified_and_retryable(
        self, tmp_path: Path, failure: BaseException, expected: ErrorCode
    ) -> None:
        """The taxonomy is the one door: the engine raises, the pipeline classifies.

        Args:
            tmp_path: The one writable directory the model cache may use.
            failure: The failure the engine raises instead of answering.
            expected: The taxonomy code that failure maps to.

        """
        harness = _harness(tmp_path, detect_failure=failure)
        await harness.host.load()

        with pytest.raises(type(failure)) as raised:
            await harness.host.detect(FACE_PAYLOAD)

        code = to_taxonomy(raised.value, logger=harness.logger)
        assert code is expected, f"{type(failure).__name__} must classify as {expected}, got {code}"
        assert code.retryable is True, f"§8.1 makes {expected} retryable"
        outcome = reduce_result(
            ItemResult(kind="event_image", id=ITEM_ID, code=code, retryable=code.retryable is True),
            attempts=0,
            max_attempts=3,
        )
        assert outcome.status is PipelineStatus.queued, (
            f"a retryable failure stores 'queued', got {outcome.status!r}"
        )
        assert outcome.retry is True, "another worker must be able to take the item"

    async def test_a_failed_item_leaves_the_worker_serving_the_next_one(
        self, tmp_path: Path
    ) -> None:
        """Abandoning one item cleanly means the engine is not poisoned by it."""
        harness = _harness(tmp_path, detect_failure=InferenceTimeout("the engine stalled"))
        await harness.host.load()
        with pytest.raises(InferenceTimeout):
            await harness.host.detect(FACE_PAYLOAD)

        harness.engine.detect_failure = None
        detections = await harness.host.detect(FACE_PAYLOAD)

        assert len(detections) >= 1, "the next item must still be processed"
        assert harness.engine.loads == 1, (
            "a failed item must not cost the process its loaded models, got "
            f"{harness.engine.loads} loads"
        )


class TestTheReportedModelKeys:
    """U11 — the engine's two keys are the values the heartbeat and report carry."""

    async def test_the_host_reports_the_loaded_model_keys(self, tmp_path: Path) -> None:
        """The keys are the loaded set's, not a second source of truth."""
        harness = _harness(tmp_path)
        await harness.host.load()

        assert harness.host.model_keys == ModelKeys(
            detection=DETECTION_KEY,
            recognition=RECOGNITION_KEY,
        ), f"the host must report the loaded keys, got {harness.host.model_keys!r}"

    async def test_the_heartbeat_body_carries_the_engine_keys(self, tmp_path: Path) -> None:
        """Contract §10.3.2 puts ``modelKeys`` on the heartbeat, for reproducibility."""
        harness = _harness(tmp_path)
        await harness.host.load()

        request = build_heartbeat_request(model_keys=harness.host.model_keys)
        body = request.model_dump(by_alias=True, mode="json")

        assert body["modelKeys"] == {"detection": DETECTION_KEY, "recognition": RECOGNITION_KEY}, (
            f"the heartbeat must carry the engine's keys, got {body['modelKeys']!r}"
        )

    async def test_the_report_item_carries_the_engine_keys(self, tmp_path: Path) -> None:
        """The row the server stores names the models that produced it."""
        harness = _harness(tmp_path)
        await harness.host.load()

        outcome = reduce_result(
            ItemResult(
                kind="event_image",
                id=ITEM_ID,
                face_count=1,
                model_keys=harness.host.model_keys,
            ),
            attempts=0,
            max_attempts=3,
        )
        body = outcome.item.model_dump(by_alias=True, mode="json")

        assert body["modelKeys"] == {"detection": DETECTION_KEY, "recognition": RECOGNITION_KEY}, (
            f"the report item must carry the engine's keys, got {body['modelKeys']!r}"
        )


class TestTheModelCache:
    """U12 — one download per model per process, under the configured directory."""

    async def test_a_cache_miss_downloads_once_inside_the_cache_directory(
        self, tmp_path: Path
    ) -> None:
        """A miss fetches the model and writes it where the container mounts storage."""
        cache_dir = tmp_path / "model-cache"
        downloader = CountingDownloader()
        cache = ModelCache(cache_dir=cache_dir, downloader=downloader)

        path = await cache.ensure(RECOGNITION_KEY)

        assert path.exists(), f"the fetched model must be on disk at {path}"
        assert path.is_relative_to(cache_dir.resolve()), (
            f"a model must land inside {cache_dir}, got {path}"
        )
        assert downloader.count(RECOGNITION_KEY) == 1, (
            f"a cache miss is one download, got {downloader.count(RECOGNITION_KEY)}"
        )

    async def test_a_second_request_for_the_same_model_does_not_download_again(
        self, tmp_path: Path
    ) -> None:
        """The cache is the reason a batch does not refetch a gigabyte."""
        downloader = CountingDownloader()
        cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=downloader)

        first = await cache.ensure(RECOGNITION_KEY)
        second = await cache.ensure(RECOGNITION_KEY)

        assert second == first, f"the cached path must be stable, got {first} then {second}"
        assert downloader.count(RECOGNITION_KEY) == 1, (
            f"a cached model must not be fetched again, got {downloader.count(RECOGNITION_KEY)}"
        )

    async def test_a_restart_reuses_the_directory_without_downloading(self, tmp_path: Path) -> None:
        """The cache survives the process, which is why it is a writable mount."""
        cache_dir = tmp_path / "model-cache"
        first_downloader = CountingDownloader()
        first = await ModelCache(cache_dir=cache_dir, downloader=first_downloader).ensure(
            RECOGNITION_KEY
        )
        restarted_downloader = CountingDownloader()

        second = await ModelCache(cache_dir=cache_dir, downloader=restarted_downloader).ensure(
            RECOGNITION_KEY
        )

        assert second == first, f"a restarted cache must find the same file, got {second}"
        assert restarted_downloader.downloads == [], (
            f"a warm cache must not download, got {restarted_downloader.downloads}"
        )

    async def test_each_model_lands_in_its_own_file(self, tmp_path: Path) -> None:
        """Two models sharing one file would load one model under two roles."""
        downloader = CountingDownloader()
        cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=downloader)
        keys = (DETECTION_KEY, LANDMARK_KEY, ATTRIBUTE_KEY, RECOGNITION_KEY)

        paths = [await cache.ensure(key) for key in keys]

        assert len(set(paths)) == len(keys), f"each model needs its own file, got {paths}"
        assert downloader.downloads == list(keys), (
            f"each model is fetched once, in the order it is asked for; got {downloader.downloads}"
        )

    async def test_one_load_fetches_each_model_once_for_the_process(self, tmp_path: Path) -> None:
        """Fifty items, four models, four downloads: the refetch is what this pins."""
        harness = _harness(tmp_path)
        await harness.host.load()
        for _ in range(BATCH_SIZE):
            detections = await harness.host.detect(FACE_PAYLOAD)
            await harness.host.embed(FACE_PAYLOAD, detections[0])

        counts = {
            key: harness.downloader.count(key)
            for key in (DETECTION_KEY, LANDMARK_KEY, ATTRIBUTE_KEY, RECOGNITION_KEY)
        }

        assert counts == {
            DETECTION_KEY: 1,
            LANDMARK_KEY: 1,
            ATTRIBUTE_KEY: 1,
            RECOGNITION_KEY: 1,
        }, f"one process fetches each model once, got {counts}"

    async def test_the_cache_uses_the_configured_directory(
        self, worker_environment: dict[str, str], tmp_path: Path
    ) -> None:
        """``MODEL_CACHE_DIR`` is the mount the container gives the worker (conventions §9)."""
        configured = tmp_path / "configured-cache"
        settings = load_settings({**worker_environment, "MODEL_CACHE_DIR": str(configured)})
        cache = ModelCache(cache_dir=settings.model_cache_dir, downloader=CountingDownloader())

        path = await cache.ensure(RECOGNITION_KEY)

        assert path.is_relative_to(configured.resolve()), (
            f"the cache must write under MODEL_CACHE_DIR, got {path}"
        )
