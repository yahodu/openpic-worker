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
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from factories import build_heartbeat_request
from factories.inference import (
    ATTRIBUTE_KEY,
    DETECTION_KEY,
    LANDMARK_KEY,
    PROMOTED_SUFFIX,
    RECOGNITION_KEY,
    SPACE_A,
    SPACE_B,
)
from fakes.inference_engine import CountingDownloader, RecordingEngine, ScriptedResolver
from fixtures.inference_contract import FACE_PAYLOAD, build_model_set, memory_logger
from fixtures.log_records import records_for
from openpic_worker.boot import main
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.inference import Device
from openpic_worker.contracts.work_items import ModelKeys
from openpic_worker.inference.lifecycle import EngineHost, EngineStartupError, start_engine
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.pipeline.outcome import ItemResult, PipelineStatus, reduce_result
from openpic_worker.ports.inference import InferenceTimeout, ModelLoadFailed, OutOfMemory
from openpic_worker.runtime.errors import to_taxonomy

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from openpic_worker.logging.memory_sink import MemorySink
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The item count the load-once rule is measured across (card U4).
BATCH_SIZE = 50

#: The one line a successful load writes (conventions §6.4).
MODEL_LOADED_EVENT = "inference.model_loaded"

#: The one line a startup load failure writes, at ``fatal`` (conventions §6.2).
MODEL_LOAD_FAILED_EVENT = "inference.model_load_failed"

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
    block_seconds: float = 0.0,
    load_failure: BaseException | None = None,
    detect_failure: BaseException | None = None,
) -> HostHarness:
    """Build one engine host over the double engine and a throw-away cache.

    Args:
        tmp_path: The one writable directory the model cache may use.
        block_seconds: How long one detection blocks its thread.
        load_failure: The failure a load raises instead of loading.
        detect_failure: The failure a detection raises instead of detecting.

    Returns:
        The host and every seam it was built from.

    """
    resolver = ScriptedResolver(
        by_space={
            SPACE_A: build_model_set(),
            SPACE_B: build_model_set(space_key=SPACE_B, suffix=PROMOTED_SUFFIX),
        },
        default=build_model_set(),
    )
    downloader = CountingDownloader()
    logger, sink = memory_logger()
    cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=downloader)
    engine = RecordingEngine(
        device=Device.cuda,
        block_seconds=block_seconds,
        load_failure=load_failure,
        detect_failure=detect_failure,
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
