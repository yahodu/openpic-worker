"""One scripted scheduler run, for the specs that measure the claim loop.

Contract: `docs/API Contract.md` §10.3 and §10.4, and `docs/CONVENTIONS.md` §3
(time and randomness come from injected seams, so a spec never waits for real
time) and §7 (concurrency, batch size, idle back-off and pause depth are
``Settings`` fields).

The scenario is one scheduler over the recording broker of
``fakes.scheduler_queue``. Its handler is the scenario itself, so every spec
reads what the scheduler actually dispatched: ``started`` and ``handled`` are
per-item ids, ``timeline`` is the stage order of the two-stage handler, ``gates``
hold an item inside a stage until the spec releases it, ``failures`` make one
item crash, and ``in_flight_peak`` is the highest number of items the handler saw
at once.

``drive`` is the one-liner form (start, observe, stop); ``start``/``finish`` are
the multi-phase form a spec uses when it changes the world mid-run, e.g. flips the
pause switch. Neither waits on a real clock: a spec's own turn budget bounds the
observation, so a loop that never reaches the condition fails with a named reason
instead of hanging the suite.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from factories import build_queue_envelope
from fakes.clock import YieldingClock
from fakes.scheduler_queue import SchedulerQueue
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.scheduler import Scheduler
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
from openpic_worker.runtime.metrics import WorkerMetrics
from openpic_worker.runtime.random import seeded_random

from fixtures.api_values import FIXED_INSTANT, WORKER_ID

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.ports.queue import ClaimedMessage

__all__ = [
    "BACKOFF_SEED",
    "BATCH_MAX",
    "CAPACITY",
    "IDLE_MAX_BACKOFF_MS",
    "IMAGE_QUEUE",
    "MAX_ATTEMPTS",
    "PAUSE_DEPTH",
    "RETRY_BASE_DELAY_MS",
    "RETRY_JITTER_MS",
    "SELFIE_QUEUE",
    "STOP_TIMEOUT_SECONDS",
    "TRACE_ID",
    "Scenario",
    "drive",
    "finish",
    "start",
    "wait_until",
]

#: The two broker keys of contract §10.4, selfie first.
SELFIE_QUEUE = "q:selfie"
IMAGE_QUEUE = "q:image"

#: The process trace id every recorded line carries (conventions §6.3).
TRACE_ID = "trace-under-test"

#: How many event-loop turns a bounded wait may take before it is a failure.
YIELD_BUDGET = 5_000

#: How long a driven loop may take to stop once it was asked to.
STOP_TIMEOUT_SECONDS = 5.0

#: The two host timing knobs, and the seed the jitter is drawn from. The seed is
#: fixed so one run replays value for value (conventions §3).
RETRY_BASE_DELAY_MS = 250
RETRY_JITTER_MS = 50
BACKOFF_SEED = 20_261_206

#: The live configuration every scenario starts from: five attempts, unpaused.
MAX_ATTEMPTS = 5
LEASE_MINUTES = 10
SPACE_KEY = "arcface_r100_512"

#: The default scheduler knobs; each spec overrides only what it measures.
CAPACITY = 8
BATCH_MAX = 100
IDLE_MAX_BACKOFF_MS = 60_000
PAUSE_DEPTH = 10_000

#: The two fixed ids every envelope is built from, so a failure names the same
#: tenant and event the fixture wrote.
TENANT_ID = "6702f2000000000000000001"
EVENT_ID = "6702ff000000000000000002"


class Scenario:
    """One scripted scheduler run: the broker, the handler and every observable."""

    def __init__(
        self,
        environ: Mapping[str, str],
        *,
        capacity: int = CAPACITY,
        batch_max: int = BATCH_MAX,
        idle_max_backoff_ms: int = IDLE_MAX_BACKOFF_MS,
        pause_depth: int = PAUSE_DEPTH,
        max_attempts: int = MAX_ATTEMPTS,
        jitter_ms: int = RETRY_JITTER_MS,
        two_stage: bool = False,
        queue: SchedulerQueue | None = None,
    ) -> None:
        """Build the broker, the seams and the scheduler under test.

        Args:
            environ: The worker environment the ``Settings`` are validated from.
            capacity: ``MAX_CONCURRENCY``: the most items in flight at once.
            batch_max: ``CLAIM_BATCH_MAX``: the most payloads one claim may take.
            idle_max_backoff_ms: ``IDLE_MAX_BACKOFF_MS``: the empty-queue ceiling.
            pause_depth: ``QUEUE_PAUSE_DEPTH``: the depth a breach pauses at.
            max_attempts: The attempt ceiling the live configuration carries.
            jitter_ms: ``RETRY_JITTER_MS``: the jitter the back-off draws.
            two_stage: Whether the handler runs a gated download and a gated inference.
            queue: The broker double; the recording double when omitted, and a
                redelivering one for a spec that measures a retry boundary.

        """
        self.settings = load_settings(
            {
                **dict(environ),
                "MAX_CONCURRENCY": str(capacity),
                "CLAIM_BATCH_MAX": str(batch_max),
                "IDLE_MAX_BACKOFF_MS": str(idle_max_backoff_ms),
                "QUEUE_PAUSE_DEPTH": str(pause_depth),
                "RETRY_BASE_DELAY_MS": str(RETRY_BASE_DELAY_MS),
                "RETRY_JITTER_MS": str(jitter_ms),
            }
        )
        self.queue = SchedulerQueue() if queue is None else queue
        self.sink = MemorySink()
        self.logger = Logger(self.sink, "trace", {"traceId": TRACE_ID, "workerId": WORKER_ID})
        self.clock = YieldingClock(FIXED_INSTANT)
        self.metrics = WorkerMetrics(
            capacity=self.settings.max_concurrency,
            queue=self.queue,
            clock=self.clock,
            logger=self.logger,
        )
        self.channel = ConfigChannel(logger=self.logger)
        self.channel.current = LiveConfig(
            active_space_key=SPACE_KEY,
            lease_minutes=LEASE_MINUTES,
            max_attempts=max_attempts,
            pause_requested=False,
        )
        self.stop = asyncio.Event()
        self.started: list[str] = []
        self.handled: list[str] = []
        self.crashed: list[str] = []
        self.timeline: list[tuple[str, str]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.failures: dict[str, BaseException] = {}
        self.cancelled = asyncio.Event()
        self.in_flight_peak = 0
        self.two_stage = two_stage
        self.scheduler = Scheduler(
            queue=self.queue,
            handlers={kind: self.handle for kind in QueueKind},
            channel=self.channel,
            settings=self.settings,
            metrics=self.metrics,
            clock=self.clock,
            rng=seeded_random(BACKOFF_SEED),
            logger=self.logger,
        )

    @property
    def in_flight(self) -> int:
        """Return how many dispatched items have neither finished nor crashed."""
        return len(self.started) - len(self.handled) - len(self.crashed)

    def gate(self, key: str) -> asyncio.Event:
        """Return the gate a stage or an item waits on, creating it once.

        Args:
            key: The gate's name, e.g. ``"<item id>"`` or ``"download:<id>"``.

        Returns:
            The event the handler awaits before that stage completes.

        """
        return self.gates.setdefault(key, asyncio.Event())

    def enqueue(
        self, count: int, *, kind: QueueKind, key: str | None = None
    ) -> list[QueueEnvelope]:
        """Enqueue ``count`` validated envelopes of one kind on its key.

        Args:
            count: How many envelopes to enqueue.
            kind: The work kind every envelope names.
            key: The broker key; the kind's default queue when omitted.

        Returns:
            The enqueued envelopes, in enqueue order.

        """
        default_key = IMAGE_QUEUE if kind is QueueKind.event_image else SELFIE_QUEUE
        queue_key = key if key is not None else default_key
        envelopes = [
            build_queue_envelope(
                kind=kind,
                id=f"6704aa{index:018d}",
                tenant_id=TENANT_ID,
                event_id=EVENT_ID,
                trace_id=TRACE_ID,
                attempt=0,
            )
            for index in range(count)
        ]
        for envelope in envelopes:
            self.queue.enqueue(envelope, queue_key)
        return envelopes

    async def handle(self, message: ClaimedMessage) -> None:
        """Run one claimed item the way an arm would: stages, verdict, or a crash.

        Args:
            message: The claim the scheduler dispatched.

        Raises:
            BaseException: The failure bound to this item's id, unchanged.
            asyncio.CancelledError: When the scheduler cancels the item.

        """
        key = message.envelope.id
        self.started.append(key)
        self.in_flight_peak = max(self.in_flight_peak, self.in_flight)
        try:
            if self.two_stage:
                await self._staged(key)
            else:
                await self._gated(key)
            failure = self.failures.get(key)
            if failure is not None:
                self.crashed.append(key)
                raise failure
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        self.handled.append(key)

    async def _gated(self, key: str) -> None:
        """Hold the item at its gate until the spec releases it, when a gate exists.

        Args:
            key: The item's id.

        """
        gate = self.gates.get(key)
        if gate is not None:
            await gate.wait()

    async def _staged(self, key: str) -> None:
        """Run one item's download and inference as two separately gated stages.

        Args:
            key: The item the stages belong to.

        """
        self.timeline.append(("download_start", key))
        await self._gated(f"download:{key}")
        self.timeline.append(("download_end", key))
        self.timeline.append(("infer_start", key))
        await self._gated(f"infer:{key}")
        self.timeline.append(("infer_end", key))


async def wait_until(predicate: Callable[[], bool]) -> bool:
    """Yield to the loop until ``predicate`` holds, within a bounded turn budget.

    Args:
        predicate: The condition the loop must reach.

    Returns:
        ``True`` when the condition held; ``False`` when the budget ran out, so a
        spec fails with a named reason instead of parking the suite.

    """
    for _ in range(YIELD_BUDGET):
        if predicate():
            return True
        await asyncio.sleep(0)
    return predicate()


def start(scenario: Scenario) -> asyncio.Task[None]:
    """Start the scheduler loop as one task the spec can observe and stop.

    Args:
        scenario: The scenario to drive.

    Returns:
        The running loop's task.

    """
    return asyncio.create_task(scenario.scheduler.run(stop=scenario.stop), name="scheduler")


async def finish(scenario: Scenario, task: asyncio.Task[None]) -> None:
    """Release every gate, ask the loop to stop, and wait for its task to end.

    Args:
        scenario: The scenario whose loop is running.
        task: The loop's task.

    """
    for gate in scenario.gates.values():
        gate.set()
    scenario.stop.set()
    try:
        await asyncio.wait_for(task, timeout=STOP_TIMEOUT_SECONDS)
    except TimeoutError:  # pragma: no cover - a hung loop is a failure, not a wait
        task.cancel()
        pytest.fail("the scheduler never stopped after it was asked to")


async def drive(scenario: Scenario, until: Callable[[], bool], *, what: str) -> None:
    """Run the scheduler until ``until`` holds, then stop it and wait for the end.

    Args:
        scenario: The scenario to drive.
        until: The condition that ends the observation window.
        what: The clause a failure message names, e.g. ``"claimed ten payloads"``.

    """
    task = start(scenario)
    if not await wait_until(until):
        await finish(scenario, task)
        pytest.fail(f"the scheduler never {what}; claims={scenario.queue.claims}")
    await finish(scenario, task)
