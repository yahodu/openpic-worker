"""U14 — two schedulers over one broker must not exceed the ceiling together.

Contract: `docs/API Contract.md` §10.4 (the queue message is a pointer, and a nack
makes it "claimable again"), `docs/CONVENTIONS.md` §7 (the attempt cap is the
control plane's ``platformSettings.maxAttempts``) and ADR-0028 (the envelope is the
one carrier of an item's delivery budget, so ``Scheduler._attempts`` has no place to
live).

The defect this pins is a budget kept *per loop*. Two schedulers over one broker —
two processes, or one process that restarted — each keep their own delivery count
for the same item, so each spends the ceiling for itself. The worker's own count is
invisible to the other loop, and the payload is the only thing that crosses between
them, so the count that bounds the retries has to travel on the payload.

Two harness decisions make the measurement honest:

- the broker is the shipped ``adapters.queue.memory.MemoryQueue``, not a double, so
  the payload that comes back is the one the adapter re-pushes. When these pins were
  written the adapter re-pushed the same ``attempt`` every time, because neither
  shipped adapter read the field; since ADR-0028 a nack re-pushes ``attempt + 1``, so
  the journal this run records is the envelope's count, delivery by delivery;
- the two loops are separate ``Scheduler`` objects over that one broker, driven one
  delivery each in turn. A run takes only its own delivery: the handler parks on a
  per-worker gate, so the spec stops the loop and releases the crash while the item
  is still in flight, and the item cannot be delivered twice by one run.

The clock is the scenario harness's ``YieldingClock``, shared by the broker and both
loops, so the nack delay that makes the item briefly unclaimable costs no real time
and one seed replays the run value for value.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from factories import build_queue_envelope
from fakes.clock import YieldingClock
from fixtures.api_values import FIXED_INSTANT, WORKER_ID
from fixtures.log_records import records_for
from fixtures.scheduler_scenario import (
    BACKOFF_SEED,
    IDLE_MAX_BACKOFF_MS,
    PAUSE_DEPTH,
    RETRY_BASE_DELAY_MS,
    RETRY_JITTER_MS,
    STOP_TIMEOUT_SECONDS,
    TRACE_ID,
    wait_until,
)
from openpic_worker.adapters.queue.memory import MemoryQueue
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.envelope import Priority, QueueKind, queue_key_for
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.scheduler import Scheduler
from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
from openpic_worker.runtime.metrics import WorkerMetrics
from openpic_worker.runtime.random import seeded_random

if TYPE_CHECKING:
    from openpic_worker.ports.queue import ClaimedMessage

pytestmark = pytest.mark.unit

#: The one line an abandoned item emits.
ABANDONED_EVENT = "pipeline.item.abandoned"

#: The kind every case poisons: the one kind with no report kind, so the worker's
#: own record is the only outcome it has (docs/CONVENTIONS.md §11.1 Q2a).
POISON_KIND = QueueKind.match_incremental

#: The key that kind drains from, selfie first (contract §10.4).
QUEUE_KEY = queue_key_for(Priority.high)

#: The ceiling both loops read from the live configuration.
CEILING = 3

#: How many deliveries one item may cost before the run is declared unbounded: two
#: loops each spending their own ceiling, plus the abandoning delivery of each.
DELIVERY_LIMIT = 2 * (CEILING + 1)

#: What the poisoned handler always raises.
CRASH = RuntimeError("the arm raised past its own verdict")

#: The live configuration every loop starts from; only the ceiling is under test.
LEASE_MINUTES = 10
SPACE_KEY = "arcface_r100_512"

#: The scheduler knobs, one delivery in flight and one payload per claim, so every
#: delivery is a separate observed event.
KNOBS = {
    "MAX_CONCURRENCY": "1",
    "CLAIM_BATCH_MAX": "1",
    "IDLE_MAX_BACKOFF_MS": str(IDLE_MAX_BACKOFF_MS),
    "QUEUE_PAUSE_DEPTH": str(PAUSE_DEPTH),
    "RETRY_BASE_DELAY_MS": str(RETRY_BASE_DELAY_MS),
    "RETRY_JITTER_MS": str(RETRY_JITTER_MS),
}

#: The ids the poisoned envelope carries.
TENANT_ID = "6702f2000000000000000001"
EVENT_ID = "6702ff000000000000000002"


class Worker:
    """One scheduler over the shared broker: its own seams, its own stop, one gate."""

    def __init__(
        self,
        *,
        settings: Settings,
        broker: MemoryQueue,
        clock: YieldingClock,
        logger: Logger,
        journal: list[int],
    ) -> None:
        """Bind one loop to the shared broker, clock and journal.

        Args:
            settings: The validated environment both loops read their knobs from.
            broker: The one broker both loops claim from and nack to.
            clock: The virtual clock the broker's nack delay is measured on.
            logger: The port both loops log on, so one sink holds the whole run.
            journal: Every delivery of the run, as the ``attempt`` it carried, in
                the order the two loops took them.

        """
        self.stop = asyncio.Event()
        self.gate = asyncio.Event()
        self.deliveries: list[int] = []
        self._journal = journal
        self._channel = ConfigChannel(logger=logger)
        self._channel.current = LiveConfig(
            active_space_key=SPACE_KEY,
            lease_minutes=LEASE_MINUTES,
            max_attempts=CEILING,
            pause_requested=False,
        )
        self._metrics = WorkerMetrics(
            capacity=settings.max_concurrency,
            queue=broker,
            clock=clock,
            logger=logger,
        )
        self.scheduler = Scheduler(
            queue=broker,
            handlers={kind: self.handle for kind in QueueKind},
            channel=self._channel,
            settings=settings,
            metrics=self._metrics,
            clock=clock,
            rng=seeded_random(BACKOFF_SEED),
            logger=logger,
        )

    async def handle(self, message: ClaimedMessage) -> None:
        """Record the delivery, wait for the spec's turn, then crash like a poisoned arm.

        The gate keeps one run to one delivery: the loop cannot return the item
        until the spec has stopped it, so no run delivers the item twice.

        Args:
            message: The claim the loop dispatched.

        Raises:
            RuntimeError: ``CRASH``, on every delivery.

        """
        self.deliveries.append(message.envelope.attempt)
        self._journal.append(message.envelope.attempt)
        await self.gate.wait()
        raise CRASH


async def halt(worker: Worker, task: asyncio.Task[None]) -> None:
    """Stop one loop, release the crash it is holding, and wait for it to end.

    The stop is set before the gate opens, so the loop cannot claim the item it is
    about to return even if its own claim is in flight when the nack lands.

    Args:
        worker: The loop to stop.
        task: The running loop's task.

    """
    worker.stop.set()
    worker.gate.set()
    try:
        await asyncio.wait_for(task, timeout=STOP_TIMEOUT_SECONDS)
    except TimeoutError:
        task.cancel()
        pytest.fail("the scheduler never stopped after it was asked to")


async def deliver_once(worker: Worker) -> None:
    """Run one loop until it has settled exactly one delivery.

    Args:
        worker: The loop to drive.

    """
    worker.stop.clear()
    worker.gate.clear()
    delivered = len(worker.deliveries)
    task = asyncio.create_task(worker.scheduler.run(stop=worker.stop), name="scheduler")
    if not await wait_until(lambda: len(worker.deliveries) > delivered):
        await halt(worker, task)
        claimed = len(worker.deliveries)
        pytest.fail(f"the scheduler never claimed the waiting item; deliveries={claimed}")
    await halt(worker, task)


async def alternate(first: Worker, second: Worker, *, broker: MemoryQueue, at_most: int) -> None:
    """Hand the one item back and forth, one delivery per run, until it is retired.

    Args:
        first: The loop that takes the first delivery of each pair.
        second: The loop that takes the second delivery of each pair.
        broker: The broker both loops share; its depth says when the item is spent.
        at_most: The most deliveries the run may take before it is called unbounded.

    """
    workers = (first, second)
    for index in range(at_most):
        if await broker.depth(QUEUE_KEY) == 0:
            return
        await deliver_once(workers[index % len(workers)])


class TestTwoSchedulersShareOneBudget:
    """U14 — the ceiling is the envelope's, so two loops cannot spend it twice."""

    async def test_two_schedulers_over_one_broker_spend_the_ceiling_once(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A ceiling of 3 costs 4 deliveries in total, then one abandonment and an ack."""
        clock = YieldingClock(FIXED_INSTANT)
        broker = MemoryQueue(clock=clock)
        settings = load_settings({**worker_environment, **KNOBS})
        sink = MemorySink()
        logger = Logger(sink, "trace", {"traceId": TRACE_ID, "workerId": WORKER_ID})
        journal: list[int] = []
        first = Worker(
            settings=settings, broker=broker, clock=clock, logger=logger, journal=journal
        )
        second = Worker(
            settings=settings, broker=broker, clock=clock, logger=logger, journal=journal
        )
        poison = build_queue_envelope(
            kind=POISON_KIND,
            id="6704ac000000000000000001",
            tenant_id=TENANT_ID,
            event_id=EVENT_ID,
            trace_id=TRACE_ID,
            attempt=0,
        )
        await broker.enqueue(poison, QUEUE_KEY)

        await alternate(first, second, broker=broker, at_most=DELIVERY_LIMIT)
        depth_after = await broker.depth(QUEUE_KEY)
        still_waiting = await broker.claim(QUEUE_KEY, 1)
        await broker.aclose()

        assert journal == list(range(CEILING + 1)), (
            "one item spends one budget of `maxAttempts`, whichever loop takes the delivery: "
            f"a ceiling of {CEILING} is {CEILING + 1} deliveries carrying attempts "
            f"0..{CEILING}; got {len(journal)} deliveries carrying {journal}"
        )
        assert first.deliveries and second.deliveries, (
            "both loops must have taken a delivery, or the run measures one loop and not two; "
            f"got {len(first.deliveries)} and {len(second.deliveries)}"
        )
        abandoned = records_for(sink, ABANDONED_EVENT)
        assert len(abandoned) == 1, (
            "a spent budget is one abandonment, not one per loop; got "
            f"{len(abandoned)} lines: {[record.event for record in abandoned]}"
        )
        assert depth_after == 0, (
            "an abandoned item must not wait on the broker any more; "
            f"depth={depth_after} after {len(journal)} deliveries"
        )
        assert still_waiting == (), (
            "the abandoned claim must be retired, so the item is not claimable again; "
            f"got {[message.envelope for message in still_waiting]}"
        )
