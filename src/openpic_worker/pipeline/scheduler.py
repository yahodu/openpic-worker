"""The drain loop: strict priority, bounded concurrency and backpressure.

Contract: `docs/API Contract.md` §10.3 — "a pull-based consumer … must control its
own concurrency to keep download and inference pipelined and never idle" — §10.3.2
(``pauseRequested: true`` means "finish in-flight items, claim nothing new") and
§10.4 ("two logical queues, drained strictly in priority order — ``q:selfie``
before ``q:image``"), plus `docs/CONVENTIONS.md` §7 (every knob is a ``Settings``
field), §8 (bounded concurrency, cancellation honoured, nothing swallowed) and
schema §18.1 (the lease is the item's durable job state).

One task runs the whole loop. Each tick reads the configuration channel, probes the
backlog, and claims ``min(free capacity, CLAIM_BATCH_MAX)`` payloads — from
``q:selfie`` until that key answers empty, and only then from ``q:image``. Every
claimed item runs as one child of a supervised group, so a crash is logged once and
handed back to the broker instead of killing the loop, and a cancelled loop retires
nothing. A delay is spent only when the queue answered empty: the idle back-off and
the nack delay are the same arithmetic (``runtime.retry.backoff_delay_seconds``),
capped by ``IDLE_MAX_BACKOFF_MS`` on the idle path.

The arms own the one ``info`` line per item; the scheduler logs the claim at
``info`` and its own decisions at ``debug``, so no fact is reported twice.

A crashed item spends the live configuration's ``maxAttempts`` budget — counted
from the ``attempt`` the envelope already carries, so a sweep-re-enqueued item
does not get a fresh one. The loop hands the item back until that budget is spent,
then retires it as abandoned with one ``warn`` (``pipeline.item.abandoned``) and
claims the next item. ``LiveConfig.max_attempts`` is the ceiling: the loop also
keeps its own delivery count keyed by ``envelope.id``, because both shipped
adapters nack by re-pushing the payload they held, so ``Envelope.attempt`` cannot
grow across a worker-driven retry. The nack delay is the item's attempt number, so
it grows.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from openpic_worker.contracts.envelope import Priority, queue_key_for
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.pipeline.state import (
    SchedulerState,
    after_idle,
    claim_size,
    with_claims,
    with_completion,
    with_failure,
    with_observed_depth,
    with_pause,
)
from openpic_worker.ports.queue import UpstreamContractError, retire_claim, return_claim
from openpic_worker.runtime.errors import safe_message
from openpic_worker.runtime.retry import backoff_delay_seconds, build_retry_policy

if TYPE_CHECKING:
    import random
    from collections.abc import Awaitable, Callable, Mapping

    from openpic_worker.config.settings import Settings
    from openpic_worker.contracts.envelope import QueueKind
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.queue import ClaimedMessage, DrainQueuePort
    from openpic_worker.runtime.clock import Clock
    from openpic_worker.runtime.config_channel import ConfigChannel, LiveConfig
    from openpic_worker.runtime.metrics import WorkerMetrics

__all__ = ["IMAGE_QUEUE", "SELFIE_QUEUE", "Scheduler", "claim_work"]

#: The two broker keys of contract §10.4, selfie first, read from the contract's own map.
SELFIE_QUEUE = queue_key_for(Priority.high)
IMAGE_QUEUE = queue_key_for(Priority.normal)

#: The claim the loop just issued, once per claim and never per item.
_CLAIMED_EVENT = "pipeline.batch.claimed"
#: The one ``warn`` a depth breach emits, and the ``info`` that closes it.
_BACKPRESSURE_EVENT = "pipeline.backpressure"
_BACKPRESSURE_CLEARED_EVENT = "pipeline.backpressure.cleared"
#: The one ``error`` a crashed item emits, with the ``err`` object of the crash.
_CRASHED_EVENT = "pipeline.item.failed"
#: The one ``warn`` an item emits when its attempt budget is spent (conventions §6.2).
_ABANDONED_EVENT = "pipeline.item.abandoned"
#: Scheduler decisions: the settlement of one item and one idle delay.
_SETTLED_EVENT = "scheduler.item.completed"
_IDLE_EVENT = "scheduler.idle"


async def claim_work(queue: DrainQueuePort, *, max_items: int) -> tuple[ClaimedMessage, ...]:
    """Claim the next batch, draining the high-priority queue first.

    Contract §10.4: while a selfie waits the image queue is never even probed, and
    only an empty selfie queue lets the call fall through to ``q:image``.

    Args:
        queue: The claim surface of the broker port.
        max_items: The per-tick batch size the caller passes (``CLAIM_BATCH_MAX``).

    Returns:
        The first non-empty batch, or an empty tuple when both queues are empty.

    """
    for queue_key in (SELFIE_QUEUE, IMAGE_QUEUE):
        claimed = await queue.claim(queue_key, max_items)
        if claimed:
            return claimed
    return ()


class Scheduler:
    """One supervised drain loop over the queue port and the arms' handlers.

    The handlers, the four arms, the renewals and the derivative stage all run
    inside this loop's group; nothing else creates a task. The loop owns the
    accounting the heartbeat reads, so ``state`` is the one source of the
    in-flight, completed and failed counts.
    """

    def __init__(
        self,
        *,
        queue: DrainQueuePort,
        handlers: Mapping[QueueKind, Callable[[ClaimedMessage], Awaitable[None]]],
        channel: ConfigChannel,
        settings: Settings,
        metrics: WorkerMetrics,
        clock: Clock,
        rng: random.Random,
        logger: Logger,
    ) -> None:
        """Bind the loop's broker, handlers, seams and counters.

        Args:
            queue: The drain surface every claim, ack and nack goes through.
            handlers: One awaitable per work kind, taking the claim and returning
                when the item is done (an arm in production).
            channel: The live configuration the pause switch is read from.
            settings: The validated environment: the four loop knobs live here.
            metrics: The counters the heartbeat reads; the loop keeps them current.
            clock: The seam every delay is awaited through.
            rng: The seeded generator both delays draw their jitter from.
            logger: The port the claim, the crash and the breach are reported on.

        """
        self._queue = queue
        self._handlers = handlers
        self._channel = channel
        self._settings = settings
        self._metrics = metrics
        self._clock = clock
        self._rng = rng
        self._logger = logger
        self._state = SchedulerState()
        #: Deliveries spent per poisoned item id; removed when the item settles.
        self._attempts: dict[str, int] = {}
        #: Set by every item that settles, so a loop with no free slot wakes on it.
        self._freed = asyncio.Event()

    @property
    def state(self) -> SchedulerState:
        """Return the loop's current decision state.

        Returns:
            The state after the last settled item or the last tick's decision.

        """
        return self._state

    async def run(self, *, stop: asyncio.Event) -> None:
        """Drain the broker until ``stop`` is set, then let the in-flight items retire.

        The loop is one child group. A crashed handler is contained by its own task
        (logged once, nacked once with the shared delay), so a sibling keeps
        running; a cancellation of this call cancels every child and propagates
        ``CancelledError``, and no cancelled item is acked, nacked or logged. Once
        ``stop`` is set the loop makes no further claim, settles what it holds and
        returns. Until the first configuration answer arrives there is no lease and
        no attempt cap, so the loop claims nothing and only looks again.

        Args:
            stop: The event that asks the loop to stop claiming. Items already
                claimed still run to their own verdict before this returns.

        Raises:
            asyncio.CancelledError: When the caller cancels the run.

        """
        async with asyncio.TaskGroup() as group:
            while not stop.is_set():
                live = self._channel.current
                if live is None:
                    self._state = with_pause(self._state, requested=True)
                    await self._idle(None)
                    continue
                self._state = with_pause(self._state, requested=live.pause_requested)
                await self._observe_depth()
                messages = await self._claim(self._claim_size())
                if messages:
                    self._dispatch(group, messages, live)
                    continue
                if self._state.in_flight:
                    self._freed.clear()
                    await self._freed.wait()
                else:
                    await self._idle(live)

    def _claim_size(self) -> int:
        """Return how many payloads this tick may claim, refusing a blocked tick.

        Returns:
            Zero while a pause or a breach holds claiming, otherwise the smaller
            of the free capacity and the batch maximum.

        """
        if not self._state.may_claim():
            return 0
        return claim_size(
            self._state,
            capacity=self._settings.max_concurrency,
            batch_max=self._settings.claim_batch_max,
        )

    async def _claim(self, size: int) -> tuple[ClaimedMessage, ...]:
        """Claim from the priority key, and from ``q:image`` only once it is empty.

        Args:
            size: The most payloads one claim may take; zero claims nothing.

        Returns:
            The claimed messages, oldest first; empty when both keys are empty or
            the adapter dropped a poison payload.

        """
        if size < 1:
            return ()
        try:
            return await claim_work(self._queue, max_items=size)
        except UpstreamContractError:
            # The adapter already dropped the payload and warned once; a second
            # line here would report the same fact twice.
            return ()

    def _dispatch(
        self,
        group: asyncio.TaskGroup,
        messages: tuple[ClaimedMessage, ...],
        live: LiveConfig,
    ) -> None:
        """Account for a claim and start one supervised child per payload.

        Args:
            group: The loop's own task group; it owns every item task.
            messages: The claim the broker answered with.
            live: The configuration the claim was made under, which the item's
                nack delay reads its budget from.

        """
        self._state = with_claims(self._state, len(messages))
        self._metrics.set_in_flight(self._state.in_flight)
        self._logger.info(
            _CLAIMED_EVENT,
            queueKey=messages[0].queue_key,
            count=len(messages),
            inFlight=self._state.in_flight,
        )
        for message in messages:
            group.create_task(self._run_item(message, live), name=f"item:{message.envelope.id}")

    async def _run_item(self, message: ClaimedMessage, live: LiveConfig) -> None:
        """Run one claimed item and settle it exactly once.

        Args:
            message: The claim the loop dispatched.
            live: The configuration the claim was made under.

        """
        envelope = message.envelope
        try:
            await self._handlers[envelope.kind](message)
        except Exception as failure:
            await self._fail(message, failure, live)
            return
        await retire_claim(self._queue, message)
        self._attempts.pop(envelope.id, None)
        self._freed.set()
        self._state = with_completion(self._state)
        self._metrics.set_in_flight(self._state.in_flight)
        self._metrics.record_completion()
        self._logger.debug(
            _SETTLED_EVENT,
            kind=envelope.kind.value,
            itemId=envelope.id,
            tenantId=envelope.tenant_id,
            eventId=envelope.event_id,
            queueKey=message.queue_key,
            inFlight=self._state.in_flight,
        )

    async def _fail(self, message: ClaimedMessage, failure: Exception, live: LiveConfig) -> None:
        """Settle one crashed item: hand it back, or abandon it once its budget is spent.

        The ceiling is ``live.max_attempts``, read from the config channel itself.
        The item's prior attempts are the larger of the count the loop keeps and
        the ``attempt`` the envelope carries, so an item the sweep re-enqueued does
        not get a fresh budget. The loop keeps its own count keyed by
        ``envelope.id`` because both shipped adapters nack by re-pushing the
        payload they held, so ``Envelope.attempt`` cannot grow across a
        worker-driven retry. The nack delay follows the attempt number, so the
        back-off grows instead of repeating the first delay.

        Args:
            message: The claim whose handler raised.
            failure: The exception that escaped the handler.
            live: The configuration the claim was made under.

        """
        envelope = message.envelope
        spent = max(self._attempts.get(envelope.id, 0), envelope.attempt)
        if spent >= live.max_attempts:
            self._attempts.pop(envelope.id, None)
            self._logger.log(
                "warn",
                _ABANDONED_EVENT,
                kind=envelope.kind.value,
                itemId=envelope.id,
                tenantId=envelope.tenant_id,
                eventId=envelope.event_id,
                queueKey=message.queue_key,
                attempt=live.max_attempts,
                err={
                    "type": type(failure).__name__,
                    "code": ErrorCode.internal_error.value,
                    "message": safe_message(failure),
                },
            )
            await retire_claim(self._queue, message)
        else:
            self._attempts[envelope.id] = spent + 1
            delay = backoff_delay_seconds(
                build_retry_policy(live=live, settings=self._settings), spent + 1, rng=self._rng
            )
            self._logger.error(
                _CRASHED_EVENT,
                kind=envelope.kind.value,
                itemId=envelope.id,
                tenantId=envelope.tenant_id,
                eventId=envelope.event_id,
                queueKey=message.queue_key,
                err={
                    "type": type(failure).__name__,
                    "code": ErrorCode.internal_error.value,
                    "message": safe_message(failure),
                },
            )
            await return_claim(self._queue, message, delay_seconds=delay)
        self._freed.set()
        self._state = with_failure(self._state)
        self._metrics.set_in_flight(self._state.in_flight)

    async def _observe_depth(self) -> None:
        """Probe the backlog and pause claiming while it is over the knob.

        The depth is read as one value for both keys, so the decision and the
        heartbeat's observation cannot disagree. Only the entry into a breach is a
        ``warn``; the recovery is one ``info``, and a steady state is silent.
        """
        observed = await self._metrics.observe_queue_depth()
        depth = 0 if observed is None else observed.selfie + observed.image
        breached = self._state.backpressured
        self._state = with_observed_depth(
            self._state, depth=depth, pause_depth=self._settings.queue_pause_depth
        )
        if self._state.backpressured and not breached:
            self._logger.log(
                "warn",
                _BACKPRESSURE_EVENT,
                depth=depth,
                threshold=self._settings.queue_pause_depth,
            )
        elif breached and not self._state.backpressured:
            self._logger.info(
                _BACKPRESSURE_CLEARED_EVENT,
                depth=depth,
                threshold=self._settings.queue_pause_depth,
            )

    async def _idle(self, live: LiveConfig | None) -> None:
        """Pay one bounded, jittered delay after an empty claim.

        Args:
            live: The configuration this tick read, or ``None`` before the first
                answer, when no policy exists to draw the streak arithmetic from.

        """
        self._state = after_idle(self._state)
        delay = self._idle_seconds(live)
        self._logger.debug(
            _IDLE_EVENT, delayMs=int(delay * 1000), emptyStreak=self._state.empty_streak
        )
        await self._clock.sleep(delay)

    def _idle_seconds(self, live: LiveConfig | None) -> float:
        """Return the delay one empty claim spends, capped by the configured maximum.

        Args:
            live: The applied configuration, or ``None`` before the first answer.

        Returns:
            The shared exponential plus its seeded jitter, capped by
            ``IDLE_MAX_BACKOFF_MS``; without a configuration, that same cap, which
            is the only idle number a worker with no applied policy owns.

        """
        ceiling = self._settings.idle_max_backoff_ms / 1000
        if live is None:
            return ceiling
        policy = build_retry_policy(live=live, settings=self._settings)
        return min(backoff_delay_seconds(policy, self._state.empty_streak, rng=self._rng), ceiling)
