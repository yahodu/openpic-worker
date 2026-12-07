"""The shutdown path: stop claiming, drain within the grace, flush, close, exit.

Contract: `docs/CONVENTIONS.md` §7 — "**Disposability.** SIGTERM → stop claiming →
drain → flush → exit 0 within the grace period. Crash-only: a second signal exits
immediately." — `docs/API Contract.md` §10.3.1 (a renewal whose filter matches
zero documents means the lease was reclaimed, so the worker abandons the item
without writing results) and §10.3.2, plus §6.2/§6.4 for the three exit lines.

``ShutdownSignal`` is the handler body. The first signal snapshots the in-flight
count and the clock reading in the same instant it sets the stop event, so "how
many were drained" and "how long it took" are facts and not a race with the items
that wake after it. ``install_signal_handlers`` registers it before the first
claim, so a signal that arrives early is not lost. ``WorkerLifecycle`` starts the
drain loop, waits for the signal, drains under the configured grace — which is
also the budget the compute plan declares — cancels and awaits the auxiliary
tasks, flushes the sink and closes the clients. Past the grace the item is
abandoned: its lease expires and the control plane's sweep owns it, so the exit
still stays 0, because that is the documented crash-only shutdown and not a
crash. Only a second signal exits non-zero.
"""

from __future__ import annotations

import asyncio
import signal
from contextlib import suppress
from typing import TYPE_CHECKING, Protocol

from openpic_worker.runtime.errors import safe_message

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from openpic_worker.logging.port import Logger, Sink
    from openpic_worker.runtime.clock import Clock

__all__ = [
    "DRAINED_EVENT",
    "EXIT_DRAINED",
    "EXIT_FORCED",
    "FORCED_EVENT",
    "SHUTDOWN_SIGNALS",
    "SINK_DROPPED_EVENT",
    "Drainable",
    "ShutdownSignal",
    "WorkerLifecycle",
    "install_signal_handlers",
]

#: The two signals the process handles: a terminate and an interrupt.
SHUTDOWN_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGINT)

#: A drained or deadline-bounded shutdown exits 0 (conventions §7).
EXIT_DRAINED = 0
#: A second signal exits immediately with a non-zero code (crash-only).
EXIT_FORCED = 1

#: The one ``info`` line a shutdown emits, with the drained count and the delay.
DRAINED_EVENT = "worker.shutdown_drained"
#: The one ``warn`` a forced exit emits, and no drained line beside it.
FORCED_EVENT = "worker.shutdown_forced"
#: The one ``warn`` a failed log flush emits; it never changes the exit code.
SINK_DROPPED_EVENT = "logging.sink_dropped"


class DrainState(Protocol):
    """The one reading the shutdown path takes from the loop it stops."""

    @property
    def in_flight(self) -> int:
        """Return the items claimed but not yet settled."""
        ...


class Drainable(Protocol):
    """The loop the shutdown path starts and drains.

    ``Scheduler`` satisfies it without an adapter.
    """

    @property
    def state(self) -> DrainState:
        """Return the loop's current decision state."""
        ...

    async def run(self, *, stop: asyncio.Event) -> None:
        """Drain until ``stop`` is set, then let the in-flight items retire."""
        ...


class Closable(Protocol):
    """A client the shutdown path closes once the logs are flushed."""

    async def aclose(self) -> None:
        """Drain the client; idempotent, so the boot may close twice."""
        ...


class ShutdownSignal:
    """The signal handler body and the facts it snapshots.

    ``stop`` is the event the loop is driven by; ``forced`` is set by a second
    signal; ``received`` counts the signals that arrived; ``held_at_signal`` and
    ``at_signal`` are the in-flight count and the clock reading taken when the
    first one did.
    """

    def __init__(self, *, stop: asyncio.Event | None = None) -> None:
        """Bind the stop event, or mint the one this trigger owns.

        Args:
            stop: The shutdown event the loop is driven by; ``None`` mints one.

        """
        self.stop = stop if stop is not None else asyncio.Event()
        self.forced = False
        self.received = 0
        self.held_at_signal = 0
        self.at_signal = 0.0
        self._held: Callable[[], int] | None = None
        self._now: Callable[[], float] | None = None
        self._forced = asyncio.Event()

    def watch(self, *, held: Callable[[], int], now: Callable[[], float]) -> None:
        """Register the two readers the first signal snapshots.

        They are read inside the handler and nowhere else, because a task that
        wakes after the signal may already have retired an item.

        Args:
            held: Returns the loop's current in-flight count.
            now: Returns the clock's monotonic reading.

        """
        self._held = held
        self._now = now

    def handle_signal(self) -> None:
        """Snapshot the first signal, then ask for the drain; force on any later one."""
        self.received += 1
        if self.received > 1:
            self.forced = True
            self._forced.set()
            return
        if self._held is not None:
            self.held_at_signal = self._held()
        if self._now is not None:
            self.at_signal = self._now()
        self.stop.set()


def install_signal_handlers(
    trigger: ShutdownSignal, *, loop: asyncio.AbstractEventLoop | None = None
) -> tuple[signal.Signals, ...]:
    """Register the trigger for every shutdown signal on the running loop.

    Args:
        trigger: The handler body every signal calls.
        loop: The loop to register on; ``None`` uses the running one.

    Returns:
        The signals that were installed.

    """
    target = loop if loop is not None else asyncio.get_running_loop()
    for number in SHUTDOWN_SIGNALS:
        target.add_signal_handler(number, trigger.handle_signal)
    return SHUTDOWN_SIGNALS


class WorkerLifecycle:
    """The one shutdown routine: signal, drain, retire the auxiliaries, flush, close."""

    def __init__(
        self,
        *,
        drain: Drainable,
        trigger: ShutdownSignal,
        auxiliary: Iterable[asyncio.Task[None]],
        sink: Sink,
        clients: Iterable[Closable],
        grace_seconds: float,
        clock: Clock,
        logger: Logger,
    ) -> None:
        """Bind the loop, the trigger, the tasks to retire and the clients to close.

        Args:
            drain: The loop that stops claiming and settles what it holds.
            trigger: The signal object whose stop event drives the drain.
            auxiliary: The renewal, heartbeat and flush tasks to cancel and await.
            sink: The log sink the drained line reaches before the flush.
            clients: The clients to close after the flush, each with ``aclose``.
            grace_seconds: ``SHUTDOWN_GRACE_SECONDS`` as a float, the drain budget.
            clock: The seam the drained delay is measured on.
            logger: The port the drained, forced and dropped lines are written on.

        """
        self._drain = drain
        self._trigger = trigger
        self._auxiliary = tuple(auxiliary)
        self._sink = sink
        self._clients = tuple(clients)
        self._grace_seconds = grace_seconds
        self._clock = clock
        self._logger = logger

    async def run(self) -> int:
        """Run the loop until a signal, then drain within the grace and exit.

        Returns:
            ``EXIT_DRAINED`` for a drained, deadline-bounded or clean shutdown,
            ``EXIT_FORCED`` when a second signal short-circuits the drain.

        """
        install_signal_handlers(self._trigger)
        self._trigger.watch(held=lambda: self._drain.state.in_flight, now=self._clock.monotonic)
        drain = asyncio.create_task(self._drain.run(stop=self._trigger.stop), name="drain")
        interrupted = asyncio.create_task(self._trigger._forced.wait(), name="shutdown-forced")
        try:
            await self._trigger.stop.wait()
            await asyncio.wait(
                {drain, interrupted},
                timeout=self._grace_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            await self._settle(interrupted)
            await self._settle(drain)
            if self._trigger.forced:
                self._logger.log("warn", FORCED_EVENT)
                return EXIT_FORCED
            drained = max(self._trigger.held_at_signal - self._drain.state.in_flight, 0)
            elapsed = self._clock.monotonic() - self._trigger.at_signal
            self._logger.info(DRAINED_EVENT, count=drained, durationMs=int(elapsed * 1000))
        finally:
            await self._retire()
        return EXIT_DRAINED

    async def _settle[T](self, task: asyncio.Task[T]) -> None:
        """Cancel one task and await it, so nothing outlives the shutdown.

        Args:
            task: The task to stop; an already finished one is simply awaited.

        """
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _retire(self) -> None:
        """Cancel the auxiliary tasks, flush the sink and close every client.

        A failed flush is one ``warn`` with its ``err`` object and never changes
        the exit code: a degraded sink is not a failed shutdown.

        """
        for task in self._auxiliary:
            task.cancel()
        if self._auxiliary:
            await asyncio.wait(self._auxiliary)
        try:
            self._sink.flush()
        except Exception as error:
            self._logger.log(
                "warn",
                SINK_DROPPED_EVENT,
                err={"type": type(error).__name__, "message": safe_message(error)},
            )
        for client in self._clients:
            await client.aclose()
