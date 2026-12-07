"""U1-U3 and U8-U11 — the shutdown path: drain, force, deadline, cleanup.

Contract: `docs/CONVENTIONS.md` §7 — "**Disposability.** SIGTERM → stop claiming →
drain → flush → exit 0 within the grace period. Crash-only: a second signal exits
immediately." — §6.2 (``info`` for a lifecycle fact, ``warn`` for a degraded one)
and §6.4 (``worker.shutdown_drained``); `docs/API Contract.md` §10.3.1 ("a renewal
whose filter matches zero documents means the lease was reclaimed … the worker
must abandon the item immediately without writing results") and §10.3.2
(``pauseRequested`` "finish in-flight items, claim nothing new").

``openpic_worker.runtime.lifecycle`` does not exist yet; this file is the
specification it is written against (conventions §2, RED). It owns:

``SHUTDOWN_SIGNALS``
    ``(SIGTERM, SIGINT)``, the two signals the process handles.

``ShutdownSignal(*, stop=None)``
    One object holding five facts: ``stop`` (the injected shutdown event the loop
    is driven by, which a spec may supply), ``forced`` (set by a second signal),
    ``received`` (how many signals arrived), ``held_at_signal`` (the in-flight
    count read synchronously when the first signal arrived) and ``at_signal``
    (the ``clock.monotonic()`` reading of the same instant). ``handle_signal()``
    is the handler body: the first call snapshots both readings — through the two
    readers the lifecycle registers with ``watch(held=…, now=…)`` — and sets
    ``stop``; every later call sets ``forced``. The snapshot is taken inside the
    handler, never after an event-loop turn, because a task that wakes after the
    signal may already have retired an item: reading a turn later makes "how many
    were drained" and "how long it took" races instead of facts.

``install_signal_handlers(trigger, *, loop=None) -> tuple[Signals, ...]``
    Register ``trigger.handle_signal`` for every signal in ``SHUTDOWN_SIGNALS`` on
    the running loop, before the first claim, and return the signals installed.

``WorkerLifecycle(*, drain, trigger, auxiliary, sink, clients, grace_seconds,
clock, logger)``
    ``drain`` is anything with ``state.in_flight`` and ``await run(*, stop)`` —
    the shipped ``Scheduler`` satisfies it without an adapter. ``run()`` starts
    the loop, waits for a signal, drains in flight bounded by ``grace_seconds``,
    cancels and awaits every task in ``auxiliary``, flushes ``sink``, closes every
    object in ``clients`` whose ``aclose`` is awaitable, and returns the exit
    code: ``EXIT_DRAINED`` (0) for a drained or deadline-bounded shutdown,
    ``EXIT_FORCED`` (non-zero) for a second signal.

The three exit lines are fixed: one ``info`` ``worker.shutdown_drained`` with
``count`` and ``durationMs``, one ``warn`` ``worker.shutdown_forced`` with no
drained line beside it, and one ``warn`` ``logging.sink_dropped`` with ``err``
when the flush failed — a failed flush never changes the exit code.

The real ``Scheduler`` is the subject of U1-U3, so "drains what it holds", "never
claims after the signal" and "writes nothing after the deadline" are measured on
the shipped loop; ``FakeDrain`` carries the exact millisecond arithmetic.
"""

from __future__ import annotations

import ast
import asyncio
import os
import signal
from typing import TYPE_CHECKING

import pytest
from fakes.clock import RecordingClock
from fixtures.api_values import FIXED_INSTANT
from fixtures.log_records import records_for
from fixtures.scheduler_scenario import Scenario, wait_until
from fixtures.shutdown import (
    STOP_TIMEOUT_SECONDS,
    FakeDrain,
    JournalClient,
    JournalSink,
    drained_payload,
    shutdown_logger,
)
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.runtime.lifecycle import (
    DRAINED_EVENT,
    EXIT_DRAINED,
    EXIT_FORCED,
    FORCED_EVENT,
    SINK_DROPPED_EVENT,
    ShutdownSignal,
    WorkerLifecycle,
    install_signal_handlers,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The module this file specifies, read by the atexit guard.
LIFECYCLE_MODULE = "src/openpic_worker/runtime/lifecycle.py"

#: The grace a driven shutdown gets. It is a float, so a deadline spec pays
#: milliseconds rather than the configured whole seconds; the boot passes
#: ``float(settings.shutdown_grace_seconds)``.
GRACE_SECONDS = 0.05

#: How long a scripted drain takes on the virtual clock, in seconds.
DRAIN_SECONDS = 2.5


def lifecycle_for(
    scenario: Scenario,
    *,
    sink: JournalSink,
    trigger: ShutdownSignal,
    clients: tuple[JournalClient, ...] = (),
    auxiliary: tuple[asyncio.Task[None], ...] = (),
) -> WorkerLifecycle:
    """Build the shutdown path around one scenario's real scheduler.

    Args:
        scenario: The scenario whose scheduler is the loop under test.
        sink: The journal sink the drained line and the flush are read from.
        trigger: The signal object the run drains on.
        clients: The closable clients the run must close.
        auxiliary: The long-running tasks the run must cancel and await.

    Returns:
        The wired shutdown path.

    """
    return WorkerLifecycle(
        drain=scenario.scheduler,
        trigger=trigger,
        auxiliary=auxiliary,
        sink=sink,
        clients=clients,
        grace_seconds=GRACE_SECONDS,
        clock=scenario.clock,
        logger=shutdown_logger(sink),
    )


class TestTheDrainedExit:
    """U1 — a signal stops claiming, drains what the loop holds and exits zero."""

    async def test_a_signal_stops_claiming_and_drains_every_held_item(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Three held items finish, the fourth is never claimed, and the run is 0."""
        scenario = Scenario(worker_environment, capacity=3, batch_max=10)
        envelopes = scenario.enqueue(4, kind=QueueKind.event_image)
        for envelope in envelopes[:3]:
            scenario.gate(envelope.id)
        sink = JournalSink([])
        trigger = ShutdownSignal(stop=scenario.stop)
        lifecycle = lifecycle_for(scenario, sink=sink, trigger=trigger)

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        assert await wait_until(lambda: scenario.in_flight == 3), (
            "the three gated items must be in flight before the signal arrives"
        )

        trigger.handle_signal()
        assert trigger.stop.is_set(), "the first signal sets the drain event"
        for envelope in envelopes[:3]:
            scenario.gate(envelope.id).set()

        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)
        drained = drained_payload(sink, DRAINED_EVENT)

        assert code == EXIT_DRAINED, (
            "a drained shutdown exits 0; conventions §7 fixes the code; "
            f"got {code} with {[record.event for record in sink.records]}"
        )
        assert scenario.handled == [envelope.id for envelope in envelopes[:3]], (
            f"every item the loop held at the signal must finish; got {scenario.handled}"
        )
        assert scenario.queue.waiting == 1, (
            "a worker that was told to stop must not claim the waiting payload; "
            f"{scenario.queue.waiting} payloads still wait, expected 1"
        )
        assert len(scenario.queue.acks) == 3, (
            f"every drained item retires its claim once; got {scenario.queue.acks}"
        )
        assert len(drained) == 1, f"the drain emits one info line; got {drained}"
        assert drained[0]["level"] == "info", f"the drained line is info; got {drained[0]}"
        assert drained[0]["count"] == 3, (
            f"the line carries how many items were drained; got {drained[0]}"
        )

    async def test_the_drained_line_carries_the_count_and_the_elapsed_milliseconds(
        self,
    ) -> None:
        """Two held items and a 2.5 s drain are ``count=2`` and ``durationMs=2500``."""
        clock = RecordingClock(FIXED_INSTANT)
        drain = FakeDrain(clock=clock, holds=2, advance_on_drain=DRAIN_SECONDS)
        sink = JournalSink([])
        trigger = ShutdownSignal()
        lifecycle = WorkerLifecycle(
            drain=drain,
            trigger=trigger,
            auxiliary=(),
            sink=sink,
            clients=(),
            grace_seconds=GRACE_SECONDS,
            clock=clock,
            logger=shutdown_logger(sink),
        )

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        await drain.entered.wait()
        drain.release()
        trigger.handle_signal()
        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)

        drained = drained_payload(sink, DRAINED_EVENT)
        assert code == EXIT_DRAINED
        assert len(drained) == 1, f"exactly one drained line; got {drained}"
        assert drained[0]["count"] == 2, f"two items drained; got {drained[0]}"
        assert drained[0]["durationMs"] == int(DRAIN_SECONDS * 1000), (
            "the line carries the elapsed milliseconds measured on the injected clock; "
            f"got {drained[0]}"
        )

    async def test_the_sink_is_flushed_and_every_client_closed_after_the_drain(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The drained line reaches the sink, then the flush, then every close."""
        scenario = Scenario(worker_environment)
        scenario.enqueue(1, kind=QueueKind.event_image)
        journal: list[str] = []
        sink = JournalSink(journal)
        trigger = ShutdownSignal(stop=scenario.stop)
        clients = (JournalClient("queue", journal), JournalClient("storage", journal))
        lifecycle = lifecycle_for(scenario, sink=sink, trigger=trigger, clients=clients)

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        assert await wait_until(lambda: scenario.handled != []), "the one item must finish"
        trigger.handle_signal()
        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)

        drained_at = journal.index(f"emit:{DRAINED_EVENT}")
        assert code == EXIT_DRAINED
        assert drained_at < journal.index("flush"), (
            "the drained line must reach the sink before the flush, or the last line is "
            f"lost; journal={journal}"
        )
        assert journal.index("flush") < journal.index("client:queue"), (
            f"every client is closed after the log flush; journal={journal}"
        )
        assert journal.index("flush") < journal.index("client:storage")
        assert sink.flushes == 1, f"the sink is flushed once; got {sink.flushes}"
        assert [client.closes for client in clients] == [1, 1], (
            f"every client is closed exactly once; got {[c.closes for c in clients]}"
        )


class TestTheForcedExit:
    """U2 — a second signal is the documented crash-only exit."""

    async def test_a_second_signal_exits_non_zero_with_one_forced_warning(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A hung item is abandoned at once: non-zero, one warn, no drained line."""
        scenario = Scenario(worker_environment, capacity=1, batch_max=10)
        envelopes = scenario.enqueue(1, kind=QueueKind.event_image)
        scenario.gate(envelopes[0].id)
        sink = JournalSink([])
        trigger = ShutdownSignal(stop=scenario.stop)
        lifecycle = lifecycle_for(scenario, sink=sink, trigger=trigger)

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        assert await wait_until(lambda: scenario.in_flight == 1), "the item must be in flight"

        trigger.handle_signal()
        trigger.handle_signal()
        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)

        forced = records_for(sink, FORCED_EVENT)
        assert code == EXIT_FORCED and code != 0, (
            f"a second signal exits immediately with a non-zero code (conventions §7); got {code}"
        )
        assert trigger.received == 2, f"both signals are counted; got {trigger.received}"
        assert len(forced) == 1, f"exactly one forced line; got {forced}"
        assert forced[0].level == "warn", f"the forced line is a warn; got {forced[0].level}"
        assert records_for(sink, DRAINED_EVENT) == [], (
            "a forced exit is not a drain, so no drained line may be written beside it"
        )
        assert scenario.cancelled.is_set(), "the hung item's task is cancelled at once"
        assert scenario.queue.acks == [], "a cancelled item never acknowledges its claim"
        assert scenario.handled == [], "a cancelled item writes nothing"


class TestTheDeadline:
    """U3 — past the grace the item is abandoned and the sweep owns it."""

    async def test_an_item_past_the_grace_is_abandoned_without_a_write(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The deadline cancels the item: no ack, no nack, no result write."""
        scenario = Scenario(worker_environment, capacity=1, batch_max=10)
        envelopes = scenario.enqueue(1, kind=QueueKind.event_image)
        scenario.gate(envelopes[0].id)
        sink = JournalSink([])
        trigger = ShutdownSignal(stop=scenario.stop)
        lifecycle = lifecycle_for(scenario, sink=sink, trigger=trigger)

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        assert await wait_until(lambda: scenario.in_flight == 1), "the item must be in flight"

        trigger.handle_signal()
        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)

        assert code == EXIT_DRAINED, (
            f"the deadline is still the documented shutdown, so the exit stays 0; got {code}"
        )

        # The write spy, after the deadline: an item the grace could not drain must
        # never revive. This is the assertion the card turns on, so it runs first.
        scenario.gate(envelopes[0].id).set()
        await asyncio.sleep(0)
        assert scenario.handled == [], (
            "no write may reach the item after the deadline; the item is abandoned and the "
            f"sweep owns it, but it wrote: {scenario.handled}"
        )

        assert scenario.cancelled.is_set(), (
            "an item that cannot be drained within the grace must be cancelled, not awaited"
        )
        assert scenario.queue.acks == [], "an abandoned item is never acknowledged"
        assert scenario.queue.nacks == [], (
            "an abandoned item is not handed back either: the lease expires and the sweep "
            f"owns it; got {scenario.queue.nacks}"
        )
        assert scenario.queue.waiting == 0, (
            "the claim stays held by nobody: the row's lease expires and the sweep re-queues it"
        )
        drained = drained_payload(sink, DRAINED_EVENT)
        assert [payload["count"] for payload in drained] == [0], (
            f"nothing was drained, so the line counts zero; got {drained}"
        )


class TestTheUnbreakableShutdown:
    """U8 — the shutdown path never raises out, even when its sink does."""

    async def test_a_failing_log_flush_is_a_warning_and_the_exit_stays_zero(self) -> None:
        """A broken flush is one warn ``logging.sink_dropped`` and a 0 exit."""
        clock = RecordingClock(FIXED_INSTANT)
        drain = FakeDrain(clock=clock)
        journal: list[str] = []
        sink = JournalSink(journal, flush_failure=OSError("the sink is gone"))
        trigger = ShutdownSignal()
        lifecycle = WorkerLifecycle(
            drain=drain,
            trigger=trigger,
            auxiliary=(),
            sink=sink,
            clients=(JournalClient("queue", journal),),
            grace_seconds=GRACE_SECONDS,
            clock=clock,
            logger=shutdown_logger(sink),
        )

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        await drain.entered.wait()
        trigger.handle_signal()
        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)

        dropped = records_for(sink, SINK_DROPPED_EVENT)
        assert code == EXIT_DRAINED, (
            f"a failed flush is a degraded sink, not a failed shutdown; got {code}"
        )
        assert len(dropped) == 1, f"exactly one sink_dropped line; got {dropped}"
        assert dropped[0].level == "warn", f"a dropped sink is a warn; got {dropped[0].level}"
        assert dropped[0].err is not None, "the line carries the err object of the failure"
        assert dropped[0].err["type"] == "OSError", (
            f"the err names the failure's type; got {dropped[0].err}"
        )
        assert "client:queue" in journal, "the clients are still closed after a failed flush"


class TestTheSignalIsInstalledFirst:
    """U9 — a signal that arrives before the first claim is not lost."""

    async def test_a_signal_delivered_before_the_first_claim_is_honoured(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A pre-run SIGTERM leaves the waiting payload unclaimed and exits 0."""
        scenario = Scenario(worker_environment, capacity=2, batch_max=10)
        scenario.enqueue(1, kind=QueueKind.event_image)
        sink = JournalSink([])
        trigger = ShutdownSignal(stop=scenario.stop)
        lifecycle = lifecycle_for(scenario, sink=sink, trigger=trigger)
        loop = asyncio.get_running_loop()
        sentinel: list[int] = []

        # A sentinel owns SIGTERM until the module installs its own handler, so a
        # lifecycle that never installs one fails this spec instead of the process.
        loop.add_signal_handler(signal.SIGTERM, sentinel.append, int(signal.SIGTERM))
        try:
            installed = install_signal_handlers(trigger)
            assert signal.SIGTERM in installed, (
                f"the process must handle SIGTERM; installed={installed}"
            )

            os.kill(os.getpid(), signal.SIGTERM)
            assert await wait_until(trigger.stop.is_set), (
                "the installed handler must set the drain event"
            )
            assert sentinel == [], (
                "the sentinel was still registered, so the module installed no handler"
            )

            code = await asyncio.wait_for(lifecycle.run(), timeout=STOP_TIMEOUT_SECONDS)
        finally:
            loop.remove_signal_handler(signal.SIGTERM)
            loop.remove_signal_handler(signal.SIGINT)

        assert code == EXIT_DRAINED
        assert scenario.queue.claims == [], (
            "a signal that arrived before the first claim must stop the loop from claiming; "
            f"it claimed on {scenario.queue.claims}"
        )
        assert drained_payload(sink, DRAINED_EVENT)[0]["count"] == 0, (
            "nothing was held, so the drain counts zero"
        )


class TestTheCleanupIsExplicit:
    """U10 — the loop is driven by an injected event, not an ``atexit`` hook."""

    async def test_setting_the_injected_event_ends_the_run_without_a_signal(self) -> None:
        """The injected event is the whole switch: no signal and no hook is needed."""
        clock = RecordingClock(FIXED_INSTANT)
        drain = FakeDrain(clock=clock, holds=1)
        sink = JournalSink([])
        stop = asyncio.Event()
        trigger = ShutdownSignal(stop=stop)
        lifecycle = WorkerLifecycle(
            drain=drain,
            trigger=trigger,
            auxiliary=(),
            sink=sink,
            clients=(),
            grace_seconds=GRACE_SECONDS,
            clock=clock,
            logger=shutdown_logger(sink),
        )

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        await drain.entered.wait()
        stop.set()
        drain.release()
        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)

        assert code == EXIT_DRAINED
        assert drain.writes == [0], "the injected event drained the held item"
        assert trigger.received == 0, "no signal was delivered, and none was needed"

    def test_the_shutdown_module_never_installs_an_atexit_hook(self, repo_root: Path) -> None:
        """An ``atexit`` hook cannot be tested, so the module may not use one."""
        path = repo_root / LIFECYCLE_MODULE
        assert path.is_file(), (
            f"{LIFECYCLE_MODULE} must exist: the shutdown path is explicit cleanup, "
            "never an atexit hook"
        )
        imported = {
            alias.name.split(".")[0]
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            for alias in getattr(node, "names", ())
        } | {
            (node.module or "").split(".")[0]
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.ImportFrom)
        }

        assert "atexit" not in imported, (
            "the shutdown path must be driven by the injected event so a spec can exercise "
            "it; an atexit hook runs where no test can see it"
        )


class TestEveryAuxiliaryTaskIsRetired:
    """U11 — the renewal, heartbeat and flush tasks are cancelled and awaited."""

    async def test_the_renewal_heartbeat_and_flush_tasks_all_end_before_the_return(
        self, worker_environment: dict[str, str]
    ) -> None:
        """No task outlives the shutdown, and each one ends cancelled."""
        scenario = Scenario(worker_environment)
        scenario.enqueue(1, kind=QueueKind.event_image)
        sink = JournalSink([])
        trigger = ShutdownSignal(stop=scenario.stop)
        gate = asyncio.Event()

        async def hold() -> None:
            """Wait forever, the way a renewal or heartbeat loop does."""
            await gate.wait()

        auxiliary = tuple(
            asyncio.create_task(hold(), name=name)
            for name in ("lease:item-1", "lease:item-2", "heartbeat", "log-flush")
        )
        lifecycle = lifecycle_for(scenario, sink=sink, trigger=trigger, auxiliary=auxiliary)

        run = asyncio.create_task(lifecycle.run(), name="lifecycle")
        assert await wait_until(lambda: scenario.handled != []), "the one item must finish"
        trigger.handle_signal()
        code = await asyncio.wait_for(run, timeout=STOP_TIMEOUT_SECONDS)

        assert code == EXIT_DRAINED
        assert [task.cancelled() for task in auxiliary] == [True] * len(auxiliary), (
            "every renewal, heartbeat and flush task must be cancelled, never left running; "
            f"got {[(task.get_name(), task.done(), task.cancelled()) for task in auxiliary]}"
        )
        assert all(task.done() for task in auxiliary), "and every one must be awaited"
        pending = [
            task.get_name()
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        assert pending == [], (
            "no task may outlive the shutdown, or asyncio reports a pending task at exit; "
            f"still pending: {pending}"
        )
