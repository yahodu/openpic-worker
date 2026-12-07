"""The scripted shutdown run: the loop it stops, the sink journal and the clients.

Contract: `docs/CONVENTIONS.md` §7 — "**Disposability.** SIGTERM → stop claiming →
drain → flush → exit 0 within the grace period. Crash-only: a second signal exits
immediately." — and §6.1, which makes a remote sink never lose the local line.

Three doubles, each with behaviour rather than recorded calls:

- ``FakeDrain`` is the loop the shutdown path stops. It satisfies the drain
  surface (``state.in_flight`` and ``await run(*, stop)``) and it holds a
  configured number of items until the spec releases its gate, so "drained" and
  "abandoned" are both reachable without a real scheduler. Its ``run`` records
  whether the stop event was already set when it was entered, which is how a spec
  proves no claim preceded the signal. It advances the injected clock by the
  configured amount when it finishes draining, which makes the drained line's
  ``durationMs`` an exact literal instead of a race with the wall clock.
- ``JournalSink`` is the recording sink plus one ordered journal shared with the
  clients, so the *order* of the drained line, the flush and the closes is one
  list a spec reads. It can fail its flush with a scripted error, which is the
  degraded sink the shutdown path must survive.
- ``JournalClient`` is one closable client that writes its own close order into
  the same journal.

Nothing here reads the wall clock or awaits a timed sleep: a spec drives every
step.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger

from fixtures.api_values import TRACE_ID, WORKER_ID

if TYPE_CHECKING:
    from fakes.clock import RecordingClock
    from openpic_worker.logging.port import LogRecord

__all__ = [
    "STOP_TIMEOUT_SECONDS",
    "FakeDrain",
    "Held",
    "JournalClient",
    "JournalSink",
    "drained_payload",
    "shutdown_logger",
]

#: How long a driven shutdown may take once it was asked to stop. It bounds a
#: hang; a correct run returns in a few event-loop turns.
STOP_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class Held:
    """The one reading the shutdown path takes from the loop it stops."""

    in_flight: int


class FakeDrain:
    """A drainable loop that holds one gated item per configured hold.

    ``release`` lets every held item finish, ``writes`` records the items that
    finished (the write spy: a cancelled item appends nothing), and
    ``stop_seen_at_entry`` is whether the stop event was already set when ``run``
    was entered, which is how "the handlers were installed before the first
    claim" is measured.
    """

    def __init__(
        self,
        *,
        clock: RecordingClock,
        holds: int = 0,
        advance_on_drain: float = 0.0,
    ) -> None:
        """Build a loop that holds ``holds`` items until its gate opens.

        Args:
            clock: The virtual clock the drained delay is advanced on.
            holds: How many items the loop holds when it starts.
            advance_on_drain: How many seconds the drain takes, on the clock.

        """
        self.state = Held(in_flight=holds)
        self._clock = clock
        self._holds = holds
        self._advance_on_drain = advance_on_drain
        #: Whether the stop event was set before the loop was entered.
        self.stop_seen_at_entry = False
        #: The ids of the items that finished; a cancelled item never lands here.
        self.writes: list[int] = []
        #: Set once ``run`` has started and every held item exists.
        self.entered = asyncio.Event()
        #: Opened by the spec to let the held items finish.
        self.released = asyncio.Event()
        self._items: list[asyncio.Task[None]] = []

    async def run(self, *, stop: asyncio.Event) -> None:
        """Hold the configured items, then drain them once ``stop`` is set.

        Args:
            stop: The injected shutdown event the loop is driven by.

        """
        self.stop_seen_at_entry = stop.is_set()
        self.entered.set()
        for index in range(self._holds):
            self._items.append(asyncio.create_task(self._hold(index), name=f"held:{index}"))
        await stop.wait()
        await asyncio.gather(*self._items)
        self._clock.advance(self._advance_on_drain)
        self.state = Held(in_flight=0)

    async def _hold(self, index: int) -> None:
        """Finish one held item when the spec releases it, or never.

        Args:
            index: The item's ordinal, recorded when it finishes.

        """
        await self.released.wait()
        self.state = Held(in_flight=self.state.in_flight - 1)
        self.writes.append(index)

    def release(self) -> None:
        """Let every held item finish."""
        self.released.set()


class JournalSink(MemorySink):
    """A recording sink that journals its flush and close beside the records."""

    def __init__(self, journal: list[str], *, flush_failure: BaseException | None = None) -> None:
        """Bind the journal and the failure the flush raises.

        Args:
            journal: The list every record, flush and close is appended to, in
                the order it happened.
            flush_failure: The error the flush raises instead of returning;
                ``None`` for a healthy sink.

        """
        super().__init__()
        self.journal = journal
        self.flushes = 0
        self.closes = 0
        self._flush_failure = flush_failure

    @override
    def emit(self, record: LogRecord) -> None:
        """Record the line and journal it at the moment it was emitted.

        Args:
            record: The checked record the port built.

        """
        super().emit(record)
        self.journal.append(f"emit:{record.event}")

    @override
    def flush(self) -> None:
        """Journal the flush, then fail when a failure was scripted.

        Raises:
            BaseException: The scripted flush failure, unchanged.

        """
        self.flushes += 1
        self.journal.append("flush")
        if self._flush_failure is not None:
            raise self._flush_failure

    @override
    def close(self) -> None:
        """Journal the close."""
        self.closes += 1
        self.journal.append("sink:close")


class JournalClient:
    """A closable client that journals when its ``aclose`` ran."""

    def __init__(self, name: str, journal: list[str]) -> None:
        """Bind the client's name and the journal it writes to.

        Args:
            name: The client's label in the journal, e.g. ``"queue"``.
            journal: The shared order list.

        """
        self.name = name
        self.journal = journal
        self.closes = 0

    async def aclose(self) -> None:
        """Journal this client's close."""
        self.closes += 1
        self.journal.append(f"client:{self.name}")


def shutdown_logger(sink: MemorySink) -> Logger:
    """Return the port the shutdown path logs through, over ``sink``.

    Args:
        sink: The sink the port writes to.

    Returns:
        A logger carrying the process context conventions §6.3 requires.

    """
    return Logger(sink, "trace", {"traceId": TRACE_ID, "workerId": WORKER_ID})


def drained_payload(sink: MemorySink, event: str) -> list[dict[str, object]]:
    """Return every record of ``event`` as its serialised field dictionary.

    The extra fields a line carries (``count``, ``durationMs``) live outside the
    ``LogRecord`` schema, so a spec reads the serialised form rather than the
    typed attribute.

    Args:
        sink: The recording sink the port wrote to.
        event: The dotted event name to select.

    Returns:
        One mapping per matching record, in emission order.

    """
    return [record.model_dump(mode="json") for record in sink.records if record.event == event]
