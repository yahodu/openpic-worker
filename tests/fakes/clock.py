"""The clocks a heartbeat spec drives by hand: no real waiting, no wall clock.

Contract: `docs/CONVENTIONS.md` §3 — time comes from an injected ``Clock`` and a
spec never sleeps for real. The production seam is
``openpic_worker.runtime.clock``; these are the two spec-side doubles it is
measured with:

- ``RecordingClock`` starts still and moves only when the spec moves it, so a
  cadence assertion compares against a literal delay list and a throughput window
  is opened by ``advance`` rather than by waiting;
- ``BlockingClock`` parks its caller inside ``sleep`` until the spec releases it,
  which is how a cancellation spec observes the loop while it waits instead of
  racing a loop that never yields;
- ``SteppingClock`` numbers every wait, so a spec can drive a renewal loop through
  interval after interval — ``wait_for_wait(2)`` then ``release(2)`` — instead of
  holding the loop at its first wait, which is all a single gate can do;
- ``YieldingClock`` records the delay, advances the virtual time and yields one
  event-loop turn, so a *loop* under test that backs off cannot starve the spec
  that drives it (a synchronous ``sleep`` would).

None of the doubles is a mock: each has behaviour, and none records a call the
spec has to re-assert.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["BlockingClock", "RecordingClock", "SteppingClock", "YieldingClock"]


class RecordingClock:
    """A clock whose instant and delay list only change when the spec changes them.

    ``now()`` repeats the current instant until ``advance`` moves it, so a spec
    that needs two readings a minute apart pays no wall-clock time. ``sleep``
    records the requested delay and moves the instant by exactly that delay,
    which is what makes a cadence assertion a literal comparison.
    """

    def __init__(self, start: datetime) -> None:
        """Build a clock parked at ``start``.

        Args:
            start: The aware instant every reading repeats until it is advanced.

        """
        self._start = start
        self._instant = start
        #: Every delay the code under test asked the clock to wait.
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        """Return the current virtual instant without moving it.

        Returns:
            The instant the spec last set.

        """
        return self._instant

    def monotonic(self) -> float:
        """Return the virtual seconds elapsed since the start instant.

        Returns:
            The elapsed seconds; it never moves backwards.

        """
        return (self._instant - self._start).total_seconds()

    async def sleep(self, seconds: float) -> None:
        """Record the delay and move the virtual instant forward by it.

        Args:
            seconds: The delay the caller asked for.

        """
        self.sleeps.append(seconds)
        self._instant += timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        """Move the virtual instant forward without recording a sleep.

        Args:
            seconds: How far to move; a negative value moves backwards.

        """
        self._instant += timedelta(seconds=seconds)

    def instant(self) -> datetime:
        """Return the current virtual instant, for an arithmetic assertion.

        Returns:
            The instant every ``now()`` currently yields.

        """
        return self._instant


class BlockingClock:
    """A clock whose ``sleep`` parks the caller until the spec releases it.

    The spec waits on ``entered`` to know the loop has reached its wait, so a
    cancellation test never has to poll or sleep. ``now`` and ``monotonic`` are
    constant, so nothing but the wait itself decides when the loop advances.
    """

    def __init__(self, start: datetime) -> None:
        """Build a clock parked at ``start`` with both gates closed.

        Args:
            start: The instant ``now`` returns; it must be aware.

        """
        self._instant = start
        #: Set when the code under test has entered ``sleep``.
        self.entered = asyncio.Event()
        #: Set by the spec to let ``sleep`` return.
        self.release = asyncio.Event()
        #: Every delay a caller asked to wait before the spec released it.
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        """Return the constant instant.

        Returns:
            The instant the clock was built with.

        """
        return self._instant

    def monotonic(self) -> float:
        """Return a constant monotonic reading.

        Returns:
            Zero, so a duration measured here is always zero.

        """
        return 0.0

    async def sleep(self, seconds: float) -> None:
        """Signal that the caller is waiting, then wait for the spec's release.

        Args:
            seconds: The delay the caller asked for.

        """
        self.sleeps.append(seconds)
        self.entered.set()
        await self.release.wait()


class YieldingClock:
    """A virtual clock whose ``sleep`` records the delay and yields one loop turn.

    ``RecordingClock`` returns from ``sleep`` synchronously, so a loop that backs
    off on it never gives the event loop a turn: the loop under test would starve
    the spec that drives it. This double keeps the virtual time (nothing waits for
    real) but suspends for one ``asyncio.sleep(0)``, which is what a real sleep
    does for every other task — so a spec observes a loop that backs off and still
    yields, and the recorded delays stay the literal list the loop asked for.
    """

    def __init__(self, start: datetime) -> None:
        """Build a clock parked at ``start`` with no delay recorded.

        Args:
            start: The aware instant ``now`` answers; it never moves on its own.

        """
        self._start = start
        self._instant = start
        #: Every delay the code under test asked the clock to wait.
        self.sleeps: list[float] = []
        #: Runs on every ``sleep``, so a spec can record the world at the wait.
        self.on_sleep: Callable[[], None] | None = None

    def now(self) -> datetime:
        """Return the current virtual instant.

        Returns:
            The instant the sleeps so far have advanced to.

        """
        return self._instant

    def monotonic(self) -> float:
        """Return the virtual seconds the recorded sleeps have advanced.

        Returns:
            The elapsed seconds since the start instant; it never moves backwards.

        """
        return (self._instant - self._start).total_seconds()

    async def sleep(self, seconds: float) -> None:
        """Record the delay, advance the virtual instant, then yield one turn.

        Args:
            seconds: The delay the caller asked for.

        """
        self.sleeps.append(seconds)
        self._instant += timedelta(seconds=seconds)
        if self.on_sleep is not None:
            self.on_sleep()
        await asyncio.sleep(0)


class SteppingClock:
    """A clock whose every ``sleep`` is its own gate, opened by interval number.

    ``BlockingClock`` holds a renewal loop at its *first* wait and nothing else, so
    a spec cannot see whether the loop renews again on the next interval: a loop
    that renews once and then only waits looks identical to a correct one at the
    moment the item stops. This double numbers the waits instead. ``wait_for_wait``
    returns once the loop has asked for a delay, ``release`` opens that delay, and
    ``sleeps`` is the ordered list of delays the loop asked for — so "renewed
    twice" is a measured property rather than a race with a real delay.

    ``now`` is constant and ``monotonic`` is zero: this double exists for cadence,
    and the lease *instant* comes from the handle's own clock.
    """

    def __init__(self, start: datetime) -> None:
        """Build a clock parked at ``start`` with no wait recorded.

        Args:
            start: The aware instant ``now`` answers; it never moves.

        """
        self._instant = start
        #: Every delay the loop asked for, in the order it asked.
        self.sleeps: list[float] = []
        self._gates: list[asyncio.Event] = []
        self._arrived = asyncio.Condition()

    def now(self) -> datetime:
        """Return the constant instant.

        Returns:
            The instant the clock was built with.

        """
        return self._instant

    def monotonic(self) -> float:
        """Return a constant monotonic reading.

        Returns:
            Zero, so this double never decides anything by elapsed time.

        """
        return 0.0

    async def sleep(self, seconds: float) -> None:
        """Record the delay, publish it, then park until this gate is opened.

        Args:
            seconds: The delay the caller asked for.

        """
        gate = asyncio.Event()
        async with self._arrived:
            self.sleeps.append(seconds)
            self._gates.append(gate)
            self._arrived.notify_all()
        await gate.wait()

    async def wait_for_wait(self, count: int) -> None:
        """Return once the caller has asked for at least ``count`` delays.

        Args:
            count: The 1-based number of the wait the spec is waiting for.

        """
        async with self._arrived:
            await self._arrived.wait_for(lambda: len(self.sleeps) >= count)

    def release(self, count: int) -> None:
        """Open the ``count``-th delay, so the caller resumes past it.

        Args:
            count: The 1-based number of the wait to open; it must have started.

        """
        self._gates[count - 1].set()
