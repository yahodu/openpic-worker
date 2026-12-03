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
  racing a loop that never yields.

Neither double is a mock: both have behaviour, and neither records a call the
spec has to re-assert.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

__all__ = ["BlockingClock", "RecordingClock"]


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
