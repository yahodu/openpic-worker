"""A clock that parks only the lease cadence, so a supervised renewal waits.

Contract: `docs/CONVENTIONS.md` §3 — time comes from an injected ``Clock`` and a
spec never waits for real. The existing doubles in ``fakes/clock.py`` serve one
purpose each: ``RecordingClock`` never yields (a supervised loop that awaits it
spins without returning to the event loop), and ``BlockingClock`` parks *every*
delay (so the retry backoff would park too, and the item could never finish).

The ``event_image`` arm holds two waits at once: the lease cadence, which must
stay parked for the whole item, and the retry backoff, which must return so the
attempt count is observable. ``CadenceClock`` tells them apart by the delay the
caller asked for — the cadence is ``lease_minutes * 60 / 3``, computed by
``LeaseGuard`` from the same configuration — and parks only that one. It is a
fake with behaviour, not a call log: it decides when a wait returns.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

__all__ = ["CadenceClock"]

#: How close two float delays must be to be the same wait, in seconds.
_TOLERANCE = 1e-9


class CadenceClock:
    """Records every delay, parks the lease cadence and releases the backoff."""

    def __init__(self, start: datetime, *, cadence_seconds: float) -> None:
        """Bind the constant instant and the delay that parks.

        Args:
            start: The aware instant ``now()`` answers; it never moves.
            cadence_seconds: The lease renewal interval the guard will ask for.

        """
        self._instant = start
        self._cadence = cadence_seconds
        self._elapsed = timedelta(0)
        #: Every delay a caller asked for, in the order it asked.
        self.sleeps: list[float] = []
        #: Set when the cadence wait has parked a caller.
        self.entered = asyncio.Event()
        #: Set by a spec to let the cadence wait return; unset, it never does.
        self.release = asyncio.Event()

    def now(self) -> datetime:
        """Return the constant instant.

        Returns:
            The instant the clock was built with.

        """
        return self._instant

    def monotonic(self) -> float:
        """Return the virtual seconds elapsed since the start instant.

        Returns:
            The seconds every backoff delay has advanced the virtual clock by.

        """
        return self._elapsed.total_seconds()

    async def sleep(self, seconds: float) -> None:
        """Record the delay and either park on it or advance the virtual clock.

        Args:
            seconds: The delay the caller asked for. The lease cadence parks; a
                shorter backoff records the delay and advances instead.

        """
        self.sleeps.append(seconds)
        if abs(seconds - self._cadence) <= _TOLERANCE:
            self.entered.set()
            await self.release.wait()
            return
        self._elapsed += timedelta(seconds=seconds)

    def backoff_seconds(self) -> list[float]:
        """Return every delay except the parked lease cadence.

        Returns:
            The retry delays the item's stages asked for, in order, so an
            escalation assertion is a literal list rather than a filter in a spec.

        """
        return [delay for delay in self.sleeps if abs(delay - self._cadence) > _TOLERANCE]
