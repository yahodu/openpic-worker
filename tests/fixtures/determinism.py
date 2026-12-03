"""The time and randomness seams a spec must use instead of the wall clock.

Contract: `docs/CONVENTIONS.md` §3 — "Time comes from an injected `Clock`;
randomness from an injected `Random`/seeded jitter."

`fixed_clock` is the clock a spec injects: every `now()` yields the next instant
of a documented sequence, so an assertion compares against a literal instead of
`datetime.now()`. `seeded_random` is the generator a spec injects: a private
`random.Random` instance, so a draw never touches the process-global generator
and one failing seed is replayable.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

#: The default step between two `FixedClock.now()` readings.
DEFAULT_STEP = timedelta(milliseconds=1)


class FixedClock:
    """A clock that yields a documented, strictly increasing instant sequence.

    The clock is created by :func:`fixed_clock`; it starts at an aware instant
    and adds one step per read, so two runs with the same start agree value for
    value.
    """

    def __init__(self, start: datetime, step: timedelta = DEFAULT_STEP) -> None:
        """Build a clock positioned at `start`.

        Args:
            start: The first instant the clock yields; it must be timezone-aware.
            step: The delta added after each read; it must be positive.

        Raises:
            ValueError: If `start` is naive or `step` is not positive.

        """
        if start.tzinfo is None or start.utcoffset() is None:
            message = (
                "fixed_clock needs a timezone-aware start: the contract's instants carry a "
                f"tzinfo, got the naive {start!r}"
            )
            raise ValueError(message)

        if step <= timedelta(0):
            message = f"fixed_clock needs a positive step, got {step!r}"
            raise ValueError(message)

        self._cursor = start
        self._step = step

    def now(self) -> datetime:
        """Return the next instant and move the cursor one step forward.

        Returns:
            The current cursor, before the step is added.

        """
        instant = self._cursor
        self._cursor += self._step
        return instant

    def advance(self, delta: timedelta) -> None:
        """Move the cursor forward without consuming a reading.

        Args:
            delta: How far to move; it must not be negative.

        Raises:
            ValueError: If `delta` would move the clock backwards.

        """
        if delta < timedelta(0):
            message = f"a fixed clock never moves backwards, got {delta!r}"
            raise ValueError(message)

        self._cursor += delta


def fixed_clock(start: datetime, step: timedelta = DEFAULT_STEP) -> FixedClock:
    """Build a clock that yields `start`, then one step per read.

    Args:
        start: The timezone-aware instant the first `now()` returns.
        step: The delta added after each read.

    Returns:
        An independent clock; two calls never share a cursor.

    """
    return FixedClock(start, step)


def seeded_random(seed: int) -> random.Random:
    """Build a private generator seeded from `seed`.

    Args:
        seed: The seed that fixes the stream.

    Returns:
        A fresh `random.Random`, so the same seed replays the same values and the
        process-global generator is left untouched.

    """
    return random.Random(seed)
