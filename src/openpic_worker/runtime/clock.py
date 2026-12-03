"""The clock seam every lease instant, backoff delay and duration reads.

Contract: `docs/CONVENTIONS.md` §3 — time comes from an injected ``Clock`` — and
§7, which makes every lease instant, retry delay and duration measurement a
read of that clock.

``Clock`` is a runtime-checkable protocol with three members: ``now()`` (an aware
UTC instant), ``monotonic()`` (seconds, for durations) and an awaitable
``sleep(seconds)``. ``system_clock()`` is the production implementation;
``fixed_clock(start, step_ms)`` is the test implementation, which advances its
own cursor instead of waiting.

This is the only module in ``src/`` that reads the wall clock or awaits
``asyncio.sleep``; ``tests/unit/test_harness_ast_guards.py`` exempts it by its
exact path, so a second module that does so is a build failure.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

__all__ = ["Clock", "FixedClock", "SystemClock", "fixed_clock", "system_clock"]


@runtime_checkable
class Clock(Protocol):
    """The three seams a scheduling decision is allowed to read."""

    def now(self) -> datetime:
        """Return the current instant as an aware UTC datetime.

        Returns:
            The current instant; a fixed clock advances its cursor per read.

        """
        ...

    def monotonic(self) -> float:
        """Return the elapsed seconds of a monotonic source.

        Returns:
            Seconds that never move backwards, for measuring a duration.

        """
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait for ``seconds`` of this clock's time.

        Cancellation propagates: the coroutine never absorbs ``CancelledError``,
        so a cancelled delay stops the caller instead of continuing it.

        Args:
            seconds: The delay; a fixed clock records it and advances instead.

        """
        ...


class SystemClock:
    """The production clock: the wall clock, ``time.monotonic`` and a real sleep."""

    def now(self) -> datetime:
        """Return the current instant as an aware UTC datetime.

        Returns:
            The system's UTC instant, with a zero offset.

        """
        return datetime.now(UTC)

    def monotonic(self) -> float:
        """Return ``time.monotonic``'s seconds.

        Returns:
            Seconds that never move backwards, so a duration stays positive.

        """
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        """Wait ``seconds`` on the event loop; cancellation propagates unchanged.

        Args:
            seconds: The real delay to await.

        """
        await asyncio.sleep(seconds)


class FixedClock:
    """A virtual clock with a documented, strictly increasing instant sequence.

    The deterministic contract: ``now()`` returns the cursor and then adds the
    step, so three reads yield ``start``, ``start + step`` and
    ``start + 2 * step``; ``monotonic()`` reports the cursor's elapsed seconds
    from ``start`` without advancing it; ``sleep(seconds)`` records the request
    in ``sleeps`` and advances the cursor by exactly that amount, so a spec that
    asserts a lease expiry never waits. Two clocks never share a cursor.
    """

    def __init__(self, start: datetime, step_ms: int = 1) -> None:
        """Build a clock positioned at ``start``.

        Args:
            start: The first instant ``now()`` returns; it must be aware.
            step_ms: The milliseconds added after each ``now()`` read.

        Raises:
            ValueError: When ``start`` is naive or ``step_ms`` is not positive.

        """
        if start.tzinfo is None or start.utcoffset() is None:
            message = f"fixed_clock needs an aware start, got the naive {start!r}"
            raise ValueError(message)
        if step_ms <= 0:
            message = f"fixed_clock needs a positive step, got {step_ms}ms"
            raise ValueError(message)
        self._start = start
        self._step = timedelta(milliseconds=step_ms)
        self._elapsed = timedelta(0)
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        """Return the cursor's instant and advance one step.

        Returns:
            The cursor before the step; never a wall-clock read.

        """
        instant = self._start + self._elapsed
        self._elapsed += self._step
        return instant

    def monotonic(self) -> float:
        """Return the virtual seconds elapsed since ``start``, without advancing.

        Returns:
            The cursor's elapsed seconds.

        """
        return self._elapsed.total_seconds()

    async def sleep(self, seconds: float) -> None:
        """Record the delay and advance the cursor instead of waiting.

        The coroutine never awaits, so it never observes a cancellation; a
        cancelled caller still stops at its next real await.

        Args:
            seconds: The delay to record and add to the virtual time.

        """
        self.sleeps.append(seconds)
        self._elapsed += timedelta(seconds=seconds)


def system_clock() -> Clock:
    """Return the production clock.

    Determinism contract: none — it reads the wall clock, so a spec must inject
    ``fixed_clock`` instead. Cancellation propagates through its sleep.

    Returns:
        A ``SystemClock``, which satisfies ``Clock``.

    """
    return SystemClock()


def fixed_clock(start: datetime, step_ms: int = 1) -> FixedClock:
    """Return a virtual clock seeded with ``start`` and a documented step.

    Determinism contract: every read yields the next instant of a fixed
    sequence, so the same start replays the same instants value for value.
    Cancellation: its sleep never waits, so it never observes one.

    Args:
        start: The aware instant the first ``now()`` returns.
        step_ms: The milliseconds added after each read.

    Returns:
        An independent clock; two calls never share a cursor.

    Raises:
        ValueError: When ``start`` is naive or ``step_ms`` is not positive.

    """
    return FixedClock(start, step_ms)
