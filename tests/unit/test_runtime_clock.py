"""U1 and U2 — the clock seam every scheduling decision is measured against.

Contract: `docs/CONVENTIONS.md` §3 — "Time comes from an injected ``Clock``" —
and §7, which makes every lease instant, retry delay and duration measurement a
read of that clock.

``Clock`` is a runtime-checkable protocol with three members: ``now()`` (an aware
UTC instant), ``monotonic()`` (seconds, for durations) and an awaitable
``sleep(seconds)``. Two implementations satisfy it:

- ``system_clock()`` reads the wall clock and ``time.monotonic()`` and awaits
  ``asyncio.sleep``; it is the only production implementation.
- ``fixed_clock(start, step_ms)`` yields a documented sequence of virtual
  instants and advances its own cursor instead of waiting, so a spec that asserts
  a lease expiry or a backoff delay completes without a real sleep. It records
  every requested delay in ``sleeps``, which is how the retry specs judge the
  backoff without reading the wall clock.

The shipped modules are scanned for direct wall-clock reads and timed sleeps by
``tests/unit/test_harness_ast_guards.py``, which exempts exactly this module: a
second place that reads the clock, or that waits, is a build failure.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from openpic_worker.runtime.clock import Clock, fixed_clock, system_clock

pytestmark = pytest.mark.unit

#: The instant every fixed-clock spec starts from: aware, UTC and away from a
#: boundary a rounding error could move.
START = datetime(2026, 12, 3, 9, 0, 0, tzinfo=UTC)

#: The step the arithmetic specs use, so a millisecond is visible in the value.
STEP_MS = 250


class TestTheClockProtocol:
    """U1 — both clocks satisfy the one protocol, and the protocol discriminates."""

    def test_the_system_clock_satisfies_the_protocol(self) -> None:
        """The production clock must be usable wherever the protocol is declared."""
        assert isinstance(system_clock(), Clock)

    def test_the_fixed_clock_satisfies_the_protocol(self) -> None:
        """The clock a spec injects must satisfy the same protocol as production."""
        assert isinstance(fixed_clock(START), Clock)

    def test_an_object_without_all_three_seams_is_not_a_clock(self) -> None:
        """A protocol an almost-clock satisfies would not be a contract.

        The probe implements ``now()`` and nothing else; a protocol that reported
        it as a ``Clock`` would let a module call ``monotonic()`` at runtime.
        """

        class PartialClock:
            """A clock-shaped object with only the wall-clock member."""

            def now(self) -> datetime:
                """Return a fixed instant.

                Returns:
                    The spec's start instant.

                """
                return START

        assert not isinstance(PartialClock(), Clock)

    def test_the_system_clock_reads_an_aware_utc_instant(self) -> None:
        """A lease instant must carry an offset or a comparison is meaningless."""
        clock = system_clock()

        instant = clock.now()

        assert instant.tzinfo is not None
        assert instant.utcoffset() == timedelta(0), (
            f"the system clock must read UTC, got the offset {instant.utcoffset()!r}"
        )

    def test_the_system_clock_measures_monotonic_seconds(self) -> None:
        """A duration measured from the wall clock goes backwards when it is corrected."""
        clock = system_clock()

        first = clock.monotonic()
        second = clock.monotonic()

        assert isinstance(first, float)
        assert second >= first, f"monotonic() moved backwards: {first!r} then {second!r}"

    async def test_the_system_clock_sleep_is_awaitable(self) -> None:
        """``sleep`` is the one delay surface the scheduler and the retry share."""
        clock = system_clock()

        assert await clock.sleep(0.0) is None


class TestTheFixedClock:
    """U2 — the fixed clock's sequence is documented, so an instant can be pinned."""

    def test_each_now_advances_by_the_documented_step(self) -> None:
        """Three reads must yield the start, then one step, then two steps."""
        clock = fixed_clock(START, step_ms=STEP_MS)

        instants = [clock.now() for _ in range(3)]

        assert instants == [
            START,
            START + timedelta(milliseconds=STEP_MS),
            START + timedelta(milliseconds=2 * STEP_MS),
        ], f"the fixed clock's sequence changed: {instants!r}"

    def test_the_default_step_is_one_millisecond(self) -> None:
        """A spec that omits the step still gets a strictly increasing clock."""
        clock = fixed_clock(START)

        assert clock.now() == START
        assert clock.now() == START + timedelta(milliseconds=1)

    def test_monotonic_measures_the_elapsed_virtual_seconds(self) -> None:
        """A duration the scheduler measures must agree with the instants it read."""
        clock = fixed_clock(START, step_ms=STEP_MS)

        assert clock.monotonic() == 0.0

        clock.now()

        assert clock.monotonic() == pytest.approx(STEP_MS / 1000), (
            f"one read of a 250 ms clock must be 0.25 elapsed seconds, got {clock.monotonic()!r}"
        )

    async def test_a_sleep_advances_the_virtual_clock_without_waiting(self) -> None:
        """A backoff must be observable as virtual time, not as a real delay."""
        clock = fixed_clock(START, step_ms=1000)

        await clock.sleep(5.0)

        assert clock.monotonic() == pytest.approx(5.0)
        assert clock.sleeps == [5.0], f"the requested delay must be recorded, got {clock.sleeps!r}"
        assert clock.now() == START + timedelta(seconds=5), (
            "the instant after the sleep must be the start plus the requested delay"
        )

    async def test_a_lease_expiry_is_reachable_without_real_waiting(self) -> None:
        """The lease arithmetic a scheduler writes must be expressible with no wait."""
        clock = fixed_clock(START)
        lease_expires_at = clock.now() + timedelta(minutes=5)

        await clock.sleep(5 * 60)

        assert clock.now() >= lease_expires_at, (
            "five virtual minutes must reach a five-minute lease expiry"
        )

    def test_two_clocks_never_share_a_cursor(self) -> None:
        """A second clock that resumed the first clock's cursor would not be independent."""
        first = fixed_clock(START)
        second = fixed_clock(START)

        first.now()

        assert second.now() == START

    @pytest.mark.parametrize("step_ms", [0, -1], ids=["zero", "negative"])
    def test_a_non_positive_step_is_refused(self, step_ms: int) -> None:
        """A clock that never moves would hang a spec that waits for a later instant.

        Args:
            step_ms: The step the clock is asked to use.

        """
        with pytest.raises(ValueError):
            fixed_clock(START, step_ms=step_ms)

    def test_a_naive_start_is_refused(self) -> None:
        """A naive start would let a lease comparison raise at the first read."""
        with pytest.raises(ValueError):
            fixed_clock(START.replace(tzinfo=None))
