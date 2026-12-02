"""U5 — time and randomness come from the harness seams, never from the wall clock.

Contract: `docs/CONVENTIONS.md` §3 — "**Determinism.** No ``sleep`` for
synchronisation, no wall-clock assertions, no ordering assumptions that the
contract does not state. Time comes from an injected ``Clock``; randomness from an
injected ``Random``/seeded jitter."

The seams are importable from the fixtures package itself
(``tests/fixtures/determinism.py``, re-exported by ``tests/fixtures/__init__.py``)
and their sequences are documented, not observed:

- ``fixed_clock(start, step=timedelta(milliseconds=1))`` returns a clock whose
  ``now()`` yields ``start``, then ``start + step``, then ``start + 2*step``;
  ``advance(delta)`` moves the cursor without consuming a step. A naive ``start``
  or a non-positive ``step`` is a ``ValueError``, because a clock without a zone
  cannot be compared with the contract's timezone-aware UTC instants.
- ``seeded_random(seed)`` returns a ``random.Random`` seeded from ``seed``, so two
  calls with the same seed give the same stream, no call draws from the global
  generator, and a draw leaves ``random.getstate()`` untouched — reading the state
  is not a draw, so a spec may assert it.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest
from fixtures import FixedClock, fixed_clock, seeded_random

pytestmark = pytest.mark.unit

#: A fixed instant: the pins never read the wall clock (conventions §3).
START = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)

#: The default step the harness documents for ``fixed_clock``.
DEFAULT_STEP = timedelta(milliseconds=1)

#: How many values a stream comparison takes before it counts as a sequence.
STREAM_LENGTH = 5


class TestFixedClock:
    """U5 — the fixed clock yields a documented, repeatable sequence."""

    def test_the_clock_yields_the_start_then_one_step_per_read(self) -> None:
        """``now()`` must advance by exactly the documented step per call."""
        clock = fixed_clock(START)

        readings = [clock.now() for _ in range(3)]

        assert readings == [START, START + DEFAULT_STEP, START + DEFAULT_STEP * 2], (
            "fixed_clock(start).now() must yield start, start + 1 ms, start + 2 ms "
            f"(conventions §3), got {readings}"
        )

    def test_the_documented_step_is_overridable(self) -> None:
        """A caller that needs a coarser step must be able to state it."""
        clock = fixed_clock(START, step=timedelta(seconds=1))

        assert [clock.now() for _ in range(2)] == [START, START + timedelta(seconds=1)]

    def test_advancing_moves_the_cursor(self) -> None:
        """``advance`` must move the next reading forward by exactly the delta."""
        clock = fixed_clock(START)

        clock.advance(timedelta(minutes=5))

        readings = [clock.now(), clock.now()]

        assert readings == [
            START + timedelta(minutes=5),
            START + timedelta(minutes=5, milliseconds=1),
        ], (
            "advance(delta) must move the cursor by delta and leave the documented step "
            f"intact, got {readings}"
        )

    def test_the_clock_rejects_a_naive_start(self) -> None:
        """A zone-less instant cannot be compared with the contract's UTC instants."""
        naive = datetime.fromisoformat("2026-03-01T12:00:00")

        with pytest.raises(ValueError) as refused:
            fixed_clock(naive)

        assert "tzinfo" in str(refused.value) or "aware" in str(refused.value), (
            "a naive start must be refused with a message naming the missing timezone, "
            f"got {str(refused.value)!r}"
        )

    def test_the_clock_rejects_a_non_positive_step(self) -> None:
        """A clock that never advances hides an ordering bug instead of failing it."""
        with pytest.raises(ValueError):
            fixed_clock(START, step=timedelta(0))

    def test_two_clocks_do_not_share_a_cursor(self) -> None:
        """Each call must build an independent clock, so no test leaks into another."""
        first = fixed_clock(START)
        second = fixed_clock(START)

        first.now()
        first.now()

        assert second.now() == START, (
            "two fixed_clock() calls must not share a cursor; the second clock's first "
            "reading must still be start"
        )

    def test_advancing_by_a_negative_delta_is_refused(self) -> None:
        """A clock never travels backwards, so the contract refuses it."""
        clock = fixed_clock(START)
        clock.now()

        with pytest.raises(ValueError):
            clock.advance(timedelta(seconds=-1))


class TestSeededRandom:
    """U5 — the same seed repeats the stream; a different seed does not."""

    def test_the_same_seed_repeats_the_stream(self) -> None:
        """Two runs with one seed must be identical, value for value."""
        first = [seeded_random(7).random() for _ in range(STREAM_LENGTH)]
        second = [seeded_random(7).random() for _ in range(STREAM_LENGTH)]

        assert first == second, f"seed 7 must repeat its stream, got {first} then {second}"

    def test_a_single_generator_repeats_the_stream(self) -> None:
        """The stream must be a property of the seed, not of one call per value."""
        generator = seeded_random(7)

        stream = [generator.random() for _ in range(STREAM_LENGTH)]

        replay_generator = seeded_random(7)
        replay = [replay_generator.random() for _ in range(STREAM_LENGTH)]

        assert stream == replay, (
            f"one generator drawn {STREAM_LENGTH} times must equal a fresh generator of the "
            f"same seed drawn {STREAM_LENGTH} times, got {stream} and {replay}"
        )

    def test_a_different_seed_diverges(self) -> None:
        """A seed that changes must change the stream, or the seam is a constant."""
        seven = [seeded_random(7).random() for _ in range(STREAM_LENGTH)]
        eight = [seeded_random(8).random() for _ in range(STREAM_LENGTH)]

        assert seven != eight, f"seeds 7 and 8 must produce different streams, both gave {seven}"

    def test_the_stream_stays_inside_the_unit_interval(self) -> None:
        """``random()`` is documented on ``[0, 1)``, and the seam must not rescale it."""
        generator = seeded_random(11)

        values = [generator.random() for _ in range(64)]

        assert all(0.0 <= value < 1.0 for value in values), (
            f"seeded_random().random() must stay on [0, 1), got {values}"
        )

    def test_the_global_generator_is_not_reseeded(self) -> None:
        """A private seeded generator must not re-seed or draw from the global one.

        The global state is read through ``random.getstate()``, which draws no value
        and reads no clock, because a direct ``random.random()`` in a spec is itself a
        U6 violation. The state comparison is the discriminating half: an
        implementation that calls ``random.seed(seed)`` and returns the module — the
        regression this pin names — re-seeds identically on both sides of a stream
        comparison and would pass it.
        """
        state_before = random.getstate()

        seeded_random(7).random()

        assert random.getstate() == state_before, (
            "seeded_random() must draw from a private generator: re-seeding the process "
            "globals changes random.getstate(), and with it every test's own stream"
        )

        global_stream = [seeded_random(4242).random() for _ in range(STREAM_LENGTH)]

        seeded_random(7).random()

        after = [seeded_random(4242).random() for _ in range(STREAM_LENGTH)]

        assert global_stream == after, (
            "building a generator for one seed must not re-seed any other stream, "
            f"seed 4242 gave {global_stream} before and {after} after"
        )

    def test_the_package_exports_the_clock_type(self) -> None:
        """A spec must be able to annotate what ``fixed_clock`` returns."""
        assert isinstance(fixed_clock(START), FixedClock), (
            "the fixtures package must export the FixedClock that fixed_clock() returns, "
            "so a spec can annotate the seam"
        )
