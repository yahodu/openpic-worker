"""U11 and the shared back-off arithmetic — one seed replays one run.

Contract: `docs/CONVENTIONS.md` §3 — "time comes from an injected ``Clock`` and
randomness from an injected ``Random``/seeded jitter", so a failing batch is
replayable value for value — and §8, which rejects two implementations of one
arithmetic.

The modules under test do not all exist yet; this file is the specification they
are written against (conventions §2, RED).

``openpic_worker.runtime.retry.backoff_delay_seconds(policy, attempt, *, rng)``
    The public spelling of the delay ``retry()`` already computes privately: after
    attempt *n* it is ``base_delay_ms * multiplier ** (n - 1)`` plus one draw from
    the injected generator, ``rng.uniform(-jitter_ms, +jitter_ms)``, returned in
    seconds. It is the delay the scheduler's nack and idle back-off spend, so both
    stay bounded by the same two host knobs.

``openpic_worker.pipeline.scheduler.Scheduler``
    Two runs over the same fake broker, the same fixed clock and the same seeded
    generator produce the same claim sequence, the same recorded delays and the
    same nacks — which is only true if the loop reads the injected clock and
    generator instead of the wall clock and the process-global one. A run that
    recorded no delay at all cannot pass this: the recorded sequence must be
    non-empty, so a loop that awaited ``asyncio.sleep`` (invisible to the injected
    clock) fails the guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from fixtures.scheduler_scenario import (
    BACKOFF_SEED,
    RETRY_BASE_DELAY_MS,
    RETRY_JITTER_MS,
    Scenario,
    drive,
)
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.runtime.random import seeded_random
from openpic_worker.runtime.retry import RetryPolicy, backoff_delay_seconds

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.unit

#: The three empty claims the replay observes at the end of the run.
IDLE_OBSERVATIONS = 3

#: How many delays the jitter bound is measured over.
JITTER_DRAWS = 20


@dataclass(frozen=True, slots=True)
class Replay:
    """Everything one run recorded, in the order the loop produced it."""

    claims: tuple[tuple[str, int], ...]
    sleeps: tuple[float, ...]
    nacks: tuple[tuple[str, float], ...]
    handled: tuple[str, ...]
    crashed: tuple[str, ...]


async def replay(environ: Mapping[str, str]) -> Replay:
    """Run one scenario to the empty queue and return everything it recorded.

    Args:
        environ: The worker environment the ``Settings`` are validated from.

    Returns:
        The claim order, the delays, the nacks and the item verdicts of the run.

    """
    scenario = Scenario(environ, jitter_ms=RETRY_JITTER_MS)
    scenario.enqueue(2, kind=QueueKind.selfie)
    images = scenario.enqueue(2, kind=QueueKind.event_image)
    scenario.failures[images[1].id] = RuntimeError("the arm raised")

    await drive(
        scenario,
        lambda: len(scenario.clock.sleeps) >= IDLE_OBSERVATIONS,
        what="reached the empty queue three times",
    )
    return Replay(
        claims=tuple(scenario.queue.claims),
        sleeps=tuple(scenario.clock.sleeps),
        nacks=tuple(scenario.queue.nacks),
        handled=tuple(scenario.handled),
        crashed=tuple(scenario.crashed),
    )


class TestTheSharedBackoff:
    """The one arithmetic the nack delay and the idle delay both spend."""

    @pytest.mark.parametrize(
        ("attempt", "expected"),
        [(1, 0.25), (2, 0.5), (3, 1.0)],
        ids=["first", "doubled", "quadrupled"],
    )
    def test_the_delay_is_the_exponential_base_when_no_jitter_is_configured(
        self, attempt: int, expected: float
    ) -> None:
        """With no jitter the delay is exactly ``base * multiplier ** (n - 1)``."""
        policy = RetryPolicy(max_attempts=5, base_delay_ms=RETRY_BASE_DELAY_MS, jitter_ms=0)

        delay = backoff_delay_seconds(policy, attempt, rng=seeded_random(BACKOFF_SEED))

        assert delay == pytest.approx(expected)

    def test_the_growth_uses_the_policy_multiplier(self) -> None:
        """The multiplier is the policy's field, never a second literal in the helper."""
        policy = RetryPolicy(max_attempts=5, base_delay_ms=100, multiplier=3.0, jitter_ms=0)

        delay = backoff_delay_seconds(policy, 2, rng=seeded_random(BACKOFF_SEED))

        assert delay == pytest.approx(0.3)

    def test_the_jitter_stays_within_the_configured_bound(self) -> None:
        """Every draw stays inside ``base ± jitter``, so a delay is never negative."""
        policy = RetryPolicy(
            max_attempts=5,
            base_delay_ms=RETRY_BASE_DELAY_MS,
            jitter_ms=RETRY_JITTER_MS,
        )
        generator = seeded_random(BACKOFF_SEED)

        draws = [backoff_delay_seconds(policy, 1, rng=generator) for _ in range(JITTER_DRAWS)]

        lower = (RETRY_BASE_DELAY_MS - RETRY_JITTER_MS) / 1000
        upper = (RETRY_BASE_DELAY_MS + RETRY_JITTER_MS) / 1000
        assert all(lower <= draw <= upper for draw in draws), (
            f"every delay must stay within {lower}-{upper}s; got {draws}"
        )
        assert len(set(draws)) > 1, "the jitter must actually be drawn, not fixed"

    def test_the_same_seed_replays_the_same_delays(self) -> None:
        """Two generators built from one seed produce one delay sequence."""
        policy = RetryPolicy(
            max_attempts=5,
            base_delay_ms=RETRY_BASE_DELAY_MS,
            jitter_ms=RETRY_JITTER_MS,
        )
        first = seeded_random(BACKOFF_SEED)
        second = seeded_random(BACKOFF_SEED)

        left = [backoff_delay_seconds(policy, attempt, rng=first) for attempt in (1, 2, 3)]
        right = [backoff_delay_seconds(policy, attempt, rng=second) for attempt in (1, 2, 3)]

        assert left == right


class TestDeterminism:
    """U11 — one seed replays one claim and back-off sequence."""

    async def test_two_runs_over_the_same_fake_queue_replay_the_same_sequence(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Two runs record identical claims, delays, nacks and verdicts."""
        first = await replay(worker_environment)
        second = await replay(worker_environment)

        assert first.claims == second.claims, (
            "the same fake broker must produce the same claim sequence; got "
            f"{first.claims} and {second.claims}"
        )
        assert first.sleeps, (
            "the run must record its delays on the injected clock; it recorded none, so the "
            "loop is not reading the clock seam"
        )
        assert first.sleeps == second.sleeps, (
            "the same seed must replay the same back-off sequence; got "
            f"{first.sleeps} and {second.sleeps}"
        )
        assert first.nacks == second.nacks, (
            f"the same seed must replay the same nacks; got {first.nacks} and {second.nacks}"
        )
        assert first.handled == second.handled
        assert first.crashed == second.crashed
