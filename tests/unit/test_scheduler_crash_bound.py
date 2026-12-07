"""U13 — a handler that always raises must not be re-claimed without a bound.

Contract: `docs/CONVENTIONS.md` §8 ("bounded concurrency, cancellation honoured,
nothing swallowed") and §6.2 (a poison message that is dead-lettered is one
`warn`, not an `error` stream), `docs/API Contract.md` §10.4 (the payload is a
pointer, and a nack makes it "claimable again") and §11.1 **Q2a** (the
`match_incremental` kind has no report kind, so the terminal outcome of a crashed
incremental item is the worker's own to record).

The defect this pins is measured, not supposed. One `match_incremental` item
whose handler raised — its `$vectorSearch` the compose `mongo:7` refuses —
produced 151 `pipeline.item.failed` records and 151 re-claims in 121.58 s on the
compose journey, with no dead-letter and no report, because
``Scheduler._fail`` nacked with the back-off attempt pinned at ``1`` and never
compared the item's attempt count with the live ``platformSettings.maxAttempts``.
At the time of that measurement nothing in ``src/`` read the `Envelope.attempt`
field.

What a retry boundary needs, and what this module fixes:

- the live configuration's ``maxAttempts`` is the ceiling the loop honours;
- the item is returned to the broker exactly ``maxAttempts`` times, and after
  that it is not in the queue any more, however many further ticks the loop
  makes — a count that stops at the ceiling is the property, and a count that
  grows with the ticks is the defect;
- the abandonment is recorded once, at ``warn``, naming the item, its kind and
  the ceiling, instead of the unbounded per-crash stream. ``attempt`` on that
  line names the ceiling, mirroring ``runtime.retry.exhausted``
  (``tests/unit/test_retry.py``): the attempt count at which the budget is spent.

Two harness decisions make the measurement honest. The broker is
``fakes.redelivering_queue.RedeliveringQueue``: a nack re-pushes the payload it
held with ``attempt`` one higher, which is what both shipped adapters do
(ADR-0028), so the envelope comes back with one delivery spent. When these pins
were written the loop also kept a count of its own, and that count advanced in
step with the envelope, so no verdict here can tell the two carriers apart: they
pin that the retry stops, not which object holds the total. ADR-0028 made the
envelope the only carrier and deleted ``Scheduler._attempts``, which these
verdicts cannot observe, so the deletion stands as a review obligation. The
handler is the scenario's scripted failure, so the loop is the object under test
and the arm is not in the way.

The pin drives the in-process scheduler harness the scheduler specs already use
(``fixtures.scheduler_scenario``) rather than the compose stack: the defect is in
the loop's decision, no ``$vectorSearch`` is involved, and the integration
layer's autouse fixture truncates the single ``openpic`` database.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fakes.redelivering_queue import RedeliveringQueue
from fixtures.log_records import records_for
from fixtures.scheduler_scenario import Scenario, finish, start, wait_until
from openpic_worker.contracts.envelope import QueueEnvelope, QueueKind

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable

pytestmark = pytest.mark.unit

#: The one line an abandoned item emits.
ABANDONED_EVENT = "pipeline.item.abandoned"

#: The item every case poisons: the kind measured on the journey, and the one
#: kind with no report kind (docs/CONVENTIONS.md §11.1 Q2a).
POISON_KIND = QueueKind.match_incremental

#: The ceilings the arithmetic is pinned at: the smallest legal budget, and one
#: where the stop is several deliveries away from the first crash.
CEILINGS = [1, 3]

#: How many further claims the loop must make before "it stopped" is believed:
#: a loop that is merely between two claims is not a loop that dropped the item.
TICKS_AFTER_ABANDONMENT = 5

#: What the poisoned handler always raises.
CRASH = RuntimeError("the arm raised past its own verdict")


def poison(worker_environment: dict[str, str], max_attempts: int) -> tuple[Scenario, QueueEnvelope]:
    """Build one driven scheduler holding one item whose handler always raises.

    Args:
        worker_environment: The valid worker environment the settings come from.
        max_attempts: The ceiling the live configuration carries.

    Returns:
        The scenario and the one envelope it holds, already bound to ``CRASH``.

    """
    scenario = Scenario(
        worker_environment,
        queue=RedeliveringQueue(),
        capacity=1,
        batch_max=1,
        max_attempts=max_attempts,
    )
    envelope = scenario.enqueue(1, kind=POISON_KIND)[0]
    scenario.failures[envelope.id] = CRASH
    return scenario, envelope


async def observe(
    scenario: Scenario,
    task: asyncio.Task[None],
    predicate: Callable[[], bool],
    what: str,
) -> None:
    """Wait for ``predicate``; if it never holds, stop the loop and fail with ``what``.

    The failure is formatted with the loop's live counters, so a RED names the
    deliveries and the returns it actually saw instead of the zeroes that a
    message formatted before the wait would carry.

    Args:
        scenario: The scenario whose loop is running.
        task: The loop's task.
        predicate: The condition the loop must reach.
        what: The clause the failure names.

    """
    if await wait_until(predicate):
        return
    await finish(scenario, task)
    pytest.fail(
        f"{what}; deliveries={len(scenario.started)}, nacks={scenario.queue.nacks}, "
        f"claims={len(scenario.queue.claims)}"
    )


class TestTheAttemptCeiling:
    """U13 — the loop returns a crashed item for the ceiling, then drops it."""

    @pytest.mark.parametrize("max_attempts", CEILINGS)
    async def test_a_poison_item_is_not_handed_back_after_the_ceiling(
        self, worker_environment: dict[str, str], max_attempts: int
    ) -> None:
        """The nack count stops at ``maxAttempts`` and the queue keeps nothing."""
        scenario, _ = poison(worker_environment, max_attempts)

        task = start(scenario)
        await observe(
            scenario,
            task,
            lambda: len(scenario.started) > max_attempts,
            "a crashed item is returned to the broker for the ceiling and then claimed once "
            "more to be abandoned",
        )

        # Let the loop run past the abandonment: without this window a loop that
        # has simply not re-claimed the item yet is indistinguishable from one
        # that dropped it.
        claims_seen = len(scenario.queue.claims)
        await observe(
            scenario,
            task,
            lambda: len(scenario.queue.claims) >= claims_seen + TICKS_AFTER_ABANDONMENT,
            "the loop must keep claiming after an item is abandoned, so the drop is observable",
        )
        await finish(scenario, task)

        assert len(scenario.started) == max_attempts + 1, (
            "a poison item is delivered once per return plus the abandoning delivery, and no "
            f"more; a ceiling of {max_attempts} produced {len(scenario.started)} deliveries"
        )
        assert len(scenario.queue.nacks) == max_attempts, (
            "a crashed item is handed back exactly `maxAttempts` times, never once per tick; "
            f"a ceiling of {max_attempts} produced {scenario.queue.nacks}"
        )
        assert scenario.queue.waiting == 0, (
            "an abandoned item must not be waiting on the broker any more; "
            f"waiting={scenario.queue.waiting}"
        )
        assert len(scenario.queue.acks) == 1, (
            "an abandoned claim is retired once, so the broker stops holding a claim that will "
            f"never be returned; acks={scenario.queue.acks}"
        )
        assert scenario.metrics.in_flight == 0, (
            "an abandoned item must free its slot, or the heartbeat reports work that can never "
            f"finish; in_flight={scenario.metrics.in_flight}"
        )

    @pytest.mark.parametrize("max_attempts", CEILINGS)
    async def test_the_abandonment_is_recorded_once_with_the_kind_and_the_ceiling(
        self, worker_environment: dict[str, str], max_attempts: int
    ) -> None:
        """One ``warn`` names the item, its kind and the ceiling it reached."""
        scenario, envelope = poison(worker_environment, max_attempts)

        task = start(scenario)
        await observe(
            scenario,
            task,
            lambda: len(scenario.started) > max_attempts,
            "the abandonment cannot be recorded before the ceiling is spent",
        )
        await finish(scenario, task)

        abandoned = records_for(scenario.sink, ABANDONED_EVENT)

        assert len(abandoned) == 1, (
            "a spent attempt budget is one line, not one per tick; got "
            f"{[record.event for record in abandoned]}"
        )
        record = abandoned[0]
        assert record.level == "warn", (
            "a dead-lettered poison item is degraded-but-continuing (conventions §6.2), "
            f"not error; got {record.level}"
        )
        assert record.item_id == envelope.id, (
            f"the line names the item it abandoned; got {record.item_id!r}"
        )
        assert record.kind == POISON_KIND.value, (
            f"the line names the work kind it abandoned; got {record.kind!r}"
        )
        assert (record.tenant_id, record.event_id) == (envelope.tenant_id, envelope.event_id), (
            "an item-scoped line names the envelope its own work item came from; got "
            f"({record.tenant_id!r}, {record.event_id!r})"
        )
        assert record.attempt == max_attempts, (
            "the line names the ceiling the budget was spent against, as "
            "`runtime.retry.exhausted` does; "
            f"got attempt={record.attempt!r} for a ceiling of {max_attempts}"
        )
