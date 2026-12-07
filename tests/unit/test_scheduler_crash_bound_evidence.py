"""U14 — the evidence a poisoned item leaves behind: the delay, the offset, the crash.

Contract: `docs/CONVENTIONS.md` §6.2 (a dead-lettered poison message is one
`warn`, not an `error` stream), §6.3 (the field dictionary: `attempt` names the
attempt and `err` is the optional object `{type, code, message}`), §8 (a bound
that is honoured and nothing swallowed), and `docs/API Contract.md` §10.4 (the
payload is a pointer; a nack makes it claimable again, and both shipped adapters
re-push the payload they held, unchanged).

The crash bound itself is pinned in ``test_scheduler_crash_bound``. This module
pins the three facts a crashed item's record has to carry, and why each one is
observable to an operator:

- **P1 the nack delay grows with the attempt.** The loop hands the item back
  with ``base * 2 ** (attempt - 1)`` plus one seeded jitter draw, so three
  returns of a ceiling-3 item sit in widening bands and each is larger than the
  one before. A constant delay is the defect: it re-drives a poison item into
  the same overloaded dependency at the same rate forever. Pinned as the
  property (bands and order), never as the three floats a seed happens to
  produce.
- **P2 the envelope's own `attempt` offsets the budget.** The loop counts from
  the larger of its own delivery count and the `attempt` the envelope carries,
  so a sweep-re-enqueued item does not get a fresh budget. An item that arrives
  at the ceiling is abandoned on its first crash; one that arrives one below it
  gets exactly one return. Both are measured here because a re-enqueued item is
  the one case a per-process counter cannot distinguish.
- **P3 (RED) the abandonment line carries the crash that ended the item.** The
  abandoning delivery's exception is recorded nowhere today:
  ``pipeline.item.abandoned`` carries the item, its kind, its envelope and the
  ceiling, but no ``err``. So the ``(maxAttempts + 1)``-th crash — the only
  crash that ends the item — is the only crash with no reason on the record,
  while ``runtime.retry.exhausted`` carries ``attempt`` and ``code`` for exactly
  this reason. ``err`` on a ``warn`` line is already the contract's shape:
  ``src/openpic_worker/runtime/lifecycle.py`` (a failed sink flush) and
  ``src/openpic_worker/adapters/inference/onnx.py`` (a failed session release)
  both log one.

The harness is the one the crash bound already drives:
``fixtures.scheduler_scenario`` over ``fakes.redelivering_queue`` — the broker
double that re-pushes the payload it held, so the envelope comes back
byte-identical (``attempt`` included) and P2's offset is the loop's arithmetic
rather than the broker's. Neither helper is changed: P1 and P2 read the queue
and the envelope the scenario already exposes, and P3 reads the sink the
scenario already binds. No new fake, no new marker and no new layout, so this
module needs no ADR.

P3 is the only pin in this module that fails on today's trunk. P1 and P2 are
characterization pins: they pass by construction and exist so a later refactor
cannot drop the growth or the offset without reddening a spec.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from factories import build_queue_envelope
from fakes.redelivering_queue import RedeliveringQueue
from fixtures.log_records import records_for
from fixtures.scheduler_scenario import (
    EVENT_ID,
    RETRY_BASE_DELAY_MS,
    RETRY_JITTER_MS,
    SELFIE_QUEUE,
    TENANT_ID,
    TRACE_ID,
    Scenario,
    drive,
)
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.runtime.errors import safe_message

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: The one line an abandoned item emits.
ABANDONED_EVENT = "pipeline.item.abandoned"

#: The kind every case poisons: the one kind with no report kind, so the
#: worker's own record is the only outcome it has (docs/CONVENTIONS.md §11.1 Q2a).
POISON_KIND = QueueKind.match_incremental

#: The ceiling the delay growth is pinned at: three returns, each in its own band.
CEILING = 3

#: The attempts a ceiling-3 item is returned on, in return order.
RETURN_ATTEMPTS = [1, 2, 3]

#: What the poisoned handler always raises.
CRASH = RuntimeError("the arm raised past its own verdict")


def bare_scenario(worker_environment: dict[str, str]) -> Scenario:
    """Build one driven scheduler with the redelivering broker and no payload.

    Args:
        worker_environment: The valid worker environment the settings come from.

    Returns:
        The scenario, empty and ready for the payload the case builds.

    """
    return Scenario(
        worker_environment,
        queue=RedeliveringQueue(),
        capacity=1,
        batch_max=1,
        max_attempts=CEILING,
    )


def poison(worker_environment: dict[str, str]) -> tuple[Scenario, QueueEnvelope]:
    """Build one driven scheduler holding one ceiling-3 item whose handler raises.

    Args:
        worker_environment: The valid worker environment the settings come from.

    Returns:
        The scenario and the envelope it holds, already bound to ``CRASH``.

    """
    scenario = bare_scenario(worker_environment)
    envelope = scenario.enqueue(1, kind=POISON_KIND)[0]
    scenario.failures[envelope.id] = CRASH
    return scenario, envelope


def enqueue_at_attempt(scenario: Scenario, attempt: int) -> QueueEnvelope:
    """Enqueue one poison envelope that arrives with a prior ``attempt`` count.

    ``Scenario.enqueue`` stamps ``attempt=0`` as the control plane does on a
    fresh enqueue; a sweep re-enqueue carries the item's spent budget instead,
    so this builds the envelope and hands it to the scenario's broker directly.

    Args:
        scenario: The scenario whose broker takes the payload.
        attempt: The ``Envelope.attempt`` the payload arrives with.

    Returns:
        The enqueued envelope, already bound to ``CRASH``.

    """
    envelope = build_queue_envelope(
        kind=POISON_KIND,
        id=f"6704ab{attempt:018d}",
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        trace_id=TRACE_ID,
        attempt=attempt,
    )
    scenario.queue.enqueue(envelope, SELFIE_QUEUE)
    scenario.failures[envelope.id] = CRASH
    return envelope


async def run_to_abandonment(scenario: Scenario) -> None:
    """Drive the loop until it records the abandonment, then stop it.

    The abandonment follows the last crash of the item, so every earlier return
    the item paid is already recorded when this returns.

    Args:
        scenario: The scenario whose loop is driven.

    """
    await drive(
        scenario,
        lambda: bool(records_for(scenario.sink, ABANDONED_EVENT)),
        what="abandon a poisoned item",
    )


def the_abandonment(scenario: Scenario) -> LogRecord:
    """Return the one ``pipeline.item.abandoned`` record the run emitted.

    Args:
        scenario: The scenario whose sink is read.

    Returns:
        The abandonment record.

    """
    abandoned = records_for(scenario.sink, ABANDONED_EVENT)
    assert len(abandoned) == 1, (
        f"a spent attempt budget is one line; got {[record.event for record in abandoned]}"
    )
    return abandoned[0]


class TestTheNackDelayGrows:
    """P1 — each return of a poison item waits longer than the one before."""

    @pytest.mark.parametrize("attempt", RETURN_ATTEMPTS)
    async def test_the_nack_delay_sits_in_its_exponential_band(
        self, worker_environment: dict[str, str], attempt: int
    ) -> None:
        """The return after attempt *n* waits the base doubled n-1 times, plus jitter."""
        scenario, _ = poison(worker_environment)

        await run_to_abandonment(scenario)

        delays = [delay for _, delay in scenario.queue.nacks]
        assert len(delays) == len(RETURN_ATTEMPTS), (
            "a ceiling-3 item is returned once per attempt before it is abandoned; got "
            f"{scenario.queue.nacks}"
        )
        base = RETRY_BASE_DELAY_MS * 2 ** (attempt - 1) / 1000
        jitter = RETRY_JITTER_MS / 1000
        assert base - jitter <= delays[attempt - 1] <= base + jitter, (
            f"the return after attempt {attempt} waits {base}s plus one seeded jitter draw "
            f"of at most {jitter}s, not a constant; got {delays[attempt - 1]}s "
            f"(all returns: {delays})"
        )

    async def test_each_nack_delay_is_larger_than_the_one_before(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A retry that waits the same time every time never sheds the overload."""
        scenario, _ = poison(worker_environment)

        await run_to_abandonment(scenario)

        delays = [delay for _, delay in scenario.queue.nacks]
        assert len(delays) == len(RETURN_ATTEMPTS), (
            f"a ceiling-3 item is returned three times before it is abandoned; got {delays}"
        )
        assert delays[0] < delays[1] < delays[2], (
            "each return of a crashed item must wait longer than the one before, or the "
            f"back-off is a constant; got {delays}"
        )


class TestTheEnvelopeAttemptOffsetsTheBudget:
    """P2 — the budget is spent from the ``attempt`` the envelope already carries."""

    async def test_an_item_that_arrives_at_the_ceiling_is_abandoned_on_its_first_crash(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A sweep re-enqueued item must not get a fresh budget of retries."""
        scenario = bare_scenario(worker_environment)
        enqueue_at_attempt(scenario, CEILING)

        await run_to_abandonment(scenario)

        assert len(scenario.started) == 1, (
            "an item that arrives with its budget already spent is delivered once, not "
            f"maxAttempts more; deliveries={scenario.started}"
        )
        assert scenario.queue.nacks == [], (
            "an item that arrives with its budget already spent must not be returned; "
            f"nacks={scenario.queue.nacks}"
        )
        assert len(scenario.queue.acks) == 1, (
            f"the abandoned claim is retired once; acks={scenario.queue.acks}"
        )
        assert [record.attempt for record in records_for(scenario.sink, ABANDONED_EVENT)] == [
            CEILING
        ], "the abandonment names the ceiling the arrived budget reached"

    async def test_an_item_that_arrives_one_below_the_ceiling_gets_exactly_one_return(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The delivery count continues from ``Envelope.attempt``, not from zero."""
        scenario = bare_scenario(worker_environment)
        enqueue_at_attempt(scenario, CEILING - 1)

        await run_to_abandonment(scenario)

        assert len(scenario.started) == 2, (
            "an item that arrives one attempt below the ceiling is delivered once more "
            f"before it is abandoned; deliveries={scenario.started}"
        )
        assert len(scenario.queue.nacks) == 1, (
            "such an item is returned exactly once, not ``maxAttempts`` times; "
            f"nacks={scenario.queue.nacks}"
        )
        assert len(scenario.queue.acks) == 1, (
            f"the abandoned claim is retired once; acks={scenario.queue.acks}"
        )


class TestTheAbandonmentCarriesTheTerminalCrash:
    """P3 — the crash that ends the item is named on the line that ends it."""

    async def test_the_abandonment_names_the_crash_type(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Without ``err.type`` the record cannot say what killed the item."""
        scenario, _ = poison(worker_environment)

        await run_to_abandonment(scenario)

        record = the_abandonment(scenario)
        err = record.err
        assert err is not None, (
            "the abandonment must carry the crash that ended the item, as "
            "`runtime.retry.exhausted` carries its code; got no err on the record"
        )
        assert err["type"] == type(CRASH).__name__, (
            f"the abandonment names the raised error's type; got {err['type']!r}"
        )

    async def test_the_abandonment_names_the_taxonomy_code(
        self, worker_environment: dict[str, str]
    ) -> None:
        """``err.code`` is the same ``internal_error`` the crash line carries."""
        scenario, _ = poison(worker_environment)

        await run_to_abandonment(scenario)

        record = the_abandonment(scenario)
        err = record.err
        assert err is not None, (
            "the abandonment must carry the crash that ended the item; got no err on the record"
        )
        assert err["code"] == "internal_error", (
            "an unclassified crash is the retryable `internal_error` of conventions §8.1, "
            f"the same code `pipeline.item.failed` carries; got {err['code']!r}"
        )

    async def test_the_abandonment_carries_the_crash_message(
        self, worker_environment: dict[str, str]
    ) -> None:
        """``err.message`` is the raised error's ``safe_message``, redacted by the port."""
        scenario, _ = poison(worker_environment)

        await run_to_abandonment(scenario)

        record = the_abandonment(scenario)
        err = record.err
        assert err is not None, (
            "the abandonment must carry the crash that ended the item; got no err on the record"
        )
        assert err["message"] == safe_message(CRASH), (
            "the abandonment names the crash's safe message, so the operator can read the "
            f"reason on the line that retires the item; got {err['message']!r}"
        )
