"""The queue port's conformance suite: one four-method contract, every adapter.

Contract: `docs/API Contract.md` §10.4 — "Queue-swap surface (schema §28):
implement ``enqueue(envelope, queueKey)``, ``claim(queueKey, n) → envelope[]``,
``ack(messageId)``, ``nack(messageId, delaySeconds)``. Nothing else in the system
references the broker." — and `docs/CONVENTIONS.md` §7, which puts a backing
service behind a port selected by the environment, so swapping Upstash for SQS
touches one adapter.

The suite is the deliverable that makes the swap safe. It drives an adapter only
through those four methods and the two facts the caller needs (``provider`` and
the broker handle), so a new broker is proven by adding one harness to a
consumer module and writing no new spec. The specs live in this module because
they must run **unchanged** against every adapter: the hermetic module collects
them over the memory adapter and the Upstash adapter behind the REST fake, and
the integration module collects the same class over the real REST shim.

What the harness must supply, and nothing else:

- an empty queue, so a spec never inherits another's payload;
- ``provider`` — the value a caller stamps into ``processing.queueRef.provider``;
- ``aclose`` — a draining close, so no spec leaves a client open.

The observable contract every adapter satisfies:

- ``enqueue`` returns the queue depth after the push, so the same call answers
  ``1`` then ``2`` and a depth probe costs no extra round trip;
- ``claim`` returns the payloads oldest first, at most the requested count, and
  an empty tuple — never an error — when there is nothing to claim;
- ``claim`` never returns the same payload twice, never reads a key it was not
  asked for, and never returns a payload whose envelope is not the one enqueued
  — the one exception being the ``attempt`` a nack spends;
- ``ack`` retires the claim, so the payload never comes back;
- ``nack`` makes the payload claimable again *behind* everything already
  enqueued, which is the retry that does not starve a waiting consumer — and it
  spends exactly one delivery, so the payload comes back with ``attempt`` one
  higher and its other nine fields untouched (ADR-0028: the envelope is the one
  carrier of an item's delivery budget);
- ``ack`` and ``nack`` of a handle the adapter does not hold are no-ops, because
  a redelivered batch may be retired twice;
- two adapters in one process mint distinct handles for their own claims, and a
  handle one adapter minted is a no-op on another — it retires no claim that
  adapter holds and re-pushes nothing — so a handle names exactly one adapter's
  claim.

A poison payload is deliberately outside this suite: only a wire adapter can
receive one, so it is specified against the Upstash adapter's own module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from factories.envelope import build_queue_envelope
from openpic_worker.ports.queue import ClaimedMessage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.ports.queue import QueuePort

__all__ = [
    "HIGH_KEY",
    "NORMAL_KEY",
    "QueueHarness",
    "QueuePortConformance",
    "envelope",
    "respent",
]

#: The queue a high-priority message drains from (contract §10.4).
HIGH_KEY = "q:selfie"

#: The queue a normal-priority message drains from (contract §10.4).
NORMAL_KEY = "q:image"

#: The two provider names `Settings.queue_provider` allows.
PROVIDERS = frozenset({"upstash", "memory"})


def envelope(index: int = 0, *, attempt: int = 0) -> QueueEnvelope:
    """Return a deterministic, distinguishable envelope.

    The seed makes the value replayable and the overrides make two envelopes
    distinguishable, so an ordering assertion can name the exact payload.

    Args:
        index: The envelope's position in the batch; it selects the id.
        attempt: The deliveries already spent when this payload arrives, as a
            sweep re-enqueue carries them (ADR-0028).

    Returns:
        A validated ``QueueEnvelope`` carrying a unique ``id`` and ``traceId``.

    """
    return build_queue_envelope(
        seed=index,
        id=f"{index + 1:024x}",
        trace_id=f"trace-{index:08x}",
        attempt=attempt,
    )


def respent(item: QueueEnvelope) -> QueueEnvelope:
    """Return the envelope a nack must put back: one delivery spent, nothing else moved.

    Args:
        item: The envelope that was enqueued and then nacked.

    Returns:
        The same ten-field pointer with ``attempt`` one higher.

    """
    return item.model_copy(update={"attempt": item.attempt + 1})


@dataclass(frozen=True)
class QueueHarness:
    """One adapter, its provider name and its draining close, in the suite's terms."""

    queue: QueuePort
    provider: str
    aclose: Callable[[], Awaitable[None]]

    async def __aenter__(self) -> QueueHarness:
        """Return the built harness, so a spec opens it with ``async with``.

        Returns:
            This harness.

        """
        return self

    async def __aexit__(self, *_exception: object) -> None:
        """Drain the adapter's client, so no spec leaves one open.

        Args:
            *_exception: The exception triplet pytest passes; unused.

        """
        await self.aclose()


class QueuePortConformance:
    """The four-method contract every queue adapter satisfies, driven by a harness."""

    async def test_enqueue_reports_the_depth_after_the_push(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """The integer the broker reports is the queue depth the caller can log."""
        async with build() as harness:
            first = await harness.queue.enqueue(envelope(0), HIGH_KEY)
            second = await harness.queue.enqueue(envelope(1), HIGH_KEY)

        assert (first, second) == (1, 2)

    async def test_claim_returns_the_payloads_in_enqueue_order(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """A batch pushed in order is claimed oldest first: the queue is FIFO."""
        items = [envelope(index) for index in range(3)]

        async with build() as harness:
            for item in items:
                await harness.queue.enqueue(item, HIGH_KEY)
            claimed = await harness.queue.claim(HIGH_KEY, 3)

        assert [message.envelope for message in claimed] == items

    async def test_claim_honours_the_requested_count_and_leaves_the_rest(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """One claim takes at most its count; the remainder stays claimable."""
        items = [envelope(index) for index in range(3)]

        async with build() as harness:
            for item in items:
                await harness.queue.enqueue(item, HIGH_KEY)
            first = await harness.queue.claim(HIGH_KEY, 2)
            rest = await harness.queue.claim(HIGH_KEY, 5)
            exhausted = await harness.queue.claim(HIGH_KEY, 1)

        assert [message.envelope for message in first] == items[:2]
        assert [message.envelope for message in rest] == items[2:]
        assert exhausted == ()

    async def test_an_empty_queue_claims_nothing(self, build: Callable[[], QueueHarness]) -> None:
        """An empty queue is an empty claim, never an error (contract §10.4)."""
        async with build() as harness:
            claimed = await harness.queue.claim(NORMAL_KEY, 3)

        assert claimed == ()

    async def test_ack_retires_the_claimed_payload(self, build: Callable[[], QueueHarness]) -> None:
        """An acked payload is finished work and never comes back."""
        item = envelope(0)

        async with build() as harness:
            await harness.queue.enqueue(item, HIGH_KEY)
            claimed = await harness.queue.claim(HIGH_KEY, 1)
            await harness.queue.ack(claimed[0].message_id)
            again = await harness.queue.claim(HIGH_KEY, 1)

        assert again == ()

    async def test_nack_makes_the_payload_claimable_again_behind_what_was_enqueued(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """A nacked payload goes behind the backlog, so a waiting item still drains first."""
        first, second, third = envelope(0), envelope(1), envelope(2)

        async with build() as harness:
            await harness.queue.enqueue(first, HIGH_KEY)
            await harness.queue.enqueue(second, HIGH_KEY)
            claimed = await harness.queue.claim(HIGH_KEY, 1)
            await harness.queue.enqueue(third, HIGH_KEY)
            await harness.queue.nack(claimed[0].message_id)
            rest = await harness.queue.claim(HIGH_KEY, 3)

        assert [message.envelope for message in rest] == [second, third, respent(first)]

    async def test_a_nack_spends_exactly_one_delivery(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """The re-push costs one delivery: ``attempt`` moves, the pointer is otherwise identical."""
        spent = 2
        item = envelope(0, attempt=spent)
        backlog = envelope(1)

        async with build() as harness:
            await harness.queue.enqueue(item, HIGH_KEY)
            await harness.queue.enqueue(backlog, HIGH_KEY)
            claimed = await harness.queue.claim(HIGH_KEY, 1)
            await harness.queue.nack(claimed[0].message_id)
            after = await harness.queue.claim(HIGH_KEY, 2)

        order = [message.envelope.id for message in after]
        assert order == [backlog.id, item.id], (
            "a nack keeps the payload behind the backlog, so the retry is claimed after "
            f"everything already enqueued; got {order}"
        )
        replayed = after[1].envelope
        assert replayed.attempt == spent + 1, (
            "a nack spends exactly one delivery, so the payload comes back with `attempt` one "
            f"higher than the {spent} it was enqueued with; got attempt={replayed.attempt}"
        )
        enqueued_fields = item.model_dump(exclude={"attempt"})
        replayed_fields = replayed.model_dump(exclude={"attempt"})
        changed = {
            name: (enqueued_fields[name], replayed_fields[name])
            for name in enqueued_fields
            if enqueued_fields[name] != replayed_fields[name]
        }
        assert replayed_fields == enqueued_fields, (
            "a nack moves `attempt` and nothing else: the other nine pointer fields are the "
            f"ones enqueued; changed {changed}"
        )

    async def test_ack_of_an_unknown_handle_is_a_no_op(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """A retired batch may be acked twice, so an unknown handle is not an error."""
        item = envelope(0)

        async with build() as harness:
            await harness.queue.enqueue(item, HIGH_KEY)
            await harness.queue.ack("no-such-broker-handle")
            claimed = await harness.queue.claim(HIGH_KEY, 1)

        assert [message.envelope for message in claimed] == [item]

    async def test_nack_of_an_unknown_handle_is_a_no_op(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """Nacking a handle the adapter does not hold must not re-push anything."""
        item = envelope(0)

        async with build() as harness:
            await harness.queue.enqueue(item, HIGH_KEY)
            await harness.queue.nack("no-such-broker-handle")
            claimed = await harness.queue.claim(HIGH_KEY, 1)
            after = await harness.queue.claim(HIGH_KEY, 1)

        assert [message.envelope for message in claimed] == [item]
        assert after == ()

    async def test_two_claims_never_return_the_same_payload(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """A claimed payload is out of the queue until it is nacked."""
        first, second = envelope(0), envelope(1)

        async with build() as harness:
            await harness.queue.enqueue(first, HIGH_KEY)
            await harness.queue.enqueue(second, HIGH_KEY)
            head = await harness.queue.claim(HIGH_KEY, 1)
            tail = await harness.queue.claim(HIGH_KEY, 1)

        assert [head[0].envelope, tail[0].envelope] == [first, second]

    async def test_a_claim_on_one_key_never_sees_another(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """The two logical queues are independent; priority is never inferred."""
        item = envelope(0)

        async with build() as harness:
            await harness.queue.enqueue(item, HIGH_KEY)
            wrong_key = await harness.queue.claim(NORMAL_KEY, 1)
            right_key = await harness.queue.claim(HIGH_KEY, 1)

        assert wrong_key == ()
        assert [message.envelope for message in right_key] == [item]

    async def test_the_adapter_reports_the_provider_its_harness_names(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """The provider is what a caller stamps into `processing.queueRef.provider`."""
        async with build() as harness:
            assert harness.queue.provider == harness.provider
            assert harness.provider in PROVIDERS

    async def test_a_claimed_message_carries_its_key_and_a_unique_handle(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """The claim returns the transport handle the ack and the queueRef both use."""
        items = [envelope(index) for index in range(2)]

        async with build() as harness:
            for item in items:
                await harness.queue.enqueue(item, HIGH_KEY)
            claimed = await harness.queue.claim(HIGH_KEY, 2)

        assert all(isinstance(message, ClaimedMessage) for message in claimed)
        assert [message.envelope for message in claimed] == items
        assert [message.queue_key for message in claimed] == [HIGH_KEY, HIGH_KEY]
        assert all(
            isinstance(message.message_id, str) and message.message_id for message in claimed
        )
        assert len({message.message_id for message in claimed}) == len(claimed)

    async def test_two_adapters_never_mint_one_handle_for_their_own_claims(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """A handle names one adapter's claim, so two adapters cannot mint the same one.

        The claim registry belongs to one adapter. An adapter that numbered its
        handles from a sequence shared by the process, or from a sequence a restart
        replays, would hand the same handle to two claims, and the ``queueRef``
        carrying it could no longer say which adapter holds the message.
        """
        first_item, second_item = envelope(0), envelope(1)

        async with build() as one, build() as two:
            await one.queue.enqueue(first_item, HIGH_KEY)
            await two.queue.enqueue(second_item, HIGH_KEY)
            one_claim = await one.queue.claim(HIGH_KEY, 1)
            two_claim = await two.queue.claim(HIGH_KEY, 1)

        one_handle = one_claim[0].message_id
        two_handle = two_claim[0].message_id

        assert one_handle
        assert two_handle
        assert one_handle != two_handle

    async def test_a_handle_another_adapter_minted_is_a_no_op(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """A foreign handle retires nothing and re-pushes nothing, so its owner still retries.

        The claim belongs to the adapter that minted the handle. Each adapter is
        asked to ``nack`` the handle of the other's live claim: both see an
        unknown handle — the same no-op as a redelivered batch — so nothing
        reappears on either, and each owner's claim stays intact for its own
        ``nack``.
        """
        first_item, second_item = envelope(0), envelope(1)

        async with build() as one, build() as two:
            await one.queue.enqueue(first_item, HIGH_KEY)
            await two.queue.enqueue(second_item, HIGH_KEY)
            one_claim = await one.queue.claim(HIGH_KEY, 1)
            two_claim = await two.queue.claim(HIGH_KEY, 1)
            one_handle = one_claim[0].message_id
            two_handle = two_claim[0].message_id

            await one.queue.nack(two_handle)
            await two.queue.nack(one_handle)
            after_the_foreign_nacks_on_one = await one.queue.claim(HIGH_KEY, 1)
            after_the_foreign_nacks_on_two = await two.queue.claim(HIGH_KEY, 1)

            await one.queue.nack(one_handle)
            await two.queue.nack(two_handle)
            requeued_on_one = await one.queue.claim(HIGH_KEY, 1)
            requeued_on_two = await two.queue.claim(HIGH_KEY, 1)

        assert after_the_foreign_nacks_on_one == ()
        assert after_the_foreign_nacks_on_two == ()
        assert [message.envelope for message in requeued_on_one] == [respent(first_item)]
        assert [message.envelope for message in requeued_on_two] == [respent(second_item)]
