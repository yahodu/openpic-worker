"""A broker double that re-pushes a nacked payload, so a retry loop can be measured.

Contract: `docs/API Contract.md` §10.4 — a nack makes the payload "claimable
again behind the current backlog". Both shipped adapters implement that by
re-pushing the payload they held with ``attempt`` one higher: `adapters/queue/memory.py`
inserts the held envelope at the head of its key, and `adapters/queue/upstash.py`
sends the payload back with ``LPUSH``. The envelope therefore comes back with the
same nine pointer fields and one delivery spent more (ADR-0028); it is not
byte-identical, because ``attempt`` is the item's budget.

``fakes.scheduler_queue.SchedulerQueue`` records a nack and drops the handle,
because "one delivery, done" is all its own specs measure. That makes it blind to
a retry boundary: a spec that wants to know how many times an item may come back
needs the item to come back. This double adds exactly that one behaviour and
inherits everything else, so the recorded observables of the parent
(``claims``, ``productive``, ``acks``, ``nacks``, ``waiting``) keep their shapes
and their meanings.

The delay a nack carries is recorded but not honoured. The scheduler's waiting is
what the spec's own injected clock owns (conventions §3), and an immediate
redelivery is the worst case for a bound: a count that stops here stops at any
delay the broker could honour.
"""

from __future__ import annotations

from typing import override

from fakes.scheduler_queue import SchedulerQueue

__all__ = ["RedeliveringQueue"]


class RedeliveringQueue(SchedulerQueue):
    """The recording broker, plus the re-push a nack performs in production."""

    def __init__(self) -> None:
        """Start empty, with every recorded observable of the parent double."""
        super().__init__()
        #: Every handle that was re-pushed, in return order.
        self.redelivered: list[str] = []

    @override
    async def nack(self, message_id: str, delay_seconds: float = 0.0) -> None:
        """Record the return and push the payload back one delivery higher.

        The re-push mirrors both shipped adapters (ADR-0028): a nack spends one
        delivery, so the envelope comes back with ``attempt`` incremented and its
        other nine fields untouched.

        Args:
            message_id: The handle of a claim this double minted, or any other.
            delay_seconds: The delay the broker is asked to honour; recorded only.

        """
        await super().nack(message_id, delay_seconds=delay_seconds)
        held = next((message for message in self.claimed if message.message_id == message_id), None)
        if held is None:
            return
        self.enqueue(
            held.envelope.model_copy(update={"attempt": held.envelope.attempt + 1}),
            held.queue_key,
        )
        self.redelivered.append(message_id)
