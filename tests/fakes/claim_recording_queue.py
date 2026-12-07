"""A broker double that records the key of every claim, in the order it was asked.

Contract: `docs/API Contract.md` §10.4 ("Two logical queues, drained strictly in
priority order — ``q:selfie`` before ``q:image``, because an attendee is staring
at a loading spinner while an organizer's batch can wait") and
`docs/CONVENTIONS.md` §3 (a backing service is replaced by an in-memory fake).

The fake is a fake and not a mock: each key holds a FIFO of envelopes, ``claim``
pops the oldest up to the requested batch, and it answers the ``ClaimedMessage``
the port defines. ``claim_keys`` is the order the caller *asked*, which is the
property the card measures — a scheduler that probed ``q:image`` beside a waiting
selfie would show it here even if it returned only the selfie.

``enqueue``, ``ack`` and ``nack`` refuse loudly: the scheduler observes and claims
work, and a claim path that also commands the broker is a different card.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.ports.queue import ClaimedMessage

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from openpic_worker.contracts.envelope import QueueEnvelope

__all__ = ["ClaimRecordingQueue"]

#: The refusal an unused command path states, so a stray write fails loudly.
_UNUSED = "the claim path never commands the broker"


class ClaimRecordingQueue:
    """A broker double: one FIFO per key, and the key of every claim in order."""

    def __init__(self, *, queues: Mapping[str, Sequence[QueueEnvelope]]) -> None:
        """Bind the payloads waiting on each key, oldest first.

        Args:
            queues: The envelopes each queue key holds, oldest first.

        """
        self._queues: dict[str, list[QueueEnvelope]] = {
            key: list(envelopes) for key, envelopes in queues.items()
        }
        #: Every queue key a claim asked for, in call order.
        self.claim_keys: list[str] = []
        #: Every batch size a claim asked for, in call order.
        self.claim_sizes: list[int] = []
        self.provider = "claim-recording"

    async def claim(self, queue_key: str, max: int) -> tuple[ClaimedMessage, ...]:
        """Pop up to ``max`` payloads from one key, oldest first.

        Args:
            queue_key: The key to pop from.
            max: The most payloads this claim may take.

        Returns:
            One claim per popped payload; an empty tuple for an empty key.

        """
        self.claim_keys.append(queue_key)
        self.claim_sizes.append(max)
        waiting = self._queues.get(queue_key, [])
        taken = waiting[:max]
        del waiting[:max]
        return tuple(
            ClaimedMessage(
                envelope=envelope,
                message_id=f"{queue_key}-{position}",
                queue_key=queue_key,
            )
            for position, envelope in enumerate(taken)
        )

    async def enqueue(self, envelope: QueueEnvelope | Mapping[str, object], queue_key: str) -> int:
        """Refuse a command: the claim path never pushes work.

        Args:
            envelope: Unused.
            queue_key: Unused.

        Raises:
            AssertionError: Always.

        """
        del envelope, queue_key
        raise AssertionError(_UNUSED)

    async def ack(self, message_id: str) -> None:
        """Refuse a command: the claim path never retires a claim.

        Args:
            message_id: Unused.

        Raises:
            AssertionError: Always.

        """
        del message_id
        raise AssertionError(_UNUSED)

    async def nack(self, message_id: str, delay_seconds: float = 0.0) -> None:
        """Refuse a command: the claim path never re-queues a claim.

        Args:
            message_id: Unused.
            delay_seconds: Unused.

        Raises:
            AssertionError: Always.

        """
        del message_id, delay_seconds
        raise AssertionError(_UNUSED)

    async def depth(self, queue_key: str) -> int:
        """Return how many payloads still wait on one key.

        Args:
            queue_key: The key to measure.

        Returns:
            The key's depth.

        """
        return len(self._queues.get(queue_key, []))

    async def aclose(self) -> None:
        """Close nothing: the fake holds no client."""
        return
