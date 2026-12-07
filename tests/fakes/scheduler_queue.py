"""The recording broker double the scheduler specs drive by hand.

Contract: `docs/API Contract.md` §10.4 — the four-method queue surface
``claim(queueKey, n)``, ``ack(messageId)``, ``nack(messageId, delaySeconds)`` and
``depth(queueKey)`` — and the ordering rule "two logical queues, drained strictly
in priority order, ``q:selfie`` before ``q:image``".

The double has behaviour, not spy counts:

- ``claim`` pops oldest-first and records ``(queue_key, max)`` in ``claims``, so
  the claim *order* and the claim *size* are both read off one list;
- ``ack``/``nack`` move the handle out of the held set and record it, so a
  message is either retired or handed back exactly once;
- ``depth`` answers from the queues, or from ``scripted_depth`` when the spec
  needs a backlog it did not enqueue (a pause threshold is about the depth the
  broker reports, not about how many payloads the spec could afford to build);
- ``claim_failures`` holds the failures the next claims raise, which is how the
  poison path of the adapter (`ports/queue.py`: the payload is dropped and one
  ``UpstreamContractError`` escapes) is driven without a live broker;
- ``on_claim`` runs after every recorded claim, so a spec can stop the loop once
  it has seen the claims it wants instead of sleeping for them.

Nothing here raises on an unknown handle: ``ack`` and ``nack`` of a handle this
double did not mint are the no-ops the port documents.
"""

from __future__ import annotations

from itertools import count
from typing import TYPE_CHECKING

from openpic_worker.ports.queue import ClaimedMessage

if TYPE_CHECKING:
    from collections.abc import Callable

    from openpic_worker.contracts.envelope import QueueEnvelope

__all__ = ["SchedulerQueue"]


class SchedulerQueue:
    """An in-process broker that records the order and size of every claim."""

    def __init__(self) -> None:
        """Start empty, with no failure, no scripted depth and no claim hook."""
        self._queues: dict[str, list[QueueEnvelope]] = {}
        self._handles = count(1)
        #: Every claim the scheduler issued, as ``(queue_key, max)``, in order.
        self.claims: list[tuple[str, int]] = []
        #: Every claim that came back with payloads, as ``(queue_key, max)``.
        self.productive: list[tuple[str, int]] = []
        #: Every claim the scheduler was handed, in dispatch order.
        self.claimed: list[ClaimedMessage] = []
        #: Every retired handle, in order.
        self.acks: list[str] = []
        #: Every returned handle and the delay it was returned with, in order.
        self.nacks: list[tuple[str, float]] = []
        #: Failures the next claims raise, oldest first.
        self.claim_failures: list[BaseException] = []
        #: A depth the broker reports instead of the enqueued payloads, per key.
        self.scripted_depth: dict[str, int] | None = None
        #: Runs after every recorded claim, so a spec can stop the loop.
        self.on_claim: Callable[[], None] | None = None

    def enqueue(self, envelope: QueueEnvelope, queue_key: str) -> None:
        """Add one envelope behind everything already waiting on its key.

        Args:
            envelope: The pointer message to add.
            queue_key: ``q:selfie`` or ``q:image``.

        """
        self._queues.setdefault(queue_key, []).append(envelope)

    async def claim(self, queue_key: str, max: int) -> tuple[ClaimedMessage, ...]:
        """Pop up to ``max`` payloads from one key, oldest first, or raise poison.

        Args:
            queue_key: The key to pop from; a claim never reads another key.
            max: The most payloads one claim may take.

        Returns:
            The claimed messages, oldest first; empty when the key is empty.

        Raises:
            BaseException: The next scripted claim failure, unchanged.

        """
        self.claims.append((queue_key, max))
        if self.on_claim is not None:
            self.on_claim()
        if self.claim_failures:
            raise self.claim_failures.pop(0)
        waiting = self._queues.get(queue_key, [])
        taken = waiting[:max]
        del waiting[:max]
        if not waiting:
            self._queues.pop(queue_key, None)
        messages = tuple(self._minted(envelope, queue_key) for envelope in taken)
        if messages:
            self.productive.append((queue_key, max))
        self.claimed.extend(messages)
        return messages

    async def ack(self, message_id: str) -> None:
        """Retire one claimed handle.

        Args:
            message_id: The handle of a claim this double minted, or any other.

        """
        self.acks.append(message_id)

    async def nack(self, message_id: str, delay_seconds: float = 0.0) -> None:
        """Return one claimed handle to the broker behind the current backlog.

        Args:
            message_id: The handle of a claim this double minted, or any other.
            delay_seconds: The delay the broker is asked to honour.

        """
        self.nacks.append((message_id, delay_seconds))

    async def depth(self, queue_key: str) -> int:
        """Return how many payloads wait on one key, or the scripted depth.

        Args:
            queue_key: The key to measure.

        Returns:
            The scripted depth for the key when one is set, otherwise the number
            of payloads waiting; zero for an absent key.

        """
        if self.scripted_depth is not None:
            return self.scripted_depth.get(queue_key, 0)
        return len(self._queues.get(queue_key, []))

    async def aclose(self) -> None:
        """Release nothing; here so the scheduler may close its broker once."""
        return

    @property
    def waiting(self) -> int:
        """Return how many payloads still wait on both keys together.

        Returns:
            The sum of the two keys' waiting payloads, for a spec that must know
            whether the loop had work in hand when it paid a delay.

        """
        return sum(len(waiting) for waiting in self._queues.values())

    def _minted(self, envelope: QueueEnvelope, queue_key: str) -> ClaimedMessage:
        """Build the claim one popped payload is handed over as.

        Args:
            envelope: The popped payload.
            queue_key: The key it was popped from.

        Returns:
            The claim carrying this double's opaque handle.

        """
        return ClaimedMessage(
            envelope=envelope,
            message_id=f"handle-{next(self._handles)}",
            queue_key=queue_key,
        )
