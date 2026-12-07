"""The queue port: the four-method broker surface and the claim it returns.

Contract: `docs/API Contract.md` §10.4 — the queue-swap surface is
``enqueue(envelope, queueKey)``, ``claim(queueKey, n) → envelope[]``,
``ack(messageId)`` and ``nack(messageId, delaySeconds)``; "nothing else in the
system references the broker", and "the broker's message id lives only in
``processing.queueRef.messageId``". `docs/CONVENTIONS.md` §7 puts the backing
service behind a port selected by ``QUEUE_PROVIDER``, so swapping Upstash for
SQS is one adapter module and one setting.

Every adapter is driven only through this module: nothing outside an adapter
references the broker, and the broker's message id lives only in
``processing.queueRef.messageId`` and in ``ClaimedMessage.message_id``, which is
the handle the caller stamps into that field.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict

from openpic_worker.contracts.envelope import QueueEnvelope

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "ClaimedMessage",
    "DrainQueuePort",
    "QueueError",
    "QueuePort",
    "QueueTransportError",
    "UpstreamContractError",
    "retire_claim",
    "return_claim",
]


class QueueError(Exception):
    """The base failure of the queue surface, so a caller may catch either mode."""


class UpstreamContractError(QueueError):
    """The broker answered outside its pinned shape, or a payload was poison.

    A drift is permanent: the adapter has already dropped the offending payload,
    so the caller must not retry the same command expecting a different answer.
    """


class QueueTransportError(QueueError):
    """The broker could not be reached or refused the command.

    ``retryable`` is the adapter's classification of the failure. A caller that
    retries spends its own budget and must not repeat a non-retryable one, which
    is why a refused credential reaches the broker exactly once.
    """

    def __init__(self, message: str, *, retryable: bool) -> None:
        """Bind the operator-facing message and the retry classification.

        Args:
            message: The operator-facing reason; never a credential or a body.
            retryable: Whether the same command may be worth another attempt.

        """
        super().__init__(message)
        self.retryable = retryable


class ClaimedMessage(BaseModel):
    """One claimed payload: the envelope, its queue key and the broker handle.

    The handle is opaque to the caller and is the only broker identity it may
    carry, into ``processing.queueRef.messageId`` (contract §10.4).
    """

    model_config = ConfigDict(frozen=True)

    envelope: QueueEnvelope
    message_id: str
    queue_key: str


class DrainQueuePort(Protocol):
    """The four methods a claim loop reads of a broker (contract §10.4).

    A consumer that only drains — the scheduler — never pushes and never closes
    the broker, so it is typed against this half of the surface: a recording
    double that answers claims then satisfies it without pretending to be a full
    adapter.
    """

    async def claim(self, queue_key: str, max: int) -> tuple[ClaimedMessage, ...]:
        """Pop up to ``max`` payloads, oldest first, and return their claims.

        An empty queue is an empty tuple, never an error. A payload that fails
        §10.4 validation is a poison message: the adapter drops it, rescues the
        valid payloads of the batch and raises ``UpstreamContractError`` once, so
        the key always drains.

        Args:
            queue_key: The key to pop from; a claim never reads another key.
            max: The most payloads one claim may take.

        Returns:
            The claimed messages, oldest first.

        """
        ...

    async def ack(self, message_id: str) -> None:
        """Retire a claim, so its payload never returns.

        The broker already dropped the payload on the pop, so the production
        adapter sends nothing. An unknown handle is a no-op.

        Args:
            message_id: The handle of a message a claim returned.

        """
        ...

    async def nack(self, message_id: str, delay_seconds: float = 0.0) -> None:
        """Make a claimable payload claimable again behind the current backlog.

        A nack spends exactly one delivery: the adapter re-pushes the payload
        with ``Envelope.attempt`` one higher and its other nine fields untouched,
        so the delivery budget travels with the item (ADR-0028). Every adapter
        must rewrite ``attempt`` on a nack; the conformance suite proves it. An
        unknown handle is a no-op and increments nothing. The guaranteed ordering
        is FIFO over the enqueued messages: a retried payload is claimed behind
        everything already waiting, so a retry never starves another consumer.

        Args:
            message_id: The handle of a message a claim returned.
            delay_seconds: The retry delay a queue can honour; the Upstash
                adapter re-pushes immediately and documents that difference.

        """
        ...

    async def depth(self, queue_key: str) -> int:
        """Return how many payloads wait on a key, for the heartbeat.

        Args:
            queue_key: The key to measure.

        Returns:
            The key's depth; zero for an absent key.

        """
        ...


class QueuePort(DrainQueuePort, Protocol):
    """The broker surface every adapter satisfies (contract §10.4)."""

    provider: str

    async def enqueue(self, envelope: QueueEnvelope | Mapping[str, object], queue_key: str) -> int:
        """Push one payload and return the queue depth after the push.

        Args:
            envelope: A validated envelope or its wire mapping; a mapping is
                validated before the wire, so a poison payload is refused locally.
            queue_key: ``q:selfie`` or ``q:image`` (contract §10.4).

        Returns:
            The depth the broker reports after the push.

        """
        ...

    async def aclose(self) -> None:
        """Drain the adapter's client; idempotent, so the boot may close twice."""
        ...


async def retire_claim(queue: DrainQueuePort, claim: ClaimedMessage) -> None:
    """Ack one claim, keeping the broker's handle inside the queue seam.

    Contract §10.4 confines the handle to ``processing.queueRef``, and the closed
    list of modules that may name it is this port and its adapters, so a consumer
    retires a claim through this helper instead of naming the handle itself.

    Args:
        queue: The port the claim came from.
        claim: The claimed message to retire.

    """
    await queue.ack(claim.message_id)


async def return_claim(
    queue: DrainQueuePort, claim: ClaimedMessage, *, delay_seconds: float
) -> None:
    """Hand one claim back to the broker behind the current backlog.

    The hand-back spends one delivery: the adapter rewrites the payload's
    ``attempt`` by exactly one (ADR-0028), so the budget the scheduler reads on
    the next delivery counts this one.

    Args:
        queue: The port the claim came from.
        claim: The claimed message to hand back.
        delay_seconds: The retry delay the broker is asked to honour.

    """
    await queue.nack(claim.message_id, delay_seconds)
