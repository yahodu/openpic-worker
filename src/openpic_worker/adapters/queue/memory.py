"""The memory queue adapter: a deterministic in-process broker for the tests.

Contract: `docs/API Contract.md` §10.4 — the same four-method surface as the
production adapter, with the same FIFO ordering, so the conformance suite runs
unchanged over both. `docs/CONVENTIONS.md` §3 substitutes an in-memory double
for a backing service, so no unit or integration spec needs a live Redis for the
queue.

The list mirrors Redis: ``enqueue`` inserts at the head, ``claim`` pops from the
tail (oldest first), and ``nack`` inserts at the head, so a retried payload is
claimed behind everything already waiting. A nack delay is honoured against the
injected clock: a payload whose delay has not elapsed is skipped until it has.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING

from openpic_worker.contracts.envelope import QueueEnvelope
from openpic_worker.ports.queue import ClaimedMessage
from openpic_worker.runtime.clock import Clock, system_clock

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["MemoryQueue"]

#: The provider value a caller stamps into ``processing.queueRef.provider``.
_PROVIDER = "memory"


@dataclass(eq=False)
class _Entry:
    """One payload waiting in a key, with the instant it becomes claimable."""

    payload: str
    available_at: float


class MemoryQueue:
    """An in-process queue behind the four-method port, with Redis list semantics."""

    def __init__(self, *, clock: Clock | None = None) -> None:
        """Start empty, with an independent handle sequence and claim registry.

        Args:
            clock: The clock a nack delay is measured against; the system clock
                when omitted, so a spec that ignores the delay needs no seam.

        """
        self._clock = clock if clock is not None else system_clock()
        self._queues: dict[str, list[_Entry]] = {}
        self._handles = count(1)
        #: A random per-instance component, so two adapters never mint one handle.
        self._handle_prefix = f"{_PROVIDER}:{secrets.token_hex(8)}"
        #: The handles this instance minted, so ``ack`` and ``nack`` can retire
        #: them. Per instance, so two adapters in one process never share one.
        self._claims: dict[str, ClaimedMessage] = {}
        self.provider = _PROVIDER

    async def enqueue(self, envelope: QueueEnvelope | Mapping[str, object], queue_key: str) -> int:
        """Validate the payload, insert it at the head and return the new depth.

        Args:
            envelope: A validated envelope or its wire mapping.
            queue_key: ``q:selfie`` or ``q:image``.

        Returns:
            The key's depth after the push.

        Raises:
            ValidationError: When the payload is not a §10.4 envelope.

        """
        payload = QueueEnvelope.model_validate(envelope).model_dump_json()
        entries = self._queues.setdefault(queue_key, [])
        entries.insert(0, _Entry(payload=payload, available_at=0.0))
        return len(entries)

    async def claim(self, queue_key: str, max: int) -> tuple[ClaimedMessage, ...]:
        """Pop up to ``max`` claimable payloads, oldest first.

        Args:
            queue_key: The key to pop from; a claim never reads another key.
            max: The most payloads one claim may take.

        Returns:
            The claimed messages, oldest first; empty when nothing is claimable.

        """
        entries = self._queues.get(queue_key, [])
        now = self._clock.monotonic()
        taken: list[_Entry] = []
        for entry in reversed(entries):
            if len(taken) >= max:
                break
            if entry.available_at <= now:
                taken.append(entry)
        for entry in taken:
            entries.remove(entry)
        if entries:
            self._queues[queue_key] = entries
        else:
            self._queues.pop(queue_key, None)
        return tuple(self._mint(entry, queue_key) for entry in taken)

    async def ack(self, message_id: str) -> None:
        """Retire the claim, so its payload never returns.

        Args:
            message_id: The handle of a message a claim returned.

        """
        self._claims.pop(message_id, None)

    async def nack(self, message_id: str, delay_seconds: float = 0.0) -> None:
        """Re-insert the payload at the head, one delivery spent, after the delay.

        The nack spends exactly one delivery: the payload comes back with
        ``attempt`` one higher and its other nine fields untouched, so the
        delivery budget crosses with the item (ADR-0028). An unknown handle is a
        no-op and increments nothing.

        Args:
            message_id: The handle of a message a claim returned.
            delay_seconds: How long the payload stays unavailable.

        """
        held = self._claims.pop(message_id, None)
        if held is None:
            return
        available_at = self._clock.monotonic() + max(0.0, delay_seconds)
        respent = held.envelope.model_copy(update={"attempt": held.envelope.attempt + 1})
        self._queues.setdefault(held.queue_key, []).insert(
            0, _Entry(payload=respent.model_dump_json(), available_at=available_at)
        )

    async def depth(self, queue_key: str) -> int:
        """Return how many payloads wait on a key, delayed ones included.

        Args:
            queue_key: The key to measure.

        Returns:
            The key's depth; zero for an absent key.

        """
        return len(self._queues.get(queue_key, []))

    async def aclose(self) -> None:
        """Release nothing; here so the conformance suite closes both adapters alike."""
        return

    def _mint(self, entry: _Entry, queue_key: str) -> ClaimedMessage:
        """Mint an opaque handle for one claimed payload and hold it for ack or nack.

        Args:
            entry: The popped entry, whose payload the handle names.
            queue_key: The key the payload came from.

        Returns:
            The claim carrying the handle the caller stamps into ``queueRef``.

        """
        handle = f"{self._handle_prefix}:{next(self._handles)}"
        message = ClaimedMessage(
            envelope=QueueEnvelope.model_validate_json(entry.payload),
            message_id=handle,
            queue_key=queue_key,
        )
        self._claims[handle] = message
        return message
