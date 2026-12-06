"""The drain order: ``q:selfie`` before ``q:image``, because someone is waiting.

Contract: `docs/API Contract.md` §10.4 ("Two logical queues, drained strictly in
priority order — ``q:selfie`` before ``q:image``, because an attendee is staring
at a loading spinner while an organizer's batch can wait"), `docs/CONVENTIONS.md`
§1.1 (the same order) and §7 (the broker sits behind a port), and the PRD rule
that an attendee selfie is high priority (`docs/Notification and Database Design.md`
§4.8).

``claim_work`` asks the selfie queue first and returns whatever it got: while a
selfie waits, the image queue is never even probed. Only an empty selfie queue
lets the call fall through to ``q:image``, and then that batch is the answer. The
batch size is the caller's per-tick cap, never a literal here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.envelope import Priority, queue_key_for

if TYPE_CHECKING:
    from openpic_worker.ports.queue import ClaimedMessage, QueuePort

__all__ = ["IMAGE_QUEUE", "SELFIE_QUEUE", "claim_work"]

#: The two queue keys §10.4 fixes, in drain order, read from the contract's own map.
SELFIE_QUEUE = queue_key_for(Priority.high)
IMAGE_QUEUE = queue_key_for(Priority.normal)


async def claim_work(queue: QueuePort, *, max_items: int) -> tuple[ClaimedMessage, ...]:
    """Claim the next batch, draining the high-priority queue first.

    Args:
        queue: The broker port.
        max_items: The per-tick batch size the caller passes (``CLAIM_BATCH_MAX``).

    Returns:
        The first non-empty batch, or an empty tuple when both queues are empty.

    """
    for queue_key in (SELFIE_QUEUE, IMAGE_QUEUE):
        claimed = await queue.claim(queue_key, max_items)
        if claimed:
            return claimed
    return ()
