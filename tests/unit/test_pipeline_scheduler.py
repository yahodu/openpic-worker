"""U8 — the drain order: ``q:selfie`` before ``q:image``, because someone is waiting.

Contract: `docs/API Contract.md` §10.4 ("Two logical queues, drained strictly in
priority order — ``q:selfie`` before ``q:image``, because an attendee is staring
at a loading spinner while an organizer's batch can wait"), `docs/CONVENTIONS.md`
§1.1 (the same order) and §7 (the broker sits behind a port), and the PRD rule
that an attendee selfie is high priority
(`docs/Notification and Database Design.md` §4.8).

The module under test is ``openpic_worker.pipeline.scheduler``. Its contract:

- ``claim_work(queue, *, max_items) -> tuple[ClaimedMessage, ...]`` asks
  ``q:selfie`` first and returns whatever it got: while a selfie waits, the image
  queue is never even probed. Only an empty selfie queue lets the call ask
  ``q:image``, and then that batch is the answer.
- ``max_items`` is the caller's per-tick batch size (``CLAIM_BATCH_MAX``), never
  a literal inside the scheduler.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from factories import build_queue_envelope
from fakes.claim_recording_queue import ClaimRecordingQueue
from openpic_worker.contracts.envelope import Priority
from openpic_worker.pipeline.scheduler import claim_work

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope

pytestmark = pytest.mark.unit

#: The two queue keys §10.4 fixes, in drain order.
SELFIE_KEY = "q:selfie"
IMAGE_KEY = "q:image"

#: The per-tick batch size the caller passes; never a scheduler literal.
BATCH = 10


def _envelopes(kind: str, *, count: int) -> list[QueueEnvelope]:
    """Build ``count`` envelopes of one kind, as the control plane enqueues them.

    Args:
        kind: The work kind, ``selfie`` or ``event_image``.
        count: How many envelopes to build.

    Returns:
        The validated envelopes, in enqueue order.

    """
    return [build_queue_envelope(kind=kind, attempt=0) for _ in range(count)]


class TestTheDrainOrder:
    """U8 — selfie work is drained before any image work, measured at the broker."""

    async def test_a_waiting_selfie_is_claimed_before_any_image(self) -> None:
        """With both queues loaded, only the selfie queue is probed."""
        queue = ClaimRecordingQueue(
            queues={
                SELFIE_KEY: _envelopes("selfie", count=1),
                IMAGE_KEY: _envelopes("event_image", count=1),
            }
        )

        claimed = await claim_work(queue, max_items=BATCH)

        assert queue.claim_keys == [SELFIE_KEY], (
            "while a selfie waits, the image queue is never even probed; the scheduler asked "
            f"{queue.claim_keys}"
        )
        assert len(claimed) == 1
        assert claimed[0].queue_key == SELFIE_KEY
        assert claimed[0].envelope.priority is Priority.high, (
            "a selfie is high priority, which is what puts it on q:selfie at all; got "
            f"{claimed[0].envelope.priority!r}"
        )

    async def test_a_full_selfie_batch_never_probes_the_image_queue(self) -> None:
        """A batch the selfie queue can fill is the answer, and the image queue waits."""
        queue = ClaimRecordingQueue(
            queues={
                SELFIE_KEY: _envelopes("selfie", count=2),
                IMAGE_KEY: _envelopes("event_image", count=2),
            }
        )

        claimed = await claim_work(queue, max_items=2)

        assert queue.claim_keys == [SELFIE_KEY]
        assert len(claimed) == 2
        assert {message.queue_key for message in claimed} == {SELFIE_KEY}

    async def test_the_image_queue_is_probed_only_when_no_selfie_waits(self) -> None:
        """An empty selfie queue falls through to the image queue."""
        queue = ClaimRecordingQueue(
            queues={SELFIE_KEY: [], IMAGE_KEY: _envelopes("event_image", count=1)}
        )

        claimed = await claim_work(queue, max_items=BATCH)

        assert queue.claim_keys == [SELFIE_KEY, IMAGE_KEY], (
            "an empty selfie queue is probed first and then falls through; the scheduler "
            f"asked {queue.claim_keys}"
        )
        assert len(claimed) == 1
        assert claimed[0].queue_key == IMAGE_KEY

    async def test_an_empty_process_claims_nothing(self) -> None:
        """Both queues empty is an empty answer, never an error."""
        queue = ClaimRecordingQueue(queues={SELFIE_KEY: [], IMAGE_KEY: []})

        claimed = await claim_work(queue, max_items=BATCH)

        assert claimed == ()
        assert queue.claim_keys == [SELFIE_KEY, IMAGE_KEY]
        assert queue.claim_sizes == [BATCH, BATCH], (
            "the batch size is the caller's per-tick cap, passed through unchanged; the "
            f"scheduler asked for {queue.claim_sizes}"
        )
