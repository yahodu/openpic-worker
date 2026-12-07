"""I1-I4 — the Upstash adapter against real Redis through the REST shim.

Contract: `docs/CONVENTIONS.md` §3 — "Integration / contract … real Redis …
``respx``" for "queue semantics", and "the queue is emptied with ``FLUSHDB``
through the Upstash-compatible REST shim". The shim is the
``hiett/serverless-redis-http`` service of `docker-compose.yml`, which the
integration harness already resets between specs.

What this layer adds over the hermetic suite is that the ordering is Redis's, not
the fake's: ``LPUSH`` appends to the head and ``RPOP`` drains the tail, so the
three claims a queue has to make — FIFO, a retried payload behind the backlog,
and no double delivery under two concurrent claimers — are measured against a
real server. The conformance suite is collected here too, unchanged, so the same
specs that pass over the in-memory fake also pass over Redis.

The stack must be up (``docker compose up -d``) or the layer skips, naming that
command; the card that reviews this one runs it with ``redis-http`` healthy.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from fixtures.queue_builders import UPSTASH_PROVIDER, upstash_queue
from fixtures.queue_contract import (
    HIGH_KEY,
    QueueHarness,
    QueuePortConformance,
    envelope,
    respent,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from openpic_worker.ports.queue import ClaimedMessage

pytestmark = pytest.mark.integration


def _rest_harness(queue_rest_url: str, queue_rest_token: str) -> QueueHarness:
    """Build the production adapter against the running shim.

    Args:
        queue_rest_url: The shim's REST endpoint, from the compose fixture.
        queue_rest_token: The bearer token the shim was started with.

    Returns:
        The harness the shared suite and the ordering specs drive.

    """
    queue = upstash_queue(url=queue_rest_url, token=queue_rest_token)

    return QueueHarness(queue=queue, provider=UPSTASH_PROVIDER, aclose=queue.aclose)


@pytest.fixture
def build(queue_rest_url: str, queue_rest_token: str) -> Callable[[], QueueHarness]:
    """Return the harness builder of this layer: the adapter over the real shim.

    Args:
        queue_rest_url: The shim's REST endpoint.
        queue_rest_token: The bearer token the shim requires.

    Returns:
        A builder the suite opens and closes, one adapter per call.

    """
    return lambda: _rest_harness(queue_rest_url, queue_rest_token)


class TestQueuePortOnTheRestShim(QueuePortConformance):
    """I4 — the same four-method specs pass unchanged against real Redis."""


class TestRedisListOrder:
    """I1-I3 — the ordering Redis gives the list, not the one the fake gives."""

    async def test_a_batch_pushed_in_order_pops_oldest_first(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """A batch pushed in order is popped in that order: LPUSH then RPOP is FIFO."""
        items = [envelope(index) for index in range(3)]

        async with build() as harness:
            for item in items:
                await harness.queue.enqueue(item, HIGH_KEY)
            claimed = await harness.queue.claim(HIGH_KEY, 3)

        assert [message.envelope for message in claimed] == items

    async def test_a_nacked_payload_is_claimable_behind_what_was_already_enqueued(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """The retry lands behind the backlog with one delivery spent, so no payload starves."""
        first, second, third = envelope(0), envelope(1), envelope(2)

        async with build() as harness:
            await harness.queue.enqueue(first, HIGH_KEY)
            await harness.queue.enqueue(second, HIGH_KEY)
            message = (await harness.queue.claim(HIGH_KEY, 1))[0]
            await harness.queue.enqueue(third, HIGH_KEY)
            await harness.queue.nack(message.message_id)
            rest = await harness.queue.claim(HIGH_KEY, 3)

        assert [claimed.envelope for claimed in rest] == [second, third, respent(first)]

    async def test_two_adapters_claiming_concurrently_never_share_a_payload(
        self, build: Callable[[], QueueHarness]
    ) -> None:
        """Two workers pop from one list, so the broker — not the adapter — arbitrates."""
        items = [envelope(index) for index in range(2)]
        seeder, first, second = build(), build(), build()
        claimed: list[ClaimedMessage] = []

        try:
            for item in items:
                await seeder.queue.enqueue(item, HIGH_KEY)

            async with asyncio.TaskGroup() as group:
                first_claim = group.create_task(first.queue.claim(HIGH_KEY, 1))
                second_claim = group.create_task(second.queue.claim(HIGH_KEY, 1))

            claimed = [*first_claim.result(), *second_claim.result()]
        finally:
            for harness in (seeder, first, second):
                await harness.aclose()

        assert len(claimed) == len(items)
        assert sorted(message.envelope.id for message in claimed) == sorted(
            item.id for item in items
        )
