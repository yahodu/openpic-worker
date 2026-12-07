"""The pipeline pump, and the reporter one envelope's items are flushed through.

Contract: `docs/CONVENTIONS.md` §6.3 (one ``InternalApiClient`` per process, one
``ReportClient`` and ``ReportBatcher`` per claimed envelope on a logger bound to
that envelope's ``tenantId``/``eventId``, flushed before the envelope's work ends,
and a batch that never mixes envelopes) and the schema's §18.1, whose division of
responsibility gives concurrency and "download and processing concurrent, adapt
to whichever is slower" to the worker.

``run_pipelined`` starts the next item's ``fetch`` before awaiting the current
item's ``handle``, so a download overlaps the inference of the item before it in
both orderings of relative speed; the results come back in item order and a
failing stage cancels the prefetch it started.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from openpic_worker.adapters.api.report import ReportBatcher, ReportClient
from openpic_worker.pipeline.item_scope import item_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.logging.port import Logger

__all__ = ["reporter_for_envelope", "run_pipelined"]


async def run_pipelined[Item, Payload, Result](
    items: Iterable[Item],
    *,
    fetch: Callable[[Item], Awaitable[Payload]],
    handle: Callable[[Item, Payload], Awaitable[Result]],
) -> list[Result]:
    """Run ``fetch`` and ``handle`` as one overlapped pipeline over ``items``.

    Contract: the next item's download runs while the current item's inference is
    in flight, so the two stages adapt to whichever is slower (schema §18.1).
    Results are returned in item order, and a failure in either stage cancels the
    prefetch it started, so no task outlives the pump.

    Args:
        items: The items to process, in order.
        fetch: The per-item prefetch stage, e.g. the download.
        handle: The per-item stage that consumes the fetched payload, e.g.
            infer, upsert and report.

    Returns:
        One result per item, in the order the items were given.

    Raises:
        BaseException: Whatever ``fetch`` or ``handle`` raised, unchanged, after
            the in-flight prefetch is cancelled.

    """
    pending = list(items)
    if not pending:
        return []
    task: asyncio.Future[Payload] = asyncio.ensure_future(fetch(pending[0]))
    results: list[Result] = []
    for index, item in enumerate(pending):
        following: asyncio.Future[Payload] | None = None
        try:
            payload = await task
            if index + 1 < len(pending):
                following = asyncio.ensure_future(fetch(pending[index + 1]))
                task = following
            results.append(await handle(item, payload))
        except BaseException:
            await _cancel(following)
            raise
    return results


async def _cancel[Value](task: asyncio.Future[Value] | None) -> None:
    """Cancel a future, if one is still running, and drain its result.

    Args:
        task: The future to cancel, or ``None`` when nothing is in flight.

    """
    if task is None:
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


def reporter_for_envelope(
    envelope: QueueEnvelope,
    *,
    client: InternalApiClient,
    logger: Logger,
    worker_id: str,
) -> ReportBatcher:
    """Build the one client and batcher a claimed envelope's items flush through.

    Contract §6.3: the process owns one signed transport; the envelope owns one
    client and one batcher, on a logger bound to that envelope's ``tenantId`` and
    ``eventId`` through the same ``item_logger`` helper the arm entries use, so a
    lease-lost warn or a rejected entry names the right item's envelope. The batch
    is flushed before the envelope's work ends, and it never mixes two envelopes.

    Args:
        envelope: The claimed envelope the batch belongs to.
        client: The process's pooled signed transport.
        logger: The process logger, which carries ``traceId`` and ``workerId``.
        worker_id: The boot's one worker id every chunk names.

    Returns:
        The batcher that envelope's items are added to and flushed through.

    """
    bound = item_logger(logger, envelope)
    return ReportBatcher(client=ReportClient(client=client, logger=bound), worker_id=worker_id)
