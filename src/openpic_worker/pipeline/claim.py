"""The claim: one atomic take of an item's lease, and the silence of its losers.

Contract: `docs/API Contract.md` §10.3.1 (the claim filter, the claim update and
"``if doc is None: return  # someone else holds a live lease — skip silently, not
an error``") and §10.4 (the message is a pointer), plus `docs/CONVENTIONS.md`
§1.2 (the closed write surface) and §6.4 (the event names).

``claim_item`` is the first thing a message does. The envelope only points at the
row, so every field the pipeline uses comes from the document the claim itself
read: the attempt count is ``processing.attempts`` after the increment, never the
one the broker stamped. The predicate and the update live in the repository seam
(``repositories/base.py``), because the identifier conversion the driver needs is
there and ``pipeline/`` may not import the driver; this module asks for one
atomic find-and-update and reports its outcome.

A skipped claim is silent: one ``debug pipeline.item.skipped`` with the reason
``live_lease``, no warning, no report and no second read, so a healthy cluster
stays quiet. A ``match_incremental`` envelope names a profile, and a profile is
never leased, so it claims nothing and touches no collection.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from openpic_worker.contracts.envelope import QueueKind, queue_key_for
from openpic_worker.pipeline.item_scope import item_logger

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.work_items import EventImageDoc, SelfieDoc
    from openpic_worker.logging.port import Logger
    from openpic_worker.repositories.event_images import EventImagesRepository
    from openpic_worker.repositories.selfies import SelfiesRepository
    from openpic_worker.runtime.config_channel import LiveConfig

__all__ = ["claim_item"]

#: The two work kinds that own a leaseable row.
_LEASEABLE_KINDS = (QueueKind.event_image, QueueKind.selfie)


async def claim_item(
    repository: EventImagesRepository | SelfiesRepository,
    envelope: QueueEnvelope,
    *,
    config: LiveConfig,
    worker_id: str,
    logger: Logger,
) -> EventImageDoc | SelfieDoc | None:
    """Take one item's lease atomically, or skip it silently.

    Contract §10.3.1 and schema §18.2: the claim is one conditional
    find-and-update whose predicate is this id, this event, a ``queued`` or
    ``processing`` status and a lease that is absent or expired. The winning
    update sets the four ``processing`` lease fields and increments
    ``processing.attempts``, so the document it answers is the claimed state and
    every loser's predicate is false.

    Args:
        repository: The repository of the envelope's kind.
        envelope: The pointer message naming the item to claim.
        config: The live configuration the lease window comes from.
        worker_id: The worker claiming the lease.
        logger: The port the claim's one line is logged through.

    Returns:
        The claimed document, or ``None`` when the item is absent, already
        finished, held by a live lease or not leaseable at all.

    """
    if envelope.kind not in _LEASEABLE_KINDS:
        return None
    logger = item_logger(logger, envelope)
    claimed = await repository.claim(
        envelope.id,
        event_id=envelope.event_id,
        worker_id=worker_id,
        lease=timedelta(minutes=config.lease_minutes),
    )
    if claimed is None:
        logger.debug(
            "pipeline.item.skipped",
            kind=envelope.kind.value,
            itemId=envelope.id,
            reason="live_lease",
        )
        return None
    logger.info(
        "pipeline.item.claimed",
        kind=envelope.kind.value,
        itemId=claimed.id,
        attempt=claimed.processing.attempts,
        queueKey=queue_key_for(envelope.priority),
    )
    return claimed
