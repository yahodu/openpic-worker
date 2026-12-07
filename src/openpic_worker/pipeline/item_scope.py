"""The item's log scope: one bind, at the item's entry.

Conventions §6.3 says an item-scoped line names the envelope its own work item
came from. ADR-0029 fixes where that scope is attached: the item's entry binds
the envelope once, so every frame below it logs through a logger that already
names the item, and the composition root keeps handing out the bare process
logger and one ``handlers`` mapping built at boot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.logging.port import Logger

__all__ = ["item_logger"]


def item_logger(logger: Logger, envelope: QueueEnvelope) -> Logger:
    """Return a logger bound to the item's envelope (conventions §6.3, ADR-0029).

    The item's entry owns the bind because it is the one frame that holds the
    envelope: a line further down cannot recover the trace, tenant or event, and
    the port refuses an item-scoped line that lacks them. The bind is idempotent,
    so an entry whose caller already bound the same envelope loses nothing.

    Args:
        logger: The logger handed to the item, normally the process logger.
        envelope: The pointer message naming the item.

    Returns:
        A child logger whose every line carries the envelope's trace, tenant and
        event.

    """
    return logger.bind(
        traceId=envelope.trace_id,
        tenantId=envelope.tenant_id,
        eventId=envelope.event_id,
    )
