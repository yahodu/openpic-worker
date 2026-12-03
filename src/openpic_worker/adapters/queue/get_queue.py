"""The queue factory: one adapter, selected by ``QUEUE_PROVIDER``.

Contract: `docs/CONVENTIONS.md` §7 — a backing service sits behind a port
selected by the environment, so nothing else in the worker names a broker.
`docs/API Contract.md` §10.4 fixes the four methods the returned port satisfies.

Swap procedure: add one adapter module beside ``upstash.py`` that satisfies
``openpic_worker.ports.queue.QueuePort``, add its name to ``Settings``'
``queue_provider`` literal and to the branch below, and set ``QUEUE_PROVIDER``.
SQS is therefore one module and one environment value: no caller, model or
schema changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.adapters.queue.memory import MemoryQueue
from openpic_worker.adapters.queue.upstash import UpstashQueue

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.queue import QueuePort
    from openpic_worker.runtime.clock import Clock

__all__ = ["get_queue"]


def get_queue(settings: Settings, *, clock: Clock, logger: Logger) -> QueuePort:
    """Build the queue adapter the environment selects.

    Args:
        settings: The validated worker environment.
        clock: The clock seam the adapter's timing decisions read.
        logger: The port the adapter logs through.

    Returns:
        The configured ``QueuePort``: the Upstash adapter, or the memory adapter
        when ``QUEUE_PROVIDER`` is ``memory``.

    """
    if settings.queue_provider == "memory":
        return MemoryQueue(clock=clock)
    return UpstashQueue(
        url=settings.queue_url,
        token=settings.queue_token,
        timeout_ms=settings.queue_timeout_ms,
        clock=clock,
        logger=logger,
    )
