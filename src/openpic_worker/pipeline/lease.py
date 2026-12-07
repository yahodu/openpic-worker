"""The lease: one renewal write, and the abandonment the moment it is lost.

Contract: `docs/API Contract.md` §10.3.1 — "For items expected to exceed
``leaseMinutes``, the worker extends ``leaseExpiresAt`` every ``leaseMinutes / 3``.
A renewal whose filter includes ``processing.workerId == self`` and matches zero
documents means **the lease was reclaimed by the sweep** — the worker must
abandon the item immediately without writing results (``lease_lost``). Writing
results after losing a lease is how duplicate faces appear." — plus
`docs/CONVENTIONS.md` §1.2 (a renewal writes ``processing.leaseExpiresAt`` and
nothing else), §6.2 (a lost lease is a ``warn``), §6.4
(``pipeline.lease_lost``) and §8.1 (abandon silently, write nothing).

``renew_lease`` is one conditional write: it extends a lease only while its row
still names this worker, and answers whether the row was still held.
``LeaseGuard`` runs that write at a third of the configured window on the
injected clock and raises ``LeaseLostError`` the moment a renewal matches
nothing, so the item's task group is cancelled before any result write reaches
the store.

A lost lease is one ``warn pipeline.lease_lost`` carrying ids and the attempt
count only: the sweep owns the item from that instant, so this module neither
reports it nor re-queues it.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.pipeline.item_scope import item_logger

if TYPE_CHECKING:
    from asyncio import Event

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.logging.port import Logger
    from openpic_worker.repositories.event_images import EventImagesRepository
    from openpic_worker.repositories.selfies import SelfiesRepository
    from openpic_worker.runtime.clock import Clock
    from openpic_worker.runtime.config_channel import LiveConfig

__all__ = ["LeaseGuard", "LeaseLostError", "renew_lease"]


class LeaseLostError(Exception):
    """The sweep reclaimed the item's lease, so its work must be abandoned."""

    def __init__(self, item_id: str) -> None:
        """Record the item whose lease is gone.

        Args:
            item_id: The work item the lost lease belonged to.

        """
        self.item_id = item_id
        self.code = ErrorCode.lease_lost
        super().__init__(f"the lease for item {item_id} was reclaimed by the sweep")


async def renew_lease(
    repository: EventImagesRepository | SelfiesRepository,
    envelope: QueueEnvelope,
    *,
    config: LiveConfig,
    worker_id: str,
) -> bool:
    """Extend one item's lease, and answer whether this worker still holds it.

    Contract §10.3.1 and schema §18.2 step 1: the filter names the item, the
    event and ``processing.workerId == worker_id``, so a zero-match answer means
    the sweep reclaimed the row. The update moves ``processing.leaseExpiresAt``
    to the handle's injected instant plus the channel's ``leaseMinutes`` and
    writes nothing else (conventions §1.2).

    Args:
        repository: The repository of the envelope's kind.
        envelope: The pointer message naming the item.
        config: The live configuration the window comes from.
        worker_id: The worker the lease must still name.

    Returns:
        ``True`` when the row still carried this worker's lease.

    """
    return await repository.renew_lease(
        envelope.id,
        event_id=envelope.event_id,
        worker_id=worker_id,
        lease=timedelta(minutes=config.lease_minutes),
    )


class LeaseGuard:
    """The one renewal task an item holds its lease through.

    The guard renews on the injected clock at a third of the configured window.
    A renewal that matches nothing sets ``lost`` and raises ``LeaseLostError``,
    which cancels the item's task group; the item's own work is stopped before
    its result write, so nothing is written for an item the sweep now owns.
    """

    def __init__(
        self,
        *,
        repository: EventImagesRepository | SelfiesRepository,
        envelope: QueueEnvelope,
        worker_id: str,
        attempt: int,
        clock: Clock,
        config: LiveConfig,
        logger: Logger,
    ) -> None:
        """Bind the item, its lease and the collaborators a renewal reads.

        Args:
            repository: The repository of the envelope's kind.
            envelope: The pointer message naming the item.
            worker_id: The worker the lease must still name.
            attempt: The attempt count the claimed document reported.
            clock: The injected clock the renewal cadence reads.
            config: The live configuration the window comes from.
            logger: The port a lost lease is logged through.

        """
        self._repository = repository
        self._envelope = envelope
        self._worker_id = worker_id
        self._attempt = attempt
        self._clock = clock
        self._config = config
        self._logger = item_logger(logger, envelope)
        #: Whether a renewal has matched nothing; the loss is a state, not an event.
        self.lost = False

    @property
    def renewal_interval_seconds(self) -> float:
        """Return the renewal cadence: a third of the configured window.

        Returns:
            The delay between renewals, in seconds.

        """
        return self._config.lease_minutes * 60 / 3

    async def renew_once(self) -> None:
        """Renew the lease once, or abandon the item the moment it is gone.

        A second call after the loss adds no second line: the flag is a state.

        Raises:
            LeaseLostError: When the row no longer carries this worker's lease,
                which is the sweep's reclaim.

        """
        if self.lost:
            raise LeaseLostError(self._envelope.id)
        held = await renew_lease(
            self._repository,
            self._envelope,
            config=self._config,
            worker_id=self._worker_id,
        )
        if held:
            return
        self.lost = True
        self._logger.log(
            "warn",
            "pipeline.lease_lost",
            kind=self._envelope.kind.value,
            itemId=self._envelope.id,
            attempt=self._attempt,
        )
        raise LeaseLostError(self._envelope.id)

    async def run(self, *, stop: Event) -> None:
        """Renew every interval until the item's stop signal is set.

        The loop exits on the item's own signal, so no renewal task survives its
        item, and a cancellation propagates unchanged instead of being absorbed.

        Args:
            stop: The item's stop signal, set when its work finishes.

        Raises:
            LeaseLostError: When a renewal matches nothing; the item's task group
                cancels on it instead of continuing without a lease.

        """
        while not stop.is_set():
            await self._clock.sleep(self.renewal_interval_seconds)
            if not stop.is_set():
                await self.renew_once()
