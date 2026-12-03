"""The report client: the single publisher of match outcomes (ADR-0004).

Contract: `docs/API Contract.md` §10.3.2 (``POST /internal/worker/report``: the
body is ``{workerId, items}`` over the ``event_image | selfie`` union, capped at
100 items, and the 200 answer is ``{applied, leaseLost, rejected}``) and §10.3.3,
plus `docs/CONVENTIONS.md` §1.3 (the report route is the single publisher of
match outcomes), §6.2 (a lost lease is ``warn``, a rejected item is ``error``)
and §6.4 (the event names).

The body is built as a ``ReportRequest`` before any request exists, so a batch
over the cap is a local ``ValidationError`` and never a wire fact. The answer's
``leaseLost`` is a count with no ids, so a positive count discards every id in
the batch: nothing in the answer says which, and a write after a lost lease is
how duplicate faces appear (contract §10.3.1).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

from openpic_worker.contracts.report import MAX_REPORT_ITEMS, ReportRequest, ReportResponse

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.contracts.report import EventImageReportItem, SelfieReportItem
    from openpic_worker.logging.port import Logger

__all__ = ["AppliedReport", "ReportBatcher", "ReportClient"]

#: The route name this module owns; a module constant, so the guard can read it.
_ROUTE = "report"

_FLUSHED_EVENT = "pipeline.report.flushed"
_LEASE_LOST_EVENT = "pipeline.lease_lost"
_REJECTED_EVENT = "pipeline.report.rejected"


class AppliedReport(NamedTuple):
    """What one posted batch applied, and which of its ids must not be written."""

    applied: int
    lease_lost_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]


class ReportClient:
    """The report route over the signed transport, with its own answer model."""

    def __init__(self, *, client: InternalApiClient, logger: Logger) -> None:
        """Bind the transport and the log port.

        Args:
            client: The signed client every report batch is posted through.
            logger: The port every line is emitted through.

        """
        self._client = client
        self._logger = logger

    async def report(
        self, worker_id: str, items: Sequence[EventImageReportItem | SelfieReportItem]
    ) -> AppliedReport:
        """Post one batch and return the decision the caller branches on.

        Args:
            worker_id: The boot's one worker id; the server matches it against
                each row's lease.
            items: The batch; more than 100 items is refused locally.

        Returns:
            The applied count and the ids whose lease was lost or whose entry
            the server rejected. Both are terminal for the worker.

        Raises:
            ValidationError: When the batch is empty-capped or a field is invalid.
            InternalApiError: When the call is refused or no answer arrived.

        """
        request = ReportRequest(worker_id=worker_id, items=tuple(items))
        answer = cast("ReportResponse", await self._client.post_signed(_ROUTE, request))
        ids = tuple(item.id for item in request.items)
        lease_lost_ids = ids if answer.lease_lost > 0 else ()
        rejected_ids = tuple(entry.id for entry in answer.rejected)
        for item_id in lease_lost_ids:
            self._logger.log("warn", _LEASE_LOST_EVENT, itemId=item_id)
        for entry in answer.rejected:
            self._logger.error(_REJECTED_EVENT, itemId=entry.id, reason=entry.reason)
        self._logger.info(_FLUSHED_EVENT, applied=answer.applied, itemIds=list(ids))
        return AppliedReport(
            applied=answer.applied,
            lease_lost_ids=lease_lost_ids,
            rejected_ids=rejected_ids,
        )


class ReportBatcher:
    """Accumulate report items, then post them in order in capped chunks."""

    def __init__(self, *, client: ReportClient, worker_id: str) -> None:
        """Bind the client and the worker id every chunk names.

        Args:
            client: The report client one chunk is posted through.
            worker_id: The boot's one worker id.

        """
        self._client = client
        self._worker_id = worker_id
        self._pending: list[EventImageReportItem | SelfieReportItem] = []

    def add(self, item: EventImageReportItem | SelfieReportItem) -> None:
        """Queue one item for the next flush.

        Args:
            item: The validated report item.

        """
        self._pending.append(item)

    async def flush(self) -> tuple[AppliedReport, ...]:
        """Post every pending item, in order, in chunks of at most 100.

        Returns:
            One decision per posted chunk; an empty flush posts nothing.

        """
        pending, self._pending = self._pending, []
        reports: list[AppliedReport] = []
        for start in range(0, len(pending), MAX_REPORT_ITEMS):
            chunk = tuple(pending[start : start + MAX_REPORT_ITEMS])
            reports.append(await self._client.report(self._worker_id, chunk))
        return tuple(reports)
