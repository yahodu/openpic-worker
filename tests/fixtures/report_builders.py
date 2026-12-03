"""The report client under test, wired the way the boot wires it.

Contract: `docs/API Contract.md` §10.3.2 (``POST /internal/worker/report`` and its
200 answer) and `docs/CONVENTIONS.md` §1.3 (the report route is the single
publisher of match outcomes), §3 (a unit spec substitutes an in-memory fake and
never the network), §6.1 (application code logs through the ``Logger`` port only)
and §7 (every transport, clock and logger is injected).

Every builder takes its seams from the caller, so a spec hands in a scripted
control plane, a fixed clock and a recording sink. Nothing is created at import
time: a module-level client would be the global the injection rule forbids.

``answer`` is projected from the ``ReportResponse`` read model, so a spec scripts
a wire body the server could actually send rather than a hand-typed shape.

The harness binds the logger with the envelope ids as well as the process ids:
conventions §6.3 refuses an item-scoped line that does not name its tenant and
event, and the report body carries no envelope of its own, so the logger the boot
hands the client is the only place those two ids can come from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx
from factories import build_report_response
from fakes.api_control_plane import FakeControlPlane
from openpic_worker.adapters.api.report import ReportBatcher, ReportClient
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime.clock import fixed_clock

from fixtures.api_builders import internal_api
from fixtures.api_values import BASE_URL, EVENT_ID, FIXED_INSTANT, TENANT_ID, TRACE_ID, WORKER_ID

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.contracts.report import RejectedItem
    from openpic_worker.runtime.clock import Clock

__all__ = [
    "REPORT_URL",
    "ReportHarness",
    "answer",
    "refusal",
    "report_harness",
]

#: The report route under the configured base (contract §10.3.2).
REPORT_URL = f"{BASE_URL}/internal/worker/report"


@dataclass(frozen=True)
class ReportHarness:
    """Every seam of one report client, so a spec can assert from either end."""

    client: ReportClient
    batcher: ReportBatcher
    api: InternalApiClient
    transport: FakeControlPlane
    logger: Logger
    sink: MemorySink
    clock: Clock


def report_harness(*, clock: Clock | None = None) -> ReportHarness:
    """Build one report client and its batcher over hand-driven seams.

    Args:
        clock: The clock seam; a fixed clock at the fixture instant by default.

    Returns:
        The client, the batcher and every seam they were built from.

    """
    sink = MemorySink()
    logger = Logger(
        sink,
        level="trace",
        context={
            "traceId": TRACE_ID,
            "workerId": WORKER_ID,
            "tenantId": TENANT_ID,
            "eventId": EVENT_ID,
        },
    )
    active_clock: Clock = clock if clock is not None else fixed_clock(FIXED_INSTANT)
    transport = FakeControlPlane()
    api = internal_api(httpx.MockTransport(transport), logger=logger, clock=active_clock)
    client = ReportClient(client=api, logger=logger)
    return ReportHarness(
        client=client,
        batcher=ReportBatcher(client=client, worker_id=WORKER_ID),
        api=api,
        transport=transport,
        logger=logger,
        sink=sink,
        clock=active_clock,
    )


def answer(
    *,
    applied: int = 0,
    lease_lost: int = 0,
    rejected: Sequence[RejectedItem] = (),
) -> httpx.Response:
    """Return the ``200`` the report route sends, projected from the read model.

    Args:
        applied: How many items the server applied.
        lease_lost: How many items the server counted as a lost lease.
        rejected: The entries the server refused, each naming its id and reason.

    Returns:
        The scripted response.

    """
    response = build_report_response(
        applied=applied,
        lease_lost=lease_lost,
        rejected=tuple(rejected),
    )
    return httpx.Response(200, json=response.model_dump(mode="json", by_alias=True))


def refusal(status: int) -> httpx.Response:
    """Return a non-2xx answer with no body, which the status alone classifies.

    Args:
        status: The HTTP status the control plane answered with.

    Returns:
        The scripted response.

    """
    return httpx.Response(status)
