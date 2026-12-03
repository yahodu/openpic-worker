"""The one route table: a name, its path and both models (contract §10.3.2).

Contract: `docs/API Contract.md` §10.3.2 — the three internal routes the worker
calls — and `docs/CONVENTIONS.md` §4 (a boundary model is parsed once, at the
boundary).

A route cannot be added without a request and a response model, so a call always
has something to validate against: the request model is what `post_signed`
type-checks before a request exists, and the response model is what a 2xx body is
parsed with. The derivative route answers `200` with no body, so its response
model is `None` by contract, not by omission.

Docstrings on the signer, this table and the client cite contract §0.3 and
§10.3.2, which are the two sections the signed surface implements.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

from openpic_worker.contracts.derivative import DerivativeCompleteRequest
from openpic_worker.contracts.heartbeat import HeartbeatRequest, HeartbeatResponse
from openpic_worker.contracts.report import ReportRequest, ReportResponse

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pydantic import BaseModel

__all__ = ["ROUTES", "Route", "route"]


def _report_item_ids(request: BaseModel) -> Sequence[str]:
    """Return the work-item ids a report body names, for the call's log line.

    Args:
        request: The report request; its items each carry their own id.

    Returns:
        The ids in body order; a heartbeat has none and names none.

    """
    return [item.id for item in cast("ReportRequest", request).items]


class Route(NamedTuple):
    """One documented route: its name, path and the two models around it."""

    name: str
    path: str
    request_model: type[BaseModel]
    response_model: type[BaseModel] | None
    item_ids: Callable[[BaseModel], Sequence[str]] | None = None


#: The three routes of contract §10.3.2, keyed by the name the client calls.
ROUTES: dict[str, Route] = {
    "heartbeat": Route(
        "heartbeat", "/internal/worker/heartbeat", HeartbeatRequest, HeartbeatResponse
    ),
    "report": Route(
        "report", "/internal/worker/report", ReportRequest, ReportResponse, _report_item_ids
    ),
    "derivative_complete": Route(
        "derivative_complete",
        "/internal/media/derivative-complete",
        DerivativeCompleteRequest,
        None,
    ),
}


def route(name: str) -> Route:
    """Return the entry for a route name, refusing an unknown one.

    Args:
        name: The route name the caller used.

    Returns:
        The route's path, request model and response model.

    Raises:
        KeyError: When no configured route carries that name, so an unconfigured
            name never becomes a request to a guessed path.

    """
    return ROUTES[name]
