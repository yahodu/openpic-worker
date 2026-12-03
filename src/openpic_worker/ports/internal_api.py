"""The internal-API contract: the two failures one signed call can raise.

Contract: `docs/API Contract.md` §0.3 (the `internal` auth — `Authorization:
Bearer <INTERNAL_API_SECRET>` plus `X-Signature: sha256=<hex>` over the raw body
and `X-Timestamp` within ±300 s) and §10.3.2 (the three routes the worker calls),
`docs/CONVENTIONS.md` §6.5 (no body, credential or signature in a log line or an
exception message) and §8.1 (the taxonomy a failure is mapped into).

Every failure carries two codes. `wire_code` is the control plane's own
wire-vocabulary code — the server's code when it sent one, the status's code
otherwise. `code` is that failure projected into §8.1's closed taxonomy: every
one of the ten wire codes projects to `ErrorCode.internal_error`, because no
§8.1 member names "the worker's client could not reach or satisfy the control
plane" (ADR-0013 D2). `retryable` therefore carries the real signal: it is
decided by the status, and the retry seam reads it. In a log record `err.code`
is the taxonomy code, while the client's failure line's top-level `code` field
is the wire code.

Nothing outside this module names a status code or a wire code: an adapter
classifies one answer into one `InternalApiError`, and the caller branches on
`wire_code`, `code`, `retryable`, `status` and `route`. The message is built
from those values only, so a hostile or oversized body can never reach an
operator's log or a traceback through a raise.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from openpic_worker.contracts.errors import ErrorCode

__all__ = ["FieldError", "InternalApiError", "UpstreamContractError"]


class FieldError(BaseModel):
    """One `details.fields` entry a `422 validation_failed` names (contract §0.6).

    Only the field path is kept: the server's per-field prose is untrusted text
    that no log line or exception message may carry (conventions §6.5).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    path: str


class InternalApiError(Exception):
    """One classified control-plane failure.

    `wire_code` is the server's own stable code when it sent one and the
    status's default otherwise; `code` is that failure projected into the §8.1
    taxonomy, which is `internal_error` for every wire code (ADR-0013 D2);
    `retryable` is decided by the status (the card's `429`/`500`/`502`/`503`
    set) so the runtime retry seam applies its backoff.
    """

    code: ErrorCode = ErrorCode.internal_error

    def __init__(
        self,
        wire_code: str,
        *,
        retryable: bool,
        status: int | None,
        route: str,
        fields: tuple[FieldError, ...] = (),
    ) -> None:
        """Bind the classification and a value-free operator message.

        Args:
            wire_code: The wire code the failure is reported under.
            retryable: Whether another attempt is worth making.
            status: The HTTP status, or ``None`` when no answer arrived.
            route: The route name, never the URL or the body.
            fields: The `422` field paths, empty for every other failure.

        """
        super().__init__(f"internal api route {route} failed: status {status}, code {wire_code}")
        self.wire_code = wire_code
        self.retryable = retryable
        self.status = status
        self.route = route
        self.fields = fields


class UpstreamContractError(InternalApiError):
    """A 2xx answer that does not match the route's read model (a loud drift).

    A drift is never retried: the worker and the control plane disagree on the
    shape, and a second identical request would receive the same body.
    """

    def __init__(self, *, route: str, status: int, model: str) -> None:
        """Build the drift from the route, the matched status and the model name.

        Args:
            route: The route name the answer belonged to.
            status: The 2xx status the answer carried.
            model: The read model's name; the only detail the message carries.

        """
        super().__init__("upstream_contract_drift", retryable=False, status=status, route=route)
        self.model = model
