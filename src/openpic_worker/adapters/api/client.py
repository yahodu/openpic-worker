"""The signed control-plane client: one pooled connection, one classification.

Contract: `docs/API Contract.md` §0.3 (the `internal` auth and the ±300 s window),
§0.5 (a single resource is returned bare), §0.6 (the one error shape, including
`422 validation_failed` with `details.fields`), §0.7 (the status codes) and
§10.3.2 (the three routes the worker calls), and `docs/CONVENTIONS.md` §4 (parse
at the boundary once), §6.2/§6.5 (level policy; a body, a credential or a
signature never reaches a log line), §7 (one pooled client per process, every
call carries a timeout) and §9 (https-only outside the documented loopback).

`post_signed` serialises once, signs those exact bytes, sends those exact bytes,
classifies the status and parses a 2xx body with the route's read model. A body
that does not match is a loud `UpstreamContractError` with one
`contract.upstream_drift` line naming the route and the model — never the body.
Retryability is decided by the status (the card's `429`/`500`/`502`/`503` set),
while `wire_code` is the server's own stable code when it sent one; a `422` logs
the field paths and never the server's prose.

The secret, the clock, the logger and the transport are all injected, so no
client, clock or sink is module-level state and a spec owns every seam.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel, ConfigDict

from openpic_worker.adapters.api import routes
from openpic_worker.adapters.api.signing import build_headers, canonical_body
from openpic_worker.config.errors import ConfigError
from openpic_worker.ports.internal_api import (
    FieldError,
    InternalApiError,
    UpstreamContractError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import SecretStr

    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock

__all__ = ["InternalApiClient"]

#: The scheme a base must carry, and the one plain-http hosts the dev stack uses.
_HTTPS_SCHEME = "https"
_HTTP_SCHEME = "http"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1"})
_BASE_URL_REASON = "must be an https URL or a plain-http loopback URL"

#: The statuses another attempt can fix (the card's set); `wire_code` is the
#: server's own code when it sent one, and the status's code when it did not.
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503})
_STATUS_CODES: dict[int, str] = {
    401: "internal_auth_failed",
    422: "validation_failed",
    429: "rate_limited",
    500: "internal_error",
    502: "upstream_unavailable",
    503: "service_unavailable",
}
_FALLBACK_CODE = "internal_error"
_TRANSPORT_CODE = "transport_error"

#: The two events a call reports on (conventions §6.4).
_CALL_EVENT = "internal_api.call"
_FAILED_EVENT = "internal_api.call_failed"
_DRIFT_EVENT = "contract.upstream_drift"


class _WireField(BaseModel):
    """One `details.fields` entry, read only for its path (contract §0.6)."""

    model_config = ConfigDict(extra="ignore")

    path: str


class _WireDetails(BaseModel):
    """The `details` object a `422` carries; only its field paths are read."""

    model_config = ConfigDict(extra="ignore")

    fields: tuple[_WireField, ...] = ()


class _WireError(BaseModel):
    """The `error` object of §0.6, read leniently so a new body still classifies."""

    model_config = ConfigDict(extra="ignore")

    code: str | None = None
    details: _WireDetails | None = None


class _WireEnvelope(BaseModel):
    """The one error envelope the control plane sends (contract §0.6)."""

    model_config = ConfigDict(extra="ignore")

    error: _WireError | None = None


def _checked_base_url(base_url: str) -> str:
    """Return the base without a trailing slash, or refuse it at construction.

    Args:
        base_url: The configured base (`INTERNAL_API_BASE_URL`).

    Returns:
        The base, so a route path joins it with exactly one slash.

    Raises:
        ConfigError: When the base is not https and not the documented loopback
            override, so the shared secret cannot be sent in clear text.

    """
    parts = httpx.URL(base_url)
    allowed = parts.scheme == _HTTPS_SCHEME or (
        parts.scheme == _HTTP_SCHEME and parts.host in _LOOPBACK_HOSTS
    )
    if not allowed or not parts.host:
        raise ConfigError([("INTERNAL_API_BASE_URL", _BASE_URL_REASON)])
    return base_url.rstrip("/")


def _envelope(content: bytes) -> _WireError | None:
    """Return the parsed error envelope, or ``None`` when the body is outside it.

    Args:
        content: The non-2xx body, which is never logged.

    Returns:
        The error object, or ``None`` for an empty, non-JSON or wrongly-shaped
        body, which the status alone then classifies.

    """
    try:
        return _WireEnvelope.model_validate_json(content).error
    except ValueError:
        return None


def _classify(status: int, content: bytes, route: str) -> InternalApiError:
    """Classify one non-2xx answer into the failure the caller branches on.

    Args:
        status: The HTTP status.
        content: The body the error envelope is read from; never logged.
        route: The route name the call used.

    Returns:
        The failure: the wire code when the envelope carried one, else the
        status's code, with retryability decided by the status.

    """
    error = _envelope(content)
    wire_code = _STATUS_CODES.get(status, _FALLBACK_CODE)
    if error is not None and error.code is not None:
        wire_code = error.code
    details = error.details if error is not None else None
    fields = (
        tuple(FieldError(path=field.path) for field in details.fields)
        if details is not None
        else ()
    )
    return InternalApiError(
        wire_code=wire_code,
        retryable=status in _RETRYABLE_STATUSES,
        status=status,
        route=route,
        fields=fields,
    )


class InternalApiClient:
    """The one signed client every machine-to-machine call goes through.

    Every seam is keyword-only, so no client, clock or sink is reachable as
    module-level state (conventions §3, §7).
    """

    def __init__(
        self,
        *,
        base_url: str,
        secret: SecretStr,
        timeout_ms: int,
        clock: Clock,
        logger: Logger,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Check the base, then build the one pooled client over the seams.

        Args:
            base_url: The configured base (`INTERNAL_API_BASE_URL`).
            secret: The shared secret (`INTERNAL_API_SECRET`), never logged.
            timeout_ms: The deadline of one call (`INTERNAL_API_TIMEOUT_MS`).
            clock: The clock `X-Timestamp` and the duration are read from.
            logger: The port every line is emitted through.
            transport: The HTTP transport; ``None`` builds the real one.

        Raises:
            ConfigError: When the base is not https or the documented loopback.

        """
        self._base_url = _checked_base_url(base_url)
        self.secret = secret
        self._timeout_seconds = timeout_ms / 1000
        self._clock = clock
        self._logger = logger
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_seconds),
            follow_redirects=False,
            transport=transport,
        )

    async def post_signed(self, route: str, request: BaseModel) -> BaseModel | None:
        """Sign one request, send exactly those bytes and validate the answer.

        Args:
            route: The route name; an unknown name is refused before any request.
            request: The route's own request model; a foreign model is refused
                before any request exists.

        Returns:
            The parsed response model, or ``None`` for a route that answers no
            body.

        Raises:
            KeyError: When the route name is not in the table.
            TypeError: When the request model belongs to another route.
            InternalApiError: When the call is refused or no answer arrived.
            UpstreamContractError: When a 2xx body does not match its model.

        """
        entry = routes.route(route)
        if not isinstance(request, entry.request_model):
            message = f"route {route} carries a {entry.request_model.__name__} request"
            raise TypeError(message)
        body = canonical_body(request)
        timestamp = int(self._clock.now().timestamp())
        headers = build_headers(secret=self.secret, body=body, timestamp=timestamp)
        started = self._clock.monotonic()
        try:
            answer = await self.http.post(
                f"{self._base_url}{entry.path}",
                content=body,
                headers=headers,
                timeout=self._timeout_seconds,
            )
        except httpx.TransportError as failure:
            self._logger.log("warn", _FAILED_EVENT, route=route, code=_TRANSPORT_CODE)
            raise InternalApiError(
                wire_code=_TRANSPORT_CODE, retryable=True, status=None, route=route
            ) from failure
        duration_ms = int((self._clock.monotonic() - started) * 1000)
        items = self._items(entry, request)
        if answer.is_success:
            parsed = self._parse(entry, answer)
            self._logger.debug(
                _CALL_EVENT,
                route=route,
                status=answer.status_code,
                durationMs=duration_ms,
                **items,
            )
            return parsed
        error = _classify(answer.status_code, answer.content, route)
        self._logger.log(
            "warn" if error.retryable else "error",
            _FAILED_EVENT,
            route=route,
            status=answer.status_code,
            code=error.wire_code,
            **items,
            **({"fields": [field.path for field in error.fields]} if error.fields else {}),
        )
        raise error

    async def aclose(self) -> None:
        """Close the one pooled client; the shutdown path may call this twice."""
        await self.http.aclose()

    def _parse(self, entry: routes.Route, answer: httpx.Response) -> BaseModel | None:
        """Return the answer parsed with the route's read model.

        Args:
            entry: The route the answer belongs to.
            answer: The 2xx response.

        Returns:
            The parsed model, or ``None`` when the route documents no body.

        Raises:
            UpstreamContractError: When the body does not match the model, after
                exactly one `contract.upstream_drift` line naming the model.

        """
        model = entry.response_model
        if model is None:
            return None
        try:
            return model.model_validate_json(answer.content)
        except ValueError:
            self._logger.log("error", _DRIFT_EVENT, route=entry.name, model=model.__name__)
            # The pydantic failure carries the body's values; suppress it so the
            # cause cannot leak through a traceback (conventions §6.5).
            raise UpstreamContractError(
                route=entry.name, status=answer.status_code, model=model.__name__
            ) from None

    def _items(self, entry: routes.Route, request: BaseModel) -> Mapping[str, object]:
        """Return the `itemIds` field the success or failure line may carry.

        Args:
            entry: The route the call used.
            request: The request body the ids are read from.

        Returns:
            The ids for a route that names them, and no field otherwise.

        """
        ids = entry.item_ids(request) if entry.item_ids is not None else ()
        return {"itemIds": list(ids)} if ids else {}
