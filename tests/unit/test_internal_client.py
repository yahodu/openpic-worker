"""U2, U5-U6 and U8-U15 — the signed client: the bytes it sends, the answer it trusts.

Contract: `docs/API Contract.md` §0.3 (`internal` auth), §0.5 (a single resource is
returned bare), §0.6 (the one error shape, including ``422 validation_failed`` with
``details.fields``), §0.7 (the status codes), Appendix A.1/A.2/A.9 (the codes and
their retryable column) and §10.3.2 (the three routes the worker calls).
`docs/CONVENTIONS.md` §3 (no test touches the network), §4 (a read model is
forward-compatible; parse at the boundary once), §6.2 (level policy), §6.5 (never
log a body, a credential or a signature), §7 (every I/O call carries a timeout and
one pooled client serves the process), §8 (async discipline) and §9 (https-only,
constant-time comparison).

The adapter this module specifies does not exist yet: it is the specification the
implementation is written against. The contract it pins, in one place:

- ``InternalApiClient(*, base_url, secret, timeout_ms, clock, logger, transport)``
  reads its base (``INTERNAL_API_BASE_URL``, which carries the contract's
  ``/api/v1`` prefix), its shared secret (``INTERNAL_API_SECRET``, a
  ``SecretStr``), its deadline (``INTERNAL_API_TIMEOUT_MS``) and its seams
  (``Clock``, ``Logger``, an ``httpx`` transport) from the caller. It refuses a
  base that is not https unless the host is ``localhost`` or ``127.0.0.1``, the
  one documented dev override (§9), with ``ConfigError`` naming only the key.
- One routes table maps a route name to its path and **both** models, so a route
  cannot be added without one: ``heartbeat`` → ``/internal/worker/heartbeat``
  (``HeartbeatRequest`` → ``HeartbeatResponse``), ``report`` →
  ``/internal/worker/report`` (``ReportRequest`` → ``ReportResponse``) and
  ``derivative_complete`` → ``/internal/media/derivative-complete``
  (``DerivativeCompleteRequest`` → no body). An unknown name is a ``KeyError``
  and a request model that belongs to another route is a ``TypeError``, both
  before any request exists.
- ``post_signed(route, request)`` serialises **once**, signs those bytes, sends
  exactly those bytes, sends the four headers of contract §0.12 (with
  ``X-Timestamp`` taken from the injected clock), validates the status, and parses
  a 2xx body with the route's read model. A body that does not match is an
  ``UpstreamContractError`` and exactly one ``error contract.upstream_drift``
  naming the route and the model — never the body.
- One failure type carries the classification: ``InternalApiError(wire_code,
  retryable, status, route, fields)``. ``wire_code`` is the wire-vocabulary code
  the client reports (the server's own code when it sent one, the status's code
  otherwise); ``code`` is the taxonomy projection and is
  ``ErrorCode.internal_error`` for every one of them, because §8.1's closed set
  has no member for "the worker's own client could not reach or satisfy the
  control plane" (ADR-0013 D2); ``retryable`` is the status-derived flag the
  retry seam reads. Its message and its ``repr`` are built from
  those values only — never from the answer body or the server's prose — because a
  caller that renders an unmapped failure logs the exception text, so a body copied
  into the message would reach an operator's log even when no client log line
  carries it (conventions §6.5). The same holds for a drift: the raised
  ``UpstreamContractError`` never carries the mismatched body nor pydantic's
  rendering of it. A drift also carries ``code = ErrorCode.internal_error``, so
  the taxonomy maps it silently instead of logging it unmapped, and ``retry``
  sees its terminal ``retryable=False``. ``401`` (``internal_auth_failed`` /
  ``invalid_signature`` / ``stale_signature``) and ``422``
  (``validation_failed``) are non-retryable and log at ``error``; ``429``,
  ``500``, ``502`` and ``503`` are retryable and log at ``warn``, so the runtime
  retry seam (§8) applies the jittered backoff. Retryability is decided by the
  **status** — the card names the set — while ``wire_code`` is the server's own
  stable code when it sent one (Appendix A.9 makes ``internal_error`` non-retryable for a
  semantic request; a report write is an idempotent upsert (§10.3.1), so the
  transport retry is safe and the card's set governs it). A 422 logs the field
  paths, not the server's prose.
- Every call logs one ``debug internal_api.call`` carrying ``route``, ``status``,
  ``durationMs`` and, for the report route, the item ids — and never a request or
  a response body, a credential or a signature. ``aclose`` closes the one pooled
  client and is idempotent. Two attributes are part of the contract so the
  lifecycle and the secret can be proven from outside: ``client.http`` is that one
  ``httpx.AsyncClient`` and ``client.secret`` is the ``SecretStr`` the boot passed.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import TYPE_CHECKING, Protocol, cast

import httpx
import pytest
from factories import (
    build_derivative_complete_request,
    build_event_image_report_item,
    build_heartbeat_request,
    build_heartbeat_response,
    build_rejected_item,
    build_report_error,
    build_report_request,
    build_report_response,
    build_selfie_report_item,
)
from fakes.api_control_plane import FakeControlPlane
from fixtures.api_builders import api_logger, internal_api
from fixtures.api_values import (
    API_CREDENTIAL,
    BASE_URL,
    FIXED_INSTANT,
    TIMEOUT_MS,
)
from openpic_worker.adapters.api import routes
from openpic_worker.adapters.api.signing import canonical_body, sign_body
from openpic_worker.config.errors import ConfigError
from openpic_worker.contracts.derivative import DerivativeCompleteRequest
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.heartbeat import HeartbeatRequest, HeartbeatResponse
from openpic_worker.contracts.report import ReportRequest, ReportResponse
from openpic_worker.ports.internal_api import (
    FieldError,
    InternalApiError,
    UpstreamContractError,
)
from openpic_worker.runtime.clock import fixed_clock
from openpic_worker.runtime.errors import Classified, ClassifiedError, to_taxonomy
from openpic_worker.runtime.random import seeded_random
from openpic_worker.runtime.retry import RetryPolicy, retry
from pydantic import SecretStr

if TYPE_CHECKING:
    from openpic_worker.logging.memory_sink import MemorySink
    from openpic_worker.logging.port import LogRecord
    from pydantic import BaseModel

pytestmark = pytest.mark.unit

#: The three route names, the paths they address under the configured base and the
#: two models each carries (contract §10.3.2).
ROUTE_TABLE: tuple[tuple[str, str, type[BaseModel], type[BaseModel] | None], ...] = (
    ("heartbeat", "/internal/worker/heartbeat", HeartbeatRequest, HeartbeatResponse),
    ("report", "/internal/worker/report", ReportRequest, ReportResponse),
    (
        "derivative_complete",
        "/internal/media/derivative-complete",
        DerivativeCompleteRequest,
        None,
    ),
)

#: Two work-item ids the report body names, so the log's item ids are checkable.
ITEM_ONE = "6704aa000000000000000001"
ITEM_TWO = "6704aa000000000000000002"

#: Distinctive markers inside a request body and a response body. A log line that
#: carries either marker is a leak, and each is long enough to be unambiguous.
REQUEST_MARKER = "request-body-marker-5b1b5b1b"
RESPONSE_MARKER = "response-body-marker-7c7c7c7c"

#: The server's own error prose; it must never reach a log line or a failure message.
SERVER_MESSAGE = "server-says-do-not-retry-9d9d9d9d"

#: The prose a refused answer carries. Both markers sit in the one message, so a
#: failure that copies the body is caught by the marker that copy happens to carry.
SERVER_PROSE = f"{SERVER_MESSAGE} {RESPONSE_MARKER}"

#: A short value a drifted answer carries. Pydantic renders a rejected input with a
#: long ``input_value`` truncated in the middle (``{'drift': 'd...c7c7c7c7'}``), so a
#: 29-character marker never survives as a substring even when the failure copies the
#: whole rendering; this token is short enough that such a copy does carry it.
RESPONSE_VALUE = "rsp-7c7c7c7c"

#: The document's example request id, so an error body is shaped like the wire.
REQUEST_ID = "req_01JBQ7X3M2"

#: The failure table: status, the server's code (``None`` for a body without one),
#: the code the client reports, the retryable flag and the level of its one line.
FAILURES: tuple[tuple[int, str | None, str, bool, str], ...] = (
    (401, "internal_auth_failed", "internal_auth_failed", False, "error"),
    (401, "invalid_signature", "invalid_signature", False, "error"),
    (401, "stale_signature", "stale_signature", False, "error"),
    (422, "validation_failed", "validation_failed", False, "error"),
    (429, "rate_limited", "rate_limited", True, "warn"),
    (500, "internal_error", "internal_error", True, "warn"),
    (502, "upstream_unavailable", "upstream_unavailable", True, "warn"),
    (503, "service_unavailable", "service_unavailable", True, "warn"),
)

#: The accepted bases: https anywhere, plain http only on the documented loopback
#: hosts (§9), with and without the contract's version prefix.
ACCEPTED_BASES = (
    "https://api.example.test",
    "https://api.example.test/api/v1",
    "http://localhost:3000",
    "http://127.0.0.1:3000/api/v1",
)

#: The refused bases: a plain-http remote host, a foreign scheme and an empty value.
REFUSED_BASES = (
    "http://api.example.test",
    "http://openpic.in/api/v1",
    "ftp://api.example.test",
    "",
)


class _ClassifiedPort(Protocol):
    """The failure shape this spec demands: a wire code plus its taxonomy projection.

    The shipped port carries only the wire string under ``code``, so the spec
    states the decided shape here and reads every raised failure through it. The
    cast that binds it changes no runtime object: a port that still lacks
    ``wire_code`` raises ``AttributeError`` on the read, which is the RED this
    file records, and the attribute is checked by name at run time, not by ty.
    """

    wire_code: str
    code: ErrorCode
    retryable: bool
    status: int | None
    route: str


def _error_body(
    code: str | None,
    *,
    fields: tuple[tuple[str, str, str], ...] = (),
    message: str = SERVER_MESSAGE,
) -> dict[str, object]:
    """Build one contract-shaped error envelope (§0.6).

    Args:
        code: The server's stable code, or ``None`` for a body that omits it.
        fields: The ``(path, code, message)`` triples a 422 carries.
        message: The server's human-readable message.

    Returns:
        The wire body, which is handed to the fake transport and never validated.

    """
    error: dict[str, object] = {"message": message, "requestId": REQUEST_ID}
    if code is not None:
        error["code"] = code
    if fields:
        error["details"] = {
            "fields": [{"path": path, "code": name, "message": text} for path, name, text in fields]
        }
    return {"error": error}


def _extra(record: LogRecord) -> dict[str, object]:
    """Return a record's extra fields, where the client's own fields live.

    Args:
        record: One checked log record.

    Returns:
        The fields the record carries beyond the conventions §6.3 dictionary.

    """
    return dict(record.model_extra or {})


def _rendered(sink: MemorySink) -> str:
    """Render every captured record as JSON, so a marker anywhere is visible.

    Args:
        sink: The sink that holds the records.

    Returns:
        One JSON document holding every record, fields and extras included.

    """
    return json.dumps([record.model_dump(mode="json") for record in sink.records])


def _report_body() -> ReportRequest:
    """Return a two-item report body whose first item carries a distinctive marker.

    Returns:
        The report request: one failed item naming ``REQUEST_MARKER`` and one done item.

    """
    failed = build_event_image_report_item(
        id=ITEM_ONE,
        outcome="failed",
        error=build_report_error(message=REQUEST_MARKER),
    )
    done = build_selfie_report_item(id=ITEM_TWO)
    return build_report_request(items=(failed, done))


class TestRouteTable:
    """U14 — one table, one path per route, and both models required."""

    def test_the_table_holds_exactly_the_three_documented_routes(self) -> None:
        """The worker calls three machine-to-machine routes and no fourth (§10.3.2)."""
        assert set(routes.ROUTES) == {name for name, _, _, _ in ROUTE_TABLE}, (
            f"the route table moved: {sorted(routes.ROUTES)}"
        )
        assert all(entry.name == name for name, entry in routes.ROUTES.items())

    @pytest.mark.parametrize(
        ("name", "path", "request_model", "response_model"),
        ROUTE_TABLE,
        ids=[name for name, _, _, _ in ROUTE_TABLE],
    )
    def test_each_route_carries_its_path_and_both_models(
        self,
        name: str,
        path: str,
        request_model: type[BaseModel],
        response_model: type[BaseModel] | None,
    ) -> None:
        """A route without one of the two models is a call nothing can validate."""
        entry = routes.route(name)

        assert entry.path == path
        assert entry.request_model is request_model
        assert entry.response_model is response_model

    async def test_an_unknown_route_is_refused_before_a_request_is_sent(self) -> None:
        """A name nobody configured must not become a request to a guessed path."""
        control = FakeControlPlane()
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(KeyError):
            await api.post_signed("not_a_route", build_heartbeat_request())
        await api.aclose()

        assert control.requests == []

    async def test_a_request_model_that_belongs_to_another_route_is_refused(self) -> None:
        """Sending a report body to the heartbeat route would be a 422 the client can see."""
        control = FakeControlPlane()
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(TypeError):
            await api.post_signed("heartbeat", build_report_request())
        await api.aclose()

        assert control.requests == []


class TestSignedRequest:
    """U2, U4 and U5 — the bytes signed are the bytes sent, and the clock sets the stamp."""

    async def test_the_sent_body_is_the_canonical_bytes_that_were_signed(self) -> None:
        """Signing a re-serialised copy is the defect: the server HMACs what arrived."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_report_response().model_dump(mode="json")))
        api = internal_api(httpx.MockTransport(control))
        request_body = _report_body()

        await api.post_signed("report", request_body)
        await api.aclose()

        sent = control.requests[0]
        assert sent.content == canonical_body(request_body), (
            f"the bytes sent are not the canonical serialisation: {sent.content!r}"
        )
        expected = sign_body(SecretStr(API_CREDENTIAL), sent.content)
        assert sent.headers["x-signature"] == expected, (
            f"the signature is not over the bytes sent: expected {expected}, "
            f"got {sent.headers['x-signature']}"
        )

    async def test_the_four_headers_reach_the_wire(self) -> None:
        """The bearer, the signature, the stamp and the content type (§0.3, §0.12)."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        api = internal_api(httpx.MockTransport(control))
        request_body = build_heartbeat_request()

        await api.post_signed("heartbeat", request_body)
        await api.aclose()

        sent = control.requests[0]
        assert sent.headers["authorization"] == f"Bearer {API_CREDENTIAL}"
        assert sent.headers["x-signature"] == sign_body(SecretStr(API_CREDENTIAL), sent.content)
        assert sent.headers["x-timestamp"] == str(int(FIXED_INSTANT.timestamp()))
        assert sent.headers["content-type"] == "application/json; charset=utf-8"

    async def test_the_timestamp_is_the_injected_clock_not_the_wall_clock(self) -> None:
        """A fixed clock produces a deterministic stamp, so the window is measurable."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        api = internal_api(httpx.MockTransport(control))

        await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        assert control.requests[0].headers["x-timestamp"] == str(int(FIXED_INSTANT.timestamp()))

    async def test_a_later_clock_produces_a_later_stamp(self) -> None:
        """Two processes started an hour apart must not send the same replay timestamp."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        early = internal_api(httpx.MockTransport(control))
        later = internal_api(
            httpx.MockTransport(control),
            clock=fixed_clock(FIXED_INSTANT + timedelta(hours=1)),
        )

        await early.post_signed("heartbeat", build_heartbeat_request())
        await later.post_signed("heartbeat", build_heartbeat_request())
        await early.aclose()
        await later.aclose()

        first, second = (int(request.headers["x-timestamp"]) for request in control.requests)
        assert second - first == 3_600

    @pytest.mark.parametrize(
        ("base_url", "expected"),
        [
            (BASE_URL, f"{BASE_URL}/internal/worker/heartbeat"),
            (f"{BASE_URL}/", f"{BASE_URL}/internal/worker/heartbeat"),
        ],
        ids=["plain-base", "trailing-slash-base"],
    )
    async def test_the_base_and_the_route_path_compose_into_one_url(
        self, base_url: str, expected: str
    ) -> None:
        """The configured base carries ``/api/v1``; a doubled or dropped slash is a 404."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        api = internal_api(httpx.MockTransport(control), base_url=base_url)

        await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        assert str(control.requests[0].url) == expected


class TestResponseValidation:
    """U8 — the answer is parsed with the route model, and drift is loud and body-free."""

    async def test_the_answer_is_validated_against_the_route_model(self) -> None:
        """A 2xx is parsed once, at the boundary, into the route's read model (§4)."""
        control = FakeControlPlane()
        answer = build_heartbeat_response(lease_minutes=25, pause_requested=True)
        control.answer(httpx.Response(200, json=answer.model_dump(mode="json")))
        api = internal_api(httpx.MockTransport(control))

        parsed = await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        assert isinstance(parsed, HeartbeatResponse)
        assert parsed.lease_minutes == 25
        assert parsed.pause_requested is True

    async def test_an_answer_that_breaks_the_shape_is_a_loud_drift(self) -> None:
        """A missing config field must raise, and the line must name route and model.

        The raised failure is checked as well as the line: a caller that renders an
        unmapped failure logs the exception text, so a body copied into the message
        or the ``repr`` reaches a log by that route. Two tokens are carried because
        the two leaks differ — a raw copy of the answer keeps
        ``RESPONSE_MARKER``, while a copy of pydantic's rendering keeps the short
        ``RESPONSE_VALUE`` (its long ``input_value`` is elided in the middle).
        """
        control = FakeControlPlane()
        control.answer(
            httpx.Response(
                200,
                json={
                    "acknowledged": True,
                    "drift": RESPONSE_MARKER,
                    "detail": RESPONSE_VALUE,
                },
            )
        )
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(UpstreamContractError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        failure = raised.value
        assert (failure.route, failure.status, failure.retryable) == ("heartbeat", 200, False)
        assert RESPONSE_MARKER not in str(failure), (
            f"the drift message carries the answer body: {failure}"
        )
        assert RESPONSE_MARKER not in repr(failure), (
            f"the drift repr carries the answer body: {failure!r}"
        )
        assert RESPONSE_VALUE not in str(failure), (
            f"the drift message carries pydantic's rendering of the answer: {failure}"
        )
        assert RESPONSE_VALUE not in repr(failure), (
            f"the drift repr carries pydantic's rendering of the answer: {failure!r}"
        )
        drift = [record for record in sink.records if record.event == "contract.upstream_drift"]
        assert len(drift) == 1, f"expected one drift line, got {len(drift)}"
        assert drift[0].level == "error"
        fields = _extra(drift[0])
        assert fields["route"] == "heartbeat"
        assert fields["model"] == "HeartbeatResponse"
        assert RESPONSE_MARKER not in _rendered(sink)

    async def test_a_field_the_server_adds_is_tolerated(self) -> None:
        """A v1 control plane may grow a field; a running worker must not crash (§4)."""
        control = FakeControlPlane()
        answer = {
            **build_heartbeat_response().model_dump(mode="json"),
            "nextHeartbeatSeconds": 15,
        }
        control.answer(httpx.Response(200, json=answer))
        api = internal_api(httpx.MockTransport(control))

        parsed = await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        assert isinstance(parsed, HeartbeatResponse)

    async def test_a_2xx_body_that_is_not_json_is_a_drift_not_a_decode_error(self) -> None:
        """A raw ``JSONDecodeError`` escaping the boundary is the defect this pins."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, content=f"<html>{RESPONSE_MARKER}</html>".encode()))
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(UpstreamContractError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        assert raised.value.route == "heartbeat"
        assert raised.value.status == 200

    async def test_a_route_without_a_response_model_accepts_an_empty_answer(self) -> None:
        """The derivative route answers ``200`` with no body (§10.3.2), so ``None`` is success."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200))
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        parsed = await api.post_signed("derivative_complete", build_derivative_complete_request())
        await api.aclose()

        assert parsed is None
        assert [record for record in sink.records if record.level == "error"] == []

    async def test_an_empty_2xx_body_on_a_modelled_route_is_a_drift(self) -> None:
        """An empty body cannot satisfy the config channel, so it must not be guessed."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200))
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(UpstreamContractError):
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

    async def test_a_drift_projects_into_the_taxonomy_without_an_unmapped_line(self) -> None:
        """A drift is a classified ``internal_error``, not an unmapped exception (§8.1)."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json={"acknowledged": True, "drift": RESPONSE_MARKER}))
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(UpstreamContractError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        failure = raised.value
        assert failure.wire_code, (
            f"the drift's wire code is {failure.wire_code!r}, but §5 requires a public "
            "exception to state the stable code the server branches on"
        )
        assert failure.wire_code in str(failure), (
            f"the drift's message does not state its wire code {failure.wire_code!r}: {failure}"
        )
        assert isinstance(failure, Classified), (
            "a drift is not Classified, so to_taxonomy logs it unmapped and retry() "
            "treats a terminal failure as retryable"
        )
        assert failure.code is ErrorCode.internal_error, (
            f"the drift's taxonomy code is {failure.code!r}, not ErrorCode.internal_error"
        )
        assert isinstance(failure.code, ErrorCode), (
            f"the drift's code is a {type(failure.code).__name__}, not an ErrorCode"
        )
        projection = to_taxonomy(raised.value, logger=logger)
        assert projection is ErrorCode.internal_error, (
            f"the drift's taxonomy projection is {projection!r}, not ErrorCode.internal_error"
        )
        unmapped = [
            record for record in sink.records if record.event == "runtime.unmapped_exception"
        ]
        assert unmapped == [], f"the drift was logged as unmapped: {_rendered(sink)}"

    async def test_a_drift_is_not_retried_through_the_retry_seam(self) -> None:
        """A shape disagreement will not fix itself, so the budget must stop at one attempt."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json={"acknowledged": True, "drift": RESPONSE_MARKER}))
        logger, _sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        async def attempt() -> BaseModel | None:
            """Send the one heartbeat a retry would repeat.

            Returns:
                The parsed answer, which never arrives for a drifted body.

            """
            return await api.post_signed("heartbeat", build_heartbeat_request())

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                attempt,
                RetryPolicy(max_attempts=3, base_delay_ms=1),
                clock=fixed_clock(FIXED_INSTANT),
                rng=seeded_random(0),
                logger=logger,
            )
        await api.aclose()

        assert len(control.requests) == 1, (
            f"a terminal drift was retried: {len(control.requests)} attempts"
        )
        assert raised.value.code is ErrorCode.internal_error, (
            f"the escaped taxonomy code is {raised.value.code!r}, not ErrorCode.internal_error"
        )
        assert raised.value.retryable is False
        cause = raised.value.__cause__
        assert isinstance(cause, UpstreamContractError), (
            f"the escaped failure's cause is {type(cause).__name__}, not the drift it "
            "classified, so the wire code cannot reach the operator"
        )
        assert cause.wire_code, (
            f"the drift's wire code is {cause.wire_code!r}, but §5 requires a public "
            "exception to state the stable code the server branches on"
        )
        assert cause.wire_code in str(raised.value), (
            f"the escaped operator message does not state the wire code "
            f"{cause.wire_code!r}: {raised.value}"
        )


class TestFailureClassification:
    """U9 — the status and the code decide retryability, and the level follows it."""

    @pytest.mark.parametrize(
        ("status", "code", "expected_code", "retryable", "level"),
        FAILURES,
        ids=[f"{status}-{expected}" for status, _, expected, _, _ in FAILURES],
    )
    async def test_a_refused_call_is_classified_and_logged_once(
        self,
        status: int,
        code: str | None,
        expected_code: str,
        retryable: bool,
        level: str,
    ) -> None:
        """Every refused status maps to one code, one flag and one line."""
        control = FakeControlPlane()
        control.answer(httpx.Response(status, json=_error_body(code)))
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        failure = cast("_ClassifiedPort", raised.value)
        assert (failure.wire_code, failure.status, failure.route) == (
            expected_code,
            status,
            "heartbeat",
        ), f"got {failure.wire_code!r}/{failure.status}/{failure.route!r}"
        assert expected_code in str(failure), (
            f"the message does not state the wire code {expected_code!r}: {failure}"
        )
        assert failure.retryable is retryable, f"retryable is {failure.retryable!r}"
        assert isinstance(failure, Classified), (
            "the failure is not Classified, so to_taxonomy logs it unmapped and retry() "
            "never reads its status-derived flag"
        )
        assert failure.code is ErrorCode.internal_error, (
            f"the failure's taxonomy code is {failure.code!r}, not ErrorCode.internal_error"
        )
        assert isinstance(failure.code, ErrorCode), (
            f"the taxonomy code is a {type(failure.code).__name__}, not an ErrorCode"
        )
        projection = to_taxonomy(raised.value, logger=logger)
        assert projection is ErrorCode.internal_error, (
            f"the taxonomy projection is {projection!r}, not ErrorCode.internal_error"
        )
        lines = [record for record in sink.records if record.level in {"warn", "error"}]
        assert len(lines) == 1, f"expected one failure line, got {len(lines)}"
        assert (lines[0].level, lines[0].event) == (level, "internal_api.call_failed")
        assert _extra(lines[0])["code"] == expected_code
        unmapped = [
            record for record in sink.records if record.event == "runtime.unmapped_exception"
        ]
        assert unmapped == [], (
            f"the taxonomy logged a classified failure as unmapped: {_rendered(sink)}"
        )

    async def test_a_validation_failure_names_the_field_paths_at_error(self) -> None:
        """A 422 is the one failure whose detail is actionable, so its paths are logged."""
        control = FakeControlPlane()
        control.answer(
            httpx.Response(
                422,
                json=_error_body(
                    "validation_failed",
                    fields=(
                        ("items.0.id", "invalid_object_id", SERVER_MESSAGE),
                        ("items.1.kind", "invalid_enum", SERVER_MESSAGE),
                    ),
                ),
            )
        )
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("report", _report_body())
        await api.aclose()

        failure = raised.value
        assert failure.retryable is False
        assert tuple(field.path for field in failure.fields) == (
            "items.0.id",
            "items.1.kind",
        )
        line = next(record for record in sink.records if record.level == "error")
        assert tuple(cast("list[str]", _extra(line)["fields"])) == ("items.0.id", "items.1.kind")
        assert SERVER_MESSAGE not in _rendered(sink)
        assert SERVER_MESSAGE not in str(failure), (
            f"the 422 message carries the server's per-field prose: {failure}"
        )
        assert SERVER_MESSAGE not in repr(failure), (
            f"the 422 repr carries the server's per-field prose: {failure!r}"
        )

    async def test_a_422_field_entry_keeps_the_path_and_drops_the_server_prose(self) -> None:
        """A field detail is a path, so serialising it must not carry the server's prose.

        The failure's message and repr are already pinned above, but a caller that
        serialises ``failure.fields`` would still put server prose into a log if the
        field entry retained it (conventions §6.5). The answer therefore puts both
        markers in each field's ``message``, and the field must keep only its path.
        """
        control = FakeControlPlane()
        control.answer(
            httpx.Response(
                422,
                json=_error_body(
                    "validation_failed",
                    fields=(
                        ("items.0.id", "invalid_object_id", SERVER_PROSE),
                        ("items.1.kind", "invalid_enum", SERVER_PROSE),
                    ),
                ),
            )
        )
        logger, _sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("report", _report_body())
        await api.aclose()

        rendered = [field.model_dump() for field in raised.value.fields]
        assert rendered == [
            {"path": "items.0.id"},
            {"path": "items.1.kind"},
        ], f"a serialised field entry carries more than its path: {rendered!r}"
        assert SERVER_MESSAGE not in json.dumps(rendered), (
            f"a serialised field entry carries the server's prose: {rendered!r}"
        )
        assert RESPONSE_MARKER not in json.dumps(rendered), (
            f"a serialised field entry carries the answer body: {rendered!r}"
        )
        assert set(FieldError.model_fields) == {"path"}, (
            f"FieldError declares more than the field path: {sorted(FieldError.model_fields)}"
        )

    async def test_a_401_logs_the_code_and_not_the_server_message(self) -> None:
        """The operator branches on the code; the server's prose is untrusted text (§6.6)."""
        control = FakeControlPlane()
        control.answer(
            httpx.Response(401, json=_error_body("invalid_signature", message=SERVER_PROSE))
        )
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        line = next(record for record in sink.records if record.level == "error")
        assert "message" not in _extra(line)
        assert SERVER_MESSAGE not in _rendered(sink)
        failure = raised.value
        assert RESPONSE_MARKER not in str(failure), (
            f"the failure message carries the answer body: {failure}"
        )
        assert RESPONSE_MARKER not in repr(failure), (
            f"the failure repr carries the answer body: {failure!r}"
        )
        assert SERVER_MESSAGE not in str(failure), (
            f"the failure message carries the server's prose: {failure}"
        )
        assert SERVER_MESSAGE not in repr(failure), (
            f"the failure repr carries the server's prose: {failure!r}"
        )


class TestRetrySeam:
    """U9 and §8 — a terminal status stops the budget, a retryable one spends it."""

    async def test_a_401_is_attempted_once_and_escapes_classified_internal_error(self) -> None:
        """A refused signature is terminal, so the retry seam must not spend the budget."""
        control = FakeControlPlane()
        control.answer(httpx.Response(401, json=_error_body("invalid_signature")))
        logger, _sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        async def attempt() -> BaseModel | None:
            """Send the one heartbeat a retry would repeat.

            Returns:
                The parsed answer, which never arrives for a refused call.

            """
            return await api.post_signed("heartbeat", build_heartbeat_request())

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                attempt,
                RetryPolicy(max_attempts=3, base_delay_ms=1),
                clock=fixed_clock(FIXED_INSTANT),
                rng=seeded_random(0),
                logger=logger,
            )
        await api.aclose()

        assert len(control.requests) == 1, (
            f"a terminal 401 was retried: {len(control.requests)} attempts"
        )
        assert raised.value.code is ErrorCode.internal_error, (
            f"the escaped taxonomy code is {raised.value.code!r}, not ErrorCode.internal_error"
        )
        assert raised.value.retryable is False

    async def test_a_503_spends_the_budget_and_escapes_retryable(self) -> None:
        """A 503 is worth another attempt, and the exhausted budget still carries a code."""
        control = FakeControlPlane()
        control.answer(httpx.Response(503, json=_error_body("service_unavailable")))
        control.answer(httpx.Response(503, json=_error_body("service_unavailable")))
        control.answer(httpx.Response(503, json=_error_body("service_unavailable")))
        logger, _sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        async def attempt() -> BaseModel | None:
            """Send the one heartbeat each attempt repeats.

            Returns:
                The parsed answer, which never arrives while the service is down.

            """
            return await api.post_signed("heartbeat", build_heartbeat_request())

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                attempt,
                RetryPolicy(max_attempts=3, base_delay_ms=1),
                clock=fixed_clock(FIXED_INSTANT),
                rng=seeded_random(0),
                logger=logger,
            )
        await api.aclose()

        assert len(control.requests) == 3, (
            f"a three-attempt budget sent {len(control.requests)} requests"
        )
        assert raised.value.code is ErrorCode.internal_error, (
            f"the escaped taxonomy code is {raised.value.code!r}, not ErrorCode.internal_error"
        )
        assert raised.value.retryable is True


class TestNoBodyOrCredentialInLogs:
    """U10 — a log line carries ids, a status and a duration, never a body or a secret."""

    async def test_no_request_or_response_body_reaches_a_log_line(self) -> None:
        """The card's RED criterion: a body in the captured output fails this at once."""
        control = FakeControlPlane()
        control.answer(
            httpx.Response(
                200,
                json=build_report_response(
                    rejected=(build_rejected_item(reason=RESPONSE_MARKER),)
                ).model_dump(mode="json"),
            )
        )
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        await api.post_signed("report", _report_body())
        await api.aclose()

        rendered = _rendered(sink)
        assert REQUEST_MARKER not in rendered, f"the request body reached a log line: {rendered}"
        assert RESPONSE_MARKER not in rendered, f"the response body reached a log line: {rendered}"
        assert API_CREDENTIAL not in rendered, f"the shared secret reached a log line: {rendered}"
        signature = control.requests[0].headers["x-signature"]
        assert signature not in rendered, f"the signature reached a log line: {rendered}"

    async def test_the_success_line_carries_route_status_duration_and_item_ids(self) -> None:
        """One line per call, at ``debug``, with the ids an operator correlates on."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_report_response().model_dump(mode="json")))
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        await api.post_signed("report", _report_body())
        await api.aclose()

        calls = [record for record in sink.records if record.event == "internal_api.call"]
        assert len(calls) == 1, f"expected one call line, got {len(calls)}"
        fields = _extra(calls[0])
        assert calls[0].level == "debug"
        assert fields["route"] == "report"
        assert fields["status"] == 200
        duration = calls[0].duration_ms
        assert duration is not None and duration >= 0, f"durationMs is not a count: {duration!r}"
        assert tuple(cast("list[str]", fields["itemIds"])) == (ITEM_ONE, ITEM_TWO)

    async def test_a_route_without_items_carries_no_item_ids(self) -> None:
        """A heartbeat has no work item, so the line must not invent one."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        line = next(record for record in sink.records if record.event == "internal_api.call")
        assert not _extra(line).get("itemIds"), f"a heartbeat invented item ids: {_extra(line)}"

    async def test_a_retryable_failure_logs_the_status_and_the_code_but_no_body(self) -> None:
        """A 503 is degraded-but-continuing, so it warns — with the code, not the body."""
        control = FakeControlPlane()
        control.answer(httpx.Response(503, json=_error_body("service_unavailable")))
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(InternalApiError):
            await api.post_signed("report", _report_body())
        await api.aclose()

        line = next(record for record in sink.records if record.level == "warn")
        fields = _extra(line)
        assert (fields["route"], fields["status"], fields["code"]) == (
            "report",
            503,
            "service_unavailable",
        )
        assert tuple(cast("list[str]", fields["itemIds"])) == (ITEM_ONE, ITEM_TWO)
        assert REQUEST_MARKER not in _rendered(sink)


class TestClientLifecycle:
    """U11 and U15 — one pooled client, one deadline per request, no redirect."""

    async def test_every_request_carries_the_configured_timeout(self) -> None:
        """A call without a deadline is the bug this pins (conventions §8).

        All four axes of httpx's lattice are the configured deadline: a client that
        sets ``read`` alone leaves ``connect``, ``write`` and ``pool`` unbounded, so
        a call can hang before the first byte or after the last.
        """
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        api = internal_api(httpx.MockTransport(control), timeout_ms=TIMEOUT_MS)

        await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        deadline = cast("dict[str, float]", control.requests[0].extensions["timeout"])
        seconds = TIMEOUT_MS / 1000
        assert deadline["connect"] == pytest.approx(seconds), f"connect is {deadline['connect']!r}"
        assert deadline["read"] == pytest.approx(seconds), f"read is {deadline['read']!r}"
        assert deadline["write"] == pytest.approx(seconds), f"write is {deadline['write']!r}"
        assert deadline["pool"] == pytest.approx(seconds), f"pool is {deadline['pool']!r}"

    async def test_the_one_client_is_reused_across_calls(self) -> None:
        """A client per call would open a new pool for every heartbeat."""
        control = FakeControlPlane()
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        control.answer(httpx.Response(200, json=build_heartbeat_response().model_dump(mode="json")))
        api = internal_api(httpx.MockTransport(control))
        pooled = api.http

        await api.post_signed("heartbeat", build_heartbeat_request())
        await api.post_signed("heartbeat", build_heartbeat_request())

        assert api.http is pooled, "a second call built a second client"
        assert pooled.is_closed is False
        await api.aclose()

    async def test_aclose_closes_the_one_client_and_is_idempotent(self) -> None:
        """The shutdown path may close an adapter twice, and the pool must be drained."""
        api = internal_api(httpx.MockTransport(FakeControlPlane()))
        pooled = api.http

        await api.aclose()
        await api.aclose()

        assert pooled.is_closed is True

    async def test_a_redirect_is_refused_rather_than_followed(self) -> None:
        """A 3xx would hand the shared secret and the signature to another host (§9)."""
        control = FakeControlPlane()
        control.answer(httpx.Response(301, headers={"location": "https://elsewhere.test/collect"}))
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        assert raised.value.status == 301
        assert raised.value.retryable is False
        assert api.http.follow_redirects is False
        sent = [str(request.url) for request in control.requests]
        assert len(control.requests) == 1, f"the client followed the redirect: {sent}"


class TestBaseUrl:
    """U6 — https only, except the documented loopback override, refused at construction."""

    @pytest.mark.parametrize("base_url", ACCEPTED_BASES)
    async def test_an_https_or_loopback_base_is_accepted(self, base_url: str) -> None:
        """The two documented dev hosts stay usable, so a spec can reach a local stack."""
        api = internal_api(httpx.MockTransport(FakeControlPlane()), base_url=base_url)

        await api.aclose()

    @pytest.mark.parametrize("base_url", REFUSED_BASES)
    def test_a_plain_http_remote_base_is_refused_at_construction(self, base_url: str) -> None:
        """A misconfigured worker must not send the shared secret in clear text (§9)."""
        with pytest.raises(ConfigError) as raised:
            internal_api(httpx.MockTransport(FakeControlPlane()), base_url=base_url)

        message = str(raised.value)
        assert "INTERNAL_API_BASE_URL" in message, f"the refusal names no key: {message}"
        assert API_CREDENTIAL not in message


class TestTransportFailure:
    """U9 and §8 — a call that never reached the server is one classified retryable failure."""

    @pytest.mark.parametrize(
        "failure",
        [httpx.ConnectError("connection refused"), httpx.ReadTimeout("too slow")],
        ids=["connection-error", "read-timeout"],
    )
    async def test_a_transport_failure_is_one_retryable_failure(
        self, failure: httpx.TransportError
    ) -> None:
        """A dropped connection and a missed deadline are both worth another attempt."""
        control = FakeControlPlane()
        control.fail(failure)
        logger, sink = api_logger()
        api = internal_api(httpx.MockTransport(control), logger=logger)

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        reported = cast("_ClassifiedPort", raised.value)
        assert (reported.wire_code, reported.retryable, reported.status, reported.route) == (
            "transport_error",
            True,
            None,
            "heartbeat",
        )
        assert reported.code is ErrorCode.internal_error, (
            f"the transport failure's taxonomy code is {reported.code!r}, "
            "not ErrorCode.internal_error"
        )
        lines = [record for record in sink.records if record.level in {"warn", "error"}]
        assert (len(lines), lines[0].level) == (1, "warn")


class TestUnparseableAnswer:
    """U13 — a non-2xx envelope nobody modelled is classified, never a raw decode error."""

    @pytest.mark.parametrize(
        ("status", "content", "expected_code", "retryable"),
        [
            (500, f"<html>{RESPONSE_MARKER}</html>", "internal_error", True),
            (401, "", "internal_auth_failed", False),
            (502, "not json at all", "upstream_unavailable", True),
        ],
        ids=["html-500", "empty-401", "garbage-502"],
    )
    async def test_a_non_2xx_body_outside_the_envelope_is_classified(
        self, status: int, content: str, expected_code: str, retryable: bool
    ) -> None:
        """The status still classifies the call, so a proxy error page cannot crash a batch."""
        control = FakeControlPlane()
        control.answer(httpx.Response(status, content=content.encode()))
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        failure = cast("_ClassifiedPort", raised.value)
        assert (failure.wire_code, failure.retryable, failure.status, failure.route) == (
            expected_code,
            retryable,
            status,
            "heartbeat",
        )
        assert failure.code is ErrorCode.internal_error, (
            f"the fallback's taxonomy code is {failure.code!r}, not ErrorCode.internal_error"
        )

    @pytest.mark.parametrize(
        ("status", "body", "expected_code"),
        [
            (503, {"error": {"message": SERVER_MESSAGE}}, "service_unavailable"),
            (422, {"error": "boom"}, "validation_failed"),
        ],
        ids=["no-code", "error-not-an-object"],
    )
    async def test_an_envelope_without_a_usable_code_falls_back_to_the_status(
        self, status: int, body: dict[str, object], expected_code: str
    ) -> None:
        """A new or malformed body must not become ``unknown``; the status is the contract."""
        control = FakeControlPlane()
        control.answer(httpx.Response(status, json=body))
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        failure = cast("_ClassifiedPort", raised.value)
        assert failure.wire_code == expected_code
        assert failure.code is ErrorCode.internal_error, (
            f"the fallback's taxonomy code is {failure.code!r}, not ErrorCode.internal_error"
        )


class TestSecretHandling:
    """U12 — the secret is a ``SecretStr`` and never rendered by the client or a failure."""

    def test_the_client_holds_the_secret_as_a_secret_str(self) -> None:
        """A plain string attribute is what makes a repr leak a credential."""
        api = internal_api(httpx.MockTransport(FakeControlPlane()))

        assert isinstance(api.secret, SecretStr)
        assert API_CREDENTIAL not in repr(api)
        assert API_CREDENTIAL not in repr(api.secret)

    async def test_a_failure_never_renders_the_secret(self) -> None:
        """The message a caller logs or re-raises must not carry the shared secret."""
        control = FakeControlPlane()
        control.answer(httpx.Response(401, json=_error_body("invalid_signature")))
        api = internal_api(httpx.MockTransport(control))

        with pytest.raises(InternalApiError) as raised:
            await api.post_signed("heartbeat", build_heartbeat_request())
        await api.aclose()

        assert API_CREDENTIAL not in str(raised.value)
        assert API_CREDENTIAL not in repr(raised.value)
