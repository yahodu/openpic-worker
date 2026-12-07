"""The control plane's stub: three signed routes, one recorded request log.

Contract: `docs/API Contract.md` §0.3 (the ``internal`` auth the worker signs with:
the bearer secret, ``X-Signature: sha256=<hex>`` over the raw body and the
``X-Timestamp`` stamp), §0.6 (the one error envelope), §10.3.2 (the heartbeat answer
is the worker's config channel, the report route owns the terminal
``processing.status``, and the derivative route answers 200 with no body) and
`docs/CONVENTIONS.md` §3 (a control-plane double is a *stub server*, never a
monkey-patched client) and §6.5 (a secret or a signature never reaches a log line).

The stub is a real HTTP server on loopback, so the journey exercises the shipped
signer and the shipped ``InternalApiClient`` against the wire rather than against a
transport double. It does four things and no more:

- it verifies the HMAC over the exact bytes it received, so a broken signing path
  fails loudly instead of passing on a mocked transport;
- it answers ``/internal/worker/heartbeat`` with the one configuration the journey
  runs under (a fixed space, lease, attempt ceiling and pause state);
- it answers ``/internal/worker/report`` the way the shipped route does for the
  worker's own writes: the terminal ``processing.status``, the selfie
  ``quality``/``liveness`` patch, and a per-event counter it recounts itself, so
  "the report was applied" is observable;
- it answers ``/internal/media/derivative-complete`` with an empty 200 and records
  the body, which is how the journey sees that the derivative was reported.

The request log is the assertion surface for the report-only boundary (ADR-0004):
every request the worker makes is recorded with its path, so "no outbox call" is a
fact about the log rather than an assumption about the code.

The stub uses a *synchronous* pymongo client: it serves a request on its own thread,
and the durable writes it applies are the control plane's, not the worker's.
"""

from __future__ import annotations

import hmac
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, cast, override

from bson import ObjectId
from openpic_worker.adapters.api.routes import ROUTES
from openpic_worker.contracts.heartbeat import HeartbeatResponse
from openpic_worker.contracts.report import ReportResponse
from openpic_worker.repositories.collections import EVENT_IMAGES, SELFIES
from pydantic import BaseModel

if TYPE_CHECKING:
    from pymongo.database import Database

__all__ = [
    "DERIVATIVE_PATH",
    "HEARTBEAT_PATH",
    "REPORT_PATH",
    "ControlPlaneStub",
    "StubConfig",
    "StubRequest",
]

#: The three documented paths, read from the worker's own route table.
HEARTBEAT_PATH = ROUTES["heartbeat"].path
REPORT_PATH = ROUTES["report"].path
DERIVATIVE_PATH = ROUTES["derivative_complete"].path

#: The status a report outcome writes, which is the shipped route's reducer.
_STATUS_BY_OUTCOME = {"done": "done", "failed": "failed", "skipped": "skipped"}

#: An unauthenticated call is refused with the contract's own stable code.
_AUTH_FAILED = "internal_auth_failed"

#: The outcome key a report item carries.
_OUTCOME = "outcome"


@dataclass(frozen=True)
class StubConfig:
    """The one configuration every heartbeat answer carries (contract §10.3.2)."""

    active_space_key: str
    lease_minutes: int
    max_attempts: int
    pause_requested: bool = False


@dataclass(frozen=True)
class StubRequest:
    """One recorded request: where it went, who sent it and what it carried."""

    path: str
    client_host: str
    headers: Mapping[str, str]
    body: bytes
    document: Mapping[str, object] | None


@dataclass
class _Ledger:
    """Everything the stub recorded, behind one lock the handler threads share."""

    requests: list[StubRequest] = field(default_factory=list)
    applied_by_kind: dict[str, int] = field(default_factory=dict)
    applied_by_event: dict[str, int] = field(default_factory=dict)
    derivatives: list[Mapping[str, object]] = field(default_factory=list)
    rejected_bodies: int = 0


class _Handler(BaseHTTPRequestHandler):
    """The one request handler: verify, route, answer, record."""

    def do_POST(self) -> None:
        """Verify the signature, dispatch the route, then answer it."""
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        headers = {name.lower(): value for name, value in self.headers.items()}
        document = self._document(body)
        recorded = StubRequest(
            path=self.path,
            client_host=str(self.client_address[0]),
            headers=headers,
            body=body,
            document=document,
        )
        stub = cast("_Server", self.server).stub
        stub.record(recorded)

        if not stub.authentic(headers, body):
            self._answer(401, {"error": {"code": _AUTH_FAILED, "message": "bad signature"}})
            return

        if self.path == HEARTBEAT_PATH:
            self._answer(200, stub.heartbeat_answer())
            return
        if self.path == REPORT_PATH:
            self._answer(200, stub.apply_report(document))
            return
        if self.path == DERIVATIVE_PATH:
            stub.apply_derivative(document)
            self._answer(200, None)
            return
        self._answer(404, {"error": {"code": "not_found", "message": self.path}})

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Stay silent: the stub's own log is the recorded request list.

        Args:
            format: The message template the base class would print.
            args: Its substitutions.

        """
        del format, args

    @staticmethod
    def _document(body: bytes) -> Mapping[str, object] | None:
        """Return the decoded JSON object, or ``None`` for a body outside one.

        Args:
            body: The raw request bytes.

        Returns:
            The decoded mapping, or ``None`` when the body is not a JSON object.

        """
        try:
            decoded = json.loads(body)
        except ValueError:
            return None
        return cast("Mapping[str, object]", decoded) if isinstance(decoded, dict) else None

    def _answer(self, status: int, payload: BaseModel | Mapping[str, object] | None) -> None:
        """Write one JSON answer, or an empty 200 for a body-less route.

        Args:
            status: The HTTP status to send.
            payload: The validated contract model, one plain object, or ``None`` for
                no body. A contract model is dumped with its wire names, which is the
                shape the shipped route sends.

        """
        encoded = b"" if payload is None else _encoded(payload)
        self.send_response(status)
        if encoded:
            self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class _Server(ThreadingHTTPServer):
    """The threaded server, carrying the stub the handler answers through."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], stub: ControlPlaneStub) -> None:
        """Bind the loopback address and the stub.

        Args:
            address: The ``(host, port)`` to bind; port zero picks a free one.
            stub: The stub the handler dispatches to.

        """
        self.stub = stub
        super().__init__(address, _Handler)


class ControlPlaneStub:
    """The local control plane: signed routes, a request log and the applied writes."""

    def __init__(
        self,
        *,
        secret: str,
        database: Database[dict[str, object]],
        worker_id: str,
        config: StubConfig,
    ) -> None:
        """Bind the shared secret, the database the report is applied to and the config.

        Args:
            secret: The ``INTERNAL_API_SECRET`` the worker signs with, generated for
                this run and never written to disk.
            database: The pipeline database the terminal status is applied to.
            worker_id: The worker id every report must carry (contract §10.3.2).
            config: The answer every heartbeat returns.

        """
        self._secret = secret.encode("utf-8")
        self._database = database
        self._worker_id = worker_id
        self._config = config
        self._ledger = _Ledger()
        self._lock = threading.Lock()
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> str:
        """Start the server on a free loopback port and return its base URL.

        Returns:
            The base URL the worker's ``INTERNAL_API_BASE_URL`` is set to.

        """
        self._server = _Server(("127.0.0.1", 0), self)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def stop(self) -> None:
        """Stop the server and join its thread; idempotent."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    # -- the log -----------------------------------------------------------

    def record(self, request: StubRequest) -> None:
        """Append one request to the log.

        Args:
            request: The request the handler received.

        """
        with self._lock:
            self._ledger.requests.append(request)

    @property
    def requests(self) -> tuple[StubRequest, ...]:
        """Return every request the worker made, in arrival order."""
        with self._lock:
            return tuple(self._ledger.requests)

    def route_requests(self, path: str) -> tuple[StubRequest, ...]:
        """Return the requests that reached one path.

        Args:
            path: The documented route path.

        Returns:
            The recorded requests, in arrival order.

        """
        return tuple(request for request in self.requests if request.path == path)

    @property
    def paths(self) -> tuple[str, ...]:
        """Return the path of every request, in arrival order.

        The report-only boundary is read off this list: a path outside the three
        documented routes is an outbox or a notification call (ADR-0004).

        """
        return tuple(request.path for request in self.requests)

    def report_items(self) -> tuple[tuple[str, Mapping[str, object]], ...]:
        """Return every report item, as ``(kind, item)`` in arrival order.

        Returns:
            One pair per item of every posted report body, flattened.

        """
        items: list[tuple[str, Mapping[str, object]]] = []
        for request in self.route_requests(REPORT_PATH):
            items.extend((str(item.get("kind")), item) for item in _items_of(request.document))
        return tuple(items)

    @property
    def applied_by_kind(self) -> Mapping[str, int]:
        """Return how many report items the stub applied, per work kind."""
        with self._lock:
            return self._ledger.applied_by_kind.copy()

    @property
    def applied_by_event(self) -> Mapping[str, int]:
        """Return how many report items the stub applied, per event id."""
        with self._lock:
            return self._ledger.applied_by_event.copy()

    @property
    def derivatives(self) -> tuple[Mapping[str, object], ...]:
        """Return every derivative-complete body, in arrival order."""
        with self._lock:
            return tuple(self._ledger.derivatives)

    @property
    def rejected_bodies(self) -> int:
        """Return how many report bodies carried no decodable item list."""
        with self._lock:
            return self._ledger.rejected_bodies

    # -- the routes --------------------------------------------------------

    def authentic(self, headers: Mapping[str, str], body: bytes) -> bool:
        """Return whether a request carries the worker's own signature.

        The comparison is constant time (conventions §9), and the stamp must be the
        one the signer sent as an integer: a request with no ``X-Signature``, no
        bearer or no stamp is refused before any route runs.

        Args:
            headers: The received headers, lowercased.
            body: The exact received bytes.

        Returns:
            ``True`` when the signature, the bearer and the stamp are present and
            the recomputed HMAC over ``body`` matches.

        """
        signature = headers.get("x-signature", "")
        authorization = headers.get("authorization", "")
        stamp = headers.get("x-timestamp", "")
        if not signature.startswith("sha256=") or not authorization.startswith("Bearer "):
            return False
        if not stamp.isdigit():
            return False
        expected = hmac.new(self._secret, body, sha256).hexdigest()
        return hmac.compare_digest(signature.removeprefix("sha256="), expected)

    def heartbeat_answer(self) -> HeartbeatResponse:
        """Return the config-channel answer every heartbeat receives (contract §10.3.2)."""
        return HeartbeatResponse(
            acknowledged=True,
            active_space_key=self._config.active_space_key,
            lease_minutes=self._config.lease_minutes,
            max_attempts=self._config.max_attempts,
            pause_requested=self._config.pause_requested,
        )

    def apply_report(self, document: Mapping[str, object] | None) -> ReportResponse:
        """Apply one report body the way the shipped route does, then answer it.

        Each item is matched on its own ``_id`` **and** the worker id that holds the
        lease, which is the route's own predicate: a row leased by another worker is
        counted as a lost lease and left untouched (contract §10.3.2).

        Args:
            document: The decoded report body.

        Returns:
            The shipped route's 200 body: ``applied``, ``leaseLost`` and ``rejected``.

        """
        items = _items_of(document)
        if not items:
            with self._lock:
                self._ledger.rejected_bodies += 1
            return ReportResponse(applied=0, lease_lost=0, rejected=())
        applied = 0
        lease_lost = 0
        for item in items:
            if self._apply_item(item):
                applied += 1
            else:
                lease_lost += 1
        return ReportResponse(applied=applied, lease_lost=lease_lost, rejected=())

    def apply_derivative(self, document: Mapping[str, object] | None) -> None:
        """Record one derivative-complete body; the route answers no body.

        Args:
            document: The decoded body, or ``None`` when it did not decode.

        """
        if document is None:
            return
        with self._lock:
            self._ledger.derivatives.append(dict(document))

    def _apply_item(self, item: Mapping[str, object]) -> bool:
        """Apply one report item to its row, or answer that the lease was lost.

        Args:
            item: One report item of the decoded body.

        Returns:
            ``True`` when the row was updated, ``False`` when it was not this
            worker's lease.

        """
        kind = str(item.get("kind"))
        outcome = str(item.get(_OUTCOME))
        status = _STATUS_BY_OUTCOME.get(outcome)
        if status is None:
            return False
        collection = EVENT_IMAGES if kind == "event_image" else SELFIES
        document_id = item.get("id")
        if not isinstance(document_id, str):
            return False
        update: dict[str, object] = {"processing.status": status}
        if kind == "selfie":
            for key in ("quality", "liveness"):
                value = item.get(key)
                if isinstance(value, Mapping):
                    update[key] = dict(value)
        answer: Mapping[str, object] | None = self._database[collection].find_one_and_update(
            {"_id": ObjectId(document_id), "processing.workerId": self._worker_id},
            {"$set": update},
        )
        if answer is None:
            return False
        with self._lock:
            self._ledger.applied_by_kind[kind] = self._ledger.applied_by_kind.get(kind, 0) + 1
            event_id = str(answer.get("eventId", ""))
            if event_id:
                self._ledger.applied_by_event[event_id] = (
                    self._ledger.applied_by_event.get(event_id, 0) + 1
                )
        return True


def _encoded(payload: BaseModel | Mapping[str, object]) -> bytes:
    """Encode one answer body, with a contract model dumped under its wire names.

    Args:
        payload: The model, or the plain object, to encode.

    Returns:
        The UTF-8 JSON bytes.

    """
    if isinstance(payload, BaseModel):
        return payload.model_dump_json(by_alias=True).encode("utf-8")
    return json.dumps(payload).encode("utf-8")


def _items_of(document: Mapping[str, object] | None) -> tuple[Mapping[str, object], ...]:
    """Return the report items of a body, refusing anything outside the shape.

    Args:
        document: The decoded body, or ``None``.

    Returns:
        The items that are mappings, in body order; empty when the body is not a
        report body.

    """
    if document is None:
        return ()
    items = document.get("items")
    if not isinstance(items, list):
        return ()
    return tuple(cast("Mapping[str, object]", item) for item in items if isinstance(item, dict))
