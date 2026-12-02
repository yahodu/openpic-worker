"""U2-U10 — the Better Stack sink: batching, the tee, retry-then-drop, bounds.

Contract: `docs/CONVENTIONS.md` §6.1 (a remote sink never blocks the event loop,
never raises into the caller and never loses the local line; a failed ship logs
``warn logging.sink_dropped`` with ``droppedCount``), §6.5 (the ingest token, the
endpoint's query string and a record body never reach a log line), §7 (every
knob is a configurable bound, every I/O call carries a timeout) and §8.1 (the
error taxonomy a failure maps into).

The transport is injected as an `httpx.MockTransport`, so every request is
observed in-process and no test touches the network. Time is injected as a
``sleep`` recorder and a fixed ``jitter_seed``, so the backoff is asserted
without waiting and the jitter is reproducible.

The sink does not exist yet: this module is the specification the implementation
is written against. The contract it pins, in one place:

- Construction is keyword-only: ``url``, ``token`` (a ``SecretStr``),
  ``batch_size``, ``queue_max``, ``timeout_ms``, ``retry_budget``,
  ``retry_backoff_seconds``, ``tee`` (default ``StdoutSink``), ``transport``
  (an `httpx.AsyncBaseTransport`, ``None`` for the real one), ``sleep`` (an async
  callable, default ``asyncio.sleep``) and ``jitter_seed`` (``None`` for an
  unseeded generator). ``dropped_count`` is a public running count of records
  discarded by a failed batch or by queue overflow.
- ``emit`` appends without waiting and copies the record to the tee first; the
  flush task ships when a batch is full or when ``flush`` asks for one.
  ``aclose`` drains everything pending, then stops the task, and is idempotent;
  the port's synchronous ``close`` requests the same stop without waiting and
  never raises.
- The body is one JSON array; each element carries ``dt`` (the record's ``ts``),
  ``message`` (the record's ``event``), ``level`` and every other record field
  under its alias, with the source token as the bearer.
- A retryable status (429, 5xx) is retried ``retry_budget`` times, sleeping
  ``retry_backoff_seconds * 2**attempt`` plus a seeded jitter of at most half of
  that. A spent budget, a 401 or a 403 discards the batch with exactly one
  ``warn logging.sink_dropped`` carrying ``droppedCount``, ``sinkName`` and the
  ``traceId``/``workerId`` of the batch. ``err`` is ``{type, code}`` only: the
  decimal status with ``type`` ``HTTPStatus``, ``timeout`` with ``TimeoutError``,
  or ``transport`` with the exception's class name.
- ``queue_max`` bounds the records waiting to ship (not the one request in
  flight); a full queue drops the oldest record, increments the count and writes
  one warn per dropped record. An unconfigured endpoint (empty url or token) or
  an emit outside a running loop only tees, and never calls the network.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from openpic_worker.adapters.logging.betterstack import BetterStackSink
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import LogRecord
from pydantic import SecretStr

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from openpic_worker.logging.port import Sink

pytestmark = pytest.mark.unit

#: The ingest endpoint the sink posts to, taken from ``LOG_SINK_URL``.
INGEST_URL = "https://logs.example.test/ingest"

#: The source credential, taken from ``LOG_SINK_TOKEN``; distinctive on purpose.
SOURCE_CREDENTIAL = "log-sink-token-value"

#: The event a discarded batch reports, at ``warn`` (conventions §6.1).
DROPPED_EVENT = "logging.sink_dropped"

#: The name the drop line carries so an operator knows which sink discarded.
SINK_NAME = "betterstack"

#: The jitter window: at most half the deterministic delay is added back.
JITTER_FACTOR = 1.5

TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"


def _record(index: int = 0, **overrides: object) -> LogRecord:
    """Return one checked record, the shape the port hands a sink.

    Args:
        index: The item number, so records are distinguishable in a body.
        **overrides: Fields to replace on the default record.

    Returns:
        A validated record carrying the mandatory field dictionary.

    """
    payload: dict[str, object] = {
        "ts": "2026-12-02T00:00:00.000Z",
        "level": "info",
        "event": "pipeline.item.claimed",
        "traceId": TRACE_ID,
        "workerId": WORKER_ID,
        "tenantId": "tenant-1",
        "eventId": "event-1",
        "kind": "event_image",
        "itemId": f"item-{index}",
    }
    payload.update(overrides)
    return LogRecord.model_validate(payload)


def _dump(record: LogRecord) -> dict[str, object]:
    """Return a record's wire dictionary, with aliases and no nulls."""
    return cast("dict[str, object]", record.model_dump(exclude_none=True))


def _items(records: Sequence[LogRecord]) -> list[str]:
    """Return the item id of each record, in order."""
    return [cast("str", record.item_id) for record in records]


def _bodies(requests: Sequence[httpx.Request]) -> list[list[dict[str, object]]]:
    """Decode each recorded request body as its JSON array of elements."""
    return [cast("list[dict[str, object]]", json.loads(request.content)) for request in requests]


def _dropped(tee: MemorySink) -> list[dict[str, object]]:
    """Return the wire dictionary of every ``logging.sink_dropped`` line."""
    return [_dump(record) for record in tee.records if record.event == DROPPED_EVENT]


def _delivered(tee: MemorySink) -> list[LogRecord]:
    """Return the tee's records that are caller lines, not sink diagnostics."""
    return [record for record in tee.records if record.event != DROPPED_EVENT]


def _delivered_items(tee: MemorySink) -> list[str]:
    """Return the item id of every caller line the tee received, in order."""
    return _items(_delivered(tee))


def _record_for(request: httpx.Request) -> LogRecord:
    """Return the single record a one-record request body carried.

    Args:
        request: A recorded POST whose body is a one-element JSON array.

    Returns:
        The record the element describes, rebuilt through the port's model.

    """
    element = cast("list[dict[str, object]]", json.loads(request.content))[0]
    return LogRecord.model_validate(
        {
            "ts": element["dt"],
            "level": element["level"],
            "event": element["message"],
            "traceId": element["traceId"],
            "workerId": element["workerId"],
            "tenantId": element["tenantId"],
            "eventId": element["eventId"],
            "kind": element["kind"],
            "itemId": element["itemId"],
        }
    )


class SleepRecorder:
    """Record every retry delay the sink asks for, without waiting."""

    def __init__(self) -> None:
        """Start with no recorded delay."""
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        """Record one delay and return immediately."""
        self.delays.append(delay)


class ScriptedTransport:
    """A transport handler that records requests and answers a status script."""

    def __init__(self, statuses: Sequence[int]) -> None:
        """Store the status script; the last status repeats once it is spent."""
        self.requests: list[httpx.Request] = []
        self._remaining = list(statuses)
        self._last = list(statuses)[-1]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the request and answer the next scripted status."""
        self.requests.append(request)
        status = self._remaining.pop(0) if self._remaining else self._last
        return httpx.Response(status, json={"accepted": status == 202})


class GatedTransport:
    """A transport handler that holds every request until the test releases it."""

    def __init__(self) -> None:
        """Start closed, with no request in flight."""
        self.requests: list[httpx.Request] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the request, signal that it is in flight, then wait for release."""
        self.requests.append(request)
        self.started.set()
        await self.release.wait()
        return httpx.Response(202, json={})


class HangingTransport:
    """A transport handler whose request never resolves on its own."""

    def __init__(self) -> None:
        """Start with no request in flight."""
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the request, then wait forever so only a deadline can end it."""
        self.requests.append(request)
        await asyncio.Event().wait()
        reason = "a hung request must be cancelled by the sink's deadline"
        raise AssertionError(reason)


class FailingTransport:
    """A transport handler that raises one exception for every request."""

    def __init__(self, error: BaseException) -> None:
        """Store the exception every request raises."""
        self.requests: list[httpx.Request] = []
        self._error = error

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the request and raise the stored exception."""
        self.requests.append(request)
        raise self._error


@dataclass(frozen=True)
class SinkOptions:
    """The tunables of the sink under test; the defaults are fast and quiet."""

    batch_size: int = 100
    queue_max: int = 1000
    timeout_ms: int = 2000
    retry_budget: int = 0
    retry_backoff_seconds: float = 0.01
    jitter_seed: int | None = None
    sleep: Callable[[float], Awaitable[None]] | None = None


def _sink(
    transport: httpx.AsyncBaseTransport,
    tee: Sink,
    options: SinkOptions = SinkOptions(),
) -> BetterStackSink:
    """Build the sink under test over a fake transport and an observable tee.

    Args:
        transport: The injected transport every request goes through.
        tee: The local sink every record is copied to.
        options: The tunables this spec exercises.

    Returns:
        The sink the port would hold.

    """
    return BetterStackSink(
        url=INGEST_URL,
        token=SecretStr(SOURCE_CREDENTIAL),
        batch_size=options.batch_size,
        queue_max=options.queue_max,
        timeout_ms=options.timeout_ms,
        retry_budget=options.retry_budget,
        retry_backoff_seconds=options.retry_backoff_seconds,
        tee=tee,
        transport=transport,
        jitter_seed=options.jitter_seed,
        sleep=options.sleep,
    )


class TestBatching:
    """U2 — ceil(N/batch_size) posts, each a JSON array of documented elements."""

    @pytest.mark.parametrize(
        ("count", "batch_size", "expected_sizes"),
        [
            (5, 2, [2, 2, 1]),
            (6, 3, [3, 3]),
            (1, 100, [1]),
            (3, 1, [1, 1, 1]),
        ],
        ids=["five-in-twos", "six-in-threes", "one-in-a-hundred", "three-in-ones"],
    )
    async def test_n_records_make_ceil_of_n_over_batch_size_posts(
        self, count: int, batch_size: int, expected_sizes: list[int]
    ) -> None:
        """The batch size is the only thing that decides the post count."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = _sink(
            httpx.MockTransport(transport),
            tee,
            SinkOptions(batch_size=batch_size),
        )
        records = [_record(index) for index in range(count)]

        for record in records:
            sink.emit(record)
        await sink.aclose()

        bodies = _bodies(transport.requests)
        assert [len(body) for body in bodies] == expected_sizes
        shipped = [cast("str", element["itemId"]) for body in bodies for element in body]
        assert shipped == _items(records), "batching must preserve the emission order"

    async def test_each_element_carries_dt_message_level_and_the_record_fields(self) -> None:
        """The element is the record with ``ts`` renamed ``dt`` and ``event`` ``message``."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = _sink(httpx.MockTransport(transport), tee)
        record = _record(durationMs=42)

        sink.emit(record)
        await sink.aclose()

        element = _bodies(transport.requests)[0][0]
        assert element["dt"] == record.ts, "the ingest field for the timestamp is dt"
        assert element["message"] == record.event, "the ingest field for the event is message"
        assert element["level"] == record.level
        assert element["traceId"] == record.trace_id
        assert element["workerId"] == record.worker_id
        assert element["tenantId"] == record.tenant_id
        assert element["eventId"] == record.event_id
        assert element["kind"] == record.kind
        assert element["itemId"] == record.item_id
        assert element["durationMs"] == 42
        assert "ts" not in element, "the record's own timestamp key must not survive the rename"
        assert "event" not in element, "the record's own event key must not survive the rename"

    async def test_every_post_is_json_and_bears_the_source_token(self) -> None:
        """One POST per batch, ``application/json``, the token as a bearer."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = _sink(httpx.MockTransport(transport), tee)

        sink.emit(_record())
        await sink.aclose()

        request = transport.requests[0]
        assert request.method == "POST"
        assert str(request.url) == INGEST_URL
        assert request.headers["authorization"] == f"Bearer {SOURCE_CREDENTIAL}"
        assert request.headers["content-type"].startswith("application/json")
        assert isinstance(json.loads(request.content), list), "the whole body is one JSON array"


class TestTee:
    """U3 — every record reaches the local stream, whatever the ship does."""

    async def test_a_failed_ship_still_delivers_every_record_to_the_tee(self) -> None:
        """A remote outage never costs the stdout line (conventions §6.1)."""
        tee = MemorySink()
        transport = ScriptedTransport([503])
        sink = _sink(httpx.MockTransport(transport), tee)
        records = [_record(index) for index in range(3)]

        for record in records:
            sink.emit(record)
        await sink.aclose()

        assert _delivered_items(tee) == _items(records)

    async def test_the_default_tee_is_stdout(self, capsys: pytest.CaptureFixture[str]) -> None:
        """With no tee injected, the local line is the twelve-factor stdout stream."""
        transport = ScriptedTransport([202])
        sink = BetterStackSink(
            url=INGEST_URL,
            token=SecretStr(SOURCE_CREDENTIAL),
            batch_size=100,
            queue_max=1000,
            timeout_ms=2000,
            retry_budget=0,
            retry_backoff_seconds=0.01,
            transport=httpx.MockTransport(transport),
        )

        sink.emit(_record())
        await sink.aclose()

        written = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        assert len(written) == 1, f"one record is one line, got {written!r}"
        assert json.loads(written[0])["event"] == "pipeline.item.claimed"


class TestRetryAndDrop:
    """U4 — a retryable status is retried inside the budget, then dropped once."""

    @pytest.mark.parametrize("status", [500, 503, 429], ids=["500", "503", "429"])
    async def test_a_retryable_status_is_attempted_budget_plus_one_times(self, status: int) -> None:
        """The budget counts retries, so the attempt count is budget + 1."""
        tee = MemorySink()
        transport = ScriptedTransport([status])
        sink = _sink(
            httpx.MockTransport(transport),
            tee,
            SinkOptions(retry_budget=2, batch_size=1, sleep=SleepRecorder()),
        )

        sink.emit(_record())
        await sink.aclose()

        assert len(transport.requests) == 3, (
            f"a retry budget of 2 means three attempts, got {len(transport.requests)}"
        )

    async def test_the_retry_delays_grow_exponentially_within_the_jitter_window(self) -> None:
        """Delay i is base * 2**i, plus seeded jitter of at most half of it."""
        tee = MemorySink()
        recorder = SleepRecorder()
        sink = _sink(
            httpx.MockTransport(ScriptedTransport([503])),
            tee,
            SinkOptions(
                retry_budget=2,
                batch_size=1,
                retry_backoff_seconds=0.1,
                sleep=recorder,
            ),
        )

        sink.emit(_record())
        await sink.aclose()

        assert len(recorder.delays) == 2, f"one delay per retry, got {recorder.delays!r}"
        for index, delay in enumerate(recorder.delays):
            base = 0.1 * 2**index
            assert base <= delay <= base * JITTER_FACTOR, (
                f"delay {index} must sit in [{base}, {base * JITTER_FACTOR}], got {delay!r}"
            )

    async def test_the_jitter_is_seeded_and_reproducible(self) -> None:
        """The same seed replays the delays; a different seed does not."""

        async def delays_for(seed: int) -> list[float]:
            """Return the retry delays a sink with this seed asks for."""
            recorder = SleepRecorder()
            sink = _sink(
                httpx.MockTransport(ScriptedTransport([503])),
                MemorySink(),
                SinkOptions(
                    retry_budget=2,
                    batch_size=1,
                    retry_backoff_seconds=0.1,
                    jitter_seed=seed,
                    sleep=recorder,
                ),
            )
            sink.emit(_record())
            await sink.aclose()
            return recorder.delays

        first = await delays_for(7)
        replay = await delays_for(7)
        other = await delays_for(8)

        assert first == replay, f"the same seed must replay the same jitter: {first} vs {replay}"
        assert first != other, f"two seeds must not draw the same delays, got {first}"

    async def test_a_spent_budget_drops_the_batch_with_exactly_one_warn(self) -> None:
        """The discard is counted and stated once at warn (conventions §6.1)."""
        tee = MemorySink()
        sink = _sink(
            httpx.MockTransport(ScriptedTransport([503])),
            tee,
            SinkOptions(retry_budget=1, batch_size=2, sleep=SleepRecorder()),
        )

        sink.emit(_record(0))
        sink.emit(_record(1))
        await sink.aclose()

        dropped = _dropped(tee)
        assert len(dropped) == 1, f"exactly one drop line per discarded batch, got {dropped!r}"
        line = dropped[0]
        assert line["level"] == "warn"
        assert line["droppedCount"] == 2, "the line reports how many records were lost"
        assert line["sinkName"] == SINK_NAME
        assert sink.dropped_count == 2

    async def test_a_dropped_batch_keeps_the_correlation_ids_of_its_records(self) -> None:
        """The drop line belongs to the trace it lost, so an operator can follow it."""
        tee = MemorySink()
        sink = _sink(
            httpx.MockTransport(ScriptedTransport([503])),
            tee,
            SinkOptions(batch_size=1),
        )

        sink.emit(_record())
        await sink.aclose()

        line = _dropped(tee)[0]
        assert line["traceId"] == TRACE_ID
        assert line["workerId"] == WORKER_ID


class TestStatusHandling:
    """U10 — 202 retires a batch; an authorization failure never retries hot."""

    async def test_a_202_retires_the_batch_without_a_warn(self) -> None:
        """An accepted batch is not dropped, retried or reported."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = _sink(httpx.MockTransport(transport), tee)

        sink.emit(_record())
        await sink.aclose()

        assert len(transport.requests) == 1
        assert _dropped(tee) == []
        assert sink.dropped_count == 0

    @pytest.mark.parametrize("status", [401, 403], ids=["401", "403"])
    async def test_an_authorization_failure_is_not_retried(self, status: int) -> None:
        """A rejected credential is permanent, so one attempt is the whole budget."""
        tee = MemorySink()
        transport = ScriptedTransport([status])
        sink = _sink(
            httpx.MockTransport(transport),
            tee,
            SinkOptions(retry_budget=3, batch_size=1, sleep=SleepRecorder()),
        )

        sink.emit(_record())
        await sink.aclose()

        assert len(transport.requests) == 1, "a 401/403 must never enter the retry loop"
        line = _dropped(tee)[0]
        assert line["droppedCount"] == 1
        assert cast("dict[str, object]", line["err"])["code"] == str(status)


class TestBackpressureAndTimeout:
    """U5 and U9 — emit never waits, a hung ship is bounded, the buffer is bounded."""

    async def test_emit_returns_while_the_ship_is_in_flight(self) -> None:
        """The caller only appends; the network call belongs to the flush task."""
        tee = MemorySink()
        transport = GatedTransport()
        sink = _sink(httpx.MockTransport(transport), tee, SinkOptions(batch_size=1))

        sink.emit(_record(0))
        await asyncio.wait_for(transport.started.wait(), timeout=2.0)
        sink.emit(_record(1))

        assert _delivered_items(tee) == ["item-0", "item-1"], (
            "the local line must not wait for the ship"
        )
        assert sink.dropped_count == 0
        transport.release.set()
        await sink.aclose()

    async def test_a_transport_that_never_resolves_cannot_hold_the_caller(self) -> None:
        """The request deadline ends a hung ship, so the drain always returns."""
        tee = MemorySink()
        transport = HangingTransport()
        sink = _sink(httpx.MockTransport(transport), tee, SinkOptions(timeout_ms=20))

        sink.emit(_record())
        await asyncio.wait_for(sink.aclose(), timeout=5.0)

        assert sink.dropped_count == 1
        line = _dropped(tee)[0]
        err = cast("dict[str, object]", line["err"])
        assert err == {"type": "TimeoutError", "code": "timeout"}, (
            f"a hung request ends as a timeout drop, got {err!r}"
        )

    async def test_a_full_queue_drops_the_oldest_record(self) -> None:
        """Memory cannot grow without limit: the buffer is bounded by queue_max."""
        tee = MemorySink()
        transport = GatedTransport()
        sink = _sink(
            httpx.MockTransport(transport),
            tee,
            SinkOptions(batch_size=1, queue_max=3),
        )

        sink.emit(_record(0))
        await asyncio.wait_for(transport.started.wait(), timeout=2.0)
        for index in range(1, 4):
            sink.emit(_record(index))
        sink.emit(_record(4))

        assert sink.dropped_count == 1, "the fifth record evicts exactly one oldest record"
        assert _delivered_items(tee) == [f"item-{index}" for index in range(5)], (
            "the tee keeps every record even when the queue drops one"
        )
        transport.release.set()
        await sink.aclose()

        assert _items([_record_for(request) for request in transport.requests]) == [
            "item-0",
            "item-2",
            "item-3",
            "item-4",
        ], "the dropped record is the oldest pending one, never a newer one"
        line = _dropped(tee)[0]
        assert line["droppedCount"] == 1


class TestNeverRaises:
    """U6 — a transport error, a malformed body or an odd exception all resolve."""

    async def test_a_transport_error_is_swallowed(self) -> None:
        """A connect failure is a drop, not an exception into the pipeline."""
        tee = MemorySink()
        transport = FailingTransport(httpx.ConnectError("connect failed"))
        sink = _sink(httpx.MockTransport(transport), tee)

        sink.emit(_record())
        await sink.aclose()

        assert sink.dropped_count == 1
        assert len(_dropped(tee)) == 1

    async def test_an_unexpected_exception_is_swallowed(self) -> None:
        """A library bug in the transport cannot take the worker down."""
        tee = MemorySink()
        transport = FailingTransport(RuntimeError("unexpected"))
        sink = _sink(httpx.MockTransport(transport), tee)

        sink.emit(_record())
        await sink.aclose()

        assert sink.dropped_count == 1

    async def test_a_malformed_response_body_is_swallowed(self) -> None:
        """A 202 with an unparseable body is still a retired batch."""

        async def _handler(_request: httpx.Request) -> httpx.Response:
            """Answer with a body that is not JSON."""
            return httpx.Response(202, content=b"<html>not json</html>")

        tee = MemorySink()
        sink = _sink(httpx.MockTransport(_handler), tee)

        sink.emit(_record())
        await sink.aclose()

        assert sink.dropped_count == 0
        assert _dropped(tee) == []

    async def test_an_unconfigured_endpoint_only_tees(self) -> None:
        """Without a URL and a token the remote ship stays off instead of failing."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = BetterStackSink(
            url="",
            token=SecretStr(""),
            batch_size=100,
            queue_max=1000,
            timeout_ms=2000,
            retry_budget=0,
            retry_backoff_seconds=0.01,
            tee=tee,
            transport=httpx.MockTransport(transport),
        )

        sink.emit(_record())
        await sink.aclose()

        assert transport.requests == [], "an unconfigured sink must not call the network"
        assert _delivered_items(tee) == ["item-0"]

    def test_an_emit_outside_a_running_loop_only_tees(self) -> None:
        """The boot emits before the loop exists, so that path may not need one."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = _sink(httpx.MockTransport(transport), tee)

        assert sink.emit(_record()) is None
        sink.flush()
        sink.close()

        assert transport.requests == []
        assert _delivered_items(tee) == ["item-0"]


class TestClose:
    """U8 — the draining close ships what is pending and is idempotent."""

    async def test_the_draining_close_ships_the_pending_batch(self) -> None:
        """A partial batch is never silently abandoned at shutdown."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = _sink(httpx.MockTransport(transport), tee, SinkOptions(batch_size=100))

        for index in range(3):
            sink.emit(_record(index))
        await sink.aclose()

        bodies = _bodies(transport.requests)
        assert [len(body) for body in bodies] == [3], (
            f"the pending batch must ship on close, got {bodies!r}"
        )

    async def test_the_draining_close_is_idempotent(self) -> None:
        """A second close is a no-op, not a second ship or an exception."""
        tee = MemorySink()
        transport = ScriptedTransport([202])
        sink = _sink(httpx.MockTransport(transport), tee)

        sink.emit(_record())
        await sink.aclose()
        await sink.aclose()

        assert len(transport.requests) == 1, "a second close must not resend the batch"

    async def test_the_protocol_close_never_raises_after_the_draining_close(self) -> None:
        """The port's synchronous ``close`` stays safe once the sink is drained."""
        tee = MemorySink()
        sink = _sink(httpx.MockTransport(ScriptedTransport([202])), tee)

        sink.emit(_record())
        await sink.aclose()
        first_close = sink.close()
        second_close = sink.close()

        assert first_close is None
        assert second_close is None

    async def test_close_without_an_emitted_record_is_a_no_op(self) -> None:
        """A sink nobody wrote to makes no request and raises nothing."""
        transport = ScriptedTransport([202])
        sink = _sink(httpx.MockTransport(transport), MemorySink())

        await sink.aclose()

        assert transport.requests == []


class TestNoSecretInTheDiagnostics:
    """U7 — the token, the query string and a body stay out of every log line."""

    async def test_a_failing_ship_never_writes_the_token_the_query_or_a_body(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The endpoint, the credential and the record are all never-log values."""
        tee = MemorySink()
        query_marker = "leaked-query-marker"
        body_marker = "leaked-record-marker"
        url = f"{INGEST_URL}?source={query_marker}"
        error = httpx.ConnectError(f"failed {url} with bearer {SOURCE_CREDENTIAL}")
        sink = BetterStackSink(
            url=url,
            token=SecretStr(SOURCE_CREDENTIAL),
            batch_size=100,
            queue_max=1000,
            timeout_ms=2000,
            retry_budget=0,
            retry_backoff_seconds=0.01,
            tee=tee,
            transport=httpx.MockTransport(FailingTransport(error)),
        )

        sink.emit(_record(annotation=f"bearer {body_marker}"))
        await sink.aclose()

        written = json.dumps(_dropped(tee))
        for marker in (SOURCE_CREDENTIAL, query_marker, body_marker):
            assert marker not in written, f"the drop line leaked {marker!r}: {written}"
        assert capsys.readouterr().out == "", "a failed ship must not print a traceback"
        line = _dropped(tee)[0]
        err = cast("dict[str, object]", line["err"])
        assert set(err) == {"type", "code"}, f"err carries type and code only, got {err!r}"
        assert err["type"] == "ConnectError"
        assert err["code"] == "transport"

    async def test_a_status_drop_reports_the_status_and_not_the_body(self) -> None:
        """The response body is untrusted, so only its status is reported."""
        tee = MemorySink()
        body_marker = "leaked-response-body"

        async def _handler(_request: httpx.Request) -> httpx.Response:
            """Reject the batch with a body that carries a secret."""
            return httpx.Response(503, content=body_marker.encode())

        sink = _sink(httpx.MockTransport(_handler), tee, SinkOptions(batch_size=1))

        sink.emit(_record())
        await sink.aclose()

        line = _dropped(tee)[0]
        err = cast("dict[str, object]", line["err"])
        assert err == {"type": "HTTPStatus", "code": "503"}, (
            f"a status drop reports the code and no body, got {err!r}"
        )
        assert body_marker not in json.dumps(_dropped(tee))
