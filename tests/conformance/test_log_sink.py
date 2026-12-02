"""C1 — the LogSink conformance suite: one contract, every implementation.

Contract: `docs/CONVENTIONS.md` §6.1 (one port, four sinks: stdout, Better Stack,
memory and null), §3 (the test pyramid and the layer marker) and §7 (a backing
service sits behind a port, so swapping a vendor touches one adapter).

The suite is the deliverable that makes the swap safe: it drives each sink the
way the pipeline does — ``emit``, ``flush``, close — and asserts one observable
contract, so a new sink (a generic HTTP collector, an OTLP exporter) is proven by
adding one harness to `HARNESS_BUILDERS` and writing no new spec.

Closing order is part of the contract: the draining close (``await aclose()`` on a
buffering sink, exposed here as ``shutdown``) comes first, and the port's
synchronous ``close`` afterwards is a no-op.

The sinks the suite names do not all exist yet — ``openpic_worker.adapters.logging``
is the module this card asks for — so this module is a specification first.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from openpic_worker.adapters.logging.betterstack import BetterStackSink
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.null_sink import NullSink
from openpic_worker.logging.port import LogRecord
from openpic_worker.logging.stdout_sink import StdoutSink
from pydantic import SecretStr

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openpic_worker.logging.port import Sink

pytestmark = pytest.mark.unit

INGEST_URL = "https://logs.example.test/ingest"
SOURCE_CREDENTIAL = "log-sink-token-value"
TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"

#: How many records every spec emits through the sink it builds.
EMITTED = 3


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


@dataclass(frozen=True)
class SinkHarness:
    """One sink, its observer and its draining close, in the suite's own terms."""

    sink: Sink
    emit: Callable[[LogRecord], None]
    observed: Callable[[], list[dict[str, object]]]
    shutdown: Callable[[], Awaitable[None]]
    retained: int


def _stdout_harness() -> SinkHarness:
    """Build the stdout sink, observing the line it writes."""
    sink = StdoutSink()
    buffer = io.StringIO()

    def _emit(record: LogRecord) -> None:
        """Write one record as the stdout sink does, capturing the line."""
        with contextlib.redirect_stdout(buffer):
            sink.emit(record)

    def _observed() -> list[dict[str, object]]:
        """Parse every captured line as the one-object-per-line stream."""
        lines = [line for line in buffer.getvalue().splitlines() if line.strip()]
        return [json.loads(line) for line in lines]

    async def _shutdown() -> None:
        """Return immediately: the stdout sink buffers nothing to drain."""
        await _shutdown_nothing()

    return SinkHarness(
        sink=sink, emit=_emit, observed=_observed, shutdown=_shutdown, retained=EMITTED
    )


async def _shutdown_nothing() -> None:
    """Return immediately: this sink holds no buffered record to drain."""
    await asyncio.sleep(0)


def _memory_harness() -> SinkHarness:
    """Build the memory sink, observing the records it keeps verbatim."""
    sink = MemorySink()

    def _observed() -> list[dict[str, object]]:
        """Return the records the sink kept, in emission order."""
        return [_dump(record) for record in sink.records]

    async def _shutdown() -> None:
        """Return immediately: the memory sink already holds its records."""
        await _shutdown_nothing()

    return SinkHarness(
        sink=sink, emit=sink.emit, observed=_observed, shutdown=_shutdown, retained=EMITTED
    )


def _null_harness() -> SinkHarness:
    """Build the null sink, which keeps and shows nothing by design."""
    sink = NullSink()

    def _observed() -> list[dict[str, object]]:
        """Return nothing: the null sink discards every record."""
        return []

    async def _shutdown() -> None:
        """Return immediately: the null sink holds nothing to drain."""
        await _shutdown_nothing()

    return SinkHarness(
        sink=sink, emit=sink.emit, observed=_observed, shutdown=_shutdown, retained=0
    )


def _betterstack_harness() -> SinkHarness:
    """Build the remote sink over an accepting transport, observing its tee."""
    tee = MemorySink()

    async def _accept(_request: httpx.Request) -> httpx.Response:
        """Accept every batch with the 202 the ingest endpoint returns."""
        return httpx.Response(202, json={})

    sink = BetterStackSink(
        url=INGEST_URL,
        token=SecretStr(SOURCE_CREDENTIAL),
        batch_size=2,
        queue_max=100,
        timeout_ms=2000,
        retry_budget=0,
        retry_backoff_seconds=0.01,
        tee=tee,
        transport=httpx.MockTransport(_accept),
    )

    def _observed() -> list[dict[str, object]]:
        """Return the records the tee received, in emission order."""
        return [_dump(record) for record in tee.records]

    async def _shutdown() -> None:
        """Drain the pending batch and stop the flush task."""
        await sink.aclose()

    return SinkHarness(
        sink=sink, emit=sink.emit, observed=_observed, shutdown=_shutdown, retained=EMITTED
    )


HARNESS_BUILDERS: tuple[Callable[[], SinkHarness], ...] = (
    _stdout_harness,
    _memory_harness,
    _null_harness,
    _betterstack_harness,
)

HARNESS_IDS = ("stdout", "memory", "null", "betterstack")


@pytest.mark.parametrize("build", HARNESS_BUILDERS, ids=HARNESS_IDS)
class TestSinkConformance:
    """U1 — every sink satisfies the same observable emit, flush and close contract."""

    async def test_emit_flush_and_close_never_raise_and_return_none(
        self, build: Callable[[], SinkHarness]
    ) -> None:
        """The port owns the caller; a sink may never fail it (conventions §6.1)."""
        harness = build()

        emitted = harness.emit(_record())
        flushed = harness.sink.flush()
        await harness.shutdown()
        first_close = harness.sink.close()
        second_close = harness.sink.close()

        assert emitted is None
        assert flushed is None
        assert first_close is None
        assert second_close is None

    async def test_every_retained_record_reaches_the_observer_in_order(
        self, build: Callable[[], SinkHarness]
    ) -> None:
        """A sink that keeps records shows exactly the ones it was given."""
        harness = build()
        records = [_record(index) for index in range(EMITTED)]

        for record in records:
            harness.emit(record)
        harness.sink.flush()
        await harness.shutdown()

        observed = harness.observed()
        assert len(observed) == harness.retained
        expected = [record.item_id for record in records][: harness.retained]
        assert [element["itemId"] for element in observed] == expected

    async def test_a_record_with_the_full_field_dictionary_survives_unchanged(
        self, build: Callable[[], SinkHarness]
    ) -> None:
        """Redaction happens at the port, so a sink stores the line it was handed."""
        harness = build()
        record = _record(durationMs=42, attempt=2, queueKey="q:image")

        harness.emit(record)
        await harness.shutdown()

        observed = harness.observed()
        assert observed == [_dump(record)][: harness.retained]

    async def test_the_draining_shutdown_is_idempotent(
        self, build: Callable[[], SinkHarness]
    ) -> None:
        """A second shutdown after the queue is empty neither ships nor raises."""
        harness = build()
        harness.emit(_record())
        await harness.shutdown()

        observed = harness.observed()
        await harness.shutdown()

        assert harness.observed() == observed
