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

F1 follow-up (OP-168, finding of the ``t_43126553`` review of PR #295): the suite
above drives every sink against a *healthy* environment, so the promise it states —
a sink may never fail the caller — is not measured for the one broken environment
that occurs in production, a container whose stdout is closed. ``Logger.log`` calls
``self.sink.emit(record)``; before OP-168 neither side of that call had a guard, so a
closed stdout raised ``ValueError`` (or ``BrokenPipeError`` on a closed pipe) at every
call site in the worker. ``StdoutSink.emit`` now guards that shape (PR #333); the flush
leg is pinned by the F1c rows below. The two classes at the end of this module pin the
promise at the ``Logger`` boundary — never at the guard's location — so a guard inside
``StdoutSink.emit`` and a guard inside ``Logger.log`` satisfy it equally.

F1c follow-up (OP-168, finding of the ``t_7e4100a1`` review of PR #333): that guard
covers ``StdoutSink.emit`` only, and its sibling ``StdoutSink.flush`` also called
``sys.stdout.flush()`` with no guard of its own at the time of that finding, so a
closed stdout raised ``ValueError`` (or ``BrokenPipeError``) out of ``Logger.flush``;
PR #336 guarded the flush leg in the same lane. The last class of
this module pins the same promise for the flush leg — at the ``Logger`` boundary and
on the return only, so a guard in either place satisfies it — and pins that
``KeyboardInterrupt`` and ``SystemExit`` still propagate, so a bare
``except BaseException`` is not a fix.

F1d follow-up (OP-168, finding of the ``t_6eadb5d2`` review of PR #336): the guard
covers a closed pipe (``BrokenPipeError``) and a closed stream (``ValueError``), and
one shape of a closed stdout is neither. A process that starts with fd 1 already
closed gets ``sys.stdout = None`` from CPython, so ``sys.stdout.write`` and
``sys.stdout.flush`` raise ``AttributeError`` — measured here as
``python3 probe.py 1>&-`` on this repo's CPython 3.12 — which the
``(OSError, ValueError)`` guard does not catch. ``TestANoneStdoutNeverFailsTheCaller``
pins that shape at the same ``Logger`` boundary, on both legs, without naming where
the guard belongs.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, override

import httpx
import pytest
from openpic_worker.adapters.logging.betterstack import BetterStackSink
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.null_sink import NullSink
from openpic_worker.logging.port import Logger, LogRecord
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


#: The event, the role and the marker the F1 specs drive through a real ``Logger``.
#: Each value is distinctive, so a record field that survives into a drop notice is
#: a substring hit and not a guess.
PROBE_EVENT = "probe.event"
ROLE_VALUE = "probe-role-value"
MARKER_VALUE = "marker-4a1c9d"


class _BrokenPipeStdout:
    """A stdout that records the line it was handed, then fails like a closed pipe.

    The attempted line is kept so a spec can prove the drop notice itself does not
    travel to the dead stream. The failure is raised *after* the record, exactly as
    ``sys.stdout.write`` behaves for a pipe whose reader has gone: the bytes are
    handed to the kernel and the write fails.
    """

    def __init__(self, error: BaseException) -> None:
        """Bind the failure every later write and flush raises.

        Args:
            error: The failure the stream raises, unchanged.

        """
        self._error = error
        self.writes: list[str] = []

    @property
    def closed(self) -> bool:
        """Report the stream as open: a pipe whose reader left is not closed."""
        return False

    def writable(self) -> bool:
        """Report the stream as writable, which is what the dead pipe claims."""
        return True

    def write(self, text: str) -> int:
        """Record one attempted line, then fail.

        Args:
            text: The line the sink tried to write.

        Raises:
            BaseException: The bound failure, unchanged.

        """
        self.writes.append(text)
        raise self._error

    def flush(self) -> None:
        """Fail the way a closed pipe fails a flush.

        Raises:
            BaseException: The bound failure, unchanged.

        """
        raise self._error


def _broken_pipe_stdout() -> _BrokenPipeStdout:
    """Return a stdout whose write fails the way a closed pipe fails.

    Returns:
        The failing stream, which also remembers the lines it was handed.

    """
    return _BrokenPipeStdout(BrokenPipeError("stdout stream is closed"))


#: The message a closed text stream reports, spelled as CPython spells it.
_CLOSED_STREAM_REASON = "I/O operation on closed file"


class _ClosedStringIO(io.StringIO):
    """A ``StringIO`` that reports its closed state on ``flush``, as a real stream does.

    ``io.StringIO.flush`` is a silent no-op after ``close()`` (measured on this
    repo's CPython 3.12), while a closed text stream raises ``ValueError``; this
    subclass restores that behaviour so the ``closed-stringio`` row measures the
    flush failure instead of passing vacuously. ``StringIO.close`` does not call
    ``flush``, so no unraisable is produced when the stream is collected.
    """

    @override
    def flush(self) -> None:
        """Fail the way a closed text stream fails a flush.

        Raises:
            ValueError: Always, because the stream is closed.

        """
        raise ValueError(_CLOSED_STREAM_REASON)


def _closed_stringio_stdout() -> io.StringIO:
    """Return a stdout that is already closed, the ``ValueError`` case.

    Returns:
        A ``StringIO`` closed before any sink writes to it.

    """
    stream = _ClosedStringIO()
    stream.close()
    return stream


#: The two ways a container's stdout dies: a closed pipe (``BrokenPipeError``) and a
#: closed stream object (``ValueError``). Both reach the caller today.
_FAILING_STDOUTS: tuple[Callable[[], object], ...] = (
    _broken_pipe_stdout,
    _closed_stringio_stdout,
)

FAILING_STDOUT_IDS = ("broken-pipe", "closed-stringio")


def _stdout_logger() -> Logger:
    """Build the logger the process owns, over the real ``StdoutSink``.

    Returns:
        A logger at the ``trace`` threshold, so every level reaches the sink, bound
        to the trace and worker the field dictionary requires.

    """
    return Logger(
        StdoutSink(),
        level="trace",
        context={"traceId": TRACE_ID, "workerId": WORKER_ID},
    )


def _json_lines(text: str) -> list[dict[str, object]]:
    """Parse every non-blank line of a stream as one JSON object per line.

    Args:
        text: The captured stdout content.

    Returns:
        One decoded object per non-blank line, in write order.

    """
    lines = [line for line in text.splitlines() if line.strip()]
    return [cast("dict[str, object]", json.loads(line)) for line in lines]


def _is_drop_notice(line: str) -> bool:
    """Say whether one stderr line is the documented sink-drop notice.

    Args:
        line: One non-blank stderr line.

    Returns:
        True when the line is a JSON object whose ``event`` is
        ``logging.sink_dropped``, or the bare spelling of that event in free text.

    """
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError:
        return "logging.sink_dropped" in line
    if not isinstance(parsed, dict):
        return False
    event = parsed.get("event")
    return isinstance(event, str) and event == "logging.sink_dropped"


class TestAClosedStdoutNeverFailsTheLogCaller:
    """F1 — a closed stdout is a dropped line, never an exception in the caller.

    Conventions §6.1 says the port owns the caller; the port reachable by every call
    site in the worker is ``Logger.log``, so that is where these specs stand. They
    assert the return and the raise only, so a guard inside ``StdoutSink.emit`` and a
    guard inside ``Logger.log`` both satisfy them, and no spec here chooses one.
    """

    @pytest.mark.parametrize("build", _FAILING_STDOUTS, ids=FAILING_STDOUT_IDS)
    def test_log_returns_none_and_raises_nothing_when_stdout_is_closed(
        self, monkeypatch: pytest.MonkeyPatch, build: Callable[[], object]
    ) -> None:
        """One warn line against a dead stdout must return None, not raise.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.
            build: The factory of the dead stream this row drives.

        """
        logger = _stdout_logger()
        monkeypatch.setattr(sys, "stdout", build())

        returned = logger.log("warn", PROBE_EVENT, role=ROLE_VALUE)

        assert returned is None, (
            "a sink that cannot write is a dropped line, so the port must still "
            f"return None to its caller (conventions §6.1); got {returned!r}"
        )

    def test_a_level_helper_also_returns_none_when_stdout_is_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every call site is a level helper, so ``error`` must survive the drop too.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.

        """
        logger = _stdout_logger()
        monkeypatch.setattr(sys, "stdout", _broken_pipe_stdout())

        returned = logger.error(PROBE_EVENT, role=ROLE_VALUE)

        assert returned is None, (
            "the level helpers share the one guarded emit path, so a closed stdout "
            f"must not raise out of ``error`` either (conventions §6.1); got {returned!r}"
        )

    def test_the_drop_notice_never_carries_the_record_into_the_dead_stream(
        self, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
    ) -> None:
        """Whatever the drop reports is a bare notice on stderr, never the record.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.
            capfd: The file-descriptor capture, which sees ``sys.stderr`` writes.

        """
        logger = _stdout_logger()
        closed = _broken_pipe_stdout()
        monkeypatch.setattr(sys, "stdout", closed)

        logger.log("warn", PROBE_EVENT, role=ROLE_VALUE, probeMarker=MARKER_VALUE)

        captured = capfd.readouterr()
        attempts = "".join(closed.writes)
        notices = [line.strip() for line in captured.err.splitlines() if line.strip()]
        assert all(_is_drop_notice(notice) for notice in notices), (
            "the only line a drop may leave on stderr is the documented "
            f"``logging.sink_dropped`` notice, or none at all; got {notices!r}"
        )
        assert MARKER_VALUE not in captured.err, (
            "the drop notice must not carry the dropped record's fields to a closed "
            f"stream; the caller's marker leaked into stderr: {captured.err!r}"
        )
        assert ROLE_VALUE not in captured.err, (
            "the drop notice must not carry the dropped record's fields to a closed "
            f"stream; the caller's role leaked into stderr: {captured.err!r}"
        )
        assert PROBE_EVENT not in captured.err, (
            "the drop notice must not carry the dropped record's fields to a closed "
            f"stream; the record's event name leaked into stderr: {captured.err!r}"
        )
        assert "logging.sink_dropped" not in attempts, (
            "the drop is reported on stderr, never written back into the dead stdout "
            f"stream; got {attempts!r}"
        )


class TestTheHealthySinkIsUnchanged:
    """U2 — a fix cannot buy safety by silencing, latching or shrinking the sinks.

    A guard that turns ``StdoutSink`` into a no-op, or that marks it dead after one
    failure, would pass the F1 rows and lose the twelve-factor stream the worker
    greps in production, so the healthy path is pinned beside the broken one.
    """

    def test_stdout_still_receives_one_json_line_per_record(self) -> None:
        """With stdout healthy, every record is exactly one compact JSON line."""
        logger = _stdout_logger()
        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            logger.info(PROBE_EVENT, role="first")
            logger.info(PROBE_EVENT, role="second")

        captured = buffer.getvalue()
        lines = _json_lines(captured)
        assert len(lines) == 2, f"one line per record, got {captured!r}"
        assert captured.count("\n") == 2, (
            f"one record is one physical line, so exactly two newlines; got {captured!r}"
        )
        assert [line["event"] for line in lines] == [PROBE_EVENT, PROBE_EVENT]
        assert [line["role"] for line in lines] == ["first", "second"]
        assert [line["level"] for line in lines] == ["info", "info"]

    def test_the_same_logger_writes_again_once_the_stream_is_restored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One dropped line must not latch the sink off for the process's life.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.

        """
        logger = _stdout_logger()
        monkeypatch.setattr(sys, "stdout", _broken_pipe_stdout())
        logger.log("warn", PROBE_EVENT, role="dropped")
        restored = io.StringIO()
        monkeypatch.setattr(sys, "stdout", restored)

        logger.info(PROBE_EVENT, role="after")

        lines = _json_lines(restored.getvalue())
        assert [line["role"] for line in lines] == ["after"], (
            "the stdout sink is the worker's fallback stream, so a line it can write "
            f"after a failure must still be written (conventions §6.1); got {restored.getvalue()!r}"
        )

    def test_the_memory_sink_still_records_every_record(self) -> None:
        """The guard is on the emit path, not on the sinks: memory keeps its records."""
        sink = MemorySink()
        logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})

        logger.info(PROBE_EVENT, role=ROLE_VALUE)

        assert [record.event for record in sink.records] == [PROBE_EVENT], (
            f"the memory sink records what the port hands it; got {sink.records!r}"
        )
        assert _dump(sink.records[0])["role"] == ROLE_VALUE, (
            "a healthy sink receives the caller's fields unchanged, after redaction "
            f"(conventions §6.1); got {_dump(sink.records[0])!r}"
        )


class _InterruptingStdout:
    """A stdout that writes to nothing and raises one process-level error on flush.

    A ``KeyboardInterrupt`` or a ``SystemExit`` is the process's own signal, not a
    sink failure, so the flush leg must let it out unchanged.
    """

    def __init__(self, error: BaseException) -> None:
        """Bind the error every flush raises.

        Args:
            error: The process-level error the stream raises, unchanged.

        """
        self._error = error

    @property
    def closed(self) -> bool:
        """Report the stream as open, so only the flush failure is under test."""
        return False

    def writable(self) -> bool:
        """Report the stream as writable."""
        return True

    def write(self, text: str) -> int:
        """Accept one line without recording it.

        Args:
            text: The line a sink would have written.

        Returns:
            The number of characters accepted.

        """
        return len(text)

    def flush(self) -> None:
        """Raise the bound process-level error.

        Raises:
            BaseException: The bound error, unchanged.

        """
        raise self._error


class _RecordingStdout:
    """A healthy stdout that discards what it is handed and counts its flushes."""

    def __init__(self) -> None:
        """Start with no write and no flush recorded."""
        self.writes: list[str] = []
        self.flushes = 0

    @property
    def closed(self) -> bool:
        """Report the stream as open: this is the healthy path."""
        return False

    def writable(self) -> bool:
        """Report the stream as writable."""
        return True

    def write(self, text: str) -> int:
        """Record one line written to the healthy stream.

        Args:
            text: The line the sink wrote.

        Returns:
            The number of characters accepted.

        """
        self.writes.append(text)
        return len(text)

    def flush(self) -> None:
        """Count one flush of the healthy stream."""
        self.flushes += 1


def _keyboard_interrupt() -> KeyboardInterrupt:
    """Return the error a Ctrl-C delivers to the process.

    Returns:
        A fresh ``KeyboardInterrupt``, never raised here.

    """
    return KeyboardInterrupt()


def _system_exit() -> SystemExit:
    """Return the error a deliberate process exit delivers.

    Returns:
        A fresh ``SystemExit`` with a zero status, never raised here.

    """
    return SystemExit(0)


#: The process-level errors a flush must never swallow, parametrised the same way
#: as the failing streams so a fix cannot pass on one of them only.
_INTERRUPTS: tuple[Callable[[], BaseException], ...] = (
    _keyboard_interrupt,
    _system_exit,
)

INTERRUPT_IDS = ("keyboard-interrupt", "system-exit")


class TestAClosedStdoutNeverFailsAFlushCaller:
    """F1c — a closed stdout is a dropped flush, never an exception in the caller.

    Conventions §6.1 states the promise for the whole port, and ``Logger.flush`` is
    the surface a shutdown path calls, so these specs stand at that boundary and
    assert the return and the raise only: a guard inside ``StdoutSink.flush`` and a
    guard inside ``Logger.flush`` both satisfy them, and no spec here chooses one.
    """

    @pytest.mark.parametrize("build", _FAILING_STDOUTS, ids=FAILING_STDOUT_IDS)
    def test_flush_returns_none_and_raises_nothing_when_stdout_is_closed(
        self, monkeypatch: pytest.MonkeyPatch, build: Callable[[], object]
    ) -> None:
        """One flush against a dead stdout must return None, not raise.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.
            build: The factory of the dead stream this row drives.

        """
        logger = _stdout_logger()
        monkeypatch.setattr(sys, "stdout", build())

        returned = logger.flush()

        assert returned is None, (
            "a sink that cannot flush is a dropped flush, so the port must still "
            f"return None to its caller (conventions §6.1); got {returned!r}"
        )

    @pytest.mark.parametrize("build", _INTERRUPTS, ids=INTERRUPT_IDS)
    def test_flush_lets_keyboard_interrupt_and_system_exit_propagate(
        self, monkeypatch: pytest.MonkeyPatch, build: Callable[[], BaseException]
    ) -> None:
        """A Ctrl-C or a process exit is the process's signal, so flush re-raises it.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.
            build: The factory of the process-level error this row drives.

        """
        logger = _stdout_logger()
        error = build()
        monkeypatch.setattr(sys, "stdout", _InterruptingStdout(error))

        with pytest.raises(type(error)) as raised:
            logger.flush()

        assert raised.value is error, (
            "a guard on the flush leg must catch only the dead-stream failures, so "
            f"the process-level error propagates unchanged; got {raised.value!r}"
        )

    def test_flush_flushes_a_healthy_stream_once_and_writes_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One flush of a healthy stream is one flush and no line of its own.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.

        """
        logger = _stdout_logger()
        stream = _RecordingStdout()
        monkeypatch.setattr(sys, "stdout", stream)

        returned = logger.flush()

        assert returned is None, (
            f"the flush leg returns the sink's None (conventions §6.1); got {returned!r}"
        )
        assert stream.flushes == 1, (
            "one Logger.flush() must reach the process stream exactly once, or a "
            f"buffered stream is left unflushed; got {stream.flushes} flushes"
        )
        assert stream.writes == [], (
            "stdout is written eagerly by emit, so a bare flush must not add a line "
            f"of its own; got {stream.writes!r}"
        )


class TestANoneStdoutNeverFailsTheCaller:
    """F1d — a stdout the interpreter installed as None is a dropped line as well.

    A process that starts with fd 1 already closed gets ``sys.stdout = None``, so
    the dead stream is not an exception from a write or a flush: it is a missing
    object, and the attribute lookup itself raises ``AttributeError``. These specs
    stand at the ``Logger`` boundary and assert the return and the raise only, so a
    guard inside ``StdoutSink`` and a guard inside ``Logger`` both satisfy them,
    and no spec here chooses one.
    """

    def test_log_returns_none_and_raises_nothing_when_stdout_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One warn line against a None stdout must return None, not raise.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.

        """
        logger = _stdout_logger()
        monkeypatch.setattr(sys, "stdout", None)

        returned = logger.log("warn", PROBE_EVENT, role=ROLE_VALUE)

        assert returned is None, (
            "a stdout the interpreter installed as None is a dropped line, so the "
            f"port must still return None to its caller (conventions §6.1); got {returned!r}"
        )

    def test_flush_returns_none_and_raises_nothing_when_stdout_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One flush against a None stdout must return None, not raise.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.

        """
        logger = _stdout_logger()
        monkeypatch.setattr(sys, "stdout", None)

        returned = logger.flush()

        assert returned is None, (
            "a stdout the interpreter installed as None is a dropped flush, so the "
            f"port must still return None to its caller (conventions §6.1); got {returned!r}"
        )

    def test_a_none_stdout_does_not_latch_the_sink_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A line dropped while stdout is None must not stop the next captured line.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.

        """
        logger = _stdout_logger()
        monkeypatch.setattr(sys, "stdout", None)
        logger.log("warn", PROBE_EVENT, role="dropped")
        restored = _RecordingStdout()
        monkeypatch.setattr(sys, "stdout", restored)

        logger.info(PROBE_EVENT, role="after")

        lines = _json_lines("".join(restored.writes))
        assert [line["role"] for line in lines] == ["after"], (
            "a dead stdout never latches the sink off: the next line that can be "
            f"written still is (conventions §6.1); got {restored.writes!r}"
        )

    @pytest.mark.parametrize("build", _INTERRUPTS, ids=INTERRUPT_IDS)
    def test_log_lets_keyboard_interrupt_and_system_exit_propagate(
        self, monkeypatch: pytest.MonkeyPatch, build: Callable[[], BaseException]
    ) -> None:
        """A Ctrl-C or a process exit is the process's signal, so log re-raises it.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.
            build: The factory of the process-level error this row drives.

        """
        logger = _stdout_logger()
        error = build()
        monkeypatch.setattr(sys, "stdout", _BrokenPipeStdout(error))

        with pytest.raises(type(error)) as raised:
            logger.log("warn", PROBE_EVENT, role=ROLE_VALUE)

        assert raised.value is error, (
            "a guard on the emit leg must catch only the dead-stream failures, so "
            f"the process-level error propagates unchanged; got {raised.value!r}"
        )

    @pytest.mark.parametrize("build", _INTERRUPTS, ids=INTERRUPT_IDS)
    def test_flush_lets_keyboard_interrupt_and_system_exit_propagate(
        self, monkeypatch: pytest.MonkeyPatch, build: Callable[[], BaseException]
    ) -> None:
        """A Ctrl-C or a process exit is the process's signal, so flush re-raises it.

        Args:
            monkeypatch: The fixture that replaces ``sys.stdout`` for this test.
            build: The factory of the process-level error this row drives.

        """
        logger = _stdout_logger()
        error = build()
        monkeypatch.setattr(sys, "stdout", _InterruptingStdout(error))

        with pytest.raises(type(error)) as raised:
            logger.flush()

        assert raised.value is error, (
            "a guard on the flush leg must catch only the dead-stream failures, so "
            f"the process-level error propagates unchanged; got {raised.value!r}"
        )
