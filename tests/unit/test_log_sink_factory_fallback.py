"""The sink factory is total, and the boot still owes its fatal line (OP-156).

Contract: `docs/CONVENTIONS.md` §6.1 (the factory is the one reader of
``LOG_SINK``; a remote sink never takes the local line down), §7 (every knob is a
bounded ``Settings`` field, configuration is validated before the first claim, and
a misconfigured worker dies loudly at boot) and §9 (no stack trace in a log line
or an error body).

``boot.main`` builds the logger *before* ``load_settings`` runs, so the factory
reads the four ``LOG_SINK_*`` integers while they are still unvalidated. A
malformed or out-of-range one must not raise there: the process still owes the
operator one ``worker.boot.failed`` line naming every offending key, and the
documented default has to be the value in effect.

These specs pin that fallback one knob at a time, pin the four knobs together,
and pin the fatal line the fallback protects. A further three pin the *value*
each fallback lands on — the documented 100 records per ship, 1000 buffered
records and 5000 ms deadline — because "some plausible default" is not the
contract: a fallback of 50, 500 or 1000 ms keeps every spec above green while
changing what the worker ships. The transport is intercepted with ``respx``
(conventions §3), so the module is hermetic and no spec touches the network.

Each shipping spec drains the batch through the sink's documented draining close
(``await aclose()``), so the attempt count is asserted on a resolved batch rather
than sampled mid-retry: a budget of 99 must never be read as four attempts
because the test happened to look between two of them.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, cast

import httpx
import pytest
import respx
from openpic_worker.boot import main
from openpic_worker.logging.get_logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.adapters.logging.betterstack import BetterStackSink
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The ingest endpoint the worker is configured with (``LOG_SINK_URL``).
INGEST_URL = "https://logs.example.test/ingest"

#: The source credential the worker is configured with (``LOG_SINK_TOKEN``).
SOURCE_CREDENTIAL = "log-sink-token-value"

#: The documented default of ``LOG_SINK_RETRY_BUDGET``: retries, not attempts.
DEFAULT_RETRY_BUDGET = 3

#: The documented default of ``LOG_SINK_BATCH_SIZE``: records in one ship.
DEFAULT_BATCH_SIZE = 100

#: The documented default of ``LOG_SINK_QUEUE_MAX``: records buffered before the
#: oldest waiting one is dropped.
DEFAULT_QUEUE_MAX = 1000

#: The documented default of ``LOG_SINK_TIMEOUT_MS``, as the sink holds it:
#: ``max(1, timeout_ms) / 1000`` seconds, so 5000 ms is five seconds.
DEFAULT_TIMEOUT_SECONDS = 5.0

#: The one line a boot with an invalid environment owes the operator (§6.1, §7).
FATAL_EVENT = "worker.boot.failed"

#: Response speed of the slow ingest handler: well over a clamped 1 ms deadline,
#: well under the documented 5000 ms one.
SLOW_INGEST_SECONDS = 0.05

#: The records every shipping spec emits; fewer than the documented batch of 100.
EMITTED = 3

#: A bounded drain, so a batch that never resolves fails with a statement, not a
#: hang. The retry budget's own backoff is ~2 s, and the slow ingest 50 ms.
DRAIN_DEADLINE_SECONDS = 10.0

TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"


def _install(monkeypatch: pytest.MonkeyPatch, environment: Mapping[str, str]) -> None:
    """Install one complete worker environment for the factory under test.

    Args:
        monkeypatch: The fixture that restores the environment afterwards.
        environment: The variables to install.

    """
    for name, value in environment.items():
        monkeypatch.setenv(name, value)


def _environment(worker_environment: dict[str, str], **overrides: str) -> dict[str, str]:
    """Return the valid fixture environment with the remote sink selected.

    Args:
        worker_environment: The valid environment from the shared fixture.
        **overrides: The logging keys this spec replaces.

    Returns:
        A complete environment for the factory under test.

    """
    environment = dict(worker_environment)
    environment["LOG_SINK"] = "betterstack"
    environment["LOG_SINK_URL"] = INGEST_URL
    environment["LOG_SINK_TOKEN"] = SOURCE_CREDENTIAL
    environment["LOG_LEVEL"] = "info"
    environment.update(overrides)
    return environment


def _emit(logger: Logger, count: int) -> None:
    """Emit ``count`` item-scoped records, the shape the pipeline logs.

    Args:
        logger: The logger the factory built.
        count: How many records to emit.

    """
    for index in range(count):
        logger.info(
            "pipeline.item.claimed",
            tenantId="tenant-1",
            eventId="event-1",
            kind="event_image",
            itemId=f"item-{index}",
        )


async def _drain(logger: Logger, *, what: str) -> None:
    """Drain the batch the factory's sink holds, and fail loudly if it never ends.

    The draining close returns once every pending record is shipped or dropped, so
    the assertions that follow see the batch's final attempt count.

    Args:
        logger: The logger the factory built over the selected sink.
        what: The malformed spelling under test, named in the failure message.

    Raises:
        AssertionError: When the batch has not resolved inside the deadline, which
            is how an unbounded retry budget fails with a statement, not a hang.

    """
    batch_sink = cast("BetterStackSink", logger.sink)
    try:
        await asyncio.wait_for(batch_sink.aclose(), timeout=DRAIN_DEADLINE_SECONDS)
    except TimeoutError:
        reason = (
            f"{what} must not keep the batch retrying: it did not resolve within "
            f"{DRAIN_DEADLINE_SECONDS}s"
        )
        raise AssertionError(reason) from None


def _elements(route: respx.Route, index: int) -> list[dict[str, object]]:
    """Return the JSON array one recorded post carried.

    Args:
        route: The intercepted ingest route.
        index: The post to decode, in arrival order.

    Returns:
        The batch as the ingest endpoint reads it.

    """
    return cast("list[dict[str, object]]", json.loads(route.calls[index].request.content))


def _items(route: respx.Route, index: int) -> list[str]:
    """Return the item id of every element in one recorded post, in order.

    Args:
        route: The intercepted ingest route.
        index: The post to decode, in arrival order.

    Returns:
        The item ids the batch carried.

    """
    return [cast("str", element["itemId"]) for element in _elements(route, index)]


def _records(stream: str) -> list[Mapping[str, object]]:
    """Parse a captured stdout stream as the one-JSON-object-per-line log.

    Args:
        stream: Captured stdout.

    Returns:
        One mapping per non-empty line.

    """
    return [
        cast("Mapping[str, object]", json.loads(line))
        for line in stream.splitlines()
        if line.strip()
    ]


def _expected_items(count: int) -> list[str]:
    """Return the item ids ``_emit`` produces, in emission order.

    Args:
        count: How many records were emitted.

    Returns:
        The item ids the batch must carry.

    """
    return [f"item-{index}" for index in range(count)]


async def test_a_malformed_batch_size_falls_back_to_the_documented_default(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK_BATCH_SIZE=abc`` must not raise: the default batch of 100 holds.

    The three records are far fewer than a batch, so they only leave the queue on
    the close; one POST carrying all three is what the documented default gives.
    """
    _install(monkeypatch, _environment(worker_environment, LOG_SINK_BATCH_SIZE="abc"))

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(202, json={}))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        assert type(logger.sink).__name__ == "BetterStackSink", (
            f"a malformed bound must not cost the selected sink, got {type(logger.sink).__name__}"
        )
        _emit(logger, EMITTED)
        logger.flush()
        await _drain(logger, what="LOG_SINK_BATCH_SIZE=abc")

    assert route.call_count == 1, (
        f"LOG_SINK_BATCH_SIZE=abc must fall back to the default, got {route.call_count} posts"
    )
    assert _items(route, 0) == _expected_items(EMITTED), (
        "the fallback batch size must ship every emitted record in one post"
    )


async def test_a_negative_queue_max_falls_back_to_the_documented_default(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK_QUEUE_MAX=-1`` must not raise, and must not evict a record.

    Passed through, a negative bound clamps to a queue of one and the third
    record evicts the first, so the shipped batch names fewer items than were
    emitted.
    """
    _install(monkeypatch, _environment(worker_environment, LOG_SINK_QUEUE_MAX="-1"))

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(202, json={}))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        _emit(logger, EMITTED)
        logger.flush()
        await _drain(logger, what="LOG_SINK_QUEUE_MAX=-1")

    assert route.call_count == 1, (
        f"LOG_SINK_QUEUE_MAX=-1 must fall back to the default, got {route.call_count} posts"
    )
    assert _items(route, 0) == _expected_items(EMITTED), (
        "the fallback queue must keep every record, in emission order"
    )


async def test_a_zero_timeout_ms_falls_back_to_the_documented_default(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK_TIMEOUT_MS=0`` must not raise, and the batch still ships.

    Passed through, a zero deadline clamps to one millisecond: an ingest call
    that takes fifty milliseconds is ended before it answers, and the batch is
    dropped after the retry budget instead of shipping.
    """

    async def _slow(_request: httpx.Request) -> httpx.Response:
        """Answer an ingest call that takes longer than a clamped deadline."""
        await asyncio.sleep(SLOW_INGEST_SECONDS)
        return httpx.Response(202, json={})

    _install(monkeypatch, _environment(worker_environment, LOG_SINK_TIMEOUT_MS="0"))

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(side_effect=_slow)
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        _emit(logger, EMITTED)
        logger.flush()
        await _drain(logger, what="LOG_SINK_TIMEOUT_MS=0")

    assert route.call_count == 1, (
        "LOG_SINK_TIMEOUT_MS=0 must fall back to the documented five seconds, so the "
        f"slow ingest ships on the first attempt; got {route.call_count} posts"
    )
    assert _items(route, 0) == _expected_items(EMITTED)


async def test_an_over_budget_retry_budget_falls_back_to_the_documented_default(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK_RETRY_BUDGET=99`` must not raise: the default budget of 3 holds.

    The budget is observable in the attempt count alone, read after the batch has
    resolved: an always-broken ingest is tried once, then retried the budget's
    number of times, and only then discarded.
    """
    _install(monkeypatch, _environment(worker_environment, LOG_SINK_RETRY_BUDGET="99"))

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(503))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        _emit(logger, EMITTED)
        logger.flush()
        await _drain(logger, what="LOG_SINK_RETRY_BUDGET=99")

    assert route.call_count == DEFAULT_RETRY_BUDGET + 1, (
        "LOG_SINK_RETRY_BUDGET=99 must fall back to the documented budget of 3, "
        f"which is 4 attempts; got {route.call_count}"
    )


# --- The documented value, not merely a plausible one ------------------------
#
# The four specs above prove the factory is total, and all of them still pass
# while the fallback is 50 / 500 / 1000 ms: a three-record batch sits under every
# candidate batch size, and a fifty-millisecond ingest sits under every candidate
# deadline. These three hold each fallback to the number `.env.example` and
# `Settings` document.


async def test_a_malformed_batch_size_falls_back_to_exactly_one_hundred_records(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK_BATCH_SIZE=abc`` must fall back to exactly 100 records per ship.

    One record past the documented batch is the cheapest discriminating shape:
    with a fallback of 100 it posts twice, 100 then 1; 50 posts three times and
    1000 posts once. A default of "ship everything pending" also passes the
    three-record spec above, and fails here.
    """
    overshoot = DEFAULT_BATCH_SIZE + 1
    _install(monkeypatch, _environment(worker_environment, LOG_SINK_BATCH_SIZE="abc"))

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(202, json={}))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        _emit(logger, overshoot)
        logger.flush()
        await _drain(logger, what="LOG_SINK_BATCH_SIZE=abc")

    assert route.call_count == 2, (
        "LOG_SINK_BATCH_SIZE=abc must fall back to the documented "
        f"{DEFAULT_BATCH_SIZE} records per ship, so {overshoot} records are two "
        f"posts; got {route.call_count} posts"
    )
    assert _items(route, 0) == _expected_items(DEFAULT_BATCH_SIZE), (
        f"the first post must carry exactly the documented {DEFAULT_BATCH_SIZE} records"
    )
    assert _items(route, 1) == _expected_items(overshoot)[DEFAULT_BATCH_SIZE:], (
        "the second post must carry the one record past the documented batch"
    )


async def test_a_malformed_queue_max_falls_back_to_exactly_one_thousand_records(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK_QUEUE_MAX=-1`` must fall back to exactly 1000 buffered records.

    ``emit`` is synchronous, so the flush task cannot run between the emits and
    the queue bound alone decides what survives. One record past the documented
    queue evicts exactly the oldest: ``item-1`` ships first and one record was
    dropped. A fallback of 500 evicts 501 and ships ``item-501`` first; an
    unbounded queue ships ``item-0`` first and drops nothing.
    """
    overshoot = DEFAULT_QUEUE_MAX + 1
    _install(monkeypatch, _environment(worker_environment, LOG_SINK_QUEUE_MAX="-1"))

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(202, json={}))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        sink = cast("BetterStackSink", logger.sink)
        _emit(logger, overshoot)
        logger.flush()
        await _drain(logger, what="LOG_SINK_QUEUE_MAX=-1")

    assert sink.dropped_count == 1, (
        "LOG_SINK_QUEUE_MAX=-1 must fall back to the documented "
        f"{DEFAULT_QUEUE_MAX} buffered records, so {overshoot} emits must evict "
        f"exactly the oldest one; got {sink.dropped_count} dropped"
    )
    shipped = [item for index in range(route.call_count) for item in _items(route, index)]
    assert shipped == _expected_items(overshoot)[1:], (
        "the documented queue must drop the oldest record only, keeping the rest in "
        "order: the survivors start at item-1 and end at the last emit"
    )


def test_a_malformed_timeout_ms_falls_back_to_exactly_five_seconds(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK_TIMEOUT_MS=0`` must fall back to exactly the documented 5000 ms.

    Characterization pin that reads one private attribute on purpose: the
    behaviour a 5000 ms deadline states is "an ingest taking four seconds still
    ships", and a spec that proves it spends four seconds of the suite's wall
    clock on a sleep. The sink stores the deadline it hands ``httpx`` as
    ``max(1, timeout_ms) / 1000`` seconds, so 5.0 is the documented 5000 ms while
    a 1000 ms fallback reads 1.0. Nothing is emitted, so no task starts and no
    socket is opened.
    """
    _install(monkeypatch, _environment(worker_environment, LOG_SINK_TIMEOUT_MS="0"))

    logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})

    assert type(logger.sink).__name__ == "BetterStackSink", (
        f"a malformed deadline must not cost the selected sink, got {type(logger.sink).__name__}"
    )
    sink = cast("BetterStackSink", logger.sink)
    assert sink._timeout_seconds == DEFAULT_TIMEOUT_SECONDS, (
        "LOG_SINK_TIMEOUT_MS=0 must fall back to the documented 5000 ms per ship "
        f"attempt, which the sink holds as {DEFAULT_TIMEOUT_SECONDS} s; "
        f"got {sink._timeout_seconds} s"
    )


async def test_all_four_malformed_sink_integers_still_ship_one_batch(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """All four knobs malformed at once: the factory is total and a record ships.

    The four spellings below are the ones the factory was told to parse
    defensively — a non-numeric batch size, a negative queue, a zero deadline and
    a budget above its maximum — so a single bad value cannot cost the boot its
    log line.
    """
    _install(
        monkeypatch,
        _environment(
            worker_environment,
            LOG_SINK_BATCH_SIZE="abc",
            LOG_SINK_QUEUE_MAX="-1",
            LOG_SINK_TIMEOUT_MS="0",
            LOG_SINK_RETRY_BUDGET="99",
        ),
    )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(202, json={}))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        assert type(logger.sink).__name__ == "BetterStackSink", (
            "four malformed bounds must not cost the selected sink, got "
            f"{type(logger.sink).__name__}"
        )
        _emit(logger, EMITTED)
        logger.flush()
        await _drain(logger, what="the four malformed LOG_SINK_* integers")

    assert route.call_count == 1, (
        f"four malformed bounds must all fall back to their defaults, got {route.call_count} posts"
    )
    assert _items(route, 0) == _expected_items(EMITTED), (
        "the documented default batch size of 100 must be in effect"
    )


def test_the_boot_writes_its_fatal_line_when_a_sink_integer_is_malformed(
    monkeypatch: pytest.MonkeyPatch,
    worker_environment: dict[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``LOG_SINK_BATCH_SIZE=abc`` must not pre-empt the boot's fatal line.

    The boot builds the logger before it validates the environment, so the
    factory sees the malformed value first. It must fall back, and the process
    must then report the invalid configuration as one ``fatal`` line on stdout,
    with no traceback on stderr (conventions §6.1, §7, §9).
    """
    environment = _environment(worker_environment, LOG_SINK_BATCH_SIZE="abc")
    del environment["MONGODB_URI"]
    _install(monkeypatch, environment)
    monkeypatch.delenv("MONGODB_URI", raising=False)

    code = main()

    captured = capsys.readouterr()
    records = _records(captured.out)

    assert code == 2, (
        "a misconfigured worker must exit 2 even when a sink bound is also "
        f"malformed, got {code}\nSTDOUT:\n{captured.out}\nSTDERR:\n{captured.err}"
    )
    assert len(records) == 1, f"the boot owes exactly one fatal line, got {captured.out!r}"
    assert records[0]["level"] == "fatal", f"the one line must be fatal, got {records[0]!r}"
    assert records[0]["event"] == FATAL_EVENT, (
        f"the one line must be {FATAL_EVENT}, got {records[0]['event']!r}"
    )
    assert "MONGODB_URI" in captured.out, (
        f"the fatal line must name the missing key, got {captured.out!r}"
    )
    assert captured.err == "", (
        f"a malformed sink bound must not raise a traceback, got {captured.err!r}"
    )
