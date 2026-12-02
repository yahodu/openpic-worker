"""I1-I3 — the ingest contract, a partial failure and the port's redaction.

Contract: `docs/CONVENTIONS.md` §3 (``respx`` is the HTTP fake of the contract
layer and no test touches the network), §6.1 (``betterstack`` tees to stdout and
ships batches over ``httpx``; a failed batch logs ``warn logging.sink_dropped``
with ``droppedCount``) and §6.5 (the redactor runs at the port, so a sink cannot
leak what the port masked).

Every spec drives the real wiring — ``LOG_SINK=betterstack`` through
``get_logger`` — and intercepts the request at the ``httpx`` layer, so the
endpoint contract is asserted without a live service and without importing the
adapter the RED stage does not have yet. The draining close is pinned in
``tests/unit/test_betterstack_sink.py``; here the assertions wait, bounded, for
the recorded request.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, cast

import httpx
import pytest
import respx
from openpic_worker.logging.get_logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.integration

#: The ingest endpoint the worker is configured with (``LOG_SINK_URL``).
INGEST_URL = "https://logs.example.test/ingest"

#: The source credential the worker is configured with (``LOG_SINK_TOKEN``).
SOURCE_CREDENTIAL = "log-sink-token-value"

TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"

#: RFC 3339, UTC, three fractional digits and a Zulu offset (conventions §6.3).
TS_PATTERN = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z\Z")

#: The ingest field set one record may carry (conventions §6.3, renamed per §6.1).
BATCH_FIELDS = frozenset({"dt", "message", "level", "traceId", "workerId"})

#: A bounded wait, so a ship that never happens fails with a statement, not a hang.
SHIP_TIMEOUT_SECONDS = 2.0


def _install(monkeypatch: pytest.MonkeyPatch, environment: Mapping[str, str]) -> None:
    """Install one complete worker environment for the factory under test."""
    for name, value in environment.items():
        monkeypatch.setenv(name, value)


def _environment(worker_environment: dict[str, str], **overrides: str) -> dict[str, str]:
    """Return the valid fixture environment with the logging keys replaced."""
    environment = dict(worker_environment)
    environment["LOG_SINK"] = "betterstack"
    environment["LOG_SINK_URL"] = INGEST_URL
    environment["LOG_SINK_TOKEN"] = SOURCE_CREDENTIAL
    environment["LOG_LEVEL"] = "info"
    environment.update(overrides)
    return environment


async def _wait_for_calls(route: respx.Route, expected: int) -> None:
    """Wait, bounded, until the ingested endpoint has seen ``expected`` posts.

    Args:
        route: The intercepted ingest route.
        expected: The number of posts the contract promises.

    Raises:
        AssertionError: When the endpoint has not been called in time, which is
            how a sink that never ships fails with a statement instead of a hang.

    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + SHIP_TIMEOUT_SECONDS
    while route.call_count < expected:
        assert loop.time() < deadline, (
            f"the ingest endpoint must receive {expected} POST(s), got {route.call_count}"
        )
        await asyncio.sleep(0.005)


def _elements(route: respx.Route, index: int) -> list[dict[str, object]]:
    """Return the JSON array one recorded post carried."""
    return cast("list[dict[str, object]]", json.loads(route.calls[index].request.content))


def _dropped_lines(stream: str) -> list[Mapping[str, object]]:
    """Return every ``logging.sink_dropped`` line the stdout tee wrote."""
    lines: list[Mapping[str, object]] = []
    for line in stream.splitlines():
        if not line.strip():
            continue
        document = cast("Mapping[str, object]", json.loads(line))
        if document["event"] == "logging.sink_dropped":
            lines.append(document)
    return lines


async def test_a_batch_is_one_post_to_the_configured_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    worker_environment: dict[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The endpoint, the bearer, the array shape and the documented field set."""
    _install(monkeypatch, _environment(worker_environment))
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(202, json={}))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        logger.info(
            "pipeline.item.claimed",
            tenantId="tenant-1",
            eventId="event-1",
            kind="event_image",
        )
        logger.info(
            "pipeline.image.done",
            tenantId="tenant-1",
            eventId="event-1",
            kind="event_image",
            itemId="item-2",
            durationMs=42,
            attempt=2,
            queueKey="q:image",
        )
        logger.flush()
        await _wait_for_calls(route, 1)
        logger.close()

    request = route.calls[0].request
    assert request.method == "POST"
    assert str(request.url) == INGEST_URL
    assert request.headers["authorization"] == f"Bearer {SOURCE_CREDENTIAL}"
    assert request.headers["content-type"].startswith("application/json")
    assert isinstance(json.loads(request.content), list), "one batch is one JSON array"
    body = _elements(route, 0)
    assert len(body) == 2, f"the pending batch ships whole, got {body!r}"
    assert set(body[0]) == BATCH_FIELDS | {"tenantId", "eventId", "kind"}
    assert body[0]["message"] == "pipeline.item.claimed"
    assert set(body[1]) == BATCH_FIELDS | {
        "tenantId",
        "eventId",
        "kind",
        "itemId",
        "durationMs",
        "attempt",
        "queueKey",
    }
    assert body[1]["message"] == "pipeline.image.done"
    assert TS_PATTERN.fullmatch(cast("str", body[1]["dt"])) is not None, (
        f"dt is the record's RFC 3339 timestamp, got {body[1]['dt']!r}"
    )
    assert capsys.readouterr().out.count("\n") == 2, "the tee wrote one line per record"


async def test_a_partial_failure_ships_the_second_batch_and_drops_the_first(
    monkeypatch: pytest.MonkeyPatch,
    worker_environment: dict[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 500 batch is dropped; the next batch still ships and only it is lost."""
    _install(
        monkeypatch,
        _environment(worker_environment, LOG_SINK_BATCH_SIZE="2", LOG_SINK_RETRY_BUDGET="0"),
    )
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(
            side_effect=[httpx.Response(500), httpx.Response(202, json={})]
        )
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        for index in range(4):
            logger.info(
                "pipeline.item.claimed",
                tenantId="tenant-1",
                eventId="event-1",
                kind="event_image",
                itemId=f"item-{index}",
            )
        logger.flush()
        await _wait_for_calls(route, 2)
        logger.close()

    assert route.calls[0].response.status_code == 500
    assert route.calls[1].response.status_code == 202
    first = [cast("str", element["itemId"]) for element in _elements(route, 0)]
    second = [cast("str", element["itemId"]) for element in _elements(route, 1)]
    assert first == ["item-0", "item-1"], f"the dropped batch is the first one, got {first}"
    assert second == ["item-2", "item-3"], f"the next batch still ships, got {second}"
    dropped = _dropped_lines(capsys.readouterr().out)
    assert len(dropped) == 1, f"one discard, one warn, got {dropped!r}"
    assert dropped[0]["droppedCount"] == len(first)
    assert dropped[0]["sinkName"] == "betterstack"


async def test_the_port_redacts_a_token_in_an_unexpected_field_before_the_ship(
    monkeypatch: pytest.MonkeyPatch,
    worker_environment: dict[str, str],
) -> None:
    """A sink cannot leak what the port masked (conventions §6.5)."""
    marker = "leaked-annotation-marker"
    _install(monkeypatch, _environment(worker_environment))
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(INGEST_URL).mock(return_value=httpx.Response(202, json={}))
        logger = get_logger(level="info", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
        logger.info(
            "pipeline.item.claimed",
            tenantId="tenant-1",
            eventId="event-1",
            kind="event_image",
            annotation=f"bearer {marker}",
        )
        logger.flush()
        await _wait_for_calls(route, 1)
        logger.close()

    raw = route.calls[0].request.content.decode()
    assert marker not in raw, f"the token reached the transport: {raw}"
    assert "[REDACTED]" in raw, "the credential-shaped value must arrive masked"
    annotation = _elements(route, 0)[0]["annotation"]
    assert annotation == "Bearer [REDACTED]"
