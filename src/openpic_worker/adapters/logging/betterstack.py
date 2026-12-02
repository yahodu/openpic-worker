"""The Better Stack sink: tee every line, ship batches, drop rather than block.

Contract: `docs/CONVENTIONS.md` §6.1 (the ``betterstack`` sink tees to the port's
stdout and ships batches over ``httpx``; a remote sink never blocks the event
loop, never raises into the caller and never loses the local line; a failed ship
logs ``warn logging.sink_dropped`` with ``droppedCount``), §6.5 (the ingest
token, the endpoint's query string and a record body are never-log values) and
§7 (every knob is a bounded setting and every I/O call carries a timeout).

This is the only module that names the vendor, so swapping it is one module and
one ``LOG_SINK`` value (conventions §6.6). The caller only appends: a bounded
deque holds the records, and one background task owns every request.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import secrets
from collections import deque
from typing import TYPE_CHECKING, cast

import httpx

from openpic_worker.logging.port import LogRecord, now_rfc3339
from openpic_worker.logging.stdout_sink import StdoutSink

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pydantic import SecretStr

    from openpic_worker.logging.port import Sink

__all__ = ["BetterStackSink"]

#: The event a discarded batch reports, at ``warn`` (conventions §6.1).
_DROPPED_EVENT = "logging.sink_dropped"

#: The name a drop line carries, so an operator knows which sink discarded.
_SINK_NAME = "betterstack"

#: The first delay of a retry; every later attempt doubles it (conventions §7).
_DEFAULT_BACKOFF_SECONDS = 0.25

#: The status class that retires a batch; the ingest endpoint answers 202.
_ACCEPTED_CLASS = 2

#: The statuses worth another attempt: a throttled or a broken ingest endpoint.
_THROTTLED_STATUS = 429
_SERVER_ERROR_STATUS = 500


class BetterStackSink:
    """Ship checked records in batches, without ever blocking or raising at the caller."""

    def __init__(
        self,
        *,
        url: str,
        token: SecretStr,
        batch_size: int,
        queue_max: int,
        timeout_ms: int,
        retry_budget: int,
        retry_backoff_seconds: float = _DEFAULT_BACKOFF_SECONDS,
        tee: Sink | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        jitter_seed: int | None = None,
    ) -> None:
        """Bind the endpoint, the bounds and the local tee.

        Args:
            url: The ingest endpoint (``LOG_SINK_URL``); empty disables the ship.
            token: The source credential (``LOG_SINK_TOKEN``); empty disables it.
            batch_size: The records one request carries.
            queue_max: The records that may wait to ship; the oldest is dropped.
            timeout_ms: The deadline of one request, in milliseconds.
            retry_budget: The retries one batch may spend before it is dropped.
            retry_backoff_seconds: The first retry delay; it doubles per attempt.
            tee: The local sink every record is copied to; stdout by default.
            transport: The HTTP transport; ``None`` builds the real one.
            sleep: The delay callable; ``None`` uses ``asyncio.sleep``.
            jitter_seed: The seed of the retry jitter; ``None`` is unseeded.

        """
        self._url = url
        self._token = token
        self._batch_size = max(1, batch_size)
        self._queue_max = max(1, queue_max)
        self._timeout_seconds = max(1, timeout_ms) / 1000
        self._retry_budget = max(0, retry_budget)
        self._retry_backoff = retry_backoff_seconds
        self._tee = tee if tee is not None else StdoutSink()
        self._transport = transport
        self._sleep = sleep if sleep is not None else asyncio.sleep
        self._seed = jitter_seed if jitter_seed is not None else secrets.randbits(64)
        self._configured = bool(url.strip() and token.get_secret_value().strip())
        self._pending: deque[LogRecord] = deque()
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._client: httpx.AsyncClient | None = None
        self._requested = False
        self._stopped = False
        self._closed = False
        #: The records discarded by a failed batch or by a queue overflow.
        self.dropped_count = 0

    def emit(self, record: LogRecord) -> None:
        """Copy the record to the local stream and queue it for the ship.

        The caller never waits: this only appends, so a remote outage cannot slow
        a pipeline stage. A full queue drops the oldest waiting record.

        Args:
            record: The checked record the port built.

        """
        self._tee.emit(record)
        if not self._configured or self._stopped or not self._start():
            return
        if len(self._pending) >= self._queue_max:
            self._record_drop([self._pending.popleft()], None)
        self._pending.append(record)
        self._wake.set()

    def flush(self) -> None:
        """Ask the flush task to ship the pending batch now, without waiting."""
        self._requested = True
        if self._task is not None:
            self._wake.set()

    def close(self) -> None:
        """Stop the flush task without waiting; the port's close cannot await."""
        self._requested = True
        self._stopped = True
        if self._task is not None:
            self._task.cancel()

    async def aclose(self) -> None:
        """Drain everything pending, stop the flush task and release the client."""
        if self._closed:
            return
        self._closed = True
        self._requested = True
        self._stopped = True
        if self._task is not None:
            self._wake.set()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self._client is not None:
            await self._client.aclose()

    async def _run(self) -> None:
        """Ship every full batch, and the remainder once a flush or a stop asks.

        The task is started on the first emit that has a running loop and stopped
        by ``aclose``; every exception a transport raises is classified inside
        ``_ship``, so this task never fails (conventions §6.1).
        """
        while True:
            await self._wake.wait()
            self._wake.clear()
            while len(self._pending) >= self._batch_size:
                await self._ship(self._take(self._batch_size))
            if self._requested:
                self._requested = False
                if self._pending:
                    await self._ship(self._take(len(self._pending)))
            if self._stopped:
                return

    def _start(self) -> bool:
        """Start the flush task on the running loop, or report that there is none."""
        if self._task is not None:
            return True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # The boot emits before the loop exists; that path only tees.
            return False
        self._task = loop.create_task(self._run())
        return True

    def _take(self, count: int) -> list[LogRecord]:
        """Remove up to ``count`` of the oldest waiting records."""
        return [self._pending.popleft() for _ in range(min(count, len(self._pending)))]

    async def _ship(self, batch: list[LogRecord]) -> None:
        """Post one batch, retry inside the budget, then drop it once at warn."""
        for attempt in range(self._retry_budget + 1):
            error, retryable = await self._send(batch)
            if error is None:
                return
            if not retryable or attempt == self._retry_budget:
                self._record_drop(batch, error)
                return
            base = self._retry_backoff * 2**attempt
            await self._sleep(base + self._jitter(attempt) * base / 2)

    def _jitter(self, attempt: int) -> float:
        """Return the seeded jitter of one retry, as a fraction of half its delay.

        The draw is a hash of the seed and the attempt, so the same seed replays
        the same delays and two seeds do not, without a shared global generator.

        Args:
            attempt: The zero-based retry number.

        Returns:
            A reproducible fraction in ``[0, 1)``.

        """
        material = f"{self._seed}:{attempt}".encode()
        digest = hashlib.blake2b(material, digest_size=8).digest()
        return int.from_bytes(digest, "big") / 2**64

    async def _send(self, batch: list[LogRecord]) -> tuple[dict[str, str] | None, bool]:
        """Post one batch and classify the outcome for the caller.

        Args:
            batch: The records to ship in one request.

        Returns:
            ``(None, False)`` when the batch was accepted; otherwise the
            ``{type, code}`` a drop line may report and whether a retry is worth
            an attempt. Neither the response body nor the exception text is kept.

        """
        try:
            response = await asyncio.wait_for(
                self._http().post(
                    self._url,
                    json=[_element(record) for record in batch],
                    headers={"Authorization": f"Bearer {self._token.get_secret_value()}"},
                ),
                self._timeout_seconds,
            )
        except TimeoutError:
            return {"type": "TimeoutError", "code": "timeout"}, True
        except httpx.TimeoutException:
            return {"type": "TimeoutError", "code": "timeout"}, True
        except httpx.HTTPError as error:
            return {"type": type(error).__name__, "code": "transport"}, True
        except Exception as error:
            # A library bug in the transport may not take the worker down.
            return {"type": type(error).__name__, "code": "transport"}, True
        if response.status_code // 100 == _ACCEPTED_CLASS:
            return None, False
        retryable = response.status_code == _THROTTLED_STATUS or (
            response.status_code >= _SERVER_ERROR_STATUS
        )
        return {"type": "HTTPStatus", "code": str(response.status_code)}, retryable

    def _http(self) -> httpx.AsyncClient:
        """Return the client, built on the first ship so an idle sink owns no socket."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport, timeout=self._timeout_seconds
            )
        return self._client

    def _record_drop(self, batch: list[LogRecord], error: dict[str, str] | None) -> None:
        """Count one discarded batch and state it once at warn (conventions §6.1)."""
        self.dropped_count += len(batch)
        first = batch[0]
        line: dict[str, object] = {
            "ts": now_rfc3339(),
            "level": "warn",
            "event": _DROPPED_EVENT,
            "traceId": first.trace_id,
            "workerId": first.worker_id,
            "droppedCount": len(batch),
            "sinkName": _SINK_NAME,
        }
        if error is not None:
            line["err"] = error
        self._tee.emit(LogRecord.model_validate(line))


def _element(record: LogRecord) -> dict[str, object]:
    """Return one record in the ingest element shape.

    The ingest endpoint names the timestamp ``dt`` and the event ``message``, and
    every other record field travels under its alias (conventions §6.1, §6.3).

    Args:
        record: The checked record the port built.

    Returns:
        The element as the ingest endpoint reads it, with no null field.

    """
    element = cast("dict[str, object]", record.model_dump(exclude_none=True))
    element["dt"] = element.pop("ts")
    element["message"] = element.pop("event")
    return element
