"""The queue adapters under test, built the way the worker builds its own.

Contract: `docs/CONVENTIONS.md` §3 (unit specs substitute an in-memory fake and
respx; no spec touches the network), §6.1 (application code logs through the
`Logger` port only) and §7 (a backing service sits behind a port, and every
transport, clock and logger is injected so a spec owns them).

Every builder here takes its seams from the caller, so a spec can hand in a
scripted transport, a fixed clock and a recording sink. Nothing is created at
import time: a module-level client would be exactly the global the injection
rule exists to forbid.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
from fakes.queue_rest import FakeBroker
from openpic_worker.adapters.queue.memory import MemoryQueue
from openpic_worker.adapters.queue.upstash import UpstashQueue
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime.clock import Clock, fixed_clock
from pydantic import SecretStr

from .queue_contract import QueueHarness

__all__ = [
    "FIXED_INSTANT",
    "MEMORY_PROVIDER",
    "QUEUE_CREDENTIAL",
    "QUEUE_URL",
    "TIMEOUT_MS",
    "TRACE_ID",
    "UPSTASH_PROVIDER",
    "WORKER_ID",
    "broker_harness",
    "memory_harness",
    "queue_logger",
    "upstash_queue",
]

#: The configured REST endpoint, taken from ``QUEUE_URL``.
QUEUE_URL = "https://queue.example.test"

#: The configured bearer token, taken from ``QUEUE_TOKEN``; distinctive on purpose
#: so a spec can prove it never reaches a log line, an error body or a domain field.
QUEUE_CREDENTIAL = "queue-token-value"

#: The process trace id and worker id the logger context carries (conventions §6.3).
TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"

#: The fixed instant the injected clock starts from; no spec reads the wall clock.
FIXED_INSTANT = datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

#: The configured deadline of one broker call, in milliseconds.
TIMEOUT_MS = 10_000

#: The provider names the two adapters report.
UPSTASH_PROVIDER = "upstash"
MEMORY_PROVIDER = "memory"


def queue_logger() -> tuple[Logger, MemorySink]:
    """Return a recording logger and the sink it writes to.

    The level is ``trace`` so every line an adapter emits is kept, and the
    context carries the two fields conventions §6.3 requires of every line.

    Returns:
        The port a spec hands the adapter, and the sink that holds its records.

    """
    sink = MemorySink()
    logger = Logger(
        sink,
        level="trace",
        context={"traceId": TRACE_ID, "workerId": WORKER_ID},
    )
    return logger, sink


def upstash_queue(
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    url: str = QUEUE_URL,
    token: str = QUEUE_CREDENTIAL,
    timeout_ms: int = TIMEOUT_MS,
    logger: Logger | None = None,
    clock: Clock | None = None,
) -> UpstashQueue:
    """Build the Upstash adapter over the seams the caller supplies.

    Args:
        transport: The HTTP transport; ``None`` builds the real one, which is
            only correct for the integration layer.
        url: The REST endpoint (``QUEUE_URL``); the shim's URL in that layer.
        token: The bearer credential (``QUEUE_TOKEN``); the shim's token there.
        timeout_ms: The deadline of one broker call.
        logger: The port the adapter logs through; a throwaway recorder by default.
        clock: The clock seam; a fixed clock by default.

    Returns:
        The adapter, and nothing else: it owns no module-level state.

    """
    return UpstashQueue(
        url=url,
        token=SecretStr(token),
        timeout_ms=timeout_ms,
        clock=clock if clock is not None else fixed_clock(FIXED_INSTANT),
        logger=logger if logger is not None else queue_logger()[0],
        transport=transport,
    )


def memory_queue() -> MemoryQueue:
    """Build the in-memory adapter, which needs no transport and no clock.

    Returns:
        An empty adapter, the double a spec substitutes for the broker.

    """
    return MemoryQueue()


def memory_harness() -> QueueHarness:
    """Build the conformance harness for the memory adapter.

    Returns:
        The harness the shared suite drives.

    """
    queue = memory_queue()
    return QueueHarness(queue=queue, provider=MEMORY_PROVIDER, aclose=queue.aclose)


def broker_harness() -> QueueHarness:
    """Build the conformance harness for the Upstash adapter over the REST fake.

    Returns:
        The harness the shared suite drives, with no network involved.

    """
    broker = FakeBroker()
    queue = upstash_queue(httpx.MockTransport(broker))
    return QueueHarness(queue=queue, provider=UPSTASH_PROVIDER, aclose=queue.aclose)
