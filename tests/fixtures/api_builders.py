"""The signed internal-API client under test, built the way the boot builds it.

Contract: `docs/CONVENTIONS.md` §3 (a unit spec substitutes an in-memory fake and
respx; no spec touches the network), §6.1 (application code logs through the
`Logger` port only) and §7 (every backing service sits behind a port, and every
transport, clock and logger is injected so a spec owns them).

Every builder takes its seams from the caller, so a spec can hand in a scripted
control plane, a fixed clock and a recording sink. Nothing is created at import
time: a module-level client would be exactly the global the injection rule exists
to forbid.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.adapters.api.client import InternalApiClient
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime.clock import Clock, fixed_clock
from pydantic import SecretStr

from fixtures.api_values import (
    API_CREDENTIAL,
    BASE_URL,
    FIXED_INSTANT,
    TIMEOUT_MS,
    TRACE_ID,
    WORKER_ID,
)

if TYPE_CHECKING:
    import httpx

__all__ = ["api_logger", "internal_api"]


def api_logger() -> tuple[Logger, MemorySink]:
    """Return a recording logger and the sink it writes to.

    The level is ``trace`` so every line the client emits is kept, and the context
    carries the two fields conventions §6.3 requires of every line.

    Returns:
        The port a spec hands the client, and the sink that holds its records.

    """
    sink = MemorySink()
    logger = Logger(
        sink,
        level="trace",
        context={"traceId": TRACE_ID, "workerId": WORKER_ID},
    )
    return logger, sink


def internal_api(
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    base_url: str = BASE_URL,
    credential: str = API_CREDENTIAL,
    timeout_ms: int = TIMEOUT_MS,
    logger: Logger | None = None,
    clock: Clock | None = None,
) -> InternalApiClient:
    """Build the signed client over the seams the caller supplies.

    Args:
        transport: The HTTP transport; ``None`` builds the real one, which is only
            correct for a layer that reaches the control plane.
        base_url: The configured base (``INTERNAL_API_BASE_URL``).
        credential: The shared secret (``INTERNAL_API_SECRET``).
        timeout_ms: The deadline of one call, in milliseconds.
        logger: The port the client logs through; a throwaway recorder by default.
        clock: The clock seam; a fixed clock by default.

    Returns:
        The client, and nothing else: it owns no module-level state.

    """
    return InternalApiClient(
        base_url=base_url,
        secret=SecretStr(credential),
        timeout_ms=timeout_ms,
        clock=clock if clock is not None else fixed_clock(FIXED_INSTANT),
        logger=logger if logger is not None else api_logger()[0],
        transport=transport,
    )
