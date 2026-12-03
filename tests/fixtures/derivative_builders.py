"""The derivative-complete client under test, wired the way the boot wires it.

Contract: `docs/API Contract.md` §10.3.2 (``POST
/internal/media/derivative-complete``) and §0.15 (an object key never crosses the
wire), and `docs/CONVENTIONS.md` §3 (a unit spec substitutes an in-memory fake and
never the network), §6.1 (application code logs through the ``Logger`` port only)
and §7 (every transport, clock, logger and generator is injected).

The handle generator is the worker's own randomness seam
(``openpic_worker.runtime.random``), so a spec seeds it and replays the handle.
Nothing is created at import time: a module-level client would be the global the
injection rule forbids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx
from fakes.api_control_plane import FakeControlPlane
from openpic_worker.adapters.api.derivative import DerivativeClient
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime.clock import fixed_clock
from openpic_worker.runtime.random import seeded_random

from fixtures.api_builders import internal_api
from fixtures.api_values import BASE_URL, FIXED_INSTANT, TRACE_ID, WORKER_ID

if TYPE_CHECKING:
    from random import Random

    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.runtime.clock import Clock

__all__ = ["DERIVATIVE_URL", "HANDLE_SEED", "DerivativeHarness", "derivative_harness"]

#: The derivative-complete route under the configured base (contract §10.3.2).
DERIVATIVE_URL = f"{BASE_URL}/internal/media/derivative-complete"

#: The seed the handle generator is driven with; a spec that needs a different
#: handle stream passes its own.
HANDLE_SEED = 20261203


@dataclass(frozen=True)
class DerivativeHarness:
    """Every seam of one derivative-complete client."""

    client: DerivativeClient
    api: InternalApiClient
    transport: FakeControlPlane
    logger: Logger
    sink: MemorySink
    refs: Random
    clock: Clock


def derivative_harness(
    *,
    clock: Clock | None = None,
    handle_seed: int = HANDLE_SEED,
) -> DerivativeHarness:
    """Build one derivative-complete client over hand-driven seams.

    Args:
        clock: The clock seam; a fixed clock at the fixture instant by default.
        handle_seed: The seed the opaque handle generator is driven with.

    Returns:
        The client and every seam it was built from.

    """
    sink = MemorySink()
    logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    active_clock: Clock = clock if clock is not None else fixed_clock(FIXED_INSTANT)
    transport = FakeControlPlane()
    api = internal_api(httpx.MockTransport(transport), logger=logger, clock=active_clock)
    refs = seeded_random(handle_seed)
    return DerivativeHarness(
        client=DerivativeClient(client=api, logger=logger, refs=refs),
        api=api,
        transport=transport,
        logger=logger,
        sink=sink,
        refs=refs,
        clock=active_clock,
    )
