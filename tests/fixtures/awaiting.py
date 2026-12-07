"""The one bounded wait a spec uses when the other side is a real service.

Contract: `docs/CONVENTIONS.md` §3 — a spec awaits the condition it measures
instead of sleeping for a fixed delay, and time moves only through an injected
seam.

``fixtures.scheduler_scenario.wait_until`` budgets event-loop **turns**, which is
exact against an in-memory fake: no turn passes while a fake is idle, so the budget
is a faithful abort condition. Against a real mongod, a real broker or a real
object store it is the wrong instrument — thousands of turns pass in microseconds
while one connection handshake is still in flight, and a healthy run fails as if
the implementation had stalled. This helper budgets wall-clock **time** instead,
and it polls the predicate rather than waiting a fixed delay in place of observing
it, so it is a bounded wait on a condition and never a sleep that hides one.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["POLL_SECONDS", "wait_until"]

#: How long the helper yields before it looks at the condition again.
POLL_SECONDS = 0.01


async def wait_until(predicate: Callable[[], bool], *, deadline_seconds: float) -> bool:
    """Poll ``predicate`` until it holds, within a bounded deadline.

    Args:
        predicate: The condition the real service must reach.
        deadline_seconds: How many wall-clock seconds the condition has to hold.

    Returns:
        ``True`` when the condition held; ``False`` when the deadline passed, so a
        spec fails with a named reason instead of hanging the suite.

    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + deadline_seconds
    while loop.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(POLL_SECONDS)
    return predicate()
