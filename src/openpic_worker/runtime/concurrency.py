"""Bounded concurrency and structured supervision.

Contract: `docs/CONVENTIONS.md` §8 (async discipline) — "bounded concurrency with
a ``Semaphore``, never ``asyncio.gather`` over an unbounded input" and
"structured concurrency with ``TaskGroup``; a crashed task cancels its group" —
and §7 bounds the loop at ``MAX_CONCURRENCY``.

``bounded_concurrency(limit)`` is one reusable async context manager over a
single semaphore, so every task that enters the same object shares the budget.
``run_supervised(operations)`` runs the named operations in one ``TaskGroup``:
the first child to raise cancels its siblings, every cancelled sibling is
recorded once at ``warn``, and the group error surfaces unchanged.
"""

from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from types import TracebackType

    from openpic_worker.logging.port import Logger

__all__ = ["bounded_concurrency", "run_supervised"]


class _BoundedConcurrency(AbstractAsyncContextManager[None]):
    """One semaphore every task entering the same object shares."""

    def __init__(self, limit: int) -> None:
        """Build the limiter, refusing a budget no task could ever enter.

        Args:
            limit: The most tasks that may hold a slot at once.

        Raises:
            ValueError: When ``limit`` is below one.

        """
        if limit < 1:
            message = f"bounded_concurrency needs a limit of at least 1, got {limit}"
            raise ValueError(message)
        self._semaphore = asyncio.Semaphore(limit)

    @override
    async def __aenter__(self) -> None:
        """Wait for a slot; cancellation propagates and holds no slot."""
        await self._semaphore.acquire()

    @override
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the slot on the normal and the raising path alike.

        Args:
            exc_type: The raised type, if the body raised.
            exc: The raised instance, if the body raised.
            traceback: The raised traceback, if the body raised.

        """
        self._semaphore.release()


def bounded_concurrency(limit: int) -> AbstractAsyncContextManager[None]:
    """Return one reusable limiter over a shared semaphore.

    Determinism contract: the peak in flight never exceeds ``limit``, and a slot
    is released on both the returning and the raising path. The limiter has no
    cancellation behaviour of its own: a cancelled task simply releases its
    slot, so a cancelled task cannot leak a permit.

    Args:
        limit: The most tasks that may hold a slot at once.

    Returns:
        An async context manager closed over the one semaphore it validates.

    Raises:
        ValueError: When ``limit`` is below one, refused eagerly.

    """
    return _BoundedConcurrency(limit)


async def run_supervised(
    operations: Mapping[str, Callable[[], Awaitable[object]]], *, logger: Logger
) -> None:
    """Run the named operations in one ``TaskGroup``.

    Determinism contract: the operations start in mapping order and the group
    error is re-raised unchanged, so a caller sees the crash itself and not a
    summary of it. Cancellation is the supervision contract: when one child
    raises, its siblings are cancelled, each cancelled sibling logs one ``warn``
    (``runtime.supervision.cancelled``, naming it in ``task``) and re-raises, and
    this helper itself does not log the crash — the caller maps it.

    Args:
        operations: Each task's name and the coroutine factory to run.
        logger: The port the sibling cancellations are reported through.

    """
    async with asyncio.TaskGroup() as group:
        for name, operation in operations.items():
            group.create_task(_supervised(name, operation, logger), name=name)


async def _supervised(
    name: str, operation: Callable[[], Awaitable[object]], logger: Logger
) -> None:
    """Run one child, recording its cancellation once and re-raising it.

    Args:
        name: The child's name in the plan.
        operation: The coroutine factory to run.
        logger: The port the cancellation is reported through.

    """
    try:
        await operation()
    except asyncio.CancelledError:
        logger.log("warn", "runtime.supervision.cancelled", task=name)
        raise
