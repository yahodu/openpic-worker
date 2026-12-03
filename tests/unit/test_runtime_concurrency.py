"""U6 and U7 — bounded concurrency, and supervision that cancels the siblings.

Contract: `docs/CONVENTIONS.md` §8 (async discipline) — "bounded concurrency with
a ``Semaphore``, never ``asyncio.gather`` over an unbounded input" and
"structured concurrency with ``TaskGroup``; a crashed task cancels its group";
§7 bounds the loop at ``MAX_CONCURRENCY``.

Two seams:

- ``bounded_concurrency(limit)`` returns one reusable async context manager over
  a single semaphore. Every task that enters the same object shares the budget,
  so a spec submits many tasks through one limiter and observes the peak. The
  limit is validated eagerly: ``bounded_concurrency(0)`` raises ``ValueError``.
  A slot is released on the normal path and on the raising path alike.
- ``run_supervised(operations, logger=...)`` runs one ``TaskGroup`` over the
  named operations, so the first child to raise cancels its siblings. The group
  error is re-raised unchanged — the caller sees the crash, never a summary of
  it — and every sibling the crash cancelled is recorded as one ``warn`` line,
  ``runtime.supervision.cancelled``, carrying the sibling's name in ``task``.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast

import pytest
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime.concurrency import bounded_concurrency, run_supervised

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: The two mandatory fields of every line (conventions §6.3).
TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"
CONTEXT: dict[str, str] = {"traceId": TRACE_ID, "workerId": WORKER_ID}

#: The peak the limiter is pinned at, and the submission count far above it.
LIMIT = 4
SUBMISSIONS = 50

#: The number of siblings that must be running before the crash is raised.
SIBLING_COUNT = 2

#: The message of the child failure the group must surface (EM101: no literal in a raise).
CRASH_MESSAGE = "boom"


class _Gauge:
    """Count the tasks holding a slot and remember the highest count."""

    def __init__(self) -> None:
        """Start with nothing in flight and a peak of zero."""
        self.in_flight = 0
        self.peak = 0

    def enter(self) -> None:
        """Record one task acquiring a slot."""
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)

    def leave(self) -> None:
        """Record one task releasing its slot."""
        self.in_flight -= 1


def _logger() -> tuple[Logger, MemorySink]:
    """Build the port over a memory sink at ``debug``.

    Returns:
        The logger a spec injects, and the sink that holds what it emitted.

    """
    sink = MemorySink()
    return Logger(sink, level="debug", context=CONTEXT), sink


def _fields(record: LogRecord) -> dict[str, object]:
    """Return one record's fields, extras included, for a field-level assertion.

    Args:
        record: The record the port built.

    Returns:
        The record's fields, with the contract's aliases (``traceId``).

    """
    return cast("dict[str, object]", record.model_dump())


class TestBoundedConcurrency:
    """U6 — the peak in flight never exceeds the limit, and a slot is always released."""

    async def test_fifty_submissions_peak_at_exactly_the_limit(self) -> None:
        """Fifty tasks through a limiter of four must peak at four, not more and not fewer."""
        gauge = _Gauge()
        limiter = bounded_concurrency(LIMIT)

        async def task() -> None:
            """Hold the limiter's slot, yield, and release it."""
            async with limiter:
                gauge.enter()
                await asyncio.sleep(0)
                gauge.leave()

        await asyncio.gather(*(task() for _ in range(SUBMISSIONS)))

        assert gauge.peak == LIMIT, (
            f"a limiter of {LIMIT} over {SUBMISSIONS} tasks must peak at {LIMIT}, got {gauge.peak}"
        )
        assert gauge.in_flight == 0, "every task must have released its slot"

    async def test_a_limit_of_one_serialises_the_work(self) -> None:
        """One slot must let exactly one task hold it at a time."""
        gauge = _Gauge()
        limiter = bounded_concurrency(1)

        async def task() -> None:
            """Hold the single slot, yield, and release it."""
            async with limiter:
                gauge.enter()
                await asyncio.sleep(0)
                gauge.leave()

        await asyncio.gather(*(task() for _ in range(10)))

        assert gauge.peak == 1

    async def test_a_failed_body_releases_its_slot(self) -> None:
        """A task that raises must not leak the slot, or the loop drains to zero."""
        limiter = bounded_concurrency(1)

        async def failing() -> None:
            """Raise while holding the only slot."""
            async with limiter:
                raise RuntimeError(CRASH_MESSAGE)

        with pytest.raises(RuntimeError):
            await failing()

        async with limiter:
            pass

    @pytest.mark.parametrize("limit", [0, -1], ids=["zero", "negative"])
    def test_a_limit_below_one_is_refused(self, limit: int) -> None:
        """A limit of zero would hang the first task forever, so it must be refused.

        Args:
            limit: The limit the limiter is asked to enforce.

        """
        with pytest.raises(ValueError):
            bounded_concurrency(limit)


class TestStructuredSupervision:
    """U7 — a crashed child cancels its siblings, and the group error surfaces."""

    async def test_a_crashed_child_cancels_its_siblings_and_the_group_error_surfaces(self) -> None:
        """The caller must see the crash, and no sibling may keep running after it."""
        logger, sink = _logger()
        ready = asyncio.Event()
        hold = asyncio.Event()
        started: list[str] = []
        cancelled: list[str] = []

        def sibling(name: str) -> Callable[[], Awaitable[object]]:
            """Build one sibling that blocks until the group cancels it.

            Args:
                name: The sibling's name in the plan.

            Returns:
                The async sibling body.

            """

            async def task() -> object:
                """Wait to be cancelled and record the cancellation."""
                started.append(name)
                if len(started) == SIBLING_COUNT:
                    ready.set()
                try:
                    await hold.wait()
                except asyncio.CancelledError:
                    cancelled.append(name)
                    raise
                return name

            return task

        async def crashing() -> object:
            """Wait until every sibling is running, then raise.

            Returns:
                Nothing: the call always raises.

            Raises:
                RuntimeError: The crash the group must surface.

            """
            await ready.wait()
            raise RuntimeError(CRASH_MESSAGE)

        operations: dict[str, Callable[[], Awaitable[object]]] = {
            "sibling-a": sibling("sibling-a"),
            "sibling-b": sibling("sibling-b"),
            "crasher": crashing,
        }

        with pytest.raises(ExceptionGroup) as raised:
            await run_supervised(operations, logger=logger)

        assert [type(leaf) for leaf in raised.value.exceptions] == [RuntimeError], (
            f"the group error must carry the child's failure unchanged, got {raised.value!r}"
        )
        assert sorted(cancelled) == ["sibling-a", "sibling-b"], (
            f"both siblings must observe their cancellation, got {cancelled!r}"
        )
        records = [(record.level, record.event) for record in sink.records]
        assert records == [
            ("warn", "runtime.supervision.cancelled"),
            ("warn", "runtime.supervision.cancelled"),
        ], f"each cancelled sibling must be recorded once at warn, got {records!r}"
        assert sorted(str(_fields(record)["task"]) for record in sink.records) == [
            "sibling-a",
            "sibling-b",
        ]

    async def test_a_plan_whose_children_all_return_completes_quietly(self) -> None:
        """A clean plan must raise nothing and log nothing."""
        logger, sink = _logger()
        completed: list[str] = []

        def child(name: str) -> Callable[[], Awaitable[object]]:
            """Build one child that returns after one yield.

            Args:
                name: The child's name in the plan.

            Returns:
                The async child body.

            """

            async def task() -> object:
                """Yield once, record completion and return the name."""
                await asyncio.sleep(0)
                completed.append(name)
                return name

            return task

        await run_supervised({"a": child("a"), "b": child("b")}, logger=logger)

        assert sorted(completed) == ["a", "b"]
        assert sink.records == []

    async def test_an_empty_plan_returns_immediately(self) -> None:
        """No children is a legal plan, not an error."""
        logger, sink = _logger()

        assert await run_supervised({}, logger=logger) is None
        assert sink.records == []
