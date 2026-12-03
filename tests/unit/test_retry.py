"""U3-U5 — the retry budget: the retryable set, the attempt count, the backoff, cancellation.

Contract: `docs/CONVENTIONS.md` §8.1 (each taxonomy code carries its ``retryable``
flag) and §8 (every I/O call has a timeout; cancellation is honoured; nothing is
swallowed).

``retry(operation, policy, *, clock, rng, logger)`` calls ``operation`` until it
returns, and gives up on the budget or on a code the taxonomy marks non-retryable:

- a failure is classified through ``runtime.errors.to_taxonomy``, so a module
  raises ``ClassifiedError`` and the taxonomy decides, never the caller;
- only a code whose ``retryable`` flag is ``True`` earns another attempt, and the
  budget is ``policy.max_attempts`` attempts in total — never one more;
- the delay after attempt *n* (1-based) is
  ``policy.base_delay_ms * policy.multiplier ** (n - 1)`` plus one draw from the
  injected ``Random``, ``rng.uniform(-jitter_ms, +jitter_ms)``, in milliseconds;
  the delay is awaited through the injected ``Clock``, so a spec pins the exact
  sequence with no real waiting;
- ``asyncio.CancelledError`` is never caught: it propagates on the first attempt
  and no further attempt is made and no delay is awaited;
- the escaped exception is always the classified ``ClassifiedError`` carrying the
  taxonomy code, with the raw failure as its ``__cause__``;
- a retried failure logs one ``debug`` line per scheduled retry,
  ``runtime.retry.scheduled``, carrying the attempt that just failed (``attempt``),
  the taxonomy ``code`` and the awaited ``delayMs``; exhausting the budget logs
  exactly one ``warn`` line, ``runtime.retry.exhausted``, naming the code and the
  attempt count.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import pytest
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime.clock import fixed_clock
from openpic_worker.runtime.errors import ClassifiedError
from openpic_worker.runtime.random import seeded_random
from openpic_worker.runtime.retry import RetryPolicy, retry

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: The instant the fixed clock starts from (U2).
START = datetime(2026, 12, 3, 9, 0, 0, tzinfo=UTC)

#: The two mandatory fields of every line (conventions §6.3).
TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"
CONTEXT: dict[str, str] = {"traceId": TRACE_ID, "workerId": WORKER_ID}

#: The seed every backoff spec injects, so the delays are literals.
SEED = 0

#: The message of the one transient failure the late-success spec raises (EM101).
SLOW_MESSAGE = "slow"

#: The policy the backoff sequence is pinned with: four attempts, a 100 ms base
#: that doubles, and a +/-20 ms jitter smaller than the base.
POLICY = RetryPolicy(max_attempts=4, base_delay_ms=100, jitter_ms=20)

#: ``RetryPolicy(...).multiplier`` defaults to 2.0; the numbers below carry it.

#: ``random.Random(0).uniform(-20.0, 20.0)`` is 13.776874061001926, so the three
#: delays of ``POLICY`` are these, in seconds as the clock receives them.
EXPECTED_SLEEPS = (
    pytest.approx(0.11377687406100194),
    pytest.approx(0.2103181761176121),
    pytest.approx(0.3968228632332338),
)

#: The same three delays in milliseconds, as the debug line reports them.
EXPECTED_DELAY_MS = (
    pytest.approx(113.77687406100193),
    pytest.approx(210.3181761176121),
    pytest.approx(396.8228632332338),
)

#: The codes the taxonomy marks retryable (conventions §8.1).
RETRYABLE_CODES = (
    ErrorCode.download_failed,
    ErrorCode.model_load_failed,
    ErrorCode.inference_timeout,
    ErrorCode.oom,
    ErrorCode.vector_search_failed,
    ErrorCode.internal_error,
)

#: The codes the taxonomy marks terminal: a second attempt cannot help.
NON_RETRYABLE_CODES = (
    ErrorCode.corrupt_image,
    ErrorCode.unsupported_format,
    ErrorCode.liveness_failed,
)

#: The codes that are not errors at all (``retryable is None``), so a retry is
#: never correct for them either.
NEUTRAL_CODES = (ErrorCode.no_faces_detected, ErrorCode.lease_lost)


def _logger() -> tuple[Logger, MemorySink]:
    """Build the port over a memory sink at ``debug``, so every retry line is kept.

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


def _failing(calls: list[int], failure: BaseException) -> Callable[[], Awaitable[str]]:
    """Build an operation that records its call and always raises ``failure``.

    Args:
        calls: The list the operation appends its 1-based attempt number to.
        failure: The exception every attempt raises.

    Returns:
        The async operation a retry is given.

    """

    async def operation() -> str:
        """Record one attempt and raise the spec's failure.

        Returns:
            Nothing: the call always raises.

        Raises:
            BaseException: The spec's failure, unchanged.

        """
        calls.append(len(calls) + 1)
        raise failure

    return operation


def _succeeding(value: str) -> Callable[[], Awaitable[str]]:
    """Build an operation that returns immediately.

    Args:
        value: What the operation returns.

    Returns:
        The async operation a retry is given.

    """

    async def operation() -> str:
        """Return the spec's value.

        Returns:
            The value the spec asked for.

        """
        return value

    return operation


def _events(sink: MemorySink) -> list[tuple[str, str]]:
    """Return every emitted record as ``(level, event)``, in emission order.

    Args:
        sink: The sink the retry logged into.

    Returns:
        The level and event of each record.

    """
    return [(record.level, record.event) for record in sink.records]


class TestTheRetryBudget:
    """U3 — only the retryable set is retried, exactly ``max_attempts`` times."""

    async def test_a_successful_operation_is_not_retried(self) -> None:
        """A first-attempt win must cost no delay and no line."""
        logger, sink = _logger()
        clock = fixed_clock(START)

        result = await retry(
            _succeeding("done"), POLICY, clock=clock, rng=seeded_random(SEED), logger=logger
        )

        assert result == "done"
        assert clock.sleeps == []
        assert _events(sink) == []

    async def test_a_late_success_returns_its_value_and_stops_the_budget(self) -> None:
        """A retry that never returns the eventual success would lose the item."""
        logger, sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        async def flaky() -> str:
            """Fail on the first attempt and succeed on the second.

            Returns:
                The recovered value.

            Raises:
                TimeoutError: On the first attempt only.

            """
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                raise TimeoutError(SLOW_MESSAGE)
            return "recovered"

        result = await retry(
            flaky,
            RetryPolicy(max_attempts=3, base_delay_ms=100),
            clock=clock,
            rng=seeded_random(SEED),
            logger=logger,
        )

        assert result == "recovered"
        assert calls == [1, 2], f"the second attempt must be the last, got {calls!r}"
        assert len(clock.sleeps) == 1
        assert [
            record.attempt for record in sink.records if record.event == "runtime.retry.scheduled"
        ] == [1], "one retry means one scheduled line"

    @pytest.mark.parametrize("attempts", [1, 2, 3], ids=["one", "two", "three"])
    async def test_the_budget_is_exactly_max_attempts(self, attempts: int) -> None:
        """``max_attempts=2`` means two calls and then the classified failure.

        Args:
            attempts: The budget the policy is built with.

        """
        logger, _sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        with pytest.raises(ClassifiedError):
            await retry(
                _failing(calls, TimeoutError("slow")),
                RetryPolicy(max_attempts=attempts, base_delay_ms=1),
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert calls == list(range(1, attempts + 1)), (
            f"the operation must run exactly {attempts} time(s), got {calls!r}"
        )
        assert len(clock.sleeps) == attempts - 1

    @pytest.mark.parametrize("code", RETRYABLE_CODES, ids=[code.value for code in RETRYABLE_CODES])
    async def test_a_retryable_code_earns_another_attempt(self, code: ErrorCode) -> None:
        """Every code whose flag is retryable must be retried, and its code kept.

        Args:
            code: The taxonomy code the operation raises.

        """
        logger, _sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                _failing(calls, ClassifiedError(code, "classified")),
                RetryPolicy(max_attempts=2, base_delay_ms=1),
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert calls == [1, 2]
        assert raised.value.code is code

    async def test_the_backoff_doubles_with_the_seeded_jitter(self) -> None:
        """The delay sequence must be the pinned exponential plus one seeded draw."""
        logger, _sink = _logger()
        clock = fixed_clock(START)

        with pytest.raises(ClassifiedError):
            await retry(
                _failing([], TimeoutError("slow")),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert clock.sleeps == list(EXPECTED_SLEEPS), (
            "the delays for a 100 ms base, x2, +/-20 ms jitter and seed 0 must be "
            "[0.11377687406100194, 0.2103181761176121, 0.3968228632332338], got "
            f"{clock.sleeps!r}"
        )

    async def test_one_debug_line_per_retry_reports_the_delay_and_the_code(self) -> None:
        """The scheduler debugs a retry from this line, so it must carry both facts."""
        logger, sink = _logger()
        clock = fixed_clock(START)

        with pytest.raises(ClassifiedError):
            await retry(
                _failing([], TimeoutError("slow")),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        scheduled = [record for record in sink.records if record.event == "runtime.retry.scheduled"]

        assert [record.level for record in scheduled] == ["debug", "debug", "debug"]
        assert [record.attempt for record in scheduled] == [1, 2, 3]
        assert [str(_fields(record)["code"]) for record in scheduled] == [
            "inference_timeout"
        ] * 3, (
            "the retry must name the taxonomy code, not the exception class: "
            f"{[record.model_dump() for record in scheduled]!r}"
        )
        assert [cast("float", _fields(record)["delayMs"]) for record in scheduled] == list(
            EXPECTED_DELAY_MS
        ), (
            "delayMs must be the jittered delay in milliseconds: "
            f"{[record.model_dump() for record in scheduled]!r}"
        )

    async def test_the_same_seed_replays_the_same_delays(self) -> None:
        """A seeded jitter must make a failing batch replayable value for value."""
        logger, _sink = _logger()
        first = fixed_clock(START)
        second = fixed_clock(START)

        for clock in (first, second):
            with pytest.raises(ClassifiedError):
                await retry(
                    _failing([], TimeoutError("slow")),
                    POLICY,
                    clock=clock,
                    rng=seeded_random(SEED),
                    logger=logger,
                )

        assert first.sleeps == second.sleeps

    async def test_another_seed_moves_the_jitter(self) -> None:
        """A second seed must draw a different jitter, or the seam is not wired."""
        logger, _sink = _logger()
        clock = fixed_clock(START)

        with pytest.raises(ClassifiedError):
            await retry(
                _failing([], TimeoutError("slow")),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED + 1),
                logger=logger,
            )

        assert clock.sleeps != list(EXPECTED_SLEEPS)

    async def test_exhaustion_warns_once_with_the_code_and_the_attempt_count(self) -> None:
        """An operator needs one line when the budget is spent, and no stack."""
        logger, sink = _logger()

        with pytest.raises(ClassifiedError):
            await retry(
                _failing([], TimeoutError("slow")),
                POLICY,
                clock=fixed_clock(START),
                rng=seeded_random(SEED),
                logger=logger,
            )

        warns = [record for record in sink.records if record.level == "warn"]

        assert [(record.event, str(_fields(record)["code"])) for record in warns] == [
            ("runtime.retry.exhausted", "inference_timeout")
        ], (
            "exhaustion must be one warn naming the code, got "
            f"{[record.event for record in warns]!r}"
        )
        assert warns[0].attempt == POLICY.max_attempts

    def test_a_budget_below_one_attempt_is_refused(self) -> None:
        """A zero-attempt budget would return or raise without calling anything."""
        with pytest.raises(ValueError):
            RetryPolicy(max_attempts=0, base_delay_ms=10)

    def test_a_jitter_larger_than_the_base_delay_is_refused(self) -> None:
        """A jitter that can exceed the base would schedule a negative delay."""
        with pytest.raises(ValueError):
            RetryPolicy(max_attempts=2, base_delay_ms=10, jitter_ms=11)


class TestANonRetryableFailure:
    """U4 — a terminal code stops immediately and escapes classified, not raw."""

    @pytest.mark.parametrize(
        "code", NON_RETRYABLE_CODES, ids=[code.value for code in NON_RETRYABLE_CODES]
    )
    async def test_a_terminal_code_is_attempted_once(self, code: ErrorCode) -> None:
        """A second attempt on a terminal code is wasted work and a delayed report.

        Args:
            code: The terminal taxonomy code the operation raises.

        """
        logger, sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                _failing(calls, ClassifiedError(code, "terminal")),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert calls == [1], f"a terminal code must not be retried, got {calls!r}"
        assert clock.sleeps == []
        assert raised.value.code is code
        assert [
            record.event for record in sink.records if record.event == "runtime.retry.scheduled"
        ] == [], "a terminal code must never schedule a retry"

    @pytest.mark.parametrize("code", NEUTRAL_CODES, ids=[code.value for code in NEUTRAL_CODES])
    async def test_a_code_that_is_not_an_error_is_attempted_once(self, code: ErrorCode) -> None:
        """A code whose retryable flag is ``None`` must not be retried either.

        Args:
            code: The taxonomy code that is not an error.

        """
        logger, _sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                _failing(calls, ClassifiedError(code, "not an error")),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert calls == [1]
        assert clock.sleeps == []
        assert raised.value.code is code

    async def test_the_escaped_exception_is_the_classified_error_not_the_raw_one(self) -> None:
        """The caller branches on a taxonomy code, so a bare ``ValueError`` cannot escape."""
        logger, _sink = _logger()
        raw = ValueError("nobody modelled this")

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                _failing([], raw),
                RetryPolicy(max_attempts=1, base_delay_ms=1),
                clock=fixed_clock(START),
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert raised.value.code is ErrorCode.internal_error
        assert raised.value.__cause__ is raw, (
            "the raw failure must stay reachable as __cause__ for the error log"
        )


class TestCancellation:
    """U5 — cancellation is never a retryable failure."""

    async def test_cancellation_propagates_on_the_first_attempt(self) -> None:
        """Swallowing cancellation would let a cancelled item keep writing."""
        logger, sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        with pytest.raises(asyncio.CancelledError):
            await retry(
                _failing(calls, asyncio.CancelledError()),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert calls == [1], f"a cancelled attempt must not be repeated, got {calls!r}"
        assert clock.sleeps == [], "a cancelled attempt must not be delayed and retried"
        assert _events(sink) == [], "cancellation is not a retry event"


class TestTheRandomSeam:
    """U3 — the jitter comes from an injected seeded generator, never the module."""

    def test_the_seam_replays_the_stdlib_stream_for_a_seed(self) -> None:
        """A seeded generator is reproducible, so a failing batch can be replayed."""
        first = seeded_random(SEED)
        second = seeded_random(SEED)

        assert first.random() == pytest.approx(0.8444218515250481)
        assert second.random() == pytest.approx(0.8444218515250481)
        assert first.random() == pytest.approx(0.7579544029403025)

    def test_two_seeds_diverge(self) -> None:
        """A seam that ignored its seed would make the jitter meaningless."""
        assert seeded_random(SEED).uniform(-1.0, 1.0) != seeded_random(SEED + 1).uniform(-1.0, 1.0)
