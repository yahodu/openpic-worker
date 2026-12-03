"""D2 — a carried classification survives the runtime seam instead of being relabelled.

Contract: `docs/CONVENTIONS.md` §8.1 (every taxonomy code carries a default
``retryable`` flag) and §8 (a public exception states the stable ``code`` the
server branches on). The shipped report already carries a per-item override —
``ReportError.retryable`` (`contracts/report.py`) — and the control plane's
reducer branches on that flag rather than on the code
(`openpic-webapp apps/web/src/server/internal/worker-report.ts`). A storage
adapter that knows a 404 is terminal, or that a refused credential is not worth
another attempt, therefore has to be able to say so and be believed.

The decision is recorded in ADR-0013 (orchestrator card `t_5f3cb095`, D2):

- ``runtime/errors.py`` declares the structural protocol ``Classified``
  (``code: ErrorCode``, ``retryable: bool``); ``ClassifiedError`` gains
  ``retryable``, defaulting to ``code.retryable is True`` and overridable;
- ``to_taxonomy`` returns a carried ``code`` unchanged and logs **no**
  ``runtime.unmapped_exception`` line for it;
- ``retry`` decides on the effective flag and re-raises
  ``ClassifiedError(code, …, retryable=<effective>)`` on a terminal code or on
  exhaustion, so the classification the adapter carried reaches the report;
- §8.1 is untouched: ``ErrorCode.internal_error.retryable`` stays ``True`` and
  the override is per instance, which is what keeps a 403 terminal while an
  unclassified failure stays retryable.

``ports/storage.py``'s ``StorageError`` is the first implementation of the
protocol, but this module deliberately uses a local stand-in: the seam is a
runtime property of *any* failure that carries the two attributes, and each row
below must fail on the runtime's own behaviour at the RED head rather than on a
missing import.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime import errors as runtime_errors
from openpic_worker.runtime.clock import fixed_clock
from openpic_worker.runtime.errors import ClassifiedError, to_taxonomy
from openpic_worker.runtime.random import seeded_random
from openpic_worker.runtime.retry import RetryPolicy, retry

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

pytestmark = pytest.mark.unit

#: The instant the fixed clock starts from; no row waits on the wall clock.
START = datetime(2026, 12, 3, 9, 0, 0, tzinfo=UTC)

#: The two mandatory fields of every line (conventions §6.3).
TRACE_ID = "trace-1c1c1c1c1c1c1c1c"
WORKER_ID = "worker-under-test"
CONTEXT: dict[str, str] = {"traceId": TRACE_ID, "workerId": WORKER_ID}

#: The seed the injected generator is built from, so a delay is replayable.
SEED = 0

#: Three attempts: one to fail, two to be retried, for a retryable failure.
POLICY = RetryPolicy(max_attempts=3, base_delay_ms=10)


class CarriedError(Exception):
    """A failure that carries its own taxonomy code and retryable flag.

    This is the shape ``ports.storage.StorageError`` has; a stand-in is used so
    the runtime rows cannot pass or fail because of whether the storage package
    imports.
    """

    def __init__(self, code: ErrorCode, *, retryable: bool) -> None:
        """Bind the carried classification.

        Args:
            code: The taxonomy code the adapter classified its failure with.
            retryable: Whether another attempt could succeed.

        """
        super().__init__("a carried classification")
        self.code = code
        self.retryable = retryable


def _logger() -> tuple[Logger, MemorySink]:
    """Build the port over a memory sink at ``debug``, so every line is kept.

    Returns:
        The logger a spec injects, and the sink that holds what it emitted.

    """
    sink = MemorySink()
    return Logger(sink, level="debug", context=CONTEXT), sink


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


class TestTheClassifiedProtocol:
    """D2 — the runtime declares the two attributes an adapter may carry."""

    def test_the_runtime_declares_the_carried_classification_protocol(self) -> None:
        """Without the protocol the carried flag is an undocumented coincidence."""
        protocol = getattr(runtime_errors, "Classified", None)

        assert protocol is not None, (
            "runtime/errors.py must declare the structural `Classified` protocol "
            "(code: ErrorCode, retryable: bool), so an adapter can carry its own "
            "classification through the runtime seam"
        )
        assert set(getattr(protocol, "__annotations__", {})) == {"code", "retryable"}


class TestTheClassifiedErrorCarriesItsFlag:
    """D2 — ``ClassifiedError`` states both halves of a classification."""

    def test_the_flag_defaults_to_the_taxonomy_default(self) -> None:
        """A caller that says nothing gets the §8.1 default for the code it named."""
        transient = ClassifiedError(ErrorCode.download_failed, "transient failure")
        terminal = ClassifiedError(ErrorCode.corrupt_image, "unreadable bytes")

        assert transient.retryable is True
        assert terminal.retryable is False

    def test_the_flag_can_be_overridden_per_instance(self) -> None:
        """A 403 is ``internal_error`` by code and terminal by instance."""
        failure = ClassifiedError(ErrorCode.internal_error, "credential refused", retryable=False)

        assert failure.code is ErrorCode.internal_error
        assert failure.retryable is False

    def test_the_taxonomy_default_is_unchanged(self) -> None:
        """The override is per instance, never a rewrite of §8.1's table."""
        assert ErrorCode.internal_error.retryable is True


class TestTheMappingHonoursACarriedCode:
    """D2 — a failure that knows its code is not relabelled and not logged as drift."""

    def test_a_carried_retryable_code_is_returned_unchanged(self) -> None:
        """``download_failed`` must survive the mapping, or the report loses it."""
        logger, sink = _logger()

        mapped = to_taxonomy(CarriedError(ErrorCode.download_failed, retryable=True), logger=logger)

        assert mapped is ErrorCode.download_failed
        assert sink.records == [], (
            "a carried classification is not an unmapped exception: "
            f"got {[record.event for record in sink.records]!r}"
        )

    def test_a_carried_terminal_code_is_returned_unchanged(self) -> None:
        """A terminal ``internal_error`` override must not become retryable en route."""
        logger, sink = _logger()

        mapped = to_taxonomy(CarriedError(ErrorCode.internal_error, retryable=False), logger=logger)

        assert mapped is ErrorCode.internal_error
        assert sink.records == []


class TestTheRetryBudgetHonoursTheCarriedFlag:
    """D2 — the attempt count follows the carried flag, not the code's default."""

    async def test_a_carried_non_retryable_failure_is_attempted_once(self) -> None:
        """The 403 shape: one attempt, no delay, and the flag reaches the caller."""
        logger, sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                _failing(calls, CarriedError(ErrorCode.internal_error, retryable=False)),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert calls == [1], (
            f"a failure that says it is not retryable was attempted {len(calls)} times"
        )
        assert clock.sleeps == []
        assert raised.value.code is ErrorCode.internal_error
        assert raised.value.retryable is False
        assert [
            record.event for record in sink.records if record.event == "runtime.retry.scheduled"
        ] == []

    async def test_a_carried_retryable_failure_exhausts_with_its_own_code(self) -> None:
        """A retried failure keeps the code it carried when the budget runs out."""
        logger, _sink = _logger()
        clock = fixed_clock(START)
        calls: list[int] = []

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                _failing(calls, CarriedError(ErrorCode.download_failed, retryable=True)),
                POLICY,
                clock=clock,
                rng=seeded_random(SEED),
                logger=logger,
            )

        assert calls == [1, 2, 3], f"the budget is three attempts, got {calls!r}"
        assert len(clock.sleeps) == 2
        assert raised.value.code is ErrorCode.download_failed, (
            "the report must carry the code the adapter classified, not internal_error"
        )
        assert raised.value.retryable is True
