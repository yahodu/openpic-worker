"""U12 — the taxonomy mapping is total, and an unmapped failure is never silent.

Contract: `docs/CONVENTIONS.md` §8 — "No bare ``except``. Catch the narrowest type
and map it into the error taxonomy (§8.1). An unexpected exception is logged
``error`` with ``err`` and converted to a retryable ``internal_error`` verdict —
never swallowed." — and §5, which requires a public exception to state the stable
``code`` the server branches on.

``runtime.errors.to_taxonomy(failure, logger=...)`` is the one door from a caught
exception to a taxonomy code:

- a ``ClassifiedError`` already carries its code, and the mapping returns it
  unchanged — an adapter that knows its failure never has its code overwritten;
- a ``TimeoutError`` is ``inference_timeout`` and a ``MemoryError`` is ``oom``,
  which is the mapping ``contracts.errors.classify_exception`` already states;
- anything else is ``internal_error``, and exactly one ``error`` line,
  ``runtime.unmapped_exception``, carries ``err`` with the failure's ``type``,
  ``code`` and ``message`` — the original is on the record, never swallowed;
- the mapping is total: it returns a code for every failure it is given, including
  one whose ``__str__`` itself raises.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

import pytest
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.runtime.errors import ClassifiedError, to_taxonomy

if TYPE_CHECKING:
    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: The two mandatory fields of every line (conventions §6.3).
TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"
CONTEXT: dict[str, str] = {"traceId": TRACE_ID, "workerId": WORKER_ID}

#: The failures nobody modelled: each must land on ``internal_error``.
UNMAPPED_FAILURES: tuple[BaseException, ...] = (
    ValueError("nobody modelled this"),
    KeyError("missing"),
    OSError("socket closed"),
    RuntimeError("boom"),
    ZeroDivisionError("division by zero"),
)

#: The message a failure with a broken ``__str__`` raises from that method.
UNRENDERABLE_MESSAGE = "this failure cannot be rendered"

#: The failures the mapping already names, with the code each must produce.
MAPPED_FAILURES: tuple[tuple[BaseException, ErrorCode], ...] = (
    (TimeoutError("slow upstream"), ErrorCode.inference_timeout),
    (MemoryError("exhausted"), ErrorCode.oom),
)


class _HostileError(Exception):
    """A failure whose own rendering raises, which a total mapping must survive."""

    @override
    def __str__(self) -> str:
        """Raise instead of rendering, as a library exception with a broken field can.

        Raises:
            RuntimeError: Always.

        """
        raise RuntimeError(UNRENDERABLE_MESSAGE)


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


class TestTheClassifiedError:
    """U12 — an adapter's own code is carried, never rewritten."""

    @pytest.mark.parametrize("code", list(ErrorCode), ids=[code.value for code in ErrorCode])
    def test_every_taxonomy_code_survives_the_mapping(self, code: ErrorCode) -> None:
        """A code the adapter classified must be the code the caller receives.

        Args:
            code: The taxonomy code the adapter classified the failure with.

        """
        logger, sink = _logger()
        failure = ClassifiedError(code, "classified by the adapter")

        mapped = to_taxonomy(failure, logger=logger)

        assert mapped is code
        assert sink.records == [], "an already-classified failure must not be logged again"

    def test_the_error_carries_its_code_and_message(self) -> None:
        """The caller branches on ``code``; the message is for the operator."""
        failure = ClassifiedError(ErrorCode.corrupt_image, "unreadable bytes")

        assert failure.code is ErrorCode.corrupt_image
        assert str(failure) == "unreadable bytes"


class TestTheTotalMapping:
    """U12 — every failure maps to exactly one code, and the unmodelled one is loud."""

    @pytest.mark.parametrize(
        ("failure", "code"), MAPPED_FAILURES, ids=[code.value for _, code in MAPPED_FAILURES]
    )
    def test_a_failure_the_taxonomy_already_names_is_mapped_silently(
        self, failure: BaseException, code: ErrorCode
    ) -> None:
        """A named failure is not an operator surprise, so it logs nothing.

        Args:
            failure: The failure a stage caught.
            code: The code the mapping must return.

        """
        logger, sink = _logger()

        mapped = to_taxonomy(failure, logger=logger)

        assert mapped is code, f"{type(failure).__name__} must map to {code.value}, got {mapped}"
        assert sink.records == []

    @pytest.mark.parametrize(
        "failure", UNMAPPED_FAILURES, ids=[type(item).__name__ for item in UNMAPPED_FAILURES]
    )
    def test_an_unmapped_failure_becomes_internal_error(self, failure: BaseException) -> None:
        """An unmodelled failure is retryable and reported; it is never swallowed.

        Args:
            failure: The failure nobody modelled.

        """
        logger, _sink = _logger()

        assert to_taxonomy(failure, logger=logger) is ErrorCode.internal_error

    def test_an_unmapped_failure_is_logged_once_at_error_with_type_code_and_message(self) -> None:
        """The original must be on the record, or the code is unactionable."""
        logger, sink = _logger()
        failure = ValueError("nobody modelled this")

        to_taxonomy(failure, logger=logger)

        assert [(record.level, record.event) for record in sink.records] == [
            ("error", "runtime.unmapped_exception")
        ], f"exactly one error line is expected, got {[record.event for record in sink.records]!r}"
        err = cast("dict[str, object]", _fields(sink.records[0])["err"])

        assert err["type"] == "ValueError"
        assert err["code"] == "internal_error"
        assert err["message"] == "nobody modelled this"

    def test_a_failure_that_cannot_render_still_maps(self) -> None:
        """Totality includes a broken ``__str__``: the mapping must return a code."""
        logger, sink = _logger()

        mapped = to_taxonomy(_HostileError(), logger=logger)

        assert mapped is ErrorCode.internal_error
        assert [record.event for record in sink.records] == ["runtime.unmapped_exception"]
