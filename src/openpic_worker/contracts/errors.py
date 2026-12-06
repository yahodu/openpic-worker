"""The error taxonomy every module maps into, and the exception-to-code mapping.

Contract: `docs/CONVENTIONS.md` §8.1 and `docs/API Contract.md` §10.3.3. The
enum is closed, so no module invents a string; each member carries the
``retryable`` flag the scheduler branches on, and ``is_reportable`` marks the
ten codes that may cross the report boundary. ``no_faces_detected`` is a valid
result and ``lease_lost`` is silent, so neither is reportable. ``quality_rejected``
is ADR-0026's twelfth row: a quality refusal is a verdict about the photograph,
so it is never retried and it does cross the boundary.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ["ErrorCode", "classify_exception"]


class ErrorCode(StrEnum):
    """The twelve §8.1 codes, each with its retryable flag and reportability."""

    download_failed = "download_failed"
    corrupt_image = "corrupt_image"
    unsupported_format = "unsupported_format"
    no_faces_detected = "no_faces_detected"
    model_load_failed = "model_load_failed"
    inference_timeout = "inference_timeout"
    oom = "oom"
    vector_search_failed = "vector_search_failed"
    lease_lost = "lease_lost"
    liveness_failed = "liveness_failed"
    internal_error = "internal_error"
    quality_rejected = "quality_rejected"

    @property
    def retryable(self) -> bool | None:
        """Return the §8.1 retryable flag, or ``None`` for the two non-errors."""
        return _RETRYABLE[self]

    @property
    def is_reportable(self) -> bool:
        """Return whether the code may appear in a report item's error object."""
        return self not in _NOT_REPORTABLE


_RETRYABLE: dict[ErrorCode, bool | None] = {
    ErrorCode.download_failed: True,
    ErrorCode.corrupt_image: False,
    ErrorCode.unsupported_format: False,
    ErrorCode.no_faces_detected: None,
    ErrorCode.model_load_failed: True,
    ErrorCode.inference_timeout: True,
    ErrorCode.oom: True,
    ErrorCode.vector_search_failed: True,
    ErrorCode.lease_lost: None,
    ErrorCode.liveness_failed: False,
    ErrorCode.internal_error: True,
    ErrorCode.quality_rejected: False,
}

_NOT_REPORTABLE = frozenset({ErrorCode.no_faces_detected, ErrorCode.lease_lost})


def classify_exception(failure: BaseException) -> ErrorCode:
    """Map a caught exception into the taxonomy so no module invents a code.

    Args:
        failure: The exception a stage caught.

    Returns:
        ``inference_timeout`` for a timeout, ``oom`` for an exhausted memory, and
        the retryable ``internal_error`` for anything nobody modelled.

    """
    if isinstance(failure, TimeoutError):
        return ErrorCode.inference_timeout
    if isinstance(failure, MemoryError):
        return ErrorCode.oom
    return ErrorCode.internal_error
