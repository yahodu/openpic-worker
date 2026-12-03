"""The local outcome mapper: one pipeline verdict, the server's own decision.

Contract: `docs/API Contract.md` §10.3.2 (the report item shape this mapper
fills) and §10.3.3 (the taxonomy table, including ``no_faces_detected`` as a
valid ``done`` result), plus `docs/CONVENTIONS.md` §1.3 (the report route decides
the stored status) and §3 (a pure function, no clock, no seam), and ADR-0004
(the report route is the single publisher of match outcomes).

This module mirrors the shipped reducer
(``openpic-webapp`` ``apps/server`` ``worker-report.ts`` ``reduceReportItem``)
so the worker's own verdict and the row the server writes cannot disagree. It is
pure: it imports no adapter, no port, no transport and no event loop, and it
reads no clock. A retryable failure with budget left is ``queued`` and left to
the server's sweep; the worker never re-enqueues an item itself.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, NamedTuple

from pydantic import BaseModel

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.ids import ObjectIdHex, UtcDateTime
from openpic_worker.contracts.report import (
    EventImageReportItem,
    ReportError,
    ReportOutcome,
    SelfieReportItem,
    SelfieReportLiveness,
    SelfieReportQuality,
)
from openpic_worker.contracts.work_items import ModelKeys

__all__ = ["ItemOutcome", "ItemResult", "PipelineStatus", "reduce_result"]


class PipelineStatus(StrEnum):
    """The reducer's own stored-status vocabulary (contract §10.3.3)."""

    done = "done"
    failed = "failed"
    skipped = "skipped"
    queued = "queued"


class ItemResult(BaseModel):
    """One pipeline verdict before it crosses the report boundary.

    ``code is None`` means the stage produced a verdict rather than a failure.
    Every other field is a fact the stage measured, copied unchanged onto the
    report item.
    """

    kind: Literal["event_image", "selfie"]
    id: ObjectIdHex
    code: ErrorCode | None = None
    message: str = ""
    retryable: bool = False
    face_count: int | None = None
    duration_ms: int | None = None
    model_keys: ModelKeys | None = None
    quality: SelfieReportQuality | None = None
    liveness: SelfieReportLiveness | None = None
    matches_created: int | None = None
    match_run_started_at: UtcDateTime | None = None


class ItemOutcome(NamedTuple):
    """The decision for one item: what to send, what the server stores, retry."""

    item: EventImageReportItem | SelfieReportItem
    status: PipelineStatus
    retry: bool


#: The one code that is terminal however the stage classified it.
_TERMINAL_FAILURE_CODES = frozenset({ErrorCode.liveness_failed})


def _item(
    result: ItemResult,
    outcome: ReportOutcome,
    error: ReportError | None,
    *,
    face_count: int | None = None,
) -> EventImageReportItem | SelfieReportItem:
    """Build the report item for a result, carrying only its own arm's facts.

    Args:
        result: The pipeline verdict the item answers.
        outcome: The report outcome the reducer decided.
        error: The error object, present exactly when ``outcome`` is ``failed``.
        face_count: The face count to send, overriding the result's own.

    Returns:
        The validated report item for the result's kind.

    """
    if result.kind == "selfie":
        return SelfieReportItem(
            kind="selfie",
            id=result.id,
            outcome=outcome,
            error=error,
            quality=result.quality,
            liveness=result.liveness,
            matches_created=result.matches_created,
            match_run_started_at=result.match_run_started_at,
            duration_ms=result.duration_ms,
        )
    return EventImageReportItem(
        kind="event_image",
        id=result.id,
        outcome=outcome,
        error=error,
        face_count=face_count if face_count is not None else result.face_count,
        duration_ms=result.duration_ms,
        model_keys=result.model_keys,
    )


def reduce_result(result: ItemResult, *, attempts: int, max_attempts: int) -> ItemOutcome:
    """Return the server reducer's decision for one pipeline result.

    Mirrors ``reduceReportItem`` exactly: ``no_faces_detected`` is ``done`` with
    ``faceCount: 0`` and no error; a retryable failure with budget left is
    ``queued``; ``liveness_failed`` is terminal even when the stage marked it
    retryable, on the wire as well as locally. A ``lease_lost`` result is
    abandoned: it is ``skipped`` and never re-queued.

    Args:
        result: The pipeline verdict.
        attempts: ``processing.attempts`` already spent on the item.
        max_attempts: The server's attempt ceiling.

    Returns:
        The report item, the status the server stores, and whether it re-queues.

    """
    if result.code is None:
        return ItemOutcome(_item(result, ReportOutcome.done, None), PipelineStatus.done, False)
    if result.code is ErrorCode.no_faces_detected:
        face_count = 0
        return ItemOutcome(
            _item(result, ReportOutcome.done, None, face_count=face_count),
            PipelineStatus.done,
            False,
        )
    if result.code is ErrorCode.lease_lost:
        return ItemOutcome(
            _item(result, ReportOutcome.skipped, None), PipelineStatus.skipped, False
        )

    retry = (
        result.retryable and result.code not in _TERMINAL_FAILURE_CODES and attempts < max_attempts
    )
    error = ReportError(code=result.code, message=result.message, retryable=retry)
    status = PipelineStatus.queued if retry else PipelineStatus.failed
    return ItemOutcome(_item(result, ReportOutcome.failed, error), status, retry)
