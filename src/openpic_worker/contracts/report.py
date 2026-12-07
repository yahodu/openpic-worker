"""The report body, its discriminated item union and its 200 response.

Contract: `docs/API Contract.md` §10.3.2 and §10.3.3. This is the worker's only
write path for a match outcome: the body is shape-exact ``{workerId, items}``,
capped at 100 items, and an item carries an error object exactly when its
outcome is ``failed``. The 200 response is an ingress too, so it is read
leniently and a field the server adds cannot fail a batch.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, ValidationInfo, field_serializer, field_validator

from openpic_worker.contracts._base import ReadModel, WriteModel
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.ids import ObjectIdHex, UtcDateTime
from openpic_worker.contracts.work_items import ModelKeys

__all__ = [
    "EventImageReportItem",
    "ReportError",
    "ReportOutcome",
    "ReportRequest",
    "ReportResponse",
    "SelfieReportItem",
    "outcome_for_code",
]

#: The largest batch the shipped route accepts (contract §10.3.2).
MAX_REPORT_ITEMS = 100

_NOT_REPORTABLE_REASON = "{code} never crosses the report boundary"
_FAILED_NEEDS_ERROR_REASON = "a failed item states its error code"
_ONLY_FAILED_HAS_ERROR_REASON = "only a failed item carries an error object"


class ReportOutcome(StrEnum):
    """The three outcomes the shipped report route accepts (contract §10.3.2)."""

    done = "done"
    failed = "failed"
    skipped = "skipped"


class ReportError(WriteModel):
    """The three-field error object a failed item carries (contract §10.3.3)."""

    code: ErrorCode
    message: str
    retryable: bool

    @field_validator("code")
    @classmethod
    def _only_a_reportable_code_crosses(cls, value: ErrorCode) -> ErrorCode:
        """Refuse the two §8.1 rows that are not errors.

        Args:
            value: The validated error code.

        Returns:
            The code, when it may cross the boundary.

        Raises:
            ValueError: When the code is ``no_faces_detected`` or ``lease_lost``.

        """
        if not value.is_reportable:
            raise ValueError(_NOT_REPORTABLE_REASON.format(code=value.value))
        return value


class SelfieReportQuality(WriteModel):
    """The quality verdict a selfie report item carries (contract §10.3.2)."""

    face_count: int
    accepted: bool


class SelfieReportLiveness(WriteModel):
    """The liveness verdict a selfie report item carries (contract §10.3.2)."""

    passed: bool
    score: float


class _ErrorWhenFailed(WriteModel):
    """Shared rule: an error object is present exactly when the outcome is ``failed``."""

    outcome: ReportOutcome
    error: ReportError | None = None

    @field_validator("error")
    @classmethod
    def _error_matches_the_outcome(
        cls, value: ReportError | None, info: ValidationInfo
    ) -> ReportError | None:
        """Refuse an outcome and an error object that disagree.

        Args:
            value: The error object, or ``None``.
            info: The validation context, which holds the previously validated outcome.

        Returns:
            The unchanged error object.

        Raises:
            ValueError: When a failed item states no error, or another outcome carries one.

        """
        outcome = info.data.get("outcome")
        if outcome is ReportOutcome.failed and value is None:
            raise ValueError(_FAILED_NEEDS_ERROR_REASON)
        if outcome is not ReportOutcome.failed and value is not None:
            raise ValueError(_ONLY_FAILED_HAS_ERROR_REASON)
        return value


class EventImageReportItem(_ErrorWhenFailed):
    """One ``event_image`` result in the report body (contract §10.3.2)."""

    kind: Literal["event_image"]
    id: ObjectIdHex
    face_count: int | None = None
    duration_ms: int | None = None
    model_keys: ModelKeys | None = None


class SelfieReportItem(_ErrorWhenFailed):
    """One ``selfie`` result in the report body (contract §10.3.2)."""

    kind: Literal["selfie"]
    id: ObjectIdHex
    quality: SelfieReportQuality | None = None
    liveness: SelfieReportLiveness | None = None
    matches_created: int | None = None
    match_run_started_at: UtcDateTime | None = None
    duration_ms: int | None = None


#: An item is discriminated on ``kind``, so the two arms can never blur.
type ReportItem = Annotated[EventImageReportItem | SelfieReportItem, Field(discriminator="kind")]


class ReportRequest(WriteModel):
    """The report request body the worker sends (contract §10.3.2)."""

    worker_id: str = Field(min_length=1)
    items: tuple[ReportItem, ...] = Field(max_length=MAX_REPORT_ITEMS)

    @field_serializer("items")
    def _drop_absent_item_fields(self, items: tuple[ReportItem, ...]) -> list[dict[str, object]]:
        """Serialise each item without the keys its arm does not carry.

        The shipped route validates items with ``zod`` ``optional()`` fields,
        which accept an absent key and reject ``null``, so an absent fact is
        omitted rather than sent as ``null``.

        Args:
            items: The validated report items.

        Returns:
            One wire-shaped mapping per item, absent fields omitted.

        """
        return [item.model_dump(mode="json", by_alias=True, exclude_none=True) for item in items]


class RejectedItem(ReadModel):
    """One entry of the report response's ``rejected`` array, as the route sends it."""

    index: int
    id: ObjectIdHex
    reason: str


class ReportResponse(ReadModel):
    """The shipped report route's 200 body, read leniently (contract §10.3.2)."""

    applied: int
    lease_lost: int
    rejected: tuple[RejectedItem, ...] = ()


_OUTCOME_BY_CODE: dict[ErrorCode, ReportOutcome | None] = {
    ErrorCode.no_faces_detected: ReportOutcome.done,
    ErrorCode.lease_lost: None,
    ErrorCode.download_failed: ReportOutcome.failed,
    ErrorCode.corrupt_image: ReportOutcome.failed,
    ErrorCode.unsupported_format: ReportOutcome.failed,
    ErrorCode.model_load_failed: ReportOutcome.failed,
    ErrorCode.inference_timeout: ReportOutcome.failed,
    ErrorCode.oom: ReportOutcome.failed,
    ErrorCode.vector_search_failed: ReportOutcome.failed,
    ErrorCode.liveness_failed: ReportOutcome.failed,
    ErrorCode.internal_error: ReportOutcome.failed,
    ErrorCode.quality_rejected: ReportOutcome.failed,
}


def outcome_for_code(code: ErrorCode) -> ReportOutcome | None:
    """Return the report verdict a taxonomy code produces.

    Args:
        code: One of the twelve closed codes.

    Returns:
        ``done`` for ``no_faces_detected``, ``failed`` for a reportable error, and
        ``None`` for ``lease_lost``, which is abandoned silently.

    """
    return _OUTCOME_BY_CODE[code]
