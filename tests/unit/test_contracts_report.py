"""U9 — the report write models: shape-exact, capped at 100, discriminated on kind.

Contract: `docs/API Contract.md` §10.3.2 (the report body, its ``done | failed |
skipped`` outcomes, its 200 response) and §10.3.3 (the error object's ``code``,
``message`` and ``retryable``). Conventions §4 makes a write model strict, so an
item carrying a key the server does not know is refused here rather than 422'd
after a batch.

The models do not exist yet: this module is the specification the implementation
is written against.
"""

from __future__ import annotations

import pytest
from contracts_fixtures import (
    error_locations,
    event_image_report_fields,
    refused_fields,
    report_fields,
)
from openpic_worker.contracts.report import (
    EventImageReportItem,
    ReportOutcome,
    ReportRequest,
    ReportResponse,
    SelfieReportItem,
)
from pydantic import ValidationError

pytestmark = pytest.mark.unit

#: The largest batch the route accepts (contract §10.3.2).
BATCH_CAP = 100


def _request(*items: dict[str, object]) -> ReportRequest:
    """Validate a report request holding the given items.

    Args:
        *items: The raw item mappings, in order.

    Returns:
        The validated request.

    """
    return ReportRequest.model_validate(report_fields(items=list(items)))


class TestReportBatch:
    """U9 — the batch shape, its cap and its discriminated item union."""

    def test_accepts_the_documented_batch(self) -> None:
        """Both arms parse into their own model, and the route's fields survive."""
        request = ReportRequest.model_validate(report_fields())

        assert len(request.items) == 2
        assert isinstance(request.items[0], EventImageReportItem)
        assert isinstance(request.items[1], SelfieReportItem)
        assert request.items[0].face_count == 3
        assert request.items[1].matches_created == 38

    def test_accepts_a_batch_of_exactly_one_hundred(self) -> None:
        """The cap's inclusive side is what a full claim batch sends."""
        items = [event_image_report_fields() for _ in range(BATCH_CAP)]

        request = ReportRequest.model_validate(report_fields(items=items))

        assert len(request.items) == BATCH_CAP

    def test_refuses_a_batch_over_the_hundred_item_cap(self) -> None:
        """One item too many is a validation error, not a 413 after the upload."""
        items = [event_image_report_fields() for _ in range(BATCH_CAP + 1)]

        with pytest.raises(ValidationError) as refusal:
            ReportRequest.model_validate(report_fields(items=items))

        assert ("items",) in error_locations(refusal.value)
        assert str(BATCH_CAP) in str(refusal.value)

    def test_refuses_an_unknown_key_on_an_item(self) -> None:
        """A vector in a report item is refused locally, before it leaves the worker."""
        item = event_image_report_fields(**{"embedding": "a-512-element-vector"})

        with pytest.raises(ValidationError) as refusal:
            _request(item)

        assert "embedding" in refused_fields(refusal.value)

    def test_the_item_union_is_discriminated_on_kind(self) -> None:
        """An event-image field on the selfie arm is refused, so the arms cannot blur."""
        item = event_image_report_fields(kind="selfie")

        with pytest.raises(ValidationError) as refusal:
            _request(item)

        assert "faceCount" in refused_fields(refusal.value)

    def test_refuses_a_kind_outside_the_two_report_arms(self) -> None:
        """``match_incremental`` reports nothing (conventions §11.1 Q2a)."""
        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(kind="match_incremental"))

        assert ("items", 0) in error_locations(refusal.value)

    def test_a_report_item_is_frozen(self) -> None:
        """A validated item cannot be rewritten by the code that sends it."""
        item = EventImageReportItem.model_validate(event_image_report_fields())

        with pytest.raises(ValidationError):
            item.outcome = ReportOutcome.failed


class TestReportErrorObject:
    """U9 — the error object is ``code``, ``message`` and ``retryable`` only."""

    def test_refuses_a_key_beyond_the_three_the_contract_names(self) -> None:
        """A stack trace in a report body is a leak the model refuses."""
        error = {
            "code": "corrupt_image",
            "message": "truncated JPEG",
            "retryable": False,
            "stack": "Traceback (most recent call last): ...",
        }

        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="failed", error=error))

        assert "stack" in refused_fields(refusal.value)

    def test_refuses_a_code_that_never_crosses_the_boundary(self) -> None:
        """``internal_error`` is the worker's own bookkeeping, not a wire code."""
        error = {"code": "internal_error", "message": "unclassified", "retryable": True}

        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="failed", error=error))

        assert "code" in refused_fields(refusal.value)
        assert "internal_error" in str(refusal.value)

    def test_refuses_a_code_outside_the_taxonomy(self) -> None:
        """No module invents a code string: the enum is the only spelling."""
        error = {"code": "teapot", "message": "short and stout", "retryable": False}

        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="failed", error=error))

        assert "code" in refused_fields(refusal.value)


class TestOutcomeConsistency:
    """U9 — an outcome and an error object cannot disagree."""

    def test_refuses_a_done_item_that_carries_an_error(self) -> None:
        """``done`` means the item succeeded; an error object beside it is drift."""
        error = {"code": "corrupt_image", "message": "truncated JPEG", "retryable": False}

        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="done", error=error))

        assert "error" in str(refusal.value)

    def test_refuses_a_failed_item_without_an_error(self) -> None:
        """A failure with no stated cause cannot be triaged by the control plane."""
        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="failed"))

        assert "error" in str(refusal.value)


class TestReportResponse:
    """U9 — the response is read leniently, so a server field cannot break a batch."""

    def test_reads_the_documented_response_body(self) -> None:
        """``applied``, ``leaseLost`` and ``rejected`` are the three the route returns."""
        response = ReportResponse.model_validate(
            {
                "applied": 3,
                "leaseLost": 1,
                "rejected": [{"id": "6704aa000000000000000003", "code": "corrupt_image"}],
            }
        )

        assert response.applied == 3
        assert response.lease_lost == 1
        assert len(response.rejected) == 1

    def test_tolerates_a_field_the_server_adds(self) -> None:
        """The response is an ingress too: a new server field must not fail the send."""
        response = ReportResponse.model_validate(
            {"applied": 0, "leaseLost": 0, "rejected": [], "serverSideBatchId": "b-1"}
        )

        assert response.applied == 0
        assert "serverSideBatchId" not in response.model_dump()
