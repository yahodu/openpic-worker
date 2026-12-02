"""U9 — the report write models: shape-exact, capped at 100, discriminated on kind.

Contract: `docs/API Contract.md` §10.3.2 (the report body, its ``done | failed |
skipped`` outcomes, its 200 response) and §10.3.3 (the error object's ``code``,
``message`` and ``retryable``). The shipped body is ``{workerId, items}``, not
the ``{items}`` the stale §10.3.2 shows: one lease per worker process, and the
route rejects every item whose stored lease names another worker
(openpic-webapp `report/route.ts`, ``reportBodySchema`` and the ``unknown_item``
branch). Conventions §4 makes a write model strict, so an item carrying a key
the server does not know is refused here rather than 422'd after a batch.

The models do not exist yet: this module is the specification the implementation
is written against.
"""

from __future__ import annotations

import pytest
from contracts_fixtures import (
    IMAGE_ID,
    SELFIE_ID,
    WORKER_ID,
    error_locations,
    event_image_report_fields,
    failed_event_image_report_fields,
    failed_selfie_report_fields,
    refused_fields,
    rejected_report_fields,
    report_fields,
    report_response_fields,
    selfie_report_fields,
)
from openpic_worker.contracts.errors import ErrorCode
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

    def test_carries_the_top_level_worker_id_the_route_matches_the_lease_on(self) -> None:
        """The worker id is a snake_case attribute that serialises as ``workerId``."""
        request = ReportRequest.model_validate(report_fields(workerId=WORKER_ID))

        assert request.worker_id == WORKER_ID
        assert request.model_dump(mode="json")["workerId"] == WORKER_ID

    def test_refuses_a_body_without_the_worker_id(self) -> None:
        """The shipped route requires it, so a body that omits it would be a 422."""
        fields = report_fields()
        del fields["workerId"]

        with pytest.raises(ValidationError) as refusal:
            ReportRequest.model_validate(fields)

        assert ("workerId",) in error_locations(refusal.value)

    def test_refuses_an_empty_worker_id(self) -> None:
        """An empty id matches no lease, so every item in the batch would be rejected."""
        with pytest.raises(ValidationError) as refusal:
            ReportRequest.model_validate(report_fields(workerId=""))

        assert ("workerId",) in error_locations(refusal.value)

    def test_the_outcome_enum_is_the_three_the_route_ships(self) -> None:
        """``skipped`` is a documented, shipped outcome, not a synonym for ``failed``."""
        assert {outcome.value for outcome in ReportOutcome} == {"done", "failed", "skipped"}

    def test_a_skipped_event_image_item_validates_without_an_error(self) -> None:
        """The route treats ``skipped`` as terminal success, so it carries no error."""
        request = _request(event_image_report_fields(outcome="skipped"))

        item = request.items[0]
        assert isinstance(item, EventImageReportItem)
        assert item.outcome is ReportOutcome.skipped
        assert item.error is None

    def test_a_skipped_selfie_item_validates_without_an_error(self) -> None:
        """Both arms may skip; a selfie the worker declines to process is not a failure."""
        request = _request(selfie_report_fields(outcome="skipped"))

        item = request.items[0]
        assert isinstance(item, SelfieReportItem)
        assert item.outcome is ReportOutcome.skipped
        assert item.error is None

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

    @pytest.mark.parametrize(
        "code",
        ["no_faces_detected", "lease_lost"],
        ids=["not-an-error", "abandon-silently"],
    )
    def test_refuses_a_code_that_never_crosses_the_boundary(self, code: str) -> None:
        """``no_faces_detected`` is a ``done`` verdict and ``lease_lost`` is silent."""
        error = {"code": code, "message": "not an error", "retryable": False}

        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="failed", error=error))

        assert "code" in refused_fields(refusal.value)

    def test_a_failed_selfie_item_may_carry_the_liveness_verdict(self) -> None:
        """A liveness failure is reported: the route owns the terminal status (I6)."""
        request = _request(failed_selfie_report_fields())

        item = request.items[0]
        assert isinstance(item, SelfieReportItem)
        assert item.error is not None
        assert item.error.code is ErrorCode.liveness_failed

    def test_a_failed_item_may_carry_the_unclassified_internal_error(self) -> None:
        """§8 turns an unexpected exception into a retryable verdict, so it is reportable."""
        request = _request(failed_event_image_report_fields())

        item = request.items[0]
        assert isinstance(item, EventImageReportItem)
        assert item.error is not None
        assert item.error.code is ErrorCode.internal_error
        assert item.error.retryable is True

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

        assert "error" in refused_fields(refusal.value)

    def test_refuses_a_skipped_item_that_carries_an_error(self) -> None:
        """``skipped`` is terminal success too, so an error object beside it is drift."""
        error = {"code": "corrupt_image", "message": "truncated JPEG", "retryable": False}

        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="skipped", error=error))

        assert "error" in refused_fields(refusal.value)

    def test_refuses_a_failed_item_without_an_error(self) -> None:
        """A failure with no stated cause cannot be triaged by the control plane."""
        with pytest.raises(ValidationError) as refusal:
            _request(event_image_report_fields(outcome="failed"))

        assert "error" in refused_fields(refusal.value)


class TestReportResponse:
    """U9 — the response is read leniently, so a server field cannot break a batch."""

    def test_reads_the_documented_response_body(self) -> None:
        """``applied``, ``leaseLost`` and ``rejected`` are the three the route returns."""
        response = ReportResponse.model_validate(report_response_fields(applied=3, leaseLost=1))

        assert response.applied == 3
        assert response.lease_lost == 1
        assert response.rejected == ()

    def test_parses_the_rejected_entries_exactly_as_the_route_sends_them(self) -> None:
        """A 200 that discarded an item names its ``index``, its ``id`` and a ``reason``."""
        response = ReportResponse.model_validate(
            report_response_fields(
                applied=1,
                rejected=[
                    rejected_report_fields(index=0, id=IMAGE_ID, reason="unknown_item"),
                    rejected_report_fields(index=2, id=SELFIE_ID, reason="profile_withdrawn"),
                ],
            )
        )

        assert [(entry.index, entry.id, entry.reason) for entry in response.rejected] == [
            (0, IMAGE_ID, "unknown_item"),
            (2, SELFIE_ID, "profile_withdrawn"),
        ]

    def test_a_rejected_entry_tolerates_a_field_the_server_adds(self) -> None:
        """The entry is an ingress too: a new server key must not fail the send."""
        response = ReportResponse.model_validate(
            report_response_fields(rejected=[rejected_report_fields(retryAfterMs=500)])
        )

        assert len(response.rejected) == 1
        assert response.rejected[0].reason == "unknown_item"

    def test_tolerates_a_field_the_server_adds(self) -> None:
        """The response is an ingress too: a new server field must not fail the send."""
        response = ReportResponse.model_validate(report_response_fields(serverSideBatchId="b-1"))

        assert response.applied == 0
        assert "serverSideBatchId" not in response.model_dump()
