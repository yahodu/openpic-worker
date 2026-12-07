"""U8 — the error taxonomy: one closed enum, one retryable flag, one done verdict.

Contract: `docs/CONVENTIONS.md` §8.1 (the taxonomy, each code's retryable flag,
and the rule that ``no_faces_detected`` is a ``done`` verdict rather than an
error) and `docs/API Contract.md` §10.3.3 (the wire half of the same table).

The taxonomy does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import pytest
from contracts_fixtures import event_image_report_fields
from openpic_worker.contracts.errors import ErrorCode, classify_exception
from openpic_worker.contracts.report import EventImageReportItem, ReportOutcome, outcome_for_code

pytestmark = pytest.mark.unit

#: The twelve rows of conventions §8.1, in the document's order, with the
#: ``retryable`` flag as the table spells it. ``None`` is the table's ``—``.
#: ADR-0026 appends the twelfth row: a quality refusal is a verdict about the
#: photograph, so it is never retried, and it crosses the boundary so the item
#: goes terminal instead of being requeued forever.
TAXONOMY: tuple[tuple[str, bool | None], ...] = (
    ("download_failed", True),
    ("corrupt_image", False),
    ("unsupported_format", False),
    ("no_faces_detected", None),
    ("model_load_failed", True),
    ("inference_timeout", True),
    ("oom", True),
    ("vector_search_failed", True),
    ("lease_lost", None),
    ("liveness_failed", False),
    ("internal_error", True),
    ("quality_rejected", False),
)

#: The ten codes a report error object may carry: conventions §8.1 minus the
#: two rows that are not errors. Both internal codes cross the boundary, because
#: the report route owns the terminal ``processing.status``: a liveness verdict
#: and an unclassified failure must be reportable, or the item never goes
#: terminal and its expired lease requeues it forever.
REPORTABLE: tuple[str, ...] = (
    "download_failed",
    "corrupt_image",
    "unsupported_format",
    "model_load_failed",
    "inference_timeout",
    "oom",
    "vector_search_failed",
    "liveness_failed",
    "internal_error",
    "quality_rejected",
)


class TestTaxonomy:
    """U8 — the taxonomy is closed, and every code carries its retryable flag."""

    def test_the_enum_is_exactly_the_twelve_codes_of_the_documents(self) -> None:
        """A code that is not in the table cannot be spelled, so no module invents one."""
        assert {code.value for code in ErrorCode} == {code for code, _ in TAXONOMY}

    def test_a_code_outside_the_taxonomy_is_refused(self) -> None:
        """``ErrorCode('teapot')`` is a ``ValueError``, not a silent string."""
        with pytest.raises(ValueError):
            ErrorCode("teapot")

    @pytest.mark.parametrize(("code", "retryable"), TAXONOMY, ids=[code for code, _ in TAXONOMY])
    def test_every_code_carries_the_retryable_flag_of_the_table(
        self, code: str, retryable: bool | None
    ) -> None:
        """The scheduler branches on this flag, so it is the table's and not a guess."""
        assert ErrorCode(code).retryable is retryable

    @pytest.mark.parametrize("code", REPORTABLE)
    def test_a_contract_error_code_may_cross_the_boundary(self, code: str) -> None:
        """Every §8.1 code that is an error is one a report may carry."""
        assert ErrorCode(code).is_reportable is True

    @pytest.mark.parametrize(
        "code",
        ["no_faces_detected", "lease_lost"],
        ids=["not-an-error", "abandon-silently"],
    )
    def test_a_non_error_code_never_crosses_the_boundary(self, code: str) -> None:
        """The two rows that are not errors are exactly the two a report never carries."""
        assert ErrorCode(code).is_reportable is False


class TestExceptionMapping:
    """U8 — a caught exception maps into the taxonomy instead of inventing a string."""

    @pytest.mark.parametrize(
        ("failure", "code"),
        [
            (TimeoutError("the engine did not answer"), ErrorCode.inference_timeout),
            (MemoryError(), ErrorCode.oom),
            (ValueError("something nobody modelled"), ErrorCode.internal_error),
        ],
        ids=["timeout", "out-of-memory", "unclassified"],
    )
    def test_a_known_failure_maps_to_its_code(
        self, failure: BaseException, code: ErrorCode
    ) -> None:
        """The mapping is total: every exception lands on a code."""
        assert classify_exception(failure) is code

    def test_an_unclassified_failure_is_retryable(self) -> None:
        """Conventions §8 turns an unexpected exception into a retryable internal error."""
        assert classify_exception(RuntimeError("boom")).retryable is True


class TestNoFacesVerdict:
    """U8 — zero faces is a valid result, not a failure."""

    def test_no_faces_detected_maps_to_the_done_outcome(self) -> None:
        """The report arm is ``done``, so no operator is paged for an empty photo."""
        assert outcome_for_code(ErrorCode.no_faces_detected) is ReportOutcome.done

    def test_a_done_report_item_carries_zero_faces(self) -> None:
        """``done`` with ``faceCount: 0`` is the whole meaning of the code."""
        item = EventImageReportItem.model_validate(
            event_image_report_fields(outcome="done", faceCount=0)
        )

        assert item.outcome is ReportOutcome.done
        assert item.face_count == 0

    def test_lease_lost_reports_nothing_at_all(self) -> None:
        """A reclaimed lease is abandoned silently: writing anything duplicates faces."""
        assert outcome_for_code(ErrorCode.lease_lost) is None

    @pytest.mark.parametrize("code", REPORTABLE)
    def test_every_reportable_code_maps_to_the_failed_outcome(self, code: str) -> None:
        """Each of the ten wire codes is a failure carrying an error object.

        ``no_faces_detected`` is the only ``done`` code and ``lease_lost`` the only
        silent one, so a partial mapping that returns ``None`` for a reportable
        code fails here rather than at the report route.
        """
        assert outcome_for_code(ErrorCode(code)) is ReportOutcome.failed
