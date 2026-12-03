"""The contract fixtures project the documented wire shape, not padded nulls.

Contract: `docs/API Contract.md` §10.3.2 shows a failed report item as
``{kind, id, outcome: "failed", error}`` and a successful one with only the fields
its arm reports. Conventions §4 makes every fixture a projection from a
``tests/factories`` builder, so the *shape* is the one thing a builder still
states by hand: which keys the document carries.

``contracts_fixtures._wire`` therefore omits a key the projected document does
not carry instead of writing ``null`` for it. A missing optional field and an
explicit ``null`` validate to the same model, so a padded key set would let a
future absence assertion pass for the wrong reason. The failed-item builders are
pinned first: projecting them through a factory once filled their success fields
from the factory's seeded stream (``faceCount: 3``, ``quality.faceCount: 6311``),
none of which a failed item reports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from contracts_fixtures import (
    event_image_report_fields,
    failed_event_image_report_fields,
    failed_selfie_report_fields,
    profile_fields,
    report_fields,
    selfie_fields,
    selfie_report_fields,
)
from openpic_worker.contracts.report import EventImageReportItem, SelfieReportItem

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit

#: The documented keys of each successful builder: the fields the arm reports,
#: with no ``None`` padding. The values are pinned by the contract specs that
#: read the same builder.
WIRE_KEY_SETS: tuple[tuple[str, Callable[..., dict[str, object]], frozenset[str]], ...] = (
    (
        "event-image-item",
        event_image_report_fields,
        frozenset({"id", "kind", "outcome", "faceCount", "durationMs", "modelKeys"}),
    ),
    (
        "selfie-item",
        selfie_report_fields,
        frozenset(
            {
                "id",
                "kind",
                "outcome",
                "quality",
                "liveness",
                "matchesCreated",
                "matchRunStartedAt",
                "durationMs",
            }
        ),
    ),
    (
        "selfie-document",
        selfie_fields,
        frozenset(
            {
                "id",
                "tenantId",
                "eventId",
                "subject",
                "profileId",
                "assetId",
                "quality",
                "processing",
                "spaceKey",
                "isActive",
                "createdAt",
            }
        ),
    ),
    (
        "profile-document",
        profile_fields,
        frozenset(
            {
                "id",
                "tenantId",
                "eventId",
                "subject",
                "status",
                "activeSelfieId",
                "matchCount",
                "lastMatchRunAt",
                "createdAt",
                "updatedAt",
            }
        ),
    ),
    ("report-body", report_fields, frozenset({"workerId", "items"})),
)

#: The two builders whose document carries a ``subject`` sub-document. The
#: subject of this fixture is a user, so its only keys are the kind and the id.
SUBJECT_BUILDERS: tuple[tuple[str, Callable[..., dict[str, object]]], ...] = (
    ("selfie-document", selfie_fields),
    ("profile-document", profile_fields),
)


class TestFailedReportItemWireShape:
    """A failed item reports the outcome and the error, and nothing a success sets."""

    def test_a_failed_event_image_item_carries_only_the_documented_keys(self) -> None:
        """No ``faceCount``, ``durationMs`` or ``modelKeys`` on an item that failed."""
        fields = failed_event_image_report_fields()

        EventImageReportItem.model_validate(fields)

        assert set(fields) == {"id", "kind", "outcome", "error"}, (
            f"a failed item reports its error only, got {sorted(fields)}"
        )

    def test_a_failed_selfie_item_carries_only_the_documented_keys(self) -> None:
        """A liveness failure keeps that verdict (§10.3.3), never the success fields."""
        fields = failed_selfie_report_fields()

        SelfieReportItem.model_validate(fields)

        assert set(fields) == {"id", "kind", "outcome", "liveness", "error"}, (
            f"a failed selfie reports its liveness verdict and error only, got {sorted(fields)}"
        )


class TestSuccessfulWireOmitsAbsentKeys:
    """A key the document does not carry is omitted, not written as ``null``."""

    @pytest.mark.parametrize(
        ("builder", "expected"),
        [(builder, expected) for _, builder, expected in WIRE_KEY_SETS],
        ids=[name for name, _, _ in WIRE_KEY_SETS],
    )
    def test_the_wire_key_set_is_the_documented_one(
        self, builder: Callable[..., dict[str, object]], expected: frozenset[str]
    ) -> None:
        """An explicit ``null`` would satisfy an absence assertion for the wrong reason."""
        fields = builder()

        assert set(fields) == expected, (
            f"expected the documented keys {sorted(expected)}, got {sorted(fields)}"
        )

    def test_the_report_body_items_omit_the_absent_error_key(self) -> None:
        """Both arm examples in a report body are successful, so neither carries ``error``."""
        items = cast("list[dict[str, object]]", report_fields()["items"])

        assert [sorted(item) for item in items] == [
            ["durationMs", "faceCount", "id", "kind", "modelKeys", "outcome"],
            [
                "durationMs",
                "id",
                "kind",
                "liveness",
                "matchRunStartedAt",
                "matchesCreated",
                "outcome",
                "quality",
            ],
        ]

    @pytest.mark.parametrize(
        "builder",
        [builder for _, builder in SUBJECT_BUILDERS],
        ids=[name for name, _ in SUBJECT_BUILDERS],
    )
    def test_a_subject_omits_the_absent_attendee_session_key(
        self, builder: Callable[..., dict[str, object]]
    ) -> None:
        """The subject is a user, so ``attendeeSessionId`` is absent rather than null."""
        subject = cast("dict[str, object]", builder()["subject"])

        assert set(subject) == {"kind", "userId"}, (
            f"expected the documented subject keys, got {sorted(subject)}"
        )
