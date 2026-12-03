"""The contract fixtures project the documented wire shape, not padded nulls.

Contract: `docs/API Contract.md` §10.3.2 shows a failed report item as
``{kind, id, outcome: "failed", error}`` and a successful one with only the fields
its arm reports. Conventions §4 makes every fixture a projection from a
``tests/factories`` builder, so the *shape* is the one thing a builder still
states by hand: which keys the document carries.

Two projections of that shape are documented, and the two differ on purpose.

A control-plane payload — an envelope, a report body, a report item — omits a key
the sender does not carry instead of writing ``null`` for it. A missing optional
field and an explicit ``null`` validate to the same model, so a padded key set
would let a future absence assertion pass for the wrong reason. The failed-item
builders are pinned first: projecting them through a factory once filled their
success fields from the factory's seeded stream (``faceCount: 3``,
``quality.faceCount: 6311``), none of which a failed item reports.

A stored MongoDB document is the other case. It is the row a read model is built
from, and the schema spells an unset column as an explicit ``null`` — schema §18.2
shows ``leaseExpiresAt: null``, ``workerId: null`` and ``durationMs: null`` — while
conventions §4 defines ``null`` as "known absent". A fixture that omitted those
keys would not be the row the worker reads, and a spec that needs "known absent"
on a read model could not build it. The document builders therefore keep every
column the read model declares, with the one exception the schema spells ``?``: a
``subject`` member the row does not hold is absent, not null (schema §15.3, whose
claim operation ``$unset``s it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from contracts_fixtures import (
    event_image_fields,
    event_image_report_fields,
    face_model_fields,
    failed_event_image_report_fields,
    failed_selfie_report_fields,
    media_asset_fields,
    platform_settings_fields,
    processing_fields,
    profile_fields,
    report_fields,
    selfie_fields,
    selfie_report_fields,
)
from openpic_worker.contracts.report import EventImageReportItem, SelfieReportItem

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.unit

#: The documented keys of each control-plane payload builder: the fields the
#: message carries, with no ``None`` padding. The values are pinned by the
#: contract specs that read the same builder.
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
    ("report-body", report_fields, frozenset({"workerId", "items"})),
)

#: The columns of a stored ``processing`` sub-document (schema §18.2). Its sample
#: spells every unset column as an explicit ``null``; the two mandatory blocks,
#: ``queueRef`` and ``modelKeys``, are on the row this fixture builds.
PROCESSING_DOCUMENT_KEYS: frozenset[str] = frozenset(
    {
        "status",
        "priority",
        "attempts",
        "maxAttempts",
        "leaseExpiresAt",
        "workerId",
        "queuedAt",
        "startedAt",
        "finishedAt",
        "durationMs",
        "lastError",
        "queueRef",
        "modelKeys",
    }
)

#: The documented keys of each MongoDB document builder: the schema's column
#: list, with every optional column present. A stored row carries the column, so
#: the two projections disagree here and this table is what pins the difference.
DOCUMENT_KEY_SETS: tuple[tuple[str, Callable[..., dict[str, object]], frozenset[str]], ...] = (
    (
        "event-image-document",
        event_image_fields,
        frozenset(
            {
                "id",
                "tenantId",
                "eventId",
                "assetId",
                "uploadedByUserId",
                "sequence",
                "processing",
                "faceCount",
                "visibility",
                "createdAt",
                "deletedAt",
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
                "firstMatchNotifiedAt",
                "claimedAt",
                "createdAt",
                "updatedAt",
            }
        ),
    ),
    (
        "media-asset-document",
        media_asset_fields,
        frozenset(
            {"tenantId", "contentHash", "kind", "storage", "status", "refCount", "createdAt"}
        ),
    ),
    (
        "face-model-document",
        face_model_fields,
        frozenset(
            {
                "modelKey",
                "role",
                "spaceKey",
                "vectorPath",
                "dimensions",
                "similarity",
                "vectorIndexName",
                "thresholds",
                "status",
                "activatedAt",
                "retiredAt",
            }
        ),
    ),
    (
        "platform-settings-document",
        platform_settings_fields,
        frozenset({"face", "pipeline", "updatedAt"}),
    ),
    ("processing-document", processing_fields, PROCESSING_DOCUMENT_KEYS),
)

#: The columns a built document knows are absent, as ``(document, builder, key)``.
#: Each one is a schema column the row carries with the value ``null``.
KNOWN_ABSENT_COLUMNS: tuple[tuple[str, Callable[..., dict[str, object]], str], ...] = (
    ("event-image-document", event_image_fields, "deletedAt"),
    ("face-model-document", face_model_fields, "retiredAt"),
    ("profile-document", profile_fields, "firstMatchNotifiedAt"),
    ("profile-document", profile_fields, "claimedAt"),
    ("processing-document", processing_fields, "leaseExpiresAt"),
    ("processing-document", processing_fields, "workerId"),
    ("processing-document", processing_fields, "startedAt"),
    ("processing-document", processing_fields, "finishedAt"),
    ("processing-document", processing_fields, "durationMs"),
    ("processing-document", processing_fields, "lastError"),
)

#: The document builders that embed the ``processing`` sub-document (§16.3, §16.4).
EMBEDDED_PROCESSING_DOCUMENTS: tuple[tuple[str, Callable[..., dict[str, object]]], ...] = (
    ("event-image-document", event_image_fields),
    ("selfie-document", selfie_fields),
)

#: Distinguishes a column the projection dropped from one it wrote as ``null``.
_ABSENT = "<absent>"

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


class TestAPayloadOmitsAbsentKeys:
    """A key the message does not carry is omitted, not written as ``null``."""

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


class TestADocumentKeepsAbsentColumns:
    """A stored row carries every schema column, with ``null`` for "known absent"."""

    @pytest.mark.parametrize(
        ("builder", "expected"),
        [(builder, expected) for _, builder, expected in DOCUMENT_KEY_SETS],
        ids=[name for name, _, _ in DOCUMENT_KEY_SETS],
    )
    def test_the_document_key_set_is_the_schema_column_list(
        self, builder: Callable[..., dict[str, object]], expected: frozenset[str]
    ) -> None:
        """A document that dropped an unset column would not be the stored row."""
        fields = builder()

        assert set(fields) == expected, (
            f"a stored row carries the schema columns {sorted(expected)}, got {sorted(fields)}"
        )

    @pytest.mark.parametrize(
        ("builder", "column"),
        [(builder, column) for _, builder, column in KNOWN_ABSENT_COLUMNS],
        ids=[f"{name}:{column}" for name, _, column in KNOWN_ABSENT_COLUMNS],
    )
    def test_a_column_the_document_knows_is_absent_is_written_as_a_null(
        self, builder: Callable[..., dict[str, object]], column: str
    ) -> None:
        """``null`` means "known absent" (conventions §4), so the column stays."""
        fields = builder()

        assert fields.get(column, _ABSENT) is None, (
            f"expected {column!r} on the document, carrying null for known-absent, "
            f"got {fields.get(column, _ABSENT)!r}"
        )

    @pytest.mark.parametrize(
        "builder",
        [builder for _, builder in EMBEDDED_PROCESSING_DOCUMENTS],
        ids=[name for name, _ in EMBEDDED_PROCESSING_DOCUMENTS],
    )
    def test_the_embedded_processing_document_keeps_its_absent_columns(
        self, builder: Callable[..., dict[str, object]]
    ) -> None:
        """The nested sub-document is a stored row too, so its columns survive the dump."""
        processing = cast("dict[str, object]", builder()["processing"])

        assert set(processing) == PROCESSING_DOCUMENT_KEYS, (
            f"the embedded processing row carries {sorted(PROCESSING_DOCUMENT_KEYS)}, "
            f"got {sorted(processing)}"
        )

    @pytest.mark.parametrize(
        "builder",
        [builder for _, builder in SUBJECT_BUILDERS],
        ids=[name for name, _ in SUBJECT_BUILDERS],
    )
    def test_a_subject_omits_the_absent_attendee_session_key(
        self, builder: Callable[..., dict[str, object]]
    ) -> None:
        """The documented exception: a ``subject`` member is spelled ``?``, so it is absent."""
        subject = cast("dict[str, object]", builder()["subject"])

        assert set(subject) == {"kind", "userId"}, (
            f"expected the documented subject keys, got {sorted(subject)}"
        )
