"""The contract fixtures project the documented wire shape, not padded nulls.

Contract: `docs/API Contract.md` §10.3.2 shows a failed report item as
``{kind, id, outcome: "failed", error}`` and a successful one with only the fields
its arm reports. Conventions §4 makes every fixture a projection from a
``tests/factories`` builder, so the *key set* is the one place a spec still states
a shape: which keys a message or a document carries.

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

The two key sets are pinned differently, because only one of them is a fact this
module can look up. A control-plane payload's keys are written out here: the
contract spells each arm's fields, and no model states them without making the
pin circular. A document's keys are derived from the read model the fixture
projects — ``to_camel`` over ``Model.model_fields`` — because a read model *is*
the schema's column list. A hand-written copy of that list is a snapshot of
today: the control plane adds an optional column, the fixture keeps emitting the
old row, and the copy agrees with the fixture while both disagree with the
schema. Deriving the expectation makes that column a red case here instead of a
silent drop.

A document also embeds sub-documents, and each of those is a read model with a
column list of its own, so those pins are derived the same way: one level down is
still the schema. The one exception the schema documents is a ``subject`` member
the row does not hold — §15.3's claim operation ``$unset``s it, so it is absent
rather than ``null`` — and the named ``ABSENT_SUBJECT_MEMBERS`` constant is the
only thing ever subtracted from a derived set.
"""

from __future__ import annotations

import importlib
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
from openpic_worker.contracts.work_items import (
    AttendeeEventProfileDoc,
    EventImageDoc,
    FaceModelDoc,
    FaceSettings,
    MediaAssetDoc,
    ModelKeys,
    PipelineSettings,
    PlatformSettingsDoc,
    ProcessingState,
    QueueRef,
    SelfieDoc,
    SelfieQuality,
    StoredObject,
    Subject,
    Thresholds,
)
from pydantic.alias_generators import to_camel

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel

pytestmark = pytest.mark.unit


def _read_model_keys(model: type[BaseModel]) -> frozenset[str]:
    """Return the wire spelling of every column a read model declares.

    The read model is the schema's column list, so deriving a document's
    expectation from it means a column the control plane adds cannot pass
    unnoticed: the fixture either emits the column or this module goes red
    (conventions §4).

    Args:
        model: The read model the document fixture projects.

    Returns:
        The model's fields, spelled the camelCase way the stored row spells them.

    """
    return frozenset(to_camel(name) for name in model.model_fields)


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

#: The columns of a stored ``processing`` sub-document (schema §18.2), derived
#: from the read model the fixture projects. Its sample spells every unset column
#: as an explicit ``null``; the two mandatory blocks, ``queueRef`` and
#: ``modelKeys``, are on the row this fixture builds.
PROCESSING_DOCUMENT_KEYS: frozenset[str] = _read_model_keys(ProcessingState)

#: The documented keys of each MongoDB document builder: the read model's column
#: list, with every optional column present. A stored row carries the column, so
#: the two projections disagree here and this table is what pins the difference.
#: Every expectation is derived from the model its builder projects, so a column
#: added to a read model and dropped by the fixture reddens this module.
DOCUMENT_KEY_SETS: tuple[tuple[str, Callable[..., dict[str, object]], frozenset[str]], ...] = (
    ("event-image-document", event_image_fields, _read_model_keys(EventImageDoc)),
    ("selfie-document", selfie_fields, _read_model_keys(SelfieDoc)),
    ("profile-document", profile_fields, _read_model_keys(AttendeeEventProfileDoc)),
    ("media-asset-document", media_asset_fields, _read_model_keys(MediaAssetDoc)),
    ("face-model-document", face_model_fields, _read_model_keys(FaceModelDoc)),
    ("platform-settings-document", platform_settings_fields, _read_model_keys(PlatformSettingsDoc)),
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

#: The ``subject`` members the row this fixture builds does not hold. The schema
#: spells them ``?`` and the claim operation ``$unset``s the absent one (§15.3),
#: so they are absent from the dump, not written as ``null``. This is the only
#: subtraction from a derived nested set; the case below pins its contents so the
#: exception cannot silently grow to cover a real new column.
ABSENT_SUBJECT_MEMBERS: frozenset[str] = frozenset({"attendeeSessionId"})

#: The sub-documents a document embeds, as ``(document, builder, key, expected)``.
#: Each expectation is derived from the read model that sub-document is built
#: from, exactly as the top-level table above is, so a column added to a nested
#: model and dropped by the fixture reddens this module instead of passing as a
#: stored row it no longer is.
NESTED_DOCUMENT_KEY_SETS: tuple[
    tuple[str, Callable[..., dict[str, object]], str, frozenset[str]], ...
] = (
    (
        "media-asset-document:storage",
        media_asset_fields,
        "storage",
        _read_model_keys(StoredObject),
    ),
    ("selfie-document:quality", selfie_fields, "quality", _read_model_keys(SelfieQuality)),
    (
        "face-model-document:thresholds",
        face_model_fields,
        "thresholds",
        _read_model_keys(Thresholds),
    ),
    (
        "platform-settings-document:face",
        platform_settings_fields,
        "face",
        _read_model_keys(FaceSettings),
    ),
    (
        "platform-settings-document:pipeline",
        platform_settings_fields,
        "pipeline",
        _read_model_keys(PipelineSettings),
    ),
    ("processing-document:queueRef", processing_fields, "queueRef", _read_model_keys(QueueRef)),
    ("processing-document:modelKeys", processing_fields, "modelKeys", _read_model_keys(ModelKeys)),
    (
        "selfie-document:subject",
        selfie_fields,
        "subject",
        _read_model_keys(Subject) - ABSENT_SUBJECT_MEMBERS,
    ),
    (
        "profile-document:subject",
        profile_fields,
        "subject",
        _read_model_keys(Subject) - ABSENT_SUBJECT_MEMBERS,
    ),
)


def _provenance_key_set() -> frozenset[str] | None:
    """Return the provenance sub-document's columns, or ``None`` while it does not exist.

    ADR-0017 §1 adds the record to the contract, and this module must import on both sides
    of that boundary (conventions §2): the row is looked up when this module loads, so it
    joins the table above on the head that carries the model and is absent on the head that
    does not.

    Returns:
        The wire spelling of the record's fields, or ``None``.

    """
    module = importlib.import_module("openpic_worker.contracts.work_items")
    model = getattr(module, "ModelSource", None)
    if model is None:
        return None
    return _read_model_keys(model)


_PROVENANCE_COLUMNS = _provenance_key_set()
if _PROVENANCE_COLUMNS is not None:
    NESTED_DOCUMENT_KEY_SETS += (
        (
            "face-model-document:source",
            face_model_fields,
            "source",
            _PROVENANCE_COLUMNS,
        ),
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


class TestANestedDocumentKeepsItsColumns:
    """A nested read model is a column list too, so its sub-document is derived."""

    @pytest.mark.parametrize(
        ("builder", "key", "expected"),
        [(builder, key, expected) for _, builder, key, expected in NESTED_DOCUMENT_KEY_SETS],
        ids=[name for name, _, _, _ in NESTED_DOCUMENT_KEY_SETS],
    )
    def test_the_nested_document_key_set_is_the_schema_column_list(
        self,
        builder: Callable[..., dict[str, object]],
        key: str,
        expected: frozenset[str],
    ) -> None:
        """A nested column the fixture dropped would not be the stored row either."""
        nested = cast("dict[str, object]", builder()[key])

        assert set(nested) == expected, (
            f"a stored {key} row carries the schema columns {sorted(expected)}, "
            f"got {sorted(nested)}"
        )

    def test_the_absent_subject_member_is_the_one_the_schema_leaves_unset(self) -> None:
        """Only the documented member may be subtracted; a real column cannot join it."""
        assert frozenset({"attendeeSessionId"}) == ABSENT_SUBJECT_MEMBERS, (
            "the only absent subject member is the attendee session the row does not hold, "
            f"got {sorted(ABSENT_SUBJECT_MEMBERS)}"
        )
