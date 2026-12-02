"""The face-match document: the worker's only listed write surface, pinned shape-exact.

Contract: `docs/CONVENTIONS.md` §1.2 lists `face_matches` as a direct-write
collection ("Full upserts on `{profileId, imageId, faceIndex}`"), §4 requires one
model per boundary, and schema §17.5 fixes the document shape.
`src/openpic_worker/contracts/face_match.py` does not exist yet: this module is
the specification the implementation is written against.
"""

from __future__ import annotations

import importlib
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import pytest
from openpic_worker.contracts._base import WriteModel
from openpic_worker.contracts.face_match import FaceMatchDoc, MatchConfidence
from openpic_worker.contracts.work_items import Subject
from pydantic import ValidationError

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

pytestmark = pytest.mark.unit

#: Every field of schema §17.5, in the order the model must declare them.
SCHEMA_FIELDS = (
    "tenant_id",
    "event_id",
    "profile_id",
    "subject",
    "image_id",
    "face_index",
    "selfie_id",
    "similarity",
    "confidence",
    "space_key",
    "model_key",
    "seen_at",
    "hidden_at",
    "created_at",
)

#: The five ids §17.5 spells as BSON object ids.
ID_FIELDS = ("tenant_id", "event_id", "profile_id", "image_id", "selfie_id")

#: The three instants §17.5 carries as UTC datetimes.
TIMESTAMP_FIELDS = ("seen_at", "hidden_at", "created_at")

#: The serialised spelling of every field, in the same order.
WIRE_FIELDS = (
    "tenantId",
    "eventId",
    "profileId",
    "subject",
    "imageId",
    "faceIndex",
    "selfieId",
    "similarity",
    "confidence",
    "spaceKey",
    "modelKey",
    "seenAt",
    "hiddenAt",
    "createdAt",
)

#: A value in the canonical object-id spelling (``contracts.ids.ObjectIdHex``).
OBJID_HEX = re.compile(r"[0-9a-f]{24}")

#: A value that is not an object id, so ``ObjectIdHex`` must refuse it.
NOT_HEX = "not-an-object-id"

#: A valid UTC instant, spelled as the contract serialises it.
INSTANT = "2026-09-25T09:12:00.000Z"

#: The instant that spelling denotes.
EXPECTED_INSTANT = datetime(2026, 9, 25, 9, 12, tzinfo=UTC)


def _factories_module() -> ModuleType:
    """Import the factories package the suite builds every fixture through.

    Returns:
        The imported ``tests/factories`` package.

    """
    return importlib.import_module("factories")


def _builder(name: str) -> Callable[..., object]:
    """Return a builder the factories package must export, or fail naming it.

    Args:
        name: The exported builder name, e.g. ``build_face_match``.

    Returns:
        The callable.

    """
    builder = getattr(_factories_module(), name, None)
    if not callable(builder):
        pytest.fail(
            f"factories.{name}() is missing: every face-match fixture must come from the "
            "factories package (conventions §4)"
        )
    return cast("Callable[..., object]", builder)


def _row(**overrides: object) -> FaceMatchDoc:
    """Build one validated face-match row through the factories package.

    Args:
        **overrides: Field names that replace the generated value.

    Returns:
        The validated document.

    """
    return cast("Callable[..., FaceMatchDoc]", _builder("build_face_match"))(**overrides)


def _subject() -> Subject:
    """Build one validated subject through the factories package.

    Returns:
        The subject pointer a generated row carries.

    """
    return cast("Subject", _builder("build_subject")())


def _refused_fields(refusal: ValidationError) -> list[object]:
    """Return the field each pydantic refusal points at, without the path.

    Args:
        refusal: The captured validation error.

    Returns:
        The final path element of every failure.

    """
    return [error["loc"][-1] for error in refusal.errors() if error["loc"]]


class TestFaceMatchDocument:
    """U24 — the ``face_matches`` row is one write model, strict on every documented field.

    Conventions §1.2 makes the worker the only producer of ``face_matches``, so the
    model is a **write** model: it refuses an unknown key, it is immutable, and it
    never falls back to a default for a value it cannot read. Schema §17.5 is the
    shape, and the row's identity is the unique key
    ``{profileId, imageId, faceIndex}``: Mongo owns ``_id``, so the model declares
    no id of its own.

    The read-model half of OP-158 F1 is pinned beside this file (the document
    ``id`` on the three identity-addressed read models) and in
    ``tests/unit/test_factories.py`` (the relationship arms).
    """

    def test_the_module_exposes_the_document_and_the_two_member_confidence_enum(self) -> None:
        """Both symbols are part of the boundary, so both are importable and typed."""
        assert issubclass(FaceMatchDoc, WriteModel)
        assert {member.value for member in MatchConfidence} == {"strong", "normal"}
        assert MatchConfidence.strong == "strong"

    def test_the_document_declares_the_schema_fields_in_the_documented_order(self) -> None:
        """§17.5 fixes the field set and its order, and nothing beyond it may appear."""
        assert tuple(FaceMatchDoc.model_fields) == SCHEMA_FIELDS

    def test_the_document_carries_no_id_field(self) -> None:
        """Mongo owns ``_id``; the row's identity is the unique key, not a contract field."""
        assert "id" not in FaceMatchDoc.model_fields, (
            "FaceMatchDoc must declare no `id`: the row's identity is the unique key "
            "{profileId, imageId, faceIndex} (schema §17.5)"
        )

    def test_the_document_is_strict_so_an_unknown_key_is_refused(self) -> None:
        """A write model is shape-exact: a field the schema does not name is a bug."""
        mapping = _row().model_dump(by_alias=False)
        mapping["faceTimestamp"] = INSTANT

        with pytest.raises(ValidationError) as refusals:
            FaceMatchDoc.model_validate(mapping)

        assert [(error["loc"], error["type"]) for error in refusals.value.errors()] == [
            (("faceTimestamp",), "extra_forbidden")
        ]

    def test_the_document_is_frozen(self) -> None:
        """A validated row cannot be rewritten by the code that upserts it."""
        row = _row()

        with pytest.raises(ValidationError):
            row.similarity = 0.9

    def test_an_unknown_confidence_is_refused_rather_than_defaulted(self) -> None:
        """A write model never falls back: an unreadable bucket is not ``normal``."""
        with pytest.raises(ValidationError) as refusals:
            _row(confidence="weak")

        assert _refused_fields(refusals.value) == ["confidence"]

    @pytest.mark.parametrize("value", ["strong", "normal"])
    def test_the_two_documented_confidence_values_are_accepted(self, value: str) -> None:
        """§17.5 defines exactly two confidence buckets, and the enum holds them."""
        assert _row(confidence=value).confidence is MatchConfidence(value)

    def test_seen_at_and_hidden_at_default_to_none(self) -> None:
        """A fresh match is unseen and visible; the two nulls carry the "New" badge."""
        row = _row()

        assert (row.seen_at, row.hidden_at) == (None, None)

    def test_created_at_is_required(self) -> None:
        """§17.5 stamps every row when it is created, so an absent one is refused.

        pydantic reports a *missing* field under its alias (``loc_by_alias``), so the
        refusal names ``createdAt``; a rejected value still names the python field.
        """
        mapping = _row().model_dump(by_alias=False)
        del mapping["created_at"]

        with pytest.raises(ValidationError) as refusals:
            FaceMatchDoc.model_validate(mapping)

        assert _refused_fields(refusals.value) == ["createdAt"]

    @pytest.mark.parametrize("field", TIMESTAMP_FIELDS)
    def test_a_naive_timestamp_is_refused(self, field: str) -> None:
        """An instant without an offset is not ``UtcDateTime``, so it cannot be stored."""
        overrides: dict[str, object] = {field: "2026-09-25T09:12:00"}

        with pytest.raises(ValidationError) as refusals:
            _row(**overrides)

        assert _refused_fields(refusals.value) == [field]

    def test_the_timestamps_parse_as_utc_instants(self) -> None:
        """The three instants are ``UtcDateTime``: parsed once and compared in UTC."""
        row = _row(seen_at=INSTANT, hidden_at=INSTANT)

        assert row.seen_at == EXPECTED_INSTANT
        assert row.hidden_at == EXPECTED_INSTANT
        assert isinstance(row.created_at, datetime)

    @pytest.mark.parametrize("field", ID_FIELDS)
    def test_a_value_that_is_not_an_object_id_is_refused(self, field: str) -> None:
        """The five ids are ``ObjectIdHex``, so a drifted spelling is refused per field."""
        overrides: dict[str, object] = {field: NOT_HEX}

        with pytest.raises(ValidationError) as refusals:
            _row(**overrides)

        assert _refused_fields(refusals.value) == [field]

    @pytest.mark.parametrize("field", ID_FIELDS)
    def test_every_id_field_generates_a_24_character_hex_value(self, field: str) -> None:
        """``ObjectIdHex`` is 24 lowercase hex characters, not the 12-byte buffer shape."""
        value = getattr(_row(), field)

        assert isinstance(value, str), f"{field} must be a string, got {value!r}"
        assert OBJID_HEX.fullmatch(value), f"{field} is not 24 lowercase hex: {value!r}"

    def test_the_face_index_is_an_int(self) -> None:
        """``faceIndex`` positions a face inside one image, so a word is not a value."""
        assert isinstance(_row().face_index, int)

        with pytest.raises(ValidationError) as refusals:
            _row(face_index="first")

        assert _refused_fields(refusals.value) == ["face_index"]

    def test_the_similarity_is_a_float(self) -> None:
        """A cosine is compared against a threshold; a non-numeric one is a bug."""
        assert isinstance(_row().similarity, float)

        with pytest.raises(ValidationError) as refusals:
            _row(similarity="high")

        assert _refused_fields(refusals.value) == ["similarity"]

    def test_the_space_key_is_the_contract_type(self) -> None:
        """The space key names a path segment and an index fragment (schema §17.2)."""
        with pytest.raises(ValidationError) as refusals:
            _row(space_key="Space Key")

        assert _refused_fields(refusals.value) == ["space_key"]

    def test_the_model_key_is_a_string(self) -> None:
        """The model key names the recognition model that scored the row (schema §17.2)."""
        with pytest.raises(ValidationError) as refusals:
            _row(model_key=None)

        assert _refused_fields(refusals.value) == ["model_key"]

    def test_the_subject_is_the_work_item_subject_model(self) -> None:
        """The subject pointer is the shared ``Subject`` model, never a loose mapping."""
        subject = _subject()

        row = _row(subject=subject)

        assert isinstance(row.subject, Subject)
        assert row.subject == subject

    def test_the_document_dumps_the_wire_spelling(self) -> None:
        """``model_dump`` by alias is the camelCase document the collection holds."""
        row = _row(seen_at=INSTANT, hidden_at=INSTANT)

        assert tuple(row.model_dump(by_alias=True)) == WIRE_FIELDS

    def test_the_document_round_trips_through_json(self) -> None:
        """A stored row parses again as the contract spells it on the wire."""
        row = _row(seen_at=INSTANT, hidden_at=INSTANT)

        assert FaceMatchDoc.model_validate_json(row.model_dump_json()) == row

    def test_the_timestamps_serialise_as_rfc_3339_utc(self) -> None:
        """One timestamp shape, with milliseconds and a trailing ``Z`` (conventions §4).

        ``UtcDateTime`` carries ``when_used="json"``, so the wire spelling exists only
        in JSON mode; the python mode dump keeps ``datetime`` objects.
        """
        dumped = _row(seen_at=INSTANT).model_dump(mode="json", by_alias=True)

        created_at = dumped["createdAt"]
        assert dumped["seenAt"] == INSTANT
        assert dumped["hiddenAt"] is None
        assert isinstance(created_at, str), created_at
        assert created_at.endswith("Z"), created_at
