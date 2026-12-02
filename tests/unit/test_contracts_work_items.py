"""U6-U7 — the work-item read models: lenient on new fields, loud on new enums.

Contract: `docs/CONVENTIONS.md` §4 (read models are forward-compatible, an
unknown enum falls back to a documented safe default and logs
``warn contract.unknown_enum``; an unknown enum on write is a validation error),
schema §15.3, §16.1, §16.3, §16.4, §17.2 and §20.4, and §18.2 for the shared
``processing`` sub-document.

These two properties are the ones that keep a running worker alive: a control
plane that adds a field or a state in ``v1`` must never turn a batch into a
crash. Their RED evidence is called out in the pull request.

The models do not exist yet: this module is the specification the implementation
is written against.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, cast

import pytest
from contracts_fixtures import (
    TRACE_ID,
    USER_ID,
    event_image_fields,
    event_image_report_fields,
    face_model_fields,
    media_asset_fields,
    platform_settings_fields,
    processing_fields,
    profile_fields,
    refused_fields,
    report_fields,
    selfie_fields,
)
from factories import (
    build_attendee_event_profile,
    build_event_image,
    build_face_model,
    build_media_asset,
    build_platform_settings,
    build_selfie,
)
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.report import ReportRequest
from openpic_worker.contracts.work_items import (
    AttendeeEventProfileDoc,
    EventImageDoc,
    FaceModelDoc,
    MediaAssetDoc,
    MediaAssetStatus,
    PlatformSettingsDoc,
    ProcessingStatus,
    ProfileStatus,
    SelfieDoc,
    Visibility,
)
from openpic_worker.logging.get_logger import get_logger
from openpic_worker.logging.memory_sink import MemorySink
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The one field every read model must tolerate: a field the control plane adds
#: to a `v1` document after the worker has shipped.
ADDED_IN_V1 = "controlPlanePreview"

WORKER_ID = "worker-under-test"

#: A builder returns the raw document the collection holds, with overrides.
Builder = Callable[..., dict[str, object]]

READ_MODEL_CASES: tuple[tuple[type[BaseModel], Builder], ...] = (
    (EventImageDoc, event_image_fields),
    (SelfieDoc, selfie_fields),
    (AttendeeEventProfileDoc, profile_fields),
    (MediaAssetDoc, media_asset_fields),
    (FaceModelDoc, face_model_fields),
    (PlatformSettingsDoc, platform_settings_fields),
)

READ_MODEL_IDS = [
    "event-image",
    "selfie",
    "attendee-profile",
    "media-asset",
    "face-model",
    "platform-settings",
]


def _logger() -> tuple[Logger, MemorySink]:
    """Build a logger over a memory sink with the mandatory context bound.

    Returns:
        The logger and the sink it writes to.

    """
    sink = MemorySink()
    logger = get_logger(
        sink=sink, level="debug", context={"traceId": TRACE_ID, "workerId": WORKER_ID}
    )
    return logger, sink


def _records(sink: MemorySink) -> list[dict[str, object]]:
    """Return every record a memory sink holds, as plain mappings.

    Args:
        sink: The sink to read.

    Returns:
        The records, in emission order, with absent optional fields omitted.

    """
    return [
        cast("dict[str, object]", record.model_dump(exclude_none=True)) for record in sink.records
    ]


def _single_warning(sink: MemorySink) -> dict[str, object]:
    """Return the one ``contract.unknown_enum`` line a sink holds.

    Args:
        sink: The sink to read.

    Returns:
        The record's fields.

    """
    records = _records(sink)
    assert len(records) == 1, f"expected exactly one warn line, got {records!r}"
    record = records[0]
    assert record["event"] == "contract.unknown_enum", (
        f"an unknown enum logs contract.unknown_enum, got {record['event']!r}"
    )
    assert record["level"] == "warn", f"the line is warn, got {record['level']!r}"
    return record


class TestReadModelsAreForwardCompatible:
    """U6 — a field the control plane adds in v1 cannot crash a running worker."""

    @pytest.mark.parametrize(("model", "builder"), READ_MODEL_CASES, ids=READ_MODEL_IDS)
    def test_ignores_a_field_the_control_plane_added_in_v1(
        self, model: type[BaseModel], builder: Builder
    ) -> None:
        """The document parses exactly as it would without the new field."""
        document = builder()
        document[ADDED_IN_V1] = "the control plane added this after the worker shipped"

        parsed = model.model_validate(document)

        assert parsed == model.model_validate(builder())
        assert ADDED_IN_V1 not in parsed.model_dump()

    def test_ignores_a_field_added_inside_the_processing_sub_document(self) -> None:
        """The leniency is recursive: a nested read model is forward-compatible too."""
        document = event_image_fields(processing=processing_fields(**{ADDED_IN_V1: True}))

        parsed = EventImageDoc.model_validate(document)

        assert parsed.processing.status is ProcessingStatus.queued

    @pytest.mark.parametrize("model", [case[0] for case in READ_MODEL_CASES], ids=READ_MODEL_IDS)
    def test_the_docstring_states_why_the_read_model_is_lenient(
        self, model: type[BaseModel]
    ) -> None:
        """Conventions §4 requires the reason to live in the model it applies to."""
        docstring = inspect.getdoc(model) or ""

        assert "read" in docstring, f"{model.__name__} must say it is a read model"
        assert "write" in docstring, f"{model.__name__} must compare itself with its write twin"
        assert "only" in docstring, (
            f"{model.__name__} must say this is the only place read and write models differ"
        )


class TestUnknownEnums:
    """U7 — an unknown enum on read falls back and warns; on write it is refused.

    The fallback is per **field**, not per model. The documented defaults are:

    ``processing.status`` → ``unknown``; ``processing.priority`` → ``normal``;
    ``processing.lastError.code`` → ``internal_error``; ``visibility`` →
    ``hidden`` (fail closed); profile ``status`` → ``unknown``; media
    ``status`` and media ``kind`` → ``unknown``; ``subject.kind`` →
    ``anonymous`` (never attribute a face to an account it cannot identify);
    ``faceModels.role`` and ``faceModels.similarity`` → ``unknown`` (never load
    or query under a role or function the worker cannot read); ``faceModels``
    ``status`` → ``retired`` (never serve a model whose status is unknown).
    """

    def test_an_unknown_processing_status_falls_back_to_unknown(self) -> None:
        """A status the worker does not know is never guessed at, and never crashes the batch."""
        logger, sink = _logger()

        document = EventImageDoc.model_validate(
            event_image_fields(processing=processing_fields(status="quantum_processing")),
            context={"logger": logger},
        )

        assert document.processing.status is ProcessingStatus.unknown
        warning = _single_warning(sink)
        assert warning["field"] == "processing.status"
        assert warning["unknownValue"] == "quantum_processing"
        assert warning["fallback"] == "unknown"

    def test_an_unknown_profile_status_falls_back_to_unknown(self) -> None:
        """The attendee's status is the same closed-set rule as the pipeline's."""
        logger, sink = _logger()

        document = AttendeeEventProfileDoc.model_validate(
            profile_fields(status="pending_review"), context={"logger": logger}
        )

        assert document.status is ProfileStatus.unknown
        warning = _single_warning(sink)
        assert warning["field"] == "status"
        assert warning["unknownValue"] == "pending_review"
        assert warning["fallback"] == "unknown"

    def test_an_unknown_last_error_code_falls_back_to_internal_error(self) -> None:
        """A code appended to the taxonomy after this worker shipped is still readable."""
        logger, sink = _logger()
        last_error = {
            "code": "brand_new_code",
            "message": "the control plane added a code",
            "at": "2026-09-25T09:12:00.000Z",
            "retryable": True,
        }

        document = EventImageDoc.model_validate(
            event_image_fields(processing=processing_fields(lastError=last_error)),
            context={"logger": logger},
        )

        assert document.processing.last_error is not None
        assert document.processing.last_error.code is ErrorCode.internal_error
        warning = _single_warning(sink)
        assert warning["field"] == "processing.lastError.code"
        assert warning["unknownValue"] == "brand_new_code"
        assert warning["fallback"] == "internal_error"

    def test_an_unknown_visibility_is_treated_as_hidden(self) -> None:
        """Fail closed: a state the worker cannot read never makes an image public."""
        logger, sink = _logger()

        document = EventImageDoc.model_validate(
            event_image_fields(visibility="embargoed"), context={"logger": logger}
        )

        assert document.visibility is Visibility.hidden
        warning = _single_warning(sink)
        assert warning["field"] == "visibility"
        assert warning["unknownValue"] == "embargoed"
        assert warning["fallback"] == "hidden"

    def test_an_unknown_media_asset_status_falls_back_to_unknown(self) -> None:
        """The asset lifecycle can gain a state without breaking the download path."""
        logger, sink = _logger()

        document = MediaAssetDoc.model_validate(
            media_asset_fields(status="quarantine_pending"), context={"logger": logger}
        )

        assert document.status is MediaAssetStatus.unknown
        warning = _single_warning(sink)
        assert warning["field"] == "status"
        assert warning["unknownValue"] == "quarantine_pending"
        assert warning["fallback"] == "unknown"

    def test_an_unknown_processing_priority_is_treated_as_normal(self) -> None:
        """An unreadable priority never promotes work above the selfie queue."""
        logger, sink = _logger()

        document = EventImageDoc.model_validate(
            event_image_fields(processing=processing_fields(priority="urgent")),
            context={"logger": logger},
        )

        assert document.processing.priority.value == "normal"
        warning = _single_warning(sink)
        assert warning["field"] == "processing.priority"
        assert warning["unknownValue"] == "urgent"
        assert warning["fallback"] == "normal"

    def test_an_unknown_selfie_subject_kind_is_treated_as_anonymous(self) -> None:
        """A face is never attributed to an account kind the worker cannot identify."""
        logger, sink = _logger()

        document = SelfieDoc.model_validate(
            selfie_fields(subject={"kind": "workspace", "userId": USER_ID}),
            context={"logger": logger},
        )

        assert document.subject.kind.value == "anonymous"
        warning = _single_warning(sink)
        assert warning["field"] == "subject.kind"
        assert warning["unknownValue"] == "workspace"
        assert warning["fallback"] == "anonymous"

    def test_an_unknown_profile_subject_kind_is_treated_as_anonymous(self) -> None:
        """The profile's subject is the same closed set as the selfie's."""
        logger, sink = _logger()

        document = AttendeeEventProfileDoc.model_validate(
            profile_fields(subject={"kind": "workspace", "userId": USER_ID}),
            context={"logger": logger},
        )

        assert document.subject.kind.value == "anonymous"
        warning = _single_warning(sink)
        assert warning["field"] == "subject.kind"
        assert warning["unknownValue"] == "workspace"
        assert warning["fallback"] == "anonymous"

    def test_an_unknown_media_asset_kind_falls_back_to_unknown(self) -> None:
        """``kind`` selects the retention rule, so an unreadable one matches no rule."""
        logger, sink = _logger()

        document = MediaAssetDoc.model_validate(
            media_asset_fields(kind="event_video"), context={"logger": logger}
        )

        assert document.kind.value == "unknown"
        warning = _single_warning(sink)
        assert warning["field"] == "kind"
        assert warning["unknownValue"] == "event_video"
        assert warning["fallback"] == "unknown"

    def test_an_unknown_face_model_role_falls_back_to_unknown(self) -> None:
        """``role`` selects which sub-model loads; an unreadable role loads none."""
        logger, sink = _logger()

        document = FaceModelDoc.model_validate(
            face_model_fields(role="landmark3d_v2"), context={"logger": logger}
        )

        assert document.role.value == "unknown"
        warning = _single_warning(sink)
        assert warning["field"] == "role"
        assert warning["unknownValue"] == "landmark3d_v2"
        assert warning["fallback"] == "unknown"

    def test_an_unknown_face_model_similarity_falls_back_to_unknown(self) -> None:
        """Guessing the similarity function would silently mis-rank every match."""
        logger, sink = _logger()

        document = FaceModelDoc.model_validate(
            face_model_fields(similarity="hamming"), context={"logger": logger}
        )

        assert document.similarity.value == "unknown"
        warning = _single_warning(sink)
        assert warning["field"] == "similarity"
        assert warning["unknownValue"] == "hamming"
        assert warning["fallback"] == "unknown"

    def test_an_unknown_face_model_status_is_treated_as_retired(self) -> None:
        """Fail closed: a model whose status cannot be read is never served."""
        logger, sink = _logger()

        document = FaceModelDoc.model_validate(
            face_model_fields(status="evaluating"), context={"logger": logger}
        )

        assert document.status.value == "retired"
        warning = _single_warning(sink)
        assert warning["field"] == "status"
        assert warning["unknownValue"] == "evaluating"
        assert warning["fallback"] == "retired"

    def test_two_unknown_values_log_one_warning_each(self) -> None:
        """The line is per occurrence and names its own field, so a typo stays traceable."""
        logger, sink = _logger()

        EventImageDoc.model_validate(
            event_image_fields(
                visibility="embargoed",
                processing=processing_fields(status="quantum_processing"),
            ),
            context={"logger": logger},
        )

        warnings = _records(sink)
        assert len(warnings) == 2
        assert {record["field"] for record in warnings} == {"processing.status", "visibility"}

    def test_a_known_value_logs_nothing(self) -> None:
        """The warn is for a genuine drift, not a per-item tax on every batch."""
        logger, sink = _logger()

        EventImageDoc.model_validate(event_image_fields(), context={"logger": logger})

        assert sink.records == []

    def test_a_read_without_a_logger_still_falls_back(self) -> None:
        """A caller that binds no logger loses the warning, never the batch."""
        document = EventImageDoc.model_validate(
            event_image_fields(processing=processing_fields(status="quantum_processing"))
        )

        assert document.processing.status is ProcessingStatus.unknown

    def test_an_unknown_enum_on_write_is_a_validation_error(self) -> None:
        """A write model never guesses: the worker's own report is shape-exact."""
        with pytest.raises(ValidationError) as refusal:
            ReportRequest.model_validate(
                report_fields(items=[event_image_report_fields(outcome="partially_done")])
            )

        assert "outcome" in refused_fields(refusal.value)


#: A document id in the canonical 24 lowercase hex (``contracts.ids.ObjectIdHex``).
DOCUMENT_ID = "6706dd000000000000000005"

#: A value that is not an object id, so the annotated type must refuse it.
NOT_AN_OBJECT_ID = "not-an-object-id"

#: The object-id spelling, so a generated id is held to the contract too.
OBJID_HEX = re.compile(r"[0-9a-f]{24}")

#: One builder per model, so a pin reads the model and the factory that must feed it.
ModelBuilder = Callable[..., BaseModel]

#: The three collections the worker writes to **by document identity** (conventions §1.2).
IDENTITY_ADDRESSED: tuple[tuple[type[BaseModel], ModelBuilder], ...] = (
    (EventImageDoc, build_event_image),
    (SelfieDoc, build_selfie),
    (AttendeeEventProfileDoc, build_attendee_event_profile),
)

IDENTITY_ADDRESSED_IDS = ["event-image", "selfie", "attendee-profile"]

#: The models addressed by a business key or a fixed singleton; they keep no ``id``.
KEY_ADDRESSED: tuple[tuple[type[BaseModel], ModelBuilder], ...] = (
    (MediaAssetDoc, build_media_asset),
    (FaceModelDoc, build_face_model),
    (PlatformSettingsDoc, build_platform_settings),
)

KEY_ADDRESSED_IDS = ["media-asset", "face-model", "platform-settings"]


class _IdentityDocument(Protocol):
    """The one field these pins read from a read model that exposes its own ``_id``."""

    id: str


def _error_paths(refusal: ValidationError) -> list[tuple[object, ...]]:
    """Return the field path each pydantic refusal names.

    Args:
        refusal: The captured validation error.

    Returns:
        The full path of every failure, e.g. ``("id",)``.

    """
    return [tuple(error["loc"]) for error in refusal.errors()]


class TestDocumentIdentity:
    """U25 — the identity-addressed read models expose the ``_id`` the worker writes to.

    Conventions §1.2 names the documents the worker writes into **by document
    identity**: the claim/lease update targets an ``eventImages`` ``_id``, the same
    holds for ``selfies``, and the ``match_incremental`` arm targets an
    ``attendeeEventProfiles`` ``_id`` (schema §15.3, §16.3, §16.4). Without the id on
    the read model none of those writes can be expressed.

    The field is spelled ``id``, with no ``_id`` alias: ``id`` is already this
    package's spelling for a document identifier — the envelope's ``id`` slot
    (`docs/API Contract.md` §10.4) and the report item's ``id``. The seam that
    hex-encodes a BSON ``ObjectId`` into these JSON-shaped read models is not owned
    by this lane, and nothing about it is pinned here.

    ``MediaAssetDoc``, ``FaceModelDoc`` and ``PlatformSettingsDoc`` are addressed by
    a business key or are a singleton, so their no-``id`` rows are characterization
    pins: they pass on the code they bound, and a refactor that adds the field
    reddens them.
    """

    @pytest.mark.parametrize(("model", "builder"), IDENTITY_ADDRESSED, ids=IDENTITY_ADDRESSED_IDS)
    def test_the_document_carries_a_required_id_in_24_hex(
        self, model: type[BaseModel], builder: ModelBuilder
    ) -> None:
        """The id is the document's identity, so it is present and already validated."""
        assert "id" in model.model_fields, (
            f"{model.__name__} must expose the document `_id` the worker writes to; the field is "
            "spelled `id`, with no `_id` alias (conventions §1.2, schema §15.3/§16.3/§16.4)"
        )

        document = cast("_IdentityDocument", builder(id=DOCUMENT_ID))

        assert document.id == DOCUMENT_ID
        assert OBJID_HEX.fullmatch(document.id), document.id

    @pytest.mark.parametrize(("model", "builder"), IDENTITY_ADDRESSED, ids=IDENTITY_ADDRESSED_IDS)
    def test_a_document_written_without_an_id_is_refused(
        self, model: type[BaseModel], builder: ModelBuilder
    ) -> None:
        """A row the worker cannot address by identity is a row it cannot process."""
        assert "id" in model.model_fields, (
            f"{model.__name__} must expose `id`: an absent one is a missing-field refusal, "
            "not an optional None"
        )

        mapping = builder(id=DOCUMENT_ID).model_dump(by_alias=False)
        del mapping["id"]

        with pytest.raises(ValidationError) as refusals:
            model.model_validate(mapping)

        assert (("id",), "missing") in [
            (error["loc"], error["type"]) for error in refusals.value.errors()
        ], refusals.value

    @pytest.mark.parametrize(("model", "builder"), IDENTITY_ADDRESSED, ids=IDENTITY_ADDRESSED_IDS)
    def test_a_non_hex_id_is_refused(self, model: type[BaseModel], builder: ModelBuilder) -> None:
        """The spelling is the contract's, so a drifted id never reaches a filter."""
        with pytest.raises(ValidationError) as refusals:
            builder(id=NOT_AN_OBJECT_ID)

        assert ("id",) in _error_paths(refusals.value), (
            f"{model.__name__} must refuse an id that is not 24 lowercase hex"
        )

    @pytest.mark.parametrize(("model", "builder"), IDENTITY_ADDRESSED, ids=IDENTITY_ADDRESSED_IDS)
    def test_the_id_is_dumped_under_the_schema_spelling(
        self, model: type[BaseModel], builder: ModelBuilder
    ) -> None:
        """The read model dumps ``id``; an ``_id`` alias would invent a second spelling."""
        dumped = builder(id=DOCUMENT_ID).model_dump(by_alias=True)

        assert "id" in dumped, (
            f"{model.__name__}.model_dump() must carry the document id as `id`, with no `_id` alias"
        )
        assert dumped["id"] == DOCUMENT_ID
        assert "_id" not in dumped, "the seam that hex-encodes a BSON ObjectId is not owned here"

    @pytest.mark.parametrize(("model", "builder"), KEY_ADDRESSED, ids=KEY_ADDRESSED_IDS)
    def test_a_key_addressed_model_carries_no_id(
        self, model: type[BaseModel], builder: ModelBuilder
    ) -> None:
        """An asset is looked up by ``assetId`` and a model by ``modelKey``; neither needs an id."""
        assert "id" not in model.model_fields, (
            f"{model.__name__} is addressed by a business key or is a singleton, so it must not "
            "gain an `id`"
        )

        mapping = builder().model_dump(by_alias=False)
        mapping["id"] = DOCUMENT_ID

        assert "id" not in model.model_validate(mapping).model_dump()
