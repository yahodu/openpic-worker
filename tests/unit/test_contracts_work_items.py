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
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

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
