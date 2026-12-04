"""The work-item read models: lenient on new fields, loud on unknown enums.

Contract: `docs/CONVENTIONS.md` §4 (read models are forward-compatible; an
unknown enum falls back to a documented safe default and logs
``warn contract.unknown_enum``) and the schema's §15.3, §16.1, §16.3, §16.4,
§17.2, §18.2 and §20.4. The worker reads these documents; it writes results only
through the report route, so every model here is a read model and no module
indexes into a raw mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from pydantic import ValidationInfo, field_validator

from openpic_worker.contracts._base import ReadModel
from openpic_worker.contracts.envelope import Priority
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.ids import ObjectIdHex, Sha256Hex, SpaceKey, UtcDateTime
from openpic_worker.logging.port import Logger

__all__ = [
    "AttendeeEventProfileDoc",
    "EventImageDoc",
    "FaceModelDoc",
    "FaceModelRole",
    "FaceModelStatus",
    "MediaAssetDoc",
    "MediaAssetStatus",
    "MediaKind",
    "ModelKeys",
    "ModelSource",
    "PlatformSettingsDoc",
    "ProcessingState",
    "ProcessingStatus",
    "ProfileStatus",
    "SelfieDoc",
    "SimilarityFunction",
    "Subject",
    "SubjectKind",
    "Visibility",
]


def _lenient_enum[EnumT: StrEnum](
    enum_type: type[EnumT],
    value: object,
    *,
    fallback: EnumT,
    field_name: str,
    info: ValidationInfo,
) -> EnumT:
    """Return the enum member, or the documented default when the value is unknown.

    Args:
        enum_type: The closed enum the document field is declared with.
        value: The raw value the document holds, which is untrusted.
        fallback: The documented safe default for this field.
        field_name: The field path to name in the warning, e.g. ``processing.status``.
        info: The validation context, which may carry a ``logger``.

    Returns:
        The matching member, or ``fallback`` after one ``contract.unknown_enum`` warning.

    """
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError:
            pass
    context = info.context
    if isinstance(context, Mapping):
        logger = context.get("logger")
        if isinstance(logger, Logger):
            logger.log(
                "warn",
                "contract.unknown_enum",
                field=field_name,
                unknownValue=value,
                fallback=fallback.value,
            )
    return fallback


class ProcessingStatus(StrEnum):
    """The durable job states of the ``processing`` sub-document (schema §18.2)."""

    queued = "queued"
    processing = "processing"
    done = "done"
    failed = "failed"
    skipped = "skipped"
    unknown = "unknown"


class ProfileStatus(StrEnum):
    """The attendee's participation states (schema §15.3)."""

    selfie_pending = "selfie_pending"
    processing = "processing"
    ready = "ready"
    no_match = "no_match"
    failed = "failed"
    withdrawn = "withdrawn"
    unknown = "unknown"


class Visibility(StrEnum):
    """The organizer's visibility switch on an event image (schema §16.3)."""

    visible = "visible"
    hidden = "hidden"


class MediaKind(StrEnum):
    """The media lifecycle classes (schema §16.1)."""

    event_image = "event_image"
    selfie = "selfie"
    event_logo = "event_logo"
    watermark = "watermark"
    export = "export"
    unknown = "unknown"


class MediaAssetStatus(StrEnum):
    """The content-addressed asset states (schema §16.1)."""

    uploading = "uploading"
    stored = "stored"
    derivatives_ready = "derivatives_ready"
    quarantined = "quarantined"
    purged = "purged"
    unknown = "unknown"


class SubjectKind(StrEnum):
    """Whether an attendee is identified or anonymous (schema §10.3)."""

    user = "user"
    anonymous = "anonymous"


class FaceModelRole(StrEnum):
    """The swappable sub-model roles (schema §17.2)."""

    detection = "detection"
    landmark2d = "landmark2d"
    landmark3d = "landmark3d"
    attribute = "attribute"
    recognition = "recognition"
    unknown = "unknown"


class SimilarityFunction(StrEnum):
    """The vector-index similarity functions (schema §17.2)."""

    dot_product = "dotProduct"
    unknown = "unknown"


class FaceModelStatus(StrEnum):
    """The face model lifecycle states (schema §17.2)."""

    active = "active"
    shadow = "shadow"
    retired = "retired"


class ModelKeys(ReadModel):
    """The detection and recognition model pair recorded for reproducibility (schema §18.2)."""

    detection: str
    recognition: str


class Subject(ReadModel):
    """The subject pointer of a selfie or a profile (schema §15.3 and §16.4)."""

    kind: SubjectKind
    user_id: ObjectIdHex | None = None
    attendee_session_id: ObjectIdHex | None = None

    @field_validator("kind", mode="before")
    @classmethod
    def _an_unknown_kind_is_anonymous(cls, value: object, info: ValidationInfo) -> SubjectKind:
        """Never attribute a face to an account kind the worker cannot identify.

        Args:
            value: The raw ``kind`` value.
            info: The validation context.

        Returns:
            The member, or ``anonymous`` with one warning.

        """
        return _lenient_enum(
            SubjectKind,
            value,
            fallback=SubjectKind.anonymous,
            field_name="subject.kind",
            info=info,
        )


class QueueRef(ReadModel):
    """The only place a broker identifier appears on a work item (schema §18.2)."""

    queue_key: str
    provider: str
    message_id: str


class LastError(ReadModel):
    """The last failure recorded on a work item (schema §18.2)."""

    code: ErrorCode
    message: str
    at: UtcDateTime
    retryable: bool

    @field_validator("code", mode="before")
    @classmethod
    def _an_unknown_code_is_internal(cls, value: object, info: ValidationInfo) -> ErrorCode:
        """Read a code appended to the taxonomy after this worker shipped.

        Args:
            value: The raw ``code`` value.
            info: The validation context.

        Returns:
            The member, or the retryable ``internal_error`` with one warning.

        """
        return _lenient_enum(
            ErrorCode,
            value,
            fallback=ErrorCode.internal_error,
            field_name="processing.lastError.code",
            info=info,
        )


class ProcessingState(ReadModel):
    """The durable job state shared by both work kinds (schema §18.2).

    This is a read model, so a field the control plane adds is ignored; it is
    the only place read and write models differ.
    """

    status: ProcessingStatus
    priority: Priority
    attempts: int
    max_attempts: int
    lease_expires_at: UtcDateTime | None = None
    worker_id: str | None = None
    queued_at: UtcDateTime | None = None
    started_at: UtcDateTime | None = None
    finished_at: UtcDateTime | None = None
    duration_ms: int | None = None
    last_error: LastError | None = None
    queue_ref: QueueRef | None = None
    model_keys: ModelKeys | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _an_unknown_status_is_unknown(cls, value: object, info: ValidationInfo) -> ProcessingStatus:
        """Never guess a pipeline state the worker cannot read.

        Args:
            value: The raw ``status`` value.
            info: The validation context.

        Returns:
            The member, or ``unknown`` with one warning.

        """
        return _lenient_enum(
            ProcessingStatus,
            value,
            fallback=ProcessingStatus.unknown,
            field_name="processing.status",
            info=info,
        )

    @field_validator("priority", mode="before")
    @classmethod
    def _an_unknown_priority_is_normal(cls, value: object, info: ValidationInfo) -> Priority:
        """Never promote work above the selfie queue on an unreadable priority.

        Args:
            value: The raw ``priority`` value.
            info: The validation context.

        Returns:
            The member, or ``normal`` with one warning.

        """
        return _lenient_enum(
            Priority,
            value,
            fallback=Priority.normal,
            field_name="processing.priority",
            info=info,
        )


class EventImageDoc(ReadModel):
    """An ``eventImages`` document as the worker reads it (schema §16.3).

    This is a read model: the worker reads the stored document and reports its
    result; an unknown field is ignored, so it is the only difference from a
    write twin, and a v1 field cannot crash a batch. The document keeps its
    ``_id`` as ``id`` (no ``_id`` alias); the seam that hex-encodes a BSON
    ``ObjectId`` into this JSON-shaped model is not owned by this lane.
    """

    id: ObjectIdHex
    tenant_id: ObjectIdHex
    event_id: ObjectIdHex
    asset_id: ObjectIdHex
    uploaded_by_user_id: ObjectIdHex | None = None
    sequence: int
    processing: ProcessingState
    face_count: int
    visibility: Visibility
    created_at: UtcDateTime
    deleted_at: UtcDateTime | None = None

    @field_validator("visibility", mode="before")
    @classmethod
    def _an_unknown_visibility_is_hidden(cls, value: object, info: ValidationInfo) -> Visibility:
        """Fail closed: a state the worker cannot read never makes an image public.

        Args:
            value: The raw ``visibility`` value.
            info: The validation context.

        Returns:
            The member, or ``hidden`` with one warning.

        """
        return _lenient_enum(
            Visibility,
            value,
            fallback=Visibility.hidden,
            field_name="visibility",
            info=info,
        )


class SelfieQuality(ReadModel):
    """The stored quality verdict of a selfie (schema §16.4)."""

    face_count: int
    accepted: bool


class SelfieDoc(ReadModel):
    """A ``selfies`` document as the worker reads it (schema §16.4).

    This is a read model: the worker reads the stored document and reports its
    result; an unknown field is ignored, so it is the only difference from a
    write twin, and a v1 field cannot crash a batch. The document keeps its
    ``_id`` as ``id`` (no ``_id`` alias); the seam that hex-encodes a BSON
    ``ObjectId`` into this JSON-shaped model is not owned by this lane.
    """

    id: ObjectIdHex
    tenant_id: ObjectIdHex
    event_id: ObjectIdHex
    subject: Subject
    profile_id: ObjectIdHex
    asset_id: ObjectIdHex
    quality: SelfieQuality
    processing: ProcessingState
    space_key: SpaceKey
    is_active: bool
    created_at: UtcDateTime


class AttendeeEventProfileDoc(ReadModel):
    """An ``attendeeEventProfiles`` document as the worker reads it (schema §15.3).

    This is a read model: the worker reads the stored document and reports its
    result; an unknown field is ignored, so it is the only difference from a
    write twin, and a v1 field cannot crash a batch. The document keeps its
    ``_id`` as ``id`` (no ``_id`` alias); the seam that hex-encodes a BSON
    ``ObjectId`` into this JSON-shaped model is not owned by this lane.
    """

    id: ObjectIdHex
    tenant_id: ObjectIdHex
    event_id: ObjectIdHex
    subject: Subject
    status: ProfileStatus
    active_selfie_id: ObjectIdHex | None = None
    match_count: int
    last_match_run_at: UtcDateTime | None = None
    first_match_notified_at: UtcDateTime | None = None
    claimed_at: UtcDateTime | None = None
    created_at: UtcDateTime
    updated_at: UtcDateTime

    @field_validator("status", mode="before")
    @classmethod
    def _an_unknown_status_is_unknown(cls, value: object, info: ValidationInfo) -> ProfileStatus:
        """Never guess the attendee's state the worker cannot read.

        Args:
            value: The raw ``status`` value.
            info: The validation context.

        Returns:
            The member, or ``unknown`` with one warning.

        """
        return _lenient_enum(
            ProfileStatus,
            value,
            fallback=ProfileStatus.unknown,
            field_name="status",
            info=info,
        )


class StoredObject(ReadModel):
    """The storage coordinates of a media asset (schema §16.1)."""

    object_key: str
    bytes: int
    content_type: str


class MediaAssetDoc(ReadModel):
    """A ``mediaAssets`` document as the worker reads it (schema §16.1).

    This is a read model: the worker reads the stored document and reports its
    result; an unknown field is ignored, so it is the only difference from a
    write twin, and a v1 field cannot crash a batch.
    """

    tenant_id: ObjectIdHex
    content_hash: Sha256Hex
    kind: MediaKind
    storage: StoredObject
    status: MediaAssetStatus
    ref_count: int
    created_at: UtcDateTime

    @field_validator("status", mode="before")
    @classmethod
    def _an_unknown_status_is_unknown(cls, value: object, info: ValidationInfo) -> MediaAssetStatus:
        """Never guess an asset lifecycle state the worker cannot read.

        Args:
            value: The raw ``status`` value.
            info: The validation context.

        Returns:
            The member, or ``unknown`` with one warning.

        """
        return _lenient_enum(
            MediaAssetStatus,
            value,
            fallback=MediaAssetStatus.unknown,
            field_name="status",
            info=info,
        )

    @field_validator("kind", mode="before")
    @classmethod
    def _an_unknown_kind_is_unknown(cls, value: object, info: ValidationInfo) -> MediaKind:
        """Never guess a retention rule the worker cannot read.

        Args:
            value: The raw ``kind`` value.
            info: The validation context.

        Returns:
            The member, or ``unknown`` with one warning.

        """
        return _lenient_enum(
            MediaKind,
            value,
            fallback=MediaKind.unknown,
            field_name="kind",
            info=info,
        )


class Thresholds(ReadModel):
    """The per-model similarity thresholds (schema §17.2)."""

    match: float
    strong_match: float
    review_floor: float


class ModelSource(ReadModel):
    """The provenance of a face model's artifacts (schema §17.2, ADR-0017 §1).

    ``repo`` is the pack the artifacts come from and it selects the preprocessing
    (ADR-0017 §2); ``revision`` is provenance only and never a selector (§3).
    """

    repo: str
    revision: str | None = None


class FaceModelDoc(ReadModel):
    """A ``faceModels`` document as the worker reads it (schema §17.2).

    This is a read model: the worker reads the stored document and reports its
    result; an unknown field is ignored, so it is the only difference from a
    write twin, and a v1 field cannot crash a batch.
    """

    model_key: str
    role: FaceModelRole
    space_key: SpaceKey
    vector_path: str
    dimensions: int
    similarity: SimilarityFunction
    vector_index_name: str
    thresholds: Thresholds
    status: FaceModelStatus
    activated_at: UtcDateTime | None = None
    retired_at: UtcDateTime | None = None
    source: ModelSource | None = None

    @field_validator("role", mode="before")
    @classmethod
    def _an_unknown_role_is_unknown(cls, value: object, info: ValidationInfo) -> FaceModelRole:
        """Never load a sub-model under a role the worker cannot read.

        Args:
            value: The raw ``role`` value.
            info: The validation context.

        Returns:
            The member, or ``unknown`` with one warning.

        """
        return _lenient_enum(
            FaceModelRole,
            value,
            fallback=FaceModelRole.unknown,
            field_name="role",
            info=info,
        )

    @field_validator("similarity", mode="before")
    @classmethod
    def _an_unknown_similarity_is_unknown(
        cls, value: object, info: ValidationInfo
    ) -> SimilarityFunction:
        """Never query under a similarity function the worker cannot read.

        Args:
            value: The raw ``similarity`` value.
            info: The validation context.

        Returns:
            The member, or ``unknown`` with one warning.

        """
        return _lenient_enum(
            SimilarityFunction,
            value,
            fallback=SimilarityFunction.unknown,
            field_name="similarity",
            info=info,
        )

    @field_validator("status", mode="before")
    @classmethod
    def _an_unknown_status_is_retired(cls, value: object, info: ValidationInfo) -> FaceModelStatus:
        """Fail closed: a model whose status cannot be read is never served.

        Args:
            value: The raw ``status`` value.
            info: The validation context.

        Returns:
            The member, or ``retired`` with one warning.

        """
        return _lenient_enum(
            FaceModelStatus,
            value,
            fallback=FaceModelStatus.retired,
            field_name="status",
            info=info,
        )


class FaceSettings(ReadModel):
    """The face-matching tunables of the platform singleton (schema §20.4)."""

    active_space_key: SpaceKey
    match_limit: int
    min_det_score: float
    exact_search: bool


class PipelineSettings(ReadModel):
    """The pipeline tunables of the platform singleton (schema §20.4)."""

    lease_minutes: int
    max_attempts: int
    sweep_interval_seconds: int


class PlatformSettingsDoc(ReadModel):
    """The ``platformSettings`` singleton as the worker reads it (schema §20.4).

    This is a read model: the worker reads the stored document and reports its
    result; an unknown field is ignored, so it is the only difference from a
    write twin, and a v1 field cannot crash a batch.
    """

    face: FaceSettings
    pipeline: PipelineSettings
    updated_at: UtcDateTime
