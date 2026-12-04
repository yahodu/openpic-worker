"""Factories for the work-item read models (schema §15.3, §16, §17.2, §18.2, §20.4).

One factory per document and per nested sub-document. A document factory takes its
scope from a related factory where a caller has one, so a pipeline case can be
built without a hand-written graph: ``build_selfie(profile=...)`` copies the
profile's tenant, event and subject, and ``build_event_image(envelope=...)``
copies the envelope's scope.

``build_processing_state`` clamps the attempt count to the budget after the
overrides are applied: a fixture must not be able to build the impossible
``attempts > maxAttempts`` row the scheduler would never write, so that one
override deliberately loses to the schema.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.contracts.work_items import (
    AttendeeEventProfileDoc,
    EventImageDoc,
    FaceModelDoc,
    FaceSettings,
    LastError,
    MediaAssetDoc,
    ModelKeys,
    PipelineSettings,
    PlatformSettingsDoc,
    ProcessingState,
    ProcessingStatus,
    QueueRef,
    SelfieDoc,
    SelfieQuality,
    StoredObject,
    Subject,
    Thresholds,
)
from polyfactory.factories.pydantic_factory import ModelFactory

from ._common import (
    DEFAULT_SEED,
    absent,
    build,
    instant,
    object_id,
    provide,
    sha256,
    space_key,
)

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope


#: The attempt budget a generated processing state starts from; the clamp test
#: overrides ``max_attempts`` explicitly.
_ATTEMPT_BUDGET = 3

#: The module and the name ADR-0017 §1 adds to the read model: ``FaceModelDoc.source``
#: carries ``{ repo, revision }``, and that record is a boundary of its own.
MODEL_SOURCE_MODULE = "openpic_worker.contracts.work_items"
MODEL_SOURCE_NAME = "ModelSource"


class ModelKeysFactory(ModelFactory[ModelKeys]):
    """A generated detection and recognition model pair (schema §18.2)."""

    __model__ = ModelKeys


class SubjectFactory(ModelFactory[Subject]):
    """A generated subject pointer; an anonymous subject carries no account ids."""

    __model__ = Subject


class QueueRefFactory(ModelFactory[QueueRef]):
    """A generated broker reference; the only place a message id appears (schema §18.2)."""

    __model__ = QueueRef


class LastErrorFactory(ModelFactory[LastError]):
    """A generated last-error record; its instant is the fixture instant (schema §18.2)."""

    __model__ = LastError


class ProcessingStateFactory(ModelFactory[ProcessingState]):
    """A generated durable job state, defaulting to queued with no lease (§18.2)."""

    __model__ = ProcessingState


class EventImageDocFactory(ModelFactory[EventImageDoc]):
    """A generated ``eventImages`` document (schema §16.3)."""

    __model__ = EventImageDoc


class SelfieQualityFactory(ModelFactory[SelfieQuality]):
    """A generated stored quality verdict, a count and a boolean (schema §16.4)."""

    __model__ = SelfieQuality


class SelfieDocFactory(ModelFactory[SelfieDoc]):
    """A generated ``selfies`` document (schema §16.4)."""

    __model__ = SelfieDoc


class AttendeeEventProfileDocFactory(ModelFactory[AttendeeEventProfileDoc]):
    """A generated ``attendeeEventProfiles`` document (schema §15.3)."""

    __model__ = AttendeeEventProfileDoc


class StoredObjectFactory(ModelFactory[StoredObject]):
    """A generated storage coordinate triple (schema §16.1)."""

    __model__ = StoredObject


class MediaAssetDocFactory(ModelFactory[MediaAssetDoc]):
    """A generated ``mediaAssets`` document (schema §16.1)."""

    __model__ = MediaAssetDoc


class ThresholdsFactory(ModelFactory[Thresholds]):
    """A generated threshold triple for one face model (schema §17.2)."""

    __model__ = Thresholds


class FaceModelDocFactory(ModelFactory[FaceModelDoc]):
    """A generated ``faceModels`` document (schema §17.2)."""

    __model__ = FaceModelDoc


class FaceSettingsFactory(ModelFactory[FaceSettings]):
    """A generated face-matching tunable block (schema §20.4)."""

    __model__ = FaceSettings


class PipelineSettingsFactory(ModelFactory[PipelineSettings]):
    """A generated pipeline tunable block (schema §20.4)."""

    __model__ = PipelineSettings


class PlatformSettingsDocFactory(ModelFactory[PlatformSettingsDoc]):
    """A generated ``platformSettings`` singleton (schema §20.4)."""

    __model__ = PlatformSettingsDoc


def _queued(_factory: type[ModelFactory[ProcessingState]]) -> ProcessingStatus:
    """Return ``queued``, the state a freshly enqueued row carries (schema §18.2).

    Args:
        _factory: Unused; the signature matches every other provider.

    Returns:
        ``queued``.

    """
    return ProcessingStatus.queued


def _attempts(factory: type[ModelFactory[ProcessingState]]) -> int:
    """Return an attempt count inside the generated budget.

    Args:
        factory: The factory whose seeded stream picks the count.

    Returns:
        A count in ``range(0, 4)``.

    """
    return factory.__random__.randrange(_ATTEMPT_BUDGET + 1)


def _attempt_budget(_factory: type[ModelFactory[ProcessingState]]) -> int:
    """Return the attempt budget a generated state starts from.

    Args:
        _factory: Unused; the signature matches every other provider.

    Returns:
        ``_ATTEMPT_BUDGET``.

    """
    return _ATTEMPT_BUDGET


def _processing_state(factory: type[ModelFactory[EventImageDoc]]) -> ProcessingState:
    """Return a processing sub-document drawn from the seeded stream.

    Args:
        factory: The factory whose seeded stream picks the nested seed.

    Returns:
        A validated processing state.

    """
    return build_processing_state(seed=factory.__random__.randrange(1 << 30))


def _subject(factory: type[ModelFactory[SelfieDoc]]) -> Subject:
    """Return a subject pointer drawn from the seeded stream.

    Args:
        factory: The factory whose seeded stream picks the nested seed.

    Returns:
        A validated subject.

    """
    return build_subject(seed=factory.__random__.randrange(1 << 30))


def _face_settings(factory: type[ModelFactory[PlatformSettingsDoc]]) -> FaceSettings:
    """Return a face tunable block drawn from the seeded stream.

    Args:
        factory: The factory whose seeded stream picks the nested seed.

    Returns:
        A validated face-settings block.

    """
    return build_face_settings(seed=factory.__random__.randrange(1 << 30))


provide(
    SubjectFactory,
    user_id=absent,
    attendee_session_id=absent,
)
provide(
    LastErrorFactory,
    at=instant,
)
provide(
    ProcessingStateFactory,
    status=_queued,
    attempts=_attempts,
    max_attempts=_attempt_budget,
    lease_expires_at=absent,
    worker_id=absent,
    queued_at=absent,
    started_at=absent,
    finished_at=absent,
    last_error=absent,
)
provide(
    EventImageDocFactory,
    id=object_id,
    tenant_id=object_id,
    event_id=object_id,
    asset_id=object_id,
    uploaded_by_user_id=absent,
    processing=_processing_state,
    created_at=instant,
    deleted_at=absent,
)
provide(
    SelfieDocFactory,
    id=object_id,
    tenant_id=object_id,
    event_id=object_id,
    profile_id=object_id,
    asset_id=object_id,
    subject=_subject,
    processing=_processing_state,
    space_key=space_key,
    created_at=instant,
)
provide(
    AttendeeEventProfileDocFactory,
    id=object_id,
    tenant_id=object_id,
    event_id=object_id,
    subject=_subject,
    active_selfie_id=absent,
    last_match_run_at=absent,
    first_match_notified_at=absent,
    claimed_at=absent,
    created_at=instant,
    updated_at=instant,
)
provide(
    MediaAssetDocFactory,
    tenant_id=object_id,
    content_hash=sha256,
    created_at=instant,
)
provide(
    FaceModelDocFactory,
    space_key=space_key,
    activated_at=absent,
    retired_at=absent,
)
provide(
    FaceSettingsFactory,
    active_space_key=space_key,
)
provide(
    PlatformSettingsDocFactory,
    face=_face_settings,
    updated_at=instant,
)


def build_model_keys(*, seed: int = DEFAULT_SEED, **overrides: object) -> ModelKeys:
    """Build a validated ``ModelKeys``, mirroring schema §18.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated model pair.

    """
    return build(ModelKeysFactory, seed=seed, **overrides)


def build_subject(*, seed: int = DEFAULT_SEED, **overrides: object) -> Subject:
    """Build a validated ``Subject``, mirroring schema §15.3.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated subject.

    """
    return build(SubjectFactory, seed=seed, **overrides)


def build_queue_ref(*, seed: int = DEFAULT_SEED, **overrides: object) -> QueueRef:
    """Build a validated ``QueueRef``, mirroring schema §18.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated broker reference.

    """
    return build(QueueRefFactory, seed=seed, **overrides)


def build_last_error(*, seed: int = DEFAULT_SEED, **overrides: object) -> LastError:
    """Build a validated ``LastError``, mirroring schema §18.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated error record.

    """
    return build(LastErrorFactory, seed=seed, **overrides)


def build_processing_state(*, seed: int = DEFAULT_SEED, **overrides: object) -> ProcessingState:
    """Build a validated ``ProcessingState``, mirroring schema §18.2.

    Defaults to ``queued`` with no lease and no worker, which is the row a claim
    test needs. The attempt count is clamped to ``max_attempts`` after the
    overrides are applied: a fixture cannot build an impossible row, so an
    ``attempts`` override above the budget loses to the schema on purpose.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated state, with ``attempts <= max_attempts``.

    """
    state = build(ProcessingStateFactory, seed=seed, **overrides)
    if state.attempts > state.max_attempts:
        return state.model_copy(update={"attempts": state.max_attempts})
    return state


def build_event_image(
    *,
    seed: int = DEFAULT_SEED,
    envelope: QueueEnvelope | None = None,
    **overrides: object,
) -> EventImageDoc:
    """Build a validated ``EventImageDoc``, mirroring schema §16.3.

    An envelope given here supplies the document's identity and scope; only an
    ``event_image`` envelope names an ``eventImages`` document, so another kind
    is refused.

    Args:
        seed: The generation seed.
        envelope: The message that points at the document, if the caller has one.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated document.

    Raises:
        ValueError: When the envelope is not an ``event_image`` envelope.

    """
    if envelope is not None:
        if envelope.kind is not QueueKind.event_image:
            message = (
                f"an eventImages document is pointed at by an event_image envelope, "
                f"not {envelope.kind.value!r}"
            )
            raise ValueError(message)
        overrides.setdefault("id", envelope.id)
        overrides.setdefault("tenant_id", envelope.tenant_id)
        overrides.setdefault("event_id", envelope.event_id)
    return build(EventImageDocFactory, seed=seed, **overrides)


def build_selfie_quality(*, seed: int = DEFAULT_SEED, **overrides: object) -> SelfieQuality:
    """Build a validated ``SelfieQuality``, mirroring schema §16.4.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated verdict.

    """
    return build(SelfieQualityFactory, seed=seed, **overrides)


def build_selfie(
    *,
    seed: int = DEFAULT_SEED,
    profile: AttendeeEventProfileDoc | None = None,
    **overrides: object,
) -> SelfieDoc:
    """Build a validated ``SelfieDoc``, mirroring schema §16.4.

    A profile given here supplies the scope the selfie belongs to — tenant, event,
    subject and the profile id the match query joins on — so a caller never
    hand-builds a graph of related documents.

    Args:
        seed: The generation seed.
        profile: The attendee's profile document, if the caller has one.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated document.

    """
    if profile is not None:
        overrides.setdefault("tenant_id", profile.tenant_id)
        overrides.setdefault("event_id", profile.event_id)
        overrides.setdefault("subject", profile.subject)
        overrides.setdefault("profile_id", profile.id)
    return build(SelfieDocFactory, seed=seed, **overrides)


def build_attendee_event_profile(
    *, seed: int = DEFAULT_SEED, **overrides: object
) -> AttendeeEventProfileDoc:
    """Build a validated ``AttendeeEventProfileDoc``, mirroring schema §15.3.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated document.

    """
    return build(AttendeeEventProfileDocFactory, seed=seed, **overrides)


def build_stored_object(*, seed: int = DEFAULT_SEED, **overrides: object) -> StoredObject:
    """Build a validated ``StoredObject``, mirroring schema §16.1.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated storage coordinates.

    """
    return build(StoredObjectFactory, seed=seed, **overrides)


def build_media_asset(*, seed: int = DEFAULT_SEED, **overrides: object) -> MediaAssetDoc:
    """Build a validated ``MediaAssetDoc``, mirroring schema §16.1.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated document.

    """
    return build(MediaAssetDocFactory, seed=seed, **overrides)


def build_thresholds(*, seed: int = DEFAULT_SEED, **overrides: object) -> Thresholds:
    """Build a validated ``Thresholds``, mirroring schema §17.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated threshold triple.

    """
    return build(ThresholdsFactory, seed=seed, **overrides)


def build_face_model(*, seed: int = DEFAULT_SEED, **overrides: object) -> FaceModelDoc:
    """Build a validated ``FaceModelDoc``, mirroring schema §17.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated document.

    """
    return build(FaceModelDocFactory, seed=seed, **overrides)


def build_model_source(*, seed: int = DEFAULT_SEED, **overrides: object) -> object:
    """Build one model-provenance record, mirroring schema §17.2 and ADR-0017 §1.

    The record arrives with ADR-0017's GREEN, so the model is looked up when the factory
    is called and not when this module is imported: the factories package must stay
    importable on the head that predates the field, where ``tests/unit/test_factories.py``
    does not ask for this factory either.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value, e.g. the ``repo`` a row
            names.

    Returns:
        The validated provenance record.

    Raises:
        AssertionError: When the contract carries no provenance model yet.

    """
    module = importlib.import_module(MODEL_SOURCE_MODULE)
    model = getattr(module, MODEL_SOURCE_NAME, None)
    assert model is not None, (
        f"{MODEL_SOURCE_MODULE}.{MODEL_SOURCE_NAME} does not exist yet: ADR-0017 §1 makes "
        "the registry source part of the read model, and a factory needs the model to build"
    )
    return build(ModelFactory.create_factory(model), seed=seed, **overrides)


def build_face_settings(*, seed: int = DEFAULT_SEED, **overrides: object) -> FaceSettings:
    """Build a validated ``FaceSettings``, mirroring schema §20.4.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated tunable block.

    """
    return build(FaceSettingsFactory, seed=seed, **overrides)


def build_pipeline_settings(*, seed: int = DEFAULT_SEED, **overrides: object) -> PipelineSettings:
    """Build a validated ``PipelineSettings``, mirroring schema §20.4.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated tunable block.

    """
    return build(PipelineSettingsFactory, seed=seed, **overrides)


def build_platform_settings(
    *, seed: int = DEFAULT_SEED, **overrides: object
) -> PlatformSettingsDoc:
    """Build a validated ``PlatformSettingsDoc``, mirroring schema §20.4.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated singleton.

    """
    return build(PlatformSettingsDocFactory, seed=seed, **overrides)
