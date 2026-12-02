"""U1-U4 and U6-U9 — every contract fixture comes from a seeded, self-validating factory.

Contract: `docs/CONVENTIONS.md` §4 — "Fixtures are built only through
``build_x(overrides)`` factories backed by ``polyfactory.ModelFactory`` and calling
``model_validate`` on their own output, so a fixture can never drift from its
schema. Never hand-write a fixture dict." §3 adds the determinism rule measured
here: randomness comes from an injected ``Random`` and time from an injected
clock, never from the wall clock.

The factories live in ``tests/factories/`` and every one is re-exported from its
``__init__``. The call shape pinned here is ``build_x(*, seed=0, **overrides)``:

- ``seed`` drives every generated value, so the same seed yields the same model;
- an override is a model **field name**, it wins over the generated value, and it
  is validated like any other value;
- the returned object is a validated instance of the model.

The factories package does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import importlib
import math
import pkgutil
import re
import struct
from typing import TYPE_CHECKING, Protocol, cast

import pytest
from openpic_worker.contracts._base import ContractModel
from openpic_worker.contracts.derivative import DerivativeCompleteRequest
from openpic_worker.contracts.envelope import (
    Priority,
    QueueEnvelope,
    QueueKind,
    default_priority_for,
)
from openpic_worker.contracts.report import EventImageReportItem, SelfieReportItem
from openpic_worker.contracts.work_items import (
    AttendeeEventProfileDoc,
    EventImageDoc,
    MediaAssetDoc,
    ProcessingState,
    ProcessingStatus,
    SelfieDoc,
    Subject,
)
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from types import ModuleType

pytestmark = pytest.mark.unit

#: The package every fixture builder must live in. pytest puts ``tests/`` on
#: ``sys.path``, so it is imported as a top-level module, like
#: ``contracts_fixtures`` before it.
FACTORIES_PACKAGE = "factories"

#: The package whose models the registry must cover, one factory per model.
CONTRACT_PACKAGE = "openpic_worker.contracts"

#: The module that holds the shared bases rather than a boundary: a base is not a
#: document, so it needs no factory.
BASE_MODULE = "_base"

#: ``EventImageDoc`` is built by ``build_event_image``: the document suffix names
#: the storage shape, not the fixture.
DOCUMENT_SUFFIX = "Doc"

#: The three value shapes the contract fixes (conventions §4, schema §16.1/§17.2).
OBJECT_ID_HEX = re.compile(r"[0-9a-f]{24}")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
SPACE_KEY = re.compile(r"[a-z0-9_]{1,64}")

#: The embedding width of the active space (schema §17.2, ``dimensions: 512``).
EMBEDDING_DIMENSIONS = 512

#: One fixed seed for the determinism cases; the value itself carries no meaning.
SEED = 20260925

#: The boundary between two camel-case words: ``EventImage`` → ``Event_Image``.
_CAMEL_BOUNDARY = re.compile(r"(?<!^)(?=[A-Z])")

#: ``kind`` → the priority §18.1 derives, in the order the shipped control plane
#: lists them (`openpic-webapp` ``apps/web/src/test/unit/queue-envelope.test.ts``,
#: ``KIND_TO_PRIORITY``). Only a batch image drains on ``q:image``.
KIND_PRIORITIES: tuple[tuple[QueueKind, Priority], ...] = (
    (QueueKind.event_image, Priority.normal),
    (QueueKind.selfie, Priority.high),
    (QueueKind.match_incremental, Priority.high),
)

#: The pytest ids of :data:`KIND_PRIORITIES`, one per row and in the same order.
KIND_PRIORITY_IDS = [kind.value for kind, _ in KIND_PRIORITIES]


def _model_id(model: type[BaseModel]) -> str:
    """Return the pytest id of a parametrised model.

    Args:
        model: One boundary model.

    Returns:
        The model's own class name.

    """
    return model.__name__


def contract_models() -> tuple[type[ContractModel], ...]:
    """Return every boundary model the contract package defines.

    The guard reads the package rather than a hand-written list, so a model added
    to the contracts without a factory is one red spec and never a silent gap.
    The shared bases in ``contracts._base`` and a private helper model are not
    boundaries and are skipped.

    Returns:
        The models, in package and definition order.

    """
    package = importlib.import_module(CONTRACT_PACKAGE)
    models: list[type[ContractModel]] = []
    for module_info in sorted(pkgutil.iter_modules(package.__path__), key=lambda info: info.name):
        if module_info.name == BASE_MODULE:
            continue
        module = importlib.import_module(f"{CONTRACT_PACKAGE}.{module_info.name}")
        models.extend(
            value
            for value in vars(module).values()
            if isinstance(value, type)
            and issubclass(value, ContractModel)
            and value.__module__ == module.__name__
            and not value.__name__.startswith("_")
        )
    return tuple(models)


def expected_factory_name(model: type[BaseModel]) -> str:
    """Return the ``build_x`` name the factories package must export for a model.

    Args:
        model: One boundary model.

    Returns:
        ``build_`` plus the snake-case model name, with the ``Doc`` suffix dropped
        so ``SelfieDoc`` is built by ``build_selfie``.

    """
    name = model.__name__
    if name.endswith(DOCUMENT_SUFFIX) and name != DOCUMENT_SUFFIX:
        name = name[: -len(DOCUMENT_SUFFIX)]
    return "build_" + _CAMEL_BOUNDARY.sub("_", name).lower()


def _missing_package_message() -> str:
    """Return the failure message for an absent factories package.

    Returns:
        The message, naming every factory the suite therefore lacks.

    """
    owed = ", ".join(expected_factory_name(model) for model in contract_models())
    return (
        f"there is no {FACTORIES_PACKAGE!r} package under tests/: the suite owes one factory per "
        f"contract model, and none of these exists: {owed}"
    )


def _factory_module() -> ModuleType:
    """Import the factories package, or fail naming every factory it owes.

    Returns:
        The imported ``tests/factories`` package.

    """
    try:
        return importlib.import_module(FACTORIES_PACKAGE)
    except ModuleNotFoundError:
        raise AssertionError(_missing_package_message()) from None


def _registry() -> Mapping[type[BaseModel], Callable[..., BaseModel]]:
    """Return the model-to-factory registry the factories package publishes.

    Returns:
        The published ``FACTORIES`` mapping.

    """
    registry = getattr(_factory_module(), "FACTORIES", None)
    assert isinstance(registry, dict), (
        "tests/factories/__init__.py must publish FACTORIES, a dict of model -> build_x; "
        f"got {type(registry).__name__}"
    )
    return cast("Mapping[type[BaseModel], Callable[..., BaseModel]]", registry)


def _factory_for(model: type[BaseModel]) -> Callable[..., BaseModel]:
    """Return the factory of one model, or fail naming the missing ``build_x``.

    Args:
        model: One boundary model.

    Returns:
        The ``build_x`` callable the factories package exports.

    """
    name = expected_factory_name(model)
    factory = getattr(_factory_module(), name, None)
    if not callable(factory):
        pytest.fail(f"no {name}() factory for {model.__name__}: the registry has no builder")
    return cast("Callable[..., BaseModel]", factory)


def _build[ModelT: BaseModel](model: type[ModelT], **overrides: object) -> ModelT:
    """Build one model through its factory, with the overrides applied.

    Args:
        model: The model to build.
        **overrides: Model field names that replace the generated value.

    Returns:
        The validated model instance.

    """
    return cast("ModelT", _factory_for(model)(**overrides))


def _helper(name: str) -> Callable[..., object]:
    """Return a non-model helper the factories package must export.

    Args:
        name: The exported name, e.g. ``build_embedding``.

    Returns:
        The callable.

    """
    helper = getattr(_factory_module(), name, None)
    if not callable(helper):
        pytest.fail(f"{FACTORIES_PACKAGE}.{name}() is missing: the suite needs it for a fixture")
    return cast("Callable[..., object]", helper)


def _embedding(dimensions: int = EMBEDDING_DIMENSIONS, seed: int = SEED) -> Sequence[float]:
    """Return one synthetic embedding from the factories package.

    Args:
        dimensions: How many values to generate.
        seed: The generation seed.

    Returns:
        The generated vector.

    """
    return cast("Sequence[float]", _helper("build_embedding")(dimensions=dimensions, seed=seed))


def _refused_fields(refusal: ValidationError) -> list[object]:
    """Return the field each pydantic refusal points at, without the path.

    Args:
        refusal: The captured validation error.

    Returns:
        The final path element of every failure.

    """
    return [entry["loc"][-1] for entry in refusal.errors() if entry["loc"]]


#: An event id no generated document carries, so a cross-event pair is provably crossed.
OTHER_EVENT_ID = "6706dd00000000000000000f"

#: A tenant and event id the seeded stream never draws, so a lone image stating both
#: gives the row a scope no field-ordering coincidence can reproduce: a dropped copy
#: stays red whatever the generated streams do.
LONE_IMAGE_TENANT_ID = "6706dd0000000000000000b1"
LONE_IMAGE_EVENT_ID = "6706dd0000000000000000b2"

#: A seed whose generated stream differs from the default one, so a value copied from
#: another document reddens the row instead of coinciding with the generated value.
OTHER_SEED = 7

#: A profile owner no generated subject carries: the subject factory leaves both account
#: ids empty, so a dropped copy of the profile's subject is provable.
PROFILE_USER_ID = "6706dd0000000000000000a2"


class _IdentityDocument(Protocol):
    """The one field these pins read from a document that exposes its own ``_id``."""

    id: str


class _MatchRow(Protocol):
    """The face-match fields the relationship pins read from a factory-built row."""

    tenant_id: str
    event_id: str
    profile_id: str
    image_id: str
    subject: object


class TestFactoryCoverage:
    """U1 — every contract model has a ``build_x`` factory, and the registry proves it."""

    def test_every_contract_model_has_a_factory_in_the_registry(self) -> None:
        """A model the registry does not list is a fixture nobody can build."""
        registry = _registry()

        missing = [
            f"{model.__name__} (expected {expected_factory_name(model)})"
            for model in contract_models()
            if model not in registry
        ]

        assert missing == [], f"no factory for: {', '.join(missing)}"

    def test_every_factory_is_exported_under_its_build_name(self) -> None:
        """A factory the package does not export cannot be called by a spec."""
        module = _factory_module()

        missing = [
            expected_factory_name(model)
            for model in contract_models()
            if not callable(getattr(module, expected_factory_name(model), None))
        ]

        assert missing == [], f"not exported from {FACTORIES_PACKAGE}: {', '.join(missing)}"

    def test_the_registry_lists_no_model_outside_the_contract_package(self) -> None:
        """A stale entry hides the model it used to build and misleads the drift pin."""
        known = set(contract_models())

        stale = [model.__name__ for model in _registry() if model not in known]

        assert stale == [], f"the registry builds models the contracts no longer define: {stale}"


@pytest.mark.parametrize("model", contract_models(), ids=_model_id)
def test_a_factory_returns_a_valid_instance_of_its_model(model: type[BaseModel]) -> None:
    """U2 — a factory's output is the model it claims to build, already validated."""
    built = _factory_for(model)()

    assert isinstance(built, model), (
        f"{expected_factory_name(model)}() returned {type(built).__name__}"
    )
    assert model.model_validate(built) == built


@pytest.mark.parametrize("model", contract_models(), ids=_model_id)
def test_a_factory_output_survives_the_wire_round_trip(model: type[BaseModel]) -> None:
    """U2 — the generated value parses again as the contract spells it on the wire."""
    built = _factory_for(model)()

    assert model.model_validate(built.model_dump(by_alias=True)) == built
    assert model.model_validate_json(built.model_dump_json()) == built


class TestOverrides:
    """U3 — an override wins, and an illegal override is refused naming the field."""

    def test_a_kind_and_priority_override_win(self) -> None:
        """The two fields the caller states are exactly what comes back."""
        envelope = _build(QueueEnvelope, kind="selfie", priority="high")

        assert envelope.kind is QueueKind.selfie
        assert envelope.priority is Priority.high

    def test_an_illegal_override_is_refused_naming_the_field(self) -> None:
        """An override is a value like any other, so the schema judges it too."""
        with pytest.raises(ValidationError) as refusal:
            _build(QueueEnvelope, priority="urgent")

        assert _refused_fields(refusal.value) == ["priority"]

    def test_an_override_reaches_a_read_model_field(self) -> None:
        """A read model's field is overridable as well, not only a write model's."""
        image = _build(EventImageDoc, face_count=7)

        assert image.face_count == 7

    def test_an_override_is_validated_against_the_annotated_type(self) -> None:
        """A hand-written shape reaches the factory as an override and is refused."""
        with pytest.raises(ValidationError) as refusal:
            _build(MediaAssetDoc, content_hash="abc123")

        assert _refused_fields(refusal.value) == ["content_hash"]


class TestDeterminism:
    """U4 — the same seed yields the same model twice; the seed is the only randomness."""

    @pytest.mark.parametrize("model", contract_models(), ids=_model_id)
    def test_the_same_seed_yields_the_same_model_twice(self, model: type[BaseModel]) -> None:
        """A fixture that changes between two calls cannot be pinned by an assertion."""
        factory = _factory_for(model)

        assert factory(seed=SEED) == factory(seed=SEED)

    def test_a_different_seed_generates_different_values(self) -> None:
        """The seed reaches the generated values; it is not accepted and ignored."""
        first = _build(MediaAssetDoc, seed=1)
        second = _build(MediaAssetDoc, seed=2)

        assert first.content_hash != second.content_hash

    def test_the_embedding_helper_is_seeded(self) -> None:
        """A vector fixture is reproducible too, or a threshold case could flake."""
        assert _embedding(seed=3) == _embedding(seed=3)
        assert _embedding(seed=3) != _embedding(seed=4)


class TestRelatedFactories:
    """U6 — a factory that builds a related model keeps the shared ids consistent."""

    def test_a_selfie_built_from_a_profile_shares_its_scope(self) -> None:
        """Both documents belong to the same attendee in the same event."""
        profile = _build(AttendeeEventProfileDoc)

        selfie = _build(SelfieDoc, profile=profile)

        assert (selfie.tenant_id, selfie.event_id) == (profile.tenant_id, profile.event_id)
        assert selfie.subject == profile.subject
        assert OBJECT_ID_HEX.fullmatch(selfie.profile_id), (
            f"a selfie's profileId must be a profile id, got {selfie.profile_id!r}"
        )

    def test_an_event_image_built_from_an_envelope_shares_its_scope(self) -> None:
        """The document the envelope points at carries the envelope's own scope."""
        envelope = _build(QueueEnvelope)

        image = _build(EventImageDoc, envelope=envelope)

        assert (image.tenant_id, image.event_id) == (envelope.tenant_id, envelope.event_id)

    @pytest.mark.parametrize(
        ("model", "kind"),
        [(EventImageReportItem, QueueKind.event_image), (SelfieReportItem, QueueKind.selfie)],
        ids=[kind.value for kind in (QueueKind.event_image, QueueKind.selfie)],
    )
    def test_a_report_item_built_from_an_envelope_carries_the_work_item_id(
        self, model: type[BaseModel], kind: QueueKind
    ) -> None:
        """The report names the same work item the envelope pointed at."""
        envelope = _build(QueueEnvelope, kind=kind)

        item = cast(
            "EventImageReportItem | SelfieReportItem", _factory_for(model)(envelope=envelope)
        )

        assert item.id == envelope.id

    def test_a_selfie_built_from_a_profile_carries_that_profile_id(self) -> None:
        """The selfie's ``profileId`` is the profile document the match query joins on."""
        profile = _build(AttendeeEventProfileDoc)

        assert "id" in AttendeeEventProfileDoc.model_fields, (
            "a profile document must expose the `_id` the match_incremental write targets"
        )

        selfie = _build(SelfieDoc, profile=profile)

        assert selfie.profile_id == cast("_IdentityDocument", profile).id

    def test_a_face_match_built_from_a_profile_and_an_image_carries_both_ids(self) -> None:
        """A match row references the profile, the image, and the profile's scope."""
        # The generated subject leaves both account ids empty, so only an explicit one
        # keeps the subject clause red when the copy is dropped.
        subject = _build(Subject, kind="user", user_id=PROFILE_USER_ID)
        profile = _build(AttendeeEventProfileDoc, subject=subject)
        image = _build(EventImageDoc, tenant_id=profile.tenant_id, event_id=profile.event_id)

        match = cast("_MatchRow", _helper("build_face_match")(profile=profile, image=image))

        assert match.profile_id == cast("_IdentityDocument", profile).id
        assert match.image_id == cast("_IdentityDocument", image).id
        assert (match.tenant_id, match.event_id) == (profile.tenant_id, profile.event_id)
        assert match.subject == profile.subject

    def test_a_face_match_built_from_an_image_alone_carries_the_image_scope(self) -> None:
        """A lone image still scopes the row: a match cannot outlive the image it names."""
        image = _build(EventImageDoc, tenant_id=LONE_IMAGE_TENANT_ID, event_id=LONE_IMAGE_EVENT_ID)

        match = cast("_MatchRow", _helper("build_face_match")(image=image))

        assert (match.tenant_id, match.event_id) == (image.tenant_id, image.event_id)

    def test_a_face_match_spanning_two_events_is_refused(self) -> None:
        """The row is event-scoped, so a cross-event pair is a row the schema forbids."""
        profile = _build(AttendeeEventProfileDoc)
        image = _build(EventImageDoc, tenant_id=profile.tenant_id, event_id=OTHER_EVENT_ID)

        assert image.event_id != profile.event_id

        with pytest.raises(ValueError):
            _helper("build_face_match")(profile=profile, image=image)

    def test_an_event_image_built_from_an_event_image_envelope_carries_its_id(self) -> None:
        """§10.4 spends the envelope's ``id`` slot on the work item id, which is the image _id."""
        # A different seed gives the envelope the id the image's own stream cannot draw,
        # so a dropped copy reddens the row instead of coinciding with the generated one.
        envelope = _build(QueueEnvelope, kind=QueueKind.event_image, seed=OTHER_SEED)

        assert "id" in EventImageDoc.model_fields, (
            "an eventImages document must expose the `_id` the claim/lease write targets"
        )

        image = _build(EventImageDoc, envelope=envelope)

        assert cast("_IdentityDocument", image).id == envelope.id

    def test_an_event_image_envelope_of_another_kind_is_refused(self) -> None:
        """A selfie envelope's id is a selfie id; an image pointed at it is impossible."""
        envelope = _build(QueueEnvelope, kind=QueueKind.selfie)

        with pytest.raises(ValueError):
            _build(EventImageDoc, envelope=envelope)

    def test_a_relationship_name_the_factory_does_not_know_is_refused(self) -> None:
        """A typo must raise, not land in the overrides and be silently dropped."""
        profile = _build(AttendeeEventProfileDoc)

        with pytest.raises(TypeError):
            _build(EventImageDoc, profile=profile)


class TestEnvelopeDerivation:
    """U7 — the envelope's priority and id follow the work kind, unless overridden."""

    @pytest.mark.parametrize(
        ("kind", "priority"),
        KIND_PRIORITIES,
        ids=KIND_PRIORITY_IDS,
    )
    def test_the_documented_default_priority_is_derived_from_the_kind(
        self, kind: QueueKind, priority: Priority
    ) -> None:
        """Both attendee-facing kinds are high; only a batch image may wait."""
        assert default_priority_for(kind) is priority

    @pytest.mark.parametrize(
        ("kind", "priority"),
        KIND_PRIORITIES,
        ids=KIND_PRIORITY_IDS,
    )
    def test_the_envelope_factory_applies_the_kind_default_priority(
        self, kind: QueueKind, priority: Priority
    ) -> None:
        """A fixture of the kind is stamped with the priority the control plane uses."""
        envelope = _build(QueueEnvelope, kind=kind)

        assert envelope.priority is priority

    def test_an_explicit_priority_wins_over_the_kind_default(self) -> None:
        """A requeue can promote a batch image, so the override must survive."""
        envelope = _build(QueueEnvelope, kind=QueueKind.event_image, priority=Priority.high)

        assert envelope.priority is Priority.high

    def test_a_match_incremental_envelope_carries_the_profile_id_in_the_id_slot(self) -> None:
        """§10.4 spends the ``id`` slot on a profile id; there is no ``profileId`` key."""
        profile_id = "6706dd000000000000000005"

        envelope = _build(QueueEnvelope, kind=QueueKind.match_incremental, id=profile_id)

        assert envelope.id == profile_id


class TestGeneratedValueShapes:
    """U8 — a factory never generates a value the contract forbids."""

    def test_generated_object_ids_are_24_lowercase_hex(self) -> None:
        """Every id-shaped field is the canonical spelling, never a bare string."""
        envelope = _build(QueueEnvelope)
        selfie = _build(SelfieDoc)
        report_item = _build(SelfieReportItem)

        checked = {
            "envelope.id": envelope.id,
            "envelope.tenantId": envelope.tenant_id,
            "envelope.eventId": envelope.event_id,
            "selfie.tenantId": selfie.tenant_id,
            "selfie.eventId": selfie.event_id,
            "selfie.profileId": selfie.profile_id,
            "selfie.assetId": selfie.asset_id,
            "selfieReportItem.id": report_item.id,
        }

        for label, value in checked.items():
            assert OBJECT_ID_HEX.fullmatch(value), f"{label} is not 24 lowercase hex: {value!r}"

    def test_generated_content_hashes_are_64_lowercase_hex(self) -> None:
        """A content hash keys a storage object and is compared, never coerced."""
        asset = _build(MediaAssetDoc)
        derivative = _build(DerivativeCompleteRequest)

        assert SHA256_HEX.fullmatch(asset.content_hash), asset.content_hash
        assert SHA256_HEX.fullmatch(derivative.content_hash), derivative.content_hash

    def test_generated_space_keys_are_snake_tokens(self) -> None:
        """The space key becomes a vector path and an index-name fragment."""
        envelope = _build(QueueEnvelope)
        selfie = _build(SelfieDoc)

        assert SPACE_KEY.fullmatch(envelope.space_key), envelope.space_key
        assert SPACE_KEY.fullmatch(selfie.space_key), selfie.space_key

    def test_a_generated_embedding_has_exactly_the_requested_dimensions(self) -> None:
        """The vector matches the width the space declares, not a shorter default."""
        assert len(_embedding()) == EMBEDDING_DIMENSIONS
        assert len(_embedding(dimensions=128)) == 128

    def test_every_embedding_value_is_exactly_representable_in_float32(self) -> None:
        """A value that cannot be stored as float32 would be rounded behind the spec's back."""
        values = list(_embedding())

        rounded = [struct.unpack("<f", struct.pack("<f", value))[0] for value in values]

        assert rounded == values
        assert all(math.isfinite(value) for value in values)

    def test_the_embedding_byte_payload_is_four_bytes_per_value(self) -> None:
        """The BinData-shaped payload carries one float32 per dimension."""
        payload = cast(
            "bytes",
            _helper("build_embedding_bytes")(dimensions=EMBEDDING_DIMENSIONS, seed=SEED),
        )

        assert len(payload) == 4 * EMBEDDING_DIMENSIONS
        assert all(
            math.isfinite(value) for value in struct.unpack(f"<{EMBEDDING_DIMENSIONS}f", payload)
        )


class TestProcessingState:
    """U9 — a processing state the factory builds is a state the pipeline could persist."""

    def test_the_default_state_is_queued_with_no_lease(self) -> None:
        """A freshly queued row has no lease and no worker, which is what claim tests need."""
        state = _build(ProcessingState)

        assert state.status is ProcessingStatus.queued
        assert state.lease_expires_at is None
        assert state.worker_id is None

    @pytest.mark.parametrize("status", list(ProcessingStatus), ids=lambda status: status.value)
    def test_attempts_never_exceed_the_attempt_budget(self, status: ProcessingStatus) -> None:
        """``attempts > maxAttempts`` is a row the scheduler would never write."""
        state = _build(ProcessingState, status=status)

        assert state.attempts <= state.max_attempts, (
            f"a {status.value} state carried attempts={state.attempts} > "
            f"maxAttempts={state.max_attempts}"
        )

    def test_an_attempt_count_beyond_the_budget_is_clamped(self) -> None:
        """Asking for an impossible pair must not build the impossible row."""
        state = _build(ProcessingState, status="done", attempts=9, max_attempts=2)

        assert state.attempts <= 2
