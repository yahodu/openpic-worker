"""U2, U3, U4, U5, U7 and U11 — the repository surface, enumerated.

Contract: `docs/CONVENTIONS.md` §1.3 ("Every tenant-scoped filter carries
``tenantId``. A filter without it is a review blocker"), §1.2 (the closed write
surface) and §9 ("Every query filter includes ``tenantId``, structurally: the
repository constructor takes the tenant id").

The whole surface is one table, :data:`CALLS`, and every spec below walks it. A
method that is added without a row fails the completeness spec by name, and a row
whose filter lacks the tenant predicate fails the predicate spec by name — so a
new method without the predicate is exactly one red build, which is the card's
requirement.

The platform collections (``platformSettings``, ``faceModels``) are global by
schema §10.3: they carry no ``tenantId``, so their spec asserts the opposite —
the filter must **not** carry one, because a tenant predicate on a platform
document would hide it from every tenant.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from bson import ObjectId
from factories import build_queue_envelope
from factories import mongo as documents
from fakes.mongo import (
    FakeDatabase,
    FixedInstantClock,
    RepositoryEnvironment,
    repository_environment,
)
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.work_items import (
    AttendeeEventProfileDoc,
    EventImageDoc,
    FaceModelDoc,
    MediaAssetDoc,
    PlatformSettingsDoc,
    ProfileStatus,
    SelfieDoc,
)
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.item_scope import item_logger
from openpic_worker.repositories.base import platform_repo, tenant_repo
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    EVENT_IMAGES,
    FACE_MATCHES,
    FACE_MODELS,
    IMAGE_FACES,
    MEDIA_ASSETS,
    PLATFORM_SETTINGS,
    SELFIES,
)
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.face_matches import FaceMatchesRepository
from openpic_worker.repositories.face_models import FaceModelsRepository
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.media_assets import MediaAssetsRepository
from openpic_worker.repositories.platform_settings import PlatformSettingsRepository
from openpic_worker.repositories.profiles import ProfilesRepository
from openpic_worker.repositories.selfies import SelfiesRepository
from openpic_worker.runtime.errors import ClassifiedError
from pydantic import ValidationError
from pymongo.errors import ServerSelectionTimeoutError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.logging.port import LogRecord
    from openpic_worker.repositories.base import PlatformRepository, TenantRepository

pytestmark = pytest.mark.unit

#: The tenant every document is seeded under and every filter must carry.
TENANT_ID = "64b7f0c2a1d3e4f5a6b7c8d9"

#: The event the envelope names, which every event-scoped method must also carry.
EVENT_ID = "64b7f0c2a1d3e4f5a6b7c8da"

#: A second tenant, seeded to prove the predicate is not the local tenant's value.
OTHER_TENANT_ID = "64b7f0c2a1d3e4f5a6b7c8db"

#: A second event, for the cross-event skip.
OTHER_EVENT_ID = "64b7f0c2a1d3e4f5a6b7c8dc"

#: The document ids, derived from the same seeds the document factories use.
IMAGE_ID = documents.hex_id("event-image")
SELFIE_ID = documents.hex_id("selfie")
PROFILE_ID = documents.hex_id("profile")

#: The worker id a lease is claimed under.
WORKER_ID = "worker-under-test"

#: The instant the injected clock answers, so a lease instant is exact.
INSTANT = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

#: The lease the config channel would hand the claim path.
LEASE = timedelta(minutes=10)

#: A deterministic embedding: 512 float32 values, the space's dimension.
EMBEDDING = tuple(index / 512 for index in range(512))

#: The embedding space the schema documents.
SPACE_KEY = "arcface_r100_512"

#: The content hash of the asset document.
CONTENT_HASH = "a" * 64

#: The connection string a driver failure embeds, and the fragment of it that must
#: never be rendered in a log line or an exception message.
FAILING_URI = "mongodb://worker:s3cr3t-worker-password@mongo.internal:27017/openpic"
FORBIDDEN_FRAGMENT = "s3cr3t-worker-password"

#: The update operators a repository write may carry.
WRITE_OPERATORS = frozenset({"$set", "$inc", "$setOnInsert", "$addToSet"})

#: The closed write surface of conventions §1.2, per collection. A path ending in
#: ``.`` is a namespace prefix: the schema stores one vector per embedding space
#: under ``vectors.<spaceKey>``.
CLOSED_WRITE_SURFACE: dict[str, frozenset[str]] = {
    EVENT_IMAGES: frozenset(
        {
            "faceCount",
            "processing.status",
            "processing.leaseExpiresAt",
            "processing.workerId",
            "processing.startedAt",
            "processing.attempts",
        }
    ),
    SELFIES: frozenset(
        {
            "embedding",
            "spaceKey",
            "processing.status",
            "processing.leaseExpiresAt",
            "processing.workerId",
            "processing.startedAt",
            "processing.attempts",
        }
    ),
    IMAGE_FACES: frozenset(
        {
            "tenantId",
            "eventId",
            "imageId",
            "assetId",
            "faceIndex",
            "bbox",
            "detScore",
            "landmarkQuality",
            "blurScore",
            "yawPitchRoll",
            "attributes",
            "vectors.",
            "spaceKeys",
            "createdAt",
            "modelKeys",
        }
    ),
    FACE_MATCHES: frozenset(
        {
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
        }
    ),
    ATTENDEE_EVENT_PROFILES: frozenset({"status", "matchCount", "lastMatchRunAt", "updatedAt"}),
}

#: The document each collection's factory builds, so a read has something to answer.
DOCUMENT_BUILDERS: dict[str, Callable[..., dict[str, object]]] = {
    EVENT_IMAGES: documents.build_event_image_document,
    SELFIES: documents.build_selfie_document,
    ATTENDEE_EVENT_PROFILES: documents.build_attendee_event_profile_document,
    MEDIA_ASSETS: documents.build_media_asset_document,
    PLATFORM_SETTINGS: documents.build_platform_settings_document,
    FACE_MODELS: documents.build_face_model_document,
    IMAGE_FACES: documents.build_image_face_document,
    FACE_MATCHES: documents.build_face_match_document,
}


@dataclass(frozen=True)
class Call:
    """One enumerated repository method, with the arguments a spec invokes it with."""

    label: str
    collection: str
    owner: Callable[[object], object]
    method: str
    arguments: dict[str, object] = field(default_factory=dict)
    model: type | None = None
    writes: bool = False
    platform: bool = False


#: The enumerated repository surface. Every public repository method has a row.
CALLS: tuple[Call, ...] = (
    Call(
        "event_images.get",
        EVENT_IMAGES,
        EventImagesRepository,
        "get",
        {"image_id": IMAGE_ID, "event_id": EVENT_ID},
        model=EventImageDoc,
    ),
    Call(
        "event_images.claim",
        EVENT_IMAGES,
        EventImagesRepository,
        "claim",
        {"image_id": IMAGE_ID, "event_id": EVENT_ID, "worker_id": WORKER_ID, "lease": LEASE},
        writes=True,
    ),
    Call(
        "event_images.renew_lease",
        EVENT_IMAGES,
        EventImagesRepository,
        "renew_lease",
        {"image_id": IMAGE_ID, "event_id": EVENT_ID, "worker_id": WORKER_ID, "lease": LEASE},
        writes=True,
    ),
    Call(
        "event_images.set_face_count",
        EVENT_IMAGES,
        EventImagesRepository,
        "set_face_count",
        {"image_id": IMAGE_ID, "event_id": EVENT_ID, "face_count": 3},
        writes=True,
    ),
    Call(
        "selfies.get",
        SELFIES,
        SelfiesRepository,
        "get",
        {"selfie_id": SELFIE_ID, "event_id": EVENT_ID},
        model=SelfieDoc,
    ),
    Call(
        "selfies.claim",
        SELFIES,
        SelfiesRepository,
        "claim",
        {"selfie_id": SELFIE_ID, "event_id": EVENT_ID, "worker_id": WORKER_ID, "lease": LEASE},
        writes=True,
    ),
    Call(
        "selfies.renew_lease",
        SELFIES,
        SelfiesRepository,
        "renew_lease",
        {"selfie_id": SELFIE_ID, "event_id": EVENT_ID, "worker_id": WORKER_ID, "lease": LEASE},
        writes=True,
    ),
    Call(
        "selfies.store_embedding",
        SELFIES,
        SelfiesRepository,
        "store_embedding",
        {
            "selfie_id": SELFIE_ID,
            "event_id": EVENT_ID,
            "worker_id": WORKER_ID,
            "embedding": EMBEDDING,
            "space_key": SPACE_KEY,
        },
        writes=True,
    ),
    Call(
        "selfies.stored_vector",
        SELFIES,
        SelfiesRepository,
        "stored_vector",
        {"selfie_id": SELFIE_ID, "event_id": EVENT_ID},
    ),
    Call(
        "image_faces.upsert_face",
        IMAGE_FACES,
        ImageFacesRepository,
        "upsert_face",
        {
            "image_id": IMAGE_ID,
            "event_id": EVENT_ID,
            "face_index": 0,
            "box": (0.1, 0.2, 0.3, 0.4),
            "det_score": 0.99,
            "embedding": EMBEDDING,
            "space_key": SPACE_KEY,
        },
        writes=True,
    ),
    Call(
        "face_matches.upsert_match",
        FACE_MATCHES,
        FaceMatchesRepository,
        "upsert_match",
        {
            "profile_id": PROFILE_ID,
            "event_id": EVENT_ID,
            "image_id": IMAGE_ID,
            "face_index": 0,
            "similarity": 0.512,
            "space_key": SPACE_KEY,
            "model_key": "arcface_r100_512",
        },
        writes=True,
    ),
    Call(
        "profiles.get",
        ATTENDEE_EVENT_PROFILES,
        ProfilesRepository,
        "get",
        {"profile_id": PROFILE_ID, "event_id": EVENT_ID},
        model=AttendeeEventProfileDoc,
    ),
    Call(
        "profiles.write_match_projection",
        ATTENDEE_EVENT_PROFILES,
        ProfilesRepository,
        "write_match_projection",
        {
            "profile_id": PROFILE_ID,
            "event_id": EVENT_ID,
            "active_selfie_id": SELFIE_ID,
            "status": ProfileStatus.ready,
            "match_count": 3,
            "last_match_run_at": INSTANT,
        },
        writes=True,
    ),
    Call(
        "media_assets.get_by_content_hash",
        MEDIA_ASSETS,
        MediaAssetsRepository,
        "get_by_content_hash",
        {"content_hash": CONTENT_HASH},
        model=MediaAssetDoc,
    ),
    Call(
        "platform_settings.read",
        PLATFORM_SETTINGS,
        PlatformSettingsRepository,
        "read",
        model=PlatformSettingsDoc,
        platform=True,
    ),
    Call(
        "face_models.active_recognition_model",
        FACE_MODELS,
        FaceModelsRepository,
        "active_recognition_model",
        {"space_key": SPACE_KEY},
        model=FaceModelDoc,
        platform=True,
    ),
)

#: The read calls, which U5 walks.
READ_CALLS: tuple[Call, ...] = tuple(call for call in CALLS if call.model is not None)

#: The write calls, which U7 walks.
WRITE_CALLS: tuple[Call, ...] = tuple(call for call in CALLS if call.writes)

#: The write calls whose zero-match outcome is a boolean the caller branches on.
#: ``claim`` is excluded: a claim that finds no free document is a skip, which the
#: schema documents as ``None``, not a zero-match write.
ZERO_MATCH_CALLS: tuple[Call, ...] = tuple(call for call in WRITE_CALLS if call.method != "claim")


def _document_for(collection: str) -> dict[str, object]:
    """Return a valid seeded document for one collection.

    Args:
        collection: The collection name.

    Returns:
        The document the fake answers with.

    """
    return DOCUMENT_BUILDERS[collection]()


def _handles(environment: RepositoryEnvironment) -> tuple[TenantRepository, PlatformRepository]:
    """Build the two handles a repository is constructed from.

    Args:
        environment: The fake environment.

    Returns:
        The tenant-scoped handle and the platform-scoped handle.

    """
    tenant = tenant_repo(
        TENANT_ID, environment.database, clock=environment.clock, logger=environment.logger
    )
    platform = platform_repo(environment.database, logger=environment.logger)
    return tenant, platform


async def _invoke(call: Call, environment: RepositoryEnvironment) -> object:
    """Invoke one enumerated method against the fake driver.

    Args:
        call: The enumerated call.
        environment: The fake environment.

    Returns:
        The method's answer.

    """
    tenant, platform = _handles(environment)
    handle = platform if call.platform else tenant
    instance = call.owner(handle)
    method: Callable[..., Awaitable[object]] = getattr(instance, call.method)
    return await method(**dict(call.arguments))


@pytest.fixture
def environment() -> RepositoryEnvironment:
    """Return a fresh fake environment bound to the local tenant and event.

    Returns:
        The fake database, clock, logger and sink.

    """
    return repository_environment(tenant_id=TENANT_ID, event_id=EVENT_ID, instant=INSTANT)


def _public_methods(owner: Callable[[object], object]) -> frozenset[str]:
    """Return every public method a repository class declares.

    Args:
        owner: The repository class.

    Returns:
        The method names a caller can reach.

    """
    return frozenset(
        name
        for name, value in inspect.getmembers(owner, predicate=inspect.isfunction)
        if not name.startswith("_")
    )


def _same_tenant(value: object) -> bool:
    """Return whether a recorded filter carries exactly this spec's tenant id.

    Args:
        value: The filter's ``tenantId`` entry.

    Returns:
        ``True`` for the local tenant id.

    """
    return value == TENANT_ID


class TestTheTenantPredicateIsStructural:
    """U2 — ``tenant_repo`` is the only door, and every filter carries the tenant id."""

    def test_every_public_repository_method_is_enumerated(self) -> None:
        """A method with no row must fail here, naming the method."""
        uncovered: dict[str, list[str]] = {}
        for owner in {call.owner for call in CALLS}:
            covered = {call.method for call in CALLS if call.owner is owner}
            missing = sorted(_public_methods(owner) - covered)
            if missing:
                uncovered[getattr(owner, "__name__", repr(owner))] = missing

        assert uncovered == {}, (
            "every public repository method must have a row in CALLS, otherwise the tenant "
            f"predicate and the write surface are unpoliced for it; uncovered: {uncovered}"
        )

    @pytest.mark.parametrize("call", CALLS, ids=[call.label for call in CALLS])
    async def test_every_tenant_scoped_filter_carries_the_tenant_id(
        self, environment: RepositoryEnvironment, call: Call
    ) -> None:
        """The filter that reaches the driver must carry this repository's tenant.

        Args:
            environment: The fake environment.
            call: The enumerated call.

        """
        environment.database.seed(call.collection, _document_for(call.collection))

        await _invoke(call, environment)

        recorded = environment.database.collections[call.collection].calls
        assert recorded, f"{call.label} issued no driver call, so its filter cannot be judged"

        if call.platform:
            leaking = [dict(entry.filter) for entry in recorded if "tenantId" in entry.filter]
            assert leaking == [], (
                f"{call.label} filters a platform-scope collection by tenantId, which would "
                f"hide the document from every tenant: {leaking}"
            )
            return

        offenders = [dict(entry.filter) for entry in recorded if "tenantId" not in entry.filter]
        assert offenders == [], f"{call.label} built a filter without tenantId: {offenders}"
        wrong = [
            dict(entry.filter) for entry in recorded if not _same_tenant(entry.filter["tenantId"])
        ]
        assert wrong == [], f"{call.label} filtered on another tenant: {wrong}"

    def test_a_tenant_handle_refuses_a_platform_collection(
        self, environment: RepositoryEnvironment
    ) -> None:
        """A platform collection has no tenant predicate, so it needs its own handle.

        Args:
            environment: The fake environment.

        """
        tenant, _ = _handles(environment)

        with pytest.raises(ValueError, match=PLATFORM_SETTINGS):
            tenant.collection(PLATFORM_SETTINGS)

    def test_a_platform_handle_refuses_a_tenant_collection(
        self, environment: RepositoryEnvironment
    ) -> None:
        """The platform handle must not hand out a tenant-scoped collection.

        Args:
            environment: The fake environment.

        """
        _, platform = _handles(environment)

        with pytest.raises(ValueError, match=EVENT_IMAGES):
            platform.collection(EVENT_IMAGES)


class TestAMismatchedDocumentIsAbsent:
    """U3 and U4 — a document whose tenantId or eventId disagrees is skipped, one warn."""

    async def test_a_foreign_tenant_document_is_absent(
        self, environment: RepositoryEnvironment
    ) -> None:
        """The read answers ``None`` and names the item and the kind once.

        Args:
            environment: The fake environment.

        """
        environment.database.seed(
            EVENT_IMAGES,
            _document_for(EVENT_IMAGES) | {"tenantId": OTHER_TENANT_ID},
        )
        tenant, _ = _handles(environment)

        result = await EventImagesRepository(tenant).get(IMAGE_ID, event_id=EVENT_ID)

        assert result is None, "a cross-tenant document must be refused as if absent"
        mismatches = [
            record
            for record in environment.sink.records
            if record.event == "security.tenant_mismatch"
        ]
        assert len(mismatches) == 1, (
            f"exactly one security.tenant_mismatch line is required, got {len(mismatches)}"
        )
        record = mismatches[0]
        assert record.level == "warn"
        assert record.kind == "event_image"
        assert record.item_id == IMAGE_ID
        assert OTHER_TENANT_ID not in record.model_dump_json(), (
            "the mismatch line must not carry the other tenant's id, or the log enumerates tenants"
        )

    @pytest.mark.parametrize(
        ("collection", "owner", "method", "arguments", "kind", "item_id"),
        [
            (
                EVENT_IMAGES,
                EventImagesRepository,
                "get",
                {"image_id": IMAGE_ID, "event_id": EVENT_ID},
                "event_image",
                IMAGE_ID,
            ),
            (
                SELFIES,
                SelfiesRepository,
                "get",
                {"selfie_id": SELFIE_ID, "event_id": EVENT_ID},
                "selfie",
                SELFIE_ID,
            ),
        ],
        ids=["event_image", "selfie"],
    )
    async def test_a_foreign_event_document_is_absent(
        self,
        environment: RepositoryEnvironment,
        collection: str,
        owner: Callable[[object], object],
        method: str,
        arguments: dict[str, object],
        kind: str,
        item_id: str,
    ) -> None:
        """The event id is checked with the same shape as the tenant id.

        Args:
            environment: The fake environment.
            collection: The collection the read targets.
            owner: The repository class.
            method: The read method.
            arguments: Its arguments.
            kind: The ``kind`` the warn must carry.
            item_id: The item id the warn must carry.

        """
        environment.database.seed(
            collection,
            _document_for(collection) | {"eventId": ObjectId(OTHER_EVENT_ID)},
        )
        tenant, _ = _handles(environment)
        instance = owner(tenant)
        read: Callable[..., Awaitable[object]] = getattr(instance, method)

        result = await read(**dict(arguments))

        assert result is None, "a cross-event document must be refused as if absent"
        mismatches = [
            record
            for record in environment.sink.records
            if record.event == "security.tenant_mismatch"
        ]
        assert len(mismatches) == 1
        assert mismatches[0].level == "warn"
        assert mismatches[0].kind == kind
        assert mismatches[0].item_id == item_id


class TestEveryReadIsAValidatedModel:
    """U5 — no repository returns a raw mapping."""

    @pytest.mark.parametrize("call", READ_CALLS, ids=[call.label for call in READ_CALLS])
    async def test_a_read_returns_its_validated_model(
        self, environment: RepositoryEnvironment, call: Call
    ) -> None:
        """The answer is the model instance, never the document that produced it.

        Args:
            environment: The fake environment.
            call: The enumerated read.

        """
        environment.database.seed(call.collection, _document_for(call.collection))

        result = await _invoke(call, environment)

        assert call.model is not None
        assert type(result) is call.model, (
            f"{call.label} returned {type(result).__name__}, which is not the read model "
            f"{call.model.__name__}"
        )

    async def test_a_document_shape_that_drifted_fails_loudly(
        self, environment: RepositoryEnvironment
    ) -> None:
        """A missing contract field is a validation error, not a silent ``None``.

        Args:
            environment: The fake environment.

        """
        document = _document_for(EVENT_IMAGES)
        document.pop("faceCount")
        environment.database.seed(EVENT_IMAGES, document)
        tenant, _ = _handles(environment)

        with pytest.raises(ValidationError) as caught:
            await EventImagesRepository(tenant).get(IMAGE_ID, event_id=EVENT_ID)

        assert any(error["loc"] == ("face_count",) for error in caught.value.errors()), (
            f"the failure must name the missing field, got {caught.value.errors()}"
        )

    async def test_a_field_the_control_plane_added_is_ignored(
        self, environment: RepositoryEnvironment
    ) -> None:
        """Read models are forward-compatible (conventions §4).

        Args:
            environment: The fake environment.

        """
        environment.database.seed(EVENT_IMAGES, _document_for(EVENT_IMAGES) | {"brandNewField": 1})
        tenant, _ = _handles(environment)

        result = await EventImagesRepository(tenant).get(IMAGE_ID, event_id=EVENT_ID)

        assert isinstance(result, EventImageDoc)

    async def test_the_stored_object_id_is_decoded_to_its_hex_form(
        self, environment: RepositoryEnvironment
    ) -> None:
        """A BSON ``_id`` is not a contract value until it is decoded.

        Args:
            environment: The fake environment.

        """
        environment.database.seed(EVENT_IMAGES, _document_for(EVENT_IMAGES))
        tenant, _ = _handles(environment)

        result = await EventImagesRepository(tenant).get(IMAGE_ID, event_id=EVENT_ID)

        assert isinstance(result, EventImageDoc)
        assert result.id == IMAGE_ID
        assert result.tenant_id == TENANT_ID
        assert result.event_id == EVENT_ID


class TestTheWriteSurfaceIsClosed:
    """U7 — a repository writes only the paths conventions §1.2 lists."""

    @pytest.mark.parametrize("call", WRITE_CALLS, ids=[call.label for call in WRITE_CALLS])
    async def test_a_write_touches_only_the_closed_paths(
        self, environment: RepositoryEnvironment, call: Call
    ) -> None:
        """The failure message names the method and the offending field path.

        Args:
            environment: The fake environment.
            call: The enumerated write.

        """
        environment.database.seed(call.collection, _document_for(call.collection))
        await _invoke(call, environment)

        allowed = CLOSED_WRITE_SURFACE[call.collection]
        offenders: list[str] = []
        for entry in environment.database.collections[call.collection].calls:
            update = entry.update
            if update is None:
                continue
            for operator, payload in update.items():
                if operator not in WRITE_OPERATORS:
                    offenders.append(f"{operator} (whole-document operator)")
                    continue
                if not isinstance(payload, dict):
                    offenders.append(f"{operator} (payload is not a document)")
                    continue
                for path in payload:
                    if path in allowed:
                        continue
                    if any(path.startswith(prefix) for prefix in allowed if prefix.endswith(".")):
                        continue
                    offenders.append(path)

        assert offenders == [], (
            f"{call.label} wrote field paths outside conventions §1.2 for "
            f"{call.collection}: {sorted(set(offenders))}"
        )


class TestAZeroMatchWriteBranches:
    """U11 — a write that matched no stored document answers ``False``; it never raises.

    The value is ``matched_count > 0 or upserted_id is not None``, the driver's own
    branch: a plain update that matched nothing answers ``False``, while an upsert
    that inserted a new row answers ``True`` because the driver reports its
    ``upserted_id``. The caller never has to catch a zero-match outcome, and it can
    still tell an insert from a matched update if it wants to. The fake reports no
    ``upserted_id``, so the empty-collection branch below is the ``False`` one.
    """

    @pytest.mark.parametrize(
        "call", ZERO_MATCH_CALLS, ids=[call.label for call in ZERO_MATCH_CALLS]
    )
    async def test_a_write_that_matches_nothing_answers_false(
        self, environment: RepositoryEnvironment, call: Call
    ) -> None:
        """An empty collection must answer the caller's branch, not an exception.

        Args:
            environment: The fake environment.
            call: The enumerated write.

        """
        result = await _invoke(call, environment)

        assert result is False, (
            f"{call.label} must answer False when nothing matched, so the caller can branch; "
            f"got {result!r}"
        )

    @pytest.mark.parametrize(
        "call", ZERO_MATCH_CALLS, ids=[call.label for call in ZERO_MATCH_CALLS]
    )
    async def test_a_write_that_matches_one_answers_true(
        self, environment: RepositoryEnvironment, call: Call
    ) -> None:
        """The first branch must be reachable, or the value is always false.

        Args:
            environment: The fake environment.
            call: The enumerated write.

        """
        environment.database.seed(call.collection, _document_for(call.collection))

        result = await _invoke(call, environment)

        assert result is True, f"{call.label} answered {result!r} for a matched write"


class TestLeaseInstantsComeFromTheClock:
    """U9 — a lease instant is the injected clock's, not a nearby wall-clock read."""

    async def test_a_claim_expiry_is_the_injected_instant(
        self, environment: RepositoryEnvironment
    ) -> None:
        """The claimed expiry must be the clock's instant plus the lease.

        Args:
            environment: The fake environment.

        """
        environment.database.seed(EVENT_IMAGES, _document_for(EVENT_IMAGES))
        tenant, _ = _handles(environment)

        await EventImagesRepository(tenant).claim(
            IMAGE_ID, event_id=EVENT_ID, worker_id=WORKER_ID, lease=LEASE
        )

        recorded = environment.database.collections[EVENT_IMAGES].calls
        assert len(recorded) == 1
        update = recorded[0].update or {}
        set_fields = update.get("$set", {})
        assert isinstance(set_fields, dict)
        assert set_fields.get("processing.leaseExpiresAt") == INSTANT + LEASE, (
            "the claimed expiry must be the injected instant plus the lease, got "
            f"{set_fields.get('processing.leaseExpiresAt')!r}"
        )
        assert INSTANT in _instants(recorded[0].filter), (
            "the claim filter must compare the stored expiry against the injected instant, got "
            f"{dict(recorded[0].filter)!r}"
        )


def _instants(value: object) -> set[object]:
    """Return every datetime nested inside a filter.

    Args:
        value: A filter, a list or a scalar.

    Returns:
        The datetimes the structure carries.

    """
    if isinstance(value, datetime):
        return {value}
    if isinstance(value, dict):
        found: set[object] = set()
        for item in value.values():
            found |= _instants(item)
        return found
    if isinstance(value, (list, tuple)):
        found = set()
        for item in value:
            found |= _instants(item)
        return found
    return set()


class TestTheRepositoryEdgeNeverRendersTheConnectionString:
    """U8 — a driver failure carrying the URI must not reach the caller or a line."""

    async def test_a_driver_failure_surfaces_without_the_credential(
        self, environment: RepositoryEnvironment
    ) -> None:
        """The classification survives, the connection string does not.

        Args:
            environment: The fake environment.

        """
        environment.database.fail(
            EVENT_IMAGES,
            ServerSelectionTimeoutError(f"connection refused: {FAILING_URI}"),
        )
        tenant, _ = _handles(environment)

        with pytest.raises(ClassifiedError) as caught:
            await EventImagesRepository(tenant).get(IMAGE_ID, event_id=EVENT_ID)

        error = caught.value
        assert error.code is ErrorCode.internal_error, (
            f"an unclassified repository failure is a retryable internal_error, got {error.code!r}"
        )
        assert FORBIDDEN_FRAGMENT not in str(error), (
            "the raised failure rendered the MongoDB credential"
        )
        assert "mongodb://" not in str(error), (
            f"the raised failure rendered the connection string: {error}"
        )
        rendered = " ".join(record.model_dump_json() for record in environment.sink.records)
        assert FORBIDDEN_FRAGMENT not in rendered, "a log line rendered the MongoDB credential"
        errors = [record for record in environment.sink.records if record.level == "error"]
        assert len(errors) == 1, (
            f"a failed repository call logs exactly one error line, got {len(errors)}"
        )
        assert errors[0].err is not None, "the error line must carry the failure object"
        assert errors[0].err.get("type") == "ServerSelectionTimeoutError"


#: The boot context a composition root hands a repository handle: the two process
#: fields and no item scope at all (ADR-0029).
BOOT_TRACE_ID = "trace-at-boot"
BOOT_WORKER_ID = "worker-at-boot"

#: The trace the item's entry binds from its envelope, so every line below it
#: names the item and not the boot (ADR-0029).
ITEM_TRACE_ID = "trace-of-the-item"


def _boot_handle(database: FakeDatabase) -> tuple[MemorySink, TenantRepository]:
    """Build the boot-shaped logger and this tenant's handle over a fake driver.

    Args:
        database: The fake driver the handle reads through.

    Returns:
        The sink the handle's lines land in, and the handle itself.

    """
    sink = MemorySink()
    logger = Logger(
        sink,
        "trace",
        {"traceId": BOOT_TRACE_ID, "workerId": BOOT_WORKER_ID},
    )
    return sink, tenant_repo(TENANT_ID, database, clock=FixedInstantClock(INSTANT), logger=logger)


def _item_bound_handle(
    database: FakeDatabase, envelope: QueueEnvelope
) -> tuple[MemorySink, TenantRepository]:
    """Build the shipped path's handle: the item's bind, then this tenant's repo.

    ``runtime/service.py`` binds the process logger to the claimed envelope with
    ``item_logger`` and hands the child to ``tenant_repo``, so the handle's
    logger already names the item's trace, tenant and event before the handle
    binds the tenant again.

    Args:
        database: The fake driver the handle reads through.
        envelope: The claimed item's pointer message.

    Returns:
        The sink the handle's lines land in, and the handle itself.

    """
    sink = MemorySink()
    process = Logger(
        sink,
        "trace",
        {"traceId": BOOT_TRACE_ID, "workerId": BOOT_WORKER_ID},
    )
    bound = item_logger(process, envelope)
    return sink, tenant_repo(
        envelope.tenant_id, database, clock=FixedInstantClock(INSTANT), logger=bound
    )


def _mismatches(sink: MemorySink) -> list[LogRecord]:
    """Return every ``security.tenant_mismatch`` line a read emitted.

    Args:
        sink: The recording sink the handle wrote through.

    Returns:
        The matching records, in emission order.

    """
    return [record for record in sink.records if record.event == "security.tenant_mismatch"]


class TestTheMismatchLineNamesTheHandleScope:
    """P4 (ADR-0029) — a foreign document warns once, naming the handle's scope.

    The composition root hands every tenant-scoped handle the process logger, which
    carries no ``tenantId``. A foreign-tenant document must still be skipped as if
    absent, with one ``warn security.tenant_mismatch`` naming the scope the handle
    read under; without the bind the port refuses the record and the item crashes
    instead of skipping.
    """

    async def test_an_event_scoped_read_names_its_tenant_and_its_event(self) -> None:
        """The read answers ``None`` and the one warn names the tenant and the event."""
        database = FakeDatabase()
        database.seed(
            EVENT_IMAGES,
            documents.build_event_image_document() | {"tenantId": OTHER_TENANT_ID},
        )
        sink, handle = _boot_handle(database)

        result = await EventImagesRepository(handle).get(IMAGE_ID, event_id=EVENT_ID)

        assert result is None, "a cross-tenant document must be refused as if absent"
        mismatches = _mismatches(sink)
        assert len(mismatches) == 1, (
            f"exactly one security.tenant_mismatch line is required, got {len(mismatches)}"
        )
        record = mismatches[0]
        assert record.level == "warn"
        assert record.tenant_id == TENANT_ID, (
            "the line names the tenant the handle read under; got "
            f"{record.tenant_id!r} for {TENANT_ID!r}"
        )
        assert record.event_id == EVENT_ID, (
            f"the line names the event the read was scoped to; got {record.event_id!r}"
        )
        assert record.kind == "event_image"
        assert record.item_id == IMAGE_ID
        assert record.trace_id == BOOT_TRACE_ID
        assert OTHER_TENANT_ID not in record.model_dump_json(), (
            "the mismatch line must not carry the other tenant's id, or the log enumerates tenants"
        )

    async def test_an_eventless_asset_read_names_the_tenant_and_no_item_scope(self) -> None:
        """An asset has no event, so its one warn names the tenant and nothing item-scoped.

        ``MediaAssetDoc`` carries no ``eventId`` (schema §16.1): an asset is
        content-addressed and shared across a tenant's events, so the read takes a
        content hash and no event. The port refuses a record that names ``kind`` or
        ``itemId`` without ``eventId``, so the shape required here is the handle's
        ``tenantId`` and no item scope. The alternative — a required ``event_id``
        on this read — is rejected, because it would make one shared asset
        invisible to every event but the one that happened to upload it.
        """
        database = FakeDatabase()
        database.seed(
            MEDIA_ASSETS,
            documents.build_media_asset_document(contentHash=CONTENT_HASH)
            | {"tenantId": OTHER_TENANT_ID},
        )
        sink, handle = _boot_handle(database)

        result = await MediaAssetsRepository(handle).get_by_content_hash(CONTENT_HASH)

        assert result is None, "an asset another tenant stored must be refused as absent"
        mismatches = _mismatches(sink)
        assert len(mismatches) == 1, (
            f"exactly one security.tenant_mismatch line is required, got {len(mismatches)}"
        )
        record = mismatches[0]
        assert record.level == "warn"
        assert record.tenant_id == TENANT_ID, (
            "an eventless read still names the tenant it was scoped to; got "
            f"{record.tenant_id!r} for {TENANT_ID!r}"
        )
        assert record.event_id is None, "an asset read has no event to name"
        assert record.kind is None, (
            "a line that cannot name its event may not name its kind, or the port refuses "
            f"the record; got kind={record.kind!r}"
        )
        assert record.item_id is None, (
            f"a line that cannot name its event may not name its item; got {record.item_id!r}"
        )
        assert record.trace_id == BOOT_TRACE_ID

    async def test_an_item_bound_eventless_asset_read_keeps_the_binds_event(self) -> None:
        """The handle the worker ships names the item's event even with no event scope.

        ``runtime/service.py`` builds the handle from ``item_logger``, so its
        logger already carries the envelope's ``traceId``, ``tenantId`` and
        ``eventId``. ``MediaAssetDoc`` has no ``eventId``, so the read takes no
        event scope and the mismatch branch omits ``kind`` and ``itemId`` — but
        the bind still names the event, and the port only refuses an
        item-scoped field that has no event, never an event with no item. A
        handle rebuilt from the process logger would strip the bind silently, so
        the line is pinned here for what it carries, not only for what it omits.
        """
        database = FakeDatabase()
        database.seed(
            MEDIA_ASSETS,
            documents.build_media_asset_document(contentHash=CONTENT_HASH)
            | {"tenantId": OTHER_TENANT_ID},
        )
        envelope = build_queue_envelope(
            tenant_id=TENANT_ID,
            event_id=EVENT_ID,
            trace_id=ITEM_TRACE_ID,
        )
        sink, handle = _item_bound_handle(database, envelope)

        result = await MediaAssetsRepository(handle).get_by_content_hash(CONTENT_HASH)

        assert result is None, "an asset another tenant stored must be refused as absent"
        mismatches = _mismatches(sink)
        assert len(mismatches) == 1, (
            f"exactly one security.tenant_mismatch line is required, got {len(mismatches)}"
        )
        record = mismatches[0]
        assert record.level == "warn"
        assert record.trace_id == ITEM_TRACE_ID, (
            "the line names the item's trace, not the process logger's; got "
            f"{record.trace_id!r} for {ITEM_TRACE_ID!r}"
        )
        assert record.tenant_id == TENANT_ID, (
            "the line names the tenant the handle read under; got "
            f"{record.tenant_id!r} for {TENANT_ID!r}"
        )
        assert record.event_id == EVENT_ID, (
            "the item's bind supplies the event, and the eventless branch drops only the "
            f"item scope; got eventId={record.event_id!r} for {EVENT_ID!r}"
        )
        assert record.kind is None, f"an eventless read names no kind; got kind={record.kind!r}"
        assert record.item_id is None, (
            "an eventless read must not name an item, because the asset is shared across "
            f"the tenant's events; got itemId={record.item_id!r}"
        )
        assert OTHER_TENANT_ID not in record.model_dump_json(), (
            "the mismatch line must not carry the other tenant's id, or the log enumerates tenants"
        )
