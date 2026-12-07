"""I1 to I4 — the repository against a real replica set, never a mock.

Contract: `docs/CONVENTIONS.md` §3 — "MongoDB integration tests run against a real
replica set, never a mock — multi-document transactions and
``findOneAndUpdate`` semantics are the thing under test."

The fixtures of ``tests/integration/conftest.py`` gate this module on the compose
stack and empty every collection before and after each test, so every document is
this test's own. I4 is the isolation proof the card names: a document seeded under
a second tenant must be invisible to every method, on a server that evaluates the
filter rather than a fake that records it.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from bson import ObjectId
from factories import mongo as documents
from fakes.mongo import FixedInstantClock
from fixtures.services import mint_identities, replica_set_uri
from openpic_worker.contracts.work_items import ProfileStatus
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    EVENT_IMAGES,
    FACE_MATCHES,
    IMAGE_FACES,
    MEDIA_ASSETS,
    SELFIES,
)
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.face_matches import FaceMatchesRepository
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.media_assets import MediaAssetsRepository
from openpic_worker.repositories.profiles import ProfilesRepository
from openpic_worker.repositories.selfies import SelfiesRepository
from pymongo import ASCENDING, AsyncMongoClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.services import Identities
    from openpic_worker.repositories.base import TenantRepository
    from pymongo.asynchronous.database import AsyncDatabase

pytestmark = pytest.mark.integration

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: The instant the injected clock answers.
INSTANT = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

#: The lease the claim path asks for.
LEASE = timedelta(minutes=10)

#: The worker id every claim uses in this module.
WORKER_ID = "worker-under-test"

#: The number of concurrent claimers I2 races.
CLAIMER_COUNT = 8

#: The embedding the face upserts carry: 512 float32 values.
EMBEDDING = tuple(index / 512 for index in range(512))

#: The embedding space the schema documents.
SPACE_KEY = "arcface_r100_512"

#: The reply a claim answers with when nobody won the lease.
SKIP = None

#: The failure a spec raises between the two rows of one transaction.
SECOND_ROW_FAILED = "the second row failed"


@pytest.fixture
async def client() -> AsyncIterator[AsyncMongoClient[dict[str, object]]]:
    """Open the worker's own async client against the compose replica set.

    Yields:
        The client, closed when the test ends.

    """
    opened: AsyncMongoClient[dict[str, object]] = AsyncMongoClient(
        replica_set_uri(), serverSelectionTimeoutMS=5000, tz_aware=True
    )

    try:
        yield opened
    finally:
        await opened.close()


@pytest.fixture
async def database(client: AsyncMongoClient[dict[str, object]]) -> AsyncDatabase[dict[str, object]]:
    """Return the async database handle the repositories are built from.

    Args:
        client: The async client.

    Returns:
        The database handle.

    """
    return client[MONGO_DATABASE]


@pytest.fixture
def identities() -> Identities:
    """Return a fresh tenant/event pair, so no test reaches another's documents.

    Returns:
        The minted pair.

    """
    return mint_identities()


def _handle(database: AsyncDatabase[dict[str, object]], tenant_id: str) -> TenantRepository:
    """Build a tenant-scoped handle over the real database.

    Args:
        database: The database handle.
        tenant_id: The tenant the handle is bound to.

    Returns:
        The handle a repository is constructed from.

    """
    logger = Logger(MemorySink(), "info", {"traceId": "trace-under-test", "workerId": WORKER_ID})
    return tenant_repo(tenant_id, database, clock=FixedInstantClock(INSTANT), logger=logger)


class TestAMultiDocumentTransactionIsAtomic:
    """I1 — the selfie arm's two rows commit together or not at all."""

    async def test_the_two_rows_commit_together(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """A match row and the profile's count are one unit of work.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        profile = documents.build_attendee_event_profile_document(
            tenantId=identities.tenant_id,
            eventId=_object_id(identities.event_id),
            matchCount=0,
        )
        await database[ATTENDEE_EVENT_PROFILES].insert_one(profile)
        handle = _handle(database, identities.tenant_id)
        matches = FaceMatchesRepository(handle)
        profiles = ProfilesRepository(handle)

        async with handle.transaction() as session:
            assert (
                await matches.upsert_match(
                    documents.hex_id("profile"),
                    event_id=identities.event_id,
                    image_id=documents.hex_id("event-image"),
                    face_index=0,
                    similarity=0.512,
                    space_key=SPACE_KEY,
                    model_key="arcface_r100_512",
                    session=session,
                )
                is True
            )
            assert (
                await profiles.write_match_projection(
                    documents.hex_id("profile"),
                    event_id=identities.event_id,
                    active_selfie_id=documents.hex_id("selfie"),
                    status=ProfileStatus.ready,
                    match_count=1,
                    last_match_run_at=INSTANT,
                    session=session,
                )
                is True
            )

        assert await database[FACE_MATCHES].count_documents({}) == 1
        stored = await database[ATTENDEE_EVENT_PROFILES].find_one({})
        assert stored is not None
        assert stored["matchCount"] == 1

    async def test_a_failure_aborts_both_rows(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """A failure after the first write must leave no row behind.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        profile = documents.build_attendee_event_profile_document(
            tenantId=identities.tenant_id,
            eventId=_object_id(identities.event_id),
            matchCount=0,
        )
        await database[ATTENDEE_EVENT_PROFILES].insert_one(profile)
        handle = _handle(database, identities.tenant_id)
        matches = FaceMatchesRepository(handle)

        with pytest.raises(RuntimeError, match=SECOND_ROW_FAILED):
            async with handle.transaction() as session:
                await matches.upsert_match(
                    documents.hex_id("profile"),
                    event_id=identities.event_id,
                    image_id=documents.hex_id("event-image"),
                    face_index=0,
                    similarity=0.512,
                    space_key=SPACE_KEY,
                    model_key="arcface_r100_512",
                    session=session,
                )
                raise RuntimeError(SECOND_ROW_FAILED)

        assert await database[FACE_MATCHES].count_documents({}) == 0, (
            "a transaction that raised must leave the first row uncommitted"
        )


class TestAClaimHasOneWinner:
    """I2 — ``findOneAndUpdate`` under eight concurrent claimers."""

    async def test_eight_claimers_produce_one_winner(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """Exactly one claimer must win the lease; the other seven skip.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        document = documents.build_event_image_document(
            tenantId=identities.tenant_id, eventId=_object_id(identities.event_id)
        )
        await database[EVENT_IMAGES].insert_one(document)
        repository = EventImagesRepository(_handle(database, identities.tenant_id))

        results = await asyncio.gather(
            *[
                repository.claim(
                    documents.hex_id("event-image"),
                    event_id=identities.event_id,
                    worker_id=WORKER_ID,
                    lease=LEASE,
                )
                for _ in range(CLAIMER_COUNT)
            ]
        )

        winners = [result for result in results if result is not SKIP]
        skips = [result for result in results if result is SKIP]
        assert len(winners) == 1, f"exactly one claimer may win, got {len(winners)}"
        assert len(skips) == CLAIMER_COUNT - 1, (
            f"the other {CLAIMER_COUNT - 1} claimers must skip silently, got {len(skips)}"
        )


class TestTheUpsertPathIsIdempotent:
    """I3 — a unique-index collision is benign control flow, not a failure."""

    async def test_concurrent_face_upserts_leave_one_row(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """The documented unique key makes every re-run idempotent.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        await database[IMAGE_FACES].create_index(
            [("imageId", ASCENDING), ("faceIndex", ASCENDING)], unique=True
        )
        repository = ImageFacesRepository(_handle(database, identities.tenant_id))

        results = await asyncio.gather(
            *[
                repository.upsert_face(
                    documents.hex_id("event-image"),
                    event_id=identities.event_id,
                    face_index=0,
                    box=(0.1, 0.2, 0.3, 0.4),
                    det_score=0.99,
                    embedding=EMBEDDING,
                    space_key=SPACE_KEY,
                )
                for _ in range(CLAIMER_COUNT)
            ]
        )

        assert all(result is True for result in results), (
            f"every upsert must answer True after the retry, got {results}"
        )
        assert await database[IMAGE_FACES].count_documents({}) == 1


class TestASecondTenantIsInvisible:
    """I4 — the isolation proof: a foreign document is untouched by every method.

    Every row is seeded in the shipped control plane's types — a string
    ``tenantId`` and ObjectId references — because a fixture that stores a hex
    string where production stores an ObjectId rewards a filter that matches
    nothing in production.
    """

    async def test_a_foreign_work_item_is_invisible_to_every_read(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """No read may answer the other tenant's document.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        foreign = mint_identities()
        assert foreign.tenant_id != identities.tenant_id
        image_id = documents.hex_id("event-image")
        selfie_id = documents.hex_id("selfie")
        profile_id = documents.hex_id("profile")
        await _seed_work_item(
            database,
            tenant_id=foreign.tenant_id,
            event_id=identities.event_id,
            image_id=image_id,
            selfie_id=selfie_id,
            profile_id=profile_id,
        )
        handle = _handle(database, identities.tenant_id)

        assert (
            await EventImagesRepository(handle).get(image_id, event_id=identities.event_id) is None
        )
        assert await SelfiesRepository(handle).get(selfie_id, event_id=identities.event_id) is None
        assert (
            await ProfilesRepository(handle).get(profile_id, event_id=identities.event_id) is None
        )
        assert (
            await MediaAssetsRepository(handle).get_by_content_hash(documents.CONTENT_HASH) is None
        )

    async def test_a_foreign_work_item_refuses_every_lease_and_write(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """A zero-match claim or write must answer, never touch the other tenant's row.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        foreign = mint_identities()
        image_id = documents.hex_id("event-image")
        selfie_id = documents.hex_id("selfie")
        profile_id = documents.hex_id("profile")
        await _seed_work_item(
            database,
            tenant_id=foreign.tenant_id,
            event_id=identities.event_id,
            image_id=image_id,
            selfie_id=selfie_id,
            profile_id=profile_id,
        )
        handle = _handle(database, identities.tenant_id)
        images = EventImagesRepository(handle)
        selfies = SelfiesRepository(handle)
        profiles = ProfilesRepository(handle)

        assert (
            await images.claim(
                image_id, event_id=identities.event_id, worker_id=WORKER_ID, lease=LEASE
            )
            is SKIP
        )
        assert (
            await images.renew_lease(
                image_id, event_id=identities.event_id, worker_id=WORKER_ID, lease=LEASE
            )
            is False
        )
        assert (
            await images.set_face_count(image_id, event_id=identities.event_id, face_count=9)
            is False
        )
        assert (
            await selfies.claim(
                selfie_id, event_id=identities.event_id, worker_id=WORKER_ID, lease=LEASE
            )
            is SKIP
        )
        assert (
            await selfies.renew_lease(
                selfie_id, event_id=identities.event_id, worker_id=WORKER_ID, lease=LEASE
            )
            is False
        )
        assert (
            await selfies.store_embedding(
                selfie_id,
                event_id=identities.event_id,
                worker_id=WORKER_ID,
                embedding=EMBEDDING,
                space_key=SPACE_KEY,
            )
            is False
        )
        assert (
            await profiles.write_match_projection(
                profile_id,
                event_id=identities.event_id,
                active_selfie_id=selfie_id,
                status=ProfileStatus.ready,
                match_count=1,
                last_match_run_at=INSTANT,
            )
            is False
        )

        stored_image = await database[EVENT_IMAGES].find_one({"_id": _object_id(image_id)})
        assert stored_image is not None
        assert stored_image["tenantId"] == foreign.tenant_id
        assert stored_image["faceCount"] == 0, "a foreign write leaked into the other tenant's row"
        processing = stored_image["processing"]
        assert isinstance(processing, dict)
        assert processing["status"] == "queued"
        assert processing["leaseExpiresAt"] is None
        assert processing["attempts"] == 0
        assert processing["workerId"] is None

        stored_selfie = await database[SELFIES].find_one({"_id": _object_id(selfie_id)})
        assert stored_selfie is not None
        assert stored_selfie["tenantId"] == foreign.tenant_id
        assert "embedding" not in stored_selfie, (
            "a foreign embedding write reached the other tenant"
        )
        selfie_processing = stored_selfie["processing"]
        assert isinstance(selfie_processing, dict)
        assert selfie_processing["status"] == "queued"
        assert selfie_processing["leaseExpiresAt"] is None
        assert selfie_processing["workerId"] is None

        stored_profile = await database[ATTENDEE_EVENT_PROFILES].find_one(
            {"_id": _object_id(profile_id)}
        )
        assert stored_profile is not None
        assert stored_profile["tenantId"] == foreign.tenant_id
        assert stored_profile["status"] == "processing"
        assert stored_profile["matchCount"] == 0
        assert stored_profile["lastMatchRunAt"] is None

        for collection in (EVENT_IMAGES, SELFIES, ATTENDEE_EVENT_PROFILES):
            assert await database[collection].count_documents({}) == 1, (
                f"{collection} must hold only the foreign row: a zero-match write may not insert"
            )

    async def test_a_foreign_work_item_is_never_updated_by_an_upsert(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """An upsert inserts this tenant's row; it never rewrites the other tenant's.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        foreign = mint_identities()
        image_id = documents.hex_id("event-image")
        selfie_id = documents.hex_id("selfie")
        profile_id = documents.hex_id("profile")
        # This proof isolates the tenant predicate. The shipped unique key on
        # {imageId, faceIndex} would refuse this tenant's insert after the foreign
        # row took that key, and I3 owns the collision path; dropping the indexes
        # keeps the two specs independent of the order they run in.
        await database[IMAGE_FACES].drop_indexes()
        await database[FACE_MATCHES].drop_indexes()
        await _seed_work_item(
            database,
            tenant_id=foreign.tenant_id,
            event_id=identities.event_id,
            image_id=image_id,
            selfie_id=selfie_id,
            profile_id=profile_id,
        )
        handle = _handle(database, identities.tenant_id)

        assert (
            await ImageFacesRepository(handle).upsert_face(
                image_id,
                event_id=identities.event_id,
                face_index=0,
                box=(0.5, 0.5, 0.5, 0.5),
                det_score=0.5,
                embedding=EMBEDDING,
                space_key=SPACE_KEY,
            )
            is True
        ), "the upsert must insert this tenant's row, never update the foreign one"
        assert (
            await FaceMatchesRepository(handle).upsert_match(
                profile_id,
                event_id=identities.event_id,
                image_id=image_id,
                face_index=0,
                similarity=0.25,
                space_key=SPACE_KEY,
                model_key="arcface_r100_512",
            )
            is True
        ), "the upsert must insert this tenant's row, never update the foreign one"

        foreign_faces = await database[IMAGE_FACES].find({"tenantId": foreign.tenant_id}).to_list()
        assert len(foreign_faces) == 1, (
            "a foreign upsert modified or removed the other tenant's face"
        )
        assert foreign_faces[0]["bbox"] == {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}
        assert foreign_faces[0]["detScore"] == 0.99
        assert foreign_faces[0]["vectors"] == {}

        foreign_matches = (
            await database[FACE_MATCHES].find({"tenantId": foreign.tenant_id}).to_list()
        )
        assert len(foreign_matches) == 1, (
            "a foreign upsert modified or removed the other tenant's match"
        )
        assert foreign_matches[0]["similarity"] == 0.512
        assert foreign_matches[0]["hiddenAt"] is None

        for collection in (IMAGE_FACES, FACE_MATCHES):
            assert (
                await database[collection].count_documents({"tenantId": identities.tenant_id}) == 1
            ), f"{collection} must hold the row this tenant's upsert inserted"
            assert await database[collection].count_documents({}) == 2, (
                f"{collection} must hold the foreign row and this tenant's row, nothing else"
            )

    async def test_a_local_work_item_is_visible_through_the_same_reads(
        self, database: AsyncDatabase[dict[str, object]], identities: Identities
    ) -> None:
        """A row this tenant owns must be found by the very same filters.

        Without this control the foreign-document assertions above would also pass
        for a filter that matches nothing at all — the failure mode a string
        ``eventId`` in the fixture used to hide.

        Args:
            database: The database handle.
            identities: The tenant/event pair.

        """
        image_id = documents.hex_id("local-event-image")
        selfie_id = documents.hex_id("local-selfie")
        profile_id = documents.hex_id("local-profile")
        await _seed_work_item(
            database,
            tenant_id=identities.tenant_id,
            event_id=identities.event_id,
            image_id=image_id,
            selfie_id=selfie_id,
            profile_id=profile_id,
        )
        handle = _handle(database, identities.tenant_id)

        image = await EventImagesRepository(handle).get(image_id, event_id=identities.event_id)
        selfie = await SelfiesRepository(handle).get(selfie_id, event_id=identities.event_id)
        profile = await ProfilesRepository(handle).get(profile_id, event_id=identities.event_id)
        asset = await MediaAssetsRepository(handle).get_by_content_hash(documents.CONTENT_HASH)

        assert image is not None, "a row this tenant owns must be readable"
        assert image.id == image_id
        assert selfie is not None, "a row this tenant owns must be readable"
        assert selfie.id == selfie_id
        assert profile is not None, "a row this tenant owns must be readable"
        assert profile.id == profile_id
        assert asset is not None, "a row this tenant owns must be readable"


async def _seed_work_item(
    database: AsyncDatabase[dict[str, object]],
    *,
    tenant_id: str,
    event_id: str,
    image_id: str,
    selfie_id: str,
    profile_id: str,
) -> None:
    """Seed one document per tenant-scoped collection, in the control plane's types.

    Args:
        database: The database handle.
        tenant_id: The string tenant the rows belong to.
        event_id: The 24-hex event id; stored as an ``ObjectId``, as production does.
        image_id: The 24-hex event-image id.
        selfie_id: The 24-hex selfie id.
        profile_id: The 24-hex attendee profile id.

    """
    stored_event = ObjectId(event_id)
    await database[EVENT_IMAGES].insert_one(
        documents.build_event_image_document(
            _id=ObjectId(image_id), tenantId=tenant_id, eventId=stored_event
        )
    )
    await database[SELFIES].insert_one(
        documents.build_selfie_document(
            _id=ObjectId(selfie_id), tenantId=tenant_id, eventId=stored_event
        )
    )
    await database[IMAGE_FACES].insert_one(
        documents.build_image_face_document(
            tenantId=tenant_id, eventId=stored_event, imageId=ObjectId(image_id)
        )
    )
    await database[FACE_MATCHES].insert_one(
        documents.build_face_match_document(
            tenantId=tenant_id,
            eventId=stored_event,
            profileId=ObjectId(profile_id),
            imageId=ObjectId(image_id),
        )
    )
    await database[ATTENDEE_EVENT_PROFILES].insert_one(
        documents.build_attendee_event_profile_document(
            _id=ObjectId(profile_id), tenantId=tenant_id, eventId=stored_event
        )
    )
    await database[MEDIA_ASSETS].insert_one(
        documents.build_media_asset_document(tenantId=tenant_id, refCount=7)
    )


def _object_id(value: str) -> ObjectId:
    """Return the BSON ``ObjectId`` a 24-hex identifier spells.

    Args:
        value: The hexadecimal identifier.

    Returns:
        The driver's object id.

    """
    return ObjectId(value)
