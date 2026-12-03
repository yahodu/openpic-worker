"""I1 to I6 — the claim race, the sweep's reclaim, and the rows the predicate hides.

Contract: `docs/CONVENTIONS.md` §3 — "MongoDB integration tests run against a real
replica set, never a mock — multi-document transactions and ``findOneAndUpdate``
semantics are the thing under test" — and `docs/API Contract.md` §10.3.1: the
claim is "atomic, safe with N concurrent workers", an expired lease is claimable
again, and "a renewal whose filter includes ``processing.workerId == self`` and
matches zero documents means the lease was reclaimed by the sweep — the worker
must abandon the item immediately without writing results".

The unit layer pins the filter and the update as text; this module pins what only
a server can answer: that two claimers of one row produce exactly one winner, that
the loser observes the winner's ``workerId`` on its next read, that an expired
lease is claimable by a different worker with the attempt count advanced, that a
renewal after a reclaim matches nothing and leaves the row **byte-identical**, that
the predicate excludes the two terminal states, and that a row of another tenant,
another event or another worker's live lease is the same silent skip — the loser's
silence measured, not just the winner's count.

Every document is this test's own: ``tests/integration/conftest.py`` truncates
every collection before and after each item, and ``identities`` mints a fresh
tenant and event per test.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

import pytest
from bson import BSON, ObjectId
from factories import build_queue_envelope
from factories import mongo as documents
from factories.mongo import build_processing
from fakes.mongo import FixedInstantClock
from fixtures.log_records import logged_text, records_for
from fixtures.services import mint_identities, replica_set_uri
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.claim import claim_item
from openpic_worker.pipeline.lease import LeaseGuard, LeaseLostError
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.collections import EVENT_IMAGES, SELFIES
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.selfies import SelfiesRepository
from openpic_worker.runtime.config_channel import LiveConfig
from pymongo import AsyncMongoClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.services import Identities
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.work_items import EventImageDoc, SelfieDoc
    from openpic_worker.repositories.base import TenantRepository
    from pymongo.asynchronous.database import AsyncDatabase

pytestmark = pytest.mark.integration

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: The instant the injected clock answers, so every expiry is exact.
INSTANT = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

#: The lease window the live configuration carries.
LEASE_MINUTES = 7

#: The configured window as the timedelta a claim writes.
LEASE_WINDOW = timedelta(minutes=LEASE_MINUTES)

#: The two workers the race pits against each other.
WORKER_A = "worker-race-a"
WORKER_B = "worker-race-b"

#: The embedding space the fixture documents live in.
SPACE_KEY = documents.SPACE_KEY

#: The senders per kind, so one module covers both arms' collections.
_KIND_LABEL = {QueueKind.event_image: "event_image", QueueKind.selfie: "selfie"}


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
async def database(
    client: AsyncMongoClient[dict[str, object]],
) -> AsyncDatabase[dict[str, object]]:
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


@pytest.fixture
def config() -> LiveConfig:
    """Return the live configuration one heartbeat answer would apply.

    Returns:
        The channel configuration the claim and the renewal read.

    """
    return LiveConfig(
        active_space_key=SPACE_KEY,
        lease_minutes=LEASE_MINUTES,
        max_attempts=5,
        pause_requested=False,
    )


class TestTheClaimRace:
    """I1 — two claimers, one row, exactly one winner."""

    async def test_two_claimers_leave_exactly_one_winner_and_one_silent_loser(
        self,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        config: LiveConfig,
    ) -> None:
        """The winner takes the lease; the loser observes it on its next read.

        Args:
            database: The database handle.
            identities: The tenant/event pair.
            config: The live configuration.

        """
        item_id = documents.hex_id("race-image")
        await database[EVENT_IMAGES].insert_one(
            _document(QueueKind.event_image, identities, item_id)
        )
        envelope = _envelope(QueueKind.event_image, identities, item_id)
        first = _handle(database, identities, WORKER_A)
        second = _handle(database, identities, WORKER_B)

        claims = await asyncio.gather(
            _claim(EventImagesRepository(first), envelope, config, WORKER_A, identities),
            _claim(EventImagesRepository(second), envelope, config, WORKER_B, identities),
        )

        winners = [claim for claim in claims if claim is not None]
        assert len(winners) == 1, (
            f"exactly one claimer may win a live lease, got {len(winners)} winners "
            f"{[claim.processing.worker_id for claim in winners]!r}"
        )
        winner = winners[0]
        loser_handle = second if claims[0] is not None else first
        stored = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert stored is not None
        processing = _processing(stored)
        assert processing["workerId"] == winner.processing.worker_id
        assert processing["attempts"] == 1

        observed = await EventImagesRepository(loser_handle).get(
            item_id, event_id=identities.event_id
        )
        assert observed is not None, "the loser must still be able to read the row"
        assert observed.processing.worker_id == winner.processing.worker_id, (
            "the loser observes the winner's workerId on its next read, got "
            f"{observed.processing.worker_id!r}"
        )


class TestTheExpiredLease:
    """I2 — an expired lease is claimable again, by a different worker."""

    async def test_an_expired_lease_is_claimable_by_another_worker(
        self,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        config: LiveConfig,
    ) -> None:
        """The second claimer takes over and the attempt count advances.

        Args:
            database: The database handle.
            identities: The tenant/event pair.
            config: The live configuration.

        """
        item_id = documents.hex_id("expired-image")
        await database[EVENT_IMAGES].insert_one(
            _document(
                QueueKind.event_image,
                identities,
                item_id,
                processing=build_processing(
                    status="processing",
                    attempts=1,
                    workerId=WORKER_A,
                    startedAt=INSTANT - LEASE_WINDOW,
                    leaseExpiresAt=INSTANT - timedelta(minutes=1),
                ),
            )
        )
        envelope = _envelope(QueueKind.event_image, identities, item_id)

        claimed = await _claim(
            EventImagesRepository(_handle(database, identities, WORKER_B)),
            envelope,
            config,
            WORKER_B,
            identities,
        )

        assert claimed is not None, "a lease that expired before now must be claimable again"
        assert claimed.processing.worker_id == WORKER_B
        assert claimed.processing.attempts == 2
        stored = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert stored is not None
        processing = _processing(stored)
        assert processing["workerId"] == WORKER_B
        assert processing["attempts"] == 2
        assert processing["leaseExpiresAt"] == INSTANT + LEASE_WINDOW


class TestTheReclaimedRow:
    """I3 — a renewal after the sweep reclaimed the row writes nothing."""

    async def test_a_renewal_after_the_reclaim_matches_nothing_and_leaves_the_row(
        self,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        config: LiveConfig,
    ) -> None:
        """Zero documents matched: the item is abandoned and the row is untouched.

        Args:
            database: The database handle.
            identities: The tenant/event pair.
            config: The live configuration.

        """
        item_id = documents.hex_id("reclaimed-image")
        await database[EVENT_IMAGES].insert_one(
            _document(
                QueueKind.event_image,
                identities,
                item_id,
                processing=build_processing(
                    status="processing",
                    attempts=1,
                    workerId=WORKER_A,
                    startedAt=INSTANT,
                    leaseExpiresAt=INSTANT + LEASE_WINDOW,
                ),
            )
        )
        envelope = _envelope(QueueKind.event_image, identities, item_id)
        handle = _handle(database, identities, WORKER_A)
        guard = LeaseGuard(
            repository=EventImagesRepository(handle),
            envelope=envelope,
            worker_id=WORKER_A,
            attempt=1,
            clock=FixedInstantClock(INSTANT),
            config=config,
            logger=_logger(identities, WORKER_A, MemorySink()),
        )
        # The sweep's reclaim: the row is queued again and carries no worker.
        await database[EVENT_IMAGES].update_one(
            {"_id": ObjectId(item_id)},
            {
                "$set": {
                    "processing.status": "queued",
                    "processing.workerId": None,
                    "processing.leaseExpiresAt": None,
                }
            },
        )
        before = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert before is not None

        with pytest.raises(LeaseLostError):
            await guard.renew_once()

        after = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert after is not None
        assert guard.lost is True
        assert BSON.encode(after) == BSON.encode(before), (
            "a renewal that matched nothing must leave the row byte-identical, so the sweep's "
            f"state is not rewritten; got {after!r}"
        )


class TestTheTerminalStates:
    """I4 — a done or failed row is never claimable, because the predicate says so."""

    @pytest.mark.parametrize("status", ["done", "failed"])
    @pytest.mark.parametrize(
        "kind", [QueueKind.event_image, QueueKind.selfie], ids=["event_image", "selfie"]
    )
    async def test_a_claim_on_a_finished_row_is_a_skip(
        self,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        config: LiveConfig,
        kind: QueueKind,
        status: str,
    ) -> None:
        """The terminal row is left exactly as it was, attempt count included.

        Args:
            database: The database handle.
            identities: The tenant/event pair.
            config: The live configuration.
            kind: The work kind the envelope names.
            status: The terminal state the row carries.

        """
        item_id = documents.hex_id(f"{_KIND_LABEL[kind]}-{status}")
        collection = _collection(kind)
        await database[collection].insert_one(
            _document(
                kind, identities, item_id, processing=build_processing(status=status, attempts=2)
            )
        )
        envelope = _envelope(kind, identities, item_id)

        claimed = await _claim(
            _repository(kind, _handle(database, identities, WORKER_A)),
            envelope,
            config,
            WORKER_A,
            identities,
        )

        assert claimed is None, (
            f"a {status} row is not claimable, because the predicate excludes it"
        )
        stored = await database[collection].find_one({"_id": ObjectId(item_id)})
        assert stored is not None
        processing = _processing(stored)
        assert processing["attempts"] == 2, (
            f"a skipped claim must not increment the attempt count, got {processing['attempts']}"
        )
        assert processing["workerId"] is None
        assert processing["status"] == status


class TestTheRowsThePredicateExcludes:
    """I5 and I6 — a foreign row and a live lease are the same silent skip.

    U2 and U3 pin these at the unit layer, where the fake now evaluates the claim
    predicate. This module pins the same behaviour where the **driver** evaluates
    it: a row of another tenant, a row of another event and a row under another
    worker's live lease must all answer ``None``, write nothing, and leave one
    ``debug`` skip — the loser's silence is a measured row here, not only I1's
    single-winner count.
    """

    @pytest.mark.parametrize("scope", ["tenant", "event"])
    async def test_a_row_of_another_scope_is_refused_as_absent(
        self,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        config: LiveConfig,
        scope: str,
    ) -> None:
        """The stored scope is a filter term, so the row is invisible and untouched.

        Args:
            database: The database handle.
            identities: The tenant/event pair the envelope carries.
            config: The live configuration.
            scope: Which stored value to disagree on.

        """
        foreign = mint_identities()
        item_id = documents.hex_id(f"foreign-{scope}")
        document = _document(
            QueueKind.event_image,
            identities,
            item_id,
            tenant_id=foreign.tenant_id if scope == "tenant" else None,
            event_id=foreign.event_id if scope == "event" else None,
        )
        await database[EVENT_IMAGES].insert_one(document)
        before = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert before is not None
        sink = MemorySink()

        claimed = await _claim(
            EventImagesRepository(_handle(database, identities, WORKER_A)),
            _envelope(QueueKind.event_image, identities, item_id),
            config,
            WORKER_A,
            identities,
            _logger(identities, WORKER_A, sink),
        )

        assert claimed is None, (
            f"a row of another {scope} must be refused as if absent, got {claimed!r}"
        )
        after = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert after is not None
        assert BSON.encode(after) == BSON.encode(before), (
            f"the claim of another {scope}'s row must leave it byte-identical, got {after!r}"
        )
        skipped = records_for(sink, "pipeline.item.skipped")
        assert len(skipped) == 1, (
            f"a refused row is one debug skip, got {[record.event for record in sink.records]}"
        )
        assert skipped[0].level == "debug"
        assert not records_for(sink, "security.tenant_mismatch"), (
            "the claim never observed the row, so the mismatch warn cannot be its line"
        )
        assert foreign.tenant_id not in logged_text(sink), (
            "no line may name the other tenant, so a log cannot enumerate tenants"
        )

    async def test_a_row_under_a_live_lease_is_skipped_in_silence(
        self,
        database: AsyncDatabase[dict[str, object]],
        identities: Identities,
        config: LiveConfig,
    ) -> None:
        """The loser of a live lease writes nothing and says so at ``debug`` only.

        Args:
            database: The database handle.
            identities: The tenant/event pair.
            config: The live configuration.

        """
        item_id = documents.hex_id("live-lease-image")
        await database[EVENT_IMAGES].insert_one(
            _document(
                QueueKind.event_image,
                identities,
                item_id,
                processing=build_processing(
                    status="processing",
                    attempts=1,
                    workerId=WORKER_A,
                    startedAt=INSTANT,
                    leaseExpiresAt=INSTANT + LEASE_WINDOW,
                ),
            )
        )
        before = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert before is not None
        sink = MemorySink()

        claimed = await _claim(
            EventImagesRepository(_handle(database, identities, WORKER_B)),
            _envelope(QueueKind.event_image, identities, item_id),
            config,
            WORKER_B,
            identities,
            _logger(identities, WORKER_B, sink),
        )

        assert claimed is None, "a live lease must answer None, never raise"
        after = await database[EVENT_IMAGES].find_one({"_id": ObjectId(item_id)})
        assert after is not None
        assert BSON.encode(after) == BSON.encode(before), (
            f"the loser must leave the winner's lease untouched, got {after!r}"
        )
        assert not records_for(sink, "pipeline.item.claimed")
        skipped = records_for(sink, "pipeline.item.skipped")
        assert len(skipped) == 1, (
            f"the loser emits one debug skip, got {[record.event for record in sink.records]}"
        )
        assert skipped[0].level == "debug", f"the loser never warns, got {skipped[0].level!r}"


def _processing(document: Mapping[str, object]) -> Mapping[str, object]:
    """Return the stored ``processing`` sub-document of one row.

    Args:
        document: The row the driver answered.

    Returns:
        The sub-document the claim and the renewal write.

    """
    nested = document["processing"]
    assert isinstance(nested, Mapping), f"a work item carries a processing document, got {nested!r}"
    return cast("Mapping[str, object]", nested)


def _logger(identities: Identities, worker_id: str, sink: MemorySink) -> Logger:
    """Build a memory-backed logger bound to one worker and one envelope.

    Args:
        identities: The tenant/event pair the item belongs to.
        worker_id: The worker the lines are attributed to.
        sink: The in-memory sink the spec reads the lines back from.

    Returns:
        The port the claim and the renewal log through.

    """
    return Logger(
        sink,
        "debug",
        {
            "traceId": "trace-under-test",
            "workerId": worker_id,
            "tenantId": identities.tenant_id,
            "eventId": identities.event_id,
        },
    )


def _handle(
    database: AsyncDatabase[dict[str, object]], identities: Identities, worker_id: str
) -> TenantRepository:
    """Build a tenant-scoped handle over the real database.

    Args:
        database: The database handle.
        identities: The tenant/event pair.
        worker_id: The worker the handle's lines are attributed to.

    Returns:
        The handle a repository is constructed from.

    """
    return tenant_repo(
        identities.tenant_id,
        database,
        clock=FixedInstantClock(INSTANT),
        logger=_logger(identities, worker_id, MemorySink()),
    )


def _repository(
    kind: QueueKind, handle: TenantRepository
) -> EventImagesRepository | SelfiesRepository:
    """Return the repository the envelope's kind claims through.

    Args:
        kind: The work kind the envelope names.
        handle: The tenant-scoped handle.

    Returns:
        The event-image repository, or the selfie one.

    """
    return (
        EventImagesRepository(handle)
        if kind is QueueKind.event_image
        else SelfiesRepository(handle)
    )


def _collection(kind: QueueKind) -> str:
    """Return the collection the claim of ``kind`` reads.

    Args:
        kind: The work kind the envelope names.

    Returns:
        ``event_images`` for a batch image and ``selfies`` for a selfie.

    """
    return EVENT_IMAGES if kind is QueueKind.event_image else SELFIES


def _document(
    kind: QueueKind,
    identities: Identities,
    item_id: str,
    *,
    tenant_id: str | None = None,
    event_id: str | None = None,
    **overrides: object,
) -> dict[str, object]:
    """Return the stored document the envelope of ``kind`` points at.

    Args:
        kind: The work kind the envelope names.
        identities: The tenant/event pair the document belongs to.
        item_id: The document id the envelope carries.
        tenant_id: A tenant to store the row under instead, for a foreign row.
        event_id: An event to store the row under instead, for a foreign row.
        **overrides: Fields to replace, as the driver stores them.

    Returns:
        A valid stored document, queued with no lease unless overridden.

    """
    builder = (
        documents.build_event_image_document
        if kind is QueueKind.event_image
        else documents.build_selfie_document
    )
    return cast(
        "dict[str, object]",
        builder(
            _id=ObjectId(item_id),
            tenantId=identities.tenant_id if tenant_id is None else tenant_id,
            eventId=ObjectId(identities.event_id if event_id is None else event_id),
            **overrides,
        ),
    )


def _envelope(kind: QueueKind, identities: Identities, item_id: str) -> QueueEnvelope:
    """Return the pointer message that names one work item.

    Args:
        kind: The work kind the envelope names.
        identities: The tenant/event pair the message belongs to.
        item_id: The document id the message points at.

    Returns:
        The validated envelope.

    """
    return build_queue_envelope(
        kind=kind,
        id=item_id,
        tenant_id=identities.tenant_id,
        event_id=identities.event_id,
        space_key=SPACE_KEY,
        trace_id="trace-under-test",
    )


async def _claim(
    repository: EventImagesRepository | SelfiesRepository,
    envelope: QueueEnvelope,
    config: LiveConfig,
    worker_id: str,
    identities: Identities,
    logger: Logger | None = None,
) -> EventImageDoc | SelfieDoc | None:
    """Claim one row through the module's own entry point.

    Args:
        repository: The repository of the envelope's kind.
        envelope: The message the row is claimed for.
        config: The live configuration.
        worker_id: The worker claiming the lease.
        identities: The tenant/event pair, for the line's context.
        logger: The port the spec reads the claim's lines back from, when it
            asserts on them; a throwaway one otherwise.

    Returns:
        The claimed document, or ``None`` when the claim was skipped.

    """
    return await claim_item(
        repository,
        envelope,
        config=config,
        worker_id=worker_id,
        logger=logger if logger is not None else _logger(identities, worker_id, MemorySink()),
    )
