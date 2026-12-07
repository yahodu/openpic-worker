"""The envelope, the live configuration and the row a claim spec drives.

Contract: `docs/CONVENTIONS.md` §4 (a fixture is built through a ``build_x``
factory, never a hand-written mapping) and §3 (time comes from an injected
``Clock``, so a lease instant is exact). The stored document is the factory's,
because the repository decode is what turns a BSON ``_id`` into the JSON shape a
read model validates; nothing here writes a document mapping by hand.

One environment is one item: the envelope the message carried, the live
configuration the heartbeat answer applied, the tenant-scoped handle, the
repository of the envelope's kind, and a memory-backed logger bound to the
envelope's own ``tenantId``/``eventId`` (conventions §6.3).

The instant is fixed, so a lease expiry is ``INSTANT`` plus the configured
window. The clock does not advance per read, so a spec asserts the instant the
code was given rather than a count of its clock reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from factories import build_queue_envelope
from factories import mongo as documents
from fakes.mongo import FakeDatabase, FixedInstantClock
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.repositories.base import TenantRepository, tenant_repo
from openpic_worker.repositories.collections import EVENT_IMAGES, SELFIES
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.selfies import SelfiesRepository
from openpic_worker.runtime.config_channel import LiveConfig

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope

__all__ = [
    "LEASE_MINUTES",
    "MAX_ATTEMPTS",
    "OTHER_EVENT_ID",
    "OTHER_SPACE_KEY",
    "OTHER_TENANT_ID",
    "OTHER_WORKER_ID",
    "SPACE_KEY",
    "TRACE_ID",
    "WORKER_ID",
    "ClaimEnvironment",
    "claim_environment",
    "collection_for",
    "document_for",
    "item_id_for",
    "seed_document",
]

#: The instant every injected clock answers, so a lease instant is exact.
INSTANT = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

#: The worker id the handle, the envelope and every line agree on.
WORKER_ID = "worker-under-test"

#: The lease window the live configuration carries; never the value a literal
#: would spell, so a hard-coded ten minutes reddens the specs.
LEASE_MINUTES = 7

#: The attempt ceiling the live configuration carries (schema §18.2).
MAX_ATTEMPTS = 5

#: The embedding space the fixture documents live in.
SPACE_KEY = documents.SPACE_KEY

#: A second embedding space, for the envelope-versus-document divergence.
OTHER_SPACE_KEY = "arcface_r50_512"

#: The trace id every recorded line carries (conventions §6.3).
TRACE_ID = "trace-under-test"

#: A second tenant and event, seeded to prove a stored mismatch is excluded.
OTHER_TENANT_ID = "64b7f0c2a1d3e4f5a6b7c8db"
OTHER_EVENT_ID = "64b7f0c2a1d3e4f5a6b7c8dc"

#: A second worker, so a live lease can belong to somebody else.
OTHER_WORKER_ID = "worker-other"


def item_id_for(kind: QueueKind) -> str:
    """Return the document id the envelope of ``kind`` points at.

    Args:
        kind: The work kind the envelope names.

    Returns:
        The 24-hex id the kind's document factory stamps as ``_id``.

    """
    seed = "event-image" if kind is QueueKind.event_image else "selfie"
    return documents.hex_id(seed)


def collection_for(kind: QueueKind) -> str:
    """Return the collection the claim of ``kind`` reads.

    Args:
        kind: The work kind the envelope names.

    Returns:
        ``event_images`` for a batch image and ``selfies`` for a selfie.

    """
    return EVENT_IMAGES if kind is QueueKind.event_image else SELFIES


@dataclass(frozen=True)
class ClaimEnvironment:
    """The one item a claim or a lease spec drives."""

    database: FakeDatabase
    clock: FixedInstantClock
    sink: MemorySink
    logger: Logger
    config: LiveConfig
    envelope: QueueEnvelope
    handle: TenantRepository
    repository: EventImagesRepository | SelfiesRepository


def claim_environment(
    *,
    kind: QueueKind = QueueKind.event_image,
    lease_minutes: int = LEASE_MINUTES,
    instant: datetime = INSTANT,
    attempt: int = 0,
) -> ClaimEnvironment:
    """Build the fakes, the configuration and the repository for one item.

    Args:
        kind: The work kind the envelope names.
        lease_minutes: The window the live configuration carries.
        instant: The instant the injected clock answers.
        attempt: The attempt count the *message* carries, which the claim must
            never trust (contract §10.4).

    Returns:
        The environment a claim or a lease is driven with.

    """
    envelope = build_queue_envelope(
        kind=kind,
        id=item_id_for(kind),
        tenant_id=documents.TENANT_ID,
        event_id=documents.EVENT_ID,
        trace_id=TRACE_ID,
        space_key=SPACE_KEY,
        attempt=attempt,
    )
    config = LiveConfig(
        active_space_key=SPACE_KEY,
        lease_minutes=lease_minutes,
        max_attempts=MAX_ATTEMPTS,
        pause_requested=False,
    )
    sink = MemorySink()
    # Boot-shaped on purpose (ADR-0029): the process logger carries no item scope;
    # the claim's own lines are bound from the envelope it is handed, and the
    # tenant-scoped handle binds the tenant its mismatch line names.
    logger = Logger(
        sink,
        "debug",
        {
            "traceId": TRACE_ID,
            "workerId": WORKER_ID,
        },
    )
    clock = FixedInstantClock(instant)
    database = FakeDatabase()
    handle = tenant_repo(documents.TENANT_ID, database, clock=clock, logger=logger)
    repository: EventImagesRepository | SelfiesRepository = (
        EventImagesRepository(handle)
        if kind is QueueKind.event_image
        else SelfiesRepository(handle)
    )
    return ClaimEnvironment(
        database=database,
        clock=clock,
        sink=sink,
        logger=logger,
        config=config,
        envelope=envelope,
        handle=handle,
        repository=repository,
    )


def document_for(kind: QueueKind, **overrides: object) -> dict[str, object]:
    """Return the stored document the envelope of ``kind`` points at.

    Args:
        kind: The work kind the envelope names.
        **overrides: Fields to replace, as the driver stores them (camelCase).

    Returns:
        A valid stored document, queued with no lease unless overridden.

    """
    builder = (
        documents.build_event_image_document
        if kind is QueueKind.event_image
        else documents.build_selfie_document
    )
    return cast("dict[str, object]", builder(**overrides))


def seed_document(environment: ClaimEnvironment, **overrides: object) -> None:
    """Seed, or reseed, the single row the environment's envelope points at.

    Reseeding matters: a second claim must see the row the first claim left, not
    the row the fixture started from.

    Args:
        environment: The item to seed.
        **overrides: Fields to replace, as the driver stores them (camelCase).

    """
    collection = environment.database.get_collection(collection_for(environment.envelope.kind))
    collection.documents = [document_for(environment.envelope.kind, **overrides)]
