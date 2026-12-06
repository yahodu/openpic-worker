"""U3, U4 — the query vector's stored form, and the lease that guards its write.

Contract: `docs/Notification and Database Design.md` §16.4 (the ``selfies``
document: ``embedding`` beside ``spaceKey``), §17.3 ("**BinData subtype 9,
FLOAT32, L2-normalised on write**, because the Atlas vector index accepts that
form and an ``Array<double>`` costs roughly three times the bytes") and §17.4
(the stored vector is the query of the one ``$vectorSearch``), and
`docs/CONVENTIONS.md` §1.2 (``selfies`` may be written only in ``embedding`` and
``spaceKey`` plus the ``processing`` lease fields), §9 (an embedding is biometric
data) and §1.3 ("writing results after losing a lease is how duplicate faces
appear"), plus ADR-0018 D2 (the encoder) and ADR-0014 (an absent value is absent).

The module under test is ``openpic_worker.repositories.selfies``. Its contract:

- ``store_embedding(selfie_id, *, event_id, worker_id=None, embedding, space_key)
  -> bool`` writes the vector and its space in one conditional update. When
  ``worker_id`` is given the filter also carries ``processing.workerId ==
  worker_id`` — the form ``EventImagesRepository.set_face_count`` already ships —
  so a row the sweep reclaimed matches nothing and no vector is written at all.
  The arm always passes the worker id; the parameter is optional only so the
  payload's own form can be pinned without a lease.
- The stored value is the encoded payload the caller built with
  ``contracts.faces.encode_embedding`` — a ``bson.Binary`` subtype 9 — never a
  list of Python floats, and never a ``list()`` of a payload it was handed. The
  repository neither re-encodes nor converts: converting is how the index form is
  lost.

The lease-guarded form does not exist yet: this file is the specification the
implementation is written against (conventions §2, RED).
"""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

import pytest
from bson import ObjectId
from factories import mongo as documents
from fakes.mongo import FixedInstantClock
from fakes.mongo_store import StoreDatabase
from fixtures.selfie_constants import ARM_INSTANT, SELFIE_VECTOR_SENTINEL, TRACE_ID, WORKER_ID
from openpic_worker.contracts.faces import EMBEDDING_SUBTYPE, NORM_TOLERANCE, encode_embedding
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.bson_types import Binary
from openpic_worker.repositories.collections import SELFIES
from openpic_worker.repositories.selfies import SelfiesRepository

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.unit

#: The embedding width the fixture model serves (schema §17.2).
DIMENSIONS = 512

#: The space the model set answers; the row's own uploaded value is different, so
#: "the write set the model's space" is measured rather than assumed.
MODEL_SPACE = "space_inference_a"

#: The space the control plane stamped at upload, before the worker ran.
UPLOADED_SPACE = "arcface_r100_512"

#: The worker that still holds the lease, and the one the sweep handed it to.
HOLDER = WORKER_ID
USURPER = "another-worker"


def _vector() -> tuple[float, ...]:
    """Return the raw recognition vector the engine answers.

    Returns:
        An un-normalised 512-element vector whose last element is unmistakable.

    """
    return (
        *tuple(0.001 * (position + 1) for position in range(DIMENSIONS - 1)),
        SELFIE_VECTOR_SENTINEL,
    )


ENCODED = encode_embedding(_vector(), dimensions=DIMENSIONS)


def _store(*, holder: str | None = HOLDER) -> tuple[StoreDatabase, SelfiesRepository, MemorySink]:
    """Seed one leased selfie and build the repository over it.

    Args:
        holder: The worker id the row's lease names, or ``None`` for no lease.

    Returns:
        The store, the repository and the sink the handle logs through.

    """
    store = StoreDatabase()
    store.seed(
        SELFIES,
        documents.build_selfie_document(
            _id=ObjectId(documents.hex_id("selfie")),
            spaceKey=UPLOADED_SPACE,
            processing=documents.build_processing(
                status="processing", workerId=holder, leaseExpiresAt=None
            ),
        ),
    )
    sink = MemorySink()
    logger = Logger(sink, "trace", {"traceId": TRACE_ID, "workerId": WORKER_ID})
    handle = tenant_repo(
        documents.TENANT_ID, store, clock=FixedInstantClock(ARM_INSTANT), logger=logger
    )
    return store, SelfiesRepository(handle), sink


def _stored(store: StoreDatabase) -> Mapping[str, object]:
    """Return the one stored selfie, read back after the write.

    Args:
        store: The store the write went through.

    Returns:
        The stored document.

    """
    rows = store.documents(SELFIES)
    assert len(rows) == 1, f"one selfie is seeded, got {len(rows)} rows"
    return rows[0]


async def _store_payload(repository: SelfiesRepository, *, event_id: str) -> bool:
    """Write the encoded payload in its own form, as the index form is pinned.

    Args:
        repository: The repository under test.
        event_id: The event the envelope names.

    Returns:
        ``True`` when the row matched.

    """
    return await repository.store_embedding(
        documents.hex_id("selfie"),
        event_id=event_id,
        embedding=ENCODED,
        space_key=MODEL_SPACE,
    )


async def _store_guarded(repository: SelfiesRepository, *, event_id: str, worker_id: str) -> bool:
    """Write the encoded payload under the lease guard of ``worker_id``.

    Args:
        repository: The repository under test.
        event_id: The event the envelope names.
        worker_id: The worker that must still hold the lease.

    Returns:
        ``True`` when the row matched.

    """
    return await repository.store_embedding(
        documents.hex_id("selfie"),
        event_id=event_id,
        worker_id=worker_id,
        embedding=ENCODED,
        space_key=MODEL_SPACE,
    )


class TestTheStoredVector:
    """U3 — the embedding field is the index form, and the space rides beside it."""

    async def test_the_embedding_is_written_as_float32_binary_subtype_nine(self) -> None:
        """The stored field is the encoded payload, never a list of floats (§17.3)."""
        store, repository, _ = _store()

        await _store_payload(repository, event_id=documents.EVENT_ID)

        stored = _stored(store)["embedding"]
        assert not isinstance(stored, list), (
            "a stored vector is the float32 index form, not a Python float list; the write "
            f"stored {type(stored).__name__} with {len(stored)} elements"
        )
        assert isinstance(stored, bytes), (
            f"the embedding field must be BSON binary; got {type(stored).__name__}"
        )
        assert isinstance(stored, Binary), (
            "the stored embedding must keep its BSON binary subtype, so the vector index can "
            f"read it; got {type(stored).__name__}"
        )
        assert stored.subtype == EMBEDDING_SUBTYPE, (
            f"the stored embedding is subtype {EMBEDDING_SUBTYPE} (float32); got {stored.subtype}"
        )
        assert len(stored) == 4 * DIMENSIONS, (
            f"a {DIMENSIONS}-dimensional float32 vector is {4 * DIMENSIONS} bytes; stored "
            f"{len(stored)}"
        )
        assert _stored(store)["spaceKey"] == MODEL_SPACE, (
            "the vector and its space are written together, so a reader can never search a "
            f"vector in the wrong space; got {_stored(store).get('spaceKey')!r}"
        )

    async def test_the_stored_values_are_the_normalised_engine_vector(self) -> None:
        """The stored floats are the L2-normalised values, in the engine's order (§17.3)."""
        store, repository, _ = _store()

        await _store_payload(repository, event_id=documents.EVENT_ID)

        stored = _stored(store)["embedding"]
        assert isinstance(stored, bytes)
        values = struct.unpack(f"<{len(stored) // 4}f", stored)
        norm = math.sqrt(sum(value * value for value in values))
        assert abs(norm - 1.0) <= NORM_TOLERANCE, (
            f"the stored vector is L2-normalised on write; its norm is {norm!r}"
        )
        assert values[-1] != pytest.approx(SELFIE_VECTOR_SENTINEL), (
            "the stored element is the normalised value, never the raw engine answer"
        )
        assert values == pytest.approx(
            struct.unpack(f"<{DIMENSIONS}f", ENCODED), rel=1e-6, abs=1e-9
        ), "the stored payload is the encoded vector, value for value"


class TestTheLeaseGuard:
    """U4 — the write is conditional on this worker still holding the lease."""

    async def test_a_held_lease_writes_the_vector_and_answers_true(self) -> None:
        """A row whose lease still names this worker is written."""
        store, repository, _ = _store(holder=HOLDER)

        held = await _store_guarded(repository, event_id=documents.EVENT_ID, worker_id=HOLDER)

        assert held is True, "the row still carried this worker's lease, so the write matched"
        assert "embedding" in _stored(store)

    async def test_a_lost_lease_writes_no_vector_at_all(self) -> None:
        """The sweep reassigned the row, so the filter matches nothing and nothing is stored."""
        store, repository, _ = _store(holder=USURPER)

        held = await _store_guarded(repository, event_id=documents.EVENT_ID, worker_id=HOLDER)

        stored = _stored(store)
        assert held is False, (
            "a filter that matches no row answers False; the write must not claim success "
            "for an item the sweep now owns"
        )
        assert "embedding" not in stored, (
            "a lost lease abandons the item before any result write, or duplicate faces "
            f"appear; the row stored {stored.get('embedding')!r}"
        )
        assert stored["spaceKey"] == UPLOADED_SPACE, (
            "the lost-lease write touched nothing, so the uploaded space survives; got "
            f"{stored.get('spaceKey')!r}"
        )

    async def test_a_row_with_no_lease_at_all_is_not_written(self) -> None:
        """An unleased row answers no match, so no vector lands without a holder."""
        store, repository, _ = _store(holder=None)

        held = await _store_guarded(repository, event_id=documents.EVENT_ID, worker_id=HOLDER)

        assert held is False
        assert "embedding" not in _stored(store)

    async def test_a_foreign_event_is_refused_as_absent(self) -> None:
        """The envelope's event is part of the filter, so another event's selfie is untouched."""
        store, repository, _ = _store()

        held = await _store_guarded(
            repository, event_id=documents.hex_id("another-event"), worker_id=HOLDER
        )

        assert held is False
        assert "embedding" not in _stored(store)
