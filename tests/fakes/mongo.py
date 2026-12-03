"""The in-memory doubles the repository specs read their filters from.

Contract: `docs/CONVENTIONS.md` §3 — "replace external systems with in-memory
fakes; prefer fakes over mocks". MongoDB is the system under test at the
integration layer (`tests/integration/test_repository_mongo.py`), so at the unit
layer the driver is replaced by a fake that **records** every call and answers
with the documents it was seeded with.

The fake never applies a filter. That is deliberate: a unit spec asks "does the
filter the repository built carry the tenant id", which is a property of the
filter, not of a driver. Whether a second tenant's document is truly invisible is
answered by the integration isolation proof, where a real server evaluates the
filter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import datetime

__all__ = [
    "FakeClient",
    "FakeCollection",
    "FakeDatabase",
    "FakeSession",
    "FakeUpdateResult",
    "FixedInstantClock",
    "RecordedCall",
    "RepositoryEnvironment",
    "repository_environment",
]

#: The trace id every recorded line carries (conventions §6.3).
TRACE_ID = "trace-under-test"

#: The worker id every recorded line carries (conventions §6.3).
WORKER_ID = "worker-under-test"


class FixedInstantClock:
    """A clock that always answers the same instant, so an instant is exact.

    ``FixedClock`` (the runtime seam) advances its cursor per read, which makes an
    exact assertion on a lease instant depend on how many reads the
    implementation performs. This double does not advance, so the spec asserts
    the instant the code was given rather than a count of its reads.
    """

    def __init__(self, instant: datetime) -> None:
        """Bind the instant every read returns.

        Args:
            instant: The aware UTC instant ``now()`` answers.

        """
        self._instant = instant
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        """Return the bound instant.

        Returns:
            The same instant on every call.

        """
        return self._instant

    def monotonic(self) -> float:
        """Return zero: no spec measures a duration.

        Returns:
            The literal ``0.0``.

        """
        return 0.0

    async def sleep(self, seconds: float) -> None:
        """Record the delay instead of waiting.

        Args:
            seconds: The delay to record.

        """
        self.sleeps.append(seconds)


@dataclass(frozen=True)
class RecordedCall:
    """One driver call the fake observed, as the repository built it."""

    collection: str
    operation: str
    filter: Mapping[str, Any]
    update: Mapping[str, Any] | None = None
    upsert: bool = False
    session: object | None = None


class FakeSession:
    """A stand-in for an ``AsyncClientSession``; it carries no state."""

    def __init__(self) -> None:
        """Mark the session as open and never committed."""
        self.committed = False
        self.aborted = False


@dataclass(frozen=True)
class FakeUpdateResult:
    """The driver's ``UpdateResult`` fields a repository may branch on.

    The driver returns an object, never a bare ``int``: a repository that reads
    ``matched_count`` off a plain number would pass against a fake and fail
    against MongoDB, so the fake answers with the driver's own shape.

    ``upserted_id`` is always ``None`` here, because the fake never inserts: the
    zero-match branch of an upsert is therefore ``False``, which is the half of
    U11 that a seeded collection cannot express. A real insert reports an
    ``upserted_id`` and the same rule answers ``True`` (I1 and I3).
    """

    matched_count: int
    modified_count: int
    upserted_id: object | None = None
    acknowledged: bool = True


class FakeCollection:
    """One collection that records the calls made on it and answers seeded documents."""

    def __init__(
        self,
        name: str,
        *,
        documents: list[dict[str, Any]] | None = None,
        failure: BaseException | None = None,
    ) -> None:
        """Bind the collection name, the documents it answers and a failure to raise.

        Args:
            name: The collection name the repository asked for.
            documents: The documents the read methods answer, first one first.
            failure: When set, every method raises this instead of answering.

        """
        self.name = name
        self.documents: list[dict[str, Any]] = list(documents or [])
        self.failure = failure
        self.calls: list[RecordedCall] = []

    def _raise_if_failing(self) -> None:
        """Raise the seeded failure, if the spec planted one."""
        if self.failure is not None:
            raise self.failure

    async def find_one(
        self, filter: Mapping[str, Any], session: object | None = None
    ) -> dict[str, Any] | None:
        """Record the filter and answer the first seeded document.

        Args:
            filter: The filter the repository built.
            session: The transaction session, when one was passed.

        Returns:
            The first seeded document, or ``None`` when none was seeded.

        """
        self.calls.append(RecordedCall(self.name, "find_one", filter, session=session))
        self._raise_if_failing()
        return self.documents[0] if self.documents else None

    async def find_one_and_update(
        self,
        filter: Mapping[str, Any],
        update: Mapping[str, Any],
        upsert: bool = False,
        session: object | None = None,
    ) -> dict[str, Any] | None:
        """Record the filter and update, and answer the claimed document.

        Args:
            filter: The filter the repository built.
            update: The update document the repository built.
            upsert: Whether the call asked for an upsert.
            session: The transaction session, when one was passed.

        Returns:
            The first seeded document, or ``None`` when none was seeded.

        """
        self.calls.append(
            RecordedCall(self.name, "find_one_and_update", filter, update, upsert, session)
        )
        self._raise_if_failing()
        return self.documents[0] if self.documents else None

    async def update_one(
        self,
        filter: Mapping[str, Any],
        update: Mapping[str, Any],
        upsert: bool = False,
        session: object | None = None,
    ) -> FakeUpdateResult:
        """Record the filter and update, and answer the driver's update result.

        Args:
            filter: The filter the repository built.
            update: The update document the repository built.
            upsert: Whether the call asked for an upsert.
            session: The transaction session, when one was passed.

        Returns:
            The driver-shaped result: ``matched_count`` is ``1`` when a document
            was seeded and ``0`` otherwise, so a write that matches nothing is
            observable.

        """
        self.calls.append(RecordedCall(self.name, "update_one", filter, update, upsert, session))
        self._raise_if_failing()
        matched = 1 if self.documents else 0
        return FakeUpdateResult(matched_count=matched, modified_count=matched)

    async def count_documents(
        self, filter: Mapping[str, Any], session: object | None = None
    ) -> int:
        """Record the filter and answer the seeded document count.

        Args:
            filter: The filter the repository built.
            session: The transaction session, when one was passed.

        Returns:
            The number of seeded documents.

        """
        self.calls.append(RecordedCall(self.name, "count_documents", filter, session=session))
        self._raise_if_failing()
        return len(self.documents)


class FakeClient:
    """The client handle a database exposes, so ``transaction()`` has a source."""

    def __init__(self) -> None:
        """Start with no session opened."""
        self.sessions: list[FakeSession] = []

    def start_session(self) -> FakeSession:
        """Open and record one session.

        Returns:
            The new session.

        """
        session = FakeSession()
        self.sessions.append(session)
        return session


@dataclass
class FakeDatabase:
    """A database whose collections are ``FakeCollection`` instances."""

    client: FakeClient = field(default_factory=FakeClient)
    collections: dict[str, FakeCollection] = field(default_factory=dict)

    def get_collection(self, name: str) -> FakeCollection:
        """Return the collection for a name, creating it on first use.

        Args:
            name: The collection name.

        Returns:
            The recording collection.

        """
        if name not in self.collections:
            self.collections[name] = FakeCollection(name)
        return self.collections[name]

    def __getitem__(self, name: str) -> FakeCollection:
        """Return the collection for a name, as the driver spells it.

        Args:
            name: The collection name.

        Returns:
            The recording collection.

        """
        return self.get_collection(name)

    def seed(self, name: str, *documents: dict[str, Any]) -> FakeCollection:
        """Seed documents into one collection.

        Args:
            name: The collection name.
            *documents: The documents the reads should answer.

        Returns:
            The seeded collection.

        """
        collection = self.get_collection(name)
        collection.documents.extend(documents)
        return collection

    def fail(self, name: str, failure: BaseException) -> FakeCollection:
        """Make one collection raise a failure on every call.

        Args:
            name: The collection name.
            failure: The failure to raise.

        Returns:
            The failing collection.

        """
        collection = self.get_collection(name)
        collection.failure = failure
        return collection

    def calls(self) -> list[RecordedCall]:
        """Return every recorded call, in the order it was made.

        Returns:
            The recorded calls across all collections.

        """
        return [call for collection in self.collections.values() for call in collection.calls]


@dataclass(frozen=True)
class RepositoryEnvironment:
    """The four collaborators a repository spec holds."""

    database: FakeDatabase
    clock: FixedInstantClock
    logger: Logger
    sink: MemorySink


def repository_environment(
    *, tenant_id: str, event_id: str, instant: datetime
) -> RepositoryEnvironment:
    """Build the fakes, a memory-backed logger and a fixed clock.

    Args:
        tenant_id: The tenant the logger is bound to.
        event_id: The event the logger is bound to.
        instant: The instant the clock answers.

    Returns:
        The environment a repository is built from.

    """
    sink = MemorySink()
    logger = Logger(
        sink,
        "info",
        {
            "traceId": TRACE_ID,
            "workerId": WORKER_ID,
            "tenantId": tenant_id,
            "eventId": event_id,
        },
    )
    return RepositoryEnvironment(
        database=FakeDatabase(),
        clock=FixedInstantClock(instant),
        logger=logger,
        sink=sink,
    )
