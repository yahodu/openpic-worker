"""The in-memory doubles the repository specs read their filters from.

Contract: `docs/CONVENTIONS.md` §3 — "replace external systems with in-memory
fakes; prefer fakes over mocks". MongoDB is the system under test at the
integration layer (`tests/integration/test_repository_mongo.py`), so at the unit
layer the driver is replaced by a fake that **records** every call and answers
with the documents it was seeded with.

The fake evaluates a filter in exactly one place: ``find_one_and_update``, the
seam a claim is built on. A claim *is* its predicate — "exactly one claimer per
live lease" is the statement that the stored row fails every loser's filter — so a
unit claim spec that could not make a filtered row disappear would be measuring
the fake instead of the claim. The other methods stay filter-blind on purpose: a
spec there asks "does the filter the repository built carry the tenant id", which
is a property of the filter; their zero-match branch is expressed by an empty
collection, and ``tests/integration/test_repository_mongo.py`` answers the same
question where a real server evaluates the filter.

What is still **not** the driver's: the fake never mutates a seeded document, and
it answers the pre-image unless ``return_document`` asks for the after-image.
``docs/CONVENTIONS.md`` §3: a fake has behaviour, not a call log.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger

if TYPE_CHECKING:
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


def _wants_after(return_document: object | None) -> bool:
    """Return whether the caller asked the driver for the document after the update.

    Args:
        return_document: The driver's flag, or ``None`` when it was not passed.

    Returns:
        ``True`` for ``ReturnDocument.AFTER``, its integer twin and ``"after"``.

    """
    if return_document is None or return_document is False:
        return False
    if isinstance(return_document, str):
        return return_document.lower() == "after"
    name = getattr(return_document, "name", "")
    return return_document is True or (isinstance(name, str) and name == "AFTER")


def _assign_at(target: dict[str, Any], parts: list[str], value: object) -> None:
    """Assign ``value`` at a dotted path inside ``target``.

    Args:
        target: The document copy to modify.
        parts: The path split on ``.``.
        value: The value to store at the path.

    """
    key = parts[0]
    if len(parts) == 1:
        target[key] = value
        return
    child = target.setdefault(key, {})
    if isinstance(child, dict):
        _assign_at(child, parts[1:], value)


def _increment_at(target: dict[str, Any], parts: list[str], amount: object) -> None:
    """Increment an integer at a dotted path inside ``target``.

    Args:
        target: The document copy to modify.
        parts: The path split on ``.``.
        amount: The increment; a non-integer is ignored.

    """
    key = parts[0]
    step = amount if isinstance(amount, int) else 0
    if len(parts) == 1:
        current = target.get(key)
        target[key] = (current if isinstance(current, int) else 0) + step
        return
    child = target.setdefault(key, {})
    if isinstance(child, dict):
        _increment_at(child, parts[1:], amount)


def _after_image(document: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Return the document an update leaves, as ``ReturnDocument.AFTER`` answers it.

    Args:
        document: The seeded document the driver would answer as the pre-image.
        update: The update document the repository built.

    Returns:
        A copy of the document with the ``$set`` and ``$inc`` operators applied.

    """
    result: dict[str, Any] = copy.deepcopy(dict(document))
    set_fields = update.get("$set")
    if isinstance(set_fields, Mapping):
        for path, value in set_fields.items():
            _assign_at(result, str(path).split("."), copy.deepcopy(value))
    increment_fields = update.get("$inc")
    if isinstance(increment_fields, Mapping):
        for path, amount in increment_fields.items():
            _increment_at(result, str(path).split("."), amount)
    return result


class _Missing:
    """The absence of a path inside a document, distinguishable from ``None``."""


#: Returned by :func:`_resolve` when the document has no such path.
MISSING = _Missing()

#: The comparison operators one filter may spell.
_COMPARISON_OPERATORS = frozenset({"$lt", "$lte", "$gt", "$gte"})


def _compare(operator: str, value: object, bound: object) -> bool:
    """Apply one MongoDB comparison operator to a stored value.

    The operands are cast through ``Any`` because a dotted path's type is only
    known at runtime; a mismatched pair raises ``TypeError`` from the comparison,
    which is the loud outcome a spec wants.

    Args:
        operator: One of ``$lt``, ``$lte``, ``$gt``, ``$gte``.
        value: The stored value.
        bound: The operand the filter spelled.

    Returns:
        ``True`` when the comparison holds.

    """
    left = cast("Any", value)
    right = cast("Any", bound)
    if operator == "$lt":
        return bool(left < right)
    if operator == "$lte":
        return bool(left <= right)
    if operator == "$gt":
        return bool(left > right)
    return bool(left >= right)


def _resolve(document: Mapping[str, Any], path: str) -> object:
    """Return the value a dotted path names, or :data:`MISSING`.

    Args:
        document: The seeded document.
        path: The dotted path, e.g. ``processing.leaseExpiresAt``.

    Returns:
        The nested value, or :data:`MISSING` when any segment is absent.

    """
    current: object = document
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return MISSING
        current = current[part]
    return current


def _matches_operator(value: object, operator: str, expected: object) -> bool:
    """Return whether one stored value satisfies one filter operator.

    An operator this double does not implement raises rather than answering
    ``True``: a filter nobody evaluated must never look like a filter that
    matched.

    Args:
        value: The stored value, or :data:`MISSING`.
        operator: The driver operator, e.g. ``$lt``.
        expected: The operand the filter spelled.

    Returns:
        ``True`` when the stored value satisfies the operator.

    Raises:
        NotImplementedError: When the operator is outside the claim predicate's
            vocabulary.

    """
    if operator == "$in":
        if not isinstance(expected, list | tuple):
            message = f"$in takes a list, got {expected!r}"
            raise TypeError(message)
        return any(value is not MISSING and value == candidate for candidate in expected)
    if operator == "$ne":
        if value is MISSING:
            return True
        if isinstance(value, list | tuple):
            # MongoDB: an array field is "not equal" only when no element is.
            return all(candidate != expected for candidate in value)
        return value != expected
    if operator not in _COMPARISON_OPERATORS:
        message = (
            f"the fake's filter evaluator does not implement {operator}; "
            "extend it instead of letting an unevaluated filter match"
        )
        raise NotImplementedError(message)
    if value is MISSING:
        return False
    return _compare(operator, value, expected)


def _matches_value(value: object, condition: object) -> bool:
    """Return whether one stored value satisfies one filter entry.

    Args:
        value: The stored value, or :data:`MISSING`.
        condition: The filter's value: a literal or an operator document.

    Returns:
        ``True`` when the entry matches. A ``None`` literal matches an absent
        path as well as a stored ``None``, exactly as MongoDB treats null.

    """
    if isinstance(condition, Mapping) and any(str(key).startswith("$") for key in condition):
        return all(
            _matches_operator(value, str(operator), expected)
            for operator, expected in condition.items()
        )
    if value is MISSING:
        return condition is None
    if value == condition:
        return True
    # MongoDB matches a scalar condition against an array field by membership, and
    # a literal array only by equality. The coverage and backfill specs read
    # ``spaceKeys`` that way, so the double must answer as the server does.
    if isinstance(value, list | tuple) and not isinstance(condition, Mapping | list | tuple):
        return any(element == condition for element in value)
    return False


def _matches(document: Mapping[str, Any], criteria: Mapping[str, Any]) -> bool:
    """Return whether one seeded document satisfies one filter.

    The vocabulary is the claim predicate's own: dotted paths, literals, ``$in``,
    the four comparisons and ``$or``. Anything else is refused loudly by
    :func:`_matches_operator`, so a filter the double cannot evaluate can never be
    mistaken for one that matched.

    Args:
        document: The seeded document.
        criteria: The filter the repository built.

    Returns:
        ``True`` when every entry of the filter matches.

    """
    for path, condition in criteria.items():
        if path == "$or":
            branches = condition
            if not isinstance(branches, list | tuple):
                message = f"$or takes a list, got {branches!r}"
                raise TypeError(message)
            if not any(_matches(document, branch) for branch in branches):
                return False
            continue
        if not _matches_value(_resolve(document, path), condition):
            return False
    return True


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
        *,
        return_document: object | None = None,
    ) -> dict[str, Any] | None:
        """Record the filter and update, and answer the claimed document.

        This is the one method that **evaluates** the filter: a claim is its
        predicate, so a seeded row that fails the predicate must answer ``None``
        exactly as the driver would. A row of another tenant, a row under a live
        lease and a finished row therefore all behave as absent here, and the
        claim's silence is measured rather than assumed.

        The driver answers the **pre-image** unless ``return_document`` asks for
        the document after the update. The fake honours that flag, so a spec
        measures whichever seam the implementation chose: a repository that
        reconstructs the post-image itself (``repositories/base.py``) and one that
        asks the driver for it are both observable, and neither has to edit this
        double to pass.

        The seeded document is never mutated: a unit spec reseeds rather than
        depending on a write the fake applied.

        Args:
            filter: The filter the repository built.
            update: The update document the repository built.
            upsert: Whether the call asked for an upsert.
            session: The transaction session, when one was passed.
            return_document: The driver's flag; the after-image is answered when
                the caller asks for it, as ``ReturnDocument.AFTER`` spells it.

        Returns:
            The seeded document (pre-image), the document the update leaves
            (after-image), or ``None`` when no seeded document matches the filter.

        """
        self.calls.append(
            RecordedCall(self.name, "find_one_and_update", filter, update, upsert, session)
        )
        self._raise_if_failing()
        document = next(
            (seeded for seeded in self.documents if _matches(seeded, dict(filter))), None
        )
        if document is None:
            return None
        if _wants_after(return_document):
            return _after_image(document, update)
        return document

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
