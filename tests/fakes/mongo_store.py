"""An in-memory MongoDB that applies the writes, so a spec measures stored rows.

Contract: `docs/CONVENTIONS.md` §3 — "replace external systems with in-memory
fakes; prefer fakes over mocks", and "a fake has behaviour, not a call log". The
unit fake in ``tests/fakes/mongo.py`` answers seeded documents and never mutates
one, which is right for a claim predicate (a claim *is* its filter). The
``event_image`` arm needs the other half: an upsert that really dedupes on the
documented unique key, an ``$addToSet`` that accumulates, and a store a second
run reads back. That is what this module is.

Two behaviours are the point:

- **the write is applied.** ``$set``, ``$setOnInsert``, ``$inc`` and
  ``$addToSet`` mutate a document in place; an ``upsert`` that matches nothing
  inserts one, so a re-run over the same ``{imageId, faceIndex}`` key leaves the
  row count unchanged and a dual-space backfill accumulates ``spaceKeys``.
- **the write is recorded.** Every write is kept as a ``WriteRecord`` with the
  collection, the filter and the update document, which is how the closed write
  surface (conventions §1.2) is measured: the touched paths are read off the
  recorded updates rather than off the implementation.

``find_one_and_update`` answers the **pre-image** and applies the update, which
is the driver's default (``return_document`` unset) and the shape
``repositories/base.py`` reconstructs the post-image from. Filter evaluation is
the shared ``fakes.mongo`` matcher, so both unit doubles agree on what a filter
means instead of growing two vocabularies.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from bson import ObjectId

from fakes.mongo import FakeClient, FakeUpdateResult, _matches

__all__ = [
    "StoreCollection",
    "StoreCursor",
    "StoreDatabase",
    "WriteRecord",
    "touched_paths",
]

#: The operators this double implements; an unknown one raises rather than
#: silently writing nothing, because a write nobody applied must never look clean.
_OPERATORS = frozenset({"$set", "$setOnInsert", "$inc", "$addToSet"})

#: The collections whose single-row read is a work-item read: a spec measuring the
#: arm's stage order sees the same ``read`` stage for a selfie and an event image.
_WORK_ITEM_COLLECTIONS = frozenset({"event_images", "selfies"})


@dataclass(frozen=True)
class WriteRecord:
    """One write the store applied, as the repository built it."""

    collection: str
    operation: str
    filter: Mapping[str, Any]
    update: Mapping[str, Any]
    upsert: bool = False


def _assign(target: dict[str, Any], parts: list[str], value: object) -> None:
    """Assign ``value`` at a dotted path, creating intermediate documents.

    Args:
        target: The document to modify.
        parts: The path split on ``.``.
        value: The value to store at the path.

    """
    key = parts[0]
    if len(parts) == 1:
        target[key] = value
        return
    child = target.setdefault(key, {})
    if isinstance(child, dict):
        _assign(cast("dict[str, Any]", child), parts[1:], value)


def _increment(target: dict[str, Any], parts: list[str], amount: object) -> None:
    """Add an integer at a dotted path, treating an absent field as zero.

    Args:
        target: The document to modify.
        parts: The path split on ``.``.
        amount: The increment; a non-integer is ignored, as the driver ignores one.

    """
    step = amount if isinstance(amount, int) else 0
    key = parts[0]
    if len(parts) == 1:
        current = target.get(key)
        target[key] = (current if isinstance(current, int) else 0) + step
        return
    child = target.setdefault(key, {})
    if isinstance(child, dict):
        _increment(cast("dict[str, Any]", child), parts[1:], amount)


def _add_to_set(target: dict[str, Any], parts: list[str], value: object) -> None:
    """Append every candidate to an array field at a dotted path, once each.

    Args:
        target: The document to modify.
        parts: The path split on ``.``.
        value: A scalar, or ``{"$each": [...]}`` as the driver spells it.

    """
    candidates: list[object]
    if isinstance(value, Mapping) and "$each" in value:
        each = cast("Mapping[str, Any]", value)["$each"]
        candidates = list(cast("list[object]", each))
    else:
        candidates = [value]
    key = parts[0]
    parent = target if len(parts) == 1 else target.setdefault(key, {})
    if not isinstance(parent, dict):
        return
    if len(parts) == 1:
        current = parent.setdefault(key, [])
        if isinstance(current, list):
            array = cast("list[object]", current)
            for candidate in candidates:
                if candidate not in array:
                    array.append(candidate)
        return
    _add_to_set(cast("dict[str, Any]", parent), parts[1:], value)


def _apply(document: dict[str, Any], update: Mapping[str, Any], *, inserting: bool) -> None:
    """Apply one update document to a stored document.

    Args:
        document: The document to modify in place.
        update: The update document the repository built.
        inserting: Whether the update creates the row, which is when
            ``$setOnInsert`` applies.

    Raises:
        NotImplementedError: When the update names an operator this double does
            not implement, so a write nobody applied cannot look clean.

    """
    unknown = sorted(str(operator) for operator in update if operator not in _OPERATORS)
    if unknown:
        message = f"the store fake does not implement {unknown}"
        raise NotImplementedError(message)
    set_fields = update.get("$set")
    if isinstance(set_fields, Mapping):
        for path, value in set_fields.items():
            _assign(document, str(path).split("."), copy.deepcopy(value))
    insert_fields = update.get("$setOnInsert")
    if inserting and isinstance(insert_fields, Mapping):
        for path, value in insert_fields.items():
            _assign(document, str(path).split("."), copy.deepcopy(value))
    increments = update.get("$inc")
    if isinstance(increments, Mapping):
        for path, amount in increments.items():
            _increment(document, str(path).split("."), amount)
    additions = update.get("$addToSet")
    if isinstance(additions, Mapping):
        for path, value in additions.items():
            _add_to_set(document, str(path).split("."), copy.deepcopy(value))


def _seed_equality(document: dict[str, Any], criteria: Mapping[str, Any]) -> None:
    """Copy a filter's equality entries into an upsert's base document.

    An operator entry (``$in``, ``$lt``) contributes no field, which is how the
    driver seeds an upsert from its filter.

    Args:
        document: The base document to fill in place.
        criteria: The filter the repository built.

    """
    for path, value in criteria.items():
        if str(path).startswith("$"):
            continue
        if isinstance(value, Mapping) and any(str(key).startswith("$") for key in value):
            continue
        document[str(path)] = copy.deepcopy(value)


def _request_parts(request: object) -> tuple[Mapping[str, Any], Mapping[str, Any], bool]:
    """Return the filter, the update and the upsert flag of one bulk request.

    Args:
        request: A ``pymongo.UpdateOne``, or a mapping spelling the three fields.

    Returns:
        The three parts, so the caller never branches on the request's type.

    """
    if isinstance(request, Mapping):
        mapping = cast("Mapping[str, Any]", request)
        criteria = cast("Mapping[str, Any]", mapping.get("filter") or {})
        update = cast("Mapping[str, Any]", mapping.get("update") or {})
        return criteria, update, bool(mapping.get("upsert"))
    criteria = cast("Mapping[str, Any]", getattr(request, "_filter", {}))
    update = cast("Mapping[str, Any]", getattr(request, "_doc", {}))
    return criteria, update, bool(getattr(request, "_upsert", False))


@dataclass(frozen=True)
class StoreBulkResult:
    """The driver's ``BulkWriteResult`` fields a repository may branch on."""

    matched_count: int
    modified_count: int
    upserted_count: int


class StoreCursor:
    """The driver's async cursor, over the rows an aggregation answered."""

    def __init__(self, rows: list[Mapping[str, Any]]) -> None:
        """Bind the rows the search answered.

        Args:
            rows: The projected decision rows, in answer order.

        """
        self._rows = [copy.deepcopy(dict(row)) for row in rows]

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        """Return the rows, as ``AsyncCursor.to_list`` does.

        Args:
            length: The maximum number of rows, or ``None`` for all of them.

        Returns:
            The answered rows, in order.

        """
        if length is None:
            return list(self._rows)
        return self._rows[:length]

    def __aiter__(self) -> StoreCursor:
        """Return this cursor, positioned before its first row.

        Returns:
            This cursor.

        """
        return self

    async def __anext__(self) -> dict[str, Any]:
        """Return the next row, or stop.

        Returns:
            The next answered row.

        Raises:
            StopAsyncIteration: When every row has been answered.

        """
        if not self._rows:
            raise StopAsyncIteration
        return self._rows.pop(0)


class StoreCollection:
    """One collection that applies every write and records it."""

    def __init__(
        self,
        name: str,
        *,
        timeline: list[str] | None = None,
        writes: list[WriteRecord] | None = None,
    ) -> None:
        """Bind the collection name and the two recording lists.

        Args:
            name: The collection name the repository asked for.
            timeline: The shared stage timeline, when the caller observes order.
            writes: The shared write log, so every collection reports into one.

        """
        self.name = name
        self.documents: list[dict[str, Any]] = []
        self.timeline: list[str] = timeline if timeline is not None else []
        self.writes: list[WriteRecord] = writes if writes is not None else []
        self.failure: BaseException | None = None
        #: Every aggregation this collection was asked to run, as the caller built it.
        self.aggregates: list[list[dict[str, Any]]] = []
        #: Every ``find_one`` filter this collection answered, so a spec can prove a
        #: candidate set was never read into Python.
        self.reads: list[Mapping[str, Any]] = []
        #: The rows an aggregation answers, in order.
        self.aggregate_answers: list[Mapping[str, Any]] = []
        #: Failures one aggregation call spends, first one first; the last repeats.
        self.aggregate_failures: list[BaseException | None] = []
        #: Failures one ``bulk_write`` call spends, first one first; the last repeats.
        self.bulk_failures: list[BaseException | None] = []
        #: How many ``bulk_write`` calls this collection was asked to run.
        self.bulk_calls = 0

    def answer_aggregate(self, *rows: Mapping[str, Any]) -> StoreCollection:
        """Seed the rows the next aggregation answers.

        Args:
            *rows: The documents the search returns, already projected.

        Returns:
            This collection, so a seed chains.

        """
        self.aggregate_answers.extend(copy.deepcopy(dict(row)) for row in rows)
        return self

    def fail_aggregate(self, *failures: BaseException | None) -> StoreCollection:
        """Bind the failures aggregation calls spend, one per call.

        The last failure repeats, so a spec can fail every attempt or only the
        first one: a ``None`` entry binds a call that answers normally.

        Args:
            *failures: The failures, in call order.

        Returns:
            This collection, so a binding chains.

        """
        self.aggregate_failures.extend(failures)
        return self

    def fail_bulk(self, *failures: BaseException | None) -> StoreCollection:
        """Bind the failures ``bulk_write`` calls spend, one per call.

        Args:
            *failures: The failures, in call order.

        Returns:
            This collection, so a binding chains.

        """
        self.bulk_failures.extend(failures)
        return self

    def _spent(self, queued: list[BaseException | None]) -> BaseException | None:
        """Return the failure one call spends, leaving the last one in place.

        Args:
            queued: The failures the caller bound.

        Returns:
            The failure for this call, or ``None`` when none was bound.

        """
        if not queued:
            return None
        if len(queued) > 1:
            return queued.pop(0)
        return queued[0]

    def seed(self, *documents: Mapping[str, Any]) -> StoreCollection:
        """Add documents the reads and the upserts answer.

        Args:
            *documents: The stored documents, in stored order.

        Returns:
            This collection, so a seed chains.

        """
        self.documents.extend(copy.deepcopy(dict(document)) for document in documents)
        return self

    def _raise_if_failing(self) -> None:
        """Raise the failure a spec planted, if it planted one."""
        if self.failure is not None:
            raise self.failure

    def _matching_index(self, criteria: Mapping[str, Any]) -> int | None:
        """Return the index of the first document a filter matches.

        Args:
            criteria: The filter the repository built.

        Returns:
            The index, or ``None`` when no stored document matches.

        """
        for index, document in enumerate(self.documents):
            if _matches(document, dict(criteria)):
                return index
        return None

    def _record(
        self,
        operation: str,
        criteria: Mapping[str, Any],
        update: Mapping[str, Any],
        *,
        upsert: bool,
        stage: str,
    ) -> None:
        """Append one write to both logs.

        Args:
            operation: The driver operation name.
            criteria: The filter the repository built.
            update: The update document.
            upsert: Whether a matching insert is allowed.
            stage: The stage label the timeline records.

        """
        self.writes.append(WriteRecord(self.name, operation, dict(criteria), dict(update), upsert))
        self.timeline.append(stage)

    async def find_one(
        self, criteria: Mapping[str, Any], session: object | None = None
    ) -> dict[str, Any] | None:
        """Answer the first stored document a filter matches.

        The read is labelled by collection, so a spec can tell the work-item read
        apart from the asset read the download depends on.

        Args:
            criteria: The filter the repository built.
            session: The transaction session, when one was passed.

        Returns:
            A copy of the stored document, or ``None``.

        """
        del session
        self.reads.append(dict(criteria))
        self.timeline.append("read" if self.name in _WORK_ITEM_COLLECTIONS else f"read:{self.name}")
        self._raise_if_failing()
        index = self._matching_index(criteria)
        return None if index is None else copy.deepcopy(self.documents[index])

    async def update_one(
        self,
        criteria: Mapping[str, Any],
        update: Mapping[str, Any],
        *,
        upsert: bool = False,
        session: object | None = None,
    ) -> FakeUpdateResult:
        """Apply one update, inserting a row when ``upsert`` asks for it.

        Args:
            criteria: The filter the repository built.
            update: The update document.
            upsert: Whether a matching insert is allowed.
            session: The transaction session, when one was passed.

        Returns:
            The driver-shaped result, so ``matched_count`` and ``upserted_id``
            are observable exactly as the driver reports them.

        """
        del session
        stage = "face_count" if _touches(update, "faceCount") else "renew"
        if _touches(update, "embedding"):
            stage = "embedding"
        self._record("update_one", criteria, update, upsert=upsert, stage=stage)
        self._raise_if_failing()
        index = self._matching_index(criteria)
        if index is not None:
            _apply(self.documents[index], update, inserting=False)
            return FakeUpdateResult(matched_count=1, modified_count=1)
        if not upsert:
            return FakeUpdateResult(matched_count=0, modified_count=0)
        document: dict[str, Any] = {}
        _seed_equality(document, criteria)
        document.setdefault("_id", ObjectId())
        _apply(document, update, inserting=True)
        self.documents.append(document)
        return FakeUpdateResult(matched_count=0, modified_count=0, upserted_id=document.get("_id"))

    async def find_one_and_update(
        self,
        criteria: Mapping[str, Any],
        update: Mapping[str, Any],
        *,
        upsert: bool = False,
        session: object | None = None,
    ) -> dict[str, Any] | None:
        """Apply one atomic update and answer the **pre-image**.

        Args:
            criteria: The filter the repository built.
            update: The update document.
            upsert: Whether a matching insert is allowed.
            session: The transaction session, when one was passed.

        Returns:
            The document as it was before the update, or ``None``.

        """
        del session
        self._record("find_one_and_update", criteria, update, upsert=upsert, stage="claim")
        self._raise_if_failing()
        index = self._matching_index(criteria)
        if index is None:
            if not upsert:
                return None
            document: dict[str, Any] = {}
            _seed_equality(document, criteria)
            document.setdefault("_id", ObjectId())
            _apply(document, update, inserting=True)
            self.documents.append(document)
            return None
        before = copy.deepcopy(self.documents[index])
        _apply(self.documents[index], update, inserting=False)
        return before

    async def bulk_write(self, requests: object, session: object | None = None) -> StoreBulkResult:
        """Apply an unordered batch of upserts, in the order they were given.

        Args:
            requests: The ``pymongo.UpdateOne`` operations, or mappings.
            session: The transaction session, when one was passed.

        Returns:
            The driver-shaped result of the whole batch.

        """
        del session
        self.timeline.append("upsert")
        self.bulk_calls += 1
        self._raise_if_failing()
        failure = self._spent(self.bulk_failures)
        if failure is not None:
            raise failure
        matched = 0
        inserted = 0
        for request in cast("list[object] | tuple[object, ...]", requests):
            criteria, update, upsert = _request_parts(request)
            self.writes.append(
                WriteRecord(self.name, "bulk_write", dict(criteria), dict(update), upsert)
            )
            index = self._matching_index(criteria)
            if index is not None:
                matched += 1
                _apply(self.documents[index], update, inserting=False)
                continue
            if not upsert:
                continue
            document: dict[str, Any] = {}
            _seed_equality(document, criteria)
            document.setdefault("_id", ObjectId())
            _apply(document, update, inserting=True)
            self.documents.append(document)
            inserted += 1
        return StoreBulkResult(
            matched_count=matched, modified_count=matched, upserted_count=inserted
        )

    async def aggregate(self, pipeline: object, session: object | None = None) -> StoreCursor:
        """Answer a seeded aggregation and record the pipeline it was given.

        A spec reads the recorded pipeline to judge the stage shape, and reads
        ``reads`` to prove no candidate document was loaded into Python: the
        search is the only data path this double offers.

        Args:
            pipeline: The aggregation stages the caller built.
            session: The transaction session, when one was passed.

        Returns:
            The cursor over the seeded answer rows.

        """
        del session
        stages = cast("list[Mapping[str, Any]]", pipeline)
        self.aggregates.append(copy.deepcopy([dict(stage) for stage in stages]))
        self.timeline.append("search")
        self._raise_if_failing()
        failure = self._spent(self.aggregate_failures)
        if failure is not None:
            raise failure
        return StoreCursor(self.aggregate_answers[:])

    async def count_documents(
        self, criteria: Mapping[str, Any], session: object | None = None
    ) -> int:
        """Return how many stored documents a filter matches.

        Args:
            criteria: The filter the repository built.
            session: The transaction session, when one was passed.

        Returns:
            The match count.

        """
        del session
        self._raise_if_failing()
        return sum(1 for document in self.documents if _matches(document, dict(criteria)))


def _touches(update: Mapping[str, Any], field: str) -> bool:
    """Return whether an update names a dotted field under any operator.

    Args:
        update: The update document.
        field: The leaf field name to look for.

    Returns:
        ``True`` when a ``$set``/``$setOnInsert`` path ends with ``field``.

    """
    for operator in ("$set", "$setOnInsert"):
        payload = update.get(operator)
        if not isinstance(payload, Mapping):
            continue
        if any(str(key).split(".")[-1] == field for key in payload):
            return True
    return False


@dataclass
class StoreDatabase:
    """A database of applying collections, sharing one write log and timeline."""

    timeline: list[str] = field(default_factory=list)
    writes: list[WriteRecord] = field(default_factory=list)
    client: FakeClient = field(default_factory=FakeClient)
    collections: dict[str, StoreCollection] = field(default_factory=dict)

    def get_collection(self, name: str) -> StoreCollection:
        """Return the collection for a name, creating it on first use.

        Args:
            name: The collection name.

        Returns:
            The applying collection.

        """
        if name not in self.collections:
            self.collections[name] = StoreCollection(
                name, timeline=self.timeline, writes=self.writes
            )
        return self.collections[name]

    def __getitem__(self, name: str) -> StoreCollection:
        """Return the collection for a name, as the driver spells it.

        Args:
            name: The collection name.

        Returns:
            The applying collection.

        """
        return self.get_collection(name)

    def seed(self, name: str, *documents: Mapping[str, Any]) -> StoreCollection:
        """Seed documents into one collection.

        Args:
            name: The collection name.
            *documents: The stored documents.

        Returns:
            The seeded collection.

        """
        return self.get_collection(name).seed(*documents)

    def documents(self, name: str) -> tuple[Mapping[str, Any], ...]:
        """Return every stored document of one collection, in stored order.

        Args:
            name: The collection name.

        Returns:
            The documents, or an empty tuple when the collection is absent.

        """
        collection = self.collections.get(name)
        return () if collection is None else tuple(collection.documents)


#: The operators each collection's write is attributed to, for the closed list.
#: ``imageFaces`` is attributed to one row upsert, because a face document is
#: written whole: enumerating its paths would restate the schema, not the surface.
_COLLECTION_PATHS = {
    "event_images": ("$set", "$setOnInsert", "$inc"),
    "selfies": ("$set", "$setOnInsert", "$inc"),
}


def touched_paths(database: StoreDatabase) -> frozenset[tuple[str, str]]:
    """Return every path the store was asked to write, as ``(collection, path)``.

    Args:
        database: The store a run wrote through.

    Returns:
        The closed write surface a spec compares against conventions §1.2: one
        entry per dotted field a ``$set``/``$setOnInsert``/``$addToSet`` names,
        and one ``("imageFaces", "<row>")`` entry per document upsert.

    """
    paths: set[tuple[str, str]] = set()
    for record in database.writes:
        operators = _COLLECTION_PATHS.get(record.collection, ())
        for operator in operators:
            payload = record.update.get(operator)
            if not isinstance(payload, Mapping):
                continue
            for path in payload:
                paths.add((record.collection, str(path)))
        if record.collection == "imageFaces":
            paths.add((record.collection, "<row>"))
    return frozenset(paths)
