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

from fakes.mongo import FakeClient, FakeUpdateResult, _matches, _resolve

__all__ = [
    "StoreCollection",
    "StoreCursor",
    "StoreDatabase",
    "StoreFindCursor",
    "WriteRecord",
    "touched_paths",
]

#: The one index every collection carries on a real server, so a fake that was
#: never seeded still answers what the driver answers.
_ID_INDEX: dict[str, Any] = {"name": "_id_", "key": [("_id", 1)], "unique": False}

#: The operators this double implements; an unknown one raises rather than
#: silently writing nothing, because a write nobody applied must never look clean.
#: ``$unset`` and ``$pull`` are implemented so a write that *removes* the old
#: space is applied and then measured, instead of dying as an unknown operator and
#: hiding which assertion it broke.
_OPERATORS = frozenset({"$set", "$setOnInsert", "$inc", "$addToSet", "$unset", "$pull"})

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


def _unset(target: dict[str, Any], parts: list[str], value: object) -> None:
    """Remove a field at a dotted path, as ``$unset`` does.

    Args:
        target: The document to modify.
        parts: The path split on ``.``.
        value: Ignored, as the driver ignores it.

    """
    del value
    key = parts[0]
    if len(parts) == 1:
        target.pop(key, None)
        return
    child = target.get(key)
    if isinstance(child, dict):
        _unset(cast("dict[str, Any]", child), parts[1:], None)


def _pull(target: dict[str, Any], parts: list[str], value: object) -> None:
    """Remove every array element equal to ``value`` at a dotted path.

    Args:
        target: The document to modify.
        parts: The path split on ``.``.
        value: The element to remove.

    """
    parent: object = target
    for part in parts[:-1]:
        if not isinstance(parent, dict):
            return
        parent = parent.get(part)
    if not isinstance(parent, dict):
        return
    current = parent.get(parts[-1])
    if isinstance(current, list):
        parent[parts[-1]] = [item for item in current if item != value]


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
    if inserting:
        for path, value in _payload(update, "$setOnInsert").items():
            _assign(document, str(path).split("."), copy.deepcopy(value))
    for path, value in _payload(update, "$set").items():
        _assign(document, str(path).split("."), copy.deepcopy(value))
    for path, amount in _payload(update, "$inc").items():
        _increment(document, str(path).split("."), amount)
    for path, value in _payload(update, "$addToSet").items():
        _add_to_set(document, str(path).split("."), copy.deepcopy(value))
    for path, value in _payload(update, "$unset").items():
        _unset(document, str(path).split("."), value)
    for path, value in _payload(update, "$pull").items():
        _pull(document, str(path).split("."), value)


def _payload(update: Mapping[str, Any], operator: str) -> Mapping[str, Any]:
    """Return one operator's payload, or an empty mapping when it is absent.

    Args:
        update: The update document the repository built.
        operator: The operator whose payload is wanted.

    Returns:
        The mapping-shaped payload, empty when the operator is absent or scalar.

    """
    payload = update.get(operator)
    return cast("Mapping[str, Any]", payload) if isinstance(payload, Mapping) else {}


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
        #: The regular indexes this collection reports, ``_id_`` included.
        self.indexes: list[Mapping[str, Any]] = [dict(_ID_INDEX)]
        #: The Atlas search indexes this collection reports, keyed by name.
        self.search_indexes: list[Mapping[str, Any]] = []
        #: Failures one ``list_search_indexes`` call spends, first one first; the
        #: last repeats. A non-Atlas deployment is modelled by raising here.
        self.search_index_failures: list[BaseException | None] = []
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

    def seed_indexes(self, *documents: Mapping[str, Any]) -> StoreCollection:
        """Replace the regular-index catalogue this collection reports.

        Args:
            *documents: The driver's index documents, ``_id_`` included when the
                caller wants it reported.

        Returns:
            This collection, so a seed chains.

        """
        self.indexes = [copy.deepcopy(dict(document)) for document in documents]
        return self

    def seed_search_indexes(self, *documents: Mapping[str, Any]) -> StoreCollection:
        """Seed the Atlas search-index documents a read answers.

        Args:
            *documents: The documents ``list_search_indexes`` answers.

        Returns:
            This collection, so a seed chains.

        """
        self.search_indexes.extend(copy.deepcopy(dict(document)) for document in documents)
        return self

    def fail_search_indexes(self, *failures: BaseException | None) -> StoreCollection:
        """Bind the failures ``list_search_indexes`` calls spend, last one repeating.

        Args:
            *failures: The failures, in call order.

        Returns:
            This collection, so a binding chains.

        """
        self.search_index_failures.extend(failures)
        return self

    def index_names(self) -> tuple[str, ...]:
        """Return the names of the regular indexes this collection reports.

        Returns:
            The names, in reported order.

        """
        return tuple(str(document.get("name")) for document in self.indexes)

    async def list_indexes(self) -> StoreCursor:
        """Answer the regular index catalogue, as ``list_indexes`` does.

        Returns:
            The cursor over the seed index documents.

        """
        self.timeline.append("indexes")
        self._raise_if_failing()
        return StoreCursor(self.indexes)

    async def list_search_indexes(self, name: str | None = None) -> StoreCursor:
        """Answer the search-index documents, or raise the deployment's refusal.

        A non-Atlas deployment refuses the ``$listSearchIndexes`` stage, which the
        driver reports as an ``OperationFailure``; the fake replays one the caller
        bound, so the unsupported path is measured and not assumed.

        Args:
            name: The index name to select, or ``None`` for every index.

        Returns:
            The cursor over the selected documents.

        """
        self.timeline.append("search_indexes")
        self._raise_if_failing()
        failure = self._spent(self.search_index_failures)
        if failure is not None:
            raise failure
        return StoreCursor(
            [
                document
                for document in self.search_indexes
                if name is None or document.get("name") == name
            ]
        )

    async def create_index(self, keys: object, **options: object) -> str:
        """Record a create-index write, so a read-only run is measurable.

        Args:
            keys: The index key specification.
            **options: The driver's index options, ``name`` and ``unique`` included.

        Returns:
            The index name the server would have answered.

        """
        name = str(options.get("name") or _index_name(keys))
        self.writes.append(WriteRecord(self.name, "create_index", {}, {"keys": keys, **options}))
        self.timeline.append("create_index")
        self.indexes.append(
            {
                "name": name,
                "key": dict(cast("list[tuple[str, int]]", keys)),
                "unique": bool(options.get("unique", False)),
            }
        )
        return name

    async def drop_index(self, name: str) -> None:
        """Record a drop-index write and remove the index.

        Args:
            name: The index name to drop.

        """
        self.writes.append(WriteRecord(self.name, "drop_index", {"name": name}, {}))
        self.timeline.append("drop_index")
        self.indexes = [document for document in self.indexes if document.get("name") != name]

    async def drop_indexes(self) -> None:
        """Record a drop-all-indexes write, leaving only the ``_id_`` index."""
        self.writes.append(WriteRecord(self.name, "drop_indexes", {}, {}))
        self.timeline.append("drop_indexes")
        self.indexes = [dict(_ID_INDEX)]

    def find(
        self,
        criteria: Mapping[str, Any] | None = None,
        *args: object,
        sort: object = None,
        limit: int | None = None,
    ) -> StoreFindCursor:
        """Answer the documents a filter matches, as the driver's cursor does.

        The driver returns the cursor synchronously and the rows are read with
        ``to_list`` or ``async for``, so the fake answers the same shape.

        Args:
            criteria: The filter to evaluate, or ``None`` for every document.
            *args: A positional sort specification, as the driver accepts.
            sort: The sort specification, e.g. ``[("_id", 1)]``.
            limit: The maximum number of rows to answer.

        Returns:
            The cursor over the matched rows.

        """
        filter_ = dict(criteria or {})
        if args:
            sort = args[0]
        self.reads.append(filter_)
        self.timeline.append("find")
        self._raise_if_failing()
        rows = [
            copy.deepcopy(document) for document in self.documents if _matches(document, filter_)
        ]
        return StoreFindCursor(rows, sort=sort, limit=limit)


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


class StoreFindCursor:
    """The driver's find cursor: a sort, a limit and the rows a filter matched.

    The real driver returns the cursor synchronously and reads it with ``to_list``
    or ``async for``, so the fake answers the same shape. Sorting is applied on
    read, and only a present field is sortable, which is all a bounded backfill
    orders by.
    """

    def __init__(
        self, rows: list[dict[str, Any]], *, sort: object = None, limit: int | None = None
    ) -> None:
        """Bind the matched rows and the cursor's initial sort and limit.

        Args:
            rows: The rows the filter matched, as stored.
            sort: The sort specification, e.g. ``[("_id", 1)]``.
            limit: The maximum number of rows to answer.

        """
        self._rows = rows
        self._sort = _sort_pairs(sort)
        self._limit = limit
        self._position = 0
        self._answered: list[dict[str, Any]] | None = None

    def sort(self, key: object, direction: int | None = None) -> StoreFindCursor:
        """Bind the sort specification, as the driver's cursor does.

        Args:
            key: A field name, or a list of ``(field, direction)`` pairs.
            direction: The direction when ``key`` is a bare field name.

        Returns:
            This cursor, so a chain reads as the driver's.

        """
        self._sort = _sort_pairs(key if direction is None else [(key, direction)])
        self._answered = None
        return self

    def limit(self, count: int) -> StoreFindCursor:
        """Bind the maximum number of rows, as the driver's cursor does.

        Args:
            count: The row bound.

        Returns:
            This cursor, so a chain reads as the driver's.

        """
        self._limit = count
        self._answered = None
        return self

    def _resolved(self) -> list[dict[str, Any]]:
        """Apply the sort and the limit once, and answer the rows.

        Returns:
            The rows in answer order.

        """
        if self._answered is None:
            rows = list(self._rows)
            for field, direction in reversed(self._sort):
                rows.sort(
                    key=lambda document, name=field: cast("Any", _resolve(document, name)),
                    reverse=direction < 0,
                )
            if self._limit is not None:
                rows = rows[: self._limit]
            self._answered = [copy.deepcopy(row) for row in rows]
            self._position = 0
        return self._answered

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        """Return the rows, as ``AsyncCursor.to_list`` does.

        Args:
            length: The maximum number of rows, or ``None`` for every one.

        Returns:
            The answered rows, in order.

        """
        rows = self._resolved()
        return rows if length is None else rows[:length]

    def __aiter__(self) -> StoreFindCursor:
        """Return this cursor, positioned at its first row.

        Returns:
            This cursor.

        """
        self._resolved()
        return self

    async def __anext__(self) -> dict[str, Any]:
        """Return the next answered row, or stop.

        Returns:
            The next row.

        Raises:
            StopAsyncIteration: When every row has been answered.

        """
        rows = self._resolved()
        if self._position >= len(rows):
            raise StopAsyncIteration
        row = copy.deepcopy(rows[self._position])
        self._position += 1
        return row


def _sort_pairs(sort: object) -> list[tuple[str, int]]:
    """Return a sort specification as ``(field, direction)`` pairs.

    Args:
        sort: ``None``, a field name, one ``(field, direction)`` pair, or a list
            of them, as the driver accepts.

    Returns:
        The pairs, empty when no sort was bound.

    """
    if sort is None:
        return []
    if isinstance(sort, str):
        return [(sort, 1)]
    if isinstance(sort, tuple) and len(sort) == 2 and isinstance(sort[0], str):
        return [(sort[0], int(sort[1]))]
    return [
        (str(field), int(direction)) for field, direction in cast("list[tuple[str, int]]", sort)
    ]


def _index_name(keys: object) -> str:
    """Return the name MongoDB generates for an index key specification.

    Args:
        keys: ``[("imageId", 1), ("faceIndex", 1)]``.

    Returns:
        ``imageId_1_faceIndex_1``, the server's own default name.

    """
    return "_".join(
        f"{field}_{direction}" for field, direction in cast("list[tuple[str, int]]", keys)
    )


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
