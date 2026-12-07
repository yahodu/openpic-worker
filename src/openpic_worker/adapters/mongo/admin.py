"""The driver-shaped store access the admin commands run through.

Contract: `docs/CONVENTIONS.md` §7 (the admin commands are one-off
``python -m openpic_worker.admin.<name>`` scripts that never run at boot) and
§1.1 with §8 (the document store stays behind the adapter). The database
design's §17.3 declares the ``imageFaces`` index set and §21 summarises it.

Three facts only the driver can supply live here: the index catalogue, whose
``key`` is a ``SON`` and never a list of pairs; the refusal a non-Atlas
deployment answers for ``$listSearchIndexes``; and the BSON ``_id`` that a
resumable cursor's hexadecimal string spells.
The admin package names no driver module, which
``tests/unit/test_admin_contracts.py`` pins.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from bson import ObjectId
from pymongo.errors import OperationFailure

from openpic_worker.repositories.collections import FACE_MODELS, IMAGE_FACES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "UNSUPPORTED_STAGE_CODES",
    "AdminDatabase",
    "LiveRegularIndex",
    "LiveSearchIndex",
    "backfill_page",
    "count_faces",
    "read_face_models",
    "read_regular_indexes",
    "read_search_indexes",
    "write_space_vector",
]

#: The error codes a deployment that cannot serve a search index answers for
#: ``$listSearchIndexes``: 40324 is an unknown stage (an older ``mongod``), and
#: 6047401 is ``mongod`` 7's "$listSearchIndexes stage is only allowed on MongoDB
#: Atlas". Anything else is a real failure and must not read as "unsupported".
UNSUPPORTED_STAGE_CODES = frozenset({40324, 6_047_401})

#: One declared key of a regular index: the field and its direction.
IndexKey = tuple[str, int]

#: One live regular index as the catalogue reports it: name, ordered keys, unique.
LiveRegularIndex = tuple[str, tuple[IndexKey, ...], bool]

#: One live search index: its name and every ``(path, dimensions)`` vector field
#: its current definition declares.
LiveSearchIndex = tuple[str, tuple[IndexKey, ...]]

#: The one ``_id`` order a bounded backfill resumes on.
_ID = "_id"


class _AdminCursor(Protocol):
    """The one cursor operation an admin read is read with."""

    async def to_list(self, length: int | None = None) -> Sequence[object]:
        """Return every answered row, or the first ``length`` of them."""
        ...


class _AdminCollection(Protocol):
    """The collection operations an admin command issues."""

    async def list_indexes(self) -> _AdminCursor:
        """Return the cursor over the regular index catalogue."""
        ...

    async def list_search_indexes(self) -> _AdminCursor:
        """Return the cursor over the Atlas search indexes, or raise the refusal."""
        ...

    def find(
        self,
        criteria: Mapping[str, object],
        /,
        *,
        sort: Sequence[tuple[str, int]],
        limit: int | None = None,
    ) -> _AdminCursor:
        """Return the rows a filter matches, ordered and bounded."""
        ...

    async def count_documents(self, criteria: Mapping[str, object], /) -> int:
        """Return how many stored documents a filter matches."""
        ...

    async def update_one(
        self,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        /,
    ) -> object:
        """Apply one update and answer the driver's result."""
        ...


class AdminDatabase(Protocol):
    """The database handle the admin commands read and write through."""

    def __getitem__(self, name: str) -> _AdminCollection:
        """Return the collection for a name, as the driver spells it."""
        ...


def _key_pairs(key: object) -> tuple[IndexKey, ...]:
    """Return one index's key specification as ordered pairs.

    The catalogue answers a ``SON``, whose iteration order is the declared key
    order; a fake may seed the same mapping, so one branch covers both.

    Args:
        key: The catalogue's ``key`` value.

    Returns:
        The ``(field, direction)`` pairs, empty when the value is not a mapping.

    """
    if not isinstance(key, dict):
        return ()
    return tuple((str(field), int(direction)) for field, direction in key.items())


async def read_regular_indexes(database: AdminDatabase) -> tuple[LiveRegularIndex, ...]:
    """Return the live regular indexes of ``imageFaces``.

    Args:
        database: The database handle, real or fake.

    Returns:
        One ``(name, keys, unique)`` entry per index the catalogue reports,
        ``_id_`` included when the server reports it.

    """
    cursor = await database[IMAGE_FACES].list_indexes()
    return tuple(
        (
            str(cast("Mapping[str, object]", row).get("name", "")),
            _key_pairs(cast("Mapping[str, object]", row).get("key")),
            bool(cast("Mapping[str, object]", row).get("unique", False)),
        )
        for row in await cursor.to_list(length=None)
    )


async def read_search_indexes(database: AdminDatabase) -> tuple[LiveSearchIndex, ...] | None:
    """Return the live Atlas search indexes, or ``None`` when the deployment cannot.

    Args:
        database: The database handle, real or fake.

    Returns:
        One ``(name, vector fields)`` entry per search index, or ``None`` when
        the deployment refuses ``$listSearchIndexes`` — a replica set answers
        code 40324 — so the caller reports the index as unsupported rather than
        as missing.

    Raises:
        OperationFailure: Any other driver failure, which is neither drift nor
            an unsupported deployment and must not be reported as either.

    """
    try:
        cursor = await database[IMAGE_FACES].list_search_indexes()
        rows = await cursor.to_list(length=None)
    except OperationFailure as error:
        if error.code not in UNSUPPORTED_STAGE_CODES:
            raise
        return None
    return tuple(
        (
            str(cast("Mapping[str, object]", row).get("name", "")),
            _vector_fields(cast("Mapping[str, object]", row).get("latestDefinition")),
        )
        for row in rows
    )


def _vector_fields(definition: object) -> tuple[IndexKey, ...]:
    """Return every vector field a search index's definition declares.

    Args:
        definition: The index's ``latestDefinition`` document.

    Returns:
        The ``(path, dimensions)`` pairs, empty when no vector field is declared.

    """
    if not isinstance(definition, dict):
        return ()
    fields = cast("Mapping[str, object]", definition).get("fields")
    if not isinstance(fields, list):
        return ()
    return tuple(
        (str(field["path"]), int(cast("int", field["numDimensions"])))
        for field in cast("list[Mapping[str, object]]", fields)
        if field.get("type") == "vector"
    )


async def read_face_models(database: AdminDatabase) -> tuple[Mapping[str, object], ...]:
    """Return every recognition model that is still in service.

    Args:
        database: The database handle, real or fake.

    Returns:
        The ``faceModels`` documents whose role is recognition and whose status
        is not retired, so a retired space is not reported as drift.

    """
    cursor = database[FACE_MODELS].find(
        {"role": "recognition", "status": {"$ne": "retired"}},
        sort=[(_ID, 1)],
    )
    return tuple(cast("Mapping[str, object]", row) for row in await cursor.to_list(length=None))


async def count_faces(
    database: AdminDatabase, *, space_key: str, event_id: str | None
) -> tuple[int, int]:
    """Return how many face rows carry a space, and how many rows exist in scope.

    Args:
        database: The database handle, real or fake.
        space_key: The embedding space being measured.
        event_id: The event to scope both counts to, or ``None`` for every event.

    Returns:
        The covered count and the total count, over the same scope.

    """
    criteria: dict[str, object] = {}
    if event_id is not None:
        criteria["eventId"] = ObjectId(event_id)
    collection = database[IMAGE_FACES]
    total = await collection.count_documents(criteria)
    covered = await collection.count_documents({**criteria, "spaceKeys": space_key})
    return covered, total


async def backfill_page(
    database: AdminDatabase, *, space_key: str, cursor: str | None, limit: int
) -> tuple[tuple[Mapping[str, object], ...], str | None]:
    """Return one bounded page of rows that do not carry a space yet.

    One row is read past the bound to decide whether a further candidate exists,
    so a page that exactly fills its bound and exhausts the set answers no
    cursor instead of one that would lead to an empty run.

    Args:
        database: The database handle, real or fake.
        space_key: The embedding space being backfilled.
        cursor: The last ``_id`` the previous run reached, or ``None`` to start.
        limit: The most rows this invocation may scan.

    Returns:
        The page, in ``_id`` order, and the cursor to resume after it, or
        ``None`` when the page exhausted the candidate set.

    """
    criteria: dict[str, object] = {"spaceKeys": {"$ne": space_key}}
    if cursor is not None:
        criteria[_ID] = {"$gt": ObjectId(cursor)}
    rows = (
        await database[IMAGE_FACES]
        .find(criteria, sort=[(_ID, 1)], limit=limit + 1)
        .to_list(length=None)
    )
    page = tuple(cast("Mapping[str, object]", row) for row in rows[:limit])
    beyond = len(rows) > limit
    return page, str(page[-1].get(_ID)) if beyond and page else None


async def write_space_vector(
    database: AdminDatabase,
    row_id: object,
    *,
    space_key: str,
    vector: Sequence[float],
) -> None:
    """Store one space's vector beside the ones a row already carries.

    The space list is accumulated, never assigned: a ``$set`` of the whole list
    would erase the spaces a promotion is holding open (schema §17.2 step 3).

    Args:
        database: The database handle, real or fake.
        row_id: The face row's ``_id``, which is unique platform-wide.
        space_key: The embedding space being filled.
        vector: The re-embedded recognition vector.

    """
    await database[IMAGE_FACES].update_one(
        {_ID: row_id},
        {
            "$set": {f"vectors.{space_key}": list(vector)},
            "$addToSet": {"spaceKeys": space_key},
        },
    )
