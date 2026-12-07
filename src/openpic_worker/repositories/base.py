"""The tenant-scoped handle: no filter leaves here without the tenant id.

Contract: `docs/CONVENTIONS.md` §1.2 (the closed write surface), §1.3 and §9
("every tenant-scoped filter carries ``tenantId``, structurally: the repository
constructor takes the tenant id") and the schema's §18.2 (the durable
``processing`` document) and §10.3 (the tenant-scoped/platform-scoped partition).

A repository never sees a database handle. It is constructed from one of the two
handles this module builds: ``tenant_repo`` prefixes every criterion with this
tenant's id and refuses a platform collection, while ``platform_repo`` adds no
tenant predicate and refuses a tenant collection. A document whose ``tenantId``
or ``eventId`` disagrees with the handle is skipped as if absent, with one
``warn security.tenant_mismatch`` that never names the other tenant.

The driver is behind this module: a document is decoded into the JSON shape the
contract models accept (a BSON ``_id`` becomes ``id``, every nested ``ObjectId``
becomes its hex form) before validation, and a driver failure becomes one
classified ``internal_error`` with one ``error`` line and no connection string.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

from bson import ObjectId

from openpic_worker.adapters.mongo.errors import DRIVER_ERROR, DUPLICATE_KEY_ERROR
from openpic_worker.adapters.mongo.writes import upsert_one
from openpic_worker.contracts._base import ReadModel
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.work_items import ProcessingStatus
from openpic_worker.repositories.collections import (
    PLATFORM_SCOPED_COLLECTIONS,
    TENANT_SCOPED_COLLECTIONS,
)
from openpic_worker.runtime.errors import ClassifiedError, to_taxonomy

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from datetime import timedelta
    from typing import NoReturn

    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock

__all__ = [
    "ClientSessionPort",
    "PlatformRepository",
    "TenantRepository",
    "platform_repo",
    "tenant_repo",
]

#: The caller-facing message of a classified driver failure; never a query text.
_REPOSITORY_FAILURE = "the repository operation failed"

#: The caller-facing message of a refused vector search; never the index text.
_SEARCH_FAILURE = "the vector search failed"

#: The one read model a generic read returns.
ModelT = TypeVar("ModelT", bound=ReadModel)


class _UpdateResultPort(Protocol):
    """The driver's ``UpdateResult`` fields a repository branches on."""

    matched_count: int
    upserted_id: object | None


class _BulkResultPort(Protocol):
    """The driver's ``BulkWriteResult`` field a bulk upsert answers with."""

    upserted_count: int


class _AsyncCursorPort(Protocol):
    """The one cursor operation a search answer is read with."""

    async def to_list(self, length: int | None = None) -> list[Mapping[str, object]]:
        """Return every answered row, or the first ``length`` of them."""
        ...


class _AsyncCollectionPort(Protocol):
    """The three collection operations a repository may issue."""

    async def find_one(
        self, criteria: Mapping[str, object], *, session: ClientSessionPort | None = None
    ) -> Mapping[str, object] | None:
        """Return the first document matching ``criteria``, or ``None``."""
        ...

    async def update_one(
        self,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        *,
        upsert: bool = False,
        session: ClientSessionPort | None = None,
    ) -> _UpdateResultPort:
        """Apply one update and answer the driver's result."""
        ...

    async def find_one_and_update(
        self,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        *,
        session: ClientSessionPort | None = None,
    ) -> Mapping[str, object] | None:
        """Atomically update one document and answer the driver's copy of it."""
        ...

    async def bulk_write(
        self, requests: object, *, session: ClientSessionPort | None = None
    ) -> object:
        """Apply one batch of writes and answer the driver's result."""
        ...

    async def aggregate(
        self, pipeline: object, *, session: ClientSessionPort | None = None
    ) -> object:
        """Run one aggregation and answer the driver's cursor."""
        ...


class _AsyncClientPort(Protocol):
    """The one client operation the transaction seam needs."""

    def start_session(self) -> object:
        """Open a session the transaction drives."""
        ...


class ClientSessionPort(Protocol):
    """The transaction methods a repository only passes through."""

    async def start_transaction(self) -> object:
        """Start the transaction this session carries."""
        ...

    async def commit_transaction(self) -> None:
        """Commit the transaction."""
        ...

    async def abort_transaction(self) -> None:
        """Abort the transaction."""
        ...


class _AsyncDatabasePort(Protocol):
    """The database surface both a real driver and the unit fake satisfy."""

    @property
    def client(self) -> _AsyncClientPort:
        """Return the client the transaction is opened on."""
        ...

    def __getitem__(self, name: str) -> object:
        """Return the collection a name resolves to."""
        ...


def _json_shaped(value: object) -> object:
    """Return a BSON value in the JSON shape the contract models validate.

    Args:
        value: A document value as the driver returned it.

    Returns:
        The value with every ``ObjectId`` hex-encoded, recursively.

    """
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_shaped(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_shaped(item) for item in value]
    return value


def _decode(value: Mapping[str, object] | None) -> dict[str, object] | None:
    """Return a stored document decoded, with ``_id`` renamed to ``id``.

    Args:
        value: The document the driver answered, or ``None``.

    Returns:
        The JSON-shaped document the read models validate, or ``None``.

    """
    if value is None:
        return None
    document = {str(key): _json_shaped(item) for key, item in value.items() if key != "_id"}
    if "_id" in value:
        document["id"] = _json_shaped(value["_id"])
    return document


def _operators(update: Mapping[str, object], operator: str) -> dict[str, object]:
    """Return one operator's payload from an update document.

    Args:
        update: The update document the repository built.
        operator: The operator whose payload is wanted.

    Returns:
        The payload, or an empty mapping when the operator is absent.

    """
    payload = update.get(operator)
    if not isinstance(payload, Mapping):
        return {}
    return {str(key): value for key, value in payload.items()}


def _assign(target: dict[str, object], parts: list[str], value: object) -> None:
    """Assign ``value`` at a dotted path inside ``target``.

    Args:
        target: The document to modify.
        parts: The path split on ``.``.
        value: The value to store at the path.

    """
    key = parts[0]
    if len(parts) == 1:
        target[key] = value
        return
    child = target.get(key)
    if not isinstance(child, dict):
        child = {}
        target[key] = child
    _assign(child, parts[1:], value)


def _increment(target: dict[str, object], parts: list[str], amount: object) -> None:
    """Increment an integer at a dotted path inside ``target``.

    Args:
        target: The document to modify.
        parts: The path split on ``.``.
        amount: The increment; a non-integer is ignored.

    """
    key = parts[0]
    if len(parts) == 1:
        current = target.get(key)
        step = amount if isinstance(amount, int) else 0
        target[key] = (current if isinstance(current, int) else 0) + step
        return
    child = target.get(key)
    if not isinstance(child, dict):
        child = {}
        target[key] = child
    _increment(child, parts[1:], amount)


def _with_update(document: Mapping[str, object], update: Mapping[str, object]) -> dict[str, object]:
    """Return the post-image a write leaves, for a driver that answers the pre-image.

    ``find_one_and_update`` answers the document as it was before the update
    unless a ``return_document`` flag is passed; the unit fake's signature has no
    such flag, so the claim applies the known ``$set``/``$inc`` operators to the
    answered copy and reports the claimed state.

    Args:
        document: The decoded document the driver answered.
        update: The update document the repository built.

    Returns:
        The document as the update leaves it.

    """
    result = {key: copy.deepcopy(value) for key, value in document.items()}
    for path, value in _operators(update, "$set").items():
        _assign(result, path.split("."), copy.deepcopy(value))
    for path, amount in _operators(update, "$inc").items():
        _increment(result, path.split("."), amount)
    return result


def _partition_refusal(name: str, partition: str) -> str:
    """Return the reason a handle refuses a collection outside its scope.

    Args:
        name: The collection name the caller asked for.
        partition: The partition the handle belongs to.

    Returns:
        The refusal message naming the collection.

    """
    return f"{name} belongs to the {partition} partition"


def _object_id(value: str) -> ObjectId:
    """Return the BSON identifier a 24-hex string spells.

    Args:
        value: The hexadecimal identifier.

    Returns:
        The driver's object id.

    """
    return ObjectId(value)


class _ScopedCollection:
    """One collection with the handle's tenant predicate already applied."""

    def __init__(self, collection: _AsyncCollectionPort, tenant_id: str | None) -> None:
        """Bind the driver collection and the tenant every criterion is scoped to.

        Args:
            collection: The driver collection.
            tenant_id: The tenant id, or ``None`` for a platform collection.

        """
        self._collection = collection
        self._tenant_id = tenant_id

    def _criteria(self, criteria: Mapping[str, object]) -> dict[str, object]:
        """Return the criteria with the tenant id as a structural prefix.

        Args:
            criteria: The caller's criteria.

        Returns:
            The criteria a tenant handle always carries ``tenantId`` in.

        """
        if self._tenant_id is None:
            return dict(criteria)
        return {"tenantId": self._tenant_id, **criteria}

    async def find_one(
        self, criteria: Mapping[str, object], *, session: ClientSessionPort | None = None
    ) -> Mapping[str, object] | None:
        """Return the first scoped document matching ``criteria``.

        Args:
            criteria: The caller's criteria; the tenant id is prepended.
            session: The transaction session, when one was passed.

        Returns:
            The stored document, or ``None``.

        """
        return await self._collection.find_one(self._criteria(criteria), session=session)

    async def update_one(
        self,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        *,
        upsert: bool = False,
        session: ClientSessionPort | None = None,
    ) -> _UpdateResultPort:
        """Apply one scoped update.

        Args:
            criteria: The caller's criteria; the tenant id is prepended.
            update: The update document.
            upsert: Whether a matching insert is allowed.
            session: The transaction session, when one was passed.

        Returns:
            The driver's update result.

        """
        return await self._collection.update_one(
            self._criteria(criteria), update, upsert=upsert, session=session
        )

    async def find_one_and_update(
        self,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        *,
        session: ClientSessionPort | None = None,
    ) -> Mapping[str, object] | None:
        """Atomically update one scoped document.

        Args:
            criteria: The caller's criteria; the tenant id is prepended.
            update: The update document.
            session: The transaction session, when one was passed.

        Returns:
            The document the driver answered, or ``None``.

        """
        return await self._collection.find_one_and_update(
            self._criteria(criteria), update, session=session
        )

    async def bulk_upsert(
        self, pairs: Sequence[tuple[Mapping[str, object], Mapping[str, object]]]
    ) -> int:
        """Upsert many documents in one batch, every filter scoped to the tenant.

        Args:
            pairs: One ``(filter, update)`` pair per document; the tenant id is
                prepended to each filter, so a batch cannot reach another tenant.

        Returns:
            How many rows the batch inserted, as the driver reports it.

        """
        result = await self._collection.bulk_write(
            [upsert_one(self._criteria(criteria), update) for criteria, update in pairs]
        )
        return int(cast("_BulkResultPort", result).upserted_count)

    async def aggregate(
        self, pipeline: Sequence[Mapping[str, object]]
    ) -> list[Mapping[str, object]]:
        """Run one aggregation and read every row its cursor answers.

        Args:
            pipeline: The aggregation stages, as the caller built them.

        Returns:
            The answered rows, materialised from the driver's cursor.

        """
        cursor = cast("_AsyncCursorPort", await self._collection.aggregate(list(pipeline)))
        return await cursor.to_list(length=None)


class _Handle:
    """The shared plumbing: the partition guard, the decode and the classification."""

    def __init__(self, database: _AsyncDatabasePort, *, logger: Logger) -> None:
        """Bind the database and the logger a failure is reported through.

        Args:
            database: The database handle, real or fake.
            logger: The port a tenant mismatch and a failure are logged through.

        """
        self._database = database
        self.logger = logger

    def _collection(
        self, name: str, tenant_id: str | None, allowed: frozenset[str], partition: str
    ) -> _ScopedCollection:
        """Return a scoped collection, refusing one from the other partition.

        Args:
            name: The collection name.
            tenant_id: The tenant the criteria are scoped to, or ``None``.
            allowed: The names this handle's partition holds.
            partition: The refusal's partition name.

        Returns:
            The scoped collection.

        Raises:
            ValueError: When the collection belongs to the other partition.

        """
        if name not in allowed:
            raise ValueError(_partition_refusal(name, partition))
        return _ScopedCollection(cast("_AsyncCollectionPort", self._database[name]), tenant_id)

    async def _find_one(
        self,
        collection: _ScopedCollection,
        criteria: Mapping[str, object],
        *,
        session: ClientSessionPort | None = None,
    ) -> dict[str, object] | None:
        """Run one read and decode its answer.

        Args:
            collection: The scoped collection.
            criteria: The caller's criteria.
            session: The transaction session, when one was passed.

        Returns:
            The decoded document, or ``None``.

        """
        try:
            document = await collection.find_one(criteria, session=session)
        except DRIVER_ERROR as failure:
            self._raise_classified(failure)
        return _decode(document)

    def _raise_classified(self, failure: BaseException) -> NoReturn:
        """Log one error line and raise the classified failure.

        ``to_taxonomy`` logs the unmapped failure with its type, so the caller
        sees one ``error`` line and an ``internal_error`` verdict; the raised
        message is a constant, so the driver's own text (which may embed the
        connection string) never reaches the caller.

        Args:
            failure: The driver failure that was caught.

        Raises:
            ClassifiedError: Always, carrying the taxonomy code.

        """
        code = to_taxonomy(failure, logger=self.logger)
        raise ClassifiedError(code, _REPOSITORY_FAILURE) from failure


class TenantRepository(_Handle):
    """A tenant-scoped handle: every criterion it builds carries the tenant id."""

    def __init__(
        self,
        tenant_id: str,
        database: _AsyncDatabasePort,
        *,
        clock: Clock,
        logger: Logger,
    ) -> None:
        """Bind the tenant, the database, the clock and the logger.

        Args:
            tenant_id: The tenant every filter is scoped to.
            database: The database handle, real or fake.
            clock: The injected clock every lease instant comes from.
            logger: The port a mismatch and a failure are logged through.

        """
        super().__init__(database, logger=logger)
        self.tenant_id = tenant_id
        self.clock = clock

    def collection(self, name: str) -> _ScopedCollection:
        """Return a collection scoped to this tenant.

        Args:
            name: The collection name.

        Returns:
            The scoped collection.

        Raises:
            ValueError: When the collection is platform-scoped.

        """
        return self._collection(name, self.tenant_id, TENANT_SCOPED_COLLECTIONS, "tenant")

    async def find_one(
        self,
        name: str,
        criteria: Mapping[str, object],
        *,
        session: ClientSessionPort | None = None,
    ) -> dict[str, object] | None:
        """Read one document, scoped to this tenant, and decode it.

        Args:
            name: The collection name.
            criteria: The caller's criteria; the tenant id is prepended.
            session: The transaction session, when one was passed.

        Returns:
            The decoded document, or ``None``.

        """
        return await self._find_one(self.collection(name), criteria, session=session)

    async def update_one(
        self,
        name: str,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        *,
        upsert: bool = False,
        session: ClientSessionPort | None = None,
    ) -> bool:
        """Apply one scoped write and answer whether it matched or inserted.

        Args:
            name: The collection name.
            criteria: The caller's criteria; the tenant id is prepended.
            update: The update document.
            upsert: Whether a matching insert is allowed.
            session: The transaction session, when one was passed.

        Returns:
            ``True`` when a row matched or an upsert inserted one.

        """
        try:
            result = await self._update(
                self.collection(name), criteria, update, upsert=upsert, session=session
            )
        except DRIVER_ERROR as failure:
            self._raise_classified(failure)
        return result.matched_count > 0 or result.upserted_id is not None

    async def _update(
        self,
        collection: _ScopedCollection,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        *,
        upsert: bool,
        session: ClientSessionPort | None,
    ) -> _UpdateResultPort:
        """Run one update, retrying once when a concurrent upsert won the key.

        Args:
            collection: The scoped collection.
            criteria: The caller's criteria.
            update: The update document.
            upsert: Whether a matching insert is allowed.
            session: The transaction session, when one was passed.

        Returns:
            The driver's update result.

        """
        try:
            return await collection.update_one(criteria, update, upsert=upsert, session=session)
        except DUPLICATE_KEY_ERROR:
            if not upsert:
                raise
            return await collection.update_one(criteria, update, upsert=True, session=session)

    async def find_one_and_update(
        self,
        name: str,
        criteria: Mapping[str, object],
        update: Mapping[str, object],
        *,
        session: ClientSessionPort | None = None,
    ) -> dict[str, object] | None:
        """Atomically update one scoped document and decode the driver's answer.

        Args:
            name: The collection name.
            criteria: The caller's criteria; the tenant id is prepended.
            update: The update document.
            session: The transaction session, when one was passed.

        Returns:
            The decoded document, or ``None``.

        """
        try:
            document = await self.collection(name).find_one_and_update(
                criteria, update, session=session
            )
        except DRIVER_ERROR as failure:
            self._raise_classified(failure)
        return _decode(document)

    async def bulk_upsert(
        self, name: str, pairs: Sequence[tuple[Mapping[str, object], Mapping[str, object]]]
    ) -> int:
        """Upsert many documents of one collection in a single batch.

        The scoped collection prepends this handle's tenant id to every filter, so
        a batch is tenant-bound exactly as a single update is.

        Args:
            name: The collection name.
            pairs: One ``(filter, update)`` pair per document.

        Returns:
            How many rows the batch inserted.

        Raises:
            ClassifiedError: When the driver refuses the batch; one error line is
                logged and the failure is classified.

        """
        try:
            return await self.collection(name).bulk_upsert(pairs)
        except DRIVER_ERROR as failure:
            self._raise_classified(failure)

    async def aggregate(
        self, name: str, pipeline: Sequence[Mapping[str, object]]
    ) -> list[dict[str, object]]:
        """Run the one aggregation this worker issues and answer its rows.

        The only aggregation this worker sends is the match vector search, so a
        driver refusal is classified ``vector_search_failed`` directly: routing it
        through ``to_taxonomy`` would log it as an unmapped exception and report
        the wrong code (contract §10.3.1, §10.3.3).

        Args:
            name: The collection name the search runs on.
            pipeline: The aggregation stages the builder produced.

        Returns:
            The projected rows the search answered.

        Raises:
            ClassifiedError: When the driver refuses the aggregation, carrying the
                retryable ``vector_search_failed`` code the report shows.

        """
        try:
            rows = await self.collection(name).aggregate(pipeline)
        except DRIVER_ERROR as failure:
            raise ClassifiedError(
                ErrorCode.vector_search_failed, _SEARCH_FAILURE, retryable=True
            ) from failure
        return [dict(row) for row in rows]

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[ClientSessionPort]:
        """Open one session and commit it, aborting when the block raises.

        Yields:
            The session every repository call in the block carries.

        """
        session = cast("ClientSessionPort", self._database.client.start_session())
        await session.start_transaction()
        try:
            yield session
        except BaseException:
            await session.abort_transaction()
            raise
        await session.commit_transaction()


class PlatformRepository(_Handle):
    """A platform-scoped handle: no tenant predicate, and no tenant collection."""

    def __init__(self, database: _AsyncDatabasePort, *, logger: Logger) -> None:
        """Bind the database and the logger.

        Args:
            database: The database handle, real or fake.
            logger: The port a failure is logged through.

        """
        super().__init__(database, logger=logger)

    def collection(self, name: str) -> _ScopedCollection:
        """Return a platform collection.

        Args:
            name: The collection name.

        Returns:
            The unscoped collection.

        Raises:
            ValueError: When the collection is tenant-scoped.

        """
        return self._collection(name, None, PLATFORM_SCOPED_COLLECTIONS, "platform")

    async def find_one(self, name: str, criteria: Mapping[str, object]) -> dict[str, object] | None:
        """Read one platform document and decode it.

        Args:
            name: The collection name.
            criteria: The caller's criteria, which carries no tenant predicate.

        Returns:
            The decoded document, or ``None``.

        """
        return await self._find_one(self.collection(name), criteria)


def tenant_repo(
    tenant_id: str,
    database: _AsyncDatabasePort,
    *,
    clock: Clock,
    logger: Logger,
) -> TenantRepository:
    """Build the tenant-scoped handle a repository is constructed from.

    Args:
        tenant_id: The tenant every filter is scoped to.
        database: The database handle, real or fake.
        clock: The injected clock every lease instant comes from.
        logger: The port a mismatch and a failure are logged through; this handle
            binds its ``tenantId``, so a line it writes names the tenant it read
            under even when the caller handed in the bare process logger
            (conventions §6.3, ADR-0029).

    Returns:
        The tenant-scoped handle.

    """
    return TenantRepository(
        tenant_id, database, clock=clock, logger=logger.bind(tenantId=tenant_id)
    )


def platform_repo(database: _AsyncDatabasePort, *, logger: Logger) -> PlatformRepository:
    """Build the platform-scoped handle a global repository is constructed from.

    Args:
        database: The database handle, real or fake.
        logger: The port a failure is logged through.

    Returns:
        The platform-scoped handle.

    """
    return PlatformRepository(database, logger=logger)


class _Repository:
    """The shared repository helpers: a judged read and one shared claim."""

    def __init__(self, handle: object) -> None:
        """Bind the tenant-scoped handle.

        The parameter is the handle object so every repository shares one
        constructor shape a guard can enumerate; it is narrowed here.

        Args:
            handle: The handle every criterion is scoped through.

        """
        self._handle = cast("TenantRepository", handle)

    def _owns(self, document: Mapping[str, object], *, event_id: str | None) -> bool:
        """Return whether a decoded document belongs to this tenant and event.

        Args:
            document: The decoded document.
            event_id: The event the envelope names, or ``None`` for a read with no
                event scope.

        Returns:
            ``True`` only when the tenant matches, and the event matches when one
            is named.

        """
        if document.get("tenantId") != self._handle.tenant_id:
            return False
        if event_id is None:
            return True
        return document.get("eventId") == event_id

    async def _read(
        self,
        collection: str,
        criteria: Mapping[str, object],
        *,
        model: type[ModelT],
        kind: str,
        item_id: str,
        event_id: str | None = None,
    ) -> ModelT | None:
        """Read one document, skip a mismatch, and validate the answer.

        Args:
            collection: The collection name.
            criteria: The caller's criteria.
            model: The read model the answer validates into.
            kind: The item kind a mismatch is logged with.
            item_id: The item id a mismatch is logged with.
            event_id: The expected event id, or ``None`` for a read with no event
                scope.

        Returns:
            The validated model, or ``None`` when the document is absent or
            belongs to another tenant or event.

        """
        document = await self._handle.find_one(collection, criteria)
        if document is None:
            return None
        if not self._owns(document, event_id=event_id):
            # The eventless branch logs no item scope because the read has no work
            # item of its own; the bind still names the tenant and, when the logger
            # carries one, the event. The port refuses an item-scoped line that
            # cannot name its event (ADR-0029).
            if event_id is None:
                self._handle.logger.log("warn", "security.tenant_mismatch")
            else:
                self._handle.logger.log(
                    "warn",
                    "security.tenant_mismatch",
                    eventId=event_id,
                    kind=kind,
                    itemId=item_id,
                )
            return None
        return model.model_validate(document, context={"logger": self._handle.logger})

    async def _claim(
        self,
        collection: str,
        item_id: str,
        *,
        event_id: str,
        worker_id: str,
        lease: timedelta,
        model: type[ModelT],
    ) -> ModelT | None:
        """Take the lease in one atomic find-and-update, or skip silently.

        The predicate accepts a queued or processing row whose lease is absent or
        expired; the winning update makes every loser's predicate false, so the
        driver returns ``None`` to them.

        Args:
            collection: The collection name.
            item_id: The work item's id.
            event_id: The event the envelope names.
            worker_id: The worker claiming the lease.
            lease: How long the lease lasts, from the injected clock.
            model: The read model the claimed document validates into.

        Returns:
            The claimed document, or ``None`` when another claimer won it.

        """
        now = self._handle.clock.now()
        event = _object_id(event_id)
        update: dict[str, object] = {
            "$set": {
                "processing.status": ProcessingStatus.processing.value,
                "processing.leaseExpiresAt": now + lease,
                "processing.workerId": worker_id,
                "processing.startedAt": now,
            },
            "$inc": {"processing.attempts": 1},
        }
        criteria = {
            "_id": _object_id(item_id),
            "eventId": event,
            "processing.status": {
                "$in": [ProcessingStatus.queued.value, ProcessingStatus.processing.value]
            },
            "$or": [
                {"processing.leaseExpiresAt": None},
                {"processing.leaseExpiresAt": {"$lt": now}},
            ],
        }
        document = await self._handle.find_one_and_update(collection, criteria, update)
        if document is None:
            return None
        return model.model_validate(
            _with_update(document, update), context={"logger": self._handle.logger}
        )

    async def _bulk_upsert(
        self,
        collection: str,
        pairs: Sequence[tuple[Mapping[str, object], Mapping[str, object]]],
    ) -> int:
        """Upsert many documents in one tenant-scoped batch.

        Args:
            collection: The collection name.
            pairs: One ``(filter, update)`` pair per document.

        Returns:
            How many rows the batch inserted.

        """
        return await self._handle.bulk_upsert(collection, pairs)
