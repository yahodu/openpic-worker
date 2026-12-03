"""The storage adapters under test, built the way the worker builds its own.

Contract: `docs/CONVENTIONS.md` §3 (unit specs substitute ``respx`` and an
in-memory fake; no spec touches the network), §6.1 (application code logs through
the ``Logger`` port only), §7 (a backing service sits behind a port, every knob is
a setting and every seam is injected) and the schema's §11.2 (a logical
``locationKey`` resolves to a physical bucket through configuration).

Every builder here takes its seams from the caller, so a spec can hand in the
recording sink, the fixed clock and the location map. Nothing is created at import
time: a module-level client would be exactly the global the injection rule exists
to forbid.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from fakes.storage_store import FakeObjectStore
from openpic_worker.adapters.storage.memory import MemoryStorage
from openpic_worker.adapters.storage.s3 import S3Storage
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.ports.storage import StorageError
from openpic_worker.runtime.clock import Clock, fixed_clock
from pydantic import SecretStr

from .storage_contract import StorageHarness

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from respx import MockRouter

__all__ = [
    "ACCESS_KEY_ID",
    "ALLOWED_HOSTS",
    "BUCKETS",
    "CHUNK_BYTES",
    "CREDENTIAL_MARKER",
    "CREDENTIAL_VALUE",
    "DERIVATIVE_LOCATION",
    "ENDPOINT",
    "FIXED_INSTANT",
    "REGION",
    "SIGNED_AT",
    "STORAGE_HOST",
    "TIMEOUT_MS",
    "TRACE_ID",
    "UNLISTED_HOST",
    "WORKER_ID",
    "FakeStoreView",
    "MemoryStoreView",
    "memory_harness",
    "memory_storage",
    "object_key_hash",
    "s3_harness",
    "s3_storage",
    "spool_bytes",
    "storage_logger",
]

#: The configured endpoint of the S3-compatible store (``STORAGE_ENDPOINT``).
ENDPOINT = "https://storage.example.test"

#: The endpoint's host, which the allow-list must carry.
STORAGE_HOST = "storage.example.test"

#: The hosts the worker is configured to talk to (``STORAGE_ALLOWED_HOSTS``).
ALLOWED_HOSTS = (STORAGE_HOST,)

#: A host that is *not* allow-listed, used for the SSRF rows.
UNLISTED_HOST = "evil.example.test"

#: The signing region (``STORAGE_REGION``).
REGION = "eu-west-1"

#: The credential pair (``STORAGE_ACCESS_KEY_ID`` / ``STORAGE_SECRET_ACCESS_KEY``),
#: distinctive on purpose so a spec can prove neither reaches a log line, an
#: exception message or a request a log could see.
ACCESS_KEY_ID = "storage-access-key-id-value"
CREDENTIAL_VALUE = "storage-credential-value"

#: A substring of the credential a spec greps for, so a partial render is caught too.
CREDENTIAL_MARKER = "storage-credential"

#: The location map: a logical location key resolved to a physical bucket
#: (schema §11.2). The buckets differ from the location names on purpose, so a
#: spec can tell a resolved bucket from a hard-coded location.
BUCKETS: Mapping[str, str] = {
    "originals": "originals-bucket",
    "thumbnails": "thumbnails-bucket",
}

#: The one derivative location the worker writes (contract §10.3.2).
DERIVATIVE_LOCATION = "thumbnails"

#: The deadline of one store call (``STORAGE_TIMEOUT_MS``).
TIMEOUT_MS = 30_000

#: The configured read size of the streaming download.
CHUNK_BYTES = 64 * 1024

#: The process context every log line carries (conventions §6.3).
TRACE_ID = "trace-9a9a9a9a9a9a9a9a"
WORKER_ID = "worker-under-test"

#: The fixed instant the injected clock starts from; no spec reads the wall clock.
FIXED_INSTANT = datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

#: The ``x-amz-date`` the injected clock must produce for :data:`FIXED_INSTANT`.
SIGNED_AT = "20260925T091200Z"


def storage_logger() -> tuple[Logger, MemorySink]:
    """Return a recording logger and the sink it writes to.

    The level is ``trace`` so every line an adapter emits is kept, and the context
    carries the two fields conventions §6.3 requires of every line.

    Returns:
        The port a spec hands the adapter, and the sink that holds its records.

    """
    sink = MemorySink()
    logger = Logger(
        sink,
        level="trace",
        context={"traceId": TRACE_ID, "workerId": WORKER_ID},
    )
    return logger, sink


def object_key_hash(key: str) -> str:
    """Return the prefix an adapter logs instead of an object key.

    Args:
        key: The object key that must never reach a log line.

    Returns:
        The first twelve hex characters of its SHA-256 digest.

    """
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def s3_storage(
    spool_dir: Path,
    *,
    endpoint: str = ENDPOINT,
    region: str = REGION,
    allowed_hosts: tuple[str, ...] = ALLOWED_HOSTS,
    locations: Mapping[str, str] = BUCKETS,
    timeout_ms: int = TIMEOUT_MS,
    chunk_size: int = CHUNK_BYTES,
    access_key_id: str = ACCESS_KEY_ID,
    secret_access_key: str = CREDENTIAL_VALUE,
    logger: Logger | None = None,
    clock: Clock | None = None,
) -> S3Storage:
    """Build the S3-compatible adapter over the seams the caller supplies.

    Args:
        spool_dir: The one writable directory (``SPOOL_DIR``).
        endpoint: The store's endpoint (``STORAGE_ENDPOINT``).
        region: The signing region (``STORAGE_REGION``).
        allowed_hosts: The allow-list (``STORAGE_ALLOWED_HOSTS``).
        locations: The logical location to physical bucket map (schema §11.2).
        timeout_ms: The deadline of one store call.
        chunk_size: The read size of the streaming download.
        access_key_id: The public half of the credential pair.
        secret_access_key: The secret half; never logged.
        logger: The port the adapter logs through; a throwaway recorder by default.
        clock: The clock the signature date is read from; a fixed clock by default.

    Returns:
        The adapter, and nothing else: it owns no module-level state.

    """
    return S3Storage(
        endpoint=endpoint,
        region=region,
        access_key_id=SecretStr(access_key_id),
        secret_access_key=SecretStr(secret_access_key),
        allowed_hosts=allowed_hosts,
        locations=locations,
        spool_dir=spool_dir,
        timeout_ms=timeout_ms,
        chunk_size=chunk_size,
        clock=clock if clock is not None else fixed_clock(FIXED_INSTANT),
        logger=logger if logger is not None else storage_logger()[0],
    )


def memory_storage(
    spool_dir: Path,
    *,
    locations: Mapping[str, str] = BUCKETS,
    logger: Logger | None = None,
) -> MemoryStorage:
    """Build the in-memory adapter, which needs no endpoint and no transport.

    Args:
        spool_dir: The one writable directory (``SPOOL_DIR``).
        locations: The logical location to physical bucket map (schema §11.2).
        logger: The port the adapter logs through; a throwaway recorder by default.

    Returns:
        An empty adapter, the double a spec substitutes for the store.

    """
    return MemoryStorage(
        spool_dir=spool_dir,
        locations=locations,
        logger=logger if logger is not None else storage_logger()[0],
    )


def spool_bytes(spool_dir: Path) -> int:
    """Return how many bytes the spool currently holds, across every file in it.

    Args:
        spool_dir: The spool root.

    Returns:
        The summed size of every file under the root; zero for an absent root.

    """
    return sum(path.stat().st_size for path in spool_dir.rglob("*") if path.is_file())


class FakeStoreView:
    """The in-process store seen from outside the port, for the hermetic suites."""

    def __init__(self, store: FakeObjectStore, buckets: Mapping[str, str]) -> None:
        """Bind the store and the map that names its buckets.

        Args:
            store: The in-process store the adapter talks to.
            buckets: The logical location to physical bucket map.

        """
        self._store = store
        self._buckets = buckets

    async def seed(self, location_key: str, object_key: str, payload: bytes) -> None:
        """Put an object in the store before the adapter is asked to read it.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.
            payload: The bytes to store.

        """
        self._store.seed(self._buckets[location_key], object_key, payload)

    async def read(self, location_key: str, object_key: str) -> bytes:
        """Return the bytes the store holds under one object.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.

        Returns:
            The stored bytes.

        """
        return self._store.payload(self._buckets[location_key], object_key)

    async def has(self, location_key: str, object_key: str) -> bool:
        """Return whether the store holds one object.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.

        Returns:
            True when the object is present.

        """
        return self._store.has(self._buckets[location_key], object_key)


class MemoryStoreView:
    """The memory adapter seen from outside its own port, for the hermetic suites.

    The memory adapter *is* its store, so this view drives the port itself. It is
    only used to seed a read and to prove a write landed; every judgement a spec
    makes is still made through the port, which is what the store-view protocol
    asks of any harness.
    """

    def __init__(self, storage: MemoryStorage, spool_dir: Path) -> None:
        """Bind the adapter and the spool a read-back lands in.

        Args:
            storage: The memory adapter under test.
            spool_dir: The spool root the read-back file is written to.

        """
        self._storage = storage
        self._spool_dir = spool_dir

    async def seed(self, location_key: str, object_key: str, payload: bytes) -> None:
        """Store an object through the port, as an earlier run would have.

        The memory adapter keeps no store the view can reach out of band, so this
        is the only seeding arm it has. The shared suite therefore seeds sanctioned
        keys only; a crafted key is refused before any lookup, so a refusal row
        needs no seeded object and this arm never decides one.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.
            payload: The bytes to store.

        """
        await self._storage.put_object(
            location_key, object_key, payload, "application/octet-stream"
        )

    async def read(self, location_key: str, object_key: str) -> bytes:
        """Read one object back through the port.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.

        Returns:
            The stored bytes.

        """
        written = await self._storage.get_object(location_key, object_key, "read-back.bin")
        return written.read_bytes()

    async def has(self, location_key: str, object_key: str) -> bool:
        """Return whether the adapter holds one object.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.

        Returns:
            True when the object is present.

        """
        try:
            await self._storage.get_object(location_key, object_key, "presence-probe.bin")
        except StorageError:
            return False
        return True


def s3_harness(
    router: MockRouter,
    spool_dir: Path,
    *,
    store: FakeObjectStore | None = None,
    observer: Callable[[int], None] | None = None,
    endpoint: str = ENDPOINT,
    allowed_hosts: tuple[str, ...] = ALLOWED_HOSTS,
    locations: Mapping[str, str] = BUCKETS,
    timeout_ms: int = TIMEOUT_MS,
    chunk_size: int = CHUNK_BYTES,
    logger: Logger | None = None,
    clock: Clock | None = None,
) -> StorageHarness:
    """Build the S3 conformance harness over the in-process store.

    Args:
        router: The ``respx`` router the autouse egress fixture installed.
        spool_dir: The spool root this harness downloads into.
        store: The in-process store a spec already holds, so it can script an
            answer or read back what the adapter sent; ``None`` builds one.
        observer: Called with the bytes a streamed GET had already sent, so a spec
            can watch the spool fill while the object is still arriving.
        endpoint: The store's endpoint (``STORAGE_ENDPOINT``).
        allowed_hosts: The allow-list (``STORAGE_ALLOWED_HOSTS``).
        locations: The logical location to physical bucket map (schema §11.2).
        timeout_ms: The deadline of one store call.
        chunk_size: The read size of the streaming download.
        logger: The port the adapter logs through; a throwaway recorder by default.
        clock: The clock the signature date is read from; a fixed clock by default.

    Returns:
        The harness the shared suite drives, with no network involved.

    """
    in_process_store = store if store is not None else FakeObjectStore(observer)
    router.route().mock(side_effect=in_process_store)
    storage = s3_storage(
        spool_dir,
        endpoint=endpoint,
        allowed_hosts=allowed_hosts,
        locations=locations,
        timeout_ms=timeout_ms,
        chunk_size=chunk_size,
        logger=logger,
        clock=clock,
    )
    return StorageHarness(
        storage=storage,
        provider="s3",
        buckets=locations,
        store=FakeStoreView(in_process_store, locations),
        spool_dir=spool_dir,
        aclose=storage.aclose,
    )


def memory_harness(_router: MockRouter | None, spool_dir: Path) -> StorageHarness:
    """Build the conformance harness for the in-memory adapter.

    Args:
        _router: The router a spec's layer installed; unused, because this adapter
            opens no socket, and accepted so one builder signature serves both.
        spool_dir: The spool root this harness downloads into.

    Returns:
        The harness the shared suite drives.

    """
    storage = memory_storage(spool_dir)
    return StorageHarness(
        storage=storage,
        provider="memory",
        buckets=BUCKETS,
        store=MemoryStoreView(storage, spool_dir),
        spool_dir=spool_dir,
        aclose=storage.aclose,
    )
