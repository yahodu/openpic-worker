"""The storage port's conformance suite: one port, every adapter.

Contract: the schema's §11.2 — ``storage: {locationKey, objectKey, bytes,
contentType, checksum, storedAt}``, where ``locationKey`` is a logical name
"resolved by config -> provider/bucket/region" and the object key is
content-addressed and provider-agnostic — `docs/CONVENTIONS.md` §7 (a backing
service sits behind a port selected by the environment) and §9 (object keys are
derived from a validated ``Sha256Hex``, and a body-supplied key is never trusted).

The suite is the deliverable that makes the storage swap safe. It drives an
adapter only through the port — ``get_object``, ``put_object``, ``provider`` and
``aclose`` — plus the two facts the caller needs (the bytes that came back and the
spool path they came back to). The specs live here so they run **unchanged**
against every adapter: the hermetic module collects them over the memory adapter
and the S3 adapter behind the in-process store, and the integration module
collects the same class over the real MinIO store.

What a harness must supply, and nothing else:

- an empty store, so a spec never inherits another's object;
- ``provider`` — the name a caller records beside the location;
- ``buckets`` — the location-to-bucket map the adapter was built with, so a spec
  can seed the store without guessing a physical name;
- ``store`` — the store seen from outside the port, so a spec can seed an object
  and read back what an upload wrote;
- ``spool_dir`` — the one writable directory, so a spec can prove the download
  stayed inside it.

The observable contract every adapter satisfies:

- ``get_object`` writes the stored bytes to a path inside the spool and returns
  that path; the bytes are the object, byte for byte, whatever its size;
- ``put_object`` stores the exact bytes under the documented content type and
  returns the store's ETag, which is opaque: a spec compares two answers of the
  same store for equality, never against a literal;
- a location key resolves through the injected map, so one object key under two
  locations is two objects in two buckets;
- an object that is not there is a terminal failure, not a retry: the bytes are
  gone, so another attempt cannot find them;
- a crafted key is refused before a byte is written, and nothing appears in the
  spool;
- an unknown location raises ``ConfigError`` naming the location, never a silent
  ``None`` and never a default bucket;
- ``aclose`` drains the adapter and is idempotent, so the boot may close it twice.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import pytest
from openpic_worker.adapters.storage.keys import build_derivative_key, build_object_key
from openpic_worker.config.errors import ConfigError
from openpic_worker.ports.storage import ObjectKeyRefused, StorageError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from pathlib import Path

    from openpic_worker.ports.storage import StoragePort

__all__ = [
    "CONTENT_HASH",
    "DERIVATIVE_BYTES",
    "DERIVATIVE_CONTENT_TYPE",
    "LARGE_OBJECT",
    "LARGE_OBJECT_HASH",
    "ORIGINAL_LOCATION",
    "SMALL_OBJECT",
    "SMALL_OBJECT_HASH",
    "THUMBNAIL_LOCATION",
    "ObjectStoreView",
    "StorageHarness",
    "StoragePortConformance",
    "object_key",
]

#: The two logical locations the worker reads and writes (schema §11.2, §16).
ORIGINAL_LOCATION = "originals"
THUMBNAIL_LOCATION = "thumbnails"

#: A tiny object: the original of one image, in the format §5.4 allows.
SMALL_OBJECT = b"\xff\xd8\xff\xe0openpic-storage-spec-original"

#: Its content hash, which is the object's identity and the first key segment
#: (contract §5.4.2: "the content hash is the identity", schema §16.1).
SMALL_OBJECT_HASH = hashlib.sha256(SMALL_OBJECT).hexdigest()

#: A derivative body and the one content type the derivative route accepts
#: (`DerivativeFormat.webp`, contract §10.3.2).
DERIVATIVE_BYTES = b"RIFF\x24\x00\x00\x00WEBPVP8 derivative-body"
DERIVATIVE_CONTENT_TYPE = "image/webp"

#: The content hash a derivative key is built from.
CONTENT_HASH = SMALL_OBJECT_HASH

#: Exactly 10 MiB, the size the memory bound is measured against: a 256-byte
#: cycle repeated 40 960 times, so the bytes are deterministic and non-trivial.
LARGE_OBJECT = bytes(range(256)) * 40_960
LARGE_OBJECT_HASH = hashlib.sha256(LARGE_OBJECT).hexdigest()


def object_key() -> str:
    """Return the original's object key, derived from its validated content hash.

    Returns:
        The content-addressed key the uploader writes, e.g. ``images/<sha256>.jpg``.

    """
    return build_object_key(SMALL_OBJECT_HASH, "jpg")


class ObjectStoreView(Protocol):
    """The object store seen from outside the port, so a spec can seed and check it.

    A harness backs this with whatever the layer owns: the in-process fake in the
    hermetic layers, a boto3 client against the compose store in the integration
    layer. The port itself is never used to seed, because a spec that seeded
    through the adapter under test could not tell a broken read from a broken
    write.
    """

    async def seed(self, location_key: str, object_key: str, payload: bytes) -> None:
        """Put an object in the store before the adapter is asked to read it."""
        ...

    async def read(self, location_key: str, object_key: str) -> bytes:
        """Return the bytes currently stored under one object."""
        ...

    async def has(self, location_key: str, object_key: str) -> bool:
        """Return whether the object is present."""
        ...


@dataclass(frozen=True)
class StorageHarness:
    """One adapter, its location map, its spool and the store it talks to."""

    storage: StoragePort
    provider: str
    buckets: Mapping[str, str]
    store: ObjectStoreView
    spool_dir: Path
    aclose: Callable[[], Awaitable[None]]

    async def __aenter__(self) -> StorageHarness:
        """Return the built harness, so a spec opens it with ``async with``.

        Returns:
            This harness.

        """
        return self

    async def __aexit__(self, *_exception: object) -> None:
        """Drain the adapter's client, so no spec leaves one open.

        Args:
            *_exception: The exception triplet pytest passes; unused.

        """
        await self.aclose()


class StoragePortConformance:
    """The contract every storage adapter satisfies, driven through one harness."""

    async def test_a_put_then_a_get_round_trips_the_bytes_byte_for_byte(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """The only claim the pipeline depends on: what it wrote is what it reads."""
        key = build_derivative_key(THUMBNAIL_LOCATION, CONTENT_HASH, "webp")

        async with build() as harness:
            await harness.storage.put_object(
                THUMBNAIL_LOCATION, key, DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE
            )
            stored = await harness.store.read(THUMBNAIL_LOCATION, key)
            written = await harness.storage.get_object(THUMBNAIL_LOCATION, key, "round-trip.webp")

        assert stored == DERIVATIVE_BYTES
        assert written.read_bytes() == DERIVATIVE_BYTES
        assert written.is_relative_to(harness.spool_dir.resolve())

    async def test_a_get_reads_an_object_another_writer_stored(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """An original arrives from the uploader, never from the worker."""
        key = object_key()

        async with build() as harness:
            await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)
            written = await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")

        assert written.read_bytes() == SMALL_OBJECT

    async def test_a_put_returns_an_opaque_etag_and_stores_the_exact_bytes(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """The ETag is the store's answer, and it changes when the bytes do."""
        key = build_derivative_key(THUMBNAIL_LOCATION, CONTENT_HASH, "webp")
        other = DERIVATIVE_BYTES + b"-second-revision"

        async with build() as harness:
            first = await harness.storage.put_object(
                THUMBNAIL_LOCATION, key, DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE
            )
            stored_after_first = await harness.store.read(THUMBNAIL_LOCATION, key)
            second = await harness.storage.put_object(
                THUMBNAIL_LOCATION, key, other, DERIVATIVE_CONTENT_TYPE
            )
            stored_after_second = await harness.store.read(THUMBNAIL_LOCATION, key)

        assert stored_after_first == DERIVATIVE_BYTES
        assert stored_after_second == other
        assert first, "a successful PUT must answer the store's ETag"
        assert second, "a successful PUT must answer the store's ETag"
        assert first != second, "the ETag of a changed object must change"

    async def test_a_ten_megabyte_object_round_trips_with_its_hash_intact(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """A full-size original reaches the spool complete, whatever its length."""
        key = build_object_key(LARGE_OBJECT_HASH, "png")

        async with build() as harness:
            await harness.store.seed(ORIGINAL_LOCATION, key, LARGE_OBJECT)
            written = await harness.storage.get_object(ORIGINAL_LOCATION, key, "large.png")
            digest = hashlib.sha256(written.read_bytes()).hexdigest()
            size = written.stat().st_size

        assert size == len(LARGE_OBJECT)
        assert digest == LARGE_OBJECT_HASH

    async def test_two_locations_resolve_to_two_buckets(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """One key under two locations is two objects, so the map is really used."""
        key = build_object_key(SMALL_OBJECT_HASH, "jpg")
        original = SMALL_OBJECT
        exported = b"export-of-the-same-key"

        async with build() as harness:
            await harness.store.seed(ORIGINAL_LOCATION, key, original)
            await harness.store.seed(THUMBNAIL_LOCATION, key, exported)
            from_originals = await harness.storage.get_object(ORIGINAL_LOCATION, key, "one.jpg")
            from_thumbnails = await harness.storage.get_object(THUMBNAIL_LOCATION, key, "two.jpg")

        assert from_originals.read_bytes() == original
        assert from_thumbnails.read_bytes() == exported

    async def test_an_object_that_is_not_there_is_terminal_not_retryable(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """The bytes are gone, so a retry would spend a budget on nothing."""
        key = build_object_key(SMALL_OBJECT_HASH, "jpg")

        async with build() as harness:
            with pytest.raises(StorageError) as raised:
                await harness.storage.get_object(ORIGINAL_LOCATION, key, "absent.jpg")
            left_behind = sorted(harness.spool_dir.rglob("*"))

        assert raised.value.retryable is False, "a missing object is not worth another attempt"
        assert not await harness.store.has(ORIGINAL_LOCATION, key)
        assert left_behind == [], "a failed download must leave no file in the spool"

    @pytest.mark.parametrize(
        "crafted_key",
        [
            f"images/../{SMALL_OBJECT_HASH}.jpg",
            f"images/{SMALL_OBJECT_HASH}.jpg/../../etc/passwd",
            f"/images/{SMALL_OBJECT_HASH}.jpg",
            f"images/{SMALL_OBJECT_HASH}\x00.jpg",
            f"images\\{SMALL_OBJECT_HASH}.jpg",
            f"images/{SMALL_OBJECT_HASH}.bin",
            f"{SMALL_OBJECT_HASH}/v1.jpg",
        ],
        ids=[
            "dot-dot",
            "dot-dot-tail",
            "leading-slash",
            "nul-byte",
            "backslash",
            "not-an-image",
            "schema-illustration",
        ],
    )
    async def test_a_crafted_key_never_writes_a_spool_file(
        self, build: Callable[[], StorageHarness], crafted_key: str
    ) -> None:
        """A traversal shape is refused at the boundary, before a byte is written.

        The row deliberately seeds nothing: a refusal must precede every lookup,
        so an object under the crafted key could not change the answer. Seeding
        through the port would also make the memory double weaker than the
        adapter it stands in for, because that write arm refuses the same key.
        """
        async with build() as harness:
            with pytest.raises(ObjectKeyRefused):
                await harness.storage.get_object(ORIGINAL_LOCATION, crafted_key, "crafted.jpg")
            left_behind = sorted(harness.spool_dir.rglob("*"))

        assert left_behind == []

    async def test_an_unknown_location_names_itself_in_a_config_error(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """A location the map does not carry is a boot-shaped fault, not a default bucket."""
        key = object_key()

        async with build() as harness:
            with pytest.raises(ConfigError) as raised:
                await harness.storage.put_object(
                    "branding", key, DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE
                )

        assert "branding" in str(raised.value), (
            "the failure must name the location an operator has to configure"
        )

    async def test_an_unknown_location_is_refused_on_the_read_arm_too(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """The same map answers both arms, so a read cannot fall back to a default."""
        key = object_key()

        async with build() as harness:
            with pytest.raises(ConfigError) as raised:
                await harness.storage.get_object("exports", key, "export.jpg")

        assert "exports" in str(raised.value)

    async def test_the_adapter_reports_the_provider_its_harness_names(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """The provider is a fact of the adapter, not of a call."""
        async with build() as harness:
            assert harness.storage.provider == harness.provider

    async def test_the_draining_close_is_idempotent(
        self, build: Callable[[], StorageHarness]
    ) -> None:
        """The boot may close an adapter it already closed."""
        async with build() as harness:
            storage = harness.storage

        assert await storage.aclose() is None
        assert await storage.aclose() is None
