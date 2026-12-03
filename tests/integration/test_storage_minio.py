"""I1-I3 — the storage port against the real MinIO store of the compose stack.

Contract: `docs/CONVENTIONS.md` §3 — the integration layer runs against a real
MinIO/S3-compatible store, so "the signature and the header shape are proven, not
just mocked" — and the schema's §11.2, which resolves ``originals`` and
``thumbnails`` through configuration rather than naming a bucket in a document.

Three claims live here, and none of them can be made at the transport layer:

- **I1** a ``PUT`` then a ``GET`` round-trips byte for byte through the real store,
  which is the only place a SigV4 canonical request is actually accepted;
- **I2** a streamed ``GET`` of a 10 MB object keeps the process under the memory
  cap and leaves a spool file of the right size and hash;
- **I3** the memory adapter and the S3 adapter satisfy one conformance suite, so a
  future R2 or S3 swap is one harness.

The signature date comes from the system clock here, deliberately: a fixed clock
would sign a stale request and the real store would refuse it with
``RequestTimeTooSkewed``. Determinism is the unit layer's job; this layer measures
the wire.
"""

from __future__ import annotations

import asyncio
import hashlib
import tracemalloc
from functools import partial
from typing import TYPE_CHECKING, Protocol, cast

import pytest
from botocore.exceptions import ClientError
from fixtures.storage_builders import memory_harness, s3_storage, storage_logger
from fixtures.storage_contract import (
    LARGE_OBJECT,
    LARGE_OBJECT_HASH,
    ORIGINAL_LOCATION,
    StorageHarness,
    StoragePortConformance,
)
from openpic_worker.adapters.storage.keys import build_object_key
from openpic_worker.runtime.clock import system_clock

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from botocore.client import BaseClient
    from openpic_worker.adapters.storage.s3 import S3Storage

pytestmark = pytest.mark.integration

#: The endpoint of the compose MinIO service, on the loopback interface.
MINIO_ENDPOINT = "http://127.0.0.1:9000"

#: The loopback host the allow-list must carry for the compose store.
MINIO_HOST = "127.0.0.1"

#: The signing region `docker compose` starts the store with.
MINIO_REGION = "us-east-1"

#: The ceiling a 10 MB streamed download must stay under, in bytes. Four times the
#: configured chunk (64 KiB) leaves room for the client's own buffers while still
#: failing any implementation that holds a quarter of the object.
MEMORY_CAP_BYTES = 4 * 1024 * 1024

#: The 404 spellings a store answers for an object it does not hold.
_ABSENT_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


class ReadableBody(Protocol):
    """The one method boto3's response body is read through."""

    def read(self) -> bytes:
        """Read the whole body.

        Returns:
            The object's bytes.

        """
        ...


class StoreClient(Protocol):
    """The three S3 client calls the conformance view needs, as boto3 spells them."""

    def put_object(self, **kwargs: object) -> dict[str, object]:
        """Upload one object.

        Args:
            **kwargs: The request, as boto3 spells it.

        Returns:
            The store's answer.

        """
        ...

    def get_object(self, **kwargs: object) -> dict[str, object]:
        """Download one object.

        Args:
            **kwargs: The request, as boto3 spells it.

        Returns:
            The store's answer, whose ``Body`` is the object.

        """
        ...

    def head_object(self, **kwargs: object) -> dict[str, object]:
        """Read one object's metadata, which is how presence is probed.

        Args:
            **kwargs: The request, as boto3 spells it.

        Returns:
            The store's answer; an absent object raises ``ClientError``.

        """
        ...


class MinioStoreView:
    """The real store seen from outside the port, so a spec can seed and check it."""

    def __init__(self, client: StoreClient, buckets: Mapping[str, str]) -> None:
        """Bind the boto3 client and the map that names the buckets.

        Args:
            client: The session client the compose fixture provisioned.
            buckets: The logical location to physical bucket map.

        """
        self._client = client
        self._buckets = buckets

    async def seed(self, location_key: str, object_key: str, payload: bytes) -> None:
        """Upload an object with the store's own client, not with the port.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.
            payload: The bytes to store.

        """
        await asyncio.to_thread(
            self._client.put_object,
            Bucket=self._buckets[location_key],
            Key=object_key,
            Body=payload,
        )

    async def read(self, location_key: str, object_key: str) -> bytes:
        """Download one object with the store's own client.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.

        Returns:
            The stored bytes.

        """
        answer = await asyncio.to_thread(
            self._client.get_object,
            Bucket=self._buckets[location_key],
            Key=object_key,
        )
        body = cast("ReadableBody", answer["Body"])
        return await asyncio.to_thread(body.read)

    async def has(self, location_key: str, object_key: str) -> bool:
        """Return whether the store holds one object.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key.

        Returns:
            True when the object is present; a missing object answers 404.

        """
        try:
            await asyncio.to_thread(
                self._client.head_object,
                Bucket=self._buckets[location_key],
                Key=object_key,
            )
        except ClientError as failure:
            if str(failure.response.get("Error", {}).get("Code", "")) in _ABSENT_CODES:
                return False
            raise
        return True


def minio_harness(
    client: StoreClient,
    credentials: Mapping[str, str],
    buckets: tuple[str, str],
    spool_dir: Path,
) -> StorageHarness:
    """Build the S3 adapter against the real compose store.

    Args:
        client: The session boto3 client the compose fixture provisioned, used
            only to seed and to check the store.
        credentials: The compose credentials, the same values the store started
            with.
        buckets: The two physical bucket names, originals first.
        spool_dir: The spool root this harness downloads into.

    Returns:
        The harness the shared conformance suite drives over the real wire.

    """
    locations: Mapping[str, str] = {"originals": buckets[0], "thumbnails": buckets[1]}
    storage: S3Storage = s3_storage(
        spool_dir,
        endpoint=MINIO_ENDPOINT,
        region=MINIO_REGION,
        allowed_hosts=(MINIO_HOST,),
        locations=locations,
        access_key_id=credentials["MINIO_ROOT_USER"],
        secret_access_key=credentials["MINIO_ROOT_PASSWORD"],
        clock=system_clock(),
        logger=storage_logger()[0],
    )
    return StorageHarness(
        storage=storage,
        provider="s3",
        buckets=locations,
        store=MinioStoreView(client, locations),
        spool_dir=spool_dir,
        aclose=storage.aclose,
    )


@pytest.fixture(params=("memory", "minio"), ids=("memory", "minio"))
def build(
    request: pytest.FixtureRequest,
    credentials: dict[str, str],
    storage_buckets: tuple[str, str],
    s3_client: BaseClient,
    tmp_path: Path,
) -> Callable[[], StorageHarness]:
    """Return the harness builder of this parametrisation.

    Args:
        request: The fixture request carrying the harness name.
        credentials: The compose credentials the store started with.
        storage_buckets: The two physical bucket names, originals first.
        s3_client: The session client that provisions the buckets.
        tmp_path: The spool root this test downloads into.

    Returns:
        The builder the shared suite opens and closes.

    """
    if request.param == "memory":
        return partial(memory_harness, None, tmp_path)
    return partial(
        minio_harness,
        cast("StoreClient", s3_client),
        credentials,
        storage_buckets,
        tmp_path,
    )


class TestStoragePortConformanceAgainstTheRealStore(StoragePortConformance):
    """I1-I3 — the same contract, proven over the real store and the memory double."""


async def test_a_streamed_ten_megabyte_download_stays_under_the_memory_cap(
    s3_client: BaseClient,
    credentials: dict[str, str],
    storage_buckets: tuple[str, str],
    tmp_path: Path,
) -> None:
    """I2: the worker downloads a 10 MB original without holding it in memory.

    The spool file is the only place the object exists; the peak the tracer sees
    is the adapter's own buffering, and a buffered implementation would hold the
    whole object here.
    """
    locations: Mapping[str, str] = {
        "originals": storage_buckets[0],
        "thumbnails": storage_buckets[1],
    }
    key = build_object_key(LARGE_OBJECT_HASH, "png")
    await MinioStoreView(cast("StoreClient", s3_client), locations).seed(
        ORIGINAL_LOCATION, key, LARGE_OBJECT
    )

    storage = s3_storage(
        tmp_path,
        endpoint=MINIO_ENDPOINT,
        region=MINIO_REGION,
        allowed_hosts=(MINIO_HOST,),
        locations=locations,
        access_key_id=credentials["MINIO_ROOT_USER"],
        secret_access_key=credentials["MINIO_ROOT_PASSWORD"],
        clock=system_clock(),
        logger=storage_logger()[0],
    )

    tracemalloc.start()

    try:
        written = await storage.get_object(ORIGINAL_LOCATION, key, "large.png")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
        await storage.aclose()

    assert written.stat().st_size == len(LARGE_OBJECT)
    assert hashlib.sha256(written.read_bytes()).hexdigest() == LARGE_OBJECT_HASH
    assert peak < MEMORY_CAP_BYTES, (
        f"a streamed 10 MB download peaked at {peak} bytes of traced memory, so it was "
        f"buffered rather than streamed (cap {MEMORY_CAP_BYTES})"
    )
