"""I1, I2 and I3 — the compose-backed half of the harness, against real services.

Contract: `docs/CONVENTIONS.md` §3 — "**Integration / contract** ``pytest`` + a real
``mongod`` **replica set**, real Redis, real MinIO/S3-compatible store, ``respx``";
"MongoDB integration tests run against a real replica set, never a mock —
multi-document transactions and ``findOneAndUpdate`` semantics are the thing under
test"; "the Redis and Mongo fixtures truncate between tests in the integration
suite."

Every service is reached through the fixtures ``tests/integration/conftest.py``
provides, and each of them skips with the ``docker compose up -d`` hint when the
stack is not up (pinned by ``tests/unit/test_harness_service_contract.py``):

- ``mongo_client`` (session) and ``mongo_database`` (function scope, truncated);
- ``queue_rest_url`` / ``queue_rest_token`` for the Upstash-compatible REST shim;
- ``s3_client`` and ``storage_buckets`` for the S3-compatible store.

One pair of pins depends on definition order on purpose: the first writes a marker
document, the second asserts every collection is empty when the next test starts.
That pair *is* the truncation proof; splitting it into independent specs would
remove the only observable evidence that state does not leak between tests.

The two drivers are the harness's own dependencies (``pymongo`` for the server's
replica-set semantics, ``boto3`` for the object store); the worker's async
adapters are not involved here.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest
from fixtures.services import mint_identities
from pymongo import ReturnDocument

if TYPE_CHECKING:
    from botocore.client import BaseClient
    from pymongo import MongoClient
    from pymongo.database import Database

pytestmark = pytest.mark.integration

#: The collection the harness probes write to. It is not a domain collection, so a
#: truncation miss is visible without decoding a real document.
PROBE_COLLECTION = "harness_probe"

#: A fixed id for the ``findOneAndUpdate`` probe, so the post-image is comparable.
POST_IMAGE_ID = "harness-post-image"

#: The bucket the object-store probe writes to: the first of the two provisioned.
ORIGINALS_BUCKET = 0

#: A shim call must not hang a suite that is missing its stack.
REST_TIMEOUT_SECONDS = 10.0

#: The two buckets the compose store is provisioned with (conventions §7).
EXPECTED_BUCKETS = ("originals", "thumbnails")


class TestReplicaSet:
    """I1 — the server is a replica set, so transactions and post-images work."""

    def test_a_transaction_commits(
        self,
        mongo_client: MongoClient[dict[str, object]],
        mongo_database: Database[dict[str, object]],
    ) -> None:
        """A write inside a transaction must survive the commit.

        Args:
            mongo_client: The session-scoped client of the fixture.
            mongo_database: The truncated database of the fixture.

        """
        identities = mint_identities()
        document: dict[str, object] = {"_id": identities.event_id, "tenantId": identities.tenant_id}
        collection = mongo_database[PROBE_COLLECTION]

        with mongo_client.start_session() as session, session.start_transaction():
            collection.insert_one(document, session=session)

        stored = collection.find_one({"_id": identities.event_id})

        assert stored is not None, (
            "a transaction that committed must leave its document readable; a standalone "
            "mongod would have refused start_transaction with an OperationFailure"
        )
        assert stored["tenantId"] == identities.tenant_id

    def test_find_one_and_update_returns_the_post_image(
        self, mongo_database: Database[dict[str, object]]
    ) -> None:
        """``return_document=AFTER`` must return the updated document, not the old one.

        Args:
            mongo_database: The truncated database of the fixture.

        """
        collection = mongo_database[PROBE_COLLECTION]

        updated = collection.find_one_and_update(
            {"_id": POST_IMAGE_ID},
            {"$set": {"status": "done"}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

        assert updated is not None, (
            "find_one_and_update(return_document=AFTER) must return the post-image, "
            "including the document it has just upserted"
        )
        assert (updated["_id"], updated["status"]) == (POST_IMAGE_ID, "done"), (
            f"the post-image must carry the update, got {updated}"
        )


class TestTruncationBetweenTests:
    """I2 — a write never survives into the next test.

    The two pins run in definition order, which pytest guarantees inside a module:
    the first leaves a document behind, the second is the assertion that the
    fixtures removed it.
    """

    def test_a_marker_document_is_written(
        self, mongo_database: Database[dict[str, object]]
    ) -> None:
        """Leave one document in the probe collection for the sibling pin.

        Args:
            mongo_database: The truncated database of the fixture.

        """
        identities = mint_identities()

        mongo_database[PROBE_COLLECTION].insert_one(
            {"_id": identities.event_id, "tenantId": identities.tenant_id}
        )

        assert mongo_database[PROBE_COLLECTION].find_one({}) is not None

    def test_the_next_test_starts_with_every_collection_empty(
        self, mongo_database: Database[dict[str, object]]
    ) -> None:
        """Every collection must be empty, whichever side truncation runs on.

        Args:
            mongo_database: The truncated database of the fixture.

        """
        names = mongo_database.list_collection_names()

        documents = {name: mongo_database[name].find_one({}) for name in names}
        survivors = [name for name, document in documents.items() if document is not None]

        assert survivors == [], (
            "the fixtures must truncate every collection between integration tests "
            f"(conventions §3), these still hold a document: {survivors}"
        )


class TestQueueRestShim:
    """I3 — the real Redis answers through the Upstash-compatible REST shim."""

    def test_set_and_get_round_trip(self, queue_rest_url: str, queue_rest_token: str) -> None:
        """One POST is one Redis command, and the answer is ``{result: ...}``.

        Args:
            queue_rest_url: The shim's REST endpoint.
            queue_rest_token: The bearer token the shim requires.

        """
        key = f"harness:{mint_identities().event_id}"
        headers = {"authorization": f"Bearer {queue_rest_token}"}

        stored = httpx.post(
            queue_rest_url, headers=headers, json=["SET", key, "1"], timeout=REST_TIMEOUT_SECONDS
        )
        read_back = httpx.post(
            queue_rest_url, headers=headers, json=["GET", key], timeout=REST_TIMEOUT_SECONDS
        )

        assert stored.status_code == 200, (
            f"the shim must accept a SET command, got {stored.status_code}: {stored.text}"
        )
        assert stored.json() == {"result": "OK"}, (
            f"a SET answers the documented {{result: 'OK'}}, got {stored.text}"
        )
        assert read_back.json() == {"result": "1"}, (
            "a GET answers the value the previous POST stored, which is also the proof that "
            f"the shim speaks to a live Redis: {read_back.text}"
        )


class TestObjectStore:
    """I3 — the real S3-compatible store answers a PUT and a GET."""

    def test_the_fixture_names_the_two_contract_buckets(
        self, storage_buckets: tuple[str, str]
    ) -> None:
        """The worker writes to exactly these two buckets (conventions §7).

        Args:
            storage_buckets: The provisioned bucket names, originals first.

        """
        assert tuple(storage_buckets) == EXPECTED_BUCKETS, (
            "the storage fixture must expose the originals bucket first and the thumbnails "
            f"bucket second, got {tuple(storage_buckets)}"
        )

    def test_both_buckets_are_provisioned(self, s3_client: BaseClient) -> None:
        """The two buckets the contract names must exist before a worker writes.

        Args:
            s3_client: The session-scoped S3 client of the fixture.

        """
        codes = {
            bucket: s3_client.head_bucket(Bucket=bucket)["ResponseMetadata"]["HTTPStatusCode"]
            for bucket in EXPECTED_BUCKETS
        }

        assert codes == {"originals": 200, "thumbnails": 200}, (
            "the storage fixture must provision both buckets the worker writes to "
            f"(conventions §7), got {codes}"
        )

    def test_put_and_get_round_trip(
        self, s3_client: BaseClient, storage_buckets: tuple[str, str]
    ) -> None:
        """One object must come back byte for byte.

        Args:
            s3_client: The session-scoped S3 client of the fixture.
            storage_buckets: The provisioned bucket names, originals first.

        """
        key = f"harness/{mint_identities().event_id}.bin"
        body = b"openpic-harness-probe"
        bucket = storage_buckets[ORIGINALS_BUCKET]

        s3_client.put_object(Bucket=bucket, Key=key, Body=body)
        stored = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()

        assert stored == body, (
            f"the store must return the bytes it accepted, put {body!r} and read {stored!r}"
        )
