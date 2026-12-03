"""I4 and I5 — the queue and the object store are reset between integration tests.

Contract: `docs/CONVENTIONS.md` §3 — "**Every test is isolated.** Fixtures create
their own tenant/event ids; no test depends on another's writes; the Redis and Mongo
fixtures truncate between tests in the integration suite."

``tests/integration/conftest.py`` truncates Mongo before and after every test
(``mongo_database``, pinned by
``test_harness_services.TestTruncationBetweenTests``). Nothing resets the queue or
the store: ``queue_rest_url`` and ``queue_rest_token`` only name the REST shim, and
``s3_client`` only provisions the two buckets. ``TestQueueRestShim::
test_set_and_get_round_trip`` and ``TestObjectStore::test_put_and_get_round_trip``
therefore leave a key and an object behind on **every** run, and the compose volume
accumulates them.

These pins are the missing half of that pair, in the shape the Mongo pin uses: the
first test of each class seeds a key and an object, the second is the assertion that
the fixtures removed them. Definition order inside a module is what pytest
guarantees, so the second test passes vacuously when it runs alone; the seeding test
defined first is what makes the pair observable.

The reset must be bound to the *item*, not to the fixture a test happens to request:
the seeding pins write through ``queue_rest_url`` / ``queue_rest_token`` and
``s3_client`` exactly as the shipped round-trip pins do, and neither requests a mongo
fixture.

The reset surface itself is pinned in
``tests/unit/test_harness_isolation_contract.py``, which always runs: these behaviour
rows skip when the compose stack is down, and in CI a skip is green.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

if TYPE_CHECKING:
    from botocore.client import BaseClient

pytestmark = pytest.mark.integration

#: The bucket the isolation probe writes to: the first of the two provisioned.
ORIGINALS_BUCKET = 0

#: A shim call must not hang a suite that is missing its stack.
REST_TIMEOUT_SECONDS = 10.0

#: The key the queue pin seeds. Fixed, so the sibling pin reads the same key without
#: depending on any state the seeding test hands over.
QUEUE_KEY = "harness:isolation-probe"

#: The object the storage pin seeds, and the bytes it must come back with.
OBJECT_KEY = "harness/isolation-probe.bin"
OBJECT_BODY = b"openpic-harness-isolation"

#: Both buckets must be empty when a test starts (conventions §7 names the pair).
EXPECTED_EMPTY_BUCKETS = {"originals": 0, "thumbnails": 0}


def _rest_command(url: str, token: str, command: list[str]) -> object:
    """Send one command to the Upstash-compatible shim and decode its answer.

    Args:
        url: The shim's REST endpoint.
        token: The bearer token the shim requires.
        command: The Redis command, as the shim's JSON body.

    Returns:
        The decoded body, one ``{result: ...}`` object per command.

    """
    response = httpx.post(
        url,
        headers={"authorization": f"Bearer {token}"},
        json=command,
        timeout=REST_TIMEOUT_SECONDS,
    )

    assert response.status_code == 200, (
        f"the REST shim must accept {command[0]}, got {response.status_code}: {response.text}"
    )

    return response.json()


class TestQueueIsolationBetweenTests:
    """I4 — a queue key never survives into the next test."""

    def test_a_queue_key_is_written(self, queue_rest_url: str, queue_rest_token: str) -> None:
        """Leave :data:`QUEUE_KEY` in the queue for the sibling pin.

        Args:
            queue_rest_url: The shim's REST endpoint.
            queue_rest_token: The bearer token the shim requires.

        """
        stored = _rest_command(queue_rest_url, queue_rest_token, ["SET", QUEUE_KEY, "1"])
        read_back = _rest_command(queue_rest_url, queue_rest_token, ["GET", QUEUE_KEY])

        assert stored == {"result": "OK"}, (
            f"the shim must accept a SET, got {stored!r}: the isolation probe writes through "
            "the same surface the queue adapter uses"
        )
        assert read_back == {"result": "1"}, (
            f"the key the pin just wrote must be readable, got {read_back!r}"
        )

    def test_the_next_test_starts_without_the_key(
        self, queue_rest_url: str, queue_rest_token: str
    ) -> None:
        """The fixtures must empty the queue between integration tests (conventions §3).

        Args:
            queue_rest_url: The shim's REST endpoint.
            queue_rest_token: The bearer token the shim requires.

        """
        leftover = _rest_command(queue_rest_url, queue_rest_token, ["GET", QUEUE_KEY])

        assert leftover == {"result": None}, (
            "the fixtures must flush the queue between integration tests (conventions §3), "
            f"but {QUEUE_KEY!r} was still readable: {leftover!r}"
        )


class TestStorageIsolationBetweenTests:
    """I5 — an object never survives into the next test."""

    def test_an_object_is_written(
        self, s3_client: BaseClient, storage_buckets: tuple[str, str]
    ) -> None:
        """Leave :data:`OBJECT_KEY` in the originals bucket for the sibling pin.

        Args:
            s3_client: The session-scoped S3 client of the fixture.
            storage_buckets: The provisioned bucket names, originals first.

        """
        bucket = storage_buckets[ORIGINALS_BUCKET]

        s3_client.put_object(Bucket=bucket, Key=OBJECT_KEY, Body=OBJECT_BODY)
        stored = s3_client.get_object(Bucket=bucket, Key=OBJECT_KEY)["Body"].read()

        assert stored == OBJECT_BODY, (
            f"the store must return the bytes the pin put, put {OBJECT_BODY!r} got {stored!r}"
        )

    def test_the_next_test_starts_with_both_buckets_empty(
        self, s3_client: BaseClient, storage_buckets: tuple[str, str]
    ) -> None:
        """Both buckets must be empty when a test starts, whichever side the reset runs on.

        Args:
            s3_client: The session-scoped S3 client of the fixture.
            storage_buckets: The provisioned bucket names, originals first.

        """
        counts = {
            bucket: int(s3_client.list_objects_v2(Bucket=bucket).get("KeyCount", 0))
            for bucket in storage_buckets
        }

        assert counts == EXPECTED_EMPTY_BUCKETS, (
            "the fixtures must empty both buckets between integration tests (conventions §3), "
            f"these still hold objects: {counts}"
        )
