"""I4, I5 and I6 — the queue, the store and Mongo are reset between integration tests.

Contract: `docs/CONVENTIONS.md` §3 — "**Every test is isolated.** Fixtures create
their own tenant/event ids; no test depends on another's writes; the Redis and Mongo
fixtures truncate between tests in the integration suite."

``tests/integration/conftest.py`` truncates Mongo before and after every test with an
autouse ``mongo_database``. When that fixture was opt-in, only a module that asked for
it began the run clean: ``test_repository_mongo.py`` opens its own async client over
``openpic`` and seeds fixed ``_id``s, so its second such row failed on ``_id_`` with
``DuplicateKeyError`` (OP-166). ``TestMongoIsolationBetweenTests`` is that property's
pin, in the shape the queue and store pins already use, and ``mongo_database``'s
truncation is pinned by ``test_harness_services.TestTruncationBetweenTests`` too.

Nothing else resets the queue or the store: ``queue_rest_url`` and
``queue_rest_token`` only name the REST shim, and ``s3_client`` only provisions the
two buckets. ``TestQueueRestShim::test_set_and_get_round_trip`` and
``TestObjectStore::test_put_and_get_round_trip`` therefore leave a key and an object
behind on **every** run, and the compose volume accumulates them.

These pins are the missing half of that pair, in the shape the Mongo pin uses: the
first test of each class seeds a key and an object, the second is the assertion that
the fixtures removed them. Definition order inside a module is what pytest
guarantees, so the second test passes vacuously when it runs alone; the seeding test
defined first is what makes the pair observable.

Those rows cannot tell a reset that runs before *and* after a test from one that
runs only before it: either spelling empties the stack before the row that reads it.
The module-scoped teardowns ``the_run_leaves_no_key_or_object_behind`` and
``the_run_leaves_no_document_behind`` close that gap. They read the queue, both
buckets and Mongo once, after the module's last row, and that last row seeds all
four surfaces, so a fixture with the ``finally`` half of its reset emptied leaves the
residue the teardowns report. The shipped fixtures reset on both sides, so this pin
is green on arrival; it reddens only when the after-test reset is removed, which is
the property it exists to hold.

The reset must be bound to the *item*, not to the fixture a test happens to request:
the seeding pins write through ``queue_rest_url`` / ``queue_rest_token``,
``s3_client`` and ``mongo_client`` exactly as the shipped round-trip pins do, and
none of them requests the truncating fixture.

The reset surface itself is pinned in
``tests/unit/test_harness_isolation_contract.py``, which always runs: these behaviour
rows skip when the compose stack is down, and in CI a skip is green.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

    from botocore.client import BaseClient
    from pymongo import MongoClient

pytestmark = pytest.mark.integration

#: The bucket the isolation probe writes to: the first of the two provisioned.
ORIGINALS_BUCKET = 0

#: A shim call must not hang a suite that is missing its stack.
REST_TIMEOUT_SECONDS = 10.0

#: The database the worker is scoped to, as ``tests/integration/conftest.py`` spells it.
MONGO_DATABASE = "openpic"

#: The key the queue pin seeds. Fixed, so the sibling pin reads the same key without
#: depending on any state the seeding test hands over.
QUEUE_KEY = "harness:isolation-probe"

#: The collection the Mongo pin seeds. It is not a domain collection, so a truncation
#: miss is visible without decoding a real document.
MONGO_PROBE_COLLECTION = "harness_mongo_probe"

#: The document the Mongo pin seeds. A fixed ``_id`` makes the sibling pin look for
#: exactly the row its neighbour wrote, and it is the shape of the OP-166 collision:
#: two rows seeding one fixed id fail on ``_id_`` when the first row survives.
MONGO_PROBE_ID = "harness:mongo-isolation-probe"

#: The object the storage pin seeds, and the bytes it must come back with.
OBJECT_KEY = "harness/isolation-probe.bin"
OBJECT_BODY = b"openpic-harness-isolation"

#: Both buckets must be empty when a test starts (conventions §7 names the pair).
EXPECTED_EMPTY_BUCKETS = {"originals": 0, "thumbnails": 0}

#: The key, object and document the module's last row seeds. Distinct from the probes
#: above so a failure names which residue survived the run.
RUN_PROBE_QUEUE_KEY = "harness:isolation-probe:run"
RUN_PROBE_OBJECT_KEY = "harness/isolation-probe-run.bin"
RUN_PROBE_MONGO_ID = "harness:mongo-isolation-probe:run"


#: One object in each bucket is what the last row leaves for the teardown to judge.
SEEDED_BUCKET_COUNTS = dict.fromkeys(EXPECTED_EMPTY_BUCKETS, 1)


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


@pytest.fixture(scope="module", autouse=True)
def the_run_leaves_no_key_or_object_behind(
    queue_rest_url: str,
    queue_rest_token: str,
    s3_client: BaseClient,
    storage_buckets: tuple[str, str],
) -> Iterator[None]:
    """Assert once, after the module's last row, that the stack kept nothing.

    Every row in this module starts from an empty stack, so a fixture that resets
    only before a test passes all of them and the last row's residue is never read.
    This teardown is the missing half: it measures the queue and both buckets after
    the module finishes, and the module's last row seeds all three.

    Args:
        queue_rest_url: The shim's REST endpoint.
        queue_rest_token: The bearer token the shim requires.
        s3_client: The session-scoped S3 client of the fixture.
        storage_buckets: The provisioned bucket names, originals first.

    Yields:
        Nothing; the assertion runs in teardown, after the module's last test.

    """
    yield

    residue = {
        "queue_keys": _rest_command(queue_rest_url, queue_rest_token, ["DBSIZE"]),
        "queue_probe": _rest_command(
            queue_rest_url, queue_rest_token, ["GET", RUN_PROBE_QUEUE_KEY]
        ),
        "buckets": {
            bucket: int(s3_client.list_objects_v2(Bucket=bucket).get("KeyCount", 0))
            for bucket in storage_buckets
        },
    }

    assert residue == {
        "queue_keys": {"result": 0},
        "queue_probe": {"result": None},
        "buckets": EXPECTED_EMPTY_BUCKETS,
    }, (
        "the integration fixtures must flush the queue and empty both buckets before and "
        "after every test (conventions §3), so a finished module leaves no key and no object "
        "behind; a reset bound to the start of a test only lets the last row's writes survive "
        f"into the next run, measured {residue}"
    )


@pytest.fixture(scope="module", autouse=True)
def the_run_leaves_no_document_behind(
    mongo_client: MongoClient[dict[str, object]],
) -> Iterator[None]:
    """Assert once, after the module's last row, that Mongo kept nothing.

    The sibling teardown reads the queue and both buckets; this one reads every
    collection of the pipeline database. Without it, a ``mongo_database`` fixture
    whose ``finally`` half was dropped passes every row in this module and leaves
    the residue for the next run.

    Args:
        mongo_client: The session-scoped client of the fixture.

    Yields:
        Nothing; the assertion runs in teardown, after the module's last test.

    """
    yield

    database = mongo_client[MONGO_DATABASE]
    counts = {
        name: int(database[name].count_documents({})) for name in database.list_collection_names()
    }
    survivors = {name: count for name, count in counts.items() if count}

    assert survivors == {}, (
        "the Mongo fixture must truncate every collection before and after every test "
        "(conventions §3), so a finished module leaves no document behind; a reset bound "
        "to the start of a test only lets the last row's writes survive into the next run, "
        f"measured {survivors}"
    )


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


class TestMongoIsolationBetweenTests:
    """I6 — a document never survives into the next test, whichever fixture it requests.

    The two pins run in definition order, which pytest guarantees inside a module:
    the first leaves a document behind, the second is the assertion that the
    fixtures removed it.

    Both rows reach Mongo through ``mongo_client`` and never request the truncating
    ``mongo_database``. That indirection is the property under test: the reset is
    bound to the *item*, not to the fixture a test happens to ask for. While
    ``mongo_database`` was opt-in, ``test_repository_mongo.py`` — which opens its own
    async client over ``openpic`` — kept the previous test's rows and failed the
    second fixed ``_id`` it seeded (OP-166).
    """

    def test_a_document_is_written(self, mongo_client: MongoClient[dict[str, object]]) -> None:
        """Leave one document in the probe collection for the sibling pin.

        Args:
            mongo_client: The session-scoped client of the fixture, deliberately not
                the truncating ``mongo_database``.

        """
        collection = mongo_client[MONGO_DATABASE][MONGO_PROBE_COLLECTION]

        collection.insert_one({"_id": MONGO_PROBE_ID, "tenantId": "harness-tenant"})

        stored = collection.find_one({"_id": MONGO_PROBE_ID})

        assert stored is not None, (
            f"the seeding row must leave {MONGO_PROBE_ID!r} behind, or the sibling pin "
            "measures an empty collection and passes vacuously"
        )

    def test_the_next_test_starts_without_the_document(
        self, mongo_client: MongoClient[dict[str, object]]
    ) -> None:
        """Mongo truncation must run between tests without the test asking for it.

        Args:
            mongo_client: The session-scoped client of the fixture, deliberately not
                the truncating ``mongo_database``.

        """
        leftover = mongo_client[MONGO_DATABASE][MONGO_PROBE_COLLECTION].find_one(
            {"_id": MONGO_PROBE_ID}
        )

        assert leftover is None, (
            "the Mongo reset must be bound to the item, not to the fixture a test requests "
            f"(conventions §3, OP-166): {MONGO_PROBE_ID!r} survived from the previous test "
            "into this one, so a module that opens its own handle over "
            f"`{MONGO_DATABASE}` keeps that test's documents; found {leftover!r}"
        )


class TestTheRunLeavesTheStackClean:
    """I4, I5 and I6 — the module teardowns above read the state this row leaves.

    This row is defined last in the module, so it is the last test to run: whatever
    it writes is what the teardowns measure. It asserts its own writes, because a
    seed that silently wrote nothing would let the teardowns pass on an empty stack
    and the pins would prove nothing.
    """

    def test_the_last_row_seeds_every_reset_surface(
        self,
        queue_rest_url: str,
        queue_rest_token: str,
        s3_client: BaseClient,
        storage_buckets: tuple[str, str],
        mongo_client: MongoClient[dict[str, object]],
    ) -> None:
        """Leave a key, an object in each bucket and a document for the teardowns.

        Args:
            queue_rest_url: The shim's REST endpoint.
            queue_rest_token: The bearer token the shim requires.
            s3_client: The session-scoped S3 client of the fixture.
            storage_buckets: The provisioned bucket names, originals first.
            mongo_client: The session-scoped Mongo client of the fixture.

        """
        stored = _rest_command(queue_rest_url, queue_rest_token, ["SET", RUN_PROBE_QUEUE_KEY, "1"])

        for bucket in storage_buckets:
            s3_client.put_object(Bucket=bucket, Key=RUN_PROBE_OBJECT_KEY, Body=OBJECT_BODY)

        mongo_client[MONGO_DATABASE][MONGO_PROBE_COLLECTION].insert_one({"_id": RUN_PROBE_MONGO_ID})

        counts = {
            bucket: int(s3_client.list_objects_v2(Bucket=bucket).get("KeyCount", 0))
            for bucket in storage_buckets
        }
        stored_document = mongo_client[MONGO_DATABASE][MONGO_PROBE_COLLECTION].find_one(
            {"_id": RUN_PROBE_MONGO_ID}
        )

        assert stored == {"result": "OK"}, (
            f"the seeding row must leave {RUN_PROBE_QUEUE_KEY!r} in the queue, got {stored!r}"
        )
        assert counts == SEEDED_BUCKET_COUNTS, (
            f"the seeding row must leave {RUN_PROBE_OBJECT_KEY!r} in each bucket, or the module "
            f"teardown measures an empty stack and passes vacuously; measured {counts}"
        )
        assert stored_document is not None, (
            f"the seeding row must leave {RUN_PROBE_MONGO_ID!r} in {MONGO_PROBE_COLLECTION!r}, "
            "or the Mongo teardown measures an empty database and passes vacuously"
        )
