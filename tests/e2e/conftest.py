"""The fixtures the end-to-end layer runs on: the real stack, and one journey.

Contract: `docs/CONVENTIONS.md` §3 — integration and e2e specs run against a real
``mongod`` replica set, real Redis and a real MinIO/S3-compatible store, every test
is isolated, and no test reaches past loopback.

The layer is gated exactly as the integration layer is: when the compose services are
not running the whole layer skips with one actionable reason (`docker compose up -d`)
instead of failing six specs on a refused connection. The credentials come from the
same resolver, so the `.env` docker compose reads is the `.env` the fixtures read.

One journey is expensive, so :func:`primary_journey` runs it once per module and the
specs assert on the frozen observation it returns. A spec that needs its own run (a
signal, a second run for determinism) requests :func:`stack` instead, which hands it
an emptied database, queue and store to drive the primitives in `e2e.journey` with.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

import boto3
import pytest
from botocore.exceptions import ClientError
from fixtures.services import (
    mint_identities,
    replica_set_uri,
    require_compose,
    require_credentials,
    resolve_credentials,
)
from pymongo import MongoClient

from e2e.journey import MONGO_DATABASE, STACK_ENDPOINTS, Stack, reset_stack, run_journey
from e2e.seeding import ObjectStore, QueueShim

if TYPE_CHECKING:
    from collections.abc import Iterator

    from botocore.client import BaseClient
    from pymongo.database import Database

    from e2e.journey import JourneyObservation

#: The four long-running services the journey talks to.
COMPOSE_SERVICES = ("mongo", "redis", "redis-http", "minio")

#: The three credentials the compose stack refuses to start without.
COMPOSE_VARIABLES = ("MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD", "UPSTASH_REDIS_REST_TOKEN")

#: The two buckets the worker writes into; both are provisioned by the store fixture.
STORAGE_BUCKETS = ("originals", "thumbnails")

#: The credential source docker compose itself reads; CI seeds it from the template.
DOTENV = Path(__file__).resolve().parents[2] / ".env"

#: A probe or a connection must never hang the job.
_DOCKER_TIMEOUT_SECONDS = 60
_MONGO_TIMEOUT_MS = 5000


def _compose_ps() -> str | None:
    """Return the services ``docker compose ps`` reports, or ``None`` without docker.

    Returns:
        One JSON object per line, or ``None`` when docker is unavailable or failed.

    """
    executable = shutil.which("docker")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "compose", "ps", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=_DOCKER_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


@pytest.fixture(scope="session")
def compose_services() -> None:
    """Skip a journey unless every compose service is running.

    Not ``autouse``: the layer also holds the gate specs, which need no stack, so
    only the fixtures that reach the services depend on this one.
    """
    require_compose(COMPOSE_SERVICES, ps_output=_compose_ps())


@pytest.fixture(scope="session")
def credentials(request: pytest.FixtureRequest) -> dict[str, str]:
    """Resolve the stack's credentials from `.env`, with a real export winning.

    The compose-service gate is pulled in by name so a spec that only reads
    credentials still skips with the layer's one actionable reason.

    Args:
        request: The fixture request, used to reach the layer's service gate.

    Returns:
        The resolved name -> value mapping, after the missing-credential skip.

    """
    request.getfixturevalue("compose_services")
    dotenv_text = DOTENV.read_text(encoding="utf-8") if DOTENV.is_file() else ""
    resolved = resolve_credentials(dict(os.environ), dotenv_text)
    require_credentials(COMPOSE_VARIABLES, resolved)
    return resolved


@pytest.fixture(scope="session")
def mongo_client(request: pytest.FixtureRequest) -> Iterator[MongoClient[dict[str, object]]]:
    """Open the session client against the initiated replica set.

    Args:
        request: The fixture request, used to reach the layer's service gate.

    Yields:
        The client, closed when the session ends.

    """
    request.getfixturevalue("compose_services")
    client: MongoClient[dict[str, object]] = MongoClient(
        replica_set_uri(), serverSelectionTimeoutMS=_MONGO_TIMEOUT_MS, tz_aware=True
    )
    try:
        yield client
    finally:
        client.close()


@pytest.fixture(scope="session")
def database(mongo_client: MongoClient[dict[str, object]]) -> Database[dict[str, object]]:
    """Return the pipeline database handle.

    Args:
        mongo_client: The session client.

    Returns:
        The database handle the journeys seed into.

    """
    return mongo_client[MONGO_DATABASE]


@pytest.fixture(scope="session")
def queue(credentials: dict[str, str]) -> QueueShim:
    """Return the shim the journeys push their pointers through.

    Args:
        credentials: The resolved compose credentials.

    Returns:
        The shim's loopback URL and bearer token.

    """
    return QueueShim(
        url=STACK_ENDPOINTS["queue_url"], token=credentials["UPSTASH_REDIS_REST_TOKEN"]
    )


@pytest.fixture(scope="session")
def object_store(credentials: dict[str, str]) -> ObjectStore:
    """Open the S3 client and provision the two buckets the worker writes to.

    Args:
        credentials: The resolved compose credentials, the same values compose
            started the store with.

    Returns:
        The client of the S3-compatible store, both buckets present.

    """
    client = cast(
        "BaseClient",
        boto3.client(
            "s3",
            endpoint_url=STACK_ENDPOINTS["storage_endpoint"],
            region_name=STACK_ENDPOINTS["storage_region"],
            aws_access_key_id=credentials["MINIO_ROOT_USER"],
            aws_secret_access_key=credentials["MINIO_ROOT_PASSWORD"],
        ),
    )
    for bucket in STORAGE_BUCKETS:
        try:
            client.head_bucket(Bucket=bucket)
        except ClientError:
            client.create_bucket(Bucket=bucket)
    return cast("ObjectStore", client)


def _stack(
    repo_root: Path,
    database: Database[dict[str, object]],
    store: ObjectStore,
    queue: QueueShim,
    root: Path,
) -> Stack:
    """Build one stack handle.

    Args:
        repo_root: The checkout the worker child runs from.
        database: The pipeline database.
        store: The object store client.
        queue: The shim the queue is flushed through.
        root: The one directory the child may write into.

    Returns:
        The stack handle.

    """
    return Stack(
        repo_root=repo_root,
        database=database,
        store=store,
        queue=queue,
        monkeypatch_root=root,
    )


@pytest.fixture(scope="module")
def stack_session(
    repo_root: Path,
    database: Database[dict[str, object]],
    object_store: ObjectStore,
    queue: QueueShim,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Stack]:
    """Yield the module's stack, emptied once before the journey.

    Args:
        repo_root: The checkout the worker child runs from.
        database: The pipeline database.
        object_store: The object store client.
        queue: The shim the queue is flushed through.
        tmp_path_factory: The module's scratch directory factory.

    Yields:
        The stack the module's journey runs against.

    """
    stack = _stack(repo_root, database, object_store, queue, tmp_path_factory.mktemp("journey"))
    reset_stack(stack)
    yield stack


@pytest.fixture(scope="module")
def primary_journey(stack_session: Stack, credentials: dict[str, str]) -> JourneyObservation:
    """Run one journey for the module and return the frozen observation.

    Args:
        stack_session: The module-scoped stack.
        credentials: The resolved compose credentials.

    Returns:
        What the journey left behind, ready for the specs to assert on.

    """
    return run_journey(
        stack_session,
        credentials=credentials,
        identities=mint_identities(),
        secrets=(secrets.token_hex(32),),
    )


@pytest.fixture
def stack(
    repo_root: Path,
    database: Database[dict[str, object]],
    object_store: ObjectStore,
    queue: QueueShim,
    tmp_path: Path,
) -> Iterator[Stack]:
    """Yield the stack's handles on an emptied database, queue and store.

    Args:
        repo_root: The checkout the worker child runs from.
        database: The pipeline database.
        object_store: The object store client.
        queue: The shim the queue is flushed through.
        tmp_path: The one directory the child may write into.

    Yields:
        The stack, emptied before and after the spec.

    """
    stack = _stack(repo_root, database, object_store, queue, tmp_path)
    reset_stack(stack)
    try:
        yield stack
    finally:
        reset_stack(stack)
