"""The compose-backed fixtures the integration layer runs against.

Contract: `docs/CONVENTIONS.md` §3 — a real `mongod` replica set, real Redis and a
real MinIO/S3-compatible store; every test is isolated; no test touches a mock of
the service under test.

Each fixture skips, naming `docker compose up -d`, when the stack is not up, so a
developer without docker sees one actionable reason instead of six failures. The
credentials come from :func:`fixtures.services.resolve_credentials`, which reads
the `.env` text docker compose reads: CI seeds that file with
`cp .env.example .env` and exports nothing, so reading `os.environ` alone would
skip the queue and storage rows in the one job that has the stack up.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

import boto3
import pytest
from botocore.exceptions import ClientError
from fixtures.services import (
    replica_set_uri,
    require_compose,
    require_credentials,
    resolve_credentials,
    truncate_all,
)
from pymongo import MongoClient

if TYPE_CHECKING:
    from collections.abc import Iterator

    from botocore.client import BaseClient
    from pymongo.database import Database

#: The four long-running services the integration layer talks to.
COMPOSE_SERVICES = ("mongo", "redis", "redis-http", "minio")

#: The three credentials the compose stack refuses to start without.
COMPOSE_VARIABLES = ("MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD", "UPSTASH_REDIS_REST_TOKEN")

#: The Upstash-compatible REST shim of docker-compose.yml.
QUEUE_REST_URL = "http://127.0.0.1:8079"

#: The S3-compatible store of docker-compose.yml and the two buckets the worker
#: writes to, originals first.
STORAGE_ENDPOINT = "http://127.0.0.1:9000"
STORAGE_REGION = "us-east-1"
STORAGE_BUCKETS = ("originals", "thumbnails")

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: The credential source docker compose itself reads; CI seeds it from the template.
DOTENV = Path(__file__).resolve().parents[2] / ".env"

#: A probe or a connection must never hang a 20-minute job.
_DOCKER_TIMEOUT_SECONDS = 60
_MONGO_TIMEOUT_MS = 5000


def _compose_ps() -> str | None:
    """Return the services `docker compose ps` reports, or ``None`` without docker.

    Returns:
        One JSON object per line, or ``None`` when docker is unavailable or the
        command failed.

    """
    executable = shutil.which("docker")

    if executable is None:
        return None

    command = [executable, "compose", "ps", "--format", "json"]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_DOCKER_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    return result.stdout if result.returncode == 0 else None


@pytest.fixture(scope="session", autouse=True)
def compose_services() -> None:
    """Skip the integration layer unless every compose service is running.

    Autouse so the gate runs before any client is built, and only inside this
    directory: no unit test pays for the docker probe.

    Returns:
        Nothing; the fixture only gates the service fixtures behind the stack.

    """
    require_compose(COMPOSE_SERVICES, ps_output=_compose_ps())


@pytest.fixture(scope="session")
def credentials() -> dict[str, str]:
    """Resolve the stack's credentials from `.env`, with a real export winning.

    Returns:
        The resolved name -> value mapping, after the missing-credential skip.

    """
    dotenv_text = DOTENV.read_text(encoding="utf-8") if DOTENV.is_file() else ""
    environ = dict(os.environ)
    resolved = resolve_credentials(environ, dotenv_text)
    require_credentials(COMPOSE_VARIABLES, resolved)

    return resolved


@pytest.fixture(scope="session")
def mongo_client() -> Iterator[MongoClient[dict[str, object]]]:
    """Open the session client against the initiated replica set.

    Yields:
        The client, closed when the session ends.

    """
    client: MongoClient[dict[str, object]] = MongoClient(
        replica_set_uri(),
        serverSelectionTimeoutMS=_MONGO_TIMEOUT_MS,
    )

    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def mongo_database(
    mongo_client: MongoClient[dict[str, object]],
) -> Iterator[Database[dict[str, object]]]:
    """Yield the pipeline database, emptied before and after the test.

    Args:
        mongo_client: The session client.

    Yields:
        The database handle the test writes to. Collections are truncated with
        `delete_many({})`, never dropped, so indexes survive between tests.

    """
    database = mongo_client[MONGO_DATABASE]

    truncate_all(database)

    try:
        yield database
    finally:
        truncate_all(database)


@pytest.fixture(scope="session")
def queue_rest_url() -> str:
    """Return the REST endpoint of the Upstash-compatible shim.

    Returns:
        The shim's base URL.

    """
    return QUEUE_REST_URL


@pytest.fixture(scope="session")
def queue_rest_token(credentials: dict[str, str]) -> str:
    """Return the bearer token the shim was started with.

    Args:
        credentials: The resolved compose credentials.

    Returns:
        The value of `UPSTASH_REDIS_REST_TOKEN`, which is also the shim's token.

    """
    return credentials["UPSTASH_REDIS_REST_TOKEN"]


@pytest.fixture(scope="session")
def s3_client(credentials: dict[str, str]) -> BaseClient:
    """Open the S3 client and provision the two buckets the worker writes to.

    Args:
        credentials: The resolved compose credentials, the same values compose
            started the store with.

    Returns:
        The client of the S3-compatible store.

    """
    client = cast(
        "BaseClient",
        boto3.client(
            "s3",
            endpoint_url=STORAGE_ENDPOINT,
            region_name=STORAGE_REGION,
            aws_access_key_id=credentials["MINIO_ROOT_USER"],
            aws_secret_access_key=credentials["MINIO_ROOT_PASSWORD"],
        ),
    )

    for bucket in STORAGE_BUCKETS:
        try:
            client.head_bucket(Bucket=bucket)
        except ClientError:
            client.create_bucket(Bucket=bucket)

    return client


@pytest.fixture(scope="session")
def storage_buckets() -> tuple[str, str]:
    """Return the bucket names the worker writes to, originals first.

    Returns:
        The two bucket names `s3_client` provisions.

    """
    return STORAGE_BUCKETS
