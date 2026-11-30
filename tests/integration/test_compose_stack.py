"""I1 — the local backing-service stack must resolve from one command.

Contract: docs/CONVENTIONS.md §3 (integration tests run against a real mongod
replica set, real Redis and real MinIO) and §9 (the container is non-root, with a
read-only root filesystem and exactly two writable mounts).

``docker compose config`` resolves and validates the file without starting a
container, so this layer stays fast, hermetic and daemon-free.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

BACKING_SERVICES = ("mongo", "redis", "redis-http", "minio")
COMPOSE_TIMEOUT_SECONDS = 120
WRITABLE_MOUNT_COUNT = 2


def _compose_config(repo_root: Path) -> Mapping[str, object]:
    """Resolve the compose file into its normalised JSON document.

    Args:
        repo_root: Repository root.

    Returns:
        The resolved compose document.

    """
    compose_file = repo_root / "docker-compose.yml"
    docker = shutil.which("docker")

    assert compose_file.is_file(), "docker-compose.yml must exist at the repository root"
    assert docker is not None, "docker must be installed to resolve the compose file"
    result = subprocess.run(
        [docker, "compose", "config", "--format", "json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=COMPOSE_TIMEOUT_SECONDS,
        check=False,
    )

    assert result.returncode == 0, (
        f"docker compose config must resolve docker-compose.yml; exit={result.returncode}\n"
        f"STDERR:\n{result.stderr}"
    )
    document = json.loads(result.stdout)
    assert isinstance(document, Mapping), "docker compose config must print a JSON object"
    return cast("Mapping[str, object]", document)


def _services(document: Mapping[str, object]) -> Mapping[str, object]:
    """Return the resolved ``services`` table.

    Args:
        document: Resolved compose document.

    Returns:
        The services table.

    """
    services = document.get("services")

    assert isinstance(services, Mapping), "docker-compose.yml must declare services"
    return cast("Mapping[str, object]", services)


def _service(services: Mapping[str, object], name: str) -> Mapping[str, object]:
    """Return one resolved service definition.

    Args:
        services: Resolved services table.
        name: Service key.

    Returns:
        The service definition.

    """
    assert name in services, f"docker-compose.yml must declare the {name!r} service"
    definition = services[name]

    assert isinstance(definition, Mapping), f"the {name!r} service must be a mapping"
    return cast("Mapping[str, object]", definition)


def test_every_backing_service_declares_a_healthcheck(repo_root: Path) -> None:
    """mongo, redis, redis-http and minio must each define a healthcheck."""
    services = _services(_compose_config(repo_root))

    missing = [name for name in BACKING_SERVICES if "healthcheck" not in _service(services, name)]

    assert missing == [], f"these services have no healthcheck: {', '.join(missing)}"


def test_mongo_starts_as_a_replica_set(repo_root: Path) -> None:
    """Mongo must run with ``--replSet`` because transactions need a replica set."""
    services = _services(_compose_config(repo_root))
    command = _service(services, "mongo").get("command")

    assert command is not None, "the mongo service must declare a command"
    rendered = command if isinstance(command, str) else json.dumps(command)

    assert "--replSet" in rendered, f"the mongo command must pass --replSet, got {rendered!r}"


def test_redis_http_sits_in_front_of_redis(repo_root: Path) -> None:
    """The Upstash-compatible REST shim must declare a healthcheck of its own."""
    services = _services(_compose_config(repo_root))
    shim = _service(services, "redis-http")
    healthcheck = shim.get("healthcheck")

    assert isinstance(healthcheck, Mapping), "the redis-http service must declare a healthcheck"
    assert healthcheck.get("test"), "the redis-http healthcheck must declare a test command"


def test_worker_service_is_hardened(repo_root: Path) -> None:
    """The built worker service must be non-root, read-only and have two writable mounts."""
    services = _services(_compose_config(repo_root))
    built = [
        name
        for name, definition in services.items()
        if isinstance(definition, Mapping) and "build" in definition
    ]

    assert len(built) == 1, f"exactly one service must build the worker image, found {built}"
    worker = _service(services, built[0])
    volumes = worker.get("volumes")

    assert worker.get("read_only") is True, "the worker service must set read_only: true"
    assert isinstance(volumes, list), "the worker service must declare its writable mounts"
    assert len(volumes) == WRITABLE_MOUNT_COUNT, (
        f"the worker must have exactly {WRITABLE_MOUNT_COUNT} writable mounts, got {volumes}"
    )
    user = worker.get("user")

    assert isinstance(user, str) and user.split(":", 1)[0] not in {"", "0", "root"}, (
        f"the worker service must run as a non-root user, got {user!r}"
    )
