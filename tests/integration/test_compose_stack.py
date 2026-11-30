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
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

BACKING_SERVICES = ("mongo", "redis", "redis-http", "minio")
COMPOSE_TIMEOUT_SECONDS = 120
WRITABLE_MOUNT_COUNT = 2
# §9 names the two writable mounts, not just their number: the bounded spool and
# the model cache. A count alone cannot tell them apart, so the pins below read
# each resolved mount's container path. Neither directory has a `Settings` field
# yet (OP-154 owns configuration), so the spool is matched by the basename the
# contract names and the model cache by the accepted spellings listed below.
# When a `Settings` field for either path lands, replace the literal here with
# that field's value: the pin must follow the implementation's single source of
# truth rather than guess a second one.
SPOOL_TARGET_BASENAME = "spool"
# Accepted model-cache directory names. Only `model-cache` is documented: the
# `Dockerfile` and `docker-compose.yml` both spell the directory that way.
# `model_cache` and the Hugging Face hub layout's `models` are accepted here
# deliberately, so a later rename to either does not silently disable the pin;
# those two spellings are this test's choice, not a contract sentence. A bare
# `cache`, `scratch` or `tmp` is rejected on purpose — §9 names a *model* cache.
# A new spelling must be added here deliberately, with the reason it is accepted.
MODEL_CACHE_TARGET_BASENAMES = frozenset({"models", "model-cache", "model_cache"})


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


def _built_service_name(services: Mapping[str, object]) -> str:
    """Return the name of the single service that builds the worker image.

    Args:
        services: Resolved services table.

    Returns:
        The service key that declares ``build``.

    """
    built = [
        name
        for name, definition in services.items()
        if isinstance(definition, Mapping) and "build" in definition
    ]

    assert len(built) == 1, f"exactly one service must build the worker image, found {built}"
    return built[0]


def _mount_targets(services: Mapping[str, object]) -> list[str]:
    """Return the container path of every mount the worker service declares.

    Args:
        services: Resolved services table.

    Returns:
        One absolute container path per declared volume, in declaration order.

    """
    volumes = _service(services, _built_service_name(services)).get("volumes")

    assert isinstance(volumes, list), "the worker service must declare its writable mounts"
    targets: list[str] = []
    for volume in volumes:
        assert isinstance(volume, Mapping), f"each worker volume must be a mapping, got {volume!r}"
        target = volume.get("target")

        assert isinstance(target, str) and target.startswith("/"), (
            f"each worker volume must resolve to an absolute container path, got {target!r}"
        )
        targets.append(target)

    return targets


def _worker_volumes(services: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Return every volume the built worker service resolves to.

    Args:
        services: Resolved services table.

    Returns:
        One mapping per declared volume, in declaration order.

    """
    volumes = _service(services, _built_service_name(services)).get("volumes")

    assert isinstance(volumes, list), "the worker service must declare its writable mounts"
    resolved: list[Mapping[str, object]] = []
    for volume in volumes:
        assert isinstance(volume, Mapping), f"each worker volume must be a mapping, got {volume!r}"
        resolved.append(cast("Mapping[str, object]", volume))

    return resolved


def _mount_sources(services: Mapping[str, object]) -> list[str]:
    """Return the backing source of every mount the worker service declares.

    A named volume resolves to its name and a bind mount to its host path, so
    both shapes are compared the same way.

    Args:
        services: Resolved services table.

    Returns:
        One source per declared volume, in declaration order.

    """
    sources: list[str] = []
    for volume in _worker_volumes(services):
        source = volume.get("source")

        assert isinstance(source, str) and source != "", (
            f"each worker volume must resolve to a source, got {source!r}"
        )
        sources.append(source)

    return sources


def test_worker_mount_sources_are_distinct(repo_root: Path) -> None:
    """The worker must mount two different sources, not one source twice.

    A distinct-target pin cannot see one named volume mounted at two container
    paths: the container then holds a single writable dataset and no second
    one, which is the "two spool mounts" hazard conventions §9 forbids.
    """
    services = _services(_compose_config(repo_root))
    sources = _mount_sources(services)

    assert len(set(sources)) == len(sources), f"the worker mounts the same source twice: {sources}"


def test_worker_mounts_are_writable(repo_root: Path) -> None:
    """Every worker mount must be writable, not merely declared.

    A ``:ro`` mount resolves with ``read_only: true``: the mount count would
    still read two while the container could write to one directory only, which
    is what conventions §9's "exactly two writable mounts" rules out.
    """
    services = _services(_compose_config(repo_root))
    read_only_targets = [
        volume.get("target")
        for volume in _worker_volumes(services)
        if volume.get("read_only") is True
    ]

    assert read_only_targets == [], (
        f"every worker mount must be writable (§9), these are read-only: {read_only_targets}"
    )


def test_worker_mount_paths_are_distinct(repo_root: Path) -> None:
    """The worker must not mount the same container path twice.

    Two entries for one target would collapse into one mount at run time, so the
    count of two would overstate what the container can write.
    """
    services = _services(_compose_config(repo_root))
    targets = _mount_targets(services)

    assert len(set(targets)) == len(targets), (
        f"the worker mounts the same container path twice: {targets}"
    )


def test_worker_writable_mounts_include_the_spool(repo_root: Path) -> None:
    """Exactly one writable mount must be the spool named by conventions §9."""
    services = _services(_compose_config(repo_root))
    targets = _mount_targets(services)
    spool_targets = [
        target for target in targets if PurePosixPath(target).name == SPOOL_TARGET_BASENAME
    ]

    assert len(spool_targets) == 1, (
        f"exactly one worker mount must be the spool directory "
        f"({SPOOL_TARGET_BASENAME!r}), got targets {targets}"
    )


def test_worker_writable_mounts_include_the_model_cache(repo_root: Path) -> None:
    """Exactly one writable mount must be the model cache, not a second spool.

    Accepted directory names are the spellings listed in
    ``MODEL_CACHE_TARGET_BASENAMES``: the documented ``model-cache`` spelling
    plus ``model_cache`` and the Hub layout's ``models``, which this spec
    accepts deliberately; anything else (a scratch directory, a second spool
    target) makes conventions §9's sentence false.
    """
    services = _services(_compose_config(repo_root))
    targets = _mount_targets(services)
    model_cache_targets = [
        target for target in targets if PurePosixPath(target).name in MODEL_CACHE_TARGET_BASENAMES
    ]

    assert len(model_cache_targets) == 1, (
        f"exactly one worker mount must be the model cache "
        f"({', '.join(sorted(MODEL_CACHE_TARGET_BASENAMES))}), got targets {targets}"
    )


def test_the_worker_service_runs_the_entry_point(repo_root: Path) -> None:
    """The worker service must run one replica now that the entry point exists.

    ``deploy.replicas: 0`` parked the image while ``openpic_worker.__main__`` did
    not exist. OP-154 ships it, so the service must start: a stack that builds the
    worker and never runs it cannot be the fail-fast boot the card describes.
    """
    services = _services(_compose_config(repo_root))
    worker = _service(services, _built_service_name(services))
    deploy = worker.get("deploy")

    assert isinstance(deploy, Mapping), "the worker service must declare deploy settings"
    assert deploy.get("replicas") == 1, (
        "the worker service must run exactly one replica once the entry point "
        f"exists, got {deploy.get('replicas')!r}"
    )


def test_the_worker_service_declares_a_healthcheck(repo_root: Path) -> None:
    """Every service in the stack reports its own health, including the worker."""
    services = _services(_compose_config(repo_root))
    worker = _service(services, _built_service_name(services))
    healthcheck = worker.get("healthcheck")

    assert isinstance(healthcheck, Mapping), "the worker service must declare a healthcheck"
    assert healthcheck.get("test"), "the worker healthcheck must declare a test command"
