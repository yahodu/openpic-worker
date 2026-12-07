"""I1 — the local backing-service stack must resolve from one command.

Contract: docs/CONVENTIONS.md §3 (integration tests run against a real mongod
replica set, real Redis and real MinIO) and §9 (the container is non-root, with a
read-only root filesystem and exactly two writable mounts).

``docker compose config`` resolves and validates the file without starting a
container, so this layer stays fast, hermetic and daemon-free.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, cast

import pytest
from fixtures.entry_point_modes import entry_point_mode_flags
from fixtures.runbook_docs import OPERATIONS_RUNBOOK, healthcheck_paragraphs, read_document

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

#: The two forms `docker compose config` resolves a healthcheck ``test`` to: an
#: exec-form argv behind ``CMD``, or one shell string behind ``CMD-SHELL``.
_CMD = "CMD"
_CMD_SHELL = "CMD-SHELL"

#: The argv that starts the shipped entry point with no mode argument, in the
#: order the image spells it. A healthcheck that stops here serves until SIGTERM.
_ENTRY_POINT = ("python", "-m", "openpic_worker")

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


def _healthcheck_argv(healthcheck: Mapping[str, object]) -> tuple[str, ...]:
    """Return the argv a resolved healthcheck ``test`` runs.

    ``docker compose config`` normalises both spellings into a list with a form
    marker: ``["CMD", "python", …]`` for the list form and
    ``["CMD-SHELL", "python -m …"]`` for the string form. The pins judge the
    command the container runs, so the marker is dropped and a shell string is
    split — a probe written either way must be read the same way.

    Args:
        healthcheck: One resolved healthcheck definition.

    Returns:
        The tokens of the command, without the compose form marker.

    """
    command = healthcheck.get("test")

    assert command, "the worker healthcheck must declare a test command"
    if isinstance(command, str):
        return tuple(shlex.split(command))
    assert isinstance(command, (list, tuple)), (
        f"a resolved healthcheck test command is a string or a list, got {command!r}"
    )
    form, *rest = (str(token) for token in command)

    assert form in {_CMD, _CMD_SHELL}, f"unexpected healthcheck form marker: {form!r}"
    if form != _CMD_SHELL:
        return (form, *rest)
    assert len(rest) == 1, f"a CMD-SHELL healthcheck carries one script, got {rest!r}"
    return tuple(shlex.split(rest[0]))


def _entry_point_offset(argv: tuple[str, ...]) -> int | None:
    """Return the index just past ``python -m openpic_worker``, or ``None``.

    Args:
        argv: The healthcheck command's tokens.

    Returns:
        The index of the first token after the entry point invocation, or
        ``None`` when the command does not start the entry point at all.

    """
    width = len(_ENTRY_POINT)

    for offset in range(len(argv) - width + 1):
        if argv[offset : offset + width] == _ENTRY_POINT:
            return offset + width
    return None


def test_the_worker_service_declares_a_healthcheck(repo_root: Path) -> None:
    """Every service in the stack reports its own health, including the worker.

    The worker's probe must be a cheap mode of the entry point, not the serving
    invocation. ``python -m openpic_worker`` boots the worker and serves until
    ``SIGTERM``: Docker kills the probe at its 10 s timeout, so the container can
    never report healthy, and every probe boots a second worker that loads the
    model set and may claim an item before it dies. The mode the probe passes must
    be one ``src/openpic_worker/__main__.py`` implements, so a flag invented in
    the compose file cannot stand in for a mode the worker does not have — and
    it must be the mode the runbook tells an operator to run, so the two
    artefacts that name the probe cannot drift apart while both pins stay green.
    """
    services = _services(_compose_config(repo_root))
    worker = _service(services, _built_service_name(services))
    healthcheck = worker.get("healthcheck")

    assert isinstance(healthcheck, Mapping), "the worker service must declare a healthcheck"
    assert healthcheck.get("test"), "the worker healthcheck must declare a test command"

    argv = _healthcheck_argv(healthcheck)
    offset = _entry_point_offset(argv)
    implemented = entry_point_mode_flags(repo_root)

    assert offset is not None, (
        "the worker healthcheck must start the shipped entry point as "
        f"`{' '.join(_ENTRY_POINT)}`, got {list(argv)}"
    )
    mode_arguments = argv[offset:]

    assert mode_arguments, (
        "the worker healthcheck must not run the bare serving entry point: "
        f"`{' '.join(argv)}` boots the worker and serves until SIGTERM, so Docker kills "
        "the probe at its timeout, the container never reports healthy, and every probe "
        "boots a second worker that may claim an item; pass one of the modes the entry "
        f"point implements ({list(implemented)})"
    )
    assert any(argument in implemented for argument in mode_arguments), (
        "the worker healthcheck must pass a mode flag src/openpic_worker/__main__.py "
        f"implements ({list(implemented)}); the command reads {list(argv)}, so none of "
        f"{mode_arguments} selects a mode and the probe runs the serving entry point"
    )

    invented = [
        argument
        for argument in mode_arguments
        if argument.startswith("--") and argument not in implemented
    ]

    assert invented == [], (
        "the worker healthcheck passes flags src/openpic_worker/__main__.py does not "
        f"implement: {invented}; the implemented modes are {list(implemented)}"
    )

    # Two artefacts name the probe: the compose healthcheck that runs and the
    # runbook sentence that tells an operator how to reproduce it. Each pin on
    # its own only requires *an* implemented mode, so the two can drift apart
    # while both stay green — the runbook then documents a command the probe
    # does not run. This is the one place that resolves the composed argv, so
    # the comparison lives here and reads the runbook from disk.
    runbook = read_document(repo_root, OPERATIONS_RUNBOOK)
    sentences = healthcheck_paragraphs(runbook)
    documented = [flag for flag in implemented if any(flag in block for block in sentences)]
    probed = sorted({argument for argument in mode_arguments if argument in implemented})

    assert documented == probed, (
        f"{OPERATIONS_RUNBOOK} and the compose healthcheck must name the same entry "
        f"point mode. The runbook's healthcheck sentences name {documented} and the "
        f"compose probe passes {probed} (`{' '.join(argv)}`), so the command an "
        "operator is told to run is not the command the probe runs"
    )
