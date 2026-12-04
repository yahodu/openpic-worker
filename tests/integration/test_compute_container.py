"""I2 — the container the plan describes is the compose worker service.

Contract: `docs/CONVENTIONS.md` §9 (the container runs as a non-root uid, with a
read-only root filesystem and exactly two writable mounts: the bounded spool and the
model cache) and §3 (``docker compose config`` resolves and validates the file
without starting a container, so this layer stays fast and daemon-free).

The spec compares the **resolved** compose document with the **resolved** plan, so
the two cannot drift: a mount path, a uid or a writable root changed in either place
reddens here. The plan is the single source the adapters render, so the compose
service is a local provider's container.

The run-time arm — starting the container and reaching the heartbeat — is **not**
delivered by this card: ``python -m openpic_worker`` validates its environment and
exits, and the heartbeat starts with the claim loop (OP-173). Pinning it here would
be a spec that cannot go green in this card; the agreement pinned below is the half
that can, and the run arm is recorded in ADR-0019 as the follow-up it is.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from openpic_worker.compute.plan import resolve_plan
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.ports.compute import CONTAINER_USER, ComputePlan

pytestmark = pytest.mark.integration

#: The compose service that runs the worker image.
WORKER_SERVICE = "worker"

#: The profile selector that also resolves a service behind ``profiles:``.
ALL_PROFILES = "*"

#: The service's mount target is a container path.
MOUNT_PATH = re.compile(r"^/")

#: A compose duration in seconds, the only unit the file uses.
DURATION_SECONDS = re.compile(r"^(?P<seconds>\d+)s$")

#: The resolved compose document is produced in well under this.
COMPOSE_TIMEOUT_SECONDS = 120


def _resolve_compose(repo_root: Path) -> Mapping[str, object]:
    """Resolve ``docker-compose.yml`` into its normalised JSON document.

    Args:
        repo_root: Repository root that holds the compose file.

    Returns:
        The resolved compose document.

    Raises:
        AssertionError: When docker is unavailable or the file does not resolve.

    """
    docker = shutil.which("docker")
    compose_file = repo_root / "docker-compose.yml"

    assert compose_file.is_file(), f"docker-compose.yml must exist in {repo_root}"
    assert docker is not None, "docker must be installed to resolve the compose file"
    result = subprocess.run(
        [docker, "compose", "--profile", ALL_PROFILES, "config", "--format", "json"],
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


def _worker_service(document: Mapping[str, object]) -> Mapping[str, object]:
    """Return the resolved worker service definition.

    Args:
        document: The resolved compose document.

    Returns:
        The worker service definition.

    Raises:
        AssertionError: When the file declares no worker service.

    """
    services = document.get("services")

    assert isinstance(services, Mapping), "docker-compose.yml must declare services"
    assert WORKER_SERVICE in services, (
        f"docker-compose.yml must declare the {WORKER_SERVICE!r} service"
    )
    definition = services[WORKER_SERVICE]

    assert isinstance(definition, Mapping), f"the {WORKER_SERVICE!r} service must be a mapping"
    return cast("Mapping[str, object]", definition)


def _mount_targets(definition: Mapping[str, object]) -> set[str]:
    """Return the container paths the service mounts.

    Args:
        definition: The resolved worker service.

    Returns:
        The mount targets.

    """
    volumes = definition.get("volumes")
    if volumes is None:
        return set()

    assert isinstance(volumes, list), f"a resolved volumes block must be a list, got {volumes!r}"
    targets: set[str] = set()
    for volume in volumes:
        assert isinstance(volume, Mapping), (
            f"each resolved volume must be a mapping, got {volume!r}"
        )
        target = volume.get("target")

        assert isinstance(target, str) and MOUNT_PATH.match(target) is not None, (
            f"a volume must mount at an absolute container path, got {target!r}"
        )
        targets.add(target)
    return targets


def _compose_seconds(value: object) -> int:
    """Return a compose duration as whole seconds.

    Args:
        value: The resolved value, e.g. ``"30s"``.

    Returns:
        The duration in seconds.

    Raises:
        AssertionError: When the value is not a duration this spec can read.

    """
    assert isinstance(value, str), f"a compose duration must be a string, got {value!r}"
    match = DURATION_SECONDS.fullmatch(value)

    assert match is not None, f"the compose duration must be whole seconds, got {value!r}"
    return int(cast("str", match.group("seconds")))


@pytest.fixture()
def settings(worker_environment: dict[str, str]) -> Settings:
    """Return the settings the local plan is resolved from.

    Args:
        worker_environment: The shared complete environment.

    Returns:
        The validated settings.

    """
    return load_settings({**worker_environment, "COMPUTE_PROVIDER": "local"})


@pytest.fixture()
def plan(settings: Settings) -> ComputePlan:
    """Return the local provider's plan, the one the compose service renders.

    Args:
        settings: The settings.

    Returns:
        The plan.

    """
    return resolve_plan(settings, "local")


def test_the_compose_worker_service_matches_the_plan(repo_root: Path, plan: ComputePlan) -> None:
    """The service runs as the plan's uid, read-only, on the plan's two mounts."""
    definition = _worker_service(_resolve_compose(repo_root))

    assert definition.get("read_only") is True, (
        "the worker container must keep a read-only root filesystem (conventions §9)"
    )
    assert definition.get("user") == CONTAINER_USER == plan.user, (
        "the container uid and the plan uid must be the same non-root user, got "
        f"{definition.get('user')!r} and {plan.user!r}"
    )
    assert _mount_targets(definition) == {str(mount.path) for mount in plan.mounts}, (
        "the compose mounts must be exactly the plan's mounts, got "
        f"{sorted(_mount_targets(definition))} and {[str(m.path) for m in plan.mounts]}"
    )


def test_the_compose_worker_service_builds_the_worker_image(
    repo_root: Path, plan: ComputePlan
) -> None:
    """The service is the same worker the plan deploys, built from this checkout."""
    definition = _worker_service(_resolve_compose(repo_root))
    build = definition.get("build")

    assert isinstance(build, Mapping), (
        f"the worker service must build from this checkout, got {build!r}"
    )
    assert Path(cast("str", build.get("context"))).resolve() == repo_root.resolve(), (
        "the build context must be the repository the plan describes"
    )
    image_project = plan.image.rsplit("/", 1)[-1].split(":", 1)[0]
    compose_project = _resolve_compose(repo_root).get("name")

    assert image_project == "openpic-worker", (
        f"the plan must deploy this repository's image, got {plan.image!r}"
    )
    assert compose_project in {None, image_project}, (
        f"the compose project name and the image project must agree, got {compose_project!r}"
    )


def test_the_compose_shutdown_budget_covers_the_worker_drain(
    repo_root: Path, settings: Settings
) -> None:
    """The local runtime waits at least as long as the worker needs to drain."""
    definition = _worker_service(_resolve_compose(repo_root))

    assert (
        _compose_seconds(definition.get("stop_grace_period")) >= settings.shutdown_grace_seconds
    ), (
        "a stop grace shorter than the worker's drain kills the batch it is flushing, "
        f"got {definition.get('stop_grace_period')!r} against "
        f"{settings.shutdown_grace_seconds}s"
    )


#: Every provider whose plan must describe the same hardened container.
PROVIDERS = ("local", "modal", "vastai")


def test_every_provider_renders_the_one_hardened_container(
    repo_root: Path, settings: Settings
) -> None:
    """U-I1 — a second provider deploys the same uid, root filesystem and mounts.

    The compose service is the local provider's container, so comparing *every*
    provider's plan with it is what makes "the swap touches nothing else" measurable:
    a Vast.ai plan that ran as root, wrote its root filesystem or mounted a third
    path reddens here, in the layer that owns the container contract.
    """
    definition = _worker_service(_resolve_compose(repo_root))
    mounts = _mount_targets(definition)

    for provider_name in PROVIDERS:
        plan = resolve_plan(settings, provider_name)

        assert plan.user == definition.get("user") == CONTAINER_USER, (
            f"{provider_name}: the container uid and the plan uid must be one non-root "
            f"user, got {definition.get('user')!r} and {plan.user!r}"
        )
        assert plan.root_filesystem_read_only is True, (
            f"{provider_name}: the root filesystem must stay read-only (conventions §9)"
        )
        assert definition.get("read_only") is True
        assert {str(mount.path) for mount in plan.mounts} == mounts, (
            f"{provider_name}: the plan's mounts must be the container's two writable "
            f"paths, got {[str(mount.path) for mount in plan.mounts]} and {sorted(mounts)}"
        )


def test_every_provider_grace_admits_at_least_one_heartbeat(settings: Settings) -> None:
    """U-I1 — the provider does not kill the task before it can report in once.

    The heartbeat is what tells the control plane the worker is alive; a grace budget
    shorter than one heartbeat interval lets a scheduled provider kill a healthy
    instance that had no chance to say so.
    """
    for provider_name in PROVIDERS:
        plan = resolve_plan(settings, provider_name)

        assert plan.grace_seconds >= settings.heartbeat_seconds, (
            f"{provider_name}: a grace of {plan.grace_seconds}s cannot cover the "
            f"{settings.heartbeat_seconds}s heartbeat interval"
        )
