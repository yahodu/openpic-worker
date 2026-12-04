"""The build and the plan are reproducible, and a mount collision is a boot error.

Contract: `docs/CONVENTIONS.md` §9 ("`uv.lock` is committed and CI runs `uv sync
--frozen`"; exactly two writable mounts, the bounded spool and the model cache),
§8 ("a deployment names an immutable release") and `docs/adr/ADR-0021` (the compute
swap conformance suite and the Vast.ai adapter).

Three properties, each one a different way a second provider could quietly change
what is deployed:

* **the image build is reproducible** — both bases are pinned by digest, every
  dependency sync is frozen, and no mutable tag such as ``latest`` is shipped. The
  guard is calibrated by a planted Dockerfile, so it cannot pass by reporting
  everything or nothing.
* **the plan is a digest** — one configuration yields one digest, and moving one
  filed yields another, which is what lets a reviewer compare two deployments
  without diffing the whole JSON by eye.
* **the two mounts cannot nest** — a model cache inside the spool (or the reverse)
  is silent corruption at runtime and must be a validation error at boot.

The digest is the new behaviour here; the build rows are a characterization pin over
an artefact that already complies, and each one names the mutation that reddens it.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
from openpic_worker.compute.digest import plan_digest
from openpic_worker.compute.plan import resolve_plan
from openpic_worker.config.errors import ConfigError
from openpic_worker.config.settings import load_settings
from openpic_worker.ports.compute import CONTAINER_USER, ENTRYPOINT, ComputeMount, ComputePlan
from pydantic import ValidationError

pytestmark = pytest.mark.unit

#: Every provider the plan is resolved for.
PROVIDERS = ("local", "modal", "vastai")

#: The image repository the CD workflow publishes to.
IMAGE_REPOSITORY = "ghcr.io/yahodu/openpic-worker"

#: The two mount paths a plan carries, in plan order.
MODEL_CACHE_PATH = Path("/var/lib/openpic/model-cache")
SPOOL_PATH = Path("/var/lib/openpic/spool")

#: A ``FROM`` instruction, with the reference it names.
BASE_IMAGE = re.compile(r"^FROM\s+(?P<reference>\S+)", re.IGNORECASE)

#: An immutable reference: a digest under the ``sha256`` algorithm.
DIGEST_PINNED = re.compile(r"@sha256:[0-9a-f]{64}\b")

#: A mutable floating tag, which no deployment may name.
MUTABLE_TAG = ":latest"

#: The sync that installs the locked dependencies.
SYNC_COMMAND = "uv sync"

#: The flag that makes the sync use the committed lock without resolving.
FROZEN_FLAG = "--frozen"

#: A digest-shaped literal for the planted rows, so no real digest is committed.
PLANTED_DIGEST = "a" * 64


def image_build_violations(text: str, *, module: str = "Dockerfile") -> list[str]:
    """Report every way a Dockerfile could deploy something irreproducible.

    Args:
        text: The Dockerfile's contents.
        module: The label used in the message, so a probe and the real file read alike.

    Returns:
        One message per violation, ordered by line.

    """
    violations: list[tuple[int, str]] = []
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        base = BASE_IMAGE.match(line)
        if base is not None:
            reference = base.group("reference")
            if MUTABLE_TAG in reference:
                violations.append((lineno, f"the base image {reference!r} names a mutable tag"))
            if DIGEST_PINNED.search(reference) is None:
                violations.append((lineno, f"the base image {reference!r} is not pinned by digest"))
        elif SYNC_COMMAND in line and FROZEN_FLAG not in line:
            violations.append((lineno, f"the dependency sync is not frozen: {line!r}"))
    return sorted(f"{module}:{lineno} {reason}" for lineno, reason in violations)


def _plan_fields() -> dict[str, object]:
    """Return one valid set of ``ComputePlan`` constructor keyword arguments.

    Returns:
        A mapping of field name to a legal value, used as the base every refusal
        case overrides exactly one key of.

    """
    return {
        "provider": "vastai",
        "image": f"{IMAGE_REPOSITORY}:0.0.0",
        "gpu": "A10G",
        "mounts": (
            ComputeMount(path=MODEL_CACHE_PATH, read_only=False),
            ComputeMount(path=SPOOL_PATH, read_only=False),
        ),
        "secrets": ("openpic-worker-secrets",),
        "grace_seconds": 120,
        "entrypoint": ENTRYPOINT,
        "timeout_seconds": 1800,
        "retries": 2,
        "concurrency": 8,
        "function": "openpic-worker",
        "user": CONTAINER_USER,
        "root_filesystem_read_only": True,
    }


def _plan_of(mounts: tuple[ComputeMount, ...]) -> ComputePlan:
    """Build the valid plan with one replacement mounts tuple.

    Args:
        mounts: The mounts the plan must validate.

    Returns:
        The validated plan.

    """
    return ComputePlan(**{**_plan_fields(), "mounts": mounts})


class TestTheImageBuildIsReproducible:
    """U5 — the shipped image is one the digest can describe.

    A floating base tag or an unfrozen sync makes two builds of the same commit
    different machines, which defeats the point of a per-provider plan: the plan
    names one image, so the image must be one build.
    """

    def test_a_base_image_without_a_digest_is_reported(self) -> None:
        """An unpinned ``FROM`` is named, so a new base cannot slip in unpinned."""
        dockerfile = "FROM python:3.12-slim\n"

        violations = image_build_violations(dockerfile)

        assert violations == [
            "Dockerfile:1 the base image 'python:3.12-slim' is not pinned by digest"
        ], f"an unpinned base image must be reported, got {violations}"

    def test_a_mutable_tag_is_reported(self) -> None:
        """``latest`` is a moving target, so it is refused however it is spelled."""
        dockerfile = "FROM python:3.12-slim:latest\n"

        violations = image_build_violations(dockerfile)

        assert any("mutable tag" in violation for violation in violations), (
            f"a floating tag must be reported, got {violations}"
        )

    def test_an_unfrozen_sync_is_reported(self) -> None:
        """A sync that may resolve again is not the committed lock."""
        dockerfile = "FROM python@sha256:" + PLANTED_DIGEST + "\nRUN uv sync --no-dev\n"

        violations = image_build_violations(dockerfile)

        assert violations == [
            "Dockerfile:2 the dependency sync is not frozen: 'RUN uv sync --no-dev'"
        ], f"an unfrozen sync must be reported, got {violations}"

    def test_the_shipped_shape_is_accepted(self) -> None:
        """The sanctioned shape is quiet, so the guard is not reporting everything."""
        dockerfile = (
            "FROM python:3.12-slim@sha256:" + PLANTED_DIGEST + " AS runtime\n"
            "RUN uv sync --frozen --no-dev --no-install-project\n"
            "# a comment mentioning uv sync is prose, not an instruction\n"
        )

        assert image_build_violations(dockerfile) == []

    def test_the_shipped_dockerfile_builds_one_image(self, repo_root: Path) -> None:
        """Both stages are digest-pinned and every sync is frozen."""
        dockerfile = repo_root / "Dockerfile"

        assert dockerfile.is_file(), f"the image build must live at {dockerfile}"
        text = dockerfile.read_text(encoding="utf-8")

        assert image_build_violations(text) == [], (
            "the image build must be reproducible (conventions §9): both bases "
            "pinned by digest, every uv sync frozen, no mutable tag"
        )
        assert MUTABLE_TAG not in text, (
            f"the Dockerfile must not name {MUTABLE_TAG!r}, whatever the instruction"
        )
        assert text.count("FROM ") >= 2, "the build has a toolchain stage and a runtime stage"
        assert text.count(SYNC_COMMAND) >= 1, "the build must install from the committed lock"


class TestThePlanIsADigest:
    """U5 — one configuration yields one digest, and one moved field another.

    The digest is the plan's canonical JSON, so two deployments can be compared by a
    short value an operator can read out loud, and a provider that reordered or
    re-spelled the plan cannot hide behind a JSON diff.
    """

    def test_the_same_configuration_yields_the_same_digest(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Re-resolving one environment is one value, so the digest is stable."""
        settings = load_settings(worker_environment)

        first = plan_digest(resolve_plan(settings, "vastai"))
        second = plan_digest(resolve_plan(settings, "vastai"))

        assert first == second, (
            f"the plan digest must be deterministic, got {first!r} then {second!r}"
        )

    def test_the_digest_is_the_canonical_plan_json(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The digest is ``sha256`` of the model's own JSON, not a private format."""
        plan = resolve_plan(load_settings(worker_environment), "vastai")

        assert plan_digest(plan) == hashlib.sha256(plan.model_dump_json().encode()).hexdigest()

    def test_moving_one_knob_moves_the_digest(self, worker_environment: dict[str, str]) -> None:
        """A different deployment is a different digest, field for field."""
        before = plan_digest(
            resolve_plan(
                load_settings({**worker_environment, "COMPUTE_GPU_CLASS": "A10G"}), "vastai"
            )
        )
        after = plan_digest(
            resolve_plan(
                load_settings({**worker_environment, "COMPUTE_GPU_CLASS": "A100"}), "vastai"
            )
        )

        assert before != after, "a changed GPU class must change the plan digest"

    @pytest.mark.parametrize("provider", PROVIDERS)
    def test_every_provider_has_a_digest_for_the_same_configuration(
        self, worker_environment: dict[str, str], provider: str
    ) -> None:
        """The digest is a property of the plan, not of one adapter."""
        plan = resolve_plan(load_settings(worker_environment), provider)

        assert plan_digest(plan) == hashlib.sha256(plan.model_dump_json().encode()).hexdigest()


class TestTheMountsCannotCollide:
    """U8 — a nested mount pair is a boot error, never silent corruption.

    Writing the spool inside the model cache (or the reverse) makes the spool
    wipe and the cache read the same bytes; the failure appears as an unreadable
    model hours later. The plan refuses the pair, so it cannot be scheduled.
    """

    NESTED_CASES: tuple[tuple[str, Path, Path], ...] = (
        ("the-cache-inside-the-spool", Path("/var/lib/openpic/spool/models"), SPOOL_PATH),
        (
            "the-spool-inside-the-cache",
            MODEL_CACHE_PATH,
            Path("/var/lib/openpic/model-cache/spool"),
        ),
    )

    @pytest.mark.parametrize(
        ("case", "cache", "spool"),
        NESTED_CASES,
        ids=[case[0] for case in NESTED_CASES],
    )
    def test_a_nested_mount_pair_is_refused(self, case: str, cache: Path, spool: Path) -> None:
        """One mount inside the other is a validation error at the mounts field."""
        with pytest.raises(ValidationError) as error:
            _plan_of(
                (
                    ComputeMount(path=cache, read_only=False),
                    ComputeMount(path=spool, read_only=False),
                )
            )

        kinds = {(item["type"], item["loc"][:1]) for item in error.value.errors()}

        assert ("value_error", ("mounts",)) in kinds, (
            f"{case}: a nested mount pair must be refused at mounts, got {sorted(kinds)}"
        )

    def test_adjacent_mounts_are_accepted(self) -> None:
        """Two siblings are the shipped shape, so the refusal is about nesting only."""
        plan = _plan_of(
            (
                ComputeMount(path=Path("/srv/openpic/models"), read_only=False),
                ComputeMount(path=Path("/srv/openpic/spool"), read_only=False),
            )
        )

        assert tuple(mount.path for mount in plan.mounts) == (
            Path("/srv/openpic/models"),
            Path("/srv/openpic/spool"),
        )

    def test_the_boot_door_refuses_the_same_collision(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The configuration layer names both keys before a plan is ever resolved."""
        environment = {
            **worker_environment,
            "MODEL_CACHE_DIR": "/var/lib/openpic/spool/models",
        }

        with pytest.raises(ConfigError) as error:
            load_settings(environment)

        assert {"SPOOL_DIR", "MODEL_CACHE_DIR"} <= set(error.value.keys), (
            f"a colliding pair must name both keys, got {sorted(error.value.keys)}"
        )
