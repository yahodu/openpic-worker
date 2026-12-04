"""U3-U4, U6 and U9-U11 — the compute plan is a pure, validated function of the settings.

Contract: `docs/CONVENTIONS.md` §1.1 (the worker is one image on a GPU host), §7
(every knob comes from the environment; a backing service sits behind a port
selected by env), §9 (exactly two writable mounts, a read-only root filesystem, a
non-root uid, and no secret in an image layer or a log line) and §6.2/§6.4 (§`info`
is one line per lifecycle fact).

The three properties this module owns:

* **the plan model is the contract** — a ``ComputePlan`` validates its own fields,
  refuses an unknown one, and cannot describe a writable root filesystem or a
  root uid;
* **the plan is a function of the settings** — changing one configured knob moves
  one plan field and nothing else, which is what makes a provider swap a
  configuration change rather than a code change;
* **resolving a plan is offline** — it imports no vendor SDK, opens no socket and
  needs no credential, which is what lets CI assert the deployment shape.

The RED for this module is ``ModuleNotFoundError: openpic_worker.ports.compute``:
the port and the resolver do not exist yet, so these specs are the contract the
implementation is written against (conventions §2).
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from fakes.inference_engine import ProbeDevice
from fakes.modal_sdk import FakeModalSdk
from fixtures.inference_contract import memory_logger
from fixtures.log_records import logged_text, records_for
from openpic_worker import __version__
from openpic_worker.adapters.compute.get_provider import get_compute_provider
from openpic_worker.adapters.compute.local import LocalComputeProvider
from openpic_worker.adapters.compute.modal import ModalComputeProvider
from openpic_worker.compute.plan import resolve_plan
from openpic_worker.config.errors import ConfigError
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.inference import Device
from openpic_worker.inference.device import CPU_FALLBACK_EVENT, NO_DEVICE_REASON, select_device
from openpic_worker.ports.compute import (
    CONTAINER_USER,
    ENTRYPOINT,
    ComputeMount,
    ComputePlan,
    ComputeProvider,
)
from pydantic import ValidationError

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.unit

#: The provider names the compute seam is closed over (this card's U2; OP-171 adds
#: the adapter for the third).
PROVIDERS = ("local", "modal", "vastai")

#: The provider every single-provider spec resolves: the preferred runtime.
MODAL = "modal"

#: The image repository the CD workflow publishes to (``.github/workflows/cd.yml``,
#: ``IMAGE_NAME: ghcr.io/${{ github.repository }}``).
IMAGE_REPOSITORY = "ghcr.io/yahodu/openpic-worker"

#: The one ``info`` line a resolved provider writes (conventions §6.4 shape
#: ``<domain>.<subject>.<verb>``).
PROVIDER_READY_EVENT = "compute.provider.selected"

#: The two mount paths a plan may carry, in plan order: the model cache the engine
#: reads, then the bounded spool the pipeline writes.
MODEL_CACHE_PATH = Path("/var/lib/openpic/model-cache")
SPOOL_PATH = Path("/var/lib/openpic/spool")

#: A credential value that must never reach a log line, a dump or a plan.
PROVIDER_CREDENTIAL = "assigned-in-env"

#: The configured knobs that must move exactly one plan field. Each row is
#: ``(environment name, first value, second value, the plan field it owns)``.
ISOLATED_KNOBS: tuple[tuple[str, str, str, str], ...] = (
    ("COMPUTE_GPU_CLASS", "A10G", "A100", "gpu"),
    ("COMPUTE_TIMEOUT_SECONDS", "900", "3600", "timeout_seconds"),
    ("COMPUTE_RETRIES", "0", "5", "retries"),
    ("MAX_CONCURRENCY", "4", "16", "concurrency"),
)


def _settings(base: Mapping[str, str], **overrides: str) -> Settings:
    """Validate one copy of a complete environment with the given overrides.

    Args:
        base: A complete valid environment (the shared fixture).
        **overrides: Environment names to replace.

    Returns:
        The frozen settings.

    """
    return load_settings({**base, **overrides})


def _plan_fields() -> dict[str, object]:
    """Return one valid set of ``ComputePlan`` constructor keyword arguments.

    Returns:
        A mapping of field name to a legal value, used as the base every refusal
        case overrides exactly one key of.

    """
    return {
        "provider": MODAL,
        "image": f"{IMAGE_REPOSITORY}:{__version__}",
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


def _plan(**overrides: object) -> ComputePlan:
    """Build a plan from the valid base with the given field overrides.

    Args:
        **overrides: Field names to replace.

    Returns:
        The validated plan.

    """
    return ComputePlan(**{**_plan_fields(), **overrides})


#: The shapes the plan model must refuse. Each row is
#: ``(case id, field, value, the first ``loc`` element, the pydantic error type)``.
REFUSED_PLAN_CASES: tuple[tuple[str, str, object, str, str], ...] = (
    ("unknown-provider", "provider", "aws", "provider", "literal_error"),
    ("image-on-a-mutable-tag", "image", f"{IMAGE_REPOSITORY}:latest", "image", "value_error"),
    ("empty-image", "image", "", "image", "value_error"),
    ("no-gpu-class", "gpu", "", "gpu", "value_error"),
    (
        "one-mount",
        "mounts",
        (ComputeMount(path=MODEL_CACHE_PATH, read_only=False),),
        "mounts",
        "value_error",
    ),
    (
        "the-same-path-twice",
        "mounts",
        (
            ComputeMount(path=MODEL_CACHE_PATH, read_only=False),
            ComputeMount(path=MODEL_CACHE_PATH, read_only=False),
        ),
        "mounts",
        "value_error",
    ),
    (
        "a-read-only-mount",
        "mounts",
        (
            ComputeMount(path=MODEL_CACHE_PATH, read_only=False),
            ComputeMount(path=SPOOL_PATH, read_only=True),
        ),
        "mounts",
        "value_error",
    ),
    (
        "a-writable-root",
        "root_filesystem_read_only",
        False,
        "root_filesystem_read_only",
        "value_error",
    ),
    ("root-uid", "user", "0", "user", "value_error"),
    ("root-uid-with-a-non-zero-gid", "user", "0:10001", "user", "value_error"),
    ("root-by-name", "user", "root:root", "user", "value_error"),
    ("no-secret-name", "secrets", (), "secrets", "value_error"),
    ("a-secret-value", "secrets", ("openpic_token=abc123",), "secrets", "value_error"),
    ("no-grace", "grace_seconds", 0, "grace_seconds", "greater_than_equal"),
    ("no-timeout", "timeout_seconds", 0, "timeout_seconds", "greater_than_equal"),
    ("negative-retries", "retries", -1, "retries", "greater_than_equal"),
    ("no-concurrency", "concurrency", 0, "concurrency", "greater_than_equal"),
    (
        "an-entrypoint-that-is-not-python",
        "entrypoint",
        ("bash", "-c", "run"),
        "entrypoint",
        "value_error",
    ),
    ("no-function-name", "function", "", "function", "value_error"),
)


class TestTheComputePlanModel:
    """U11 — ``ComputePlan`` is the validated single description of one deployment.

    The model is the only shape a provider may render, so an unknown field, a
    mutable image tag, a writable root filesystem, a root uid or a third mount is
    a validation error rather than a provider-specific surprise.
    """

    def test_a_resolved_plan_round_trips_through_its_own_json(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A plan serialises and re-validates to an equal plan, field for field."""
        plan = resolve_plan(_settings(worker_environment), MODAL)

        serialised = plan.model_dump_json()
        reparsed = ComputePlan.model_validate_json(serialised)

        assert reparsed == plan, "a plan must survive a JSON round trip unchanged"
        assert reparsed.model_dump() == plan.model_dump()

    def test_an_unknown_field_is_refused(self) -> None:
        """A provider-specific field cannot be smuggled into the shared plan."""
        with pytest.raises(ValidationError) as error:
            ComputePlan(**{**_plan_fields(), "vastai_template": "x"})

        kinds = {(item["type"], item["loc"]) for item in error.value.errors()}

        assert ("extra_forbidden", ("vastai_template",)) in kinds, (
            f"an unknown plan field must be an extra_forbidden error, got {sorted(kinds)}"
        )

    def test_a_plan_cannot_be_mutated_after_it_is_resolved(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A frozen plan is what makes one process's decision one value."""
        plan = resolve_plan(_settings(worker_environment), MODAL)

        with pytest.raises(ValidationError) as error:
            plan.gpu = "T4"

        assert [item["type"] for item in error.value.errors()] == ["frozen_instance"]
        assert plan.gpu == "A10G"

    @pytest.mark.parametrize(
        ("case", "field", "value", "expected_location", "expected_type"),
        REFUSED_PLAN_CASES,
        ids=[case[0] for case in REFUSED_PLAN_CASES],
    )
    def test_the_model_refuses_a_plan_the_contract_forbids(
        self,
        case: str,
        field: str,
        value: object,
        expected_location: str,
        expected_type: str,
    ) -> None:
        """Every refusal names the field it is about, with the documented error type."""
        with pytest.raises(ValidationError) as error:
            _plan(**{field: value})

        errors = error.value.errors()
        kinds = {(item["type"], item["loc"][:1]) for item in errors}

        assert (expected_type, (expected_location,)) in kinds, (
            f"{case}: {field}={value!r} must be refused as {expected_type} at "
            f"{expected_location!r}; got {sorted(kinds)}"
        )

    def test_a_mount_path_must_be_absolute(self) -> None:
        """A relative mount path resolves against an unknown working directory."""
        with pytest.raises(ValidationError) as error:
            ComputeMount(path=Path("model-cache"), read_only=False)

        kinds = {(item["type"], item["loc"]) for item in error.value.errors()}

        assert ("value_error", ("path",)) in kinds, (
            f"a relative mount path must be refused at path, got {sorted(kinds)}"
        )


class TestThePlanIsAFunctionOfTheConfiguration:
    """U3 — one configured knob moves one plan field, never a literal.

    The provider is the same code on every host; what differs is the environment.
    A plan that ignores a knob is a plan that hard-codes a deployment, so each row
    here changes one value and asserts that exactly one field moved.
    """

    @pytest.mark.parametrize(
        ("environment_name", "first", "second", "plan_field"),
        ISOLATED_KNOBS,
        ids=[row[0] for row in ISOLATED_KNOBS],
    )
    def test_a_configured_knob_moves_exactly_its_own_plan_field(
        self,
        worker_environment: dict[str, str],
        environment_name: str,
        first: str,
        second: str,
        plan_field: str,
    ) -> None:
        """Changing one knob changes that field and leaves every other field alone."""
        before = resolve_plan(_settings(worker_environment, **{environment_name: first}), MODAL)
        after = resolve_plan(_settings(worker_environment, **{environment_name: second}), MODAL)

        changed = {
            name for name, value in before.model_dump().items() if value != after.model_dump()[name]
        }

        assert changed == {plan_field}, (
            f"{environment_name} must move only {plan_field} in the plan, but it moved "
            f"{sorted(changed)}"
        )

    def test_the_gpu_class_in_the_plan_is_the_configured_class(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The plan carries the configured accelerator, not a default baked into code."""
        plan = resolve_plan(_settings(worker_environment, COMPUTE_GPU_CLASS="A100-80GB"), MODAL)

        assert plan.gpu == "A100-80GB"

    def test_the_image_carries_the_package_version_and_never_the_latest_tag(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A deployment names an immutable release; ``:latest`` is not one."""
        plan = resolve_plan(
            _settings(worker_environment, COMPUTE_IMAGE_REPOSITORY=IMAGE_REPOSITORY), MODAL
        )

        assert plan.image == f"{IMAGE_REPOSITORY}:{__version__}", (
            f"the plan image must be the repository at the package version, got {plan.image!r}"
        )
        assert not plan.image.endswith(":latest")

    def test_the_function_name_is_the_configured_app_name(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The provider-side function name is a knob, not a class attribute."""
        plan = resolve_plan(
            _settings(worker_environment, COMPUTE_APP_NAME="openpic-worker-staging"), MODAL
        )

        assert plan.function == "openpic-worker-staging"


class TestTheMountsAndTheRootFilesystem:
    """U4 — the model cache is mounted at its configured path, then the spool.

    Conventions §9 names the two writable mounts and the read-only root filesystem
    together: the plan is the one place both halves are stated, so a third mount or
    a writable root is a validation error rather than an operator surprise.
    """

    def test_the_model_cache_is_the_first_mount_at_the_configured_path(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The engine's cache path in the plan is the configured cache path."""
        plan = resolve_plan(
            _settings(
                worker_environment,
                MODEL_CACHE_DIR="/srv/openpic/models",
                SPOOL_DIR="/srv/openpic/spool",
            ),
            MODAL,
        )

        assert plan.mounts[0].path == Path("/srv/openpic/models"), (
            f"the first mount must be the configured model cache, got {plan.mounts!r}"
        )

    def test_the_spool_is_the_second_writable_mount(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The bounded spool is the second mount and is writable."""
        plan = resolve_plan(
            _settings(
                worker_environment,
                MODEL_CACHE_DIR="/srv/openpic/models",
                SPOOL_DIR="/srv/openpic/spool",
            ),
            MODAL,
        )

        assert len(plan.mounts) == 2, (
            f"the plan must declare exactly two mounts, got {plan.mounts!r}"
        )
        assert plan.mounts[1].path == Path("/srv/openpic/spool")
        assert all(mount.read_only is False for mount in plan.mounts), (
            "both mounts are writable in the delivered contract (conventions §9)"
        )

    def test_the_root_filesystem_stays_read_only(self, worker_environment: dict[str, str]) -> None:
        """A writable root is the shape least privilege forbids outright."""
        plan = resolve_plan(_settings(worker_environment), MODAL)

        assert plan.root_filesystem_read_only is True
        assert plan.user == CONTAINER_USER
        assert plan.user not in {"0", "root"}


class TestTheGraceBudget:
    """U6 — the provider's grace outlives the worker's own shutdown drain.

    A provider that kills the task before the worker has drained loses the batch it
    was flushing, so the grace the plan requests must be at least the shutdown grace
    the process obeys.
    """

    def test_the_plan_grace_is_at_least_the_shutdown_grace(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The provider waits at least as long as the worker needs to drain."""
        settings = _settings(worker_environment, SHUTDOWN_GRACE_SECONDS="45")

        plan = resolve_plan(settings, MODAL)

        assert plan.grace_seconds >= settings.shutdown_grace_seconds, (
            f"the provider grace ({plan.grace_seconds}s) must cover the shutdown drain "
            f"({settings.shutdown_grace_seconds}s)"
        )

    def test_a_configured_grace_below_the_shutdown_drain_is_raised_to_it(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An operator cannot under-provision the drain, whatever the provider knob says."""
        settings = _settings(
            worker_environment,
            SHUTDOWN_GRACE_SECONDS="60",
            COMPUTE_GRACE_SECONDS="30",
        )

        plan = resolve_plan(settings, MODAL)

        assert plan.grace_seconds == 60, (
            "the plan must wait for the shutdown drain even when the provider knob is "
            f"shorter, got {plan.grace_seconds}s against {settings.shutdown_grace_seconds}s"
        )

    def test_a_grace_equal_to_the_shutdown_drain_is_accepted(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The bound is inclusive: a grace exactly as long as the drain is legal."""
        settings = _settings(
            worker_environment,
            SHUTDOWN_GRACE_SECONDS="120",
            COMPUTE_GRACE_SECONDS="120",
        )

        assert resolve_plan(settings, MODAL).grace_seconds == 120


class TestThePlanIsOfflineAndSdkFree:
    """U11 — resolving a plan needs no credential, no SDK and no socket.

    The plan exists so CI can assert the deployment shape on a runner with no cloud
    account. A plan that imports the vendor SDK or opens a connection would make the
    smoke check depend on the very thing it is meant to prove.
    """

    def test_a_modal_plan_resolves_without_the_sdk_installed(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The preferred provider plans with no SDK and no injected stub."""
        provider = ModalComputeProvider(_settings(worker_environment))

        plan = provider.plan()

        assert plan.provider == MODAL
        assert plan.gpu == "A10G"

    def test_resolving_a_plan_opens_no_socket(
        self, worker_environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A socket attempt during plan resolution fails the spec that made it."""

        def refuse(*_args: object, **_kwargs: object) -> None:
            """Fail any attempt to open a socket or resolve a name.

            Raises:
                AssertionError: Always, naming the property under test.

            """
            message = "resolving a compute plan must not touch the network"
            raise AssertionError(message)

        monkeypatch.setattr(socket, "socket", refuse)
        monkeypatch.setattr(socket, "getaddrinfo", refuse)
        monkeypatch.setattr(socket, "create_connection", refuse)

        settings = _settings(worker_environment)

        for provider in (
            LocalComputeProvider(settings),
            ModalComputeProvider(settings, sdk=FakeModalSdk()),
        ):
            plan = provider.plan()

            assert plan.provider in PROVIDERS


class TestTheProviderFactory:
    """U2 and U9 — the factory is the one switch, and it logs one safe line.

    ``COMPUTE_PROVIDER`` selects the adapter; an unimplemented provider is refused
    rather than silently served by the local one. The startup line names the
    provider, the GPU class and the function, and carries no credential.
    """

    @pytest.mark.parametrize(
        ("provider_name", "expected_adapter"),
        (
            ("local", "LocalComputeProvider"),
            ("modal", "ModalComputeProvider"),
            ("vastai", "VastaiComputeProvider"),
        ),
        ids=["local", "modal", "vastai"],
    )
    def test_the_factory_builds_the_configured_provider(
        self,
        worker_environment: dict[str, str],
        provider_name: str,
        expected_adapter: str,
    ) -> None:
        """The one environment variable selects the adapter, and nothing else does."""
        logger, _sink = memory_logger()

        provider = get_compute_provider(
            _settings(worker_environment, COMPUTE_PROVIDER=provider_name), logger=logger
        )

        assert type(provider).__name__ == expected_adapter, (
            f"COMPUTE_PROVIDER={provider_name} must build {expected_adapter}, "
            f"got {type(provider).__name__}"
        )
        assert provider.name == provider_name
        assert isinstance(provider, ComputeProvider)

    def test_a_provider_outside_the_closed_set_is_a_boot_error(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An unknown runtime fails at the settings door, naming every legal value."""
        with pytest.raises(ConfigError) as error:
            _settings(worker_environment, COMPUTE_PROVIDER="aws")

        assert "COMPUTE_PROVIDER" in error.value.keys, (
            f"the boot error must name COMPUTE_PROVIDER, got {sorted(error.value.keys)}"
        )
        rendered = str(error.value)

        assert {"'local'", "'modal'", "'vastai'"} <= set(rendered.replace(",", " ").split()), (
            f"the refusal must name every legal provider, got {rendered!r}"
        )

    def test_the_factory_logs_the_provider_the_gpu_class_and_the_function(
        self, worker_environment: dict[str, str]
    ) -> None:
        """One info line names what the deployment resolved to (conventions §6.2)."""
        logger, sink = memory_logger()
        settings = _settings(
            worker_environment,
            COMPUTE_PROVIDER=MODAL,
            COMPUTE_GPU_CLASS="A100",
            COMPUTE_APP_NAME="openpic-worker-staging",
        )

        get_compute_provider(settings, logger=logger)

        records = records_for(sink, PROVIDER_READY_EVENT)

        assert len(records) == 1, (
            f"a resolved provider owes exactly one {PROVIDER_READY_EVENT} line, got {len(records)}"
        )
        record = records[0]
        fields = record.model_dump()

        assert record.level == "info", f"a startup fact is an info line, got {record.level!r}"
        assert fields.get("provider") == MODAL, f"the line must name the provider: {fields!r}"
        assert fields.get("gpu") == "A100", f"the line must name the GPU class: {fields!r}"
        assert fields.get("function") == "openpic-worker-staging", (
            f"the line must name the function: {fields!r}"
        )

    def test_the_factory_logs_no_token_and_no_provider_identifier(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The line carries names, never a token, an app id or a signed URL."""
        logger, sink = memory_logger()
        settings = _settings(
            worker_environment,
            COMPUTE_PROVIDER=MODAL,
            COMPUTE_TOKEN=PROVIDER_CREDENTIAL,
        )

        get_compute_provider(settings, logger=logger)

        rendered = logged_text(sink)

        assert PROVIDER_CREDENTIAL not in rendered, (
            "the provider credential must never reach a log line"
        )
        assert "https://" not in rendered, "no signed URL or endpoint may be logged"
        assert "app_id" not in rendered and "appId" not in rendered, (
            f"the app id must not be logged, only the function name: {rendered!r}"
        )


class TestTheDeviceDegradesToTheCpu:
    """U7 — a plan never claims a GPU the host does not have.

    `docs/API Contract.md` §10.3.2 reports the device as ``gpu.present``, so a host
    that silently believed it had an accelerator would report a lie to the control
    plane and would rent, or request, a machine it cannot use. The device decision is
    `inference.device.select_device`'s (one ``warn`` and no other line, conventions
    §6.2/§6.4); the plan's half is that the degraded decision reaches the plan's GPU
    class instead of the configured one.
    """

    #: The configured class the degraded plan must not carry.
    CONFIGURED_CLASS = "A10G"

    def test_a_cpu_configuration_claims_no_gpu_class(
        self, worker_environment: dict[str, str]
    ) -> None:
        """``COMPUTE_GPU=false`` is a deployment without an accelerator, not a smaller one."""
        plan = resolve_plan(
            _settings(
                worker_environment, COMPUTE_GPU="false", COMPUTE_GPU_CLASS=self.CONFIGURED_CLASS
            ),
            MODAL,
        )

        assert plan.gpu == Device.cpu.value, (
            f"a CPU deployment must not claim {self.CONFIGURED_CLASS!r}, got {plan.gpu!r}"
        )

    def test_a_gpu_configuration_carries_the_configured_class(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The control row: a host that was given an accelerator keeps its class."""
        plan = resolve_plan(
            _settings(
                worker_environment, COMPUTE_GPU="true", COMPUTE_GPU_CLASS=self.CONFIGURED_CLASS
            ),
            MODAL,
        )

        assert plan.gpu == self.CONFIGURED_CLASS

    def test_an_explicit_cpu_device_overrides_the_gpu_knob(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A probe that found no device decides the plan, whatever the knob asked for."""
        plan = resolve_plan(
            _settings(
                worker_environment, COMPUTE_GPU="true", COMPUTE_GPU_CLASS=self.CONFIGURED_CLASS
            ),
            MODAL,
            device=Device.cpu,
        )

        assert plan.gpu == Device.cpu.value

    def test_an_explicit_cuda_device_carries_the_configured_class(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The device the engine selected is the class the plan requests."""
        plan = resolve_plan(
            _settings(worker_environment, COMPUTE_GPU_CLASS=self.CONFIGURED_CLASS),
            MODAL,
            device=Device.cuda,
        )

        assert plan.gpu == self.CONFIGURED_CLASS

    def test_a_host_without_a_device_warns_once_and_claims_no_gpu(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The degraded device reaches the plan, with exactly one ``inference.cpu_fallback``."""
        logger, sink = memory_logger()
        settings = _settings(
            worker_environment,
            COMPUTE_PROVIDER="vastai",
            COMPUTE_GPU="true",
            COMPUTE_GPU_CLASS=self.CONFIGURED_CLASS,
        )

        selected = select_device(
            Device.cuda, probe=ProbeDevice(available=frozenset()), logger=logger
        )
        plan = resolve_plan(settings, "vastai", device=selected)

        records = records_for(sink, CPU_FALLBACK_EVENT)

        assert selected is Device.cpu
        assert len(records) == 1, (
            f"a degraded host owes exactly one {CPU_FALLBACK_EVENT} line, got {len(records)}"
        )
        assert records[0].model_dump().get("reason") == NO_DEVICE_REASON
        assert plan.gpu == Device.cpu.value, (
            f"the plan must carry the device it will run on, got {plan.gpu!r}"
        )
        assert self.CONFIGURED_CLASS not in plan.model_dump_json(), (
            "a degraded host must not report the accelerator class it does not have"
        )
