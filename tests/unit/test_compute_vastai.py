"""The Vast.ai adapter: one instance specification, rendered and never executed.

Contract: `docs/CONVENTIONS.md` §7 (every knob comes from the environment, and the
GPU host sits behind the compute port selected by ``COMPUTE_PROVIDER``), §9 (a
credential never reaches an image layer, a command line or a log line) and §5
(every public symbol cites the contract it implements). `docs/adr/ADR-0020` (the
compute swap conformance suite and the Vast.ai adapter) records the decisions these
specs pin.

The adapter is a *renderer*: it turns the resolved plan and the configuration into
the `vastai create instance` vector an operator runs. Rendering is a pure value, so
CI asserts the deployment shape with no vast.ai account, no offer id and no CLI
installed — which is what makes the second provider provable before it is needed.
The vector is asserted exactly, because an operator pastes it; a wrong flag is a
rented machine running the wrong image, not a style difference.

These modules do not exist yet: this file is the specification the implementation is
written against (conventions §2, RED).
"""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from openpic_worker.adapters.compute.vastai import VastaiComputeProvider
from openpic_worker.compute.plan import resolve_plan
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.ports.compute import ENTRYPOINT, ComputePlan

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.unit

#: The offer an operator rents. The adapter never chooses one, so the id is the
#: only input the renderer takes and the spec supplies a fixed literal.
OFFER_ID = "6995713"

#: A credential the shared environment carries; it must never reach the vector.
PROVIDER_CREDENTIAL = "assigned-in-env"

#: The GPU class the shared environment configures.
CONFIGURED_GPU_CLASS = "A10G"


def _settings(base: Mapping[str, str], **overrides: str) -> Settings:
    """Validate one copy of a complete environment with the given overrides.

    Args:
        base: A complete valid environment (the shared fixture).
        **overrides: Environment names to replace.

    Returns:
        The frozen settings.

    """
    return load_settings({**base, **overrides})


def _float_option(vector: tuple[str, ...], option: str) -> str:
    """Return the value that follows one option in a rendered argument vector.

    Args:
        vector: The rendered command vector.
        option: The flag whose value is wanted.

    Returns:
        The single argument that follows the flag.

    Raises:
        AssertionError: When the flag is absent or carries no value.

    """
    assert option in vector, f"the rendered vector must carry {option}: {vector!r}"
    index = vector.index(option)

    assert index + 1 < len(vector), f"{option} must carry a value: {vector!r}"
    return vector[index + 1]


class TestTheVastaiInstanceSpec:
    """U1 — the instance specification is resolved from configuration, then rendered.

    Every operand the operator used to type by hand — the image, the GPU filter,
    the disk, the ports and the environment names — is a configured value, so a
    staging instance and a production instance differ by environment alone.
    """

    def test_the_offer_query_names_the_configured_gpu_class(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The accelerator filter is the configured class, not a literal in the adapter."""
        settings = _settings(worker_environment, COMPUTE_GPU_CLASS="A100-80GB")

        filters = VastaiComputeProvider(settings).offer_filters()

        assert "gpu_name=A100-80GB" in filters, (
            f"the offer query must request the configured accelerator class, got {filters!r}"
        )

    def test_the_offer_query_rents_exactly_one_gpu(
        self, worker_environment: dict[str, str]
    ) -> None:
        """One process per GPU (conventions §7), so the offer is one accelerator."""
        filters = VastaiComputeProvider(_settings(worker_environment)).offer_filters()

        assert "num_gpus=1" in filters, (
            f"the worker is one process per GPU, so the offer is one accelerator: {filters!r}"
        )

    def test_a_cpu_plan_asks_for_no_accelerator_by_name(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A host without an accelerator must not rent a GPU it cannot use."""
        settings = _settings(worker_environment, COMPUTE_GPU="false")

        filters = VastaiComputeProvider(settings).offer_filters()

        assert not [name for name in filters if name.startswith("gpu_name=")], (
            f"a CPU deployment must not filter offers by GPU name, got {filters!r}"
        )

    def test_the_command_vector_is_the_configured_instance(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The rendered vector is the documented `vastai create instance` invocation."""
        settings = _settings(
            worker_environment,
            COMPUTE_DISK_GB="250",
            COMPUTE_PORTS="8080,8443",
            COMPUTE_GPU_CLASS=CONFIGURED_GPU_CLASS,
        )
        provider = VastaiComputeProvider(settings)
        plan = provider.plan()

        vector = provider.render_command(OFFER_ID)

        assert vector == (
            "vastai",
            "create",
            "instance",
            OFFER_ID,
            "--image",
            plan.image,
            "--disk",
            "250",
            "--ssh",
            "--direct",
            "--env",
            f"-e {settings.compute_secret_name} -p 8080:8080 -p 8443:8443",
            "--onstart-cmd",
            " ".join(ENTRYPOINT),
        ), f"the rendered provisioning command changed: {vector!r}"

    def test_the_image_in_the_vector_is_the_plan_image(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The instance runs the plan's image, never a repository re-spelled here."""
        settings = _settings(worker_environment, COMPUTE_PROVIDER="vastai")
        plan = resolve_plan(settings, "vastai")

        vector = VastaiComputeProvider(settings).render_command(OFFER_ID)

        assert _float_option(vector, "--image") == plan.image

    def test_the_disk_in_the_vector_is_the_configured_size(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The rented disk is the configured size, so a cache-heavy host can ask for more."""
        settings = _settings(worker_environment, COMPUTE_DISK_GB="400")

        vector = VastaiComputeProvider(settings).render_command(OFFER_ID)

        assert _float_option(vector, "--disk") == "400"

    def test_the_ports_in_the_vector_are_the_configured_port_map(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Every configured port is published to the same port number on the host."""
        settings = _settings(worker_environment, COMPUTE_PORTS="8080")

        environment = _float_option(
            VastaiComputeProvider(settings).render_command(OFFER_ID), "--env"
        )

        assert "-p 8080:8080" in environment, (
            f"the configured port must reach the instance's env clause, got {environment!r}"
        )

    def test_the_onstart_command_is_the_plan_entrypoint(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The instance starts the same command every other provider starts."""
        settings = _settings(worker_environment, COMPUTE_PROVIDER="vastai")
        provider = VastaiComputeProvider(settings)

        vector = provider.render_command(OFFER_ID)

        assert _float_option(vector, "--onstart-cmd") == " ".join(provider.plan().entrypoint)

    def test_the_rendered_environment_names_the_secret_without_its_value(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The env clause carries names only, so nothing secret is in a command line."""
        settings = _settings(worker_environment, COMPUTE_TOKEN=PROVIDER_CREDENTIAL)

        vector = VastaiComputeProvider(settings).render_command(OFFER_ID)
        environment = _float_option(vector, "--env")

        assert f"-e {settings.compute_secret_name}" in environment, (
            f"the operator-provisioned secret must be named, got {environment!r}"
        )
        assert "=" not in environment, (
            f"a rendered env clause must name variables, never assign them, got {environment!r}"
        )
        assert PROVIDER_CREDENTIAL not in " ".join(vector), (
            "the provider credential must never reach a command line (conventions §9)"
        )

    def test_rendering_the_command_executes_nothing(
        self, worker_environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rendering is a pure value: no process, no shell and no SDK call."""

        def refuse(*_args: object, **_kwargs: object) -> None:
            """Fail any attempt to start a process or open a socket.

            Raises:
                AssertionError: Always, naming the property under test.

            """
            message = "rendering a provisioning command must not execute anything"
            raise AssertionError(message)

        monkeypatch.setattr(subprocess, "run", refuse)
        monkeypatch.setattr(subprocess, "Popen", refuse)

        vector = VastaiComputeProvider(_settings(worker_environment)).render_command(OFFER_ID)

        assert isinstance(vector, tuple), f"the command must be an argument vector, got {vector!r}"
        assert all(isinstance(part, str) for part in vector)
        assert vector[0] == "vastai"


class TestTheAdapterNeedsNoCredential:
    """U11 — a plan and a command render from configuration alone.

    CI has no vast.ai account, so the adapter must resolve everything it needs
    from ``Settings``: a provider that needed a credential to *describe* its
    deployment would make the swap unprovable exactly when it matters.
    """

    def test_a_plan_resolves_without_the_provider_credential(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An unset ``COMPUTE_TOKEN`` is a legal environment for the Vast.ai plan."""
        environment = {
            name: value for name, value in worker_environment.items() if name != "COMPUTE_TOKEN"
        }
        settings = load_settings({**environment, "COMPUTE_PROVIDER": "vastai"})

        plan = VastaiComputeProvider(settings).plan()

        assert settings.compute_token.get_secret_value() == ""
        assert plan.provider == "vastai"
        assert plan.secrets == (settings.compute_secret_name,)

    def test_a_command_renders_without_the_provider_credential(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The vector is renderable on a runner that holds no vast.ai key."""
        environment = {
            name: value for name, value in worker_environment.items() if name != "COMPUTE_TOKEN"
        }
        settings = load_settings({**environment, "COMPUTE_PROVIDER": "vastai"})

        vector = VastaiComputeProvider(settings).render_command(OFFER_ID)

        assert vector[:4] == ("vastai", "create", "instance", OFFER_ID)

    def test_the_deferred_sdk_is_not_imported_to_produce_a_plan(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The vendor CLI is the operator's tool, never an import of the worker."""
        provider = VastaiComputeProvider(_settings(worker_environment, COMPUTE_PROVIDER="vastai"))

        plan = provider.plan()
        vector = provider.render_command(OFFER_ID)

        assert plan.provider == "vastai"
        assert vector
        assert "vastai" not in sys.modules, (
            "the adapter must never import the vendor package to render a plan; "
            f"got {sorted(name for name in sys.modules if name.startswith('vastai'))}"
        )


class TestTheProviderRendersTheSamePlan:
    """U1 — the adapter's accessors are the plan, so the two cannot drift.

    The conformance suite asserts this for every provider; this row exists so a
    Vast.ai adapter that renders its own numbers reddens in its own module.
    """

    def test_the_accessors_agree_with_the_plan(self, worker_environment: dict[str, str]) -> None:
        """Every port member is derived from the one resolved plan."""
        provider = VastaiComputeProvider(_settings(worker_environment, COMPUTE_PROVIDER="vastai"))
        plan: ComputePlan = provider.plan()

        assert provider.name == "vastai"
        assert provider.build_image() == plan.image
        assert provider.gpu_spec() == plan.gpu
        assert provider.mounts() == plan.mounts
        assert provider.secrets() == plan.secrets
        assert provider.entrypoint() == plan.entrypoint
        assert provider.grace_seconds() == plan.grace_seconds
