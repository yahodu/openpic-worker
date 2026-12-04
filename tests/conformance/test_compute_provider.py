"""U2, U6 and U9 — one compute-provider contract, run against every adapter.

Contract: `docs/CONVENTIONS.md` §7 (a backing service sits behind a port selected by
env, and swapping the vendor touches one adapter and one ``Settings`` field) and §3
(the conformance layer is a unit-layer suite over in-memory doubles). `docs/adr/ADR-0021`
records why this suite is the deliverable: a second provider is only useful if the
swap is proven before it is needed.

The suite is parametrised over the adapters, not written twice: Modal runs with a
recording SDK stub (``tests/fakes/modal_sdk.py``) because the vendor package is not
installed anywhere the suite runs, local runs for real, and Vast.ai renders its plan
and its command without a vendor package at all. A provider is one parametrisation
and one module, which is what makes the third provider cheap and a fourth cheap too.

The properties are the port's, not an adapter's: the name, the port satisfaction,
the plan's validation, the configured values it carries, the two writable mounts,
the read-only root filesystem, the shared entrypoint, the grace budget, determinism
and offline resolution. ``TestTheSwapIsOneEnvironmentVariable`` is the proof itself:
the same suite passes with ``COMPUTE_PROVIDER`` set to each supported value in turn,
inside the default (unit) run every pull request makes.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import cast

import pytest
from fakes.modal_sdk import FakeModalSdk
from fixtures.inference_contract import memory_logger
from openpic_worker import __version__
from openpic_worker.adapters.compute.get_provider import get_compute_provider
from openpic_worker.adapters.compute.local import LocalComputeProvider
from openpic_worker.adapters.compute.modal import ModalComputeProvider
from openpic_worker.adapters.compute.vastai import VastaiComputeProvider
from openpic_worker.compute.plan import resolve_plan
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.ports.compute import ENTRYPOINT, ComputePlan, ComputeProvider

pytestmark = pytest.mark.unit

#: Every adapter the epic ships. The tuple is the suite's parametrisation, so adding
#: a provider is adding one entry here and one module behind it.
PROVIDERS = ("local", "modal", "vastai")

#: The two mount paths a plan carries, in plan order.
MODEL_CACHE_PATH = Path("/var/lib/openpic/model-cache")
SPOOL_PATH = Path("/var/lib/openpic/spool")

#: The entrypoint every provider renders.
ENTRYPOINT_TUPLE = ("python", "-m", "openpic_worker")

#: The repository the published image lives in (``.github/workflows/cd.yml``).
IMAGE_PREFIX = "ghcr.io/"

#: A provider credential that must never appear in a plan.
PROVIDER_CREDENTIAL = "assigned-in-env"


def _provider(provider_name: str, settings: Settings) -> ComputeProvider:
    """Build one provider's adapter, with the vendor SDK stubbed where it needs one.

    Args:
        provider_name: The provider to build.
        settings: The settings the adapter resolves its plan from.

    Returns:
        The adapter.

    Raises:
        AssertionError: When the suite names a provider with no adapter.

    """
    if provider_name == "local":
        return LocalComputeProvider(settings)
    if provider_name == "modal":
        return ModalComputeProvider(settings, sdk=FakeModalSdk())
    if provider_name == "vastai":
        return VastaiComputeProvider(settings)
    message = f"the conformance suite names an adapter that does not exist: {provider_name!r}"
    raise AssertionError(message)


@pytest.fixture()
def settings(worker_environment: dict[str, str]) -> Settings:
    """Return the frozen settings every adapter of this module resolves from.

    Args:
        worker_environment: The shared complete environment.

    Returns:
        The validated settings.

    """
    return load_settings({**worker_environment, "COMPUTE_TOKEN": PROVIDER_CREDENTIAL})


@pytest.fixture(params=PROVIDERS)
def provider_name(request: pytest.FixtureRequest) -> str:
    """Return the provider under test, so one row runs once per adapter.

    Args:
        request: The pytest request carrying the parameter.

    Returns:
        The provider name.

    """
    return cast("str", request.param)


@pytest.fixture()
def provider(provider_name: str, settings: Settings) -> ComputeProvider:
    """Build the adapter under test, with the vendor SDK stubbed where it needs one.

    Args:
        provider_name: The provider under test.
        settings: The settings the adapter resolves its plan from.

    Returns:
        The adapter.

    """
    return _provider(provider_name, settings)


@pytest.fixture()
def plan(provider: ComputeProvider) -> ComputePlan:
    """Return the resolved plan of the adapter under test.

    Args:
        provider: The adapter under test.

    Returns:
        The plan.

    """
    return provider.plan()


def test_the_provider_declares_its_name(
    provider_name: str, provider: ComputeProvider, plan: ComputePlan
) -> None:
    """The adapter and its plan agree on which provider this is."""
    assert provider.name == provider_name
    assert plan.provider == provider_name


def test_the_provider_satisfies_the_port(provider: ComputeProvider) -> None:
    """Every adapter is usable wherever the port is expected."""
    assert isinstance(provider, ComputeProvider)


def test_the_plan_validates_against_the_model(plan: ComputePlan) -> None:
    """A plan is the model, not a provider-specific near-copy of it."""
    assert ComputePlan.model_validate(plan.model_dump()) == plan
    assert ComputePlan.model_validate_json(plan.model_dump_json()) == plan


def test_the_plan_names_an_immutable_image(plan: ComputePlan) -> None:
    """The image is the published release, never a mutable tag."""
    assert plan.image.startswith(IMAGE_PREFIX), f"unexpected image repository: {plan.image!r}"
    assert plan.image.endswith(f":{__version__}"), (
        f"the plan must deploy the package version {__version__}, got {plan.image!r}"
    )
    assert not plan.image.endswith(":latest")


def test_the_plan_carries_the_configured_gpu_class(plan: ComputePlan, settings: Settings) -> None:
    """The accelerator is a configuration value, identical for every provider."""
    assert plan.gpu == settings.compute_gpu_class


def test_the_plan_mounts_the_model_cache_and_the_spool(
    plan: ComputePlan, settings: Settings
) -> None:
    """The two writable mounts are the configured cache and the configured spool."""
    assert tuple(mount.path for mount in plan.mounts) == (MODEL_CACHE_PATH, SPOOL_PATH)
    assert plan.mounts[0].path == settings.model_cache_dir
    assert plan.mounts[1].path == settings.spool_dir
    assert all(mount.read_only is False for mount in plan.mounts)


def test_the_model_cache_path_is_provider_agnostic(settings: Settings) -> None:
    """U6 — every provider mounts the cache at the one configured path.

    The engine reads its models from ``MODEL_CACHE_DIR``; a provider that mounted the
    cache somewhere else would deploy a worker that re-downloads, or fails to load,
    with no configuration difference to explain it.
    """
    plans = {name: _provider(name, settings).plan() for name in PROVIDERS}

    paths = {name: plan.mounts[0].path for name, plan in plans.items()}

    assert set(paths.values()) == {settings.model_cache_dir}, (
        f"every provider must mount the model cache at MODEL_CACHE_DIR, got {paths}"
    )
    assert set(paths.values()) == {MODEL_CACHE_PATH}


def test_the_plan_keeps_the_root_filesystem_read_only(plan: ComputePlan) -> None:
    """Least privilege is a plan property, not a compose-only setting."""
    assert plan.root_filesystem_read_only is True
    assert plan.user not in {"0", "root"}


def test_the_plan_names_the_secret_without_its_value(plan: ComputePlan, settings: Settings) -> None:
    """The provider injects secrets by name; no value reaches the plan or its JSON."""
    assert plan.secrets == (settings.compute_secret_name,)
    assert PROVIDER_CREDENTIAL not in plan.model_dump_json()


def test_the_plan_renders_the_shared_entrypoint(plan: ComputePlan) -> None:
    """Every provider starts the worker the same way."""
    assert plan.entrypoint == ENTRYPOINT == ENTRYPOINT_TUPLE


def test_the_plan_grants_at_least_the_shutdown_grace(plan: ComputePlan, settings: Settings) -> None:
    """A provider that kills the task before the drain loses the batch."""
    assert plan.grace_seconds >= settings.shutdown_grace_seconds


def test_the_plan_carries_the_configured_runtime_limits(
    plan: ComputePlan, settings: Settings
) -> None:
    """Concurrency, timeout and retries are configuration, never literals."""
    assert plan.concurrency == settings.max_concurrency
    assert plan.timeout_seconds == settings.compute_timeout_seconds
    assert plan.retries == settings.compute_retries


def test_the_plan_is_deterministic(provider: ComputeProvider) -> None:
    """Two resolutions of one configuration are one value, so a digest is stable."""
    assert provider.plan() == provider.plan()
    assert provider.plan().model_dump_json() == provider.plan().model_dump_json()


@pytest.mark.parametrize("runtime", PROVIDERS)
def test_resolving_a_plan_opens_no_socket(
    runtime: str, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan is pure configuration: no provider API call and no name lookup."""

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

    plan = resolve_plan(settings, runtime)

    assert plan.provider == runtime


def test_the_modal_plan_resolves_without_the_vendor_sdk(settings: Settings) -> None:
    """The preferred provider plans on a host that has never installed Modal."""
    provider = ModalComputeProvider(settings)

    plan = provider.plan()

    assert plan.provider == "modal"
    assert isinstance(provider, ComputeProvider)


def test_the_vastai_plan_resolves_without_the_vendor_cli(settings: Settings) -> None:
    """The second provider plans on a host that has never installed the CLI."""
    provider = VastaiComputeProvider(settings)

    plan = provider.plan()

    assert plan.provider == "vastai"
    assert isinstance(provider, ComputeProvider)


def test_the_provider_accessors_agree_with_its_plan(
    provider: ComputeProvider, plan: ComputePlan
) -> None:
    """The seven port members and the plan are one value, so they cannot drift."""
    assert provider.build_image() == plan.image
    assert provider.gpu_spec() == plan.gpu
    assert provider.mounts() == plan.mounts
    assert provider.secrets() == plan.secrets
    assert provider.entrypoint() == plan.entrypoint
    assert provider.grace_seconds() == plan.grace_seconds


def test_the_modal_adapter_builds_the_image_and_the_app_the_plan_names(
    settings: Settings,
) -> None:
    """The adapter asks the provider for the plan's image and the plan's function."""
    sdk = FakeModalSdk()
    provider = ModalComputeProvider(settings, sdk=sdk)
    plan = provider.plan()

    assert provider.build_image() == plan.image
    provider.build_app()

    assert any(call.mentions(plan.image) for call in sdk.calls), (
        "the pinned base image must reach the provider's image builder, got "
        f"{[call.path for call in sdk.calls]}"
    )
    assert any(call.mentions(plan.function) for call in sdk.calls), (
        "the function name must reach the provider's app builder: "
        f"{[call.path for call in sdk.calls]}"
    )
    assert any(call.mentions(f"{plan.function}-model-cache") for call in sdk.calls), (
        "the model-cache volume must be named after the function: "
        f"{[call.args for call in sdk.calls]}"
    )
    assert any(call.mentions(settings.compute_secret_name) for call in sdk.calls), (
        "the operator-provisioned secret must be injected by name: "
        f"{[call.args for call in sdk.calls]}"
    )


@pytest.mark.parametrize("other", PROVIDERS)
def test_switching_the_provider_changes_only_the_name(settings: Settings, other: str) -> None:
    """The swap proof: one plan field differs between two providers."""
    first = _provider("local", settings).plan()
    second = _provider(other, settings).plan()

    changed = {
        name for name, value in first.model_dump().items() if value != second.model_dump()[name]
    }
    expected = set() if other == "local" else {"provider"}

    assert changed == expected, (
        f"switching local -> {other} must move only the provider field, but it moved "
        f"{sorted(changed)}"
    )


class TestTheSwapIsOneEnvironmentVariable:
    """U2 — the rehearsal: ``COMPUTE_PROVIDER`` set to each value in turn, all pass.

    This is the deliverable the epic exists for. Each row loads a *fresh* environment
    with one key replaced, builds the adapter through the factory (the one switch) and
    asserts the adapter, its plan and its validation. A provider that needed a code
    change, an extra knob or a second entry point cannot pass all three rows.
    """

    @pytest.mark.parametrize("provider_name", PROVIDERS)
    def test_the_factory_builds_the_selected_provider(
        self, worker_environment: dict[str, str], provider_name: str
    ) -> None:
        """One environment key selects the adapter, and the plan validates for it."""
        logger, _sink = memory_logger()
        settings = load_settings({**worker_environment, "COMPUTE_PROVIDER": provider_name})

        provider = get_compute_provider(settings, logger=logger)
        plan = provider.plan()

        assert provider.name == provider_name
        assert plan.provider == provider_name
        assert ComputePlan.model_validate_json(plan.model_dump_json()) == plan

    def test_the_three_plans_differ_only_in_the_provider(
        self, worker_environment: dict[str, str]
    ) -> None:
        """All three providers render one plan shape, so a swap moves one field."""
        settings = load_settings(worker_environment)
        plans = {name: _provider(name, settings).plan() for name in PROVIDERS}
        base = plans["local"].model_dump()

        moved = {
            name: {
                field for field, value in base.items() if plans[name].model_dump()[field] != value
            }
            for name in PROVIDERS
            if name != "local"
        }

        assert moved == {"modal": {"provider"}, "vastai": {"provider"}}, (
            "a provider swap must move exactly the provider field, but these moved: "
            f"{sorted((name, sorted(fields)) for name, fields in moved.items())}"
        )
        assert len({frozenset(plan.model_dump()) for plan in plans.values()}) == 1, (
            "the plan shape is the model, so every provider must carry every field"
        )

    def test_the_conformance_set_covers_the_closed_provider_set(self) -> None:
        """The suite's parametrisation is the port's closed set, so none is skipped."""
        assert set(PROVIDERS) == {"local", "modal", "vastai"}, (
            f"the suite must run once per supported provider, got {PROVIDERS}"
        )
