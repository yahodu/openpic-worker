"""The Modal adapter: the preferred runtime, rendered from the one compute plan.

Contract: `docs/CONVENTIONS.md` §7 (the twelve-factor backing-service rule: the GPU
host sits behind the compute port, selected by ``COMPUTE_PROVIDER``) and §9 (secrets
are injected by name, never embedded in an image layer or a command line), plus
`docs/adr/ADR-0019-the-compute-provider-is-a-port-with-a-pure-plan.md`.

The vendor SDK is imported on first use, so the package, the factory and this module
import on a host that has never installed Modal. The provider-swap runbook is one
environment variable: point an adapter at this plan and the pipeline is untouched.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Protocol, cast

from openpic_worker.boot import main
from openpic_worker.compute.plan import resolve_plan

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.ports.compute import ComputeMount, ComputePlan

__all__ = ["ModalComputeProvider"]

#: The one dependency the adapter adds: `modal` (stated in the PR, installed on the
#: host that runs Modal, never in the merge-gate wheel; ADR-0019).
SDK_MODULE = "modal"


class _Sdk(Protocol):
    """The SDK as the adapter uses it: attribute chains that build and call.

    The real `modal` module and `tests/fakes/modal_sdk.py` both satisfy this shape,
    which is why the image, app, volume and secret construction is a pure value the
    conformance suite can assert with no vendor package installed.
    """

    def __getattr__(self, name: str, /) -> _Sdk:
        """Return the next attribute in the chain."""
        ...

    def __call__(self, *args: object, **kwargs: object) -> _Sdk:
        """Record or execute the call and return what it builds."""
        ...


def _run_worker() -> None:
    """Run the worker entry point inside the Modal container."""
    raise SystemExit(main())


class ModalComputeProvider:
    """The Modal runtime: the plan, plus the app, image, volumes and secrets it renders."""

    name = "modal"

    def __init__(self, settings: Settings, *, sdk: object | None = None) -> None:
        """Bind the provider to its configuration and, in a spec, a recording SDK.

        Args:
            settings: The validated environment.
            sdk: An injected SDK (the conformance stub); ``None`` imports ``modal``.

        """
        self._settings = settings
        self._sdk = sdk

    def plan(self) -> ComputePlan:
        """Return the plan for this configuration.

        Returns:
            The validated plan.

        """
        return resolve_plan(self._settings, self.name)

    def build_image(self) -> str:
        """Return the image reference this provider runs.

        Returns:
            The plan's image reference.

        """
        return self.plan().image

    def gpu_spec(self) -> str:
        """Return the accelerator class this provider requests.

        Returns:
            The plan's GPU class.

        """
        return self.plan().gpu

    def mounts(self) -> tuple[ComputeMount, ...]:
        """Return the writable mounts this provider renders.

        Returns:
            The plan's two mounts.

        """
        return self.plan().mounts

    def secrets(self) -> tuple[str, ...]:
        """Return the secret names this provider injects.

        Returns:
            The plan's secret names.

        """
        return self.plan().secrets

    def entrypoint(self) -> tuple[str, ...]:
        """Return the command this provider starts.

        Returns:
            The shared entrypoint vector.

        """
        return self.plan().entrypoint

    def grace_seconds(self) -> int:
        """Return the time this provider waits before killing the task.

        Returns:
            The plan's grace budget.

        """
        return self.plan().grace_seconds

    def build_app(self) -> object:
        """Build the Modal app the plan describes.

        Returns:
            The SDK's app object (or the recording stub's namespace in a spec).

        """
        sdk = self._sdk_root()
        plan = self.plan()
        image = sdk.Image.from_registry(plan.image)
        volumes = {
            str(mount.path): sdk.Volume.from_name(
                f"{plan.function}-{mount.path.name}", create_if_missing=True
            )
            for mount in plan.mounts
        }
        app = sdk.App(plan.function)
        app.function(
            image=image,
            gpu=plan.gpu,
            volumes=volumes,
            secrets=[sdk.Secret.from_name(self._settings.compute_secret_name)],
            timeout=plan.timeout_seconds,
            retries=plan.retries,
            concurrency_limit=plan.concurrency,
            graceful_shutdown_timeout=plan.grace_seconds,
        )(_run_worker)
        return app

    def _sdk_root(self) -> _Sdk:
        """Return the injected SDK, or import the vendor package on first use.

        Returns:
            The SDK root the adapter builds on.

        """
        if self._sdk is not None:
            return cast("_Sdk", self._sdk)
        return cast("_Sdk", importlib.import_module(SDK_MODULE))
