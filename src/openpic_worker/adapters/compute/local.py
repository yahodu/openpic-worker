"""The local provider: the worker runs in this process, as the compose stack does.

Contract: `docs/CONVENTIONS.md` §7 (a backing service sits behind a port selected by
environment) and `docs/adr/ADR-0019-the-compute-provider-is-a-port-with-a-pure-plan.md`.
The local runtime renders the same plan as every other provider, so the compose
service and the e2e suite are one configuration away from any GPU host.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker import main
from openpic_worker.compute.plan import resolve_plan

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.ports.compute import ComputeMount, ComputePlan

__all__ = ["LocalComputeProvider"]


class LocalComputeProvider:
    """The runtime of the compose stack: the plan, rendered in the current process."""

    name = "local"

    def __init__(self, settings: Settings) -> None:
        """Bind the provider to the configuration it resolves its plan from.

        Args:
            settings: The validated environment.

        """
        self._settings = settings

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

    def run(self) -> int:
        """Run the worker's entry point in this process.

        Returns:
            The process exit code the entry point resolves to.

        """
        return main()
