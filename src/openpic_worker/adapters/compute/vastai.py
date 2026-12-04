"""The Vast.ai adapter: one instance specification, rendered and never executed.

Contract: `docs/CONVENTIONS.md` §7 (every knob comes from the environment, and the
GPU host sits behind the compute port selected by ``COMPUTE_PROVIDER``), §9 (a
credential never reaches an image layer, a command line or a log line) and
`docs/adr/ADR-0021` (the compute swap conformance suite and the Vast.ai adapter).

The adapter is a renderer: it turns the resolved plan and the configuration into
the vector an operator runs once, as the provider-swap runbook (OP-182) describes.
Rendering is a pure value, so CI asserts the deployment shape with no account, no
offer id and no CLI installed, and the worker never shells out during a run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.compute.plan import resolve_plan

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.ports.compute import ComputeMount, ComputePlan

__all__ = ["VastaiComputeProvider"]


class VastaiComputeProvider:
    """The Vast.ai runtime: the plan, plus the instance specification it renders."""

    name = "vastai"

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

    def offer_filters(self) -> tuple[str, ...]:
        """Return the ``vastai search offers`` filters an operator can use.

        One process per GPU is a policy constant, and a CPU deployment asks for no
        accelerator at all, so it must not rent a GPU it cannot use.

        Returns:
            The filter values, in the order the offer query reads them.

        """
        if not self._settings.compute_gpu:
            return ("num_gpus=0",)
        return (f"gpu_name={self._settings.compute_gpu_class}", "num_gpus=1")

    def render_command(self, offer_id: str) -> tuple[str, ...]:
        """Render the ``vastai create instance`` vector for one operator-chosen offer.

        The offer is the operator's decision with a price attached, so it is an
        argument. The env clause names the plan's secrets and the configured ports
        and assigns no value, so no credential reaches the command line (§9).

        Args:
            offer_id: The offer the operator rents.

        Returns:
            The argument vector, asserted exactly because an operator pastes it.

        """
        plan = self.plan()
        clause = [f"-e {name}" for name in plan.secrets]
        clause.extend(f"-p {port}:{port}" for port in self._settings.compute_ports)
        return (
            "vastai",
            "create",
            "instance",
            offer_id,
            "--image",
            plan.image,
            "--disk",
            str(self._settings.compute_disk_gb),
            "--ssh",
            "--direct",
            "--env",
            " ".join(clause),
            "--onstart-cmd",
            " ".join(plan.entrypoint),
        )
