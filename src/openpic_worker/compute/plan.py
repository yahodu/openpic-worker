"""Resolve one compute plan from the settings, with no SDK and no network.

The plan is a pure function of `Settings` (conventions §7: config from the
environment only), so CI asserts the deployment shape on a runner with no cloud
account. Every adapter renders this one value, which is what keeps two providers
behaviourally identical; a provider swap is one environment variable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from openpic_worker import __version__
from openpic_worker.contracts.inference import Device
from openpic_worker.ports.compute import CONTAINER_USER, ENTRYPOINT, ComputeMount, ComputePlan

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.ports.compute import Providers

__all__ = ["resolve_plan"]


def resolve_plan(settings: Settings, provider: str, *, device: Device | None = None) -> ComputePlan:
    """Return the validated plan one provider renders from one configuration.

    The function imports no vendor SDK and opens no socket, so the caller may
    assert the deployment shape offline. The grace is the larger of the configured
    provider grace and the worker's own shutdown drain, so a provider kill can
    never precede the SIGTERM drain even when the provider knob is too low.

    The plan's ``gpu`` follows the device the engine selected: a CPU host carries
    ``"cpu"`` rather than the accelerator class it does not have (ADR-0021 item 5).
    With no ``device`` argument the configured ``COMPUTE_GPU`` decides.

    Args:
        settings: The validated environment.
        provider: The runtime name ``COMPUTE_PROVIDER`` selected.
        device: The device the engine selected, or ``None`` to read ``COMPUTE_GPU``.

    Returns:
        The plan for that provider and configuration.

    Raises:
        ValidationError: When the resolved values break the plan contract.

    """
    selected = device if device is not None else _configured_device(settings)
    return ComputePlan(
        provider=cast("Providers", provider),
        image=f"{settings.compute_image_repository}:{__version__}",
        gpu=settings.compute_gpu_class if selected is Device.cuda else Device.cpu.value,
        mounts=(
            ComputeMount(path=settings.model_cache_dir, read_only=False),
            ComputeMount(path=settings.spool_dir, read_only=False),
        ),
        secrets=(settings.compute_secret_name,),
        grace_seconds=max(settings.compute_grace_seconds, settings.shutdown_grace_seconds),
        entrypoint=ENTRYPOINT,
        timeout_seconds=settings.compute_timeout_seconds,
        retries=settings.compute_retries,
        concurrency=settings.max_concurrency,
        function=settings.compute_app_name,
        user=CONTAINER_USER,
        root_filesystem_read_only=True,
    )


def _configured_device(settings: Settings) -> Device:
    """Return the device ``COMPUTE_GPU`` asks for when the engine supplied none.

    Args:
        settings: The validated environment.

    Returns:
        ``Device.cuda`` when the knob asks for the accelerator, otherwise the CPU.

    """
    return Device.cuda if settings.compute_gpu else Device.cpu
