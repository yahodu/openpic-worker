"""The compute-provider factory: ``COMPUTE_PROVIDER`` selects the one adapter.

Contract: `docs/CONVENTIONS.md` §7 (one environment variable selects the vendor; a
backing service sits behind a port) and §6.2 (``info`` is one line per lifecycle
fact). The factory logs one ``compute.provider.selected`` line naming the provider,
the GPU class and the function — never a token, an app id or an endpoint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.adapters.compute.local import LocalComputeProvider
from openpic_worker.adapters.compute.modal import ModalComputeProvider
from openpic_worker.adapters.compute.vastai import VastaiComputeProvider

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.compute import ComputeProvider

__all__ = ["PROVIDER_READY_EVENT", "get_compute_provider"]

#: The one info line a resolved provider writes (conventions §6.4).
PROVIDER_READY_EVENT = "compute.provider.selected"


def get_compute_provider(settings: Settings, *, logger: Logger) -> ComputeProvider:
    """Build the adapter ``COMPUTE_PROVIDER`` names and log it once.

    Args:
        settings: The validated environment.
        logger: The port the one startup line is written on.

    Returns:
        The adapter for the configured provider.

    Raises:
        ValueError: When the provider set grows past an adapter the factory builds.

    """
    if settings.compute_provider == "local":
        provider: ComputeProvider = LocalComputeProvider(settings)
    elif settings.compute_provider == "modal":
        provider = ModalComputeProvider(settings)
    elif settings.compute_provider == "vastai":
        provider = VastaiComputeProvider(settings)
    else:
        # ``Providers`` is closed and rejected at the settings door, so this is
        # unreachable; it raises so a fourth value cannot silently become Vast.ai.
        message = f"unknown compute provider {settings.compute_provider!r}"
        raise ValueError(message)
    logger.info(
        PROVIDER_READY_EVENT,
        provider=provider.name,
        gpu=settings.compute_gpu_class,
        function=settings.compute_app_name,
    )
    return provider
