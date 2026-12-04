"""The device decision: prefer the accelerator, degrade to CPU with one warning.

Contract: `docs/CONVENTIONS.md` §6.2 (``warn`` is "degraded but continuing: CPU
fallback") and §6.4 (the event is ``inference.cpu_fallback``), and `docs/API
Contract.md` §10.3.2, where the device is reported as ``gpu.present`` — a host that
silently believed it had a GPU would report a lie to the heartbeat.

The fallback is a decision with a reason, so it is logged once, at ``warn``, naming
why. An explicitly requested CPU run is a choice and stays silent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.inference import Device

if TYPE_CHECKING:
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.inference import DeviceProbe

__all__ = ["CPU_FALLBACK_EVENT", "NO_DEVICE_REASON", "select_device"]

#: The one event a downgrade emits (conventions §6.4).
CPU_FALLBACK_EVENT = "inference.cpu_fallback"

#: The reason a host with no accelerator reports: the device is absent, not broken.
NO_DEVICE_REASON = "no_cuda_device"


def select_device(requested: Device, *, probe: DeviceProbe, logger: Logger) -> Device:
    """Return the device the engine runs on, logging one fallback when it degrades.

    Determinism contract: it depends only on the requested device and the probe's
    answer, which is what makes the heartbeat's ``gpu.present`` reproducible. It has
    no cancellation behaviour: it never awaits.

    Args:
        requested: The device ``COMPUTE_PROVIDER`` asks for.
        probe: The host's device probe.
        logger: The port the one fallback is reported through.

    Returns:
        The requested device when it is present or explicitly the CPU, otherwise the
        CPU after one ``warn`` naming ``no_cuda_device``.

    """
    if requested is Device.cpu or requested in probe.available_devices():
        return requested
    logger.log(
        "warn",
        CPU_FALLBACK_EVENT,
        reason=NO_DEVICE_REASON,
        requested=requested.value,
        selected=Device.cpu.value,
    )
    return Device.cpu
