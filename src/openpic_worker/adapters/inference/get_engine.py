"""The engine factory: the backend ``INFERENCE_BACKEND`` selects (conventions §7).

The boot builds one engine per process and passes it into the arms, so no arm can
construct its own engine, executor or download. The device decision is made here,
once, from the host's probe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.adapters.inference.fake import FakeInferenceEngine
from openpic_worker.adapters.inference.onnx import OnnxInferenceEngine
from openpic_worker.contracts.inference import Device
from openpic_worker.inference.device import select_device

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.inference import DeviceProbe, InferencePort

__all__ = ["build_engine"]


def build_engine(settings: Settings, *, logger: Logger, probe: DeviceProbe) -> InferencePort:
    """Build the one engine this process runs, on the device the probe allows.

    Args:
        settings: The validated environment, naming the backend and the device.
        logger: The port the CPU-fallback and failed-release lines are written on.
        probe: The host's device probe.

    Returns:
        The engine for ``INFERENCE_BACKEND``, reporting the selected device.

    """
    device = select_device(
        Device.cuda if settings.compute_gpu else Device.cpu, probe=probe, logger=logger
    )
    if settings.inference_backend == "fake":
        return FakeInferenceEngine(device=device)
    return OnnxInferenceEngine(device=device, logger=logger)
