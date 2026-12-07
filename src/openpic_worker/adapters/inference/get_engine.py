"""The engine factory: the backend ``INFERENCE_BACKEND`` selects (conventions §7).

The boot builds one engine per process and passes it into the arms, so no arm can
construct its own engine, executor or download. The device decision is made here,
once, from the host's probe.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, cast

from openpic_worker.adapters.inference.fake import FakeInferenceEngine
from openpic_worker.adapters.inference.onnx import OnnxInferenceEngine
from openpic_worker.contracts.inference import Device
from openpic_worker.inference.device import select_device

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.inference import DeviceProbe, InferencePort

__all__ = ["OnnxDeviceProbe", "build_engine"]

#: The provider the vendor runtime reports when a CUDA device is usable.
_CUDA_PROVIDER = "CUDAExecutionProvider"


class OnnxDeviceProbe:
    """The production probe: the devices the vendor runtime reports as available.

    The probe is only read when an accelerator is requested (``COMPUTE_GPU``), so
    a CPU deployment never imports the vendor runtime through it. A host without
    the optional extra reports no accelerator, which is the documented CPU
    fallback and not a guess.
    """

    def available_devices(self) -> frozenset[Device]:
        """Return the devices this host can run the engine on.

        Returns:
            The CPU always, and CUDA when the vendor runtime reports its provider;
            an empty set's accelerator is never claimed (ADR-0019).

        """
        try:
            runtime = importlib.import_module("onnxruntime")
        except ImportError:
            return frozenset({Device.cpu})
        providers = cast("tuple[str, ...]", tuple(runtime.get_available_providers()))
        if _CUDA_PROVIDER in providers:
            return frozenset({Device.cpu, Device.cuda})
        return frozenset({Device.cpu})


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
