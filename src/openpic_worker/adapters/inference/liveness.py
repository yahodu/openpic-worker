"""The liveness adapter the fake backend provides, and the real backend's refusal.

Contract: `docs/CONVENTIONS.md` §3 (every test exercises the inference port through
a fake backend) and §7 (a backend sits behind a port selected by the environment),
plus `docs/API Contract.md` §10.3.3 (``liveness_failed`` is terminal) and ADR-0026
(a liveness verdict is a property of the photograph).

The fake backend answers one deterministic pass, derived from nothing, so a
hermetic suite can drive the selfie arm without a model file. No liveness backend
is provisioned for the real engine yet: `openpic_worker.inference.registry` has no
liveness role, so the real adapter refuses every check with `ModelLoadFailed`
rather than passing a spoofed face. That refusal is retryable, so the item is
reported on the failed arm instead of pretending a check that never ran.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.report import SelfieReportLiveness
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.pipeline.liveness import LivenessSeam

__all__ = ["FAKE_LIVENESS_SCORE", "FakeLiveness", "UnprovisionedLiveness", "build_liveness"]

#: The score the fake backend reports; inside the contract's ``[0, 1]`` range.
FAKE_LIVENESS_SCORE = 1.0

#: The one reason a real-backend check is refused with; it names no path.
_LIVENESS_UNAVAILABLE = "no liveness backend is provisioned for the onnxruntime engine"


class FakeLiveness:
    """The fake backend's check: one deterministic pass, no model and no device."""

    async def check(self, image: bytes) -> SelfieReportLiveness:
        """Answer the passed verdict for the photograph the gate accepted.

        Args:
            image: The decoded, stripped working copy; unused, because the fake
                derives no measurement from it.

        Returns:
            The one deterministic pass verdict.

        """
        del image
        return SelfieReportLiveness(passed=True, score=FAKE_LIVENESS_SCORE)


class UnprovisionedLiveness:
    """The real engine's check: refuse loudly, because no backend is provisioned."""

    async def check(self, image: bytes) -> SelfieReportLiveness:
        """Refuse the check the real engine cannot run.

        Args:
            image: The decoded, stripped working copy; unused.

        Raises:
            ModelLoadFailed: Always, so the taxonomy reports ``model_load_failed``
                instead of a verdict that was never measured (ADR-0014).

        """
        del image
        raise ModelLoadFailed(_LIVENESS_UNAVAILABLE)


def build_liveness(settings: Settings) -> LivenessSeam:
    """Build the liveness seam the configured inference backend can serve.

    Args:
        settings: The validated environment, naming the backend.

    Returns:
        The fake backend's deterministic pass, or the real engine's refusal.

    """
    if settings.inference_backend == "fake":
        return FakeLiveness()
    return UnprovisionedLiveness()
