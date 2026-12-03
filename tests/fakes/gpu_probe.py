"""The GPU sampler doubles: one reporting a device, one raising, and the absence of both.

Contract: `docs/API Contract.md` §10.3.2 — the heartbeat's ``gpu`` object carries
``present``, ``utilizationPercent`` and ``memoryUsedMb`` — and the card's U9: a
worker with no device reports ``present: false`` with zeroed counters and never an
invented number.

``ProbeGpu`` is a fake, not a mock: it answers the sample the spec bound to it or
raises the failure the spec bound to it, so one seam proves both the reported
shape and the graceful degradation. ``ABSENT_SAMPLE`` is the documented
no-device answer the worker must produce without a sampler at all.
"""

from __future__ import annotations

from openpic_worker.contracts.heartbeat import GpuState

__all__ = ["ABSENT_SAMPLE", "ProbeGpu"]

#: The documented no-device reading: the flag is false and both counters are zero.
ABSENT_SAMPLE = GpuState(present=False, utilization_percent=0, memory_used_mb=0)


class ProbeGpu:
    """A compute-provider double: one bound sample, or one bound failure."""

    def __init__(self, *, state: GpuState | None = None, failure: Exception | None = None) -> None:
        """Bind the reading the sampler answers, or the failure it raises.

        Args:
            state: The reading ``sample`` returns.
            failure: The failure ``sample`` raises instead, unchanged.

        """
        self._state = state if state is not None else ABSENT_SAMPLE
        self._failure = failure
        #: How many times the sampler was asked for a reading.
        self.samples = 0

    def sample(self) -> GpuState:
        """Return the bound reading, or raise the bound failure.

        Returns:
            The validated ``GpuState`` the spec bound.

        Raises:
            Exception: The failure the spec bound, unchanged.

        """
        self.samples += 1
        if self._failure is not None:
            raise self._failure
        return self._state
