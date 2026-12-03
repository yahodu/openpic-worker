"""The counters the heartbeat reports, and the two samples it may not invent.

Contract: `docs/API Contract.md` §10.3.2 (``inFlight``, ``capacity``,
``throughputPerMin``, ``queueDepthObserved`` and ``gpu``) and the card's U8/U9: an
unmeasured value is absent, and an absent device is ``present: false`` with
zeroed counters — never a fabricated number.

The scheduler updates the counters; the heartbeat reads them. The queue depth and
the GPU sample each come from their own adapter, and each failure has one
documented spelling: an unreadable depth is ``None`` with one ``warn`` naming the
queue key, and a failing sampler is the zeroed sample with one ``warn``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from openpic_worker.contracts.heartbeat import GpuState, QueueDepth
from openpic_worker.ports.queue import QueueError

if TYPE_CHECKING:
    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock

__all__ = ["GpuSampler", "WorkerMetrics"]

#: The two logical queues the depth is read for, selfie first (contract §10.4).
_SELFIE_QUEUE = "q:selfie"
_IMAGE_QUEUE = "q:image"

#: The window ``throughputPerMin`` counts completions over, in seconds.
_THROUGHPUT_WINDOW_SECONDS = 60.0

_DEPTH_UNKNOWN_EVENT = "worker.heartbeat.depth_unknown"
_GPU_UNKNOWN_EVENT = "worker.heartbeat.gpu_unknown"


class GpuSampler(Protocol):
    """The compute-provider adapter's one reading."""

    def sample(self) -> GpuState:
        """Return one GPU sample, or raise when the device cannot be read.

        Returns:
            The validated sample the heartbeat reports.

        """
        ...


class DepthSource(Protocol):
    """The queue port's depth read, which the heartbeat observes."""

    async def depth(self, queue_key: str) -> int:
        """Return how many payloads wait on one key.

        Args:
            queue_key: The key to measure.

        Returns:
            The key's depth.

        """
        ...


def _absent_gpu() -> GpuState:
    """Return the documented no-device sample: absent, with both counters zero.

    Returns:
        A fresh ``GpuState`` no caller can mutate another's copy of.

    """
    return GpuState(present=False, utilization_percent=0, memory_used_mb=0)


class WorkerMetrics:
    """In-flight count, capacity, throughput window, queue depth and GPU sample."""

    def __init__(
        self,
        *,
        capacity: int,
        queue: DepthSource,
        clock: Clock,
        logger: Logger,
        gpu: GpuSampler | None = None,
    ) -> None:
        """Bind the scheduler's counters and the two samples' sources.

        Args:
            capacity: How many items the worker may hold in flight.
            queue: The queue port the depth is read through.
            clock: The clock the throughput window is measured on.
            logger: The port a failed read is warned on.
            gpu: The compute-provider sampler; ``None`` is the no-device worker.

        """
        self._capacity = capacity
        self._queue = queue
        self._clock = clock
        self._logger = logger
        self._gpu = gpu
        self._in_flight = 0
        self._completions: list[float] = []

    @property
    def in_flight(self) -> int:
        """Return how many items the scheduler holds in flight right now."""
        return self._in_flight

    @property
    def capacity(self) -> int:
        """Return how many items the scheduler may hold in flight."""
        return self._capacity

    @property
    def throughput_per_min(self) -> int:
        """Return how many items completed in the last minute of clock time."""
        window_start = self._clock.monotonic() - _THROUGHPUT_WINDOW_SECONDS
        self._completions = [at for at in self._completions if at >= window_start]
        return len(self._completions)

    def set_in_flight(self, count: int) -> None:
        """Record the scheduler's current in-flight count.

        Args:
            count: The items in flight after the scheduler's last decision.

        """
        self._in_flight = count

    def record_completion(self) -> None:
        """Record one completed item against the throughput window."""
        self._completions.append(self._clock.monotonic())

    async def observe_queue_depth(self) -> QueueDepth | None:
        """Read both queue depths, selfie first, or report the pair as unknown.

        The pair is one value: a failed read drops the whole field, so no
        consumer reads a map that is silently missing a queue.

        Returns:
            The observed depth, or ``None`` after one ``warn`` naming the key
            whose read failed.

        """
        counts: dict[str, int] = {}
        for queue_key, name in ((_SELFIE_QUEUE, "selfie"), (_IMAGE_QUEUE, "image")):
            try:
                counts[name] = await self._queue.depth(queue_key)
            except QueueError:
                self._logger.log("warn", _DEPTH_UNKNOWN_EVENT, queueKey=queue_key)
                return None
        return QueueDepth(**counts)

    def gpu_state(self) -> GpuState:
        """Return the GPU sample, degrading a missing or failing device to zeros.

        Returns:
            The sampler's reading, or the documented no-device sample after one
            ``warn`` when the sampler raised.

        """
        if self._gpu is None:
            return _absent_gpu()
        try:
            return self._gpu.sample()
        except Exception:
            self._logger.log("warn", _GPU_UNKNOWN_EVENT)
            return _absent_gpu()
