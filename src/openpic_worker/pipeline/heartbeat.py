"""The heartbeat task: one beat per configured interval, and its degradation paths.

Contract: `docs/API Contract.md` §10.3.2 — the request body is a strict snapshot
of the worker's own state, sent every ``HEARTBEAT_SECONDS``, and the answer is the
worker's configuration channel — and `docs/CONVENTIONS.md` §3 (the cadence is
measured on the injected clock), §6.4 (the event names) and §7 (the interval is a
setting, never a literal).

A failed beat is one ``warn`` per outage, not per tick, and the loop never exits:
the last known configuration stays in force until an answer replaces it. A 2xx
body outside the pinned shape is already one ``error contract.upstream_drift``
from the client, so this module adds no second line.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from openpic_worker.contracts.heartbeat import HeartbeatRequest
from openpic_worker.ports.internal_api import InternalApiError, UpstreamContractError

if TYPE_CHECKING:
    from asyncio import Event

    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.contracts.heartbeat import GpuState, HeartbeatResponse, QueueDepth
    from openpic_worker.contracts.work_items import ModelKeys
    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock
    from openpic_worker.runtime.config_channel import ConfigChannel
    from openpic_worker.runtime.metrics import WorkerMetrics

__all__ = ["HeartbeatService", "build_heartbeat_body"]

#: The route name the client signs the beat against, and the outage line.
_ROUTE = "heartbeat"
_FAILED_EVENT = "worker.heartbeat.failed"


def build_heartbeat_body(
    *,
    worker_id: str,
    version: str,
    model_keys: ModelKeys,
    in_flight: int,
    capacity: int,
    throughput_per_min: int,
    queue_depth: QueueDepth | None,
    gpu: GpuState,
) -> HeartbeatRequest:
    """Build the heartbeat body as a pure function of the worker's own state.

    Args:
        worker_id: The boot's one worker id; never re-derived here.
        version: The deployment version the worker reports.
        model_keys: The two face-model keys in force.
        in_flight: How many items the scheduler holds in flight.
        capacity: How many items it may hold in flight.
        throughput_per_min: Completions in the last minute of clock time.
        queue_depth: The observed depth, or ``None`` when a read failed, which
            omits the key rather than sending a zero (ADR-0014).
        gpu: The observed GPU state, or the documented no-device sample.

    Returns:
        The validated request body, in the documented shape.

    """
    return HeartbeatRequest(
        worker_id=worker_id,
        version=version,
        model_keys=model_keys,
        in_flight=in_flight,
        capacity=capacity,
        throughput_per_min=throughput_per_min,
        queue_depth_observed=queue_depth,
        gpu=gpu,
    )


class HeartbeatService:
    """The scheduled heartbeat: beat, wait the configured interval, repeat.

    Every seam is injected, so a spec drives the cadence, the control plane and
    the configuration channel by hand and never waits for real time.
    """

    def __init__(
        self,
        *,
        worker_id: str,
        version: str,
        model_keys: ModelKeys,
        client: InternalApiClient,
        channel: ConfigChannel,
        metrics: WorkerMetrics,
        logger: Logger,
        clock: Clock,
        interval_seconds: int,
    ) -> None:
        """Bind the body's inputs, the transport, the channel and the cadence.

        Args:
            worker_id: The boot's one worker id.
            version: The deployment version.
            model_keys: The two face-model keys in force.
            client: The signed client one beat is posted through.
            channel: The live configuration the answer is applied to.
            metrics: The counters and the two samples the body is built from.
            logger: The port the outage and the samples are logged on.
            clock: The clock the interval is awaited through.
            interval_seconds: ``HEARTBEAT_SECONDS``; never a literal here.

        """
        self._worker_id = worker_id
        self._version = version
        self._model_keys = model_keys
        self._client = client
        self._channel = channel
        self._metrics = metrics
        self._logger = logger
        self._clock = clock
        self._interval_seconds = interval_seconds
        self._failing = False

    async def beat(self) -> bool:
        """Send one heartbeat and apply its answer to the live configuration.

        Returns:
            ``True`` when the answer changed the configuration, ``False`` for an
            unchanged answer, a refused one or a failed beat.

        """
        body = build_heartbeat_body(
            worker_id=self._worker_id,
            version=self._version,
            model_keys=self._model_keys,
            in_flight=self._metrics.in_flight,
            capacity=self._metrics.capacity,
            throughput_per_min=self._metrics.throughput_per_min,
            queue_depth=await self._metrics.observe_queue_depth(),
            gpu=self._metrics.gpu_state(),
        )
        try:
            answer = await self._client.post_signed(_ROUTE, body)
        except UpstreamContractError:
            # The client already logged the one contract.upstream_drift line.
            return False
        except InternalApiError:
            if not self._failing:
                self._logger.log("warn", _FAILED_EVENT)
                self._failing = True
            return False
        self._failing = False
        return await self._channel.apply(cast("HeartbeatResponse", answer))

    async def run(self, *, stop: Event) -> None:
        """Beat until ``stop`` is set, waiting the configured interval between beats.

        Cancellation propagates: the wait is a clock sleep that never absorbs
        ``CancelledError``, so no beat follows a shutdown.

        Args:
            stop: The shutdown signal the loop checks before every beat.

        """
        while not stop.is_set():
            await self.beat()
            await self._clock.sleep(self._interval_seconds)
