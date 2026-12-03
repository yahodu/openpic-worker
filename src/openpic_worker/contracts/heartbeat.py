"""The heartbeat request and its response, the worker's configuration channel.

Contract: `docs/API Contract.md` §10.3.2. The request is a strict snapshot of the
worker's own state. The response is the config channel a model promotion and a
pause travel on, so it is read leniently and a field the server adds cannot
break a running worker.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pydantic import model_serializer

from openpic_worker.contracts._base import ReadModel, WriteModel
from openpic_worker.contracts.ids import SpaceKey
from openpic_worker.contracts.work_items import ModelKeys

if TYPE_CHECKING:
    from pydantic import SerializerFunctionWrapHandler

__all__ = ["GpuState", "HeartbeatRequest", "HeartbeatResponse", "QueueDepth"]


class QueueDepth(WriteModel):
    """The observed broker depth per logical queue (contract §10.3.2)."""

    selfie: int
    image: int


class GpuState(WriteModel):
    """The observed GPU state in one heartbeat (contract §10.3.2)."""

    present: bool
    utilization_percent: int
    memory_used_mb: int


class HeartbeatRequest(WriteModel):
    """The heartbeat body: the worker's own state, shape-exact (contract §10.3.2).

    ``queue_depth_observed`` is absent when a queue read failed: an unmeasured
    value is omitted rather than sent as zero (ADR-0014). The shipped control
    plane validates the key as optional, so absence is the spelling that travels.
    """

    worker_id: str
    version: str
    model_keys: ModelKeys
    in_flight: int
    capacity: int
    throughput_per_min: int
    queue_depth_observed: QueueDepth | None = None
    gpu: GpuState

    @model_serializer(mode="wrap")
    def _omit_an_unknown_depth(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Drop the depth key when no reading exists, in either dump spelling.

        Args:
            handler: The default serialiser, which owns aliases and dump mode.

        Returns:
            The body without ``queueDepthObserved`` when the depth is unknown.

        """
        body = cast("dict[str, object]", handler(self))
        if self.queue_depth_observed is None:
            body.pop("queueDepthObserved", None)
            body.pop("queue_depth_observed", None)
        return body


class HeartbeatResponse(ReadModel):
    """The heartbeat response, read as the configuration channel (contract §10.3.2)."""

    acknowledged: bool
    active_space_key: SpaceKey
    lease_minutes: int
    max_attempts: int
    pause_requested: bool
