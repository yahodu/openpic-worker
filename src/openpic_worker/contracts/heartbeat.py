"""The heartbeat request and its response, the worker's configuration channel.

Contract: `docs/API Contract.md` §10.3.2. The request is a strict snapshot of the
worker's own state. The response is the config channel a model promotion and a
pause travel on, so it is read leniently and a field the server adds cannot
break a running worker.
"""

from __future__ import annotations

from openpic_worker.contracts._base import ReadModel, WriteModel
from openpic_worker.contracts.ids import SpaceKey
from openpic_worker.contracts.work_items import ModelKeys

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
    """The heartbeat body: the worker's own state, shape-exact (contract §10.3.2)."""

    worker_id: str
    version: str
    model_keys: ModelKeys
    in_flight: int
    capacity: int
    throughput_per_min: int
    queue_depth_observed: QueueDepth
    gpu: GpuState


class HeartbeatResponse(ReadModel):
    """The heartbeat response, read as the configuration channel (contract §10.3.2)."""

    acknowledged: bool
    active_space_key: SpaceKey
    lease_minutes: int
    max_attempts: int
    pause_requested: bool
