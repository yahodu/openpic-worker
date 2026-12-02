"""Factories for the heartbeat request and its configuration response (contract §10.3.2).

The request is a strict snapshot of the worker's own state; the response is the
lenient configuration channel, so its space key is a validated ``SpaceKey``.
"""

from __future__ import annotations

from openpic_worker.contracts.heartbeat import (
    GpuState,
    HeartbeatRequest,
    HeartbeatResponse,
    QueueDepth,
)
from polyfactory.factories.pydantic_factory import ModelFactory

from ._common import DEFAULT_SEED, build, provide, space_key


class QueueDepthFactory(ModelFactory[QueueDepth]):
    """A generated broker-depth reading; both counts are plain integers."""

    __model__ = QueueDepth


class GpuStateFactory(ModelFactory[GpuState]):
    """A generated GPU reading; a boolean flag and two plain integers."""

    __model__ = GpuState


class HeartbeatRequestFactory(ModelFactory[HeartbeatRequest]):
    """A generated heartbeat body, shape-exact as contract §10.3.2 requires."""

    __model__ = HeartbeatRequest


class HeartbeatResponseFactory(ModelFactory[HeartbeatResponse]):
    """A generated heartbeat response, read leniently as the configuration channel."""

    __model__ = HeartbeatResponse


provide(
    HeartbeatResponseFactory,
    active_space_key=space_key,
)


def build_queue_depth(*, seed: int = DEFAULT_SEED, **overrides: object) -> QueueDepth:
    """Build a validated ``QueueDepth``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated reading.

    """
    return build(QueueDepthFactory, seed=seed, **overrides)


def build_gpu_state(*, seed: int = DEFAULT_SEED, **overrides: object) -> GpuState:
    """Build a validated ``GpuState``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated reading.

    """
    return build(GpuStateFactory, seed=seed, **overrides)


def build_heartbeat_request(*, seed: int = DEFAULT_SEED, **overrides: object) -> HeartbeatRequest:
    """Build a validated ``HeartbeatRequest``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated request.

    """
    return build(HeartbeatRequestFactory, seed=seed, **overrides)


def build_heartbeat_response(*, seed: int = DEFAULT_SEED, **overrides: object) -> HeartbeatResponse:
    """Build a validated ``HeartbeatResponse``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated response.

    """
    return build(HeartbeatResponseFactory, seed=seed, **overrides)
