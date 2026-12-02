"""Factories for the queue envelope (contract §10.4).

One factory for the ten-field pointer message, plus the wrapper that stamps the
kind's default priority so a generated envelope looks like the one the control
plane enqueues.
"""

from __future__ import annotations

from openpic_worker.contracts.envelope import (
    QueueEnvelope,
    QueueKind,
    default_priority_for,
)
from polyfactory.factories.pydantic_factory import ModelFactory

from ._common import (
    DEFAULT_SEED,
    build,
    instant,
    object_id,
    provide,
    space_key,
)


class QueueEnvelopeFactory(ModelFactory[QueueEnvelope]):
    """A generated queue envelope; every field is a validated §10.4 pointer."""

    __model__ = QueueEnvelope


def _version_one(_factory: type[ModelFactory[QueueEnvelope]]) -> int:
    """Return ``1``, the only envelope version this worker reads (contract §10.4).

    Args:
        _factory: Unused; the signature matches every other provider.

    Returns:
        The version this worker can read.

    """
    return 1


def _default_kind(_factory: type[ModelFactory[QueueEnvelope]]) -> QueueKind:
    """Return a batch image, the kind whose priority an envelope defaults to.

    Args:
        _factory: Unused; the signature matches every other provider.

    Returns:
        ``event_image``.

    """
    return QueueKind.event_image


provide(
    QueueEnvelopeFactory,
    v=_version_one,
    kind=_default_kind,
    id=object_id,
    tenant_id=object_id,
    event_id=object_id,
    space_key=space_key,
    enqueued_at=instant,
)


def build_queue_envelope(*, seed: int = DEFAULT_SEED, **overrides: object) -> QueueEnvelope:
    """Build a validated ``QueueEnvelope``, mirroring contract §10.4.

    The priority is derived from the kind with ``default_priority_for`` unless the
    caller passes one, which is how the control plane stamps a message.

    Args:
        seed: The generation seed; the same seed yields the same envelope.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated envelope.

    """
    kind = QueueKind(overrides.get("kind", QueueKind.event_image))
    overrides.setdefault("priority", default_priority_for(kind))
    return build(QueueEnvelopeFactory, seed=seed, **overrides)
