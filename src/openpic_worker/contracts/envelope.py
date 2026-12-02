"""The queue envelope: the ten pointer fields of the queue message.

Contract: `docs/API Contract.md` §10.4. The message is a pointer: no payload, no
URL, no embedding and no broker id in any domain field, so a message may wait an
hour without going stale. The ten keys serve all three kinds; for
``kind: match_incremental`` the ``id`` carries the attendee's **profileId** in
place of a media id, and the message triggers a re-run of that attendee's vector
search. Two queues are drained strictly in priority order, ``q:selfie`` first.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, field_validator

from openpic_worker.contracts._base import WriteModel
from openpic_worker.contracts.ids import ObjectIdHex, SpaceKey, UtcDateTime

__all__ = [
    "Priority",
    "QueueEnvelope",
    "QueueKind",
    "UnsupportedEnvelopeVersionError",
    "default_priority_for",
    "queue_key_for",
]


class QueueKind(StrEnum):
    """The three work kinds §10.4 defines."""

    event_image = "event_image"
    selfie = "selfie"
    match_incremental = "match_incremental"


class Priority(StrEnum):
    """The closed priority pair §10.4 defines."""

    high = "high"
    normal = "normal"


class UnsupportedEnvelopeVersionError(Exception):
    """An envelope version the worker cannot read; ``code`` is the stable signal."""

    def __init__(self, version: int) -> None:
        """Record the version that arrived.

        Args:
            version: The unknown envelope version.

        """
        self.version = version
        self.code = "unsupported_envelope_version"
        super().__init__(f"cannot read queue envelope version {version}")


class QueueEnvelope(WriteModel):
    """The queue message the control plane enqueues (contract §10.4).

    Strict and frozen: an unknown key — a URL, a payload, an embedding or a
    broker message id — is refused, and a consumer cannot rewrite the pointer.
    """

    v: int
    kind: QueueKind
    id: ObjectIdHex
    tenant_id: ObjectIdHex
    event_id: ObjectIdHex
    priority: Priority
    space_key: SpaceKey
    enqueued_at: UtcDateTime
    attempt: int = Field(ge=0)
    trace_id: str

    @field_validator("v")
    @classmethod
    def _version_one_only(cls, value: int) -> int:
        """Refuse a version the worker cannot read, so the caller nacks and alerts.

        Args:
            value: The envelope version.

        Returns:
            ``1``, the only version this worker reads.

        Raises:
            UnsupportedEnvelopeVersionError: When the version is not ``1``.

        """
        if value != 1:
            raise UnsupportedEnvelopeVersionError(value)
        return value


_QUEUE_BY_PRIORITY: dict[Priority, str] = {
    Priority.high: "q:selfie",
    Priority.normal: "q:image",
}

_DEFAULT_PRIORITY_BY_KIND: dict[QueueKind, Priority] = {
    QueueKind.selfie: Priority.high,
    QueueKind.event_image: Priority.normal,
    QueueKind.match_incremental: Priority.high,
}


def queue_key_for(priority: Priority) -> str:
    """Return the queue a message of this priority belongs to.

    Args:
        priority: The message's priority.

    Returns:
        ``q:selfie`` for high priority and ``q:image`` for normal.

    """
    return _QUEUE_BY_PRIORITY[priority]


def default_priority_for(kind: QueueKind) -> Priority:
    """Return the priority a work kind is enqueued with when none is stated.

    The shipped control plane derives the same way: an incremental match re-run
    is enqueued ``high`` (`openpic-webapp` ``apps/web/src/server/jobs/pipeline-sweep.ts``),
    and only a batch image drains on ``q:image``.

    Args:
        kind: The work kind.

    Returns:
        High for a selfie or an incremental re-run, normal for a batch image.

    """
    return _DEFAULT_PRIORITY_BY_KIND[kind]
