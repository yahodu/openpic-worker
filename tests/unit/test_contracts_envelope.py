"""U4-U5 — the queue envelope: ten pointer fields, strict, frozen, versioned.

Contract: `docs/API Contract.md` §10.4. The message is a pointer: no payload, no
URL, no embedding and no broker id in a domain field, so a message may wait an
hour without going stale. The two queues are drained in priority order,
``q:selfie`` before ``q:image``.

The envelope does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from contracts_fixtures import (
    ENVELOPE_CONTRACT_FIELDS,
    EVENT_ID,
    IMAGE_ID,
    SPACE_KEY,
    TENANT_ID,
    TRACE_ID,
    envelope_fields,
    error_locations,
)
from openpic_worker.contracts.envelope import (
    Priority,
    QueueEnvelope,
    QueueKind,
    UnsupportedEnvelopeVersionError,
    default_priority_for,
    queue_key_for,
)

pytestmark = pytest.mark.unit


def _envelope(**overrides: object) -> QueueEnvelope:
    """Validate one envelope from the fixture, with overrides applied.

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The validated envelope.

    """
    return QueueEnvelope.model_validate(envelope_fields(**overrides))


class TestEnvelopeShape:
    """U4 — the ten §10.4 fields, each required, each validated, and nothing else."""

    def test_accepts_the_documented_envelope_and_exposes_its_ten_fields(self) -> None:
        """The Python-side names and values are the contract's own."""
        envelope = _envelope()

        assert envelope.v == 1
        assert envelope.kind is QueueKind.event_image
        assert envelope.id == IMAGE_ID
        assert envelope.tenant_id == TENANT_ID
        assert envelope.event_id == EVENT_ID
        assert envelope.priority is Priority.normal
        assert envelope.space_key == SPACE_KEY
        assert envelope.attempt == 1
        assert envelope.trace_id == TRACE_ID
        assert envelope.enqueued_at == datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

    @pytest.mark.parametrize(
        "field",
        ["url", "payload", "embedding", "messageId"],
        ids=["url", "payload", "embedding", "broker-message-id"],
    )
    def test_refuses_an_extra_field_and_names_it(self, field: str) -> None:
        """A pointer message carrying state is drift the worker refuses to guess about."""
        with pytest.raises(ValueError) as refusal:
            _envelope(**{field: "leaked-into-the-envelope"})

        assert field in str(refusal.value), (
            f"the refusal must name the extra field {field!r}, got {refusal.value}"
        )

    @pytest.mark.parametrize("field", ENVELOPE_CONTRACT_FIELDS)
    def test_refuses_an_envelope_that_is_missing_one_of_the_ten_fields(self, field: str) -> None:
        """Every §10.4 field is required; a missing one is a TypeError of the wire."""
        fields = envelope_fields()
        del fields[field]

        with pytest.raises(ValueError) as refusal:
            QueueEnvelope.model_validate(fields)

        reported = error_locations(refusal.value)
        assert (field,) in reported, (
            f"the refusal must name the missing field {field!r}, got {reported}"
        )

    def test_is_frozen_so_a_consumer_cannot_rewrite_the_pointer(self) -> None:
        """A handler must not be able to edit the envelope it was handed."""
        envelope = _envelope()

        with pytest.raises(ValueError):
            envelope.attempt = 2

    @pytest.mark.parametrize(
        ("kind", "member"),
        [
            ("event_image", QueueKind.event_image),
            ("selfie", QueueKind.selfie),
            ("match_incremental", QueueKind.match_incremental),
        ],
    )
    def test_accepts_the_three_documented_kinds(self, kind: str, member: QueueKind) -> None:
        """``kind`` is the closed union of the two media arms and the incremental match."""
        assert _envelope(kind=kind).kind is member

    def test_refuses_a_kind_outside_the_closed_union(self) -> None:
        """A kind the worker does not know is a nack, never a best guess."""
        with pytest.raises(ValueError) as refusal:
            _envelope(kind="attendee")

        assert ("kind",) in error_locations(refusal.value)

    @pytest.mark.parametrize(
        ("priority", "member"), [("high", Priority.high), ("normal", Priority.normal)]
    )
    def test_accepts_the_two_documented_priorities(self, priority: str, member: Priority) -> None:
        """``priority`` is the closed pair §10.4 defines."""
        assert _envelope(priority=priority).priority is member

    def test_refuses_a_priority_outside_the_closed_pair(self) -> None:
        """There is no ``urgent``: an unknown priority is refused, not mapped."""
        with pytest.raises(ValueError) as refusal:
            _envelope(priority="urgent")

        assert ("priority",) in error_locations(refusal.value)

    @pytest.mark.parametrize("attempt", [0, 1, 5])
    def test_accepts_a_non_negative_attempt(self, attempt: int) -> None:
        """The attempt counter starts at zero and only rises."""
        assert _envelope(attempt=attempt).attempt == attempt

    def test_refuses_a_negative_attempt_and_names_the_field(self) -> None:
        """A negative counter cannot have come from the control plane."""
        with pytest.raises(ValueError) as refusal:
            _envelope(attempt=-1)

        assert ("attempt",) in error_locations(refusal.value)

    def test_refuses_a_plain_string_where_the_contract_says_object_id(self) -> None:
        """A model that accepts ``str`` for an id is a defect, so ``id`` is refused."""
        with pytest.raises(ValueError) as refusal:
            _envelope(id="6704AA000000000000000003")

        assert error_locations(refusal.value) == [("id",)]
        assert "must be exactly 24 lowercase hexadecimal characters" in str(refusal.value)

    def test_refuses_a_space_key_that_is_not_a_snake_token(self) -> None:
        """The space key becomes a vector path and an index-name fragment."""
        with pytest.raises(ValueError) as refusal:
            _envelope(spaceKey="arcface-r100-512")

        assert ("spaceKey",) in error_locations(refusal.value)


class TestQueueRouting:
    """U4 — which queue a message goes to, and the priority a kind defaults to."""

    @pytest.mark.parametrize(
        ("priority", "queue_key"),
        [(Priority.high, "q:selfie"), (Priority.normal, "q:image")],
    )
    def test_a_priority_maps_to_one_queue(self, priority: Priority, queue_key: str) -> None:
        """``q:selfie`` is drained before ``q:image``, because an attendee is waiting."""
        assert queue_key_for(priority) == queue_key

    @pytest.mark.parametrize(
        ("kind", "priority"),
        [
            (QueueKind.selfie, Priority.high),
            (QueueKind.event_image, Priority.normal),
            (QueueKind.match_incremental, Priority.high),
        ],
    )
    def test_a_kind_has_one_default_priority(self, kind: QueueKind, priority: Priority) -> None:
        """Both attendee-facing kinds are high; only a batch image can wait.

        The shipped control plane derives the same way: it enqueues an incremental
        re-run with ``priority: "high"`` (`openpic-webapp`
        ``apps/web/src/server/jobs/pipeline-sweep.ts:320``) and its
        ``defaultPriorityFor`` returns ``high`` for every kind but ``event_image``
        (``apps/web/src/server/queue/envelope.ts:70``).
        """
        assert default_priority_for(kind) is priority


class TestVersionGate:
    """U5 — an envelope version the worker does not know is refused loudly."""

    @pytest.mark.parametrize("version", [0, 2, 99])
    def test_refuses_a_version_other_than_one(self, version: int) -> None:
        """An unknown ``v`` is a nack and an alert, never a best-effort parse."""
        with pytest.raises(UnsupportedEnvelopeVersionError) as refusal:
            _envelope(v=version)

        assert refusal.value.version == version

    def test_the_signal_names_the_version_it_could_not_read(self) -> None:
        """An operator reading the alert must see which version arrived."""
        with pytest.raises(UnsupportedEnvelopeVersionError) as refusal:
            _envelope(v=2)

        assert "2" in str(refusal.value)

    def test_the_signal_carries_a_stable_code(self) -> None:
        """The caller branches on a code, not on a message."""
        with pytest.raises(UnsupportedEnvelopeVersionError) as refusal:
            _envelope(v=2)

        assert refusal.value.code == "unsupported_envelope_version"

    def test_the_signal_is_not_a_validation_error(self) -> None:
        """A caller must be able to tell "nack and alert" from "the field is malformed"."""
        with pytest.raises(UnsupportedEnvelopeVersionError) as refusal:
            _envelope(v=2)

        assert not isinstance(refusal.value, ValueError)
