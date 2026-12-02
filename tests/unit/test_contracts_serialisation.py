"""U11 — canonical serialisation: one timestamp shape, ints, and explicit nulls.

Contract: `docs/CONVENTIONS.md` §4 (serialisation is canonical: RFC 3339 UTC with
milliseconds and ``Z``; ints for bytes and durations; ``null`` means "known
absent", never "unknown").

Every case here judges ``model_dump(mode="json")``, the document the worker
actually sends and logs, not the Python-side attributes.

The models do not exist yet: this module is the specification the implementation
is written against.
"""

from __future__ import annotations

import json
from typing import cast

import pytest
from contracts_fixtures import (
    ENQUEUED_AT,
    ENVELOPE_CONTRACT_FIELDS,
    derivative_fields,
    envelope_fields,
    event_image_fields,
    event_image_report_fields,
)
from openpic_worker.contracts.derivative import DerivativeCompleteRequest
from openpic_worker.contracts.envelope import QueueEnvelope
from openpic_worker.contracts.report import EventImageReportItem
from openpic_worker.contracts.work_items import EventImageDoc

pytestmark = pytest.mark.unit


class TestEnvelopeSerialisation:
    """U11 — the envelope dumps the contract's ten keys, in the contract's spelling."""

    def test_the_dump_is_exactly_the_ten_contract_keys(self) -> None:
        """Serialisation uses the wire spelling, so no adapter renames a field."""
        dumped = QueueEnvelope.model_validate(envelope_fields()).model_dump(mode="json")

        assert set(dumped) == set(ENVELOPE_CONTRACT_FIELDS)

    def test_the_enqueue_instant_is_rfc_3339_utc_with_milliseconds_and_z(self) -> None:
        """One timestamp shape across the worker, and it is the contract's."""
        dumped = QueueEnvelope.model_validate(envelope_fields()).model_dump(mode="json")

        assert dumped["enqueuedAt"] == ENQUEUED_AT
        assert dumped["v"] == 1
        assert dumped["attempt"] == 1

    def test_the_json_document_round_trips_into_the_same_envelope(self) -> None:
        """What the worker writes back is what the worker can read."""
        envelope = QueueEnvelope.model_validate(envelope_fields())
        document = json.dumps(envelope.model_dump(mode="json"))

        assert QueueEnvelope.model_validate_json(document) == envelope


class TestNumberSerialisation:
    """U11 — a byte count and a duration are ints, never strings."""

    def test_a_byte_count_serialises_as_an_int(self) -> None:
        """A stringly byte count is a wire change nobody agreed to."""
        dumped = DerivativeCompleteRequest.model_validate(derivative_fields()).model_dump(
            mode="json"
        )

        assert dumped["bytes"] == 48_120
        assert isinstance(dumped["bytes"], int)
        assert not isinstance(dumped["bytes"], str)

    def test_a_duration_serialises_as_an_int(self) -> None:
        """``durationMs`` is milliseconds as a number, so a dashboard can sum it."""
        item = EventImageReportItem.model_validate(event_image_report_fields())

        dumped = item.model_dump(mode="json")

        assert dumped["durationMs"] == 3400
        assert isinstance(dumped["durationMs"], int)


class TestKnownAbsence:
    """U11 — a known absence is ``null`` and its key is present."""

    def test_an_absent_face_count_is_written_as_null_not_omitted(self) -> None:
        """A missing key and a null value mean different things to the server."""
        fields = event_image_report_fields(
            outcome="failed",
            error={"code": "corrupt_image", "message": "truncated JPEG", "retryable": False},
        )
        fields.pop("faceCount")

        dumped = EventImageReportItem.model_validate(fields).model_dump(mode="json")

        assert "faceCount" in dumped, f"a known absence keeps its key, got {sorted(dumped)}"
        assert dumped["faceCount"] is None
        assert '"faceCount": null' in json.dumps(dumped)


class TestReadModelSerialisation:
    """U11 — a read model dumps the document's own keys, nested documents included."""

    def test_the_document_dump_uses_the_contract_keys(self) -> None:
        """The worker writes back what it read, under the same names."""
        dumped = EventImageDoc.model_validate(event_image_fields()).model_dump(mode="json")

        assert {"tenantId", "eventId", "assetId", "faceCount", "processing"} <= set(dumped)
        processing = cast("dict[str, object]", dumped["processing"])
        assert {"status", "maxAttempts", "leaseExpiresAt"} <= set(processing)
        assert processing["maxAttempts"] == 5
        assert processing["leaseExpiresAt"] is None
