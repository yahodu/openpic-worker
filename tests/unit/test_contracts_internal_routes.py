"""U12 — the two remaining internal routes: heartbeat and derivative-complete.

Contract: `docs/API Contract.md` §10.3.2. The heartbeat request is a strict
snapshot of the worker's own state and its response is the worker's **config
channel** (``activeSpaceKey``, ``leaseMinutes``, ``maxAttempts``,
``pauseRequested``), so the response is read leniently while the request is
exact. The derivative body is strict too, and it refuses a raw ``objectKey``
locally rather than letting a body-supplied storage key reach the server
(conventions §9). The route's allow-list is WebP only
(``DERIVATIVE_FORMATS = ["webp"]``), so the worker's format enum is closed on
that one member even though it can encode jpeg and avif.

The label ``U12`` is a deliberate extension of the card's U1-U11 list: both
models are in the implementation's scope, and an unpinned model is untested code.

The models do not exist yet: this module is the specification the implementation
is written against.
"""

from __future__ import annotations

import pytest
from contracts_fixtures import (
    ASSET_ID,
    SPACE_KEY,
    derivative_fields,
    error_locations,
    heartbeat_fields,
    heartbeat_response_fields,
)
from openpic_worker.contracts.derivative import (
    DerivativeCompleteRequest,
    DerivativeFormat,
    DerivativeKind,
)
from openpic_worker.contracts.heartbeat import HeartbeatRequest, HeartbeatResponse
from pydantic import ValidationError

pytestmark = pytest.mark.unit


class TestHeartbeatRequest:
    """U12 — the heartbeat body is the worker's own state, and it is shape-exact."""

    def test_accepts_the_documented_request(self) -> None:
        """Every §10.3.2 field parses, nested documents included."""
        request = HeartbeatRequest.model_validate(heartbeat_fields())

        assert request.worker_id == "w-3f2a"
        assert request.version == "1.4.2"
        assert request.in_flight == 8
        assert request.capacity == 16
        assert request.throughput_per_min == 220
        queue_depth = request.queue_depth_observed
        assert queue_depth is not None
        assert queue_depth.selfie == 0
        assert queue_depth.image == 4120
        assert request.gpu.present is True
        assert request.gpu.utilization_percent == 78
        assert request.gpu.memory_used_mb == 4120

    def test_refuses_an_extra_field_and_names_it(self) -> None:
        """A heartbeat carrying a work-item payload is drift, not telemetry."""
        with pytest.raises(ValidationError) as refusal:
            HeartbeatRequest.model_validate(heartbeat_fields(**{"payload": {"itemId": "x"}}))

        assert ("payload",) in error_locations(refusal.value)

    def test_refuses_a_request_missing_a_field(self) -> None:
        """An absent worker id would make the heartbeat unattributable."""
        fields = heartbeat_fields()
        del fields["workerId"]

        with pytest.raises(ValidationError) as refusal:
            HeartbeatRequest.model_validate(fields)

        assert ("workerId",) in error_locations(refusal.value)


class TestHeartbeatResponse:
    """U12 — the response is the config channel, and a server field cannot break it."""

    def test_reads_the_five_documented_fields(self) -> None:
        """The four knobs are the ones a model promotion and a pause travel on."""
        response = HeartbeatResponse.model_validate(heartbeat_response_fields())

        assert response.acknowledged is True
        assert response.active_space_key == SPACE_KEY
        assert response.lease_minutes == 10
        assert response.max_attempts == 5
        assert response.pause_requested is False

    def test_pause_requested_true_is_the_pause_switch(self) -> None:
        """An operator pausing the pipeline must be visible in the parsed response."""
        response = HeartbeatResponse.model_validate(heartbeat_response_fields(pauseRequested=True))

        assert response.pause_requested is True

    def test_tolerates_a_field_the_server_adds(self) -> None:
        """The server may grow the config channel without breaking a running worker."""
        response = HeartbeatResponse.model_validate(
            heartbeat_response_fields(nextHeartbeatSeconds=15)
        )

        assert response.lease_minutes == 10
        assert "nextHeartbeatSeconds" not in response.model_dump()


class TestDerivativeRequest:
    """U12 — the derivative body is strict, and it carries no raw object key."""

    def test_accepts_the_documented_body(self) -> None:
        """The opaque handle, the geometry and the content hash are the whole body."""
        request = DerivativeCompleteRequest.model_validate(derivative_fields())

        assert request.asset_id == ASSET_ID
        assert request.derivative is DerivativeKind.thumbnail
        assert request.object_key_ref == "handle-6c1f"
        assert request.bytes == 48_120
        assert request.width == 600
        assert request.height == 900
        assert request.format is DerivativeFormat.webp

    def test_refuses_a_raw_object_key_in_the_body(self) -> None:
        """A body-supplied storage key is never trusted and never accepted (§9)."""
        with pytest.raises(ValidationError) as refusal:
            DerivativeCompleteRequest.model_validate(
                derivative_fields(**{"objectKey": "thumbnails/0123456789abcdef.webp"})
            )

        assert ("objectKey",) in error_locations(refusal.value)

    def test_refuses_an_unknown_derivative_name(self) -> None:
        """The derivative map is keyed by name, so the name set is closed on write."""
        with pytest.raises(ValidationError) as refusal:
            DerivativeCompleteRequest.model_validate(derivative_fields(derivative="preview"))

        assert ("derivative",) in error_locations(refusal.value)

    def test_the_format_enum_is_the_one_value_the_route_accepts(self) -> None:
        """The route's allow-list is ``["webp"]``, so the worker advertises no other format."""
        assert {member.value for member in DerivativeFormat} == {"webp"}

    @pytest.mark.parametrize("media_type", ["jpeg", "avif", "png"])
    def test_refuses_a_format_outside_the_webp_only_allow_list(self, media_type: str) -> None:
        """JPEG and AVIF encode fine, but the route refuses them, so a send would be a 422."""
        with pytest.raises(ValidationError) as refusal:
            DerivativeCompleteRequest.model_validate(derivative_fields(format=media_type))

        assert ("format",) in error_locations(refusal.value)

    def test_refuses_a_negative_byte_count(self) -> None:
        """A byte count below zero cannot have come from an encoder."""
        with pytest.raises(ValidationError) as refusal:
            DerivativeCompleteRequest.model_validate(derivative_fields(bytes=-1))

        assert ("bytes",) in error_locations(refusal.value)

    def test_refuses_a_content_hash_that_is_not_a_sha256(self) -> None:
        """The hash is the derivative's identity, so it is a validated type, not a string."""
        with pytest.raises(ValidationError) as refusal:
            DerivativeCompleteRequest.model_validate(derivative_fields(contentHash="abc123"))

        assert ("contentHash",) in error_locations(refusal.value)
        assert "64 lowercase hex" in str(refusal.value)
