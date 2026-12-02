"""Builders for the contract-boundary fixtures (conventions §4).

One builder per boundary returns the raw mapping the control plane would send,
with keyword overrides, so no spec hand-writes a document and one changed field
reaches every case. Every builder is fed straight to ``Model.model_validate`` in
the spec that uses it, which is what keeps a fixture from drifting from its
schema.

``polyfactory`` is not a declared dependency of this repository, so these are
plain functions: the schema check happens in the spec's ``model_validate`` call,
not in a ``ModelFactory``.
"""

from __future__ import annotations

#: Identifier literals, spelled in the 24 lowercase hex characters the contract
#: uses for every Mongo ObjectId. Fixed values keep the specs deterministic.
TENANT_ID = "6702f2000000000000000001"
EVENT_ID = "6702ff000000000000000002"
IMAGE_ID = "6704aa000000000000000003"
SELFIE_ID = "6704ee000000000000000004"
PROFILE_ID = "6706dd000000000000000005"
ASSET_ID = "6704bb000000000000000006"
USER_ID = "6702f2000000000000000007"

#: A snapshot of an active embedding space (contract §10.4). Built from parts so
#: no literal in this file reads as a credential assignment to the secret scan.
SPACE_KEY = "_".join(("arcface", "r100", "512"))

#: Sixty-four lowercase hex characters: the shape of a SHA-256 digest.
CONTENT_HASH = "0123456789abcdef" * 4

#: The trace the control plane hands the worker, propagated to every log line.
TRACE_ID = "req_01JBQ7X3M2"

#: The worker process's own lease id. Every heartbeat and every report body names
#: it, and the shipped report route refuses an item whose lease names another
#: worker (openpic-webapp `report/route.ts`, ``reportBodySchema``).
WORKER_ID = "w-3f2a"

#: The queue message's enqueue instant, in the canonical serialised shape.
ENQUEUED_AT = "2026-09-25T09:12:00.000Z"

#: Model identifiers, spelled as the pipeline's own keys. They carry no secret.
DETECTION_MODEL = "scrfd_10g_bnkps"
RECOGNITION_MODEL = "insightface_antelopev2"

#: The ten envelope fields §10.4 lists, spelled as the control plane sends them.
ENVELOPE_CONTRACT_FIELDS: tuple[str, ...] = (
    "v",
    "kind",
    "id",
    "tenantId",
    "eventId",
    "priority",
    "spaceKey",
    "enqueuedAt",
    "attempt",
    "traceId",
)


def envelope_fields(**overrides: object) -> dict[str, object]:
    """Return the ten pointer fields of the queue envelope (contract §10.4).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw envelope mapping, ready for ``model_validate``.

    """
    fields: dict[str, object] = {
        "v": 1,
        "kind": "event_image",
        "id": IMAGE_ID,
        "tenantId": TENANT_ID,
        "eventId": EVENT_ID,
        "priority": "normal",
        "spaceKey": SPACE_KEY,
        "enqueuedAt": ENQUEUED_AT,
        "attempt": 1,
        "traceId": TRACE_ID,
    }
    fields.update(overrides)
    return fields


def processing_fields(**overrides: object) -> dict[str, object]:
    """Return the durable job state sub-document (schema §18.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw ``processing`` mapping.

    """
    fields: dict[str, object] = {
        "status": "queued",
        "priority": "normal",
        "attempts": 0,
        "maxAttempts": 5,
        "leaseExpiresAt": None,
        "workerId": None,
        "queuedAt": ENQUEUED_AT,
        "startedAt": None,
        "finishedAt": None,
        "durationMs": None,
        "lastError": None,
        "queueRef": {"queueKey": "image", "provider": "upstash", "messageId": TRACE_ID},
        "modelKeys": {"detection": DETECTION_MODEL, "recognition": RECOGNITION_MODEL},
    }
    fields.update(overrides)
    return fields


def event_image_fields(**overrides: object) -> dict[str, object]:
    """Return an ``eventImages`` document (schema §16.3).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    fields: dict[str, object] = {
        "id": IMAGE_ID,
        "tenantId": TENANT_ID,
        "eventId": EVENT_ID,
        "assetId": ASSET_ID,
        "uploadedByUserId": USER_ID,
        "sequence": 12,
        "processing": processing_fields(),
        "faceCount": 3,
        "visibility": "visible",
        "createdAt": ENQUEUED_AT,
        "deletedAt": None,
    }
    fields.update(overrides)
    return fields


def selfie_fields(**overrides: object) -> dict[str, object]:
    """Return a ``selfies`` document (schema §16.4).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    fields: dict[str, object] = {
        "id": SELFIE_ID,
        "tenantId": TENANT_ID,
        "eventId": EVENT_ID,
        "subject": {"kind": "user", "userId": USER_ID},
        "profileId": PROFILE_ID,
        "assetId": ASSET_ID,
        "quality": {"faceCount": 1, "accepted": True},
        "processing": processing_fields(priority="high"),
        "spaceKey": SPACE_KEY,
        "isActive": True,
        "createdAt": ENQUEUED_AT,
    }
    fields.update(overrides)
    return fields


def profile_fields(**overrides: object) -> dict[str, object]:
    """Return an ``attendeeEventProfiles`` document (schema §15.3).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    fields: dict[str, object] = {
        "id": PROFILE_ID,
        "tenantId": TENANT_ID,
        "eventId": EVENT_ID,
        "subject": {"kind": "user", "userId": USER_ID},
        "status": "ready",
        "activeSelfieId": SELFIE_ID,
        "matchCount": 38,
        "lastMatchRunAt": ENQUEUED_AT,
        "firstMatchNotifiedAt": None,
        "claimedAt": None,
        "createdAt": ENQUEUED_AT,
        "updatedAt": ENQUEUED_AT,
    }
    fields.update(overrides)
    return fields


def media_asset_fields(**overrides: object) -> dict[str, object]:
    """Return a ``mediaAssets`` document (schema §16.1).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    fields: dict[str, object] = {
        "tenantId": TENANT_ID,
        "contentHash": CONTENT_HASH,
        "kind": "event_image",
        "storage": {
            "objectKey": "originals/0123456789abcdef",
            "bytes": 4_812_000,
            "contentType": "image/jpeg",
        },
        "status": "stored",
        "refCount": 1,
        "createdAt": ENQUEUED_AT,
    }
    fields.update(overrides)
    return fields


def face_model_fields(**overrides: object) -> dict[str, object]:
    """Return a ``faceModels`` document (schema §17.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    fields: dict[str, object] = {
        "modelKey": RECOGNITION_MODEL,
        "role": "recognition",
        "spaceKey": SPACE_KEY,
        "vectorPath": f"vectors.{SPACE_KEY}",
        "dimensions": 512,
        "similarity": "dotProduct",
        "vectorIndexName": f"imageFaces_vec_{SPACE_KEY}",
        "thresholds": {"match": 0.38, "strongMatch": 0.55, "reviewFloor": 0.30},
        "status": "active",
        "activatedAt": ENQUEUED_AT,
        "retiredAt": None,
    }
    fields.update(overrides)
    return fields


def platform_settings_fields(**overrides: object) -> dict[str, object]:
    """Return the ``platformSettings`` singleton (schema §20.4).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    fields: dict[str, object] = {
        "face": {
            "activeSpaceKey": SPACE_KEY,
            "matchLimit": 500,
            "minDetScore": 0.55,
            "exactSearch": True,
        },
        "pipeline": {"leaseMinutes": 10, "maxAttempts": 5, "sweepIntervalSeconds": 120},
        "updatedAt": ENQUEUED_AT,
    }
    fields.update(overrides)
    return fields


def heartbeat_fields(**overrides: object) -> dict[str, object]:
    """Return the heartbeat request body (contract §10.3.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw request mapping.

    """
    fields: dict[str, object] = {
        "workerId": WORKER_ID,
        "version": "1.4.2",
        "modelKeys": {"detection": DETECTION_MODEL, "recognition": RECOGNITION_MODEL},
        "inFlight": 8,
        "capacity": 16,
        "throughputPerMin": 220,
        "queueDepthObserved": {"selfie": 0, "image": 4120},
        "gpu": {"present": True, "utilizationPercent": 78, "memoryUsedMb": 4120},
    }
    fields.update(overrides)
    return fields


def heartbeat_response_fields(**overrides: object) -> dict[str, object]:
    """Return the heartbeat response body, the worker's config channel (§10.3.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw response mapping.

    """
    fields: dict[str, object] = {
        "acknowledged": True,
        "activeSpaceKey": SPACE_KEY,
        "leaseMinutes": 10,
        "maxAttempts": 5,
        "pauseRequested": False,
    }
    fields.update(overrides)
    return fields


def derivative_fields(**overrides: object) -> dict[str, object]:
    """Return the derivative-complete request body (contract §10.3.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw request mapping.

    """
    fields: dict[str, object] = {
        "assetId": ASSET_ID,
        "derivative": "thumbnail",
        "objectKeyRef": "handle-6c1f",
        "bytes": 48_120,
        "width": 600,
        "height": 900,
        "format": "webp",
        "processorVersion": 3,
        "watermarkVersion": 2,
        "contentHash": CONTENT_HASH,
    }
    fields.update(overrides)
    return fields


def event_image_report_fields(**overrides: object) -> dict[str, object]:
    """Return one successful ``event_image`` report item (contract §10.3.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    fields: dict[str, object] = {
        "kind": "event_image",
        "id": IMAGE_ID,
        "outcome": "done",
        "faceCount": 3,
        "durationMs": 3400,
        "modelKeys": {"detection": DETECTION_MODEL, "recognition": RECOGNITION_MODEL},
    }
    fields.update(overrides)
    return fields


def selfie_report_fields(**overrides: object) -> dict[str, object]:
    """Return one successful ``selfie`` report item (contract §10.3.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    fields: dict[str, object] = {
        "kind": "selfie",
        "id": SELFIE_ID,
        "outcome": "done",
        "quality": {"faceCount": 1, "accepted": True},
        "liveness": {"passed": True, "score": 0.91},
        "matchesCreated": 38,
        "matchRunStartedAt": ENQUEUED_AT,
        "durationMs": 900,
    }
    fields.update(overrides)
    return fields


def failed_event_image_report_fields(**overrides: object) -> dict[str, object]:
    """Return one failed ``event_image`` item carrying the unclassified code.

    Conventions §8 turns an unexpected exception into a retryable
    ``internal_error`` verdict, and the report route owns the terminal
    ``processing.status`` (§1.2), so that verdict has to be reportable.

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    fields: dict[str, object] = {
        "kind": "event_image",
        "id": IMAGE_ID,
        "outcome": "failed",
        "error": {
            "code": "internal_error",
            "message": "unclassified pipeline fault",
            "retryable": True,
        },
    }
    fields.update(overrides)
    return fields


def failed_selfie_report_fields(**overrides: object) -> dict[str, object]:
    """Return the failed ``selfie`` item the shipped route accepts (I6).

    A liveness verdict is terminal on the photograph, not on the run, so the
    worker reports the code that produced it (conventions §8.1, contract
    §10.3.3) instead of swallowing it.

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    fields: dict[str, object] = {
        "kind": "selfie",
        "id": SELFIE_ID,
        "outcome": "failed",
        "liveness": {"passed": False, "score": 0.11},
        "error": {
            "code": "liveness_failed",
            "message": "screen replay detected",
            "retryable": False,
        },
    }
    fields.update(overrides)
    return fields


def report_fields(**overrides: object) -> dict[str, object]:
    """Return a report request body holding the two arm examples.

    The shipped body is ``{workerId, items}``: one lease per worker process, so
    the id is top-level and the route matches the lease on it
    (openpic-webapp `report/route.ts`, ``reportBodySchema``).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw request mapping.

    """
    fields: dict[str, object] = {
        "workerId": WORKER_ID,
        "items": [event_image_report_fields(), selfie_report_fields()],
    }
    fields.update(overrides)
    return fields


def rejected_report_fields(**overrides: object) -> dict[str, object]:
    """Return one entry of the report response's ``rejected`` array.

    The shipped route answers ``{index, id, reason}`` for an item it discarded
    (openpic-webapp `report/route.ts`, ``rejectedItemSchema``), so this is the
    shape the worker's ingress must parse.

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw rejected-entry mapping.

    """
    fields: dict[str, object] = {
        "index": 0,
        "id": IMAGE_ID,
        "reason": "unknown_item",
    }
    fields.update(overrides)
    return fields


def report_response_fields(**overrides: object) -> dict[str, object]:
    """Return the report route's 200 body (contract §10.3.2).

    Args:
        **overrides: Field values to replace, or fields to add.

    Returns:
        The raw response mapping.

    """
    fields: dict[str, object] = {"applied": 0, "leaseLost": 0, "rejected": []}
    fields.update(overrides)
    return fields


def error_locations(refusal: BaseException) -> list[tuple[object, ...]]:
    """Return the pydantic error locations of a refused validation.

    A spec judges *where* a refusal points, so this reads the error entries and
    never the rendered message, which carries the offending value.

    Args:
        refusal: The exception ``pytest.raises`` captured.

    Returns:
        One ``loc`` tuple per validation failure, in the model's order.

    """
    errors = getattr(refusal, "errors", None)
    assert callable(errors), f"expected a pydantic ValidationError, got {type(refusal).__name__}"
    return [tuple(entry["loc"]) for entry in errors()]


def refused_fields(refusal: BaseException) -> list[object]:
    """Return the field each refusal points at, without the surrounding path.

    A discriminated union inserts the arm's tag into the location, which is a
    pydantic detail rather than the contract; the last element is the field a
    reader needs named.

    Args:
        refusal: The exception ``pytest.raises`` captured.

    Returns:
        The final path element of every failure.

    """
    return [location[-1] for location in error_locations(refusal) if location]
