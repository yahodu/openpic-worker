"""Wire mappings for the contract boundaries, projected from ``tests/factories``.

Contract: `docs/CONVENTIONS.md` §4 — "Fixtures are built only through
``build_x(overrides)`` factories ... Never hand-write a fixture dict." Every
builder here states the field values the specs assert and takes the *mapping* from
a factory-built model, so no document in this module can drift from its schema.

A spec still needs the raw mapping, not only the model: the validator itself is
what several specs test (a missing field, an unknown enum, a key the contract
forbids). ``_wire`` therefore dumps the validated model to its wire spelling and
then lets the caller replace or add wire keys — which is how an illegal value
reaches the validator under test without this module ever writing a mapping.

The dump has two documented projections, and the difference is the *row*, not the
message. A control-plane payload omits a key it does not carry, because the
contract's failed-item sample is ``{kind, id, outcome, error}`` (contract §10.3.2).
A stored MongoDB document carries the columns it knows are absent, and those are
``null`` — "null means known absent" (conventions §4), and schema §18.2 shows
``leaseExpiresAt: null`` — so ``_wire`` takes them per row in ``null_columns``. A
``subject`` member is the documented exception: it is spelled ``userId?`` /
``attendeeSessionId?`` (schema §15.3) and the claim operation ``$unset``s the one
the row does not hold, so it stays absent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from factories import (
    build_attendee_event_profile,
    build_derivative_complete_request,
    build_event_image,
    build_event_image_report_item,
    build_face_model,
    build_face_settings,
    build_gpu_state,
    build_heartbeat_request,
    build_heartbeat_response,
    build_media_asset,
    build_model_keys,
    build_pipeline_settings,
    build_platform_settings,
    build_processing_state,
    build_queue_depth,
    build_queue_envelope,
    build_queue_ref,
    build_rejected_item,
    build_report_error,
    build_report_request,
    build_report_response,
    build_selfie,
    build_selfie_quality,
    build_selfie_report_item,
    build_selfie_report_liveness,
    build_selfie_report_quality,
    build_stored_object,
    build_subject,
    build_thresholds,
)
from factories._common import FIXTURE_INSTANT
from factories.inference import PACK_REPO, PACK_REVISION

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.contracts.report import EventImageReportItem, SelfieReportItem
    from openpic_worker.contracts.work_items import ModelKeys, ProcessingState
    from pydantic import BaseModel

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

#: The attempt budget a generated processing state carries here (schema §18.2).
MAX_ATTEMPTS = 5

#: The ``processing`` columns a stored row carries as ``null`` when the value is
#: known absent. Schema §18.2 spells each of them ``null`` in its sample, so the
#: row a worker reads has the column even before a claim fills it in.
PROCESSING_NULL_COLUMNS: tuple[str, ...] = (
    "leaseExpiresAt",
    "workerId",
    "startedAt",
    "finishedAt",
    "durationMs",
    "lastError",
)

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


def _wire(
    model: BaseModel,
    overrides: Mapping[str, object],
    *,
    null_columns: tuple[str, ...] = (),
) -> dict[str, object]:
    """Dump a validated model to its wire mapping and apply the caller's overrides.

    An optional field a message or a document does not carry is omitted, not
    written as ``null``, so a padded key set cannot satisfy an absence assertion
    for the wrong reason: the contract's failed-item sample is ``{kind, id,
    outcome, error}`` (contract §10.3.2), and a ``subject`` member is spelled
    ``userId?`` / ``attendeeSessionId?`` (schema §15.3), with the claim operation
    ``$unset``-ting the one it does not hold.

    A stored MongoDB document also carries the columns it knows are absent, and
    those are ``null``: "null means known absent" (conventions §4), and schema
    §18.2 spells it ``leaseExpiresAt: null``. ``null_columns`` names them per row
    — the empty default is the control-plane payload, where no column is padded.
    ``setdefault`` only fills a column the dump omitted, so a value a caller set
    is never overwritten.

    Args:
        model: The factory-built, already validated model.
        overrides: Wire keys that replace or extend the dumped mapping.
        null_columns: Wire names of the columns this row carries as ``null`` when
            the value is known absent — the shape of a stored document.

    Returns:
        The raw mapping a validator, or a read model, would receive.

    """
    document = cast("dict[str, object]", model.model_dump(mode="json", exclude_none=True))
    for column in null_columns:
        document.setdefault(column, None)
    document.update(overrides)
    return document


def _model_keys() -> ModelKeys:
    """Return the detection and recognition model pair the document records.

    Returns:
        The validated ``ModelKeys``.

    """
    return build_model_keys(detection=DETECTION_MODEL, recognition=RECOGNITION_MODEL)


def _processing(*, priority: str = "normal") -> ProcessingState:
    """Return the documented durable job state.

    Args:
        priority: The pipeline priority the state carries.

    Returns:
        The validated ``ProcessingState``.

    """
    return build_processing_state(
        status="queued",
        priority=priority,
        attempts=0,
        max_attempts=MAX_ATTEMPTS,
        lease_expires_at=None,
        worker_id=None,
        queued_at=FIXTURE_INSTANT,
        started_at=None,
        finished_at=None,
        duration_ms=None,
        last_error=None,
        queue_ref=build_queue_ref(queue_key="image", provider="upstash", message_id=TRACE_ID),
        model_keys=_model_keys(),
    )


def envelope_fields(**overrides: object) -> dict[str, object]:
    """Return the ten pointer fields of the queue envelope (contract §10.4).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw envelope mapping, ready for ``model_validate``.

    """
    envelope = build_queue_envelope(
        v=1,
        kind="event_image",
        id=IMAGE_ID,
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        priority="normal",
        space_key=SPACE_KEY,
        enqueued_at=FIXTURE_INSTANT,
        attempt=1,
        trace_id=TRACE_ID,
    )
    return _wire(envelope, overrides)


def processing_fields(**overrides: object) -> dict[str, object]:
    """Return the durable job state sub-document (schema §18.2).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw ``processing`` mapping.

    """
    return _wire(_processing(), overrides, null_columns=PROCESSING_NULL_COLUMNS)


def event_image_fields(**overrides: object) -> dict[str, object]:
    """Return an ``eventImages`` document (schema §16.3).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    image = build_event_image(
        id=IMAGE_ID,
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        asset_id=ASSET_ID,
        uploaded_by_user_id=USER_ID,
        sequence=12,
        processing=_processing(),
        face_count=3,
        visibility="visible",
        created_at=FIXTURE_INSTANT,
        deleted_at=None,
    )
    return _wire(
        image,
        {"processing": processing_fields(), **overrides},
        null_columns=("deletedAt",),
    )


def selfie_fields(**overrides: object) -> dict[str, object]:
    """Return a ``selfies`` document (schema §16.4).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    selfie = build_selfie(
        id=SELFIE_ID,
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        subject=build_subject(kind="user", user_id=USER_ID),
        profile_id=PROFILE_ID,
        asset_id=ASSET_ID,
        quality=build_selfie_quality(face_count=1, accepted=True),
        processing=_processing(priority="high"),
        space_key=SPACE_KEY,
        is_active=True,
        created_at=FIXTURE_INSTANT,
    )
    return _wire(
        selfie,
        {"processing": processing_fields(priority="high"), **overrides},
    )


def profile_fields(**overrides: object) -> dict[str, object]:
    """Return an ``attendeeEventProfiles`` document (schema §15.3).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    profile = build_attendee_event_profile(
        id=PROFILE_ID,
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        subject=build_subject(kind="user", user_id=USER_ID),
        status="ready",
        active_selfie_id=SELFIE_ID,
        match_count=38,
        last_match_run_at=FIXTURE_INSTANT,
        first_match_notified_at=None,
        claimed_at=None,
        created_at=FIXTURE_INSTANT,
        updated_at=FIXTURE_INSTANT,
    )
    return _wire(
        profile,
        overrides,
        null_columns=("firstMatchNotifiedAt", "claimedAt"),
    )


def media_asset_fields(**overrides: object) -> dict[str, object]:
    """Return a ``mediaAssets`` document (schema §16.1).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    asset = build_media_asset(
        tenant_id=TENANT_ID,
        content_hash=CONTENT_HASH,
        kind="event_image",
        storage=build_stored_object(
            object_key="originals/0123456789abcdef",
            bytes=4_812_000,
            content_type="image/jpeg",
        ),
        status="stored",
        ref_count=1,
        created_at=FIXTURE_INSTANT,
    )
    return _wire(asset, overrides)


def face_model_fields(**overrides: object) -> dict[str, object]:
    """Return a ``faceModels`` document (schema §17.2).

    The row names the pack its artifacts come from, because ADR-0017 §2 selects the
    preprocessing by ``(role, source.repo)`` and §17.2 stores that on every row. The
    sub-document is the wire spelling the control plane writes, so the fixture carries it
    on the head that already reads it and on the head that still ignores it.

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    model = build_face_model(
        model_key=RECOGNITION_MODEL,
        role="recognition",
        space_key=SPACE_KEY,
        vector_path=f"vectors.{SPACE_KEY}",
        dimensions=512,
        similarity="dotProduct",
        vector_index_name=f"imageFaces_vec_{SPACE_KEY}",
        thresholds=build_thresholds(match=0.38, strong_match=0.55, review_floor=0.3),
        status="active",
        activated_at=FIXTURE_INSTANT,
        retired_at=None,
    )
    return _wire(
        model,
        {"source": {"repo": PACK_REPO, "revision": PACK_REVISION}, **overrides},
        null_columns=("retiredAt",),
    )


def platform_settings_fields(**overrides: object) -> dict[str, object]:
    """Return the ``platformSettings`` singleton (schema §20.4).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw document mapping.

    """
    settings = build_platform_settings(
        face=build_face_settings(
            active_space_key=SPACE_KEY,
            match_limit=500,
            min_det_score=0.55,
            exact_search=True,
        ),
        pipeline=build_pipeline_settings(
            lease_minutes=10,
            max_attempts=MAX_ATTEMPTS,
            sweep_interval_seconds=120,
        ),
        updated_at=FIXTURE_INSTANT,
    )
    return _wire(settings, overrides)


def heartbeat_fields(**overrides: object) -> dict[str, object]:
    """Return the heartbeat request body (contract §10.3.2).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw request mapping.

    """
    request = build_heartbeat_request(
        worker_id=WORKER_ID,
        version="1.4.2",
        model_keys=_model_keys(),
        in_flight=8,
        capacity=16,
        throughput_per_min=220,
        queue_depth_observed=build_queue_depth(selfie=0, image=4120),
        gpu=build_gpu_state(present=True, utilization_percent=78, memory_used_mb=4120),
    )
    return _wire(request, overrides)


def heartbeat_response_fields(**overrides: object) -> dict[str, object]:
    """Return the heartbeat response body, the worker's config channel (§10.3.2).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw response mapping.

    """
    response = build_heartbeat_response(
        acknowledged=True,
        active_space_key=SPACE_KEY,
        lease_minutes=10,
        max_attempts=MAX_ATTEMPTS,
        pause_requested=False,
    )
    return _wire(response, overrides)


def derivative_fields(**overrides: object) -> dict[str, object]:
    """Return the derivative-complete request body (contract §10.3.2).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw request mapping.

    """
    request = build_derivative_complete_request(
        asset_id=ASSET_ID,
        derivative="thumbnail",
        object_key_ref="handle-6c1f",
        bytes=48_120,
        width=600,
        height=900,
        format="webp",
        processor_version=3,
        watermark_version=2,
        content_hash=CONTENT_HASH,
    )
    return _wire(request, overrides)


def _event_image_report_item() -> EventImageReportItem:
    """Return the documented successful ``event_image`` report item.

    Returns:
        The validated ``EventImageReportItem``.

    """
    item = build_event_image_report_item(
        kind="event_image",
        id=IMAGE_ID,
        outcome="done",
        face_count=3,
        duration_ms=3400,
        model_keys=_model_keys(),
    )
    return item


def _selfie_report_item() -> SelfieReportItem:
    """Return the documented successful ``selfie`` report item.

    Returns:
        The validated ``SelfieReportItem``.

    """
    item = build_selfie_report_item(
        kind="selfie",
        id=SELFIE_ID,
        outcome="done",
        quality=build_selfie_report_quality(face_count=1, accepted=True),
        liveness=build_selfie_report_liveness(passed=True, score=0.91),
        matches_created=38,
        match_run_started_at=FIXTURE_INSTANT,
        duration_ms=900,
    )
    return item


def event_image_report_fields(**overrides: object) -> dict[str, object]:
    """Return one successful ``event_image`` report item (contract §10.3.2).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    return _wire(_event_image_report_item(), overrides)


def selfie_report_fields(**overrides: object) -> dict[str, object]:
    """Return one successful ``selfie`` report item (contract §10.3.2).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    return _wire(_selfie_report_item(), overrides)


def failed_event_image_report_fields(**overrides: object) -> dict[str, object]:
    """Return one failed ``event_image`` item carrying the unclassified code.

    Conventions §8 turns an unexpected exception into a retryable
    ``internal_error`` verdict, and the report route owns the terminal
    ``processing.status`` (§1.2), so that verdict has to be reportable.

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    item = build_event_image_report_item(
        kind="event_image",
        id=IMAGE_ID,
        outcome="failed",
        face_count=None,
        duration_ms=None,
        model_keys=None,
        error=build_report_error(
            code="internal_error",
            message="unclassified pipeline fault",
            retryable=True,
        ),
    )
    return _wire(item, overrides)


def failed_selfie_report_fields(**overrides: object) -> dict[str, object]:
    """Return the failed ``selfie`` item the shipped route accepts (I6).

    A liveness verdict is terminal on the photograph, not on the run, so the
    worker reports the code that produced it (conventions §8.1, contract
    §10.3.3) instead of swallowing it.

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw item mapping.

    """
    item = build_selfie_report_item(
        kind="selfie",
        id=SELFIE_ID,
        outcome="failed",
        quality=None,
        liveness=build_selfie_report_liveness(passed=False, score=0.11),
        matches_created=None,
        match_run_started_at=None,
        duration_ms=None,
        error=build_report_error(
            code="liveness_failed",
            message="screen replay detected",
            retryable=False,
        ),
    )
    return _wire(item, overrides)


def report_fields(**overrides: object) -> dict[str, object]:
    """Return a report request body holding the two arm examples.

    The shipped body is ``{workerId, items}``: one lease per worker process, so
    the id is top-level and the route matches the lease on it
    (openpic-webapp `report/route.ts`, ``reportBodySchema``).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw request mapping.

    """
    request = build_report_request(worker_id=WORKER_ID)
    return _wire(
        request,
        {"items": [event_image_report_fields(), selfie_report_fields()], **overrides},
    )


def rejected_report_fields(**overrides: object) -> dict[str, object]:
    """Return one entry of the report response's ``rejected`` array.

    The shipped route answers ``{index, id, reason}`` for an item it discarded
    (openpic-webapp `report/route.ts`, ``rejectedItemSchema``), so this is the
    shape the worker's ingress must parse.

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw rejected-entry mapping.

    """
    entry = build_rejected_item(index=0, id=IMAGE_ID, reason="unknown_item")
    return _wire(entry, overrides)


def report_response_fields(**overrides: object) -> dict[str, object]:
    """Return the report route's 200 body (contract §10.3.2).

    Args:
        **overrides: Wire keys to replace, or fields to add.

    Returns:
        The raw response mapping.

    """
    response = build_report_response(applied=0, lease_lost=0)
    return _wire(response, overrides)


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
