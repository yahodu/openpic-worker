"""The one package every contract fixture is built through (conventions §4).

Each ``build_x`` wrapper generates a model with a ``polyfactory.ModelFactory``
and re-validates the generated mapping, so a fixture can never drift from its
schema. ``FACTORIES`` is the model-to-builder registry; the coverage and drift
specs in ``tests/unit/test_factories.py`` read it, so a contract model without a
factory is one red spec rather than a silent gap.
"""

from __future__ import annotations

import importlib
from importlib.util import find_spec
from typing import TYPE_CHECKING, cast

from openpic_worker.contracts.derivative import DerivativeCompleteRequest
from openpic_worker.contracts.envelope import QueueEnvelope
from openpic_worker.contracts.face_match import FaceMatchDoc
from openpic_worker.contracts.heartbeat import (
    GpuState,
    HeartbeatRequest,
    HeartbeatResponse,
    QueueDepth,
)
from openpic_worker.contracts.report import (
    EventImageReportItem,
    RejectedItem,
    ReportError,
    ReportRequest,
    ReportResponse,
    SelfieReportItem,
    SelfieReportLiveness,
    SelfieReportQuality,
)
from openpic_worker.contracts.work_items import (
    AttendeeEventProfileDoc,
    EventImageDoc,
    FaceModelDoc,
    FaceSettings,
    LastError,
    MediaAssetDoc,
    ModelKeys,
    PipelineSettings,
    PlatformSettingsDoc,
    ProcessingState,
    QueueRef,
    SelfieDoc,
    SelfieQuality,
    StoredObject,
    Subject,
    Thresholds,
)

from ._common import build_embedding, build_embedding_bytes
from .derivative import build_derivative_complete_request
from .envelope import build_queue_envelope
from .face_match import build_decision_row, build_face_match
from .heartbeat import (
    build_gpu_state,
    build_heartbeat_request,
    build_heartbeat_response,
    build_queue_depth,
)
from .report import (
    build_event_image_report_item,
    build_rejected_item,
    build_report_error,
    build_report_request,
    build_report_response,
    build_selfie_report_item,
    build_selfie_report_liveness,
    build_selfie_report_quality,
)
from .work_items import (
    MODEL_SOURCE_MODULE,
    MODEL_SOURCE_NAME,
    build_attendee_event_profile,
    build_event_image,
    build_face_model,
    build_face_settings,
    build_last_error,
    build_media_asset,
    build_model_keys,
    build_model_source,
    build_pipeline_settings,
    build_platform_settings,
    build_processing_state,
    build_queue_ref,
    build_selfie,
    build_selfie_quality,
    build_stored_object,
    build_subject,
    build_thresholds,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel

#: The inference contract module: ``BoundingBox``, ``FaceDetection`` and
#: ``FaceEmbedding`` are declared there. The module arrives with the GREEN, so the
#: registry below covers it only while it is importable — this package must stay
#: importable on both sides of that boundary, and an unguarded import would turn
#: one absent module into a collection error for every spec that builds a fixture
#: (conventions §2, §4).
INFERENCE_CONTRACT_MODULE = "openpic_worker.contracts.inference"

#: The model-to-builder registry: one entry per contract boundary model.
FACTORIES: dict[type[BaseModel], Callable[..., BaseModel]] = {
    DerivativeCompleteRequest: build_derivative_complete_request,
    QueueEnvelope: build_queue_envelope,
    QueueDepth: build_queue_depth,
    GpuState: build_gpu_state,
    HeartbeatRequest: build_heartbeat_request,
    HeartbeatResponse: build_heartbeat_response,
    ReportError: build_report_error,
    SelfieReportQuality: build_selfie_report_quality,
    SelfieReportLiveness: build_selfie_report_liveness,
    EventImageReportItem: build_event_image_report_item,
    SelfieReportItem: build_selfie_report_item,
    ReportRequest: build_report_request,
    RejectedItem: build_rejected_item,
    ReportResponse: build_report_response,
    ModelKeys: build_model_keys,
    Subject: build_subject,
    QueueRef: build_queue_ref,
    LastError: build_last_error,
    ProcessingState: build_processing_state,
    EventImageDoc: build_event_image,
    SelfieQuality: build_selfie_quality,
    SelfieDoc: build_selfie,
    AttendeeEventProfileDoc: build_attendee_event_profile,
    StoredObject: build_stored_object,
    MediaAssetDoc: build_media_asset,
    Thresholds: build_thresholds,
    FaceModelDoc: build_face_model,
    FaceSettings: build_face_settings,
    PipelineSettings: build_pipeline_settings,
    PlatformSettingsDoc: build_platform_settings,
    FaceMatchDoc: build_face_match,
}

__all__ = [
    "FACTORIES",
    "build_attendee_event_profile",
    "build_decision_row",
    "build_derivative_complete_request",
    "build_embedding",
    "build_embedding_bytes",
    "build_event_image",
    "build_event_image_report_item",
    "build_face_match",
    "build_face_model",
    "build_face_settings",
    "build_gpu_state",
    "build_heartbeat_request",
    "build_heartbeat_response",
    "build_last_error",
    "build_media_asset",
    "build_model_keys",
    "build_model_source",
    "build_pipeline_settings",
    "build_platform_settings",
    "build_processing_state",
    "build_queue_depth",
    "build_queue_envelope",
    "build_queue_ref",
    "build_rejected_item",
    "build_report_error",
    "build_report_request",
    "build_report_response",
    "build_selfie",
    "build_selfie_quality",
    "build_selfie_report_item",
    "build_selfie_report_liveness",
    "build_selfie_report_quality",
    "build_stored_object",
    "build_subject",
    "build_thresholds",
]

if find_spec(INFERENCE_CONTRACT_MODULE) is not None:
    from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding

    from .inference import build_bounding_box, build_face_detection, build_face_embedding

    FACTORIES[BoundingBox] = build_bounding_box
    FACTORIES[FaceDetection] = build_face_detection
    FACTORIES[FaceEmbedding] = build_face_embedding
    __all__ += ["build_bounding_box", "build_face_detection", "build_face_embedding"]

#: ADR-0017 §1 adds the provenance record to the contract, and the coverage spec in
#: ``tests/unit/test_factories.py`` owes one factory per boundary model. The registry lists
#: it only while the model exists, so this package imports on both sides of that boundary.
_PROVENANCE_MODEL = getattr(
    importlib.import_module(MODEL_SOURCE_MODULE),
    MODEL_SOURCE_NAME,
    None,
)
if _PROVENANCE_MODEL is not None:
    FACTORIES[_PROVENANCE_MODEL] = cast("Callable[..., BaseModel]", build_model_source)
