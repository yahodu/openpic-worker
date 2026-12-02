"""The ``face_matches`` write model: the collection this worker alone produces.

Contract: `docs/CONVENTIONS.md` §1.2 lists ``face_matches`` as a direct write
target of the worker — "Full upserts on ``{profileId, imageId, faceIndex}``" —
§4 requires one model per boundary, and schema §17.5 fixes the document shape.
The worker is the only producer of the collection, so this is a strict write
model: an unknown key or an unknown confidence bucket is a ``ValidationError``
and never a fallback. Mongo owns ``_id``, and the row's identity is the unique
key above, so the model declares no id of its own.
"""

from __future__ import annotations

from enum import StrEnum

from openpic_worker.contracts._base import WriteModel
from openpic_worker.contracts.ids import ObjectIdHex, SpaceKey, UtcDateTime
from openpic_worker.contracts.work_items import Subject

__all__ = ["FaceMatchDoc", "MatchConfidence"]


class MatchConfidence(StrEnum):
    """The two confidence buckets a scored match carries (schema §17.5)."""

    strong = "strong"
    normal = "normal"


class FaceMatchDoc(WriteModel):
    """A ``face_matches`` document as the worker writes it (schema §17.5).

    This is a **write** model: conventions §1.2 makes the worker the only
    producer of the collection, so the shape is exact — an unknown key or an
    unreadable ``confidence`` is refused rather than defaulted. The row's
    identity is the unique key ``{profileId, imageId, faceIndex}`` and Mongo owns
    ``_id``, so no ``id`` is declared here.
    """

    tenant_id: ObjectIdHex
    event_id: ObjectIdHex
    profile_id: ObjectIdHex
    subject: Subject
    image_id: ObjectIdHex
    face_index: int
    selfie_id: ObjectIdHex
    similarity: float
    confidence: MatchConfidence
    space_key: SpaceKey
    model_key: str
    seen_at: UtcDateTime | None = None
    hidden_at: UtcDateTime | None = None
    created_at: UtcDateTime
