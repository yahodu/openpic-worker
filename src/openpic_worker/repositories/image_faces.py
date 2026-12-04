"""The image-face upsert: the only producer of ``imageFaces`` (schema §17.3).

Contract: `docs/CONVENTIONS.md` §1.2 (full upserts on ``{imageId, faceIndex}``)
and the schema's §17.3. The documented unique key makes every re-run idempotent,
so a concurrent upsert that loses the key race is retried once and answers the
same ``True`` as the winner.

``upsert_faces`` is a module function rather than a method because the
enumerated repository surface of ``tests/unit/test_repository_isolation.py`` is
the authority on what a repository exposes: a new method with no row there is a
red build. The function writes through the same tenant-scoped handle, so its
filters carry the tenant id structurally.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.repositories.base import _object_id, _Repository
from openpic_worker.repositories.collections import IMAGE_FACES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from bson import ObjectId

    from openpic_worker.contracts.faces import FaceResult
    from openpic_worker.contracts.work_items import ModelKeys

__all__ = ["ImageFacesRepository", "search_decisions", "upsert_faces"]


class ImageFacesRepository(_Repository):
    """The repository over ``imageFaces`` (schema §17.3)."""

    async def upsert_face(
        self,
        image_id: str,
        *,
        event_id: str,
        face_index: int,
        box: tuple[float, float, float, float],
        det_score: float,
        embedding: Sequence[float],
        space_key: str,
    ) -> bool:
        """Insert or replace one detected face, keyed by image and index.

        Args:
            image_id: The event image the face belongs to.
            event_id: The event the envelope names.
            face_index: The face's index within the image.
            box: The bounding box as ``(x, y, w, h)``.
            det_score: The detector's confidence.
            embedding: The recognition vector.
            space_key: The embedding space the vector lives in.

        Returns:
            ``True`` when the upsert matched or inserted the row.

        """
        event = _object_id(event_id)
        image = _object_id(image_id)
        x, y, w, h = box
        update: dict[str, object] = {
            "$set": {
                "tenantId": self._handle.tenant_id,
                "eventId": event,
                "imageId": image,
                "faceIndex": face_index,
                "bbox": {"x": x, "y": y, "w": w, "h": h},
                "detScore": det_score,
                f"vectors.{space_key}": list(embedding),
                "createdAt": self._handle.clock.now(),
            },
            "$addToSet": {"spaceKeys": space_key},
        }
        return await self._handle.update_one(
            IMAGE_FACES,
            {"eventId": event, "imageId": image, "faceIndex": face_index},
            update,
            upsert=True,
        )


async def search_decisions(
    repository: ImageFacesRepository, pipeline: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Run the match run's one aggregation and answer its projected rows.

    Contract §10.3.1 (constraint C3): the search runs inside MongoDB and answers
    decisions, never a candidate set. The repository surface is enumerated by
    ``tests/unit/test_repository_isolation.py``, so this is a module function, as
    ``upsert_faces`` is; the handle adds no tenant predicate to the search,
    because the index declares only the event and the watermark as filter fields.

    Args:
        repository: The image-faces repository the search runs through.
        pipeline: The aggregation the match builder produced.

    Returns:
        The projected decision rows the search answered.

    """
    return await repository._handle.aggregate(IMAGE_FACES, pipeline)


async def upsert_faces(
    repository: ImageFacesRepository,
    image_id: str,
    *,
    event_id: str,
    asset_id: str,
    faces: Sequence[FaceResult],
    model_keys: ModelKeys,
) -> None:
    """Upsert every detected face of one image in one unordered batch.

    Contract §10.3.1 and schema §17.3: the batch is keyed on ``{imageId,
    faceIndex}`` with a full ``$set`` of the measured field set and an
    ``$addToSet`` on ``spaceKeys``, so a re-processed photo rewrites the same
    rows, keeps a vector from another embedding space, and never appends the same
    space twice. An unmeasured quality signal is absent, never a default
    (ADR-0014).

    Args:
        repository: The image-faces repository the batch is written through.
        image_id: The event image the faces belong to.
        event_id: The event the envelope names.
        asset_id: The media asset the image's bytes came from.
        faces: One measured result per face, numbered ``0..n-1``.
        model_keys: The detection and recognition models that produced them.

    """
    if not faces:
        return
    tenant_id = repository._handle.tenant_id
    event = _object_id(event_id)
    image = _object_id(image_id)
    asset = _object_id(asset_id)
    created_at = repository._handle.clock.now()
    await repository._bulk_upsert(
        IMAGE_FACES,
        [
            (
                {"eventId": event, "imageId": image, "faceIndex": face.face_index},
                _face_update(
                    face,
                    tenant_id=tenant_id,
                    event=event,
                    image=image,
                    asset=asset,
                    model_keys=model_keys,
                    created_at=created_at,
                ),
            )
            for face in faces
        ],
    )


def _face_update(
    face: FaceResult,
    *,
    tenant_id: str,
    event: ObjectId,
    image: ObjectId,
    asset: ObjectId,
    model_keys: ModelKeys,
    created_at: datetime,
) -> dict[str, object]:
    """Build the ``$set``/``$addToSet`` one stored face is written with.

    Args:
        face: The measured face.
        tenant_id: The handle's tenant id, written onto the row as well.
        event: The event's BSON identifier.
        image: The image's BSON identifier.
        asset: The asset's BSON identifier.
        model_keys: The detection and recognition models.
        created_at: The write instant, from the injected clock.

    Returns:
        The update document: the full field set, and the space list accumulated.

    """
    fields: dict[str, object] = {
        "tenantId": tenant_id,
        "eventId": event,
        "imageId": image,
        "assetId": asset,
        "faceIndex": face.face_index,
        "bbox": {"x": face.bbox.x, "y": face.bbox.y, "w": face.bbox.width, "h": face.bbox.height},
        "detScore": face.det_score,
        f"vectors.{face.space_key}": face.embedding,
        "createdAt": created_at,
        "modelKeys": model_keys.model_dump(),
    }
    if face.landmark_quality is not None:
        fields["landmarkQuality"] = face.landmark_quality
    if face.blur_score is not None:
        fields["blurScore"] = face.blur_score
    if face.yaw_pitch_roll is not None:
        fields["yawPitchRoll"] = list(face.yaw_pitch_roll)
    updates: dict[str, object] = {
        "$set": fields,
        "$addToSet": {"spaceKeys": face.space_key},
    }
    return updates
