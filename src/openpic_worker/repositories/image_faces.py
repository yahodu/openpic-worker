"""The image-face upsert: the only producer of ``imageFaces`` (schema §17.3).

Contract: `docs/CONVENTIONS.md` §1.2 (full upserts on ``{imageId, faceIndex}``)
and the schema's §17.3. The documented unique key makes every re-run idempotent,
so a concurrent upsert that loses the key race is retried once and answers the
same ``True`` as the winner.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.repositories.base import _object_id, _Repository
from openpic_worker.repositories.collections import IMAGE_FACES

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["ImageFacesRepository"]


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
