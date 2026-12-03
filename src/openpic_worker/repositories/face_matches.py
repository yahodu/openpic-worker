"""The face-match upsert: the only producer of ``face_matches`` (schema §17.5).

Contract: `docs/CONVENTIONS.md` §1.2 (full upserts on
``{profileId, imageId, faceIndex}``) and the schema's §17.5. The documented
unique key makes a re-run idempotent; a concurrent upsert that loses the key race
is retried once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.repositories.base import _object_id, _Repository
from openpic_worker.repositories.collections import FACE_MATCHES

if TYPE_CHECKING:
    from openpic_worker.repositories.base import ClientSessionPort

__all__ = ["FaceMatchesRepository"]


class FaceMatchesRepository(_Repository):
    """The repository over ``face_matches`` (schema §17.5)."""

    async def upsert_match(
        self,
        profile_id: str,
        *,
        event_id: str,
        image_id: str,
        face_index: int,
        similarity: float,
        space_key: str,
        model_key: str,
        session: ClientSessionPort | None = None,
    ) -> bool:
        """Insert or replace one profile-to-face match.

        Args:
            profile_id: The attendee profile the match belongs to.
            event_id: The event the envelope names.
            image_id: The event image the face was found in.
            face_index: The face's index within the image.
            similarity: The similarity score the search answered.
            space_key: The embedding space the score was computed in.
            model_key: The recognition model that produced the vector.
            session: The transaction session, when one was passed.

        Returns:
            ``True`` when the upsert matched or inserted the row.

        """
        event = _object_id(event_id)
        profile = _object_id(profile_id)
        image = _object_id(image_id)
        update: dict[str, object] = {
            "$set": {
                "tenantId": self._handle.tenant_id,
                "eventId": event,
                "profileId": profile,
                "imageId": image,
                "faceIndex": face_index,
                "similarity": similarity,
                "spaceKey": space_key,
                "modelKey": model_key,
                "createdAt": self._handle.clock.now(),
            }
        }
        return await self._handle.update_one(
            FACE_MATCHES,
            {"eventId": event, "profileId": profile, "imageId": image, "faceIndex": face_index},
            update,
            upsert=True,
            session=session,
        )
