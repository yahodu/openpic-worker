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
    from collections.abc import Sequence

    from openpic_worker.contracts.face_match import FaceMatchDoc
    from openpic_worker.repositories.base import ClientSessionPort

__all__ = ["FaceMatchesRepository", "upsert_matches"]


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


async def upsert_matches(repository: FaceMatchesRepository, rows: Sequence[FaceMatchDoc]) -> int:
    """Upsert one profile's scored matches in one unordered batch.

    Contract §10.3.1 and schema §17.5: the batch is keyed on ``{profileId,
    imageId, faceIndex}`` with a full ``$setOnInsert``, so a re-run is a no-op
    row for row and a match an attendee already saw or hid is never rewritten.
    The tenant filter is added by the handle, so the batch cannot cross it.

    Args:
        repository: The face-matches repository the batch is written through.
        rows: One validated match row per scored decision; empty is a no-op.

    Returns:
        How many rows the batch actually inserted.

    """
    if not rows:
        return 0
    return await repository._bulk_upsert(
        FACE_MATCHES,
        [
            (
                {
                    "eventId": _object_id(row.event_id),
                    "profileId": _object_id(row.profile_id),
                    "imageId": _object_id(row.image_id),
                    "faceIndex": row.face_index,
                },
                {"$setOnInsert": _match_fields(row)},
            )
            for row in rows
        ],
    )


def _match_fields(row: FaceMatchDoc) -> dict[str, object]:
    """Return the whole document one match is inserted with (schema §17.5).

    Args:
        row: The validated match row.

    Returns:
        The wire-spelled field set, with every reference as its BSON identifier.

    """
    fields: dict[str, object] = {
        str(key): value for key, value in row.model_dump(by_alias=True).items()
    }
    fields["eventId"] = _object_id(row.event_id)
    fields["profileId"] = _object_id(row.profile_id)
    fields["imageId"] = _object_id(row.image_id)
    fields["selfieId"] = _object_id(row.selfie_id)
    return fields
