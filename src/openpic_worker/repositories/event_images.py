"""The event-image reader and its lease and face-count writes.

Contract: `docs/CONVENTIONS.md` §1.2 (``event_images`` may be written only in
``faceCount`` and the ``processing`` lease fields) and the schema's §16.3 and
§18.2. The module reads a validated ``EventImageDoc`` and never returns the
stored mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.work_items import EventImageDoc
from openpic_worker.repositories.base import _object_id, _Repository
from openpic_worker.repositories.collections import EVENT_IMAGES

if TYPE_CHECKING:
    from datetime import timedelta

__all__ = ["EventImagesRepository"]

#: The kind a tenant or event mismatch is logged with.
_KIND = "event_image"


class EventImagesRepository(_Repository):
    """The repository over ``event_images`` (schema §16.3)."""

    async def get(self, image_id: str, *, event_id: str) -> EventImageDoc | None:
        """Read one event image, refusing a foreign tenant or event as absent.

        Args:
            image_id: The event image's id.
            event_id: The event the envelope names.

        Returns:
            The validated document, or ``None`` when it is absent or foreign.

        """
        return await self._read(
            EVENT_IMAGES,
            {"_id": _object_id(image_id), "eventId": _object_id(event_id)},
            model=EventImageDoc,
            kind=_KIND,
            item_id=image_id,
            event_id=event_id,
        )

    async def claim(
        self, image_id: str, *, event_id: str, worker_id: str, lease: timedelta
    ) -> EventImageDoc | None:
        """Take the lease in one atomic update, or skip silently.

        Args:
            image_id: The event image's id.
            event_id: The event the envelope names.
            worker_id: The worker claiming the lease.
            lease: How long the lease lasts.

        Returns:
            The claimed document, or ``None`` when another claimer won it.

        """
        return await self._claim(
            EVENT_IMAGES,
            image_id,
            event_id=event_id,
            worker_id=worker_id,
            lease=lease,
            model=EventImageDoc,
        )

    async def renew_lease(
        self, image_id: str, *, event_id: str, worker_id: str, lease: timedelta
    ) -> bool:
        """Extend a lease this worker still holds.

        Args:
            image_id: The event image's id.
            event_id: The event the envelope names.
            worker_id: The worker the lease must still name.
            lease: The renewed length.

        Returns:
            ``True`` when the row still carried this worker's lease.

        """
        return await self._handle.update_one(
            EVENT_IMAGES,
            {
                "_id": _object_id(image_id),
                "eventId": _object_id(event_id),
                "processing.workerId": worker_id,
            },
            {"$set": {"processing.leaseExpiresAt": self._handle.clock.now() + lease}},
        )

    async def set_face_count(self, image_id: str, *, event_id: str, face_count: int) -> bool:
        """Record the number of faces found in an event image.

        Args:
            image_id: The event image's id.
            event_id: The event the envelope names.
            face_count: The detected face count.

        Returns:
            ``True`` when the row matched.

        """
        return await self._handle.update_one(
            EVENT_IMAGES,
            {"_id": _object_id(image_id), "eventId": _object_id(event_id)},
            {"$set": {"faceCount": face_count}},
        )
