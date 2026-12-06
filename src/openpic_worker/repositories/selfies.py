"""The selfie reader, its lease writes and the stored query vector.

Contract: `docs/CONVENTIONS.md` §1.2 (``selfies`` may be written only in
``embedding`` and ``spaceKey`` plus the ``processing`` lease fields) and the
schema's §16.4 and §18.2. The module reads a validated ``SelfieDoc`` so the
pipeline never indexes into a raw mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.work_items import SelfieDoc
from openpic_worker.repositories.base import _object_id, _Repository
from openpic_worker.repositories.bson_types import Binary
from openpic_worker.repositories.collections import SELFIES

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import timedelta

    from openpic_worker.repositories.bson_types import Binary

__all__ = ["SelfiesRepository"]

#: The kind a tenant or event mismatch is logged with.
_KIND = "selfie"


class SelfiesRepository(_Repository):
    """The repository over ``selfies`` (schema §16.4)."""

    async def get(self, selfie_id: str, *, event_id: str) -> SelfieDoc | None:
        """Read one selfie, refusing a foreign tenant or event as absent.

        Args:
            selfie_id: The selfie's id.
            event_id: The event the envelope names.

        Returns:
            The validated document, or ``None`` when it is absent or foreign.

        """
        return await self._read(
            SELFIES,
            {"_id": _object_id(selfie_id), "eventId": _object_id(event_id)},
            model=SelfieDoc,
            kind=_KIND,
            item_id=selfie_id,
            event_id=event_id,
        )

    async def claim(
        self, selfie_id: str, *, event_id: str, worker_id: str, lease: timedelta
    ) -> SelfieDoc | None:
        """Take the lease in one atomic update, or skip silently.

        Args:
            selfie_id: The selfie's id.
            event_id: The event the envelope names.
            worker_id: The worker claiming the lease.
            lease: How long the lease lasts.

        Returns:
            The claimed document, or ``None`` when another claimer won it.

        """
        return await self._claim(
            SELFIES,
            selfie_id,
            event_id=event_id,
            worker_id=worker_id,
            lease=lease,
            model=SelfieDoc,
        )

    async def renew_lease(
        self, selfie_id: str, *, event_id: str, worker_id: str, lease: timedelta
    ) -> bool:
        """Extend a lease this worker still holds.

        Args:
            selfie_id: The selfie's id.
            event_id: The event the envelope names.
            worker_id: The worker the lease must still name.
            lease: The renewed length.

        Returns:
            ``True`` when the row still carried this worker's lease.

        """
        return await self._handle.update_one(
            SELFIES,
            {
                "_id": _object_id(selfie_id),
                "eventId": _object_id(event_id),
                "processing.workerId": worker_id,
            },
            {"$set": {"processing.leaseExpiresAt": self._handle.clock.now() + lease}},
        )

    async def stored_vector(self, selfie_id: str, *, event_id: str) -> Binary | None:
        """Read the stored float32 vector, refusing a foreign or unembedded row.

        The read is the raw document, not the validated ``SelfieDoc``, because the
        embedding is biometric data the read model does not carry (schema §16.4).
        A foreign tenant or event is treated as absent, exactly as the read model
        path does, so no vector ever crosses an event boundary (conventions §1.3).

        Args:
            selfie_id: The selfie's id.
            event_id: The event the envelope names.

        Returns:
            The stored ``Binary`` subtype 9 vector, or ``None`` when the row is
            absent, foreign or was never embedded.

        """
        document = await self._handle.find_one(
            SELFIES,
            {"_id": _object_id(selfie_id), "eventId": _object_id(event_id)},
        )
        if document is None or not self._owns(document, event_id=event_id):
            return None
        embedding = document.get("embedding")
        return embedding if isinstance(embedding, Binary) else None

    async def store_embedding(
        self,
        selfie_id: str,
        *,
        event_id: str,
        worker_id: str,
        embedding: Binary | Sequence[float],
        space_key: str,
    ) -> bool:
        """Store the query vector beside the space it belongs to.

        Contract §10.3.1: the ``worker_id`` is required, so the update cannot
        omit the lease predicate. The filter names the id, the event and
        ``processing.workerId``, so a row the sweep reclaimed matches nothing and
        no orphan vector is written (conventions §1.3). The value is stored as it
        arrives: the arm hands over the BSON subtype-9 payload
        ``contracts.faces.encode_embedding`` built, and this write neither
        re-encodes nor converts, because converting is how the index form is lost
        (ADR-0018 D2).

        Args:
            selfie_id: The selfie's id.
            event_id: The event the envelope names.
            worker_id: The worker whose lease must still be on the row.
            embedding: The encoded payload, or a caller's vector for a probe.
            space_key: The embedding space the vector lives in.

        Returns:
            ``True`` when the row still carried this worker's lease.

        """
        return await self._handle.update_one(
            SELFIES,
            {
                "_id": _object_id(selfie_id),
                "eventId": _object_id(event_id),
                "processing.workerId": worker_id,
            },
            {"$set": {"embedding": embedding, "spaceKey": space_key}},
        )
