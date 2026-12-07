"""The attendee-profile reader and the pointer-guarded match projection.

Contract: `docs/CONVENTIONS.md` §1.2 (``attendee_event_profiles`` may be written
only in ``status``, ``matchCount``, ``lastMatchRunAt`` and ``updatedAt``, and only
in the ``match_incremental`` arm) and the schema's §15.3. ADR-0007 makes the
projection pointer-guarded: the filter names the active selfie the projection was
computed from, so a stale run cannot overwrite a newer profile.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.work_items import AttendeeEventProfileDoc, ProfileStatus
from openpic_worker.repositories.base import _object_id, _Repository
from openpic_worker.repositories.collections import ATTENDEE_EVENT_PROFILES

if TYPE_CHECKING:
    from datetime import datetime

    from openpic_worker.repositories.base import ClientSessionPort

__all__ = ["ProfilesRepository"]

#: The kind a tenant or event mismatch is logged with.
_KIND = "attendee_event_profile"


class ProfilesRepository(_Repository):
    """The repository over ``attendee_event_profiles`` (schema §15.3)."""

    async def get(self, profile_id: str, *, event_id: str) -> AttendeeEventProfileDoc | None:
        """Read one attendee profile, refusing a foreign tenant or event as absent.

        Args:
            profile_id: The profile's id.
            event_id: The event the envelope names.

        Returns:
            The validated document, or ``None`` when it is absent or foreign.

        """
        return await self._read(
            ATTENDEE_EVENT_PROFILES,
            {"_id": _object_id(profile_id), "eventId": _object_id(event_id)},
            model=AttendeeEventProfileDoc,
            kind=_KIND,
            item_id=profile_id,
            event_id=event_id,
        )

    async def write_match_projection(
        self,
        profile_id: str,
        *,
        event_id: str,
        active_selfie_id: str,
        status: ProfileStatus,
        match_count: int,
        last_match_run_at: datetime,
        session: ClientSessionPort | None = None,
    ) -> bool:
        """Write the match projection, only while the active selfie is unchanged.

        Docstring contract: `docs/API Contract.md` §10.3.1 and ADR-0007. The
        write is pointer-guarded: the filter names the active selfie the
        projection was computed from, so a stale run cannot overwrite a newer
        profile, and it refuses a withdrawn profile so a run in flight cannot
        resurrect one.

        Args:
            profile_id: The profile's id.
            event_id: The event the envelope names.
            active_selfie_id: The selfie the projection was computed from; it is
                the pointer guard, not a field this write may change.
            status: The participation state to project.
            match_count: The number of matches the run produced.
            last_match_run_at: The instant the run started at, which is the
                watermark the next run searches from.
            session: The transaction session, when one was passed.

        Returns:
            ``True`` when the row still pointed at that selfie and was live.

        """
        return await self._handle.update_one(
            ATTENDEE_EVENT_PROFILES,
            {
                "_id": _object_id(profile_id),
                "eventId": _object_id(event_id),
                "activeSelfieId": _object_id(active_selfie_id),
                "status": {"$ne": ProfileStatus.withdrawn.value},
            },
            {
                "$set": {
                    "status": status.value,
                    "matchCount": match_count,
                    "lastMatchRunAt": last_match_run_at,
                    "updatedAt": self._handle.clock.now(),
                }
            },
            session=session,
        )
