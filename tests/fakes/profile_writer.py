"""A profile writer whose pointer guard matched no document.

Contract: `docs/CONVENTIONS.md` §1.2 (``attendee_event_profiles`` is written only
by the ``match_incremental`` arm, in four fields) and §11.1 Q2a (the projection is
pointer-guarded on ``activeSelfieId``).

The fake carries behaviour, not call expectations: it answers exactly what the
repository answers when the attendee switched selfie between the run's read and
its write — ``False``, with no update applied. The arm must turn that answer into
one warn and no second write, so the race is reachable in a unit spec without a
real database and without mutating the store mid-run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from openpic_worker.repositories.profiles import ProfilesRepository

if TYPE_CHECKING:
    from datetime import datetime

    from openpic_worker.contracts.work_items import ProfileStatus
    from openpic_worker.repositories.base import ClientSessionPort

__all__ = ["LostPointerRace"]


class LostPointerRace(ProfilesRepository):
    """A reader that is real, and a writer whose guard matches nothing."""

    def __init__(self, handle: object) -> None:
        """Bind the handle the inherited read goes through.

        Args:
            handle: The tenant-scoped handle the fake is constructed with.

        """
        super().__init__(handle)
        #: Every projection write the arm attempted, in order.
        self.attempts: list[dict[str, object]] = []

    @override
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
        """Answer as the repository does when the active selfie moved underneath the run.

        Args:
            profile_id: The profile the run projected.
            event_id: The event the envelope names.
            active_selfie_id: The selfie the run computed the projection from.
            status: The participation state the run projected.
            match_count: The advanced match count.
            last_match_run_at: The run start instant.
            session: The transaction session, when one was passed.

        Returns:
            ``False``, with no document written.

        """
        del session
        self.attempts.append(
            {
                "profileId": profile_id,
                "eventId": event_id,
                "activeSelfieId": active_selfie_id,
                "status": status,
                "matchCount": match_count,
                "lastMatchRunAt": last_match_run_at,
            }
        )
        return False
