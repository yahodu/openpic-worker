"""The ``match_incremental`` arm: resolve, look back, run the match, report nothing.

Contract: `docs/API Contract.md` §10.3.1 (the one in-database search and "the
message is a pointer") and §10.3.2 (the report body's union is ``event_image |
selfie`` only, so this kind has no report arm), §10.4 (a ``match_incremental``
envelope carries the attendee's ``profileId`` in its ``id`` slot), the schema's
§15.3 (the profile and its pointer guard), §16.4 (the selfie's stored float32
vector) and §17.4 (the watermark), and `docs/CONVENTIONS.md` §1.2 (the closed
write surface), §1.3 (the report route publishes every outcome), §6.2 (one
``info`` line per run, a skip at ``debug``), §6.4 (the event names) and §7 (every
seam is injected), plus ADR-0007 (§11.1 Q2a: the worker owns this projection;
Q2b: the incremental bound subtracts the configured lookback).

The envelope names the profile. The arm resolves the profile, then the active
selfie it points at, then that selfie's stored vector, and hands the three to
``run_match``, which issues the one search, upserts the matches, writes the
pointer-guarded projection and logs the run. This arm reports nothing: no report
client, no batcher, no publish call — the profile row is its only observable.
A profile that cannot be resolved is skipped as if absent, with one ``debug``
line naming the reason.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from openpic_worker.contracts.work_items import ProfileStatus
from openpic_worker.pipeline.item_scope import item_logger
from openpic_worker.pipeline.match import run_match

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.work_items import AttendeeEventProfileDoc, SelfieDoc
    from openpic_worker.logging.port import Logger
    from openpic_worker.pipeline.match import MatchOutcome, MatchWiring
    from openpic_worker.repositories.bson_types import Binary
    from openpic_worker.repositories.profiles import ProfilesRepository
    from openpic_worker.repositories.selfies import SelfiesRepository

__all__ = ["MatchIncrementalArmWiring", "run_match_incremental_item"]

#: The one ``debug`` line a skipped profile emits (conventions §6.4).
SKIPPED_EVENT = "pipeline.item.skipped"


@dataclass(frozen=True, slots=True)
class MatchIncrementalArmWiring:
    """Every collaborator one ``match_incremental`` item is driven with (§7)."""

    profiles: ProfilesRepository
    selfies: SelfiesRepository
    match: MatchWiring
    logger: Logger


async def run_match_incremental_item(
    envelope: QueueEnvelope, *, wiring: MatchIncrementalArmWiring
) -> MatchOutcome | None:
    """Re-match one profile over the faces newer than its watermark (ADR-0007).

    Docstring contract: `docs/API Contract.md` §10.3.1 and ADR-0007. The arm
    reports nothing, so no report item is built and no batch is flushed; the
    profile projection that ``run_match`` writes is the only observable.

    Args:
        envelope: The pointer message naming the profile in its ``id`` slot.
        wiring: Every collaborator, injected rather than imported.

    Returns:
        The run's outcome, or ``None`` when the profile was skipped as if absent.

    """
    wiring = replace(wiring, logger=item_logger(wiring.logger, envelope))
    resolved = await _resolved(envelope, wiring=wiring)
    if isinstance(resolved, str):
        wiring.logger.debug(
            SKIPPED_EVENT,
            kind=envelope.kind.value,
            itemId=envelope.id,
            reason=resolved,
        )
        return None
    profile, selfie, vector = resolved
    return await run_match(
        envelope,
        profile=profile,
        selfie=selfie,
        query_vector=vector,
        wiring=wiring.match,
    )


async def _resolved(
    envelope: QueueEnvelope, *, wiring: MatchIncrementalArmWiring
) -> tuple[AttendeeEventProfileDoc, SelfieDoc, Binary] | str:
    """Resolve the profile, its active selfie and the stored vector, or a reason.

    Args:
        envelope: The pointer message naming the profile.
        wiring: Every collaborator.

    Returns:
        The three values the run needs, or the skip reason as one string.

    """
    profile = await wiring.profiles.get(envelope.id, event_id=envelope.event_id)
    if profile is None or profile.status is ProfileStatus.withdrawn:
        return "absent" if profile is None else "withdrawn"
    if profile.active_selfie_id is None:
        return "no_active_selfie"
    selfie = await wiring.selfies.get(profile.active_selfie_id, event_id=envelope.event_id)
    if selfie is None:
        return "selfie_absent"
    if not selfie.is_active:
        return "selfie_inactive"
    vector = await wiring.selfies.stored_vector(selfie.id, event_id=envelope.event_id)
    if vector is None:
        return "selfie_not_embedded"
    return profile, selfie, vector
