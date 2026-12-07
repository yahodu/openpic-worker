"""The kind-to-arm table: which module owns a work kind, and whether it claims a row.

Contract: `docs/API Contract.md` §10.4 — the ten-field envelope serves all three
kinds, so a consumer needs one row per ``kind`` before it can dispatch; and §10.3.1,
where "the claim" is the atomic lease of a work item. A ``match_incremental``
envelope names an attendee's ``profileId`` in place of a media id, and a profile is
never leased, so that row claims nothing.

The table is data, not wiring: the boot builds the loop's ``handlers`` mapping from
``arm``, and the claim path reads ``claims`` before it asks a repository for a
lease.
"""

from __future__ import annotations

from dataclasses import dataclass

from openpic_worker.contracts.envelope import QueueKind

__all__ = ["ROUTES", "Route"]


@dataclass(frozen=True, slots=True)
class Route:
    """One work kind's arm module and whether its item owns a leaseable row.

    Attributes:
        kind: The kind the envelope names; it is the table's own key.
        arm: The dotted module path of the arm that processes the item.
        claims: Whether the item is claimed as a document with a ``processing``
            lease (§10.3.1); ``False`` for a profile-driven re-run.

    """

    kind: QueueKind
    arm: str
    claims: bool


#: Every kind the broker can deliver, with the one arm that processes it.
ROUTES: dict[QueueKind, Route] = {
    QueueKind.event_image: Route(
        kind=QueueKind.event_image,
        arm="openpic_worker.pipeline.arms.event_image",
        claims=True,
    ),
    QueueKind.selfie: Route(
        kind=QueueKind.selfie,
        arm="openpic_worker.pipeline.arms.selfie",
        claims=True,
    ),
    QueueKind.match_incremental: Route(
        kind=QueueKind.match_incremental,
        arm="openpic_worker.pipeline.arms.match_incremental",
        claims=False,
    ),
}
