"""The route registry: one arm per work kind, and the report surface it owns.

Contract: `docs/CONVENTIONS.md` §1.3 (the report route is the single publisher of
match outcomes) and §6.3 (the per-envelope report client and batcher), and
`docs/API Contract.md` §10.4 (the three message kinds and what each one names).

The registry is declared here rather than inferred from the tree so a spec can
state the boundary the card asks for: an arm that reports names its report
surface, and an arm that must not report names ``None``. The ``module`` and
``handler`` are strings, so importing this module never imports an arm that does
not exist yet; a spec resolves only the route it is judging.
"""

from __future__ import annotations

from dataclasses import dataclass

from openpic_worker.contracts.envelope import QueueKind

__all__ = ["ARM_ROUTES", "ArmRoute"]


@dataclass(frozen=True)
class ArmRoute:
    """One work kind's arm: the module, its entry point and its report surface.

    ``report_surface`` is the wiring field a reporting arm accumulates report
    items on, or ``None`` for an arm that reports nothing at all.
    """

    kind: QueueKind
    module: str
    handler: str
    report_surface: str | None


#: Every arm of the pipeline, by the kind it consumes.
ARM_ROUTES: tuple[ArmRoute, ...] = (
    ArmRoute(
        kind=QueueKind.event_image,
        module="openpic_worker.pipeline.arms.event_image",
        handler="run_event_image_item",
        report_surface="reports",
    ),
    ArmRoute(
        kind=QueueKind.selfie,
        module="openpic_worker.pipeline.arms.selfie",
        handler="run_selfie_item",
        report_surface="reports",
    ),
    ArmRoute(
        kind=QueueKind.match_incremental,
        module="openpic_worker.pipeline.arms.match_incremental",
        handler="run_match_incremental_item",
        report_surface=None,
    ),
)
