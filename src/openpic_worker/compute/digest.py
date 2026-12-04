"""One short value that names one deployment, so two plans compare at a glance.

Contract: `docs/CONVENTIONS.md` §9 (a deployment names an immutable release) and
`docs/adr/ADR-0021` (item 6: the plan is a digest). The digest is the plan's own
canonical JSON, never a private format, because a provider that reordered or
re-spelled the plan must not be able to hide the change from a reviewer.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openpic_worker.ports.compute import ComputePlan

__all__ = ["plan_digest"]


def plan_digest(plan: ComputePlan) -> str:
    """Return the ``sha256`` hex digest of a plan's canonical JSON.

    Determinism contract: one plan yields one digest, and any moved field yields
    another, which is what lets a reviewer compare two deployments without
    diffing the whole document. It has no cancellation behaviour: it never awaits.

    Args:
        plan: The validated plan to name.

    Returns:
        The hex digest of ``plan.model_dump_json()``.

    """
    return hashlib.sha256(plan.model_dump_json().encode()).hexdigest()
