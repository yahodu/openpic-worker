"""The admin commands' typed boundary: validated arguments in, one JSON report out.

Contract: `docs/CONVENTIONS.md` §7 (an admin command validates the same
environment the worker boots with) and §8 (a boundary model, never a free
mapping). The report shapes are the command's output contract, so each one is a
model whose camelCase spelling is the JSON the operator reads.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from openpic_worker.contracts._base import ContractModel
from openpic_worker.contracts.ids import ObjectIdHex, SpaceKey

__all__ = [
    "BACKFILL_DEFAULT_LIMIT",
    "BACKFILL_LIMIT_BOUNDS",
    "BackfillResult",
    "IndexCheckReport",
    "IndexSpec",
    "SpaceCoverageArguments",
    "SpaceCoverageReport",
    "VectorBackfillArguments",
]

#: The inclusive per-invocation bound of a backfill, so no run is unbounded.
BACKFILL_LIMIT_BOUNDS = (1, 1000)

#: The bound an operator who passes none gets (schema §17.2's bounded sweep).
BACKFILL_DEFAULT_LIMIT = 100


class IndexSpec(BaseModel):
    """One regular index the schema declares on ``imageFaces`` (§17.3).

    The name is the one MongoDB generates from the keys, so the declaration can
    be compared with a live catalogue by name.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    keys: tuple[tuple[str, int], ...]
    unique: bool = False


class IndexCheckReport(ContractModel):
    """The index check's answer: what was compared and what drifted (§17.3, §21)."""

    ok: bool
    checked: int
    missing: tuple[str, ...]
    mismatched: tuple[str, ...]
    unsupported: tuple[str, ...]


class SpaceCoverageArguments(ContractModel):
    """The coverage report's validated arguments (§17.3)."""

    space_key: SpaceKey
    #: The event to scope the report to; absent means every event.
    event_id: ObjectIdHex | None = None


class SpaceCoverageReport(ContractModel):
    """The measured coverage, in the arithmetic the promotion guard enforces (§9.6)."""

    space_key: SpaceKey
    covered: int
    total: int
    coverage_percent: float
    required: float
    meets_promotion_coverage: bool


class VectorBackfillArguments(ContractModel):
    """The vector backfill's validated arguments (§17.2 step 3, §17.3)."""

    space_key: SpaceKey
    limit: int = Field(
        default=BACKFILL_DEFAULT_LIMIT,
        ge=BACKFILL_LIMIT_BOUNDS[0],
        le=BACKFILL_LIMIT_BOUNDS[1],
    )
    #: The ``_id`` the previous run reached, or ``None`` to start from the beginning.
    cursor: ObjectIdHex | None = None
    #: Whether the operator accepted that this run writes.
    confirm: bool = False
    #: A run that prints the plan and writes nothing, whatever ``confirm`` says.
    dry_run: bool = False


class BackfillResult(ContractModel):
    """What one bounded backfill invocation did, and where to resume (§17.2)."""

    space_key: SpaceKey
    scanned: int
    written: int
    next_cursor: str | None = None
