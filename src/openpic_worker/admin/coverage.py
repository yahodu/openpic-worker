"""The promotion's coverage arithmetic, shared with the guard that enforces it.

Contract: `docs/CONVENTIONS.md` §7 (the coverage report is an admin process) and
the API contract's §9.6 with `openpic-webapp ADR-1015`: the percentage rounds
half-up to two decimals, an empty collection is fully covered, and a space
promotes at 99.9 % or above.

The report an operator reads before a promotion and the refusal the gate answers
call the same two functions, so the two numbers can never disagree.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

__all__ = [
    "PROMOTION_COVERAGE_THRESHOLD_PERCENT",
    "backfill_coverage_percent",
    "meets_promotion_coverage",
]

#: The coverage a space needs before it may be promoted (contract §9.6).
PROMOTION_COVERAGE_THRESHOLD_PERCENT = 99.9

#: The two-decimal grid the guard rounds to, spelled as the guard rounds it.
_TWO_DECIMALS = Decimal("0.01")

#: What a collection with no rows left to backfill reports (`openpic-webapp ADR-1015`).
_FULLY_COVERED = 100.0


def backfill_coverage_percent(covered: int, total: int) -> float:
    """Return the share of face rows that carry a space, rounded half-up.

    ``Decimal`` is the arithmetic because a binary float rounds 99.985 to 99.98:
    the guard rounds half-up, so this function does too.

    Args:
        covered: How many face rows already carry the space.
        total: How many face rows exist in the same scope.

    Returns:
        The percentage to two decimals, or ``100.0`` when there is nothing left
        to backfill.

    """
    if total == 0:
        return _FULLY_COVERED
    percent = (Decimal(covered) * 100 / Decimal(total)).quantize(
        _TWO_DECIMALS, rounding=ROUND_HALF_UP
    )
    return float(percent)


def meets_promotion_coverage(percent: float) -> bool:
    """Return whether a measured percentage clears the promotion threshold.

    Args:
        percent: The percentage a coverage report measured.

    Returns:
        ``True`` at or above the threshold, because the guard's comparison is
        inclusive (contract §9.6).

    """
    return percent >= PROMOTION_COVERAGE_THRESHOLD_PERCENT
