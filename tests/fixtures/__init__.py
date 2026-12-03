"""The harness seams every spec imports: the layer vocabulary, time and randomness.

Contract: `docs/CONVENTIONS.md` §3 — the enforced layer markers, the injected
clock and the seeded generator. The modules of this package are exempt from the
AST guards in :mod:`fixtures.ast_guard` where they are the seam itself, exactly
as the shipped worker's `Clock` adapter will be.
"""

from __future__ import annotations

from fixtures.determinism import FixedClock, fixed_clock, seeded_random

__all__ = ["FixedClock", "fixed_clock", "seeded_random"]
