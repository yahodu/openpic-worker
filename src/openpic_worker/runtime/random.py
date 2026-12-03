"""The randomness seam: a seeded generator, never the process-global one.

Contract: `docs/CONVENTIONS.md` §3 — randomness comes from an injected
``Random`` with a seeded jitter. A module that draws from the module-level
generator makes a failing batch unreplayable, and
``tests/unit/test_harness_ast_guards.py`` reports every such draw.

``seeded_random(seed)`` is the only constructor here: it returns a private
``random.Random``, so the same seed replays the same stream and two callers
never share a generator.
"""

from __future__ import annotations

import random

__all__ = ["seeded_random"]


def seeded_random(seed: int) -> random.Random:
    """Build a private generator seeded from ``seed``.

    Determinism contract: the same seed replays the same stream value for
    value, and the process-global generator is never touched. The generator
    does no I/O, so it has no cancellation behaviour of its own.

    Args:
        seed: The seed that fixes the stream.

    Returns:
        A fresh ``random.Random`` owned by the caller.

    """
    return random.Random(seed)
