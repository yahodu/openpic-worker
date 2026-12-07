"""Read the modes the shipped entry point implements, from its own source.

``tests/integration/test_compose_stack.py`` pins the container's worker
healthcheck to a mode of ``python -m openpic_worker`` rather than to the serving
invocation, and ``tests/docs/test_operations_runbook.py`` pins the runbook to
name that mode. Both read the flags ``src/openpic_worker/__main__.py`` spells, so
a mode added where it is implemented is picked up for free and a flag invented in
the compose file or in the runbook is refused.

Contract: `docs/CONVENTIONS.md` §2 (a guard reads the artefact it polices from
disk) and §9 (the container reports its own health).

"""

from __future__ import annotations

import ast
from pathlib import Path

__all__ = ["ENTRY_POINT_MODULE", "entry_point_mode_flags"]

#: The module that turns a command-line flag into a non-serving mode.
ENTRY_POINT_MODULE = Path("src") / "openpic_worker" / "__main__.py"

#: The spelling of a command-line flag, as opposed to a bare word of prose.
_FLAG_PREFIX = "--"


def _selects_a_mode(value: str) -> bool:
    """Return whether a string literal is a flag that can select a mode.

    A bare ``--`` is the conventional end-of-options separator, not a mode: it
    names nothing, so a caller that passes it still reaches the serving call.
    Only a ``--`` with a name after it (``--plan``) is a flag a pin may accept.

    Args:
        value: One string literal the entry point's source spells.

    Returns:
        ``True`` when the literal is a named ``--`` flag.

    """
    if not value.startswith(_FLAG_PREFIX):
        return False
    return value[len(_FLAG_PREFIX) :].strip("-_") != ""


def entry_point_mode_flags(root: Path) -> tuple[str, ...]:
    """Return the flags the entry point's source spells, sorted.

    A flag the module never names cannot select a mode: ``__main__`` consults
    only the arguments it knows, so an unknown flag leaves the serving call in
    place. The module's own named ``--``-prefixed string literals are therefore
    the closed set of modes a caller may pass, read from the module rather than
    kept as a second list here. The bare ``--`` separator selects nothing and is
    not one of them.

    Args:
        root: The checkout root.

    Returns:
        The distinct flags, sorted — ``("--plan",)`` on the trunk.

    """
    module = root / ENTRY_POINT_MODULE
    assert module.is_file(), (
        f"{ENTRY_POINT_MODULE} must be committed: it is the entry point the container "
        "runs, and the healthcheck pins read its modes from it"
    )
    flags = {
        node.value
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _selects_a_mode(node.value)
    }
    return tuple(sorted(flags))
