"""AST guards that keep clock reads, randomness and sleeps at the seam.

Contract: `docs/CONVENTIONS.md` §3 — time comes from an injected `Clock`,
randomness from a seeded `Random`, and no `sleep` is used for synchronisation.
A convention that only prose states decays, so the harness scans the shipped
trees and reports every direct read.

A violation names the file, the 1-based line and the **canonical** call, so the
import style cannot dodge the guard: `datetime.now` after
`from datetime import datetime` is reported as `datetime.datetime.now`, the same
as `datetime.datetime.now` after `import datetime`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

#: The direct wall-clock and unseeded module-level random reads, canonically named.
FORBIDDEN_CALLS = frozenset(
    {
        "datetime.datetime.now",
        "datetime.datetime.utcnow",
        "datetime.datetime.today",
        "datetime.date.today",
        "time.time",
        "random.random",
        "random.randint",
        "random.randrange",
        "random.choice",
        "random.choices",
        "random.shuffle",
        "random.sample",
        "random.uniform",
        "random.getrandbits",
    }
)

#: The timed sleeps that are synchronisation unless their delay is the literal 0.
FORBIDDEN_SLEEPS = frozenset({"asyncio.sleep", "time.sleep"})

#: The directory whose `*.py` files a guard never scans.
_CACHE_DIRECTORY = "__pycache__"


@dataclass(frozen=True)
class Violation:
    """One direct read, as reported by a guard."""

    relpath: str
    lineno: int
    call: str


def _scanned_files(
    root: Path, allowed_prefixes: Sequence[str], allowed_modules: Sequence[str] = ()
) -> Iterator[tuple[str, Path]]:
    """Yield every scannable module under `root`, in a stable order.

    Args:
        root: The tree to walk.
        allowed_prefixes: Root-relative prefixes the guard must exempt.
        allowed_modules: Root-relative module paths the guard must exempt, matched
            exactly, so the seam module itself is not reported.

    Yields:
        The root-relative POSIX path and the absolute path of each module.

    """
    for path in sorted(root.rglob("*.py")):
        if _CACHE_DIRECTORY in path.parts:
            continue

        relpath = path.relative_to(root).as_posix()

        if relpath in allowed_modules:
            continue

        if any(relpath.startswith(prefix) for prefix in allowed_prefixes):
            continue

        yield relpath, path


def import_aliases(module: ast.Module) -> dict[str, str]:
    """Map every imported name to the canonical dotted path of its source.

    Args:
        module: The parsed module.

    Returns:
        Local name -> canonical name, e.g. ``{"datetime": "datetime.datetime"}``
        after ``from datetime import datetime``.

    """
    aliases: dict[str, str] = {}

    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    return aliases


def canonical_name(node: ast.expr, aliases: dict[str, str]) -> str | None:
    """Return the canonical dotted name of an expression.

    Args:
        node: The expression, usually a call's ``func``.
        aliases: The module's import map.

    Returns:
        The canonical name, or ``None`` when the expression does not start at a
        name that can be resolved, such as ``random.Random(0).random``.

    """
    attributes: list[str] = []
    current: ast.expr = node

    while isinstance(current, ast.Attribute):
        attributes.append(current.attr)
        current = current.value

    if not isinstance(current, ast.Name):
        return None

    attributes.append(aliases.get(current.id, current.id))

    return ".".join(reversed(attributes))


def clock_and_random_violations(
    root: Path, allowed_prefixes: Sequence[str] = (), allowed_modules: Sequence[str] = ()
) -> list[Violation]:
    """Report every direct wall-clock or unseeded-random read under `root`.

    Args:
        root: The tree to scan.
        allowed_prefixes: Root-relative prefixes the guard must exempt, so the
            harness's own seam is not reported as a violation.
        allowed_modules: Root-relative module paths the guard must exempt exactly:
            the clock seam reads the wall clock, and nothing else may.

    Returns:
        The violations, ordered by path and line.

    """
    violations: list[Violation] = []

    for relpath, path in _scanned_files(root, allowed_prefixes, allowed_modules):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)

        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue

            call = canonical_name(node.func, aliases)

            if call in FORBIDDEN_CALLS:
                violations.append(Violation(relpath, node.lineno, call))

    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))


def synchronisation_sleeps(
    root: Path, allowed_prefixes: Sequence[str] = (), allowed_modules: Sequence[str] = ()
) -> list[Violation]:
    """Report every timed `asyncio.sleep`/`time.sleep` under `root`.

    Args:
        root: The tree to scan.
        allowed_prefixes: Root-relative prefixes the guard must exempt, so the
            harness's bounded wait helper is not reported as a violation.
        allowed_modules: Root-relative module paths the guard must exempt exactly:
            the clock seam is the one module whose sleep is the delay itself.

    Returns:
        The violations, ordered by path and line.

    """
    violations: list[Violation] = []

    for relpath, path in _scanned_files(root, allowed_prefixes, allowed_modules):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)

        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue

            call = canonical_name(node.func, aliases)

            if call not in FORBIDDEN_SLEEPS:
                continue

            delay = node.args[0] if node.args else None

            if isinstance(delay, ast.Constant) and delay.value == 0:
                continue

            violations.append(Violation(relpath, node.lineno, call))

    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))
