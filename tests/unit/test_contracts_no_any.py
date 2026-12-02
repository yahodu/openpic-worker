"""U10 — no ``Any`` in a shipped annotation, and no ``dict[str, Any]`` at a boundary.

Contract: `docs/CONVENTIONS.md` §8 (``ty`` strict over ``src/`` and ``tests/``;
**no ``Any``** — model the type or narrow it) and §4 (no ``dict[str, Any]`` in a
domain signature; an open payload is not a licence to use one elsewhere).

The guard reads the shipped AST rather than importing it, so it measures the
modules a worker process would actually load. It names the contract package
first: an absent boundary would let the rule pass vacuously.

The contract package does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

#: The shipped package, and the boundary this card adds inside it.
PACKAGE = Path("src") / "openpic_worker"
CONTRACT_PACKAGE = PACKAGE / "contracts"

#: The two container spellings the rule names.
DICT_NAMES = frozenset({"dict", "Dict"})


def _shipped_modules(repo_root: Path) -> tuple[Path, ...]:
    """Return every shipped module, and require the contract package to exist.

    Args:
        repo_root: Repository root.

    Returns:
        Every ``.py`` file under ``src/openpic_worker``, sorted.

    """
    contract_package = repo_root / CONTRACT_PACKAGE
    assert contract_package.is_dir(), (
        "the boundary models must exist at src/openpic_worker/contracts/: the no-Any "
        "rule is measured over them, and an absent package would let it pass vacuously"
    )
    return tuple(sorted((repo_root / PACKAGE).rglob("*.py")))


def _annotations(node: ast.AST) -> list[ast.expr]:
    """Return every annotation a definition or an assignment carries.

    Args:
        node: One AST node.

    Returns:
        The annotations attached to it; empty for a node that has none.

    """
    if isinstance(node, ast.AnnAssign):
        return [node.annotation]
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    arguments = node.args
    found = [
        argument.annotation
        for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if argument.annotation is not None
    ]
    found.extend(
        optional.annotation
        for optional in (arguments.vararg, arguments.kwarg)
        if optional is not None and optional.annotation is not None
    )
    if node.returns is not None:
        found.append(node.returns)
    return found


def _mentions_any(annotation: ast.expr) -> bool:
    """Return whether an annotation names ``Any``, bare or as ``typing.Any``.

    Args:
        annotation: The annotation expression.

    Returns:
        ``True`` when the annotation or anything inside it names ``Any``.

    """
    return any(
        (isinstance(child, ast.Name) and child.id == "Any")
        or (isinstance(child, ast.Attribute) and child.attr == "Any")
        for child in ast.walk(annotation)
    )


def _is_dict_of_any(annotation: ast.expr) -> bool:
    """Return whether an annotation is a ``dict`` whose value type is ``Any``.

    Args:
        annotation: The annotation expression.

    Returns:
        ``True`` for ``dict[str, Any]`` and its ``Dict`` spelling.

    """
    for child in ast.walk(annotation):
        if not isinstance(child, ast.Subscript):
            continue
        if not isinstance(child.value, ast.Name) or child.value.id not in DICT_NAMES:
            continue
        elements = child.slice.elts if isinstance(child.slice, ast.Tuple) else ()
        if any(_mentions_any(element) for element in elements):
            return True
    return False


def _definitions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return every function and method defined in a module.

    Args:
        tree: The parsed module.

    Returns:
        The definitions, in source order.

    """
    return [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _any_offenders(relative: str, tree: ast.AST) -> list[str]:
    """Return one entry per annotation that names ``Any``.

    Args:
        relative: The module's path under ``src/openpic_worker``.
        tree: The parsed module.

    Returns:
        One ``path:line annotates Any`` entry per offending annotation.

    """
    return [
        f"{relative}:{annotation.lineno} annotates Any"
        for node in ast.walk(tree)
        for annotation in _annotations(node)
        if _mentions_any(annotation)
    ]


def _boundary_offenders(relative: str, tree: ast.AST) -> list[str]:
    """Return one entry per public signature that takes or returns ``dict[..., Any]``.

    Args:
        relative: The module's path under ``src/openpic_worker``.
        tree: The parsed module.

    Returns:
        One ``path:line name takes or returns a dict of Any`` entry per offender.

    """
    offenders: list[str] = []
    for definition in _definitions(tree):
        if definition.name.startswith("_"):
            continue
        offenders.extend(
            f"{relative}:{definition.lineno} {definition.name} takes or returns dict[..., Any]"
            for annotation in _annotations(definition)
            if _is_dict_of_any(annotation)
        )
    return offenders


class TestNoAny:
    """U10 — ``Any`` never annotates shipped code, and no public boundary takes one."""

    def test_no_shipped_annotation_names_any(self, repo_root: Path) -> None:
        """An ``Any`` annotation is an unmodelled boundary, so it is refused."""
        offenders: list[str] = []
        for module in _shipped_modules(repo_root):
            relative = module.relative_to(repo_root / PACKAGE).as_posix()
            tree = ast.parse(module.read_text(encoding="utf-8"))
            offenders.extend(_any_offenders(relative, tree))

        assert offenders == [], (
            "no shipped annotation may name Any (conventions §4, §8), found: "
            f"{', '.join(offenders)}"
        )

    def test_no_public_signature_takes_or_returns_a_dict_of_any(self, repo_root: Path) -> None:
        """A public boundary models its payload or narrows it, and never opens it to ``Any``."""
        offenders: list[str] = []
        for module in _shipped_modules(repo_root):
            relative = module.relative_to(repo_root / PACKAGE).as_posix()
            tree = ast.parse(module.read_text(encoding="utf-8"))
            offenders.extend(_boundary_offenders(relative, tree))

        assert offenders == [], (
            "no public signature may take or return dict[str, Any] (conventions §4), "
            f"found: {', '.join(offenders)}"
        )
