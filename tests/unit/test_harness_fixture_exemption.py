"""U11 — a clock read or a sleep planted in the harness package is still reported.

Contract: `docs/CONVENTIONS.md` §3 — "**Determinism.** No ``sleep`` for
synchronisation, no wall-clock assertions ... Time comes from an injected ``Clock``;
randomness from an injected ``Random``/seeded jitter", policed by
``fixtures.ast_guard`` over the shipped trees.

``tests/unit/test_harness_ast_guards.py`` exempts the whole ``fixtures/`` package from
both guards (``HARNESS_PREFIX``). Measured on the shipped harness: with that prefix a
``datetime.datetime.now()`` planted under ``tests/fixtures/`` is invisible to the
tests-tree scan, and without it the same read is reported; nothing under
``tests/fixtures/`` is reported today, so the prefix carries no weight and only hides
the harness code that builds suite state.

These pins plant a module under ``tests/fixtures/`` and scan ``repo_root / "tests"``
through the shipped ledger's own call: the ``allowed_prefixes`` value is read from
``tests/unit/test_harness_ast_guards.py`` itself, so the pin measures whatever
exemption ships, whether it is narrowed or deleted. The delta against the scan taken
before the module is planted is what keeps the existing ledger entries meaningful: one
planted read must add exactly one entry and move none.

The tree the pins scan is a throw-away copy under ``tmp_path``, not the checkout.
Planting into the real ``tests/`` tree makes a second pytest process on the same
worktree — the board runs several lanes off one checkout — see the planted read and
fail its own ledger assertion. The copy is taken before any row runs and is never
shared, so the claim is unchanged: a planted read under ``tests/fixtures/`` is still
reported, and no other process can observe the plant.
"""

from __future__ import annotations

import ast
import shutil
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import clock_and_random_violations, synchronisation_sleeps

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

pytestmark = pytest.mark.unit

#: The module that owns the ledger and the exemption: the artefact under pin.
LEDGER_MODULE = "tests/unit/test_harness_ast_guards.py"

#: The module planted under the harness package, and the relpath the scan must report.
#: The name is not collected as a spec and sorts last, so a leak is easy to spot.
PLANTED_NAME = "zz_probe_planted.py"
PLANTED_RELPATH = f"fixtures/{PLANTED_NAME}"

#: A direct wall-clock read, in the shape the ledger's own rows use.
CLOCK_SOURCE = "import datetime\n\n\ndef read():\n    return datetime.datetime.now()\n"

#: A timed sleep, the other guard's forbidden call.
SLEEP_SOURCE = "import asyncio\n\n\nasync def wait():\n    await asyncio.sleep(1)\n"

#: The canonical calls the two sources must be reported under.
CLOCK_CALL = "datetime.datetime.now"
SLEEP_CALL = "asyncio.sleep"

#: The tree the ledger scans for the two shipped ledgers.
SCANNED_TREE = "tests"

#: What the copy of the tree must not carry: bytecode caches and pytest's own state
#: are not scanned, so copying them costs time and proves nothing.
COPY_IGNORED = ("__pycache__", ".pytest_cache")


@pytest.fixture(scope="module")
def repo_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a throw-away copy of the checkout whose ``tests/`` tree the pins scan.

    The pins plant a module while a row runs. Planting it into the real ``tests/``
    tree means a second pytest process on the same worktree — the board runs several
    lanes off one checkout — sees the planted read and fails its own ledger
    assertion. Scanning a copy keeps the claim and takes the shared tree out of the
    loop: the copy is a byte-for-byte snapshot of ``tests/``, so the exemptions read
    from its ledger and the baseline it scans are the shipped ones.

    Args:
        tmp_path_factory: The session's factory for throw-away directories.

    Returns:
        The copy's root, holding the same ``tests/`` tree as the checkout.

    """
    source = Path(__file__).resolve().parents[2]
    copy_root = tmp_path_factory.mktemp("checkout")
    shutil.copytree(
        source / SCANNED_TREE,
        copy_root / SCANNED_TREE,
        ignore=shutil.ignore_patterns(*COPY_IGNORED),
    )

    return copy_root


@pytest.fixture
def planted_module(repo_root: Path) -> Iterator[Path]:
    """Yield the path of a module under ``tests/fixtures/``, removed when the pin ends.

    Args:
        repo_root: The checkout under test.

    Yields:
        The path the pin writes its probe source to, inside the copy's
        ``tests/fixtures/``. The file is removed in a ``finally`` so the two rows
        cannot see each other's plant.

    """
    path = repo_root / "tests" / "fixtures" / PLANTED_NAME

    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _prefixes(node: ast.expr, table: dict[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    """Resolve an ``allowed_prefixes`` expression to the prefixes it names.

    Args:
        node: The argument expression: a string literal, a tuple of them, or a name
            bound to either at module level.
        table: The module-level names already resolved.

    Returns:
        The prefixes, or ``None`` when the expression is not a literal tuple of
        string constants this pin can read without executing the module.

    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (node.value,)

    if isinstance(node, ast.Name):
        return table.get(node.id)

    if isinstance(node, (ast.Tuple, ast.List)):
        resolved = [_prefixes(element, table) for element in node.elts]

        if any(part is None for part in resolved):
            return None

        return tuple(prefix for part in resolved if part is not None for prefix in part)

    return None


def _constant_table(module: ast.Module) -> dict[str, tuple[str, ...]]:
    """Resolve the module-level assignments an ``allowed_prefixes`` argument may name.

    Args:
        module: The parsed ledger module.

    Returns:
        Each simple name mapped to the prefixes its value spells.

    """
    table: dict[str, tuple[str, ...]] = {}

    for node in module.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue

        target = node.targets[0]

        if not isinstance(target, ast.Name):
            continue

        value = _prefixes(node.value, table)

        if value is not None:
            table[target.id] = value

    return table


def _scans_the_tests_tree(call: ast.Call) -> bool:
    """Whether a guard call's scanned root is ``<something> / "tests"``.

    Args:
        call: The call to classify.

    Returns:
        True for the tests-tree call, the one the shipped ledger pins run. Both the
        positional and the ``root=`` keyword form are read, so a call rewritten to
        pass the tree by name still counts.

    """
    root = call.args[0] if call.args else None

    if root is None:
        root = next((keyword.value for keyword in call.keywords if keyword.arg == "root"), None)

    return (
        isinstance(root, ast.BinOp)
        and isinstance(root.op, ast.Div)
        and isinstance(root.right, ast.Constant)
        and root.right.value == SCANNED_TREE
    )


def _prefix_argument(call: ast.Call) -> ast.expr | None:
    """Return the ``allowed_prefixes`` expression a guard call passes, if any.

    Args:
        call: The guard call.

    Returns:
        The keyword's value, the second positional argument, or ``None`` when the
        call passes no exemption at all.

    """
    for keyword in call.keywords:
        if keyword.arg == "allowed_prefixes":
            return keyword.value

    return call.args[1] if len(call.args) > 1 else None


def _names(node: ast.expr, name: str) -> bool:
    """Whether an expression names ``name``, imported bare or reached through a module.

    Args:
        node: The expression, usually a call's ``func``.
        name: The symbol to look for.

    Returns:
        True for ``name`` and for ``module.name``.

    """
    if isinstance(node, ast.Name):
        return node.id == name

    return isinstance(node, ast.Attribute) and node.attr == name


def _shipped_exemptions(repo_root: Path, guard: str) -> tuple[str, ...] | None:
    """Read the exemption the shipped ledger passes to ``guard`` for the tests tree.

    Args:
        repo_root: The checkout under test.
        guard: The guard function the ledger calls.

    Returns:
        The ``allowed_prefixes`` tuple the ledger passes, ``()`` when it passes none,
        or ``None`` when the ledger no longer calls ``guard`` on the tests tree with an
        argument this pin can resolve.

    """
    source = (repo_root / LEDGER_MODULE).read_text(encoding="utf-8")
    module = ast.parse(source)
    table = _constant_table(module)

    for node in ast.walk(module):
        if not isinstance(node, ast.Call) or not _scans_the_tests_tree(node):
            continue

        if not _names(node.func, guard):
            continue

        argument = _prefix_argument(node)

        return () if argument is None else _prefixes(argument, table)

    return None


def _clock_counter(repo_root: Path, exemptions: Sequence[str]) -> Counter[tuple[str, str]]:
    """Count the clock and random reads the tests-tree scan reports.

    Args:
        repo_root: The checkout under test.
        exemptions: The prefixes the shipped ledger exempts.

    Returns:
        One entry per (relpath, canonical call), so a delta is comparable.

    """
    return Counter(
        (violation.relpath, violation.call)
        for violation in clock_and_random_violations(
            repo_root / SCANNED_TREE, allowed_prefixes=exemptions
        )
    )


def _sleep_counter(repo_root: Path, exemptions: Sequence[str]) -> Counter[tuple[str, str]]:
    """Count the timed sleeps the tests-tree scan reports.

    Args:
        repo_root: The checkout under test.
        exemptions: The prefixes the shipped ledger exempts.

    Returns:
        One entry per (relpath, canonical call), so a delta is comparable.

    """
    return Counter(
        (violation.relpath, violation.call)
        for violation in synchronisation_sleeps(
            repo_root / SCANNED_TREE, allowed_prefixes=exemptions
        )
    )


class TestHarnessPackageIsNotExempt:
    """U11 — the harness package is scanned, not excused, by both ledgers."""

    def test_a_wall_clock_read_in_the_harness_package_is_reported(
        self, repo_root: Path, planted_module: Path
    ) -> None:
        """A clock read planted under ``tests/fixtures/`` must reach the ledger.

        Args:
            repo_root: The checkout under test.
            planted_module: The module the pin writes the planted read to.

        """
        exemptions = _shipped_exemptions(repo_root, "clock_and_random_violations")

        assert exemptions is not None, (
            f"{LEDGER_MODULE} must scan repo_root / {SCANNED_TREE!r} with "
            "clock_and_random_violations and pass a literal allowed_prefixes tuple; this pin "
            "reads the shipped call to measure what the ledger exempts"
        )

        before = _clock_counter(repo_root, exemptions)

        planted_module.write_text(CLOCK_SOURCE, encoding="utf-8")
        after = _clock_counter(repo_root, exemptions)

        assert after == before + Counter({(PLANTED_RELPATH, CLOCK_CALL): 1}), (
            "the tests-tree ledger must report a wall-clock read planted in the harness "
            "package, otherwise the exemption hides the code that builds suite state; "
            f"exemptions measured {exemptions}, before {dict(before)}, after {dict(after)}"
        )

    def test_a_timed_sleep_in_the_harness_package_is_reported(
        self, repo_root: Path, planted_module: Path
    ) -> None:
        """A sleep planted under ``tests/fixtures/`` must reach the sleep ledger.

        Args:
            repo_root: The checkout under test.
            planted_module: The module the pin writes the planted sleep to.

        """
        exemptions = _shipped_exemptions(repo_root, "synchronisation_sleeps")

        assert exemptions is not None, (
            f"{LEDGER_MODULE} must scan repo_root / {SCANNED_TREE!r} with "
            "synchronisation_sleeps and pass a literal allowed_prefixes tuple; this pin reads "
            "the shipped call to measure what the ledger exempts"
        )

        before = _sleep_counter(repo_root, exemptions)

        planted_module.write_text(SLEEP_SOURCE, encoding="utf-8")
        after = _sleep_counter(repo_root, exemptions)

        assert after == before + Counter({(PLANTED_RELPATH, SLEEP_CALL): 1}), (
            "the tests-tree ledger must report a synchronising sleep planted in the harness "
            "package, otherwise the exemption leaves the one place a suite-wide wait is built "
            f"unpoliced; exemptions measured {exemptions}, before {dict(before)}, "
            f"after {dict(after)}"
        )
