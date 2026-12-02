"""U4 (static half) and U5 — no hand-written fixture dict, and no clock inside a factory.

Contract: `docs/CONVENTIONS.md` §4 — "Fixtures are built only through
``build_x(overrides)`` factories ... Never hand-write a fixture dict" — and §3,
which puts time in an injected clock and randomness in an injected ``Random``.

Both guards read the test tree as text and walk its AST instead of importing it,
so a spec that has drifted cannot hide behind a module the interpreter refuses to
load. Each guard names the factories package first: an absent package would let
the rule pass vacuously, and a guard that passes for the wrong reason is worse
than no guard.

The factories package does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

#: The test tree, located from this file so the guard does not depend on the cwd.
TESTS_DIR = Path(__file__).resolve().parent.parent

#: The one package allowed to build a model from a mapping it wrote itself.
FACTORIES_DIR = TESTS_DIR / "factories"

#: A module that imports the boundaries is close enough to a contract fixture to
#: be held to the factory rule; a module that never imports them cannot be
#: hand-writing a boundary fixture at all.
CONTRACT_IMPORT_PREFIX = "openpic_worker.contracts"

#: The two entry points that turn an untrusted mapping into a model.
VALIDATORS = frozenset({"model_validate", "model_validate_json"})

#: Attributes that read the wall clock from whatever object carries them.
CLOCK_ATTRIBUTES = frozenset({"now", "utcnow", "today"})

#: Attributes that read a clock, but only when called on the ``time`` module.
TIME_MODULE_ATTRIBUTES = frozenset({"time", "time_ns", "monotonic", "monotonic_ns", "perf_counter"})

#: ``uuid`` calls that draw from the system entropy pool, which no seed reaches.
UNSEEDED_UUID_ATTRIBUTES = frozenset({"uuid1", "uuid4"})


def _modules(root: Path) -> tuple[Path, ...]:
    """Return every Python module under a directory.

    Args:
        root: The directory to walk.

    Returns:
        The ``.py`` files, sorted, so a failure message is stable.

    """
    return tuple(sorted(root.rglob("*.py")))


def _factory_modules() -> tuple[Path, ...]:
    """Return the factories package's modules, or fail naming the missing package.

    Returns:
        The ``.py`` files under ``tests/factories``.

    """
    assert FACTORIES_DIR.is_dir(), (
        f"{FACTORIES_DIR.relative_to(TESTS_DIR.parent)} is missing: the rule below is measured "
        "over the factories package, and an absent package would let it pass vacuously"
    )
    return _modules(FACTORIES_DIR)


def _base_name(node: ast.expr) -> str | None:
    """Return the leftmost name of an attribute chain.

    Args:
        node: An expression, e.g. ``datetime.datetime.now``.

    Returns:
        The name the chain starts with, or ``None`` for another expression shape.

    """
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _imports_contracts(tree: ast.Module) -> bool:
    """Return whether a module imports the contract boundaries.

    Args:
        tree: The parsed module.

    Returns:
        ``True`` for ``import openpic_worker.contracts...`` and its ``from`` form.

    """
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == CONTRACT_IMPORT_PREFIX or module.startswith(f"{CONTRACT_IMPORT_PREFIX}."):
                return True
        elif isinstance(node, ast.Import) and any(
            alias.name == CONTRACT_IMPORT_PREFIX
            or alias.name.startswith(f"{CONTRACT_IMPORT_PREFIX}.")
            for alias in node.names
        ):
            return True
    return False


def _hand_written_fixtures(path: Path) -> list[str]:
    """Return every dict literal this module passes straight to a validator.

    Only the positional argument is inspected: the ``context={"logger": ...}``
    keyword carries a validation context, not a fixture, and a spec that starts
    from a factory-produced mapping and adds one illegal key is still compliant.

    Args:
        path: One module of the test tree.

    Returns:
        ``<path>:<line>`` for each violation, empty when the module is clean.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if not _imports_contracts(tree):
        return []
    return [
        f"{path.relative_to(TESTS_DIR.parent)}:{argument.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in VALIDATORS
        for argument in node.args
        if isinstance(argument, ast.Dict)
    ]


def _clock_or_entropy_reads(path: Path) -> list[str]:
    """Return every wall-clock read and unseeded ``uuid`` call in a module.

    Args:
        path: One module of the factories package.

    Returns:
        ``<path>:<line> <reason>`` for each violation, empty when the module is clean.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == "time" for alias in node.names):
            found.append(f"{_where(path, node)} imports the time module")
        elif isinstance(node, ast.ImportFrom) and node.module == "time":
            found.append(f"{_where(path, node)} imports from the time module")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attribute = node.func.attr
            base = _base_name(node.func)
            if attribute in CLOCK_ATTRIBUTES:
                found.append(f"{_where(path, node)} reads the wall clock with .{attribute}()")
            elif attribute in TIME_MODULE_ATTRIBUTES and base == "time":
                found.append(f"{_where(path, node)} reads the wall clock with time.{attribute}()")
            elif attribute in UNSEEDED_UUID_ATTRIBUTES and base == "uuid":
                found.append(f"{_where(path, node)} draws an unseeded uuid with uuid.{attribute}()")
    return found


def _where(path: Path, node: ast.AST) -> str:
    """Return a stable ``path:line`` prefix for a message.

    Args:
        path: The module the node came from.
        node: The offending node.

    Returns:
        The location, relative to the repository root.

    """
    return f"{path.relative_to(TESTS_DIR.parent)}:{getattr(node, 'lineno', 0)}"


class TestNoHandWrittenFixtureDict:
    """U5 — a module that touches the boundaries feeds every validator from the factories.

    The rule is measured over modules that import ``openpic_worker.contracts``: a
    module that never imports a boundary cannot be hand-writing one, and holding
    it to a factory it has no reason to own would be a false positive. Inside such
    a module, a dict literal passed positionally to ``model_validate`` (or
    ``model_validate_json``) is a fixture written by hand, and the factories
    package is the one allow-listed source.
    """

    def test_no_contract_fixture_is_hand_written_outside_the_factories_package(self) -> None:
        """A mapping typed into a spec is a fixture that drifts silently from its schema."""
        _factory_modules()

        violations = [
            violation
            for path in _modules(TESTS_DIR)
            if FACTORIES_DIR not in path.parents
            for violation in _hand_written_fixtures(path)
        ]

        assert violations == [], (
            "hand-written fixture mappings passed to model_validate(); build them with "
            f"tests/factories instead: {violations}"
        )


class TestNoClockOrUnseededUuid:
    """U4 (static half) — a factory's only randomness is the seeded ``Random`` it is given."""

    def test_no_factory_source_reads_the_clock_or_an_unseeded_uuid(self) -> None:
        """A clock or entropy read makes a fixture unreproducible for the seed's whole point."""
        violations = [
            violation for path in _factory_modules() for violation in _clock_or_entropy_reads(path)
        ]

        assert violations == [], (
            "a factory must take time from the fixed fixture instant and randomness from its "
            f"seed: {violations}"
        )
