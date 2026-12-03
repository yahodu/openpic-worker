"""U4 (static half) and U5 — no hand-written fixture dict, and no clock inside a factory.

Contract: `docs/CONVENTIONS.md` §4 — "Fixtures are built only through
``build_x(overrides)`` factories ... Never hand-write a fixture dict" — and §3,
which puts time in an injected clock and randomness in an injected ``Random``.

Both guards read the test tree as text and walk its AST instead of importing it,
so a spec that has drifted cannot hide behind a module the interpreter refuses to
load. Each guard names the factories package first: an absent package would let
the rule pass vacuously, and a guard that passes for the wrong reason is worse
than no guard.

The factory rule is measured in two places, because a hand-written fixture has two
shapes. A **fixture library** — a module of the test tree that is not a test
module and lives outside ``tests/factories/`` — may only *project* a mapping from
a factory-built model; constructing one there is the shape
``tests/unit/contracts_fixtures.py`` carried, which imported no contract model and
so escaped the validator rule entirely. Inside a **test module**, a mapping
written at the call site is caught whether it is an inline literal or a literal
bound to a name first, and whether the validator receives it directly or through a
module-local helper that returns it.

The library rule is scoped to a mapping *destined for a validator*, not to every
mapping a non-test module returns. A function that declares a name -> string
lookup table (``dict[str, str]``, ``Mapping[str, str]``) is plumbing for the test
environment — the import-alias index of a harness guard, the compose stack's
credentials — but the declaration alone cannot clear a contract document:
``ModelKeys`` is a contract model whose two fields are plain strings. The
exemption therefore applies only in a module that imports no
``openpic_worker.contracts`` boundary; a contract-importing library module is
judged like any other. Everything else stays in scope: a ``dict``, a
``dict[str, object]``, a ``dict[str, Any]`` and an unannotated mapping are all
reported, so silence is never mistaken for cleanliness.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterable

pytestmark = pytest.mark.unit

#: The test tree, located from this file so the guard does not depend on the cwd.
TESTS_DIR = Path(__file__).resolve().parent.parent

#: The one package allowed to build a model from a mapping it wrote itself.
FACTORIES_DIR = TESTS_DIR / "factories"

#: The package every other module must project its mappings from, and the two
#: spellings an import of it can carry (``tests/`` is on ``sys.path``).
FACTORY_PACKAGE = "factories"
FACTORY_IMPORT_MODULES = frozenset({FACTORY_PACKAGE, f"tests.{FACTORY_PACKAGE}"})

#: A module that imports the boundaries is close enough to a contract fixture to
#: be held to the validator rule.
CONTRACT_IMPORT_PREFIX = "openpic_worker.contracts"

#: The two entry points that turn an untrusted mapping into a model.
VALIDATORS = frozenset({"model_validate", "model_validate_json"})

#: Attributes that read the wall clock from whatever object carries them.
CLOCK_ATTRIBUTES = frozenset({"now", "utcnow", "today"})

#: Attributes that read a clock, but only when called on the ``time`` module.
TIME_MODULE_ATTRIBUTES = frozenset({"time", "time_ns", "monotonic", "monotonic_ns", "perf_counter"})

#: ``uuid`` calls that draw from the system entropy pool, which no seed reaches.
UNSEEDED_UUID_ATTRIBUTES = frozenset({"uuid1", "uuid4"})

#: The modules whose every function draws unseeded entropy.
ENTROPY_MODULES = frozenset({"random", "secrets"})

#: The one constructor those modules offer that is legal when it is seeded.
SEEDED_RANDOM_CONSTRUCTOR = "Random"

#: The standard names the guard resolves an alias against.
TIME_MODULE = "time"
UUID_MODULE = "uuid"
RANDOM_MODULE = "random"
OS_MODULE = "os"

#: Calls on ``os`` that draw from the system entropy pool.
OS_ENTROPY_ATTRIBUTES = frozenset({"urandom"})

#: The file prefix that makes a module a test module rather than a fixture library.
TEST_MODULE_PREFIX = "test_"

#: The decorator that marks a pytest fixture, which injects the test environment
#: and never a contract document.
PYTEST_FIXTURE = "fixture"

#: The spellings a mapping annotation can start with, bare or subscripted.
MAPPING_ANNOTATIONS = frozenset({"dict", "Dict", "Mapping", "MutableMapping"})

#: The one value type a lookup table declares. A name -> string table carries no
#: typed contract field, so it is not a document a validator reads.
STRING_TYPE = "str"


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


def _library_modules() -> tuple[Path, ...]:
    """Return the test tree's fixture-library modules, excluding the factories package.

    Returns:
        Every module under ``tests/`` that is neither a test module nor part of
        ``tests/factories``.

    """
    return tuple(
        path
        for path in _modules(TESTS_DIR)
        if FACTORIES_DIR not in path.parents and not path.name.startswith(TEST_MODULE_PREFIX)
    )


def _definitions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return every function definition a module holds, nested ones included.

    Args:
        tree: The parsed module.

    Returns:
        The function definitions.

    """
    return [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _own_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    """Return one function's own nodes, without descending into its nested definitions.

    Args:
        function: The function to walk.

    Returns:
        The nodes of its body.

    """
    collected: list[ast.AST] = []
    pending: list[ast.AST] = list(function.body)
    while pending:
        node = pending.pop()
        collected.append(node)
        pending.extend(
            child
            for child in ast.iter_child_nodes(node)
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            )
        )
    return collected


def _assignment(node: ast.AST) -> tuple[list[ast.expr], ast.expr | None]:
    """Return an assignment's targets and value.

    Args:
        node: A statement of a module or function body.

    Returns:
        The targets and the value, or two empties for another statement shape.

    """
    if isinstance(node, ast.Assign):
        return node.targets, node.value
    if isinstance(node, ast.AnnAssign) and node.value is not None:
        return [node.target], node.value
    return [], None


def _constructs_mapping(expression: ast.expr) -> bool:
    """Return whether an expression writes a mapping out itself.

    Args:
        expression: The expression to judge.

    Returns:
        ``True`` for a dict display, a dict comprehension and a ``dict(...)`` call.

    """
    if isinstance(expression, (ast.Dict, ast.DictComp)):
        return True
    return (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id == "dict"
    )


def _bound_mapping_names(nodes: Iterable[ast.AST]) -> frozenset[str]:
    """Return the names a statement list binds to a mapping it wrote itself.

    Args:
        nodes: The statements to read.

    Returns:
        The bound names.

    """
    names: set[str] = set()
    for node in nodes:
        targets, value = _assignment(node)
        if value is None or not _constructs_mapping(value):
            continue
        names.update(target.id for target in targets if isinstance(target, ast.Name))
    return frozenset(names)


def _returns_a_mapping(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether a function returns a mapping it wrote itself.

    Args:
        function: The function to judge.

    Returns:
        ``True`` when a return statement yields a mapping display, a ``dict(...)``
        call, or a name bound to one in the same function.

    """
    nodes = _own_nodes(function)
    bound = _bound_mapping_names(nodes)
    return any(
        isinstance(node, ast.Return)
        and node.value is not None
        and (
            _constructs_mapping(node.value)
            or (isinstance(node.value, ast.Name) and node.value.id in bound)
        )
        for node in nodes
    )


def _factory_references(tree: ast.Module) -> tuple[frozenset[str], frozenset[str]]:
    """Return the builders and the package aliases a module imports from the factories.

    Args:
        tree: The parsed module.

    Returns:
        The imported builder names, and the aliases of the package itself.

    """
    names: set[str] = set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node.module or "") in FACTORY_IMPORT_MODULES:
                names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            modules.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name in FACTORY_IMPORT_MODULES
            )
    return frozenset(names), frozenset(modules)


def _calls_a_factory(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    names: frozenset[str],
    modules: frozenset[str],
) -> bool:
    """Return whether a function projects its mapping from a factories builder.

    Args:
        function: The function to judge.
        names: The builder names the module imported from the factories package.
        modules: The aliases of the factories package the module imported.

    Returns:
        ``True`` when the body calls an imported builder, directly or qualified.

    """
    for node in _own_nodes(function):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in names:
            return True
        if (
            isinstance(func, ast.Attribute)
            and func.attr.startswith("build_")
            and isinstance(func.value, ast.Name)
            and func.value.id in modules
        ):
            return True
    return False


def _is_pytest_fixture(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether a function is a pytest fixture rather than a fixture builder.

    Args:
        function: The function to judge.

    Returns:
        ``True`` when a ``@pytest.fixture`` decorator is present.

    """
    return any(_is_pytest_fixture_reference(decorator) for decorator in function.decorator_list)


def _is_pytest_fixture_reference(decorator: ast.expr) -> bool:
    """Return whether a decorator references ``pytest.fixture``, called or bare.

    Args:
        decorator: One entry of a function's ``decorator_list``.

    Returns:
        ``True`` for ``@pytest.fixture``, ``@fixture`` and their called forms.

    """
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Attribute):
        return target.attr == PYTEST_FIXTURE
    return isinstance(target, ast.Name) and target.id == PYTEST_FIXTURE


def _annotation_name(node: ast.expr | None) -> str | None:
    """Return the plain name an annotation node spells.

    Args:
        node: One element of a subscript annotation.

    Returns:
        ``str`` for ``str`` and for ``builtins.str``, or ``None`` for another shape.

    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_a_string_table(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether a function declares a name -> string lookup table.

    The declaration is what is judged, not the body: a lookup table is plumbing the
    test environment reads, and its two type arguments say so. The caller only
    accepts this exemption in a module that imports no contract boundary, because
    ``ModelKeys`` is a contract model whose fields are plain strings, so the
    annotation alone cannot clear a contract document. A function with no
    annotation, a bare ``dict`` or any other value type stays in scope, so the
    guard errs towards reporting rather than towards silence.

    Args:
        function: The function to judge.

    Returns:
        ``True`` for ``dict[str, str]``, ``Mapping[str, str]`` and their
        ``Dict``/``MutableMapping`` spellings.

    """
    annotation = function.returns
    if not isinstance(annotation, ast.Subscript):
        return False
    container = annotation.value
    if isinstance(container, ast.Attribute):
        name = container.attr
    else:
        name = getattr(container, "id", None)
    if name not in MAPPING_ANNOTATIONS:
        return False
    arguments = annotation.slice
    if not isinstance(arguments, ast.Tuple) or len(arguments.elts) != 2:
        return False
    key, value = (_annotation_name(element) for element in arguments.elts)
    return key == STRING_TYPE and value == STRING_TYPE


def _fixture_library_violations(path: Path) -> list[str]:
    """Return every builder in a library module that constructs its own mapping.

    A mapping destined for a validator is reported wherever it is written; a
    declared name -> string lookup table is not, because it is the test
    environment's own plumbing. That exemption stops at a module that imports a
    contract boundary: ``ModelKeys`` is a contract model typed all-string, so a
    ``dict[str, str]`` there is a contract document and is reported.

    Args:
        path: One module that is neither a test module nor in ``tests/factories``.

    Returns:
        ``<path>:<line> <reason>`` for each violation, empty when the module only
        projects mappings from a factory and holds no contract document.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names, modules = _factory_references(tree)
    plumbing = not _imports_contracts(tree)
    return [
        f"{_where(path, function)} {function.name}() constructs a fixture mapping; "
        "project it from a tests/factories builder instead"
        for function in _definitions(tree)
        if not _is_pytest_fixture(function)
        and not (plumbing and _is_a_string_table(function))
        and _returns_a_mapping(function)
        and not _calls_a_factory(function, names, modules)
    ]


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


def _mapping_helpers(tree: ast.Module) -> frozenset[str]:
    """Return the module-local functions that return a mapping they wrote themselves.

    Args:
        tree: The parsed module.

    Returns:
        Their names.

    """
    return frozenset(
        function.name for function in _definitions(tree) if _returns_a_mapping(function)
    )


def _enclosing_mapping_names(tree: ast.Module, node: ast.AST) -> frozenset[str]:
    """Return the mappings bound to a name inside the function that encloses a node.

    Args:
        tree: The parsed module.
        node: The node whose enclosing function to read.

    Returns:
        The names bound to a mapping in the innermost enclosing function, empty
        when the node sits at module scope.

    """
    line = getattr(node, "lineno", 0)
    enclosing = [
        function
        for function in _definitions(tree)
        if function.lineno <= line <= getattr(function, "end_lineno", function.lineno)
    ]
    if not enclosing:
        return frozenset()
    innermost = max(enclosing, key=lambda function: function.lineno)
    return _bound_mapping_names(_own_nodes(innermost))


def _fixture_reason(
    argument: ast.expr, visible: frozenset[str], helpers: frozenset[str]
) -> str | None:
    """Return why one validator argument is a hand-written fixture.

    Args:
        argument: The positional argument passed to ``model_validate``.
        visible: The names bound to a mapping where the validator is called.
        helpers: The module-local functions that return a mapping.

    Returns:
        The reason, or ``None`` when the argument is not a hand-written mapping.

    """
    if _constructs_mapping(argument):
        return "a fixture mapping is written inline at the validator"
    if isinstance(argument, ast.Name) and argument.id in visible:
        return f"a mapping bound to {argument.id} reaches the validator"
    if (
        isinstance(argument, ast.Call)
        and isinstance(argument.func, ast.Name)
        and argument.func.id in helpers
    ):
        return f"{argument.func.id}() returns a hand-written mapping that reaches the validator"
    return None


def _hand_written_fixtures(path: Path) -> list[str]:
    """Return every hand-written mapping this module passes straight to a validator.

    Only the positional argument is inspected: the ``context={"logger": ...}``
    keyword carries a validation context, not a fixture. A mapping reaches a
    validator three ways — written inline, bound to a name first, or returned by a
    module-local helper — and all three are the same fixture.

    Args:
        path: One module of the test tree.

    Returns:
        ``<path>:<line> <reason>`` for each violation, empty when the module is clean.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if not _imports_contracts(tree):
        return []
    module_mappings = _bound_mapping_names(tree.body)
    helpers = _mapping_helpers(tree)
    found: list[str] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in VALIDATORS
        ):
            continue
        visible = module_mappings | _enclosing_mapping_names(tree, node)
        for argument in node.args:
            reason = _fixture_reason(argument, visible, helpers)
            if reason is not None:
                found.append(f"{_where(path, argument)} {reason}")
    return found


def _module_aliases(tree: ast.Module) -> dict[str, str]:
    """Return the module each ``import`` statement binds in this module.

    Args:
        tree: The parsed module.

    Returns:
        ``local name -> module name``, so an aliased ``import random as rng``
        resolves to ``random``.

    """
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name
    return aliases


def _from_imports(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """Return the origin of every name a ``from ... import ...`` binds.

    Args:
        tree: The parsed module.

    Returns:
        ``local name -> (module name, original name)``, so an aliased
        ``from uuid import uuid4 as new_id`` resolves to ``("uuid", "uuid4")``.

    """
    imported: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                imported[alias.asname or alias.name] = (node.module, alias.name)
    return imported


def _has_seed(call: ast.Call) -> bool:
    """Return whether a constructor call carries a seed.

    Args:
        call: The constructor call.

    Returns:
        ``True`` for a positional argument or a ``seed=`` keyword.

    """
    return bool(call.args) or any(keyword.arg == "seed" for keyword in call.keywords)


def _attribute_reason(func: ast.Attribute, call: ast.Call, modules: dict[str, str]) -> str | None:
    """Return why a call on an attribute draws the clock or unseeded entropy.

    Args:
        func: The attribute being called.
        call: The whole call, which ``_has_seed`` reads.
        modules: The module aliases the enclosing module imports.

    Returns:
        The reason, or ``None`` when the call is reproducible.

    """
    attribute = func.attr
    base = _base_name(func)
    module = modules.get(base or "", "")
    reasons: list[str] = []
    if attribute in CLOCK_ATTRIBUTES:
        reasons.append(f"reads the wall clock with .{attribute}()")
    if attribute in TIME_MODULE_ATTRIBUTES and module == TIME_MODULE:
        reasons.append(f"reads the wall clock with {base}.{attribute}()")
    if attribute in UNSEEDED_UUID_ATTRIBUTES and module == UUID_MODULE:
        reasons.append(f"draws an unseeded uuid with {base}.{attribute}()")
    if module in ENTROPY_MODULES and attribute != SEEDED_RANDOM_CONSTRUCTOR:
        reasons.append(f"draws unseeded entropy with {base}.{attribute}()")
    if module == RANDOM_MODULE and attribute == SEEDED_RANDOM_CONSTRUCTOR and not _has_seed(call):
        reasons.append(f"builds {base}.{attribute}() without a seed")
    if module == OS_MODULE and attribute in OS_ENTROPY_ATTRIBUTES:
        reasons.append(f"draws unseeded entropy with {base}.{attribute}()")
    return "; ".join(reasons) or None


def _name_reason(call: ast.Call, imported: dict[str, tuple[str, str]]) -> str | None:
    """Return why a call on an imported name draws the clock or unseeded entropy.

    Args:
        call: The call whose function is a bare name.
        imported: The origin of every name a ``from ... import ...`` bound.

    Returns:
        The reason, or ``None`` when the call is reproducible.

    """
    func = call.func
    if not isinstance(func, ast.Name):
        return None
    origin = imported.get(func.id)
    if origin is None:
        return None
    module, attribute = origin
    reasons: list[str] = []
    if module == UUID_MODULE and attribute in UNSEEDED_UUID_ATTRIBUTES:
        reasons.append(f"draws an unseeded uuid with {func.id}()")
    if module in ENTROPY_MODULES and attribute != SEEDED_RANDOM_CONSTRUCTOR:
        reasons.append(f"draws unseeded entropy with {func.id}()")
    if module == RANDOM_MODULE and attribute == SEEDED_RANDOM_CONSTRUCTOR and not _has_seed(call):
        reasons.append(f"builds {func.id}() without a seed")
    if module == OS_MODULE and attribute in OS_ENTROPY_ATTRIBUTES:
        reasons.append(f"draws unseeded entropy with {func.id}()")
    return "; ".join(reasons) or None


def _call_reason(
    call: ast.Call, modules: dict[str, str], imported: dict[str, tuple[str, str]]
) -> str | None:
    """Return why one call draws the clock or unseeded entropy.

    Args:
        call: The call to judge.
        modules: The module aliases the enclosing module imports.
        imported: The origin of every name a ``from ... import ...`` bound.

    Returns:
        The reason, or ``None`` when the call is reproducible.

    """
    if isinstance(call.func, ast.Attribute):
        return _attribute_reason(call.func, call, modules)
    return _name_reason(call, imported)


def _clock_or_entropy_reads(path: Path) -> list[str]:
    """Return every wall-clock read and unseeded entropy draw in a module.

    Args:
        path: One module of the factories package.

    Returns:
        ``<path>:<line> <reason>`` for each violation, empty when the module is clean.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules = _module_aliases(tree)
    imported = _from_imports(tree)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == TIME_MODULE for alias in node.names):
            found.append(f"{_where(path, node)} imports the time module")
        elif isinstance(node, ast.ImportFrom) and node.module == TIME_MODULE:
            found.append(f"{_where(path, node)} imports from the time module")
        elif isinstance(node, ast.Call):
            reason = _call_reason(node, modules, imported)
            if reason is not None:
                found.append(f"{_where(path, node)} {reason}")
    return found


def _where(path: Path, node: ast.AST) -> str:
    """Return a stable ``path:line`` prefix for a message.

    Args:
        path: The module the node came from.
        node: The offending node.

    Returns:
        The location, relative to the repository root when the module is inside
        it, and absolute otherwise so a synthetic module is still traceable.

    """
    if path.is_relative_to(TESTS_DIR.parent):
        label = str(path.relative_to(TESTS_DIR.parent))
    else:
        label = str(path)
    return f"{label}:{getattr(node, 'lineno', 0)}"


#: The shapes a hand-written mapping takes on its way to a validator. Each one was
#: measured as a blind spot of the rule that only matched an inline dict literal.
HAND_WRITTEN_MAPPING_SHAPES: tuple[tuple[str, str], ...] = (
    (
        "bound-to-a-name",
        "from openpic_worker.contracts.envelope import QueueEnvelope\n"
        "\n"
        "\n"
        "def envelope() -> QueueEnvelope:\n"
        '    fields: dict[str, object] = {"v": 1}\n'
        "    return QueueEnvelope.model_validate(fields)\n",
    ),
    (
        "returned-by-a-helper",
        "from openpic_worker.contracts.envelope import QueueEnvelope\n"
        "\n"
        "\n"
        "def fields() -> dict[str, object]:\n"
        '    return {"v": 1}\n'
        "\n"
        "\n"
        "def envelope() -> QueueEnvelope:\n"
        "    return QueueEnvelope.model_validate(fields())\n",
    ),
    (
        "copied-then-updated",
        "from openpic_worker.contracts.envelope import QueueEnvelope\n"
        "\n"
        'BASE = {"v": 1}\n'
        "\n"
        "\n"
        "def envelope() -> QueueEnvelope:\n"
        "    fields = dict(BASE)\n"
        '    fields.update({"attempt": 1})\n'
        "    return QueueEnvelope.model_validate(fields)\n",
    ),
)

#: The sources that draw unseeded entropy. The last three were caught before the
#: guard learned to resolve an alias and the standard entropy modules; they stay
#: as regression rows.
UNSEEDED_ENTROPY_SOURCES: tuple[tuple[str, str], ...] = (
    ("random-module", "import random\n\n\ndef draw() -> float:\n    return random.random()\n"),
    (
        "secrets-module",
        "import secrets\n\n\ndef draw() -> str:\n    return secrets.token_hex(16)\n",
    ),
    (
        "aliased-uuid4",
        "from uuid import uuid4 as new_id\n\n\ndef draw() -> str:\n    return new_id()\n",
    ),
    (
        "unseeded-random-instance",
        "from random import Random\n\n\ndef draw() -> float:\n    return Random().random()\n",
    ),
    ("os-urandom", "import os\n\n\ndef draw() -> bytes:\n    return os.urandom(4)\n"),
    ("uuid4", "import uuid\n\n\ndef draw() -> str:\n    return uuid.uuid4()\n"),
    (
        "wall-clock",
        "from datetime import datetime\n\n\ndef stamp() -> datetime:\n    return datetime.now()\n",
    ),
    (
        "monotonic",
        "from time import monotonic\n\n\ndef stamp() -> float:\n    return monotonic()\n",
    ),
)

#: The sources a factory may legitimately hold: a seeded generator, a fixed
#: instant and a fixed identifier reach no entropy pool.
SEEDED_SOURCES: tuple[tuple[str, str], ...] = (
    (
        "seeded-random-instance",
        "from random import Random\n\n\ndef draw() -> float:\n    return Random(42).random()\n",
    ),
    ("seeded-random-keyword", "import random\n\nGENERATOR = random.Random(seed=7)\n"),
    (
        "fixed-instant",
        "from datetime import datetime\n\nINSTANT = datetime(2026, 9, 25, 9, 12)\n",
    ),
    ("fixed-identifier", "import uuid\n\nIDENTIFIER = uuid.UUID(int=7)\n"),
)

#: The library-module shapes the rule must tell apart, with the number of
#: violations each must produce. The first two rows are the test environment's own
#: plumbing; the rest are contract documents, and a mapping with no annotation
#: counts as one. An all-string document is only plumbing in a module that imports
#: no contract boundary: ``ModelKeys`` is a contract model whose two fields are
#: plain strings, so the annotation alone cannot tell the two apart.
LIBRARY_MAPPING_SHAPES: tuple[tuple[str, str, int], ...] = (
    (
        "string-lookup-table",
        "def aliases(module: object) -> dict[str, str]:\n"
        "    table: dict[str, str] = {}\n"
        "    return table\n",
        0,
    ),
    (
        "mapping-lookup-table",
        "from collections.abc import Mapping\n"
        "\n"
        "\n"
        "def credentials(environ: Mapping[str, str]) -> Mapping[str, str]:\n"
        '    return {"queue_rest_token": environ["QUEUE_REST_TOKEN"]}\n',
        0,
    ),
    (
        "contract-string-document",
        "from openpic_worker.contracts.work_items import ModelKeys\n"
        "\n"
        "\n"
        "def model_keys() -> dict[str, str]:\n"
        '    return {"detection": "scrfd_10g_bnkps", "recognition": "insightface_antelopev2"}\n',
        1,
    ),
    (
        "object-valued-document",
        'def envelope_fields(**overrides: object) -> dict[str, object]:\n    return {"v": 1}\n',
        1,
    ),
    (
        "any-valued-document",
        'from typing import Any\n\n\ndef fields() -> dict[str, Any]:\n    return {"v": 1}\n',
        1,
    ),
    (
        "unannotated-document",
        'def fields():\n    return {"v": 1}\n',
        1,
    ),
    (
        "bare-dict-document",
        'def fields() -> dict:\n    return {"v": 1}\n',
        1,
    ),
    (
        "factory-projection",
        "from factories import build_queue_envelope\n"
        "\n"
        "\n"
        "def envelope_fields(**overrides: object) -> dict[str, object]:\n"
        "    built = build_queue_envelope()\n"
        '    document = {"v": built.v}\n'
        "    return document\n",
        0,
    ),
    (
        "pytest-fixture-table",
        "import pytest\n"
        "\n"
        "\n"
        "@pytest.fixture\n"
        "def credentials() -> dict[str, object]:\n"
        '    return {"queue_rest_token": "token"}\n',
        0,
    ),
)


class TestNoHandWrittenFixtureDict:
    """U5 — a module that touches the boundaries feeds every validator from the factories.

    The rule is measured over modules that import ``openpic_worker.contracts``, so
    a validator call is in scope by construction. Inside such a module a mapping
    that reaches ``model_validate`` (or ``model_validate_json``) is a fixture
    written by hand — inline, bound to a name first, or returned by a module-local
    helper — and the factories package is the one allow-listed source.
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

    @pytest.mark.parametrize(
        ("shape", "source"),
        HAND_WRITTEN_MAPPING_SHAPES,
        ids=[shape for shape, _ in HAND_WRITTEN_MAPPING_SHAPES],
    )
    def test_a_mapping_bound_to_a_name_before_the_validator_is_reported(
        self, tmp_path: Path, shape: str, source: str
    ) -> None:
        """A literal that reaches the validator through a name is still the fixture."""
        path = tmp_path / f"{shape}.py"
        path.write_text(source, encoding="utf-8")

        violations = _hand_written_fixtures(path)

        assert len(violations) == 1, f"{shape}: expected exactly one violation, got {violations}"

    def test_a_mapping_projected_from_a_factory_is_accepted(self, tmp_path: Path) -> None:
        """A mapping a factory built is the one shape the rule allows."""
        source = (
            "from factories import build_queue_envelope\n"
            "from openpic_worker.contracts.envelope import QueueEnvelope\n"
            "\n"
            "\n"
            "def envelope() -> QueueEnvelope:\n"
            "    built = build_queue_envelope()\n"
            '    return QueueEnvelope.model_validate(built.model_dump(mode="json"))\n'
        )
        path = tmp_path / "projected.py"
        path.write_text(source, encoding="utf-8")

        assert _hand_written_fixtures(path) == []


class TestNoFixtureLibraryOutsideTheFactoriesPackage:
    """U5 (whole-module half) — the suite's only fixture library is ``tests/factories``.

    The validator rule above only sees a module that imports a boundary. A module
    of raw ``*_fields()`` builders imports nothing but ``__future__`` and assigns
    each mapping to a local before returning it, so both halves of that rule miss
    it — which is how ``tests/unit/contracts_fixtures.py`` stayed invisible. A
    library module therefore has to satisfy the stricter rule: every function that
    returns a mapping must project it from a ``tests/factories`` builder.

    A pytest fixture is exempt: it injects the test environment and never a
    contract document, so it has no factory to delegate to. A declared name ->
    string lookup table is exempt for the same reason, and only that shape: the
    rows below pin every mapping a validator could read as reported. That
    exemption stops at a module that imports a contract boundary, because
    ``ModelKeys`` is an all-string contract model and the annotation alone cannot
    clear a document there: a genuine lookup table lives in a module that imports
    no boundary, and the ``contract-string-document`` row pins the limit.
    """

    def test_no_library_module_builds_a_fixture_mapping_of_its_own(self) -> None:
        """A mapping constructed outside the factories package is a fixture with no schema."""
        _factory_modules()

        violations = [
            violation
            for path in _library_modules()
            for violation in _fixture_library_violations(path)
        ]

        assert violations == [], (
            "tests/factories is the only fixture library; these modules construct a mapping "
            f"themselves instead of projecting it from a factory: {violations}"
        )

    @pytest.mark.parametrize(
        ("shape", "source", "expected"),
        LIBRARY_MAPPING_SHAPES,
        ids=[shape for shape, _, _ in LIBRARY_MAPPING_SHAPES],
    )
    def test_the_rule_reports_a_mapping_destined_for_a_validator(
        self, tmp_path: Path, shape: str, source: str, expected: int
    ) -> None:
        """A lookup table is plumbing only outside a contract module; otherwise it is reported."""
        path = tmp_path / f"{shape}.py"
        path.write_text(source, encoding="utf-8")

        violations = _fixture_library_violations(path)

        assert len(violations) == expected, (
            f"{shape}: expected {expected} violation(s), got {violations}"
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

    @pytest.mark.parametrize(
        ("shape", "source"),
        UNSEEDED_ENTROPY_SOURCES,
        ids=[shape for shape, _ in UNSEEDED_ENTROPY_SOURCES],
    )
    def test_unseeded_entropy_is_reported_whatever_module_draws_it(
        self, tmp_path: Path, shape: str, source: str
    ) -> None:
        """An unseeded draw is unreproducible whether it is spelled ``random`` or aliased."""
        path = tmp_path / f"{shape}.py"
        path.write_text(source, encoding="utf-8")

        violations = _clock_or_entropy_reads(path)

        assert violations, f"{shape}: the guard accepted unseeded entropy: {source}"

    @pytest.mark.parametrize(
        ("shape", "source"),
        SEEDED_SOURCES,
        ids=[shape for shape, _ in SEEDED_SOURCES],
    )
    def test_a_seeded_generator_or_a_fixed_value_is_accepted(
        self, tmp_path: Path, shape: str, source: str
    ) -> None:
        """A seeded ``Random``, a fixed instant and a fixed id are what the rule exists to allow."""
        path = tmp_path / f"{shape}.py"
        path.write_text(source, encoding="utf-8")

        assert _clock_or_entropy_reads(path) == []
