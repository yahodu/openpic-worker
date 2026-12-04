"""U8-U12 — the AST guards that keep a call bounded, timed, dispositioned, budgeted.

Contract: `docs/CONVENTIONS.md` §8 (async discipline) — "bounded concurrency with a
``Semaphore``, never ``asyncio.gather`` over an unbounded input"; "every I/O call
has a timeout; a call without one is a bug"; "``asyncio.sleep(0)`` is not a yield
strategy for a busy loop"; "**No bare ``except``**".

Each guard walks the shipped tree rather than importing it, so a rule can be
judged before the module that must satisfy it exists, and each one is measured
over synthetic modules as well:

- a **report** row proves the guard bites on the shape the card names;
- an **accepted** row proves it does not bite on the sanctioned shape, so the
  guard cannot pass by reporting everything;
- the real-tree row proves the shipped tree is clean today and therefore acts as
  a ratchet: a new violation fails here, naming the file and the line.

The four rules are deliberately structural. A module that needs a bounded gather
uses ``bounded_concurrency`` (or enters an ``asyncio.Semaphore`` it built), a
module that egresses passes ``timeout=`` (or is enclosed in ``asyncio.wait_for``
/ ``asyncio.timeout``), an idle loop awaits an ``Event`` or a semaphore, and a
handler that catches broadly does something with the failure.

Each rule is coarse on purpose, and the gap it leaves is named here so a later
reader does not mistake the green build for a proof:

- the gather rule judges the lexical scope, so it accepts a ``gather`` inside one
  semaphore ``async with`` even though that acquires a single permit for every
  child. The semantically bounded fan-out is ``run_supervised`` (U7), and the
  limiter's own peak is proven by the U6 concurrency test, not by this scan;
- the egress rule knows a client that is constructed here, annotated, or
  received as an annotated parameter. A client passed unannotated is invisible,
  which is why ``src/`` adapters must annotate the port they hold;
- the sleep rule judges a literal zero and a loop body; a zero held in a
  constant is not seen;
- the handler rule judges a bare clause and a broad clause whose whole body is
  ``pass`` or ``...``. A broad clause that returns a value is legal, because
  converting the failure is the requirement;
- the stage-budget rule (U12, OP-168 F7) judges a construction call, so a
  pipeline module that builds its own ``RetryPolicy`` is reported while the
  sanctioned ``build_retry_policy`` call is not.

The guards are RED-proven by a planted violation, per the card: the planted
module's scan is pasted into the pull request, then the module is removed.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import Violation, canonical_name, import_aliases
from openpic_worker.runtime import retry as retry_module

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The canonical name of the unbounded fan-out the guard refuses.
GATHER = "asyncio.gather"

#: The canonical name of the timed sleep that is not a busy-loop yield.
SLEEP = "asyncio.sleep"

#: The helper that is the sanctioned bounded fan-out, and the semaphore it wraps.
BOUNDED_HELPER = "bounded_concurrency"
SEMAPHORE = "asyncio.Semaphore"

#: The httpx client constructors, and the verbs a client or the module exposes.
HTTPX_CLIENTS = frozenset({"httpx.Client", "httpx.AsyncClient"})
HTTP_VERBS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "request", "stream", "send"}
)

#: The calls that supply a deadline to an inner call (conventions §8).
DEADLINE_CALLS = frozenset({"asyncio.wait_for", "asyncio.timeout"})

#: The keyword that states a timeout on the call itself.
TIMEOUT_KEYWORD = "timeout"

#: The handlers broad enough to need a reason to exist.
BROAD_HANDLERS = frozenset({"Exception", "BaseException"})

#: The fewest shipped modules the guard must have scanned; a wrong root would
#: otherwise pass every rule vacuously.
MINIMUM_SOURCE_MODULES = 10

#: The file the single-module probes are written to.
SAMPLE_NAME = "sample.py"


def _modules(root: Path) -> tuple[tuple[str, Path], ...]:
    """Return every Python module under a directory, with its root-relative path.

    Args:
        root: The tree to walk.

    Returns:
        The ``(relpath, path)`` pairs, sorted, so a failure message is stable.

    """
    return tuple((path.relative_to(root).as_posix(), path) for path in sorted(root.rglob("*.py")))


def _write(directory: Path, name: str, source: str) -> None:
    """Write one probed module under ``directory``, creating its parents.

    Args:
        directory: The scanned root.
        name: The module's path relative to that root.
        source: The module source.

    """
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _assigned_value(node: ast.AST) -> ast.expr | None:
    """Return the value an assignment statement binds, if it binds one.

    Args:
        node: A statement of a module or function body.

    Returns:
        The value, or ``None`` for another statement shape.

    """
    if isinstance(node, ast.Assign):
        return node.value
    if isinstance(node, ast.AnnAssign):
        return node.value
    return None


def _targets(node: ast.AST) -> list[ast.expr]:
    """Return the targets of an assignment statement.

    Args:
        node: A statement of a module or function body.

    Returns:
        The targets, empty for another statement shape.

    """
    if isinstance(node, ast.Assign):
        return list(node.targets)
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.expr):
        return [node.target]
    return []


def _dotted(node: ast.expr) -> str:
    """Return an attribute chain as one dotted name.

    Args:
        node: An expression, e.g. ``self._client``.

    Returns:
        The dotted spelling, or the empty string when the chain is not plain names.

    """
    parts: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return ""
    parts.append(current.id)
    return ".".join(reversed(parts))


def _receiver_spellings(target: ast.expr) -> list[str]:
    """Return every spelling a call's receiver can carry for an assigned target.

    Args:
        target: One assignment target.

    Returns:
        The bare name of a ``Name`` target, and both the attribute name and the
        dotted chain of an ``Attribute`` target.

    """
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Attribute):
        return [target.attr, _dotted(target)]
    return []


def _factory_name(expression: ast.expr, aliases: dict[str, str]) -> str:
    """Return the canonical name a call constructs, or the empty string.

    Args:
        expression: The expression to judge.
        aliases: The module's import map.

    Returns:
        The canonical callee name, empty when the expression is not a call.

    """
    if not isinstance(expression, ast.Call):
        return ""
    return canonical_name(expression.func, aliases) or ""


def _is_bounded_factory(expression: ast.expr, aliases: dict[str, str]) -> bool:
    """Return whether an expression builds the sanctioned bounded limiter.

    Args:
        expression: The expression to judge.
        aliases: The module's import map.

    Returns:
        ``True`` for a ``Semaphore`` construction and for ``bounded_concurrency``.

    """
    name = _factory_name(expression, aliases)
    return name == SEMAPHORE or name.rsplit(".", 1)[-1] == BOUNDED_HELPER


def _semaphore_names(module: ast.Module, aliases: dict[str, str]) -> frozenset[str]:
    """Return the names bound to a semaphore, by assignment or by parameter.

    Args:
        module: The parsed module.
        aliases: The module's import map.

    Returns:
        The local names that hold a semaphore.

    """
    names: set[str] = set()
    for node in ast.walk(module):
        value = _assigned_value(node)
        if value is not None and _is_bounded_factory(value, aliases):
            names.update(target.id for target in _targets(node) if isinstance(target, ast.Name))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for argument in [*node.args.args, *node.args.kwonlyargs]:
                annotation = argument.annotation
                if annotation is not None and SEMAPHORE.rsplit(".", 1)[-1] in (
                    canonical_name(annotation, aliases) or ""
                ):
                    names.add(argument.arg)
    return frozenset(names)


def _semaphore_scopes(module: ast.Module, aliases: dict[str, str]) -> tuple[tuple[int, int], ...]:
    """Return the line ranges in which a semaphore is held.

    Args:
        module: The parsed module.
        aliases: The module's import map.

    Returns:
        One ``(first_line, last_line)`` pair per ``with``/``async with`` that
        acquires a semaphore, directly or through a bound name.

    """
    names = _semaphore_names(module, aliases)
    scopes: list[tuple[int, int]] = []
    for node in ast.walk(module):
        if not isinstance(node, (ast.With, ast.AsyncWith)):
            continue
        if _acquires_a_semaphore(node, aliases, names):
            scopes.append((node.lineno, node.end_lineno or node.lineno))
    return tuple(scopes)


def _acquires_a_semaphore(
    node: ast.With | ast.AsyncWith, aliases: dict[str, str], names: frozenset[str]
) -> bool:
    """Return whether a ``with`` statement acquires a semaphore.

    Args:
        node: The ``with`` or ``async with`` statement.
        aliases: The module's import map.
        names: The local names that hold a semaphore.

    Returns:
        ``True`` for ``async with bounded_concurrency(n)``, ``async with sem`` and
        ``async with semaphore.acquire()``.

    """
    for item in node.items:
        expression = item.context_expr
        if isinstance(expression, ast.Name) and expression.id in names:
            return True
        if _is_bounded_factory(expression, aliases):
            return True
        if (
            isinstance(expression, ast.Call)
            and isinstance(expression.func, ast.Attribute)
            and expression.func.attr == "acquire"
        ):
            return True
    return False


def gather_violations(root: Path) -> list[Violation]:
    """Report every ``asyncio.gather`` that no semaphore bounds.

    Args:
        root: The tree to scan.

    Returns:
        The violations, ordered by path and line.

    """
    violations: list[Violation] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)
        scopes = _semaphore_scopes(module, aliases)
        for node in ast.walk(module):
            if not isinstance(node, ast.Call) or canonical_name(node.func, aliases) != GATHER:
                continue
            if not any(start <= node.lineno <= end for start, end in scopes):
                violations.append(Violation(relpath, node.lineno, GATHER))
    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))


def _client_receivers(module: ast.Module, aliases: dict[str, str]) -> frozenset[str]:
    """Return the names that hold an httpx client in this module.

    A client reaches a module in three shapes: constructed here, declared with an
    httpx annotation, or received as an annotated parameter. All three are
    collected, because an adapter that is handed a client is still the module
    that egresses through it.

    Args:
        module: The parsed module.
        aliases: The module's import map.

    Returns:
        Every spelling of every name that holds an httpx client.

    """
    receivers: set[str] = set()
    for node in ast.walk(module):
        value = _assigned_value(node)
        if value is not None and _factory_name(value, aliases) in HTTPX_CLIENTS:
            for target in _targets(node):
                receivers.update(_receiver_spellings(target))
        if isinstance(node, ast.AnnAssign) and _is_client_type(node.annotation, aliases):
            receivers.update(_receiver_spellings(node.target))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for argument in [*node.args.args, *node.args.kwonlyargs]:
                if _is_client_type(argument.annotation, aliases):
                    receivers.add(argument.arg)
    return frozenset(receivers)


def _is_client_type(annotation: ast.expr | None, aliases: dict[str, str]) -> bool:
    """Return whether an annotation names an httpx client.

    Args:
        annotation: The annotation to judge, if the name declares one.
        aliases: The module's import map.

    Returns:
        ``True`` for ``httpx.AsyncClient``, ``httpx.Client`` and their aliases.

    """
    if annotation is None:
        return False
    return canonical_name(annotation, aliases) in HTTPX_CLIENTS


def _receiver_name(func: ast.expr) -> str:
    """Return the spelling of a method call's receiver.

    Args:
        func: The called expression, e.g. ``client.post``.

    Returns:
        The receiver's bare or dotted name, empty for another shape.

    """
    if not isinstance(func, ast.Attribute):
        return ""
    if isinstance(func.value, ast.Name):
        return func.value.id
    return _dotted(func.value)


def _parents(module: ast.Module) -> dict[ast.AST, ast.AST]:
    """Return each node's parent, so an enclosing deadline can be found.

    Args:
        module: The parsed module.

    Returns:
        Every child node mapped to its parent.

    """
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(module):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _has_deadline(node: ast.Call, parents: dict[ast.AST, ast.AST], aliases: dict[str, str]) -> bool:
    """Return whether a call carries an explicit timeout.

    Args:
        node: The call to judge.
        parents: The module's parent map.
        aliases: The module's import map.

    Returns:
        ``True`` for a ``timeout=`` keyword, and for a call enclosed in
        ``asyncio.wait_for`` or ``asyncio.timeout``.

    """
    if any(keyword.arg == TIMEOUT_KEYWORD for keyword in node.keywords):
        return True
    current = parents.get(node)
    while current is not None:
        is_deadline_call = (
            isinstance(current, ast.Call)
            and canonical_name(current.func, aliases) in DEADLINE_CALLS
        )
        if is_deadline_call:
            return True
        if isinstance(current, (ast.With, ast.AsyncWith)) and any(
            _factory_name(item.context_expr, aliases) in DEADLINE_CALLS for item in current.items
        ):
            return True
        current = parents.get(current)
    return False


def _is_untimed_httpx_call(
    node: ast.Call, aliases: dict[str, str], receivers: frozenset[str]
) -> bool:
    """Return whether a call is an httpx egress with no explicit timeout.

    Args:
        node: The call to judge.
        aliases: The module's import map.
        receivers: The names that hold a client built in this module.

    Returns:
        ``True`` for a client construction, an httpx module function and a method
        on a client built in this module.

    """
    canonical = canonical_name(node.func, aliases) or ""
    if canonical in HTTPX_CLIENTS:
        return True
    if canonical.startswith("httpx.") and canonical.split(".")[-1] in HTTP_VERBS:
        return True
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in HTTP_VERBS
        and (_receiver_name(node.func) in receivers)
    )


def httpx_timeout_violations(root: Path) -> list[Violation]:
    """Report every httpx egress in the tree that carries no explicit timeout.

    Args:
        root: The tree to scan.

    Returns:
        The violations, ordered by path and line.

    """
    violations: list[Violation] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)
        receivers = _client_receivers(module, aliases)
        parents = _parents(module)
        for node in ast.walk(module):
            if not isinstance(node, ast.Call) or not _is_untimed_httpx_call(
                node, aliases, receivers
            ):
                continue
            if not _has_deadline(node, parents, aliases):
                violations.append(Violation(relpath, node.lineno, "httpx without timeout"))
    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))


def _loop_calls(loop: ast.For | ast.AsyncFor | ast.While) -> Iterator[ast.Call]:
    """Yield every call on a loop body's own path, without entering a nested definition.

    Args:
        loop: The loop to walk.

    Yields:
        Each call in the body and the ``else`` arm.

    """
    pending: list[ast.AST] = [*loop.body, *loop.orelse]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            yield node
        pending.extend(ast.iter_child_nodes(node))


def _is_zero(argument: ast.expr) -> bool:
    """Return whether an argument is the literal zero.

    Args:
        argument: The first positional argument of a call.

    Returns:
        ``True`` for ``0`` and ``0.0``.

    """
    return isinstance(argument, ast.Constant) and argument.value == 0


def zero_sleep_in_loop_violations(root: Path) -> list[Violation]:
    """Report every ``asyncio.sleep(0)`` used as a busy-loop yield.

    Args:
        root: The tree to scan.

    Returns:
        One violation per offending line, ordered by path and line.

    """
    violations: set[tuple[str, int, str]] = set()
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)
        for node in ast.walk(module):
            if not isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                continue
            for call in _loop_calls(node):
                if canonical_name(call.func, aliases) != SLEEP:
                    continue
                if call.args and _is_zero(call.args[0]):
                    violations.add((relpath, call.lineno, f"{SLEEP}(0) in a loop"))
    return [Violation(relpath, lineno, detail) for relpath, lineno, detail in sorted(violations)]


def _is_silent_body(body: Sequence[ast.stmt]) -> bool:
    """Return whether a handler body only swallows the failure.

    Both ``pass`` and a bare ``...`` are no-ops a reader mistakes for a
    disposition, so both are judged silent.

    Args:
        body: The handler's statements.

    Returns:
        ``True`` when the body is the single statement ``pass`` or ``...``.

    """
    if len(body) != 1:
        return False
    statement = body[0]
    if isinstance(statement, ast.Pass):
        return True
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and statement.value.value is Ellipsis
    )


def _is_broad_handler(node: ast.ExceptHandler, aliases: dict[str, str]) -> bool:
    """Return whether a handler names a type broad enough to need a disposition.

    Args:
        node: The handler to judge.
        aliases: The module's import map.

    Returns:
        ``True`` when the handled types include ``Exception`` or
        ``BaseException``, whether named alone or inside a tuple.

    """
    if node.type is None:
        return True
    members = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
    return any(canonical_name(member, aliases) in BROAD_HANDLERS for member in members)


def _swallowing_detail(node: ast.ExceptHandler) -> str:
    """Return the diagnostic a swallowing handler is reported with.

    Args:
        node: The handler to judge.

    Returns:
        The shape the guard recognised, quoted in the failure message.

    """
    if node.type is None:
        return "bare except"
    if _is_silent_body(node.body) and isinstance(node.body[0], ast.Pass):
        return "except Exception followed by pass"
    return "except Exception followed by a no-op body"


def exception_swallowing_violations(root: Path) -> list[Violation]:
    """Report every bare ``except`` and every broad handler with a silent body.

    Args:
        root: The tree to scan.

    Returns:
        The violations, ordered by path and line.

    """
    violations: list[Violation] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)
        for node in ast.walk(module):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if not _is_broad_handler(node, aliases):
                continue
            if node.type is None or _is_silent_body(node.body):
                violations.append(Violation(relpath, node.lineno, _swallowing_detail(node)))
    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))


class TestNoUnboundedGather:
    """U8 — every gather goes through the bounded helper or an explicit semaphore."""

    def test_the_shipped_tree_has_no_unbounded_gather(self, repo_root: Path) -> None:
        """A new unbounded fan-out in ``src/`` must fail this build.

        Args:
            repo_root: The checkout under test.

        """
        root = repo_root / "src"
        assert len(_modules(root)) >= MINIMUM_SOURCE_MODULES, (
            f"{root} holds too few modules to measure the rule"
        )

        violations = gather_violations(root)

        assert violations == [], (
            "every asyncio.gather must go through the bounded helper or carry a semaphore, "
            f"got {[(violation.relpath, violation.lineno) for violation in violations]}"
        )

    @pytest.mark.parametrize(
        "source",
        [
            (
                "import asyncio\n\n\nasync def fan_out(items):\n"
                "    return await asyncio.gather(*items)\n"
            ),
            (
                "from asyncio import gather\n\n\nasync def fan_out(items):\n"
                "    return await gather(*items)\n"
            ),
            (
                "import asyncio\n\n\nasync def fan_out(items):\n"
                "    sem = asyncio.Semaphore(4)\n"
                "    return await asyncio.gather(*items)\n"
            ),
        ],
        ids=["module-qualified", "imported-name", "semaphore-never-entered"],
    )
    def test_an_unbounded_gather_is_reported(self, tmp_path: Path, source: str) -> None:
        """The gather shapes an author writes must all be caught.

        Args:
            tmp_path: The scanned root.
            source: A module holding one unbounded gather.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        violations = gather_violations(tmp_path)

        assert [violation.call for violation in violations] == [GATHER], (
            f"the guard must report the gather once, got {violations!r}"
        )

    @pytest.mark.parametrize(
        "source",
        [
            (
                "import asyncio\n\n\n"
                "from openpic_worker.runtime.concurrency import bounded_concurrency\n\n\n"
                "async def fan_out(items):\n"
                "    async with bounded_concurrency(4):\n"
                "        return await asyncio.gather(*items)\n"
            ),
            (
                "import asyncio\n\n\nasync def fan_out(items):\n"
                "    sem = asyncio.Semaphore(4)\n"
                "    async with sem:\n"
                "        return await asyncio.gather(*items)\n"
            ),
            (
                "import asyncio\n\n\nasync def fan_out(items, sem: asyncio.Semaphore):\n"
                "    async with sem:\n"
                "        return await asyncio.gather(*items)\n"
            ),
        ],
        ids=["bounded-helper", "bound-semaphore", "semaphore-parameter"],
    )
    def test_a_bounded_gather_is_accepted(self, tmp_path: Path, source: str) -> None:
        """The sanctioned route must stay legal, or the rule cannot be followed.

        Args:
            tmp_path: The scanned root.
            source: A module holding one bounded gather.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert gather_violations(tmp_path) == []


class TestEveryHTTPCallCarriesATimeout:
    """U9 — an httpx egress without an explicit timeout is a build failure."""

    def test_the_shipped_tree_has_no_untimed_httpx_call(self, repo_root: Path) -> None:
        """A new untimed egress in ``src/`` must fail this build.

        Args:
            repo_root: The checkout under test.

        """
        root = repo_root / "src"
        assert len(_modules(root)) >= MINIMUM_SOURCE_MODULES

        violations = httpx_timeout_violations(root)

        assert violations == [], (
            "every httpx call must pass timeout= or sit inside asyncio.wait_for, got "
            f"{[(violation.relpath, violation.lineno) for violation in violations]}"
        )

    @pytest.mark.parametrize(
        "source",
        [
            (
                "import httpx\n\n\nasync def fetch(url):\n"
                "    async with httpx.AsyncClient() as client:\n"
                "        return await client.get(url)\n"
            ),
            (
                "import httpx\n\n\nasync def fetch(url):\n"
                "    return await httpx.AsyncClient().get(url)\n"
            ),
            "import httpx\n\n\nasync def fetch(url):\n    return await httpx.get(url)\n",
            (
                "import httpx\n\n\nasync def fetch(url):\n"
                "    client = httpx.AsyncClient(timeout=5.0)\n"
                "    return await client.post(url, json={})\n"
            ),
            (
                "import httpx\n\n\nclass Reader:\n    def __init__(self):\n"
                "        self._client = httpx.AsyncClient(timeout=5.0)\n\n"
                "    async def read(self, url):\n"
                "        return await self._client.get(url)\n"
            ),
            (
                "import httpx\n\n\nasync def fetch(client: httpx.AsyncClient, url):\n"
                "    return await client.get(url)\n"
            ),
        ],
        ids=[
            "client-without-timeout",
            "client-get-without-timeout",
            "module-function-without-timeout",
            "timed-client-untimed-call",
            "timed-attribute-client-untimed-call",
            "annotated-client-parameter-untimed-call",
        ],
    )
    def test_an_untimed_httpx_call_is_reported(self, tmp_path: Path, source: str) -> None:
        """Every shape an egress is written in must be caught.

        Args:
            tmp_path: The scanned root.
            source: A module holding one untimed egress.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert [violation.call for violation in httpx_timeout_violations(tmp_path)] == [
            "httpx without timeout"
        ]

    @pytest.mark.parametrize(
        "source",
        [
            (
                "import httpx\n\n\nasync def fetch(url):\n"
                "    client = httpx.AsyncClient(timeout=5.0)\n"
                "    return await client.get(url, timeout=5.0)\n"
            ),
            (
                "import httpx\n\n\nasync def fetch(url):\n"
                "    return await httpx.get(url, timeout=5.0)\n"
            ),
            (
                "import asyncio\n\nimport httpx\n\n"
                "CLIENT = httpx.AsyncClient(timeout=5.0)\n\n\n"
                "async def fetch(url):\n"
                "    return await asyncio.wait_for(CLIENT.post(url), timeout=5.0)\n"
            ),
            (
                "import asyncio\n\nimport httpx\n\n"
                "CLIENT = httpx.AsyncClient(timeout=5.0)\n\n\n"
                "async def fetch(url):\n"
                "    async with asyncio.timeout(5.0):\n"
                "        return await CLIENT.post(url)\n"
            ),
        ],
        ids=["timed-client", "timed-function", "wait-for-deadline", "timeout-scope"],
    )
    def test_a_timed_httpx_call_is_accepted(self, tmp_path: Path, source: str) -> None:
        """The documented deadline shapes must stay legal.

        Args:
            tmp_path: The scanned root.
            source: A module holding one timed egress.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert httpx_timeout_violations(tmp_path) == []


class TestNoBusyLoopYield:
    """U10 — ``asyncio.sleep(0)`` is never a loop's yield strategy."""

    def test_the_shipped_tree_has_no_zero_sleep_in_a_loop(self, repo_root: Path) -> None:
        """A busy loop in ``src/`` must fail this build.

        Args:
            repo_root: The checkout under test.

        """
        root = repo_root / "src"
        assert len(_modules(root)) >= MINIMUM_SOURCE_MODULES

        violations = zero_sleep_in_loop_violations(root)

        assert violations == [], (
            "an idle loop must await an Event or a semaphore, not spin on sleep(0), got "
            f"{[(violation.relpath, violation.lineno) for violation in violations]}"
        )

    @pytest.mark.parametrize(
        "source",
        [
            (
                "import asyncio\n\n\nasync def spin(ready):\n"
                "    while not ready.is_set():\n"
                "        await asyncio.sleep(0)\n"
            ),
            (
                "import asyncio\n\n\nasync def spin(items):\n"
                "    for item in items:\n"
                "        await asyncio.sleep(0.0)\n"
                "        await item\n"
            ),
            (
                "import asyncio\n\n\nasync def spin(ready):\n"
                "    for attempt in range(3):\n"
                "        while not ready:\n"
                "            await asyncio.sleep(0)\n"
            ),
        ],
        ids=["while-loop", "for-loop", "nested-loop"],
    )
    def test_a_zero_sleep_in_a_loop_is_reported(self, tmp_path: Path, source: str) -> None:
        """A spin on ``sleep(0)`` starves the loop, so the shape must be caught.

        Args:
            tmp_path: The scanned root.
            source: A module holding one busy-loop yield.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert [violation.call for violation in zero_sleep_in_loop_violations(tmp_path)] == [
            "asyncio.sleep(0) in a loop"
        ]

    @pytest.mark.parametrize(
        "source",
        [
            "import asyncio\n\n\nasync def hand_over():\n    await asyncio.sleep(0)\n",
            (
                "import asyncio\n\n\nasync def wait(ready, delay):\n"
                "    while not ready.is_set():\n"
                "        await asyncio.sleep(delay)\n"
            ),
            (
                "import asyncio\n\n\nasync def wait_all(items):\n"
                "    for item in items:\n"
                "        await item\n"
            ),
            (
                "import asyncio\n\n\nasync def idle(ready):\n"
                "    for item in range(1):\n"
                "        await ready.wait()\n"
            ),
        ],
        ids=["outside-a-loop", "timed-sleep", "no-sleep", "event-wait"],
    )
    def test_a_sleep_that_is_not_a_busy_loop_is_accepted(self, tmp_path: Path, source: str) -> None:
        """A single yield, a real backoff and an Event wait must stay legal.

        Args:
            tmp_path: The scanned root.
            source: A module holding one accepted yield.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert zero_sleep_in_loop_violations(tmp_path) == []


class TestNoSwallowedException:
    """U11 — no bare ``except``, and no ``except Exception`` that only passes."""

    def test_the_shipped_tree_has_no_swallowing_handler(self, repo_root: Path) -> None:
        """A new silent handler in ``src/`` must fail this build.

        Args:
            repo_root: The checkout under test.

        """
        root = repo_root / "src"
        assert len(_modules(root)) >= MINIMUM_SOURCE_MODULES

        violations = exception_swallowing_violations(root)

        assert violations == [], (
            "a handler must catch the narrowest type and map it into the taxonomy, got "
            f"{[(violation.relpath, violation.lineno, violation.call) for violation in violations]}"
        )

    @pytest.mark.parametrize(
        "source",
        [
            (
                "def run(operation):\n"
                "    try:\n"
                "        return operation()\n"
                "    except:\n"
                "        pass\n"
            ),
            (
                "def run(operation):\n"
                "    try:\n"
                "        return operation()\n"
                "    except Exception:\n"
                "        pass\n"
            ),
            (
                "def run(operation):\n"
                "    try:\n"
                "        return operation()\n"
                "    except BaseException as error:\n"
                "        pass\n"
            ),
            (
                "def run(operation):\n"
                "    try:\n"
                "        return operation()\n"
                "    except (ValueError, Exception):\n"
                "        pass\n"
            ),
            (
                "def run(operation):\n"
                "    try:\n"
                "        return operation()\n"
                "    except Exception:\n"
                "        ...\n"
            ),
        ],
        ids=[
            "bare",
            "exception-pass",
            "base-exception-pass",
            "tuple-with-exception",
            "no-op-body",
        ],
    )
    def test_a_swallowing_handler_is_reported(self, tmp_path: Path, source: str) -> None:
        """A failure nobody sees is the defect the rule exists to stop.

        Args:
            tmp_path: The scanned root.
            source: A module holding one silent handler.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert len(exception_swallowing_violations(tmp_path)) == 1

    @pytest.mark.parametrize(
        "source",
        [
            (
                "def run(operation, logger):\n"
                "    try:\n"
                "        return operation()\n"
                "    except ValueError as error:\n"
                "        logger.error('runtime.failed', err=error)\n"
            ),
            (
                "def run(operation):\n"
                "    try:\n"
                "        return operation()\n"
                "    except TimeoutError:\n"
                "        raise\n"
            ),
            (
                "def run(operation):\n"
                "    try:\n"
                "        return operation()\n"
                "    except (ValueError, OSError):\n"
                "        return None\n"
            ),
        ],
        ids=["narrow-and-logged", "narrow-and-reraised", "narrow-tuple"],
    )
    def test_a_narrow_handler_is_accepted(self, tmp_path: Path, source: str) -> None:
        """Handling a modelled failure is the requirement, not a violation.

        Args:
            tmp_path: The scanned root.
            source: A module holding one narrow handler.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert exception_swallowing_violations(tmp_path) == []


#: U12 — the stage budget is built in exactly one place (OP-168 F7). A pipeline arm
#: calls the factory; it never constructs the policy itself, so no arm can spend a
#: budget of its own.
POLICY_CLASS = "RetryPolicy"

#: The sanctioned factory a pipeline arm must reach instead.
POLICY_FACTORY = "build_retry_policy"

#: The package whose modules may not construct a policy directly.
PIPELINE_DIRECTORY = ("src", "openpic_worker", "pipeline")

#: The fewest shipped pipeline modules the rule must have scanned, so a wrong root
#: cannot pass it vacuously.
MINIMUM_PIPELINE_MODULES = 5


def policy_construction_violations(root: Path) -> list[Violation]:
    """Report every direct ``RetryPolicy(...)`` call under ``root``.

    The canonical name is judged on its last segment, so the class is reported
    whether it arrives through ``from ... import RetryPolicy``, an aliased import
    (``import ... as budget``) or an aliased class name.

    Args:
        root: The tree to scan.

    Returns:
        One violation per construction, ordered by path and line.

    """
    violations: list[Violation] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)
        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue
            name = canonical_name(node.func, aliases)
            if name is not None and name.rsplit(".", 1)[-1] == POLICY_CLASS:
                violations.append(Violation(relpath, node.lineno, POLICY_CLASS))
    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))


class TestNoLocalRetryPolicyInThePipeline:
    """U12 — a pipeline arm calls the factory; it never builds its own stage budget.

    The rule has the two-state shape of the module's other guards: a planted
    construction is reported and the sanctioned call is not, so the guard cannot
    pass by reporting everything or nothing. On the shipped tree the only row
    that can be red before the factory exists is the reachability row — a rule
    that forbids the direct construction is only followable while the alternative
    is importable — and it is the row the RED head fails on.
    """

    def test_no_pipeline_module_constructs_a_retry_policy(self, repo_root: Path) -> None:
        """A new per-arm policy in ``pipeline/`` must fail this build.

        Args:
            repo_root: The checkout under test.

        """
        root = repo_root.joinpath(*PIPELINE_DIRECTORY)

        assert len(_modules(root)) >= MINIMUM_PIPELINE_MODULES, (
            f"{root} holds too few modules to measure the rule"
        )

        violations = policy_construction_violations(root)

        assert violations == [], (
            "a pipeline arm must call runtime.retry.build_retry_policy(*, live, settings) "
            "instead of constructing RetryPolicy, so every arm spends the same budget; got "
            f"{[(violation.relpath, violation.lineno) for violation in violations]}"
        )

    @pytest.mark.parametrize(
        "source",
        [
            (
                "from openpic_worker.runtime.retry import RetryPolicy\n\n\n"
                "def budget(live):\n"
                "    return RetryPolicy(max_attempts=live.max_attempts, base_delay_ms=100)\n"
            ),
            (
                "from openpic_worker.runtime.retry import RetryPolicy as Budget\n\n\n"
                "def budget(live):\n"
                "    return Budget(max_attempts=live.max_attempts, base_delay_ms=100)\n"
            ),
            (
                "from openpic_worker.runtime import retry\n\n\n"
                "def budget(live):\n"
                "    return retry.RetryPolicy(max_attempts=live.max_attempts, base_delay_ms=100)\n"
            ),
            (
                "import openpic_worker.runtime.retry as rt\n\n\n"
                "def budget(live):\n"
                "    return rt.RetryPolicy(max_attempts=live.max_attempts, base_delay_ms=100)\n"
            ),
        ],
        ids=["imported-class", "aliased-class", "module-attribute", "aliased-module"],
    )
    def test_a_direct_construction_is_reported(self, tmp_path: Path, source: str) -> None:
        """Every spelling an arm could use to build its own budget is caught.

        Args:
            tmp_path: The scanned root.
            source: A pipeline module holding one construction.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        violations = policy_construction_violations(tmp_path)

        assert [violation.call for violation in violations] == [POLICY_CLASS], (
            f"the guard must report the construction once, got {violations!r}"
        )

    def test_the_sanctioned_factory_is_accepted(self, tmp_path: Path) -> None:
        """The route the arms are told to take must stay legal.

        Args:
            tmp_path: The scanned root.

        """
        _write(
            tmp_path,
            SAMPLE_NAME,
            "from openpic_worker.runtime.retry import build_retry_policy\n\n\n"
            "def budget(live, settings):\n"
            "    return build_retry_policy(live=live, settings=settings)\n",
        )

        assert policy_construction_violations(tmp_path) == []

    def test_the_pipeline_can_reach_the_sanctioned_factory(self) -> None:
        """A rule that forbids the direct construction needs the alternative to exist."""
        factory = getattr(retry_module, POLICY_FACTORY, None)

        assert factory is not None, (
            f"openpic_worker.runtime.retry must expose {POLICY_FACTORY}, otherwise the "
            "pipeline has no followable alternative to constructing RetryPolicy"
        )
