"""U11 — the swap surface: one vendor module, one environment variable.

Contract: `docs/CONVENTIONS.md` §6.1 (the sink is selected by ``LOG_SINK`` and is
the only module that knows the vendor), §6.6 (never import a vendor logging SDK
outside ``openpic_worker/adapters/logging/``) and §7 (swapping a vendor touches
one adapter and one ``Settings`` field).

Both specs read the tree from disk instead of importing it, because the adapter
they police does not exist yet. The swap-surface spec is one spec rather than
three because each clause alone is already true of the empty tree: only the
conjunction — the adapter module, the confinement and the single reader — states
"swapping the vendor is one module and one variable".
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
from openpic_worker.logging.get_logger import get_logger

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The module the contract puts the vendor behind.
BETTERSTACK_MODULE = "adapters/logging/betterstack.py"

#: The one module allowed to name a logging vendor (conventions §6.6).
VENDOR_LOGGING_SDKS = frozenset({"datadog", "ddtrace", "loguru", "sentry_sdk", "structlog"})

#: The one factory that may read the sink selector (conventions §6.1).
LOG_SINK_READER = "openpic_worker/logging/get_logger.py"

TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"


def _package_root(repo_root: Path) -> Path:
    """Return the shipped package directory both specs read."""
    return repo_root / "src" / "openpic_worker"


def _source_modules(repo_root: Path) -> tuple[Path, ...]:
    """Return every shipped module, in a stable order."""
    return tuple(sorted(_package_root(repo_root).rglob("*.py")))


def _relative_module(repo_root: Path, path: Path) -> str:
    """Return the module's path under the package, with forward slashes."""
    return path.relative_to(_package_root(repo_root)).as_posix()


def _imported_modules(tree: ast.AST) -> set[str]:
    """Return every absolute module named by an import statement."""
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            modules.add(node.module)
    return modules


def _forbidden_vendor_imports(relative_module: str, source: str) -> list[str]:
    """Return the vendor-SDK imports a module outside the logging adapter makes."""
    logging_adapter = relative_module.startswith("adapters/logging/")
    if logging_adapter:
        return []
    return [
        f"{relative_module} imports {name}"
        for name in sorted(_imported_modules(ast.parse(source)))
        if name.split(".")[0] in VENDOR_LOGGING_SDKS
    ]


def _constant_strings(tree: ast.Module) -> dict[str, str]:
    """Return every module-level name bound to a string literal."""
    constants: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not isinstance(node.value, ast.Constant) or not isinstance(node.value.value, str):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                constants[target.id] = node.value.value
    return constants


def _read_name(node: ast.expr | None, constants: dict[str, str]) -> str | None:
    """Return the environment name an expression names, when it names one."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


def _environment_reads(tree: ast.Module, constants: dict[str, str]) -> set[str]:
    """Return every environment name a module reads through ``os``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            owner = node.value
            if (
                isinstance(owner, ast.Attribute)
                and owner.attr == "environ"
                and isinstance(owner.value, ast.Name)
                and owner.value.id == "os"
            ):
                name = _read_name(node.slice, constants)
                if name is not None:
                    names.add(name)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            reads_environ = (
                node.func.attr in {"get", "pop", "setdefault"}
                and isinstance(owner, ast.Attribute)
                and owner.attr == "environ"
                and isinstance(owner.value, ast.Name)
                and owner.value.id == "os"
            )
            reads_getenv = (
                node.func.attr == "getenv" and isinstance(owner, ast.Name) and owner.id == "os"
            )
            if (reads_environ or reads_getenv) and node.args:
                name = _read_name(node.args[0], constants)
                if name is not None:
                    names.add(name)
    return names


def _log_sink_readers(repo_root: Path) -> set[str]:
    """Return the shipped modules that read the ``LOG_SINK`` environment variable."""
    readers: set[str] = set()
    for path in _source_modules(repo_root):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if "LOG_SINK" in _environment_reads(tree, _constant_strings(tree)):
            readers.add(f"openpic_worker/{_relative_module(repo_root, path)}")
    return readers


def test_log_sink_selects_the_vendor_sink(
    monkeypatch: pytest.MonkeyPatch, worker_environment: dict[str, str]
) -> None:
    """``LOG_SINK=betterstack`` is the whole switch: the factory builds that sink."""
    for name, value in worker_environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LOG_SINK", "betterstack")

    logger = get_logger(context={"traceId": TRACE_ID, "workerId": WORKER_ID})

    assert type(logger.sink).__name__ == "BetterStackSink", (
        f"LOG_SINK=betterstack must build the BetterStack sink, got {type(logger.sink).__name__}"
    )
    logger.close()


def test_the_swap_surface_is_one_adapter_module_and_one_environment_variable(
    repo_root: Path,
) -> None:
    """The vendor lives in one module and ``LOG_SINK`` is read in one place."""
    adapter = _package_root(repo_root) / BETTERSTACK_MODULE
    assert adapter.is_file(), (
        "the vendor sink must live at src/openpic_worker/adapters/logging/betterstack.py "
        "so swapping it is one module"
    )

    offenders: list[str] = []
    for path in _source_modules(repo_root):
        relative = _relative_module(repo_root, path)
        offenders.extend(_forbidden_vendor_imports(relative, path.read_text(encoding="utf-8")))
    assert offenders == [], (
        "no module outside adapters/logging may import a vendor logging SDK "
        f"(conventions §6.6), got {offenders}"
    )

    assert _log_sink_readers(repo_root) == {LOG_SINK_READER}, (
        "LOG_SINK must be read in exactly one place (conventions §6.1), got "
        f"{sorted(_log_sink_readers(repo_root))}"
    )
    factory = (_package_root(repo_root) / "logging" / "get_logger.py").read_text(encoding="utf-8")
    assert '"betterstack"' in factory, (
        "the single LOG_SINK reader must map the swap value to the adapter, "
        "otherwise the variable selects nothing"
    )
