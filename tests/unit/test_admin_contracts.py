"""U9 and U10 — the admin commands are a separate package, documented and configured.

Contract: `docs/CONVENTIONS.md` §7 — "admin processes (index check, model
backfill, coverage report) are one-off ``python -m openpic_worker.admin.<name>``
scripts. They never run at boot and are never route handlers" — and §5 (every
module that implements part of the contract cites it) and §6.3 (every line
carries ``event`` and ``traceId``).

The isolation pin reads both sides in one node on purpose. A command package that
does not exist cannot be isolated, so the node is red until the package lands, and
from then on it is the regression guard that keeps an operator script out of the
worker's import graph: one ``import openpic_worker.admin`` at the top of ``boot``
would otherwise schedule an index check on every start.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from openpic_worker.admin import index_check, space_coverage, vector_backfill

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

pytestmark = pytest.mark.unit

#: The package the three one-off commands live in (§7).
ADMIN_SOURCE = "src/openpic_worker/admin"

#: The three command modules §7 names, by module name.
COMMAND_MODULES = ("index_check", "space_coverage", "vector_backfill")

#: Modules in the package that are not commands: the package docstring, the shared
#: models and the two modules that carry the arithmetic and the shared rules.
NON_COMMAND_MODULES = frozenset({"__init__", "models", "coverage"})

#: The entry points that must stay free of the admin package.
ENTRY_POINT_SOURCES = ("src/openpic_worker/__main__.py", "src/openpic_worker/boot.py")

#: The citation each command module's docstring must carry: the conventions
#: section that authorises an admin process, the schema section that declares the
#: data it reads or writes, and — for the coverage report — the record the shared
#: arithmetic comes from (a webapp record, so it is qualified, §12).
DOCSTRING_CITATIONS: dict[str, tuple[str, ...]] = {
    "index_check": ("§7", "§17.3"),
    "space_coverage": ("§7", "§17.3", "openpic-webapp ADR-1015"),
    "vector_backfill": ("§7", "§17.2"),
}

#: The worker's own settings loader; an admin script validates the same environment.
SETTINGS_MODULE = "openpic_worker.config.settings"
SETTINGS_LOADER = "load_settings"

#: The documented exit code for a configuration error (§7, U8).
EXIT_CONFIG_ERROR = 2

#: The event a refused configuration is reported under.
CONFIG_ERROR_EVENT = "admin.config.invalid"

#: The shape of the process trace id the boot mints (`uuid4().hex`).
TRACE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")

#: The three modules, as the parametrised specs name them.
COMMAND_MODULE_OBJECTS = (index_check, space_coverage, vector_backfill)

#: A fresh interpreter's import of the worker entry point, reporting any admin
#: module the import left behind.
IMPORT_PROBE = (
    "import sys\n"
    "import openpic_worker.__main__\n"
    "print(' '.join(sorted(name for name in sys.modules "
    "if name == 'openpic_worker.admin' or name.startswith('openpic_worker.admin.'))))\n"
)


def _read(repo_root: Path, name: str) -> str:
    """Read one source file, failing with its path when it is absent.

    Args:
        repo_root: The checkout under test.
        name: The path relative to the checkout.

    Returns:
        The file's text.

    """
    path = repo_root / name

    assert path.is_file(), f"{name} must exist: the admin commands are part of the worker"
    return path.read_text(encoding="utf-8")


def _admin_imports(tree: ast.Module) -> set[str]:
    """Return every admin module a module imports, however it spells the import.

    Args:
        tree: The parsed module.

    Returns:
        The imported admin module names, and the package itself as
        ``openpic_worker.admin``.

    """
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
            if node.module.startswith("openpic_worker.admin"):
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {
        name
        for name in imported
        if name == "openpic_worker.admin" or name.startswith("openpic_worker.admin.")
    }


class TestNoAdminCommandRunsAtBoot:
    """U9 — the package declares the three commands, and the boot graph never sees them."""

    def test_no_admin_command_reaches_the_worker_boot_graph(self, repo_root: Path) -> None:
        """A one-off script is importable on demand and absent from the worker's start."""
        package = repo_root / ADMIN_SOURCE

        assert package.is_dir(), (
            f"{ADMIN_SOURCE} must exist: conventions §7 makes the index check, the "
            "coverage report and the backfill one-off ``python -m "
            "openpic_worker.admin.<name>`` scripts"
        )
        declared = {path.stem for path in package.glob("*.py")} - NON_COMMAND_MODULES
        assert set(COMMAND_MODULES) <= declared, (
            "the package must declare the three commands conventions §7 names; "
            f"missing {sorted(set(COMMAND_MODULES) - declared)}"
        )

        offenders = {
            entry: sorted(_admin_imports(ast.parse(_read(repo_root, entry))))
            for entry in ENTRY_POINT_SOURCES
        }
        imported = {entry: names for entry, names in offenders.items() if names}

        assert imported == {}, (
            "no admin command may run at boot: an import in the entry point would run "
            f"an operator script on every start; found {imported}"
        )

        probe = subprocess.run(
            [sys.executable, "-c", IMPORT_PROBE],
            cwd=repo_root,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

        assert probe.returncode == 0, (
            f"importing the entry point must succeed; stderr: {probe.stderr[-2000:]}"
        )
        assert probe.stdout.strip() == "", (
            "importing ``openpic_worker.__main__`` must load no admin module, got "
            f"{probe.stdout.strip()!r}"
        )


class TestEachCommandDocumentsItsContract:
    """U10 — the module docstring cites the section and the record it exists for."""

    @pytest.mark.parametrize("name", COMMAND_MODULES)
    def test_the_module_docstring_cites_its_contract(self, repo_root: Path, name: str) -> None:
        """Every command names the conventions section and the schema it serves."""
        module = ast.parse(_read(repo_root, f"{ADMIN_SOURCE}/{name}.py"))
        docstring = ast.get_docstring(module)

        assert docstring is not None, f"{name} must carry a module docstring (§5)"
        missing = [citation for citation in DOCSTRING_CITATIONS[name] if citation not in docstring]
        assert missing == [], (
            f"{name} exists because of {DOCSTRING_CITATIONS[name]}; its docstring must "
            f"cite them (conventions §5), missing {missing}"
        )


class TestEachCommandValidatesItsEnvironmentWithTheWorkerLoader:
    """U10 — the same ``load_settings`` the worker boots with, not a private parser."""

    @pytest.mark.parametrize("name", COMMAND_MODULES)
    def test_the_module_imports_the_worker_settings_loader(
        self, repo_root: Path, name: str
    ) -> None:
        """A command validates the worker's environment, so one loader owns the rules."""
        tree = ast.parse(_read(repo_root, f"{ADMIN_SOURCE}/{name}.py"))
        loaded = {
            (node.module, alias.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }

        assert (SETTINGS_MODULE, SETTINGS_LOADER) in loaded, (
            f"{name} must validate its environment with {SETTINGS_MODULE}.{SETTINGS_LOADER}, "
            f"the loader the worker boots with; it imports {sorted(loaded)}"
        )

    @pytest.mark.parametrize(
        "command",
        COMMAND_MODULE_OBJECTS,
        ids=[module.__name__ for module in COMMAND_MODULE_OBJECTS],
    )
    def test_an_invalid_environment_exits_two_with_one_fatal_line(
        self,
        command: ModuleType,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A missing MONGODB_URI is a configuration error, and it is reported as one."""
        monkeypatch.delenv("LOG_SINK", raising=False)
        monkeypatch.delenv("LOG_LEVEL", raising=False)

        code = command.main(argv=[], env={})

        assert code == EXIT_CONFIG_ERROR, (
            f"{command.__name__} must exit {EXIT_CONFIG_ERROR} on a configuration error, got {code}"
        )
        lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        records = [json.loads(line) for line in lines]
        fatal = [record for record in records if record["event"] == CONFIG_ERROR_EVENT]
        assert len(fatal) == 1, (
            f"one fatal {CONFIG_ERROR_EVENT} line states why the run refused, got {records}"
        )
        assert fatal[0]["level"] == "fatal"
        assert TRACE_ID_PATTERN.fullmatch(str(fatal[0]["traceId"])), (
            f"the fatal line carries the process trace id, got {fatal[0].get('traceId')!r}"
        )
        assert fatal[0]["workerId"], "every line carries the worker id (conventions §6.3)"


#: The driver modules an admin command may not name: it reaches the document store
#: through an adapter, exactly as the pipeline does (`tests/unit/test_repository_guards.py`
#: confines ``pymongo``/``bson`` to ``adapters/mongo`` and ``repositories``).
FORBIDDEN_DRIVER_MODULES = frozenset({"pymongo", "bson", "motor"})

#: Every module of the admin package, so the boundary holds for the shared ones too.
ADMIN_MODULES = (*COMMAND_MODULES, "coverage", "models")


class TestTheCommandsStayBehindTheAdapter:
    """U10 — the driver stays in the boundary packages, and the command names no client."""

    @pytest.mark.parametrize("name", ADMIN_MODULES)
    def test_no_admin_module_imports_the_driver(self, repo_root: Path, name: str) -> None:
        """An operator script reads through the adapter, so the driver stays in one place."""
        tree = ast.parse(_read(repo_root, f"{ADMIN_SOURCE}/{name}.py"))
        named: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                named.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                named.add(node.module.split(".")[0])

        offenders = sorted(named & FORBIDDEN_DRIVER_MODULES)
        assert offenders == [], (
            f"{ADMIN_SOURCE}/{name}.py must reach the document store through "
            "``openpic_worker.adapters.mongo`` (conventions §1.1, §8), not import "
            f"{offenders} directly"
        )
