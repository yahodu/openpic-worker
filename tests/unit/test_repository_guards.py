"""U1-ii, U6, U9 and U10 — the guards that make the boundary structural.

Contract: `docs/CONVENTIONS.md` §9 ("Every query filter includes ``tenantId``,
structurally"), §10.3 of the database design ("Only a repository layer builds
filters ... direct ``db.collection(...)`` on tenant-scoped collections is blocked
by a lint rule") and §3 ("time comes from an injected ``Clock``").

Every spec here runs its rule twice in one test: over a **planted** module, which
must be reported, and over the **real tree**, which must be clean. One test
therefore proves both that the rule bites and that the tree obeys it — a guard
that reported nothing would be indistinguishable from no guard, and a guard with
no planted measurement would pass vacuously the day its scanner broke.

None of these specs imports the module it polices: they read the tree, so they
judge a rule before the module that must satisfy it exists.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import clock_and_random_violations

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The collection-name registry: the one module allowed to spell a name.
REGISTRY = "openpic_worker/repositories/collections.py"

#: The eight collection names the registry must declare, pinned to the values the
#: shipped control plane uses (`openpic-webapp` `server/db/collections.ts`), so a
#: rename here is a deliberate edit of this spec.
EXPECTED_REGISTRY: dict[str, str] = {
    "EVENT_IMAGES": "event_images",
    "SELFIES": "selfies",
    "IMAGE_FACES": "imageFaces",
    "FACE_MATCHES": "face_matches",
    "ATTENDEE_EVENT_PROFILES": "attendee_event_profiles",
    "MEDIA_ASSETS": "media_assets",
    "FACE_MODELS": "faceModels",
    "PLATFORM_SETTINGS": "platformSettings",
}

#: The two partitions the registry must declare, so a handle can refuse the other.
PARTITION_NAMES = ("TENANT_SCOPED_COLLECTIONS", "PLATFORM_SCOPED_COLLECTIONS")

#: The packages that may import the driver: the client adapter, which owns the one
#: construction site, and the repository package, where a filter meets the wire.
DRIVER_IMPORT_PREFIXES = ("openpic_worker/adapters/mongo/", "openpic_worker/repositories/")

#: The driver modules a domain, pipeline or contract module may never import.
DRIVER_ROOTS = frozenset({"pymongo", "bson"})

#: The one client constructor the worker may build.
CLIENT_CONSTRUCTOR = "AsyncMongoClient"

#: The client adapter that must hold the one construction site.
CLIENT_MODULE = "openpic_worker/adapters/mongo/client.py"

#: The repository package the clock rule and the tenant predicate live in.
REPOSITORY_PACKAGE = "openpic_worker/repositories"

#: The fewest modules a real-tree measurement must cover, so a wrong root cannot
#: pass every rule vacuously.
MINIMUM_MODULES = 2

#: The module a planted violation is written to.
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


def _docstring_ids(module: ast.Module) -> frozenset[int]:
    """Return the ids of the string constants that are docstrings.

    A docstring may name a collection (the read models cite the schema's own
    spelling); a *code* literal may not, because that is the value the driver is
    handed.

    Args:
        module: The parsed module.

    Returns:
        The ids of every docstring node.

    """
    docstrings: set[int] = set()
    for node in ast.walk(module):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    return frozenset(docstrings)


def _string_constants(module: ast.Module) -> Iterator[tuple[int, str]]:
    """Yield every non-docstring string constant with its 1-based line.

    Args:
        module: The parsed module.

    Yields:
        The line and the literal value.

    """
    docstrings = _docstring_ids(module)
    for node in ast.walk(module):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
            yield node.lineno, node.value


def collection_literal_offenders(root: Path, names: dict[str, str]) -> list[str]:
    """Report every non-docstring literal naming a registered collection.

    Args:
        root: The ``src`` tree to scan.
        names: The constant name -> stored value map.

    Returns:
        One ``<path>:<line> <name>`` entry per offending literal, the registry
        itself excluded.

    """
    values = frozenset(names.values())
    offenders: list[str] = []
    for relpath, path in _modules(root):
        if relpath == REGISTRY:
            continue
        module = ast.parse(path.read_text(encoding="utf-8"))
        offenders.extend(
            f"{relpath}:{lineno} {value}"
            for lineno, value in _string_constants(module)
            if value in values
        )
    return sorted(offenders)


def _module_scope_names(module: ast.Module) -> frozenset[str]:
    """Return every name the module assigns at module scope.

    Args:
        module: The parsed module.

    Returns:
        The assigned names.

    """
    names: set[str] = set()
    for node in module.body:
        if isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return frozenset(names)


def _driver_imports(module: ast.Module) -> Iterator[tuple[int, str]]:
    """Yield every imported module name with its 1-based line.

    Args:
        module: The parsed module.

    Yields:
        The line and the imported module name.

    """
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node.lineno, node.module


def driver_imports_outside(root: Path) -> list[str]:
    """Report every driver import outside the two allowed packages.

    Args:
        root: The ``src`` tree to scan.

    Returns:
        One ``<path>:<line> <module>`` entry per offending import.

    """
    offenders: list[str] = []
    for relpath, path in _modules(root):
        if relpath.startswith(DRIVER_IMPORT_PREFIXES):
            continue
        module = ast.parse(path.read_text(encoding="utf-8"))
        offenders.extend(
            f"{relpath}:{lineno} {named}"
            for lineno, named in _driver_imports(module)
            if named.split(".")[0] in DRIVER_ROOTS
        )
    return sorted(offenders)


def _imports_the_driver(path: Path) -> bool:
    """Return whether a module imports a driver root.

    Args:
        path: The module to parse.

    Returns:
        ``True`` when one import names ``pymongo`` or ``bson``.

    """
    module = ast.parse(path.read_text(encoding="utf-8"))
    return any(named.split(".")[0] in DRIVER_ROOTS for _, named in _driver_imports(module))


def boundary_importers(root: Path) -> list[str]:
    """Return the modules inside the boundary that import the driver.

    Args:
        root: The ``src`` tree to scan.

    Returns:
        The root-relative paths of the importing modules.

    """
    return sorted(
        relpath
        for relpath, path in _modules(root)
        if relpath.startswith(DRIVER_IMPORT_PREFIXES) and _imports_the_driver(path)
    )


def _callee(node: ast.expr) -> str:
    """Return the dotted name a call's callee spells.

    Args:
        node: The call's ``func`` expression.

    Returns:
        The dotted name, best effort.

    """
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    return ".".join(reversed(parts))


def client_construction_sites(root: Path) -> list[str]:
    """Report every constructor call that builds the asynchronous client.

    Args:
        root: The ``src`` tree to scan.

    Returns:
        One ``<path>:<line>`` entry per construction site.

    """
    sites: list[str] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        sites.extend(
            f"{relpath}:{node.lineno}"
            for node in ast.walk(module)
            if isinstance(node, ast.Call) and _callee(node.func).endswith(CLIENT_CONSTRUCTOR)
        )
    return sorted(sites)


class TestTheCollectionRegistryIsSingleSourced:
    """U6 — each name is declared once in the registry, and nowhere else."""

    def test_the_registry_is_the_only_module_a_collection_name_appears(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """The registry declares every name once; no other module spells one.

        Args:
            repo_root: The checkout under test.
            tmp_path: The planted tree.

        """
        registry = repo_root / "src" / REGISTRY
        assert registry.is_file(), (
            f"{REGISTRY} must exist: it is the single source of every collection name, so a "
            "rename or a typo cannot silently create a second collection"
        )

        _write(tmp_path, "openpic_worker/pipeline/leak.py", 'COLLECTION = "event_images"\n')
        _write(
            tmp_path,
            "openpic_worker/pipeline/citation.py",
            '"""This module reads ``event_images`` and nothing else."""\n',
        )
        planted = collection_literal_offenders(tmp_path, EXPECTED_REGISTRY)

        assert planted == ["openpic_worker/pipeline/leak.py:1 event_images"], (
            f"the scanner must report a code literal and must not report a docstring; got {planted}"
        )

        module = ast.parse(registry.read_text(encoding="utf-8"))
        literals = [value for _, value in _string_constants(module)]
        declared = _module_scope_names(module)
        missing_names = sorted(set(EXPECTED_REGISTRY) - declared)
        duplicated = sorted(
            value for value in EXPECTED_REGISTRY.values() if literals.count(value) != 1
        )
        missing_partitions = sorted(set(PARTITION_NAMES) - declared)

        assert missing_names == [], (
            f"the registry must declare one constant per collection; missing: {missing_names}"
        )
        assert duplicated == [], (
            "each collection name must be written exactly once in the registry, so a rename has "
            f"one home; these are not declared exactly once: {duplicated}"
        )
        assert missing_partitions == [], (
            "the registry must partition the tenant-scoped names from the platform names, "
            f"otherwise a handle cannot refuse the other; missing: {missing_partitions}"
        )

        offenders = collection_literal_offenders(repo_root / "src", EXPECTED_REGISTRY)

        assert offenders == [], (
            "a collection name must be read from the registry, never spelled at a call site; "
            f"offenders: {offenders}"
        )


class TestLeasesUseTheInjectedClock:
    """U9 — the repository package reads no wall clock, whatever the import style."""

    def test_the_repository_package_never_reads_the_wall_clock(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """A wall-clock read in the repository package must fail this build.

        Args:
            repo_root: The checkout under test.
            tmp_path: The planted tree.

        """
        package = repo_root / "src" / REPOSITORY_PACKAGE
        assert package.is_dir(), (
            f"src/{REPOSITORY_PACKAGE}/ must exist: it is the only place a filter is built"
        )
        assert len(_modules(package)) >= MINIMUM_MODULES, (
            f"{package} holds too few modules to measure the rule"
        )

        for index, source in enumerate(
            (
                "import datetime\n\n\ndef read():\n    return datetime.datetime.now()\n",
                "from datetime import datetime\n\n\ndef read():\n    return datetime.now()\n",
                "import time\n\n\ndef read():\n    return time.time()\n",
            )
        ):
            _write(tmp_path / f"probe{index}", SAMPLE_NAME, source)

        planted = clock_and_random_violations(tmp_path)

        assert len(planted) == 3, (
            "each spelling of a direct wall-clock read must be reported, got "
            f"{[(item.relpath, item.call) for item in planted]}"
        )

        violations = clock_and_random_violations(package)

        assert violations == [], (
            "a repository must read time from the injected Clock, never from the wall clock, got "
            f"{[(item.relpath, item.lineno, item.call) for item in violations]}"
        )


class TestTheDriverIsBehindTheRepository:
    """U10 — only the client adapter and the repository package touch the driver."""

    def test_only_the_boundary_packages_import_the_driver(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """A pipeline module that imports the driver has breached the port.

        Args:
            repo_root: The checkout under test.
            tmp_path: The planted tree.

        """
        _write(tmp_path, "openpic_worker/pipeline/leak.py", "from pymongo import ASCENDING\n")
        _write(tmp_path, "openpic_worker/contracts/leak.py", "import bson\n")
        _write(tmp_path, "openpic_worker/repositories/ok.py", "import pymongo\n")
        _write(tmp_path, "openpic_worker/adapters/mongo/ok.py", "from bson import ObjectId\n")

        planted = driver_imports_outside(tmp_path)

        assert [entry.split(" ", 1)[0] for entry in planted] == [
            "openpic_worker/contracts/leak.py:1",
            "openpic_worker/pipeline/leak.py:1",
        ], f"only the two out-of-boundary imports may be reported, got {planted}"

        boundary = boundary_importers(repo_root / "src")

        assert len(boundary) >= MINIMUM_MODULES, (
            "the client adapter and the repository package must be the modules that import the "
            f"driver, otherwise nothing is behind the port; found: {boundary}"
        )

        offenders = driver_imports_outside(repo_root / "src")

        assert offenders == [], (
            "the driver may be imported only by the client adapter and the repository package; "
            f"offenders: {offenders}"
        )


class TestTheClientIsConstructedOnce:
    """U1-ii — one client per process: one construction site, in the client adapter."""

    def test_the_client_is_constructed_in_one_module(self, repo_root: Path, tmp_path: Path) -> None:
        """A second construction site is a second connection pool nobody closes.

        Args:
            repo_root: The checkout under test.
            tmp_path: The planted tree.

        """
        _write(
            tmp_path,
            "openpic_worker/adapters/mongo/first.py",
            "from pymongo import AsyncMongoClient\n\nCLIENT = AsyncMongoClient('mongodb://a')\n",
        )
        _write(
            tmp_path,
            "openpic_worker/pipeline/second.py",
            "import pymongo\n\nOTHER = pymongo.AsyncMongoClient('mongodb://b')\n",
        )

        planted = client_construction_sites(tmp_path)

        assert [entry.split(":", 1)[0] for entry in planted] == [
            "openpic_worker/adapters/mongo/first.py",
            "openpic_worker/pipeline/second.py",
        ], f"both construction spellings must be reported, got {planted}"

        sites = client_construction_sites(repo_root / "src")

        assert len(sites) == 1, (
            f"exactly one {CLIENT_CONSTRUCTOR} construction may exist, so the process owns one "
            f"client and the shutdown closes it; found: {sites}"
        )
        assert sites[0].startswith(f"{CLIENT_MODULE}:"), (
            f"the one construction must live in {CLIENT_MODULE}, got {sites[0]}"
        )
