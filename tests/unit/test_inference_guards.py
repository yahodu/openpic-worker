"""U1 (static half) and U5 — no vendor SDK in the domain, no competing process.

Contract: `docs/CONVENTIONS.md` §7 ("Concurrency is one process per GPU, with bounded
async concurrency inside it. Do not spawn a subprocess per item to 'get parallelism'"),
§8 ("no blocking call on the loop — decode, inference and file I/O go through
``asyncio.to_thread`` or a dedicated single-thread executor") and §8's "no vendor
name in a domain field or a domain vocabulary". `docs/API Contract.md` §17.2 makes
the model set data, so the domain never needs a vendor import.

Every spec here runs its rule twice: over a **planted** module, which must be
reported, and over the **real tree**, which must be clean. One spec therefore proves
both that the rule bites and that the tree obeys it. Nothing here imports the
modules it polices — it reads the tree — so the rules are measured before the
inference package exists.

The two RED anchors are the coverage specs: the guard must scan a real module of
``openpic_worker/inference/`` before "the domain imports no vendor SDK" means
anything there.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import canonical_name, import_aliases
from fixtures.markers import layer_marker_for_path

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The vendor SDKs the real engine needs and the domain may never name.
VENDOR_MODULES = frozenset(
    {
        "onnxruntime",
        "insightface",
        "onnx",
        "torch",
        "torchvision",
        "tensorflow",
        "cv2",
        "mediapipe",
    }
)

#: The one package an adapter may import a vendor SDK from.
ADAPTER_PACKAGE = "openpic_worker/adapters/inference/"

#: The domain packages the guard must scan, each of which must hold a module.
DOMAIN_PACKAGES = ("openpic_worker/inference/", "openpic_worker/pipeline/")

#: The modules whose every call spawns competing work.
PROCESS_MODULES = frozenset({"multiprocessing", "subprocess"})

#: The executables a process or a thread pool is built with.
EXECUTOR_NAMES = frozenset({"ProcessPoolExecutor", "ThreadPoolExecutor"})

#: The scopes that may build a thread pool: the object that lives for the process,
#: and the module itself. Anything narrower is a pool per item.
ALLOWED_EXECUTOR_SCOPES = frozenset({None, "__init__"})

#: The module the real-engine cases live in, which the layer map marks ``gpu``.
GPU_MODULE = "tests/gpu/test_inference_onnx.py"

#: A module that spawns a subprocess, the shape a per-GPU helper takes.
PLANTED_SUBPROCESS = """\
import subprocess


def pick_device() -> str:
    return subprocess.run(["nvidia-smi"]).stdout
"""

#: A module that builds a thread pool inside a per-item function.
PLANTED_PER_ITEM_EXECUTOR = """\
from concurrent.futures import ThreadPoolExecutor


def detect(image: bytes) -> bytes:
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(len, image).result()
"""

#: A module that builds a process pool at all, whatever the scope.
PLANTED_PROCESS_POOL = """\
from concurrent.futures import ProcessPoolExecutor


class Runner:
    def __init__(self) -> None:
        self._pool = ProcessPoolExecutor()
"""

#: A module that imports the process module and never calls it.
PLANTED_PROCESS_IMPORT = """\
import multiprocessing


def nothing() -> None:
    return None
"""

#: The accepted shape: one executor, built once by the object that lives for the process.
ACCEPTED_ONE_EXECUTOR = """\
from concurrent.futures import ThreadPoolExecutor

_POOL = ThreadPoolExecutor(max_workers=1)


class Runner:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1)

    def detect(self, image: bytes) -> int:
        return self._pool.submit(len, image).result()
"""

#: The accepted shape: blocking work goes through the loop's own thread hop.
ACCEPTED_TO_THREAD = """\
import asyncio


async def detect(image: bytes) -> int:
    return await asyncio.to_thread(len, image)
"""

#: The vendor import an adapter is allowed to carry.
ACCEPTED_ADAPTER_VENDOR_IMPORT = """\
import onnxruntime


def session(path: str) -> object:
    return onnxruntime.InferenceSession(path)
"""


def _modules(root: Path) -> Iterator[tuple[str, Path]]:
    """Yield every module under a tree, with its root-relative path.

    Args:
        root: The tree to walk.

    Yields:
        The ``(relpath, path)`` pairs, sorted, so a failure message is stable.

    """
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path.relative_to(root).as_posix(), path


def _imports(module: ast.Module) -> Iterator[tuple[int, str]]:
    """Yield every imported module name with its 1-based line.

    Args:
        module: The parsed module.

    Yields:
        The line and the imported module name, in both import spellings.

    """
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node.lineno, node.module


def _module_scope_imports(module: ast.Module) -> Iterator[tuple[int, str]]:
    """Yield the imports a module performs at its own top level.

    An import inside a function runs when the function runs, so it cannot break the
    default collection; only a module-scope import can.

    Args:
        module: The parsed module.

    Yields:
        The line and the imported module name, for the module's own statement list.

    """
    for node in module.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node.lineno, node.module


def vendor_imports(root: Path) -> list[str]:
    """Report every vendor SDK import from a module that is not an adapter.

    Args:
        root: The ``src`` tree to scan.

    Returns:
        One ``<path>:<line> <module>`` entry per offending import, sorted.

    """
    offenders: list[str] = []
    for relpath, path in _modules(root):
        if relpath.startswith(ADAPTER_PACKAGE):
            continue
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        offenders.extend(
            f"{relpath}:{lineno} {name}"
            for lineno, name in _imports(module)
            if name.split(".")[0] in VENDOR_MODULES
        )
    return sorted(offenders)


def _calls(module: ast.Module) -> Iterator[tuple[int, str, str | None]]:
    """Yield every call with its line, canonical name and enclosing function name.

    Args:
        module: The parsed module.

    Yields:
        The line, the canonical dotted callee name and the name of the innermost
        enclosing function, or ``None`` at module scope.

    """
    aliases = import_aliases(module)
    pending: list[tuple[ast.AST, str | None]] = [(module, None)]
    while pending:
        node, scope = pending.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pending.append((child, child.name))
            elif isinstance(child, ast.Call):
                call = canonical_name(child.func, aliases)
                if call is not None:
                    yield child.lineno, call, scope
                pending.append((child, scope))
            else:
                pending.append((child, scope))


def competing_processes(root: Path) -> list[str]:
    """Report every subprocess, process pool or per-item executor under a tree.

    A ``ProcessPoolExecutor`` is refused wherever it is built: the deployment is one
    process per GPU. A ``ThreadPoolExecutor`` is refused anywhere but ``__init__``,
    because an executor built inside a per-item function is one pool per item.

    Args:
        root: The ``src`` tree to scan.

    Returns:
        One ``<path>:<line> <reason>`` entry per offence, sorted.

    """
    offenders: list[str] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, name in _imports(module):
            if name.split(".")[0] in PROCESS_MODULES:
                offenders.append(f"{relpath}:{lineno} imports {name}")
        for lineno, call, scope in _calls(module):
            last = call.rsplit(".", 1)[-1]
            if call.split(".")[0] in PROCESS_MODULES:
                offenders.append(f"{relpath}:{lineno} calls {call}")
            elif last == "ProcessPoolExecutor":
                offenders.append(f"{relpath}:{lineno} builds a competing process pool")
            elif last in EXECUTOR_NAMES and scope not in ALLOWED_EXECUTOR_SCOPES:
                offenders.append(
                    f"{relpath}:{lineno} builds a pool inside {scope or 'the module scope'}"
                )
    return sorted(offenders)


def _plant(directory: Path, name: str, source: str) -> Path:
    """Write one probed module under a directory, creating its parents.

    Args:
        directory: The scanned root.
        name: The module path relative to that root.
        source: The module source.

    Returns:
        The root the guard is asked to scan.

    """
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return directory


class TestTheVendorImportGuard:
    """U1 — the domain imports no vendor SDK, and an adapter may."""

    def test_a_vendor_import_in_a_domain_package_is_reported(self, tmp_path: Path) -> None:
        """The rule bites: a pipeline module importing ``onnxruntime`` is an offence."""
        root = _plant(tmp_path, "openpic_worker/pipeline/detect.py", ACCEPTED_ADAPTER_VENDOR_IMPORT)

        offenders = vendor_imports(root)

        assert offenders == ["openpic_worker/pipeline/detect.py:1 onnxruntime"], (
            f"a vendor import from a domain module must be reported, got {offenders}"
        )

    def test_a_vendor_import_from_an_adapter_is_accepted(self, tmp_path: Path) -> None:
        """The adapter package is where a vendor name belongs; it is not reported."""
        root = _plant(
            tmp_path, "openpic_worker/adapters/inference/onnx.py", ACCEPTED_ADAPTER_VENDOR_IMPORT
        )

        assert vendor_imports(root) == [], (
            "the inference adapter holds the one vendor import, so it must be accepted"
        )

    def test_the_guard_scans_a_module_of_every_domain_package(self, repo_root: Path) -> None:
        """An empty scan would pass every rule above vacuously."""
        scanned = [relpath for relpath, _path in _modules(repo_root / "src")]

        for package in DOMAIN_PACKAGES:
            assert any(relpath.startswith(package) for relpath in scanned), (
                f"the guard must scan a module of {package}, so the rule is measured "
                f"there; it scanned {sorted(scanned)[:5]}"
            )

    def test_no_domain_module_imports_a_vendor_sdk(self, repo_root: Path) -> None:
        """The shipped tree obeys the rule the planted case proves."""
        assert vendor_imports(repo_root / "src") == [], (
            "no module outside openpic_worker/adapters/inference/ may import a vendor SDK "
            "(conventions §8)"
        )


class TestTheCompetingProcessGuard:
    """U5 — no competing process is spawned per GPU, and none per item."""

    def test_a_subprocess_call_is_reported(self, tmp_path: Path) -> None:
        """A per-GPU helper shelling out is the shape the rule forbids."""
        root = _plant(tmp_path, "openpic_worker/runtime/gpu.py", PLANTED_SUBPROCESS)

        offenders = competing_processes(root)

        assert offenders, "a subprocess call in src/ must be reported"
        assert any("subprocess" in offender for offender in offenders), (
            f"the offence must name the subprocess call, got {offenders}"
        )

    def test_a_process_import_is_reported_even_when_it_is_never_called(
        self, tmp_path: Path
    ) -> None:
        """An unused import is the same decision, one refactor away from being used."""
        root = _plant(tmp_path, "openpic_worker/runtime/pool.py", PLANTED_PROCESS_IMPORT)

        offenders = competing_processes(root)

        assert offenders, "importing multiprocessing in src/ must be reported"

    def test_a_per_item_executor_is_reported(self, tmp_path: Path) -> None:
        """An executor built inside a per-item function is one pool per item."""
        root = _plant(tmp_path, "openpic_worker/inference/per_item.py", PLANTED_PER_ITEM_EXECUTOR)

        offenders = competing_processes(root)

        expected = ["openpic_worker/inference/per_item.py:5 builds a pool inside detect"]
        assert offenders == expected, (
            f"an executor built inside a per-item function must be reported, got {offenders}"
        )

    def test_a_process_pool_is_reported_even_in_a_constructor(self, tmp_path: Path) -> None:
        """The deployment is one process per GPU; a pool competes with it."""
        root = _plant(tmp_path, "openpic_worker/inference/pool.py", PLANTED_PROCESS_POOL)

        offenders = competing_processes(root)

        assert any("process pool" in offender for offender in offenders), (
            f"a ProcessPoolExecutor must be reported wherever it is built, got {offenders}"
        )

    def test_one_executor_built_by_the_process_is_accepted(self, tmp_path: Path) -> None:
        """The documented alternative to a blocking call is one dedicated executor."""
        root = _plant(tmp_path, "openpic_worker/inference/threaded.py", ACCEPTED_ONE_EXECUTOR)

        assert competing_processes(root) == [], (
            "one executor built at module scope or in __init__ is the documented shape"
        )

    def test_a_thread_hop_through_the_loop_is_accepted(self, tmp_path: Path) -> None:
        """``asyncio.to_thread`` is the other documented shape, and is never reported."""
        root = _plant(tmp_path, "openpic_worker/inference/hopped.py", ACCEPTED_TO_THREAD)

        assert competing_processes(root) == [], (
            "blocking work through asyncio.to_thread must be accepted"
        )

    def test_no_shipped_module_spawns_a_competing_process(self, repo_root: Path) -> None:
        """The shipped tree obeys the rule the planted cases prove."""
        assert competing_processes(repo_root / "src") == [], (
            "no module in src/ may spawn a subprocess, a process pool, or a pool "
            "inside a per-item function (conventions §7, §8)"
        )


class TestTheGpuLayerBoundary:
    """G1 — the real-engine cases live in the gpu layer, off the default run."""

    def test_the_real_engine_cases_live_in_the_gpu_layer(self, repo_root: Path) -> None:
        """The layer is the marker, so the real engine can never join the unit suite."""
        module = repo_root / GPU_MODULE

        assert module.is_file(), (
            f"the real-engine specs belong in {GPU_MODULE}, which the layer mapping "
            "marks gpu; conventions §3 keeps a GPU off pull_request"
        )
        assert layer_marker_for_path(GPU_MODULE) == "gpu", (
            f"{GPU_MODULE} must map to the gpu marker, got {layer_marker_for_path(GPU_MODULE)!r}"
        )

    def test_the_gpu_module_imports_no_vendor_sdk_at_module_scope(self, repo_root: Path) -> None:
        """The default run imports this module while collecting it, deselected or not."""
        module = ast.parse((repo_root / GPU_MODULE).read_text(encoding="utf-8"))

        offenders = [
            f"{lineno} {name}"
            for lineno, name in _module_scope_imports(module)
            if name.split(".")[0] in VENDOR_MODULES
        ]

        assert offenders == [], (
            "the gpu module must reach a vendor SDK inside a fixture, so a host "
            f"without the backend can still collect the default run; got {offenders}"
        )
