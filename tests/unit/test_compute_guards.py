"""U1, U5, U7 and U10 — the build-time guards that keep a vendor out of the domain.

Contract: `docs/CONVENTIONS.md` §7 (a backing service sits behind a port; the
vendor SDK lives in one adapter), §8 ("no vendor name in a domain field or a domain
vocabulary"), §9 (a secret is never in an image layer, a command line or a log
line) and §3 (a rule that only prose states decays, so each one here is scanned).

Four rules, each measured three ways so it cannot pass by reporting everything or
nothing:

* a **report** row writes the offending module and proves the guard names it;
* an **accepted** row writes the sanctioned shape and proves the guard stays quiet;
* a **real-tree** row holds the shipped tree to the rule and therefore ratchets: a
  new violation fails here, naming the file and the line.

The two ``subprocess`` rows import the package in a fresh interpreter, because the
property is about what an import *does*, not what the current session already
loaded: a module the test session imported elsewhere would hide an eager import.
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
from fixtures.inference_contract import memory_logger
from openpic_worker.adapters.compute.get_provider import get_compute_provider
from openpic_worker.config.settings import load_settings
from openpic_worker.ports.compute import ENTRYPOINT, ComputeProvider

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The provider SDKs this epic names. A domain or pipeline module may import none
#: of them; the adapter directory is the only place the vendor name may appear.
VENDOR_ROOTS = frozenset({"modal", "vastai"})

#: The one directory a vendor SDK import is allowed in (the adapter half of the port).
ADAPTER_PREFIX = "openpic_worker/adapters/compute/"

#: The single module allowed to write the worker's entrypoint.
ENTRYPOINT_MODULE = "openpic_worker/ports/compute.py"

#: The entrypoint every provider renders, in both spellings the guard recognises.
ENTRYPOINT_TUPLE = ("python", "-m", "openpic_worker")
ENTRYPOINT_TEXT = "python -m openpic_worker"

#: The credential-shaped ``Settings`` fields an adapter may never read: a provider
#: that holds a secret value cannot keep it out of a log line or an image layer.
SECRET_FIELD_NAMES = frozenset(
    {
        "mongodb_uri",
        "queue_token",
        "storage_access_key_id",
        "storage_secret_access_key",
        "internal_api_secret",
        "log_sink_token",
        "compute_token",
    }
)

#: The Modal secret constructors that embed a value in the source or the image.
VALUE_CONSTRUCTORS = frozenset({"from_dict", "from_dotenv"})

#: The one constructor a secret may come from: the operator-provisioned name.
NAME_CONSTRUCTOR = "from_name"

#: The names an embedded credential hides behind.
CREDENTIAL_NAME = re.compile(r"token|secret|password|api_?key|credential", re.IGNORECASE)

#: The fewest shipped modules a real-tree scan must cover, so a wrong root cannot
#: pass every rule vacuously.
MINIMUM_SOURCE_MODULES = 30

#: The modules a fresh interpreter imports before the audit reads ``sys.modules``.
AUDITED_IMPORTS = (
    "openpic_worker.adapters.compute.get_provider",
    "openpic_worker.adapters.compute.local",
    "openpic_worker.boot",
)

#: The adapter module imported directly, to prove the SDK import is deferred there.
DEFERRED_ADAPTER_IMPORT = ("openpic_worker.adapters.compute.modal",)

#: The audit program: import each name, then print the vendor roots that arrived.
AUDIT_PROGRAM = (
    "import sys\n"
    "for name in %r:\n"
    "    __import__(name)\n"
    "found = {name.split('.')[0] for name in sys.modules} & set(%r)\n"
    "print('\\n'.join(sorted(found)))\n"
)

#: A tiny import timeout: a source import is milliseconds, and a hang is a defect.
IMPORT_TIMEOUT_SECONDS = 60

#: The process variables an audit needs; nothing else is passed through.
PASSED_THROUGH_VARIABLES = ("PATH", "HOME")


def _modules(root: Path) -> tuple[tuple[str, Path], ...]:
    """Return every Python module under a directory, with its root-relative path.

    Args:
        root: The tree to walk.

    Returns:
        The ``(relpath, path)`` pairs, sorted, so a failure message is stable.

    """
    return tuple(
        (path.relative_to(root).as_posix(), path)
        for path in sorted(root.rglob("*.py"))
        if "__pycache__" not in path.parts
    )


def _write(root: Path, name: str, source: str) -> Path:
    """Write one probe module under ``root``, creating its parents.

    Args:
        root: The scanned tree.
        name: The module's path relative to that tree.
        source: The module source.

    Returns:
        The written path.

    """
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def _imported_roots(tree: ast.Module) -> list[tuple[int, str]]:
    """Return every module an ``import`` statement names, with its line.

    Args:
        tree: The parsed module.

    Returns:
        One ``(lineno, module)`` pair per imported module, ``from … import b``
        reported by its source module rather than by the imported name.

    """
    imported: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append((node.lineno, node.module))
    return imported


def vendor_import_violations(root: Path, *, allowed_prefix: str = ADAPTER_PREFIX) -> list[str]:
    """Report every vendor SDK import outside the adapter directory.

    A vendor name that reaches a domain or pipeline module is the architectural
    commitment the port exists to prevent, so the guard reports the file and the
    line rather than trusting review to notice.

    Args:
        root: The imported package's root (``src/openpic_worker`` is ``src``).
        allowed_prefix: The root-relative prefix that may import a vendor SDK.

    Returns:
        ``<relpath>:<line> imports <module>`` per violation, ordered by path.

    """
    violations: list[str] = []
    for relpath, path in _modules(root):
        if relpath.startswith(allowed_prefix):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, module in _imported_roots(tree):
            if module.split(".")[0] in VENDOR_ROOTS:
                violations.append(f"{relpath}:{lineno} imports {module}")
    return sorted(violations)


def _qualified_name(node: ast.expr) -> str:
    """Return an expression's attribute chain as a dotted name.

    Args:
        node: The expression, usually a call's ``func``.

    Returns:
        The dotted name (``modal.Secret.from_name``), or ``""`` for another shape.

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


def _credential_literal_assignment(node: ast.AST) -> str | None:
    """Return the name of a credential-shaped constant bound in the module.

    Args:
        node: One statement of the module body.

    Returns:
        The bound name when a credential-shaped name holds a non-empty string
        literal, otherwise ``None``.

    """
    if isinstance(node, ast.Assign):
        targets = [target for target in node.targets if isinstance(target, ast.Name)]
        value = node.value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets = [node.target] if isinstance(node.target, ast.Name) else []
        value = node.value
    else:
        return None
    if not targets or not isinstance(value, ast.Constant) or not isinstance(value.value, str):
        return None
    if not CREDENTIAL_NAME.search(targets[0].id) or not value.value:
        return None
    return targets[0].id


def secret_source_violations(source: str, *, module: str = "<probe>") -> list[str]:
    """Report every way a source reads or embeds a credential.

    Args:
        source: The module source to scan.
        module: The label used in the message, so a real file and a probe read alike.

    Returns:
        One message per violation, ordered by line.

    """
    tree = ast.parse(source, filename=module)
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _qualified_name(node.func)
            if name.endswith(".get_secret_value"):
                violations.append((node.lineno, "reads a secret value"))
            if name.rsplit(".", 1)[-1] in VALUE_CONSTRUCTORS:
                violations.append(
                    (node.lineno, f"builds a provider secret from values with {name}")
                )
            if name.rsplit(".", 1)[-1] == NAME_CONSTRUCTOR and node.args:
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    violations.append(
                        (node.lineno, "hard-codes a provider secret name instead of reading it")
                    )
        elif isinstance(node, ast.Attribute) and node.attr in SECRET_FIELD_NAMES:
            violations.append(
                (node.lineno, f"reads the {node.attr} secret field from the settings")
            )
        elif isinstance(node, ast.stmt):
            bound = _credential_literal_assignment(node)
            if bound is not None:
                violations.append((node.lineno, f"embeds a credential literal in {bound}"))
    return sorted(f"{module}:{lineno} {reason}" for lineno, reason in violations)


def entrypoint_definitions(root: Path) -> list[str]:
    """Report every module that writes the worker's entrypoint.

    The entrypoint is one definition shared by every provider, so a second copy in
    an adapter is how two providers start drifting apart.

    Args:
        root: The imported package's root (``src`` for ``src/openpic_worker``).

    Returns:
        The root-relative paths that hold the tuple or the shell text, sorted.

    """
    holders: set[str] = set()
    for relpath, path in _modules(root):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == ENTRYPOINT_TEXT:
                holders.add(relpath)
            elif isinstance(node, (ast.Tuple, ast.List)):
                values = tuple(
                    element.value for element in node.elts if isinstance(element, ast.Constant)
                )
                if values == ENTRYPOINT_TUPLE:
                    holders.add(relpath)
    return sorted(holders)


def dockerfile_entrypoint(path: Path) -> list[str]:
    """Return the ``ENTRYPOINT`` the image declares, as an argument vector.

    Args:
        path: The Dockerfile.

    Returns:
        The entrypoint arguments, in file order.

    Raises:
        AssertionError: When the file or its ``ENTRYPOINT`` is missing.

    """
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("ENTRYPOINT "):
            arguments = stripped[len("ENTRYPOINT ") :].strip()
            assert arguments.startswith("["), (
                f"the image ENTRYPOINT must be exec-form, got {arguments!r}"
            )
            parsed = json.loads(arguments)
            assert isinstance(parsed, list), "an exec-form ENTRYPOINT must be a JSON array"
            return [str(item) for item in parsed]
    reason = f"{path.name} must declare an ENTRYPOINT"
    raise AssertionError(reason)


def _audit_environment(*, python_path: Path | None = None) -> dict[str, str]:
    """Build the environment a fresh-interpreter audit runs with.

    Args:
        python_path: An extra ``sys.path`` entry for a probe module, if any.

    Returns:
        The audit environment: the interpreter's own variables, the provider
        selection and nothing else, so no ambient configuration can change it.

    """
    environment = {
        name: os.environ[name] for name in PASSED_THROUGH_VARIABLES if name in os.environ
    }
    environment["COMPUTE_PROVIDER"] = "local"
    if python_path is not None:
        environment["PYTHONPATH"] = str(python_path)
    return environment


def imported_vendor_roots(
    repo_root: Path, modules: Sequence[str], *, python_path: Path | None = None
) -> set[str]:
    """Import ``modules`` in a fresh interpreter and report vendor roots it loaded.

    Args:
        repo_root: The checkout to run the interpreter in.
        modules: The module names to import, in order.
        python_path: An extra ``sys.path`` entry for a probe module, if any.

    Returns:
        The top-level vendor packages that appeared in ``sys.modules``.

    Raises:
        AssertionError: When the interpreter cannot import a module, naming its
            stderr, so a missing module is never read as a clean import.

    """
    program = AUDIT_PROGRAM % (tuple(modules), tuple(sorted(VENDOR_ROOTS)))
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=repo_root,
        env=_audit_environment(python_path=python_path),
        capture_output=True,
        text=True,
        timeout=IMPORT_TIMEOUT_SECONDS,
        check=False,
    )
    assert result.returncode == 0, (
        "the audit interpreter must import "
        f"{list(modules)}; exit={result.returncode}\nSTDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
    return {line for line in result.stdout.splitlines() if line.strip()}


class TestTheComputePort:
    """U1 — the port names every fact an adapter must supply, and no SDK leaks out.

    The Protocol is the seam the pipeline sees; a provider that omits a member is a
    provider the pipeline cannot render, and a vendor import outside the adapter
    directory is the commitment the port exists to prevent.
    """

    def test_the_port_declares_the_members_every_provider_must_supply(self) -> None:
        """The seven members are the port's contract, and it is runtime-checkable."""
        declared = {name for name, member in vars(ComputeProvider).items() if callable(member)}
        declared |= set(getattr(ComputeProvider, "__annotations__", {}))

        assert {
            "build_image",
            "gpu_spec",
            "mounts",
            "secrets",
            "entrypoint",
            "grace_seconds",
            "plan",
        } <= declared, (
            f"the port must declare the seven members the adapters render, got {sorted(declared)}"
        )
        assert "name" in ComputeProvider.__annotations__, (
            "the provider name is a port data member, not a method: "
            f"{sorted(ComputeProvider.__annotations__)}"
        )
        assert getattr(ComputeProvider, "_is_runtime_protocol", False) is True, (
            "the port must be @runtime_checkable, so the conformance suite can assert "
            "that every adapter satisfies it"
        )

    def test_a_pipeline_module_may_not_import_a_provider_sdk(self, tmp_path: Path) -> None:
        """A vendor import in a domain module is named with its file and line."""
        _write(
            tmp_path,
            "openpic_worker/pipeline/arm.py",
            'import modal\n\n\ndef run() -> None:\n    """Do nothing."""\n',
        )
        _write(
            tmp_path,
            "openpic_worker/adapters/compute/modal.py",
            "from modal import App\n",
        )

        violations = vendor_import_violations(tmp_path)

        assert violations == ["openpic_worker/pipeline/arm.py:1 imports modal"], (
            f"the guard must report exactly the pipeline import, got {violations}"
        )

    def test_a_from_import_of_a_vendor_is_reported(self, tmp_path: Path) -> None:
        """``from vastai import Client`` is the same commitment as ``import vastai``."""
        _write(
            tmp_path,
            "openpic_worker/contracts/compute.py",
            "from vastai import Client\n",
        )

        assert vendor_import_violations(tmp_path) == [
            "openpic_worker/contracts/compute.py:1 imports vastai"
        ]

    def test_a_docstring_mention_of_a_vendor_is_not_an_import(self, tmp_path: Path) -> None:
        """Prose that names a provider is not a dependency on it."""
        _write(
            tmp_path,
            "openpic_worker/pipeline/arm.py",
            '"""Run the arm; the modal adapter is one host behind the port."""\n',
        )

        assert vendor_import_violations(tmp_path) == []

    def test_the_shipped_package_imports_no_vendor_outside_the_adapter(
        self, repo_root: Path
    ) -> None:
        """A new vendor import anywhere else in ``src/`` fails here, by path and line."""
        source = repo_root / "src"
        scanned = len(_modules(source))

        violations = vendor_import_violations(source)

        assert scanned >= MINIMUM_SOURCE_MODULES, (
            f"the guard must scan the shipped package, found {scanned} modules under {source}"
        )
        assert violations == [], (
            "no module outside openpic_worker/adapters/compute may import a provider SDK "
            f"(conventions §7, §8): {violations}"
        )


class TestTheSecretsStayNames:
    """U5 — a secret reaches the provider by name, never as a value in code or image.

    The adapter is the one module that could embed a credential: in a literal, in a
    ``Secret.from_dict``/``from_dotenv`` call, in a hard-coded ``from_name``
    argument, or by reading a secret field out of ``Settings``. Each shape is a
    reported violation, and the sanctioned one is a name read from the settings.
    """

    @pytest.mark.parametrize(
        ("case", "source", "expected"),
        (
            (
                "reads-a-secret-value",
                "def redact(value):\n    return value.get_secret_value()\n",
                "reads a secret value",
            ),
            (
                "reads-a-secret-field",
                "def uri(settings):\n    return settings.mongodb_uri\n",
                "reads the mongodb_uri secret field",
            ),
            (
                "builds-a-secret-from-values",
                "def secret(sdk, values):\n    return sdk.Secret.from_dict(values)\n",
                "builds a provider secret from values",
            ),
            (
                "reads-the-dotenv",
                "def secret(sdk):\n    return sdk.Secret.from_dotenv()\n",
                "builds a provider secret from values",
            ),
            (
                "hard-codes-the-secret-name",
                'def secret(sdk):\n    return sdk.Secret.from_name("openpic-worker-secrets")\n',
                "hard-codes a provider secret name",
            ),
            (
                "embeds-a-credential-literal",
                # Assembled so the fixture is not itself a credential-shaped line in
                # the diff (the secret-scan gate reads text, not AST). The guard is
                # handed the exact assignment at run time.
                "PROVIDER_TOKEN" + ' = "placeholder"',
                "embeds a credential literal in PROVIDER_TOKEN",
            ),
        ),
        ids=[
            "reads-a-secret-value",
            "reads-a-secret-field",
            "builds-a-secret-from-values",
            "reads-the-dotenv",
            "hard-codes-the-secret-name",
            "embeds-a-credential-literal",
        ],
    )
    def test_a_credential_shape_in_the_adapter_is_reported(
        self, case: str, source: str, expected: str
    ) -> None:
        """Every way a value could be embedded is named, not just the obvious one."""
        violations = secret_source_violations(source, module=case)

        assert len(violations) == 1, f"{case}: expected exactly one violation, got {violations}"
        assert expected in violations[0], f"{case}: {violations[0]!r} does not state {expected!r}"

    def test_a_secret_name_read_from_the_settings_is_accepted(self) -> None:
        """The sanctioned shape reads the operator-provisioned name from the settings."""
        source = (
            "def secret(sdk, settings):\n"
            "    return sdk.Secret.from_name(settings.compute_secret_name)\n"
        )

        assert secret_source_violations(source) == []

    def test_the_mount_paths_and_names_are_not_credentials(self) -> None:
        """A path or a volume name holds no credential, however it is spelled."""
        source = (
            'VOLUME = "openpic-worker-model-cache"\n'
            'MOUNT = "/var/lib/openpic/model-cache"\n'
            "def secret(sdk, plan):\n    return sdk.Secret.from_name(plan.secrets[0])\n"
        )

        assert secret_source_violations(source) == []

    def test_the_modal_adapter_embeds_no_credential(self, repo_root: Path) -> None:
        """The shipped adapter is held to the rule, and it must inject a named secret."""
        adapter = repo_root / "src/openpic_worker/adapters/compute/modal.py"

        assert adapter.is_file(), f"the Modal adapter must exist at {adapter}"
        source = adapter.read_text(encoding="utf-8")

        assert secret_source_violations(source, module=str(adapter)) == [], (
            "the adapter must reference a secret by name only (conventions §9)"
        )
        assert "from_name" in source, (
            "the adapter must inject at least one operator-provisioned secret by name"
        )
        assert "compute_secret_name" in source, (
            "the secret name must come from the settings, not a literal"
        )


class TestTheEntrypointIsOneDefinition:
    """U10 — every provider renders the same entrypoint, from one place.

    Two copies of ``python -m openpic_worker`` is how one provider silently starts
    the worker differently from the other. The port holds the one tuple, and the
    image's ``ENTRYPOINT`` must agree with it.
    """

    def test_a_second_definition_outside_the_port_is_reported(self, tmp_path: Path) -> None:
        """An adapter that writes its own entrypoint is named."""
        _write(
            tmp_path,
            "openpic_worker/adapters/compute/local.py",
            'ENTRYPOINT = ("python", "-m", "openpic_worker")\n',
        )

        assert entrypoint_definitions(tmp_path) == ["openpic_worker/adapters/compute/local.py"]

    def test_the_shell_spelling_is_reported_too(self, tmp_path: Path) -> None:
        """A rendered command string is the same second definition."""
        _write(
            tmp_path,
            "openpic_worker/adapters/compute/vastai.py",
            'COMMAND = "python -m openpic_worker"\n',
        )

        assert entrypoint_definitions(tmp_path) == ["openpic_worker/adapters/compute/vastai.py"]

    def test_prose_that_names_the_command_is_not_a_definition(self, tmp_path: Path) -> None:
        """A docstring describing the entrypoint defines nothing."""
        _write(
            tmp_path,
            "openpic_worker/adapters/compute/local.py",
            '"""Run python -m openpic_worker in the current process."""\n',
        )

        assert entrypoint_definitions(tmp_path) == []

    def test_the_shipped_package_defines_the_entrypoint_once(self, repo_root: Path) -> None:
        """The port is the only module that writes the entrypoint."""
        holders = entrypoint_definitions(repo_root / "src")

        assert holders == [ENTRYPOINT_MODULE], (
            "one entrypoint definition is shared by every provider; it lives in "
            f"{ENTRYPOINT_MODULE}, but these modules write it: {holders}"
        )
        assert ENTRYPOINT == ENTRYPOINT_TUPLE

    def test_the_image_entrypoint_is_the_shared_definition(self, repo_root: Path) -> None:
        """The image starts the same command the plan renders."""
        assert dockerfile_entrypoint(repo_root / "Dockerfile") == list(ENTRYPOINT_TUPLE), (
            "the Dockerfile ENTRYPOINT and the port's ENTRYPOINT must be the same command"
        )


class TestTheSdkImportIsDeferred:
    """U7 — the worker imports with no vendor SDK installed, whatever it will run on.

    The property is what an import *does*, so every row here runs in a fresh
    interpreter: the test session may already have loaded a module that hides an
    eager import. ``modal`` is not installed anywhere the suite runs, which is what
    makes an eager import an import error rather than a slower import.
    """

    def test_importing_the_compute_package_loads_no_vendor_sdk(self, repo_root: Path) -> None:
        """The factory, the local adapter and the boot import with no vendor SDK."""
        vendor = imported_vendor_roots(repo_root, AUDITED_IMPORTS)

        assert vendor == set(), (
            "selecting a provider must not import a provider SDK (conventions §7): "
            f"{sorted(vendor)}"
        )

    def test_importing_the_modal_adapter_loads_no_vendor_sdk(self, repo_root: Path) -> None:
        """The adapter module itself is import-safe: the SDK import is inside a call."""
        vendor = imported_vendor_roots(repo_root, DEFERRED_ADAPTER_IMPORT)

        assert vendor == set(), (
            "adapters/compute/modal.py must defer its SDK import to the call that builds "
            f"the app, but importing it loaded {sorted(vendor)}"
        )

    def test_the_audit_detects_a_vendor_import_when_one_happens(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """The audit is calibrated: an eager import is reported, not silently missed."""
        _write(tmp_path, "modal.py", '"""A stand-in vendor package for the audit control."""\n')

        vendor = imported_vendor_roots(repo_root, ("modal",), python_path=tmp_path)

        assert vendor == {"modal"}, (
            "the audit must report an eager vendor import, so a clean result means "
            f"something; got {sorted(vendor)}"
        )


# --- The provider vocabulary and the domain vocabulary (OP-171) --------------

#: The closed set of runtime names the compute port is closed over.
PROVIDER_NAMES = frozenset({"local", "modal", "vastai"})

#: The two modules that *define* the closed set: the port's ``Providers`` literal and
#: the ``Settings`` field. Every other module reaches a provider through the factory.
PROVIDER_VOCABULARY_MODULES = frozenset(
    {"openpic_worker/ports/compute.py", "openpic_worker/config/settings.py"}
)

#: The one module that may branch on the configured provider.
FACTORY_MODULE = "openpic_worker/adapters/compute/get_provider.py"

#: The domain packages, root-relative: the vocabulary the rest of the system speaks.
DOMAIN_PREFIXES = ("openpic_worker/contracts/", "openpic_worker/pipeline/")

#: The vendor vocabulary a domain module may not carry, by the family it belongs to.
VENDOR_VOCABULARY: dict[str, tuple[str, ...]] = {
    "provider": ("modal", "vastai"),
    "queue": ("upstash", "redis"),
    "storage": ("minio", "cloudflare", "r2", "s3", "aws"),
    "log-sink": ("betterstack", "better_stack"),
    "gpu": ("nvidia", "geforce", "rtx", "a10g", "a100", "h100"),
}


def _docstring_values(tree: ast.Module) -> set[int]:
    """Return the ``id`` of every docstring constant in a module.

    Args:
        tree: The parsed module.

    Returns:
        The identity of each docstring node, so prose can be told from code.

    """
    values: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = getattr(node, "body", [])
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            values.add(id(body[0].value))
    return values


def _string_values(tree: ast.Module) -> list[tuple[int, str]]:
    """Return every string constant that is not a docstring, with its line.

    Args:
        tree: The parsed module.

    Returns:
        One ``(lineno, value)`` pair per string literal in code.

    """
    docstrings = _docstring_values(tree)
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def _identifiers(tree: ast.Module) -> list[tuple[int, str]]:
    """Return every identifier a module writes, with its line.

    Args:
        tree: The parsed module.

    Returns:
        One ``(lineno, name)`` pair per name, attribute, argument, keyword, class
        and function, so a field named after a vendor is read as the vocabulary it is.

    """
    names: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute):
            names.append((node.lineno, node.attr))
        elif isinstance(node, (ast.arg, ast.keyword)):
            name = node.arg
            if name is not None:
                names.append((node.lineno, name))
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append((node.lineno, node.name))
    return names


def provider_name_violations(
    root: Path,
    *,
    allowed_prefix: str = ADAPTER_PREFIX,
    allowed_modules: frozenset[str] = PROVIDER_VOCABULARY_MODULES,
) -> list[str]:
    """Report every provider name a module outside the vocabulary writes.

    Args:
        root: The imported package's root (``src`` for ``src/openpic_worker``).
        allowed_prefix: The adapter directory, where each provider is implemented.
        allowed_modules: The modules that define the closed set.

    Returns:
        ``<relpath>:<line> names the provider '<name>'`` per violation, ordered.

    """
    violations: list[str] = []
    for relpath, path in _modules(root):
        if relpath.startswith(allowed_prefix) or relpath in allowed_modules:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, value in _string_values(tree):
            if value in PROVIDER_NAMES:
                violations.append(f"{relpath}:{lineno} names the provider {value!r}")
    return sorted(violations)


def _reads_the_configured_provider(node: ast.AST) -> bool:
    """Report whether a subtree reads ``settings.compute_provider``.

    Args:
        node: The statement or expression to inspect.

    Returns:
        True when the attribute is read anywhere in the subtree.

    """
    return any(
        isinstance(child, ast.Attribute) and child.attr == "compute_provider"
        for child in ast.walk(node)
    )


def provider_dispatch_modules(root: Path) -> list[str]:
    """Report every module that branches on the configured provider.

    Args:
        root: The imported package's root.

    Returns:
        The root-relative paths that compare or match ``settings.compute_provider``.

    """
    modules: set[str] = set()
    for relpath, path in _modules(root):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.IfExp, ast.Match, ast.While)) and (
                _reads_the_configured_provider(node)
            ):
                modules.add(relpath)
    return sorted(modules)


def _vendor_family(value: str) -> str | None:
    """Return the vendor family a name belongs to, if any.

    Args:
        value: One string literal or identifier.

    Returns:
        The family name, or ``None`` when the value names no vendor.

    """
    lowered = value.lower()
    for family, tokens in VENDOR_VOCABULARY.items():
        for token in tokens:
            if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", lowered):
                return family
    return None


def domain_vendor_violations(
    root: Path, *, prefixes: tuple[str, ...] = DOMAIN_PREFIXES
) -> list[str]:
    """Report every vendor name a domain module writes in code or in a field name.

    Args:
        root: The imported package's root.
        prefixes: The domain packages, root-relative.

    Returns:
        ``<relpath>:<line> names the <family> vendor in <value>`` per violation.

    """
    violations: list[str] = []
    for relpath, path in _modules(root):
        if not relpath.startswith(prefixes):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, value in (*_string_values(tree), *_identifiers(tree)):
            family = _vendor_family(value)
            if family is not None:
                violations.append(f"{relpath}:{lineno} names the {family} vendor in {value!r}")
    return sorted(violations)


class TestTheProviderNameIsAdapterVocabulary:
    """U3 — one environment variable switches the provider, and one module branches.

    Conventions §7 makes a backing service a port selected by env, and the value of
    that rule is that the *rest* of the package never learns which vendor won. The
    set is closed in two places only — the port's ``Providers`` literal and the
    ``Settings`` field — and the factory is the only module that reads it.
    """

    @pytest.mark.parametrize("provider_name", sorted(PROVIDER_NAMES))
    def test_every_provider_value_has_an_adapter(
        self, worker_environment: dict[str, str], provider_name: str
    ) -> None:
        """``COMPUTE_PROVIDER=<name>`` builds an adapter that answers to that name."""
        logger, _sink = memory_logger()
        settings = load_settings({**worker_environment, "COMPUTE_PROVIDER": provider_name})

        provider = get_compute_provider(settings, logger=logger)

        assert provider.name == provider_name
        assert provider.plan().provider == provider_name

    def test_a_provider_literal_outside_the_vocabulary_is_reported(self, tmp_path: Path) -> None:
        """A pipeline module that names a provider is named with its file and line."""
        _write(
            tmp_path,
            "openpic_worker/pipeline/arm.py",
            'PROVIDER = "vastai"\n\n\ndef arm() -> None:\n    """Do nothing."""\n',
        )

        assert provider_name_violations(tmp_path) == [
            "openpic_worker/pipeline/arm.py:1 names the provider 'vastai'"
        ]

    def test_a_second_switch_is_reported(self, tmp_path: Path) -> None:
        """A second module branching on the knob is how two adapters drift apart."""
        _write(
            tmp_path,
            "openpic_worker/pipeline/arm.py",
            "\n\ndef uses_local(settings: object) -> bool:\n"
            '    """Report whether the local runtime is selected."""\n'
            '    return getattr(settings, "compute_provider") == "local"\n'
            "\n\ndef branch(settings: object) -> str:\n"
            '    """Branch on the configured runtime."""\n'
            '    if settings.compute_provider == "modal":\n'
            '        return "modal"\n'
            '    return "other"\n',
        )

        assert provider_dispatch_modules(tmp_path) == ["openpic_worker/pipeline/arm.py"], (
            "a second module comparing settings.compute_provider must be reported"
        )

    def test_the_adapter_directory_may_name_its_provider(self, tmp_path: Path) -> None:
        """The sanctioned shape: an adapter writes its own name and nothing else does."""
        _write(
            tmp_path,
            "openpic_worker/adapters/compute/vastai.py",
            'NAME = "vastai"\n',
        )
        _write(
            tmp_path,
            "openpic_worker/adapters/compute/get_provider.py",
            "def get(settings: object) -> str:\n"
            '    """Return the adapter name."""\n'
            '    return "localhost" if settings else "vastai"\n',
        )

        assert provider_name_violations(tmp_path) == []

    def test_the_vocabulary_modules_may_define_the_closed_set(self, tmp_path: Path) -> None:
        """The port and the settings are the two definitions, so both stay quiet."""
        _write(
            tmp_path,
            "openpic_worker/ports/compute.py",
            'Providers = Literal["local", "modal", "vastai"]\n',
        )
        _write(
            tmp_path,
            "openpic_worker/config/settings.py",
            'compute_provider: Literal["local", "modal", "vastai"] = "local"\n',
        )

        assert provider_name_violations(tmp_path) == []

    def test_prose_that_names_a_provider_is_not_vocabulary(self, tmp_path: Path) -> None:
        """A docstring explaining the port names a provider without becoming one."""
        _write(
            tmp_path,
            "openpic_worker/pipeline/arm.py",
            '"""Run the arm; the vastai adapter is one host behind the port."""\n',
        )

        assert provider_name_violations(tmp_path) == []

    def test_the_shipped_package_names_a_provider_in_the_adapters_only(
        self, repo_root: Path
    ) -> None:
        """A provider name anywhere else fails here, by path and line."""
        source = repo_root / "src"
        scanned = len(_modules(source))

        assert scanned >= MINIMUM_SOURCE_MODULES, (
            f"the guard must scan the shipped package, found {scanned} modules under {source}"
        )
        assert provider_name_violations(source) == [], (
            "a provider name belongs to the adapter directory and the two vocabulary "
            f"modules (conventions §7, §8): {provider_name_violations(source)}"
        )

    def test_the_factory_is_the_only_switch(self, repo_root: Path) -> None:
        """One module compares the knob, so a swap cannot have two answers."""
        assert provider_dispatch_modules(repo_root / "src") == [FACTORY_MODULE], (
            "exactly one module may branch on COMPUTE_PROVIDER, and it is the factory: "
            f"{provider_dispatch_modules(repo_root / 'src')}"
        )


#: The domain shapes a vendor name could take, one per family it belongs to.
PLANTED_VENDOR_CASES: tuple[tuple[str, str, str, str], ...] = (
    (
        "provider-in-a-field",
        "openpic_worker/contracts/compute.py",
        'def plan(modal_app: str) -> None:\n    """Describe the deployment."""\n',
        "provider",
    ),
    (
        "queue-in-a-value",
        "openpic_worker/pipeline/arm.py",
        'QUEUE = "upstash"\n',
        "queue",
    ),
    (
        "storage-in-a-value",
        "openpic_worker/contracts/storage.py",
        'BUCKET = "r2-originals"\n',
        "storage",
    ),
    (
        "log-sink-in-a-value",
        "openpic_worker/pipeline/outcome.py",
        'SINK = "betterstack"\n',
        "log-sink",
    ),
    (
        "gpu-in-a-value",
        "openpic_worker/contracts/inference.py",
        'ACCELERATOR = "nvidia-a10g"\n',
        "gpu",
    ),
)


class TestTheDomainVocabularyIsVendorFree:
    """U10 — a domain field or a domain vocabulary names no vendor.

    Conventions §8: "``StoragePort``, not ``R2Client``; ``LogSink``, not
    ``BetterStackLogger``". The rule is a scan rather than a review comment because a
    vendor name in a contract outlives the adapter that chose it: the schema, the
    report and the next provider all inherit it.
    """

    @pytest.mark.parametrize(
        ("case", "module", "source", "family"),
        PLANTED_VENDOR_CASES,
        ids=[case[0] for case in PLANTED_VENDOR_CASES],
    )
    def test_a_vendor_name_in_a_domain_module_is_reported(
        self, tmp_path: Path, case: str, module: str, source: str, family: str
    ) -> None:
        """Every family of vendor literal is reported by family, not only by path."""
        _write(tmp_path, module, source)

        violations = domain_vendor_violations(tmp_path)

        assert len(violations) == 1, f"{case}: expected exactly one violation, got {violations}"
        assert family in violations[0], (
            f"{case}: {violations[0]!r} does not name the {family} family"
        )

    def test_prose_that_names_a_vendor_is_not_a_vocabulary(self, tmp_path: Path) -> None:
        """A docstring may explain which adapter sits behind the port."""
        _write(
            tmp_path,
            "openpic_worker/contracts/compute.py",
            '"""The port; the modal and vastai adapters both render this plan."""\n',
        )

        assert domain_vendor_violations(tmp_path) == []

    def test_the_shipped_domain_carries_no_vendor_name(self, repo_root: Path) -> None:
        """A vendor name in ``contracts/`` or ``pipeline/`` fails here, by path and line."""
        source = repo_root / "src"
        scanned = [
            relpath for relpath, _path in _modules(source) if relpath.startswith(DOMAIN_PREFIXES)
        ]

        assert len(scanned) >= 10, (
            f"the guard must scan the domain packages, found {sorted(scanned)}"
        )
        assert domain_vendor_violations(source) == [], (
            "no domain field or domain vocabulary may name a vendor (conventions §8): "
            f"{domain_vendor_violations(source)}"
        )
