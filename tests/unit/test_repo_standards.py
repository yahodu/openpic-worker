"""Guard specs for the repository standard the worker is built on (OP-153).

Every spec in this module reads the artefact it polices instead of importing it,
so the standard can be specified before ``src/openpic_worker`` exists:

* U3 — pytest markers and the default selection (conventions §3);
* U4 — the coverage floor and its source root (conventions §3);
* U5 — the ruff rule set, line length, ignore reasons and the absence of a
  silently ignored rule conflict (conventions §8);
* U6 — the container contract (conventions §9);
* U7 — the environment template (conventions §7, §9);
* U8 — the type-checker strictness and the no-``Any`` rule (conventions §8);
* U9 — the CI merge gate runs the same four commands as I2 (conventions §10.1);
* U10 — every test module declares the layer marker of its directory (§3).

Every guard is hermetic: it reads a file or runs a fixed command in the checkout,
never the network, a container daemon or the wall clock beyond a duration budget.
"""

from __future__ import annotations

import ast
import json
import re
import shlex
import subprocess
import tomllib
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The ruff rule set pinned by docs/CONVENTIONS.md §8, in the documented order.
CONVENTIONS_RUFF_SELECT = [
    "E",
    "F",
    "W",
    "I",
    "N",
    "UP",
    "B",
    "SIM",
    "ASYNC",
    "S",
    "DTZ",
    "TC",
    "TID",
    "RUF",
    "PL",
    "PERF",
    "LOG",
    "G",
    "TRY",
    "EM",
    "ARG",
    "PTH",
    "D",
    "ANN",
    "T20",
]

#: The five markers registered by docs/CONVENTIONS.md §3.
REGISTERED_MARKERS = ["unit", "integration", "gpu", "e2e", "docs"]

#: The layer marker each test directory must declare (conventions §3).
DIRECTORY_LAYER_MARKERS = {
    "tests/unit": "unit",
    "tests/integration": "integration",
    "tests/e2e": "e2e",
}

#: The variables the contract already names, which .env.example must document.
#: Sources: conventions §6.5 (MONGODB_URI, UPSTASH_REDIS_REST_TOKEN,
#: INTERNAL_API_SECRET), §6.1 (LOG_SINK), §7 (APP_ENV), §11.1 Q2b
#: (INCREMENTAL_LOOKBACK_SECONDS), and API Contract §10.4 (the Upstash REST pair).
CONTRACT_ENVIRONMENT_VARIABLES = [
    "APP_ENV",
    "LOG_LEVEL",
    "LOG_SINK",
    "MONGODB_URI",
    "UPSTASH_REDIS_REST_URL",
    "UPSTASH_REDIS_REST_TOKEN",
    "INTERNAL_API_BASE_URL",
    "INTERNAL_API_SECRET",
    "INCREMENTAL_LOOKBACK_SECONDS",
]

#: The workflow that holds the functional merge gate (conventions §10.1).
CI_WORKFLOW = ".github/workflows/ci.yml"

#: The four gate commands, as the CI merge gate must invoke them (I2, §10.1).
#: The test gate carries ``--cov`` so ``fail_under`` applies in CI too (§9).
PINNED_CI_COMMANDS = (
    "uv run --frozen ruff check",
    "uv run --frozen ruff format --check",
    "uv run --frozen ty check",
    "uv run --frozen pytest -q --cov",
)

#: Tools the gate must not substitute for the pinned ones (conventions §8).
FOREIGN_ANALYSIS_TOOLS = ("mypy", "pyright", "flake8", "pylint", "black", "isort")

_COVERAGE_FLOOR_PERCENT = 90
_LINE_LENGTH_LIMIT = 100
_MINIMUM_REASON_WORDS = 2
_SUBPROCESS_TIMEOUT_SECONDS = 180

#: The per-file table holds ignores too, so conventions §8 reaches its codes.
PER_FILE_IGNORES_HEADER = "[tool.ruff.lint.per-file-ignores]"

#: The two phrases ruff prints when it drops one member of a conflicting pair.
#: A run that prints either has narrowed the pinned ``select`` set unreasoned.
RUFF_CONFLICT_MARKERS = ("incompatible", "Ignoring")

#: A quoted ruff rule code, e.g. ``"S101"``, used to spot a line holding several.
_RUFF_RULE_CODE = re.compile(r'"[A-Z]+[0-9]+"')

#: The ruff invocations that must resolve the whole pinned rule set silently.
RUFF_CONFLICT_PROBES: dict[str, list[str]] = {
    "ruff-check": ["uv", "run", "--frozen", "ruff", "check", "--no-cache", "."],
    "ruff-format-check": ["uv", "run", "--frozen", "ruff", "format", "--check", "--no-cache", "."],
}

_DIGEST_PATTERN = re.compile(r"@sha256:[0-9a-f]{64}$")
_DOCKERFILE_SECRET_MARKERS = (
    ".env",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".netrc",
    ".aws",
    "credentials",
    "id_rsa",
    "service-account",
)
_ENV_NAME_PATTERN = re.compile(r"[A-Z][A-Z0-9_]*")
_PLACEHOLDER_SEGMENT = re.compile(r"<[^<>]+>")
_PLACEHOLDER_WORDS = (
    "your-",
    "change-me",
    "changeme",
    "example",
    "placeholder",
    "redacted",
    "todo",
)
_ANY_PROBE = '''\
"""Probe module: an explicit ``Any`` must be rejected by the standard."""

from typing import Any


def identity(value: Any) -> Any:
    """Return the value unchanged."""
    return value
'''


def _load_toml(path: Path) -> dict[str, object]:
    """Parse a TOML document, failing the test when the file is absent.

    Args:
        path: File to read.

    Returns:
        The parsed document as plain data.

    """
    assert path.is_file(), f"{path.name} must exist at the repository root"
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    return cast("dict[str, object]", document)


def _read(repo_root: Path, name: str) -> str:
    """Read a repository file, failing the test when it is absent.

    Args:
        repo_root: Repository root.
        name: File name relative to the root.

    Returns:
        The file contents.

    """
    path = repo_root / name

    assert path.is_file(), f"{name} must exist at the repository root"
    return path.read_text(encoding="utf-8")


def _table(document: Mapping[str, object], *keys: str) -> Mapping[str, object]:
    """Return the nested TOML table addressed by ``keys``.

    Args:
        document: Parsed TOML document.
        *keys: Table path, outermost first.

    Returns:
        The addressed table.

    """
    node: object = document
    for depth, key in enumerate(keys, start=1):
        where = ".".join(keys[:depth])
        assert isinstance(node, Mapping), f"{'.'.join(keys[: depth - 1])} must be a TOML table"
        assert key in node, f"pyproject.toml is missing the {where} key"
        node = node[key]
    assert isinstance(node, Mapping), f"{'.'.join(keys)} must be a TOML table"
    return cast("Mapping[str, object]", node)


def _string_list(mapping: Mapping[str, object], key: str, *, where: str) -> list[str]:
    """Return a TOML array of strings, failing on a missing or mixed array.

    Args:
        mapping: Table that should hold the key.
        key: Key to read.
        where: Dotted path used in the failure message.

    Returns:
        The array items.

    """
    value = mapping.get(key)
    assert isinstance(value, list), f"{where}.{key} must be a TOML array"
    items: list[str] = []
    for item in value:
        assert isinstance(item, str), f"{where}.{key} must hold strings only, got {item!r}"
        items.append(item)
    return items


def _toml_table_lines(text: str, header: str) -> list[str]:
    """Return the written lines of one TOML table, without comments or blanks.

    The caller needs the raw text, not the parsed value, because a reason lives in
    a trailing comment and TOML parsing discards it.

    Args:
        text: TOML document as written.
        header: Exact table header, e.g. ``[tool.ruff.lint.per-file-ignores]``.

    Returns:
        The table body lines in file order, stripped, with comment-only and blank
        lines removed.

    """
    body: list[str] = []
    in_table = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("["):
            in_table = line.split("#", 1)[0].strip() == header
            continue
        if not in_table or not line or line.startswith("#"):
            continue
        body.append(line)
    return body


def _option_tokens(mapping: Mapping[str, object], key: str, *, where: str) -> list[str]:
    """Split a pytest option that may be a string or an array of strings.

    Args:
        mapping: Table that should hold the key.
        key: Key to read.
        where: Dotted path used in the failure message.

    Returns:
        The command-line tokens the option expands to.

    """
    value = mapping.get(key)
    if isinstance(value, str):
        return shlex.split(value)
    return _string_list(mapping, key, where=where)


def _dockerfile_instructions(text: str) -> list[tuple[str, str]]:
    """Split a Dockerfile into ``(KEYWORD, arguments)`` pairs.

    Comment lines and blank lines are dropped, and a trailing backslash joins the
    next line, so the caller sees each instruction once.

    Args:
        text: Dockerfile contents.

    Returns:
        The instructions in file order.

    """
    instructions: list[tuple[str, str]] = []
    buffer = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not buffer and (not line or line.startswith("#")):
            continue
        buffer = f"{buffer} {line}".strip()
        if buffer.endswith("\\"):
            buffer = buffer[:-1].strip()
            continue
        keyword, _, arguments = buffer.partition(" ")
        instructions.append((keyword.upper(), arguments.strip()))
        buffer = ""
    return instructions


def _argv(arguments: str) -> list[str]:
    """Expand an exec-form or shell-form instruction into an argument vector.

    Args:
        arguments: Instruction arguments as written in the Dockerfile.

    Returns:
        The equivalent argument list.

    """
    if arguments.startswith("["):
        parsed = json.loads(arguments)
        assert isinstance(parsed, list), "an exec-form instruction must be a JSON array"
        return [str(item) for item in parsed]
    return shlex.split(arguments)


def _env_assignments(text: str) -> list[tuple[str, str]]:
    """Parse ``NAME=VALUE`` lines from an environment template.

    Args:
        text: Contents of the template.

    Returns:
        The assignments in file order, without comments or blank lines.

    """
    assignments: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        assert separator == "=", f".env.example line is not a NAME=VALUE assignment: {raw_line!r}"
        assignments.append((name.strip(), value.strip()))
    return assignments


def _tail(text: str, limit: int = 4000) -> str:
    """Return the last ``limit`` characters of a captured stream.

    Args:
        text: Captured output.
        limit: Maximum number of characters to keep.

    Returns:
        The truncated output.

    """
    return text[-limit:]


def _workflow_commands(text: str) -> list[str]:
    """Collect the shell command of every ``run:`` step in a workflow file.

    Args:
        text: Workflow YAML as written.

    Returns:
        One entry per ``run:`` step, with comment lines removed.

    """
    lines = text.splitlines()
    commands: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped.startswith("run:"):
            index += 1
            continue
        inline = stripped[len("run:") :].strip()
        block_indent = len(lines[index]) - len(lines[index].lstrip())
        index += 1
        if inline and inline not in {"|", ">", "|-", ">-"}:
            commands.append(inline)
            continue
        block: list[str] = []
        while index < len(lines):
            candidate = lines[index]
            if candidate.strip() and len(candidate) - len(candidate.lstrip()) <= block_indent:
                break
            block.append(candidate.strip())
            index += 1
        kept = [line for line in block if line and not line.startswith("#")]
        commands.append("\n".join(kept))
    return commands


def _is_placeholder(value: str) -> bool:
    """Report whether an environment value is a documented placeholder.

    Args:
        value: The value as written after ``=``.

    Returns:
        True when the value is empty, angle-bracketed, or a named sentinel.

    """
    lowered = value.lower()
    if not lowered:
        return True
    if _PLACEHOLDER_SEGMENT.search(value):
        return True
    if any(word in lowered for word in _PLACEHOLDER_WORDS):
        return True
    return bool(re.fullmatch(r"[x*]+", lowered))


def _count(assignments: list[tuple[str, str]], name: str) -> int:
    """Count how many times an environment key is declared.

    Args:
        assignments: Parsed assignments.
        name: Key to count.

    Returns:
        The number of declarations.

    """
    return sum(1 for candidate, _ in assignments if candidate == name)


def _marker_names(module: str, expression: ast.expr) -> list[str]:
    """Read the marker names of a module-level ``pytestmark`` expression.

    Args:
        module: Module name used in the failure message.
        expression: The assigned expression.

    Returns:
        The marker names, in order.

    """
    if isinstance(expression, ast.List):
        names: list[str] = []
        for element in expression.elts:
            names.extend(_marker_names(module, element))
        return names
    if (
        isinstance(expression, ast.Attribute)
        and isinstance(expression.value, ast.Attribute)
        and isinstance(expression.value.value, ast.Name)
        and expression.value.value.id == "pytest"
        and expression.value.attr == "mark"
    ):
        return [expression.attr]
    message = (
        f"{module} assigns pytestmark to something other than pytest.mark.<layer>; "
        "declare exactly one layer marker"
    )
    raise AssertionError(message)


def _declared_markers(module: str, text: str) -> list[str]:
    """Return the layer markers a test module declares at module level.

    Args:
        module: Module name used in failure messages.
        text: Module source.

    Returns:
        The declared marker names; empty when the module declares no ``pytestmark``.

    """
    tree = ast.parse(text, filename=module)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [target for target in node.targets if isinstance(target, ast.Name)]
        if any(target.id == "pytestmark" for target in targets):
            return _marker_names(module, node.value)
    return []


class TestPytestConfiguration:
    """U3 — the registered markers and the default selection."""

    def test_registered_markers_are_exactly_the_documented_five(self, repo_root: Path) -> None:
        """Pytest must register exactly unit, integration, gpu, e2e and docs."""
        options = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "pytest", "ini_options")
        entries = _string_list(options, "markers", where="tool.pytest.ini_options")

        names = [entry.split(":", 1)[0].strip() for entry in entries]

        assert sorted(names) == sorted(REGISTERED_MARKERS), (
            f"registered markers must be exactly {REGISTERED_MARKERS}, got {names}"
        )

    def test_default_selection_excludes_gpu_and_e2e(self, repo_root: Path) -> None:
        """``addopts`` must select ``not gpu and not e2e`` for a bare pytest run."""
        options = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "pytest", "ini_options")
        tokens = _option_tokens(options, "addopts", where="tool.pytest.ini_options")

        assert "-m" in tokens, f"addopts must pass a marker expression with -m, got {tokens}"
        expression = tokens[tokens.index("-m") + 1]

        assert " ".join(expression.split()) == "not gpu and not e2e", (
            f"the default selection must be 'not gpu and not e2e', got {expression!r}"
        )


class TestMarkerApplication:
    """U10 — every test module declares the registered layer marker of its directory."""

    def test_every_module_declares_a_registered_layer_marker(self, repo_root: Path) -> None:
        """Each module must declare its directory's layer, and that layer is registered."""
        options = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "pytest", "ini_options")
        registered = [
            entry.split(":", 1)[0].strip()
            for entry in _string_list(options, "markers", where="tool.pytest.ini_options")
        ]

        offenders: list[str] = []
        for directory, layer in sorted(DIRECTORY_LAYER_MARKERS.items()):
            modules = sorted((repo_root / directory).glob("test_*.py"))
            assert modules, f"{directory} must hold at least one test module"
            for module in modules:
                source = module.read_text(encoding="utf-8")
                declared = _declared_markers(module.name, source)
                if declared != [layer]:
                    found = declared or ["no marker"]
                    offenders.append(f"{directory}/{module.name} declares {found}")
                elif layer not in registered:
                    offenders.append(f"{directory}/{module.name} uses {layer!r} unregistered")

        assert offenders == [], (
            "every test module must declare exactly the layer marker of its directory "
            "and pyproject.toml must register it (conventions §3), offenders: "
            f"{', '.join(offenders)}"
        )


class TestCoverageConfiguration:
    """U4 — the coverage floor and the package it measures."""

    def test_fail_under_is_ninety(self, repo_root: Path) -> None:
        """The coverage floor must be 90 percent."""
        report = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "coverage", "report")

        assert report.get("fail_under") == _COVERAGE_FLOOR_PERCENT, (
            "[tool.coverage.report].fail_under must be "
            f"{_COVERAGE_FLOOR_PERCENT}, got {report.get('fail_under')!r}"
        )

    def test_source_is_the_installed_package(self, repo_root: Path) -> None:
        """Coverage must measure exactly ``src/openpic_worker``."""
        run = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "coverage", "run")

        assert _string_list(run, "source", where="tool.coverage.run") == ["src/openpic_worker"]


class TestRuffConfiguration:
    """U5 — the lint rule set, the line length and the ignore reasons."""

    def test_select_list_equals_conventions_section_eight(self, repo_root: Path) -> None:
        """The selected rule families must be the conventions §8 list, verbatim."""
        lint = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "ruff", "lint")

        assert _string_list(lint, "select", where="tool.ruff.lint") == CONVENTIONS_RUFF_SELECT

    def test_line_length_is_one_hundred(self, repo_root: Path) -> None:
        """Ruff's line length must be 100."""
        ruff = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "ruff")

        assert ruff.get("line-length") == _LINE_LENGTH_LIMIT, (
            f"[tool.ruff].line-length must be {_LINE_LENGTH_LIMIT}, got {ruff.get('line-length')!r}"
        )

    def test_every_ignored_rule_carries_a_reason(self, repo_root: Path) -> None:
        """Each ignored rule must be written on a line that carries a reason comment."""
        lint = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "ruff", "lint")
        ignored = lint.get("ignore", [])
        assert isinstance(ignored, list), "[tool.ruff.lint].ignore must be a TOML array"
        codes = [item for item in ignored if isinstance(item, str)]
        lines = (repo_root / "pyproject.toml").read_text(encoding="utf-8").splitlines()

        reasons: list[str] = []
        for code in codes:
            matching = [line for line in lines if f'"{code}"' in line and "#" in line]
            assert matching, (
                f"ignored rule {code} must sit on a line with a trailing reason comment"
            )
            reasons.append(matching[0].split("#", 1)[1].strip())

        assert len(reasons) == len(codes)
        for code, reason in zip(codes, reasons, strict=True):
            assert len(reason.split()) >= _MINIMUM_REASON_WORDS, (
                f"ignored rule {code} needs a one-line reason, got {reason!r}"
            )

    def test_every_per_file_ignored_rule_carries_a_reason(self, repo_root: Path) -> None:
        """Each per-file ignore must be written on a line that carries a reason.

        Conventions §8: "every ``ignore`` has a one-line reason in
        ``pyproject.toml``". ``[tool.ruff.lint.per-file-ignores]`` is an ignore
        list as well, so the rule reaches every code it declares: a code must sit
        on a line of its own with a trailing ``# ...`` comment of at least two
        words, exactly as the ``[tool.ruff.lint].ignore`` array must. Own line, not
        just own reason, so a code appended to an existing line cannot borrow that
        line's reason; and the table must stay non-empty, or the guard would go
        vacuous exactly as the global one did while its array was empty.
        """
        per_file = _table(
            _load_toml(repo_root / "pyproject.toml"),
            "tool",
            "ruff",
            "lint",
            "per-file-ignores",
        )
        codes: list[str] = []
        for pattern, entry in per_file.items():
            assert isinstance(entry, list), (
                f"tool.ruff.lint.per-file-ignores.{pattern} must be a TOML array"
            )
            for code in entry:
                assert isinstance(code, str), (
                    f"tool.ruff.lint.per-file-ignores.{pattern} must hold strings only, "
                    f"got {code!r}"
                )
                codes.append(code)

        assert codes, (
            "[tool.ruff.lint.per-file-ignores] must declare at least one rule; an "
            "empty table would make this guard vacuous again"
        )
        lines = _toml_table_lines(_read(repo_root, "pyproject.toml"), PER_FILE_IGNORES_HEADER)

        reasons: dict[str, str] = {}
        for code in codes:
            quoted = f'"{code}"'
            commented = [
                line.split("#", 1)[1].strip() for line in lines if quoted in line and "#" in line
            ]
            if commented:
                reasons[code] = commented[0]

        missing = [code for code in codes if code not in reasons]
        assert missing == [], (
            "every [tool.ruff.lint.per-file-ignores] code must sit on a line with a "
            "trailing '# reason' comment (conventions §8); these carry none: "
            f"{missing}"
        )

        shared = [line for line in lines if len(_RUFF_RULE_CODE.findall(line)) > 1]
        assert shared == [], (
            "each [tool.ruff.lint.per-file-ignores] code must own its line, so a code "
            "added to an existing line cannot borrow a neighbour's reason; split these "
            f"onto one code per line with its own reason: {shared}"
        )

        for code in codes:
            reason = reasons[code]
            assert len(reason.split()) >= _MINIMUM_REASON_WORDS, (
                f"per-file-ignored rule {code} needs a one-line reason, got {reason!r}"
            )

    @pytest.mark.parametrize(
        ("gate", "command"),
        RUFF_CONFLICT_PROBES.items(),
        ids=list(RUFF_CONFLICT_PROBES),
    )
    def test_a_ruff_run_never_silently_ignores_a_conflicting_rule(
        self,
        gate: str,
        command: list[str],
        repo_root: Path,
        tool_environment: dict[str, str],
    ) -> None:
        """A ruff run must resolve the pinned rule set with no hidden tie-break.

        Conventions §8: "every ``ignore`` has a one-line reason in
        ``pyproject.toml``". Two docstring pairs conflict, so ruff drops one member
        of each on its own and prints ``... are incompatible. Ignoring ...`` on
        every run: ``D203`` against ``D211``, and ``D213`` against ``D212``. The
        project's chosen shape is ``D211`` (no blank line before a class) and
        ``D212`` (summary on the first line), so ``D203`` and ``D213`` belong in
        ``[tool.ruff.lint].ignore``, each on a line with its own reason.
        """
        result = subprocess.run(
            command,
            cwd=repo_root,
            env=tool_environment,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )

        assert result.returncode == 0, (
            f"{gate} must pass on the tree: {' '.join(command)} exited "
            f"{result.returncode}\nSTDOUT:\n{_tail(result.stdout)}\n"
            f"STDERR:\n{_tail(result.stderr)}"
        )
        offenders = [
            line
            for stream in (result.stdout, result.stderr)
            for line in stream.splitlines()
            if any(marker in line for marker in RUFF_CONFLICT_MARKERS)
        ]

        assert offenders == [], (
            f"{gate} drops one rule of a conflicting pair on its own, so the pinned "
            "select set means less than it says; declare that rule in "
            "[tool.ruff.lint].ignore with a one-line reason (conventions §8): "
            f"{offenders}"
        )


class TestDockerfile:
    """U6 — the container contract (conventions §9)."""

    def test_entrypoint_runs_the_package(self, repo_root: Path) -> None:
        """The image must start the worker with ``python -m openpic_worker``."""
        instructions = _dockerfile_instructions(_read(repo_root, "Dockerfile"))
        entrypoints = [arguments for keyword, arguments in instructions if keyword == "ENTRYPOINT"]

        assert entrypoints, "the Dockerfile must declare an ENTRYPOINT"
        assert _argv(entrypoints[-1]) == ["python", "-m", "openpic_worker"]

    def test_final_user_is_not_root(self, repo_root: Path) -> None:
        """The last USER instruction must select a non-root identity."""
        instructions = _dockerfile_instructions(_read(repo_root, "Dockerfile"))
        users = [arguments for keyword, arguments in instructions if keyword == "USER"]

        assert users, "the Dockerfile must switch to a non-root USER"
        user = users[-1].split(":", 1)[0].strip()

        assert user.lower() != "root", "the container must not run as root"
        assert user != "0", "the container must not run as uid 0"
        assert not user.lower().endswith("root"), (
            f"the container must not run as root, got {user!r}"
        )

    def test_no_env_or_credential_file_is_copied(self, repo_root: Path) -> None:
        """No layer may copy an environment file, key or credential store."""
        instructions = _dockerfile_instructions(_read(repo_root, "Dockerfile"))
        copied = [arguments for keyword, arguments in instructions if keyword in {"COPY", "ADD"}]

        offenders = [
            arguments
            for arguments in copied
            if any(marker in arguments.lower() for marker in _DOCKERFILE_SECRET_MARKERS)
        ]

        assert offenders == [], f"the Dockerfile copies credential-bearing files: {offenders}"

    def test_dockerignore_excludes_the_env_file(self, repo_root: Path) -> None:
        """``.dockerignore`` must keep ``.env`` out of the build context."""
        dockerignore = repo_root / ".dockerignore"

        assert dockerignore.is_file(), ".dockerignore must exist so a broad COPY cannot leak .env"
        patterns = [
            line.strip()
            for line in dockerignore.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

        assert any(".env" in pattern for pattern in patterns), (
            f".dockerignore must exclude .env, got {patterns}"
        )

    def test_base_image_is_pinned_by_digest(self, repo_root: Path) -> None:
        """Every FROM line must pin the image by digest, never by tag alone."""
        instructions = _dockerfile_instructions(_read(repo_root, "Dockerfile"))
        images = [arguments.split()[0] for keyword, arguments in instructions if keyword == "FROM"]

        assert images, "the Dockerfile must declare a base image"
        unpinned = [image for image in images if not _DIGEST_PATTERN.search(image)]

        assert unpinned == [], f"base images must be pinned by digest, unpinned: {unpinned}"

    def test_dependencies_are_installed_from_the_lockfile(self, repo_root: Path) -> None:
        """The image must install with ``uv sync --frozen`` and never re-lock."""
        instructions = _dockerfile_instructions(_read(repo_root, "Dockerfile"))
        runs = [arguments for keyword, arguments in instructions if keyword == "RUN"]

        assert any("uv sync" in run and "--frozen" in run for run in runs), (
            "the Dockerfile must install dependencies with 'uv sync --frozen'"
        )


class TestEnvironmentTemplate:
    """U7 — the environment contract documented by ``.env.example``."""

    def test_every_contract_variable_is_documented(self, repo_root: Path) -> None:
        """Each contract-named settings variable must appear in the template."""
        documented = {name for name, _ in _env_assignments(_read(repo_root, ".env.example"))}

        missing = [name for name in CONTRACT_ENVIRONMENT_VARIABLES if name not in documented]

        assert missing == [], f".env.example does not document: {', '.join(missing)}"

    def test_every_value_is_a_placeholder(self, repo_root: Path) -> None:
        """Every value must be a placeholder; a working value is not documentation."""
        assignments = _env_assignments(_read(repo_root, ".env.example"))

        assert assignments, ".env.example must document at least one variable"
        offenders = [f"{name}={value}" for name, value in assignments if not _is_placeholder(value)]

        assert offenders == [], (
            ".env.example must hold names and placeholders only (conventions §9); "
            "swap these working values for an empty value or an <angle-bracketed> "
            f"placeholder: {', '.join(offenders)}"
        )

    def test_lines_are_well_formed_assignments(self, repo_root: Path) -> None:
        """Every line must be a comment or an uppercase ``NAME=value`` assignment."""
        assignments = _env_assignments(_read(repo_root, ".env.example"))

        malformed = [name for name, _ in assignments if not _ENV_NAME_PATTERN.fullmatch(name)]
        declared = {name for name, _ in assignments}
        duplicates = [name for name in declared if _count(assignments, name) > 1]

        assert malformed == [], f".env.example keys must be uppercase shell names: {malformed}"
        assert duplicates == [], f".env.example declares these keys twice: {duplicates}"


class TestTypeChecker:
    """U8 — ty strictness over src and tests, and the no-``Any`` rule."""

    def test_strict_mode_covers_src_and_tests(self, repo_root: Path) -> None:
        """``[tool.ty.src].include`` must cover both ``src`` and ``tests``."""
        src = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "ty", "src")

        assert set(_string_list(src, "include", where="tool.ty.src")) == {"src", "tests"}

    def test_every_ty_rule_is_an_error(self, repo_root: Path) -> None:
        """Strict mode must promote every rule to ``error``, with no warn or ignore."""
        rules = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "ty", "rules")

        assert rules.get("all") == "error", (
            "[tool.ty.rules].all must be 'error' so strict mode is on"
        )
        non_errors = [rule for rule, level in rules.items() if level != "error"]

        assert non_errors == [], f"these ty rules are not errors: {non_errors}"

    def test_a_deliberate_any_annotation_is_rejected(
        self,
        repo_root: Path,
        tmp_path: Path,
        tool_environment: dict[str, str],
    ) -> None:
        """An explicit ``Any`` annotation must fail the static-analysis gate.

        ty has no explicit-``Any`` rule, so conventions §8's "no ``Any``" is
        enforced by ruff ``ANN401`` inside the gate. The probe runs outside the
        checkout with the project configuration, so it proves the configured rule
        set rejects ``Any`` rather than a default that the project does not use.
        """
        probe = tmp_path / "any_probe.py"
        probe.write_text(_ANY_PROBE, encoding="utf-8")
        command = [
            "uv",
            "run",
            "--frozen",
            "ruff",
            "check",
            "--no-cache",
            "--config",
            str(repo_root / "pyproject.toml"),
            str(probe),
        ]

        result = subprocess.run(
            command,
            cwd=repo_root,
            env=tool_environment,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )

        assert result.returncode == 1, (
            "an explicit Any annotation must be rejected by ruff with exit 1; "
            f"exit={result.returncode}\nSTDOUT:\n{_tail(result.stdout)}\n"
            f"STDERR:\n{_tail(result.stderr)}"
        )
        assert "ANN401" in f"{result.stdout}{result.stderr}", (
            f"the rejection must come from ANN401, got:\n{_tail(result.stdout)}"
        )


class TestContinuousIntegration:
    """U9 — CI runs the pinned toolchain, not a substitute for it."""

    def test_the_merge_gate_runs_the_four_pinned_commands(self, repo_root: Path) -> None:
        """CI must invoke each gate command, with coverage on the test gate."""
        commands = _workflow_commands(_read(repo_root, CI_WORKFLOW))

        missing = [
            pinned
            for pinned in PINNED_CI_COMMANDS
            if not any(command.startswith(pinned) for command in commands)
        ]

        assert missing == [], (
            f"{CI_WORKFLOW} must run every gate command the standard pins "
            f"(conventions §10.1); missing: {missing}; it runs: {commands}"
        )

    def test_no_other_linter_or_type_checker_runs(self, repo_root: Path) -> None:
        """The gate must not run a tool the standard does not pin."""
        commands = _workflow_commands(_read(repo_root, CI_WORKFLOW))

        offenders = [
            command
            for command in commands
            for tool in FOREIGN_ANALYSIS_TOOLS
            if re.search(rf"(?<![\w-]){tool}(?![\w-])", command)
        ]

        assert offenders == [], (
            f"{CI_WORKFLOW} runs a tool the standard does not pin "
            f"(conventions §8 pins ruff and ty): {offenders}; the local gates would pass "
            "while the pull request check fails"
        )
