"""Guard specs for the repository standard the worker is built on (OP-153).

Every spec in this module reads the artefact it polices instead of importing it,
so the standard can be specified before ``src/openpic_worker`` exists:

* U3 — pytest markers and the default selection (conventions §3);
* U4 — the coverage floor and its source root (conventions §3);
* U5 — the ruff rule set, line length and ignore reasons (conventions §8);
* U6 — the container contract (conventions §9);
* U7 — the environment template (conventions §7, §9);
* U8 — the type-checker strictness and the no-``Any`` rule (conventions §8);
* U9 — the CI merge gate runs the same four commands as I2 (conventions §10.1);
* U10 — every test module declares the layer marker of its directory (§3);
* U11 — the secret scan runs on every head, licensed or not (§9, §10.1 G2/G3).

Every guard is hermetic: it reads a file or runs a fixed command in the checkout,
never the network, a container daemon or the wall clock beyond a duration budget.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shlex
import subprocess
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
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

#: The job that publishes the gating `Secret scan (gitleaks)` check-run
#: (conventions §10.1 G3).
SCAN_JOB_ID = "secret-scan"

#: The check-run name the merge gate pins (conventions §10.1 G3).
SCAN_JOB_NAME = "Secret scan (gitleaks)"

#: The action that buys inline PR comments, a job summary and SARIF — and that
#: refuses to run for an organisation-owned repository with no licence. Repository
#: secrets never reach a `dependabot[bot]`-triggered run, so it cannot be the only
#: arm on a bot head.
GITLEAKS_ACTION = "gitleaks/gitleaks-action@e0c47f4f8be36e29cdc102c57e68cb5cbf0e8d1e"

#: The one engine version both arms run, so the two arms scan identically.
PINNED_GITLEAKS_VERSION = "8.30.1"

#: The licence as the job hands it to both arms. `secrets` is not available in a
#: step `if:`, so both guards test this job-level `env` value instead.
GITLEAKS_LICENCE = "${{ secrets.GITLEAKS_LICENSE }}"

#: The guard of the arm that may run the licensed action.
LICENSED_ARM_GUARD = "env.GITLEAKS_LICENSE != ''"

#: The guard of the licence-free CLI arm — complementary, never the same test.
UNLICENSED_ARM_GUARD = "env.GITLEAKS_LICENSE == ''"

#: The pinned release the licence-free arm downloads.
GITLEAKS_RELEASE_URL = (
    "https://github.com/gitleaks/gitleaks/releases/download/v${GITLEAKS_VERSION}/"
)

#: The archive name that release publishes for this runner architecture.
GITLEAKS_ARCHIVE = "gitleaks_${GITLEAKS_VERSION}_linux_x64.tar.gz"

_COVERAGE_FLOOR_PERCENT = 90
_LINE_LENGTH_LIMIT = 100
_MINIMUM_REASON_WORDS = 2
_SUBPROCESS_TIMEOUT_SECONDS = 180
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
#: An inline comment after a value; whitespace-separated so a `#` in a value stays.
_INLINE_COMMENT = re.compile(r"\s+#.*$")
#: The characters YAML and dotenv use to quote a scalar; one matching pair may wrap it.
_QUOTE_CHARACTERS = frozenset({'"', "'"})
#: The values the two placeholder definitions must agree on: the shapes compose's
#: env parser normalises, the placeholders, and the working values it must reject.
PLACEHOLDER_VALUE_MATRIX = (
    "",
    "<minio-root-password>",
    '"<minio-root-password>"',
    "'<minio-root-password>'",
    '""',
    "<minio-root-password>  # choose a strong one",
    "example-password-2026",
    '"example-password-2026"',
    "minioadmin",
    "***",
    "<not-closed",
    "x",
)
_ANY_PROBE = '''\
"""Probe module: an explicit ``Any`` must be rejected by the standard."""

from typing import Any


def identity(value: Any) -> Any:
    """Return the value unchanged."""
    return value
'''

#: Violation codes reported by ``_secret_scan_violations``. Each spec names the
#: codes the contract item it pins owns, so a failure states the broken property.
_PIN_JOB_MISSING = "secret-scan-job-missing"
_PIN_STEPS_MISSING = "secret-scan-steps-missing"
_PIN_JOB_NAME = "secret-scan-job-name"
_PIN_JOB_CONDITIONAL = "secret-scan-job-conditional"
_PIN_LICENCE_NOT_JOB_LEVEL = "gitleaks-licence-not-job-level"
_PIN_LICENCE_IN_STEP = "gitleaks-licence-repeated-in-step"
_PIN_LICENSED_ARM_COUNT = "gitleaks-licensed-arm-count"
_PIN_LICENSED_ARM_GUARD = "gitleaks-licensed-arm-guard"
_PIN_UNLICENSED_ARM_COUNT = "gitleaks-unlicensed-arm-count"
_PIN_UNLICENSED_ARM_DOWNLOAD = "gitleaks-unlicensed-arm-download"
_PIN_UNLICENSED_ARM_DIGEST = "gitleaks-unlicensed-arm-digest"
_PIN_UNLICENSED_ARM_DIGEST_ORDER = "gitleaks-unlicensed-arm-digest-order"
_PIN_UNLICENSED_ARM_INVOCATION = "gitleaks-unlicensed-arm-invocation"
_PIN_UNLICENSED_ARM_SOURCE = "gitleaks-unlicensed-arm-source-flag"
_PIN_UNLICENSED_ARM_REDACT = "gitleaks-unlicensed-arm-redact"
_PIN_GUARD_NOT_COMPLEMENTARY = "gitleaks-guard-not-complementary"
_PIN_VERSION_NOT_JOB_LEVEL = "gitleaks-version-not-job-level"
_PIN_VERSION_VALUE = "gitleaks-version-value"
_PIN_VERSION_REDECLARED = "gitleaks-version-redeclared"
_PIN_CONTINUE_ON_ERROR = "gitleaks-arm-continue-on-error"
_PIN_FORCED_SUCCESS = "gitleaks-arm-forced-success"
_PIN_EXIT_CODE = "gitleaks-arm-exit-code"

#: A workflow scalar or mapping key: ``name: value``, at whatever indentation.
_WORKFLOW_KEY = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_-]*):(?P<value>.*)$")

#: The YAML markers that introduce a block scalar rather than an inline value.
_BLOCK_SCALAR_MARKERS = frozenset({"|", "|-", "|+", ">", ">-", ">+"})

#: ``sha256sum`` in check mode, and the digest literal it is checked against.
_SHA256SUM = re.compile(r"\bsha256sum\b")
_SHA256_CHECK_MODE = re.compile(r"(?<![\w-])(?:-c|--check)(?![\w-])")
_SHA256_LITERAL = re.compile(r"(?<![\w])[0-9a-f]{64}(?![\w])")

#: The extraction command that must come after the digest check.
_ARCHIVE_EXTRACT = re.compile(r"\btar\b.*(?<![\w-])-[A-Za-z]*x")

#: ``gitleaks git <path>``, where the binary may be bare, relative or an absolute
#: path in quotes; the repository path is positional, never a flag.
_GITLEAKS_GIT = re.compile(
    r"""(?P<binary>"[^"\s]*gitleaks"?|\.?/?[^\s"']*gitleaks)"""
    r"""\s+git\s+(?P<path>[^\s-]\S*)"""
)

#: Flags whose absence keeps a finding visible and the exit code meaningful.
_REDACT_FLAG = re.compile(r"(?<![\w-])--redact(?![\w-])")
_SOURCE_FLAG = re.compile(r"(?<![\w-])--source(?![\w-])")
_EXIT_CODE_FLAG = re.compile(r"(?<![\w-])--exit-code(?![\w-])")
_FORCED_SUCCESS = re.compile(r"\|\|\s*true\b")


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


@dataclass(frozen=True)
class _WorkflowStep:
    """One entry of a job's ``steps:`` sequence, parsed from the YAML text.

    Only the keys the secret-scan contract pins are kept. Step names, ``with:``
    inputs and any other key stay free, so a renamed step is not a failure here.
    """

    position: int
    condition: str | None
    uses: str | None
    run: str
    continue_on_error: str | None
    environment: Mapping[str, str]


def _strip_inline_comment(value: str) -> str:
    """Drop a trailing ``# comment`` from a workflow scalar.

    Args:
        value: Scalar text, with any trailing comment still attached.

    Returns:
        The scalar alone.

    """
    marker = value.find(" #")
    return value if marker < 0 else value[:marker].rstrip()


def _workflow_job_body(text: str, job_id: str) -> list[str] | None:
    """Return the body lines of a job, without the job key itself.

    Blank lines are kept so block scalars stay readable; the returned lines keep
    their original indentation, which is what makes job-level and step-level keys
    distinguishable.

    Args:
        text: Workflow YAML as written.
        job_id: The job key under ``jobs:``.

    Returns:
        The job's lines, or ``None`` when the workflow declares no such job.

    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != f"{job_id}:":
            continue
        if len(line) - len(line.lstrip()) != 2:  # a nested key, not a job key
            continue
        body: list[str] = []
        for following in lines[index + 1 :]:
            inner = following.strip()
            if inner and len(following) - len(following.lstrip()) <= 2:
                break
            body.append(following)
        return body
    return None


def _job_scalar(body: list[str], key: str) -> str | None:
    """Return a scalar the job sets at job level, comments removed.

    Args:
        body: Job body lines, original indentation intact.
        key: The job-level key to read.

    Returns:
        The value, or ``None`` when the job does not set the key.

    """
    for line in body:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(line) - len(line.lstrip()) != 4:
            continue
        match = _WORKFLOW_KEY.match(stripped)
        if match is not None and match.group("key") == key:
            return _strip_inline_comment(match.group("value").strip())
    return None


def _job_environment(body: list[str]) -> dict[str, str]:
    """Return the job-level ``env:`` mapping.

    Args:
        body: Job body lines, original indentation intact.

    Returns:
        The job-level environment, empty when the job declares none.

    """
    environment: dict[str, str] = {}
    inside = False
    for line in body:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 4:
            inside = stripped == "env:"
            continue
        if not inside or indent != 6:
            continue
        match = _WORKFLOW_KEY.match(stripped)
        if match is not None and match.group("key").isupper():
            environment[match.group("key")] = _strip_inline_comment(match.group("value").strip())
    return environment


def _parse_step(position: int, lines: list[str]) -> _WorkflowStep:
    """Parse one step of a ``steps:`` sequence.

    The first line arrives already stripped of ``- `` and every continuation line
    is dedented by the step's own indentation, so a key at relative indentation 0
    belongs to the step and anything deeper belongs to that key's block.

    Args:
        position: Zero-based position of the step in the sequence.
        lines: The step's lines, relative indentation preserved.

    Returns:
        The parsed step.

    """
    scalars: dict[str, str] = {}
    environment: dict[str, str] = {}
    command_lines: list[str] = []
    mode: str | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if mode == "run" and command_lines:
                command_lines.append("")
            continue
        if len(line) - len(line.lstrip()) == 0:
            match = _WORKFLOW_KEY.match(stripped)
            assert match is not None, (
                f"step {position + 1} has a line that is not a 'key: value' pair: {stripped!r}"
            )
            key = str(match.group("key"))
            value = _strip_inline_comment(match.group("value").strip())
            mode = key
            if key == "run":
                command_lines = [] if value in _BLOCK_SCALAR_MARKERS else [value]
            elif key == "env":
                environment = {}
            else:
                scalars[key] = value
            continue
        if mode == "run":
            command_lines.append(stripped)
        elif mode == "env":
            entry = _WORKFLOW_KEY.match(stripped)
            if entry is not None:
                environment[entry.group("key")] = _strip_inline_comment(
                    entry.group("value").strip()
                )
    return _WorkflowStep(
        position=position,
        condition=scalars.get("if"),
        uses=scalars.get("uses"),
        run="\n".join(command_lines).strip(),
        continue_on_error=scalars.get("continue-on-error"),
        environment=environment,
    )


def _workflow_steps(body: list[str]) -> list[_WorkflowStep] | None:
    """Parse the ``steps:`` sequence of a job.

    Args:
        body: Job body lines, original indentation intact.

    Returns:
        The steps in file order, or ``None`` when the job declares none.

    """
    starts = [index for index, line in enumerate(body) if line.strip() == "steps:"]
    if not starts:
        return None
    chunks: list[list[str]] = []
    current: list[str] | None = None
    key_indent = 0
    for line in body[starts[0] + 1 :]:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if not stripped or stripped.startswith("#"):
            if current is not None:
                current.append("")
            continue
        if indent <= 4:
            break
        if indent == 6 and stripped.startswith("- "):
            key_indent = indent + 2
            current = [stripped[2:]]
            chunks.append(current)
            continue
        assert current is not None, "a steps: sequence cannot start with an unkeyed line"
        current.append(line[key_indent:])
    if not chunks:
        return None
    return [_parse_step(position, chunk) for position, chunk in enumerate(chunks)]


def _condition_expression(condition: str | None) -> str:
    """Normalize a step ``if:`` into the expression it evaluates.

    Args:
        condition: The ``if:`` value as written, ``None`` when the step has none.

    Returns:
        The expression with the ``${{ }}`` wrapper and all whitespace runs removed.

    """
    if condition is None:
        return ""
    text = condition.strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2]
    return " ".join(text.split())


def _command_lines(command: str) -> list[str]:
    """Split a run body into its non-empty, stripped lines.

    Args:
        command: The run body.

    Returns:
        The lines that carry a command.

    """
    return [line.strip() for line in command.splitlines() if line.strip()]


def _unlicensed_arm_violations(step: _WorkflowStep) -> dict[str, str]:
    """Report every way the licence-free CLI arm breaks the pinned contract.

    Args:
        step: The step guarded by ``env.GITLEAKS_LICENSE == ''``.

    Returns:
        Violation code to detail; empty when the arm is exactly as pinned.

    """
    violations: dict[str, str] = {}
    assert step.run, "the caller only inspects a step that has a run body"
    command = step.run
    if GITLEAKS_RELEASE_URL not in command or GITLEAKS_ARCHIVE not in command:
        violations[_PIN_UNLICENSED_ARM_DOWNLOAD] = (
            f"the licence-free arm must download {GITLEAKS_ARCHIVE} from "
            f"{GITLEAKS_RELEASE_URL}, got: {command!r}"
        )
    lines = _command_lines(command)
    verified = [
        position
        for position, line in enumerate(lines)
        if _SHA256SUM.search(line)
        and _SHA256_CHECK_MODE.search(line)
        and _SHA256_LITERAL.search(line)
    ]
    extracted = [position for position, line in enumerate(lines) if _ARCHIVE_EXTRACT.search(line)]
    invoked = [position for position, line in enumerate(lines) if _GITLEAKS_GIT.search(line)]
    if not verified:
        violations[_PIN_UNLICENSED_ARM_DIGEST] = (
            "the licence-free arm must verify the archive against a 64-lowercase-hex "
            f"sha256 literal with `sha256sum -c` before extracting it, got: {command!r}"
        )
    elif (extracted and verified[0] > extracted[0]) or (invoked and verified[0] > invoked[0]):
        violations[_PIN_UNLICENSED_ARM_DIGEST_ORDER] = (
            "the licence-free arm must verify the sha256 before it extracts or runs "
            f"the archive, got: {command!r}"
        )
    if not invoked:
        violations[_PIN_UNLICENSED_ARM_INVOCATION] = (
            "the licence-free arm must run the binary in git mode as "
            f"`gitleaks git <path>`, got: {command!r}"
        )
    else:
        invocation = _GITLEAKS_GIT.search(command)
        assert invocation is not None, f"the gitleaks git invocation vanished from {command!r}"
        if invocation.group("path").startswith("-"):
            violations[_PIN_UNLICENSED_ARM_INVOCATION] = (
                "the repository path must be positional after `gitleaks git`; it may "
                f"not be a flag, got: {command!r}"
            )
    if not _REDACT_FLAG.search(command):
        violations[_PIN_UNLICENSED_ARM_REDACT] = (
            "the licence-free arm must pass --redact so a finding is never printed "
            f"in clear, got: {command!r}"
        )
    if _SOURCE_FLAG.search(command):
        violations[_PIN_UNLICENSED_ARM_SOURCE] = (
            "`--source` is not a flag of the git subcommand in "
            f"{PINNED_GITLEAKS_VERSION}; the repository path is positional: {command!r}"
        )
    return violations


def _version_violations(
    environment: Mapping[str, str], steps: list[_WorkflowStep]
) -> dict[str, str]:
    """Report every way the engine version is declared twice or at the wrong level.

    Args:
        environment: The job-level ``env:`` mapping.
        steps: The job's parsed steps.

    Returns:
        Violation code to detail; empty when the version is pinned once.

    """
    violations: dict[str, str] = {}
    declared = environment.get("GITLEAKS_VERSION")
    if declared is None:
        violations[_PIN_VERSION_NOT_JOB_LEVEL] = (
            "the job must declare GITLEAKS_VERSION once at job level, so both arms "
            "run the same engine; it is declared at step level or not at all"
        )
    elif declared.strip("\"'") != PINNED_GITLEAKS_VERSION:
        violations[_PIN_VERSION_VALUE] = (
            f"GITLEAKS_VERSION must be {PINNED_GITLEAKS_VERSION!r}, got {declared!r}"
        )
    redeclared = [
        str(step.position + 1) for step in steps if "GITLEAKS_VERSION" in step.environment
    ]
    if redeclared:
        violations[_PIN_VERSION_REDECLARED] = (
            "GITLEAKS_VERSION must be declared once, at job level; step(s) "
            f"{', '.join(redeclared)} declare a second engine version"
        )
    return violations


def _arm_violations(steps: list[_WorkflowStep]) -> dict[str, str]:
    """Report every way the two secret-scan arms break their pinned guards.

    Args:
        steps: The job's parsed steps.

    Returns:
        Violation code to detail; empty when one licensed and one licence-free arm
        exist and their guards are complementary.

    """
    violations: dict[str, str] = {}
    licensed = [step for step in steps if step.uses == GITLEAKS_ACTION]
    unlicensed = [
        step
        for step in steps
        if step.run and _condition_expression(step.condition) == UNLICENSED_ARM_GUARD
    ]
    if len(licensed) != 1:
        violations[_PIN_LICENSED_ARM_COUNT] = (
            "exactly one step must run the licensed gitleaks action "
            f"({GITLEAKS_ACTION} # v3), found {len(licensed)}"
        )
    elif _condition_expression(licensed[0].condition) != LICENSED_ARM_GUARD:
        violations[_PIN_LICENSED_ARM_GUARD] = (
            "the licensed arm must run only when the licence is present "
            f"(`if: {LICENSED_ARM_GUARD}`), got {licensed[0].condition!r}"
        )
    if len(unlicensed) != 1:
        violations[_PIN_UNLICENSED_ARM_COUNT] = (
            "the job must run exactly one licence-free gitleaks CLI step, guarded by "
            f"`if: {UNLICENSED_ARM_GUARD}`, so a head without the licence still "
            f"scans; found {len(unlicensed)}"
        )
    else:
        violations.update(_unlicensed_arm_violations(unlicensed[0]))
    stray = [
        str(step.position + 1)
        for step in steps
        if "GITLEAKS_LICENSE" in _condition_expression(step.condition)
        and _condition_expression(step.condition) not in {LICENSED_ARM_GUARD, UNLICENSED_ARM_GUARD}
    ]
    if stray:
        violations[_PIN_GUARD_NOT_COMPLEMENTARY] = (
            "the two arms must guard the licence in opposite directions "
            f"({LICENSED_ARM_GUARD} / {UNLICENSED_ARM_GUARD}); step(s) "
            f"{', '.join(stray)} test it some other way"
        )
    return violations


def _strictness_violations(steps: list[_WorkflowStep]) -> dict[str, str]:
    """Report every way the job could turn a leak into a passing check-run.

    Args:
        steps: The job's parsed steps.

    Returns:
        Violation code to detail; empty when a leak still fails the job.

    """
    violations: dict[str, str] = {}
    ignoring = [
        str(step.position + 1)
        for step in steps
        if _condition_expression(step.continue_on_error) == "true"
    ]
    if ignoring:
        violations[_PIN_CONTINUE_ON_ERROR] = (
            "no secret-scan step may set continue-on-error: true — a leak must "
            f"publish a failed check-run; step(s) {', '.join(ignoring)} do"
        )
    forcing = [str(step.position + 1) for step in steps if _FORCED_SUCCESS.search(step.run)]
    if forcing:
        violations[_PIN_FORCED_SUCCESS] = (
            "no secret-scan step may end its command with `|| true`, which turns a "
            f"leak into a passing check-run; step(s) {', '.join(forcing)} do"
        )
    overriding = [str(step.position + 1) for step in steps if _EXIT_CODE_FLAG.search(step.run)]
    if overriding:
        violations[_PIN_EXIT_CODE] = (
            "the gitleaks CLI exit code must stay at its default (1) so a leak fails "
            f"the job; step(s) {', '.join(overriding)} override --exit-code"
        )
    return violations


def _secret_scan_violations(text: str) -> dict[str, str]:
    """Report every way a workflow breaks the two-arm secret-scan contract.

    The contract is fixed by the OP-153 decision card: the ``secret-scan`` job
    stays unconditional, carries the licence and the engine version once at job
    level, and runs one licensed action arm plus one licence-free CLI arm whose
    guards are complementary. Repository secrets never reach a
    ``dependabot[bot]``-triggered run, so an action-only job cannot scan a bot head.

    Args:
        text: Workflow YAML as written, so a synthetic workflow can be checked too.

    Returns:
        Violation code to detail; empty when every pin holds.

    """
    body = _workflow_job_body(text, SCAN_JOB_ID)
    if body is None:
        return {
            _PIN_JOB_MISSING: (
                f"the workflow must define the {SCAN_JOB_ID} job: its "
                f"{SCAN_JOB_NAME!r} check-run is a gating name (conventions §10.1 G3)"
            )
        }
    steps = _workflow_steps(body)
    if steps is None:
        return {
            _PIN_STEPS_MISSING: (f"the {SCAN_JOB_ID} job must declare a non-empty steps: sequence")
        }
    violations: dict[str, str] = {}
    name = _job_scalar(body, "name")
    if name != SCAN_JOB_NAME:
        violations[_PIN_JOB_NAME] = (
            f"the job name must be {SCAN_JOB_NAME!r} so the gating check-run "
            f"keeps its name (conventions §10.1 G3), got {name!r}"
        )
    condition = _job_scalar(body, "if")
    if condition is not None:
        violations[_PIN_JOB_CONDITIONAL] = (
            "the job must carry no job-level if:, so the check-run is published on "
            f"every head (conventions §10.1 G2/G3), got `if: {condition}`"
        )
    environment = _job_environment(body)
    licence = environment.get("GITLEAKS_LICENSE")
    if licence != GITLEAKS_LICENCE:
        violations[_PIN_LICENCE_NOT_JOB_LEVEL] = (
            f"the job must define GITLEAKS_LICENSE: {GITLEAKS_LICENCE} at job level, "
            "because `secrets` is not available in a step if:; got "
            f"{licence!r} (the licence must be one job-level env value)"
        )
    repeated = [str(step.position + 1) for step in steps if "GITLEAKS_LICENSE" in step.environment]
    if repeated:
        violations[_PIN_LICENCE_IN_STEP] = (
            "the licence must stay one job-level env value; step(s) "
            f"{', '.join(repeated)} declare GITLEAKS_LICENSE again"
        )
    violations.update(_version_violations(environment, steps))
    violations.update(_arm_violations(steps))
    violations.update(_strictness_violations(steps))
    return violations


def _template_value(value: str) -> str:
    """Normalise an environment value the way compose's env parser reads it.

    Compose strips an unquoted `` #…`` inline comment and one matching pair of
    surrounding quotes before the value reaches the container, so a quoted or
    commented placeholder is still a placeholder and a quoted literal is still a
    literal.

    Args:
        value: The value as written after ``=``.

    Returns:
        The value without its inline comment and its outer quotes.

    """
    stripped = _INLINE_COMMENT.sub("", value.strip())
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in _QUOTE_CHARACTERS:
        return stripped[1:-1]
    return stripped


def _is_placeholder(value: str) -> bool:
    """Report whether an environment value is a documented placeholder.

    An empty value or exactly one ``<angle-bracketed>`` token, judged on the
    value compose's env parser would read, so quoting and an inline comment are
    not mistaken for a working value. A named sentinel is not enough:
    ``example-password-2026`` contains ``example`` and is still a working
    credential the stack would start with.

    Args:
        value: The value as written after ``=``.

    Returns:
        True when the value is empty or one ``<angle-bracketed>`` token.

    """
    normalised = _template_value(value)
    return not normalised or _PLACEHOLDER_SEGMENT.fullmatch(normalised) is not None


def _load_compose_hardening_guard(repo_root: Path) -> Callable[[str], bool]:
    """Load the placeholder predicate the compose hardening guard applies.

    The definition lives in two modules: U7 polices ``.env.example`` without
    docker, and the integration guard needs the same predicate for its template
    pin. Loading the second one here lets a spec compare the two verdicts.

    Args:
        repo_root: Repository root.

    Returns:
        The ``is_placeholder`` predicate of the integration guard.

    """
    path = repo_root / "tests" / "integration" / "test_compose_hardening.py"

    assert path.is_file(), f"{path} must exist so the two guards can be compared"
    spec = importlib.util.spec_from_file_location("compose_hardening_guard", path)

    assert spec is not None and spec.loader is not None, f"{path} must be importable"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast("Callable[[str], bool]", module.__dict__["_is_placeholder"])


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

    @pytest.mark.parametrize(
        ("value", "is_placeholder"),
        [
            ("<minio-root-password>", True),
            ("<development|staging|production>", True),
            ("", True),
            ('"<minio-root-user>"', True),
            ("'<minio-root-password>'", True),
            ('""', True),
            ("<minio-root-password>  # choose a strong one", True),
            ("example", False),
            ("example-password-2026", False),
            ("todo-secret-2026", False),
            ("changeme123", False),
            ("<not-closed", False),
            ("x", False),
            ("***", False),
            ('"example-password-2026"', False),
            ("minioadmin", False),
        ],
    )
    def test_only_an_angle_bracketed_token_is_a_placeholder(
        self, value: str, is_placeholder: bool
    ) -> None:
        """A sentinel word or filler is not a placeholder: it can be a working value.

        MinIO accepts ``example-password-2026`` as a root password, so the
        definition accepts only an empty value or exactly one ``<angle-bracketed>``
        token. Quoting and an unquoted inline comment are stripped first: compose's
        env parser does the same, so they cannot turn a placeholder into a working
        value.
        """
        assert _is_placeholder(value) is is_placeholder

    def test_the_compose_guard_shares_this_placeholder_definition(self, repo_root: Path) -> None:
        """The compose hardening guard must judge placeholders exactly as U7 does.

        The predicate is defined in both guard modules; a silent divergence would
        let one lane accept a value the other rejects, which is how the template
        pin and the compose pin drift apart.
        """
        compose_guard = _load_compose_hardening_guard(repo_root)
        disagreements = [
            value
            for value in PLACEHOLDER_VALUE_MATRIX
            if compose_guard(value) is not _is_placeholder(value)
        ]

        assert disagreements == [], (
            "tests/integration/test_compose_hardening.py and this module must share one "
            f"placeholder definition; these values disagree: {disagreements}"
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


def _assert_no_violations(violations: Mapping[str, str], *codes: str) -> None:
    """Fail with the recorded detail when one of this spec's pins is broken.

    Args:
        violations: The code-to-detail map returned by ``_secret_scan_violations``.
        *codes: The violation codes the calling spec owns.

    """
    reported = [f"{code}: {violations[code]}" for code in codes if code in violations]
    assert reported == [], "; ".join(reported)


class TestSecretScanWorkflow:
    """U11 — the secret scan runs on every head, with or without the licence.

    A ``dependabot[bot]`` head never receives repository secrets, so the licensed
    action refuses to run there and the ``Secret scan (gitleaks)`` check-run — a
    gating name under conventions §10.1 G3 — fails on exactly the heads that edit
    ``.github/workflows``. These pins keep that check-run unconditional and give it
    a licence-free arm, so §9's "``gitleaks`` scans every PR" still holds, and a
    real leak still fails the job.
    """

    def test_the_secret_scan_job_keeps_the_gating_check_run_name(self, repo_root: Path) -> None:
        """The job must stay ``Secret scan (gitleaks)``, the name §10.1 G3 pins."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_JOB_MISSING, _PIN_JOB_NAME)

    def test_the_secret_scan_job_has_no_job_level_if(self, repo_root: Path) -> None:
        """No job-level ``if:`` may hide the check-run from a bot head."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_JOB_MISSING, _PIN_JOB_CONDITIONAL)

    def test_the_licence_is_a_job_level_environment_value(self, repo_root: Path) -> None:
        """Both arms must test one job-level ``GITLEAKS_LICENSE`` value."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_LICENCE_NOT_JOB_LEVEL)

    def test_no_step_declares_the_licence_itself(self, repo_root: Path) -> None:
        """The licence must stay one value, not be repeated inside a step."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_LICENCE_IN_STEP)

    def test_exactly_one_step_runs_the_licensed_gitleaks_action(self, repo_root: Path) -> None:
        """Exactly one step may use the pinned ``gitleaks-action``."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_LICENSED_ARM_COUNT)

    def test_the_licensed_arm_runs_only_when_the_licence_is_present(self, repo_root: Path) -> None:
        """The action step must be guarded by ``env.GITLEAKS_LICENSE != ''``."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_LICENSED_ARM_GUARD)

    def test_exactly_one_licence_free_arm_runs_without_the_licence(self, repo_root: Path) -> None:
        """Exactly one run step must be guarded by ``env.GITLEAKS_LICENSE == ''``."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_STEPS_MISSING, _PIN_UNLICENSED_ARM_COUNT)

    def test_the_two_arms_guard_the_licence_in_opposite_directions(self, repo_root: Path) -> None:
        """No third step may test the licence some other way."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_GUARD_NOT_COMPLEMENTARY)

    def test_the_licence_free_arm_downloads_the_pinned_release(self, repo_root: Path) -> None:
        """The fallback must fetch the archive from the ``v${GITLEAKS_VERSION}`` release."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(
            violations,
            _PIN_UNLICENSED_ARM_COUNT,
            _PIN_UNLICENSED_ARM_DOWNLOAD,
        )

    def test_the_licence_free_arm_verifies_the_sha256_before_extracting(
        self, repo_root: Path
    ) -> None:
        """The archive must be checked against a 64-hex literal before extraction."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(
            violations,
            _PIN_UNLICENSED_ARM_COUNT,
            _PIN_UNLICENSED_ARM_DIGEST,
            _PIN_UNLICENSED_ARM_DIGEST_ORDER,
        )

    def test_the_licence_free_arm_runs_gitleaks_git_with_redaction(self, repo_root: Path) -> None:
        """The fallback must scan the repository as ``gitleaks git <path> --redact``."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(
            violations,
            _PIN_UNLICENSED_ARM_COUNT,
            _PIN_UNLICENSED_ARM_INVOCATION,
            _PIN_UNLICENSED_ARM_SOURCE,
            _PIN_UNLICENSED_ARM_REDACT,
        )

    def test_the_engine_version_is_declared_once_at_job_level(self, repo_root: Path) -> None:
        """``GITLEAKS_VERSION: "8.30.1"`` must be a job-level value."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(
            violations,
            _PIN_VERSION_NOT_JOB_LEVEL,
            _PIN_VERSION_VALUE,
        )

    def test_the_licensed_arm_does_not_redeclare_the_engine_version(self, repo_root: Path) -> None:
        """No step may pin a second engine version of its own."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_VERSION_REDECLARED)

    def test_no_secret_scan_step_sets_continue_on_error(self, repo_root: Path) -> None:
        """A leak must never be absorbed by ``continue-on-error``."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_CONTINUE_ON_ERROR)

    def test_no_secret_scan_step_forces_success(self, repo_root: Path) -> None:
        """A leak must never be absorbed by a trailing ``|| true``."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_FORCED_SUCCESS)

    def test_the_gitleaks_exit_code_stays_at_its_default(self, repo_root: Path) -> None:
        """The CLI must keep exit code 1 for a finding, so the job fails."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_EXIT_CODE)
