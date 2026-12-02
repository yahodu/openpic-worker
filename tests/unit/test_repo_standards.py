"""Guard specs for the repository standard the worker is built on (OP-153).

Every spec in this module reads the artefact it polices instead of importing it,
so the standard can be specified before ``src/openpic_worker`` exists.

Each spec class owns its own numbered label, declared in its own docstring, so two
cards that add specs to different classes never share an append anchor.
Label discipline: ADR-0008; conventions §3.

Every guard is hermetic: it reads a file or runs a fixed command in the checkout,
never the network, a container daemon or the wall clock beyond a duration budget.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Collection, Mapping, Sequence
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
    "tests/conformance": "unit",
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

#: The workflow that carries the pull-request hygiene guards (conventions §10.1).
PR_CHECKS_WORKFLOW = ".github/workflows/pr-checks.yml"

#: The gating job whose job-level ``if:`` is an inline event filter, so a mutation
#: of that key's spelling has a real reachability reader to trip (§10.1 G3).
PR_TITLE_JOB_NAME = "PR title (conventional commits)"

#: The gating job whose job-level ``if:`` is a ``|`` block scalar, the shape a
#: reader must keep expanding while it learns the other key spellings.
BRANCH_NAME_JOB_NAME = "Branch name"

#: The workflow that publishes the deployable image on every push to main.
CD_WORKFLOW = ".github/workflows/cd.yml"

#: The job key and the check-run name of the CD image build.
CD_IMAGE_SCAN_JOB_ID = "build-image"
CD_IMAGE_SCAN_JOB_NAME = "Build & publish image"

#: The scan step the mutation controls anchor on. The pins find the step by its
#: action, so a rename here fails a control's anchor assert instead of silently
#: skipping the property it proves.
CD_IMAGE_SCAN_STEP_NAME = "Scan image for vulnerabilities"

#: The scanner action, which must be pinned to a commit and never to a tag.
CD_IMAGE_SCAN_ACTION = "aquasecurity/trivy-action"
_CD_IMAGE_SCAN_ACTION_SHA = re.compile(r"aquasecurity/trivy-action@[0-9a-f]{40}")

#: The severities the gate must fail on. Compared as a set, so order is free and
#: any added or removed severity fails.
CD_IMAGE_SCAN_SEVERITIES = frozenset({"CRITICAL", "HIGH"})

#: The vulnerability types the gate must cover, compared as a set for the same reason.
CD_IMAGE_SCAN_VULN_TYPES = frozenset({"os", "library"})

#: The inputs whose value the gate must keep, compared after one layer of quotes.
CD_IMAGE_SCAN_FIXED_INPUTS = {
    "scan-type": "image",
    "ignore-unfixed": "true",
    "exit-code": "1",
}

#: Inputs that would let the scan skip a finding instead of failing on it.
CD_IMAGE_SCAN_ALLOW_LIST_INPUTS = ("trivyignores", "ignorefile")

#: The only job-level ``if:`` the build job may carry: the Dockerfile probe that
#: skips an image build for a checkout that has none. No condition, or
#: ``if: true``, is the other acceptable form. Anything else can hold the build —
#: and with it the only vulnerability gate in ``CD`` — off a push to ``main``,
#: which reports the check-run as skipped, never failed.
CD_IMAGE_SCAN_JOB_GUARD = "needs.project.outputs.dockerfile == 'true'"

#: Ignore files the scanner reads from the working directory. Any of them silences
#: the gate without touching a workflow input, so the root must carry none.
TRIVY_IGNORE_FILES = (".trivyignore", ".trivyignore.yaml")

#: The document that names the merge-gate conditions and the G3 gating set.
CONVENTIONS_DOCUMENT = "docs/CONVENTIONS.md"

#: The document that recommends the required-status-check list to the operator.
CI_CD_DOCUMENT = ".github/CI-CD.md"

#: The heading whose first fenced block is that recommended list.
REQUIRED_CHECK_HEADING = "### Branch protection"

#: The directory whose files must declare every workflow and job a name mentions.
WORKFLOWS_DIRECTORY = ".github/workflows"

#: The workflow job, and its check-run name, whose lock judgement is pinned (G3).
LOCKFILE_JOB_NAME = "Lockfile consistency"
LOCKFILE_GATING_NAME = f"PR Checks / {LOCKFILE_JOB_NAME}"

#: The tool's own staleness test: it fails exactly when ``uv.lock`` is stale and
#: never rewrites the lock. ``--locked`` is the documented equivalent.
STALE_LOCK_CHECK_PATTERN = re.compile(r"uv\s+lock\s+--(?:check|locked)\b")

#: Shell syntax that replaces the staleness command's exit status when it shares
#: the line: ``||``/``&&``/``;`` chain a second command, ``|`` hands the status to
#: the pipe's last command, ``&`` detaches the command, and ``if``/``!`` select a
#: branch whose own status wins. Any of them turns a stale lock into a green run.
STALE_LOCK_SWALLOW_PATTERN = re.compile(r"[|&;]|\bif\b|\bthen\b|(?:^|\s)!")

#: The early exit the guard must keep while the project has no lock (bootstrap).
ABSENT_LOCKFILE_PATTERN = re.compile(r"(?:\[\s*!\s*-f\s+uv\.lock\s*\]|test\s+!\s*-f\s+uv\.lock)")

#: Turning errexit back off: ``set +e`` (also ``set +eu``) and the long spelling
#: ``set +o errexit``. Either one leaves a later command's status as the script's,
#: so a stale lock reports green even though ``set -e`` appears above it. The
#: match is anchored to command position on a comment- and quote-free copy of the
#: logical line (``_errexit_disablers``), so prose that merely mentions the rule —
#: a trailing comment, a quoted ``echo`` — does not redden the guard. A command
#: position is the start of the line, one of ``;``, ``&``, ``|``, ``(``, ``)``,
#: ``{`` or ``!``, or a reserved word the shell reads as the start of a command
#: (``if``, ``then``, ``elif``, ``else``, ``do``, ``while``, ``until``), so a
#: disablement inside a branch, a loop body or a ``case`` arm is seen too.
ERREXIT_DISABLE_PATTERN = re.compile(
    r"(?:^|[;&|({!)]|\b(?:if|then|elif|else|do|while|until)\b)"
    r"\s*set\s+\+(?:[a-z]*e[a-z]*|o\s+errexit)\b"
)

#: The handler statuses that turn a failing command into a green run: with ``set
#: -e`` on, a failing command runs the ``ERR`` trap and the handler's own status
#: becomes the script's, so a handler that reports success masks the failure.
ERREXIT_ZERO_STATUS_HANDLER = re.compile(r"(?:exit\s+0|true|:|return\s+0)")

#: ``trap`` in command position: at the start of a logical line or after one of
#: ``;``, ``&&``, ``||``, ``|``, ``(`` or ``{``. A ``trap`` written as another
#: command's argument (``echo trap``) installs no handler.
TRAP_COMMAND_PATTERN = re.compile(r"(?:^|[;&|({])\s*trap\b")

#: The opening line of a shell function definition, so a trap installed through a
#: function name is judged by the status its body ends on. The body may close on
#: the same line (``hexit() { exit 0; }``) or on a later logical line (``exit0()
#: {`` … ``}``), so the caller accumulates until the closing brace.
FUNCTION_DEFINITION_PATTERN = re.compile(
    r"^(?:function\s+)?(?P<name>[A-Za-z_]\w*)\s*(?:\(\s*\))?\s*\{(?P<body>.*)$"
)

#: The operators that chain one command to another inside a trap handler or a
#: function body. The shell returns the status of the last command it runs, so a
#: handler that ends on ``exit 0`` masks a failure however many commands precede
#: it.
HANDLER_COMMAND_SEPARATOR = re.compile(r"&&|\|\||;|\n")

#: The tokens that close a shell construct without running a command of their own.
#: A handler that ends on one of them returns the status of the construct the
#: token closes, so the segment before it is the command that decides the status:
#: ``if …; then exit 0; fi`` and ``{ rm -f x; exit 0; }`` mask, and judging ``fi``
#: or ``}`` instead reads them as report-only.
HANDLER_CLOSERS = frozenset({"fi", "done", "esac", ";;", "}"})

#: A reserved word that opens a command without being one. The shell runs the
#: command after it, so it is stripped before the status test
#: (``then exit 0`` reports success just as ``exit 0`` does).
HANDLER_RESERVED_PREFIX = re.compile(r"^(?:then|do|else|elif)\s+")

#: The name comparison the guard must no longer decide on: it cannot see whether
#: a ``pyproject.toml`` edit touched a dependency.
FILE_NAME_COMPARISON_FLAG = "--name-only"

#: The shipped body of the step that decides the lock, as the matrix base.
#: Shaped like ``.github/workflows/pr-checks.yml`` so a mutation row edits the
#: command the job really runs: the bootstrap early exit, then the stand-alone
#: staleness check. The rows read this text, never the file, so a mutated
#: workflow reddens the real-tree pin alone instead of every row at once.
_REFERENCE_LOCK_GUARD = (
    "set -euo pipefail\n"
    "\n"
    "if [ ! -f uv.lock ]; then\n"
    'echo "::notice::No uv.lock yet — skipping lockfile consistency check."\n'
    "exit 0\n"
    "fi\n"
    "\n"
    "uv lock --check"
)

#: A pyproject table no tool reads, so appending it cannot move the lock.
#: The mirror of PR #33's lint-only edit, which `uv lock --check` accepts.
DEPENDENCY_NEUTRAL_EDIT = '\n[tool.probe]\nnote = "a dependency-neutral pyproject edit"\n'

#: Timeout for one ``uv lock --check`` probe run.
_PROBE_TIMEOUT_SECONDS = 180

#: Paths a probe copy must not inherit: VCS state, the venv and tool caches.
_PROBE_IGNORED_PATHS = (
    ".git",
    ".venv",
    ".worktrees",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
)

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

#: The digest the release archives are checked against. A synthetic arm uses this
#: literal; the shipped workflow carries its own, which the pins never compare.
_GITLEAKS_ARCHIVE_DIGEST = "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"

#: A minimal workflow whose ``secret-scan`` job is the accepted two-arm shape, so
#: the classifier can be pinned on text instead of on the file the repository
#: ships. ``%(arm)s`` is the licence-free arm's run body, already indented.
_SYNTHETIC_WORKFLOW = """\
name: ci
on: pull_request
jobs:
  secret-scan:
    name: Secret scan (gitleaks)
    runs-on: ubuntu-latest
    timeout-minutes: 10
    permissions:
      contents: read
    env:
      GITLEAKS_LICENSE: %(licence)s
      GITLEAKS_VERSION: "%(version)s"
    steps:
      - name: Checkout (full history)
        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7
        with:
          fetch-depth: 0
          persist-credentials: false

      - name: gitleaks (licensed action)
        if: env.GITLEAKS_LICENSE != ''
        uses: %(action)s # v3

      - name: gitleaks (licence-free CLI)
        if: env.GITLEAKS_LICENSE == ''
        run: |
%(arm)s
"""

#: The literal ``run:`` marker the template writes, and the folded one a spec swaps
#: in to pin YAML's folding of a ``>`` scalar.
_SYNTHETIC_RUN_MARKER = "        run: |"
_FOLDED_RUN_MARKER = "        run: >-"

#: The reference licence-free arm, as the shipped workflow writes it: check the
#: archive against an inline digest, extract it, scan with full redaction, and end
#: on the scan so its exit code is the step's exit code.
_REFERENCE_ARM = (
    "set -euo pipefail\n"
    "curl --fail --silent --show-error --location \\\n"
    '  -o "$RUNNER_TEMP/gitleaks.tar.gz" \\\n'
    f'  "{GITLEAKS_RELEASE_URL}{GITLEAKS_ARCHIVE}"\n'
    f'echo "{_GITLEAKS_ARCHIVE_DIGEST}  $RUNNER_TEMP/gitleaks.tar.gz" | sha256sum -c -\n'
    'tar -xzf "$RUNNER_TEMP/gitleaks.tar.gz" -C "$RUNNER_TEMP" gitleaks\n'
    '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n'
)

#: The same arm written the other legitimate way: the digest goes to a checksum
#: file, and ``sha256sum --check`` reads it back. The literal and the check are on
#: different lines, which is still a verification done before the extraction.
_CHECKSUM_FILE_ARM = (
    "set -euo pipefail\n"
    "curl --fail --silent --show-error --location \\\n"
    '  -o "$RUNNER_TEMP/gitleaks.tar.gz" \\\n'
    f'  "{GITLEAKS_RELEASE_URL}{GITLEAKS_ARCHIVE}"\n'
    f'echo "{_GITLEAKS_ARCHIVE_DIGEST}  $RUNNER_TEMP/gitleaks.tar.gz"'
    ' > "$RUNNER_TEMP/gitleaks.sha256"\n'
    'sha256sum --check "$RUNNER_TEMP/gitleaks.sha256"\n'
    'tar -xzf "$RUNNER_TEMP/gitleaks.tar.gz" -C "$RUNNER_TEMP" gitleaks\n'
    '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n'
)

#: The comment-line arm: a note written directly above the invocation. In a folded
#: ``>`` body the note is scalar content, so the engine joins it onto the scan's
#: line and the shell comments the scan out; in a literal ``|`` body it is a shell
#: comment of its own, so the invocation stays alone on its line.
_NOTE_ABOVE_SCAN_ARM = 'echo start\n# note\n"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n'

#: The more-indented note arm: the note is written deeper than the body. YAML keeps
#: a more-indented line literal, breaks included, so the invocation below it stands
#: alone on its line; a reader that drops the line's indentation folds it into the
#: paragraph and reads the scan as commented out.
_DEEPER_NOTE_ABOVE_SCAN_ARM = (
    'echo start\n    # note\n"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n'
)

#: The note-after-the-scan arm: a note at the body's own indentation below the
#: invocation. A folded ``>`` body joins it to the scan's line as a trailing shell
#: comment, and the scan keeps its exit status; a literal ``|`` body hands the shell
#: the note as a comment of its own. Both styles run the scan, so both are legal.
_NOTE_AFTER_SCAN_ARM = '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n# note\n'

#: The more-indented note-after-the-scan arm: the note is written deeper than the
#: body, below the invocation. YAML keeps a more-indented line literal, both breaks
#: included, so the engine hands the shell the scan alone on its line and the note
#: as a comment line after it; the scan keeps the step's exit status. A reader that
#: refuses every line below the invocation refuses a legal arm.
_DEEPER_NOTE_AFTER_SCAN_ARM = '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n    # note\n'

_COVERAGE_FLOOR_PERCENT = 90
_LINE_LENGTH_LIMIT = 100
_MINIMUM_REASON_WORDS = 2
_SUBPROCESS_TIMEOUT_SECONDS = 180

#: The per-file table holds ignores too, so conventions §8 reaches its codes.
PER_FILE_IGNORES_HEADER = "[tool.ruff.lint.per-file-ignores]"

#: The table that holds the global ``ignore`` array, and the key it is written
#: under. The table also holds ``select``, whose members need no reason.
RUFF_LINT_HEADER = "[tool.ruff.lint]"
RUFF_IGNORE_KEY = "ignore"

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
#: An inline comment after a value; whitespace-separated so a `#` in a value stays.
_INLINE_COMMENT = re.compile(r"\s+#.*$")
#: The characters YAML, dotenv and TOML use to quote a scalar; one matching pair
#: may wrap it.
_QUOTE_CHARACTERS = frozenset({'"', "'"})
#: The unquoted characters besides whitespace that end a shell word, so a ``#``
#: after one of them begins a word and opens a comment (bash 3.1.2 Comments).
_COMMENT_METACHARACTERS = frozenset(";&|()<>")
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
_PIN_ABSORBER_TRAILER = "gitleaks-arm-absorber-trailer"
_PIN_UNLICENSED_ARM_REDACT_PARTIAL = "gitleaks-unlicensed-arm-redact-partial"

#: Violation codes reported by ``_cd_image_scan_violations``. Each spec names the
#: codes the contract item it pins owns, so a failure states the broken property.
_PIN_CD_SCAN_JOB_MISSING = "cd-image-scan-job-missing"
_PIN_CD_SCAN_STEP_COUNT = "cd-image-scan-step-count"
_PIN_CD_SCAN_ACTION_NOT_SHA_PINNED = "cd-image-scan-action-not-sha-pinned"
_PIN_CD_SCAN_SEVERITY = "cd-image-scan-severity"
_PIN_CD_SCAN_VULN_TYPE = "cd-image-scan-vuln-type"
_PIN_CD_SCAN_TYPE = "cd-image-scan-scan-type"
_PIN_CD_SCAN_IGNORE_UNFIXED = "cd-image-scan-ignore-unfixed"
_PIN_CD_SCAN_EXIT_CODE = "cd-image-scan-exit-code"
_PIN_CD_SCAN_IMAGE_REF = "cd-image-scan-image-ref-digest"
_PIN_CD_SCAN_BUILD_DIGEST_STEP = "cd-image-scan-build-digest-step"
_PIN_CD_SCAN_ALLOW_LIST_INPUT = "cd-image-scan-allow-list-input"
_PIN_CD_SCAN_CONTINUE_ON_ERROR = "cd-image-scan-continue-on-error"
_PIN_CD_SCAN_CONDITIONAL = "cd-image-scan-conditional"

#: A workflow scalar or mapping key: ``name: value``, at whatever indentation.
_WORKFLOW_KEY = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_-]*):(?P<value>.*)$")

#: The indentation of a job's own keys inside the ``jobs:`` mapping.
_JOB_KEY_INDENT = 4

#: A job-level key. YAML accepts whitespace before the colon, so ``if : false`` is
#: the same key as ``if: false``, and a quoted key is the same key again:
#: ``"if":`` and ``'if':`` both parse as ``if``. A job-level reader that matches
#: only the tight, bare spelling steps over the line — one space or one quote
#: pair then disarms a job silently. The quote group is optional but must close:
#: an unbalanced ``"if:`` is not a YAML key and stays unread rather than being
#: guessed at. ``_WORKFLOW_KEY`` stays strict for the step parser, whose
#: assertion turns an unparseable step line into a failure rather than a silence,
#: so only the job-level read is widened here.
_JOB_KEY = re.compile(
    r"^(?P<quote>[\"']?)(?P<key>[A-Za-z_][A-Za-z0-9_-]*)(?P=quote)\s*:(?P<value>.*)$"
)

#: The YAML markers that introduce a block scalar rather than an inline value.
_BLOCK_SCALAR_MARKERS = frozenset({"|", "|-", "|+", ">", ">-", ">+"})

#: The block scalar markers that fold their lines: a ``>`` scalar joins consecutive
#: lines with one space, so the engine hands the shell one command, while ``|``
#: keeps every newline.
_FOLDED_SCALAR_MARKERS = frozenset({">", ">-", ">+"})

#: One ``github.event_name`` comparison inside a job-level ``if:`` expression.
_EVENT_NAME_COMPARISON = re.compile(
    r"github\.event_name\s*(?P<operator>==|!=)\s*['\"]?(?P<event>[A-Za-z_][A-Za-z0-9_]*)['\"]?"
)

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

#: ``--redact`` carrying a percentage (gitleaks v8.30.1: bare ``--redact`` means
#: 100 %, ``--redact <n>`` and ``--redact=<n>`` mean ``n`` %). Anything below 100
#: prints a share of the findings in clear, so only the value form can weaken it.
_REDACT_PERCENTAGE = re.compile(r"(?<![\w-])--redact(?:=|\s+)(?P<percent>\d+)(?![.\w])")

#: What may follow the gitleaks invocation on its own line: flags and their
#: values. A shell control operator there (``;``, ``|``, ``&``, ``||``, ``&&``)
#: links a second command, which can take over the step's exit status, so
#: anything that is not a flag is refused — fail-closed, not a spellings list.
_INVOCATION_TRAILER = re.compile(r"(?:\s*--[A-Za-z0-9][A-Za-z0-9-]*(?:=\S+)?(?:\s+[^\s;|&]+)?)*\s*")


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


def _toml_array_lines(text: str, header: str, key: str) -> list[str]:
    """Return the written lines of one multi-line array inside a TOML table.

    A reason lives in a trailing comment, which TOML parsing discards, so the
    caller needs the lines. Only the array named by ``key`` is returned: a
    sibling array of the same table (``select``) carries codes too, and so does
    an array of another table (``[tool.ruff.lint.per-file-ignores]``), but
    neither declares this array's members.

    A one-line array (``ignore = ["D203", "D213"]``) returns no lines: its codes
    share one line, so a single trailing comment would reason all of them.
    Returning nothing makes the caller's "every code was seen" assertion fail,
    which is fail-closed rather than a silent pass.

    Args:
        text: TOML document as written.
        header: Exact table header the array belongs to.
        key: Array key inside that table.

    Returns:
        The array body lines in file order, stripped, without the brackets.

    """
    members: list[str] = []
    opening = False
    for line in _toml_table_lines(text, header):
        if not opening:
            name, separator, value = line.partition("=")
            if not separator or name.strip() != key or not value.strip().startswith("["):
                continue
            opening = True
            if "]" in value.strip()[1:]:
                return []
            continue
        if line.startswith("]"):
            break
        members.append(line)
    return members


def _split_comment(line: str) -> tuple[str, str | None]:
    """Split a line at the first ``#`` outside a quoted span.

    A key and its string values are quoted, and a glob may hold a ``#`` of its
    own (``"src/#gen/**"``). Splitting on the first ``#`` cuts inside the glob
    and reads the rest of the declaration as a reason, which already holds more
    than :data:`_MINIMUM_REASON_WORDS` words, so a reasonless declaration under
    such a glob would be accepted. Only a ``#`` outside the quoted spans starts
    the comment.

    Args:
        line: One stripped table-body line.

    Returns:
        The declaration part before the comment — the whole line when the line
        carries no comment — and the comment text without its ``#``, stripped,
        or ``None``.

    """
    quote = ""
    index = 0
    while index < len(line):
        character = line[index]
        if quote:
            if character == "\\" and quote == '"':
                index += 2
                continue
            if character == quote:
                quote = ""
        elif character in _QUOTE_CHARACTERS:
            quote = character
        elif character == "#":
            return line[:index], line[index + 1 :].strip()
        index += 1
    return line, None


def _trailing_comment(line: str) -> str | None:
    """Return the comment text after the first ``#`` outside a quoted span.

    The comment starts at the first ``#`` outside the quoted key and the quoted
    values; see :func:`_split_comment`, which owns that scan.

    Args:
        line: One stripped table-body line.

    Returns:
        The comment text without its ``#``, stripped, or ``None`` when the line
        carries no trailing comment.

    """
    return _split_comment(line)[1]


def _declared_code_tokens(line: str) -> list[str]:
    """Return the quoted rule codes a line declares as members of its list.

    The reason is a comment, and a comment may name a code it does not declare
    (``# ... also note "S101" here``). Only the member list before the first
    ``#`` outside a quoted span declares codes, so a mention in a reason can
    neither satisfy the "every code was seen" check nor inflate the own-line
    count.

    Args:
        line: One stripped table-body line.

    Returns:
        The quoted rule-code tokens in written order, e.g. ``['"S101"']``.

    """
    declaration, _ = _split_comment(line)
    return [match.group(0) for match in _RUFF_RULE_CODE.finditer(declaration)]


def _shared_code_lines(lines: list[str]) -> list[str]:
    """Return the lines whose member list declares more than one rule code.

    Conventions §8 gives every ignore a one-line reason, and a reason belongs to
    the declaration line, so a code must own its line: a code appended to a
    reasoned line would borrow that line's reason. The global ``ignore`` array
    and the per-file table read the same rule here, so the two guards cannot
    drift apart.

    Args:
        lines: Array or table body lines, as returned by
            :func:`_toml_array_lines` or :func:`_toml_table_lines`.

    Returns:
        The offending lines in file order.

    """
    return [line for line in lines if len(_declared_code_tokens(line)) > 1]


def _undeclared_codes(lines: list[str], codes: list[str]) -> list[str]:
    """Return the codes that no line declares as a member of its own list.

    "Seen" is a declaration, not a mention. A substring scan over the line
    proves nothing: the array opener (``ignore = ["S101",``) is not returned by
    :func:`_toml_array_lines`, so a comment elsewhere that happens to quote the
    code satisfied the scan while the code itself was never judged. Only the
    member list before the first ``#`` outside a quoted span declares a code.

    Args:
        lines: Array or table body lines, as returned by
            :func:`_toml_array_lines` or :func:`_toml_table_lines`.
        codes: The codes the document declares, as TOML parsed them.

    Returns:
        The codes with no declaring line, in ``codes`` order.

    """
    declared = {token for line in lines for token in _declared_code_tokens(line)}
    return [code for code in codes if f'"{code}"' not in declared]


def _unreasoned_code_lines(lines: list[str]) -> list[str]:
    """Return the ignore lines that carry a rule code and no reason of their own.

    Conventions §8 reaches every ignore, and a reason is a property of the
    *declaration line*: the same code may be ignored under a per-file glob or in
    another array, and a reason written there is not this declaration's reason.
    A line that carries no quoted rule code (an array opener) is not judged
    here, and a line that carries several codes is left to the caller's own-line
    rule, so each property has one owner.

    Args:
        lines: Array body lines, as returned by :func:`_toml_array_lines` or
            :func:`_toml_table_lines`.

    Returns:
        The offending lines in file order, each one either without a trailing
        ``# ...`` comment or with a reason shorter than
        :data:`_MINIMUM_REASON_WORDS` words.

    """
    unreasoned: list[str] = []
    for line in lines:
        if _RUFF_RULE_CODE.search(line) is None:
            continue
        reason = _trailing_comment(line)
        if reason is None or len(reason.split()) < _MINIMUM_REASON_WORDS:
            unreasoned.append(line)
    return unreasoned


def _unreasoned_per_file_lines(lines: list[str]) -> list[str]:
    """Return the per-file ignore lines that carry a rule code and no reason.

    Conventions §8 reaches every ignore, and an ignore is a ``(glob, code)``
    pair, so the reason is a property of the *line*: a code declared under a
    second glob needs its own reason even when the same code is reasoned
    elsewhere in the table. :func:`_unreasoned_code_lines` owns that decision,
    so the global ``ignore`` array and this table cannot drift apart, and its
    quoted-span scan keeps a ``#`` inside a glob from being read as the comment.

    Args:
        lines: Table body lines, as returned by :func:`_toml_table_lines`.

    Returns:
        The offending lines in file order, each one either without a trailing
        ``# ...`` comment or with a reason shorter than
        :data:`_MINIMUM_REASON_WORDS` words.

    """
    return _unreasoned_code_lines(lines)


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

    Only the keys the pinned contracts read are kept: the condition, the action,
    the command, the failure mode, the step id and its ``with:`` inputs. The step
    name is kept only so an attributed violation can point a maintainer at the
    line that carries the key; no pin compares it, so a renamed step is not a
    failure here, and any other key stays free.
    """

    position: int
    name: str | None
    condition: str | None
    uses: str | None
    run: str
    continue_on_error: str | None
    environment: Mapping[str, str]
    identifier: str | None
    with_inputs: Mapping[str, str]


def _strip_inline_comment(value: str) -> str:
    """Drop a trailing ``# comment`` from a workflow scalar.

    Args:
        value: Scalar text, with any trailing comment still attached.

    Returns:
        The scalar alone.

    """
    marker = value.find(" #")
    return value if marker < 0 else value[:marker].rstrip()


def _unquote_scalar(value: str) -> str:
    """Remove one matching pair of surrounding quotes from a workflow scalar.

    A workflow writes ``exit-code: "1"`` because YAML would otherwise read the
    value as a number, so the pin compares the scalar, not its quoting style.

    Args:
        value: Scalar text, already stripped of any inline comment.

    Returns:
        The scalar without one layer of surrounding quotes.

    """
    if len(value) >= 2 and value[0] == value[-1] and value[0] in _QUOTE_CHARACTERS:
        return value[1:-1]
    return value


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


def _job_scalars(body: list[str], key: str) -> list[str]:
    """Return every value the job sets for a job-level key, comments removed.

    The key is read with ``_JOB_KEY``, which accepts whitespace before the colon
    and a matching quote pair: ``if : ${{ false }}`` and ``"if": ${{ false }}``
    are the same YAML key as ``if: ${{ false }}`` and must not be read as an
    absent key.

    Every occurrence is returned, in body order: a mapping key is unique in YAML,
    so a repeated key is malformed and the caller must see both values instead of
    a first match that hides the one a parser keeps.

    Args:
        body: Job body lines, original indentation intact.
        key: The job-level key to read.

    Returns:
        The values, in the order the job declares them; empty when it sets none.

    """
    values: list[str] = []
    for line in body:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(line) - len(line.lstrip()) != _JOB_KEY_INDENT:
            continue
        match = _JOB_KEY.match(stripped)
        if match is not None and match.group("key") == key:
            values.append(_strip_inline_comment(match.group("value").strip()))
    return values


def _job_scalar(body: list[str], key: str) -> str | None:
    """Return a scalar the job sets at job level, comments removed.

    The key is read with ``_JOB_KEY``, so the spelling the reader accepts is the
    one ``_job_scalars`` documents.

    Args:
        body: Job body lines, original indentation intact.
        key: The job-level key to read.

    Returns:
        The first value, or ``None`` when the job does not set the key.

    """
    values = _job_scalars(body, key)
    return values[0] if values else None


def _job_condition(body: list[str]) -> str | None:
    """Return a job's job-level ``if:`` expression, with its block scalar expanded.

    A job-level ``if:`` decides whether the job runs at all, so it is the second
    half of a check-run's reachability. ``pr-checks.yml`` writes the bot carve-out
    as a ``|`` block and ``security.yml`` writes the event filters inline, so both
    shapes are folded into one expression instead of being read by shape.

    The key is read with ``_JOB_KEY`` at ``_JOB_KEY_INDENT``, the same reader and
    indentation ``_job_scalars`` uses, so every spelling that is the YAML key
    ``if`` (spaced colon, quoted key) is read here too. Reading only the tight,
    bare spelling turns a job filtered to ``push`` into an unconditional one,
    which is the reading the reachability spec treats as reporting on a pull
    request.

    A repeated job-level ``if:`` has no single condition: YAML keeps one value per
    key and a parser keeps the last duplicate, so reading only the first match can
    hide the event filter that actually takes effect. Every occurrence is therefore
    folded into one conjunction instead of one value being picked, and a one-key
    body still reads as that key's plain value.

    Args:
        body: Job body lines, original indentation intact.

    Returns:
        The condition with its continuation lines joined and comments removed; a
        repeated key joins every occurrence with ``&&``. ``None`` when the job sets
        no ``if:`` at job level.

    """
    conditions: list[str] = []
    for index, line in enumerate(body):
        if len(line) - len(line.lstrip()) != _JOB_KEY_INDENT:
            continue
        match = _JOB_KEY.match(line.strip())
        if match is None or match.group("key") != "if":
            continue
        value = _strip_inline_comment(match.group("value")).strip()
        if value not in _BLOCK_SCALAR_MARKERS:
            conditions.append(value)
            continue
        continuation: list[str] = []
        for following in body[index + 1 :]:
            inner = following.strip()
            if not inner:
                continue
            if len(following) - len(following.lstrip()) <= _JOB_KEY_INDENT:
                break
            continuation.append(_strip_inline_comment(inner))
        conditions.append(" ".join(continuation))
    if not conditions:
        return None
    return " && ".join(conditions)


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


def _fold_scalar_lines(lines: list[str]) -> str:
    r"""Join a folded ``>`` scalar's lines the way YAML folds them.

    In a ``>`` block, consecutive non-empty lines at the body's content indent
    (the first non-empty line's indent) are one paragraph and the engine hands
    the shell one line with a single space between them, so a prefix written on
    the line above an invocation still prefixes it. A more-indented line is
    literal in YAML: it keeps its own line, with the indentation beyond the
    content indent, and the next line starts a new paragraph. A blank line ends
    the paragraph too. A ``#`` line is a shell comment in a literal ``|`` body
    only: at the content indent of a ``>`` body it is scalar content, so
    ``# note command`` comments the command out and ``_parse_step`` keeps it for
    that reason.

    Args:
        lines: The run body's physical lines, one entry per line with its
            relative indent, empty for a blank line.

    Returns:
        The body after folding, paragraphs separated by a newline.

    """
    paragraphs: list[str] = []
    current: list[str] = []
    content_indent: int | None = None
    for line in lines:
        if not line.strip():
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        indent = len(line) - len(line.lstrip())
        if content_indent is None:
            content_indent = indent
        if indent > content_indent:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append(line[content_indent:])
            continue
        current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current))
    return "\n".join(paragraphs)


def _parse_step(position: int, lines: list[str]) -> _WorkflowStep:
    """Parse one step of a ``steps:`` sequence.

    The first line arrives already stripped of ``- `` and every continuation line
    is dedented by the step's own indentation, so a key at relative indentation 0
    belongs to the step and anything deeper belongs to that key's block.

    A ``>`` run body is folded here, because the engine joins its lines into one
    command; a ``|`` body keeps its newlines.

    Args:
        position: Zero-based position of the step in the sequence.
        lines: The step's lines, relative indentation preserved.

    Returns:
        The parsed step.

    """
    scalars: dict[str, str] = {}
    blocks: dict[str, list[str]] = {"env": [], "with": []}
    command_lines: list[str] = []
    folded = False
    mode: str | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if mode == "run" and stripped and folded:
                command_lines.append(line)
            elif mode == "run" and command_lines:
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
                folded = value in _FOLDED_SCALAR_MARKERS
            elif key in blocks:
                blocks[key] = []
            else:
                scalars[key] = value
            continue
        if mode == "run":
            command_lines.append(line if folded else stripped)
        elif mode in blocks:
            blocks[mode].append(stripped)
    command = _fold_scalar_lines(command_lines) if folded else "\n".join(command_lines)
    return _WorkflowStep(
        position=position,
        name=scalars.get("name"),
        condition=scalars.get("if"),
        uses=scalars.get("uses"),
        run=command.strip(),
        continue_on_error=scalars.get("continue-on-error"),
        environment=_mapping_entries(blocks["env"]),
        identifier=scalars.get("id"),
        with_inputs=_mapping_entries(blocks["with"]),
    )


def _mapping_entries(lines: list[str]) -> dict[str, str]:
    """Collect the ``key: value`` entries of a step-level mapping block.

    Args:
        lines: Stripped lines of the block, one entry per line.

    Returns:
        The block's entries, with any inline comment removed from each value.

    """
    entries: dict[str, str] = {}
    for line in lines:
        match = _WORKFLOW_KEY.match(line)
        if match is not None:
            entries[match.group("key")] = _strip_inline_comment(match.group("value").strip())
    return entries


def _workflow_steps(body: list[str]) -> list[_WorkflowStep] | None:
    """Parse the ``steps:`` sequence of a job.

    A comment line indented inside a step keeps its text, because a ``>`` run body
    reads it as scalar content; a comment at the step's own indentation is dropped.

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
                keep = stripped.startswith("#") and indent > key_indent
                current.append(line[key_indent:] if keep else "")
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
    # Strip only when one wrapper spans the whole value: a conjunction of
    # wrapped atoms also starts with `${{` and ends with `}}`.
    if text.startswith("${{") and text.find("}}") == len(text) - 2:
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


def _logical_command_lines(command: str) -> list[str]:
    r"""Split a run body into the logical lines the shell executes.

    A trailing backslash joins its line to the next one, so ``true || \`` and the
    invocation below it are one command and a prefix before them applies to the
    scan. The join drops the backslash and keeps both halves as written, because
    the shell removes only the backslash-newline pair. A run of two backslashes is
    one escaped backslash, so an even run ends the line: only an odd run continues
    it, because the last backslash is the pair the shell removes. A backslash with
    no line after it is kept, so an unterminated arm reads exactly as it is written.

    Args:
        command: The run body.

    Returns:
        One entry per logical line, blank lines dropped; a ``#`` line is kept,
        because a ``>`` body hands it to the shell as scalar content, and every
        caller judges it as shell code where that matters.

    """
    physical = _command_lines(command)
    logical: list[str] = []
    pending = ""
    for position, line in enumerate(physical):
        pending += line
        escapes = len(line) - len(line.rstrip("\\"))
        if escapes % 2 == 0 or position == len(physical) - 1:
            logical.append(pending)
            pending = ""
            continue
        pending = pending[:-1]
    return logical


def _shell_quote_end(line: str, start: int) -> int:
    r"""Return the index just past the quoted span that opens at ``start``.

    A ``"…"`` span honours a backslash escape; a ``'…'`` span is literal. An
    unterminated span runs to the end of the line, as the shell would consume it.

    Args:
        line: The logical command line.
        start: The index of the opening quote.

    Returns:
        The index one past the closing quote, or ``len(line)`` when none closes.

    """
    quote = line[start]
    index = start + 1
    while index < len(line):
        if quote == '"' and line[index] == "\\":
            index += 2
            continue
        if line[index] == quote:
            return index + 1
        index += 1
    return len(line)


def _opens_comment(text: str, position: int) -> bool:
    r"""Report whether the ``#`` at ``position`` opens a shell comment.

    Bash opens a comment where a ``#`` begins a word — at the start of the text,
    after unquoted whitespace, or after an unquoted metacharacter — because every
    other ``#`` is part of the word it sits in (``$#``, ``a#b``, ``${v#x}``).

    Args:
        text: A logical shell line, or a function body.
        position: The index of a ``#`` in ``text``.

    Returns:
        True when the rest of the line is prose the shell never runs.

    """
    return (
        position == 0
        or text[position - 1].isspace()
        or text[position - 1] in _COMMENT_METACHARACTERS
    )


def _shell_code(line: str) -> str:
    r"""Return one logical shell line as the shell runs it, quotes and comments aside.

    A ``#`` that starts a word opens a comment, so the shell never runs the rest of
    the line: the returned text ends where that comment starts, and everything after
    it is dropped. A quoted span is one argument, so a command word inside it is
    never executed, and a backslash escapes the character after it; both are replaced
    by spaces of the same width. A word starts at line start, after whitespace and
    after one of the metacharacters ``; & | ( ) < >``, so a note glued to a separator
    is prose too. Every position before the comment is preserved, so a caller can
    slice the line as written at a match position, and ``len(result)`` is where that
    comment starts.

    Args:
        line: One logical command line, comment and quotes still attached.

    Returns:
        The code the shell runs, cut at the first word-start comment, with quoted
        spans and escaped characters blanked to spaces of the same width.

    """
    code = list(line)
    index = 0
    while index < len(line):
        if line[index] == "\\":
            code[index] = " "
            if index + 1 < len(line):
                code[index + 1] = " "
            index += 2
            continue
        if line[index] in _QUOTE_CHARACTERS:
            end = _shell_quote_end(line, index)
            code[index:end] = " " * (end - index)
            index = end
            continue
        index += 1
    text = "".join(code)
    for position, character in enumerate(text):
        if character == "#" and _opens_comment(text, position):
            return text[:position]
    return text


def _stale_lock_swallowers(script: str) -> list[str]:
    r"""Return the logical lines that hand the staleness exit status to another command.

    The shell runs one command per logical line, so a backslash continuation is
    folded first: ``uv lock --check \`` on one line and ``|| echo ok`` on the next
    are one absorbed command, which a physical-line reader reports as two
    harmless halves.

    Args:
        script: A step's run body.

    Returns:
        The offending logical lines, as written.

    """
    return [
        line
        for line in _logical_command_lines(script)
        if STALE_LOCK_CHECK_PATTERN.search(line) and STALE_LOCK_SWALLOW_PATTERN.search(line)
    ]


def _errexit_disablers(script: str) -> list[str]:
    r"""Return the logical lines that turn errexit off in command position.

    The rule is positional, not a spelling list: ``set +…`` only counts where the
    shell runs it — at the start of a logical line or after ``;``, ``&&``,
    ``||``, ``|``, ``(`` or ``{``. Comments and quoted spans are blanked first,
    so prose that merely mentions the rule does not redden the guard, and a
    backslash continuation is folded first, so ``set \`` followed by ``+e`` is
    the command it becomes.

    Args:
        script: A step's run body.

    Returns:
        The offending logical lines, as written.

    """
    return [
        line
        for line in _logical_command_lines(script)
        if ERREXIT_DISABLE_PATTERN.search(_shell_code(line))
    ]


def _handler_commands(text: str) -> list[str]:
    """Split a handler body into the commands the shell runs, in order.

    The handler text is read as shell code before it is split: each physical
    line's comment is blanked first, so a ``;``, ``&&`` or ``||`` written in
    prose manufactures no segment.

    Args:
        text: A trap handler or a function body, without its braces.

    Returns:
        One entry per command, stripped; empty when the body runs nothing.

    """
    code = "\n".join(_shell_code(line) for line in text.split("\n"))
    return [part.strip() for part in HANDLER_COMMAND_SEPARATOR.split(code) if part.strip()]


def _reports_success(command: str) -> bool:
    """Report whether one command returns status 0 unconditionally.

    Args:
        command: One shell command, as written.

    Returns:
        True for ``exit 0``, ``true``, ``:`` and ``return 0``.

    """
    return ERREXIT_ZERO_STATUS_HANDLER.fullmatch(command) is not None


def _expansion_end(text: str, start: int) -> int:
    r"""Return the index just past the ``${…}`` expansion that opens at ``start``.

    Args:
        text: The text that holds the expansion.
        start: The index of the ``$`` that opens it.

    Returns:
        The index one past the brace that closes the expansion, or ``len(text)``
        when it never closes.

    """
    depth = 0
    index = start + 1
    while index < len(text):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return len(text)


def _function_body_end(text: str) -> int | None:
    r"""Return the index of the ``}`` that closes a function body, or ``None``.

    A ``}`` that belongs to a ``${…}`` expansion, to a quoted span or to a ``#``
    comment closes none of them, so a hook that reports an expansion
    (``echo "cleaning ${TMPDIR}"``) is read to its real closing brace instead of
    being truncated at the expansion, which would leave the body's last command
    unjudged.

    Args:
        text: A function's body, from the opening ``{`` to the end of its line, or
            further when the body closes on a later line.

    Returns:
        The index of the closing brace, or ``None`` when the text holds none.

    """
    index = 0
    while index < len(text):
        character = text[index]
        if character == "\\":
            index += 2
            continue
        if character in _QUOTE_CHARACTERS:
            index = _shell_quote_end(text, index)
            continue
        if character == "#" and _opens_comment(text, index):
            newline = text.find("\n", index + 1)
            if newline < 0:
                return None
            index = newline + 1
            continue
        if character == "$" and text.startswith("${", index):
            index = _expansion_end(text, index)
            continue
        if character == "}":
            return index
        index += 1
    return None


def _status_command(commands: list[str]) -> str:
    r"""Return the command whose status a handler body returns.

    The shell returns the status of the last command it runs, so a body that ends
    on a closer (``fi``, ``done``, ``esac``, ``}``) is judged on the segment the
    closer closes, and a reserved word that opens that segment (``then``, ``do``,
    ``else``, ``elif``) is stripped before the status test. Each command is read
    as shell code, its comment blanked, before it is judged, so a trailing note
    does not change the status the handler reports.

    Args:
        commands: The handler's commands, in order, as ``_handler_commands``
            returns them.

    Returns:
        The command that decides the status; empty when the body runs none.

    """
    pending = [code for command in commands if (code := _shell_code(command).strip())]
    while pending and pending[-1] in HANDLER_CLOSERS:
        pending.pop()
    return HANDLER_RESERVED_PREFIX.sub("", pending[-1]).strip() if pending else ""


def _zero_status_functions(logical: list[str]) -> set[str]:
    r"""Return the functions whose last command reports success.

    The body is accumulated across the logical lines until the brace that closes
    it, so the one-line ``hexit() { exit 0; }`` and the four-line ``exit0() {`` …
    ``}`` hook are judged alike: only the last command the body runs decides the
    status the trap returns. The closing brace is found by
    ``_function_body_end``, which ignores a ``}`` that belongs to a ``${…}``
    expansion, a quoted span or a comment, so a body that reports an expansion
    (``echo "cleaning ${TMPDIR}"``) is read whole instead of being truncated at
    the expansion.

    Args:
        logical: The script's logical command lines.

    Returns:
        The function names a zero-status ``ERR`` trap can name as its handler.

    """
    names: set[str] = set()
    position = 0
    while position < len(logical):
        definition = FUNCTION_DEFINITION_PATTERN.match(logical[position].strip())
        position += 1
        if definition is None:
            continue
        body = definition.group("body")
        while True:
            closing = _function_body_end(body)
            if closing is not None:
                body = body[:closing]
                break
            if position >= len(logical):
                break
            body += "\n" + logical[position]
            position += 1
        if _reports_success(_status_command(_handler_commands(body))):
            names.add(definition.group("name"))
    return names


def _errexit_maskers(script: str) -> list[str]:
    """Return the logical lines that install an ``ERR`` trap reporting success.

    With ``set -e`` on, a failing command runs the ``ERR`` trap, and the
    handler's own status becomes the script's. A handler that ends in ``exit 0``,
    ``true``, ``:`` or ``return 0`` therefore turns a stale lock into a green run
    without ever touching errexit. The handler is judged by the last command it
    runs, so a report-then-succeed list (``'rm -f x; exit 0'``) is refused like
    the bare spelling; a handler written as a function name is judged by the
    status that function's body ends on, one line or many.

    Args:
        script: A step's run body.

    Returns:
        The offending logical lines, as written.

    """
    logical = _logical_command_lines(script)
    zero_status = _zero_status_functions(logical)
    maskers: list[str] = []
    for line in logical:
        installation = TRAP_COMMAND_PATTERN.search(_shell_code(line))
        if installation is None:
            continue
        try:
            words = shlex.split(line[installation.end() - len("trap") :])
        except ValueError:
            # An unbalanced quote is not a handler this rule can judge.
            continue
        if "ERR" not in words[1:]:
            continue
        handler = next((word for word in words[1:] if word != "--"), "")
        commands = _handler_commands(handler)
        status = _status_command(commands)
        masks = _reports_success(status) or status in zero_status
        if masks:
            maskers.append(line)
    return maskers


def _later_commands(lines: list[str]) -> str | None:
    """Return the shell code a later line runs after the invocation.

    A line whose shell code is empty is a comment the shell never runs, so it
    cannot take the status the scan leaves behind. Only a line that still runs a
    command is a trailer.

    Args:
        lines: The logical lines below the invocation, as written.

    Returns:
        The later lines joined as written, or ``None`` when none of them runs a
        command.

    """
    if not any(_shell_code(line).strip() for line in lines):
        return None
    return "\n".join(lines)


def _absorber_operator(command: str) -> str | None:
    """Return the text that links another command to the gitleaks invocation.

    The rule is positional, not a spellings list: the invocation must be the whole
    of its own line, flags aside. A control operator before it (``true || …``,
    ``… && …``, ``cmd; …``, ``if …; then …``) short-circuits the scan, which then
    never runs while the step still exits 0; a control operator after it (``;``,
    ``||``, ``&&``, ``|``, ``&``) links a second command whose status replaces the
    scan's. ``true``, ``:``, ``exit 0`` and ``/bin/true`` are only the spellings
    seen in review. Backslash continuations are folded first, because the shell
    runs one logical line and a prefix on the half above the invocation is a
    prefix on the scan.

    Args:
        command: The step's run body.

    Returns:
        The offending text, or ``None`` when the invocation ends the arm and only
        its own flags follow it on its line.

    """
    lines = _logical_command_lines(command)
    invocations = [position for position, line in enumerate(lines) if _GITLEAKS_GIT.search(line)]
    if not invocations:
        return None
    last = invocations[-1]
    if last != len(lines) - 1:
        return _later_commands(lines[last + 1 :])
    invocation = _GITLEAKS_GIT.search(lines[last])
    assert invocation is not None, f"the gitleaks invocation vanished from {lines[last]!r}"
    prefix = lines[last][: invocation.start()].strip()
    if prefix:
        return prefix
    trailing = lines[last][invocation.end() :].strip()
    # ``_shell_code`` stops at a comment, so its length is where that comment starts.
    statement = trailing[: len(_shell_code(trailing))].rstrip()
    return None if _INVOCATION_TRAILER.fullmatch(statement) is not None else trailing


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
    literals = [position for position, line in enumerate(lines) if _SHA256_LITERAL.search(line)]
    checks = [
        position
        for position, line in enumerate(lines)
        if _SHA256SUM.search(line) and _SHA256_CHECK_MODE.search(line)
    ]
    extracted = [position for position, line in enumerate(lines) if _ARCHIVE_EXTRACT.search(line)]
    invoked = [position for position, line in enumerate(lines) if _GITLEAKS_GIT.search(line)]
    verified = checks[0] if checks and any(position <= checks[0] for position in literals) else None
    if verified is None:
        violations[_PIN_UNLICENSED_ARM_DIGEST] = (
            "the licence-free arm must verify the archive against a 64-lowercase-hex "
            "sha256 literal with `sha256sum -c` or `sha256sum --check`, inline or from a "
            f"checksum file, before extracting it; got: {command!r}"
        )
    elif (extracted and verified > extracted[0]) or (invoked and verified > invoked[0]):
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
    partial = [
        match.group(0)
        for match in _REDACT_PERCENTAGE.finditer(command)
        if int(match.group("percent")) < 100
    ]
    if partial:
        violations[_PIN_UNLICENSED_ARM_REDACT_PARTIAL] = (
            "`--redact` must redact everything: a percentage below 100 prints findings "
            "in clear, so pass bare `--redact` (100 %) or `--redact=100`; got "
            f"{partial[0]!r} in {command!r}"
        )
    operator = _absorber_operator(command)
    if operator is not None:
        violations[_PIN_ABSORBER_TRAILER] = (
            "the licence-free arm must keep the gitleaks invocation alone on its line: "
            "no command may precede it, because a control operator there (`true || …`) "
            "skips the scan while the step still exits 0, and nothing but its own flags "
            "may follow it, because a trailing command takes the step's exit status. The "
            "rule is positional and fail-closed, so a redirection, a pipe or a re-raising "
            f"handler after it is refused too; found {operator!r} in {command!r}"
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


def _continue_on_error_step(steps: list[_WorkflowStep]) -> _WorkflowStep | None:
    """Return the first step of the job that declares ``continue-on-error``.

    Args:
        steps: The job's parsed steps, in file order.

    Returns:
        The first step carrying the key, or ``None`` when no step declares one.

    """
    return next((step for step in steps if step.continue_on_error is not None), None)


def _step_absorber_detail(step: _WorkflowStep) -> str:
    """Describe a step-level ``continue-on-error`` and name the step carrying it.

    A key on a step other than the scanner still fails the pin: the check-run of
    this job has to redden on any failing step, and the key the scan must not
    carry is the same key. The detail names that step, so a maintainer is sent to
    the line that declares the key rather than to the job block, which declares
    nothing in this shape.

    Args:
        step: The step that declares the key.

    Returns:
        The violation detail for the offending step.

    """
    label = f"step {step.position + 1}"
    if step.name is not None:
        label = f"{label} (`{step.name}`)"
    return (
        f"{label} declares continue-on-error: the scan step itself declares none, but a "
        "step of the gating job that may fail without reddening its check-run carries the "
        "same key one edit away from covering the scan; it declares "
        f"{step.continue_on_error!r}"
    )


def _continue_on_error_detail(steps: list[_WorkflowStep], body: list[str]) -> str:
    """Describe the ``continue-on-error`` the gating job declares, at its own level.

    The reader that detects the key matches it at any indentation, so nothing the
    job declares can go unreported; this function decides only where to point the
    maintainer. A key at the job's own indentation is a job-level key, a key a
    step carries is that step's, and anything else is reported without a pointer
    rather than as a job-level key it is not.

    Args:
        steps: The job's parsed steps, in file order.
        body: The job body lines, original indentation intact.

    Returns:
        The violation detail.

    """
    job_value = _job_scalar(body, "continue-on-error")
    if job_value is not None:
        return (
            f"the {CD_IMAGE_SCAN_JOB_ID} job must not declare continue-on-error: a "
            "fixable CRITICAL/HIGH has to redden the gating check-run, and a job-level "
            "key absorbs the failing step just as a step-level one does; the job block "
            f"declares {job_value!r}"
        )
    absorber = _continue_on_error_step(steps)
    if absorber is not None:
        return _step_absorber_detail(absorber)
    return (
        "a continue-on-error key sits inside the gating job on a line this pin cannot "
        "attribute to the job or to one of its steps: the key must not appear anywhere "
        "inside the gating job"
    )


def _cd_image_scan_disarm_violations(
    scan: _WorkflowStep, steps: list[_WorkflowStep], body: list[str]
) -> dict[str, str]:
    """Report every way the scan step or its job is disarmed rather than failing.

    The pinned inputs say what the scan does; these two channels decide whether the
    step runs and whether its failure counts. A ``continue-on-error`` on either
    level, or an ``if:`` on either that can be false, keeps every input exactly as
    pinned and still reports ``CD`` green on a fixable finding. Each detail names
    the level the offending key sits at, because that level is where a maintainer
    has to look.

    A job-level ``if:`` declared more than once is reported as well: the key may
    appear once in a YAML mapping, and the condition that takes effect is chosen
    by the parser's duplicate rule, so neither a first-match nor a last-match read
    of the body can say whether the job runs. The check is scoped to ``if:``, the
    key this channel reads; a repeated key elsewhere in the job is out of scope.

    Args:
        scan: The parsed scanner step.
        steps: The job's parsed steps, so a key on another step can be attributed.
        body: The job body lines, so the job-level keys can be read.

    Returns:
        Violation code to detail; empty when the step runs unconditionally and its
        failure reddens the job.

    """
    violations: dict[str, str] = {}
    if scan.continue_on_error is not None:
        violations[_PIN_CD_SCAN_CONTINUE_ON_ERROR] = (
            "the scan step must not declare continue-on-error in any form (`false` "
            "included): the key buys nothing here, and one later edit turns the only "
            "gate on a fixable finding into a passing step; it declares "
            f"{scan.continue_on_error!r}"
        )
    elif _job_accepts_failure(body):
        violations[_PIN_CD_SCAN_CONTINUE_ON_ERROR] = _continue_on_error_detail(steps, body)
    if scan.condition is not None and _condition_expression(scan.condition) != "true":
        violations[_PIN_CD_SCAN_CONDITIONAL] = (
            "the scan step must run unconditionally (no `if:`, or `if: true`): a "
            "condition that can be false skips the only vulnerability gate in CD and "
            "reports the check-run as skipped, which is never a pass; it declares "
            f"{scan.condition!r}"
        )
    job_conditions = _job_scalars(body, "if")
    if len(job_conditions) > 1:
        violations[_PIN_CD_SCAN_CONDITIONAL] = (
            f"the {CD_IMAGE_SCAN_JOB_ID} job must not declare a job-level `if:` more "
            "than once: YAML makes a mapping key unique, so a repeated key is "
            "malformed and the condition that takes effect is decided by the "
            "parser's duplicate rule, not by this reader — a first match reports the "
            "Dockerfile probe while the build and its scan never run. The rule is "
            "scoped to a repeated `if:`; it declares "
            f"{job_conditions!r}"
        )
    elif job_conditions and _condition_expression(job_conditions[0]) not in {
        "true",
        CD_IMAGE_SCAN_JOB_GUARD,
    }:
        violations[_PIN_CD_SCAN_CONDITIONAL] = (
            f"the {CD_IMAGE_SCAN_JOB_ID} job may keep only the Dockerfile probe "
            f"(`if: {CD_IMAGE_SCAN_JOB_GUARD}`) or no condition at all: any other "
            "job-level `if:` can hold the build — and with it the scan — off a push to "
            f"main while CD still reports green; it declares {job_conditions[0]!r}"
        )
    return violations


def _cd_image_scan_violations(text: str) -> dict[str, str]:
    """Report every way a workflow disarms or blinds the CD image scan.

    ``CD`` is the workflow that publishes the deployable image, and this step is
    the only thing in it that fails on a fixable vulnerability. A gate that exits
    zero, ignores fixed findings too, scans only part of the image, reads the tag
    instead of the pushed digest or consults an allow-list is not the gate the
    workflow claims to run.

    Args:
        text: Workflow YAML as written, so a mutated copy can be checked too.

    Returns:
        Violation code to detail; empty when every pin holds.

    """
    body = _workflow_job_body(text, CD_IMAGE_SCAN_JOB_ID)
    if body is None:
        return {
            _PIN_CD_SCAN_JOB_MISSING: (
                f"the workflow must declare the {CD_IMAGE_SCAN_JOB_ID} job that builds "
                "and publishes the deployable image"
            )
        }
    steps = _workflow_steps(body)
    if steps is None:
        return {
            _PIN_CD_SCAN_STEP_COUNT: (
                f"the {CD_IMAGE_SCAN_JOB_ID} job must declare a steps: sequence with "
                f"exactly one {CD_IMAGE_SCAN_ACTION} scan"
            )
        }
    scans = [step for step in steps if (step.uses or "").startswith(f"{CD_IMAGE_SCAN_ACTION}@")]
    if len(scans) != 1:
        return {
            _PIN_CD_SCAN_STEP_COUNT: (
                f"the job must run exactly one {CD_IMAGE_SCAN_ACTION} step, found "
                f"{len(scans)}: {[step.uses for step in scans]}"
            )
        }
    scan = scans[0]
    inputs = scan.with_inputs
    violations: dict[str, str] = {}
    violations.update(_cd_image_scan_disarm_violations(scan, steps, body))
    uses = scan.uses or ""
    if _CD_IMAGE_SCAN_ACTION_SHA.fullmatch(uses) is None:
        violations[_PIN_CD_SCAN_ACTION_NOT_SHA_PINNED] = (
            "the scan action must be pinned to a 40-hex commit SHA, never a moving "
            f"tag or branch; got {uses!r}"
        )
    severities = {token.strip() for token in inputs.get("severity", "").split(",") if token.strip()}
    if severities != CD_IMAGE_SCAN_SEVERITIES:
        violations[_PIN_CD_SCAN_SEVERITY] = (
            f"severity must be exactly {sorted(CD_IMAGE_SCAN_SEVERITIES)}, so the gate "
            f"fails on a fixable finding of either; got {sorted(severities)}"
        )
    vuln_types = {
        token.strip() for token in inputs.get("vuln-type", "").split(",") if token.strip()
    }
    if vuln_types != CD_IMAGE_SCAN_VULN_TYPES:
        violations[_PIN_CD_SCAN_VULN_TYPE] = (
            f"vuln-type must be exactly {sorted(CD_IMAGE_SCAN_VULN_TYPES)}, so a library "
            f"finding fails the gate as a base-image finding does; got {sorted(vuln_types)}"
        )
    fixed_codes = {
        "scan-type": _PIN_CD_SCAN_TYPE,
        "ignore-unfixed": _PIN_CD_SCAN_IGNORE_UNFIXED,
        "exit-code": _PIN_CD_SCAN_EXIT_CODE,
    }
    for input_name, expected in CD_IMAGE_SCAN_FIXED_INPUTS.items():
        actual = _unquote_scalar(inputs.get(input_name, ""))
        if actual != expected:
            violations[fixed_codes[input_name]] = (
                f"the scan step must set {input_name}: {expected!r}, so a fixable "
                f"finding fails the workflow; it sets {actual!r}"
            )
    image_ref = inputs.get("image-ref", "")
    missing = [token for token in ("@", "steps.build.outputs.digest") if token not in image_ref]
    if missing:
        violations[_PIN_CD_SCAN_IMAGE_REF] = (
            "image-ref must scan the digest that was just pushed "
            f"(`${{{{ env.IMAGE_NAME }}}}@${{{{ steps.build.outputs.digest }}}}`); it is "
            f"missing {missing}, got {image_ref!r} — scanning the tag scans whatever "
            "the tag points at, not the artifact this run attested"
        )
    if not any(step.identifier == "build" for step in steps):
        violations[_PIN_CD_SCAN_BUILD_DIGEST_STEP] = (
            "some step in the job must declare `id: build`, because the scan reads "
            "steps.build.outputs.digest and an absent id resolves to an empty digest"
        )
    allow_list = sorted(set(inputs) & set(CD_IMAGE_SCAN_ALLOW_LIST_INPUTS))
    if allow_list:
        violations[_PIN_CD_SCAN_ALLOW_LIST_INPUT] = (
            "the scan step must declare no allow-list input "
            f"({sorted(CD_IMAGE_SCAN_ALLOW_LIST_INPUTS)}): it would skip the CVE the "
            f"gate exists to fail on; the step sets {allow_list}"
        )
    return violations


def _present_trivy_ignore_files(root: Path) -> list[str]:
    """Return the scanner ignore files the working directory carries.

    ``trivy`` reads ``.trivyignore`` and ``.trivyignore.yaml`` from its working
    directory without any workflow input naming them, so a file dropped at the
    root silences the gate in a diff that never touches ``cd.yml``. The check is
    a function of one directory so a spec can drive it over a throw-away tree
    that carries an ignore file, without planting one in this repository.

    Args:
        root: Directory the scan runs in, normally the repository root.

    Returns:
        The names from ``TRIVY_IGNORE_FILES`` that exist under ``root``.

    """
    return [name for name in TRIVY_IGNORE_FILES if (root / name).exists()]


def _mutate_workflow(text: str, old: str, new: str) -> str:
    """Replace the one occurrence of a known fragment, for a negative control.

    ``str.replace(old, new, 1)`` edits the *first* match, so a fragment that
    occurs more than once silently mutates a different job than the one the
    control names: the negative row then fails for the untouched job and the
    acceptance calibration, which asserts a code is absent, passes vacuously.
    The anchor must therefore be unique. A missing anchor and an ambiguous one
    are reported with different messages so a maintainer can tell which repair
    the control needs.

    Args:
        text: Workflow YAML as written.
        old: The exact fragment the control mutates; it must occur exactly once.
        new: The replacement that must make the predicate report a violation.

    Returns:
        The mutated workflow text.

    """
    occurrences = text.count(old)
    assert occurrences != 0, (
        f"the mutation target {old!r} is absent from the workflow, so this control "
        "would pass without proving that the predicate bites"
    )
    assert occurrences == 1, (
        f"the mutation target {old!r} occurs {occurrences} times, so replacing the "
        "first occurrence would mutate a different job than the one this control "
        "names; anchor the control on a fragment only the tested job carries"
    )
    return text.replace(old, new, 1)


def _assert_cd_scan_pins(repo_root: Path, *codes: str) -> None:
    """Fail when one of the owned CD image-scan pins is broken.

    The structural codes travel with every spec: a workflow that dropped the job
    or the scan step would otherwise let an input pin pass by never being reached.

    Args:
        repo_root: Checkout to read the workflow from.
        *codes: The violation codes the calling spec owns.

    """
    violations = _cd_image_scan_violations(_read(repo_root, CD_WORKFLOW))
    _assert_no_violations(
        violations,
        _PIN_CD_SCAN_JOB_MISSING,
        _PIN_CD_SCAN_STEP_COUNT,
        *codes,
    )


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


def _synthetic_scan_workflow(arm: str | None = None) -> str:
    """Return workflow text whose ``secret-scan`` job is the accepted two-arm shape.

    The text never reaches the filesystem: it is handed straight to
    ``_secret_scan_violations``, so the classifier is pinned independently of the
    workflow the repository ships and stays pinned when that file changes.

    Args:
        arm: The licence-free arm's run body; the reference body when omitted.

    Returns:
        Workflow YAML as text, indented like a real workflow file.

    """
    body = _REFERENCE_ARM if arm is None else arm
    indented = "\n".join(
        f"          {line}" if line else "" for line in body.strip("\n").splitlines()
    )
    return _SYNTHETIC_WORKFLOW % {
        "action": GITLEAKS_ACTION,
        "licence": GITLEAKS_LICENCE,
        "version": PINNED_GITLEAKS_VERSION,
        "arm": indented,
    }


def _folded_scan_workflow(arm: str | None = None) -> str:
    r"""Return the synthetic workflow with a folded ``run: >-`` licence-free arm.

    ``_SYNTHETIC_WORKFLOW`` writes the arm as a literal ``|`` block, so the folded
    variant swaps that one marker: YAML then joins the arm's consecutive lines with
    a space, which is the reading the shipped ``ci.yml`` relies on at its own
    ``run: >-`` step. Swapping the marker in the template keeps the product text out
    of the spec.

    Args:
        arm: The licence-free arm's run body; the reference body when omitted.

    Returns:
        Workflow YAML as text whose licence-free arm is a folded scalar.

    """
    text = _synthetic_scan_workflow(arm)
    occurrences = text.count(_SYNTHETIC_RUN_MARKER)
    assert occurrences == 1, (
        "the template must carry exactly one literal run marker for the folded variant "
        f"to swap, got {occurrences} in {text!r}"
    )
    return text.replace(_SYNTHETIC_RUN_MARKER, _FOLDED_RUN_MARKER)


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


def _workflow_job_blocks(text: str) -> dict[str, list[str]]:
    """Group a workflow file into ``job id -> its raw lines``.

    Only the indentation YAML guarantees is used: ``jobs:`` at column 0 and each
    job id at column 2. That is enough to scope a guard to one job without a YAML
    parser, and it keeps the pinned text readable when a reviewer compares it by
    hand.

    Args:
        text: Workflow YAML as written.

    Returns:
        One entry per job, in file order, each including its id line.

    """
    blocks: dict[str, list[str]] = {}
    job_id: str | None = None
    buffer: list[str] = []
    collecting = False
    for line in text.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if not collecting:
            collecting = stripped == "jobs:" and indent == 0
            continue
        if stripped and not stripped.startswith("#") and indent == 0:
            break
        if stripped and not stripped.startswith("#") and indent == 2 and stripped.endswith(":"):
            if job_id is not None:
                blocks[job_id] = buffer
            job_id = stripped[:-1]
            buffer = [line]
            continue
        if job_id is not None:
            buffer.append(line)
    if job_id is not None:
        blocks[job_id] = buffer
    return blocks


def _workflow_job_name(block: list[str]) -> str | None:
    """Return the ``name:`` a job block declares, if any.

    Args:
        block: Raw lines of one job, as ``_workflow_job_blocks`` returns them.

    Returns:
        The job's check-run name, or ``None`` when it declares none.

    """
    for line in block[1:]:
        stripped = line.strip()
        if stripped.startswith("name:") and len(line) - len(line.lstrip(" ")) == 4:
            return stripped[len("name:") :].strip().strip("\"'")
    return None


def _workflow_display_name(text: str) -> str | None:
    """Return the workflow-level ``name:`` a workflow file declares, if any.

    Every check-run a workflow reports is prefixed with this name, so it is the
    workflow half of a ``<workflow> / <job>`` gating name. Only a document-root
    key sits at column 0 and every block scalar's content is indented, so the
    first column-0 ``name:`` is the workflow name and no YAML parser is needed.

    Args:
        text: Workflow YAML as written.

    Returns:
        The workflow name, or ``None`` when the file declares none.

    """
    for line in text.splitlines():
        if not line.strip() or line.startswith((" ", "\t", "#")):
            continue
        entry = _WORKFLOW_KEY.match(line)
        if entry is not None and entry.group("key") == "name":
            value = entry.group("value")
            return cast("str", value).strip().strip("\"'")
    return None


def _job_block_by_name(text: str, name: str) -> list[str]:
    """Return the job block whose check-run name is ``name``.

    Args:
        text: Workflow YAML as written.
        name: The check-run name the job must declare.

    Returns:
        The job's raw lines.

    """
    blocks = _workflow_job_blocks(text)
    declared: list[str] = []
    for block in blocks.values():
        job_name = _workflow_job_name(block)
        if job_name == name:
            return block
        if job_name is not None:
            declared.append(job_name)
    message = (
        f"{PR_CHECKS_WORKFLOW} must declare a job named '{name}'; it declares {sorted(declared)}"
    )
    raise AssertionError(message)


def _workflow_job_names_by_workflow(repo_root: Path) -> dict[str, set[str]]:
    """Map each workflow's display name to the check-run names its jobs declare.

    A check-run is addressed as ``<workflow> / <job>`` and two workflows may
    declare the same job name, so the workflow half has to come from the file's
    own ``name:``; matching the job name alone would accept the wrong file.

    Args:
        repo_root: Repository root.

    Returns:
        One entry per workflow file that declares a name, mapped to the ``name:``
        of each of its jobs.

    """
    directory = repo_root / WORKFLOWS_DIRECTORY
    declarations: dict[str, set[str]] = {}
    for workflow_path in sorted([*directory.glob("*.yml"), *directory.glob("*.yaml")]):
        text = workflow_path.read_text(encoding="utf-8")
        workflow_name = _workflow_display_name(text)
        if workflow_name is None:
            continue
        job_names: set[str] = set()
        for block in _workflow_job_blocks(text).values():
            job_name = _workflow_job_name(block)
            if job_name is not None:
                job_names.add(job_name)
        declarations[workflow_name] = job_names
    return declarations


def _workflow_events(text: str) -> frozenset[str]:
    """Return the events a workflow's document-root ``on:`` block lists.

    A check-run only appears on a head that triggers its workflow, so the trigger
    set is the first half of reachability. Only the indentation YAML guarantees is
    used: ``on:`` at column 0 and one event key at the same next indentation, the
    way ``_workflow_job_blocks`` reads ``jobs:``. The flow form
    ``on: [push, pull_request]`` is read as its scalar words.

    Args:
        text: Workflow YAML as written.

    Returns:
        The event names; empty when the file declares no ``on:`` block.

    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not line.strip() or line.startswith((" ", "\t", "#")):
            continue
        match = _WORKFLOW_KEY.match(line)
        if match is None or match.group("key") != "on":
            continue
        inline = _strip_inline_comment(match.group("value")).strip()
        if inline:
            return frozenset(re.findall(r"[A-Za-z_][A-Za-z0-9_-]*", inline))
        events: set[str] = set()
        event_indent: int | None = None
        for following in lines[index + 1 :]:
            inner = following.strip()
            if not inner or inner.startswith("#"):
                continue
            indent = len(following) - len(following.lstrip(" "))
            if indent == 0:
                break
            if event_indent is None:
                event_indent = indent
            if indent != event_indent:
                continue
            event = _WORKFLOW_KEY.match(inner)
            if event is not None:
                events.add(event.group("key"))
        return frozenset(events)
    return frozenset()


def _document_on_block(lines: Sequence[str]) -> list[tuple[int, str]]:
    """Return the document-root ``on:`` block's lines with their indent.

    Args:
        lines: Workflow lines, original indentation intact.

    Returns:
        Every non-empty, non-comment line between the column-0 ``on:`` key and
        the next column-0 line.

    """
    on_index = next(
        (
            index
            for index, line in enumerate(lines)
            if not line.startswith((" ", "\t", "#"))
            and (match := _WORKFLOW_KEY.match(line)) is not None
            and match.group("key") == "on"
        ),
        None,
    )
    if on_index is None:
        return []
    block: list[tuple[int, str]] = []
    for line in lines[on_index + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            break
        block.append((indent, stripped))
    return block


def _event_option_lines(block: Sequence[tuple[int, str]], event: str) -> list[tuple[int, str]]:
    """Return one event's own lines inside an ``on:`` block, options included.

    The block's first indentation is the event keys' depth, and an event's lines
    run until the next key at that depth, so an option under a sibling event is
    never read as this event's.

    Args:
        block: The ``on:`` block's lines, as ``_document_on_block`` returns them.
        event: The event key to read, for example ``pull_request``.

    Returns:
        The event's own lines; empty when it is not declared or has no options.

    """
    if not block:
        return []
    event_indent = block[0][0]
    position = next(
        (
            offset
            for offset, (indent, line) in enumerate(block)
            if indent == event_indent
            and (match := _WORKFLOW_KEY.match(line)) is not None
            and match.group("key") == event
        ),
        None,
    )
    if position is None:
        return []
    end = next(
        (offset for offset in range(position + 1, len(block)) if block[offset][0] <= event_indent),
        len(block),
    )
    return list(block[position + 1 : end])


def _option_value(
    lines: Sequence[tuple[int, str]], offset: int, option_indent: int, inline: str
) -> str:
    """Return an option's value, reading a block sequence as its joined items.

    Args:
        lines: The event's own lines.
        offset: Position of the option's key among them.
        option_indent: The depth the event's options share.
        inline: The key's inline value, empty for a block sequence.

    Returns:
        The inline value, or the comma-joined items of the block sequence below
        the key.

    """
    if inline:
        return inline
    items: list[str] = []
    for deeper, line in lines[offset + 1 :]:
        if deeper < option_indent:
            break
        if line.startswith("- "):
            items.append(line[2:].strip())
        elif deeper == option_indent:
            break
    return ", ".join(item for item in items if item)


def _trigger_options(text: str, event: str) -> dict[str, str]:
    """Return one ``on:`` event's own option block, keyed by option name.

    A trigger's own keys decide *when* the workflow runs: ``paths:`` and
    ``paths-ignore:`` decide which file changes a run sees and ``types:`` replaces
    GitHub's default activity set. YAML bounds an option's indentation only to
    "deeper than its event key", so the options are read at the block's first
    depth below the event key, whatever step width the block uses. A block
    sequence (``types:`` above ``- opened`` lines) is read as its comma-joined
    items, so a list that keeps ``opened`` stays reachable and one that drops it
    is refused with the list it declares.

    Args:
        text: Workflow YAML as written.
        event: The ``on:`` event key whose block to read, for example
            ``pull_request``.

    Returns:
        One entry per option key in that event's block; empty when the workflow
        declares no such event.

    """
    own = _event_option_lines(_document_on_block(text.splitlines()), event)
    if not own:
        return {}
    option_indent = min(indent for indent, _ in own)
    options: dict[str, str] = {}
    for offset, (indent, line) in enumerate(own):
        match = _WORKFLOW_KEY.match(line)
        if indent != option_indent or match is None:
            continue
        inline = _strip_inline_comment(match.group("value")).strip()
        options[match.group("key")] = _option_value(own, offset, option_indent, inline)
    return options


def _pull_request_trigger_refusal(text: str) -> str | None:
    """Say why a workflow's ``pull_request:`` trigger skips PR heads.

    A workflow that lists ``pull_request:`` still misses heads when that trigger
    filters on paths or narrows the activity ``types:``, so listing the event is
    not yet reachability.

    Args:
        text: Workflow YAML as written.

    Returns:
        Why the trigger cannot report a check on every PR head, or ``None`` when
        it can.

    """
    options = _trigger_options(text, "pull_request")
    for key in ("paths", "paths-ignore"):
        if key in options:
            return (
                f"its `pull_request:` trigger declares `{key}: {options[key]}`, so the "
                "workflow skips every PR head the filter does not match"
            )
    narrowed = options.get("types")
    if narrowed is not None and "opened" not in re.findall(r"[A-Za-z_][A-Za-z0-9_-]*", narrowed):
        return (
            f"its `pull_request:` trigger narrows `types:` to {narrowed}, which drops "
            "`opened`, so the workflow never runs for a newly opened PR"
        )
    return None


@dataclass(frozen=True)
class _WorkflowDeclaration:
    """When one workflow's jobs can report a check-run.

    Attributes:
        events: The events named by the document-root ``on:`` block.
        conditions: One entry per job check-run name, holding the job-level
            ``if:`` of every job that declares that name — a tuple so two jobs
            cannot share a name and silently hide one condition behind the other.

    """

    events: frozenset[str]
    conditions: Mapping[str, tuple[str | None, ...]]


def _workflow_texts(repo_root: Path) -> dict[str, str]:
    """Map each workflow's display name to the file's own text.

    The reachability guard reads a workflow's triggers and its jobs' conditions
    from one file. Handing it texts instead of a checkout lets a probe edit one
    file in memory, so the shipped workflows are never mutated and two probes
    cannot leak into each other.

    Args:
        repo_root: Repository root.

    Returns:
        One entry per workflow file that declares a document-root ``name:``; a
        file without one cannot own a check-run and is skipped.

    """
    directory = repo_root / WORKFLOWS_DIRECTORY
    texts: dict[str, str] = {}
    for workflow_path in sorted([*directory.glob("*.yml"), *directory.glob("*.yaml")]):
        text = workflow_path.read_text(encoding="utf-8")
        workflow_name = _workflow_display_name(text)
        if workflow_name is not None:
            texts[workflow_name] = text
    return texts


def _declarations_from_texts(
    workflows: Mapping[str, str],
) -> dict[str, _WorkflowDeclaration]:
    """Map each workflow's text to its triggers and job conditions.

    Args:
        workflows: Workflow texts, keyed by the document-root ``name:`` each one
            declares.

    Returns:
        One entry per workflow, holding the events its ``on:`` block lists and,
        per job check-run name, the job-level ``if:`` of every job that declares
        that name.

    """
    declarations: dict[str, _WorkflowDeclaration] = {}
    for workflow_name, text in workflows.items():
        conditions: dict[str, list[str | None]] = {}
        for block in _workflow_job_blocks(text).values():
            job_name = _workflow_job_name(block)
            if job_name is not None:
                conditions.setdefault(job_name, []).append(_job_condition(block))
        declarations[workflow_name] = _WorkflowDeclaration(
            events=_workflow_events(text),
            conditions={name: tuple(entries) for name, entries in conditions.items()},
        )
    return declarations


def _workflow_declarations(repo_root: Path) -> dict[str, _WorkflowDeclaration]:
    """Map each workflow's display name to its triggers and job conditions.

    A ``<workflow> / <job>`` gating name is reachable only when the workflow runs
    on a pull request and the job does not filter itself out, so both halves are
    read from the same file that owns the check-run.

    Args:
        repo_root: Repository root.

    Returns:
        One entry per workflow file that declares a name; a file without a
        document-root ``name:`` cannot own a check-run and is skipped.

    """
    return _declarations_from_texts(_workflow_texts(repo_root))


def _split_top_level(expression: str, operator: str) -> list[str]:
    """Split a boolean expression on one operator, outside quotes and brackets.

    Args:
        expression: A GitHub expression, with or without its ``${{ }}`` wrapper.
        operator: The boolean operator to split on, ``||`` or ``&&``.

    Returns:
        The operands, in written order; one entry when the operator is absent.

    """
    parts: list[str] = []
    depth = 0
    quote = ""
    start = 0
    index = 0
    while index < len(expression):
        char = expression[index]
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif expression.startswith("${{", index):
            depth += 1
            index += 3
            continue
        elif expression.startswith("}}", index) and depth:
            depth -= 1
            index += 2
            continue
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif depth == 0 and expression.startswith(operator, index):
            parts.append(expression[start:index])
            index += len(operator)
            start = index
            continue
        index += 1
    parts.append(expression[start:])
    return parts


def _matched_paren_inner(text: str) -> str | None:
    """Return the inside of a parenthesis pair that spans the whole text.

    Only a ``(`` whose matching ``)`` is the last character wraps the whole
    expression; peeling any other pair would join the head of one group to the
    tail of another, so ``(A) || (B)`` stays intact and is split at its operator.

    Args:
        text: A stripped expression that may be wrapped in one parenthesis pair.

    Returns:
        The text inside the outer pair, or ``None`` when nothing wraps it all.

    """
    if not text.startswith("("):
        return None
    depth = 0
    quote = ""
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
            if depth == 0:
                return text[1:-1].strip() if index == len(text) - 1 else None
    return None


def _atom_value(atom: str) -> bool | None:
    """Return a condition's constant truth value, or ``None`` when it has none.

    GitHub's expression language accepts a ``${{ }}`` wrapper around a value, a
    parenthesis around a compound and either case for a boolean literal, so
    ``FALSE``, ``(false)``, ``${{ false }}``, ``(false && true)`` and ``!true``
    all normalise to a constant before the disarm rule judges them. A boolean
    compound is read with ``&&``/``||`` inside the atom, so a parenthesised or
    wrapped compound reaches the literals it encloses. Anything that is not
    provably constant yields ``None``: the rule refuses only what it can read.

    Args:
        atom: A boolean expression, with or without wrappers.

    Returns:
        The expression's constant value, or ``None`` when it has none.

    """
    text = atom.strip()
    while True:
        if text.startswith("${{") and text.find("}}") == len(text) - 2:
            text = text[3:-2].strip()
            continue
        matched = _matched_paren_inner(text)
        if matched is None:
            break
        text = matched
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    disjuncts = _split_top_level(text, "||")
    if len(disjuncts) > 1:
        values = [_atom_value(part) for part in disjuncts]
        return (
            True
            if any(value is True for value in values)
            else False
            if all(value is False for value in values)
            else None
        )
    conjuncts = _split_top_level(text, "&&")
    if len(conjuncts) > 1:
        values = [_atom_value(part) for part in conjuncts]
        return (
            False
            if any(value is False for value in values)
            else True
            if all(value is True for value in values)
            else None
        )
    if text.startswith("!"):
        inner = _atom_value(text[1:])
        return None if inner is None else not inner
    return None


def _constant_false(condition: str) -> bool:
    """Report whether a job-level ``if:`` normalises to a literal false.

    A job-level ``if:`` that never evaluates true reports the gating check as
    ``SKIPPED`` on every head, which conventions §10.1 G2 never accepts as a pass.
    ``false``, ``${{ false }}``, ``(false)``, ``FALSE``, ``!true`` and a conjunction
    that starts from false are the same disarm, and none of them names
    ``github.event_name``, so an event-filter reader cannot see any of them.

    Args:
        condition: A job-level ``if:`` expression.

    Returns:
        True when every ``||`` branch contains a literal false conjunct.

    """
    expression = _condition_expression(condition)
    return bool(expression) and all(
        any(_atom_value(atom) is False for atom in _split_top_level(disjunct, "&&"))
        for disjunct in _split_top_level(expression, "||")
    )


def _pull_request_refusal(condition: str | None) -> str | None:
    """Say why a job-level ``if:`` cannot report on a ``pull_request`` head.

    Four shapes are in the tree and only two of them exclude a pull request: an
    event allow-list (``== 'pull_request'``), an event denylist
    (``!= 'pull_request'``), a constant false and a condition that never reads
    ``github.event_name`` at all — a ``needs:`` gate or the ``dependabot[bot]`` /
    ``renovate/`` carve-out conventions §10.1 G2 documents. A denylist of other
    events keeps pull requests in, and any other use of ``github.event_name`` is
    reported rather than assumed reachable, so a new shape fails closed.

    Args:
        condition: A job-level ``if:`` expression, or ``None`` when the job has none.

    Returns:
        Why the job cannot report on a pull request, or ``None`` when it can.

    """
    if condition is None:
        return None
    comparisons = [
        (match.group("operator"), match.group("event"))
        for match in _EVENT_NAME_COMPARISON.finditer(condition)
    ]
    allowed = sorted({event for operator, event in comparisons if operator == "=="})
    denied = {event for operator, event in comparisons if operator == "!="}
    reasons: list[str] = []
    if _constant_false(condition):
        reasons.append("its `if:` is a constant false, so the job never runs and reports no check")
    if "github.event_name" in condition and not comparisons:
        reasons.append(
            "its `if:` tests `github.event_name` in a shape this guard cannot read, so "
            "pull-request reachability is unproven"
        )
    if "pull_request" in denied and "pull_request" not in allowed:
        reasons.append("its `if:` excludes `pull_request`")
    if allowed and "pull_request" not in allowed:
        reasons.append(f"its `if:` allow-lists only {allowed} and never `pull_request`")
    if not reasons:
        return None
    return f"{'; '.join(reasons)}: `{condition}`"


def _unreachable_gating_names(gating: Sequence[str], workflows: Mapping[str, str]) -> list[str]:
    """Every gating name whose check-run cannot report on a ``pull_request`` head.

    A required check that never appears on a pull-request head blocks every merge
    forever, and it appears only when the workflow triggers on a pull request and
    the job does not filter that event out. Both halves are judged here so the
    live case and every mutation probe read one guard, not two copies of it.

    A name that resolves to no workflow or job is the pair spec's failure and is
    not reported here, so a rename reddens the pin that names the missing job.

    Args:
        gating: The ``<workflow> / <job>`` names conventions §10.1 G3 lists.
        workflows: One entry per workflow file, its document-root ``name:`` mapped
            to the file's text.

    Returns:
        One entry per unreachable name, naming the pair and the clause that
        disarms it; empty when every name can report on a pull-request head.

    """
    declarations = _declarations_from_texts(workflows)
    unreachable: list[str] = []
    for name in gating:
        workflow_name, _, job_name = name.partition(" / ")
        declaration = declarations.get(workflow_name)
        conditions = None if declaration is None else declaration.conditions.get(job_name)
        if declaration is None or conditions is None:
            # A name that resolves to no workflow or job is the pair spec's failure and
            # is left to it: there is no job here whose reachability can be judged.
            continue
        if "pull_request" not in declaration.events:
            unreachable.append(
                f"{name}: workflow '{workflow_name}' declares no `pull_request:` trigger "
                f"(it runs on {sorted(declaration.events)}), so the check never appears on "
                "a pull request — add `pull_request:` to that workflow's `on:` block"
            )
            continue
        trigger_refusal = _pull_request_trigger_refusal(workflows[workflow_name])
        if trigger_refusal is not None:
            unreachable.append(
                f"{name}: {trigger_refusal} — remove that filter so the check reports on "
                "every PR head, or remove the name from G3 and the fence"
            )
            continue
        for condition in conditions:
            refusal = _pull_request_refusal(condition)
            if refusal is not None:
                unreachable.append(
                    f"{name}: the job cannot report on a pull request because {refusal} — "
                    "drop or narrow that `if:` so the check runs on PRs, or remove the "
                    "name from G3 and the fence"
                )
    return unreachable


def _job_scripts(block: list[str]) -> list[str]:
    """Return the shell script of every ``run:`` step inside one job.

    Args:
        block: Raw lines of one job.

    Returns:
        One entry per ``run:`` step, with comment lines removed.

    """
    return _workflow_commands("\n".join(block))


def _lockfile_guard_offenders(script: str) -> dict[str, list[str]]:
    """Return every way a lockfile-guard body hands a stale lock a green run.

    Args:
        script: A step's run body, already parsed.

    Returns:
        The broken properties, keyed by name; empty when the body is intact.

    """
    offenders = {
        "swallow": _stale_lock_swallowers(script),
        "errexit-masker": _errexit_maskers(script),
        "errexit-disable": _errexit_disablers(script),
    }
    return {name: lines for name, lines in offenders.items() if lines}


def _job_accepts_failure(block: list[str]) -> bool:
    """Report whether any line of the job declares ``continue-on-error``.

    Every value is a failure: ``true``, a ``${{ true }}`` expression and an
    interpolated value all mark the job as non-gating, and this guard exists only
    to fail its check-run. ``false`` is rejected too, because the key buys nothing
    here and its presence invites a later value change.

    Args:
        block: Raw lines of one job.

    Returns:
        True when the job block carries a ``continue-on-error:`` key at any level.

    """
    return re.search(r"^\s*continue-on-error\s*:", "\n".join(block), re.MULTILINE) is not None


def _gating_names(text: str) -> list[str]:
    """Return the check-run names the G3 bullet of conventions §10.1 lists.

    Args:
        text: ``docs/CONVENTIONS.md`` as written.

    Returns:
        The names written as ``<workflow> / <job>`` inside the G3 bullet; empty
        when the bullet is missing.

    """
    names: list[str] = []
    collecting = False
    for line in text.splitlines():
        if line.startswith("- **G3**"):
            collecting = True
        elif collecting and (line.startswith("- **G") or line.strip().startswith("**Bootstrap")):
            break
        if collecting:
            names.extend(re.findall(r"`([^`]* / [^`]*)`", line))
    return names


def _fenced_blocks_after_heading(text: str, heading: str) -> list[list[str]]:
    """Return every fenced block that follows ``heading``, in document order.

    The recommended required-check list is fenced, not prose: reading the block
    keeps a sentence that mentions a check out of the set the guard compares.

    Args:
        text: Markdown document as written.
        heading: The heading line that introduces the blocks.

    Returns:
        One entry per block, each a list of its non-empty stripped lines; empty
        when the heading is absent or nothing fenced follows it.

    """
    blocks: list[list[str]] = []
    heading_seen = False
    block: list[str] | None = None
    for line in text.splitlines():
        if not heading_seen:
            heading_seen = line.strip() == heading
            continue
        if line.strip().startswith("```"):
            if block is None:
                block = []
            else:
                blocks.append([entry.strip() for entry in block if entry.strip()])
                block = None
            continue
        if block is not None:
            block.append(line)
    return blocks


def _fenced_block_after_heading(
    text: str, heading: str, *, holding: Collection[str] | None = None
) -> list[str]:
    """Return the fenced block after ``heading`` that names a gating check.

    The heading is followed by prose, and an example fence may sit between the
    two, so the first block after the heading is not necessarily the check list.
    Selecting the block that holds at least one known check name reads the list
    itself; an empty result tells the caller no block after this heading is the
    check list, which is a different failure from a drifted list.

    A caller that reads a section whose first block is the one it wants — the
    §10.1 merge-gate command block — omits ``holding`` and gets that first block.

    Args:
        text: Markdown document as written.
        heading: The heading line that introduces the check list.
        holding: The check names the block must hold at least one of; ``None``
            selects the heading's first fenced block.

    Returns:
        The chosen block's non-empty lines; empty when no block after the heading
        names one of ``holding``, or when nothing fenced follows the heading.

    """
    blocks = _fenced_blocks_after_heading(text, heading)
    if holding is None:
        return blocks[0] if blocks else []
    for block in blocks:
        if any(entry in holding for entry in block):
            return block
    return []


def _copy_checkout(repo_root: Path, destination: Path) -> Path:
    """Copy the checkout into ``destination`` without VCS or tool state.

    The probes edit and lock a throw-away tree, so neither the checkout nor its
    ``uv.lock`` is at risk, and one probe cannot leak into the next.

    Args:
        repo_root: Checkout to copy.
        destination: Directory to create, which must not exist yet.

    Returns:
        The copied project root.

    """
    shutil.copytree(
        repo_root,
        destination,
        ignore=shutil.ignore_patterns(*_PROBE_IGNORED_PATHS),
    )
    return destination


def _run_uv_lock_check(
    project: Path, environment: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Ask ``uv`` whether a probe project's lock is stale, without the network.

    ``--offline`` keeps the probe hermetic; every package the probe needs is in
    the lock and therefore in the cache the gate's ``uv sync --frozen`` warmed.
    ``--python`` names the interpreter the gate already runs on, because the copy
    carries no ``.venv`` and a CI runner has no uv-managed Python to discover.

    Args:
        project: Probe project root holding ``pyproject.toml`` and ``uv.lock``.
        environment: Scrubbed environment from the ``tool_environment`` fixture.

    Returns:
        The completed process, with stdout and stderr captured as text.

    """
    uv = shutil.which("uv")

    assert uv is not None, "uv must be installed to probe the lockfile guard"
    return subprocess.run(
        [uv, "lock", "--check", "--offline", "--python", sys.executable],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        timeout=_PROBE_TIMEOUT_SECONDS,
        check=False,
    )


def _assert_probe_project_is_lockable(project: Path, environment: dict[str, str]) -> None:
    """Fail loudly when the probe copy itself cannot be locked.

    An unedited copy must pass, so a later failure can only come from the edit the
    probe applies, never from a broken copy or a cold cache.

    Args:
        project: Probe project root.
        environment: Scrubbed environment from the ``tool_environment`` fixture.

    """
    result = _run_uv_lock_check(project, environment)

    assert result.returncode == 0, (
        "the unedited probe copy must pass 'uv lock --check --offline' before an edit "
        f"is applied, so the probe cannot be blamed on a broken copy; exit={result.returncode}\n"
        f"STDOUT:\n{_tail(result.stdout)}\nSTDERR:\n{_tail(result.stderr)}"
    )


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
        """Each ignored rule must own its line and carry a reason on it.

        Conventions §8: "every ``ignore`` has a one-line reason in
        ``pyproject.toml``". The reason belongs to the declaration: it must be a
        trailing ``# ...`` on the line inside ``[tool.ruff.lint]``'s ``ignore``
        array that writes the code. ``select`` needs no reason, and a reason in
        ``[tool.ruff.lint.per-file-ignores]`` is not the global entry's reason —
        ``S101`` is ignored for ``tests/**`` with a reason, so a scan over the
        whole file let a reasonless global ``"S101",`` borrow that line and stay
        green. A code must also own its line, or a code appended to a reasoned
        line borrows that line's reason.

        :func:`_undeclared_codes`, :func:`_unreasoned_code_lines` and
        :func:`_shared_code_lines` own the three decisions, so the synthetic
        cases below drive the real rule instead of a copy of it.
        """
        text = _read(repo_root, "pyproject.toml")
        lint = _table(_load_toml(repo_root / "pyproject.toml"), "tool", "ruff", "lint")
        ignored = lint.get(RUFF_IGNORE_KEY, [])
        assert isinstance(ignored, list), "[tool.ruff.lint].ignore must be a TOML array"
        codes = [item for item in ignored if isinstance(item, str)]
        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        unseen = _undeclared_codes(lines, codes)
        assert unseen == [], (
            "every [tool.ruff.lint].ignore code must be declared on a line of the "
            "ignore array this guard reads, or its reason cannot be judged; a "
            "mention of the code in another line's comment is not a declaration; "
            f"these were not declared: {unseen}"
        )

        unreasoned = _unreasoned_code_lines(lines)
        assert unreasoned == [], (
            "every [tool.ruff.lint].ignore line that writes a code must carry its "
            "own trailing '# reason' comment of at least "
            f"{_MINIMUM_REASON_WORDS} words, inside the ignore array itself; a "
            "reason in [tool.ruff.lint].select or [tool.ruff.lint.per-file-ignores] "
            f"is not this entry's reason (conventions §8); these carry none or too "
            f"few: {unreasoned}"
        )

        shared = _shared_code_lines(lines)
        assert shared == [], (
            "each [tool.ruff.lint].ignore code must own its line, so a code added "
            "to a reasoned line cannot borrow that line's reason; split these onto "
            f"one code per line with its own reason: {shared}"
        )

    def test_a_global_ignore_reasonless_in_its_array_cannot_borrow_a_per_file_reason(self) -> None:
        """A reason written for another table is not this declaration's reason.

        ``S101`` is ignored for ``tests/**`` with a reason and ignored globally
        without one, so the global entry is an unreasoned ignore of its own
        (conventions §8). A scan over the whole document reads the reasoned
        per-file line and stays green; the array-scoped line scan reports the
        reasonless global line.
        """
        text = f"""
{RUFF_LINT_HEADER}
ignore = [
    "S101",
]

{PER_FILE_IGNORES_HEADER}
"tests/**" = [
    "S101",  # specs assert with a bare assert
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert _unreasoned_code_lines(lines) == ['"S101",']

    def test_a_reasoned_global_ignore_declaration_is_not_reported(self) -> None:
        """A global entry with its own reason is accepted, so the rule is not vacuous."""
        text = f"""
{RUFF_LINT_HEADER}
ignore = [
    "D203",  # conflicting pair: D211 is the chosen shape
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert _unreasoned_code_lines(lines) == []

    def test_a_global_ignore_reason_below_the_minimum_word_count_is_reported(self) -> None:
        """A one-word reason is not a reason; the minimum word count still bites."""
        text = f"""
{RUFF_LINT_HEADER}
ignore = [
    "D203",  # conflict
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert _unreasoned_code_lines(lines) == ['"D203",  # conflict']

    def test_a_select_member_is_not_judged_by_the_ignore_guard(self) -> None:
        """Only the ignore array is judged: a selected rule family needs no reason.

        ``T20`` looks like an ignore code to the rule-code pattern, so a guard
        that reads the whole ``[tool.ruff.lint]`` table demands a reason for a
        member of ``select`` and refuses the documented rule set.
        """
        text = f"""
{RUFF_LINT_HEADER}
select = [
    "T20",
]
ignore = [
    "D203",  # conflicting pair: D211 is the chosen shape
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert lines == ['"D203",  # conflicting pair: D211 is the chosen shape']
        assert _unreasoned_code_lines(lines) == []

    def test_a_global_ignore_line_carrying_two_codes_is_reported(self) -> None:
        """A code appended to a reasoned line borrows that reason; report the line.

        Conventions §8 gives every ignore its own one-line reason, so a code must
        own its line. ``"S101", "D203",  # ...`` reasons ``D203`` only, yet
        :func:`_unreasoned_code_lines` accepts it: the line carries a reason, and
        the missing one belongs to ``S101``. The own-line rule owns that decision,
        and the real-tree pin runs it over the shipped array.
        """
        text = f"""
{RUFF_LINT_HEADER}
ignore = [
    "S101", "D203",  # pair conflict, D211 is the chosen shape
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert _unreasoned_code_lines(lines) == []
        assert _shared_code_lines(lines) == [
            '"S101", "D203",  # pair conflict, D211 is the chosen shape'
        ]

    def test_one_code_per_line_in_the_global_ignore_is_not_reported(self) -> None:
        """The own-line rule is not vacuous: one reasoned code per line is accepted."""
        text = f"""
{RUFF_LINT_HEADER}
ignore = [
    "D203",  # conflicting pair: D211 is the chosen shape
    "D213",  # conflicting pair: D212 is the chosen shape
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert _shared_code_lines(lines) == []

    def test_a_reasoned_global_declaration_counts_as_declared(self) -> None:
        """The declaration check is not vacuous: a written member is seen."""
        text = f"""
{RUFF_LINT_HEADER}
ignore = [
    "D203",  # conflicting pair: D211 is the chosen shape
    "D213",  # conflicting pair: D212 is the chosen shape
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert _undeclared_codes(lines, ["D203", "D213"]) == []

    def test_a_one_line_global_ignore_array_declares_no_code(self) -> None:
        """A single-line array is caught by the declaration check, not by a reason.

        :func:`_toml_array_lines` returns no lines for it, so no code has a
        declaration line to judge and the guard fails closed. This pins the shape
        measured as already red on the merged trunk.
        """
        text = f"""
{RUFF_LINT_HEADER}
ignore = ["D203", "D213"]  # conflicting pair: D211 and D212 are the chosen shapes
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert lines == []
        assert _undeclared_codes(lines, ["D203", "D213"]) == ["D203", "D213"]

    def test_a_code_on_the_global_ignore_opening_line_is_not_a_declaration(self) -> None:
        """The opener carries no body line, so its code is never judged.

        ``ignore = ["S101",`` is dropped by :func:`_toml_array_lines`; the
        declaration check therefore reports ``S101`` even though the opener writes
        it. Reporting it is fail-closed: the guard cannot judge a reason it never
        reads.
        """
        text = f"""
{RUFF_LINT_HEADER}
ignore = ["S101",
    "D203",  # conflicting pair: D211 is the chosen shape
    "D213",  # conflicting pair: D212 is the chosen shape
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert lines == [
            '"D203",  # conflicting pair: D211 is the chosen shape',
            '"D213",  # conflicting pair: D212 is the chosen shape',
        ]
        assert _undeclared_codes(lines, ["S101", "D203", "D213"]) == ["S101"]

    def test_a_reason_comment_naming_a_code_does_not_declare_it(self) -> None:
        """A mention in a reason is not a declaration, so it cannot satisfy "seen".

        The opener-line ``S101`` is never judged, and the ``D203`` reason quotes
        ``"S101"``. A substring scan reads that mention and reports nothing; the
        declaration check reads only the member list before the comment and still
        reports ``S101``.
        """
        text = f"""
{RUFF_LINT_HEADER}
ignore = ["S101",
    "D203",  # pair conflict, D211 chosen; also note "S101" here
    "D213",  # conflicting pair: D212 is the chosen shape
]
"""

        lines = _toml_array_lines(text, RUFF_LINT_HEADER, RUFF_IGNORE_KEY)

        assert _undeclared_codes(lines, ["S101", "D203", "D213"]) == ["S101"]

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

        The reason is a property of the line, not of the code: the same code may
        be ignored under two globs, and both declarations need a reason of their
        own. :func:`_unreasoned_per_file_lines` owns that decision so the
        synthetic cases below drive the real rule instead of a copy of it.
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

        unseen = _undeclared_codes(lines, codes)
        assert unseen == [], (
            "every [tool.ruff.lint.per-file-ignores] code must be declared on a line "
            "of the table body this guard reads, or its reason cannot be judged; a "
            "mention of the code in another line's comment is not a declaration; "
            f"these were not declared: {unseen}"
        )

        unreasoned = _unreasoned_per_file_lines(lines)
        assert unreasoned == [], (
            "every [tool.ruff.lint.per-file-ignores] line that carries a code must "
            "carry its own trailing '# reason' comment of at least "
            f"{_MINIMUM_REASON_WORDS} words, under every glob it is declared for "
            f"(conventions §8); these carry none or too few: {unreasoned}"
        )

        shared = _shared_code_lines(lines)
        assert shared == [], (
            "each [tool.ruff.lint.per-file-ignores] code must own its line, so a code "
            "added to an existing line cannot borrow a neighbour's reason; split these "
            f"onto one code per line with its own reason: {shared}"
        )

    def test_a_second_glob_without_a_reason_reddens_the_per_file_guard(self) -> None:
        """A reasoned code re-declared under another glob needs a second reason.

        The decision must be keyed by the line, not by the code: ``S101`` is
        ignored for ``tests/**`` with a reason and for ``src/**`` without one, so
        the ``src/**`` entry is an unreasoned ignore of its own (conventions §8)
        and must be reported. The codes are read out of the table body with the
        same extraction the real-tree pin uses.
        """
        text = f"""
[other.table]
"src/**" = ["S101"]

{PER_FILE_IGNORES_HEADER}
"tests/**" = [
    "S101",  # specs assert with a bare assert
]
"src/**" = ["S101"]
"""

        unreasoned = _unreasoned_per_file_lines(_toml_table_lines(text, PER_FILE_IGNORES_HEADER))

        assert unreasoned == ['"src/**" = ["S101"]']

    def test_a_reasoned_per_file_declaration_is_not_reported(self) -> None:
        """A line with its own reason is accepted, so the rule is not vacuous."""
        text = f"""
{PER_FILE_IGNORES_HEADER}
"tests/**" = [
    "S101",  # specs assert with a bare assert
]
"""

        assert _unreasoned_per_file_lines(_toml_table_lines(text, PER_FILE_IGNORES_HEADER)) == []

    def test_a_per_file_reason_below_the_minimum_word_count_is_reported(self) -> None:
        """A one-word reason is not a reason; the minimum word count still bites."""
        text = f"""
{PER_FILE_IGNORES_HEADER}
"tests/**" = [
    "S101",  # todo
]
"""
        lines = _toml_table_lines(text, PER_FILE_IGNORES_HEADER)

        assert _unreasoned_per_file_lines(lines) == ['"S101",  # todo']

    def test_a_per_file_glob_holding_a_hash_is_still_judged_by_its_own_reason(self) -> None:
        """A ``#`` inside the quoted glob is not the comment delimiter.

        ``"src/#gen/**" = ["S101"]`` carries no reason. Splitting on the first
        ``#`` cuts inside the glob and reads ``gen/**" = ["S101"],`` as the
        reason, which already holds more than the minimum word count, so a
        reasonless declaration under such a glob was accepted. The delimiter is
        the first ``#`` outside the quoted key and the quoted codes.
        """
        text = f"""
{PER_FILE_IGNORES_HEADER}
"src/#gen/**" = ["S101"]
"""

        lines = _toml_table_lines(text, PER_FILE_IGNORES_HEADER)

        assert _unreasoned_per_file_lines(lines) == ['"src/#gen/**" = ["S101"]']

    def test_a_reasoned_per_file_glob_holding_a_hash_is_not_reported(self) -> None:
        """The same glob with a trailing reason of its own is accepted."""
        text = f"""
{PER_FILE_IGNORES_HEADER}
"src/#gen/**" = ["S101"],  # generated specs keep bare asserts
"""

        lines = _toml_table_lines(text, PER_FILE_IGNORES_HEADER)

        assert _unreasoned_per_file_lines(lines) == []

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


class TestGitignore:
    """U13 — the local agent-worktree directory stays untracked (conventions §10.2)."""

    @pytest.mark.parametrize(
        "probe",
        (".worktrees/probe-lane/probe.txt", ".worktrees/other-lane/nested/probe.txt"),
    )
    def test_the_agent_worktree_directory_is_ignored(self, repo_root: Path, probe: str) -> None:
        """A lane worktree must stay ignored, so ``git add -A`` cannot stage it.

        ``--no-index`` makes the check independent of whether the directory exists
        and of the checkout's index, so the spec measures the rule in
        ``.gitignore`` alone instead of the state of the tree. Two lanes are probed
        so a rule narrowed to one lane name cannot satisfy the spec.
        """
        command = ["git", "check-ignore", "--no-index", "-v", "--", probe]

        result = subprocess.run(
            command,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )

        assert result.returncode == 0, (
            f"{probe} must be ignored by .gitignore (conventions §10.2), else one "
            f"'git add -A' in the shared checkout commits another agent's live "
            f"worktree; exit={result.returncode}\nSTDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

        rule, _, matched = result.stdout.partition("\t")
        source_and_line, _, pattern = rule.rpartition(":")
        source = source_and_line.rpartition(":")[0]

        assert matched.strip() == probe, (
            f"the report must name the probed path, got {matched.strip()!r}"
        )
        assert source == ".gitignore", f"{probe} must be ignored by .gitignore, not by {source!r}"
        assert ".worktrees" in pattern, f"the rule must name .worktrees, got {pattern!r}"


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


class TestLockfileConsistencyGuard:
    r"""U11 — the lockfile guard judges the lock, not the files that changed.

    ``PR Checks / Lockfile consistency`` is a G3 gating name (conventions §10.1),
    so a false positive blocks every merge. It used to redden on any
    ``pyproject.toml`` change without a matching ``uv.lock`` change, which a
    config-only edit can never produce because the lock carries no hash of the
    project file (measured on PR #33, head ``d58ee22``). The pins below keep the
    job, its gating name and its bootstrap skip, and require it to ask the tool
    which owns the invariant — ``uv lock --check`` — instead.

    Three edits used to leave every pin above green while the job failed nothing:
    a job-level ``if:`` that keeps it off a pull request, any ``||``, pipe, ``;``
    or ``if``/``!`` inversion that absorbs the check's exit status, and a
    ``continue-on-error`` expression rather than the literal ``true``. The pins
    below therefore judge the job block itself — its reachability and its failure
    mode — not just the file's trigger and one swallow spelling.

    Three residual shapes of the same class survived that rule. A backslash
    continuation hides the check from a physical-line reader while the shell runs
    one absorbed command, so every rule below reads ``_logical_command_lines``. An
    ``ERR`` trap whose handler exits 0 replaces errexit's failing status, so a
    masking trap is refused although ``set -e`` is still written above it; the
    handler is judged by the command it ends on and a function hook by the status
    its body ends on, so a compound handler (``trap 'rm -f x; exit 0' ERR``) and a
    body that closes on a later line (``exit0() {`` … ``}``) are refused like the
    one-line spelling, while a handler that only reports the failure stays green.
    The judgement reads the shell code of that command, because a trailing ``#``
    comment is prose the shell never runs: ``trap 'exit 0  # note' ERR`` masks
    exactly as ``trap 'exit 0' ERR`` does, while a ``#`` inside quotes stays an
    argument and a report that carries a note stays green.
    Two shapes of that reading were still fail-open. A separator inside the comment
    must not manufacture a segment: the handler is split only after each line's
    comment is blanked, so ``trap 'exit 0  # bail out; cleanup skipped' ERR``,
    ``trap 'exit 0; # note; exit 1' ERR``, ``trap 'exit 0  # note && rm -f x' ERR``
    and ``trap 'exit 0  # note || echo x' ERR`` all mask. And a comment after a
    function-name handler must not defeat the zero-status-function path: the
    command the handler runs is compared in its shell-code reading, so
    ``trap 'exit0  # note' ERR`` and ``trap 'exit0; # note' ERR`` are refused like
    ``trap exit0 ERR``, and a quoted ``trap 'exit0' ERR`` stays refused.
    And an unanchored ``set +e`` search reddened a maintainer's own comment, so the
    disablement is read only in command position, after comments and quoted spans
    are blanked — command position including the reserved words the shell runs a
    command after (``then``, ``do``, ``if``, ``elif``, ``else``, ``while``,
    ``until``) and ``!``; a backslash-split ``set \\`` / ``+e`` is folded first and
    is therefore refused rather than left as an accepted residual. Four shapes of
    that judgement are pinned in their own right. A ``${…}`` expansion in a hook
    body contributes a brace character, so a reader that stops at the first ``}``
    judges the expansion instead of the body: the multi-line and the one-line hook
    that end on ``exit 0`` are therefore refused, and a report-only hook that
    carries an expansion stays green. A handler whose last separator-delimited
    segment is a closer — ``… then exit 0; fi`` or ``{ rm -f x; exit 0; }`` — is
    judged on the command the closer closes, not on the closer. A ``)`` closes a
    ``case`` pattern and so opens a command position, which makes
    ``case $x in a) set +e;; esac`` a disablement. And an unquoted
    ``echo if set +e …`` stays refused on the fail-closed reading below, pinned by
    its own row so a later relaxation is a decision rather than a slip. Two shapes
    stay out of scope by decision. A masking handler installed through a variable
    (``trap "$H" ERR``) cannot be resolved without a shell, so it is not judged.
    And a ``set +e`` inside a command substitution (``x=$(set +e)``) cannot turn
    the parent shell's errexit off, yet it is still refused: a missed masker ships
    a guard that cannot fail, where this false positive only asks a maintainer to
    rewrite the line, and the row in the matrix keeps that reading deliberate.
    The word-start rule also decides where a function *body* ends, and that half
    used to be pinned by nothing: ``cleanup_marker() {`` with ``printf 'x';#note }``
    on its first line is valid shell, because the note's ``}`` is prose, yet a
    reader that opens a comment only after whitespace closes the body inside the
    note, judges ``printf 'x'`` as its last command and clears a handler that
    really ends on ``exit 0``. Two masker rows — the ``printf 'x'`` and the
    ``echo x`` spelling before the glued note — pin that fail-open end to end, and
    the separate brace-index case pins the body's real closing brace, so a revert
    to the whitespace-only opener reddens a row instead of shipping silently.
    """

    def test_the_guard_is_a_gating_job_on_pull_requests(self, repo_root: Path) -> None:
        """The job must keep its name, run on PRs, and stay a G3 gating name."""
        workflow = _read(repo_root, PR_CHECKS_WORKFLOW)
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))

        _job_block_by_name(workflow, LOCKFILE_JOB_NAME)
        assert "pull_request:" in workflow, (
            f"{PR_CHECKS_WORKFLOW} must run the lockfile guard on pull_request; "
            "a push-only guard cannot gate a merge"
        )
        assert gating, "docs/CONVENTIONS.md §10.1 must keep its G3 gating-name list"
        assert LOCKFILE_GATING_NAME in gating, (
            f"'{LOCKFILE_GATING_NAME}' must stay a G3 gating name (conventions §10.1); "
            f"G3 lists: {gating}"
        )

    def test_the_guard_has_no_job_level_condition_that_can_skip_pull_requests(
        self, repo_root: Path
    ) -> None:
        """No job-level ``if:`` may keep the gating job off a ``pull_request``.

        The file-global ``pull_request:`` trigger satisfies every job in the file,
        so only the job block can show whether this job actually runs on a PR. A
        job-level ``if:`` that evaluates false reports the gating name as
        ``SKIPPED``, which conventions §10.1 G2 never accepts as a pass — the guard
        would gate nothing.
        """
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        condition = _job_scalar(block, "if")

        assert condition is None or _condition_expression(condition) == "true", (
            f"the '{LOCKFILE_JOB_NAME}' job must not declare a job-level 'if:' that can "
            "keep it off a pull_request (the file-level 'pull_request:' trigger does not "
            f"reach a job whose own condition is false); it declares: if: {condition!r}"
        )

    def test_the_check_step_has_no_condition_that_can_skip_pull_requests(
        self, repo_root: Path
    ) -> None:
        """No step-level ``if:`` may keep the staleness check off a ``pull_request``.

        The job-level pin above reads the job block, so it sees the job's own ``if:``
        at indent 4 and nothing else. A condition on the step that runs ``uv lock
        --check`` sits at indent 8, is invisible to that pin, and skips the check
        itself: the gating name then reports ``SKIPPED``, which conventions §10.1 G2
        never accepts as a pass. Only no condition at all, or one that normalizes to
        ``true``, may guard the step that decides the lock.
        """
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        steps = _workflow_steps(block) or []
        checking = [step for step in steps if STALE_LOCK_CHECK_PATTERN.search(step.run)]

        assert checking, (
            f"no step of the '{LOCKFILE_JOB_NAME}' job runs 'uv lock --check', so the "
            f"reachability of the check cannot be pinned; steps: {[step.name for step in steps]}"
        )
        conditioned = [
            (step.name, step.condition)
            for step in checking
            if step.condition is not None and _condition_expression(step.condition) != "true"
        ]

        assert conditioned == [], (
            f"the step of '{LOCKFILE_JOB_NAME}' that runs 'uv lock --check' must not "
            "declare a step-level 'if:' that can keep it off a pull_request: a skipped "
            "step reports the gating name as SKIPPED, which conventions §10.1 G2 does "
            f"not accept as a pass; conditioned checking steps: {conditioned}"
        )

    def test_the_guard_skips_cleanly_while_the_lockfile_is_absent(self, repo_root: Path) -> None:
        """A checkout with no ``uv.lock`` must still pass, not fail."""
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        guarding = [
            script for script in _job_scripts(block) if ABSENT_LOCKFILE_PATTERN.search(script)
        ]

        assert guarding, (
            f"the '{LOCKFILE_JOB_NAME}' job must keep an early exit keyed on a missing "
            "uv.lock ([ ! -f uv.lock ]); a lock cannot be enforced before one exists"
        )
        assert any(re.search(r"^\s*exit 0\s*$", script, re.MULTILINE) for script in guarding), (
            f"the missing-lock branch of '{LOCKFILE_JOB_NAME}' must exit 0, not fail the PR"
        )

    def test_the_guard_asks_uv_whether_the_lock_is_stale(self, repo_root: Path) -> None:
        """The guard must delegate the decision to ``uv lock --check``."""
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        scripts = _job_scripts(block)
        invoking = [script for script in scripts if STALE_LOCK_CHECK_PATTERN.search(script)]

        assert invoking, (
            f"the '{LOCKFILE_JOB_NAME}' job must judge the lock with 'uv lock --check' "
            "(or its documented equivalent 'uv lock --locked'): that command fails "
            "exactly when uv.lock is stale and passes on a dependency-neutral "
            f"pyproject.toml edit; the job runs: {scripts}"
        )

    def test_the_guard_does_not_decide_from_changed_file_names(self, repo_root: Path) -> None:
        """A name comparison cannot tell a dependency edit from a config edit."""
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        offenders = [
            script for script in _job_scripts(block) if FILE_NAME_COMPARISON_FLAG in script
        ]

        assert offenders == [], (
            f"'{FILE_NAME_COMPARISON_FLAG}' only reports that pyproject.toml changed, not "
            "whether a dependency did, so it reddens every lint/config-only PR (PR #33); "
            f"the job must judge the lock instead, it still runs: {offenders}"
        )

    def test_a_stale_lock_fails_the_guard_job(self, repo_root: Path) -> None:
        """The staleness check must not be swallowed: a stale lock has to be red.

        This is the true-positive arm, pinned over the workflow instead of by
        shelling out. A dependency edit forces uv to re-resolve, which needs the
        registry and the project's ``hatchling`` build backend, so an executed
        red-arm probe cannot be hermetic; delegation (the pin above) plus this
        failure mode is what keeps a dependency edit without a re-lock red.
        """
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        invoking = [
            script for script in _job_scripts(block) if STALE_LOCK_CHECK_PATTERN.search(script)
        ]

        assert invoking, (
            f"the '{LOCKFILE_JOB_NAME}' job must invoke 'uv lock --check' before its "
            "failure mode can be pinned"
        )
        assert not _job_accepts_failure(block), (
            f"'{LOCKFILE_JOB_NAME}' must not declare 'continue-on-error' in any form "
            "(not 'true', not '${{ true }}', not an interpolated value): a dependency "
            "edit without a re-lock has to redden the gating name"
        )
        swallowing = [line for script in invoking for line in _stale_lock_swallowers(script)]

        assert swallowing == [], (
            "the staleness check must stand as its own command: sharing its line with "
            "'||', '|', '&&', ';', '&' or an 'if'/'!' inversion hands the exit status to "
            "another command, so a stale lock reports green; a backslash continuation is "
            f"folded first, because the shell runs the joined line; offending lines: {swallowing}"
        )
        missing_errexit = [
            script for script in invoking if not re.search(r"set\s+-[a-z]*e", script)
        ]

        assert missing_errexit == [], (
            "the script that runs 'uv lock --check' must stop on its failure "
            f"('set -euo pipefail'); it does not: {missing_errexit}"
        )
        disabled_errexit = [line for script in invoking for line in _errexit_disablers(script)]

        assert disabled_errexit == [], (
            "the script that runs 'uv lock --check' must never turn errexit off: "
            "'set +e' (or 'set +o errexit') hands the exit status to whatever command "
            "runs next, so a stale lock reports green even though 'set -e' appears "
            f"earlier in the same script; offending lines: {disabled_errexit}"
        )
        masking_errexit = [line for script in invoking for line in _errexit_maskers(script)]

        assert masking_errexit == [], (
            "the script that runs 'uv lock --check' must not install an 'ERR' trap whose "
            "handler reports success ('trap \\'exit 0\\' ERR', or a function that does the "
            "same): with 'set -e' on, a failing command runs the handler and the handler's "
            "own status becomes the script's, so a stale lock reports green without "
            f"errexit ever being turned off; offending lines: {masking_errexit}"
        )

    def test_the_reference_body_is_the_shipped_step(self, repo_root: Path) -> None:
        """The matrix base must stay the body the guard job really runs.

        ``_REFERENCE_LOCK_GUARD`` is a hand-copy of the shipped step, so a step
        that gains or loses a line would leave every row of the matrix measuring a
        shape the job no longer has. Comment lines and blank lines are the only
        accepted difference: the parser drops both, and the reference keeps the
        spacing that makes it readable.
        """
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        shipped = [
            script for script in _job_scripts(block) if STALE_LOCK_CHECK_PATTERN.search(script)
        ]

        assert len(shipped) == 1, (
            f"the '{LOCKFILE_JOB_NAME}' job must run exactly one step that carries "
            f"'uv lock --check', or the reference body models no single step; it runs: {shipped}"
        )
        reference = [line for line in _REFERENCE_LOCK_GUARD.splitlines() if line.strip()]

        assert reference == shipped[0].splitlines(), (
            "the reference body the mutation matrix measures must stay the body the step that "
            "decides the lock really runs, apart from comment and blank lines, or the matrix "
            f"pins a shape the job no longer has; the step runs {shipped[0]!r}, the reference "
            f"holds {_REFERENCE_LOCK_GUARD!r}"
        )

    @pytest.mark.parametrize(
        ("anchor", "mutation", "pin"),
        [
            ("uv lock --check", "uv lock --check || echo ok", "swallow"),
            ("uv lock --check", "uv lock --check \\\n  || echo ok", "swallow"),
            ("set -euo pipefail\n", "set -euo pipefail\ntrap 'exit 0' ERR\n", "errexit-masker"),
            ("set -euo pipefail\n", 'set -euo pipefail\ntrap "exit 0" ERR\n', "errexit-masker"),
            ("set -euo pipefail\n", "set -euo pipefail\ntrap true ERR\n", "errexit-masker"),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nhexit() { exit 0; }\ntrap hexit ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  echo cleaning\n  exit 0\n}\ntrap exit0 ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'rm -f x; exit 0' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n"
                '  echo "cleaning ${TMPDIR}"\n'
                "  exit 0\n"
                "}\n"
                "trap exit0 ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\n"
                'hexit() { echo "cleaning ${TMPDIR}"; exit 0; }\n'
                "trap hexit ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'if [ -n \"$X\" ]; then exit 0; fi' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap '{ rm -f x; exit 0; }' ERR\n",
                "errexit-masker",
            ),
            ("uv lock --check", "set +e\nuv lock --check", "errexit-disable"),
            ("uv lock --check", "set +eu\nuv lock --check", "errexit-disable"),
            ("uv lock --check", "set +o errexit\nuv lock --check", "errexit-disable"),
            ("uv lock --check", "( set +e; true )\nuv lock --check", "errexit-disable"),
            ("uv lock --check", "true && set +e\nuv lock --check", "errexit-disable"),
            ("uv lock --check", "set \\\n  +e\nuv lock --check", "errexit-disable"),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nif true; then set +e; fi\n",
                "errexit-disable",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nfor i in 1; do set +e; done\n",
                "errexit-disable",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nif set +e; then :; fi\n",
                "errexit-disable",
            ),
            ("set -euo pipefail\n", "set -euo pipefail\n! set +e\n", "errexit-disable"),
            ("uv lock --check", "x=$(set +e)\nuv lock --check", "errexit-disable"),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ncase $x in a) set +e;; esac\n",
                "errexit-disable",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\necho if set +e breaks the guard\n",
                "errexit-disable",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0  # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0; # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'true  # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'if [ -n \"$X\" ]; then exit 0; fi  # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap '{ rm -f x; exit 0; }  # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'echo x && exit 0  # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0  # note\n}\ntrap exit0 ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n  # note\n}\ntrap exit0 ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0  # note ${X}' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'echo \"#\" && exit 0' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n}  # note\ntrap exit0 ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0  # bail out; cleanup skipped' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0; # note; exit 1' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0  # note && rm -f x' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0  # note || echo x' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n}\ntrap 'exit0  # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n}\ntrap 'exit0; # note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n}\ntrap 'exit0' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0;# note; exit 1' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0;#note; exit 1' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0 ;#note; exit 1' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0;#note && rm -f x' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0;#note || echo x' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n}\ntrap 'exit0;#note; exit 1' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n}\ntrap 'exit0 ;#note; exit 1' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 0;#note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit0() {\n  exit 0\n}\ntrap 'exit0;#note' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ncleanup_marker() {\n"
                "  printf 'x';#note }\n"
                "  exit 0\n"
                "}\n"
                "trap 'cleanup_marker' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ncleanup_marker() {\n"
                "  echo x;#note }\n"
                "  exit 0\n"
                "}\n"
                "trap 'cleanup_marker' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'echo ${v#x}; exit 0' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'echo a#b; exit 0' ERR\n",
                "errexit-masker",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'echo $#; exit 0' ERR\n",
                "errexit-masker",
            ),
        ],
        ids=[
            "swallow-physical-or",
            "swallow-backslash-continuation",
            "errexit-trap-single-quoted-exit-0",
            "errexit-trap-double-quoted-exit-0",
            "errexit-trap-bare-true",
            "errexit-trap-function-hook",
            "errexit-trap-multiline-function-hook",
            "errexit-trap-compound-handler",
            "errexit-trap-multiline-hook-with-expansion",
            "errexit-trap-one-line-hook-with-expansion",
            "errexit-trap-if-fi-closer",
            "errexit-trap-braced-list-closer",
            "errexit-disable-set-plus-e",
            "errexit-disable-set-plus-eu",
            "errexit-disable-set-plus-o-errexit",
            "errexit-disable-inside-parentheses",
            "errexit-disable-after-and-and",
            "errexit-disable-split-by-backslash",
            "errexit-disable-in-then-position",
            "errexit-disable-in-do-position",
            "errexit-disable-in-if-position",
            "errexit-disable-after-bang",
            "errexit-disable-in-command-substitution",
            "errexit-disable-in-case-position",
            "errexit-disable-unquoted-prose-mention",
            "errexit-trap-handler-trailing-comment",
            "errexit-trap-handler-comment-after-semicolon",
            "errexit-trap-handler-true-trailing-comment",
            "errexit-trap-if-fi-trailing-comment",
            "errexit-trap-braced-list-trailing-comment",
            "errexit-trap-and-chain-trailing-comment",
            "errexit-trap-function-last-line-comment",
            "errexit-trap-function-trailing-comment-line",
            "errexit-trap-comment-with-expansion",
            "errexit-trap-quoted-hash-argument",
            "errexit-trap-closing-brace-line-comment",
            "errexit-trap-comment-holds-semicolon",
            "errexit-trap-middle-comment-holds-semicolon",
            "errexit-trap-comment-holds-and-and",
            "errexit-trap-comment-holds-or-or",
            "errexit-trap-comment-after-function-handler",
            "errexit-trap-semicolon-then-comment-after-function-handler",
            "errexit-trap-function-handler-quoted",
            "errexit-trap-comment-glued-to-semicolon",
            "errexit-trap-glued-comment-holds-semicolon",
            "errexit-trap-space-then-glued-comment",
            "errexit-trap-glued-comment-holds-and-and",
            "errexit-trap-glued-comment-holds-or-or",
            "errexit-trap-glued-comment-after-function-handler",
            "errexit-trap-space-then-glued-comment-after-function-handler",
            "errexit-trap-glued-comment-alone",
            "errexit-trap-glued-comment-alone-after-function-handler",
            "errexit-trap-glued-comment-hides-body-brace",
            "errexit-trap-glued-comment-hides-echo-body-brace",
            "errexit-trap-expansion-hash-is-not-a-comment",
            "errexit-trap-word-hash-is-not-a-comment",
            "errexit-trap-positional-count-hash-is-not-a-comment",
        ],
    )
    def test_a_mutated_guard_body_reddens_exactly_one_property(
        self, anchor: str, mutation: str, pin: str
    ) -> None:
        """Each shape must redden its own pin and leave the other two green.

        The base is the shipped body's shape, so a row pins the command the job
        really runs; the anchor must occur exactly once in it, so a row cannot
        silently edit a body it was not measured against. One row pins a refusal
        the guard makes on purpose: unquoted prose carrying ``if … set +e`` is read
        as a disablement, the same fail-closed reading the command-substitution
        row states, so a later relaxation of that rule is a decision, not a slip.

        A trailing ``#`` comment is prose the shell never runs, so it must not
        decide whether the handler masks: ``trap 'exit 0  # note' ERR`` is the
        same fail-open hook as ``trap 'exit 0' ERR``, in the last segment, after a
        ``;``, on a function body's last line and on a comment line of its own.
        The mirror row keeps the other direction: a ``#`` inside quotes is an
        argument, so ``trap 'echo "#" && exit 0' ERR`` stays refused and a
        comment stripper that ignores quoting fails here. A separator inside that
        comment splits nothing — the ``;``, ``&&`` or ``||`` in prose is not a
        segment boundary — and a comment after a function-name handler still names
        that function, so both families are refused exactly as their comment-free
        spellings are.

        The comment-opener rule is bash's, which is positional: a ``#`` opens a
        comment where it begins a word — at line start, after whitespace, or after
        a metacharacter (``;``, ``&``, ``|``, ``(``, ``)``, ``<``, ``>``) — so a
        note glued to the separator masks exactly as the spaced spelling does.
        Seven rows pin that family: ``;# note``, the glued ``;#note``, a space
        before the ``;#note``, the same note before ``&&`` and before ``||``, and
        both glued spellings after a function-name handler. Two must-stay rows are
        green today only by accident — ``trap 'exit 0;#note' ERR`` and its
        function-handler twin are flagged because the phantom ``#note`` segment
        the split manufactures is dropped by the empty-code filter, so the masker
        is found by luck rather than by the comment rule — and they must stay
        flagged once that rule is fixed. Two body rows pin the other caller: a
        function whose first line glues the note to a ``;`` and hides a ``}`` in it
        (``cleanup_marker() {``, ``printf 'x';#note }``, ``exit 0``, ``}``) is valid
        shell that ends on ``exit 0``, so the body must be read to its real closing
        brace and the ``trap 'cleanup_marker' ERR`` line refused — a whitespace-only
        opener truncates the body at the note's brace and clears the handler. The
        last three rows forbid reading every ``#`` as a comment: ``echo ${v#x}``,
        ``echo a#b`` and ``echo $#`` all sit before the ``;``, so a ``#``-anywhere
        rule truncates them there and never sees their ``exit 0``.
        """
        assert _REFERENCE_LOCK_GUARD.count(anchor) == 1, (
            f"the mutation anchor {anchor!r} must occur exactly once in the reference "
            f"body, or the row does not measure what it names; the body is: "
            f"{_REFERENCE_LOCK_GUARD!r}"
        )

        offenders = _lockfile_guard_offenders(_REFERENCE_LOCK_GUARD.replace(anchor, mutation))

        assert sorted(offenders) == [pin], (
            f"the mutation {mutation!r} must redden only the {pin!r} pin; "
            f"offending properties: {offenders}"
        )

    def test_a_glued_comment_hides_no_function_body_brace(self) -> None:
        """The brace a glued comment carries is prose, so it closes no body.

        ``cleanup_marker() {`` … ``printf 'x';#note }`` … ``}`` is valid shell: the
        ``#`` begins a word after ``;``, so ``#note }`` is never run and the body
        ends on the later line. A reader that opens a comment only at line start or
        after whitespace stops at the ``}`` inside the note, judges ``printf 'x'``
        as the body's last command, never reaches ``exit 0`` and clears the handler
        — the fail-open the two ``errexit-trap-glued-comment-hides-body-brace``
        masker rows above pin end to end. This case names the index instead, so the
        failure says which brace the body was read to.
        """
        body = "{\n  printf 'x';#note }\n  exit 0\n}"
        real_closer = body.rindex("}")

        closing = _function_body_end(body)

        assert closing == real_closer, (
            "a '#' that starts a word opens a comment, so the '}' inside '#note }' "
            f"closes nothing; the body closes at index {real_closer}, got {closing}"
        )

    @pytest.mark.parametrize(
        ("anchor", "mutation"),
        [
            ("uv lock --check", 'uv lock --check  # errexit stays on: never "set +e"'),
            ("uv lock --check", "# set +e is forbidden\nuv lock --check"),
            ("uv lock --check", 'echo "never set +e"\nuv lock --check'),
            ("uv lock --check", 'uv lock --check\necho "lock OK"'),
        ],
        ids=[
            "trailing-inline-comment",
            "comment-line-of-its-own",
            "quoted-echo",
            "trailing-echo-after-the-check",
        ],
    )
    def test_a_mention_of_errexit_disablement_reddens_no_property(
        self, anchor: str, mutation: str
    ) -> None:
        """Prose that names the rule must not be read as the rule itself.

        A maintainer documents the rule in a trailing comment or a quoted
        ``echo``; the check still stands as its own command, so every property
        must stay green. A trailing ``echo "lock OK"`` is green too, because the
        pin forbids requiring the staleness check to be the last command.
        """
        assert _REFERENCE_LOCK_GUARD.count(anchor) == 1, (
            f"the mutation anchor {anchor!r} must occur exactly once in the reference "
            f"body, or the row does not measure what it names; the body is: "
            f"{_REFERENCE_LOCK_GUARD!r}"
        )

        offenders = _lockfile_guard_offenders(_REFERENCE_LOCK_GUARD.replace(anchor, mutation))

        assert offenders == {}, (
            f"the mutation {mutation!r} is a legitimate edit that mentions the rule, "
            f"so it must redden no property; offending properties: {offenders}"
        )

    @pytest.mark.parametrize(
        ("anchor", "mutation"),
        [
            ("set -euo pipefail\n", "set -euo pipefail\ntrap 'echo failed' ERR\n"),
            ("set -euo pipefail\n", "set -euo pipefail\ntrap 'echo failed; exit 1' ERR\n"),
            (
                "set -euo pipefail\n",
                'set -euo pipefail\nreport() {\n  echo "failed ${1}"\n}\ntrap report ERR\n',
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'echo failed  # note' ERR\n",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'exit 1  # note' ERR\n",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\nexit1() {\n  exit 1\n  # note\n}\ntrap exit1 ERR\n",
            ),
            (
                "set -euo pipefail\n",
                "set -euo pipefail\ntrap 'echo failed  # note ${X}' ERR\n",
            ),
        ],
        ids=[
            "reports-only",
            "reports-then-fails",
            "reports-only-function-hook-with-expansion",
            "reports-only-trailing-comment",
            "reports-then-exits-one-trailing-comment",
            "reports-only-function-hook-comment-line",
            "reports-only-function-hook-comment-with-expansion",
        ],
    )
    def test_a_reporting_err_handler_reddens_no_property(self, anchor: str, mutation: str) -> None:
        """A handler that only reports the failure masks nothing.

        The rule judges the status the handler ends on, so a handler that reports
        the failure — or reports it and then exits non-zero — must stay green;
        only a handler whose last command returns 0 turns a stale lock into a pass.
        A function hook whose body carries a ``${…}`` expansion is the control for
        the truncation defect: the expansion's ``}`` must not decide the judgement,
        and the body still ends on a report, so this row stays green when the hook
        that ends on ``exit 0`` goes red. A trailing comment changes none of this:
        the comment is blanked before the status is read, so a report-only handler
        stays green whether the note trails the command, sits on its own line in
        the body, or carries an expansion — only the explicit success spellings
        are refused, and this rule never widens to ``echo``/``printf``.
        """
        assert _REFERENCE_LOCK_GUARD.count(anchor) == 1, (
            f"the mutation anchor {anchor!r} must occur exactly once in the reference "
            f"body, or the row does not measure what it names; the body is: "
            f"{_REFERENCE_LOCK_GUARD!r}"
        )

        offenders = _lockfile_guard_offenders(_REFERENCE_LOCK_GUARD.replace(anchor, mutation))

        assert offenders == {}, (
            f"the handler {mutation!r} reports the failure without masking it, so it must "
            f"redden no property; offending properties: {offenders}"
        )

    def test_the_guard_never_relocks_the_project(self, repo_root: Path) -> None:
        """A guard that rewrites the lock would pass by hiding the staleness."""
        block = _job_block_by_name(_read(repo_root, PR_CHECKS_WORKFLOW), LOCKFILE_JOB_NAME)
        offenders = [
            script
            for script in _job_scripts(block)
            if re.search(r"^\s*uv\s+lock(?![^\n]*--(?:check|locked))", script, re.MULTILINE)
        ]

        assert offenders == [], (
            f"'{LOCKFILE_JOB_NAME}' must not run a bare 'uv lock': it rewrites the lock, "
            "so the check would pass by hiding exactly the staleness it exists to report; "
            f"offending scripts: {offenders}"
        )

    def test_a_dependency_neutral_pyproject_edit_keeps_the_lock_valid(
        self,
        repo_root: Path,
        tmp_path: Path,
        tool_environment: dict[str, str],
    ) -> None:
        """The lint-only edit that reddened PR #33 must leave the lock valid."""
        project = _copy_checkout(repo_root, tmp_path / "neutral")
        _assert_probe_project_is_lockable(project, tool_environment)
        pyproject = project / "pyproject.toml"
        lock_before = (project / "uv.lock").read_bytes()
        pyproject.write_text(
            pyproject.read_text(encoding="utf-8") + DEPENDENCY_NEUTRAL_EDIT,
            encoding="utf-8",
        )

        result = _run_uv_lock_check(project, tool_environment)

        assert result.returncode == 0, (
            "a pyproject.toml edit that moves no dependency must leave the lock valid, "
            "or the guard reddens every config-only PR (PR #33, head d58ee22, where "
            f"'uv lock --check' passed); exit={result.returncode}\n"
            f"STDOUT:\n{_tail(result.stdout)}\nSTDERR:\n{_tail(result.stderr)}"
        )
        assert (project / "uv.lock").read_bytes() == lock_before, (
            "checking the lock must never rewrite it: a rewritten lock makes the working "
            "tree dirty and the check meaningless"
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
    """U12 — the secret scan runs on every head, with or without the licence.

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

    def test_the_licence_free_arm_ends_with_the_gitleaks_invocation(self, repo_root: Path) -> None:
        """Nothing may precede or follow the scan: the rule is positional, not a spelling list."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_ABSORBER_TRAILER)

    def test_the_licence_free_arm_redacts_every_finding_in_full(self, repo_root: Path) -> None:
        """``--redact`` may not carry a percentage below 100, or a finding prints in clear."""
        violations = _secret_scan_violations(_read(repo_root, CI_WORKFLOW))

        _assert_no_violations(violations, _PIN_UNLICENSED_ARM_REDACT_PARTIAL)


class TestSecretScanClassifier:
    """U18 — the classifier is pinned on synthetic workflow text, not on the file.

    Every other U12 spec reads ``.github/workflows/ci.yml``, so a rewrite of the
    parser could relax the guard while the shipped file still passes every pin.
    These specs hand ``_secret_scan_violations`` text alone — no file, no temporary
    directory — and assert both the accepted shapes and one rejected case per
    property, so the acceptance and the rejection are pinned on their own.
    """

    def test_the_two_arm_reference_shape_reports_no_violation(self) -> None:
        """The accepted two-arm shape must report nothing at all."""
        violations = _secret_scan_violations(_synthetic_scan_workflow())

        assert violations == {}, f"the reference two-arm shape must be accepted, got: {violations}"

    @pytest.mark.parametrize(
        "absorber",
        ["|| true", "|| :", "|| exit 0", "; true", "; exit 0", "|| /bin/true"],
    )
    def test_an_absorber_appended_after_the_scan_is_a_violation(self, absorber: str) -> None:
        """Any exit-code absorber after the invocation must be reported, not just ``|| true``."""
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            f'"$RUNNER_TEMP/gitleaks" git . --redact --no-banner {absorber}',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            f"an arm ending in {absorber!r} must report {_PIN_ABSORBER_TRAILER} "
            f"(a leak would be absorbed), got: {violations}"
        )

    def test_an_absorber_on_the_line_after_the_scan_is_a_violation(self) -> None:
        """The rule is positional: a separate command after the scan is still an absorber."""
        arm = f"{_REFERENCE_ARM}true\n"

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            f"a command on the line after the scan must report {_PIN_ABSORBER_TRAILER}, "
            f"got: {violations}"
        )

    @pytest.mark.parametrize("operator", ["true ||", "true &&", "true;", "if true; then"])
    def test_a_control_operator_before_the_scan_is_a_violation(self, operator: str) -> None:
        """A prefix short-circuits the scan, so the invocation must lead its own line.

        ``true || gitleaks git .`` never runs the scan and still exits 0 when the
        left command succeeds, so a real leak would publish a passing check-run
        exactly as a trailing absorber does.  The rule is positional, so the
        operator is refused whether it sits before or after the invocation.
        """
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            f'{operator} "$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            f"an arm whose scan is prefixed with {operator!r} must report "
            f"{_PIN_ABSORBER_TRAILER} (the scan may never run), got: {violations}"
        )
        assert operator in violations[_PIN_ABSORBER_TRAILER], (
            f"the detail must name the operator it refused, {operator!r}, got: "
            f"{violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    @pytest.mark.parametrize("prefix", ["true ||", "if true; then"])
    def test_a_backslash_continuation_does_not_hide_a_prefix_short_circuit(
        self, prefix: str
    ) -> None:
        r"""A continuation joins the two lines, so the prefix still short-circuits the scan.

        ``true || \`` and the invocation on the next line are one logical line: the
        shell runs the scan only when the left command fails, so the step still exits 0
        while a leak goes unscanned.  A reading that keeps each physical line sees the
        invocation alone on its line and accepts it, which is the same fail-open the
        single-line form had, so the continuation must be folded before the positional
        rule judges the prefix.
        """
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            f'{prefix} \\\n"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            f"an arm whose scan is joined to {prefix!r} by a backslash continuation "
            f"must report {_PIN_ABSORBER_TRAILER} (the scan never runs while the step "
            f"exits 0), got: {violations}"
        )
        assert prefix in violations[_PIN_ABSORBER_TRAILER], (
            f"the detail must name the control operator it refused, {prefix!r}, got: "
            f"{violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    def test_a_backslash_continuation_does_not_hide_a_trailer(self) -> None:
        """The trailer joined by a continuation stays refused: the control row for the fold.

        The joined logical line ends on ``|| true`` exactly as the two-line form does, so
        a fold that reads whole logical lines must keep the refusal rather than lose the
        trailer along with the newline.
        """
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner \\\n|| true',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            "an arm whose scan is joined to `|| true` by a backslash continuation must "
            f"report {_PIN_ABSORBER_TRAILER} (a leak would be absorbed), got: {violations}"
        )
        assert "|| true" in violations[_PIN_ABSORBER_TRAILER], (
            "the detail must name the trailer it refused, '|| true', got: "
            f"{violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    @pytest.mark.parametrize("prefix", ["true ||", "if true; then"])
    def test_a_folded_scalar_does_not_hide_a_prefix_short_circuit(self, prefix: str) -> None:
        r"""YAML folds a ``>`` scalar onto one line, so the prefix still short-circuits.

        ``run: >-`` joins the scalar's consecutive lines with a space, so the engine
        hands the shell ``true || "$RUNNER_TEMP/gitleaks" git . …`` as one command: the
        scan runs only when the left command fails, the step still exits 0, and a leak
        goes unscanned.  A reader that keeps the physical lines sees the invocation
        alone on its line and accepts it — the same fail-open the single-line and
        backslash-continuation forms had.
        """
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            f'{prefix}\n"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
        )

        violations = _secret_scan_violations(_folded_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            f"a folded scalar whose scan is joined to {prefix!r} by the fold must report "
            f"{_PIN_ABSORBER_TRAILER} (the scan never runs while the step exits 0), "
            f"got: {violations}"
        )
        assert prefix in violations[_PIN_ABSORBER_TRAILER], (
            f"the detail must name the control operator it refused, {prefix!r}, got: "
            f"{violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    def test_a_folded_scalar_keeps_a_trailer_on_the_next_line_refused(self) -> None:
        """The folded trailer row stays refused: the control for the prefix direction.

        The invocation is the scalar's second-to-last physical line and its last folded
        half, so the fold leaves ``|| true`` behind the scan on one logical line.  The
        refusal must survive the fold, which is what keeps the prefix row's RED
        attributable to the prefix alone.
        """
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n|| true',
        )

        violations = _secret_scan_violations(_folded_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            "a folded scalar whose scan is followed by `|| true` on the next line must "
            f"report {_PIN_ABSORBER_TRAILER} (a leak would be absorbed), got: {violations}"
        )
        assert "|| true" in violations[_PIN_ABSORBER_TRAILER], (
            "the detail must name the trailer it refused, '|| true', got: "
            f"{violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    def test_a_blank_line_keeps_the_next_paragraph_off_the_scan_line(self) -> None:
        """A blank line ends a folded paragraph, so the line below it stays its own.

        YAML joins only the consecutive lines of one paragraph, so the flag below the
        blank line is not the invocation's trailing text and the arm stays refused; a
        fold that joined the whole body would read ``--log-opts=HEAD`` as one of the
        scan's own flags and accept the arm.  The body carries these two paragraphs
        alone: the download and digest rules own the rest of a runnable arm.
        """
        arm = '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner\n\n--log-opts=HEAD\n'

        violations = _secret_scan_violations(_folded_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            "a blank line ends the folded paragraph, so the flag line below it is a line "
            f"of its own and must stay refused; got: {violations}"
        )
        assert "--log-opts=HEAD" in violations[_PIN_ABSORBER_TRAILER], (
            "the detail must name the line the fold kept off the scan's line, "
            f"'--log-opts=HEAD', got: {violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    def test_a_folded_scalar_keeps_a_comment_line_as_scalar_content(self) -> None:
        """A ``#`` line is content in a ``>`` body, so the fold comments the scan out.

        YAML folds ``echo start``, ``# note`` and the invocation into one command, so
        the shell reads the note as the start of a comment and never runs the scan
        while the step still exits 0.  A reader that records the note line as an empty
        entry ends the paragraph there, sees the invocation alone on its line and
        accepts the arm, which is this pin's RED.
        """
        violations = _secret_scan_violations(_folded_scan_workflow(arm=_NOTE_ABOVE_SCAN_ARM))

        assert _PIN_ABSORBER_TRAILER in violations, (
            "a folded scalar whose note line joins the scan's paragraph must report "
            f"{_PIN_ABSORBER_TRAILER} (the shell comments the scan out and the step "
            f"exits 0), got: {violations}"
        )
        assert "echo start # note" in violations[_PIN_ABSORBER_TRAILER], (
            "the detail must name the folded line the note creates, 'echo start # note', "
            f"got: {violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    def test_a_literal_scalar_drops_a_comment_line_so_the_scan_keeps_its_line(self) -> None:
        """In a ``|`` body the same note line is a shell comment, so the arm stays legal.

        The literal body hands the shell three physical lines and the ``#`` line is a
        comment of its own, so the invocation is alone on its line and the scan runs.
        The reader drops that line, which must stay dropped: recording it as content
        would report the absorber code on a legal arm.
        """
        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=_NOTE_ABOVE_SCAN_ARM))

        assert _PIN_ABSORBER_TRAILER not in violations, (
            "a literal body's note line is a shell comment, so the scan keeps its own "
            f"line and the arm is legal; got: {violations.get(_PIN_ABSORBER_TRAILER)!r}"
        )

    def test_a_folded_scalar_without_a_comment_line_still_refuses_the_prefix(self) -> None:
        """The note pin's control: the same body with no note is refused today.

        ``echo start`` and the invocation are one folded paragraph with no ``#``
        between them, so the invocation carries a prefix and the arm is refused.  The
        row holds before and after the note fix, which keeps the note pin's RED
        attributable to the comment line alone.
        """
        arm = _NOTE_ABOVE_SCAN_ARM.replace("# note\n", "")

        violations = _secret_scan_violations(_folded_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            "a folded scalar whose invocation carries the `echo start` prefix must "
            f"report {_PIN_ABSORBER_TRAILER}, got: {violations}"
        )
        assert "echo start" in violations[_PIN_ABSORBER_TRAILER], (
            f"the detail must name the prefix it refused, 'echo start', got: "
            f"{violations[_PIN_ABSORBER_TRAILER]!r}"
        )

    def test_a_more_indented_note_line_stays_literal_so_the_scan_keeps_its_line(self) -> None:
        """A note indented deeper than the body is not folded, so the arm is legal.

        YAML folds only the lines written at the body's own indentation, so a
        more-indented note line and both of its breaks stay literal: the engine
        hands the shell ``echo start``, the note as a comment line of its own, and
        then the invocation alone on its line. Bash exits 0 and the scan runs. A
        reader that drops the line's indentation joins every line, comments the
        scan out of its own reading and refuses a legal arm, which is this pin's
        RED.
        """
        violations = _secret_scan_violations(_folded_scan_workflow(arm=_DEEPER_NOTE_ABOVE_SCAN_ARM))

        assert _PIN_ABSORBER_TRAILER not in violations, (
            "a more-indented note line is literal in a folded body, so the invocation "
            "below it keeps a line of its own and the arm is legal; got: "
            f"{violations.get(_PIN_ABSORBER_TRAILER)!r}"
        )
        assert _PIN_UNLICENSED_ARM_INVOCATION not in violations, (
            "the invocation below the more-indented note must still be found, so the "
            f"reading may not drop the arm to accept it; got: {violations}"
        )

    def test_a_note_after_the_scan_is_a_shell_comment_in_both_body_styles(self) -> None:
        """A note below the scan cannot take its exit status, in either block style.

        A ``>`` body folds the note onto the scan's line as a trailing shell
        comment, and a comment cannot change the status the command before it
        leaves behind, so the engine's string runs the scan and exits 0. The same
        text as a ``|`` body hands the shell the note as a comment of its own. Both
        styles run the scan, so both must read the same; the positional rule
        refusing a folded trailing comment is this pin's RED.
        """
        folded = _secret_scan_violations(_folded_scan_workflow(arm=_NOTE_AFTER_SCAN_ARM))
        literal = _secret_scan_violations(_synthetic_scan_workflow(arm=_NOTE_AFTER_SCAN_ARM))

        assert _PIN_ABSORBER_TRAILER not in folded, (
            "a note folded onto the scan's line is a shell comment, so the scan keeps "
            f"the step's exit status and the arm is legal; got: "
            f"{folded.get(_PIN_ABSORBER_TRAILER)!r}"
        )
        assert _PIN_ABSORBER_TRAILER not in literal, (
            "the same note as a literal body is a shell comment of its own, which the "
            f"arm accepts today, so this control must stay green; got: "
            f"{literal.get(_PIN_ABSORBER_TRAILER)!r}"
        )
        assert set(folded) == set(literal), (
            "one body must read the same whichever block style writes it; the folded "
            f"body reported {sorted(folded)} and the literal body {sorted(literal)}"
        )

    def test_a_more_indented_note_after_the_scan_is_legal_in_both_body_styles(self) -> None:
        """A deeper note below the scan is literal, so it cannot take the scan's status.

        YAML folds only the lines written at the body's own indentation, so a
        more-indented note line below the invocation keeps both of its breaks and
        reaches the shell as a comment line of its own: the scan runs, the note
        cannot replace the status the command before it leaves behind, and the
        step exits with the scan's status. A ``|`` body hands the shell the same
        lines, so both styles must read this arm the same. A reader that refuses
        every line below the invocation reports the absorber code on the folded
        twin and disagrees with the literal one, which is this pin's RED.
        """
        folded = _secret_scan_violations(_folded_scan_workflow(arm=_DEEPER_NOTE_AFTER_SCAN_ARM))
        literal = _secret_scan_violations(_synthetic_scan_workflow(arm=_DEEPER_NOTE_AFTER_SCAN_ARM))

        assert _PIN_ABSORBER_TRAILER not in folded, (
            "a more-indented note below the scan is literal in a folded body, so it is a "
            "comment line of its own and the arm is legal; got: "
            f"{folded.get(_PIN_ABSORBER_TRAILER)!r}"
        )
        assert _PIN_ABSORBER_TRAILER not in literal, (
            "the same note as a literal body is a comment line of its own, which the arm "
            f"accepts today, so this control must stay green; got: "
            f"{literal.get(_PIN_ABSORBER_TRAILER)!r}"
        )
        assert _PIN_UNLICENSED_ARM_INVOCATION not in folded, (
            "the invocation above the more-indented note must still be found, so the "
            f"reading may not drop the arm to accept it; got: {folded}"
        )
        assert set(folded) == set(literal), (
            "one body must read the same whichever block style writes it; the folded "
            f"body reported {sorted(folded)} and the literal body {sorted(literal)}"
        )

    def test_an_escaped_backslash_does_not_continue_the_line(self) -> None:
        r"""An even run of backslashes is one escaped backslash, not a continuation.

        ``echo done\\`` ends the shell's line: the second backslash quotes the first,
        so the invocation below it is a command of its own and the arm is legal.
        Folding any trailing backslash joins the scan onto ``echo done\`` and refuses a
        legal arm, so only an odd run may continue the line.
        """
        escaped = "echo done" + "\\\\"
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            f'{escaped}\n"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER not in violations, (
            "an escaped backslash ends the shell's line, so the scan below it is a "
            "command of its own and the arm is legal; got: "
            f"{violations.get(_PIN_ABSORBER_TRAILER)!r}"
        )
        assert violations == {}, (
            f"the escaped-backslash arm is legal in every direction, got: {violations}"
        )

    @pytest.mark.parametrize(
        "trailer",
        ["2>&1", '| tee "$RUNNER_TEMP/scan.log"', "|| { echo failed; exit 1; }"],
    )
    def test_the_absorber_detail_states_the_positional_rule(self, trailer: str) -> None:
        """A harmless trailer is still refused, but the detail must state the real rule.

        ``2>&1`` only redirects, the arm sets ``pipefail`` and the ``|| { …; exit 1; }``
        handler re-raises, so none of these absorbs the exit code.  The refusal stays
        fail-closed, and its detail must name the positional rule — nothing before the
        invocation and nothing after it — instead of claiming every trailer absorbs.
        """
        arm = _REFERENCE_ARM.replace(
            '"$RUNNER_TEMP/gitleaks" git . --redact --no-banner',
            f'"$RUNNER_TEMP/gitleaks" git . --redact --no-banner {trailer}',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_ABSORBER_TRAILER in violations, (
            f"the fail-closed rule refuses {trailer!r} too, so it must report "
            f"{_PIN_ABSORBER_TRAILER}, got: {violations}"
        )
        detail = violations[_PIN_ABSORBER_TRAILER]
        assert "precede" in detail and "follow" in detail, (
            "the detail must state the positional rule: no command may precede the "
            f"invocation and nothing but its flags may follow it; got: {detail!r}"
        )
        assert "absorbs the scan's exit code" not in detail, (
            f"{trailer!r} does not absorb the exit code, so the detail must not claim "
            f"it does; got: {detail!r}"
        )

    @pytest.mark.parametrize("flags", ["--redact 0", "--redact=0", "--redact 50", "--redact=99"])
    def test_a_partial_redaction_percentage_is_a_violation(self, flags: str) -> None:
        """A ``--redact`` value below 100 prints a share of the findings in clear."""
        arm = _REFERENCE_ARM.replace("--redact --no-banner", f"{flags} --no-banner")

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_UNLICENSED_ARM_REDACT_PARTIAL in violations, (
            f"`{flags}` must report {_PIN_UNLICENSED_ARM_REDACT_PARTIAL}, got: {violations}"
        )

    @pytest.mark.parametrize("flags", ["--redact", "--redact=100", "--redact 100"])
    def test_a_full_redaction_is_accepted(self, flags: str) -> None:
        """Bare ``--redact`` (100 %) and an explicit 100 % are both full redaction."""
        arm = _REFERENCE_ARM.replace("--redact --no-banner", f"{flags} --no-banner")

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_UNLICENSED_ARM_REDACT_PARTIAL not in violations, (
            f"`{flags}` is full redaction and must not report "
            f"{_PIN_UNLICENSED_ARM_REDACT_PARTIAL}, got: {violations}"
        )
        assert _PIN_UNLICENSED_ARM_REDACT not in violations, (
            f"`{flags}` passes --redact and must not report {_PIN_UNLICENSED_ARM_REDACT}, "
            f"got: {violations}"
        )

    def test_a_checksum_file_checked_before_extracting_is_accepted(self) -> None:
        """A digest written to a file and checked with ``--check`` is a valid verification."""
        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=_CHECKSUM_FILE_ARM))

        assert violations == {}, (
            "a checksum file verified with `sha256sum --check` before the extraction is "
            f"the same guarantee as the inline form and must be accepted, got: {violations}"
        )

    def test_a_digest_literal_after_the_check_is_a_violation(self) -> None:
        """The literal must be findable before the check, or the check verified nothing."""
        arm = _CHECKSUM_FILE_ARM.replace(
            f'echo "{_GITLEAKS_ARCHIVE_DIGEST}  $RUNNER_TEMP/gitleaks.tar.gz"'
            ' > "$RUNNER_TEMP/gitleaks.sha256"\n'
            'sha256sum --check "$RUNNER_TEMP/gitleaks.sha256"\n',
            'sha256sum --check "$RUNNER_TEMP/gitleaks.sha256"\n'
            f'echo "{_GITLEAKS_ARCHIVE_DIGEST}  $RUNNER_TEMP/gitleaks.tar.gz"'
            ' > "$RUNNER_TEMP/gitleaks.sha256"\n',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_UNLICENSED_ARM_DIGEST in violations, (
            "a digest literal that only appears after the check verified nothing and must "
            f"report {_PIN_UNLICENSED_ARM_DIGEST}, got: {violations}"
        )

    def test_a_checksum_checked_after_extracting_is_an_order_violation(self) -> None:
        """The check must precede the extraction, whatever form it takes."""
        arm = _CHECKSUM_FILE_ARM.replace(
            'sha256sum --check "$RUNNER_TEMP/gitleaks.sha256"\n'
            'tar -xzf "$RUNNER_TEMP/gitleaks.tar.gz" -C "$RUNNER_TEMP" gitleaks\n',
            'tar -xzf "$RUNNER_TEMP/gitleaks.tar.gz" -C "$RUNNER_TEMP" gitleaks\n'
            'sha256sum --check "$RUNNER_TEMP/gitleaks.sha256"\n',
        )

        violations = _secret_scan_violations(_synthetic_scan_workflow(arm=arm))

        assert _PIN_UNLICENSED_ARM_DIGEST_ORDER in violations, (
            "a check that runs after the extraction must report "
            f"{_PIN_UNLICENSED_ARM_DIGEST_ORDER}, got: {violations}"
        )
        assert _PIN_UNLICENSED_ARM_DIGEST not in violations, (
            "the digest is present, only out of order: this must not be reported as a "
            f"missing digest, got: {violations}"
        )


def _first_resolvable_gating_name(gating: Sequence[str], workflows: Mapping[str, str]) -> str:
    """Return the first G3 name a mutation probe can edit, or fail loudly.

    A probe edits the file that owns a gating job, and it may only add a shape to
    a workflow that already triggers on ``pull_request``: a missing trigger is a
    different shape and its own pin.

    Args:
        gating: The ``<workflow> / <job>`` names conventions §10.1 G3 lists.
        workflows: One entry per workflow file, keyed by its document-root name.

    Returns:
        The first name whose workflow and job both resolve and whose workflow lists
        ``pull_request``.

    """
    declarations = _declarations_from_texts(workflows)
    for name in gating:
        workflow_name, _, job_name = name.partition(" / ")
        declaration = declarations.get(workflow_name)
        if declaration is None or job_name not in declaration.conditions:
            continue
        if "pull_request" in declaration.events:
            return name
    message = (
        "no G3 name resolves to a workflow and job that trigger on `pull_request`, so no "
        f"probe can add a disarm shape to one; G3 names: {list(gating)}"
    )
    raise AssertionError(message)


def _report_after_editing_workflow(
    repo_root: Path, edit: Callable[[str, str], str]
) -> tuple[str, list[str]]:
    """Return the probed gating name and the guard's report after one text edit.

    The probe reads the shipped gating names and workflow texts and edits one of
    them in memory, so the checkout is never mutated, two probes cannot leak into
    each other and a failure can only come from the shape the probe adds.

    Args:
        repo_root: Checkout to read conventions §10.1 G3 and the workflows from.
        edit: Called with the probed workflow's text and the check-run name of the
            job the probe targets; returns the edited text.

    Returns:
        The probed ``<workflow> / <job>`` name and every name the guard reports.

    """
    gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))
    assert gating, "docs/CONVENTIONS.md §10.1 must keep its G3 gating-name list"
    workflows = _workflow_texts(repo_root)
    name = _first_resolvable_gating_name(gating, workflows)
    workflow_name, _, job_name = name.partition(" / ")
    edited = dict(workflows)
    edited[workflow_name] = edit(workflows[workflow_name], job_name)
    return name, _unreachable_gating_names(gating, edited)


def _with_job_condition(text: str, job_name: str, condition: str) -> str:
    """Return the workflow with one job's job-level ``if:`` set to ``condition``.

    An existing job-level ``if:`` is replaced and an absent one is inserted under
    the job key, which is the way ``security.yml`` and ``ci.yml`` each write it.

    Args:
        text: Workflow YAML as written.
        job_name: The check-run name of the job to disarm.
        condition: The ``if:`` expression the job must carry.

    Returns:
        The edited workflow text.

    """
    job_id = _job_block_by_name(text, job_name)[0].strip().removesuffix(":")
    lines = text.splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if len(line) - len(line.lstrip()) == 2 and line.strip() == f"{job_id}:"
    )
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].strip() and len(lines[index]) - len(lines[index].lstrip()) <= 2
        ),
        len(lines),
    )
    replacement = f"{' ' * _JOB_KEY_INDENT}if: {condition}"
    for index in range(start + 1, end):
        line = lines[index]
        if len(line) - len(line.lstrip()) != _JOB_KEY_INDENT:
            continue
        match = _JOB_KEY.match(line.strip())
        if match is not None and match.group("key") == "if":
            return "\n".join([*lines[:index], replacement, *lines[index + 1 :]]) + "\n"
    return "\n".join([*lines[: start + 1], replacement, *lines[start + 1 :]]) + "\n"


def _with_trigger_option(text: str, event: str, option: str, value: str) -> str:
    """Return the workflow with ``option: value`` set on one ``on:`` event.

    A trigger option block is written one level deeper than its event key. The
    option replaces a line of the same key when the block carries one and is
    inserted directly under the event key when it does not, which are the two
    shapes ``paths:`` and ``types:`` take in a hand-written workflow.

    Args:
        text: Workflow YAML as written.
        event: The ``on:`` event key to edit, for example ``pull_request``.
        option: The event option key, for example ``paths`` or ``types``.
        value: The option's flow value, for example ``['src/**']``.

    Returns:
        The edited workflow text.

    """
    lines = text.splitlines()
    on_index = next(
        index
        for index, line in enumerate(lines)
        if not line.startswith((" ", "\t", "#")) and line.strip() == "on:"
    )
    event_indent: int | None = None
    event_index: int | None = None
    for index in range(on_index + 1, len(lines)):
        line = lines[index]
        if not line.strip() or line.strip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            break
        if event_indent is None:
            event_indent = indent
        if indent != event_indent:
            continue
        match = _WORKFLOW_KEY.match(line.strip())
        if match is not None and match.group("key") == event:
            event_index = index
            break
    assert event_index is not None and event_indent is not None, (
        f"the probe cannot edit `{event}:` in this workflow: its document-root `on:` block "
        "does not list that event as a key at the block's own indentation"
    )
    option_indent = event_indent + 2
    replacement = f"{' ' * option_indent}{option}: {value}"
    end = next(
        (
            index
            for index in range(event_index + 1, len(lines))
            if lines[index].strip()
            and len(lines[index]) - len(lines[index].lstrip()) <= event_indent
        ),
        len(lines),
    )
    for index in range(event_index + 1, end):
        line = lines[index]
        if len(line) - len(line.lstrip()) != option_indent:
            continue
        match = _WORKFLOW_KEY.match(line.strip())
        if match is not None and match.group("key") == option:
            return "\n".join([*lines[:index], replacement, *lines[index + 1 :]]) + "\n"
    return "\n".join([*lines[: event_index + 1], replacement, *lines[event_index + 1 :]]) + "\n"


def _on_block_body(lines: Sequence[str], event: str) -> tuple[list[str], int, int, int]:
    """Return the ``on:`` block's lines and where one event key sits in them.

    The block is read the way YAML reads it: every line between the document-root
    ``on:`` key and the next column-0 line, with the event keys all at one
    indentation and an event's own options deeper still.

    Args:
        lines: Workflow lines, original indentation intact.
        event: The event key the probe edits, for example ``pull_request``.

    Returns:
        The block's own lines, the index of the document-root ``on:`` line, the
        offset of the event key inside the returned block and the indentation the
        event keys share.

    """
    on_index = next(
        index
        for index, line in enumerate(lines)
        if not line.startswith((" ", "\t", "#")) and line.strip() == "on:"
    )
    end = next(
        (
            index
            for index in range(on_index + 1, len(lines))
            if lines[index].strip() and len(lines[index]) - len(lines[index].lstrip()) == 0
        ),
        len(lines),
    )
    body = list(lines[on_index + 1 : end])
    indents = [len(line) - len(line.lstrip()) for line in body if line.strip()]
    empty_block = (
        "the probe cannot edit a trigger option in a workflow whose document-root `on:` "
        "block declares no event key"
    )
    assert indents, empty_block
    event_indent = min(indents)
    event_offset: int | None = None
    for offset, line in enumerate(body):
        if len(line) - len(line.lstrip()) != event_indent:
            continue
        match = _WORKFLOW_KEY.match(line.strip())
        if match is not None and match.group("key") == event:
            event_offset = offset
            break
    missing_event = (
        f"the probe cannot edit `{event}:` in this workflow: its document-root `on:` block "
        "does not list that event as a key at the block's own indentation"
    )
    assert event_offset is not None, missing_event
    return body, on_index, event_offset, event_indent


def _with_four_space_trigger_option(text: str, event: str, option: str, value: str) -> str:
    """Return the workflow with its ``on:`` block in 4-space steps and one option set.

    YAML bounds an option's indentation only to "deeper than its event key", so a
    workflow that indents every level of its ``on:`` block by four spaces is legal
    and declares the same filters as the two-space spelling. The probe widens the
    block to that shape, so a reader that accepts only ``event_indent + 2`` sees no
    option at all.

    Args:
        text: Workflow YAML as written.
        event: The event key to edit, for example ``pull_request``.
        option: The event option key, for example ``paths`` or ``types``.
        value: The option's flow value, for example ``['src/**']``.

    Returns:
        The edited workflow text.

    """
    lines = text.splitlines()
    body, on_index, event_offset, event_indent = _on_block_body(lines, event)
    widened = [
        " " * ((len(line) - len(line.lstrip())) * 2) + line.lstrip() if line.strip() else line
        for line in body
    ]
    tail = lines[on_index + 1 + len(body) :]
    event_indent *= 2
    option_indent = event_indent * 2
    replacement = f"{' ' * option_indent}{option}: {value}"
    block_end = next(
        (
            offset
            for offset in range(event_offset + 1, len(widened))
            if widened[offset].strip()
            and len(widened[offset]) - len(widened[offset].lstrip()) <= event_indent
        ),
        len(widened),
    )
    for offset in range(event_offset + 1, block_end):
        line = widened[offset]
        if len(line) - len(line.lstrip()) != option_indent:
            continue
        match = _WORKFLOW_KEY.match(line.strip())
        if match is not None and match.group("key") == option:
            widened[offset] = replacement
            break
    else:
        widened.insert(event_offset + 1, replacement)
    return "\n".join([*lines[: on_index + 1], *widened, *tail]) + "\n"


def _with_trigger_option_at_step_width(
    text: str, event: str, option: str, value: str, steps: int
) -> str:
    """Return the workflow with its ``on:`` block in ``steps``-wide nesting and one option set.

    YAML bounds an option's indentation only to "deeper than its event key", so a
    workflow may nest every level of its ``on:`` block by any width. The probe
    multiplies each non-blank level by ``steps`` and writes the option two rescaled
    levels below the event key, so a reader that hardcodes the offsets the shipped
    probes exercise (``+2`` for the live tree, ``+4`` for the 4-space spelling)
    reads no option at a third width.

    Args:
        text: Workflow YAML as written.
        event: The event key to edit, for example ``pull_request``.
        option: The event option key, for example ``paths`` or ``types``.
        value: The option's flow value, for example ``['src/**']``.
        steps: The indentation width every level of the ``on:`` block is multiplied by.

    Returns:
        The edited workflow text.

    """
    lines = text.splitlines()
    on_index = next(
        (
            index
            for index, line in enumerate(lines)
            if not line.startswith((" ", "\t", "#")) and line.strip() == "on:"
        ),
        None,
    )
    assert on_index is not None, (
        "the probe cannot edit a trigger option in a workflow whose document-root `on:` "
        "key is not at column 0"
    )
    body, _, event_offset, event_indent = _on_block_body(lines, event)
    rescaled = [
        " " * ((len(line) - len(line.lstrip())) * steps) + line.lstrip() if line.strip() else line
        for line in body
    ]
    tail = lines[on_index + 1 + len(body) :]
    event_indent *= steps
    option_indent = event_indent * 2
    replacement = f"{' ' * option_indent}{option}: {value}"
    block_end = next(
        (
            offset
            for offset in range(event_offset + 1, len(rescaled))
            if rescaled[offset].strip()
            and len(rescaled[offset]) - len(rescaled[offset].lstrip()) <= event_indent
        ),
        len(rescaled),
    )
    for offset in range(event_offset + 1, block_end):
        line = rescaled[offset]
        if len(line) - len(line.lstrip()) != option_indent:
            continue
        match = _WORKFLOW_KEY.match(line.strip())
        if match is not None and match.group("key") == option:
            rescaled[offset] = replacement
            break
    else:
        rescaled.insert(event_offset + 1, replacement)
    return "\n".join([*lines[: on_index + 1], *rescaled, *tail]) + "\n"


def _with_block_sequence_trigger_option(
    text: str, event: str, option: str, items: Sequence[str]
) -> str:
    """Return the workflow with one trigger option written as a block sequence.

    ``types:`` above ``- opened`` lines is the same list as the flow spelling
    ``types: [opened]``, and both are legal YAML, so a reader that reads only the
    inline value judges an empty list.

    Args:
        text: Workflow YAML as written.
        event: The event key to edit, for example ``pull_request``.
        option: The event option key, for example ``types``.
        items: The sequence entries, one per ``- item`` line.

    Returns:
        The edited workflow text.

    """
    lines = text.splitlines()
    body, on_index, event_offset, event_indent = _on_block_body(lines, event)
    tail = lines[on_index + 1 + len(body) :]
    option_indent = event_indent + 2
    block_end = next(
        (
            offset
            for offset in range(event_offset + 1, len(body))
            if body[offset].strip()
            and len(body[offset]) - len(body[offset].lstrip()) <= event_indent
        ),
        len(body),
    )
    declared: list[str] = []
    for offset in range(event_offset + 1, block_end):
        line = body[offset]
        if len(line) - len(line.lstrip()) != option_indent:
            continue
        match = _WORKFLOW_KEY.match(line.strip())
        if match is not None:
            declared.append(match.group("key"))
    already_declared = (
        f"the probe writes `{option}:` as a block sequence, so the event's block must not "
        f"already declare that key; `{event}:` declares {declared}"
    )
    assert option not in declared, already_declared
    replacement = [
        f"{' ' * option_indent}{option}:",
        *(f"{' ' * (option_indent + 2)}- {item}" for item in items),
    ]
    body[event_offset + 1 : event_offset + 1] = replacement
    return "\n".join([*lines[: on_index + 1], *body, *tail]) + "\n"


class TestRequiredCheckFence:
    """U16 — the recommended check list is the G3 set, and every name is real.

    ``.github/CI-CD.md`` recommends the required status checks and conventions
    §10.1 G3 requires them, so the two lists are one fact written twice. They
    drifted four times — Integration, PR size, Env var documentation, then the two
    ``Detect project layout`` jobs — and every repair was prose-only because no
    spec read the document. Both sides are parsed into sets, so a prose edit keeps
    the pin green while an added, removed or renamed check fails it and names the
    difference.

    The second spec closes the gap from the other end. A gating name that no
    workflow job produces is a required check that can never report, so the merge
    would wait on a run that does not exist; and the two detectors share the bare
    job name ``Detect project layout``, which is why the pair is matched rather
    than the job name alone.

    Existence is not reachability, so the third spec checks the runner's side. A
    gating job that never starts on a ``pull_request`` head is the same failure —
    the check never reports and every PR waits on it — and that is the only reason
    ``.github/CI-CD.md`` warns against requiring ``Scorecard`` in prose. A name is
    reachable when its workflow's ``on:`` block lists ``pull_request`` and the
    job's own ``if:`` does not filter that event out; the ``dependabot[bot]`` /
    ``renovate/`` carve-out conventions §10.1 G2 documents is not such a filter.
    A name that resolves to no workflow or job is the second spec's failure and is
    not reported here, so a rename reddens the pin that names the missing job.

    Listing ``pull_request`` is not yet reachability: a job-level ``if:`` that is a
    constant false, a ``paths:`` or ``paths-ignore:`` filter and a ``types:`` list
    without ``opened`` each drop the check from most or all PR heads without ever
    naming ``github.event_name``, so an event-comparison reader reports nothing.
    The shipped tree carries none of the three shapes, so the mutation cases below
    edit the real workflow text in memory and hold the guard to reporting the pair
    and the clause that disarms it. Their accepted-shape counterparts keep a
    ``needs:`` gate, a bot carve-out, a ``branches:`` filter and a ``types:`` list
    with ``opened`` reachable, which is what stops the repair from becoming "any
    ``if:``, or any trigger option block, is a refusal".

    Each of those three shapes has more than one legal spelling, and the guard has
    to judge the shape rather than one spelling of it. An ``on:`` block may indent
    every level by four spaces instead of two, which puts the options at
    ``event_indent + 4``; a ``types:`` list may be written as a block sequence, so
    the activities sit on ``- item`` lines under an empty value; and ``(false)``,
    ``FALSE``, ``${{ (false) }}``, ``${{ false }} && true`` and ``!true`` all
    evaluate to false without being the bare atom. Every one of those rows is
    pinned against its own accepted control — ``branches: [main]``, a ``types:``
    list that keeps ``opened``, ``TRUE``, ``!false``, ``false || true`` — so a
    wider reader cannot become "any deeper line is a filter" or "any condition this
    guard cannot parse is a refusal".

    Reachability is judged through the *spelling* of the job-level key as well as
    its value. YAML accepts whitespace before a colon and reads a quoted key as the
    bare one, so ``if :`` and ``"if":`` carry the same condition as ``if:``; a
    reader that matches only the tight, bare spelling reports such a job as
    unconditional, and a one-character edit filters a required check off every pull
    request while this class stays green. The tree's own conditions are read two
    ways, an inline value and the ``|`` block scalar of the bot carve-out, so the
    block scalar's joined reading is pinned too: widening the reader must not
    change what the shipped workflows already read as.

    A job-level ``if:`` is judged on its *value*, but YAML keeps one value per key
    and a parser keeps the last duplicate, so a gating job written with two ``if:``
    lines has no single condition. A first-match read reports the carve-out-then-
    ``push`` order reachable while the ``push`` filter it hides is the value that
    takes effect, and a last-match read repairs that order while breaking the
    mirror one. The duplicate is therefore judged in both orders, through a real
    gating job, and the shipped one-line carve-out is the calibration that stops
    the repair from refusing every job that declares an ``if:`` at all.
    """

    def test_the_recommended_required_check_list_equals_the_g3_set(self, repo_root: Path) -> None:
        """The CI-CD.md fence and §10.1 G3 must list the same check-run names."""
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))
        document = _read(repo_root, CI_CD_DOCUMENT)
        fence = _fenced_block_after_heading(document, REQUIRED_CHECK_HEADING, holding=gating)
        blocks = _fenced_blocks_after_heading(document, REQUIRED_CHECK_HEADING)

        assert gating, "docs/CONVENTIONS.md §10.1 must keep its G3 gating-name list"
        assert fence, (
            f"{CI_CD_DOCUMENT} must keep its recommended required-check list as a fenced "
            f"block under '{REQUIRED_CHECK_HEADING}' that names at least one "
            f"{CONVENTIONS_DOCUMENT} §10.1 G3 check; that heading introduces "
            f"{len(blocks)} fenced block(s), none of them the check list: {blocks}"
        )
        fence_duplicates = sorted({entry for entry in fence if fence.count(entry) > 1})
        gating_duplicates = sorted({entry for entry in gating if gating.count(entry) > 1})
        assert fence_duplicates == [] and gating_duplicates == [], (
            "a check name must appear once per list, or one of the two counts the same "
            f"check twice: {CI_CD_DOCUMENT} repeats {fence_duplicates}, "
            f"{CONVENTIONS_DOCUMENT} §10.1 repeats {gating_duplicates}"
        )
        only_in_fence = sorted(set(fence) - set(gating))
        only_in_gating = sorted(set(gating) - set(fence))
        assert only_in_fence == [] and only_in_gating == [], (
            f"{CI_CD_DOCUMENT}'s required-check fence and {CONVENTIONS_DOCUMENT} §10.1 G3 "
            "must name the same checks; "
            f"only-in-fence: {only_in_fence}; only-in-G3: {only_in_gating}"
        )

    def test_every_gating_name_maps_to_a_real_workflow_and_job(self, repo_root: Path) -> None:
        """Every G3 name must name a workflow's ``name:`` and one of its job names."""
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))
        declarations = _workflow_job_names_by_workflow(repo_root)

        assert gating, "docs/CONVENTIONS.md §10.1 must keep its G3 gating-name list"
        unresolved: list[str] = []
        for name in gating:
            workflow_name, _, job_name = name.partition(" / ")
            if not job_name:
                unresolved.append(f"{name} is not a '<workflow> / <job>' pair")
            elif declarations.get(workflow_name) is None:
                unresolved.append(
                    f"{name}: no workflow under {WORKFLOWS_DIRECTORY} declares "
                    f"name: {workflow_name}"
                )
            elif job_name not in declarations[workflow_name]:
                unresolved.append(
                    f"{name}: workflow '{workflow_name}' declares no job named '{job_name}' "
                    f"(it declares {sorted(declarations[workflow_name])})"
                )
        assert unresolved == [], (
            "a G3 name no workflow job produces is a required check that can never "
            f"report and would block every merge forever; unresolved: {unresolved}"
        )

    def test_every_gating_name_is_reachable_on_a_pull_request(self, repo_root: Path) -> None:
        """Every G3 check must be able to report on a ``pull_request`` head.

        A name the workflow does not trigger on, or a job whose ``if:`` filters the
        event out, produces no check-run on a PR head, so requiring it blocks every
        merge forever — the failure ``.github/CI-CD.md`` records as prose. The
        mutation cases below hold the same guard to the shapes the shipped tree
        does not carry (a literal-false ``if:``, a ``paths:``/``paths-ignore:``
        filter and a ``types:`` list without ``opened``), so this case reads the
        live tree and they read the same guard over an edited copy of it.
        """
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))

        assert gating, "docs/CONVENTIONS.md §10.1 must keep its G3 gating-name list"
        unreachable = _unreachable_gating_names(gating, _workflow_texts(repo_root))
        assert unreachable == [], (
            "a gating name whose job cannot run on a `pull_request` head is a required check "
            f"that never reports, so every PR waits forever on it; unreachable: {unreachable}"
        )

    @pytest.mark.parametrize(
        "condition",
        ["false", "${{ false }}", "false && github.event_name == 'pull_request'"],
    )
    def test_a_gating_job_disarmed_with_a_literal_false_condition_is_reported(
        self, repo_root: Path, condition: str
    ) -> None:
        """A constant-false job-level ``if:`` never runs, so its check never reports.

        Rewriting the shipped ``if: github.event_name == 'pull_request'`` as
        ``false`` or ``${{ false }}`` leaves the condition with no
        ``github.event_name`` token, which an event-comparison reader accepts as
        "not an event filter", so the check silently never appears on a head.
        """
        name, reported = _report_after_editing_workflow(
            repo_root, lambda text, job: _with_job_condition(text, job, condition)
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"a gating job whose job-level `if:` is `{condition}` can never run, so its "
            f"check never appears on a pull request head; the guard reported {reported} and "
            f"not {name} — a condition with no `github.event_name` token that is a constant "
            "false is a refusal, not an `if:` the guard cannot judge"
        )
        assert "false" in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows to "
            f"drop the constant-false `if:`; got: {findings[0]}"
        )

    @pytest.mark.parametrize(
        "condition",
        [
            "${{ true }}",
            "always()",
            "false || github.actor != 'dependabot[bot]'",
            "needs.project.outputs.python == 'true'",
        ],
    )
    def test_a_gating_job_whose_condition_can_still_run_is_not_reported(
        self, repo_root: Path, condition: str
    ) -> None:
        """A condition that reads no event name is not automatically a refusal.

        The ``needs:`` detector gates and the ``dependabot[bot]`` carve-out read no
        ``github.event_name`` token, and ``false || <carve-out>`` stays true for
        every non-bot head, so a repair that reads "no event-name token" as false
        would redden the gates this class already protects.
        """
        name, reported = _report_after_editing_workflow(
            repo_root, lambda text, job: _with_job_condition(text, job, condition)
        )
        findings = [entry for entry in reported if name in entry]

        assert findings == [], (
            f"a job-level `if:` of `{condition}` can still run on a pull request, so its "
            f"check does report; the guard reported {name} as unreachable: {findings}"
        )

    @pytest.mark.parametrize(
        ("option", "value"),
        [("paths", "['src/**']"), ("paths-ignore", "['docs/**']")],
    )
    def test_a_pull_request_trigger_narrowed_by_a_path_filter_is_reported(
        self, repo_root: Path, option: str, value: str
    ) -> None:
        """A path-filtered workflow does not report the check on every PR head.

        ``paths:`` runs the workflow only for PRs that touch the listed paths and
        ``paths-ignore:`` only for PRs that touch anything else, so both leave the
        required check missing from the heads they skip.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_trigger_option(text, "pull_request", option, value),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"`{option}:` on the `pull_request:` trigger makes the workflow skip the PRs it "
            f"does not match, so {name} cannot be a required check; the guard reported "
            f"{reported} and not {name}"
        )
        assert "path" in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows to "
            f"drop the path filter; got: {findings[0]}"
        )

    @pytest.mark.parametrize(
        ("event", "option", "value"),
        [("pull_request", "branches", "[main]"), ("push", "paths", "['src/**']")],
    )
    def test_a_trigger_filter_that_does_not_narrow_a_pull_request_head_is_not_reported(
        self, repo_root: Path, event: str, option: str, value: str
    ) -> None:
        """Only a filter on the ``pull_request:`` block can hide the check from a PR.

        ``branches: [main]`` still runs for every PR that targets ``main``, which is
        every PR this repository merges, and a ``paths:`` filter on the ``push:``
        block says nothing about a PR head; reporting either would redden
        ``codeql.yml`` or ``ci.yml`` as they ship.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_trigger_option(text, event, option, value),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings == [], (
            f"`{option}:` on the `{event}:` trigger does not keep the check off a pull "
            f"request head, so {name} stays reachable; the guard reported it: {findings}"
        )

    @pytest.mark.parametrize("value", ["[labeled]", "[reopened]"])
    def test_a_pull_request_trigger_whose_types_drop_opened_is_reported(
        self, repo_root: Path, value: str
    ) -> None:
        """A ``types:`` list without ``opened`` never runs for a newly opened PR.

        ``types:`` replaces GitHub's default activity set, which includes
        ``opened``, so ``[labeled]`` and ``[reopened]`` leave the first head of a PR
        with no check-run to require.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_trigger_option(text, "pull_request", "types", value),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"`types: {value}` drops `opened`, so the workflow never runs for a newly "
            f"opened PR and {name} cannot be a required check; the guard reported "
            f"{reported} and not {name}"
        )
        assert "types" in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows to "
            f"widen `types:` with `opened`; got: {findings[0]}"
        )

    @pytest.mark.parametrize("value", ["[opened]", "[opened, synchronize, reopened]"])
    def test_a_pull_request_trigger_whose_types_keep_opened_is_not_reported(
        self, repo_root: Path, value: str
    ) -> None:
        """``types:`` that keeps ``opened`` still reports the check on a new PR.

        ``pr-checks.yml`` ships a wider list that includes ``opened`` and a workflow
        with no ``types:`` keeps GitHub's default set, which also includes it; a
        repair that refused any ``types:`` list would redden the shipped workflow,
        so the accepted shapes are pinned beside the refused one.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_trigger_option(text, "pull_request", "types", value),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings == [], (
            f"`types: {value}` keeps `opened`, so the workflow runs for a newly opened PR "
            f"and {name} can report; the guard reported it: {findings}"
        )

    @pytest.mark.parametrize(
        ("option", "value", "clause"),
        [
            ("paths", "['src/**']", "path"),
            ("paths-ignore", "['docs/**']", "path"),
            ("types", "[labeled]", "types"),
        ],
        ids=["paths", "paths-ignore", "types-without-opened"],
    )
    def test_a_four_space_indented_pull_request_option_is_reported(
        self, repo_root: Path, option: str, value: str, clause: str
    ) -> None:
        """A trigger block indented in 4-space steps carries the same filter.

        YAML bounds an option's indentation only to "deeper than its event key", so a
        workflow whose whole ``on:`` block is indented by four spaces
        (``pull_request:`` at 4, ``paths:`` at 8) declares the same filter as the
        two-space spelling. A reader that accepts an option only at
        ``event_indent + 2`` reads no option at all, so every disarm in such a
        workflow is silent.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_four_space_trigger_option(text, "pull_request", option, value),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"`{option}: {value}` on the `pull_request:` trigger makes the workflow skip "
            f"the PRs it does not match, whatever the block's indentation, so {name} "
            f"cannot be a required check; the guard reported {reported} and not {name}"
        )
        assert clause in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows "
            f"to drop the filter; got: {findings[0]}"
        )

    @pytest.mark.parametrize(
        ("option", "value"),
        [("branches", "[main]"), ("types", "[opened, synchronize]")],
        ids=["branches", "types-with-opened"],
    )
    def test_a_four_space_indented_pull_request_option_that_does_not_narrow_is_not_reported(
        self, repo_root: Path, option: str, value: str
    ) -> None:
        """Widening the option reader must not turn every legal option into a refusal.

        ``branches: [main]`` still runs for every PR that targets ``main``, and a
        ``types:`` list that keeps ``opened`` still runs for a newly opened PR, so
        both stay reachable in the 4-space spelling just as in the two-space one.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_four_space_trigger_option(text, "pull_request", option, value),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings == [], (
            f"`{option}: {value}` on the `pull_request:` trigger does not keep the check "
            f"off a pull request head, so {name} stays reachable; the guard reported it: "
            f"{findings}"
        )

    @pytest.mark.parametrize("steps", [3, 4], ids=["width-3", "width-4"])
    def test_a_pull_request_option_at_any_step_width_is_reported(
        self, repo_root: Path, steps: int
    ) -> None:
        """A trigger block nested at any width carries the same filter.

        YAML bounds an option's indentation only to "deeper than its event key", so a
        workflow whose ``on:`` block nests every level ``steps`` times (for ``steps``
        of 3, ``pull_request:`` at 6 and ``paths:`` at 12) declares the same filter as
        the two-space spelling. A reader that accepts only the two offsets the shipped
        probes exercise — ``event_indent + 2`` for the live tree and ``+4`` for the
        4-space spelling — reads no option at a third width, so every disarm in such a
        workflow is silent.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_trigger_option_at_step_width(
                text, "pull_request", "paths", "['src/**']", steps
            ),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"`paths: ['src/**']` on the `pull_request:` trigger makes the workflow skip "
            f"the PRs it does not match, whatever width the `on:` block nests its levels "
            f"by, so {name} cannot be a required check; at a {steps}-wide block the guard "
            f"reported {reported} and not {name}"
        )
        assert "path" in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows "
            f"to drop the path filter; got: {findings[0]}"
        )

    @pytest.mark.parametrize("steps", [3, 4], ids=["width-3", "width-4"])
    def test_a_pull_request_option_at_any_step_width_that_does_not_narrow_is_not_reported(
        self, repo_root: Path, steps: int
    ) -> None:
        """A wider option reader must not turn any deeper line into a filter.

        ``types: [opened, synchronize]`` keeps ``opened``, so the workflow still runs
        for a newly opened PR at any nesting width; refusing it would report the
        shipped trigger shapes as unreachable and would also let a reader that treats
        every deeper line as a filter pass the rows that pin the refused shapes.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_trigger_option_at_step_width(
                text, "pull_request", "types", "[opened, synchronize]", steps
            ),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings == [], (
            "`types: [opened, synchronize]` keeps `opened`, so the workflow runs for a "
            f"newly opened PR and {name} can report at a {steps}-wide `on:` block; the "
            f"guard reported it: {findings}"
        )

    def test_a_block_sequence_types_that_keeps_opened_is_not_reported(
        self, repo_root: Path
    ) -> None:
        """``types:`` above ``- opened`` lines is the flow list, not an empty list.

        ``types:`` above ``- opened`` and ``- synchronize`` is legal YAML and the
        same set of activities as ``types: [opened, synchronize]``. Reading only
        the inline value judges an empty list, which drops ``opened`` and refuses a
        workflow that can report on every new PR.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_block_sequence_trigger_option(
                text, "pull_request", "types", ["opened", "synchronize"]
            ),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings == [], (
            "a block-sequence `types:` that keeps `opened` still runs for a newly opened "
            f"PR, so {name} can report; the guard reported it: {findings}"
        )

    @pytest.mark.parametrize(
        ("items", "dropped"), [(["labeled"], "labeled"), (["reopened"], "reopened")]
    )
    def test_a_block_sequence_types_that_drops_opened_is_reported(
        self, repo_root: Path, items: list[str], dropped: str
    ) -> None:
        """A block-sequence ``types:`` without ``opened`` must still be refused.

        The refusal has to quote the activities it read, so an author can see which
        list drops ``opened``; a refusal of an empty value names nothing and hides
        whether the sequence was read at all.
        """
        name, reported = _report_after_editing_workflow(
            repo_root,
            lambda text, _job: _with_block_sequence_trigger_option(
                text, "pull_request", "types", items
            ),
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"a block-sequence `types:` of {items} drops `opened`, so the workflow never "
            f"runs for a newly opened PR and {name} cannot be a required check; the guard "
            f"reported {reported} and not {name}"
        )
        assert "types" in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows "
            f"to widen `types:` with `opened`; got: {findings[0]}"
        )
        assert dropped in findings[0], (
            "the refusal must quote the activity list it read, so a block-sequence "
            f"`types:` is judged on its items and not on an empty value; got: {findings[0]}"
        )

    @pytest.mark.parametrize(
        "condition",
        ["(false)", "FALSE", "${{ (false) }}", "${{ false }} && true", "!true"],
        ids=[
            "parenthesised",
            "uppercase",
            "wrapped-parenthesised",
            "wrapped-conjunct",
            "negated-true",
        ],
    )
    def test_a_gating_job_disarmed_with_any_constant_false_spelling_is_reported(
        self, repo_root: Path, condition: str
    ) -> None:
        """Every spelling that evaluates to false is the same constant-false disarm.

        GitHub's expression language reads ``(false)``, ``FALSE``, ``${{ (false) }}``,
        ``${{ false }} && true`` and ``!true`` as false, and none of them names
        ``github.event_name``, so an event-comparison reader reports nothing. A
        reader that strips the ``${{ }}`` wrapper only when it wraps the whole value
        also misses a wrapped conjunct.
        """
        name, reported = _report_after_editing_workflow(
            repo_root, lambda text, job: _with_job_condition(text, job, condition)
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"a gating job whose job-level `if:` is `{condition}` can never run, so its "
            f"check never appears on a pull request head; the guard reported {reported} "
            f"and not {name} — every spelling of a constant false is a refusal, not an "
            "`if:` the guard cannot judge"
        )
        assert "false" in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows "
            f"to drop the constant-false `if:`; got: {findings[0]}"
        )

    @pytest.mark.parametrize(
        "condition",
        [
            "${{ false }} && ${{ true }}",
            "(false && true)",
            "${{ (false && true) }}",
            "${{ false && true }} || false",
            "false || ${{ false && true }}",
            "((false) && (true))",
            "${{ ((false) && (true)) }}",
        ],
        ids=[
            "one-wrapper-per-conjunct",
            "parenthesised-conjunction",
            "wrapped-parenthesised-conjunction",
            "group-left-of-disjunction",
            "group-right-of-disjunction",
            "double-parenthesised-conjunction",
            "wrapped-double-parenthesised-conjunction",
        ],
    )
    def test_a_gating_job_disarmed_by_a_compound_constant_false_is_reported(
        self, repo_root: Path, condition: str
    ) -> None:
        """A constant false is a refusal however its wrappers are distributed.

        GitHub's expression language reads ``${{ false }} && ${{ true }}``,
        ``(false && true)`` and ``${{ (false && true) }}`` as false, and none of
        them names ``github.event_name``, so an event-comparison reader reports
        nothing. A reader that strips ``${{ }}`` only when one wrapper spans the
        whole value mangles both atoms of a wrapper-per-conjunct conjunction; a
        reader that peels ``${{ }}`` and ``( )`` from the outside only never
        reaches the literal inside a parenthesised conjunction. Both are the same
        disarm as ``false`` and must be refused, not reported as unjudgeable.

        A disjunction is read the same way from the outside in. A ``${{ }}``
        group is one operand, so the ``&&`` inside it belongs to that group and
        not to the disjunction around it: ``${{ false && true }} || false`` and
        its mirror are false on every head, and a reader that split the group's
        ``&&`` into two disjunct atoms would read neither disjunct as a constant
        and stay silent.

        A parenthesis peeled from the outside must be the one it is closed by.
        ``((false) && (true))`` pairs an outer ``(`` with the ``)`` that closes the
        first conjunct, which leaves ``false) && (true``: the ``&&`` that joins the
        two conjuncts is then read inside a bracket, the compound reaches no
        literal and the disarm is missed. Both spellings above are the same
        constant false, so the condition never runs, with or without a ``${{ }}``
        wrapper around the pair.
        """
        name, reported = _report_after_editing_workflow(
            repo_root, lambda text, job: _with_job_condition(text, job, condition)
        )
        findings = [entry for entry in reported if name in entry]

        assert findings != [], (
            f"a gating job whose job-level `if:` is `{condition}` can never run, so its "
            f"check never appears on a pull request head; the guard reported {reported} "
            f"and not {name} — a compound that evaluates to false is the same refusal as "
            "`false`, not an `if:` the guard cannot judge"
        )
        assert "false" in findings[0].lower(), (
            "the failure must name the clause that disarms the check so the author knows "
            f"to drop the constant-false `if:`; got: {findings[0]}"
        )

    @pytest.mark.parametrize(
        "condition",
        [
            "${{ true }}",
            "always()",
            "false || github.actor != 'dependabot[bot]'",
            "needs.project.outputs.python == 'true'",
            "TRUE",
            "!false",
            "false || true",
            "${{ github.actor != 'dependabot[bot]' }} && true",
            "${{ github.actor != 'dependabot[bot]' }} && ${{ true }}",
            "${{ false }} || ${{ true }}",
            "(github.actor != 'dependabot[bot]' && true)",
            "(false && true) || ${{ github.actor != 'dependabot[bot]' }}",
            "((false && true) || (true))",
            "((false && true) || github.actor != 'dependabot[bot]')",
        ],
    )
    def test_a_gating_job_whose_condition_is_not_a_constant_false_is_not_reported(
        self, repo_root: Path, condition: str
    ) -> None:
        """Widening the constant-false reader must not refuse a condition that can run.

        ``TRUE``, ``!false`` and ``false || true`` are constant true; the bot
        carve-outs and the ``needs:`` gate still run for a non-bot head, including
        when a wrapped conjunct sits in front of them. A repair that read "any
        wrapper, parenthesis or ``!``" as false would redden the gates this class
        already protects.

        The disjunction rows need the same control from the other side. Reading a
        ``${{ }}`` group inside a disjunction must not become "any disjunction is
        constant false": ``(false && true) || ${{ github.actor != 'dependabot[bot]'
        }}`` is false on a bot head and true on every other one, so the job still
        runs and still reports.

        A parenthesis around the whole disjunction is not an unwrap licence
        either. ``((false && true) || (true))`` is false on its left disjunct and
        true on its right, so the job runs; a reader that pairs the outer ``(``
        with the ``)`` closing the left disjunct trims the text to ``false && true)
        || (true``, reads a fragment and refuses a reachable gate. Its control,
        ``((false && true) || github.actor != 'dependabot[bot]')``, must stay
        reachable for the same reason.
        """
        name, reported = _report_after_editing_workflow(
            repo_root, lambda text, job: _with_job_condition(text, job, condition)
        )
        findings = [entry for entry in reported if name in entry]

        assert findings == [], (
            f"a job-level `if:` of `{condition}` can still run on a pull request, so its "
            f"check does report; the guard reported {name} as unreachable: {findings}"
        )

    def test_the_documented_bot_carve_outs_do_not_read_as_unreachable(
        self, repo_root: Path
    ) -> None:
        """The bot exemption is not an event filter, so it must stay reachable.

        Conventions §10.1 G2 documents that a ``dependabot[bot]`` or ``renovate/``
        head skips ``Branch name``, ``PR title (conventional commits)`` and
        ``Env var documentation``; a stricter reading of reachability that treated
        those ``if:`` conditions as unreachable would turn the carve-out into a red.
        """
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))
        workflow_name = _workflow_display_name(_read(repo_root, PR_CHECKS_WORKFLOW))
        assert workflow_name is not None, (
            f"{PR_CHECKS_WORKFLOW} must declare a document-root `name:`; every check-run it "
            "reports is prefixed with it"
        )
        declaration = _workflow_declarations(repo_root)[workflow_name]

        carve_outs = {
            name: condition
            for name, conditions in declaration.conditions.items()
            for condition in conditions
            if condition is not None and "dependabot[bot]" in condition
        }
        refusals = {
            name: _pull_request_refusal(condition) for name, condition in carve_outs.items()
        }
        unreachable = {name: why for name, why in refusals.items() if why is not None}
        not_gating = sorted(
            name for name in carve_outs if f"{workflow_name} / {name}" not in gating
        )
        renovate_heads = sorted(
            name for name, condition in carve_outs.items() if "renovate/" in condition
        )

        assert carve_outs, (
            f"{PR_CHECKS_WORKFLOW} must keep the bot carve-out conventions §10.1 G2 documents: "
            "a bot chooses its own branch name, so the check is skipped for it instead of "
            "demanding a rename; no job-level 'if:' exempts a bot"
        )
        assert unreachable == {}, (
            "a bot carve-out exempts a head from one check; it is not an event filter, so it "
            f"must never read as unreachable on a pull request: {unreachable}"
        )
        assert not_gating == [], (
            "the carve-out exists so G2 can skip these names on a bot head; a name the "
            f"carve-out exempts but G3 does not require excuses nothing: {not_gating}"
        )
        assert renovate_heads != [], (
            "conventions §10.1 G2 exempts `renovate/` heads as well as `dependabot[bot]`; no "
            f"carve-out in {PR_CHECKS_WORKFLOW} names a renovate head: {sorted(carve_outs)}"
        )

    @pytest.mark.parametrize(
        ("condition", "refused"),
        [
            ("github.event_name == 'pull_request'", False),
            ("github.event_name == 'pull_request' && github.actor != 'dependabot[bot]'", False),
            ("github.event_name != 'push'", False),
            ("needs.project.outputs.python == 'true'", False),
            ("github.actor != 'dependabot[bot]'", False),
            (None, False),
            ("github.event_name != 'pull_request'", True),
            ("github.event_name == 'push'", True),
            ("github.event_name == 'schedule'", True),
            ("github.event_name == 'workflow_dispatch'", True),
            ("github.event_name == 'push' || github.event_name == 'schedule'", True),
            ("contains(fromJSON('[\"push\"]'), github.event_name)", True),
        ],
    )
    def test_a_job_condition_is_refused_only_when_it_cannot_report_on_a_pull_request(
        self, condition: str | None, refused: bool
    ) -> None:
        """The rule must read an event filter, not any ``if:``."""
        refusal = _pull_request_refusal(condition)

        assert (refusal is not None) == refused, (
            f"a job-level 'if:' of {condition!r}: expected refused={refused}, measured {refusal!r}"
        )

    @pytest.mark.parametrize(
        "condition_line",
        [
            "    if : github.event_name == 'push'",
            "    \"if\": github.event_name == 'push'",
            "    'if': github.event_name == 'push'",
            "    \"if\" : github.event_name == 'push'",
            "    'if' : github.event_name == 'push'",
        ],
        ids=[
            "spaced-colon",
            "double-quoted-key",
            "single-quoted-key",
            "double-quoted-key-and-spaced-colon",
            "single-quoted-key-and-spaced-colon",
        ],
    )
    def test_a_job_condition_is_read_through_every_job_key_spelling(
        self, condition_line: str
    ) -> None:
        """``_job_condition`` must read the job keys its sibling reader reads.

        ``job_scalars`` reads a job-level key with ``_JOB_KEY``, which accepts
        whitespace before the colon and a matching quote pair; ``_job_condition`` is
        the other job-level reader and matched only the tight, bare spelling. A
        gating job whose ``if:`` is written ``if :`` then reads as no condition at
        all, which is exactly what the reachability spec treats as unconditional.
        The two widenings are independent, so the combined spellings are pinned.
        """
        body = [condition_line, "    runs-on: ubuntu-latest"]

        condition = _job_condition(body)

        assert condition == "github.event_name == 'push'", (
            "a spaced colon or a quoted key is the same YAML key as `if:`, so the reader "
            f"must return the expression the line carries; got {condition!r}"
        )

    def test_a_spaced_job_condition_on_a_gating_job_reads_as_unreachable(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """A gating job filtered to ``push`` must not read as unconditional.

        The reachability spec judges each gating job's job-level ``if:``; a reader
        that misses the spaced spelling reports the job as unconditional, so a
        one-character edit filters a required check off every pull request while
        the pin stays green. The control drives the real declarations reader over a
        copy of the shipped workflow, so it measures the reachability reading and
        not only the helper.
        """
        text = _read(repo_root, PR_CHECKS_WORKFLOW)
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))
        spaced = _mutate_workflow(
            text,
            f"    name: {PR_TITLE_JOB_NAME}\n    if: github.actor != 'dependabot[bot]'",
            f"    name: {PR_TITLE_JOB_NAME}\n    if : github.event_name == 'push'",
        )
        workflows = tmp_path / WORKFLOWS_DIRECTORY
        workflows.mkdir(parents=True)
        (workflows / "pr-checks.yml").write_text(spaced, encoding="utf-8")
        workflow_name = _workflow_display_name(spaced)

        declarations = _workflow_declarations(tmp_path)

        assert workflow_name is not None, (
            f"{PR_CHECKS_WORKFLOW} must keep its document-root `name:`"
        )
        assert f"{workflow_name} / {PR_TITLE_JOB_NAME}" in gating, (
            f"{PR_TITLE_JOB_NAME} must stay a G3 gating name, or this control says nothing "
            f"about a required check; G3 lists {gating}"
        )
        conditions = declarations[workflow_name].conditions[PR_TITLE_JOB_NAME]
        assert len(conditions) == 1, (
            f"the control declares one job of that name, measured {len(conditions)}: {conditions}"
        )
        refusal = _pull_request_refusal(conditions[0])
        assert refusal is not None, (
            "a job-level `if :` that allow-lists only `push` filters the required check off "
            "every pull request, so the reachability reading must refuse it; the spaced key "
            f"was read as {conditions[0]!r}, which refuses nothing"
        )
        assert "push" in refusal, (
            f"the refusal must name the event the job is limited to; got {refusal!r}"
        )

    def test_a_block_scalar_job_condition_keeps_its_joined_reading(self, repo_root: Path) -> None:
        """The ``|`` carve-out must keep the exact reading the reachability spec judges.

        ``_job_condition`` expands a block scalar as well as an inline value, and
        the ``Branch name`` carve-out is the tree's only job-level ``if:`` written
        that way. Teaching the reader the other key spellings must not change what
        it returns for this job, because that value is what the reachability spec
        reads.
        """
        blocks = _workflow_job_blocks(_read(repo_root, PR_CHECKS_WORKFLOW))
        carve_out = next(
            (
                block
                for block in blocks.values()
                if _workflow_job_name(block) == BRANCH_NAME_JOB_NAME
            ),
            None,
        )

        assert carve_out is not None, (
            f"{PR_CHECKS_WORKFLOW} must keep the '{BRANCH_NAME_JOB_NAME}' job: its block "
            "scalar is the only job-level `if:` in the tree written that way"
        )
        condition = _job_condition(carve_out)

        assert condition == (
            "github.actor != 'dependabot[bot]' && "
            "!startsWith(github.head_ref, 'dependabot/') && "
            "!startsWith(github.head_ref, 'renovate/')"
        ), f"the block scalar must keep its joined reading; got {condition!r}"

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("github.actor != 'dependabot[bot]'", "github.event_name == 'push'"),
            ("github.event_name == 'push'", "github.actor != 'dependabot[bot]'"),
        ],
        ids=["carve-out-first", "push-first"],
    )
    def test_a_repeated_job_condition_on_a_gating_job_reads_as_unreachable(
        self, repo_root: Path, tmp_path: Path, first: str, second: str
    ) -> None:
        """A job that declares its job-level ``if:`` twice has no single condition.

        YAML makes a mapping key unique and a parser keeps the last duplicate — a
        real loader given two ``if:`` lines returns the second value — so a gating
        job written with two ``if:`` lines runs the condition GitHub resolves to,
        not the one a first-match read returns. A first-match read of the carve-out-then-``push``
        order therefore reports the job as reachable while the ``push`` filter is
        the value that takes effect, and the required check never appears on a pull
        request. A last-match read repairs that order and breaks the mirror one, so
        the duplicate itself must leave the job's reachability unreadable instead
        of picking a value: the reading has to refuse this job and name the event
        that filters it, in either order.

        The control drives ``_workflow_declarations`` over a copy of the shipped
        workflow with a real gating job's ``if:`` rewritten to two lines, so it
        measures the reading the live reachability spec judges and not only the
        helper behind it. The push-first row is the control that the repair must
        not flip: a last-match read would refuse it only by refusing the carve-out
        order's mirror.
        """
        text = _read(repo_root, PR_CHECKS_WORKFLOW)
        duplicated = _mutate_workflow(
            text,
            f"    name: {PR_TITLE_JOB_NAME}\n    if: github.actor != 'dependabot[bot]'",
            f"    name: {PR_TITLE_JOB_NAME}\n    if: {first}\n    if: {second}",
        )
        workflows = tmp_path / WORKFLOWS_DIRECTORY
        workflows.mkdir(parents=True)
        (workflows / "pr-checks.yml").write_text(duplicated, encoding="utf-8")
        workflow_name = _workflow_display_name(duplicated)
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))

        declarations = _workflow_declarations(tmp_path)

        assert workflow_name is not None, (
            f"{PR_CHECKS_WORKFLOW} must keep its document-root `name:`"
        )
        assert f"{workflow_name} / {PR_TITLE_JOB_NAME}" in gating, (
            f"{PR_TITLE_JOB_NAME} must stay a G3 gating name, or this control says nothing "
            f"about a required check; G3 lists {gating}"
        )
        conditions = declarations[workflow_name].conditions[PR_TITLE_JOB_NAME]
        assert len(conditions) == 1, (
            "a duplicate `if:` belongs to the one job that carries it, so it must fold into "
            f"that job's single condition entry; measured {len(conditions)}: {conditions}"
        )
        refusal = _pull_request_refusal(conditions[0])
        assert refusal is not None, (
            "a job that declares `if:` twice has no single condition — YAML keeps the last "
            f"duplicate — so this job ({first!r} then {second!r}) cannot be judged "
            f"reachable: the reading measured {conditions[0]!r}, which refuses nothing, and "
            "when that value is the carve-out the required check is filtered off every pull "
            "request while the reading reports it reachable"
        )
        assert "push" in refusal, (
            "the refusal must name the event the duplicate hides, so the author knows which "
            f"`if:` filters the check; got {refusal!r}"
        )

    def test_a_single_job_condition_on_a_gating_job_keeps_its_reachability(
        self, repo_root: Path
    ) -> None:
        """The tree's one-line carve-out must keep reading as reachable.

        Refusing a job that declares ``if:`` twice must not be bought by refusing
        every job that declares one at all. The shipped ``PR title`` job's
        ``if: github.actor != 'dependabot[bot]'`` names no event and filters out no
        pull request, so it must keep the reading the reachability spec judges and
        report no refusal.
        """
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))
        workflow_name = _workflow_display_name(_read(repo_root, PR_CHECKS_WORKFLOW))

        declarations = _workflow_declarations(repo_root)

        assert workflow_name is not None, (
            f"{PR_CHECKS_WORKFLOW} must keep its document-root `name:`"
        )
        assert f"{workflow_name} / {PR_TITLE_JOB_NAME}" in gating, (
            f"{PR_TITLE_JOB_NAME} must stay a G3 gating name, or this calibration says nothing "
            f"about a required check; G3 lists {gating}"
        )
        conditions = declarations[workflow_name].conditions[PR_TITLE_JOB_NAME]
        assert len(conditions) == 1, (
            "the shipped `PR title` job declares its job-level `if:` once, so its job owns "
            f"exactly one condition entry; measured {len(conditions)}: {conditions}"
        )
        assert conditions[0] == "github.actor != 'dependabot[bot]'", (
            "the shipped carve-out is the single value the reader must return for this job; "
            f"got {conditions[0]!r}"
        )
        refusal = _pull_request_refusal(conditions[0])
        assert refusal is None, (
            "the bot carve-out is not an event filter, so it must not refuse the job; "
            f"got {refusal!r}"
        )

    def test_the_check_list_is_found_when_an_example_fence_precedes_it(self) -> None:
        """A fenced example between the heading and the list is not the list."""
        document = "\n".join(
            [
                "### Branch protection",
                "",
                "The list has one name per line:",
                "",
                "```",
                "Alpha / Example only",
                "```",
                "",
                "```",
                "Alpha / One",
                "Beta / Two",
                "```",
            ]
        )
        holding = ["Alpha / One", "Beta / Two"]

        fence = _fenced_block_after_heading(document, "### Branch protection", holding=holding)

        assert fence == holding, (
            "the block that holds the check names is the check list; an example fence before "
            f"it must not be compared as the list; got {fence}"
        )

    def test_a_heading_whose_blocks_hold_no_gating_name_yields_no_check_list(self) -> None:
        """A heading that no longer introduces the list must read as a missing list."""
        document = "\n".join(
            [
                "### Branch protection",
                "",
                "```",
                "Alpha / Example only",
                "```",
            ]
        )

        fence = _fenced_block_after_heading(
            document, "### Branch protection", holding=["Alpha / One"]
        )
        blocks = _fenced_blocks_after_heading(document, "### Branch protection")

        assert fence == [], (
            "no block under the heading names a G3 check, so the caller must be able to report "
            f"a missing list instead of a drifted one; got {fence}"
        )
        assert blocks == [["Alpha / Example only"]], (
            "the caller's message names the blocks it saw, so every block after the heading must "
            f"be returned; got {blocks}"
        )

    def test_the_check_list_is_the_first_fenced_block_after_the_heading(
        self, repo_root: Path
    ) -> None:
        """An example fence above the list must be named as such, not diffed as names.

        Selection alone would find the list and hide the shape, so this pin holds the
        document to its own discipline: the block that carries the check names must be
        the one the heading introduces. An example fence inserted above the list fails
        here, naming that block, instead of reddening the set comparison with one
        ``only-in-fence`` entry and every real name as ``only-in-G3``.
        """
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))
        blocks = _fenced_blocks_after_heading(
            _read(repo_root, CI_CD_DOCUMENT), REQUIRED_CHECK_HEADING
        )
        first = blocks[0] if blocks else []

        assert gating, "docs/CONVENTIONS.md §10.1 must keep its G3 gating-name list"
        assert blocks, (
            f"{CI_CD_DOCUMENT} must keep its recommended required-check list as a fenced block "
            f"under '{REQUIRED_CHECK_HEADING}'"
        )
        assert any(entry in gating for entry in first), (
            f"the heading's first fenced block is not the check list: it holds {first}. A "
            "fenced example placed above the list hides it, and the list's own names are then "
            f"reported as missing; keep '{REQUIRED_CHECK_HEADING}' immediately followed by the "
            "list, or move the example below it"
        )


class TestCdImageScan:
    """U14 — the CD image scan stays armed, scoped and traceable to the digest.

    ``CD`` publishes the deployable image on every push to ``main``, and the scan
    step is the only thing in that workflow that fails on a fixable vulnerability.
    Nothing else in the suite reads ``.github/workflows/cd.yml``, so a later pull
    request could set ``exit-code: "0"``, drop ``ignore-unfixed``, widen
    ``severity``, scan the tag instead of the pushed digest or add a
    ``trivyignores`` allow-list and only a human reviewer would notice.

    Every pin therefore has a negative control that mutates the shipped text and
    asserts the predicate reports the owned violation, so a predicate that stopped
    biting reddens its own spec instead of staying quietly green.

    The inputs are not the only way to disarm this gate. ``continue-on-error`` on
    the step or on the job, and an ``if:`` on either that can be false, report the
    gate as passed or skipped while every input stays exactly as pinned — measured
    on the merged trunk, where all four mutations left the input pins green. Both
    channels are pinned here, and the two input properties that had a live pin but
    no control (``scan-type`` and the shipped ignore file) plus the step count now
    have one.

    Both channels are also pinned by the *shape* of the key, not only by its
    spelling. YAML accepts whitespace before the colon, so a job-level
    ``if : ${{ false }}`` is the same key as ``if:`` and has to be read as one; and
    because a single code covers every level, its detail has to name the line that
    carries ``continue-on-error`` — the job block, the scan step or another step —
    instead of defaulting to the job block, which declares nothing when a step
    carries the key. The two codes stay exactly
    ``cd-image-scan-continue-on-error`` and ``cd-image-scan-conditional``.

    Two further shapes of the same key are pinned here. A quoted key is the bare
    one to a YAML parser, so ``"if":`` and ``'if':`` must be read as ``if:`` — and
    the Dockerfile probe behind a quoted key must stay accepted, so the tolerance
    is not bought by rejecting every quoted key. A job-level key may appear once,
    so a repeated ``if:`` has no single meaning; the conditional pin owns it in
    either order (this class pins "false last", the earlier job-level control pins
    "false first"), because a first-match read hides the one GitHub honours and a
    last-match read would hide the shape the earlier control already demanded.
    The duplicate rule is scoped to a repeated ``if:``, the key this guard reads;
    it is not a general "no repeated job-level key" rule.
    """

    def test_the_cd_workflow_declares_the_image_build_job(self, repo_root: Path) -> None:
        """The job that builds and scans the image must exist under its key."""
        body = _workflow_job_body(_read(repo_root, CD_WORKFLOW), CD_IMAGE_SCAN_JOB_ID)

        assert body is not None, (
            f"{CD_WORKFLOW} must declare the '{CD_IMAGE_SCAN_JOB_ID}' job; without it "
            "nothing builds, scans or publishes the deployable image"
        )

    def test_the_image_build_job_keeps_its_name(self, repo_root: Path) -> None:
        """The job must stay ``Build & publish image``, the name operators read."""
        body = _workflow_job_body(_read(repo_root, CD_WORKFLOW), CD_IMAGE_SCAN_JOB_ID)

        assert body is not None, f"{CD_WORKFLOW} must declare the '{CD_IMAGE_SCAN_JOB_ID}' job"
        name = _job_scalar(body, "name")
        assert name == CD_IMAGE_SCAN_JOB_NAME, (
            f"the '{CD_IMAGE_SCAN_JOB_ID}' job name must stay "
            f"{CD_IMAGE_SCAN_JOB_NAME!r}; got {name!r}"
        )

    def test_the_scan_action_is_pinned_to_a_commit_sha(self, repo_root: Path) -> None:
        """A tag is mutable; the scanner must be pinned to 40 hex characters."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_ACTION_NOT_SHA_PINNED)

    def test_the_gate_fails_on_critical_and_high_severities(self, repo_root: Path) -> None:
        """``severity`` must be exactly ``CRITICAL,HIGH``, compared as a set."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_SEVERITY)

    def test_the_gate_scans_operating_system_and_library_findings(self, repo_root: Path) -> None:
        """``vuln-type`` must be exactly ``os,library``, compared as a set."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_VULN_TYPE)

    def test_the_gate_scans_the_image_type(self, repo_root: Path) -> None:
        """``scan-type`` must stay ``image``, not a filesystem or repository scan."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_TYPE)

    def test_the_gate_ignores_unfixed_findings(self, repo_root: Path) -> None:
        """``ignore-unfixed: true`` must stay: an unfixed base CVE blocks forever."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_IGNORE_UNFIXED)

    def test_the_gate_exits_non_zero_on_a_finding(self, repo_root: Path) -> None:
        """``exit-code: "1"`` must stay, or a finding is reported and the job passes."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_EXIT_CODE)

    def test_the_gate_scans_the_pushed_digest(self, repo_root: Path) -> None:
        """``image-ref`` must name the digest the build step just pushed."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_IMAGE_REF)

    def test_the_build_step_exposes_the_digest_the_scan_reads(self, repo_root: Path) -> None:
        """Some step must declare ``id: build``, or the digest expression is empty."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_BUILD_DIGEST_STEP)

    def test_the_scan_step_declares_no_allow_list_input(self, repo_root: Path) -> None:
        """No ``trivyignores``/``ignorefile`` input may skip the CVE the gate fails on."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_ALLOW_LIST_INPUT)

    def test_the_repository_ships_no_trivy_ignore_file(self, repo_root: Path) -> None:
        """An ignore file in the working directory silences the scan without a diff."""
        present = _present_trivy_ignore_files(repo_root)

        assert present == [], (
            f"a root ignore file {present} lets the scan skip the CVE it exists to fail "
            "on; fix the image or record the risk in review, never silence the gate"
        )

    @pytest.mark.parametrize("ignore_file", TRIVY_IGNORE_FILES)
    def test_the_ignore_file_check_rejects_a_planted_ignore_file(
        self, tmp_path: Path, ignore_file: str
    ) -> None:
        """The filesystem rule must report a planted ignore file, not pass by silence."""
        (tmp_path / ignore_file).write_text("CVE-2024-0001\n", encoding="utf-8")

        assert _present_trivy_ignore_files(tmp_path) == [ignore_file], (
            "a root ignore file is the silent exemption this rule exists to forbid, so "
            f"the check must report {ignore_file!r}, never an empty list"
        )

    def test_the_scan_step_cannot_absorb_its_failure(self, repo_root: Path) -> None:
        """No ``continue-on-error`` may sit on the scan step or on the job block."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_CONTINUE_ON_ERROR)

    def test_the_scan_step_cannot_be_conditionally_skipped(self, repo_root: Path) -> None:
        """The scan step, and its job, must keep no ``if:`` that can be false."""
        _assert_cd_scan_pins(repo_root, _PIN_CD_SCAN_CONDITIONAL)

    def test_the_gate_rejects_a_scan_step_that_absorbs_its_failure(self, repo_root: Path) -> None:
        """``continue-on-error: true`` on the scan step must report its pin."""
        anchor = f"      - name: {CD_IMAGE_SCAN_STEP_NAME}\n"
        absorbing = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), anchor, anchor + "        continue-on-error: true\n"
        )

        violations = _cd_image_scan_violations(absorbing)

        assert _PIN_CD_SCAN_CONTINUE_ON_ERROR in violations, (
            "continue-on-error turns a fixable CRITICAL/HIGH into a passing step, so the "
            f"scan step setting it must report {_PIN_CD_SCAN_CONTINUE_ON_ERROR}, "
            f"got: {violations}"
        )
        assert _PIN_CD_SCAN_CONDITIONAL not in violations, (
            "the step and its job stay unconditional in this mutation, so only the "
            f"continue-on-error pin owns it, got: {violations}"
        )

    def test_the_gate_rejects_a_condition_on_the_scan_step(self, repo_root: Path) -> None:
        """``if: ${{ false }}`` on the scan step must report the conditional pin."""
        anchor = f"      - name: {CD_IMAGE_SCAN_STEP_NAME}\n"
        disarmed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), anchor, anchor + "        if: ${{ false }}\n"
        )

        violations = _cd_image_scan_violations(disarmed)

        assert _PIN_CD_SCAN_CONDITIONAL in violations, (
            "a false condition skips the only vulnerability gate in CD, and a skipped "
            "check-run is never a pass, so it must report "
            f"{_PIN_CD_SCAN_CONDITIONAL}, got: {violations}"
        )
        assert _PIN_CD_SCAN_CONTINUE_ON_ERROR not in violations, (
            f"only the condition was mutated here, got: {violations}"
        )

    def test_the_gate_rejects_a_job_level_continue_on_error(self, repo_root: Path) -> None:
        """``continue-on-error`` on the job block must report the same pin."""
        anchor = f"  {CD_IMAGE_SCAN_JOB_ID}:\n"
        absorbing = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), anchor, anchor + "    continue-on-error: true\n"
        )

        violations = _cd_image_scan_violations(absorbing)

        assert _PIN_CD_SCAN_CONTINUE_ON_ERROR in violations, (
            "a job-level continue-on-error absorbs the failing scan exactly as a "
            f"step-level one does, so it must report {_PIN_CD_SCAN_CONTINUE_ON_ERROR}, "
            f"got: {violations}"
        )
        assert CD_IMAGE_SCAN_JOB_ID in violations[_PIN_CD_SCAN_CONTINUE_ON_ERROR], (
            "the job block is the line that declares the key in this mutation, so the detail "
            "must blame the job block rather than a step: the message is what sends a "
            f"maintainer to the offending line, got: {violations}"
        )

    def test_the_gate_names_the_step_that_absorbs_its_own_failure(self, repo_root: Path) -> None:
        """``continue-on-error`` on a non-scan step must be blamed on that step.

        The gating job may not absorb a failure at any level, so the key still fails
        its pin when a step other than the scanner carries it. The detail is the only
        pointer a maintainer gets, and this mutation leaves the job block declaring
        nothing: wording that blames the job block sends the reader to a line that
        does not carry the key.
        """
        anchor = "      - name: Set up Buildx\n"
        absorbing = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), anchor, anchor + "        continue-on-error: true\n"
        )

        violations = _cd_image_scan_violations(absorbing)

        assert _PIN_CD_SCAN_CONTINUE_ON_ERROR in violations, (
            "a step-level continue-on-error still fails this pin, so it must report "
            f"{_PIN_CD_SCAN_CONTINUE_ON_ERROR}, got: {violations}"
        )
        detail = violations[_PIN_CD_SCAN_CONTINUE_ON_ERROR]
        assert "Set up Buildx" in detail, (
            "the detail must name the step that declares continue-on-error, so a maintainer "
            f"is pointed at the line that absorbs the failure; got: {detail!r}"
        )
        assert CD_IMAGE_SCAN_JOB_ID not in detail, (
            "the job block declares no continue-on-error in this mutation, so the detail "
            f"must not blame the {CD_IMAGE_SCAN_JOB_ID} job; got: {detail!r}"
        )

    def test_the_gate_rejects_a_job_level_condition(self, repo_root: Path) -> None:
        """A job-level ``if:`` that can be false must report the conditional pin."""
        anchor = f"  {CD_IMAGE_SCAN_JOB_ID}:\n"
        disarmed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), anchor, anchor + "    if: ${{ false }}\n"
        )

        violations = _cd_image_scan_violations(disarmed)

        assert _PIN_CD_SCAN_CONDITIONAL in violations, (
            "a job condition that can be false skips the build and the scan while CD "
            f"reports green, so it must report {_PIN_CD_SCAN_CONDITIONAL}, "
            f"got: {violations}"
        )

    def test_the_gate_rejects_a_job_condition_with_a_space_before_the_colon(
        self, repo_root: Path
    ) -> None:
        """``if : ${{ false }}`` is the same YAML key as ``if:`` and must be caught.

        YAML accepts whitespace before the colon, so a job-level ``if : ${{ false }}``
        holds the build — and with it the only vulnerability gate in ``CD`` — off a
        push to ``main`` exactly as the tight spelling does. A job-level reader that
        only matches the tight spelling steps over the line and reports nothing,
        while the mirrored job-level ``continue-on-error :`` and the step-level
        spellings do fail closed.
        """
        spaced = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            f"    if: {CD_IMAGE_SCAN_JOB_GUARD}",
            "    if : ${{ false }}",
        )

        violations = _cd_image_scan_violations(spaced)

        assert _PIN_CD_SCAN_CONDITIONAL in violations, (
            "a one-character edit that spaces the job-level colon skips the build and the "
            "scan while CD still reports green, so it must report "
            f"{_PIN_CD_SCAN_CONDITIONAL}, got: {violations}"
        )

    @pytest.mark.parametrize(
        "quoted_condition",
        [
            '"if": ${{ false }}',
            "'if': ${{ false }}",
            '"if" : ${{ false }}',
            "'if' : ${{ false }}",
        ],
        ids=[
            "double-quoted-key",
            "single-quoted-key",
            "double-quoted-key-and-spaced-colon",
            "single-quoted-key-and-spaced-colon",
        ],
    )
    def test_the_gate_rejects_a_quoted_job_condition(
        self, repo_root: Path, quoted_condition: str
    ) -> None:
        """A quoted job-level key is the same YAML key as ``if:`` and must be caught.

        YAML reads ``"if":`` and ``'if':`` as the key ``if``, so either spelling
        holds the build — and with it the only vulnerability gate in ``CD`` — off a
        push to ``main`` exactly as the tight spelling does. A reader that matches
        only a bare key steps over the line and returns ``None``, which the pin
        then reads as "no condition": the scan is disabled while every input pin
        stays green. Quoting the key and spacing the colon are independent edits, so
        the combined spellings are pinned too: a fix that tolerates each on its own
        but not both is the same silence with one more character in it.
        """
        disarmed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            f"    if: {CD_IMAGE_SCAN_JOB_GUARD}",
            f"    {quoted_condition}",
        )

        violations = _cd_image_scan_violations(disarmed)

        assert _PIN_CD_SCAN_CONDITIONAL in violations, (
            "a quoted `if:` key is valid YAML, so the build never runs and CD reports "
            "green; it must report "
            f"{_PIN_CD_SCAN_CONDITIONAL}, got: {violations}"
        )
        assert _PIN_CD_SCAN_CONTINUE_ON_ERROR not in violations, (
            f"only the key's spelling was mutated here, got: {violations}"
        )

    def test_the_gate_accepts_the_dockerfile_guard_under_a_quoted_job_key(
        self, repo_root: Path
    ) -> None:
        """Reading a quoted key must not turn the allowed guard into a violation.

        The one job-level ``if:`` the build may keep is the Dockerfile probe, and
        quoting its key changes the spelling, not the condition. A reader that
        reports every quoted key would fail a correct workflow, so the tolerance
        and the value read behind it are pinned together.
        """
        quoted = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            f"    if: {CD_IMAGE_SCAN_JOB_GUARD}",
            f'    "if": {CD_IMAGE_SCAN_JOB_GUARD}',
        )

        violations = _cd_image_scan_violations(quoted)

        assert _PIN_CD_SCAN_CONDITIONAL not in violations, (
            "the Dockerfile probe is the only job-level `if:` the build may keep; quoting "
            f"its key leaves that condition in force, got: {violations}"
        )

    @pytest.mark.parametrize(
        "second_condition",
        ["if: ${{ false }}", "if : ${{ false }}", '"if": ${{ false }}', "'if' : ${{ false }}"],
        ids=[
            "tight-second-key",
            "spaced-second-key",
            "double-quoted-second-key",
            "single-quoted-and-spaced-second-key",
        ],
    )
    def test_the_gate_rejects_a_repeated_job_condition(
        self, repo_root: Path, second_condition: str
    ) -> None:
        """A repeated job-level ``if:`` must be reported, in either order.

        YAML makes a mapping key unique and a parser keeps one of the duplicates,
        so a job that declares ``if:`` twice has no single condition: the shape
        GitHub runs is decided by the duplicate rule the reader does not own. A
        first-match read returns the Dockerfile probe and treats the job as
        conditional for the right reason, so the shape that never runs the build
        reports nothing. Neither a first-match nor a last-match read can be
        correct either — #75's control inserts ``if: ${{ false }}`` *before* the
        shipped probe and must keep reporting it — so the duplicate itself is the
        violation and this pin owns the "false last" order while that control owns
        the other. A duplicate is reported whatever the second key's spelling, so
        the quoted rows prove the rule does not depend on the widened reader
        recognizing only the bare form.
        """
        repeated = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            f"    if: {CD_IMAGE_SCAN_JOB_GUARD}",
            f"    if: {CD_IMAGE_SCAN_JOB_GUARD}\n    {second_condition}",
        )

        violations = _cd_image_scan_violations(repeated)

        assert _PIN_CD_SCAN_CONDITIONAL in violations, (
            "a repeated job-level `if:` is malformed YAML: the key may appear once, so "
            "the condition that takes effect is chosen by the parser's duplicate rule "
            "and this guard reads only the first; the duplicate itself must report "
            f"{_PIN_CD_SCAN_CONDITIONAL}, got: {violations}"
        )
        assert _PIN_CD_SCAN_CONTINUE_ON_ERROR not in violations, (
            f"no continue-on-error was declared here, got: {violations}"
        )

    def test_the_gate_rejects_a_filesystem_scan(self, repo_root: Path) -> None:
        """Mutating ``scan-type: image`` to ``fs`` must report the scan-type pin."""
        narrowed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), "scan-type: image", "scan-type: fs"
        )

        violations = _cd_image_scan_violations(narrowed)

        assert _PIN_CD_SCAN_TYPE in violations, (
            "a filesystem scan reads the build context, not the published image, so "
            f"`scan-type: fs` must report {_PIN_CD_SCAN_TYPE}, got: {violations}"
        )

    def test_the_gate_rejects_a_second_scan_step(self, repo_root: Path) -> None:
        """A second scanner step must report the step-count pin."""
        anchor = f"      - name: {CD_IMAGE_SCAN_STEP_NAME}\n"
        duplicate = (
            "      - name: Duplicate image scan\n"
            f"        uses: {CD_IMAGE_SCAN_ACTION}@ed142fd0673e97e23eac54620cfb913e5ce36c25\n"
        )
        duplicated = _mutate_workflow(_read(repo_root, CD_WORKFLOW), anchor, duplicate + anchor)

        violations = _cd_image_scan_violations(duplicated)

        assert _PIN_CD_SCAN_STEP_COUNT in violations, (
            "two scanner steps mean the pinned inputs describe one of them, not the "
            f"gate, so the pair must report {_PIN_CD_SCAN_STEP_COUNT}, got: {violations}"
        )

    def test_the_gate_rejects_a_disarmed_exit_code(self, repo_root: Path) -> None:
        """Mutating ``exit-code: "1"`` to ``"0"`` must report the exit-code pin."""
        disarmed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), 'exit-code: "1"', 'exit-code: "0"'
        )

        violations = _cd_image_scan_violations(disarmed)

        assert _PIN_CD_SCAN_EXIT_CODE in violations, (
            "a scan that exits 0 still prints the finding but never fails the workflow, "
            f'so exit-code "0" must report {_PIN_CD_SCAN_EXIT_CODE}, got: {violations}'
        )

    def test_the_gate_rejects_ignoring_fixed_findings(self, repo_root: Path) -> None:
        """Mutating ``ignore-unfixed: true`` to ``false`` must report its pin."""
        inverted = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), "ignore-unfixed: true", "ignore-unfixed: false"
        )

        violations = _cd_image_scan_violations(inverted)

        assert _PIN_CD_SCAN_IGNORE_UNFIXED in violations, (
            "dropping the fix filter makes every base-image CVE fail the build, so "
            f"`ignore-unfixed: false` must report {_PIN_CD_SCAN_IGNORE_UNFIXED}, "
            f"got: {violations}"
        )

    def test_the_gate_rejects_a_widened_severity(self, repo_root: Path) -> None:
        """Adding a severity must report the severity pin, not pass as a superset."""
        widened = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            "severity: CRITICAL,HIGH",
            "severity: CRITICAL,HIGH,MEDIUM",
        )

        violations = _cd_image_scan_violations(widened)

        assert _PIN_CD_SCAN_SEVERITY in violations, (
            "severity is pinned as a set, not a minimum: widening it changes what the "
            f"gate fails on and must report {_PIN_CD_SCAN_SEVERITY}, got: {violations}"
        )

    def test_the_gate_rejects_a_narrowed_vulnerability_type(self, repo_root: Path) -> None:
        """Removing ``library`` must report the vuln-type pin."""
        narrowed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), "vuln-type: os,library", "vuln-type: os"
        )

        violations = _cd_image_scan_violations(narrowed)

        assert _PIN_CD_SCAN_VULN_TYPE in violations, (
            "a library finding is the class the scan exists to fail on, so "
            f"`vuln-type: os` must report {_PIN_CD_SCAN_VULN_TYPE}, got: {violations}"
        )

    def test_the_gate_rejects_a_tag_instead_of_a_commit(self, repo_root: Path) -> None:
        """A moving tag for the scanner must report the SHA pin."""
        moved = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            "aquasecurity/trivy-action@ed142fd0673e97e23eac54620cfb913e5ce36c25",
            "aquasecurity/trivy-action@v0.36.0",
        )

        violations = _cd_image_scan_violations(moved)

        assert _PIN_CD_SCAN_ACTION_NOT_SHA_PINNED in violations, (
            "a tag can be repointed after review, so it must report "
            f"{_PIN_CD_SCAN_ACTION_NOT_SHA_PINNED}, got: {violations}"
        )

    def test_the_gate_rejects_an_allow_list_input(self, repo_root: Path) -> None:
        """Adding ``trivyignores`` must report the allow-list pin."""
        allowed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            "          vuln-type: os,library",
            "          vuln-type: os,library\n          trivyignores: .trivyignore",
        )

        violations = _cd_image_scan_violations(allowed)

        assert _PIN_CD_SCAN_ALLOW_LIST_INPUT in violations, (
            "an allow-list input is exactly the silent exemption this pin exists to "
            f"forbid, so it must report {_PIN_CD_SCAN_ALLOW_LIST_INPUT}, got: {violations}"
        )

    def test_the_gate_rejects_a_tag_reference_instead_of_the_digest(self, repo_root: Path) -> None:
        """Scanning the tag instead of the pushed digest must report the image-ref pin."""
        tagged = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW),
            "${{ env.IMAGE_NAME }}@${{ steps.build.outputs.digest }}",
            "${{ env.IMAGE_NAME }}:${{ steps.meta.outputs.version }}",
        )

        violations = _cd_image_scan_violations(tagged)

        assert _PIN_CD_SCAN_IMAGE_REF in violations, (
            "a tag can move between the push and the scan, so scanning it is not "
            f"scanning the attested artifact; it must report {_PIN_CD_SCAN_IMAGE_REF}, "
            f"got: {violations}"
        )

    def test_the_gate_rejects_a_renamed_build_step_id(self, repo_root: Path) -> None:
        """Renaming ``id: build`` must report the digest-step pin."""
        renamed = _mutate_workflow(
            _read(repo_root, CD_WORKFLOW), "        id: build", "        id: published"
        )

        violations = _cd_image_scan_violations(renamed)

        assert _PIN_CD_SCAN_BUILD_DIGEST_STEP in violations, (
            "steps.build.outputs.digest resolves to an empty string once the id is "
            f"renamed, so it must report {_PIN_CD_SCAN_BUILD_DIGEST_STEP}, "
            f"got: {violations}"
        )


# --- Dependabot update ecosystems ---------------------------------------------

#: The Dependabot configuration, and the document that restates its live state.
DEPENDABOT_CONFIG = ".github/dependabot.yml"
DEPENDABOT_DOCUMENTED_STATE = ".github/CI-CD.md"

#: The ecosystems that serve the repository's Python manifest. Dependabot's
#: supported-ecosystems table lists ``uv`` for a uv lockfile; ``pip`` is the
#: alternative the contract accepts, so either one satisfies the pin.
PYTHON_UPDATE_ECOSYSTEMS = frozenset({"uv", "pip"})

#: The dependencies no bot may bump unattended. A CUDA-linked wheel has to match
#: the GPU host's driver, so a bot-chosen version is a broken host waiting to
#: happen, which is the reason the Python block was hand-written.
GPU_SENSITIVE_DEPENDENCIES = ("torch", "nvidia-*")

#: A note that tells a maintainer to switch on an ecosystem that is already on.
#: The original drift: the condition in the note was met, nobody acted on it, no
#: dependency-update PR arrived, and nothing in this suite failed.
STALE_REENABLE_INSTRUCTION = re.compile(
    r"uncomment when|until the worker|re-add an ecosystem",
    re.IGNORECASE,
)

#: Violation codes reported by ``_dependabot_violations``. Each spec names the
#: code the contract item it pins owns, so a failure states the broken property.
_PIN_DEPENDABOT_PYTHON_ECOSYSTEM = "dependabot-python-ecosystem-not-active"
_PIN_DEPENDABOT_DOCKER_ECOSYSTEM = "dependabot-docker-ecosystem-not-active"
_PIN_DEPENDABOT_GPU_IGNORES = "dependabot-python-gpu-ignores-missing"

#: A ``key: value`` scalar at an ``updates:`` entry's key indentation.
_DEPENDABOT_SCALAR = re.compile(r"^(?P<key>[A-Za-z][A-Za-z0-9_-]*):(?P<value>.*)$")
#: One item of a nested block sequence, e.g. ``- dependency-name: "torch"``.
_DEPENDABOT_ITEM = re.compile(r"^-\s+(?P<key>[A-Za-z][A-Za-z0-9_-]*):(?P<value>.*)$")
#: One ``dependency-name`` value inside a flow-style ``ignore:`` list, e.g.
#: ``[{dependency-name: "torch"}, {dependency-name: "nvidia-*"}]``. A
#: single-quoted value reads a ``''`` pair as the one quote it stands for, so
#: the span runs to the quote that actually closes it; a double-quoted value
#: reads a backslash escape the same way, so an escaped quote does not close it.
_DEPENDABOT_FLOW_ITEM = re.compile(
    r"""dependency-name:\s*(?P<value>"(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^,}\]]+)"""
)

#: A minimal configuration in the state this pin protects. The negative controls
#: mutate this sample rather than the shipped file, so a control still proves its
#: predicate bites when the repository itself is the thing that is broken; and
#: ``test_the_pin_accepts_a_conforming_configuration`` proves the predicate is
#: not vacuous without depending on the file either.
CONFORMING_DEPENDABOT_CONFIG = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
  - package-ecosystem: "docker"
    directory: "/"
"""

#: One Python entry written the ways a maintainer may legally spell it in YAML:
#: the block style the shipped file uses; a block sequence whose ``-`` markers
#: sit at the ``updates:`` key's own column instead of indented under it, with
#: and without a top-level key after the block; an ``ignore:`` list in flow
#: style, wrapped over two lines or not; a block sequence of flow mappings; and
#: an ``ignore:`` sequence at its key's own column. All of them describe the
#: same entry, so ``test_the_parser_reads_one_entry_from_each_legal_shape``
#: holds the parser to one record rather than to one spelling.
DEPENDABOT_BLOCK_STYLE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

DEPENDABOT_ZERO_INDENT_ENTRY = """\
version: 2
updates:
- package-ecosystem: "uv"
  directory: "/"
  ignore:
    - dependency-name: "torch"
    - dependency-name: "nvidia-*"
"""

DEPENDABOT_FLOW_STYLE_IGNORE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore: [{dependency-name: "torch"}, {dependency-name: "nvidia-*"}]
"""

DEPENDABOT_FLOW_MAPPING_ITEM_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: "torch"}
      - {dependency-name: "nvidia-*"}
"""

DEPENDABOT_KEY_COLUMN_IGNORE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
    - dependency-name: "torch"
    - dependency-name: "nvidia-*"
"""

DEPENDABOT_ZERO_INDENT_TRAILING_KEY_ENTRY = """\
version: 2
updates:
- package-ecosystem: "uv"
  directory: "/"
  ignore:
    - dependency-name: "torch"
    - dependency-name: "nvidia-*"
registries:
  python-index:
    type: python-index
    url: "https://example.invalid/simple/"
"""

DEPENDABOT_MULTILINE_FLOW_IGNORE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore: [{dependency-name: "torch", update-types: ["version-update:semver-major"]},
             {dependency-name: "nvidia-*"}]
"""

DEPENDABOT_FLOW_ITEM_INLINE_COMMENT_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: "torch"}  # CUDA wheel, bump deliberately
      - dependency-name: "nvidia-*"
"""

DEPENDABOT_FLOW_ITEM_WRAPPED_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: "torch",
         update-types: ["version-update:semver-major"]}
      - dependency-name: "nvidia-*"
"""

DEPENDABOT_MULTILINE_FLOW_CLOSING_COMMENT_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore: [{dependency-name: "torch"},
             {dependency-name: "nvidia-*"}]  # bump deliberately
"""

DEPENDABOT_FLOW_IGNORE_ON_NEXT_LINE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      [{dependency-name: "torch"}, {dependency-name: "nvidia-*"}]
"""

#: A sibling key above ``ignore:`` whose value is a one-item flow sequence holding
#: a quoted scalar with `` #`` inside the quotes. YAML reads that as scalar text,
#: not as the start of a comment, so the ``ignore:`` block below it keeps its two
#: names. A reader that strips comments before it knows where the quotes are
#: turns the line into ``labels: ["note`` and leaves a bracket open, which folds
#: every line after it into that scalar and empties the ignore list in silence.
DEPENDABOT_QUOTED_SCALAR_HASH_IN_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: ["note # draft"]
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: The same shape with a ``[`` inside the quotes. YAML counts no bracket there, so
#: the flow sequence on that line is complete; a textual depth count sees two
#: openers and one closer, folds the ``ignore:`` block into the scalar, and reads
#: the same empty list.
DEPENDABOT_QUOTED_SCALAR_UNBALANCED_BRACKET_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: ["note [draft"]
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: An ``ignore:`` flow sequence wrapped over three lines: one item per line, with
#: a nested ``update-types`` sequence on the first item.
DEPENDABOT_THREE_LINE_WRAPPED_FLOW_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore: [{dependency-name: "torch",
              update-types: ["version-update:semver-major"]},
             {dependency-name: "nvidia-*"}]
"""

#: The same collection beginning on the line after its key and wrapping once more.
DEPENDABOT_NEXT_LINE_WRAPPED_FLOW_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      [{dependency-name: "torch", update-types: ["version-update:semver-major"]},
       {dependency-name: "nvidia-*"}]
"""

#: A comment-only line between the two block-style ``ignore:`` items.
DEPENDABOT_COMMENT_BETWEEN_FLOW_ITEMS_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - dependency-name: "torch"
      # CUDA wheel, bump deliberately
      - dependency-name: "nvidia-*"
"""

#: An inline comment on the middle line of a wrapped flow sequence, not on its
#: closing line and not on an item's own line.
DEPENDABOT_MIDDLE_ITEM_INLINE_COMMENT_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore: [{dependency-name: "torch"},  # CUDA wheel, bump deliberately
             {dependency-name: "nvidia-*"}]
"""

#: A flow-mapping ``ignore:`` item that wraps after a comma and carries its own
#: inline comment on the first of its two lines.
DEPENDABOT_WRAPPED_ITEM_INLINE_COMMENT_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: "torch",  # CUDA wheel, bump deliberately
         update-types: ["version-update:semver-major"]}
      - dependency-name: "nvidia-*"
"""

#: A sibling key above ``ignore:`` whose one-item flow sequence holds a *plain*
#: scalar carrying an apostrophe. YAML opens no quoted span at an apostrophe
#: inside a plain scalar, so ``[dependabot's]`` is a complete sequence and the
#: ``ignore:`` block below it keeps its two names. A scanner that opens a quoted
#: span at any ``'`` never closes it, counts that line's ``]`` as quoted, and
#: folds every following line into the ``labels:`` value: the ignore list then
#: reads empty on a file that is valid.
DEPENDABOT_PLAIN_APOSTROPHE_FLOW_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: [dependabot's]
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: The same shape with the apostrophe in the sequence's first item and a second
#: plain item after it. YAML reads two labels, ``don't`` and ``deps``.
DEPENDABOT_PLAIN_APOSTROPHE_FLOW_MULTI_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: [don't, deps]
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: The same sibling shape with an escaped ``\"`` inside a double-quoted scalar.
#: YAML keeps that quote inside the scalar, so the `` #`` after it is text and
#: the sequence closes on its own line. Measured: the reader before the
#: quote-aware fix read an empty ignore list here; the current one reads both
#: names.
DEPENDABOT_ESCAPED_QUOTE_IN_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: ["note \\" # draft"]
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: A block-style ``ignore:`` item whose quoted value carries `` #``. YAML reads
#: the hash as part of the quoted scalar, so the item names
#: ``torch # not a comment``. Measured: the reader before the quote-aware fix
#: cut the value at the hash and read ``'"torch'``; the current one reads the
#: whole scalar.
DEPENDABOT_QUOTED_HASH_IN_BLOCK_ITEM_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - dependency-name: "torch # not a comment"
      - dependency-name: "nvidia-*"
"""

#: A flow-collection ``ignore:`` wrapped over two lines whose quoted values sit
#: on both of them, with an inline comment on the closing line.
DEPENDABOT_QUOTED_SCALAR_ON_WRAPPED_FLOW_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore: [{dependency-name: "torch"},
             {dependency-name: "nvidia-*"}]  # names
"""

#: A ``labels:`` value that is the plain scalar ``a[b``. In block context a flow
#: bracket inside a plain scalar is ordinary text, so this line opens no
#: collection and PyYAML reads one label plus the two ``ignore`` names below it.
#: A scanner that counts the bracket reports a depth of one, folds the
#: ``ignore:`` block into that value and reads an empty ignore list on a legal
#: file.
DEPENDABOT_PLAIN_SCALAR_BRACKET_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: a[b
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: YAML writes a ``'`` inside a single-quoted scalar as ``''``, so this line is
#: one label, ``it's # 1``, and the `` #`` is scalar text. A span that closes on
#: the first quote of the pair takes the second as plain text, starts a comment
#: there, and folds the ``ignore:`` block away: the list reads empty.
DEPENDABOT_SINGLE_QUOTE_DOUBLED_HASH_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: ['it''s # 1']
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: The same doubling on the ``ignore:`` side: YAML reads the first name as
#: ``it's # x``. A span that closes on the first quote of the pair cuts the value
#: at the `` #`` and keeps the stray quote, so the record carries a name the
#: file does not state.
DEPENDABOT_BLOCK_ITEM_DOUBLED_SINGLE_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - dependency-name: 'it''s # x'
      - dependency-name: 'nvidia-*'
"""

#: A ``labels:`` block sequence whose only item is a quoted scalar, so the quote
#: follows a ``- `` item marker. A scalar can start there, the span is scalar
#: text, and the ``ignore:`` block below it stays its own value.
DEPENDABOT_QUOTED_ITEM_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels:
      - "deps"
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: A value that carries ``note:"draft"`` inside one plain scalar. YAML needs a
#: space after the ``:`` that separates a mapping key from its value, so the
#: quotes open nothing here and the line is plain text. PyYAML reads it as the
#: ``labels`` value and keeps the two ``ignore`` names.
DEPENDABOT_COLON_NO_SPACE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: note:"draft"
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: One ``ignore:`` item written as a flow mapping whose single-quoted value
#: carries both a doubled quote and a `` #``. YAML reads the name as
#: ``it's # x``. ``_DEPENDABOT_FLOW_ITEM``'s ``'[^']*'`` alternative closes on
#: the first quote of the pair and the `` #`` then starts a comment, so the
#: record carries the name ``it``, which the file does not state.
DEPENDABOT_FLOW_ITEM_DOUBLED_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: 'it''s # x'}
"""

#: One ``ignore:`` item written as a flow mapping whose double-quoted value
#: carries a backslash-escaped quote and a `` #``. YAML reads the escape as one
#: ``"``, so the name is ``it"s # x`` and the hash stays scalar text. The flow
#: regex closes on the escaped quote, and the unquote keeps the backslash, so
#: the record names ``it\``, which the file does not state.
DEPENDABOT_FLOW_ITEM_ESCAPED_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: "it\\"s # x"}
"""

#: The same escape on a block-style ``ignore:`` item. The span reader already
#: keeps the `` #`` inside the quoted value here, so the item is not cut at the
#: hash; the value then arrives as ``it\"s # x`` because the unquote strips the
#: quotes and decodes nothing, and names a dependency the file does not state.
DEPENDABOT_BLOCK_ITEM_ESCAPED_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - dependency-name: "it\\"s # x"
"""

#: The same flow-mapping item with a *tab* escape instead of an escaped quote.
#: YAML reads ``\t`` in a double-quoted scalar as one tab, so the name it states
#: is ``a`` + tab + ``b``; this reader decodes only ``\"`` and ``\\``, so the
#: record keeps the literal backslash and letter. The pin holds that subset
#: still, because a decoder that drops every backslash would name ``ab``.
DEPENDABOT_FLOW_ITEM_NON_QUOTE_ESCAPE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: "a\\tb"}
"""

#: The same flow-mapping item with an escaped backslash instead of an escaped
#: quote. YAML reads ``\\`` in a double-quoted scalar as one backslash, so the
#: name it states is ``a``, one backslash and ``b``; this reader decodes that
#: pair, so the record names the same dependency the file states. The pin holds
#: the decoded half of the reader's subset, where the neighbouring non-quote
#: rows hold the verbatim half.
DEPENDABOT_FLOW_ITEM_ESCAPED_BACKSLASH_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: "a\\\\b"}
"""

#: The same doubling in a *single*-quoted value. YAML has no backslash escape
#: inside a single-quoted scalar, so ``\\`` there is the two characters it is
#: written as and the name it states is ``a``, two backslashes and ``b``; this
#: reader decodes only a double-quoted value, so the record names the same
#: dependency the file states. The row holds the verbatim half of the writer's
#: two quoting styles, where the neighbouring escaped-backslash row holds the
#: decoded half.
DEPENDABOT_FLOW_ITEM_SINGLE_QUOTED_BACKSLASH_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    ignore:
      - {dependency-name: 'a\\\\b'}
"""

#: The same doubling in the ``directory`` value, which sits outside every
#: ``ignore:`` list. YAML reads ``/it's # 1``; the collapse of a doubled ``''``
#: that the ignore items apply does not reach this key, so the record keeps the
#: pair and names a directory the file does not state.
DEPENDABOT_DIRECTORY_DOUBLED_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: '/it''s # 1'
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: The same key written as a double-quoted scalar with a backslash escape. YAML
#: reads ``\"`` as one ``"``, so the directory is ``/a"b``. The value path
#: strips the outer quotes and decodes nothing, so the record keeps the
#: backslash and names a directory the file does not state.
DEPENDABOT_DIRECTORY_ESCAPED_QUOTE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/a\\"b"
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: The same key carrying a *newline* escape instead of an escaped quote. YAML
#: reads ``\n`` in a double-quoted scalar as one newline, so the directory it
#: states is ``/a`` + newline + ``b``; this reader decodes only ``\"`` and
#: ``\\``, so the record keeps the literal backslash and letter. A directory
#: path never carries the other escapes, and the pin keeps that subset from
#: moving without a red run.
DEPENDABOT_DIRECTORY_NON_QUOTE_ESCAPE_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/a\\nb"
    ignore:
      - dependency-name: "torch"
      - dependency-name: "nvidia-*"
"""

#: A ``labels:`` value that is the plain scalar ``a[[b``. The second bracket
#: follows the first, so a scanner that opens a collection at any character
#: after a flow indicator counts a depth of one and folds the ``ignore:`` block
#: below it into that value. YAML reads one label plus the ``torch`` name.
DEPENDABOT_PLAIN_SCALAR_AFTER_BRACKET_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: a[[b
    ignore:
      - dependency-name: 'torch'
"""

#: The same shape with the bracket after a ``,`` instead of after a ``[``, so
#: the escape the previous row leaves open is not the only one a flow indicator
#: in plain-scalar text can open.
DEPENDABOT_PLAIN_SCALAR_AFTER_COMMA_ENTRY = """\
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    labels: a,{b
    ignore:
      - dependency-name: 'torch'
"""


@dataclass(frozen=True)
class _DependabotUpdate:
    """One active entry of ``updates:``, parsed from the configuration text.

    Only the keys these pins read are kept: the ecosystem, the directory it
    names (``None`` when the entry states none), and the ``dependency-name``
    patterns of its ``ignore:`` list in file order. Schedule, groups, labels and
    commit-message settings stay free, so a legitimate retune of those is not a
    failure here.
    """

    package_ecosystem: str
    directory: str | None
    ignored_dependencies: tuple[str, ...]


def _indent(line: str) -> int:
    """Return the leading whitespace width of a configuration line.

    Args:
        line: One line of the configuration, as written.

    Returns:
        The number of leading space characters.

    """
    return len(line) - len(line.lstrip())


def _dependabot_updates(config: str) -> list[_DependabotUpdate]:
    """Parse the ``updates:`` sequence of a Dependabot configuration.

    PyYAML is not a project dependency and a guard may not add one, so this
    reader accepts the shapes a maintainer can legitimately write for the keys
    these pins read: ``version: 2`` at column 0; ``updates:`` as a block
    sequence of mappings whose ``-`` markers are either indented under the key
    or placed at the key's own column, ending at the next top-level key; plain
    ``key: value`` scalars; and ``ignore:`` as a nested block sequence — items
    written ``- dependency-name: …`` or as a flow mapping
    ``- {dependency-name: …}``, at any column from the entry's keys outward,
    its own key's column included — or a ``[…]`` flow sequence. A flow
    collection may wrap over as many lines as its brackets need, may begin on
    the line after its key, and may carry an inline comment on any of its lines.
    Commented lines are dropped, which is what makes a re-commented entry an
    absent entry rather than an active one.

    A shape this reader does not read must never become a silent pass, and both
    outcomes are loud. A structurally broken block raises here: a mapping key
    directly under an *indented* ``updates:`` is refused, because that column
    belongs to its entries. A legal shape the reader cannot read leaves the
    value it did not recognise out of the record, which reddens the pin that
    owns it; an ``ignore:`` list it misses reads as an empty list and reddens
    the GPU-ignore pin. That is a false RED to fix here, not a silent pass on a
    clean file. A quoted scalar is scalar text: a `` #`` or a flow bracket inside
    its quotes neither starts a comment nor opens a collection, so a sibling key
    spelled that way leaves the ``ignore:`` block below it intact. A quote where
    no scalar starts is plain-scalar text, so the apostrophe in
    ``labels: [dependabot's]`` opens nothing and that sequence still closes on
    its line. Read without that quote awareness both shapes swallowed the block
    and left the ignore list empty, which reddened the GPU-ignore pin with no
    diagnosis. Boundaries
    measured today: a flow collection that continues at column 0 under a
    zero-indented ``updates:`` (that column is where the next top-level key
    starts), an anchored or tagged collection, and a block scalar. This is not
    a full Dependabot schema check: an entry that states no ``directory`` still
    parses, and ``_dependabot_violations`` reports that absence instead of
    reading it as the repository root.

    Args:
        config: ``.github/dependabot.yml`` as written.

    Returns:
        One record per active entry, in file order.

    """
    lines = config.splitlines()
    assert any(line.strip() == "version: 2" and _indent(line) == 0 for line in lines), (
        f"{DEPENDABOT_CONFIG} must declare 'version: 2' at column 0; Dependabot "
        "rejects a file without it, so no update would ever run"
    )

    start: int | None = None
    for index, line in enumerate(lines):
        if line.strip() == "updates:" and _indent(line) == 0:
            start = index
            break

    assert start is not None, (
        f"{DEPENDABOT_CONFIG} must declare a top-level 'updates:' sequence; "
        "without one the file configures no ecosystem at all"
    )

    updates = [_dependabot_update_record(body) for body in _dependabot_entry_bodies(lines, start)]

    assert updates, "'updates:' must hold at least one active entry"
    return updates


def _dependabot_entry_bodies(lines: list[str], start: int) -> list[list[tuple[int, str]]]:
    """Split the ``updates:`` block into its entry bodies.

    Each line is stored with its indentation relative to the entry's first key,
    so the record reader does not depend on one indentation width: ``updates:``
    may indent its ``-`` markers or write them at the key's own column, and a
    nested sequence may sit at any width right of its key, its key's own column
    included.

    Args:
        lines: The configuration, one line per element.
        start: Index of the ``updates:`` line.

    Returns:
        One body per ``- `` item, in file order.

    """
    bodies: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] | None = None
    item_indent: int | None = None
    key_indent = 0
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = _indent(line)
        item = _DEPENDABOT_ITEM.match(stripped)
        if item_indent is None or indent == item_indent:
            if item is None and item_indent == 0:
                # Zero-indented items leave that column no entry content, so a
                # line there is the next top-level key, which ends ``updates:``.
                break
            assert item is not None, (
                "'updates:' must be a block sequence of mappings, but this line is "
                f"not a '- ' item: {line!r}"
            )
            item_indent = indent
            key_indent = indent + item.start("key")
            current = [(0, f"{item.group('key')}:{item.group('value')}")]
            bodies.append(current)
            continue
        if indent < item_indent:
            # A key at or left of the sequence's own column ends ``updates:``.
            break
        assert current is not None, (
            f"'updates:' holds entry content before its first '- ' item: {line!r}"
        )
        relative = indent - key_indent
        assert relative >= 0, (
            "an 'updates:' entry continuation line sits left of the entry's keys, "
            f"which no mapping allows: {line!r}"
        )
        current.append((relative, stripped))
    return bodies


def _quote_end(text: str, position: int) -> int:
    """Return the index just past the quoted scalar that opens at ``position``.

    A backslash escape inside a double-quoted scalar and a ``''`` pair inside a
    single-quoted one each stand for one character of the scalar, so neither
    closes it: the span runs to the quote that does.

    Args:
        text: One configuration line, comment and all.
        position: Index of the opening quote.

    Returns:
        The index of the first character after the closing quote, or the end of
        the line when the span never closes.

    """
    quote = text[position]
    position += 1
    while position < len(text):
        escaped = text[position] == "\\" and quote == '"'
        doubled = quote == "'" and text.startswith("''", position)
        if escaped or doubled:
            position += 2
        elif text[position] == quote:
            return position + 1
        else:
            position += 1
    return len(text)


def _starts_node(text: str, index: int) -> bool:
    """Return whether a quoted scalar or flow collection starts at ``index``.

    YAML opens one only where a node can start, and a plain scalar that already
    started owns the rest of its line: the apostrophe in
    ``labels: [dependabot's]``, the ``[`` in ``labels: a[b`` and the second one
    in ``labels: a[[b`` are all scalar text. So the character before the opener
    says nothing on its own; the scanner replays the line to ``index`` and asks
    whether a plain scalar is still open there. A plain scalar starts at a node
    position — the first non-space character of the line, after ``: ``, after a
    ``- `` item marker, or directly inside a flow collection — and ends at a
    ``,`` or a closing ``]``/``}`` that belongs to an open collection.

    Args:
        text: One configuration line, comment and all.
        index: Index of the opener character.

    Returns:
        Whether a node opens at that character.

    """
    plain = False
    depth = 0
    at_node = True
    seen = False
    position = 0
    while position < index:
        character = text[position]
        first = not seen
        if character == " ":
            position += 1
            continue
        seen = True
        following = text[position + 1 : position + 2]
        if character in _QUOTE_CHARACTERS and not plain:
            at_node = False
            position = _quote_end(text, position)
            continue
        if character in "[{," and not plain:
            at_node = True
            depth += character in "[{"
        elif character == "," and depth > 0:
            plain, at_node = False, True
        elif character in "]}" and depth > 0:
            depth -= 1
            plain, at_node = False, True
        elif character == ":" and following == " ":
            plain, at_node = False, True
        elif character == "-" and first and following == " ":
            at_node = True
        else:
            plain, at_node = True, False
        position += 1
    return at_node


def _outside_quotes(text: str) -> list[tuple[int, str]]:
    """Return the ``(index, character)`` pairs of ``text`` outside every quoted scalar.

    A ``"…"`` or ``'…'`` span that starts where a scalar starts is scalar text: a
    ``#`` or a flow bracket written inside it neither opens a comment nor a
    collection. A quote elsewhere is part of a plain scalar and stays text
    outside any span. ``_quote_end`` reads the span, so a backslash escape and a
    ``''`` pair stay inside it as YAML reads them.

    Args:
        text: One configuration line, comment and all.

    Returns:
        Every character that is not inside a quoted scalar, with its index.

    """
    outside: list[tuple[int, str]] = []
    index = 0
    while index < len(text):
        if text[index] in _QUOTE_CHARACTERS and _starts_node(text, index):
            index = _quote_end(text, index)
            continue
        outside.append((index, text[index]))
        index += 1
    return outside


def _strip_comment_outside_quotes(text: str) -> str:
    """Drop a trailing ``# comment`` that starts outside every quoted scalar.

    Args:
        text: One configuration line, as written.

    Returns:
        The line without its trailing comment. A ``#`` inside a quoted scalar
        is scalar text, so the line keeps its tail.

    """
    for index, character in _outside_quotes(text):
        if character == "#" and index > 0 and text[index - 1] == " ":
            return text[:index].rstrip()
    return text


def _flow_depth(text: str) -> int:
    """Return how many flow collections ``text`` opens without closing.

    A bracket opens a collection only where a collection can start, so the
    ``[`` in the plain scalar ``labels: a[b`` counts for nothing.

    Args:
        text: One configuration line, with any inline comment already removed.

    Returns:
        The number of ``[``/``{`` characters that open a collection minus the
        ``]``/``}`` characters that close one. Zero means every collection the
        line carries is complete; a positive value means one is still open, so
        it continues on a later line.

    """
    depth = 0
    for index, character in _outside_quotes(text):
        if character in "[{" and _starts_node(text, index):
            depth += 1
        elif character in "]}" and depth > 0:
            depth -= 1
    return depth


def _fold_flow_collections(body: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Fold every flow collection the body wraps over several lines into one line.

    YAML lets a flow collection continue on the lines that follow it, and lets
    any of those lines carry an inline comment. Both are legal, so the record
    reader must see one line: a wrapped or commented collection read line by
    line is either a partial item, which asserts, or an item the reader drops,
    which leaves the ignore list empty in silence.

    Args:
        body: The entry's (indent-relative, stripped line) pairs.

    Returns:
        The same pairs, each with any inline comment removed, every flow
        collection written on its opening line, and a value that begins on the
        line after its key joined onto that key.

    """
    folded: list[tuple[int, str]] = []
    index = 0
    while index < len(body):
        relative, stripped = body[index]
        text = _strip_comment_outside_quotes(stripped).strip()
        index += 1
        if text.endswith(":") and index < len(body):
            following = _strip_comment_outside_quotes(body[index][1]).strip()
            if following.startswith(("[", "{")):
                text = f"{text} {following}"
                index += 1
        while index < len(body) and _flow_depth(text) > 0:
            text = f"{text} {_strip_comment_outside_quotes(body[index][1]).strip()}".strip()
            index += 1
        folded.append((relative, text))
    return folded


def _dependabot_update_record(body: list[tuple[int, str]]) -> _DependabotUpdate:
    """Read one ``updates:`` entry body into the record the pins compare.

    An ``ignore:`` item may be written ``- dependency-name: …`` or as a flow
    mapping ``- {dependency-name: …}``, and either form may sit at the entry's
    key column or deeper. Both forms are read after
    ``_fold_flow_collections``, so a collection wrapped over several lines, an
    inline comment on any of its lines, and a collection that begins on the line
    after its key all arrive as one line.

    Args:
        body: The entry's (indent-relative, stripped line) pairs.

    Returns:
        The entry's ecosystem, stated directory and ignored dependency names.

    """
    scalars: dict[str, str] = {}
    ignored: list[str] = []
    in_ignore = False
    for relative, stripped in _fold_flow_collections(body):
        if relative == 0 and not stripped.startswith("- "):
            in_ignore = stripped == "ignore:"
            match = _DEPENDABOT_SCALAR.match(stripped)
            if match is None:
                continue
            key = match.group("key")
            value = match.group("value").strip()
            if key == "ignore" and value.startswith("["):
                ignored.extend(_flow_ignore_items(value))
                continue
            scalars[key] = _unquote_dependabot_scalar(value)
            continue
        if not in_ignore:
            continue
        ignored.extend(_ignore_item_names(stripped))
    assert "package-ecosystem" in scalars, (
        f"every 'updates:' entry must name a package-ecosystem, got keys {sorted(scalars)}"
    )
    return _DependabotUpdate(
        package_ecosystem=scalars["package-ecosystem"],
        directory=scalars.get("directory"),
        ignored_dependencies=tuple(ignored),
    )


def _decode_double_quoted(text: str) -> str:
    """Decode the backslash escapes of a double-quoted YAML scalar's text.

    YAML reads a backslash before a quote or before another backslash as the
    one character it stands for, so ``it`` + backslash + ``"`` + ``s`` is the
    name with a quote in it. A backslash that escapes anything else is left
    alone here: those escapes are outside this reader's subset, and dropping the
    backslash would name a dependency the file does not state.

    Args:
        text: The scalar's text, its surrounding quotes already removed.

    Returns:
        The text with every escaped quote and escaped backslash decoded.

    """
    decoded: list[str] = []
    index = 0
    while index < len(text):
        following = text[index + 1 : index + 2]
        if text[index] == "\\" and following in {"\\", '"'}:
            decoded.append(following)
            index += 2
            continue
        decoded.append(text[index])
        index += 1
    return "".join(decoded)


def _unquote_dependabot_scalar(value: str) -> str:
    """Remove the quotes from one ``.github/dependabot.yml`` scalar, as YAML reads it.

    A single-quoted YAML scalar writes ``''`` for one ``'`` inside it, so the
    value ``'it''s # x'`` is ``it's # x`` whether it sits on an ``ignore:`` item
    or on an entry key. A double-quoted one writes a quote or a backslash inside
    it as a backslash escape, so it is the same name in the other quoting style.
    ``_unquote_scalar`` only strips the outer pair, and the other parsers that
    call it have their own specs, so both decodes live here.

    Args:
        value: The value as written, one surrounding quote pair included.

    Returns:
        The value without its quotes, every doubled ``''`` collapsed and every
        escaped quote or backslash in a double-quoted value decoded.

    """
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return _decode_double_quoted(value[1:-1])
    return _unquote_scalar(value)


def _ignore_item_names(text: str) -> list[str]:
    """Return the ``dependency-name`` values one ``ignore:`` item states.

    Args:
        text: One nested item, written either ``- dependency-name: "torch"`` or
            as a flow mapping ``- {dependency-name: "torch"}``.

    Returns:
        The names the item carries, empty when it names no dependency: an
        ``update-types:`` line under an item is not a second name.

    """
    plain = _DEPENDABOT_ITEM.match(text)
    if plain is not None:
        if plain.group("key") != "dependency-name":
            return []
        value = _strip_comment_outside_quotes(plain.group("value").strip())
        return [_unquote_dependabot_scalar(value)]
    mapping = text.removeprefix("- ").strip()
    if mapping.startswith("{"):
        return _flow_ignore_items(mapping)
    return []


def _flow_ignore_items(value: str) -> list[str]:
    """Return the ``dependency-name`` values of a flow-style ``ignore:`` list.

    Args:
        value: The flow collection as written, e.g.
            ``[{dependency-name: "torch"}, {dependency-name: "nvidia-*"}]`` or
            the single mapping ``{dependency-name: "torch"}``.

    Returns:
        The ``dependency-name`` values, in file order.

    """
    assert (value.startswith("[") and value.endswith("]")) or (
        value.startswith("{") and value.endswith("}")
    ), (
        "'ignore:' must be a block sequence, a '[...]' flow sequence or a "
        f"'{{...}}' flow mapping item, got: {value!r}"
    )
    return [
        _unquote_dependabot_scalar(match.group("value").strip())
        for match in _DEPENDABOT_FLOW_ITEM.finditer(value)
    ]


def _resolves_root(directory: str | None) -> bool:
    """Return whether a Dependabot ``directory`` points at the repository root.

    Args:
        directory: The entry's ``directory`` value, or ``None`` when the entry
            states no such key.

    Returns:
        True for a truthy path that normalises to the root: ``/``, ``.``,
        ``./``, ``/.`` and ``//``. False for ``None`` and for the empty scalar,
        so an entry that says nothing cannot pass as if it named the root.

    """
    if directory is None or directory == "":
        return False
    return directory.strip("/") in {"", "."}


def _dependabot_violations(config: str) -> list[str]:
    """Return the violation codes the Dependabot configuration text carries.

    Args:
        config: ``.github/dependabot.yml`` as written.

    Returns:
        One code per broken pin, empty when every pin holds.

    """
    updates = _dependabot_updates(config)
    python_entries = [
        entry for entry in updates if entry.package_ecosystem in PYTHON_UPDATE_ECOSYSTEMS
    ]
    docker_entries = [entry for entry in updates if entry.package_ecosystem == "docker"]

    violations: list[str] = []
    if not any(_resolves_root(entry.directory) for entry in python_entries):
        violations.append(_PIN_DEPENDABOT_PYTHON_ECOSYSTEM)
    if not any(_resolves_root(entry.directory) for entry in docker_entries):
        violations.append(_PIN_DEPENDABOT_DOCKER_ECOSYSTEM)
    # A configuration with no active Python entry is the first pin's failure, not
    # this one's, so the ignore pin owns the ignore list alone.
    if python_entries and not any(
        all(name in entry.ignored_dependencies for name in GPU_SENSITIVE_DEPENDENCIES)
        for entry in python_entries
    ):
        violations.append(_PIN_DEPENDABOT_GPU_IGNORES)
    return violations


def _stale_reenable_violations(name: str, text: str) -> list[str]:
    """Return the stale re-enable instructions a document carries.

    Args:
        name: File name, so a report points at the file that carries the note.
        text: The document as written.

    Returns:
        One ``file:line: text`` entry per offending line, empty when clean.

    """
    return [
        f"{name}:{number}: {line.strip()}"
        for number, line in enumerate(text.splitlines(), start=1)
        if STALE_REENABLE_INSTRUCTION.search(line)
    ]


def _comment_out_entry(config: str, ecosystem: str) -> str:
    """Comment out one ``updates:`` entry, for a negative control.

    Args:
        config: The configuration as written.
        ecosystem: The ``package-ecosystem`` value of the entry to disable.

    Returns:
        The text with that entry's lines prefixed by ``#``, the state the pin
        exists to forbid.

    """
    lines = config.splitlines()
    marker = f'  - package-ecosystem: "{ecosystem}"'

    assert marker in lines, (
        f"the mutation target {marker!r} is absent, so this control would pass "
        "without proving that the pin bites"
    )
    start = lines.index(marker)
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or _indent(lines[end]) > 2):
        end += 1
    mutated = [*lines[:start], *(f"#{line}" for line in lines[start:end]), *lines[end:]]
    return "\n".join(mutated) + "\n"


def _drop_entry_directory(config: str, ecosystem: str) -> str:
    """Delete the ``directory:`` key of one ``updates:`` entry, for a control.

    Args:
        config: The configuration as written.
        ecosystem: The ``package-ecosystem`` value of the entry to strip.

    Returns:
        The text with that entry's ``directory`` line removed: an entry that
        names no manifest location, the shape the directory pin exists to
        reject.

    """
    lines = config.splitlines()
    marker = f'  - package-ecosystem: "{ecosystem}"'

    assert marker in lines, (
        f"the mutation target {marker!r} is absent, so this control would pass "
        "without proving that the pin bites"
    )
    start = lines.index(marker)
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or _indent(lines[end]) > 2):
        end += 1
    body = lines[start:end]
    kept = [
        line for line in body if not (_indent(line) == 4 and line.strip().startswith("directory:"))
    ]
    assert len(kept) == len(body) - 1, (
        f"the {ecosystem} entry must carry exactly one 'directory:' line to drop, "
        f"got {len(body) - len(kept)}"
    )
    return "\n".join([*lines[:start], *kept, *lines[end:]]) + "\n"


class TestDependabotUpdateEcosystems:
    """U15 — the Dependabot update ecosystems stay live, not commented out (§9).

    ``dependabot.yml`` shipped its Python and ``docker`` blocks commented out
    behind a note that named a manifest-exists condition. The condition was met
    and the note was never acted on, so no dependency-update PR arrived for
    weeks and nothing in this suite failed. These pins turn the next re-comment,
    dropped ignore or restored instruction into a red run.

    Mutation note: commenting out the Python entry reddens
    ``test_the_python_update_ecosystem_is_active``; commenting out ``docker``
    reddens ``test_the_docker_update_ecosystem_is_active``; deleting the
    ``directory:`` key from an entry reddens that entry's ecosystem spec;
    deleting the ``nvidia-*`` ignore reddens
    ``test_the_python_update_keeps_the_gpu_safety_ignores``; restoring
    "Uncomment when … lands" to the header reddens
    ``test_the_documents_carry_no_stale_reenable_instruction`` for
    ``.github/dependabot.yml``.

    Each spec owns exactly one property, so a mutation of one of them reddens
    one spec and the reviewer can read which edit broke which rule. The
    configuration is read as text: PyYAML is not a project dependency, so
    ``_dependabot_updates`` parses the shapes a maintainer may legally write and
    fails loudly outside them.
    """

    def test_the_python_update_ecosystem_is_active(self, repo_root: Path) -> None:
        """An active ``uv``/``pip`` entry must serve the root ``uv.lock``.

        The re-enable note named these two manifests as its condition, so the
        pin also proves the condition it waited for is still true.
        """
        for manifest in ("uv.lock", "pyproject.toml"):
            assert (repo_root / manifest).is_file(), (
                f"the Python ecosystem exists to update {manifest}, which is missing "
                "from the repository root"
            )

        violations = _dependabot_violations(_read(repo_root, DEPENDABOT_CONFIG))

        assert _PIN_DEPENDABOT_PYTHON_ECOSYSTEM not in violations, (
            f"{DEPENDABOT_CONFIG} must carry an active package-ecosystem of 'uv' or "
            "'pip' with directory resolving the root uv.lock/pyproject.toml. A "
            "commented-out block ships no update PRs and the regression is silent "
            f"for weeks; violations: {violations}"
        )

    def test_the_docker_update_ecosystem_is_active(self, repo_root: Path) -> None:
        """An active ``docker`` entry must resolve the root ``Dockerfile``."""
        assert (repo_root / "Dockerfile").is_file(), (
            "the docker ecosystem exists to update the root Dockerfile, which is missing"
        )

        violations = _dependabot_violations(_read(repo_root, DEPENDABOT_CONFIG))

        assert _PIN_DEPENDABOT_DOCKER_ECOSYSTEM not in violations, (
            f"{DEPENDABOT_CONFIG} must carry an active package-ecosystem of 'docker' "
            "with directory '/'. Without it the CUDA runtime and python-slim base "
            f"images stop receiving updates; violations: {violations}"
        )

    def test_the_python_update_keeps_the_gpu_safety_ignores(self, repo_root: Path) -> None:
        """The Python entry must ignore ``torch`` and ``nvidia-*``.

        The ignore list is the reason the block was hand-written: an unattended
        torch or CUDA-wheel bump has to match the GPU host's driver, and a bot
        that groups patch/minor bumps would otherwise carry one in.
        """
        violations = _dependabot_violations(_read(repo_root, DEPENDABOT_CONFIG))

        assert _PIN_DEPENDABOT_GPU_IGNORES not in violations, (
            "the active Python entry must keep an ignore: list carrying "
            f"{list(GPU_SENSITIVE_DEPENDENCIES)}; without it Dependabot can bump a "
            "CUDA-linked wheel past the GPU host's driver and break that host; "
            f"violations: {violations}"
        )

    @pytest.mark.parametrize(
        "document",
        (DEPENDABOT_CONFIG, DEPENDABOT_DOCUMENTED_STATE),
    )
    def test_the_documents_carry_no_stale_reenable_instruction(
        self, repo_root: Path, document: str
    ) -> None:
        """No note may tell a maintainer to switch on what is already on.

        The drift was not a wrong setting, it was a note whose condition was met
        and never acted on. A surviving "Uncomment when …" turns the next reader
        into the person who re-does the decision, so the note itself is banned.
        """
        found = _stale_reenable_violations(document, _read(repo_root, document))

        assert found == [], (
            f"{document} still carries a stale re-enable instruction: {found}. Every "
            "ecosystem named there is already active, so the note only invites a "
            "maintainer to re-comment a live block"
        )

    def test_the_pin_accepts_a_conforming_configuration(self) -> None:
        """The predicate must accept a minimal configuration in the pinned state.

        Without this the negative controls could be passing because the predicate
        rejects everything, which would make every mutation look like a success.
        """
        violations = _dependabot_violations(CONFORMING_DEPENDABOT_CONFIG)

        assert violations == [], (
            "a configuration with an active uv entry, a root directory, the torch "
            f"and nvidia-* ignores and an active docker entry must pass; got: {violations}"
        )

    def test_the_pin_rejects_a_python_entry_that_states_no_directory(self) -> None:
        """An entry with no ``directory`` key must report the Python pin.

        Dependabot needs a directory to find the manifest; an entry that omits
        the key ships no update PR, and reading the absence as ``""`` made the
        pin mistake "says nothing" for "points at the root".
        """
        stripped = _drop_entry_directory(CONFORMING_DEPENDABOT_CONFIG, "uv")

        violations = _dependabot_violations(stripped)

        assert _PIN_DEPENDABOT_PYTHON_ECOSYSTEM in violations, (
            "an entry that names no directory cannot serve the root uv.lock, so it "
            f"must report {_PIN_DEPENDABOT_PYTHON_ECOSYSTEM}, got: {violations}"
        )

    def test_the_pin_rejects_a_docker_entry_that_states_no_directory(self) -> None:
        """An entry with no ``directory`` key must report the ``docker`` pin."""
        stripped = _drop_entry_directory(CONFORMING_DEPENDABOT_CONFIG, "docker")

        violations = _dependabot_violations(stripped)

        assert _PIN_DEPENDABOT_DOCKER_ECOSYSTEM in violations, (
            "an entry that names no directory cannot serve the root Dockerfile, so it "
            f"must report {_PIN_DEPENDABOT_DOCKER_ECOSYSTEM}, got: {violations}"
        )

    def test_a_root_directory_written_as_dot_still_passes(self) -> None:
        """``directory: "."`` names the root too, so it must satisfy every pin."""
        dotted = CONFORMING_DEPENDABOT_CONFIG.replace('directory: "/"', 'directory: "."')

        parsed = _dependabot_updates(dotted)
        violations = _dependabot_violations(dotted)

        assert [entry.directory for entry in parsed] == [".", "."], (
            "the parser must keep '.' as the entry's directory, not rewrite it"
        )
        assert violations == [], (
            f"'.' is the repository root, so both entries must pass; got: {violations}"
        )

    @pytest.mark.parametrize(
        "spelling",
        ("./", "/.", "//"),
        ids=("dot-slash", "slash-dot", "double-slash"),
    )
    def test_a_root_directory_written_with_an_extra_separator_passes(self, spelling: str) -> None:
        """Every spelling of the root the pin used to accept must still pass.

        ``directory`` is a path, so ``./``, ``/.`` and ``//`` name the root just
        as ``/`` and ``.`` do. Narrowing the accepted set turns a valid file into
        a red run, which is the false RED these shape pins exist to rule out.
        """
        config = CONFORMING_DEPENDABOT_CONFIG.replace('directory: "/"', f'directory: "{spelling}"')

        parsed = _dependabot_updates(config)
        violations = _dependabot_violations(config)

        assert [entry.directory for entry in parsed] == [spelling, spelling], (
            f"the parser must keep {spelling!r} as the entry's directory, not rewrite it"
        )
        assert violations == [], (
            f"{spelling!r} names the repository root, so both entries must pass; got: {violations}"
        )

    @pytest.mark.parametrize("directory", (None, ""), ids=("absent", "empty"))
    def test_the_root_predicate_rejects_a_directory_that_states_nothing(
        self, directory: str | None
    ) -> None:
        """A missing or empty ``directory`` must not pass as the root.

        Reading the absence as ``""`` and then as the root made the pin pass on
        an entry Dependabot rejects, so ``None`` and the empty scalar stay
        outside the accepted set while every real spelling stays inside it.
        """
        assert _resolves_root(directory) is False, (
            f"{directory!r} states no location, so it must not pass as the root"
        )

    def test_the_flow_depth_ignores_a_bracket_in_plain_scalar_text(self) -> None:
        """A ``[`` inside a block-context plain scalar must not open a collection.

        ``labels: a[b`` is one plain scalar: in block context a flow bracket is
        text unless a collection can start at it. A depth of one makes the reader
        fold the ``ignore:`` block below the line into that value, which empties
        the ignore list on a file YAML reads correctly.
        """
        depth = _flow_depth("    labels: a[b")

        assert depth == 0, (
            "'labels: a[b' carries no flow collection, so the line is complete and the "
            f"depth must be 0; got: {depth}. A positive depth folds the following "
            "ignore: block into the labels value"
        )

    @pytest.mark.parametrize(
        ("shape", "config", "ignored"),
        (
            ("block", DEPENDABOT_BLOCK_STYLE_ENTRY, GPU_SENSITIVE_DEPENDENCIES),
            ("zero-indent", DEPENDABOT_ZERO_INDENT_ENTRY, GPU_SENSITIVE_DEPENDENCIES),
            ("flow-ignore", DEPENDABOT_FLOW_STYLE_IGNORE_ENTRY, GPU_SENSITIVE_DEPENDENCIES),
            (
                "flow-mapping-item",
                DEPENDABOT_FLOW_MAPPING_ITEM_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "key-column-ignore",
                DEPENDABOT_KEY_COLUMN_IGNORE_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "zero-indent-trailing-key",
                DEPENDABOT_ZERO_INDENT_TRAILING_KEY_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "multiline-flow-ignore",
                DEPENDABOT_MULTILINE_FLOW_IGNORE_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "flow-item-inline-comment",
                DEPENDABOT_FLOW_ITEM_INLINE_COMMENT_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "flow-item-wrapped",
                DEPENDABOT_FLOW_ITEM_WRAPPED_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "multiline-flow-closing-comment",
                DEPENDABOT_MULTILINE_FLOW_CLOSING_COMMENT_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "flow-ignore-on-next-line",
                DEPENDABOT_FLOW_IGNORE_ON_NEXT_LINE_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "quoted-scalar-hash-in-quote",
                DEPENDABOT_QUOTED_SCALAR_HASH_IN_QUOTE_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "quoted-scalar-unbalanced-bracket",
                DEPENDABOT_QUOTED_SCALAR_UNBALANCED_BRACKET_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "three-line-wrapped-flow",
                DEPENDABOT_THREE_LINE_WRAPPED_FLOW_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "next-line-plus-wrapped-flow",
                DEPENDABOT_NEXT_LINE_WRAPPED_FLOW_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "comment-between-flow-items",
                DEPENDABOT_COMMENT_BETWEEN_FLOW_ITEMS_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "middle-item-inline-comment",
                DEPENDABOT_MIDDLE_ITEM_INLINE_COMMENT_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "wrapped-item-inline-comment",
                DEPENDABOT_WRAPPED_ITEM_INLINE_COMMENT_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "plain-apostrophe-flow",
                DEPENDABOT_PLAIN_APOSTROPHE_FLOW_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "plain-apostrophe-flow-multi",
                DEPENDABOT_PLAIN_APOSTROPHE_FLOW_MULTI_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "escaped-quote-in-quote",
                DEPENDABOT_ESCAPED_QUOTE_IN_QUOTE_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "quoted-hash-in-block-ignore-item",
                DEPENDABOT_QUOTED_HASH_IN_BLOCK_ITEM_ENTRY,
                ("torch # not a comment", "nvidia-*"),
            ),
            (
                "quoted-scalar-on-wrapped-flow",
                DEPENDABOT_QUOTED_SCALAR_ON_WRAPPED_FLOW_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "plain-scalar-bracket",
                DEPENDABOT_PLAIN_SCALAR_BRACKET_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "plain-scalar-after-bracket",
                DEPENDABOT_PLAIN_SCALAR_AFTER_BRACKET_ENTRY,
                ("torch",),
            ),
            (
                "plain-scalar-after-comma",
                DEPENDABOT_PLAIN_SCALAR_AFTER_COMMA_ENTRY,
                ("torch",),
            ),
            (
                "single-quote-doubled-hash",
                DEPENDABOT_SINGLE_QUOTE_DOUBLED_HASH_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "block-item-doubled-single-quote",
                DEPENDABOT_BLOCK_ITEM_DOUBLED_SINGLE_QUOTE_ENTRY,
                ("it's # x", "nvidia-*"),
            ),
            (
                "flow-item-doubled-quote",
                DEPENDABOT_FLOW_ITEM_DOUBLED_QUOTE_ENTRY,
                ("it's # x",),
            ),
            (
                "flow-item-double-quote-escape",
                DEPENDABOT_FLOW_ITEM_ESCAPED_QUOTE_ENTRY,
                ('it"s # x',),
            ),
            (
                "block-item-double-quote-escape",
                DEPENDABOT_BLOCK_ITEM_ESCAPED_QUOTE_ENTRY,
                ('it"s # x',),
            ),
            (
                "flow-item-non-quote-escape-verbatim",
                DEPENDABOT_FLOW_ITEM_NON_QUOTE_ESCAPE_ENTRY,
                ("a\\tb",),
            ),
            (
                "flow-item-escaped-backslash-decoded",
                DEPENDABOT_FLOW_ITEM_ESCAPED_BACKSLASH_ENTRY,
                ("a\\b",),
            ),
            (
                "flow-item-single-quoted-backslash-verbatim",
                DEPENDABOT_FLOW_ITEM_SINGLE_QUOTED_BACKSLASH_ENTRY,
                ("a\\\\b",),
            ),
            (
                "dash-item-quoted",
                DEPENDABOT_QUOTED_ITEM_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
            (
                "colon-no-space",
                DEPENDABOT_COLON_NO_SPACE_ENTRY,
                GPU_SENSITIVE_DEPENDENCIES,
            ),
        ),
        ids=(
            "block",
            "zero-indent",
            "flow-ignore",
            "flow-mapping-item",
            "key-column-ignore",
            "zero-indent-trailing-key",
            "multiline-flow-ignore",
            "flow-item-inline-comment",
            "flow-item-wrapped",
            "multiline-flow-closing-comment",
            "flow-ignore-on-next-line",
            "quoted-scalar-hash-in-quote",
            "quoted-scalar-unbalanced-bracket",
            "three-line-wrapped-flow",
            "next-line-plus-wrapped-flow",
            "comment-between-flow-items",
            "middle-item-inline-comment",
            "wrapped-item-inline-comment",
            "plain-apostrophe-flow",
            "plain-apostrophe-flow-multi",
            "escaped-quote-in-quote",
            "quoted-hash-in-block-ignore-item",
            "quoted-scalar-on-wrapped-flow",
            "plain-scalar-bracket",
            "plain-scalar-after-bracket",
            "plain-scalar-after-comma",
            "single-quote-doubled-hash",
            "block-item-doubled-single-quote",
            "flow-item-doubled-quote",
            "flow-item-double-quote-escape",
            "block-item-double-quote-escape",
            "flow-item-non-quote-escape-verbatim",
            "flow-item-escaped-backslash-decoded",
            "flow-item-single-quoted-backslash-verbatim",
            "dash-item-quoted",
            "colon-no-space",
        ),
    )
    def test_the_parser_reads_one_entry_from_each_legal_shape(
        self, shape: str, config: str, ignored: tuple[str, ...]
    ) -> None:
        r"""Every legal spelling of one entry must parse to the same record.

        A maintainer who reformats a valid ``dependabot.yml`` must not get a red
        suite for no defect. The ``-`` markers of ``updates:`` may sit at the
        key's own column, and the block still ends at the next top-level key; an
        ``ignore:`` item may be a flow mapping, the sequence may sit at its
        key's own column, and a flow collection may wrap over several lines, may
        carry an inline comment, and may begin on the line after its key.

        A `` #``, a ``[`` or an escaped inner quote written *inside* a quoted
        scalar is text, not a comment opener and not a flow bracket, so a
        sibling key above ``ignore:`` spelled that way must leave the two names
        below it intact: the line is a complete one-item flow sequence, and
        nothing after it belongs to it.

        An apostrophe inside a *plain* scalar is scalar text too. YAML starts a
        quoted scalar only at the first character of a scalar, so the ``'`` in
        ``labels: [dependabot's]`` opens nothing, and that line and
        ``labels: [don't, deps]`` are complete flow sequences. A scanner that
        opens a quoted span at any ``'`` never closes it, counts that line's
        ``]`` as quoted, and folds the ``ignore:`` block into the ``labels:``
        value, which empties the ignore list on a legal file.

        A quoted value is scalar text on the ``ignore:`` side as well: a `` #``
        inside one belongs to the dependency name, and a quoted name on either
        line of a wrapped flow collection belongs to that collection. YAML also
        writes a ``'`` inside a single-quoted scalar as ``''``: a scalar closes
        on the second quote of the pair, not the first, so ``'it''s # x'`` is
        one name carrying a hash, and ``['it''s # 1']`` is one complete flow
        sequence.

        A flow bracket in block-context plain-scalar text opens nothing.
        ``labels: a[b`` is one plain scalar, so the line is complete and the
        ``ignore:`` block below it keeps its two names; a depth that counts that
        bracket folds the block into the ``labels`` value. The ``[`` in
        ``labels: [dependabot's]`` is a real opener because it follows ``: ``,
        which is the difference the plain-scalar rows pin. The same holds for a
        bracket *after* another flow indicator character inside the scalar:
        ``labels: a[[b`` and ``labels: a,{b`` are one plain scalar each, because
        YAML opens a collection only where a node starts and the scalar already
        started at the ``: ``. A rule that opens a collection after any ``[``,
        ``{`` or ``,`` reads a depth of one there and swallows the ``ignore:``
        block below it as well.

        The doubling applies on the ``ignore:`` side in both spellings. A block
        item (``- dependency-name: 'it''s # x'``) and a flow-mapping item
        (``- {dependency-name: 'it''s # x'}``) are the same name, so both rows
        expect ``it's # x`` and both used to arrive cut at the `` #``.

        A double-quoted scalar writes a quote inside it as a backslash escape,
        and YAML reads that pair as the one quote it stands for. The escape
        therefore keeps the span open past the `` #``, and the value has to
        lose its backslash on the way out. So a flow-mapping item and a block
        item spelled that way both name the dependency whose name carries the
        quote; a record that closes the span on the escaped quote, or that
        keeps the backslash in the value, names a dependency the file does not
        state.

        A double-quoted scalar may carry escapes other than a quote as well,
        and YAML reads ``\t`` as a tab and ``\n`` as a newline. This reader
        decodes only ``\"`` and ``\\``, because a dependency name or a
        ``directory`` path never carries the rest, and dropping the backslash
        would name a dependency the file does not state. The ``\t`` row
        therefore expects the literal backslash and letter, and that subset
        stays a deliberate choice: widening it or narrowing it reddens this
        row instead of passing silently.

        YAML reads ``\\`` in a double-quoted scalar as one backslash, and this
        reader decodes that pair too, so the
        ``flow-item-escaped-backslash-decoded`` row holds the decoded half of
        the subset while the neighbouring non-quote rows hold the verbatim
        half. PyYAML agrees with that row's expected name, so the
        one-exception sentence below still names the tab row alone.

        A backslash is not an escape in a single-quoted scalar: ``\\`` there
        stays the two characters it is written as, and the
        ``flow-item-single-quoted-backslash-verbatim`` row holds that verbatim
        read. The double-quoted decode above applies to the double-quoted
        branch only, so a reader that applied it to a single-quoted value would
        name a dependency the file does not state. PyYAML reads the same two
        backslashes from that row, so the one-exception sentence below still
        names the tab row alone here too.

        The other two rows pin where a quote does and does not open a scalar. A
        quoted item after a ``- `` marker is a scalar (``- "deps"``), while
        ``note:"draft"`` after a value's own text is not: YAML needs a space
        after a mapping key's ``:``, so those quotes are plain text.

        Every fixture in this matrix is legal YAML. ``uv run --frozen --with
        pyyaml`` reads the expected ``ignore`` tuple from every row but
        ``flow-item-non-quote-escape-verbatim``, the one row whose tab escape
        this reader deliberately keeps as text: ``torch # not a comment`` and
        ``it's # x`` included, and the two names from each of the rest.
        """
        expected = _DependabotUpdate(
            package_ecosystem="uv",
            directory="/",
            ignored_dependencies=ignored,
        )

        parsed = _dependabot_updates(config)

        assert parsed == [expected], (
            f"the {shape} spelling is valid YAML for the same entry, so it must parse "
            f"to {[expected]}, got: {parsed}"
        )

    @pytest.mark.parametrize(
        ("shape", "config", "directory"),
        (
            (
                "directory-doubled-quote",
                DEPENDABOT_DIRECTORY_DOUBLED_QUOTE_ENTRY,
                "/it's # 1",
            ),
        ),
        ids=("directory-doubled-quote",),
    )
    def test_the_parser_collapses_a_doubled_quote_in_a_directory_value(
        self, shape: str, config: str, directory: str
    ) -> None:
        """A ``directory`` value is read as YAML reads it, doubled quotes included.

        The ignore items collapse a doubled ``''`` to one quote; that collapse
        lives on the item path, so the entry's own keys never used it and a
        ``directory: '/it''s # 1'`` arrived with the pair still in it. The
        ignore list here is the shared control, so this spec owns the
        ``directory`` value alone.
        """
        expected = _DependabotUpdate(
            package_ecosystem="uv",
            directory=directory,
            ignored_dependencies=GPU_SENSITIVE_DEPENDENCIES,
        )

        parsed = _dependabot_updates(config)

        assert parsed == [expected], (
            f"the {shape} spelling is valid YAML for the same entry, so it must parse "
            f"to {[expected]}, got: {parsed}"
        )

    @pytest.mark.parametrize(
        ("shape", "config", "directory"),
        (
            (
                "directory-double-quote-escape",
                DEPENDABOT_DIRECTORY_ESCAPED_QUOTE_ENTRY,
                '/a"b',
            ),
        ),
        ids=("directory-double-quote-escape",),
    )
    def test_the_parser_decodes_an_escape_in_a_directory_value(
        self, shape: str, config: str, directory: str
    ) -> None:
        """A ``directory`` value is read as YAML reads it, escaped quotes included.

        A double-quoted scalar writes a quote inside it as a backslash escape,
        and YAML reads that pair as the one quote it stands for. This value sits
        on the entry's own key path, outside every ``ignore:`` list, so neither
        the doubled-quote spec above nor the item rows cover it. The ignore list
        here is the shared control, so this spec owns the ``directory`` value
        alone.
        """
        expected = _DependabotUpdate(
            package_ecosystem="uv",
            directory=directory,
            ignored_dependencies=GPU_SENSITIVE_DEPENDENCIES,
        )

        parsed = _dependabot_updates(config)

        assert parsed == [expected], (
            f"the {shape} spelling is valid YAML for the same entry, so it must parse "
            f"to {[expected]}, got: {parsed}"
        )

    @pytest.mark.parametrize(
        ("shape", "config", "directory"),
        (
            (
                "directory-non-quote-escape-verbatim",
                DEPENDABOT_DIRECTORY_NON_QUOTE_ESCAPE_ENTRY,
                "/a\\nb",
            ),
        ),
        ids=("directory-non-quote-escape-verbatim",),
    )
    def test_the_parser_keeps_a_non_quote_escape_verbatim_in_a_directory_value(
        self, shape: str, config: str, directory: str
    ) -> None:
        r"""A ``directory`` keeps an escape this reader does not decode as text.

        YAML reads ``\n`` in a double-quoted scalar as a newline and ``\t`` as
        a tab. This reader decodes only ``\"`` and ``\\``, because a
        ``directory`` path never carries the other escapes and dropping the
        backslash would name a directory the file does not state. The pin holds
        that subset still: widening it or narrowing it has to be a deliberate
        change that reddens this spec, never a silent one. The ignore list here
        is the shared control, so this spec owns the ``directory`` value alone.
        """
        expected = _DependabotUpdate(
            package_ecosystem="uv",
            directory=directory,
            ignored_dependencies=GPU_SENSITIVE_DEPENDENCIES,
        )

        parsed = _dependabot_updates(config)

        assert parsed == [expected], (
            f"the {shape} spelling is valid YAML for the same entry, so it must parse "
            f"to {[expected]}, got: {parsed}"
        )

    def test_the_parser_refuses_a_mapping_key_under_an_indented_updates(self) -> None:
        """A key where an indented ``updates:`` needs a ``- `` item is refused.

        Only a zero-indented ``updates:`` frees that column for the next
        top-level key. Under an indented one the column belongs to the entries,
        so a mapping key there means the file was mangled and the reader must
        say so instead of reading a partial entry.
        """
        mangled = DEPENDABOT_BLOCK_STYLE_ENTRY.replace(
            "    ignore:",
            '  registries:\n    python-index: "https://example.invalid/simple/"\n    ignore:',
        )

        with pytest.raises(AssertionError, match="not a '- ' item"):
            _dependabot_updates(mangled)

    def test_the_pin_rejects_a_recommented_python_entry(self) -> None:
        """Commenting the Python block out must report the Python pin."""
        commented = _comment_out_entry(CONFORMING_DEPENDABOT_CONFIG, "uv")

        violations = _dependabot_violations(commented)

        assert _PIN_DEPENDABOT_PYTHON_ECOSYSTEM in violations, (
            "a commented-out Python block is the exact regression this pin exists "
            f"for, so it must report {_PIN_DEPENDABOT_PYTHON_ECOSYSTEM}, "
            f"got: {violations}"
        )

    def test_the_pin_rejects_a_recommented_docker_entry(self) -> None:
        """Commenting the ``docker`` block out must report the ``docker`` pin."""
        commented = _comment_out_entry(CONFORMING_DEPENDABOT_CONFIG, "docker")

        violations = _dependabot_violations(commented)

        assert _PIN_DEPENDABOT_DOCKER_ECOSYSTEM in violations, (
            "base-image bumps are the reason this entry exists, so a commented-out "
            f"docker block must report {_PIN_DEPENDABOT_DOCKER_ECOSYSTEM}, "
            f"got: {violations}"
        )

    def test_the_pin_rejects_a_dropped_gpu_ignore(self) -> None:
        """Deleting the ``nvidia-*`` ignore must report the GPU-ignore pin."""
        stripped = "\n".join(
            line for line in CONFORMING_DEPENDABOT_CONFIG.splitlines() if "nvidia-*" not in line
        )

        violations = _dependabot_violations(stripped + "\n")

        assert _PIN_DEPENDABOT_GPU_IGNORES in violations, (
            "an ignore list without nvidia-* lets the bot bump a CUDA wheel, so the "
            f"deletion must report {_PIN_DEPENDABOT_GPU_IGNORES}, got: {violations}"
        )

    def test_the_pin_rejects_a_restored_uncomment_instruction(self) -> None:
        """A restored "Uncomment when …" line must be reported by the ban."""
        restored = (
            "# Uncomment when the worker has a lockfile worth updating.\n"
            f"{CONFORMING_DEPENDABOT_CONFIG}"
        )

        found = _stale_reenable_violations(DEPENDABOT_CONFIG, restored)

        assert found, (
            "a note that tells the next maintainer to re-enable an ecosystem must be "
            "reported, else the ban is vacuous and the drift can return"
        )


#: The heading of conventions §10.1, whose first fenced block is the gate command
#: block. G2's collapse is one statement of that block and is pinned in place.
MERGE_GATE_HEADING = "### 10.1 The merge gate"

#: The line that opens the G2 bullet, and the line that ends it.
G2_BULLET_MARKER = "- **G2**"
G3_BULLET_MARKER = "- **G3**"

#: The workflow that fires on both ``opened`` and ``labeled``, so a bot PR spends
#: two runs of each job and ``cancel-in-progress`` kills the first.
PR_CHECKS_WORKFLOW_NAME = "PR Checks"

#: The one ``PR Checks`` job that cancellation leaves ``COMPLETED/CANCELLED``, as
#: G3 spells it — the key G2's collapse must judge.
PR_CHECKS_GATING_NAMES = (LOCKFILE_GATING_NAME,)

#: ``startedAt`` of the two ``Lockfile consistency`` check runs measured on PR #48
#: head ``c508e36``: the later run starts after the earlier one, so the order never
#: depends on the tie-break. Both workflow runs behind them started in the same second,
#: ``16:52:33Z``; PR #17 head ``0dbb5b5`` carries the same pattern at its own ids
#: and instants (``05:47:38Z`` cancelled, ``05:47:42Z`` success).
EARLIER_RUN_STARTED_AT = "2026-11-30T16:52:34Z"
LATER_RUN_STARTED_AT = "2026-11-30T16:52:38Z"
LOCKFILE_CANCELLED_RUN_ID = 142017892164
LOCKFILE_SURVIVING_RUN_ID = 142017921509

#: The two ``Detect project layout`` jobs share the bare job name and started in
#: the same second on PR #65 head ``e0405f6``; they differ by workflow only.
DETECT_LAYOUT_STARTED_AT = "2026-11-30T17:49:48Z"
DETECT_LAYOUT_GATING_NAMES = (
    "CI / Detect project layout",
    "CodeQL / Detect project layout",
)


@dataclass(frozen=True)
class _CheckRun:
    """One entry of a head's ``statusCheckRollup``, as ``gh`` reports it.

    Only the keys §10.1 G2 reads are kept. ``workflow`` is empty for a
    ``StatusContext``, which carries no ``workflowName`` and is therefore keyed on
    its bare ``name`` — the spelling G2 documents.
    """

    workflow: str
    name: str
    status: str
    conclusion: str | None
    started_at: str
    run_id: int

    def rollup_entry(self) -> dict[str, object]:
        """Return the entry in the shape ``gh pr view --json statusCheckRollup`` writes.

        Returns:
            One rollup entry, with the camelCase keys the command block reads.

        """
        entry: dict[str, object] = {
            "name": self.name,
            "status": self.status,
            "conclusion": self.conclusion,
            "startedAt": self.started_at,
            "id": self.run_id,
        }
        if self.workflow:
            entry["workflowName"] = self.workflow
        return entry


def _rollup_text(entry: Mapping[str, object], key: str) -> str:
    """Return a string field of a rollup entry, or ``""`` when it is absent or null.

    Args:
        entry: One ``statusCheckRollup`` entry.
        key: Field name, in the camelCase spelling ``gh`` writes.

    Returns:
        The field as text, empty when the key is missing or carries ``null``.

    """
    value = entry.get(key)
    return value if isinstance(value, str) else ""


def _rollup_run_id(entry: Mapping[str, object]) -> int:
    """Return the check-run id of one entry, the tie-break G2 documents.

    Args:
        entry: One ``statusCheckRollup`` entry.

    Returns:
        The integer ``id``.

    """
    value = entry.get("id")
    assert isinstance(value, int), f"a check-run entry must carry an integer id: {entry!r}"
    return value


def _check_name_key(entry: Mapping[str, object]) -> str:
    """Return the workflow-qualified name §10.1 G2 groups on.

    Args:
        entry: One ``statusCheckRollup`` entry.

    Returns:
        ``"<workflowName> / <name>"``, or the bare ``<name>`` for a
        ``StatusContext`` that carries no ``workflowName``.

    """
    workflow = _rollup_text(entry, "workflowName")
    name = _rollup_text(entry, "name")
    return f"{workflow} / {name}" if workflow else name


def _latest_run_order(entry: Mapping[str, object]) -> tuple[str, int]:
    """Return the sort key that orders the runs of one name, oldest first.

    Args:
        entry: One ``statusCheckRollup`` entry.

    Returns:
        The ``startedAt`` stamp (``createdAt`` for a ``StatusContext``, which has
        no ``startedAt``) and the check-run id, which breaks a tie.

    """
    started = _rollup_text(entry, "startedAt") or _rollup_text(entry, "createdAt")
    return (started, _rollup_run_id(entry))


def _per_name_latest(
    rollup: Sequence[Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    """Collapse a rollup to the latest run of each workflow-qualified name.

    Args:
        rollup: The head's ``statusCheckRollup`` entries.

    Returns:
        One entry per name key, the one with the greatest
        ``(startedAt, id)`` pair.

    """
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for entry in rollup:
        grouped.setdefault(_check_name_key(entry), []).append(entry)
    return {key: max(runs, key=_latest_run_order) for key, runs in grouped.items()}


def _bare_name_latest(
    rollup: Sequence[Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    """Collapse a rollup on the bare ``name`` — the reading G2 forbids.

    This exists only as a negative control: it shows what the retired grouping
    does to the two same-named ``Detect project layout`` jobs.

    Args:
        rollup: The head's ``statusCheckRollup`` entries.

    Returns:
        One entry per bare name, the latest run of that name.

    """
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for entry in rollup:
        grouped.setdefault(_rollup_text(entry, "name"), []).append(entry)
    return {name: max(runs, key=_latest_run_order) for name, runs in grouped.items()}


def _g2_failures(rollup: Sequence[Mapping[str, object]], gating: Sequence[str]) -> dict[str, str]:
    """Apply §10.1 G2 to a rollup and return the gating names that fail it.

    A gating name passes only when its latest run is ``COMPLETED`` with
    ``SUCCESS``. A name absent from the rollup is G3's failure, not G2's, so it is
    not reported here.

    Args:
        rollup: The head's ``statusCheckRollup`` entries.
        gating: The G3 gating names, in the ``"<workflow> / <job>"`` spelling.

    Returns:
        One entry per failing gating name, mapped to the reason it failed.

    """
    latest = _per_name_latest(rollup)
    failures: dict[str, str] = {}
    for key in gating:
        run = latest.get(key)
        if run is None:
            continue
        status = _rollup_text(run, "status")
        conclusion = _rollup_text(run, "conclusion")
        if status != "COMPLETED":
            failures[key] = f"status {status}"
        elif conclusion != "SUCCESS":
            failures[key] = f"conclusion {conclusion}"
    return failures


def _per_entry_failures(rollup: Sequence[Mapping[str, object]], gating: Sequence[str]) -> list[str]:
    """Judge the rollup per entry — the reading G2 replaces, kept as a control.

    Args:
        rollup: The head's ``statusCheckRollup`` entries.
        gating: The G3 gating names, in the ``"<workflow> / <job>"`` spelling.

    Returns:
        Every gating name with at least one ``CANCELLED`` entry, sorted.

    """
    cancelled = (
        _check_name_key(entry)
        for entry in rollup
        if _rollup_text(entry, "conclusion") == "CANCELLED"
    )
    return sorted(name for name in cancelled if name in gating)


def _measured_bot_rollup(*, latest: str) -> list[dict[str, object]]:
    """Return the measured two-runs-per-name rollup of a Dependabot ``opened`` head.

    ``.github/workflows/pr-checks.yml`` fires on ``opened`` and ``labeled``, and a
    bot PR arrives already labelled, so two ``PR Checks`` runs of each job start
    seconds apart; concurrency ``pr-checks-<n>`` with ``cancel-in-progress: true``
    kills the first mid-flight.

    Args:
        latest: Conclusion of the later run of the name; the earlier run of the
            same name gets the opposite one.

    Returns:
        The two measured entries of ``Lockfile consistency``: the superseded run
        and the run that started later and survived.

    """
    superseded = "SUCCESS" if latest == "CANCELLED" else "CANCELLED"
    runs = (
        _CheckRun(
            PR_CHECKS_WORKFLOW_NAME,
            LOCKFILE_JOB_NAME,
            "COMPLETED",
            superseded,
            EARLIER_RUN_STARTED_AT,
            LOCKFILE_CANCELLED_RUN_ID,
        ),
        _CheckRun(
            PR_CHECKS_WORKFLOW_NAME,
            LOCKFILE_JOB_NAME,
            "COMPLETED",
            latest,
            LATER_RUN_STARTED_AT,
            LOCKFILE_SURVIVING_RUN_ID,
        ),
    )
    return [run.rollup_entry() for run in runs]


def _merge_gate_block(text: str) -> str:
    """Return conventions §10.1's fenced command block, or ``""`` when it is gone.

    Args:
        text: ``docs/CONVENTIONS.md`` as written.

    Returns:
        The first fenced block after the §10.1 heading, joined by newlines.

    """
    return "\n".join(_fenced_block_after_heading(text, MERGE_GATE_HEADING))


def _jq_call_argument(program: str, function: str) -> str:
    """Return the text between the parentheses of the first ``function(`` call.

    Args:
        program: The selected G2 collapse program, never the whole gate block: a
            token found anywhere in the block may belong to an example command.
        function: The jq function whose argument is wanted, e.g. ``group_by``.

    Returns:
        The argument text without its outer parentheses; empty when the call or
        its closing parenthesis is absent.

    """
    marker = f"{function}("
    start = program.find(marker)
    if start < 0:
        return ""
    depth = 0
    for index in range(start + len(marker) - 1, len(program)):
        character = program[index]
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return program[start + len(marker) : index]
    return ""


# U17's document pins were token pins only: `sort_by(...) | reverse | last`
# keeps every token G2 looks for and still picks the superseded run, so the
# measured fixture B flipped from COMPLETED/CANCELLED to COMPLETED/SUCCESS while
# the class stayed 10/10 green. §10.1's own jq program is therefore executed over
# the measured rollups. `jq` 1.7 is installed at /usr/bin/jq on this host and on
# the ubuntu-latest runners; a missing binary is asserted, never skipped, because
# a skip would silently return the class to the token reading this spec exists to
# replace. The three ordering pins below (`sort_by` key order, the `createdAt`
# fallback, no `reverse` before the pick) redden that mutation without jq.
#
# The program is selected by uniqueness, never by first match: a block that
# carries two programs containing `group_by(` is ambiguous, and preferring the
# earlier one lets a verbatim-correct example absorb every pin while §10.1's real
# G2 command keeps picking the superseded run. `_g2_collapse_program` therefore
# asserts there is exactly one candidate and names every candidate when there is
# not; every token pin reads that selected program, not the whole block.


def _g2_collapse_programs(block: str) -> list[str]:
    """Return every single-quoted jq program in ``block`` that groups with ``group_by(``.

    Args:
        block: The gate command block.

    Returns:
        Each candidate collapse program, in the order the block writes them.

    """
    programs: list[str] = []
    for quoted in re.finditer(r"'([^']*)'", block):
        program = cast("str", quoted.group(1))
        if "group_by(" in program:
            programs.append(program)
    return programs


def _g2_collapse_program(block: str) -> str:
    """Return *the* jq program §10.1's G2 collapse step runs.

    Args:
        block: The gate command block.

    Returns:
        The single-quoted program that groups, orders and picks one run per name.

    """
    programs = _g2_collapse_programs(block)
    assert len(programs) == 1, (
        "docs/CONVENTIONS.md §10.1 must carry exactly one jq program that "
        "collapses statusCheckRollup with group_by(...); a second candidate makes "
        "the gate ambiguous, and a first-match reader pins every G2 case to the "
        "earlier program while the real gate command keeps the superseded run. "
        f"Got {len(programs)}: {programs}"
    )
    return programs[0]


def _run_jq(program: str, document: Mapping[str, object]) -> str:
    """Run one jq program over one JSON document and return its standard output.

    Args:
        program: The jq filter, as §10.1's command block writes it.
        document: The JSON document to feed on stdin.

    Returns:
        The program's standard output.

    """
    jq = shutil.which("jq")
    assert jq is not None, (
        "jq must be on PATH to execute docs/CONVENTIONS.md §10.1's documented G2 "
        "collapse (it ships at /usr/bin/jq on the ubuntu-latest runners); matching "
        "the program's tokens instead cannot judge which run the collapse picks"
    )
    command = [jq, "-r", program]
    result = subprocess.run(
        command,
        input=json.dumps(document),
        capture_output=True,
        text=True,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )
    assert result.returncode == 0, (
        f"§10.1's documented jq program must run; jq exited {result.returncode}: "
        f"{result.stderr.strip()} — program: {program!r}"
    )
    return result.stdout


def _collapsed_verdicts(
    block: str, rollup: Sequence[Mapping[str, object]]
) -> dict[str, tuple[str, str]]:
    """Execute §10.1's documented collapse and return one verdict per name.

    Args:
        block: The gate command block.
        rollup: The head's ``statusCheckRollup`` entries.

    Returns:
        ``{qualified name: (status, conclusion)}`` as the documented program
        prints it.

    """
    program = _g2_collapse_program(block)
    output = _run_jq(program, {"statusCheckRollup": list(rollup)})
    verdicts: dict[str, tuple[str, str]] = {}
    for line in output.splitlines():
        fields = line.split("\t")
        assert len(fields) == 3, (
            f"§10.1's collapse must print name, status and conclusion per line: {line!r}"
        )
        verdicts[fields[0]] = (fields[1], fields[2])
    return verdicts


def _same_started_at_rollup(
    *, greater_id_conclusion: str, lesser_id_conclusion: str
) -> list[dict[str, object]]:
    """Return the measured run-id pair of one name under a shared ``startedAt``.

    Two runs of one name can start in the same second, so ``startedAt`` cannot
    order them and only the check-run id can.

    Args:
        greater_id_conclusion: Conclusion of the run with the greater check-run id.
        lesser_id_conclusion: Conclusion of the run with the lesser check-run id.

    Returns:
        The two entries, lesser id first, in the order a rollup lists them.

    """
    runs = (
        _CheckRun(
            PR_CHECKS_WORKFLOW_NAME,
            LOCKFILE_JOB_NAME,
            "COMPLETED",
            lesser_id_conclusion,
            EARLIER_RUN_STARTED_AT,
            LOCKFILE_CANCELLED_RUN_ID,
        ),
        _CheckRun(
            PR_CHECKS_WORKFLOW_NAME,
            LOCKFILE_JOB_NAME,
            "COMPLETED",
            greater_id_conclusion,
            EARLIER_RUN_STARTED_AT,
            LOCKFILE_SURVIVING_RUN_ID,
        ),
    )
    return [run.rollup_entry() for run in runs]


def _sort_to_latest_pick(program: str) -> str:
    """Return the text from ``sort_by(...)``'s closing paren to the array's end.

    Args:
        program: The selected G2 collapse program, never the whole gate block.

    Returns:
        The segment that carries the latest-run pick after the ordering step;
        empty when the call or the closing bracket is absent.

    """
    start = program.find("sort_by(")
    if start < 0:
        return ""
    order = _jq_call_argument(program, "sort_by")
    close = start + len("sort_by(") + len(order)
    end = program.find("]", close)
    if end < 0:
        return ""
    return program[close + 1 : end + 1]


def _g2_bullet(text: str) -> str:
    """Return the §10.1 G2 bullet with its markdown wrapping collapsed.

    Args:
        text: ``docs/CONVENTIONS.md`` as written.

    Returns:
        The bullet's text on one line, including its indented continuation
        paragraphs; empty when the bullet is missing.

    """
    collected: list[str] = []
    collecting = False
    for line in text.splitlines():
        if line.startswith(G2_BULLET_MARKER):
            collecting = True
        elif collecting and line.startswith(G3_BULLET_MARKER):
            break
        if collecting:
            collected.append(line)
    return " ".join(" ".join(collected).split())


class TestPerNameMergeGate:
    """U17 — §10.1 G2 is a per-name collapse, and its verdict is executed offline.

    G2 was prose plus a shell snippet, so a later edit could restore the
    per-rollup-entry reading — "no entry in ``statusCheckRollup`` is
    ``CANCELLED``" — and every other pin stayed green. That reading cannot pass a
    Dependabot ``opened`` head: ``pr-checks.yml`` fires on ``opened`` and
    ``labeled``, ``cancel-in-progress`` kills the first run, and its ``Lockfile
    consistency`` entry stays ``COMPLETED/CANCELLED`` beside the surviving run's
    ``SUCCESS`` (measured on PR #48 head ``c508e36`` and PR #17 head
    ``0dbb5b5``).

    The document pins keep the collapse in the command block and the wording in
    the G2 bullet. The rule pins then apply the documented verdict to those
    measured rollups, so the bounded half of the carve-out — a name whose
    *latest* run is ``CANCELLED`` still fails — is executed rather than merely
    written down. The rule lives in the test tree on purpose: the merge gate is
    applied by an agent, not by the worker, so it has no runtime module.

    A token match cannot judge *which* run the collapse picks: an
    ordered-then-reversed sort keeps every token G2 looks for and flips fixture
    B's verdict to the superseded ``SUCCESS``. The document's own jq program is
    therefore executed over the same measured rollups — one verdict per case —
    and three ordering pins hold the same properties when ``jq`` itself is what
    went missing. The program is selected by uniqueness, never by first match: a
    block that carries a second ``group_by(...)`` program fails instead of
    quietly preferring the earlier one, because a verbatim-correct example placed
    above the real command would otherwise absorb every pin while §10.1's G2
    command kept the superseded run.
    """

    def test_the_gate_block_carries_exactly_one_collapse_program(self, repo_root: Path) -> None:
        """One G2 collapse program: a duplicate example must not steer every pin."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))

        programs = _g2_collapse_programs(block)

        assert len(programs) == 1, (
            "§10.1's fenced block must carry exactly one jq program that groups with "
            "group_by(...); with two candidates the selection is ambiguous, and a "
            "reader that takes the first match pins every U17 case to the earlier "
            "program — a verbatim-correct duplicate example absorbs them all while "
            "the real G2 command keeps picking the superseded run of each name. "
            f"Candidates ({len(programs)}): {programs}"
        )

    def test_the_gate_block_collapses_each_run_on_its_workflow_and_check_name(
        self, repo_root: Path
    ) -> None:
        """The §10.1 block must group the rollup on the workflow-qualified name."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        program = _g2_collapse_program(block)
        group = _jq_call_argument(program, "group_by")

        assert group, (
            "docs/CONVENTIONS.md §10.1 must keep a fenced merge-gate block whose G2 "
            "step collapses statusCheckRollup with group_by(...); without that collapse "
            "the gate is read per rollup entry, and a Dependabot 'opened' head always "
            "carries a superseded COMPLETED/CANCELLED 'Lockfile consistency' entry "
            "beside the surviving run's SUCCESS, so a per-entry reading fails a green "
            "head"
        )
        assert ".workflowName" in group and ".name" in group, (
            "G2's group_by must key each run on its workflow-qualified name "
            "(workflowName + name), the spelling G3 uses, because one bare name can "
            "carry two gating jobs: grouping on .name alone keeps one of the pair and "
            "silently drops the other, so a red 'CodeQL / Detect project layout' can "
            "print as the green 'CI / Detect project layout'. "
            f"Got: group_by({group})"
        )

    def test_the_gate_block_keeps_the_latest_run_of_each_name(self, repo_root: Path) -> None:
        """The §10.1 block must order a name's runs and keep the latest one."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        program = _g2_collapse_program(block)
        order = _jq_call_argument(program, "sort_by")
        picks_latest = re.search(r"\|\s*last\b", program) is not None or "max_by(" in program

        assert order and picks_latest, (
            "§10.1's G2 step must select one run per name — sort_by(...) then '| last', "
            "or max_by(...) — instead of judging every entry; a collapse that keeps all "
            f"entries is the per-entry reading G2 rejects. Got: {block!r}"
        )
        assert ".startedAt" in order, (
            "the per-name selection must order by startedAt (createdAt for a "
            f"StatusContext, which has none), got sort_by({order})"
        )

    def test_the_gate_block_breaks_a_started_at_tie_on_the_greater_check_run_id(
        self, repo_root: Path
    ) -> None:
        """A tie on ``startedAt`` must resolve on the check-run id, as documented."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        program = _g2_collapse_program(block)
        order = _jq_call_argument(program, "sort_by")

        assert ".id" in order, (
            "two runs of the same name can start in the same second — both 'PR Checks' "
            "runs on PR #48 head c508e36 were created 16:52:33Z — so the collapse must "
            "break the tie on the greater check-run id (.id). Without it the surviving "
            f"run is whichever the rollup happens to list last. Got: sort_by({order})"
        )

    def test_the_sort_key_orders_each_run_on_its_timestamp_before_its_id(
        self, repo_root: Path
    ) -> None:
        """The ordering key is one composite pair: timestamp first, id as tie-break."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        program = _g2_collapse_program(block)
        order = _jq_call_argument(program, "sort_by")

        assert order.lstrip().startswith("["), (
            "the per-name ordering must compare one composite key, not two separate "
            f"arguments, so every entry is ordered on the same pair. Got: sort_by({order})"
        )
        started = order.find(".startedAt")
        check_id = order.find(".id")
        assert started >= 0 and check_id > started, (
            "the ordering must compare startedAt first and use the check-run id only to "
            "break a tie; with .id before .startedAt the key is effectively the id alone, "
            "which is not the order G2 documents. "
            f"Got: sort_by({order})"
        )

    def test_the_sort_key_keeps_the_created_at_fallback_of_a_status_context(
        self, repo_root: Path
    ) -> None:
        """A ``StatusContext`` carries ``createdAt``, so the key must fall back to it."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        program = _g2_collapse_program(block)
        order = _jq_call_argument(program, "sort_by")

        assert "createdAt" in order, (
            "a StatusContext rollup entry carries createdAt and no startedAt, so a key "
            "that reads .startedAt alone orders every StatusContext as the empty string "
            "and silently falls through to the id. "
            f"Got: sort_by({order})"
        )

    def test_the_latest_run_is_taken_by_last_without_reversing_the_order(
        self, repo_root: Path
    ) -> None:
        """The pick must follow the ascending sort directly, never through ``reverse``."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        program = _g2_collapse_program(block)
        tail = _sort_to_latest_pick(program)

        assert re.search(r"\|\s*last\b", tail), (
            "the collapse must take the last run *after* the ordering step, inside the "
            f"same array the sort feeds; got the sort-to-array-end segment: {tail!r}"
        )
        assert "reverse" not in tail, (
            "a reverse between sort_by(...) and the '| last' pick turns the ascending "
            "order into a descending one, so the collapse keeps the earliest run of each "
            "name and a name whose latest run is CANCELLED passes on its superseded "
            f"SUCCESS — the measured fixture B verdict flips. Got: {tail!r}"
        )

    def test_the_documented_collapse_keeps_a_later_success_over_a_cancelled_duplicate(
        self, repo_root: Path
    ) -> None:
        """Fixture A, executed: §10.1's own program keeps each name's later green run."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))

        verdicts = _collapsed_verdicts(block, _measured_bot_rollup(latest="SUCCESS"))

        expected = dict.fromkeys(PR_CHECKS_GATING_NAMES, ("COMPLETED", "SUCCESS"))
        assert verdicts == expected, (
            "on the measured Dependabot 'opened' head the surviving run of each name is "
            "COMPLETED/SUCCESS and started after the cancelled duplicate, so "
            "§10.1's documented collapse must report SUCCESS for both names; a program "
            "that takes the earliest run reports the superseded CANCELLED one. "
            f"Got: {verdicts}"
        )

    def test_the_documented_collapse_reports_a_latest_cancel_over_an_earlier_pass(
        self, repo_root: Path
    ) -> None:
        """Fixture B, executed: a latest ``CANCELLED`` is never excused by an earlier pass."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))

        verdicts = _collapsed_verdicts(block, _measured_bot_rollup(latest="CANCELLED"))

        expected = dict.fromkeys(PR_CHECKS_GATING_NAMES, ("COMPLETED", "CANCELLED"))
        assert verdicts == expected, (
            "the carve-out is bounded by the per-name rule: a name whose latest run is "
            "COMPLETED/CANCELLED fails G2 even when an earlier run passed, so §10.1's "
            "documented collapse must report CANCELLED for both names; an "
            "ordered-then-reversed sort reports the superseded SUCCESS instead. "
            f"Got: {verdicts}"
        )

    def test_the_documented_collapse_takes_the_greater_id_on_a_started_at_tie(
        self, repo_root: Path
    ) -> None:
        """Equal ``startedAt``: the documented program judges the greater id's run."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        rollup = _same_started_at_rollup(
            greater_id_conclusion="SUCCESS", lesser_id_conclusion="CANCELLED"
        )

        verdicts = _collapsed_verdicts(block, rollup)

        assert verdicts == {PR_CHECKS_GATING_NAMES[0]: ("COMPLETED", "SUCCESS")}, (
            "startedAt cannot order these two runs — both 'PR Checks' runs on PR #48 head "
            "c508e36 started in the same second — so the collapse must break the tie on the "
            "greater check-run id, which is the run that survived and succeeded. "
            f"Got: {verdicts}"
        )

    def test_the_documented_collapse_takes_a_cancelled_greater_id_on_a_started_at_tie(
        self, repo_root: Path
    ) -> None:
        """Equal ``startedAt``: a cancelled greater id must not fall back to the earlier pass."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        rollup = _same_started_at_rollup(
            greater_id_conclusion="CANCELLED", lesser_id_conclusion="SUCCESS"
        )

        verdicts = _collapsed_verdicts(block, rollup)

        assert verdicts == {PR_CHECKS_GATING_NAMES[0]: ("COMPLETED", "CANCELLED")}, (
            "a tie must never fall back to the earlier passing run: the greater id is the "
            f"latest run and it was cancelled. Got: {verdicts}"
        )

    def test_the_documented_collapse_keeps_the_two_detect_project_layout_jobs_apart(
        self, repo_root: Path
    ) -> None:
        """Executed on the measured pair: grouping on the bare name drops the red job."""
        block = _merge_gate_block(_read(repo_root, CONVENTIONS_DOCUMENT))
        rollup = [
            _CheckRun(
                "CI",
                "Detect project layout",
                "COMPLETED",
                "SUCCESS",
                DETECT_LAYOUT_STARTED_AT,
                142055944446,
            ).rollup_entry(),
            _CheckRun(
                "CodeQL",
                "Detect project layout",
                "COMPLETED",
                "FAILURE",
                DETECT_LAYOUT_STARTED_AT,
                142055943462,
            ).rollup_entry(),
        ]

        verdicts = _collapsed_verdicts(block, rollup)

        assert verdicts == {
            "CI / Detect project layout": ("COMPLETED", "SUCCESS"),
            "CodeQL / Detect project layout": ("COMPLETED", "FAILURE"),
        }, (
            "one bare name can carry two gating workflows — the measured pair on PR #65 "
            "head e0405f6 started in the same second — so §10.1's documented collapse must "
            "report both, each with its own verdict; grouping on the bare .name drops the "
            "red CodeQL job and prints the green CI one in its place. "
            f"Got: {verdicts}"
        )

    def test_the_g2_bullet_reads_per_check_name_and_keeps_the_bounded_carve_out(
        self, repo_root: Path
    ) -> None:
        """The G2 prose must keep the per-name reading and both halves of the carve-out."""
        bullet = _g2_bullet(_read(repo_root, CONVENTIONS_DOCUMENT))

        assert bullet, "docs/CONVENTIONS.md §10.1 must keep its G2 bullet"
        assert "per check name" in bullet and "per rollup entry" in bullet, (
            "G2 must still say it reads per check name and not per rollup entry; a "
            "per-entry reading cannot pass a Dependabot 'opened' head, which always "
            f"carries a superseded CANCELLED duplicate. Got: {bullet}"
        )
        assert "superseded" in bullet and "still fails G2" in bullet, (
            "the superseded-run carve-out must stay stated and bounded: a CANCELLED "
            "entry left by a run a later run of the same name superseded is excused, "
            "and a name whose latest run is CANCELLED still fails G2. "
            f"Got: {bullet}"
        )

    def test_the_g3_set_still_resolves_the_fixture_names_and_both_detectors(
        self, repo_root: Path
    ) -> None:
        """The names the rule pins judge must still be G3 gating names."""
        gating = _gating_names(_read(repo_root, CONVENTIONS_DOCUMENT))

        assert gating, "docs/CONVENTIONS.md §10.1 must keep its G3 gating-name list"
        missing = [name for name in (*PR_CHECKS_GATING_NAMES, *DETECT_LAYOUT_GATING_NAMES)]
        absent = [name for name in missing if name not in gating]
        assert absent == [], (
            "the rule pins judge the names this list names, so each must stay in §10.1 "
            f"G3, both 'Detect project layout' jobs included; absent: {absent}"
        )

    def test_a_superseded_cancelled_run_does_not_gate_when_the_latest_run_passed(
        self,
    ) -> None:
        """Fixture A: a later SUCCESS covers the cancelled duplicate of the same name."""
        rollup = _measured_bot_rollup(latest="SUCCESS")

        failures = _g2_failures(rollup, PR_CHECKS_GATING_NAMES)

        assert failures == {}, (
            "the later run of each name is COMPLETED/SUCCESS on this measured "
            f"Dependabot head, so G2 must pass; got failures: {failures}"
        )
        assert _per_entry_failures(rollup, PR_CHECKS_GATING_NAMES) == sorted(
            PR_CHECKS_GATING_NAMES
        ), (
            "control: the retired per-entry reading must fail both names on this exact "
            "rollup, which is why a per-entry gate cannot judge a bot head"
        )

    def test_a_cancelled_latest_run_fails_even_when_an_earlier_run_passed(self) -> None:
        """Fixture B: the carve-out excuses only a superseded duplicate, never a latest cancel."""
        rollup = _measured_bot_rollup(latest="CANCELLED")

        failures = _g2_failures(rollup, PR_CHECKS_GATING_NAMES)

        assert sorted(failures) == sorted(PR_CHECKS_GATING_NAMES), (
            "a name whose latest run is COMPLETED/CANCELLED must fail G2 even when an "
            f"earlier run passed; got failures: {failures}"
        )
        assert set(failures.values()) == {"conclusion CANCELLED"}, (
            f"the failure must name the latest run's conclusion, got: {failures}"
        )

    def test_a_started_at_tie_takes_the_greater_check_run_id_when_it_passed(self) -> None:
        """Equal ``startedAt``: the greater id is the run that ran, so its SUCCESS wins."""
        gating = (PR_CHECKS_GATING_NAMES[0],)
        rollup = [
            _CheckRun(
                PR_CHECKS_WORKFLOW_NAME,
                LOCKFILE_JOB_NAME,
                "COMPLETED",
                "CANCELLED",
                EARLIER_RUN_STARTED_AT,
                LOCKFILE_CANCELLED_RUN_ID,
            ).rollup_entry(),
            _CheckRun(
                PR_CHECKS_WORKFLOW_NAME,
                LOCKFILE_JOB_NAME,
                "COMPLETED",
                "SUCCESS",
                EARLIER_RUN_STARTED_AT,
                LOCKFILE_SURVIVING_RUN_ID,
            ).rollup_entry(),
        ]

        failures = _g2_failures(rollup, gating)

        assert failures == {}, (
            "the greater check-run id is the run GitHub's required-check evaluation "
            f"sees, and it succeeded, so G2 must pass; got failures: {failures}"
        )

    def test_a_started_at_tie_fails_when_the_greater_check_run_id_was_cancelled(self) -> None:
        """Equal ``startedAt``: a cancelled run with the greater id is the latest run."""
        gating = (PR_CHECKS_GATING_NAMES[0],)
        rollup = [
            _CheckRun(
                PR_CHECKS_WORKFLOW_NAME,
                LOCKFILE_JOB_NAME,
                "COMPLETED",
                "SUCCESS",
                EARLIER_RUN_STARTED_AT,
                LOCKFILE_CANCELLED_RUN_ID,
            ).rollup_entry(),
            _CheckRun(
                PR_CHECKS_WORKFLOW_NAME,
                LOCKFILE_JOB_NAME,
                "COMPLETED",
                "CANCELLED",
                EARLIER_RUN_STARTED_AT,
                LOCKFILE_SURVIVING_RUN_ID,
            ).rollup_entry(),
        ]

        failures = _g2_failures(rollup, gating)

        assert failures == {gating[0]: "conclusion CANCELLED"}, (
            "a tie must never fall back to the earlier passing run: the greater id is "
            f"the latest run and it was cancelled; got failures: {failures}"
        )

    def test_a_red_detect_project_layout_is_not_masked_by_its_namesake(self) -> None:
        """Two workflows, one job name: the red one must fail on its qualified name."""
        rollup = [
            _CheckRun(
                "CI",
                "Detect project layout",
                "COMPLETED",
                "SUCCESS",
                DETECT_LAYOUT_STARTED_AT,
                142055944446,
            ).rollup_entry(),
            _CheckRun(
                "CodeQL",
                "Detect project layout",
                "COMPLETED",
                "FAILURE",
                DETECT_LAYOUT_STARTED_AT,
                142055943462,
            ).rollup_entry(),
        ]

        failures = _g2_failures(rollup, DETECT_LAYOUT_GATING_NAMES)

        assert failures == {"CodeQL / Detect project layout": "conclusion FAILURE"}, (
            "each 'Detect project layout' job is its own gating name, so the red CodeQL "
            f"one must fail while the green CI one passes; got failures: {failures}"
        )
        assert sorted(_bare_name_latest(rollup)) == ["Detect project layout"], (
            "control: grouping on the bare name collapses the pair to one run, which is "
            "how a red 'CodeQL / Detect project layout' printed as the green "
            "'CI / Detect project layout' — the reason G2 keys on the qualified name"
        )


# --- Mutation control helper -------------------------------------------------

#: Two jobs carrying the same job-level guard: the shape a later refactor of a
#: shared condition produces, and the anchor a first-match mutation would edit
#: in the wrong job.
_TWO_JOB_WORKFLOW = (
    "verify:\n"
    "  if: needs.project.outputs.dockerfile == 'true'\n"
    "build-image:\n"
    "  if: needs.project.outputs.dockerfile == 'true'\n"
)

#: The one job-level guard the CD build may keep (conventions §9). The sample
#: above repeats it verbatim, so the ambiguity there is a duplicate and not a
#: look-alike.
_SHARED_JOB_GUARD = "  if: needs.project.outputs.dockerfile == 'true'\n"

#: What a control substitutes when it needs the named job to never run.
_DISARMED_JOB_GUARD = "  if: ${{ false }}\n"


class TestWorkflowMutationHelper:
    """U19 — the mutation helper refuses an ambiguous anchor, not guesses (OP-153).

    Every negative control in this module replaces one fragment of a shipped
    workflow and then asserts on the code the predicate must report — or, for an
    acceptance calibration, on the code it must not. ``str.replace(old, new, 1)``
    edits the first match, so an anchor that occurs twice mutates an earlier job
    than the one the control names: the negative row then reports the wrong
    fault, and the calibration passes without the tested job ever changing. The
    helper must refuse ambiguity instead of guessing, and must say which of the
    two repairs — retarget the anchor, or make it the only copy — the control
    needs.
    """

    def test_a_fragment_that_occurs_once_is_replaced(self) -> None:
        """One occurrence: the replacement lands there and nowhere else."""
        text = "verify:\n  if: gate\nbuild-image:\n  if: other\n"

        mutated = _mutate_workflow(text, "  if: gate\n", _DISARMED_JOB_GUARD)

        assert mutated == "verify:\n  if: ${{ false }}\nbuild-image:\n  if: other\n", (
            "a unique anchor must be replaced in place and leave every other line "
            f"alone, got:\n{mutated}"
        )

    def test_a_fragment_that_occurs_twice_is_refused_as_ambiguous(self) -> None:
        """Two occurrences: the control fails, and not with the 'absent' diagnosis.

        A duplicated job-level guard is exactly what a later refactor of the
        Dockerfile gate produces. Replacing ``index 1`` would rewrite ``verify``
        and leave ``build-image`` untouched, so the control proves nothing about
        the job it names. The failure must name the occurrence count, which an
        absent-anchor failure cannot, so the two repairs stay distinguishable.

        ``_mutate_workflow`` lives in this pytest-rewritten module, so every
        ``AssertionError`` it raises carries pytest's exploded expression on a
        line of its own after the sentence (``assert 2 == 1`` plus its ``where``
        note). That suffix holds the occurrence count and already differs from
        the absent case, so a spec reading the raw exception text would pass on a
        helper whose own sentence names neither. Both readings stop at pytest's
        first rewritten line, so only the helper's own diagnosis is judged.

        The comparison then masks digits, because the count is not a diagnosis: a
        single sentence that reports ``occurrences`` for both failures ("occurs 0
        times, so replacing the first occurrence would mutate a different job than
        the one this control names") is the wrong repair for an absent anchor, and
        the two texts would differ by the number alone. Masking the digits makes
        that merged message the failure it is.
        """
        with pytest.raises(AssertionError) as ambiguous:
            _mutate_workflow(_TWO_JOB_WORKFLOW, _SHARED_JOB_GUARD, _DISARMED_JOB_GUARD)
        with pytest.raises(AssertionError) as absent:
            _mutate_workflow("verify:\n  if: other\n", _SHARED_JOB_GUARD, _DISARMED_JOB_GUARD)

        ambiguous_says = str(ambiguous.value).split("\nassert ")[0]
        absent_says = str(absent.value).split("\nassert ")[0]

        assert "2" in ambiguous_says, (
            "an ambiguous anchor must report how many times it occurs (2 here), so a "
            f"maintainer can tell 'duplicated' from 'missing', got: {ambiguous_says!r}"
        )
        assert re.sub(r"\d+", "#", ambiguous_says) != re.sub(r"\d+", "#", absent_says), (
            "a duplicated anchor and an absent anchor need different repairs, so the "
            "two failures must not read as one sentence with only the count changed; "
            f"both said {ambiguous_says!r}"
        )

    def test_a_fragment_that_is_absent_is_refused(self) -> None:
        """Zero occurrences: the control still fails loudly instead of passing."""
        with pytest.raises(AssertionError) as excinfo:
            _mutate_workflow("verify:\n  if: other\n", _SHARED_JOB_GUARD, _DISARMED_JOB_GUARD)

        assert "dockerfile == 'true'" in str(excinfo.value), (
            "a missing anchor must fail the control and name the fragment it could not "
            f"find, got: {str(excinfo.value)!r}"
        )


# --- Spec-label discipline (ADR-0008, conventions §3)

#: The label that must open a spec class docstring: the number, then an em dash.
_SPEC_LABEL_PREFIX = re.compile(r"^U([0-9]+) — ")

#: A label token anywhere in a docstring, which the module preamble must not carry.
#: The letter's case and the separator before the digits are free, because the
#: numbered list itself -- not its spelling -- is what ADR-0008 D1 removes. The
#: helper reports the canonical ``U<digits>``, so ``u15``/``U-15``/``U 15`` read as
#: the one token the rule refuses.
_SPEC_LABEL_TOKEN = re.compile(r"[Uu][\s\u2013\u2014-]*([0-9]+)")

#: The sentence a synthetic row inserts its probe line before, as the matrix measured.
_PREAMBLE_ANCHOR = "Every guard is hermetic:"

#: A preamble with the shipped shape, so a synthetic row never mutates the text the
#: real-tree spec reads: it inserts one line before the anchor sentence, exactly as the
#: measured matrix did, and the module under pin stays untouched.
_PREAMBLE_SAMPLE = """\
Guard specs for a module whose spec classes own their numbered labels.

Every guard is hermetic: it reads a file or runs a fixed command, never the network.
"""

#: The first label this module may use; the two lower numbers belong to ``test_settings.py``.
_FIRST_SPEC_LABEL = 3


def _own_module_tree(repo_root: Path) -> ast.Module:
    """Parse this spec module's own source, as the running suite loaded it.

    Args:
        repo_root: Repository root the running suite was loaded from.

    Returns:
        The parsed module, so every label is read from the source rather than from a
        hand-maintained copy of it.

    """
    return ast.parse((repo_root / __file__).read_text(encoding="utf-8"))


def _numbered_labels_in(text: str) -> list[str]:
    """Return every numbered spec label that appears anywhere in ``text``.

    Args:
        text: A module preamble, or any text a numbered list could hide in.

    Returns:
        The canonical ``U<digits>`` tokens in the order they appear, so the caller can
        name each offender. The shape around a token is not part of the rule: ``* U15 -
        …``, a bolded ``**U15**``, an en dash, a lowercase ``u15``, ``U-15``, ``U 15``, or
        a bare number that ends the line reintroduces the shared append anchor just as
        much as ``U15 — `` does.

    """
    return [f"U{match.group(1)}" for match in _SPEC_LABEL_TOKEN.finditer(text)]


def _preamble_with_line(preamble: str, line: str) -> str:
    """Return ``preamble`` with ``line`` inserted on its own line before the anchor.

    Args:
        preamble: The fixed sample preamble (``_PREAMBLE_SAMPLE``) that every labelled
            row passes; the calibration row reads this module's own docstring instead
            and never calls this helper.
        line: The single line a synthetic row inserts.

    Returns:
        The rewritten preamble, with the anchor sentence still in place so the text
        stays a realistic preamble.

    Raises:
        AssertionError: If the anchor sentence is missing, because then the row would
            silently stop inserting where the measured matrix inserts.

    """
    assert _PREAMBLE_ANCHOR in preamble, (
        f"the module preamble must keep the anchor sentence {_PREAMBLE_ANCHOR!r}, "
        "otherwise a synthetic row inserts somewhere the matrix never measured"
    )
    head, _, tail = preamble.partition(_PREAMBLE_ANCHOR)
    return f"{head}{line}\n{_PREAMBLE_ANCHOR}{tail}"


def _spec_class_nodes(repo_root: Path) -> list[ast.ClassDef]:
    """Return every top-level spec class of this module, in source order.

    Args:
        repo_root: Repository root the running suite was loaded from.

    Returns:
        The ``Test*`` class definitions, in the order the file declares them.

    """
    return [
        node
        for node in _own_module_tree(repo_root).body
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test")
    ]


def _declared_label(node: ast.ClassDef) -> int | None:
    """Return the label number a spec class declares, or ``None`` when it declares none.

    Args:
        node: The spec class definition.

    Returns:
        The number from the label that opens its docstring, or ``None``.

    """
    match = _SPEC_LABEL_PREFIX.match(ast.get_docstring(node) or "")
    return int(cast("str", match.group(1))) if match else None


def _label_owners(repo_root: Path) -> dict[int, list[str]]:
    """Group the spec classes by the label each declares.

    Args:
        repo_root: Repository root the running suite was loaded from.

    Returns:
        Every declared label mapped to the classes that declare it, so a shared number
        keeps every claimant. A class with no label is absent: that is the presence
        spec's failure, not this grouping's.

    """
    owners: dict[int, list[str]] = {}
    for node in _spec_class_nodes(repo_root):
        label = _declared_label(node)
        if label is not None:
            owners.setdefault(label, []).append(node.name)
    return owners


class TestSpecLabelDiscipline:
    """U20 — labels are class-owned, unique, contiguous and absent from the module preamble.

    ``ADR-0008`` and conventions §3 make every spec class own one label in its own
    docstring: the module list every card used to append to is gone, so two cards that
    add specs to different classes no longer share an append anchor. This class is a
    spec class like any other and declares its own label.

    The specs split their failures on purpose. A class that declares no label is the
    presence spec's, a number claimed twice is the uniqueness spec's, and a gap above
    the first usable number is the contiguity spec's. A duplicate therefore keeps the
    distinct label set — and so contiguity — unchanged, and deleting the highest label
    keeps contiguity unchanged too, so each break reddens only the spec that names it.
    """

    def test_every_spec_class_declares_a_u_label(self, repo_root: Path) -> None:
        """Every ``Test*`` class opens its docstring with its own label."""
        unlabelled = sorted(
            node.name for node in _spec_class_nodes(repo_root) if _declared_label(node) is None
        )

        assert unlabelled == [], (
            "a spec class must open its docstring with its own label, otherwise a card or a "
            f"PR body cannot cite it; these classes declare none: {unlabelled}"
        )

    def test_no_two_spec_classes_share_a_label(self, repo_root: Path) -> None:
        """One label names exactly one owning class."""
        shared = {
            f"U{label}": names
            for label, names in _label_owners(repo_root).items()
            if len(names) > 1
        }

        assert shared == {}, (
            "a label must name exactly one spec class, otherwise every citation is "
            f"ambiguous; these labels are claimed more than once: {shared}"
        )

    def test_the_module_docstring_carries_no_numbered_label(self, repo_root: Path) -> None:
        """The shared numbered list stays deleted, because it is the merge hotspot."""
        module_docstring = ast.get_docstring(_own_module_tree(repo_root)) or ""
        numbered = _numbered_labels_in(module_docstring)

        assert numbered == [], (
            "the module docstring must carry no numbered label — ownership lives in each "
            f"class docstring, because the shared list is the merge hotspot; found: {numbered}"
        )

    @pytest.mark.parametrize(
        ("probe_line", "expected"),
        [
            pytest.param("* U15 — probe bullet", ["U15"], id="bullet-em-dash"),
            pytest.param("U15 — probe sentence", ["U15"], id="no-bullet-sentence"),
            pytest.param("1. U15 — probe bullet", ["U15"], id="ordered-list-item"),
            pytest.param("## U15 — probe heading", ["U15"], id="markdown-heading"),
            pytest.param("* U15 —\tprobe", ["U15"], id="tab-after-the-dash"),
            pytest.param("* U15 —  probe", ["U15"], id="two-spaces-after-the-dash"),
            pytest.param("* U15 - probe bullet", ["U15"], id="hyphen-separator"),
            pytest.param("* **U15** — probe bullet", ["U15"], id="bold-label"),
            pytest.param("* U15 —", ["U15"], id="label-ends-the-line"),
            pytest.param("* U15 \N{EN DASH} probe bullet", ["U15"], id="en-dash-separator"),
            pytest.param("* u15 — probe bullet", ["U15"], id="lowercase-u"),
            pytest.param("* U-15 — probe bullet", ["U15"], id="hyphen-between-u-and-digits"),
            pytest.param("* U 15 — probe bullet", ["U15"], id="space-between-u-and-digits"),
            pytest.param(None, [], id="control-shipped-preamble"),
            pytest.param("* a sentence that names no label number", [], id="control-no-label"),
            pytest.param(
                "* a UTF-8 note and a us-east-1 region name",
                [],
                id="control-near-neighbour-words",
            ),
            pytest.param("* item 15 of the list", [], id="control-bare-digit"),
        ],
    )
    def test_a_preamble_reports_a_label_in_every_shape(
        self, repo_root: Path, probe_line: str | None, expected: list[str]
    ) -> None:
        """A ``U`` number is reported whatever the separator, the bolding or the position.

        The letter's case and the gap before the digits are not part of the rule either:
        ``u15``, ``U-15`` and ``U 15`` reintroduce the same shared append anchor, so a
        pattern that only tolerates ``U<digits>`` reads them as absent.

        ``None`` is the calibration row: it probes this module's own preamble, read from
        disk, which must report nothing. Every other row inserts its line into a fixed
        sample preamble with the shipped shape, so a probe of the module under pin
        reddens the real-tree spec and not this matrix. The ``control-`` rows hold the
        rule to the token: a sentence carrying a plain-word near neighbour (``UTF-8``,
        ``us-east-1``) or a bare number (``item 15``) is not a label, so widening the
        pattern until it matches arbitrary prose is not a way to pass the rows above.
        """
        if probe_line is None:
            preamble = ast.get_docstring(_own_module_tree(repo_root)) or ""
            subject = "the shipped module preamble must report no label"
        else:
            preamble = _preamble_with_line(_PREAMBLE_SAMPLE, probe_line)
            subject = f"inserting {probe_line!r} must report {expected}"

        reported = _numbered_labels_in(preamble)

        assert reported == expected, (
            "ADR-0008 D1 deletes the numbered list from the module preamble, so a label "
            "reintroduces the shared append anchor however it is spelled; "
            f"{subject}, got {reported}"
        )

    def test_the_labels_are_contiguous(self, repo_root: Path) -> None:
        """The labels are the unbroken run from the first usable number to the highest."""
        labels = sorted(_label_owners(repo_root))
        highest = max(labels, default=_FIRST_SPEC_LABEL - 1)
        expected = list(range(_FIRST_SPEC_LABEL, highest + 1))

        assert labels == expected, (
            "the spec labels must run from the first number this module may use, with no gap, "
            f"so the citation scheme stays readable; declared {labels}, expected {expected}"
        )


class TestShellCodeCommentTruncation:
    """U21 — a word-start comment ends ``_shell_code``'s line instead of blanking to width.

    ``_absorber_operator`` slices the original line at ``len(_shell_code(trailing))``
    because that length is where the comment starts, so a rewrite that blanked a
    comment to spaces of the same width would move the slice and change the verdict.
    Only a quoted span keeps the line's width, because it is one argument.

    The rows are characterization: they pass on the code they pin, so a future
    "same-width comment" change reddens them instead of passing silently.
    """

    def test_a_word_start_comment_ends_the_returned_line(self) -> None:
        """The comment and everything after it are dropped, not blanked."""
        returned = _shell_code("exit 0;#note")

        assert returned == "exit 0;", (
            "a ``#`` at a word start must end the returned line, so ``len(result)`` is where "
            f"the comment starts and a caller can slice the line there, got {returned!r}"
        )

    def test_a_quoted_span_is_blanked_to_spaces_of_the_same_width(self) -> None:
        """A quoted span is one argument, so the line keeps its width."""
        returned = _shell_code("echo '#x'")

        assert returned == "echo     ", (
            "a quoted span must be replaced by spaces of its own width, so the literal "
            "space at index 4 still sits before four blank positions, got "
            f"{returned!r}"
        )

    def test_a_comment_after_the_invocation_is_not_a_trailer(self) -> None:
        """The comment ends the statement the trailer test reads, so the arm stays clean."""
        command = "gitleaks git . --redact  # trailing note"
        absorbed = _absorber_operator(command)

        assert absorbed is None, (
            "the flags before a trailing comment are the whole statement, because "
            "``_shell_code`` stops at that comment; a same-width rewrite would make the "
            f"comment itself look like a later command, got {absorbed!r}"
        )


#: The heading that opens conventions §10.2; the next level-3 heading closes it.
_SECTION_10_2_HEADING_PREFIX = "### 10.2 "

#: The lead of the writer paragraph, which still sends every writer to its own tree.
_WRITER_PARAGRAPH_LEAD = "**One live writer per shared guard module.**"

#: The lead of the exception paragraph PR #154 added, as the document words it.
_EXCEPTION_PARAGRAPH_LEAD = (
    "**Exception — a serialized merge/review card reuses the writer's worktree.**"
)

#: The sentence that keeps a card that edits the file out of the carve-out.
_EXCEPTION_DISQUALIFIER = (
    "A merge/review card that edits the file **is** a writer and does not qualify."
)

#: The sentence that still serialises two cards writing the same guard module.
_WRITER_NEVER_SIBLINGS = "Two cards that write the file are never siblings"

#: The clause the writer paragraph ends on: every writer takes its own worktree.
_WRITER_PARAGRAPH_ENDING = "never a shared path."

#: The writer-only worktree clause §10.2 retired, in any dash spelling, so it stays out.
_RETIRED_WRITER_CLAUSE = re.compile(
    r", and each card uses its own worktree\s*[-\u2013\u2014]\s*never a shared path\."
)


def _section_10_2(text: str) -> str:
    """Return the body of conventions §10.2, from its heading to the next level-3 one.

    Args:
        text: ``docs/CONVENTIONS.md`` as written.

    Returns:
        The section's lines, still hand-wrapped; empty when the heading is missing, so a
        missing section and a drifted sentence read as different failures.

    """
    collected: list[str] = []
    collecting = False
    for line in text.splitlines():
        if line.startswith(_SECTION_10_2_HEADING_PREFIX):
            collecting = True
            continue
        if collecting and line.startswith("### "):
            break
        if collecting:
            collected.append(line)
    return "\n".join(collected)


def _prose_block(text: str) -> str:
    """Return ``text`` with its hand-wrapping collapsed to single spaces.

    The document is wrapped near 80 columns, so a raw multi-line pin reddens on an
    innocent re-flow; collapsing keeps the pin on the words that are the contract.

    Args:
        text: A slice of the document.

    Returns:
        The slice as one line, with every run of whitespace reduced to one space.

    """
    return " ".join(text.split())


def _normalised_paragraph(text: str, lead: str) -> str:
    """Return the paragraph that opens with ``lead``, collapsed to a single line.

    Args:
        text: A slice of the document.
        lead: The exact opening of the wanted paragraph.

    Returns:
        The paragraph's collapsed text; empty when no line opens with ``lead``, so a
        deleted lead reads as the whole paragraph being gone.

    """
    collected: list[str] = []
    collecting = False
    for line in text.splitlines():
        if not collecting:
            collecting = line.strip().startswith(lead)
            if collecting:
                collected.append(line)
            continue
        if not line.strip():
            break
        collected.append(line)
    return _prose_block("\n".join(collected))


def _paragraph_10_2(repo_root: Path, lead: str) -> str:
    """Return one paragraph of conventions §10.2, collapsed to a single line.

    Args:
        repo_root: Repository root.
        lead: The exact opening of the wanted paragraph.

    Returns:
        The paragraph as written, with its hand-wrapping collapsed.

    """
    return _normalised_paragraph(_section_10_2(_read(repo_root, CONVENTIONS_DOCUMENT)), lead)


class TestSerializedWorktreeException:
    """U22 — §10.2 keeps the serialized-worktree exception and its three conditions.

    PR #154 (squash ``aeebdda``) let a serialized merge/review card reuse the writer's
    worktree, because git refuses to check one branch out in two worktrees and the merge
    must land the tree the writer pushed. It is a narrow carve-out from the writer rule,
    and the writer paragraph keeps its own-worktree clause for every other card.

    Nothing pinned that prose. §10.1 G3 reads this document through ``_gating_names``
    only, so dropping one of the three conditions, the disqualifier or the lead left
    every guard green. Each sentence is asserted on its own here, inside the paragraph
    that must carry it, so a partial deletion reddens the sentence it removed.

    The comparison is whitespace-normalised on purpose: the document is hand-wrapped near
    80 columns, so a raw multi-line pin would redden on a re-flow that keeps the rule.
    The retired writer-only clause is pinned as absent, so restoring it fails even though
    the writer paragraph still ends on the same three words.

    """

    def test_the_exception_lead_opens_its_own_paragraph(self, repo_root: Path) -> None:
        """§10.2 still carries the exception under its own paragraph lead."""
        section = _prose_block(_section_10_2(_read(repo_root, CONVENTIONS_DOCUMENT)))

        assert _EXCEPTION_PARAGRAPH_LEAD in section, (
            "docs/CONVENTIONS.md §10.2 must keep the serialized-worktree exception PR #154 "
            "added, because git cannot check one branch out in two worktrees and a merge "
            f"must land the pushed tree; expected {_EXCEPTION_PARAGRAPH_LEAD!r} as a "
            f"paragraph lead. §10.2 as written: {section}"
        )

    def test_the_exception_requires_the_parents_edge(self, repo_root: Path) -> None:
        """The first condition is the board edge from the merge card to the writer."""
        paragraph = _paragraph_10_2(repo_root, _EXCEPTION_PARAGRAPH_LEAD)

        assert "`parents=[<the writer>]`" in paragraph, (
            "the exception holds only with all three conditions, and the first is the board "
            "edge `parents=[<the writer>]`; without it any card may take a writer's "
            f"worktree. The §10.2 exception paragraph as written: {paragraph!r}"
        )

    def test_the_exception_requires_the_writers_branch_at_the_reported_head(
        self, repo_root: Path
    ) -> None:
        """The second condition is the writer's own branch, at the head it reported."""
        paragraph = _paragraph_10_2(repo_root, _EXCEPTION_PARAGRAPH_LEAD)

        assert "the same branch, at the head the writer reported" in paragraph, (
            "the second of the three conditions is the writer's own branch, at the head the "
            "writer reported; a card on another branch, or on a moved head, must stop "
            f"instead. The §10.2 exception paragraph as written: {paragraph!r}"
        )

    def test_the_exception_requires_the_entry_check(self, repo_root: Path) -> None:
        """The third condition is the clean-tree and equal-head entry check."""
        paragraph = _paragraph_10_2(repo_root, _EXCEPTION_PARAGRAPH_LEAD)

        assert "`git status --porcelain` empty and `HEAD` equal to that head" in paragraph, (
            "the third of the three conditions is the entry check — `git status --porcelain` "
            "empty and `HEAD` equal to the head the writer reported, else the card stops and "
            "reports; deleting it lets a card merge a tree it never verified. The §10.2 "
            f"exception paragraph as written: {paragraph!r}"
        )

    def test_the_exception_disqualifies_a_card_that_edits_the_file(self, repo_root: Path) -> None:
        """A merge/review card that edits the file is a writer, so it does not qualify."""
        paragraph = _paragraph_10_2(repo_root, _EXCEPTION_PARAGRAPH_LEAD)

        assert _EXCEPTION_DISQUALIFIER in paragraph, (
            "the exception must keep its disqualifier: a card that edits "
            "tests/unit/test_repo_standards.py is a writer, so it takes its own worktree and "
            f"gets no carve-out. The §10.2 exception paragraph as written: {paragraph!r}"
        )

    def test_the_writer_paragraph_keeps_the_never_siblings_sentence(self, repo_root: Path) -> None:
        """The one-live-writer paragraph still serialises two cards on the same file."""
        paragraph = _paragraph_10_2(repo_root, _WRITER_PARAGRAPH_LEAD)

        assert _WRITER_NEVER_SIBLINGS in paragraph, (
            "the writer paragraph must still say two cards that write the file are never "
            "siblings, otherwise the exception has no serialisation to narrow (ADR-0008); "
            f"the §10.2 writer paragraph as written: {paragraph!r}"
        )

    def test_the_writer_paragraph_ends_at_a_shared_path(self, repo_root: Path) -> None:
        """The writer paragraph still closes on the own-worktree rule."""
        paragraph = _paragraph_10_2(repo_root, _WRITER_PARAGRAPH_LEAD)

        assert paragraph.endswith(_WRITER_PARAGRAPH_ENDING), (
            "the writer paragraph must still end on its own-worktree rule, "
            f"{_WRITER_PARAGRAPH_ENDING!r}, for every card that writes the file; a writer "
            f"takes its own worktree and never a shared path. Got: {paragraph!r}"
        )

    def test_the_retired_writer_only_worktree_clause_is_absent(self, repo_root: Path) -> None:
        """The writer-only clause PR #154 retired must not return in any dash spelling."""
        section = _prose_block(_section_10_2(_read(repo_root, CONVENTIONS_DOCUMENT)))

        assert _RETIRED_WRITER_CLAUSE.search(section) is None, (
            "§10.2 retired the writer-only clause `, and each card uses its own worktree "
            "— never a shared path.` because git refuses one branch in two worktrees; the "
            "writer paragraph now names each writer's own worktree and the exception carves "
            f"out a serialized merge/review card only. §10.2 as written: {section}"
        )


# --- PR-close notifier (PR #162) ----------------------------------------------

#: The workflow that posts one Discord embed when a pull request closes.
PR_NOTIFIER_WORKFLOW = f"{WORKFLOWS_DIRECTORY}/pr-closure-notifier.yml"

#: The one step that builds the embed and calls the webhook.
PR_NOTIFIER_STEP_NAME = "Send Discord notification"

#: The repository secret the step consumes. It is read through the step's ``env:``
#: map and never inlined, so the URL itself never appears in the workflow text.
PR_NOTIFIER_WEBHOOK_VARIABLE = "DISCORD_WEBHOOK_URL"

#: The step-level value that reads the repository secret.
PR_NOTIFIER_WEBHOOK_EXPRESSION = f"${{{{ secrets.{PR_NOTIFIER_WEBHOOK_VARIABLE} }}}}"

#: The only pull-request action the notifier may trigger on.
PR_NOTIFIER_CLOSE_TYPE = "closed"

#: The workflow annotation a skipped post must emit.
PR_NOTIFIER_NOTICE = "::notice::"

#: The only scopes the workflow may hold: it reads the repository and nothing else.
PR_NOTIFIER_PERMISSIONS = {"contents": "read"}

#: The job's own bound. The job-level ``timeout-minutes`` caps the step but not a
#: stalled connection inside it, so the invocation carries a bound of its own.
#: curl accepts both ``--max-time 10`` and ``--max-time=10``, so both are read.
_CURL_TIMEOUT = re.compile(r"--(?:max-time|connect-timeout)(?:=|\s+)\S+")

#: The emptiness test an unconfigured-secret guard must run before the call:
#: ``[ -z "$DISCORD_WEBHOOK_URL" ]``, ``[[ -z "${DISCORD_WEBHOOK_URL:-}" ]]``,
#: ``test -z "$DISCORD_WEBHOOK_URL"`` or ``[ "$DISCORD_WEBHOOK_URL" = "" ]``.
_SECRET_EMPTY_TEST = re.compile(
    r"(?:\[\[?|\btest)\s+-z\s+\"?\s*\$\{?DISCORD_WEBHOOK_URL(?::-)?\}?"
    r"|\[\[?\s+\"?\s*\$\{?DISCORD_WEBHOOK_URL(?::-)?\}?\"?\s*=\s*(?:\"\"|'')"
)

#: The pull-request context the step reads, so a replay exercises the shipped body
#: and not an empty environment. A test overrides only the secret it judges.
_PR_NOTIFIER_ENVIRONMENT = {
    "MERGED": "true",
    "PR_TITLE": "Pin the PR-close notifier",
    "PR_URL": "https://github.com/yahodu/openpic-worker/pull/1",
    "PR_NUMBER": "1",
    "PR_AUTHOR": "writer",
    "PR_AUTHOR_AVATAR": "https://avatars.example/1.png",
    "MERGED_BY": "reviewer",
    "CLOSED_AT": "2026-12-01T00:00:00Z",
    "HEAD_REF": "ci/pr-closure-notifier-pins",
    "BASE_REF": "main",
    "REPO": "yahodu/openpic-worker",
}

#: How long a replayed step body may run before the pin calls it hung.
_PR_NOTIFIER_TIMEOUT_SECONDS = 30

#: A bounded invocation in curl's ``=`` spelling, shaped like the shipped call.
#: This is a reference body, not a read of the workflow: a row that converted the
#: *shipped* bound would fail whenever that bound is mutated, so it would own the
#: bound's presence as well as its spelling and could no longer report one
#: property. The shipped call is the real-tree pin's case, not this one's.
_REFERENCE_CURL_BOUND = (
    "curl -sS --fail --connect-timeout=5 --max-time=10 "
    '-H "Content-Type: application/json" -d "$PAYLOAD" "$DISCORD_WEBHOOK_URL"'
)

#: The trigger is one event with one action filter, and nothing else.
_PIN_PR_TRIGGER = "pr-notifier-trigger"
#: The document-root permission map is not exactly ``contents: read``.
_PIN_PR_PERMISSIONS = "pr-notifier-permissions"
#: A job or step declares a scope the workflow must not hold.
_PIN_PR_PERMISSIONS_WIDENED = "pr-notifier-permissions-widened"
#: A ``run:`` body interpolates a ``${{ … }}`` expression instead of an env value.
_PIN_PR_RUN_EXPRESSION = "pr-notifier-run-expression"
#: The job has no positive ``timeout-minutes`` bound.
_PIN_PR_TIMEOUT_MISSING = "pr-notifier-timeout-missing"
#: The webhook secret is not one step-level ``${{ secrets.… }}`` value.
_PIN_PR_WEBHOOK_NOT_STEP_LEVEL = "pr-notifier-secret-not-step-level"
#: No step carries the posting step's name.
_PIN_PR_STEP_MISSING = "pr-notifier-step-missing"
#: Nothing tests the secret for emptiness before the call.
_PIN_PR_GUARD_MISSING = "pr-notifier-guard-missing"
#: Nothing announces the missing secret before the call.
_PIN_PR_NOTICE_MISSING = "pr-notifier-notice-missing"
#: The empty-secret branch does not exit 0 before the call.
_PIN_PR_EXIT_ZERO_MISSING = "pr-notifier-exit-zero-missing"
#: The step never calls curl at all.
_PIN_PR_CURL_MISSING = "pr-notifier-curl-missing"
#: The webhook call carries no connect or overall timeout.
_PIN_PR_CURL_UNBOUNDED = "pr-notifier-curl-unbounded"
#: A shipped workflow is absent from the CI/CD document's file table.
_PIN_DOC_WORKFLOW_UNLISTED = "ci-cd-workflow-unlisted"
#: The CI/CD document's spelled workflow count no longer matches the directory.
_PIN_DOC_WORKFLOW_COUNT = "ci-cd-workflow-count"

#: The counts the CI/CD document's count sentence may spell, as the words it uses.
_DOCUMENTED_WORKFLOW_COUNTS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

#: The sentence that carries the spelled count: ``Six workflows, one job each per
#: concern.`` The document's own wording is kept, so a reworded sentence is
#: reported rather than read as no count at all.
_CI_CD_WORKFLOW_COUNT_SENTENCE = re.compile(
    r"\b(?P<word>[A-Za-z]+)\s+workflows?,\s+one job each per concern\."
)

#: A reference CI/CD document shaped like the shipped one: the count sentence and a
#: one-row file table. The count controls mutate this, not the shipped document, so
#: one drift in the real document reddens the real-tree pin alone instead of every
#: row that would first have to find the sentence it wants to move.
_REFERENCE_CI_CD_DOCUMENT = (
    "# CI/CD\n\n"
    "Six workflows, one job each per concern.\n\n"
    "| Workflow | Trigger | Blocks merge | Purpose |\n"
    "| -------- | ------- | ------------ | ------- |\n"
    "| `ci.yml` | PR | yes | lint and test |\n"
)

#: The six file names the reference document's sentence counts.
_REFERENCE_WORKFLOW_FILES = (
    "cd.yml",
    "ci.yml",
    "codeql.yml",
    "pr-checks.yml",
    "pr-closure-notifier.yml",
    "security.yml",
)


def _workflow_event_types(text: str) -> frozenset[str]:
    """Return the ``types:`` filter a workflow's ``pull_request`` trigger carries.

    ``_workflow_events`` reads only the event keys, so it cannot see the action
    filter one level below them: a notifier that fires on every pull-request
    action reads as the same one-event trigger. Both the flow form
    (``types: [closed]``) and the block list are read, and the value names are
    returned exactly as written.

    Args:
        text: Workflow YAML as written.

    Returns:
        The action names, empty when the ``pull_request`` trigger filters none.

    """
    inside_on = False
    event_indent: int | None = None
    event: str | None = None
    list_indent: int | None = None
    values: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            inside_on = stripped == "on:"
            event_indent = None
            event = None
            list_indent = None
            continue
        if not inside_on:
            continue
        if list_indent is not None and indent > list_indent:
            if stripped.startswith("- "):
                values.append(stripped[2:].strip().strip("\"'"))
            continue
        match = _WORKFLOW_KEY.match(stripped)
        if match is None:
            continue
        key = str(match.group("key"))
        if event_indent is None:
            event_indent = indent
        if indent == event_indent:
            event = key
            list_indent = None
            continue
        if event != "pull_request" or key != "types":
            continue
        inline = _strip_inline_comment(match.group("value")).strip()
        if inline:
            return frozenset(re.findall(r"[A-Za-z_][A-Za-z0-9_-]*", inline))
        list_indent = indent
    return frozenset(values)


def _workflow_permissions(text: str) -> dict[str, str]:
    """Return the document-root ``permissions:`` map of a workflow file.

    Args:
        text: Workflow YAML as written.

    Returns:
        The scope-to-access mapping; empty when the file declares none.

    """
    permissions: dict[str, str] = {}
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(line) - len(line.lstrip()) == 0:
            inside = stripped == "permissions:"
            continue
        if not inside:
            continue
        match = _WORKFLOW_KEY.match(stripped)
        if match is None:
            continue
        permissions[str(match.group("key"))] = _unquote_scalar(
            _strip_inline_comment(match.group("value")).strip()
        )
    return permissions


def _nested_permission_entries(text: str) -> list[str]:
    """Return every scope a job- or step-level ``permissions:`` block declares.

    A nested block replaces the document-root map for that job or step, so it is
    the only place a workflow can hold a scope the root does not grant.

    Args:
        text: Workflow YAML as written.

    Returns:
        One ``scope: access`` entry per declared nested scope, in file order.

    """
    entries: list[str] = []
    collecting: int | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if collecting is not None:
            if indent > collecting:
                match = _WORKFLOW_KEY.match(stripped)
                if match is not None:
                    value = _unquote_scalar(_strip_inline_comment(match.group("value")).strip())
                    entries.append(f"{match.group('key')}: {value}")
                continue
            collecting = None
        if indent > 0 and stripped == "permissions:":
            collecting = indent
    return entries


def _curl_lines(run: str) -> list[str]:
    """Return the logical lines that invoke ``curl``.

    The join is ``_logical_command_lines``, the module's one reader for what a
    logical line is: a bound written on a continuation belongs to the invocation
    here exactly as it does in the other pin families, and an even run of trailing
    backslashes ends the line instead of swallowing the next one.

    Args:
        run: The step's ``run:`` body as written.

    Returns:
        Each logical line whose command is ``curl``, in file order.

    """
    return [line for line in _logical_command_lines(run) if line.startswith("curl ")]


def _pr_notifier_step(text: str) -> tuple[list[str], _WorkflowStep] | None:
    """Return the job block and the step that posts the Discord embed.

    The step is found by the name the contract gives it, so renaming the job or
    its id does not move the pin onto a line the contract never named.

    Args:
        text: Workflow YAML as written.

    Returns:
        The owning job's raw lines and the parsed step, or ``None`` when no step
        carries that name.

    """
    for block in _workflow_job_blocks(text).values():
        steps = _workflow_steps(block)
        if steps is None:
            continue
        for step in steps:
            if step.name == PR_NOTIFIER_STEP_NAME:
                return block, step
    return None


def _require_pr_notifier_step(text: str) -> tuple[list[str], _WorkflowStep]:
    """Return the posting step, failing loudly when the workflow has none.

    Args:
        text: Workflow YAML as written.

    Returns:
        The owning job's raw lines and the parsed step.

    """
    resolved = _pr_notifier_step(text)
    assert resolved is not None, (
        f"{PR_NOTIFIER_WORKFLOW} must declare a '{PR_NOTIFIER_STEP_NAME}' step: the "
        "workflow exists to post one embed when a pull request closes"
    )
    return resolved


def _unconfigured_secret_violations(run: str) -> dict[str, str]:
    """Report a step body that hands an empty webhook URL straight to ``curl``.

    The contract is: test the secret for emptiness before the call, emit a
    ``::notice::`` naming the missing secret, and leave with status 0 instead of
    calling ``curl``. Run 46614993997 measured the shipped behaviour — ``curl:
    option : blank argument where content is expected``, exit 2 — so an
    unprovisioned secret reddens one check on every PR close.

    Args:
        run: The posting step's ``run:`` body as written.

    Returns:
        Violation code to detail; empty when the guard is in place.

    """
    invocations = _curl_lines(run)
    if not invocations:
        return {
            _PIN_PR_CURL_MISSING: (
                f"the '{PR_NOTIFIER_STEP_NAME}' step must call curl to post the embed; "
                "no logical line of its run body invokes it"
            )
        }
    commands = _logical_command_lines(run)
    before = commands[: commands.index(invocations[0])]
    violations: dict[str, str] = {}
    if not any(_SECRET_EMPTY_TEST.search(line) for line in before):
        violations[_PIN_PR_GUARD_MISSING] = (
            f"the step must test {PR_NOTIFIER_WEBHOOK_VARIABLE} for emptiness before it "
            "calls curl, otherwise an unconfigured secret reaches curl as an empty URL and "
            "the step "
            "fails after the pull request has already closed (run 46614993997: 'curl: "
            f"option : blank argument where content is expected', exit 2); body:\n{run}"
        )
    if not any(
        PR_NOTIFIER_NOTICE in line and PR_NOTIFIER_WEBHOOK_VARIABLE in line for line in before
    ):
        violations[_PIN_PR_NOTICE_MISSING] = (
            f"the step must emit a '{PR_NOTIFIER_NOTICE}' annotation naming "
            f"{PR_NOTIFIER_WEBHOOK_VARIABLE} before it calls curl, so a skipped post is visible in "
            f"the run summary instead of silent; body:\n{run}"
        )
    if not any(re.search(r"\bexit\s+0\b", line) for line in before):
        violations[_PIN_PR_EXIT_ZERO_MISSING] = (
            "the unconfigured-secret branch must leave with status 0 before the call, "
            "because a missing webhook is a configuration gap and must not redden the "
            f"close of an unrelated pull request; body:\n{run}"
        )
    return violations


def _curl_bound_violations(run: str) -> dict[str, str]:
    """Report a webhook call that carries no connect or overall timeout.

    Args:
        run: The posting step's ``run:`` body as written.

    Returns:
        Violation code to detail; empty when the call is bounded.

    """
    invocations = _curl_lines(run)
    if not invocations:
        return {
            _PIN_PR_CURL_MISSING: (
                f"the '{PR_NOTIFIER_STEP_NAME}' step must call curl to post the embed; "
                "no logical line of its run body invokes it"
            )
        }
    if any(_CURL_TIMEOUT.search(line) for line in invocations):
        return {}
    return {
        _PIN_PR_CURL_UNBOUNDED: (
            "the webhook call must carry '--max-time' and/or '--connect-timeout', "
            "otherwise the only bound is the job's timeout-minutes and a stalled "
            f"connection holds the runner for the whole job budget; invocations: {invocations}"
        )
    }


def _pr_closure_notifier_violations(text: str) -> dict[str, str]:
    """Report every way a workflow breaks the PR-close notifier contract.

    The contract is the shipped workflow plus the two findings routed to this
    card: the notifier runs on ``pull_request: [closed]`` only, holds read-only
    permissions, passes every context through the step ``env:`` map, keeps a job
    timeout, reads the webhook secret at step level, stays quiet with status 0
    when the secret is unconfigured, and bounds its own call.

    Args:
        text: Workflow YAML as written, so a synthetic or mutated copy can be
            checked too.

    Returns:
        Violation code to detail; empty when every pin holds.

    """
    violations: dict[str, str] = {}
    events = _workflow_events(text)
    types = _workflow_event_types(text)
    if events != frozenset({"pull_request"}) or types != frozenset({PR_NOTIFIER_CLOSE_TYPE}):
        violations[_PIN_PR_TRIGGER] = (
            "the notifier must run on 'pull_request' with 'types: [closed]' and on no "
            f"other event or action, got events={sorted(events)} types={sorted(types)}: a "
            "wider trigger posts for heads that never closed, and the workflow carries no "
            "checkout that an untrusted head could reach"
        )
    permissions = _workflow_permissions(text)
    if permissions != PR_NOTIFIER_PERMISSIONS:
        violations[_PIN_PR_PERMISSIONS] = (
            "the document-root permissions must be exactly "
            f"{PR_NOTIFIER_PERMISSIONS}, got {permissions}"
        )
    widened = [entry for entry in _nested_permission_entries(text) if entry != "contents: read"]
    if widened:
        violations[_PIN_PR_PERMISSIONS_WIDENED] = (
            "no job or step may declare a scope the workflow must not hold, because the "
            f"job only posts an embed; job/step scopes: {widened}"
        )
    for command in _workflow_commands(text):
        if "${{" in command:
            violations[_PIN_PR_RUN_EXPRESSION] = (
                "no '${{ … }}' expression may appear in a run: body: every context is "
                "passed through the step env: map, so the shell never interpolates an "
                f"unquoted value; offending body:\n{command}"
            )
            break
    resolved = _pr_notifier_step(text)
    if resolved is None:
        violations[_PIN_PR_STEP_MISSING] = (
            f"the workflow must keep a step named '{PR_NOTIFIER_STEP_NAME}': it is the one "
            "step that posts the embed"
        )
        return violations
    block, step = resolved
    timeout = _job_scalar(block, "timeout-minutes")
    if timeout is None or not timeout.isdigit() or int(timeout) <= 0:
        violations[_PIN_PR_TIMEOUT_MISSING] = (
            "the job must keep a positive 'timeout-minutes' bound, otherwise a stalled "
            f"step holds a runner for the default six hours; got {timeout!r}"
        )
    secret = step.environment.get(PR_NOTIFIER_WEBHOOK_VARIABLE)
    if secret != PR_NOTIFIER_WEBHOOK_EXPRESSION:
        violations[_PIN_PR_WEBHOOK_NOT_STEP_LEVEL] = (
            f"the step's env: map must pass {PR_NOTIFIER_WEBHOOK_VARIABLE} as "
            f"{PR_NOTIFIER_WEBHOOK_EXPRESSION!r}, never as an inline or job-level value, "
            f"got {secret!r}"
        )
    violations.update(_unconfigured_secret_violations(step.run))
    violations.update(_curl_bound_violations(step.run))
    return violations


def _documented_workflow_names(document: str) -> set[str]:
    """Return the workflow file names the CI/CD document's file table lists.

    Only the table is read: the document also names a workflow in prose, and a
    prose mention is not a row. The table is the census the count sentence above
    it describes, so a row is what makes a workflow documented.

    Args:
        document: The ``.github/CI-CD.md`` text as written.

    Returns:
        The backticked file names in the table's first column; empty when the
        document carries no table.

    """
    names: set[str] = set()
    lines = document.splitlines()
    start = next(
        (index for index, line in enumerate(lines) if line.strip().startswith("| Workflow")),
        None,
    )
    if start is None:
        return names
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        first_cell = stripped.split("|")[1]
        match = re.search(r"`([^`]+)`", first_cell)
        if match is not None:
            names.add(match.group(1))
    return names


def _ci_cd_workflow_table_violations(
    document: str, workflow_files: Collection[str]
) -> dict[str, str]:
    """Report each shipped workflow the CI/CD document's file table omits.

    The table is the document's only census of the workflows it describes, and the
    sentence above it counts them. A seventh workflow that lands without a row
    leaves both wrong with no failure, so the list is checked against the
    directory itself.

    Args:
        document: The ``.github/CI-CD.md`` text as written.
        workflow_files: The file names the workflows directory holds.

    Returns:
        Violation code to detail; empty when every file is listed.

    """
    documented = _documented_workflow_names(document)
    missing = sorted(name for name in workflow_files if name not in documented)
    if not missing:
        return {}
    return {
        _PIN_DOC_WORKFLOW_UNLISTED: (
            f"{CI_CD_DOCUMENT}'s workflow table must list every file under "
            f"{WORKFLOWS_DIRECTORY} by name, or its own count drifts silently when a "
            f"workflow lands; unlisted: {', '.join(missing)} (table lists "
            f"{sorted(documented)})"
        )
    }


def _ci_cd_workflow_count_violations(
    document: str, workflow_files: Collection[str]
) -> dict[str, str]:
    """Report a spelled workflow count that no longer matches the directory.

    The table is checked file by file, so a workflow that lands *with* its row —
    or leaves *with* its row — moves the directory and the table together and
    leaves the sentence above them as the only stale text nobody reads. The count
    is spelled as a word (``Six``), which is how the document writes it.

    Args:
        document: The ``.github/CI-CD.md`` text as written.
        workflow_files: The file names the workflows directory holds.

    Returns:
        Violation code to detail; empty when the sentence's count is the measured
        number.

    """
    shipped = len(workflow_files)
    listed = sorted(workflow_files)
    match = _CI_CD_WORKFLOW_COUNT_SENTENCE.search(document)
    if match is None:
        return {
            _PIN_DOC_WORKFLOW_COUNT: (
                f"{CI_CD_DOCUMENT} must state its workflow count in a sentence such as "
                "'Six workflows, one job each per concern.', because a workflow that lands "
                "with its table row (or leaves with it) is otherwise invisible: "
                f"{WORKFLOWS_DIRECTORY} holds {shipped} file(s) {listed} and no such "
                "sentence was found"
            )
        }
    word = str(match.group("word"))
    stated = _DOCUMENTED_WORKFLOW_COUNTS.get(word.lower())
    if stated is None:
        return {
            _PIN_DOC_WORKFLOW_COUNT: (
                f"{CI_CD_DOCUMENT} states {word!r} workflows, which this pin cannot read as "
                "a count; spell it one to ten so the sentence stays checkable against "
                f"{WORKFLOWS_DIRECTORY}, which holds {shipped} file(s) {listed}"
            )
        }
    if stated != shipped:
        return {
            _PIN_DOC_WORKFLOW_COUNT: (
                f"{CI_CD_DOCUMENT} says {word!r} workflows, which is {stated}, but "
                f"{WORKFLOWS_DIRECTORY} holds {shipped} file(s) {listed}: the sentence "
                "above the table is the count a reader trusts, so it must move with the "
                "directory even when the table row moves with it"
            )
        }
    return {}


def _write_curl_stub(directory: Path) -> None:
    """Write a fake ``curl`` that records its arguments instead of posting.

    Args:
        directory: Directory to place the executable in, prepended to ``PATH``.

    """
    stub = directory / "curl"
    stub.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "${CURL_LOG:?}"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)


def _run_pr_notifier_step(
    step: _WorkflowStep,
    tmp_path: Path,
    environment: Mapping[str, str],
) -> tuple[subprocess.CompletedProcess[str], str]:
    """Execute a step's body under bash with a stub ``curl`` on ``PATH``.

    The body is the shipped one, so the replay measures the behaviour the runner
    would give it; only ``curl`` is replaced, because the pin never reaches the
    network.

    Args:
        step: The parsed posting step.
        tmp_path: Directory for the stub and its argument log.
        environment: Variables the step reads, layered over the pull-request
            context in ``_PR_NOTIFIER_ENVIRONMENT``.

    Returns:
        The completed process, and the stub's recorded arguments — empty when the
        body never invoked ``curl``.

    """
    binary_directory = tmp_path / "bin"
    binary_directory.mkdir()
    _write_curl_stub(binary_directory)
    curl_log = tmp_path / "curl.log"
    bash = shutil.which("bash")
    assert bash is not None, "bash must be installed to replay the notifier step"
    run_environment = dict(os.environ)
    run_environment.update(_PR_NOTIFIER_ENVIRONMENT)
    run_environment.update(environment)
    run_environment["PATH"] = os.pathsep.join(
        (str(binary_directory), run_environment.get("PATH", ""))
    )
    run_environment["CURL_LOG"] = str(curl_log)
    result = subprocess.run(
        [bash, "-c", step.run],
        env=run_environment,
        capture_output=True,
        text=True,
        timeout=_PR_NOTIFIER_TIMEOUT_SECONDS,
        check=False,
    )
    recorded = curl_log.read_text(encoding="utf-8") if curl_log.is_file() else ""
    return result, recorded


class TestPrClosureNotifierWorkflow:
    """U23 — the PR-close notifier posts one embed, and stays quiet when unconfigured.

    PR #162 shipped ``.github/workflows/pr-closure-notifier.yml`` as a port of the
    web app's notifier and pinned nothing: every other shipped workflow has a spec
    class here, this one had none. Its close run then failed — the repository
    secret ``DISCORD_WEBHOOK_URL`` is unprovisioned, so the body handed ``curl``
    an empty URL and the step exited 2 with ``curl: option : blank argument where
    content is expected``.

    The first group pins the shape the port must keep (trigger, permissions, env
    indirection, job timeout, step-level secret, a complete CI/CD table) and reads
    the shipped file. The second group pins the two findings from PR #162's own
    close, and those specs are the RED half of this card: the step must guard an
    empty secret with a ``::notice::`` and exit 0 without calling curl, and the
    call must carry its own timeout. Each violation code has a negative control
    that feeds a mutated copy of the text, so the reader cannot pass by returning
    nothing.

    A third group pins the count sentence above the CI/CD table: a workflow that
    lands with its row, or leaves with it, moves the directory and the table
    together and leaves the spelled count as the only stale text.

    """

    def test_the_trigger_is_pull_request_closed_and_nothing_else(self, repo_root: Path) -> None:
        """One event, one action filter: ``pull_request`` with ``types: [closed]``."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_TRIGGER)

    def test_a_second_trigger_event_is_reported(self, repo_root: Path) -> None:
        """An added ``push:`` trigger must be refused, not read as the same one event."""
        text = _mutate_workflow(
            _read(repo_root, PR_NOTIFIER_WORKFLOW),
            "    types: [closed]\n",
            "    types: [closed]\n  push:\n",
        )

        violations = _pr_closure_notifier_violations(text)

        assert _PIN_PR_TRIGGER in violations, (
            f"a workflow that also fires on push must report {_PIN_PR_TRIGGER}, got: {violations}"
        )

    @pytest.mark.parametrize(
        "types",
        ["[opened]", "[opened, synchronize, reopened]", "[closed, reopened]"],
    )
    def test_a_wider_action_filter_is_reported(self, repo_root: Path, types: str) -> None:
        """``_workflow_events`` cannot see ``types:``, so the filter is pinned on its own."""
        text = _mutate_workflow(
            _read(repo_root, PR_NOTIFIER_WORKFLOW), "    types: [closed]\n", f"    types: {types}\n"
        )

        violations = _pr_closure_notifier_violations(text)

        assert _PIN_PR_TRIGGER in violations, (
            f"types: {types} must report {_PIN_PR_TRIGGER}: only the close action may "
            f"post the embed, got: {violations}"
        )

    def test_the_permissions_are_contents_read_only(self, repo_root: Path) -> None:
        """The document-root map is exactly ``contents: read``."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_PERMISSIONS)

    def test_a_job_level_write_scope_is_reported(self, repo_root: Path) -> None:
        """A scope declared below the root replaces the read-only map."""
        text = _mutate_workflow(
            _read(repo_root, PR_NOTIFIER_WORKFLOW),
            "    timeout-minutes: 5\n",
            "    permissions:\n      pull-requests: write\n    timeout-minutes: 5\n",
        )

        violations = _pr_closure_notifier_violations(text)

        assert _PIN_PR_PERMISSIONS_WIDENED in violations, (
            "a job-level pull-requests: write must report "
            f"{_PIN_PR_PERMISSIONS_WIDENED}, got: {violations}"
        )
        assert "pull-requests: write" in violations[_PIN_PR_PERMISSIONS_WIDENED], (
            "the detail must name the scope it refused, got: "
            f"{violations[_PIN_PR_PERMISSIONS_WIDENED]!r}"
        )

    def test_no_expression_appears_in_a_run_body(self, repo_root: Path) -> None:
        """Every context reaches the shell through the step ``env:`` map."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_RUN_EXPRESSION)

    def test_an_expression_in_a_run_body_is_reported(self, repo_root: Path) -> None:
        """An interpolated ``${{ … }}`` in the body must be refused."""
        text = _mutate_workflow(
            _read(repo_root, PR_NOTIFIER_WORKFLOW),
            '            -d "$PAYLOAD" \\\n',
            '            -d "$PAYLOAD" "${{ github.server_url }}" \\\n',
        )

        violations = _pr_closure_notifier_violations(text)

        assert _PIN_PR_RUN_EXPRESSION in violations, (
            "an expression interpolated into the run body must report "
            f"{_PIN_PR_RUN_EXPRESSION}, got: {violations}"
        )

    def test_the_job_keeps_a_timeout_bound(self, repo_root: Path) -> None:
        """The posting job keeps a positive ``timeout-minutes``."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_TIMEOUT_MISSING)

    def test_a_job_without_a_timeout_is_reported(self, repo_root: Path) -> None:
        """A job that drops the bound holds a runner for the default six hours."""
        text = _mutate_workflow(
            _read(repo_root, PR_NOTIFIER_WORKFLOW), "    timeout-minutes: 5\n", "\n"
        )

        violations = _pr_closure_notifier_violations(text)

        assert _PIN_PR_TIMEOUT_MISSING in violations, (
            f"a job without timeout-minutes must report {_PIN_PR_TIMEOUT_MISSING}, "
            f"got: {violations}"
        )

    def test_the_webhook_secret_is_read_at_step_level(self, repo_root: Path) -> None:
        """The step env entry is one ``${{ secrets.DISCORD_WEBHOOK_URL }}`` value."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_STEP_MISSING, _PIN_PR_WEBHOOK_NOT_STEP_LEVEL)

    def test_an_inlined_webhook_secret_is_reported(self, repo_root: Path) -> None:
        """A literal webhook URL in the env map must be refused."""
        text = _mutate_workflow(
            _read(repo_root, PR_NOTIFIER_WORKFLOW),
            f"          {PR_NOTIFIER_WEBHOOK_VARIABLE}: {PR_NOTIFIER_WEBHOOK_EXPRESSION}\n",
            f"          {PR_NOTIFIER_WEBHOOK_VARIABLE}: https://discord.com/api/webhooks/1/token\n",
        )

        violations = _pr_closure_notifier_violations(text)

        assert _PIN_PR_WEBHOOK_NOT_STEP_LEVEL in violations, (
            "an inlined webhook URL must report "
            f"{_PIN_PR_WEBHOOK_NOT_STEP_LEVEL}, got: {violations}"
        )

    def test_the_ci_cd_table_lists_every_shipped_workflow(self, repo_root: Path) -> None:
        """The document's file table names every ``*.yml`` under the workflows directory."""
        files = _shipped_workflow_files(repo_root)
        violations = _ci_cd_workflow_table_violations(_read(repo_root, CI_CD_DOCUMENT), files)

        _assert_no_violations(violations, _PIN_DOC_WORKFLOW_UNLISTED)

    def test_a_workflow_missing_from_the_ci_cd_table_is_named(self, repo_root: Path) -> None:
        """Dropping the notifier's row must redden and name the unlisted file."""
        row = (
            "| `pr-closure-notifier.yml` | PR closed | — | Discord embed on merge, or on a "
            "close without merging |\n"
        )
        document = _mutate_workflow(_read(repo_root, CI_CD_DOCUMENT), row, "")

        violations = _ci_cd_workflow_table_violations(document, _shipped_workflow_files(repo_root))

        assert _PIN_DOC_WORKFLOW_UNLISTED in violations, (
            "a table that omits pr-closure-notifier.yml must report "
            f"{_PIN_DOC_WORKFLOW_UNLISTED}, got: {violations}"
        )
        assert "pr-closure-notifier.yml" in violations[_PIN_DOC_WORKFLOW_UNLISTED], (
            "the detail must name the unlisted file, got: "
            f"{violations[_PIN_DOC_WORKFLOW_UNLISTED]!r}"
        )

    def test_a_complete_ci_cd_table_reports_nothing(self, repo_root: Path) -> None:
        """The shipped table over the shipped files is the accepted calibration."""
        violations = _ci_cd_workflow_table_violations(
            _read(repo_root, CI_CD_DOCUMENT), _shipped_workflow_files(repo_root)
        )

        assert violations == {}, f"the shipped table lists every workflow, got: {violations}"

    def test_the_ci_cd_sentence_counts_the_shipped_workflows(self, repo_root: Path) -> None:
        """The sentence above the table spells the number the directory holds."""
        violations = _ci_cd_workflow_count_violations(
            _read(repo_root, CI_CD_DOCUMENT), _shipped_workflow_files(repo_root)
        )

        _assert_no_violations(violations, _PIN_DOC_WORKFLOW_COUNT)

    def test_a_stale_spelled_count_is_reported_with_both_numbers(self) -> None:
        """A seventh workflow *with* its row leaves the sentence as the only drift."""
        document = _mutate_workflow(
            _REFERENCE_CI_CD_DOCUMENT,
            "Six workflows, one job each per concern.",
            "Seven workflows, one job each per concern.",
        )

        violations = _ci_cd_workflow_count_violations(document, _REFERENCE_WORKFLOW_FILES)

        assert _PIN_DOC_WORKFLOW_COUNT in violations, (
            "a sentence that says seven over six files must report "
            f"{_PIN_DOC_WORKFLOW_COUNT}: the table census cannot see that drift once the "
            f"seventh workflow arrives with its row; got: {violations}"
        )
        detail = violations[_PIN_DOC_WORKFLOW_COUNT]
        assert "Seven" in detail, f"the detail must quote the word it read, got: {detail!r}"
        assert "7" in detail, f"the detail must state the spelled count, got: {detail!r}"
        assert "6" in detail, f"the detail must state the measured count, got: {detail!r}"

    def test_a_document_without_the_count_sentence_is_reported(self) -> None:
        """A dropped sentence must redden, not pass for want of a count to read."""
        document = _mutate_workflow(
            _REFERENCE_CI_CD_DOCUMENT,
            "workflows, one job each per concern.",
            "workflows.",
        )

        violations = _ci_cd_workflow_count_violations(document, _REFERENCE_WORKFLOW_FILES)

        assert _PIN_DOC_WORKFLOW_COUNT in violations, (
            "a document that drops the count sentence must report "
            f"{_PIN_DOC_WORKFLOW_COUNT}, otherwise deleting the sentence is the way to "
            f"pass it; got: {violations}"
        )

    def test_the_step_guards_an_unconfigured_secret_before_the_call(self, repo_root: Path) -> None:
        """The body must test the secret for emptiness before it calls curl.

        Run 46614993997 is the measurement: the shipped body passed the empty
        secret to ``curl`` and the step exited 2.
        """
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_STEP_MISSING, _PIN_PR_GUARD_MISSING)

    def test_the_step_announces_the_missing_secret(self, repo_root: Path) -> None:
        """A skipped post must emit a ``::notice::`` naming the secret."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_STEP_MISSING, _PIN_PR_NOTICE_MISSING)

    def test_the_step_exits_zero_when_the_secret_is_missing(self, repo_root: Path) -> None:
        """The empty-secret branch must leave with status 0 before the call."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_STEP_MISSING, _PIN_PR_EXIT_ZERO_MISSING)

    def test_an_empty_secret_exits_zero_without_posting(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """The shipped body, replayed with an empty secret, must not reach curl."""
        _, step = _require_pr_notifier_step(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        result, recorded = _run_pr_notifier_step(
            step, tmp_path, {PR_NOTIFIER_WEBHOOK_VARIABLE: "", "MERGED": "false"}
        )

        assert recorded == "", (
            "an unconfigured secret must skip the post instead of calling curl with an "
            f"empty URL (run 46614993997 failed that way); curl was called with: {recorded!r}"
        )
        assert result.returncode == 0, (
            "a missing webhook is a configuration gap, so the step must exit 0 and leave "
            f"the close of an unrelated pull request green; exit={result.returncode}\n"
            f"STDOUT:\n{_tail(result.stdout)}\nSTDERR:\n{_tail(result.stderr)}"
        )
        assert (
            PR_NOTIFIER_NOTICE in result.stdout and PR_NOTIFIER_WEBHOOK_VARIABLE in result.stdout
        ), (
            "the skipped post must be visible as a '::notice::' annotation naming "
            f"{PR_NOTIFIER_WEBHOOK_VARIABLE}, got:\n{_tail(result.stdout)}"
        )

    def test_a_configured_secret_still_posts_the_embed(
        self, repo_root: Path, tmp_path: Path
    ) -> None:
        """The guard must not swallow the configured arm: curl still gets the URL."""
        _, step = _require_pr_notifier_step(_read(repo_root, PR_NOTIFIER_WORKFLOW))
        url = "https://discord.example/api/webhooks/1/token"

        result, recorded = _run_pr_notifier_step(
            step, tmp_path, {PR_NOTIFIER_WEBHOOK_VARIABLE: url, "MERGED": "true"}
        )

        assert result.returncode == 0, (
            "a configured secret must still post the embed and exit 0; "
            f"exit={result.returncode}\nSTDOUT:\n{_tail(result.stdout)}\n"
            f"STDERR:\n{_tail(result.stderr)}"
        )
        assert recorded.splitlines() == [*recorded.splitlines()[:-1], url], (
            f"the webhook call must receive the URL from the environment, got: {recorded!r}"
        )
        assert "--fail" in recorded.splitlines(), (
            "the posted call must keep '--fail', so an HTTP error status fails the step "
            f"instead of passing silently; curl received: {recorded!r}"
        )

    def test_the_webhook_call_is_bounded(self, repo_root: Path) -> None:
        """The curl invocation carries ``--max-time`` and/or ``--connect-timeout``."""
        violations = _pr_closure_notifier_violations(_read(repo_root, PR_NOTIFIER_WORKFLOW))

        _assert_no_violations(violations, _PIN_PR_CURL_MISSING, _PIN_PR_CURL_UNBOUNDED)

    def test_an_equals_form_bound_is_accepted(self) -> None:
        """A bound in curl's ``=`` spelling must pass the bound pin.

        ``curl --max-time=10`` and ``curl --max-time 10`` are the same call, so a
        workflow that spells either is bounded. The body is a fixed reference
        shaped like the shipped invocation: this row owns the spelling alone.
        """
        violations = _curl_bound_violations(_REFERENCE_CURL_BOUND)

        _assert_no_violations(violations, _PIN_PR_CURL_MISSING, _PIN_PR_CURL_UNBOUNDED)

    def test_a_workflow_without_the_posting_step_is_reported(self, repo_root: Path) -> None:
        """A renamed step must redden the pin instead of passing it silently."""
        text = _mutate_workflow(
            _read(repo_root, PR_NOTIFIER_WORKFLOW),
            f"      - name: {PR_NOTIFIER_STEP_NAME}\n",
            "      - name: Post the embed\n",
        )

        violations = _pr_closure_notifier_violations(text)

        assert _PIN_PR_STEP_MISSING in violations, (
            f"a workflow with no '{PR_NOTIFIER_STEP_NAME}' step must report "
            f"{_PIN_PR_STEP_MISSING}, got: {violations}"
        )


def _shipped_workflow_files(repo_root: Path) -> list[str]:
    """Return the file names the workflows directory holds.

    Args:
        repo_root: Repository root.

    Returns:
        Every ``*.yml``/``*.yaml`` file name, sorted, so a table gap is reported
        in a stable order.

    """
    directory = repo_root / WORKFLOWS_DIRECTORY
    files = sorted(path.name for path in [*directory.glob("*.yml"), *directory.glob("*.yaml")])
    assert files, f"{WORKFLOWS_DIRECTORY} must hold at least one workflow file"
    return files
