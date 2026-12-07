"""Guard specs for the secret-scan gate and the committed-secret rule (OP-181).

Contract: `docs/CONVENTIONS.md` §9 — "``gitleaks`` scans every PR" and
"**Secrets** are ``SecretStr``, never in ``repr``, never in a Docker layer,
never in a log. ``.env.example`` holds names and placeholders only" — and §6.5,
the redaction list the worker must never emit.

Two independent failures are pinned here. The scan gate is only as wide as the
configuration it runs with: a scan that reads a configuration excluding ``src/``
reports green over the tree that can leak. And a credential committed to the
tree has already escaped, so the tree itself is scanned for the shapes a token
takes — not only for the ones the history scan would later flag.

The scanner is calibrated against the redacted forms this suite already uses
(``Bearer ***``, ``mongodb://worker:***@…``, digest literals), because a scan
that reddens on a redaction is a scan a maintainer disables. The supplied
pattern set is proven discriminating by the planted rows below, and the failure
message republishes no secret: it names the file, the line and the rule, with at
most four characters of the match (§9 never-log).
"""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

pytestmark = pytest.mark.unit

#: The repository configuration the secret scan must run with.
GITLEAKS_CONFIG = ".gitleaks.toml"

#: The example template: names and placeholders only, so it is exempt by contract.
ENVIRONMENT_TEMPLATE = ".env.example"

#: The directories a configuration may not exclude wholesale: every one of them
#: holds code a leaked credential would live in.
SOURCE_DIRECTORIES = ("src", "tests", "docs", "scripts", ".github")

#: The workflow directory, and the check-run name of the scan job.
WORKFLOWS_DIRECTORY = Path(".github/workflows")
GITLEAKS_JOB_NAME = "Secret scan (gitleaks)"

#: Tree-scan scope. VCS state, the virtual environment, agent worktrees and the
#: tool caches are not the repository; ``uv.lock`` is a digest catalogue.
SKIPPED_DIRECTORIES = frozenset(
    {".git", ".venv", ".worktrees", "__pycache__", ".pytest_cache", ".ruff_cache"}
)
SKIPPED_FILES = frozenset({"uv.lock", ENVIRONMENT_TEMPLATE})
SKIPPED_SUFFIXES = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".avif",
    ".tiff",
    ".tif",
    ".onnx",
    ".pyc",
    ".so",
    ".zip",
    ".gz",
    ".tar",
)

#: A credential embedded in a connection string. The password group excludes the
#: characters a template uses, so ``{marker}`` never matches.
_CREDENTIAL_URI = re.compile(r"mongodb(?:\+srv)?://[^/\s:@'\"<>{}]+:(?P<secret>[^/\s@'\"<>{}]+)@")

#: An authorization header written with its value, which §6.5 redacts.
_AUTHORIZATION_VALUE = re.compile(
    r"(?i)\bauthorization\s*[:=]\s*[\"']?(?:bearer|basic|token)\s+(?P<secret>[^\s\"'`,;]+)"
)

#: A PEM block's opening line. A key begins its own line; a header quoted inside
#: a fixture is armour without key material.
_PRIVATE_KEY_ARMOUR = re.compile(r"^-----BEGIN [A-Z ]*PRIVATE KEY-----")

#: Provider token prefixes. A prefix is specific enough that no placeholder
#: carries one.
_PROVIDER_TOKENS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ("github-pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("gitlab-token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("digitalocean-token", re.compile(r"\bdop_v1_[a-f0-9]{64}\b")),
)

#: A ``NAME = value`` or ``"name": "value"`` assignment whose value is long
#: enough to be a token.
_ASSIGNMENT = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"[\"']?\s*[:=]\s*"
    r"(?P<quote>[\"']?)"
    r"(?P<secret>[A-Za-z0-9+/=_-]{32,})"
    r"(?P=quote)"
)

#: The names whose value is a credential rather than prose.
_CREDENTIAL_NAME = re.compile(
    r"(?i)(?:token|secret|password|passwd|api_?key|access_?key|private_?key|webhook)"
)

#: A value that is obviously a placeholder or an already-redacted form: the
#: shapes §9 requires ``.env.example`` and every log line to carry.
_PLACEHOLDER = re.compile(r"^(?:\*+|x+|<[^<>]*>|\{[^}]*\}|\[[A-Z ]+\]|\[REDACTED[^\]]*\]|)$")

#: The minimum Shannon entropy of a credential-shaped value, in bits per
#: character. Prose and hyphenated fixture values stay below it; a real token
#: does not.
MINIMUM_ENTROPY = 4.0

#: The minimum length of a value the entropy rule will judge.
MINIMUM_TOKEN_LENGTH = 32

#: The minimum length of a connection-string password worth reporting.
MINIMUM_CREDENTIAL_LENGTH = 20

#: How many characters of a match a failure may republish (§9 never-log).
PUBLISHED_PREFIX = 4

#: The planted fixtures are assembled at run time. This module sits inside the
#: tree the scanner reads, so a literal token here would be a finding of its own
#: and the scanner's own proof would redden its own scan.
PLANTED_URI_PASSWORD = "Qm4Rt8Yc3" + "Hk6Wd1Yf5Jg"
PLANTED_QUEUE_TOKEN = "Zx9Qm2Lp7Rt4Vb8Nc3" + "Hk6Wd1Yf5Jg0Sa"
PLANTED_GITHUB_TOKEN = "ghp_" + "0123456789abcdefghijABCDEFGHIJklmnop"

#: A base-image digest: a checksum a build pins, and not a credential.
IMAGE_DIGEST_LINE = (
    'IMAGE = "python:3.12-slim@sha256:'
    "5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
    '"'
)

#: One job key under ``jobs:``, at the block's own two-space depth.
_JOB_KEY = re.compile(r"^  (?P<key>[A-Za-z0-9_-]+):")

#: The check-run name a job declares at its own four-space depth.
_JOB_NAME = re.compile(r"^    name:[ \t]*(?P<name>\S.*?)[ \t]*$")

#: The job-level or step-level environment entry that carries the configuration.
_CONFIG_ENV = re.compile(r"^\s+GITLEAKS_CONFIG:[ \t]*(?P<path>\S+)")

#: The licensed action's input that names the configuration.
_CONFIG_INPUT = re.compile(r"^\s+config-path:[ \t]*(?P<path>\S+)")

#: The CLI flag that names the configuration.
_CONFIG_FLAG = re.compile(r"--config[= ](?P<path>\S+)")


@dataclass(frozen=True)
class SecretFinding:
    """One secret-shaped match, located and redacted.

    Attributes:
        source: The file's path, relative to the checkout.
        line: The one-based line number of the match.
        rule: The rule that matched, e.g. ``github-token``.
        excerpt: The match's first :data:`PUBLISHED_PREFIX` characters, so a
            failure names the value's shape without republishing it.

    """

    source: str
    line: int
    rule: str
    excerpt: str


def _redact(secret: str) -> str:
    """Return the publishable prefix of a matched secret.

    Args:
        secret: The matched value.

    Returns:
        At most :data:`PUBLISHED_PREFIX` characters, then an ellipsis.

    """
    return f"{secret[:PUBLISHED_PREFIX]}…({len(secret)} chars)"


def _entropy(value: str) -> float:
    """Return the Shannon entropy of a value, in bits per character.

    Args:
        value: The candidate token.

    Returns:
        The entropy; a repeated value scores low, a token scores high.

    """
    shares = [value.count(character) / len(value) for character in set(value)]
    return -sum(share * math.log2(share) for share in shares)


def _is_placeholder(secret: str) -> bool:
    """Report whether a matched value is a placeholder or a redacted form.

    Args:
        secret: The matched value.

    Returns:
        True for ``***``, ``<name>``, ``{field}``, ``[REDACTED]`` and an empty
        match.

    """
    return _PLACEHOLDER.match(secret) is not None


def _is_token_shaped(secret: str) -> bool:
    """Report whether a value is a credential rather than prose.

    A token mixes cases and digits and carries entropy; a hyphenated fixture
    value (``queue-token-value``) mixes none and stays below the threshold, and
    a lowercase hex digest is refused for the same reason — it is a checksum,
    not a credential.

    Args:
        secret: The candidate value.

    Returns:
        True for a value that looks like a token.

    """
    return (
        len(secret) >= MINIMUM_TOKEN_LENGTH
        and _entropy(secret) >= MINIMUM_ENTROPY
        and any(character.isdigit() for character in secret)
        and any(character.isupper() for character in secret)
        and any(character.islower() for character in secret)
    )


def _is_credential_shaped(secret: str) -> bool:
    """Report whether a connection-string password is a credential, not a marker.

    The synthetic markers this suite uses (``dsn-live-3c4d`` and friends) carry
    a hyphen and repeats, so they stay below the entropy floor; a generated
    password does not. The rule is the same one the history scanner applies, so
    a fixture does not turn the tree scan red.

    Args:
        secret: The matched password.

    Returns:
        True for a value long and varied enough to be a credential.

    """
    return len(secret) >= MINIMUM_CREDENTIAL_LENGTH and _entropy(secret) >= MINIMUM_ENTROPY


def _findings_in_line(source: str, number: int, line: str) -> list[SecretFinding]:
    """Return every secret-shaped match on one line.

    Args:
        source: The file's path, relative to the checkout.
        number: The one-based line number.
        line: The line's text.

    Returns:
        One finding per match, in rule order.

    """
    findings: list[SecretFinding] = []
    for rule, pattern in _PROVIDER_TOKENS:
        findings.extend(
            SecretFinding(source=source, line=number, rule=rule, excerpt=_redact(match.group(0)))
            for match in pattern.finditer(line)
        )
    if _PRIVATE_KEY_ARMOUR.match(line) is not None:
        findings.append(
            SecretFinding(
                source=source,
                line=number,
                rule="private-key",
                excerpt=_redact(line.split(maxsplit=1)[0]),
            )
        )
    for match in _CREDENTIAL_URI.finditer(line):
        secret = match.group("secret")
        if _is_placeholder(secret) or not _is_credential_shaped(secret):
            continue
        findings.append(
            SecretFinding(
                source=source, line=number, rule="credential-uri", excerpt=_redact(secret)
            )
        )
    for match in _AUTHORIZATION_VALUE.finditer(line):
        secret = match.group("secret")
        if _is_placeholder(secret) or not _is_credential_shaped(secret):
            continue
        findings.append(
            SecretFinding(
                source=source, line=number, rule="authorization-value", excerpt=_redact(secret)
            )
        )
    for match in _ASSIGNMENT.finditer(line):
        secret = match.group("secret")
        if not _CREDENTIAL_NAME.search(match.group("name")):
            continue
        if _is_placeholder(secret) or not _is_token_shaped(secret):
            continue
        findings.append(
            SecretFinding(
                source=source, line=number, rule="high-entropy-assignment", excerpt=_redact(secret)
            )
        )
    return findings


def _scan_text(source: str, text: str) -> list[SecretFinding]:
    """Return every secret-shaped match in one text.

    Args:
        source: The file's path, relative to the checkout.
        text: The file's contents.

    Returns:
        The findings, in line order.

    """
    return [
        finding
        for number, line in enumerate(text.splitlines(), start=1)
        for finding in _findings_in_line(source, number, line)
    ]


def _scanned_files(root: Path) -> list[Path]:
    """Return the text files the tree scan reads.

    The walk prunes a skipped directory before descending into it: the virtual
    environment holds thousands of installed files, and traversing it would cost
    more than the scan itself.

    Args:
        root: The checkout to walk.

    Returns:
        The candidate files, sorted, with VCS state, the environment, caches,
        the lockfile and binary artefacts excluded.

    """
    candidates: list[Path] = []
    pending = [root]
    while pending:
        for path in sorted(pending.pop().iterdir()):
            if path.is_symlink():
                continue
            if path.is_dir():
                if path.name not in SKIPPED_DIRECTORIES:
                    pending.append(path)
                continue
            if path.name in SKIPPED_FILES or path.suffix.lower() in SKIPPED_SUFFIXES:
                continue
            candidates.append(path)
    return sorted(candidates)


def _scan_tree(root: Path) -> list[SecretFinding]:
    """Return every secret-shaped match in the checkout.

    Args:
        root: The checkout to scan.

    Returns:
        The findings, with a path relative to ``root``; a file that is not valid
        UTF-8 is skipped as binary.

    """
    findings: list[SecretFinding] = []
    for path in _scanned_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        findings.extend(_scan_text(str(path.relative_to(root)), text))
    return findings


def _declared_jobs(workflows: Path) -> dict[str, list[str]]:
    """Return every job of every workflow, keyed by the check-run name it reports.

    Args:
        workflows: The workflow directory.

    Returns:
        One entry per job, holding the job's own lines.

    """
    jobs: dict[str, list[str]] = {}
    for path in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")]):
        declared: list[tuple[str, list[str]]] = []
        job_id = ""
        body: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            key = _JOB_KEY.match(line)
            if key is not None:
                if job_id:
                    declared.append((job_id, body))
                job_id = key.group("key")
                body = []
                continue
            if job_id:
                body.append(line)
        if job_id:
            declared.append((job_id, body))
        for declared_id, lines in declared:
            name_match = next((match for line in lines if (match := _JOB_NAME.match(line))), None)
            name = name_match.group("name") if name_match is not None else declared_id
            jobs[name] = lines
    return jobs


def _configuration_references(body: list[str]) -> list[str]:
    """Return every configuration path the secret-scan job passes to its arms.

    Three spellings are legal: the job-level ``GITLEAKS_CONFIG`` environment
    value both arms inherit, the licensed action's ``config-path`` input, and
    the CLI's ``--config`` flag. Each is read, so an arm that scans with the
    default ruleset cannot hide behind the other arm's configuration.

    Args:
        body: The secret-scan job's own lines.

    Returns:
        The referenced paths, in written order.

    """
    references: list[str] = []
    for line in body:
        for pattern in (_CONFIG_ENV, _CONFIG_INPUT):
            match = pattern.match(line)
            if match is not None:
                references.append(match.group("path"))
        references.extend(match.group("path") for match in _CONFIG_FLAG.finditer(line))
    return references


def _configuration(repo_root: Path) -> dict[str, object]:
    """Parse the repository gitleaks configuration.

    Args:
        repo_root: Repository root.

    Returns:
        The parsed document as plain data.

    """
    path = repo_root / GITLEAKS_CONFIG

    assert path.is_file(), (
        f"{GITLEAKS_CONFIG} must be committed: the scan gate is only as wide as the "
        "configuration it runs with, and a repository without one scans with whatever "
        "ruleset the action defaults to (§9)"
    )
    return cast("dict[str, object]", tomllib.loads(path.read_text(encoding="utf-8")))


def _allowlist_paths(configuration: Mapping[str, object]) -> list[str]:
    """Return every ``paths`` entry of every allowlist in the configuration.

    Args:
        configuration: The parsed configuration.

    Returns:
        The exclusion patterns, in document order.

    """
    paths: list[str] = []

    def visit(node: object, *, allowlisted: bool) -> None:
        """Collect ``paths`` entries below a table named for an allowlist.

        Args:
            node: The value to walk.
            allowlisted: Whether an enclosing table is an allowlist.

        """
        if isinstance(node, Mapping):
            for key, value in node.items():
                name = str(key)
                if name == "paths" and allowlisted and isinstance(value, list):
                    paths.extend(str(item) for item in value)
                    continue
                visit(value, allowlisted=allowlisted or "allowlist" in name.lower())
        elif isinstance(node, list):
            for item in node:
                visit(item, allowlisted=allowlisted)

    visit(configuration, allowlisted=False)
    return paths


def _excludes_a_source_directory_wholesale(pattern: str) -> bool:
    r"""Report whether one exclusion hides a whole source tree from the scan.

    A pattern anchored at a source root and matching everything below it
    (``^src/.*``, ``^src/``, ``src/**``) makes the scan report green over the
    directory every credential in this repository would live in. A pattern for a
    generated subdirectory (``^src/gen/.*``) or for a documented example
    (``(?i)example``) is a legitimate exclusion and is not reported. The
    escaped spellings a regex may use (``\\.``, ``\\/``) are normalised first, so
    ``^\\.github/.*`` cannot slip past the rule by escaping its dot.

    Args:
        pattern: One ``paths`` entry.

    Returns:
        True when the pattern matches an entire source directory.

    """
    normalised = pattern.strip()
    if normalised.startswith("^"):
        normalised = normalised[1:]
    if normalised.endswith("$"):
        normalised = normalised[:-1]
    normalised = normalised.replace("\\/", "/").replace("\\.", ".").replace("**", "*")
    segments = [segment for segment in normalised.split("/")]
    root = segments[0]
    if root not in SOURCE_DIRECTORIES:
        return False
    remainder = "/".join(segments[1:]).strip()
    return remainder in {"", "*", ".*", ".+", "*/*"}


def _example_values(text: str) -> list[tuple[str, str]]:
    """Return the ``NAME=value`` assignments of an environment template.

    Args:
        text: The template's contents.

    Returns:
        One ``(name, value)`` pair per assignment, comments and blanks dropped.

    """
    assignments: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        assert separator == "=", f"a template line must be NAME=value, got {raw_line!r}"
        assignments.append((name.strip(), value.strip()))
    return assignments


class TestSecretScanConfiguration:
    """U5 — the scan runs with a repository configuration that keeps its scope.

    A scan whose configuration excludes ``src/`` reports green over the only
    directory that can leak, and an arm that runs without the configuration
    scans with an unknown ruleset, so both halves are pinned (§9).
    """

    def test_the_repository_ships_a_gitleaks_configuration(self, repo_root: Path) -> None:
        """The configuration must exist and declare rules of its own."""
        configuration = _configuration(repo_root)

        assert "rules" in configuration or "extend" in configuration, (
            f"{GITLEAKS_CONFIG} must declare rules or extend the default ruleset, otherwise "
            "the scan reads an empty configuration and reports green over every file; it "
            f"declares {sorted(configuration)}"
        )

    def test_every_secret_scan_arm_reads_the_repository_configuration(
        self, repo_root: Path
    ) -> None:
        """Both arms must scan with the configuration this repository reviews."""
        jobs = _declared_jobs(repo_root / WORKFLOWS_DIRECTORY)
        body = jobs.get(GITLEAKS_JOB_NAME)

        assert body is not None, (
            f"the merge gate requires the {GITLEAKS_JOB_NAME!r} check (§10.1 G3), so a "
            f"workflow must declare it; the shipped jobs are {sorted(jobs)}"
        )
        references = _configuration_references(body)

        assert references, (
            f"the secret scan must run with {GITLEAKS_CONFIG}: neither arm may fall back to "
            "the ruleset the action defaults to (§9); the job references no configuration"
        )
        assert sorted(set(references)) == [GITLEAKS_CONFIG], (
            f"every arm must read the one reviewed configuration {GITLEAKS_CONFIG!r}; the job "
            f"references {references}"
        )

    def test_the_configuration_excludes_no_source_directory_wholesale(
        self, repo_root: Path
    ) -> None:
        """An exclusion that hides ``src/`` makes the gate report green over the code."""
        paths = _allowlist_paths(_configuration(repo_root))
        wholesale = sorted(path for path in paths if _excludes_a_source_directory_wholesale(path))

        assert wholesale == [], (
            "an allowlist path may name a generated file or a documented example, never a "
            "whole source directory: such an exclusion reports green over every file that can "
            f"leak (§9); wholesale exclusions: {wholesale}"
        )

    @pytest.mark.parametrize(
        ("pattern", "wholesale"),
        [
            pytest.param("^src/.*", True, id="src-everything"),
            pytest.param("^src/", True, id="src-prefix"),
            pytest.param("src/**", True, id="src-glob"),
            pytest.param("^tests/.*", True, id="tests"),
            pytest.param("^docs/.*", True, id="docs"),
            pytest.param("^\\.github/.*", True, id="escaped-dot"),
            pytest.param("^\\.github/workflows/.*", False, id="workflow-subdirectory"),
            pytest.param("^src/gen/.*", False, id="generated-subdirectory"),
            pytest.param("^docs/api/.*", False, id="documented-subdirectory"),
            pytest.param("^tests/fixtures/.*", False, id="fixture-subdirectory"),
            pytest.param("(?i)example", False, id="documented-example"),
            pytest.param("^src/config/settings\\.py$", False, id="one-file"),
        ],
    )
    def test_the_scope_rule_reads_each_exclusion_shape(self, pattern: str, wholesale: bool) -> None:
        """A subdirectory exclusion is legitimate; a whole source root is not."""
        assert _excludes_a_source_directory_wholesale(pattern) is wholesale, (
            f"{pattern!r} must read as wholesale={wholesale}, got "
            f"{_excludes_a_source_directory_wholesale(pattern)}"
        )

    @pytest.mark.parametrize(
        ("reference", "read"),
        [
            pytest.param("      GITLEAKS_CONFIG: .gitleaks.toml", True, id="job-environment"),
            pytest.param("          config-path: .gitleaks.toml", True, id="action-input"),
            pytest.param(
                '        run: "$RUNNER_TEMP/gitleaks" git . --config .gitleaks.toml',
                True,
                id="cli-flag",
            ),
            pytest.param("        run: uvx gitleaks detect", False, id="no-reference"),
        ],
    )
    def test_the_arm_reader_reads_each_configuration_spelling(
        self, reference: str, read: bool
    ) -> None:
        """Both arms may name the configuration the way their tool reads it."""
        references = _configuration_references([reference])

        assert (references == [GITLEAKS_CONFIG]) is read, (
            f"{reference!r} must read as a configuration reference: {read}, got {references}"
        )


class TestCommittedSecrets:
    """U8 — no secret is committed, and a redaction is not a secret.

    The tree scan covers the shapes the redaction list names (§6.5) plus the
    entropy shape a token takes, so a credential pasted into a fixture or a doc
    fails the build instead of waiting for the history scan (§9).
    """

    def test_no_committed_secret_is_found_in_the_tree(self, repo_root: Path) -> None:
        """The checkout must hold no secret-shaped value."""
        findings = _scan_tree(repo_root)

        assert findings == [], (
            "no credential may be committed: a secret in the tree is already leaked, and every "
            "host that pulls the image or the history carries it (§9); found "
            + ", ".join(f"{finding.source}:{finding.line}: {finding.rule}" for finding in findings)
        )

    def test_a_planted_secret_is_reported_with_its_path_and_rule(self, tmp_path: Path) -> None:
        """A planted credential must fail the scan, naming where it sits."""
        planted = tmp_path / "config.py"
        planted.write_text(
            "\n".join(
                [
                    f"MONGODB_URI = 'mongodb://worker:{PLANTED_URI_PASSWORD}@db.internal/openpic'",
                    f'QUEUE_TOKEN = "{PLANTED_QUEUE_TOKEN}"',
                    f"GITHUB = '{PLANTED_GITHUB_TOKEN}'",
                    "LOCKED = 'mongodb://worker:***@db.internal:27017/openpic'",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        findings = _scan_text("config.py", planted.read_text(encoding="utf-8"))

        assert [(finding.line, finding.rule) for finding in findings] == [
            (1, "credential-uri"),
            (2, "high-entropy-assignment"),
            (3, "github-token"),
        ], (
            "the scan must report each planted credential on its own line and accept the "
            f"redacted form below them; it reported {[finding.rule for finding in findings]}"
        )

    @pytest.mark.parametrize(
        "line",
        [
            pytest.param('URI = "mongodb://worker:***@mongo.example.test:27017/openpic"', id="uri"),
            pytest.param('HEADER = "Authorization: Bearer ***"', id="bearer"),
            pytest.param('HEADER = "Authorization: Bearer <INTERNAL_API_SECRET>"', id="angle"),
            pytest.param('HEADER = "Authorization: Bearer {marker}"', id="format-field"),
            pytest.param(
                'DIGEST = "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"',
                id="sha256",
            ),
            pytest.param(IMAGE_DIGEST_LINE, id="image-digest"),
            pytest.param('TOKEN = "<queue-token>"', id="placeholder"),
            pytest.param('SECRET = "[REDACTED PRIVATE KEY]"', id="redaction-marker"),
            pytest.param("# The worker redacts Authorization: Bearer values.", id="prose"),
        ],
    )
    def test_the_scanner_accepts_every_redacted_form_the_suite_uses(self, line: str) -> None:
        """A scan that reddens on a redaction is a scan a maintainer disables."""
        assert _scan_text("fixture.py", line) == [], (
            f"{line!r} carries a redaction, a digest or a placeholder, not a credential; the "
            f"scanner reported {[finding.rule for finding in _scan_text('fixture.py', line)]}"
        )

    def test_the_example_environment_file_carries_names_and_placeholders_only(
        self, repo_root: Path
    ) -> None:
        """The template is exempt because every value it carries is a placeholder."""
        template = repo_root / ENVIRONMENT_TEMPLATE

        assert template.is_file(), f"{ENVIRONMENT_TEMPLATE} must document the environment (§7)"
        assert ENVIRONMENT_TEMPLATE in SKIPPED_FILES, (
            f"{ENVIRONMENT_TEMPLATE} is exempt from the tree scan, so the exemption must stay "
            "declared in one place"
        )
        offenders = [
            f"{name}={value}"
            for name, value in _example_values(template.read_text(encoding="utf-8"))
            if _PLACEHOLDER.match(value) is None or not value.startswith("<")
        ]

        assert offenders == [], (
            f"{ENVIRONMENT_TEMPLATE} holds names and placeholders only (§9); these lines carry "
            f"a working value: {offenders}"
        )

    def test_a_failure_republishes_at_most_four_characters_of_the_match(self) -> None:
        """A CI log is public, so the report names the rule and not the credential."""
        excerpt = _redact(PLANTED_QUEUE_TOKEN)

        assert excerpt == "Zx9Q…(32 chars)", (
            "a failure must name the shape of the match without republishing it (§9 "
            f"never-log); the report carried {excerpt!r}"
        )
