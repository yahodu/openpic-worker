"""Guard specs for the supply-chain gates over the shipped pipeline (OP-181).

Contract: `docs/CONVENTIONS.md` §9 — "**Supply chain.** ``uv.lock`` is committed
and CI runs ``uv sync --frozen``; ``pip-audit`` blocks on runtime advisories;
``gitleaks`` scans every PR; workflow actions are pinned to full commit SHAs" —
and §10.1 G3, the gating name set the merge gate evaluates.

Why a spec and not reviewer attention: a floating action tag and a dropped
gating job both leave a green rollup, so nothing in the pipeline reports them.
Each spec below reads the workflow file it polices and names the file, the line
and the offending value, which is the evidence a reviewer had to build by hand.

The shipped workflows satisfy these rules today, so each real-tree spec is
paired with a control that feeds the same reader a mutated copy of the text and
watches exactly one property fail. The control is what makes the pin
discriminating: a reader that reports nothing at all would pass the real-tree
spec and fail every control.

The pipeline is read as text, not parsed as YAML: ``pyyaml`` is not a dependency
of this project, and the keys the specs read — ``uses``, job ``name``,
``permissions`` — are single-line scalars whose shapes the readers below cover.
A shape a reader cannot read is reported by the spec that owns it, never
silently skipped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

#: The directory holding the shipped workflows.
WORKFLOWS_DIRECTORY = Path(".github/workflows")

#: A pinned action reference: an ``owner/repo`` pair, an optional sub-path and a
#: full forty-character lowercase commit SHA.
PINNED_ACTION_REF = re.compile(r"^[\w.-]+(?:/[\w.-]+)+(?:/[^@\s]+)?@[0-9a-f]{40}$")

#: A local action carried by this repository. It has no revision of its own: it
#: is the same commit that checked the tree out, so it cannot float.
LOCAL_ACTION_REF = re.compile(r"^\./[\w./-]+$")

#: One ``uses:`` line, with or without the list dash. The reference is the first
#: word, so a trailing ``# v7`` comment never joins it.
_USES_LINE = re.compile(r"^\s*(?:-\s+)?uses:[ \t]*(?P<reference>\S+)")

#: A job key under ``jobs:``, at the block's own two-space depth.
_JOB_KEY = re.compile(r"^  (?P<key>[A-Za-z0-9_-]+):")

#: The check-run name a job declares at its own four-space depth.
_JOB_NAME = re.compile(r"^    name:[ \t]*(?P<name>\S.*?)[ \t]*$")

#: A document-root key, and the block it opens.
_ROOT_KEY = re.compile(r"^(?P<key>[A-Za-z_][\w-]*):(?P<value>.*)$")

#: One entry of a ``permissions:`` block, with the indentation that places it.
_PERMISSION_ENTRY = re.compile(r"^(?P<indent> +)(?P<scope>[A-Za-z-]+):[ \t]*(?P<value>[^#\s]+)")

#: The check-run names the conventions require on a pull-request head (§10.1
#: G3). The two ``Detect project layout`` detectors and ``Merge result`` are
#: deliberately absent: the first two are bootstrap switches rather than gates
#: and the third is the merge-ref re-run, so each has its own pin elsewhere.
REQUIRED_JOB_NAMES: tuple[str, ...] = (
    "Lint & format",
    "Type check",
    "Tests",
    "Dependency audit (runtime)",
    "Secret scan (gitleaks)",
    "Branch name",
    "PR title (conventional commits)",
    "Lockfile consistency",
    "Env var documentation",
    "Analyze (python)",
    "Dependency review",
)

#: The ``permissions:`` value that grants the workflow token nothing but reads.
READ_ONLY = "read"

#: The ``permissions:`` value that would let a compromised step push.
WRITE = "write"

#: The documented environment templates. They hold names and placeholders by
#: contract (§9), so they are documentation and not an environment file a build
#: may copy.
ENVIRONMENT_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})

#: Credential-bearing file names a build must never copy into a layer (§9).
_CREDENTIAL_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")
_CREDENTIAL_NAMES = frozenset(
    {".netrc", ".pypirc", "credentials", "id_rsa", "id_ed25519", "service-account.json"}
)

#: Version-control metadata: never a build input, and a `.git` COPY ships the
#: whole history to every host that pulls the image.
_VCS_COMPONENTS = frozenset({".git", ".hg", ".svn"})


@dataclass(frozen=True)
class ActionReference:
    """One ``uses:`` reference, located in the file that carries it.

    Attributes:
        source: The workflow file's name.
        line: The one-based line number the reference sits on.
        reference: The reference as written, e.g. ``actions/checkout@<sha>``.

    """

    source: str
    line: int
    reference: str


@dataclass(frozen=True)
class BuildContextRefusal:
    """One path a build definition would copy that it must not.

    Attributes:
        code: The rule the path breaks: ``env-file``, ``credential-file`` or
            ``version-control-directory``.
        instruction: The ``COPY``/``ADD`` instruction, as written.

    """

    code: str
    instruction: str


def _workflow_files(workflows: Path) -> list[Path]:
    """Return every workflow file under ``workflows``, in name order.

    Args:
        workflows: The workflow directory.

    Returns:
        The ``*.yml`` and ``*.yaml`` files, sorted, so two runs read the same
        order.

    """
    return sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")])


def _action_references(workflows: Path) -> list[ActionReference]:
    """Return every ``uses:`` reference of every workflow under ``workflows``.

    Args:
        workflows: The workflow directory.

    Returns:
        One entry per reference, in file and line order.

    """
    references: list[ActionReference] = []
    for path in _workflow_files(workflows):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = _USES_LINE.match(line)
            if match is not None:
                references.append(
                    ActionReference(
                        source=path.name, line=number, reference=match.group("reference")
                    )
                )
    return references


def _is_pinned(reference: str) -> bool:
    """Report whether one ``uses:`` reference is immovable.

    Args:
        reference: The reference as written.

    Returns:
        True for a full commit SHA and for a local action path.

    """
    return (
        PINNED_ACTION_REF.match(reference) is not None
        or LOCAL_ACTION_REF.match(reference) is not None
    )


def _unpinned(references: list[ActionReference]) -> list[str]:
    """Return one ``file:line: value`` line per reference that can move.

    Args:
        references: The references to judge.

    Returns:
        The offending references, formatted so a failure names where to look.

    """
    return [
        f"{reference.source}:{reference.line}: {reference.reference}"
        for reference in references
        if not _is_pinned(reference.reference)
    ]


def _declared_job_names(workflows: Path) -> dict[str, list[str]]:
    """Map each workflow file to the check-run names its jobs declare.

    A job key sits at two spaces and the name it reports sits at four, so a
    ``name:`` nested deeper (a step, a matrix entry) is never read as a job.

    Args:
        workflows: The workflow directory.

    Returns:
        One entry per workflow file, holding its job names in file order.

    """
    declared: dict[str, list[str]] = {}
    for path in _workflow_files(workflows):
        names: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            match = _JOB_NAME.match(line)
            if match is not None:
                names.append(match.group("name"))
        declared[path.name] = names
    return declared


def _missing_job_names(workflows: Path, required: tuple[str, ...]) -> list[str]:
    """Return the required check-run names no workflow declares.

    Args:
        workflows: The workflow directory.
        required: The names the conventions require.

    Returns:
        The absent names, sorted, so a failure lists them instead of a count.

    """
    declared = {name for names in _declared_job_names(workflows).values() for name in names}
    return sorted(name for name in required if name not in declared)


def _root_permissions(text: str) -> dict[str, str] | None:
    """Return a workflow's document-root ``permissions:`` map.

    Args:
        text: The workflow file.

    Returns:
        The ``scope -> value`` map, empty for a ``permissions: {}`` deny-all
        block, or ``None`` when the file declares no document-root block.

    """
    grants: dict[str, str] = {}
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        root = _ROOT_KEY.match(line)
        if root is not None and not line.startswith(" "):
            inside = root.group("key") == "permissions"
            if inside and root.group("value").strip() == "{}":
                return {}
            continue
        if not inside:
            continue
        entry = _PERMISSION_ENTRY.match(line)
        if entry is None:
            inside = False
            continue
        grants[entry.group("scope")] = entry.group("value")
    return grants if inside or grants else None


def _write_scopes_outside_a_job(text: str) -> list[str]:
    """Return every ``write`` grant that sits at the document root.

    A job that needs more than the default says so in its own
    ``permissions:`` block, below ``jobs:``; a ``write`` grant above it widens
    every job in the file.

    Args:
        text: The workflow file.

    Returns:
        One ``scope: value`` entry per root-level write grant.

    """
    offenders: list[str] = []
    inside_jobs = False
    for line in text.splitlines():
        if not line.startswith(" ") and line.strip():
            inside_jobs = line.strip().startswith("jobs:")
            continue
        entry = _PERMISSION_ENTRY.match(line)
        if entry is None or inside_jobs:
            continue
        if entry.group("value") == WRITE:
            offenders.append(f"{entry.group('scope')}: {entry.group('value')}")
    return offenders


def _dockerfile_instructions(text: str) -> list[tuple[str, str]]:
    """Split a build definition into ``(KEYWORD, arguments)`` pairs.

    Args:
        text: The Dockerfile.

    Returns:
        One entry per instruction, in file order, with a backslash continuation
        joined and comment and blank lines dropped.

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


def _copy_paths(arguments: str) -> list[str]:
    """Return the source and destination paths of one ``COPY``/``ADD``.

    Args:
        arguments: The instruction's arguments, as written.

    Returns:
        The path tokens, with ``--flag`` options removed.

    """
    if arguments.startswith("["):
        parsed = json.loads(arguments)
        assert isinstance(parsed, list), "an exec-form COPY must be a JSON array"
        return [str(item) for item in parsed if not str(item).startswith("--")]
    return [token for token in arguments.split() if not token.startswith("--")]


def _is_environment_file(path: str) -> bool:
    """Report whether one copied path is an environment file.

    Both spellings occur: ``.env`` and a flavour such as ``.env.production``
    start with the name, and ``secrets.env`` ends with it. A documented template
    is not an environment file — it carries names and placeholders only (§9).

    Args:
        path: One token of a ``COPY``/``ADD`` instruction.

    Returns:
        True for an environment file that is not a documented template.

    """
    name = path.rsplit("/", 1)[-1].lower()
    if name in ENVIRONMENT_TEMPLATES:
        return False
    return name.startswith(".env") or name.endswith(".env")


def _is_credential_file(path: str) -> bool:
    """Report whether one copied path is a credential store.

    Args:
        path: One token of a ``COPY``/``ADD`` instruction.

    Returns:
        True for a key, a private key, a credential file or an account file.

    """
    name = path.rsplit("/", 1)[-1].lower()
    return name.endswith(_CREDENTIAL_SUFFIXES) or name in _CREDENTIAL_NAMES


def _is_version_control_path(path: str) -> bool:
    """Report whether one copied path is version-control metadata.

    The test is per path component: ``.github`` carries a dot-git prefix but is
    the pipeline's own directory, never a repository's history.

    Args:
        path: One token of a ``COPY``/``ADD`` instruction.

    Returns:
        True when a component is a version-control directory.

    """
    return any(component in _VCS_COMPONENTS for component in path.split("/"))


def _build_context_refusals(text: str) -> list[BuildContextRefusal]:
    """Return every path a build definition copies that it must not.

    Args:
        text: The Dockerfile.

    Returns:
        One refusal per offending instruction, in file order, with the first
        rule it breaks.

    """
    refusals: list[BuildContextRefusal] = []
    for keyword, arguments in _dockerfile_instructions(text):
        if keyword not in {"COPY", "ADD"}:
            continue
        for path in _copy_paths(arguments):
            code = ""
            if _is_version_control_path(path):
                code = "version-control-directory"
            elif _is_credential_file(path):
                code = "credential-file"
            elif _is_environment_file(path):
                code = "env-file"
            if code:
                refusals.append(
                    BuildContextRefusal(code=code, instruction=f"{keyword} {arguments}")
                )
                break
    return refusals


class TestPinnedActions:
    """U1 — every action every workflow runs is pinned to a full commit SHA.

    The rule is repository-wide: one workflow left on a tag is enough for a
    moved tag to run with this repository's token, so the spec reads all seven
    files rather than the one a card happened to touch (§9).
    """

    def test_every_action_reference_is_a_full_commit_sha(self, repo_root: Path) -> None:
        """A tag or a branch is movable, so it could change under the runner."""
        references = _action_references(repo_root / WORKFLOWS_DIRECTORY)

        assert references, (
            f"{WORKFLOWS_DIRECTORY} must hold workflows that use actions; the reader found "
            "no `uses:` line at all, so this spec judged nothing"
        )
        unpinned = _unpinned(references)

        assert unpinned == [], (
            "every `uses:` must name a 40-character commit SHA (§9): a tag or a branch is "
            "movable and would run with this repository's token; unpinned references are "
            + ", ".join(unpinned)
        )

    def test_an_unpinned_reference_names_its_file_line_and_value(self, tmp_path: Path) -> None:
        """The failure must say where to look and what to replace, not just that one exists."""
        workflows = tmp_path / "workflows"
        workflows.mkdir()
        (workflows / "sample.yml").write_text(
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - name: one\n"
            "        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1\n"
            "      - name: two\n"
            "        uses: actions/setup-python@v5\n"
            "      - name: three\n"
            "        uses: actions/cache@main\n",
            encoding="utf-8",
        )

        unpinned = _unpinned(_action_references(workflows))

        assert unpinned == [
            "sample.yml:7: actions/setup-python@v5",
            "sample.yml:9: actions/cache@main",
        ], (
            "an unpinned reference must be reported as `file:line: value`, so a maintainer "
            f"can replace it without searching; the reader reported {unpinned}"
        )

    @pytest.mark.parametrize(
        "reference",
        [
            pytest.param("actions/checkout@v7", id="tag"),
            pytest.param("actions/checkout@main", id="branch"),
            pytest.param("actions/checkout@3d3c42e", id="short-sha"),
            pytest.param("actions/checkout@3D3C42E5AAC5BA805825DA76410C181273BA90B1", id="upper"),
            pytest.param(
                "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b11", id="forty-one"
            ),
            pytest.param("actions/checkout", id="no-revision"),
            pytest.param("docker://alpine:3.20", id="docker-image"),
        ],
    )
    def test_the_pin_rule_rejects_a_moving_reference(self, reference: str) -> None:
        """Only forty lowercase hex after ``@`` is a commit; every other shape floats."""
        assert not _is_pinned(reference), (
            f"{reference!r} is not a 40-character commit SHA, so it can change under the "
            "runner; the pin rule accepted it"
        )

    @pytest.mark.parametrize(
        "reference",
        [
            pytest.param("actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", id="commit"),
            pytest.param(
                "github/codeql-action/analyze@915412ff23e8b7659517e607487dbeae018f2934",
                id="sub-path",
            ),
            pytest.param("./.github/actions/probe", id="local-action"),
        ],
    )
    def test_the_pin_rule_accepts_a_commit_or_a_local_action(self, reference: str) -> None:
        """The shipped spellings must stay legal, or the rule refuses a compliant file."""
        assert _is_pinned(reference), (
            f"{reference!r} is immovable — a full commit, or a local action the same commit "
            "carries — so the pin rule must accept it"
        )


class TestGatingJobNames:
    """U2 — every gating check-run the conventions name is a declared job.

    The merge gate evaluates names (§10.1 G3), so a job that loses its name
    stops being gating without any run turning red. The failure lists the
    absent names, never a parse error: a maintainer needs the list.
    """

    def test_the_required_gating_job_names_are_present(self, repo_root: Path) -> None:
        """Each required name must be a job in a shipped workflow."""
        missing = _missing_job_names(repo_root / WORKFLOWS_DIRECTORY, REQUIRED_JOB_NAMES)

        assert missing == [], (
            "every gating check-run the conventions name (§10.1 G3) must be a job in a "
            f"shipped workflow, so the merge gate can evaluate it; missing names: {missing}"
        )

    def test_a_missing_gating_job_is_reported_by_name(self, tmp_path: Path) -> None:
        """A removed job must be named, not counted, so the repair is unambiguous."""
        workflows = tmp_path / "workflows"
        workflows.mkdir()
        (workflows / "ci.yml").write_text(
            "jobs:\n"
            "  lint:\n"
            "    name: Lint & format\n"
            "    runs-on: ubuntu-latest\n"
            "  test:\n"
            "    name: Tests\n"
            "    runs-on: ubuntu-latest\n",
            encoding="utf-8",
        )

        missing = _missing_job_names(
            workflows, ("Lint & format", "Tests", "Dependency audit (runtime)")
        )

        assert missing == ["Dependency audit (runtime)"], (
            "the check must report the absent name itself: a count cannot tell a maintainer "
            f"which gate was dropped; it reported {missing}"
        )


class TestWorkflowTokenPermissions:
    """U10 — the token is read-only by default and each escalation says so.

    A workflow that omits the block inherits the repository default, and a
    ``write`` grant above ``jobs:`` widens every job in the file, so a single
    compromised step could push (§9 least privilege).
    """

    def test_every_workflow_declares_a_read_only_default_token(self, repo_root: Path) -> None:
        """No shipped workflow may run with more than a read token by default."""
        offenders: list[str] = []
        for path in _workflow_files(repo_root / WORKFLOWS_DIRECTORY):
            grants = _root_permissions(path.read_text(encoding="utf-8"))
            if grants is None:
                offenders.append(f"{path.name}: no document-root permissions block")
                continue
            widened = sorted(
                f"{scope}: {value}" for scope, value in grants.items() if value != READ_ONLY
            )
            if widened:
                offenders.append(f"{path.name}: {widened}")

        assert offenders == [], (
            "every workflow must declare a read-only default token, so a compromised step "
            f"holds nothing it can push with (§9); offenders: {offenders}"
        )

    def test_every_write_scope_is_declared_below_the_workflow_default(
        self, repo_root: Path
    ) -> None:
        """A job that needs more than the default declares it in its own block."""
        offenders: list[str] = []
        for path in _workflow_files(repo_root / WORKFLOWS_DIRECTORY):
            widened = _write_scopes_outside_a_job(path.read_text(encoding="utf-8"))
            if widened:
                offenders.append(f"{path.name}: {widened}")

        assert offenders == [], (
            "a `write` grant above `jobs:` widens every job in the file; the job that needs "
            f"it must declare it in its own `permissions:` block (§9); offenders: {offenders}"
        )

    def test_a_root_write_scope_is_reported(self) -> None:
        """A document-root ``write`` grant is the defect this rule exists for."""
        text = "permissions:\n  contents: write\n\njobs:\n  build:\n    runs-on: ubuntu-latest\n"

        assert _write_scopes_outside_a_job(text) == ["contents: write"], (
            "a `contents: write` at the document root grants every job a push token; the "
            "reader did not report it"
        )

    def test_a_job_level_write_scope_is_not_reported(self) -> None:
        """The escalation the build job needs is legal where it is declared."""
        text = (
            "permissions:\n  contents: read\n\njobs:\n  build:\n    permissions:\n"
            "      packages: write  # push to GHCR\n    runs-on: ubuntu-latest\n"
        )

        assert _write_scopes_outside_a_job(text) == [], (
            "`packages: write` inside the job that pushes the image is the declared "
            "escalation the rule allows; the reader reported it"
        )

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                "permissions:\n  contents: read\n\njobs:\n  build:\n    runs-on: x\n",
                {"contents": "read"},
                id="read-only",
            ),
            pytest.param("permissions: {}\njobs:\n  build:\n    runs-on: x\n", {}, id="deny-all"),
            pytest.param("jobs:\n  build:\n    runs-on: x\n", None, id="absent"),
        ],
    )
    def test_the_root_permission_reader_reads_each_legal_shape(
        self, text: str, expected: dict[str, str] | None
    ) -> None:
        """A deny-all block is read-only too; an absent block is not a declaration."""
        assert _root_permissions(text) == expected, (
            f"the document-root permissions of {text!r} read as {_root_permissions(text)!r}, "
            f"not {expected!r}"
        )


class TestBuildContext:
    """U7 — the image build copies no environment file, credential or VCS metadata.

    A ``COPY . .`` that reaches ``.env`` bakes a credential into every layer, and
    a ``.git`` copy ships the whole history to every host that pulls the image,
    which is the one place a deleted secret survives (§9).
    """

    def test_the_build_definition_copies_no_secret_or_version_control_path(
        self, repo_root: Path
    ) -> None:
        """The shipped Dockerfile must trip none of the three rules."""
        refusals = _build_context_refusals((repo_root / "Dockerfile").read_text(encoding="utf-8"))

        assert refusals == [], (
            "the build definition must copy no environment file, no credential file and no "
            "version-control directory (§9); it copies "
            + ", ".join(f"{refusal.code} via `{refusal.instruction}`" for refusal in refusals)
        )

    @pytest.mark.parametrize(
        ("instruction", "code"),
        [
            pytest.param("COPY .env .", "env-file", id="env"),
            pytest.param("COPY .env.production /app/", "env-file", id="env-flavour"),
            pytest.param("ADD secrets.env /run/secrets/", "env-file", id="env-renamed"),
            pytest.param("COPY id_rsa /root/.ssh/", "credential-file", id="private-key"),
            pytest.param("COPY server.pem /etc/ssl/", "credential-file", id="certificate-key"),
            pytest.param("COPY .netrc /root/", "credential-file", id="netrc"),
            pytest.param("COPY .git ./.git", "version-control-directory", id="git"),
            pytest.param("ADD .hg /app/.hg", "version-control-directory", id="hg"),
            pytest.param(
                'COPY ["src", "./src"]\nCOPY .git ./.git',
                "version-control-directory",
                id="exec-form",
            ),
        ],
    )
    def test_each_forbidden_build_context_is_reported(self, instruction: str, code: str) -> None:
        """A planted COPY must fail the rule with the code that names the reason."""
        refusals = _build_context_refusals(f"FROM python:3.12-slim\n{instruction}\n")

        assert [refusal.code for refusal in refusals] == [code], (
            f"`{instruction}` must be reported as {code!r}; the reader reported "
            f"{[refusal.code for refusal in refusals]}"
        )

    @pytest.mark.parametrize(
        "instruction",
        [
            pytest.param("COPY src ./src", id="source-tree"),
            pytest.param("COPY pyproject.toml uv.lock ./", id="project-files"),
            pytest.param("COPY --from=uv /uv /uvx /bin/", id="from-stage"),
            pytest.param("COPY .env.example ./", id="documented-template"),
            pytest.param("COPY .github/workflows ./workflows", id="dot-github"),
        ],
    )
    def test_a_legitimate_copy_is_not_reported(self, instruction: str) -> None:
        """A rule that refuses a compliant build is as wrong as one that refuses nothing."""
        refusals = _build_context_refusals(f"FROM python:3.12-slim\n{instruction}\n")

        assert refusals == [], (
            f"`{instruction}` carries no secret and no history, so the build-context rule "
            f"must accept it; it reported {[refusal.code for refusal in refusals]}"
        )
