"""Guard specs for the dependency policy the merge gate enforces (OP-181).

Contract: `docs/CONVENTIONS.md` §8 — "**Dependencies are pinned** in ``uv.lock``;
no ``*``, no git URLs without a commit SHA; a new runtime dependency needs a line
in the PR body saying why" — §9 — "``uv.lock`` is committed and CI runs
``uv sync --frozen``; ``pip-audit`` blocks on runtime advisories" — and §10
("No new dependency without a stated reason; ``pip-audit`` clean").

The three rules are what separates a supply chain from a pile of packages, and
none of them turns a run red when it is dropped:

* a lockfile-installing workflow that re-resolves on the day a package is
  yanked produces a build nobody reproduced;
* an audit that absorbs its own exit status prints the advisory and reports
  green, which is the failure mode the non-blocking dev arm exists to avoid;
* a runtime dependency with no recorded reason is one nobody can review.

Each spec reads the artefact it polices — the lockfile, the workflow text, the
project file — and names the file and the entry a failure is about. The shipped
artefacts satisfy the install, the audit and the pinning rules, so each of those
specs is paired with a control that feeds the same reader a mutated copy and
watches exactly one property fail.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

pytestmark = pytest.mark.unit

#: The lockfile every install must resolve from.
LOCKFILE = "uv.lock"

#: The project file that records the dependency set and its reasons.
PROJECT_FILE = "pyproject.toml"

#: The workflow directory the installs and the audits are read from.
WORKFLOWS_DIRECTORY = Path(".github/workflows")

#: The check-run name of the audit that gates a merge (§10.1 G3).
RUNTIME_AUDIT_JOB_NAME = "Dependency audit (runtime)"

#: The check-run name of the audit that reports without gating (§10.1 G2 names
#: this exact check as a deliberate non-gating name, so a rename would silently
#: make it gating).
DEV_AUDIT_JOB_NAME = "Dependency audit (dev toolchain, non-blocking)"

#: The archive a job needs before ``pip-audit`` can read it.
AUDIT_TOOL = "pip-audit"

#: The flag that exports the runtime set alone, never the toolchain group.
RUNTIME_ONLY_EXPORT = "--no-dev"

#: The flags that would let a runtime advisory pass instead of failing the job.
AUDIT_IGNORE_FLAGS: tuple[str, ...] = ("--ignore-vuln", "--ignore", "--disable", "--skip", "-i ")

#: One ``uv sync`` or ``uv run`` command, anchored on the subcommand so ``uvx``
#: and ``uv export`` are not read as an install.
_UV_INSTALL = re.compile(r"\buv\s+(?:sync|run)\b")

#: A requirement's name, then its specifier, marker or direct reference.
_REQUIREMENT = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<rest>.*)$")

#: A content-addressed revision a direct reference may pin: a 40-hex commit or a
#: ``sha256:``/``#sha256=`` digests' 64-hex value.
_PINNED_REVISION = re.compile(r"(?:@|#sha256=|sha256:)[0-9a-f]{40,64}\b")

#: A direct reference to something other than an index: a VCS URL, an archive
#: URL or a local path. None of them is covered by ``uv.lock``'s index pin.
_DIRECT_REFERENCE = re.compile(r"@\s*(?:git\+|https?://|file:|\.{0,2}/)")

#: A job key under ``jobs:``, at the block's own two-space depth.
_JOB_KEY = re.compile(r"^  (?P<key>[A-Za-z0-9_-]+):")

#: The check-run name a job declares at its own four-space depth.
_JOB_NAME = re.compile(r"^    name:[ \t]*(?P<name>\S.*?)[ \t]*$")

#: A job- or step-level failure tolerance, at any depth below the job key.
_CONTINUE_ON_ERROR = re.compile(r"^\s+continue-on-error:[ \t]*(?P<value>\S+)")

#: The comment marker that turns a dependency line into a reasoned declaration.
_COMMENT = "#"

#: A reason shorter than this many words is not a reason (§8: it must say why).
MINIMUM_REASON_WORDS = 2


@dataclass(frozen=True)
class JobDeclaration:
    """One workflow job, with the text that declares it.

    Attributes:
        source: The workflow file's name.
        job_id: The job's key under ``jobs:``.
        name: The check-run name the job reports.
        body: The job's own lines, as written.

    """

    source: str
    job_id: str
    name: str
    body: list[str]


def _workflow_files(workflows: Path) -> list[Path]:
    """Return every workflow file under ``workflows``, in name order.

    Args:
        workflows: The workflow directory.

    Returns:
        The ``*.yml`` and ``*.yaml`` files, sorted.

    """
    return sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")])


def _declared_jobs(workflows: Path) -> dict[str, JobDeclaration]:
    """Return every job of every workflow, keyed by the check-run name it reports.

    A job key sits at two spaces and the name it reports at four, so a name
    nested deeper — a step, a matrix entry — never becomes a job.

    Args:
        workflows: The workflow directory.

    Returns:
        One entry per job, keyed by its reported name.

    """
    jobs: dict[str, JobDeclaration] = {}
    for path in _workflow_files(workflows):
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
            jobs[name] = JobDeclaration(source=path.name, job_id=declared_id, name=name, body=lines)
    return jobs


def _pip_audit_lines(body: list[str]) -> list[str]:
    """Return the job lines that run ``pip-audit``.

    A step's ``name:`` may say ``pip-audit`` without running it, so only the
    lines that invoke the tool count: a command line, or a ``run:`` body line.

    Args:
        body: The job's own lines.

    Returns:
        The invocation lines, as written.

    """
    return [
        line
        for line in body
        if AUDIT_TOOL in line
        and not line.strip().startswith("#")
        and not line.strip().removeprefix("- ").startswith("name:")
    ]


def _absorbs_its_status(line: str) -> bool:
    """Report whether a command hands its exit status to another one.

    Args:
        line: One shell line.

    Returns:
        True when a pipe, an ``||`` chain or a trailing ``;`` follows the tool.

    """
    return "||" in line or "|" in line or line.strip().endswith(";")


def _continue_on_error(body: list[str]) -> list[str]:
    """Return every ``continue-on-error`` a job or its steps declare.

    Args:
        body: The job's own lines.

    Returns:
        The declarations, as written.

    """
    return [line.strip() for line in body if _CONTINUE_ON_ERROR.match(line) is not None]


def _audit_refusals(body: list[str]) -> dict[str, str]:
    """Report every way a gating audit stops gating.

    Args:
        body: The runtime audit job's lines.

    Returns:
        Violation code to detail; empty for an audit that fails on an advisory.

    """
    refusals: dict[str, str] = {}
    invocations = _pip_audit_lines(body)
    if not invocations:
        refusals["no-invocation"] = "the job runs no pip-audit command, so it audits nothing"
        return refusals
    tolerant = _continue_on_error(body)
    if tolerant:
        refusals["continue-on-error"] = (
            "a gating audit must not tolerate its own failure, got " + ", ".join(tolerant)
        )
    absorbed = [line.strip() for line in invocations if _absorbs_its_status(line)]
    if absorbed:
        refusals["absorbed-status"] = (
            "the advisory report is discarded with the command's exit status, so a runtime "
            f"advisory reports green; got {absorbed}"
        )
    ignored = [flag for line in invocations for flag in AUDIT_IGNORE_FLAGS if flag in line]
    if ignored:
        refusals["ignore-list"] = (
            "an ignore list turns a known advisory into a pass instead of a review decision; "
            f"got {sorted(set(ignored))}"
        )
    return refusals


def _dev_audit_refusals(body: list[str]) -> dict[str, str]:
    """Report every way the non-blocking audit stops reporting.

    The dev arm is allowed to pass on an advisory — that is its purpose — but
    only when it prints the report first, so the finding stays visible in the
    job log (§10.1 G2 names it deliberately non-gating).

    Args:
        body: The dev audit job's lines.

    Returns:
        Violation code to detail; empty for a report-only dev audit.

    """
    invocations = _pip_audit_lines(body)
    if not invocations:
        return {"no-invocation": "the dev job runs no pip-audit command, so it reports nothing"}
    tolerated = _continue_on_error(body)
    absorbed = all(_absorbs_its_status(line) for line in invocations)
    if not tolerated and not absorbed:
        return {
            "gating": "the dev audit fails the build on a dev-only advisory, which is the "
            "measured failure mode the non-blocking arm exists to prevent"
        }
    return {}


def _install_lines(workflows: Path) -> list[tuple[str, int, str]]:
    """Return every ``uv sync``/``uv run`` line of every workflow.

    Args:
        workflows: The workflow directory.

    Returns:
        One ``(file, line number, text)`` entry per install command, comments
        excluded because the shell never runs them.

    """
    installs: list[tuple[str, int, str]] = []
    for path in _workflow_files(workflows):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip().startswith("#"):
                continue
            if _UV_INSTALL.search(line):
                installs.append((path.name, number, line.strip()))
    return installs


def _unfrozen_installs(workflows: Path) -> list[str]:
    """Return one ``file:line: command`` line per install that may re-resolve.

    Args:
        workflows: The workflow directory.

    Returns:
        The offending commands, formatted for a failure message.

    """
    return [
        f"{source}:{number}: {command}"
        for source, number, command in _install_lines(workflows)
        if "--frozen" not in command
    ]


def _document(repo_root: Path) -> dict[str, object]:
    """Parse the project file.

    Args:
        repo_root: Repository root.

    Returns:
        The parsed document as plain data.

    """
    path = repo_root / PROJECT_FILE

    assert path.is_file(), f"{PROJECT_FILE} must exist at the repository root"
    return cast("dict[str, object]", tomllib.loads(path.read_text(encoding="utf-8")))


def _string_items(value: object, *, where: str) -> list[str]:
    """Return a TOML array of strings, failing on a missing or mixed array.

    Args:
        value: The parsed value.
        where: Dotted path used in the failure message.

    Returns:
        The array items.

    """
    assert isinstance(value, list), f"{where} must be a TOML array"
    items: list[str] = []
    for item in value:
        assert isinstance(item, str), f"{where} must hold strings only, got {item!r}"
        items.append(item)
    return items


def _requirement_groups(document: Mapping[str, object]) -> list[tuple[str, list[str]]]:
    """Return every declared requirement group with its dotted path.

    Args:
        document: The parsed project file.

    Returns:
        One ``(table path, requirements)`` entry per group, in document order.

    """
    groups: list[tuple[str, list[str]]] = []
    project = document.get("project")
    if isinstance(project, Mapping):
        dependencies = project.get("dependencies")
        if dependencies is not None:
            groups.append(
                ("project.dependencies", _string_items(dependencies, where="project.dependencies"))
            )
        extras = project.get("optional-dependencies")
        if isinstance(extras, Mapping):
            for name, value in extras.items():
                where = f"project.optional-dependencies.{name}"
                groups.append((where, _string_items(value, where=where)))
    dev = document.get("dependency-groups")
    if isinstance(dev, Mapping):
        for name, value in dev.items():
            where = f"dependency-groups.{name}"
            groups.append((where, _string_items(value, where=where)))
    return groups


def _requirement_refusal(requirement: str) -> str | None:
    """Return the reason one requirement is unpinned, or ``None`` when it is pinned.

    Two shapes float: a wildcard specifier, which matches whatever the index
    serves next, and a direct reference with no revision, which ``uv.lock``
    cannot pin to a commit or a digest.

    Args:
        requirement: One requirement string, as written in the project file.

    Returns:
        The refusal detail, or ``None``.

    """
    match = _REQUIREMENT.match(requirement)
    assert match is not None, f"{requirement!r} is not a requirement at all"
    rest = match.group("rest")
    if "*" in rest:
        return "wildcard specifier"
    if _DIRECT_REFERENCE.search(rest) and _PINNED_REVISION.search(rest) is None:
        return "direct reference with no commit or digest"
    return None


def _unpinned_requirements(document: Mapping[str, object]) -> list[str]:
    """Return one ``table: requirement (reason)`` entry per unpinned dependency.

    Args:
        document: The parsed project file.

    Returns:
        The offending entries, formatted for a failure message.

    """
    return [
        f"{where}: {requirement} ({reason})"
        for where, requirements in _requirement_groups(document)
        for requirement in requirements
        if (reason := _requirement_refusal(requirement)) is not None
    ]


def _trailing_reason(line: str) -> str | None:
    """Return the comment that follows a quoted dependency declaration.

    The comment starts after the last quote of the requirement, so a ``#``
    inside a URL fragment is never read as prose.

    Args:
        line: One declaration line, as written.

    Returns:
        The comment text, stripped, or ``None`` when the line carries none.

    """
    quote = line.rfind('"')
    tail = line[quote + 1 :]
    if _COMMENT not in tail:
        return None
    return tail.split(_COMMENT, 1)[1].strip()


def _unreasoned_dependencies(text: str) -> list[str]:
    """Return the ``[project]`` dependencies that record no reason.

    A reason is a trailing comment on the declaration line, or a comment line
    directly above it. A comment above one entry never reasons the entry below
    it, so appending a dependency under an existing reason cannot pass (§8).

    Args:
        text: The project file, as written.

    Returns:
        The unreasoned declarations, without their trailing comma.

    """
    unreasoned: list[str] = []
    previous = ""
    inside = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not inside:
            inside = stripped.startswith("dependencies = [")
            previous = ""
            continue
        if stripped.startswith("]"):
            break
        if not stripped:
            continue
        if stripped.startswith(_COMMENT):
            previous = stripped
            continue
        reason = _trailing_reason(raw_line)
        reasoned_above = previous.startswith(_COMMENT) and (
            len(previous.lstrip(_COMMENT).split()) >= MINIMUM_REASON_WORDS
        )
        reasoned_below = reason is not None and len(reason.split()) >= MINIMUM_REASON_WORDS
        if not reasoned_above and not reasoned_below:
            unreasoned.append(_declared_requirement(stripped))
        previous = stripped
    return unreasoned


def _declared_requirement(line: str) -> str:
    """Return the requirement a declaration line names, without quotes or comment.

    Args:
        line: One stripped declaration line, e.g. ``"httpx>=0.29.0",  # the client``.

    Returns:
        The requirement text the message reports, e.g. ``httpx>=0.29.0``.

    """
    declaration = line.split(" #", 1)[0].strip().rstrip(",").strip()
    if len(declaration) >= 2 and declaration.startswith('"') and declaration.endswith('"'):
        return declaration[1:-1]
    return declaration


class TestLockfileDiscipline:
    """U3 — the lockfile is committed and every install resolves from it.

    A CI install that may re-lock builds a tree nobody reviewed, and a lockfile
    that is not committed cannot pin anything at all (§8, §9).
    """

    def test_the_lockfile_is_committed(self, repo_root: Path) -> None:
        """``uv.lock`` must exist, hold a resolution, and not be ignored."""
        lockfile = repo_root / LOCKFILE

        assert lockfile.is_file(), (
            f"{LOCKFILE} must be committed: it is the only pin the runtime and the audits "
            "agree on (§9)"
        )
        text = lockfile.read_text(encoding="utf-8")

        assert "[[package]]" in text, (
            f"{LOCKFILE} must hold a resolved package set, not an empty stub; it declares no "
            "package at all"
        )
        ignored = [
            line.strip()
            for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
            if line.strip() in {LOCKFILE, "*.lock", "uv.lock"}
        ]

        assert ignored == [], (
            f"{LOCKFILE} must stay in version control, so .gitignore may not name it; it "
            f"ignores {ignored}"
        )

    def test_every_workflow_install_is_frozen(self, repo_root: Path) -> None:
        """No workflow may run ``uv sync`` or ``uv run`` without ``--frozen``."""
        unfrozen = _unfrozen_installs(repo_root / WORKFLOWS_DIRECTORY)

        assert unfrozen == [], (
            "every install in CI must resolve strictly from uv.lock (§9): without --frozen a "
            "run silently re-locks, so the tree that is tested is not the tree that was "
            "reviewed; unfrozen commands: " + ", ".join(unfrozen)
        )

    @pytest.mark.parametrize(
        ("command", "permitted"),
        [
            pytest.param("uv sync --frozen", True, id="sync-frozen"),
            pytest.param("uv run --frozen pytest -q", True, id="run-frozen"),
            pytest.param("uv sync", False, id="sync"),
            pytest.param("uv run pytest -q", False, id="run"),
            pytest.param("uv run python -m pytest", False, id="run-python"),
            pytest.param("uvx pip-audit -r requirements.txt", True, id="uvx-is-not-an-install"),
            pytest.param("uv export --frozen --no-dev", True, id="export"),
        ],
    )
    def test_the_frozen_rule_reads_each_install_shape(
        self, tmp_path: Path, command: str, permitted: bool
    ) -> None:
        """The rule must judge an install, not every command that starts with ``uv``."""
        workflows = tmp_path / "workflows"
        workflows.mkdir()
        (workflows / "sample.yml").write_text(
            f"jobs:\n  build:\n    steps:\n      - run: {command}\n", encoding="utf-8"
        )

        unfrozen = _unfrozen_installs(workflows)

        assert (unfrozen == []) is permitted, (
            f"the rule read `{command}` as {'permitted' if permitted else 'unfrozen'}, but the "
            f"command's own shape must decide; it reported {unfrozen}"
        )

    def test_no_dependency_is_unpinned(self, repo_root: Path) -> None:
        """No group may use a wildcard or a direct reference with no revision."""
        unpinned = _unpinned_requirements(_document(repo_root))

        assert unpinned == [], (
            "every requirement must be resolvable to one version (§8): no `*` and no git or "
            "archive URL without a commit or a digest; unpinned: " + ", ".join(unpinned)
        )

    @pytest.mark.parametrize(
        ("requirement", "refusal"),
        [
            pytest.param("httpx>=0.29.0", None, id="range"),
            pytest.param("numpy==2.5.*", "wildcard specifier", id="wildcard"),
            pytest.param(
                "worker @ git+https://github.com/yahodu/openpic-worker",
                "direct reference with no commit or digest",
                id="git-without-commit",
            ),
            pytest.param(
                "worker @ https://example.test/worker-1.0-py3-none-any.whl",
                "direct reference with no commit or digest",
                id="archive-without-digest",
            ),
            pytest.param(
                "worker @ git+https://github.com/yahodu/openpic-worker@"
                "3d3c42e5aac5ba805825da76410c181273ba90b1",
                None,
                id="git-with-commit",
            ),
            pytest.param(
                "worker @ https://example.test/worker-1.0-py3-none-any.whl#sha256="
                "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb",
                None,
                id="archive-with-digest",
            ),
        ],
    )
    def test_the_unpinned_rule_reads_each_requirement_shape(
        self, requirement: str, refusal: str | None
    ) -> None:
        """The shipped shapes must stay legal; the floating ones must be refused."""
        assert _requirement_refusal(requirement) == refusal, (
            f"{requirement!r} must read as {refusal!r}, got {_requirement_refusal(requirement)!r}"
        )


class TestDependencyAudit:
    """U4 — the runtime audit gates and the dev audit reports without gating.

    A gating audit that absorbs its exit status prints the advisory and reports
    green; a dev audit that gates reddens every pull request for a toolchain
    advisory nobody can fix. Both failures are silent, so both are pinned (§10).
    """

    def test_the_runtime_audit_is_present_and_fails_on_an_advisory(self, repo_root: Path) -> None:
        """The runtime job must run pip-audit and keep its exit status."""
        jobs = _declared_jobs(repo_root / WORKFLOWS_DIRECTORY)
        audit = jobs.get(RUNTIME_AUDIT_JOB_NAME)

        assert audit is not None, (
            f"the merge gate requires the {RUNTIME_AUDIT_JOB_NAME!r} check (§10.1 G3), so a "
            f"workflow must declare it; the shipped jobs are {sorted(jobs)}"
        )
        refusals = _audit_refusals(audit.body)

        assert refusals == {}, (
            f"the runtime audit in {audit.source} must fail on an advisory: an absorbed exit "
            "status, an ignore list or a tolerated failure turns a supply-chain incident into "
            f"a green run; found {refusals}"
        )

    def test_the_runtime_audit_covers_the_shipped_dependencies_only(self, repo_root: Path) -> None:
        """Auditing the dev toolchain too would fail the gate on an unfixable advisory."""
        jobs = _declared_jobs(repo_root / WORKFLOWS_DIRECTORY)
        audit = jobs[RUNTIME_AUDIT_JOB_NAME]
        exports = [
            line.strip()
            for line in audit.body
            if "uv export" in line and not line.strip().startswith("#")
        ]

        assert exports, (
            f"the runtime audit in {audit.source} must export the runtime requirement set, or "
            "pip-audit has nothing to read"
        )
        assert all(RUNTIME_ONLY_EXPORT in line for line in exports), (
            "the runtime audit must export with "
            f"{RUNTIME_ONLY_EXPORT!r}, so a dev-only advisory never fails the gate; it exports "
            f"{exports}"
        )

    def test_the_dev_audit_reports_without_gating(self, repo_root: Path) -> None:
        """The dev arm must print its findings and stay green."""
        jobs = _declared_jobs(repo_root / WORKFLOWS_DIRECTORY)
        audit = jobs.get(DEV_AUDIT_JOB_NAME)

        assert audit is not None, (
            "the dev toolchain needs its own non-blocking audit, named "
            f"{DEV_AUDIT_JOB_NAME!r} so §10.1 G2 keeps it out of the gating set; the shipped "
            f"jobs are {sorted(jobs)}"
        )
        refusals = _dev_audit_refusals(audit.body)

        assert refusals == {}, (
            f"the dev audit in {audit.source} must report a dev-only advisory without failing "
            f"the merge; found {refusals}"
        )

    def test_a_runtime_audit_that_absorbs_its_status_is_refused(self) -> None:
        """``|| true`` after pip-audit is the measured way a gate stops gating."""
        body = [
            "    steps:",
            "      - name: pip-audit",
            "        run: uvx pip-audit -r requirements.txt --desc || true",
        ]

        refusals = _audit_refusals(body)

        assert "absorbed-status" in refusals, (
            "a pip-audit whose failure is absorbed must be refused; the reader reported "
            f"{sorted(refusals)}"
        )

    def test_a_runtime_audit_with_an_ignore_list_is_refused(self) -> None:
        """An ignore list hides a known advisory instead of requiring a decision."""
        body = [
            "    steps:",
            "      - name: pip-audit",
            "        run: uvx pip-audit -r requirements.txt --ignore-vuln GHSA-xxxx-yyyy-zzzz",
        ]

        refusals = _audit_refusals(body)

        assert "ignore-list" in refusals, (
            "an audit that ignores a vulnerability id must be refused; the reader reported "
            f"{sorted(refusals)}"
        )

    def test_a_tolerated_runtime_failure_is_refused(self) -> None:
        """``continue-on-error`` publishes a green check-run over a red audit."""
        body = [
            "    continue-on-error: true",
            "    steps:",
            "      - name: pip-audit",
            "        run: uvx pip-audit -r requirements.txt",
        ]

        refusals = _audit_refusals(body)

        assert "continue-on-error" in refusals, (
            "a gating audit that tolerates its own failure must be refused; the reader "
            f"reported {sorted(refusals)}"
        )

    def test_the_dev_absorber_is_not_refused(self) -> None:
        """The same ``|| true`` is the point of the dev arm, so it must pass there."""
        body = [
            "    steps:",
            "      - name: pip-audit (dev + runtime, non-blocking)",
            "        run: uvx pip-audit -r requirements-all.txt --desc || true",
        ]

        assert _dev_audit_refusals(body) == {}, (
            "the dev arm exists to report an advisory without failing the build; the reader "
            f"refused it: {_dev_audit_refusals(body)}"
        )


class TestDependencyReasons:
    """U6 — every runtime dependency records why it is there (§8, §10).

    A dependency with no recorded reason is one nobody can review, and the
    review that admitted it is the only place the reason ever existed.
    """

    def test_every_runtime_dependency_records_a_reason(self, repo_root: Path) -> None:
        """Each ``[project]`` dependency needs a comment of its own."""
        unreasoned = _unreasoned_dependencies(
            (repo_root / PROJECT_FILE).read_text(encoding="utf-8")
        )

        assert unreasoned == [], (
            "every runtime dependency in [project].dependencies must record why it ships — "
            "a comment on its own line or directly above it (§8: a new dependency needs a "
            f"stated reason); these record none: {unreasoned}"
        )

    @pytest.mark.parametrize(
        ("declaration", "unreasoned"),
        [
            pytest.param(
                '    "httpx>=0.29.0",  # the HTTP client every adapter uses\n',
                [],
                id="trailing-comment",
            ),
            pytest.param(
                "    # The document store's driver: the adapter imports it at runtime.\n"
                '    "pymongo>=4.9",\n',
                [],
                id="comment-above",
            ),
            pytest.param('    "httpx>=0.29.0",\n', ["httpx>=0.29.0"], id="no-comment"),
            pytest.param('    "httpx>=0.29.0",  # needed\n', ["httpx>=0.29.0"], id="one-word"),
            pytest.param(
                '    "httpx>=0.29.0",\n    "pillow>=13",\n',
                ["httpx>=0.29.0", "pillow>=13"],
                id="two-entries",
            ),
            pytest.param(
                "    # A reason that belongs to the entry above only.\n"
                '    "httpx>=0.29.0",\n'
                '    "pillow>=13",\n',
                ["pillow>=13"],
                id="comment-reasons-one-entry",
            ),
        ],
    )
    def test_the_reason_reader_reads_each_declaration_shape(
        self, declaration: str, unreasoned: list[str]
    ) -> None:
        """A comment reasons one entry, and only when it says enough to be a reason."""
        text = f"[project]\ndependencies = [\n{declaration}]\n"

        assert _unreasoned_dependencies(text) == unreasoned, (
            f"the entries of {declaration!r} must read as {unreasoned}, got "
            f"{_unreasoned_dependencies(text)}"
        )
