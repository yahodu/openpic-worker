"""Guard specs that the merge gate builds the image this repository ships.

Contract: `docs/CONVENTIONS.md` §9 — "**Supply chain.** ``uv.lock`` is committed
and CI runs ``uv sync --frozen``; ``pip-audit`` blocks on runtime advisories;
``gitleaks`` scans every PR; workflow actions are pinned to full commit SHAs" —
and §10.1 G3, the gating name set the merge gate evaluates, plus §10's
Definition of Done: the gate prints PASS against the head, so a check that never
fails is not a gate.

Why this module exists: nothing that gated a pull request built the
``Dockerfile``. `CI / Integration (compose stack)` starts the four backing
services only, and the one ``docker build`` sat in ``cd.yml`` on ``push`` to
``main`` — after the merge. Measured on dependabot PR #229: a base image bumped
from ``python:3.12-slim`` to ``python:3.15-slim`` made ``uv sync --frozen
--no-dev`` fail inside the image while every gating name on that head reported
SUCCESS, and the PR was closed by hand.

A ``Dockerfile`` that cannot build is a merge blocker, not a CD-only surprise, so
the build must be a ``run:`` step of a workflow that reports on the
``pull_request`` head. Two classes cover it: the workflow assertion (here, in the
hermetic unit layer) and the real build
(``tests/integration/test_worker_image_build.py``, marked ``integration`` because
it needs a Docker daemon).

The workflow is read as text, not parsed as YAML: ``pyyaml`` is not a dependency
of this project, and the shapes these specs read — a ``run:`` script, the ``on:``
trigger block, a ``FROM`` instruction — are the shapes the readers below cover. A
shape a reader cannot read is reported by the spec that owns it, never silently
skipped: an unreadable ``requires-python`` clause and an unversioned ``python``
base image are both offenders, not passes.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The directory holding the shipped workflows.
WORKFLOWS_DIRECTORY = ".github/workflows"

#: The build definition the shipped image is built from, relative to the root.
DOCKERFILE = "Dockerfile"

#: The project file that declares the interpreter range the image must satisfy.
PYPROJECT = "pyproject.toml"

#: One ``run:`` key of a workflow step, with the indentation that places it.
_RUN_KEY = re.compile(r"^(?P<indent> +)(?:- +)?run:(?P<value>.*)$")

#: One document-root key, and the inline value it carries.
_ROOT_KEY = re.compile(r"^(?P<key>[A-Za-z_][\w-]*):(?P<value>.*)$")

#: A container build at command position. The alternatives are the shell
#: separators and keywords that start a command, so a build that runs inside an
#: ``if``/``then`` block is read and a mention inside a quoted ``echo`` is not:
#: in ``echo "docker build ."`` the token is preceded by a quote, which is none of
#: the openers below. ``buildx build`` is the same build behind the plugin.
_BUILD_COMMAND = re.compile(
    r"(?:^|[;&|({]|\bthen\b|\bdo\b|\belse\b)\s*(?:sudo\s+)?docker\s+"
    r"(?P<subcommand>buildx\s+build|build)\b(?P<arguments>[^;&|\n]*)",
    re.MULTILINE,
)

#: The ``--file`` option in both its short and long spellings, ``=`` or space
#: separated. ``docker build`` defaults to ``./Dockerfile``, so its absence is
#: the shipped file too.
_FILE_OPTION = re.compile(r"(?:--file|-f)(?:=|\s+)(?P<path>[^\s]+)")

#: The tokens that name the repository root as a build context. A build of any
#: other directory is not a build of this repository's image.
_ROOT_CONTEXT_TOKENS = frozenset({".", "./"})

#: ``--push`` on a ``buildx build``, and an output that exports straight to a
#: registry. Either one turns the gate into a publisher, which is ``cd.yml``'s
#: job and needs credentials no pull-request run has.
_PUSH_FLAG = re.compile(r"--push(?:=|\s|$)")
_REGISTRY_OUTPUT = re.compile(r"(?:--output|-o)(?:=|\s+)\S*(?:registry|push=true)")

#: One ``FROM`` instruction, with any ``--platform`` style option skipped.
_FROM_INSTRUCTION = re.compile(r"^\s*FROM\s+(?:--\S+\s+)*(?P<reference>\S+)", re.MULTILINE)

#: The official Python image, under either of its two spelled names.
_DOCKER_PYTHON_REPOSITORY = re.compile(r"^(?:docker\.io/)?(?:library/)?python$")

#: The ``X.Y`` a base image tag names, which is the interpreter it ships.
_TAG_MINOR = re.compile(r"(?<![0-9.])(?P<major>\d+)\.(?P<minor>\d+)(?![0-9])")

#: The interpreter minors the requirement reader judges. Anything outside this
#: window is outside the range any supported Python image names today.
_CANDIDATE_MINORS: tuple[tuple[int, int], ...] = tuple((3, minor) for minor in range(8, 21))

#: One clause of a PEP 440 requirement, at minor granularity. The patch segment is
#: read so ``~=3.12.1`` and ``==3.12.*`` are recognised, but every judgement is
#: made on ``X.Y``: that is what a base image tag names.
_REQUIREMENT_CLAUSE = re.compile(
    r"^\s*(?P<operator>~=|==|!=|>=|<=|>|<)\s*(?P<major>\d+)\.(?P<minor>\d+)"
    r"(?:\.(?P<patch>\d+|\*))?(?:\.[\d*]+)*\s*$"
)


@dataclass(frozen=True)
class ImageBuild:
    """One ``docker build`` of the shipped build definition, located.

    Attributes:
        source: The workflow file's name.
        line: The one-based line of the ``run:`` key that carries the command.
        command: The command as written, from ``docker`` to the end of the line.

    """

    source: str
    line: int
    command: str


@dataclass(frozen=True)
class PythonBaseImage:
    """One base image that claims to be an official Python image.

    Attributes:
        reference: The image reference as written, digest included.
        minor: The ``(major, minor)`` its tag names, or ``None`` when the tag
            names no interpreter.

    """

    reference: str
    minor: tuple[int, int] | None


@dataclass(frozen=True)
class PythonRequirement:
    """The interpreter minors a ``requires-python`` value accepts.

    Attributes:
        accepted: The accepted ``(major, minor)`` pairs, from the candidate window.
        unsupported: The clauses the reader could not judge, in source order. A
            non-empty value fails the spec that owns it: a requirement the reader
            cannot read must never be read as satisfied.

    """

    accepted: frozenset[tuple[int, int]]
    unsupported: tuple[str, ...]


def _workflow_files(workflows: Path) -> list[Path]:
    """Return every workflow file under ``workflows``, in name order.

    Args:
        workflows: The workflow directory.

    Returns:
        The ``*.yml`` and ``*.yaml`` files, sorted, so two runs read the same
        order.

    """
    return sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")])


def _join_continuations(lines: list[str]) -> str:
    """Join backslash continuations and keep every other line separate.

    A ``docker build`` split over three lines must reach the build reader as one
    command, or the build context on the last line is never seen.

    Args:
        lines: The stripped lines of one script, comments already removed.

    Returns:
        The script with continuations joined, one command per line.

    """
    joined: list[str] = []
    buffer = ""
    for line in lines:
        buffer = f"{buffer} {line}".strip() if buffer else line
        if buffer.endswith("\\"):
            buffer = buffer[:-1].rstrip()
            continue
        joined.append(buffer)
        buffer = ""
    if buffer:
        joined.append(buffer)
    return "\n".join(joined)


def _run_scripts(text: str) -> list[tuple[int, str]]:
    """Collect the shell script of every ``run:`` step of a workflow file.

    Args:
        text: Workflow YAML as written.

    Returns:
        One ``(line, script)`` entry per ``run:`` step, where ``line`` is the
        one-based line of the ``run:`` key, in file order.

    """
    lines = text.splitlines()
    scripts: list[tuple[int, str]] = []
    index = 0
    while index < len(lines):
        match = _RUN_KEY.match(lines[index])
        if match is None:
            index += 1
            continue

        indent = len(match.group("indent"))
        inline = match.group("value").strip()
        start = index + 1
        index += 1

        if inline and inline not in {"|", ">", "|-", ">-", "|+", ">+"}:
            scripts.append((start, _join_continuations([inline])))
            continue

        block: list[str] = []
        while index < len(lines):
            candidate = lines[index]
            if candidate.strip() and (len(candidate) - len(candidate.lstrip())) <= indent:
                break
            block.append(candidate.strip())
            index += 1

        kept = [line for line in block if line and not line.startswith("#")]
        scripts.append((start, _join_continuations(kept)))

    return scripts


def _triggers_on_pull_request(text: str) -> bool:
    """Report whether a workflow's ``on:`` block selects ``pull_request``.

    Args:
        text: Workflow YAML as written.

    Returns:
        True for the block form and for the inline flow list.

    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        root = _ROOT_KEY.match(line)
        if root is None or root.group("key") != "on":
            continue

        inline = root.group("value").strip()
        if inline:
            return "pull_request" in inline

        for candidate in lines[index + 1 :]:
            stripped = candidate.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if not candidate.startswith((" ", "\t")):
                return False
            if stripped.split(":", 1)[0].strip("\"'") == "pull_request":
                return True
        return False

    return False


def _targets_shipped_dockerfile(arguments: str) -> bool:
    """Report whether one build's arguments build the shipped ``Dockerfile``.

    Args:
        arguments: Everything after ``docker build``/``docker buildx build``.

    Returns:
        True when the context is the repository root and the build definition is
        the shipped ``Dockerfile``, whether named by ``--file`` or defaulted.

    """
    tokens = arguments.split()
    if not any(token in _ROOT_CONTEXT_TOKENS for token in tokens):
        return False

    file_option = _FILE_OPTION.search(arguments)
    if file_option is None:
        return True

    return file_option.group("path").strip("\"'") in {DOCKERFILE, f"./{DOCKERFILE}"}


def _pushes(command: str) -> bool:
    """Report whether one build exports to a registry.

    Args:
        command: The build command as written.

    Returns:
        True for ``--push`` and for a registry or pushed output target.

    """
    return _PUSH_FLAG.search(command) is not None or _REGISTRY_OUTPUT.search(command) is not None


def _pull_request_image_builds(workflows: Path) -> list[ImageBuild]:
    """Return every shipped-image build a pull-request workflow runs.

    A workflow that does not select ``pull_request`` is skipped, which is what
    keeps `cd.yml`'s ``push``-to-``main`` build from satisfying the pin: it runs
    after the merge, when the gate can no longer block anything.

    Args:
        workflows: The workflow directory.

    Returns:
        One entry per qualifying build, in file and line order.

    """
    builds: list[ImageBuild] = []
    for path in _workflow_files(workflows):
        text = path.read_text(encoding="utf-8")
        if not _triggers_on_pull_request(text):
            continue
        for line, script in _run_scripts(text):
            for match in _BUILD_COMMAND.finditer(script):
                if not _targets_shipped_dockerfile(match.group("arguments")):
                    continue
                builds.append(
                    ImageBuild(source=path.name, line=line, command=match.group(0).strip())
                )
    return builds


def _python_base_images(text: str) -> list[PythonBaseImage]:
    """Return every ``FROM`` reference whose repository is the official Python image.

    Args:
        text: The build definition as written.

    Returns:
        One entry per such ``FROM`` instruction, in file order.

    """
    images: list[PythonBaseImage] = []
    for match in _FROM_INSTRUCTION.finditer(text):
        reference = match.group("reference")
        name = reference.partition("@")[0]
        repository, separator, tag = name.rpartition(":")
        if not separator:
            repository, tag = name, ""

        if _DOCKER_PYTHON_REPOSITORY.match(repository) is None:
            continue

        minor = _TAG_MINOR.search(tag)
        images.append(
            PythonBaseImage(
                reference=reference,
                minor=(int(minor.group("major")), int(minor.group("minor"))) if minor else None,
            )
        )
    return images


def _python_requirement(requires_python: str) -> PythonRequirement:
    """Read a ``requires-python`` value into the minors it accepts.

    Args:
        requires_python: The requirement as written, e.g. ``>=3.12,<3.13``.

    Returns:
        The accepted minors and every clause the reader could not judge.

    """
    accepted: set[tuple[int, int]] = set(_CANDIDATE_MINORS)
    unsupported: list[str] = []

    for clause in requires_python.split(","):
        if not clause.strip():
            continue

        match = _REQUIREMENT_CLAUSE.match(clause)
        if match is None:
            unsupported.append(clause.strip())
            continue

        operator = match.group("operator")
        candidate = (int(match.group("major")), int(match.group("minor")))

        if operator == "==":
            accepted &= {candidate}
        elif operator == "!=":
            accepted.discard(candidate)
        elif operator == ">=":
            accepted = {value for value in accepted if value >= candidate}
        elif operator == ">":
            accepted = {value for value in accepted if value > candidate}
        elif operator == "<=":
            accepted = {value for value in accepted if value <= candidate}
        elif operator == "<":
            accepted = {value for value in accepted if value < candidate}
        else:  # "~=" accepts the minor it names and nothing above it.
            accepted = {value for value in accepted if value == candidate}

    return PythonRequirement(accepted=frozenset(accepted), unsupported=tuple(unsupported))


def _requires_python(repo_root: Path) -> str:
    """Return the interpreter range the project declares.

    Args:
        repo_root: The repository root.

    Returns:
        The ``requires-python`` value as written.

    """
    document = tomllib.loads((repo_root / PYPROJECT).read_text(encoding="utf-8"))
    project = document.get("project")
    assert isinstance(project, dict), f"{PYPROJECT} must keep a [project] table"
    requires_python = project.get("requires-python")
    assert isinstance(requires_python, str), (
        f"{PYPROJECT} [project] must keep a requires-python string; it declares "
        f"{requires_python!r}, so the base image cannot be judged against it"
    )
    return requires_python


class TestTheGateBuildsTheImage:
    """The untouched defect — no check that gates a pull request builds the image.

    The measured harm is a green rollup on a head that cannot build: every name
    reports SUCCESS because the build is not one of the names. The spec below is
    the property that closes it, and it is deliberately name-agnostic: it does
    not pin a job id or a check-run name, because the GREEN card chooses one and
    a new gating name needs the owner's ``Consumes`` ADR number before it is
    registered in §10.1 G3. Whichever job carries the build, the pin reads the
    command it runs.
    """

    def test_a_pull_request_workflow_builds_the_shipped_worker_image(self, repo_root: Path) -> None:
        """Some workflow that reports on a PR head must build ``./Dockerfile``."""
        workflows = repo_root / WORKFLOWS_DIRECTORY
        buildable = _pull_request_image_builds(workflows)

        assert buildable, (
            "no workflow that runs on a pull_request builds the image this repository "
            f"ships: no `docker build` of ./{DOCKERFILE} is a `run:` command of "
            f"{[path.name for path in _workflow_files(workflows)]}. A build that runs only "
            "on `push` to main (cd.yml) happens after the merge, so a Dockerfile that "
            "cannot build — a base image outside requires-python, a lockfile that no longer "
            "resolves — merges green and is discovered by CD. The image build must be a "
            "gating step on the pull request head, as a `run:` command — `docker build` or "
            f"`docker buildx build` of ./{DOCKERFILE} from the repository root."
        )

    def test_no_pull_request_image_build_pushes_the_image(self, repo_root: Path) -> None:
        """The gate builds; `cd.yml` is what publishes, with credentials a PR lacks."""
        buildable = _pull_request_image_builds(repo_root / WORKFLOWS_DIRECTORY)

        assert buildable, (
            "the push rule has nothing to judge: no pull-request workflow builds ./"
            f"{DOCKERFILE}, so a build step must be added before this spec can pass"
        )

        pushing = [build for build in buildable if _pushes(build.command)]

        assert pushing == [], (
            "a pull-request run holds no registry credential, so the image build must not "
            "push (`--push`, `--output type=registry`); publishing belongs to cd.yml. "
            "Pushing builds: "
            + ", ".join(f"{build.source}:{build.line}: {build.command}" for build in pushing)
        )


class TestTheBuildStepReader:
    """The reader accepts every legal build and refuses what builds nothing.

    A reader that reports nothing would pass the real-tree spec above and fail
    every control here; a reader that reports everything would satisfy the
    controls and make the real-tree spec green on a workflow that only mentions
    ``docker build`` in a comment. The rows below are the difference.
    """

    @pytest.mark.parametrize(
        "script",
        [
            pytest.param("docker build .", id="default-file"),
            pytest.param(
                "docker build --build-arg INFERENCE_RUNTIME=cpu -t openpic-worker:gate .",
                id="build-arg-and-tag",
            ),
            pytest.param("docker build --file Dockerfile .", id="long-file-option"),
            pytest.param("docker build -f ./Dockerfile .", id="short-file-option"),
            pytest.param("docker build --file=Dockerfile --tag x ./", id="equals-form"),
            pytest.param("docker buildx build --load -t x .", id="buildx"),
            pytest.param(
                "set -euo pipefail\nuv sync --frozen\ndocker build --build-arg "
                "INFERENCE_RUNTIME=cpu .",
                id="later-line",
            ),
            pytest.param(
                "if [ -f Dockerfile ]; then docker build . ; fi", id="inside-a-conditional"
            ),
            pytest.param("uv sync --frozen && docker build .", id="after-and-operator"),
            pytest.param("cd . && sudo docker build .", id="after-sudo"),
        ],
    )
    def test_a_build_of_the_shipped_image_is_recognized(self, script: str) -> None:
        """Every spelling that builds the repository image must be read as one."""
        matches = list(_BUILD_COMMAND.finditer(script))
        shipped = [
            match.group("arguments")
            for match in matches
            if _targets_shipped_dockerfile(match.group("arguments"))
        ]

        assert shipped, (
            f"{script!r} builds ./{DOCKERFILE} at command position, so the reader must "
            f"report it; it found {[match.group(0) for match in matches]}"
        )

    @pytest.mark.parametrize(
        "script",
        [
            pytest.param("# docker build .", id="comment-line"),
            pytest.param('echo "docker build ."', id="quoted-echo"),
            pytest.param('echo "run docker build . to reproduce"', id="quoted-prose"),
            pytest.param("cat Dockerfile", id="reads-the-file"),
            pytest.param("docker compose build worker", id="compose-build"),
            pytest.param("docker buildx bake", id="bake"),
        ],
    )
    def test_a_mention_that_runs_no_build_of_the_image_is_not_a_build(self, script: str) -> None:
        """A gate that only prints the command, or builds another target, builds nothing."""
        builds = [
            match.group(0)
            for match in _BUILD_COMMAND.finditer(script)
            if _targets_shipped_dockerfile(match.group("arguments"))
        ]

        assert builds == [], (
            f"{script!r} does not run `docker build` of ./{DOCKERFILE}; the reader "
            f"reported {builds}, which would let a mention stand in for the build"
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            pytest.param("--file Dockerfile.gpu .", id="another-file"),
            pytest.param("--file docker/Dockerfile .", id="another-directory"),
            pytest.param("-f Dockerfile.cuda .", id="cuda-file"),
            pytest.param("--file Dockerfile /tmp/other-context", id="another-context"),
            pytest.param("-t x", id="no-context"),
        ],
    )
    def test_a_build_of_another_definition_or_context_is_not_the_shipped_image(
        self, arguments: str
    ) -> None:
        """Only the repository root's ``Dockerfile`` is the image the repository ships."""
        assert not _targets_shipped_dockerfile(arguments), (
            f"`docker build {arguments}` does not build ./{DOCKERFILE} from the repository "
            "root, so the pin must not count it"
        )

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("docker buildx build --push -t x .", id="push-flag"),
            pytest.param("docker buildx build --push=true -t x .", id="push-equals"),
            pytest.param("docker buildx build -o type=registry -t x .", id="registry-output"),
            pytest.param("docker buildx build --output type=image,push=true .", id="pushed-output"),
        ],
    )
    def test_a_registry_export_is_reported_as_a_push(self, command: str) -> None:
        """A gate that pushes needs credentials a pull request does not have."""
        assert _pushes(command), f"{command!r} exports to a registry, so the reader must report it"

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("docker build .", id="plain"),
            pytest.param("docker buildx build --load -t x .", id="load"),
            pytest.param("docker build --build-arg INFERENCE_RUNTIME=cpu .", id="build-arg"),
            pytest.param("docker build --output type=docker .", id="docker-output"),
        ],
    )
    def test_a_local_build_is_not_reported_as_a_push(self, command: str) -> None:
        """Refusing a local build would make the rule reject the gate it exists for."""
        assert not _pushes(command), (
            f"{command!r} keeps the image local; the reader reported a push"
        )

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("on:\n  pull_request:\n", True, id="block-form"),
            pytest.param(
                "on:\n  pull_request:\n  push:\n    branches: [main]\n", True, id="pr-and-push"
            ),
            pytest.param("on: [push, pull_request]\n", True, id="flow-form"),
            pytest.param("on:\n  push:\n    branches: [main]\n", False, id="push-only"),
            pytest.param("on:\n  workflow_dispatch:\n", False, id="dispatch-only"),
            pytest.param("on:\n\n  pull_request:\n", True, id="blank-line-in-block"),
            pytest.param("on:\n  # pull_request is added later\n  push:\n", False, id="commented"),
        ],
    )
    def test_the_trigger_reader_reads_each_documented_shape(
        self, text: str, expected: bool
    ) -> None:
        """`cd.yml`'s push-only trigger is what makes it too late to gate."""
        assert _triggers_on_pull_request(text) is expected, (
            f"{text!r} triggers on pull_request: {expected}; the reader said "
            f"{_triggers_on_pull_request(text)}"
        )


class TestTheBaseImageMatchesTheDeclaredInterpreter:
    """The class PR #229 measured: the base image resolved outside ``requires-python``.

    ``uv sync --frozen --no-dev`` runs inside the image and resolves the project's
    interpreter there. On PR #229 a base image moved from ``python:3.12-slim`` to
    ``python:3.15-slim`` against ``requires-python = ">=3.12,<3.13"``, and ``uv``
    failed with

    ``The requested interpreter resolved to Python 3.14.8, which is incompatible
    with the project's Python requirement: `==3.12.*```

    With the uv this repository pins today the failure is quieter and worse: uv
    installs an interpreter of its own and the build succeeds, while the image's
    ``python`` no longer starts (measured on a ``python:3.13-slim`` base —
    ``docker run … python -c …`` dies in ``init_fs_encoding``, and the image grows
    from 535 MB to 633 MB).

    Either way the artefact is wrong, and it is a hermetic fact about two files:
    the base image's tag and ``requires-python``. Read it at review time, without
    a daemon, instead of waiting for the image to break.
    """

    def test_every_python_base_image_satisfies_requires_python(self, repo_root: Path) -> None:
        """The shipped ``FROM python:`` tag must fall inside the declared range."""
        requires_python = _requires_python(repo_root)
        requirement = _python_requirement(requires_python)
        images = _python_base_images((repo_root / DOCKERFILE).read_text(encoding="utf-8"))

        assert images, (
            f"./{DOCKERFILE} must keep at least one `FROM python:` stage, because that "
            "stage is the interpreter `uv sync` resolves inside the image; the reader "
            "found none"
        )
        assert requirement.unsupported == (), (
            f"{PYPROJECT} declares requires-python = {requires_python!r}, and the reader "
            f"cannot judge {list(requirement.unsupported)}; an unreadable clause must fail "
            "closed, or the base image is judged against a range nobody read"
        )

        offenders = [image.reference for image in images if image.minor not in requirement.accepted]

        assert offenders == [], (
            f"requires-python = {requires_python!r} accepts "
            f"{[f'{major}.{minor}' for major, minor in sorted(requirement.accepted)]}, so the "
            f"base image must name one of those interpreters. A base outside that range does "
            f"not ship the interpreter the project declares: uv then resolves a different one "
            f"at build time, which is the PR #229 shape — there the build failed outright, and "
            f"with today's uv the image builds and its `python` cannot start. Offending FROM "
            f"lines: {offenders}"
        )

    @pytest.mark.parametrize(
        ("requires_python", "minor", "expected"),
        [
            pytest.param(">=3.12,<3.13", (3, 12), True, id="shipped-pair"),
            pytest.param(">=3.12,<3.13", (3, 13), False, id="at-the-ceiling"),
            pytest.param(">=3.12,<3.13", (3, 15), False, id="the-229-base"),
            pytest.param(">=3.11,<3.14", (3, 13), True, id="inside-a-wider-range"),
            pytest.param("==3.12.*", (3, 12), True, id="wildcard-pin"),
            pytest.param("==3.12.*", (3, 13), False, id="wildcard-pin-other-minor"),
            pytest.param("~=3.12", (3, 12), True, id="compatible-release"),
            pytest.param("~=3.12", (3, 13), False, id="compatible-release-other-minor"),
            pytest.param(">=3.12.1", (3, 12), True, id="patch-floor"),
            pytest.param(">=3.12", (3, 17), True, id="open-ended"),
            pytest.param(">=3.12,!=3.13", (3, 13), False, id="exclusion"),
        ],
    )
    def test_the_requirement_reader_judges_each_documented_shape(
        self, requires_python: str, minor: tuple[int, int], expected: bool
    ) -> None:
        """A range reader that guesses would accept the base this pin exists to refuse."""
        requirement = _python_requirement(requires_python)

        assert requirement.unsupported == (), (
            f"{requires_python!r} is a legal requirement; the reader could not judge "
            f"{list(requirement.unsupported)}"
        )
        assert (minor in requirement.accepted) is expected, (
            f"{requires_python!r} accepts {sorted(requirement.accepted)}; "
            f"{minor} was expected to be {'inside' if expected else 'outside'} that set"
        )

    def test_an_unreadable_clause_is_reported_rather_than_assumed(self) -> None:
        """A clause the reader cannot judge must reach the spec, never a silent pass."""
        requirement = _python_requirement(">=3.12,~=3")

        assert requirement.unsupported == ("~=3",), (
            "a clause without a minor version cannot be judged at base-image granularity, so "
            f"it must be reported; the reader reported {requirement.unsupported}"
        )

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                "FROM python:3.12-slim@sha256:" + "0" * 64 + " AS runtime\n",
                [("python:3.12-slim@sha256:" + "0" * 64, (3, 12))],
                id="digest-pinned",
            ),
            pytest.param(
                "FROM docker.io/library/python:3.13-slim\n",
                [("docker.io/library/python:3.13-slim", (3, 13))],
                id="qualified-repository",
            ),
            pytest.param(
                "FROM --platform=linux/amd64 python:3.12.11-slim\n",
                [("python:3.12.11-slim", (3, 12))],
                id="option-before-the-image",
            ),
            pytest.param("FROM python AS runtime\n", [("python", None)], id="unversioned"),
            pytest.param(
                "FROM ghcr.io/astral-sh/uv:0.13.13@sha256:" + "0" * 64 + " AS uv\n",
                [],
                id="not-the-python-image",
            ),
            pytest.param(
                "FROM python:3.12-slim AS runtime\nFROM python:3.12-slim AS test\n",
                [("python:3.12-slim", (3, 12)), ("python:3.12-slim", (3, 12))],
                id="every-stage",
            ),
        ],
    )
    def test_the_base_image_reader_reads_each_documented_shape(
        self, text: str, expected: list[tuple[str, tuple[int, int] | None]]
    ) -> None:
        """An unversioned base must read as unversioned, not as the default tag."""
        images = _python_base_images(text)

        assert [(image.reference, image.minor) for image in images] == expected, (
            f"{text!r} names {expected}; the reader read "
            f"{[(image.reference, image.minor) for image in images]}"
        )
