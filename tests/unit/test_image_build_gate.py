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

#: One document-root key, and the inline value it carries. A quoted root key
#: (``"on":`` at column 0) is not matched: no shipped workflow quotes one, and
#: refusing that spelling fails closed — the workflow reads as not a
#: pull-request workflow, which the real-tree spec reports.
_ROOT_KEY = re.compile(r"^(?P<key>[A-Za-z_][\w-]*):(?P<value>.*)$")

#: One ``VAR=value`` assignment a step may put at the head of a command line.
_ENVIRONMENT_ASSIGNMENT = r"[A-Za-z_][A-Za-z0-9_]*=[^\s;&|]*"

#: The one wrapper program a step may put in front of that assignment run. Each
#: of the four runs the command after it and changes nothing else about it:
#: ``env`` sets or clears the builder's environment, ``sudo`` reaches a daemon
#: that needs root, ``time`` reports the build's duration, and ``exec`` hands the
#: shell over so the build's exit code is the step's. ``command`` is refused
#: because ``command -v docker`` looks the CLI up and runs nothing, and
#: ``timeout`` because ``timeout 600 docker …`` carries a bare duration this
#: reader does not model; refusing either stays loud at the spec that owns the
#: workflow. A path-qualified wrapper (``/usr/bin/env``) is a different token and
#: is refused the same way.
_COMMAND_WRAPPER = r"(?:env|sudo|time|exec)"

#: One option a wrapper may carry before the command, ``-E`` or
#: ``--preserve-env``. An option whose value is the next token (``sudo -u root``,
#: ``exec -a name``) is not read: nothing in the text tells that token from the
#: command's own, and a guess would report a build the step does not run.
_WRAPPER_OPTION = r"-{1,2}[A-Za-z][\w-]*"

#: A container build at command position. The alternatives are the shell
#: separators and keywords that start a command, so a build that runs inside an
#: ``if``/``then`` block is read and a mention inside a quoted ``echo`` is not:
#: in ``echo "docker build ."`` the token is preceded by a quote, which is none of
#: the openers below. ``buildx build`` is the same build behind the plugin. One or
#: more ``VAR=value`` assignments may precede the command, and one wrapper
#: program may sit on either side of them — ``DOCKER_BUILDKIT=1 docker build .``,
#: ``env DOCKER_BUILDKIT=1 docker build .`` and ``sudo -E
#: DOCKER_BUILDKIT=1 docker build .`` are the same build, so a step that sets the
#: builder's environment or reaches root must not read as no build. The reported
#: command starts at ``docker``: neither the assignment run nor the wrapper is
#: part of it.
_BUILD_COMMAND = re.compile(
    rf"(?:^|[;&|({{]|\bthen\b|\bdo\b|\belse\b)\s*"
    rf"(?:{_ENVIRONMENT_ASSIGNMENT}[ \t]+)*"
    rf"(?:{_COMMAND_WRAPPER}[ \t]+(?:{_WRAPPER_OPTION}[ \t]+)*)?"
    rf"(?:{_ENVIRONMENT_ASSIGNMENT}[ \t]+)*"
    rf"(?P<build>docker[ \t]+"
    rf"(?P<subcommand>buildx\s+build|build)\b(?P<arguments>[^;&|\n]*))",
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
            Neither a ``VAR=value`` assignment nor a wrapper program in front of
            ``docker`` is part of it.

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


#: The one event that runs a pull-request workflow against the head's own ref.
#: ``pull_request_target`` is a different event: it runs in the base ref's
#: context, so the head's ``Dockerfile`` is never the one built — and building a
#: contributor's ``Dockerfile`` with a write token is the shape that event carries
#: a warning about.
_PULL_REQUEST_EVENT = "pull_request"

#: The ``pull_request`` activity types that run while the head can still change.
#: A ``types:`` filter that names none of them — ``[closed]``, say — runs only
#: after the moment a gate could block, so it is not a gate.
_HEAD_ACTIVITY_TYPES = frozenset({"opened", "synchronize", "reopened"})


def _flow_sequence_items(value: str) -> list[str]:
    """Return the members of one YAML flow sequence, ``[a, b]``, as written.

    Args:
        value: The sequence, brackets included or not.

    Returns:
        One stripped, unquoted member per item, in order.

    """
    body = value.strip()
    if body.startswith("["):
        body = body[1:]
    if body.endswith("]"):
        body = body[:-1]
    return [item.strip().strip("\"'") for item in body.split(",") if item.strip()]


def _flow_mapping_entries(value: str) -> list[tuple[str, str]]:
    """Split one YAML flow mapping into its top-level ``(key, value)`` pairs.

    A comma inside a nested sequence or mapping is not a separator, so
    ``{pull_request: {types: [opened, synchronize]}}`` yields one pair.

    Args:
        value: The mapping, braces included or not.

    Returns:
        One ``(key, value)`` pair per top-level entry, in order.

    """
    body = value.strip()
    if body.startswith("{"):
        body = body[1:]
    if body.endswith("}"):
        body = body[:-1]

    entries: list[str] = []
    depth = 0
    current = ""
    for character in body:
        if character in "[{":
            depth += 1
        elif character in "]}":
            depth -= 1
        if character == "," and depth == 0:
            entries.append(current)
            current = ""
            continue
        current += character
    entries.append(current)

    pairs: list[tuple[str, str]] = []
    for entry in entries:
        key, separator, rest = entry.partition(":")
        if not separator:
            continue
        pairs.append((key.strip().strip("\"'"), rest.strip()))
    return pairs


def _activity_types_gate_the_head(types: list[str]) -> bool:
    """Report whether an activity-type filter runs while the head can change.

    An absent filter never reaches here: the caller returns True before this
    point. A filter that is present but names no activity (``types: []``, or a
    ``types:`` key with no members) starts no run on the head, so it is not a
    gate — reading it as one would let a workflow that never runs satisfy the
    pin.

    Args:
        types: The filter's members, as written.

    Returns:
        True only when the filter names a head-refreshing activity.

    """
    return bool(set(types) & _HEAD_ACTIVITY_TYPES)


def _block_sequence_items(lines: list[str]) -> list[str]:
    """Return the ``- item`` members of one block sequence.

    Args:
        lines: The stripped lines that may open with a sequence member.

    Returns:
        One unquoted member per ``- item`` line, up to the first line that is not
        one.

    """
    items: list[str] = []
    for line in lines:
        if not line or line.startswith("#"):
            continue
        if not line.startswith("-"):
            break
        items.append(line[1:].strip().strip("\"'"))
    return items


def _pull_request_entry_gates_the_head(
    lines: list[str], start: int, indent: int, rest: str
) -> bool:
    """Judge the ``types:`` filter of one ``pull_request`` block entry.

    Args:
        lines: The workflow's lines.
        start: The index of the first line after the ``pull_request:`` key.
        indent: The indentation of that key, which bounds its nested lines.
        rest: The value written after the key on its own line, if any.

    Returns:
        True when the entry carries no filter, or one that runs while the head
        can change.

    """
    if rest.startswith("{"):
        for key, value in _flow_mapping_entries(rest):
            if key == "types":
                return _activity_types_gate_the_head(_flow_sequence_items(value))
        return True
    if rest:
        return True

    nested: list[str] = []
    for index in range(start, len(lines)):
        candidate = lines[index]
        stripped = candidate.strip()
        if stripped and (len(candidate) - len(candidate.lstrip())) <= indent:
            break
        nested.append(stripped)

    for position, stripped in enumerate(nested):
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition(":")
        if not separator or key.strip().strip("\"'") != "types":
            continue
        value = value.strip()
        if value:
            return _activity_types_gate_the_head(_flow_sequence_items(value))
        return _activity_types_gate_the_head(_block_sequence_items(nested[position + 1 :]))
    return True


def _inline_trigger_selects_pull_request(value: str) -> bool:
    """Judge an ``on:`` value written on the key's own line.

    Args:
        value: Everything after ``on:``, stripped.

    Returns:
        True for the scalar ``pull_request``, for a flow list that names it as a
        member, and for a flow mapping whose ``pull_request`` entry runs on a
        head-refreshing activity. ``pull_request_target`` is a different name and
        never matches.

    """
    if value.startswith("["):
        return _PULL_REQUEST_EVENT in _flow_sequence_items(value)
    if value.startswith("{"):
        for key, rest in _flow_mapping_entries(value):
            if key != _PULL_REQUEST_EVENT:
                continue
            return _pull_request_entry_gates_the_head([], 0, 0, rest)
        return False
    return value.strip("\"'") == _PULL_REQUEST_EVENT


def _block_trigger_selects_pull_request(lines: list[str], start: int) -> bool:
    """Judge an ``on:`` block written on the lines after the key.

    Args:
        lines: The workflow's lines.
        start: The index of the first line after ``on:``.

    Returns:
        True when the block names ``pull_request`` exactly and the entry's
        ``types:`` filter, if it carries one, runs while the head can change.

    """
    for index in range(start, len(lines)):
        candidate = lines[index]
        stripped = candidate.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not candidate.startswith((" ", "\t")):
            return False

        key, separator, rest = stripped.partition(":")
        if not separator or key.strip().strip("\"'") != _PULL_REQUEST_EVENT:
            continue
        return _pull_request_entry_gates_the_head(
            lines, index + 1, len(candidate) - len(candidate.lstrip()), rest.strip()
        )
    return False


def _triggers_on_pull_request(text: str) -> bool:
    """Report whether a workflow's ``on:`` block selects ``pull_request``.

    Only the event named exactly ``pull_request`` counts: ``pull_request_target``
    runs against the base ref, so the head's ``Dockerfile`` is never built. A
    ``types:`` filter that names only post-close activities is refused in every
    spelling, because a build that starts as the pull request closes cannot block
    it.

    Args:
        text: Workflow YAML as written.

    Returns:
        True for the block form and for the inline flow list, mapping or scalar
        that selects the event.

    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        root = _ROOT_KEY.match(line)
        if root is None or root.group("key") != "on":
            continue

        inline = root.group("value").strip()
        if inline:
            return _inline_trigger_selects_pull_request(inline)
        return _block_trigger_selects_pull_request(lines, index + 1)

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
                    ImageBuild(source=path.name, line=line, command=match.group("build").strip())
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


def _ordered_minors(
    accepted: set[tuple[int, int]], operator: str, candidate: tuple[int, int]
) -> set[tuple[int, int]]:
    """Return the minors one inequality clause leaves accepted.

    Args:
        accepted: The minors the clauses read so far accept.
        operator: One of ``>=``, ``>``, ``<=``, ``<``.
        candidate: The ``(major, minor)`` the clause names.

    Returns:
        The narrowed set. An operator this reader does not know narrows to
        nothing, so a clause it cannot read never reads as satisfied.

    """
    if operator == ">=":
        return {value for value in accepted if value >= candidate}
    if operator == ">":
        return {value for value in accepted if value > candidate}
    if operator == "<=":
        return {value for value in accepted if value <= candidate}
    if operator == "<":
        return {value for value in accepted if value < candidate}
    return set()


def _compatible_release_minors(
    accepted: set[tuple[int, int]], candidate: tuple[int, int], patch: bool
) -> set[tuple[int, int]]:
    """Return the minors a ``~=`` clause leaves accepted, per PEP 440.

    ``~=X.Y`` means ``>=X.Y, ==X.*``: every minor of the named major at or above
    the named one. ``~=X.Y.Z`` means ``>=X.Y.Z, ==X.Y.*``: the one minor the patch
    segment names.

    Args:
        accepted: The minors the clauses read so far accept.
        candidate: The ``(major, minor)`` the clause names.
        patch: Whether the clause names a patch segment.

    Returns:
        The narrowed set.

    """
    if patch:
        return accepted & {candidate}
    return {value for value in accepted if value[0] == candidate[0] and value[1] >= candidate[1]}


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
        elif operator == "~=":
            # PEP 440: `~=X.Y` is `>=X.Y, ==X.*`; `~=X.Y.Z` is `>=X.Y.Z, ==X.Y.*`.
            accepted = _compatible_release_minors(accepted, candidate, bool(match.group("patch")))
        else:
            accepted = _ordered_minors(accepted, operator, candidate)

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
            # A step may set the builder's environment on the same command line;
            # the build is still the shipped image's build.
            pytest.param(
                "DOCKER_BUILDKIT=1 docker build --build-arg INFERENCE_RUNTIME=cpu .",
                id="environment-prefix",
            ),
            pytest.param(
                "DOCKER_BUILDKIT=1 DOCKER_DEFAULT_PLATFORM=linux/amd64 docker build .",
                id="several-environment-prefixes",
            ),
            # A step may also put one wrapper program in front of that assignment
            # run. `env DOCKER_BUILDKIT=1 docker build .` and
            # `sudo -E DOCKER_BUILDKIT=1 docker build .` both build ./Dockerfile,
            # so a reader that only knows `VAR=value docker` reports no build and
            # reddens the real-tree spec on a step that does build it.
            #
            # The accepted wrappers are the four that run the command after them
            # and nothing else in a CI step: `env` (set or clear the builder's
            # environment), `sudo` (the runner's daemon needs root on some
            # images), `time` (a step that times the build) and `exec` (hand the
            # shell over so the build's exit code is the step's). Two are refused
            # on purpose: `command -v docker` looks the CLI up and runs nothing,
            # and `timeout 600 docker …` carries a bare duration this wrapper
            # reader does not model — both stay loud at the spec that owns them.
            # A path-qualified wrapper (`/usr/bin/env`) is refused the same way.
            pytest.param(
                "env DOCKER_BUILDKIT=1 docker build .",
                id="wrapped-by-env",
            ),
            pytest.param(
                "env -i docker build --build-arg INFERENCE_RUNTIME=cpu .",
                id="wrapped-by-env-with-a-flag",
            ),
            pytest.param(
                "sudo -E DOCKER_BUILDKIT=1 docker build .",
                id="wrapped-by-sudo-with-a-flag",
            ),
            pytest.param("time docker build .", id="wrapped-by-time"),
            pytest.param("exec docker build .", id="wrapped-by-exec"),
            # The two prefix runs compose in either order, and the `sudo` that
            # used to sit inside the command group must survive the move into the
            # wrapper group.
            pytest.param(
                "DOCKER_BUILDKIT=1 sudo docker build .",
                id="environment-prefix-then-wrapper",
            ),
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
            # Unquoted, this is the control for the wrapper group: `echo` is not a
            # program that runs the command after it, so a reader that accepts any
            # word in front of `docker` (a `\S+` wrapper) turns this print into a
            # build and satisfies the pin on a workflow that builds nothing.
            pytest.param("echo docker build .", id="unquoted-echo"),
            pytest.param("cat Dockerfile", id="reads-the-file"),
            # `docker compose build worker` stays refused even though the service
            # carries `build: context: .` in docker-compose.yml: that fact lives in
            # a second file this reader does not read, and the pin wants the step
            # named on the pull-request head — `docker build` of ./Dockerfile — so
            # the gating intent is reviewable in the workflow itself. Accepting
            # compose would make the pin depend on a service definition it never
            # inspects.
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
        "script",
        [
            # A wrapper in front of `docker` widens what the reader *reads*, never
            # what counts as the shipped image: the target is still judged from the
            # arguments after `docker build`, so a wrapped build of another
            # definition, another context, or no context stays refused.
            pytest.param("env FOO=1 docker build -f Dockerfile.gpu .", id="wrapped-another-file"),
            pytest.param(
                "sudo -E FOO=1 docker build --file Dockerfile.cuda .", id="wrapped-cuda-file"
            ),
            pytest.param(
                "env FOO=1 docker build --file Dockerfile /tmp/other-context",
                id="wrapped-another-context",
            ),
            pytest.param("time DOCKER_BUILDKIT=1 docker build -t x", id="wrapped-no-context"),
            pytest.param("env FOO=1 docker buildx bake", id="wrapped-bake"),
            # Only the four accepted programs are read as a wrapper. The rest are
            # refused, which fails loudly at the spec that owns the workflow: a
            # `command -v docker` looks the CLI up and runs nothing, `timeout 600
            # docker …` carries a bare duration this reader would have to guess at,
            # and `/usr/bin/env` is a different token from `env`.
            pytest.param("command -v docker build .", id="command-look-up"),
            pytest.param("timeout 600 docker build .", id="timeout-with-a-duration"),
            pytest.param(
                "/usr/bin/env DOCKER_BUILDKIT=1 docker build .",
                id="path-qualified-wrapper",
            ),
            # An option is read; the token after it is not. `sudo -u root docker
            # build .` and `exec -a name docker build .` are legal builds the
            # reader deliberately refuses: nothing in the text tells the option's
            # value from the command's own token, so the step fails loudly at the
            # spec that owns the workflow rather than being guessed at. The third
            # row pins the other half of that reading: an option that takes no
            # value must not be widened into one that does, because the widening
            # consumes the command word and reads `sudo -E echo docker build .`
            # -- a step that only prints -- as the gate's build.
            pytest.param("sudo -u root docker build .", id="option-takes-a-value"),
            pytest.param("exec -a name docker build .", id="exec-name-option"),
            pytest.param("sudo -E echo docker build .", id="option-then-a-print"),
        ],
    )
    def test_a_wrapped_build_of_anything_but_the_shipped_image_is_refused(
        self, script: str
    ) -> None:
        """The wrapper changes what is read, never what counts as the shipped image."""
        builds = [
            match.group(0)
            for match in _BUILD_COMMAND.finditer(script)
            if _targets_shipped_dockerfile(match.group("arguments"))
        ]

        assert builds == [], (
            f"{script!r} does not build ./{DOCKERFILE} from the repository root; the "
            f"reader reported {builds}, so reading a wrapper would count a build the pin "
            "must not accept"
        )

    @pytest.mark.parametrize(
        ("script", "command"),
        [
            pytest.param("docker build .", "docker build .", id="plain"),
            pytest.param(
                "DOCKER_BUILDKIT=1 docker build .", "docker build .", id="environment-prefix"
            ),
            pytest.param("sudo docker build .", "docker build .", id="sudo-prefix"),
            pytest.param(
                "env DOCKER_BUILDKIT=1 docker build .", "docker build .", id="wrapped-by-env"
            ),
            pytest.param(
                "sudo -E DOCKER_BUILDKIT=1 docker build --build-arg INFERENCE_RUNTIME=cpu .",
                "docker build --build-arg INFERENCE_RUNTIME=cpu .",
                id="wrapped-by-sudo-with-a-flag",
            ),
        ],
    )
    def test_the_reported_command_starts_at_docker(
        self, tmp_path: Path, script: str, command: str
    ) -> None:
        """The reported command is the build itself: no wrapper, no assignment run.

        ``ImageBuild.command`` is what the push rule reads and what the failure
        message prints, so every prefix shape must report the one shape — from
        ``docker`` to the end of the line. A wrapper in front is not part of it,
        exactly as a ``VAR=value`` run is not.
        """
        (tmp_path / "probe.yml").write_text(
            f"on:\n  pull_request:\n\njobs:\n  build:\n    steps:\n      - run: {script}\n",
            encoding="utf-8",
        )

        builds = _pull_request_image_builds(tmp_path)

        assert [build.command for build in builds] == [command], (
            f"{script!r} builds ./{DOCKERFILE}, and the command it reports must start at "
            "`docker` so the push rule and its failure message read one shape; the reader "
            f"reported {[build.command for build in builds]}"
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
            # The flow list is read as a list of event names, not as a substring:
            # `pull_request_target` contains `pull_request` and is a different
            # event, which runs against the base ref and never builds the head.
            pytest.param("on: [pull_request]\n", True, id="flow-list-one-event"),
            pytest.param("on: [pull_request_target]\n", False, id="flow-list-target-only"),
            pytest.param(
                "on: [push, pull_request_target]\n", False, id="flow-list-target-beside-push"
            ),
            pytest.param("on: pull_request\n", True, id="flow-scalar"),
            # A `types:` filter that names only `closed` runs after the moment a
            # gate can block, in any spelling.
            pytest.param(
                "on: {pull_request: {types: [closed]}}\n",
                False,
                id="flow-mapping-closed-only",
            ),
            pytest.param(
                "on: {pull_request: {types: [opened, synchronize]}}\n",
                True,
                id="flow-mapping-head-activities",
            ),
            pytest.param(
                "on: {pull_request_target: {types: [opened]}}\n",
                False,
                id="flow-mapping-target",
            ),
            pytest.param(
                "on:\n  pull_request:\n    types: [closed]\n",
                False,
                id="block-form-closed-only",
            ),
            pytest.param(
                "on:\n  pull_request:\n    types: [opened, synchronize, reopened]\n",
                True,
                id="block-form-head-activities",
            ),
            pytest.param(
                "on:\n  pull_request:\n    types:\n      - closed\n",
                False,
                id="block-form-closed-only-list",
            ),
            # An empty filter names no activity at all, so it is not a head filter
            # either. Reading it as a gate would be the one fail-open shape left in
            # this reader: a workflow that starts no run would satisfy the
            # image-build pin while building nothing. Refusing it fails loudly at
            # the spec that owns the workflow instead. Whether GitHub starts a run
            # for `types: []` is unmeasured; these rows pin the reading this reader
            # takes — a filter that names nothing is not a filter that runs on the
            # head — and not a claim about when a run starts.
            pytest.param(
                "on: {pull_request: {types: []}}\n", False, id="flow-mapping-empty-filter"
            ),
            pytest.param(
                "on:\n  pull_request:\n    types: []\n", False, id="block-form-empty-filter"
            ),
            pytest.param(
                "on:\n  pull_request:\n    types:\n", False, id="block-form-filter-with-no-members"
            ),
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
            # PEP 440: `~=X.Y` is `>=X.Y, ==X.*`, so every minor of X at or above
            # Y is accepted; `~=X.Y.Z` is `>=X.Y.Z, ==X.Y.*`, which pins the minor.
            # The reader's candidate window names 3.8-3.20 only, so the `==X.*`
            # ceiling above 3.20 is not observable through the accepted set: the
            # rows below prove the minor floor and the patch form.
            pytest.param("~=3.12", (3, 13), True, id="compatible-release-other-minor"),
            pytest.param("~=3.12", (3, 14), True, id="compatible-release-later-minor"),
            pytest.param("~=3.13", (3, 12), False, id="compatible-release-below-the-named-minor"),
            pytest.param("~=3.12.1", (3, 12), True, id="compatible-release-with-a-patch"),
            pytest.param("~=3.12.1", (3, 13), False, id="compatible-release-patch-pins-the-minor"),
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
