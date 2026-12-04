"""Guard specs for the GPU lane's shape (OP-168 follow-up).

Contract: `docs/CONVENTIONS.md` §3 ("No GPU in CI. GitHub-hosted runners have no CUDA
device ... Anything that genuinely needs a GPU carries ``@pytest.mark.gpu`` and runs only
on a self-hosted runner through ``workflow_dispatch`` — never on ``pull_request``"),
§10.1 G3 (the required-check set) and `ADR-0016` item 5, which pins the lane's shape and
records that it must never become a required check.

``gpu.yml`` is dispatch-only, so no pull request ever executes it and no CI run reads it:
a mutated trigger, a lost runner label, an unpinned action, a reintroduced ``uv run``, a
dropped cache key or a stale ``EXPECTED_TESTS`` would go unnoticed until the first
operator dispatch, and a wasted dispatch is the only feedback the lane has. Each
property below is therefore read from the shipped files.

The workflow is read as text, not parsed as YAML: ``pyyaml`` is not a dependency of this
project, and these specs police one hand-written file whose shape the YAML subset below
already covers. The two embedded scripts are the exception — they are Python, so they are
dedented out of their heredocs and fed to ``ast.parse``, which is the only reader that
can say a dispatch would fail before the runner installs anything.

Every list item inside the ``steps:`` block opens a step, whatever key it starts with —
``name``, ``run``, ``uses``, ``id``, ``if`` or a key no spec reads — at whatever
indentation the block uses, so a step that declares no ``name:`` still carries its shell
into the specs, and an item the reader does not understand can never hand its ``run:``
text to the step above it. A step's ``run:`` text is read once: a second ``run:`` key, a
list item at an indentation the list does not use, a list item that is not a mapping and a
job entry the reader cannot read are all *reported* as a :class:`WorkflowShapeError`
rather than silently dropped, because a guard that skips a shape it does not recognise
certifies the workflow it could not read. The spellings the reader normalises are the
legal YAML ones — a quoted key and a space before the colon are the same key, and a flow
mapping is a mapping — so the specifications never have to list them. The job set is read
the same way: every key the ``jobs:`` block declares is a job, whatever its quoting, not
only the first ``runs-on:`` in the file.

An action whose ``uses:`` names a tag is the pin spec's failure, never the shared-pin
spec's: the second spec compares only refs that are already 40-hex, so a mutation reddens
exactly one spec. The same split holds for the two constants the scripts define —
``MODEL_KEYS`` belongs to the cache-key spec and ``EXPECTED_TESTS`` to the count spec.

The header that opens a ``run:`` body is read by its grammar, not by a list: ``|`` or
``>`` followed by at most one chomping indicator and at most one indentation indicator,
in either order, is a block scalar, and a header-shaped value YAML does not allow is
*reported* rather than run as a shell. A comment written after the header is the
comment, never part of the body it opens. ``steps:`` and ``jobs:`` are matched as keys,
so their quoting, the space before the colon and a trailing comment never hide the block
they name — a ``steps:`` line inside a shell body is body text, because the block is
already open, and only the ``steps:`` key at a job's own key level opens the step list,
so a key that merely shares the name inside another block is left alone.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pytest
from factories.inference import ATTRIBUTE_KEY, DETECTION_KEY, LANDMARK_KEY, RECOGNITION_KEY

pytestmark = pytest.mark.unit

#: The workflow the lane runs: the one real-engine measurement (ADR-0016 item 5).
WORKFLOW_PATH = Path(".github/workflows/gpu.yml")

#: The workflows directory the shared action pins are read from.
WORKFLOWS_DIRECTORY = Path(".github/workflows")

#: The document that records the workflow table and the required-check list.
CI_CD_PATH = Path(".github/CI-CD.md")

#: The only event that may start the lane: an operator, never a pushed commit.
DISPATCH_TRIGGER = "workflow_dispatch"

#: The runner labels the job may target: a self-hosted host that carries a GPU.
GPU_RUNNER_LABELS = ("self-hosted", "gpu")

#: A pinned action: ``owner/repo[/path]@`` and 40 lowercase hex characters.
PINNED_ACTION_REF = re.compile(r"^[\w.-]+(?:/[\w.-]+)+(?:/[^@]+)?@[0-9a-f]{40}$")

#: The actions whose pin is repository-wide, so a bump lands in every workflow at once.
SHARED_ACTIONS = ("actions/checkout", "astral-sh/setup-uv")

#: The extra the lane must install: the CPU extra under this name installs no CUDA wheel.
GPU_EXTRA = "--extra inference-gpu"

#: The heading whose fence lists the required status checks (`.github/CI-CD.md`).
BRANCH_PROTECTION_HEADING = "### Branch protection"

#: The four cache keys the suite serves and the preflight must therefore require.
CACHE_KEY_CONSTANTS = {
    "DETECTION_KEY": DETECTION_KEY,
    "LANDMARK_KEY": LANDMARK_KEY,
    "ATTRIBUTE_KEY": ATTRIBUTE_KEY,
    "RECOGNITION_KEY": RECOGNITION_KEY,
}

#: A collection run of the whole suite must finish well inside the suite's own budget.
COLLECT_TIMEOUT_SECONDS = 120

#: The keys a child pytest must not inherit: they would narrow or re-point its run.
_DROPPED_ENVIRONMENT = frozenset({"PYTHONPATH", "PYTEST_ADDOPTS"})

#: A ``uses:`` line, with or without its list dash.
_USES_LINE = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)")

#: A key at one indentation level, after the block has been dedented.
_KEY_LINE = re.compile(r"^([\w.-]+):")

#: A step item: a list dash at the block's list indentation, then the item's text.
_STEP_ITEM = re.compile(r"^(?P<indent> *)-(?:[ \t]+(?P<rest>.*))?$")

#: A mapping entry: an optionally quoted key, optional spaces, a colon, then the value.
_KEY_VALUE = re.compile(
    r"""^(?P<quote>["']?)(?P<key>[\w.-]+)(?P=quote)[ \t]*:[ \t]*(?P<value>.*)$"""
)

#: A block-scalar header: ``|`` or ``>``, then at most one chomping indicator and at most
#: one indentation indicator, in either order. YAML states the grammar, not a list, so
#: ``|2``, ``|+2``, ``>2-`` and ``|9`` all open the body, and ``|+-`` opens nothing.
_BLOCK_SCALAR_HEADER = re.compile(r"[|>](?:[+-][1-9]?|[1-9][+-]?)?")

#: The comment a header may carry: spaces, then ``#``, and the line is the comment.
#: YAML separates a header from its comment with a space; a tab is content, so a tab
#: leaves the value header-shaped but outside the grammar and it is reported below.
_HEADER_COMMENT = re.compile(r" +#.*\Z")

#: A heredoc opener in a shell script: the tag alone, never a variable.
_HEREDOC_OPEN = re.compile(r"<<'(?P<tag>[A-Za-z_][A-Za-z0-9_]*)'")

#: The pytest ``--collect-only -q`` summary line.
_COLLECT_SUMMARY = re.compile(r"^(\d+)/(\d+) tests collected", re.MULTILINE)


class WorkflowShapeError(ValueError):
    """A workflow shape the reader cannot read, reported instead of dropped.

    The guard reads one hand-written workflow as text, so a shape outside the
    subset it understands is a workflow no spec can judge. Raising is the only
    way such a shape reaches the pull request: silently skipping it would let the
    guard certify a step or a job it never read.
    """


@dataclass(frozen=True)
class _Step:
    """One step of the lane: the name it reports and the shell it runs, if any."""

    name: str
    run: str


@dataclass
class _StepReader:
    """Read a workflow's steps, one list item and one shell body at a time.

    Every list item at the block's list indentation opens a step, whatever key it
    starts with, so a `run:` line can never be attributed to the step above it. A
    shape the reader cannot read raises :class:`WorkflowShapeError` instead of
    disappearing from the list.
    """

    steps: list[_Step] = field(default_factory=list)
    block: int | None = None
    job: int | None = None
    item: int | None = None
    name: str = ""
    body: list[str] = field(default_factory=list)
    opened: bool = False
    run_seen: bool = False
    floor: int | None = None
    number: int = 0

    def read(self, text: str) -> list[_Step]:
        """Return every step the document declares, in file order.

        Args:
            text: The workflow file.

        Returns:
            The steps in file order; ``name`` is empty for a step that declares
            none and ``run`` is empty for a step that runs no shell.

        """
        self.job = _job_key_indent(text.splitlines())
        for number, line in enumerate(text.splitlines(), start=1):
            self.number = number
            self._feed(line)
        self._close()
        return self.steps

    def _feed(self, line: str) -> None:
        """Read one line of the document."""
        content = line.strip()
        indent = _indentation(line)
        if self.block is None:
            self._open_block(content, indent)
            return
        if self.floor is not None:
            if not content or indent > self.floor:
                self.body.append(line)
                return
            self.floor = None
        if self._open_step(line, indent) or self._end_block(content, indent):
            return
        self._read_body(content, indent)

    def _open_block(self, content: str, indent: int) -> None:
        """Start reading a ``steps:`` block, however its key is spelled.

        Args:
            content: The stripped line.
            indent: The line's indentation.

        A key is the same key quoted or padded, so the block opens on the normalised
        name rather than on one spelling of the line, and only at the job's own key
        level: a ``steps:`` key nested inside another block of the job is left alone.

        Raises:
            WorkflowShapeError: When the ``steps:`` key carries an inline value. A
                line reader cannot see the steps of a flow sequence, so the file would
                read as zero steps and every spec over them would judge nothing.

        """
        pair = _key_value(content)
        if pair is None or pair[0] != "steps" or indent != self.job:
            return
        if pair[1] and not pair[1].startswith("#"):
            message = (
                f"line {self.number}: `steps:` carries the inline value {pair[1]!r}, "
                "which a line reader cannot read as a block of steps"
            )
            raise WorkflowShapeError(message)
        self.block = indent
        self.item = None

    def _open_step(self, line: str, indent: int) -> bool:
        """Open a step for any list item at the block's list indentation.

        Args:
            line: One line of the document.
            indent: The line's indentation.

        Returns:
            Whether the line opened a step.

        Raises:
            WorkflowShapeError: When the item sits at an indentation the list does
                not use, so the reader cannot attribute it.

        """
        start = _STEP_ITEM.match(line)
        block = self.block
        if start is None or block is None or indent < block:
            return False
        if self.item is None:
            self.item = indent
        elif indent != self.item:
            message = (
                f"line {self.number}: a steps list item is indented {indent} spaces, not "
                f"the list's own {self.item}, so the reader cannot attribute it"
            )
            raise WorkflowShapeError(message)
        entries = self._entries(cast("str", start.group("rest") or "").strip())
        self._close()
        self.opened = True
        self.name = entries.pop("name", "")
        if "run" in entries:
            self._start_run(entries.pop("run"), indent)
        return True

    def _entries(self, rest: str) -> dict[str, str]:
        """Return the entries one list item declares.

        Args:
            rest: The item's text after its dash.

        Returns:
            The item's ``key: value`` entries, with quoted keys unquoted.

        Raises:
            WorkflowShapeError: When the item is not a mapping the reader can read.

        """
        if not rest:
            message = f"line {self.number}: a steps list item declares nothing"
            raise WorkflowShapeError(message)
        flow = _flow_entries(rest, self.number)
        if flow is not None:
            return flow
        pair = _key_value(rest)
        if pair is None:
            message = f"line {self.number}: a steps list item is not a key: value mapping: {rest!r}"
            raise WorkflowShapeError(message)
        return {pair[0]: pair[1]}

    def _end_block(self, content: str, indent: int) -> bool:
        """Stop reading the block when a key at or above its indentation ends it."""
        block = self.block
        if block is None or not content or indent > block:
            return False
        self._close()
        self.block = None
        self.item = None
        return True

    def _read_body(self, content: str, indent: int) -> None:
        """Read the open step's ``run:`` key, at any depth deeper than the item."""
        if not self.opened or self.item is None or indent <= self.item:
            return
        pair = _key_value(content)
        if pair is not None and pair[0] == "run":
            self._start_run(pair[1], indent)

    def _start_run(self, value: str, indent: int) -> None:
        """Start collecting a ``run:`` body, inline or as a block scalar.

        Raises:
            WorkflowShapeError: When the step already declared a ``run:`` key, or when
                the value is header-shaped without being a header YAML allows. The
                first body is the shell the specs judge, and a later key would replace
                it silently; a header the reader cannot read would leave the real shell
                unread, so it is reported rather than taken for the shell text.

        """
        if self.run_seen:
            message = (
                f"line {self.number}: a step declares `run:` twice; the body already read "
                "is never replaced"
            )
            raise WorkflowShapeError(message)
        self.run_seen = True
        header = _HEADER_COMMENT.sub("", value)
        if _BLOCK_SCALAR_HEADER.fullmatch(header) is not None:
            self.floor = indent
        elif header.startswith(("|", ">")):
            message = (
                f"line {self.number}: `run: {value}` is not a block-scalar header YAML "
                "allows — `|` or `>`, then an optional chomping indicator and an optional "
                "indentation indicator, in either order — so the body it opens cannot be "
                "read and is never run as the shell"
            )
            raise WorkflowShapeError(message)
        else:
            self.body = [value]

    def _close(self) -> None:
        """Append the step that is open, if any."""
        if self.opened:
            run = textwrap.dedent("\n".join(self.body)).strip()
            self.steps.append(_Step(name=self.name, run=run))
        self.opened = False
        self.name = ""
        self.body = []
        self.run_seen = False
        self.floor = None


def _read(repo_root: Path, relative: Path) -> str:
    """Return the text of one repository artefact.

    Args:
        repo_root: The checkout the suite runs against.
        relative: The artefact's path, relative to the checkout root.

    Returns:
        The file's text, decoded as UTF-8.

    """
    return (repo_root / relative).read_text(encoding="utf-8")


def _block(text: str, key: str) -> list[str]:
    """Return one column-0 block's lines, dedented, without the key line itself.

    The key is matched through the same normalisation every other key uses, so a
    quoted key, a padded colon and a trailing comment all open the block they name.

    Args:
        text: The document to read.
        key: The block's key, as written at column 0.

    Returns:
        The block's lines with their common indentation removed, or an empty list when
        the document declares no such block.

    Raises:
        WorkflowShapeError: When the key carries an inline value. A line reader cannot
            read a flow mapping or sequence as a block, so the entries would silently
            read as none.

    """
    lines = text.splitlines()
    start: int | None = None
    for index, line in enumerate(lines):
        if line.startswith(" "):
            continue
        pair = _key_value(line.strip())
        if pair is None or pair[0] != key:
            continue
        if pair[1] and not pair[1].startswith("#"):
            message = (
                f"line {index + 1}: `{key}:` carries the inline value {pair[1]!r}, which a "
                "line reader cannot read as a block"
            )
            raise WorkflowShapeError(message)
        start = index
        break
    if start is None:
        return []
    body: list[str] = []
    for line in lines[start + 1 :]:
        if line.strip() and not line.startswith(" "):
            break
        body.append(line)
    return textwrap.dedent("\n".join(body)).splitlines()


def _keys(lines: list[str]) -> list[str]:
    """Return the keys declared at one indentation level.

    Args:
        lines: A dedented block, as :func:`_block` returns it.

    Returns:
        The key of every line that declares one, in file order.

    """
    return [match.group(1) for line in lines if (match := _KEY_LINE.match(line))]


def _mapping(lines: list[str]) -> dict[str, str]:
    """Return a dedented block's ``key: value`` pairs.

    Args:
        lines: A dedented block, as :func:`_block` returns it.

    Returns:
        One entry per scalar key, with any trailing comment removed from the value.

    """
    values: dict[str, str] = {}
    for line in lines:
        match = _KEY_LINE.match(line)
        if match is not None:
            values[match.group(1)] = line[match.end() :].split("#")[0].strip()
    return values


def _value(text: str, key: str) -> str | None:
    """Return the value of a single-line key, wherever it is indented.

    Args:
        text: The document to read.
        key: The key to look for.

    Returns:
        The inline value, or ``None`` when the document declares no such key.

    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{key}:"):
            return stripped[len(key) + 1 :].split("#")[0].strip()
    return None


def _flow_sequence(value: str) -> tuple[str, ...] | None:
    """Return the items of a bracketed flow sequence.

    Args:
        value: The inline value to read.

    Returns:
        The items, or ``None`` when the value is not a bracketed list.

    """
    stripped = value.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    return tuple(item.strip() for item in stripped[1:-1].split(",") if item.strip())


def _action_refs(text: str) -> list[tuple[int, str]]:
    """Return ``(line number, reference)`` for every ``uses:`` in a workflow.

    Args:
        text: The workflow file.

    Returns:
        One entry per action reference, in file order.

    """
    refs: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _USES_LINE.match(line)
        if match is not None:
            refs.append((number, match.group(1)))
    return refs


def _referenced_actions(text: str) -> set[str]:
    """Return every action a workflow names, whatever its reference.

    Args:
        text: The workflow file.

    Returns:
        The action names, without their revision.

    """
    return {ref.partition("@")[0] for _number, ref in _action_refs(text)}


def _pinned_by_action(text: str) -> dict[str, str]:
    """Return ``action -> revision`` for every SHA-pinned ``uses:`` in one workflow.

    A reference that names a tag or a branch is skipped: the pin spec owns it, so this
    reader cannot redden twice for one mutation.

    Args:
        text: The workflow file.

    Returns:
        One entry per SHA-pinned action.

    """
    pinned: dict[str, str] = {}
    for _number, ref in _action_refs(text):
        if PINNED_ACTION_REF.match(ref) is None:
            continue
        action, _, revision = ref.partition("@")
        pinned[action] = revision
    return pinned


def _key_value(content: str) -> tuple[str, str] | None:
    """Return ``(key, value)`` when one line is a mapping entry.

    A key may be quoted (``"run"``, ``'run'``) and may carry spaces before its
    colon; both spellings are the same key in YAML, so the reader normalises them
    instead of listing them.

    Args:
        content: One line of the document, stripped of its indentation.

    Returns:
        The key without its quotes and the stripped inline value, or ``None`` when
        the line is not a mapping entry.

    """
    match = _KEY_VALUE.match(content)
    if match is None:
        return None
    return cast("str", match.group("key")), cast("str", match.group("value")).strip()


def _split_flow_items(body: str) -> list[str]:
    """Return the entries of a flow mapping, split at its own commas.

    Args:
        body: The text between a flow mapping's braces.

    Returns:
        One entry per comma at the mapping's own depth; a comma inside a quoted
        value or a nested bracket does not split.

    """
    items: list[str] = []
    current: list[str] = []
    quote = ""
    depth = 0
    for character in body:
        if quote:
            current.append(character)
            if character == quote:
                quote = ""
            continue
        if character in "\"'":
            quote = character
        elif character in "[{":
            depth += 1
        elif character in "]}":
            depth -= 1
        elif character == "," and depth == 0:
            items.append("".join(current))
            current = []
            continue
        current.append(character)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _flow_entries(content: str, number: int) -> dict[str, str] | None:
    """Return one flow mapping's entries, or ``None`` when it is not one.

    Args:
        content: One list item's text, after its dash.
        number: The line number, quoted in the error a malformed entry raises.

    Returns:
        The mapping's entries, or ``None`` when the text is not enclosed in braces.

    Raises:
        WorkflowShapeError: When an entry is not a ``key: value`` pair.

    """
    if not (content.startswith("{") and content.endswith("}")):
        return None
    entries: dict[str, str] = {}
    for part in _split_flow_items(content[1:-1]):
        pair = _key_value(part)
        if pair is None:
            message = f"line {number}: a flow mapping entry is not a key: value pair: {part!r}"
            raise WorkflowShapeError(message)
        if pair[0] in entries:
            message = f"line {number}: a flow mapping declares `{pair[0]}:` twice"
            raise WorkflowShapeError(message)
        entries[pair[0]] = pair[1]
    return entries


def _indentation(line: str) -> int:
    """Return how many spaces one line is indented by.

    Args:
        line: One line of the document.

    Returns:
        The number of leading spaces.

    """
    return len(line) - len(line.lstrip(" "))


def _job_key_indent(lines: list[str]) -> int | None:
    """Return the indentation of a job's own keys, or ``None`` when there is no job.

    The first key inside the ``jobs:`` block names a job; the job's own keys are the
    next key level deeper, which is where a job declares its steps. A reader that
    opened a ``steps:`` key anywhere would read a key that merely shares the name.

    Args:
        lines: The document's lines.

    Returns:
        The indentation of the first job's keys, or ``None`` when the document
        declares no job the reader can see.

    """
    name: int | None = None
    in_jobs = False
    for line in lines:
        content = line.strip()
        if not content or content.startswith("#") or content.startswith("-"):
            continue
        indent = _indentation(line)
        if indent == 0:
            pair = _key_value(content)
            in_jobs = pair is not None and pair[0] == "jobs"
            name = None
            continue
        if not in_jobs:
            continue
        if name is None:
            name = indent
        else:
            return indent
    return None


def _steps(text: str) -> list[_Step]:
    """Return every step of the workflow, with its ``run:`` body dedented.

    Every list item inside the ``steps:`` block opens a step, whatever key it
    starts with — ``name``, ``run``, ``uses``, ``id`` or a key no spec reads — at
    the indentation of the block's own list, so a step that declares no ``name:``
    is still a step, its shell is still read and an item the reader does not
    understand can never hand its ``run:`` text to the step above it. Its ``run:``
    body is every line deeper than the key that opens it, whatever that depth is.

    Args:
        text: The workflow file.

    Returns:
        The steps in file order; ``name`` is empty for a step that declares none
        and ``run`` is empty for a step that runs no shell.

    Raises:
        WorkflowShapeError: When the block holds a list item the reader cannot
            attribute or read, or a step declares ``run:`` twice.

    """
    return _StepReader().read(text)


def _jobs(text: str) -> dict[str, list[str]]:
    """Return every job the workflow declares, with its block dedented.

    Every key at the ``jobs:`` block's own indentation is a job, whatever its
    quoting or the space before its colon. An entry at that indentation the reader
    cannot read as a bare ``name:`` with a block body — or a job whose body is
    written inline, where a line reader cannot see its keys — is reported rather
    than skipped.

    Args:
        text: The workflow file.

    Returns:
        One entry per job, keyed by the job's name, holding the job's own block
        lines with their indentation removed, so the job's keys sit at column 0.

    Raises:
        WorkflowShapeError: When a job entry is not a ``name:`` with a block body.

    """
    jobs: dict[str, list[str]] = {}
    name = ""
    body: list[str] = []
    for number, line in enumerate(_block(text, "jobs"), start=1):
        if line.strip() and not line.startswith(" "):
            pair = _key_value(line.strip())
            value = "" if pair is None else pair[1]
            if pair is None or (value and not value.startswith("#")):
                message = (
                    f"jobs line {number}: a job entry must be a bare `name:` with a block "
                    f"body, so its runner can be read; it reads {line.strip()!r}"
                )
                raise WorkflowShapeError(message)
            if name:
                jobs[name] = textwrap.dedent("\n".join(body)).splitlines()
            name = pair[0]
            body = []
            continue
        body.append(line)
    if name:
        jobs[name] = textwrap.dedent("\n".join(body)).splitlines()
    return jobs


def _runner_values(text: str) -> list[tuple[str, str]]:
    """Return each job's ``runs-on`` value, in file order.

    Args:
        text: The workflow file.

    Returns:
        One ``(job, value)`` pair per job, with an empty value for a job that
        declares no runner of its own.

    """
    return [(job, _mapping(lines).get("runs-on", "")) for job, lines in _jobs(text).items()]


def _label(step: _Step) -> str:
    """Return a step's name for a failure message, marking an unnamed step.

    Args:
        step: One step of the workflow.

    Returns:
        The step's name, or a marker when it declares none.

    """
    return step.name or "<unnamed step>"


def _heredocs(run: str) -> list[tuple[str, str]]:
    """Return ``(tag, source)`` for each heredoc body one shell script writes.

    Args:
        run: One step's dedented ``run:`` body.

    Returns:
        One entry per heredoc, with the body dedented and stripped.

    """
    bodies: list[tuple[str, str]] = []
    tag = ""
    body: list[str] = []
    for line in run.splitlines():
        if tag:
            if line.strip() == tag:
                bodies.append((tag, textwrap.dedent("\n".join(body)).strip()))
                tag = ""
                body = []
                continue
            body.append(line)
            continue
        opened = _HEREDOC_OPEN.search(line)
        if opened is not None:
            tag = opened.group("tag")
    return bodies


def _scripts(text: str) -> list[tuple[str, str]]:
    """Return every embedded heredoc script the workflow writes, in file order.

    Args:
        text: The workflow file.

    Returns:
        One entry per script.

    """
    scripts: list[tuple[str, str]] = []
    for step in _steps(text):
        scripts.extend(_heredocs(step.run))
    return scripts


def _script_defining(scripts: list[tuple[str, str]], constant: str) -> str:
    """Return the embedded script that defines one module-level constant.

    Args:
        scripts: The scripts the workflow embeds, as :func:`_scripts` returns them.
        constant: The constant's name, as written at column 0 in the script.

    Returns:
        The defining script, or an empty string when none declares it.

    """
    pattern = re.compile(rf"^{constant}\b", re.MULTILINE)
    return next((source for _tag, source in scripts if pattern.search(source)), "")


def _imported_names(source: str, module: str) -> list[str]:
    """Return the names one script imports from a module, through a parenthesised list.

    Args:
        source: The Python script, read as text.
        module: The module the import names.

    Returns:
        The imported names, in the order the statement lists them.

    """
    match = re.search(
        rf"^from {module} import \((?P<body>[^)]*)\)", source, re.MULTILINE | re.DOTALL
    )
    if match is None:
        return []
    return [item.strip() for item in match.group("body").split(",") if item.strip()]


def _tuple_items(source: str, constant: str) -> list[str]:
    """Return the names a ``CONSTANT = (...)`` tuple holds, read as text.

    Args:
        source: The Python script, read as text.
        constant: The tuple's name, as written at column 0 in the script.

    Returns:
        The tuple's items, or an empty list when the script declares no such tuple.

    """
    match = re.search(rf"^{constant} = \((?P<body>[^)]*)\)", source, re.MULTILINE | re.DOTALL)
    if match is None:
        return []
    return [item.strip() for item in match.group("body").split(",") if item.strip()]


def _assigned_int(source: str, constant: str) -> int | None:
    """Return the integer one script assigns to a module-level constant.

    Args:
        source: The Python script, read as text.
        constant: The constant's name, as written at column 0 in the script.

    Returns:
        The assigned value, or ``None`` when the script assigns no such integer.

    """
    match = re.search(rf"^{constant} = (\d+)(?:[ \t]+#[^\n]*)?[ \t]*$", source, re.MULTILINE)
    return None if match is None else int(match.group(1))


def _collected_gpu_cases(repo_root: Path) -> int:
    """Return how many cases a ``-m gpu`` run collects from the GPU layer.

    The collection is scoped to ``tests/gpu``, the layer ``EXPECTED_TESTS``
    certifies. A whole-tree collection also imports every unrelated module, so an
    in-flight RED whose module does not exist yet would redden this pin for a
    reason that is not this lane's count.

    Args:
        repo_root: The checkout to collect in.

    Returns:
        The collected case count.

    Raises:
        AssertionError: When the collection run fails or states no count.

    """
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/gpu",
        "-m",
        "gpu",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
    ]
    environment = {
        key: value for key, value in os.environ.items() if key not in _DROPPED_ENVIRONMENT
    }
    result = subprocess.run(
        command,
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=COLLECT_TIMEOUT_SECONDS,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, (
        "collecting the GPU layer must succeed, because gpu.yml counts what it collects; "
        f"pytest exited {result.returncode}: {(result.stdout + result.stderr)[-2000:]}"
    )
    match = _COLLECT_SUMMARY.search(result.stdout)
    if match is not None:
        return int(match.group(1))
    counted = sum(
        1 for line in result.stdout.splitlines() if line.startswith("tests/gpu/") and "::" in line
    )
    assert counted > 0, (
        "the collection output must state the case count, either as a summary line or as "
        f"one node id per case; got {result.stdout[-2000:]!r}"
    )
    return counted


def _table_row(text: str, first_cell: str) -> list[str] | None:
    """Return the cells of the table row whose first cell names one workflow.

    Args:
        text: The markdown document, read as text.
        first_cell: The workflow file name the row must name.

    Returns:
        The row's cells, or ``None`` when no row names it.

    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if cells and cells[0].strip("`") == first_cell:
            return cells
    return None


def _fenced_block_after_heading(text: str, heading: str) -> str | None:
    """Return the first fenced block that follows one heading.

    Args:
        text: The markdown document, read as text.
        heading: The heading line, as written.

    Returns:
        The block's body, or ``None`` when the heading or its fence is absent.

    """
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.strip() == heading), None)
    if start is None:
        return None
    fence: list[str] = []
    opened = False
    for line in lines[start + 1 :]:
        if line.strip().startswith("```"):
            if opened:
                return "\n".join(fence)
            opened = True
            continue
        if opened:
            fence.append(line)
    return None


def _sync_steps(steps: list[_Step]) -> list[_Step]:
    """Return the steps that resolve the environment.

    Args:
        steps: The workflow's steps.

    Returns:
        The steps whose shell runs ``uv sync``.

    """
    return [step for step in steps if "uv sync" in step.run]


def test_the_lane_runs_only_when_an_operator_dispatches_it(repo_root: Path) -> None:
    """A ``pull_request`` or ``push`` trigger would hand a GPU to a commit nobody vetted."""
    triggers = _keys(_block(_read(repo_root, WORKFLOW_PATH), "on"))

    assert triggers == [DISPATCH_TRIGGER], (
        "gpu.yml must be started by an operator alone: any other trigger hands a GPU to a "
        "machine nobody vetted and spends the scarce host on a commit (conventions §3, "
        f"ADR-0016 item 5); its `on:` block declares {triggers}"
    )


def test_the_job_may_only_read_the_repository(repo_root: Path) -> None:
    """A GPU host holds no write token, so a compromised step has nothing to push."""
    grants = _mapping(_block(_read(repo_root, WORKFLOW_PATH), "permissions"))

    assert grants == {"contents": "read"}, (
        f"gpu.yml must grant read-only repository access and nothing else; it grants {grants}"
    )


def test_the_job_runs_only_on_the_labeled_gpu_host(repo_root: Path) -> None:
    """An ``ubuntu-latest`` host has no CUDA device, so the lane would measure nothing."""
    value = _value(_read(repo_root, WORKFLOW_PATH), "runs-on")
    labels = None if value is None else _flow_sequence(value)

    assert labels is not None, (
        "the job must name its runner labels as a bracketed list, so it can only ever be "
        f"scheduled on a registered GPU host; `runs-on` reads {value!r}"
    )
    assert set(labels) == set(GPU_RUNNER_LABELS), (
        f"gpu.yml must target the {list(GPU_RUNNER_LABELS)} runner and no other: the "
        f"labels are how the host is selected, and it names {list(labels)}"
    )


def test_the_workflow_declares_exactly_one_job(repo_root: Path) -> None:
    """ADR-0016 item 5 pins one job, ``G1 (onnxruntime on CUDA)``; a second is unmeasured."""
    jobs = list(_jobs(_read(repo_root, WORKFLOW_PATH)))

    assert jobs == ["gpu"], (
        "gpu.yml is the one real-engine measurement and carries exactly one job "
        f"(ADR-0016 item 5); its `jobs:` block declares {jobs}"
    )


def test_a_job_added_later_still_targets_the_gpu_runner(repo_root: Path) -> None:
    """A second job on a GitHub-hosted runner has no CUDA device (conventions §3).

    The shipped job's own labels are the pin above's property; this spec owns every
    runner a job added later would name, so an appended job cannot ride in behind a
    first-match read of ``runs-on``.
    """
    later = _runner_values(_read(repo_root, WORKFLOW_PATH))[1:]

    offenders = []
    for job, value in later:
        labels = _flow_sequence(value) if value else None
        if labels is None or set(labels) != set(GPU_RUNNER_LABELS):
            offenders.append(f"{job} names runs-on {value!r}")

    assert offenders == [], (
        "every job must target the [self-hosted, gpu] runner and no other: a GitHub-hosted "
        f"runner has no CUDA device (conventions §3, ADR-0016 item 5); {offenders}"
    )


def test_every_action_is_pinned_to_a_commit_sha(repo_root: Path) -> None:
    """A tag or a branch is movable, so it could change underneath the runner."""
    refs = _action_refs(_read(repo_root, WORKFLOW_PATH))

    assert refs, "gpu.yml must use the repository's pinned actions and names none"
    unpinned = [
        f"line {number}: {ref}" for number, ref in refs if PINNED_ACTION_REF.match(ref) is None
    ]
    assert unpinned == [], (
        "every `uses:` must name a 40-character commit SHA — a tag is movable and runs "
        "with this repository's token (.github/CI-CD.md); unpinned: " + ", ".join(unpinned)
    )


def test_the_shared_actions_keep_the_repository_wide_pin(repo_root: Path) -> None:
    """A one-workflow bump would leave the GPU lane on a different action commit."""
    lane_text = _read(repo_root, WORKFLOW_PATH)
    lane = _pinned_by_action(lane_text)
    referenced = _referenced_actions(lane_text)
    others = {
        path.name: _pinned_by_action(path.read_text(encoding="utf-8"))
        for path in sorted((repo_root / WORKFLOWS_DIRECTORY).glob("*.yml"))
        if path.name != WORKFLOW_PATH.name
    }

    drift: list[str] = []
    for action in SHARED_ACTIONS:
        revisions = {name: pins[action] for name, pins in others.items() if action in pins}
        expected = set(revisions.values())
        if len(expected) > 1:
            drift.append(f"{action} is not one pin repository-wide: {revisions}")
        elif action not in referenced:
            drift.append(f"gpu.yml must use {action} and names it nowhere")
        elif action not in lane:
            # The ref is a tag or a branch: the pin spec owns that failure.
            continue
        elif expected and lane[action] not in expected:
            drift.append(
                f"gpu.yml pins {action}@{lane[action]}, the other workflows pin {sorted(expected)}"
            )

    assert drift == [], (
        "the shared actions must carry one commit across every workflow, or a bump "
        "leaves one lane on a commit the others no longer use: " + "; ".join(drift)
    )


def test_the_sync_step_installs_the_locked_gpu_extra(repo_root: Path) -> None:
    """The CPU wheel beside the CUDA one leaves the lane measuring the CPU."""
    synced = _sync_steps(_steps(_read(repo_root, WORKFLOW_PATH)))

    assert len(synced) == 1, (
        "gpu.yml must resolve the environment exactly once, before it runs the layer; "
        f"the steps that run `uv sync` are {[_label(step) for step in synced]}"
    )
    assert "--frozen" in synced[0].run and GPU_EXTRA in synced[0].run, (
        "the lane must install exactly one wheel from the locked resolution: `--frozen` "
        f"and `{GPU_EXTRA}` (ADR-0016 item 3); its sync step runs {synced[0].run!r}"
    )


def test_no_step_after_the_sync_re_resolves_the_environment(repo_root: Path) -> None:
    """``uv run`` re-syncs without the GPU extra and removes the CUDA wheel."""
    steps = _steps(_read(repo_root, WORKFLOW_PATH))
    synced = _sync_steps(steps)

    assert synced, "gpu.yml must sync the GPU runtime before it runs the layer"
    launched = steps.index(synced[0])
    re_resolved = [_label(step) for step in steps[launched + 1 :] if "uv run" in step.run]

    assert re_resolved == [], (
        "every step after the sync must call `.venv/bin/python`: `uv run` re-syncs without "
        "`--extra inference-gpu` and removes the CUDA wheel, so the layer would serve from "
        f"the CPU (ADR-0016 item 5); these steps use it: {re_resolved}"
    )


def test_no_step_syncs_every_extra(repo_root: Path) -> None:
    """``--all-extras`` installs both wheels under one module name (ADR-0016 item 2)."""
    steps = _steps(_read(repo_root, WORKFLOW_PATH))
    all_extras = [_label(step) for step in steps if "--all-extras" in step.run]

    assert all_extras == [], (
        "`--all-extras` installs the CPU and the CUDA distribution under one module name, "
        f"so exactly one extra is allowed per sync; these steps pass it: {all_extras}"
    )


def test_the_layer_step_runs_the_gpu_marker_into_a_junit_report(repo_root: Path) -> None:
    """The measurement is ``-m gpu`` written to a junit file; either loss is a green lie."""
    steps = [step for step in _steps(_read(repo_root, WORKFLOW_PATH)) if "--junitxml" in step.run]

    assert len(steps) == 1, (
        "exactly one step must run the layer and write the junit report the assertion reads; "
        f"these steps write one: {[_label(step) for step in steps]}"
    )
    command = steps[0].run
    assert "-m gpu" in command and ".venv/bin/python" in command, (
        "the lane must run the gpu marker with `.venv/bin/python`, because `uv run` would "
        "re-sync without the extra and remove the CUDA wheel (ADR-0016 item 5); the layer "
        f"step runs {command!r}"
    )


_STEP_DOCUMENTS: tuple[str, ...] = (
    """\
jobs:
  gpu:
    runs-on: [self-hosted, gpu]
    steps:
      - name: Sync the GPU runtime
        run: uv sync --frozen --extra inference-gpu

      - run: uv run python -m pytest -m gpu -q

      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
""",
    """\
jobs:
  gpu:
    steps:
    - name: Sync the GPU runtime
      run: uv sync --frozen --extra inference-gpu
    - run: .venv/bin/python -m pytest -m gpu -q
""",
    """\
jobs:
  gpu:
    steps:
      - run: |
        cat > snippet.yml <<'PY'
        - name: not a step
        PY
        .venv/bin/python snippet.yml
""",
)

_EXPECTED_STEPS: list[list[tuple[str, str]]] = [
    [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", "uv run python -m pytest -m gpu -q"),
        ("", ""),
    ],
    [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", ".venv/bin/python -m pytest -m gpu -q"),
    ],
    [
        (
            "",
            "cat > snippet.yml <<'PY'\n- name: not a step\nPY\n.venv/bin/python snippet.yml",
        )
    ],
]


def test_the_step_reader_sees_unnamed_steps_and_reads_their_bodies() -> None:
    """A step that declares no ``name:`` is still a step, and its shell is still read.

    The documents are the shapes a later edit can introduce: an unnamed ``- run:``
    between two named steps, a list indented at the ``steps:`` key itself, an unnamed
    block scalar, and a shell body whose own text looks like a step opener.
    """
    observed = [
        [(step.name, step.run) for step in _steps(document)] for document in _STEP_DOCUMENTS
    ]

    assert observed == _EXPECTED_STEPS, (
        "a step opens at any `- name:`, `- run:`, `- uses:` or `- id:` item at the list's "
        "indentation, whatever that indentation is, and its `run:` body is every line "
        "deeper than the key that opens it; the reader saw " + repr(observed)
    )


#: A step opener spelled the legal ways the plain ``- run:`` rule does not cover.
_STEP_OPENER_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    ("padded-colon", "      - run : {command}\n", ""),
    ("double-quoted-key", '      - "run": {command}\n', ""),
    ("single-quoted-key", "      - 'run': {command}\n", ""),
    ("flow-mapping", "      - {{run: {command}}}\n", ""),
    ("flow-mapping-beside-name", "      - {{name: Later, run: {command}}}\n", "Later"),
)

#: The two shells an unread step would hide from the guard.
_STEP_OPENER_COMMANDS = ("uv run python -m pytest -m gpu -q", "uv sync --all-extras")

#: Keys that may legally open a step without being an opener the specs know.
_ORPHAN_STEP_ITEMS: tuple[tuple[str, str], ...] = (
    (
        "if-first",
        "      - if: always()\n        run: uv run python -m pytest -m gpu -q\n",
    ),
    (
        "env-first",
        "      - env:\n          PYTHONPATH: tests\n"
        "        run: uv run python -m pytest -m gpu -q\n",
    ),
    (
        "timeout-first",
        "      - timeout-minutes: 5\n        run: uv run python -m pytest -m gpu -q\n",
    ),
)

#: A step that declares two ``run:`` keys: the second must never replace the first.
_DUPLICATE_RUN_DOCUMENT = """\
jobs:
  gpu:
    runs-on: [self-hosted, gpu]
    steps:
      - name: Sync the GPU runtime
        run: uv sync --frozen --extra inference-gpu
        run: uv run python -m pytest -m gpu -q
"""

#: A step item the reader cannot attribute to the list it sits in.
_UNREADABLE_STEP_ITEMS: tuple[tuple[str, str], ...] = (
    ("bare-scalar", "      - uv sync --all-extras\n"),
    ("misfit-indent", "        - run : uv run python -m pytest -m gpu -q\n"),
    (
        "duplicate-flow-run",
        "      - {run: uv sync --all-extras, run: uv run python -m pytest -m gpu -q}\n",
    ),
)

#: The spellings a job key may take; the bare row is the shipped file's own.
_JOB_KEY_SPELLINGS: tuple[tuple[str, str], ...] = (
    ("bare", "  cheap:\n    runs-on: ubuntu-latest\n"),
    ("double-quoted", '  "cheap":\n    runs-on: ubuntu-latest\n'),
    ("single-quoted", "  'cheap':\n    runs-on: ubuntu-latest\n"),
    ("padded-colon", "  cheap :\n    runs-on: ubuntu-latest\n"),
    ("commented-key", "  cheap:  # the cheap lane\n    runs-on: ubuntu-latest\n"),
)

#: Job entries the line reader cannot read; both are legal YAML.
_UNREADABLE_JOB_ENTRIES: tuple[tuple[str, str], ...] = (
    ("no-colon", "  cheap\n"),
    ("inline-body", "  cheap: {runs-on: ubuntu-latest}\n"),
)


def _workflow_after_the_sync(item: str) -> str:
    """Return a one-job workflow whose sync step is followed by one list item.

    Args:
        item: The item's lines, dash and indentation included.

    Returns:
        The workflow document, ending with the item.

    """
    return (
        "jobs:\n"
        "  gpu:\n"
        "    runs-on: [self-hosted, gpu]\n"
        "    steps:\n"
        "      - name: Sync the GPU runtime\n"
        "        run: uv sync --frozen --extra inference-gpu\n"
    ) + item


def _workflow_with_second_job(entry: str) -> str:
    """Return a one-job workflow followed by one more job entry.

    Args:
        entry: The job's lines, key and indentation included.

    Returns:
        The workflow document, ending with the job.

    """
    return (
        "jobs:\n"
        "  gpu:\n"
        "    runs-on: [self-hosted, gpu]\n"
        "    steps:\n"
        "      - run: .venv/bin/python -m pytest -m gpu -q\n"
    ) + entry


@pytest.mark.parametrize(
    ("template", "command", "name"),
    [
        pytest.param(template, command, name, id=f"{identifier}-{index}")
        for index, command in enumerate(_STEP_OPENER_COMMANDS)
        for identifier, template, name in _STEP_OPENER_TEMPLATES
    ],
)
def test_the_step_reader_reads_every_spelling_of_a_step_opener(
    template: str, command: str, name: str
) -> None:
    """A quoted, padded or flow-mapping opener is the same step as the plain one.

    The reader normalises the key rather than listing the spellings, so the two
    shells an unnamed step could hide — a ``uv run`` that re-resolves the
    environment and an ``--all-extras`` sync — are read from every spelling, and a
    flow mapping that names its step beside its shell is split rather than read as
    one entry.
    """
    observed = [
        (step.name, step.run)
        for step in _steps(_workflow_after_the_sync(template.format(command=command)))
    ]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        (name, command),
    ], (
        "a list item opens a step whether its key is quoted, carries a space before the "
        "colon or is written as a flow mapping; a step the reader cannot see is a shell "
        f"the guard never judges, and the reader saw {observed}"
    )


@pytest.mark.parametrize("item", [pytest.param(item, id=name) for name, item in _ORPHAN_STEP_ITEMS])
def test_an_item_with_no_opener_key_opens_its_own_step(item: str) -> None:
    """An item the reader cannot name still owns its body; the step above keeps its own."""
    observed = [(step.name, step.run) for step in _steps(_workflow_after_the_sync(item))]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", "uv run python -m pytest -m gpu -q"),
    ], (
        "every list item inside `steps:` opens a step, so a `run:` line under an `if:`, "
        "`env:` or `timeout-minutes:` opener belongs to that step; a reader that does not "
        "open it overwrites the previous step's body and reports a misleading failure; the "
        f"reader saw {observed}"
    )


def test_the_step_reader_never_replaces_a_body_it_already_read() -> None:
    """A second ``run:`` key in one step is refused, never silently substituted."""
    with pytest.raises(WorkflowShapeError):
        _steps(_DUPLICATE_RUN_DOCUMENT)


@pytest.mark.parametrize(
    "item", [pytest.param(item, id=name) for name, item in _UNREADABLE_STEP_ITEMS]
)
def test_the_step_reader_refuses_an_item_it_cannot_open(item: str) -> None:
    """An item the reader cannot read is reported, never dropped from the list."""
    with pytest.raises(WorkflowShapeError):
        _steps(_workflow_after_the_sync(item))


@pytest.mark.parametrize(
    "entry", [pytest.param(entry, id=name) for name, entry in _JOB_KEY_SPELLINGS]
)
def test_the_job_reader_reads_every_spelling_of_a_job_key(entry: str) -> None:
    """A quoted or padded job key is still a job, so its runner is still read.

    The ``bare`` and ``commented-key`` rows are the calibration controls: the
    spellings the shipped file could use must keep reading as a job, so the spec
    cannot pass by refusing everything.
    """
    observed = list(_jobs(_workflow_with_second_job(entry)))

    assert observed == ["gpu", "cheap"], (
        "every key inside `jobs:` is a job, whatever its quoting or the space before its "
        "colon; a job the reader cannot see keeps its `runs-on` out of the runner pins; "
        f"the reader saw {observed}"
    )


@pytest.mark.parametrize(
    "entry", [pytest.param(entry, id=name) for name, entry in _UNREADABLE_JOB_ENTRIES]
)
def test_the_job_reader_refuses_an_entry_it_cannot_read(entry: str) -> None:
    """A job entry the reader cannot read fails the guard instead of disappearing."""
    with pytest.raises(WorkflowShapeError):
        _jobs(_workflow_with_second_job(entry))


def test_both_embedded_scripts_parse(repo_root: Path) -> None:
    """A syntax error in a heredoc is a dispatch that fails after the host is booked."""
    scripts = _scripts(_read(repo_root, WORKFLOW_PATH))

    assert len(scripts) == 2, (
        "the lane embeds two scripts — the preflight and the junit assertion — and this "
        f"reader must see exactly those; found {[tag for tag, _source in scripts]}"
    )
    unparseable: list[str] = []
    for index, (tag, source) in enumerate(scripts, start=1):
        try:
            ast.parse(source)
        except SyntaxError as error:
            unparseable.append(f"script {index} ({tag}) line {error.lineno}: {error.msg}")

    assert unparseable == [], (
        "both embedded scripts must parse, because a syntax error only shows up on the "
        "dispatch it breaks: " + "; ".join(unparseable)
    )


def test_the_preflight_requires_every_cache_key_the_suite_serves(repo_root: Path) -> None:
    """A key the preflight forgets is a cold cache the layer discovers mid-run.

    The preflight imports the four sentinels from ``factories.inference`` instead of
    spelling them, so the pin is on the constants it binds: a copied literal would drift
    from the registry the suite actually serves.
    """
    scripts = _scripts(_read(repo_root, WORKFLOW_PATH))
    preflight = _script_defining(scripts, "MODEL_KEYS")

    assert preflight, "the preflight script must define MODEL_KEYS; it was not found in gpu.yml"
    imported = _imported_names(preflight, "factories.inference")
    checked = _tuple_items(preflight, "MODEL_KEYS")
    absent_import = sorted(name for name in CACHE_KEY_CONSTANTS if name not in imported)
    absent_check = sorted(name for name in CACHE_KEY_CONSTANTS if name not in checked)

    assert absent_import == [], (
        "the preflight must import every cache key from the fixture registry, so the keys "
        f"the runner provisions are the keys the suite reads; it does not import "
        f"{absent_import}"
    )
    assert absent_check == [], (
        "the preflight must require every cached model the suite serves, or a warm cache "
        f"reaches the layer half-provisioned; MODEL_KEYS omits {absent_check} "
        f"({ {name: CACHE_KEY_CONSTANTS[name] for name in absent_check} })"
    )


def test_the_junit_assertion_expects_every_case_the_layer_has(repo_root: Path) -> None:
    """A stale count lets a lost case report the lane green."""
    scripts = _scripts(_read(repo_root, WORKFLOW_PATH))
    junit = _script_defining(scripts, "EXPECTED_TESTS")

    assert junit, "the junit step must pin EXPECTED_TESTS; it was not found in gpu.yml"
    expected = _assigned_int(junit, "EXPECTED_TESTS")
    assert expected is not None, "EXPECTED_TESTS must be an integer literal in the junit script"
    collected = _collected_gpu_cases(repo_root)

    assert expected == collected, (
        f"gpu.yml asserts {expected} case(s) while `-m gpu` collects {collected}: a lost or "
        "added case must redden the lane, and a stale constant would certify the loss "
        "(ADR-0016 item 5)"
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("EXPECTED_TESTS = 8\n", 8, id="bare"),
        pytest.param(
            "EXPECTED_TESTS = 8  # the eight cases the layer collects\n", 8, id="trailing-comment"
        ),
        pytest.param("EXPECTED_TESTS = 8\t# measured\n", 8, id="tab-before-comment"),
        pytest.param(
            'EXPECTED_TESTS = 8\n\nif __name__ == "__main__":\n    pass\n', 8, id="lines-follow"
        ),
        pytest.param("EXPECTED_TESTS = eight\n", None, id="not-an-integer"),
    ],
)
def test_the_junit_constant_reader_takes_the_number_past_a_comment(
    source: str, expected: int | None
) -> None:
    """A comment beside ``EXPECTED_TESTS`` documents the number; it does not hide it.

    The last row is the control: a value that is not an integer must stay absent, so
    the count spec still fails closed instead of reading a number that is not there.
    """
    assert _assigned_int(source, "EXPECTED_TESTS") == expected


def test_the_workflow_is_recorded_as_not_blocking_merge(repo_root: Path) -> None:
    """The table is the record that a dispatch-only lane does not gate a pull request."""
    text = _read(repo_root, CI_CD_PATH)
    row = _table_row(text, WORKFLOW_PATH.name)

    assert row is not None, (
        f"{CI_CD_PATH} must record {WORKFLOW_PATH.name} in its workflow table, because the "
        "table is where a reader learns the lane exists and what it gates"
    )
    assert len(row) >= 3, f"the table row must carry a 'Blocks merge' cell; got {row}"
    assert "manual" in row[1].lower(), (
        "the table must record that only an operator starts the lane; the trigger cell is "
        f"{row[1]!r}"
    )
    assert row[2] == "no", (
        "a required check only an operator can start would hold every pull request open "
        f"(ADR-0016, conventions §10.1); the table records {row[2]!r}"
    )


def test_the_required_check_list_never_names_the_gpu_lane(repo_root: Path) -> None:
    """A dispatch-only check in the required set is a permanently pending PR."""
    fence = _fenced_block_after_heading(_read(repo_root, CI_CD_PATH), BRANCH_PROTECTION_HEADING)

    assert fence is not None, (
        f"{CI_CD_PATH} must keep the {BRANCH_PROTECTION_HEADING!r} fence, which is where the "
        "required status checks are listed"
    )
    named = [line for line in fence.splitlines() if "gpu" in line.lower()]

    assert named == [], (
        "the required-check list must never name the GPU lane: no pull request can start "
        "it, so requiring it would block every pull request (ADR-0016, conventions §10.1); "
        f"it names {named}"
    )


# --- Block-scalar headers and block keys ---------------------------------------
#
# The reader's grammar, pinned from the outside. YAML does not enumerate the headers
# that open a block scalar: `[|>]`, then an optional chomping indicator and an optional
# indentation indicator, in either order. A `run:` whose header the reader does not
# recognise is read as the shell text `"|2"`, so the real command is never judged and the
# step passes every spec that reads it. The block key has the same hole: `steps :` and
# `"steps":` are `steps:`, and a reader that requires the bare spelling reads the job as
# zero steps, so the six specs that read those steps fail for an unrelated reason.

#: Every legal block-scalar header a ``run:`` key may carry, with its own label.
_BLOCK_SCALAR_HEADERS: tuple[tuple[str, str], ...] = (
    ("literal", "|"),
    ("literal-strip", "|-"),
    ("literal-keep", "|+"),
    ("folded", ">"),
    ("folded-strip", ">-"),
    ("folded-keep", ">+"),
    ("literal-indent-2", "|2"),
    ("literal-indent-2-strip", "|2-"),
    ("literal-keep-indent-2", "|+2"),
    ("folded-indent-2-strip", ">2-"),
    ("literal-indent-9", "|9"),
    # Beyond the card's list on purpose: `[|>][+-]?[1-9]?[+-]?` is the whole grammar,
    # so these two rows pass only if the reader normalises the header instead of
    # enumerating the rows above.
    ("literal-keep-indent-3", "|3+"),
    ("folded-indent-9-strip", ">9-"),
)

#: Header-shaped ``run:`` values YAML does not allow: they are reported, never run.
#: Each one is outside ``[|>][+-]?[1-9]?[+-]?``, so a reader that normalises the header
#: by that grammar cannot accept it.
_UNREADABLE_BLOCK_SCALAR_HEADERS: tuple[tuple[str, str], ...] = (
    ("zero-indent", "|0"),
    ("two-digit-indent", "|10"),
    ("trailing-text", ">2x"),
)

#: Every legal header followed by a comment, with its own label. YAML allows a comment
#: after the header that opens a block scalar, so the comment is the comment and the
#: body below it is the step's shell. Built from :data:`_BLOCK_SCALAR_HEADERS` so the
#: rows cannot become a list of the spellings the card happened to name.
_COMMENTED_BLOCK_SCALAR_HEADERS: tuple[tuple[str, str], ...] = (
    *(
        (f"{identifier}-commented", f"{header}  # a comment")
        for identifier, header in _BLOCK_SCALAR_HEADERS
    ),
    # Beyond the card's list on purpose: a comment may carry no text at all.
    ("literal-empty-comment", "|  #"),
)

#: Header-shaped ``run:`` values with two chomping indicators, with their own labels.
#: YAML allows at most one chomping indicator and at most one indentation indicator, in
#: either order, so every row is a header-shaped value the reader must report rather
#: than read.
_DOUBLE_CHOMPING_HEADERS: tuple[tuple[str, str], ...] = (
    ("plus-minus", "|+-"),
    ("minus-plus", ">-+"),
    ("plus-plus", "|++"),
    ("minus-minus", ">--"),
)

#: Header-shaped ``run:`` values whose comment is separated from the header by a tab,
#: with their own labels. YAML separates a block-scalar header from its comment with a
#: space; a tab is content, so both PyYAML 6 and ruamel.yaml raise a ``ScannerError`` on
#: every row and the body below it belongs to no header a parser accepts. Both indicator
#: axes are crossed on purpose: a check keyed on the literal ``|`` leaves the folded
#: ``>`` and the ``|2`` indentation-indicator spellings open, and those rows are the same
#: defect half-closed.
_TAB_SEPARATED_COMMENT_HEADERS: tuple[tuple[str, str], ...] = (
    ("literal-tab-commented", "|\t# c"),
    ("literal-space-tab-commented", "| \t# c"),
    ("folded-tab-commented", ">\t# c"),
    ("folded-space-tab-commented", "> \t# c"),
    ("literal-indented-tab-commented", "|2\t# c"),
)

#: The spellings a block key may take; ``{}`` marks the key's own name and ``bare`` is
#: the spelling the shipped file uses.
_BLOCK_KEY_SPELLINGS: tuple[tuple[str, str], ...] = (
    ("bare", "{}:"),
    ("padded-colon", "{} :"),
    ("double-quoted", '"{}":'),
    ("single-quoted", "'{}':"),
    ("commented", "{}:  # the block"),
)

#: A shell body that spells ``steps:``; the block is already open, so it is body text.
_STEPS_KEY_IN_A_BODY_DOCUMENT = """\
jobs:
  gpu:
    runs-on: [self-hosted, gpu]
    steps:
      - name: Sync the GPU runtime
        run: |
          cat > snippet.yml <<'PY'
          steps:
            - name: not a step
            - run: uv run python -m pytest -m gpu -q
          PY
          .venv/bin/python snippet.yml
      - run: .venv/bin/python -m pytest -m gpu -q
"""

#: A job whose ``env:`` carries a key named ``steps:`` with an inline value. Only the
#: key at the job's own level opens the step list, so the nested key is left alone and
#: both real steps are read.
_NESTED_STEPS_KEY_DOCUMENT = """\
jobs:
  gpu:
    runs-on: [self-hosted, gpu]
    env:
      steps: a value
    steps:
      - name: Sync the GPU runtime
        run: uv sync --frozen --extra inference-gpu
      - run: .venv/bin/python -m pytest -m gpu -q
"""

#: The same nesting, but the nested key opens a block: a reader that opens here reads
#: the ``env:`` entries as steps and loses both real ones.
_NESTED_STEPS_BLOCK_DOCUMENT = """\
jobs:
  gpu:
    runs-on: [self-hosted, gpu]
    env:
      steps:
        - name: not a step
        - run: echo env only
    steps:
      - name: Sync the GPU runtime
        run: uv sync --frozen --extra inference-gpu
      - run: .venv/bin/python -m pytest -m gpu -q
"""

#: A job whose only ``steps:`` key is nested inside ``env:``: the job declares no steps.
_NESTED_STEPS_KEY_ONLY_DOCUMENT = """\
jobs:
  gpu:
    runs-on: [self-hosted, gpu]
    env:
      steps: a value
"""

#: A job whose own ``steps:`` key carries a flow sequence instead of a block. A line
#: reader cannot see the items of a flow sequence, so the job would read as zero steps.
_INLINE_STEPS_KEY_DOCUMENT = """\
jobs:
  gpu:
    steps: [.venv/bin/python -m pytest]
"""

#: A nested block sequence inside a step: the reader refuses it rather than guess.
_NESTED_SEQUENCE_DOCUMENT = """\
jobs:
  gpu:
    runs-on: [self-hosted, gpu]
    steps:
      - name: Later
        with:
          args:
            - value
"""


def _block_scalar_item(header: str, command: str) -> str:
    """Return one unnamed step whose ``run:`` value is a block-scalar header.

    Args:
        header: The block-scalar header, ``|``- or ``>``-shaped.
        command: The shell body the header opens.

    Returns:
        The step's lines, dash and indentation included.

    """
    return f"      - run: {header}\n          {command}\n"


def _workflow_with_a_spelled_steps_key(spelling: str) -> str:
    """Return a one-job workflow whose ``steps:`` key is written one legal way.

    Args:
        spelling: The key's template, ``{}`` marking the key's name.

    Returns:
        The workflow document, ending with the second step.

    """
    return (
        "jobs:\n"
        "  gpu:\n"
        "    runs-on: [self-hosted, gpu]\n"
        f"    {spelling.format('steps')}\n"
        "      - name: Sync the GPU runtime\n"
        "        run: uv sync --frozen --extra inference-gpu\n"
        "      - run: .venv/bin/python -m pytest -m gpu -q\n"
    )


def _workflow_with_a_spelled_jobs_key(spelling: str) -> str:
    """Return a one-job workflow whose ``jobs:`` key is written one legal way.

    Args:
        spelling: The key's template, ``{}`` marking the key's name.

    Returns:
        The workflow document, holding the one shipped job.

    """
    return (
        f"{spelling.format('jobs')}\n"
        "  gpu:\n"
        "    runs-on: [self-hosted, gpu]\n"
        "    steps:\n"
        "      - run: .venv/bin/python -m pytest -m gpu -q\n"
    )


@pytest.mark.parametrize(
    "header",
    [pytest.param(header, id=identifier) for identifier, header in _BLOCK_SCALAR_HEADERS],
)
def test_the_step_reader_reads_a_uv_run_body_under_every_block_scalar_header(header: str) -> None:
    """A ``|2`` or ``>2-`` header still opens the body that holds the real shell.

    The owning semantic spec is ``test_no_step_after_the_sync_re_resolves_the_environment``:
    a reader that takes the header for the shell leaves that spec green on a step that
    re-resolves the environment with ``uv run``.

    Args:
        header: The block-scalar header the step's ``run:`` carries.

    """
    command = "uv run python -m pytest -m gpu -q"
    observed = [
        (step.name, step.run)
        for step in _steps(_workflow_after_the_sync(_block_scalar_item(header, command)))
    ]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", command),
    ], (
        f"`run: {header}` is a legal block-scalar header, so the command below it is the "
        "step's own shell; a reader that does not recognise the header reads the header "
        "text as the shell and certifies a step it never judged, leaving "
        "test_no_step_after_the_sync_re_resolves_the_environment green on a `uv run` step; "
        f"the reader saw {observed}"
    )


@pytest.mark.parametrize(
    "header",
    [pytest.param(header, id=identifier) for identifier, header in _BLOCK_SCALAR_HEADERS],
)
def test_the_step_reader_reads_an_all_extras_sync_under_every_block_scalar_header(
    header: str,
) -> None:
    """The same headers must expose ``uv sync --all-extras`` to the sync spec.

    The owning semantic spec is ``test_no_step_syncs_every_extra``: a header read as the
    shell keeps an ``--all-extras`` sync out of its scan.

    Args:
        header: The block-scalar header the step's ``run:`` carries.

    """
    command = "uv sync --all-extras"
    observed = [
        (step.name, step.run)
        for step in _steps(_workflow_after_the_sync(_block_scalar_item(header, command)))
    ]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", command),
    ], (
        f"`run: {header}` is a legal block-scalar header, so the sync below it is the step's "
        "own shell; a reader that does not recognise the header never shows that shell to "
        "test_no_step_syncs_every_extra, so a CPU wheel installed beside the CUDA one would "
        f"pass the guard; the reader saw {observed}"
    )


@pytest.mark.parametrize(
    "header",
    [pytest.param(header, id=identifier) for identifier, header in _COMMENTED_BLOCK_SCALAR_HEADERS],
)
def test_the_step_reader_reads_the_body_below_a_commented_block_scalar_header(
    header: str,
) -> None:
    """A comment after a legal header is the comment, never the shell it opens.

    YAML allows a comment after the header that opens a block scalar, so refusing the
    header refuses a legal workflow, and taking the header for the shell certifies a
    step whose real command is never judged. The comment is not part of the body
    either: the body is the line below the key, dedented.

    Args:
        header: A legal block-scalar header with a trailing comment.

    """
    command = "uv run python -m pytest -m gpu -q"
    observed = [
        (step.name, step.run)
        for step in _steps(_workflow_after_the_sync(_block_scalar_item(header, command)))
    ]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", command),
    ], (
        f"`run: {header}` opens a block scalar whose header carries a comment, so the "
        "command below it is the step's own shell and the comment is never part of it; a "
        "reader that takes the header for the shell certifies a step it never judged, and "
        "a reader that refuses the comment refuses a legal workflow; the reader saw "
        f"{observed}"
    )


@pytest.mark.parametrize(
    "header",
    [
        pytest.param(header, id=identifier)
        for identifier, header in _UNREADABLE_BLOCK_SCALAR_HEADERS
    ],
)
def test_the_step_reader_reports_a_run_header_that_is_not_a_block_scalar(header: str) -> None:
    """A header-shaped value YAML forbids is reported with its line, never run as a shell.

    Args:
        header: A ``|``- or ``>``-shaped value that is not a legal header.

    """
    command = "uv run python -m pytest -m gpu -q"

    with pytest.raises(WorkflowShapeError) as raised:
        _steps(_workflow_after_the_sync(_block_scalar_item(header, command)))

    message = str(raised.value)
    assert re.search(rf"line 7\b.*{re.escape(header)}", message), (
        f"`run: {header}` is not a block-scalar header YAML allows, so the step's shell "
        "cannot be read at all; the reader must report the line it could not read — name "
        f"line 7 and quote the header — instead of taking it for the shell, and it said "
        f"{message!r}"
    )


@pytest.mark.parametrize(
    "header",
    [pytest.param(header, id=identifier) for identifier, header in _DOUBLE_CHOMPING_HEADERS],
)
def test_the_step_reader_reports_a_header_with_two_chomping_indicators(header: str) -> None:
    """A header carrying two chomping indicators is reported with its line, never read.

    YAML allows one chomping indicator and one indentation indicator, in either order,
    so ``|+-`` is header-shaped and illegal: a grammar that admits a second indicator
    reads the body under a header no YAML parser would accept. The step's shell is then
    judged under a shape the file does not mean, which is the one thing this reader
    reports instead of guessing.

    Args:
        header: A ``|``- or ``>``-shaped value with two chomping indicators.

    """
    command = "uv run python -m pytest -m gpu -q"

    with pytest.raises(WorkflowShapeError) as raised:
        _steps(_workflow_after_the_sync(_block_scalar_item(header, command)))

    message = str(raised.value)
    assert re.search(rf"line 7\b.*{re.escape(header)}", message), (
        f"`run: {header}` carries two chomping indicators, which no YAML block-scalar "
        "header allows, so the reader must report the line it could not read — name line 7 "
        f"and quote the header — instead of reading a body under it, and it said {message!r}"
    )


@pytest.mark.parametrize(
    "header",
    [pytest.param(header, id=identifier) for identifier, header in _TAB_SEPARATED_COMMENT_HEADERS],
)
def test_the_step_reader_reports_a_header_whose_comment_is_separated_by_a_tab(header: str) -> None:
    """A tab before the header's comment is content, so the header is reported.

    YAML separates a block-scalar header from its comment with a space, and a tab is
    not that space: PyYAML 6 and ruamel.yaml both raise a ``ScannerError`` on a document
    whose header carries one. A reader that strips any whitespace before the ``#`` reads
    the body under a header no parser accepts — a shell judged under a shape the file
    does not mean, which is the one thing this reader reports instead of guessing.

    Args:
        header: A block-scalar header whose comment is separated by a tab.

    """
    command = "uv run python -m pytest -m gpu -q"

    with pytest.raises(WorkflowShapeError) as raised:
        _steps(_workflow_after_the_sync(_block_scalar_item(header, command)))

    message = str(raised.value)
    assert re.search(rf"line 7\b.*{re.escape(header)}", message), (
        f"`run: {header!r}` separates its comment from the header with a tab, and YAML "
        "reads a tab as content, so both reference parsers reject the document; the "
        "reader must report the line it could not read — name line 7 and quote the "
        f"value — instead of reading a body under that header, and it said {message!r}"
    )


@pytest.mark.parametrize(
    "spelling",
    [pytest.param(template, id=identifier) for identifier, template in _BLOCK_KEY_SPELLINGS],
)
def test_the_step_reader_opens_a_steps_block_in_every_legal_key_spelling(spelling: str) -> None:
    """A quoted, padded or commented ``steps:`` key still opens the list it names.

    Args:
        spelling: The key's template, ``{}`` marking the key's name.

    """
    observed = [
        (step.name, step.run) for step in _steps(_workflow_with_a_spelled_steps_key(spelling))
    ]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", ".venv/bin/python -m pytest -m gpu -q"),
    ], (
        "`steps:` may be quoted, carry a space before its colon or a trailing comment, and "
        "every spelling is the same block; a reader that requires the bare spelling reads the "
        "job as zero steps, so six specs fail for an unrelated reason — the sync count, the "
        "`uv run` scan, the junit step, both embedded scripts, the preflight keys and the "
        f"junit count; the reader saw {observed}"
    )


@pytest.mark.parametrize(
    "spelling",
    [pytest.param(template, id=identifier) for identifier, template in _BLOCK_KEY_SPELLINGS],
)
def test_the_job_reader_opens_a_jobs_block_in_every_legal_key_spelling(spelling: str) -> None:
    """A quoted, padded or commented ``jobs:`` key still opens the block it names.

    Args:
        spelling: The key's template, ``{}`` marking the key's name.

    """
    observed = [
        (job, _mapping(lines).get("runs-on", ""))
        for job, lines in _jobs(_workflow_with_a_spelled_jobs_key(spelling)).items()
    ]

    assert observed == [("gpu", "[self-hosted, gpu]")], (
        "`jobs:` may be quoted, carry a space before its colon or a trailing comment, and "
        "every spelling is the same block; a reader that requires the bare spelling reads the "
        "file as zero jobs, so test_the_workflow_declares_exactly_one_job and every runner "
        f"pin judge an empty set; the reader saw {observed}"
    )


def test_a_steps_key_inside_a_shell_body_does_not_open_the_block() -> None:
    """Body text that spells ``steps:`` is the step's shell, never a second block."""
    observed = [(step.name, step.run) for step in _steps(_STEPS_KEY_IN_A_BODY_DOCUMENT)]

    assert observed == [
        (
            "Sync the GPU runtime",
            "cat > snippet.yml <<'PY'\n"
            "steps:\n"
            "  - name: not a step\n"
            "  - run: uv run python -m pytest -m gpu -q\n"
            "PY\n"
            ".venv/bin/python snippet.yml",
        ),
        ("", ".venv/bin/python -m pytest -m gpu -q"),
    ], (
        "a `steps:` line inside an open `run:` body is the shell's own text, because the block "
        "opened at the first `steps:` key; a reader that re-opens the block on the body line "
        "loses the step that wrote it and the step that follows; the reader saw " + repr(observed)
    )


def test_a_steps_key_nested_inside_another_job_key_does_not_open_the_step_list() -> None:
    """A ``steps:`` key deeper than the job's own key level is not the step list.

    The step list opens on the ``steps:`` key at a job's own key level — the shallowest
    key indentation inside the job — because that is where a job declares its steps. A
    key that merely shares the name inside another block (``env:`` here) is left alone:
    it neither opens the list nor is refused, so a legal workflow whose ``env:`` happens
    to carry a ``steps:`` entry reads exactly the steps the job declares.
    """
    observed = [(step.name, step.run) for step in _steps(_NESTED_STEPS_KEY_DOCUMENT)]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", ".venv/bin/python -m pytest -m gpu -q"),
    ], (
        "a `steps:` key nested inside another key of the job is not the job's step list: "
        "only the key at the job's own level opens it, and the nested one is left alone "
        "rather than read or refused; a reader that opens it reads the wrong steps, and a "
        f"reader that refuses it rejects a legal workflow; the reader saw {observed}"
    )


def test_a_steps_block_nested_inside_another_job_key_does_not_replace_the_step_list() -> None:
    """A nested ``steps:`` block must not take the list the job's own key opens.

    If the reader opens the block on the nested key, the job's own ``steps:`` key ends
    that block and every item below it is dropped, so the guard judges the ``env:``
    entries and never sees the steps the lane runs.
    """
    observed = [(step.name, step.run) for step in _steps(_NESTED_STEPS_BLOCK_DOCUMENT)]

    assert observed == [
        ("Sync the GPU runtime", "uv sync --frozen --extra inference-gpu"),
        ("", ".venv/bin/python -m pytest -m gpu -q"),
    ], (
        "a `steps:` block nested inside `env:` is not the job's step list; opening it "
        "there ends the block at the job's own `steps:` key, drops both items that follow "
        "and hands the guard the `env:` entries instead — leaving every step spec judging "
        f"a step the lane never runs; the reader saw {observed}"
    )


def test_a_job_whose_only_steps_key_is_nested_declares_no_steps() -> None:
    """A nested ``steps:`` is left alone even when the job declares no list of its own.

    The other direction of the same decision: the nested key is not read as the list,
    and it is not a shape the reader reports either, so the job reads as a job with no
    steps — which every step spec fails on loudly — rather than as a document the reader
    refused.
    """
    observed = [(step.name, step.run) for step in _steps(_NESTED_STEPS_KEY_ONLY_DOCUMENT)]

    assert observed == [], (
        "a job whose only `steps:` key sits inside `env:` declares no steps of its own; "
        "the nested key is left alone, so the reader returns no steps and the step specs "
        "fail on the empty list instead of the reader refusing a legal document; the "
        f"reader saw {observed}"
    )


def test_the_step_reader_refuses_a_job_level_steps_key_with_an_inline_value() -> None:
    """A job-level ``steps:`` holding a flow sequence is reported, not read as no steps.

    The ``steps:`` key at a job's own key level *is* the step list, so its value must be
    a block: a flow sequence hides every item from a line reader, and the job would read
    as zero steps while every spec over the lane's steps judged nothing. This is the half
    of the job-level rule that a nested ``steps:`` key must not reach — the nested key is
    left alone, the job's own key with a value it cannot read is refused.
    """
    with pytest.raises(WorkflowShapeError) as raised:
        _steps(_INLINE_STEPS_KEY_DOCUMENT)

    message = str(raised.value)
    expected = "`steps:` carries the inline value '[.venv/bin/python -m pytest]'"
    assert re.search(rf"line 3\b.*{re.escape(expected)}", message), (
        "a flow sequence under the job's own `steps:` key is not a block of steps, so "
        "the reader cannot see a single item and must report the line and the value it "
        f"could not read instead of reading the job as zero steps; it said {message!r}"
    )


def test_the_step_reader_refuses_a_nested_sequence_inside_a_step() -> None:
    """A step holding a nested block sequence is reported, not guessed at.

    This is the fail-closed bargain of the reader, pinned so a later change to it is a
    visible decision: YAML allows ``with:`` -> ``args:`` -> ``- value`` inside a step,
    and a line reader cannot tell that dash from a step opener, so it refuses the item
    and names both indents instead of dropping it.
    """
    with pytest.raises(WorkflowShapeError, match=r"indented 12 spaces, not the list's own 6"):
        _steps(_NESTED_SEQUENCE_DOCUMENT)
