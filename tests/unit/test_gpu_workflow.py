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

An action whose ``uses:`` names a tag is the pin spec's failure, never the shared-pin
spec's: the second spec compares only refs that are already 40-hex, so a mutation reddens
exactly one spec. The same split holds for the two constants the scripts define —
``MODEL_KEYS`` belongs to the cache-key spec and ``EXPECTED_TESTS`` to the count spec.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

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

#: The first line of a step: the list item's name.
_STEP_START = re.compile(r"^ {6}- name: (?P<name>.+)$")

#: A step's shell: a block scalar, or one inline command.
_RUN_KEY = re.compile(r"^ {8}run: (?P<value>.*)$")

#: The block-scalar indicators a ``run:`` body may open with.
_RUN_BLOCK_SCALARS = frozenset({"|", "|-", ">", ">-"})

#: The indentation a step's ``run:`` body carries in this file.
_RUN_BODY_INDENT = 10

#: A heredoc opener in a shell script: the tag alone, never a variable.
_HEREDOC_OPEN = re.compile(r"<<'(?P<tag>[A-Za-z_][A-Za-z0-9_]*)'")

#: The pytest ``--collect-only -q`` summary line.
_COLLECT_SUMMARY = re.compile(r"^(\d+)/(\d+) tests collected", re.MULTILINE)


@dataclass(frozen=True)
class _Step:
    """One step of the lane: the name it reports and the shell it runs, if any."""

    name: str
    run: str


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

    Args:
        text: The document to read.
        key: The block's key, as written at column 0.

    Returns:
        The block's lines with their common indentation removed, or an empty list when
        the document declares no such block.

    """
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.rstrip() == f"{key}:"), None)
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


def _steps(text: str) -> list[_Step]:
    """Return every step of the workflow, with its ``run:`` body dedented.

    Args:
        text: The workflow file.

    Returns:
        The steps in file order; ``run`` is empty for a step that runs no shell.

    """
    steps: list[_Step] = []
    name = ""
    body: list[str] = []
    collecting = False
    for line in text.splitlines():
        start = _STEP_START.match(line)
        if start is not None:
            if name:
                steps.append(_Step(name=name, run=textwrap.dedent("\n".join(body)).strip()))
            name = start.group("name")
            body = []
            collecting = False
            continue
        run_line = _RUN_KEY.match(line)
        if name and run_line is not None:
            inline = run_line.group("value").strip()
            if inline in _RUN_BLOCK_SCALARS:
                collecting = True
                continue
            body = [inline]
            collecting = False
            continue
        if not collecting:
            continue
        if line.strip() and not line.startswith(" " * _RUN_BODY_INDENT):
            collecting = False
            continue
        body.append(line)
    if name:
        steps.append(_Step(name=name, run=textwrap.dedent("\n".join(body)).strip()))
    return steps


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
    match = re.search(rf"^{constant} = (\d+)$", source, re.MULTILINE)
    return None if match is None else int(match.group(1))


def _collected_gpu_cases(repo_root: Path) -> int:
    """Return how many cases a ``-m gpu`` run collects in this checkout.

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
    assert match is not None, (
        f"the collection summary must state the case count; got {result.stdout[-2000:]!r}"
    )
    return int(match.group(1))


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
        f"the steps that run `uv sync` are {[step.name for step in synced]}"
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
    re_resolved = [step.name for step in steps[launched + 1 :] if "uv run" in step.run]

    assert re_resolved == [], (
        "every step after the sync must call `.venv/bin/python`: `uv run` re-syncs without "
        "`--extra inference-gpu` and removes the CUDA wheel, so the layer would serve from "
        f"the CPU (ADR-0016 item 5); these steps use it: {re_resolved}"
    )


def test_no_step_syncs_every_extra(repo_root: Path) -> None:
    """``--all-extras`` installs both wheels under one module name (ADR-0016 item 2)."""
    steps = _steps(_read(repo_root, WORKFLOW_PATH))
    all_extras = [step.name for step in steps if "--all-extras" in step.run]

    assert all_extras == [], (
        "`--all-extras` installs the CPU and the CUDA distribution under one module name, "
        f"so exactly one extra is allowed per sync; these steps pass it: {all_extras}"
    )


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
