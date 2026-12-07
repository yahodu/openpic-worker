"""The plain ceiling's scope: the stack-down workload, and the e2e job's two steps.

Contract: `docs/CONVENTIONS.md` §3 as the OP-180 ruling scopes it, and the decision
record that states the scope (`ADR-0030`).

§3's ``under 60 s`` ceiling was calibrated on the default selection **without the
backing services** — the workload the CI ``Tests`` and ``Merge result (merge ref)``
steps run, where the integration layer skips (`ADR-0027`). A default run with the
compose stack up executes the integration layer for real: measured 3450 passed /
267 skipped stack-down against 3698 passed / 1 skipped compose-live, and the
compose-live variant broke the plain ceiling while every test was green. CI must
therefore not hold that second workload to the first workload's number, and it is
not given a ceiling of its own either: the constants stay where `ADR-0027` put them
and the instrument keeps selecting from the command line alone.

The ``E2E (compose stack)`` job carries the consequence: it asserts the gate specs
— including the nested default selection — **before** the stack starts, and runs
the journey layer afterwards, with the stack up. These specs pin the three places
that statement lives: the standard, the record, and the job.
"""

from __future__ import annotations

import itertools
import re
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The §3 bullet that states the marker vocabulary and both suite ceilings.
_MARKERS_BULLET_HEADING = "- **Markers are enforced.**"

#: The job whose two-step shape this module pins. A rename must update this
#: constant **and** the existence spec that keeps the two-step pin from going inert.
_E2E_JOB_NAME = "E2E (compose stack)"

#: The step that runs the four gate commands, including the nested default
#: selection, while the backing services are down.
_GATES_STEP_NAME = "Run the quality gates (stack down)"

#: The step that runs the journey layer once the stack is up.
_JOURNEY_STEP_NAME = "Run the journey layer (stack live)"

#: The command the stack-down step must run: the gate specs, and nothing else.
_GATES_COMMAND = "uv run --frozen pytest -q -m e2e tests/e2e/test_quality_gates.py"

#: The command the stack-live step must run: the journey layer without the gates.
_JOURNEY_COMMAND = "uv run --frozen pytest -q -m e2e --deselect tests/e2e/test_quality_gates.py"

#: The step that brings the backing services up. The stack-down step must precede
#: it and the stack-live step must follow it, or the run is not the workload it
#: claims to be.
_STACK_START = "docker compose up -d --wait"

#: The two documented ceilings, as the words a record states them with. Either the
#: constant spelling (``60.0 s``) or the prose one (``60 s``, ``60 seconds``) is
#: enough: the record has to carry the number, not one spelling of it.
_PLAIN_CEILING = re.compile(r"\b60(?:\.0)?(?:\s*s\b|\s*seconds\b)")
_COVERAGE_CEILING = re.compile(r"\b90(?:\.0)?(?:\s*s\b|\s*seconds\b)")

#: The status row every accepted record carries (`docs/adr/template.md`).
_ACCEPTED_ROW = "| Status | Accepted |"


def _prose(text: str) -> str:
    """Return ``text`` folded to the shape prose assertions read.

    Case, the dash family and the hyphen-vs-space choice are orthography, not
    contract: a bullet that says ``stack-down`` and one that says ``stack down``
    state the same scope, so the comparison is made on this view of the text.

    Args:
        text: The document text.

    Returns:
        The lowercased text with every hyphen, en dash, em dash and underscore
        read as a space, and every run of whitespace collapsed to one space.

    """
    folded = text.lower().replace("\N{EN DASH}", "-").replace("\N{EM DASH}", "-")

    return " ".join(folded.replace("-", " ").replace("_", " ").split())


def _squash(text: str) -> str:
    """Return ``text`` with every run of whitespace collapsed to one space.

    A ``run:`` value may be a folded YAML scalar, so the argument vector is
    compared on a view where a line break is not part of the command. Case,
    hyphens and every character of the vector are kept.

    Args:
        text: The workflow fragment.

    Returns:
        The whitespace-collapsed fragment.

    """
    return " ".join(text.split())


def _markers_bullet(repo_root: Path) -> str:
    """Return the §3 ``Markers are enforced`` bullet with its continuation lines.

    Args:
        repo_root: The repository root.

    Returns:
        The bullet's text.

    """
    conventions = (repo_root / "docs" / "CONVENTIONS.md").read_text(encoding="utf-8")
    bullet: list[str] = []
    for line in conventions.splitlines():
        if bullet and line.startswith("- **"):
            break
        if bullet or line.startswith(_MARKERS_BULLET_HEADING):
            bullet.append(line)

    assert bullet, (
        "docs/CONVENTIONS.md §3 must keep its 'Markers are enforced' bullet: it is where "
        "the suite-duration contract is stated (§3, ADR-0027, ADR-0030)"
    )

    return "\n".join(bullet)


def _decision_record(repo_root: Path) -> str:
    """Return the text of the single ``ADR-0030`` record.

    Args:
        repo_root: The repository root.

    Returns:
        The record's text.

    """
    records = sorted((repo_root / "docs" / "adr").glob("ADR-0030-*.md"))

    assert len(records) == 1, (
        "docs/adr must hold exactly one ADR-0030 record for OP-180: the ruling that "
        "§3's plain ceiling bounds the stack-down workload is a decision a future "
        f"reader must be able to find; found {[record.name for record in records]}"
    )

    return records[0].read_text(encoding="utf-8")


def _job_block(workflow: str, name: str) -> str | None:
    """Return the YAML text of the job whose ``name:`` is ``name``.

    Every job in ``.github/workflows/ci.yml`` is a two-space-indented key under
    ``jobs:``, so a job's block runs from its key to the next job's key.

    Args:
        workflow: The workflow file's text.
        name: The job's ``name:`` value.

    Returns:
        The job's text, or ``None`` when the workflow declares no job of that name.

    """
    _, separator, jobs = workflow.partition("\njobs:\n")

    if not separator:
        return None

    starts = [match.start() for match in re.finditer(r"^  [A-Za-z0-9_-]+:$", jobs, re.MULTILINE)]
    bounds = [*starts, len(jobs)]
    for start, end in itertools.pairwise(bounds):
        block = jobs[start:end]
        if re.search(
            rf"^    name: ['\"]?{re.escape(name)}['\"]?$",
            block,
            re.MULTILINE,
        ):
            return block

    return None


def _step(job: str, name: str) -> str:
    """Return the YAML text of one step, up to the next step.

    Args:
        job: The job's text.
        name: The step's ``name:`` value.

    Returns:
        The step's text.

    """
    match = re.search(rf"^      - name: ['\"]?{re.escape(name)}['\"]?$", job, re.MULTILINE)

    assert match is not None, (
        f"the job must keep a step named {name!r}: the step is what separates the "
        "stack-down workload from the stack-live one (ADR-0030)"
    )

    body = job[match.end() :]
    boundary = re.search(r"^      - name: ", body, re.MULTILINE)

    return body if boundary is None else body[: boundary.start()]


class TestTheCeilingScope:
    """U26 — the plain ceiling is the stack-down workload's, and the job proves it.

    The specs read the three statements of one decision: the standard (§3), the
    record (`ADR-0030`) and the job (`.github/workflows/ci.yml`). A
    sentence the record has to carry is asserted in one spelling-insensitive
    view: ``stack-down`` and ``stack down`` are the same scope, and the step names
    appear bracketed, quoted or bare in prose.
    """

    def test_section_three_scopes_the_plain_ceiling_to_the_stack_down_workload(
        self, repo_root: Path
    ) -> None:
        """§3 must say which workload the 60 s ceiling was calibrated on.

        Args:
            repo_root: The repository root.

        """
        bullet = _markers_bullet(repo_root)
        prose = _prose(bullet)

        assert "without the backing services" in prose, (
            "conventions §3 must name the workload the plain ceiling bounds — the "
            "default selection as it runs 'without the backing services' (ADR-0030); "
            f"got:\n{bullet}"
        )
        assert "different workload" in prose, (
            "conventions §3 must say that the compose-live default run is a 'different "
            f"workload' and not the one the ceiling was calibrated on; got:\n{bullet}"
        )
        assert "stack down" in prose, (
            "conventions §3 must name the stack-down run as the bounded workload, or a "
            f"reader cannot tell which command the ceiling governs; got:\n{bullet}"
        )
        assert "adr 0030" in prose, (
            "conventions §3 must cite ADR-0030 where it scopes the plain ceiling, so "
            f"the standard and the recorded decision cannot drift; got:\n{bullet}"
        )
        assert "under 60 s" in bullet, (
            "conventions §3 must keep the plain ceiling's number: the scope sentence "
            f"narrows it, it does not replace it; got:\n{bullet}"
        )
        assert "under 90 s" in bullet, (
            "conventions §3 must keep the coverage-instrumented ceiling's number, which "
            f"the scope sentence does not change; got:\n{bullet}"
        )
        assert "coverage" in bullet, (
            f"§3 must still say which run the larger ceiling governs; got:\n{bullet}"
        )
        assert "OPENPIC_UNIT_BUDGET_SECONDS" in bullet, (
            "§3 must still name the override that raises either ceiling, which remains "
            "the remedy for a compose-live local run (ADR-0030); got:\n"
            f"{bullet}"
        )

    def test_the_decision_record_states_the_scope(self, repo_root: Path) -> None:
        """`ADR-0030` must state the scope, the unchanged numbers and the job shape.

        Args:
            repo_root: The repository root.

        """
        record = _decision_record(repo_root)
        prose = _prose(record)

        assert _ACCEPTED_ROW in record, (
            "ADR-0030 must be an accepted record — '| Status | Accepted |' — or the "
            f"scope it states is not the one the suite is held to; got:\n{record[:600]}"
        )
        assert "without the backing services" in prose, (
            "ADR-0030 must state that the plain ceiling bounds the default selection as "
            f"it runs 'without the backing services'; got:\n{record}"
        )
        assert "stack down" in prose, (
            "ADR-0030 must name the stack-down run as the bounded workload, or the "
            f"record does not scope the ceiling at all; got:\n{record}"
        )
        assert "different workload" in prose, (
            "ADR-0030 must state that the compose-live default run is a different "
            f"workload, not a slower instance of the bounded one; got:\n{record}"
        )
        assert "not bounded by" in prose, (
            "ADR-0030 must state that the compose-live default run is not bounded by the "
            f"plain ceiling, since that is the ruling; got:\n{record}"
        )
        assert _PLAIN_CEILING.search(prose) is not None, (
            "ADR-0030 must state that the plain ceiling stays at 60 s: the scope narrows "
            f"what it governs and changes no number; got:\n{record}"
        )
        assert _COVERAGE_CEILING.search(prose) is not None, (
            "ADR-0030 must state that the coverage-instrumented ceiling stays at 90 s, "
            f"or a reader imports a second ceiling from a silent change; got:\n{record}"
        )
        assert "e2e (compose stack)" in prose, (
            "ADR-0030 must name the 'E2E (compose stack)' job it constrains, or the "
            f"record states no consequence for CI; got:\n{record}"
        )
        assert "run the quality gates (stack down)" in prose, (
            "ADR-0030 must state that the job asserts the gate specs with the stack "
            f"down, naming the step; got:\n{record}"
        )
        assert "run the journey layer (stack live)" in prose, (
            "ADR-0030 must state that the journey layer runs with the stack up, after "
            f"the gate specs; got:\n{record}"
        )
        assert "stack up" in prose, (
            "ADR-0030 must say that the journey layer runs with the stack up: the "
            f"two-step shape is the decision, not a detail; got:\n{record}"
        )
        assert "test_quality_gates.py" in record, (
            "ADR-0030 must name the file the stack-down step selects, so the two steps "
            f"cannot be read as a split by chance; got:\n{record}"
        )
        assert "--deselect" in record, (
            "ADR-0030 must state that the stack-live step deselects the gate specs, or "
            f"the two steps would run the ceiling twice, once against the live stack; "
            f"got:\n{record}"
        )

    def test_the_e2e_job_asserts_the_gates_with_the_stack_down(self, repo_root: Path) -> None:
        """The job must run the gate specs before the stack, the journey after it.

        A tree without a job of that name makes this spec assert nothing, so the
        existence spec below is the loud half of the same pin.

        Args:
            repo_root: The repository root.

        """
        workflow = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        job = _job_block(workflow, _E2E_JOB_NAME)

        if job is None:
            return

        gates_step = _squash(_step(job, _GATES_STEP_NAME))
        journey_step = _squash(_step(job, _JOURNEY_STEP_NAME))
        squashed = _squash(job)

        assert _GATES_COMMAND in gates_step, (
            "the 'Run the quality gates (stack down)' step must run exactly "
            f"{_GATES_COMMAND!r}: it is the four gates, including the nested default "
            f"selection, that the plain ceiling bounds; got:\n{gates_step}"
        )
        assert _JOURNEY_COMMAND in journey_step, (
            "the 'Run the journey layer (stack live)' step must run exactly "
            f"{_JOURNEY_COMMAND!r}: the journey layer must not re-run the gate specs "
            f"against the live stack; got:\n{journey_step}"
        )
        assert _STACK_START in squashed, (
            f"the job must start the compose stack with {_STACK_START!r}, or the "
            "stack-live step does not run against the services"
        )

        gates_at = squashed.index(f"- name: {_GATES_STEP_NAME}")
        stack_at = squashed.index(_STACK_START)
        journey_at = squashed.index(f"- name: {_JOURNEY_STEP_NAME}")

        assert gates_at < stack_at < journey_at, (
            "the job must run the gate specs before the stack starts and the journey "
            "layer after it: the gate command is the stack-down workload the plain "
            "ceiling bounds, and the nest inside it would otherwise execute the "
            f"integration layer and break a ceiling it was never calibrated on; order "
            f"gates={gates_at}, stack={stack_at}, journey={journey_at}"
        )

    def test_the_e2e_job_exists_so_the_two_step_pin_cannot_go_inert(self, repo_root: Path) -> None:
        """The job named by ``_E2E_JOB_NAME`` must exist in the workflow.

        `test_the_e2e_job_asserts_the_gates_with_the_stack_down` filters the
        workflow by the job's name and asserts nothing when no job matches, which was
        the right shape while the job was still owned by another card and `main` had
        none. With the job present, that early return makes a *rename*
        indistinguishable from an *absence*: the two-step assertions silently stop
        running. This spec is the explicit half — the job is there, so the filter above
        always has something to filter.

        Args:
            repo_root: The repository root.

        """
        workflow = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        assert _job_block(workflow, _E2E_JOB_NAME) is not None, (
            f".github/workflows/ci.yml must declare a job named {_E2E_JOB_NAME!r}: the "
            "two-step spec filters the workflow by that exact name and asserts nothing "
            "when no job matches, so a rename would switch the two-step pin off without "
            "failing anything. Renaming the job means updating _E2E_JOB_NAME and this "
            "spec; dropping the job means dropping both specs deliberately."
        )
