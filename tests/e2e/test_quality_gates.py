"""I2 — the four gate commands must pass on the tree (conventions §9, §10).

The commands are the merge-gate contract: a tree where any of them fails cannot
be merged, whatever the feature work says. The suite is marked ``e2e`` because it
exercises the toolchain end to end, and the default marker selection excludes it
so it never re-enters itself.

Every gate runs with the scrubbed ``tool_environment`` fixture, so a gate cannot
silently resolve a tool from the interpreter that is running the tests instead of
from the project environment the repository pins.

The default selection's 60 s ceiling (conventions §3) is the **sum of the measured
``call`` phases**, and ``tests/fixtures/budget.py`` enforces it inside that run and
reports it as that run's exit code (``ADR-0027``). No spec here times a run: a wall
clock around ``uv run`` also charges ``uv`` start-up, interpreter start-up and
collection, which the ceiling does not count, so a reading near the ceiling fails
on the runner rather than on the suite.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from fixtures.budget import DEFAULT_UNIT_BUDGET_SECONDS

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.e2e

GATE_TIMEOUT_SECONDS = 900
GATES: dict[str, list[str]] = {
    "ruff-check": ["uv", "run", "--frozen", "ruff", "check", "."],
    "ruff-format-check": ["uv", "run", "--frozen", "ruff", "format", "--check", "."],
    "ty-check": ["uv", "run", "--frozen", "ty", "check"],
    "pytest-default": ["uv", "run", "--frozen", "pytest", "-q"],
}


@pytest.mark.parametrize(("gate", "command"), GATES.items(), ids=list(GATES))
def test_gate_command_passes(
    gate: str,
    command: list[str],
    repo_root: Path,
    tool_environment: dict[str, str],
) -> None:
    """Each gate command must exit zero on the tree."""
    result = subprocess.run(
        command,
        cwd=repo_root,
        env=tool_environment,
        capture_output=True,
        text=True,
        timeout=GATE_TIMEOUT_SECONDS,
        check=False,
    )

    assert result.returncode == 0, (
        f"gate {gate} failed: {' '.join(command)} exited {result.returncode}\n"
        f"STDOUT:\n{result.stdout[-6000:]}\nSTDERR:\n{result.stderr[-3000:]}"
    )


def test_default_selection_holds_the_sixty_second_call_phase_ceiling(
    repo_root: Path,
    tool_environment: dict[str, str],
) -> None:
    """The default selection must be green and inside §3's call-phase ceiling.

    The ceiling is the sum of the measured ``call`` phases of the default
    selection, not the wall clock around ``uv run``: ``tests/fixtures/budget.py``
    sums those phases and fails the session at exit when they cross
    :data:`fixtures.budget.DEFAULT_UNIT_BUDGET_SECONDS` (``ADR-0027``), so the
    exit code read here *is* the instrument's verdict. The scrubbed
    ``tool_environment`` does not forward ``OPENPIC_UNIT_BUDGET_SECONDS``, so the
    run always carries the documented ceiling.

    No clock is read here. A wall clock around the command also charges ``uv``
    start-up, interpreter start-up and collection, which the ceiling does not
    count, so the reading sits a fixed overhead above the measured total and
    flips between runners near the limit: on PR #349's e2e job the nested run
    exited 0 while the outer reading of 60.13 s failed a 60 s assertion by 0.2 %.
    Conventions §3 allows no wall-clock assertion, and the ceiling is already
    measured by the instrument that owns it.
    """
    command = GATES["pytest-default"]

    result = subprocess.run(
        command,
        cwd=repo_root,
        env=tool_environment,
        capture_output=True,
        text=True,
        timeout=GATE_TIMEOUT_SECONDS,
        check=False,
    )

    assert result.returncode == 0, (
        f"the default pytest selection must be green and inside the "
        f"{DEFAULT_UNIT_BUDGET_SECONDS:g} s call-phase ceiling that "
        f"tests/fixtures/budget.py enforces inside this run; {' '.join(command)} "
        f"exited {result.returncode}\nSTDOUT:\n{result.stdout[-6000:]}\n"
        f"STDERR:\n{result.stderr[-3000:]}"
    )
