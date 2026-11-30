"""I2 — the four gate commands must pass on the tree (conventions §9, §10).

The commands are the merge-gate contract: a tree where any of them fails cannot
be merged, whatever the feature work says. The suite is marked ``e2e`` because it
exercises the toolchain end to end, and the default marker selection excludes it
so it never re-enters itself.

Every gate runs with the scrubbed ``tool_environment`` fixture, so a gate cannot
silently resolve a tool from the interpreter that is running the tests instead of
from the project environment the repository pins.
"""

from __future__ import annotations

import subprocess
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.e2e

GATE_TIMEOUT_SECONDS = 900
DEFAULT_SELECTION_BUDGET_SECONDS = 60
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


def test_default_selection_finishes_within_sixty_seconds(
    repo_root: Path,
    tool_environment: dict[str, str],
) -> None:
    """The default selection must be green and finish inside its 60 s budget.

    The budget is measured here, in the e2e layer, because the default selection
    excludes the e2e marker and so cannot time itself from inside.
    """
    command = GATES["pytest-default"]

    started = time.monotonic()
    result = subprocess.run(
        command,
        cwd=repo_root,
        env=tool_environment,
        capture_output=True,
        text=True,
        timeout=GATE_TIMEOUT_SECONDS,
        check=False,
    )
    elapsed = time.monotonic() - started

    assert result.returncode == 0, (
        f"the default pytest selection must be green; {' '.join(command)} exited "
        f"{result.returncode}\nSTDOUT:\n{result.stdout[-6000:]}\n"
        f"STDERR:\n{result.stderr[-3000:]}"
    )
    assert elapsed < DEFAULT_SELECTION_BUDGET_SECONDS, (
        f"the default selection took {elapsed:.1f}s, "
        f"the budget is {DEFAULT_SELECTION_BUDGET_SECONDS}s"
    )
