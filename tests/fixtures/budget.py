"""The 60-second budget of the default suite, enforced at the end of the run.

Contract: `docs/CONVENTIONS.md` §3 — the default `pytest` run is
`-m "not gpu and not e2e"` and must stay under 60 s.

The plugin sums every test's measured `call` phase and fails the session at exit
when the total passes the ceiling, naming the slowest test. The ceiling governs
the default selection only: `-m integration` is the 20-minute compose job and
`-m e2e` is not the default run, so both must complete whatever their duration.
`OPENPIC_UNIT_BUDGET_SECONDS` raises the ceiling for a slower machine without
editing the harness.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Mapping

#: The documented ceiling of the default suite, in seconds.
DEFAULT_UNIT_BUDGET_SECONDS = 60.0

#: The environment variable that overrides the ceiling.
UNIT_BUDGET_ENV_VAR = "OPENPIC_UNIT_BUDGET_SECONDS"

#: The marker expression the ceiling governs: the shipped default selection.
_DEFAULT_MARKEXPR = "not gpu and not e2e"

#: Measured `call` duration per node id, cleared at the start of each session.
_durations: dict[str, float] = {}


def budget_applies_to(markexpr: str) -> bool:
    """Return whether the ceiling governs a run under `markexpr`.

    Args:
        markexpr: The `-m` expression the session ran under.

    Returns:
        True for the shipped default selection, in any whitespace spelling, and
        for the bare expression pytest records when `-m` was never passed; False
        for any expression that names a layer, which narrows the run to work
        conventions §3 does not bound.

    """
    normalised = " ".join(markexpr.split())

    return normalised in {"", _DEFAULT_MARKEXPR}


def budget_violation(durations: Mapping[str, float], limit_seconds: float) -> str | None:
    """Return the over-budget report, or ``None`` when the run fits its ceiling.

    Args:
        durations: Measured `call` duration per node id.
        limit_seconds: The ceiling the total must stay under.

    Returns:
        A message naming the total, the ceiling and the slowest test; ``None``
        when the total is inside the ceiling. A tie on duration breaks on the
        lexicographically first node id, so the report is stable across runs.

    """
    total = sum(durations.values())

    if total <= limit_seconds:
        return None

    slowest = min(durations, key=lambda node: (-durations[node], node))

    return (
        f"budget: the suite took {total:.1f} s, over the {limit_seconds:g} s budget; "
        f"slowest test: {slowest}"
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    """Clear the measured durations at the start of a session.

    Args:
        session: The session that is starting. The hook signature is fixed; the
            table is process-wide, so the value itself is not read.

    """
    del session
    _durations.clear()


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Record the measured duration of one test's `call` phase.

    Args:
        report: The report pytest produced for one test phase.

    """
    if report.when == "call":
        _durations[report.nodeid] = report.duration


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail the session when an in-scope run broke the budget.

    Args:
        session: The session that is finishing.

    """
    if not budget_applies_to(session.config.getoption("markexpr")):
        return

    limit = float(os.environ.get(UNIT_BUDGET_ENV_VAR, DEFAULT_UNIT_BUDGET_SECONDS))
    message = budget_violation(_durations, limit)

    if message is None:
        return

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")

    if reporter is not None:
        reporter.write_line(message, red=True)

    session.exitstatus = pytest.ExitCode.TESTS_FAILED
