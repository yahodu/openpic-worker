"""The suite's duration ceilings, enforced at the end of the run.

Contract: `docs/CONVENTIONS.md` §3 — the default `pytest` run is
`-m "not gpu and not e2e"` and must stay under 60 s, and the coverage-instrumented
run (`pytest --cov`, the command the CI `Tests` step runs) carries its own 90 s
ceiling, because coverage's tracer inflates every measured phase (`ADR-0027`).

The plugin sums every test's measured `call` phase and fails the session at exit
when the total passes the ceiling the run carries, naming the slowest test and, for
an instrumented run, the instrument — a report that does not say which ceiling it
broke cannot be read. The ceiling governs the default selection only:
`-m integration` is the 20-minute compose job and `-m e2e` is not the default run,
so both must complete whatever their duration. `OPENPIC_UNIT_BUDGET_SECONDS`
overrides whichever ceiling applies, for a slower machine, without editing the
harness.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: The documented ceiling of the plain default suite, in seconds.
DEFAULT_UNIT_BUDGET_SECONDS = 60.0

#: The documented ceiling of the coverage-instrumented run, in seconds. Coverage's
#: tracer observes every line the suite executes, so the same selection measures
#: longer under `--cov` by a load-dependent factor: +10.9 % to +126.6 %
#: (1.11x-2.27x) across every session recorded so far — thirteen back-to-back
#: pairs — so the inflation is a spread, not a constant, and no narrower band
#: reproduces across sessions.
#: Nothing is derived from it: the 90 s is calibrated on CI's absolute instrumented
#: run — 61.6 s on PR #297 head `3e431e7`, 63.1 s on `main` `2dfd222` and 62.7 s
#: locally all broke 60 s (conventions §3, ADR-0027).
COVERAGE_UNIT_BUDGET_SECONDS = 90.0

#: The label an instrumented violation carries, so its ceiling is never mistaken
#: for a regression against the plain one.
COVERAGE_INSTRUMENT_LABEL = "coverage-instrumented run"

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


def coverage_requested(cov_sources: Sequence[object] | None) -> bool:
    """Return whether the run asked for coverage instrumentation.

    Args:
        cov_sources: The `cov_source` value pytest-cov leaves on the parsed config
            — one entry per `--cov` argument, `[True]` for a bare flag, `[]` when
            the flag was not passed and `None` when the plugin is not installed.

    Returns:
        True when coverage was requested, so the run carries its own ceiling.

    """
    return bool(cov_sources)


def unit_budget_seconds(*, coverage_instrumented: bool, environ: Mapping[str, str]) -> float:
    """Return the ceiling one run carries.

    Args:
        coverage_instrumented: Whether the run asked for coverage.
        environ: The process environment, read for the override.

    Returns:
        The value of `OPENPIC_UNIT_BUDGET_SECONDS` when it is set, otherwise the
        instrumented ceiling for a coverage run and the plain ceiling for every
        other run.

    """
    override = environ.get(UNIT_BUDGET_ENV_VAR)

    if override is not None:
        return float(override)

    return COVERAGE_UNIT_BUDGET_SECONDS if coverage_instrumented else DEFAULT_UNIT_BUDGET_SECONDS


def budget_violation(
    durations: Mapping[str, float],
    limit_seconds: float,
    *,
    instrument: str = "",
) -> str | None:
    """Return the over-budget report, or ``None`` when the run fits its ceiling.

    Args:
        durations: Measured `call` duration per node id.
        limit_seconds: The ceiling the total must stay under.
        instrument: The instrument the ceiling was chosen for, named in the report
            when the run carried one.

    Returns:
        A message naming the total, the ceiling, the instrument (when there was one)
        and the slowest test; ``None`` when the total is inside the ceiling. A tie
        on duration breaks on the lexicographically first node id, so the report is
        stable across runs.

    """
    total = sum(durations.values())

    if total <= limit_seconds:
        return None

    slowest = min(durations, key=lambda node: (-durations[node], node))
    measured = f"budget: the suite took {total:.1f} s, over the {limit_seconds:g} s budget"

    if instrument:
        measured = f"{measured} ({instrument})"

    return f"{measured}; slowest test: {slowest}"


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
    """Fail the session when an in-scope run broke the ceiling it carries.

    Args:
        session: The session that is finishing.

    """
    if not budget_applies_to(session.config.getoption("markexpr")):
        return

    instrumented = coverage_requested(session.config.getoption("cov_source", default=None))
    limit = unit_budget_seconds(coverage_instrumented=instrumented, environ=os.environ)
    message = budget_violation(
        _durations,
        limit,
        instrument=COVERAGE_INSTRUMENT_LABEL if instrumented else "",
    )

    if message is None:
        return

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")

    if reporter is not None:
        reporter.write_line(message, red=True)

    session.exitstatus = pytest.ExitCode.TESTS_FAILED
