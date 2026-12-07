"""U6 — the e2e layer asserts on outcomes, never on a measured duration.

Contract: `docs/CONVENTIONS.md` §3 — "no ``sleep`` for synchronisation, no
wall-clock assertions ... Time comes from an injected ``Clock``". The e2e layer
drives the real compose stack, so it has no injected clock to read: a spec there
that subtracts two duration-clock readings and compares the difference to a
ceiling asserts on the host's speed, not on the worker's behaviour. The number it
compares against is a different quantity as well — ``ADR-0027`` states §3's 60 s
ceiling as the **sum of the measured ``call`` phases**, which
``tests/fixtures/budget.py`` enforces inside the run and reports as that run's exit
code, while a wall clock around ``uv run --frozen pytest -q`` also charges ``uv``
start-up, interpreter start-up and collection.

The gate layer's budget spec timed that command with ``time.monotonic`` and
compared the reading to the call-phase ceiling. On PR #349's e2e job the nested run
exited 0 — its ``call`` total was inside the ceiling — and the outer reading of
60.13 s failed the assertion by 0.2 %, a margin that flips between runners. The
repaired spec asserts the nested exit code, which is the instrument's verdict, and
reads no clock at all.

``duration_clock_reads`` scans the **spec modules** of a tree and reports every
duration-clock call, canonically named so the import style cannot dodge it. The
deadline in ``tests/e2e/worker_process.py`` is deliberately out of scope: it is a
bounded wait on a condition, the same shape as ``fixtures.awaiting.wait_until``,
not a measurement a spec asserts on.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import Violation, canonical_name, import_aliases
from fixtures.budget import UNIT_BUDGET_ENV_VAR

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The calls that read a duration clock. A duration read is legal only inside a
#: bounded wait; a spec that keeps the reading measures the host.
DURATION_CLOCK_CALLS = frozenset(
    {
        "time.monotonic",
        "time.monotonic_ns",
        "time.perf_counter",
        "time.perf_counter_ns",
        "time.process_time",
        "time.process_time_ns",
        "time.thread_time",
        "time.thread_time_ns",
    }
)

#: The e2e layer whose specs must measure nothing.
E2E_DIRECTORY = "tests/e2e"

#: The spec modules and the duration read each one holds.
MEASURING_SPECS = [
    (
        "import time\n\n\ndef test_a_run():\n    started = time.monotonic()\n"
        "    run()\n    assert time.monotonic() - started < 60\n",
        "time.monotonic",
    ),
    (
        "import time\n\n\ndef test_a_run():\n    started = time.perf_counter()\n"
        "    run()\n    assert time.perf_counter() - started < 60\n",
        "time.perf_counter",
    ),
    (
        "from time import monotonic_ns\n\n\ndef test_a_run():\n    return monotonic_ns()\n",
        "time.monotonic_ns",
    ),
    (
        "from time import perf_counter as clock\n\n\ndef test_a_run():\n    return clock()\n",
        "time.perf_counter",
    ),
]

MEASURING_SPEC_IDS = ["monotonic", "perf-counter", "imported-monotonic-ns", "aliased"]


def duration_clock_reads(root: Path) -> list[Violation]:
    """Report every duration-clock call in the spec modules under ``root``.

    Args:
        root: The tree to scan. Only ``test_*.py`` modules are read: a helper that
            waits on a condition owns its deadline and never states a result in
            seconds.

    Returns:
        The violations, ordered by path and line, each naming the module relative
        to ``root``, the 1-based line and the canonical call.

    """
    violations: list[Violation] = []

    for path in sorted(root.glob("test_*.py")):
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        aliases = import_aliases(module)

        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue

            call = canonical_name(node.func, aliases)

            if call in DURATION_CLOCK_CALLS:
                violations.append(Violation(path.relative_to(root).as_posix(), node.lineno, call))

    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))


class TestDurationReadsInASpec:
    """U6 — a spec that keeps a duration reading is reported, whatever the spelling."""

    @pytest.mark.parametrize(("source", "call"), MEASURING_SPECS, ids=MEASURING_SPEC_IDS)
    def test_a_spec_that_measures_a_duration_is_reported(
        self, tmp_path: Path, source: str, call: str
    ) -> None:
        """Each duration clock must be reported under its canonical name.

        Args:
            tmp_path: The scanned root.
            source: A spec module holding one duration read pair.
            call: The canonical call name the guard must report.

        """
        (tmp_path / "test_probe.py").write_text(source, encoding="utf-8")

        reported = duration_clock_reads(tmp_path)

        assert sorted({violation.call for violation in reported}) == [call], (
            f"a spec that times itself must be reported as {call}, got "
            f"{[(violation.relpath, violation.lineno, violation.call) for violation in reported]}"
        )

    def test_the_report_names_the_module_and_the_line(self, tmp_path: Path) -> None:
        """The report must be actionable without reading the guard's source.

        Args:
            tmp_path: The scanned root.

        """
        source = (
            "import time\n\n\ndef test_a_run():\n    return 1\n\n\n"
            "def test_the_budget():\n    return time.monotonic()\n"
        )
        (tmp_path / "test_late.py").write_text(source, encoding="utf-8")

        reported = duration_clock_reads(tmp_path)

        assert [(violation.relpath, violation.lineno) for violation in reported] == [
            ("test_late.py", 9)
        ], f"the report must name the module and its 1-based line, got {reported}"

    def test_a_bounded_wait_helper_is_not_a_measuring_spec(self, tmp_path: Path) -> None:
        """A deadline in a helper is a wait on a condition, not a measurement.

        Args:
            tmp_path: The scanned root.

        """
        source = (
            "import time\n\n\nclass Process:\n"
            "    def wait(self, deadline_seconds):\n"
            "        deadline = time.monotonic() + deadline_seconds\n"
            "        while time.monotonic() < deadline:\n"
            "            return True\n"
            "        return False\n"
        )
        (tmp_path / "worker_process.py").write_text(source, encoding="utf-8")
        (tmp_path / "conftest.py").write_text(source, encoding="utf-8")

        assert duration_clock_reads(tmp_path) == [], (
            "only test_*.py modules are specs; the layer's wait helper owns its deadline"
        )


class TestTheShippedE2ESpecs:
    """U6 — no shipped e2e spec may time a run.

    §3's ceilings are enforced by ``tests/fixtures/budget.py`` inside the run it
    governs, and read from that run's exit code. A spec that re-times the run
    measures ``uv`` plus the interpreter plus collection and fails on a margin that
    moves between runners.
    """

    def test_no_e2e_spec_reads_a_duration_clock(self, repo_root: Path) -> None:
        """A spec that times a run must fail this build.

        Args:
            repo_root: The checkout under test.

        """
        reported = duration_clock_reads(repo_root / E2E_DIRECTORY)

        assert reported == [], (
            "an e2e spec may not assert on a measured duration (conventions §3): assert on "
            "the outcome, or on the exit code of the run whose ceiling "
            "tests/fixtures/budget.py already enforces. measured "
            f"{[(violation.relpath, violation.lineno, violation.call) for violation in reported]}"
        )

    def test_the_gate_environment_does_not_forward_the_budget_override(
        self, tool_environment: dict[str, str]
    ) -> None:
        """The nested run must carry the documented ceiling, not the caller's.

        Args:
            tool_environment: The scrubbed environment every gate runs under.

        """
        assert UNIT_BUDGET_ENV_VAR not in tool_environment, (
            "the gate environment must not forward "
            f"{UNIT_BUDGET_ENV_VAR}: a job that set it would relax the ceiling the e2e "
            "budget spec asserts on, and the override exists for a developer's shell"
        )
