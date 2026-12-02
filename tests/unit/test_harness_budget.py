"""U8 — the default suite holds itself to 60 seconds and says what is slow.

Contract: `docs/CONVENTIONS.md` §3 — "the default ``pytest`` run is
``-m "not gpu and not e2e"`` and must stay under 60 s."

A budget that nobody measures is a wish, so the harness ships a pytest plugin
(``tests/fixtures/budget.py``) that sums every test's ``call`` duration and fails
the session at exit when the total passes the limit, naming the slowest test. The
limit is a documented constant with an environment override, because a developer
machine running the compose-backed integration layer is legitimately slower than
CI and must be able to say so without editing the harness:

- ``DEFAULT_UNIT_BUDGET_SECONDS`` — 60.0, the documented ceiling;
- ``UNIT_BUDGET_ENV_VAR`` — ``OPENPIC_UNIT_BUDGET_SECONDS``, the override;
- ``budget_applies_to(markexpr)`` — whether the ceiling governs this run at all: the
  default selection (and an expression that was not narrowed) only, never
  ``-m integration`` (the job legitimately runs for 20 minutes), ``-m e2e`` or
  ``-m unit``;
- ``budget_violation(durations, limit_seconds)`` — ``None`` inside the budget, a
  message naming the total, the limit and the slowest test outside it. Equal
  durations break on the lexicographically first node id, so the report is stable
  across runs.

The plugin is registered by the root ``conftest.py`` and is measured here twice:
live (it is loaded in this session) and end to end (a nested run over one node
with a tiny budget exits non-zero and names that node).

The scope rule is measured twice as well, because a correct predicate that the
hook never consults is the defect this layer exists to catch: as a pure function
(``TestBudgetScope``) and at the call site (``TestBudgetScopeEndToEnd``), which
runs the same integration-marked probe under ``-m integration`` and then under
the shipped default selection. The first run must stay green — the compose job
legitimately runs for 20 minutes — and the second must be failed by the ceiling.
A hook that ignores the predicate fails the first arm; a dead plugin fails the
second, so neither arm can pass vacuously. The probe body spends a fixed 0.2 s of
measured work so the in-scope arm is deterministically over budget: the plugin
sums ``call`` durations, and an empty body measures ~0.1 ms, which straddles the
tiny ceiling and makes the arm flaky. ``TestPluginWiring`` proves separately that
the shipped ceiling fires a slow run in this checkout.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from fixtures import budget
from fixtures.budget import (
    DEFAULT_UNIT_BUDGET_SECONDS,
    UNIT_BUDGET_ENV_VAR,
    budget_applies_to,
    budget_violation,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: A duration table that is 70 s of work, 10 s over the documented ceiling.
OVER_BUDGET = {
    "tests/unit/test_alpha.py::test_one": 45.0,
    "tests/unit/test_beta.py::test_two": 20.0,
    "tests/unit/test_gamma.py::test_three": 5.0,
}

#: The slowest node id in :data:`OVER_BUDGET`.
SLOWEST = "tests/unit/test_alpha.py::test_one"

#: Two tests of equal duration: the tie must break on the node id, not on insertion.
TIED = {
    "tests/unit/test_beta.py::test_two": 30.0,
    "tests/unit/test_alpha.py::test_one": 30.0,
}

#: The marker expressions the ceiling must and must not govern, with the verdict.
#: The shipped default and its whitespace variants are the default run; an expression
#: that names a layer narrows the run to a layer conventions §3 does not bound. The
#: empty expression stays in the default set: the plugin cannot tell an option the
#: caller cleared from one the ini file never set.
BUDGET_SCOPES = [
    ("not gpu and not e2e", True),
    ("", True),
    ("not  gpu and not e2e", True),
    (" not gpu and not e2e", True),
    ("not gpu and not e2e ", True),
    ("integration", False),
    ("e2e", False),
    ("unit", False),
]

BUDGET_SCOPE_IDS = [
    "default",
    "empty",
    "double-space",
    "leading-space",
    "trailing-space",
    "integration",
    "e2e",
    "unit",
]

#: The one node the end-to-end probe runs; it holds a single test, so the slowest
#: test the plugin names is known in advance.
PROBE_NODE = "tests/unit/test_package_import.py::test_the_package_imports_inside_the_test_session"

#: A budget no interpreter start can meet, used to force the violation.
IMPOSSIBLE_BUDGET = "0.0001"

#: The measured work the probe body spends, in seconds. The plugin sums every test's
#: ``call`` duration, and an empty body measures ~0.1 ms, which straddles
#: :data:`IMPOSSIBLE_BUDGET` and made the in-scope arm nondeterministic. 0.2 s is
#: 2000x the ceiling — the margin the pre-existing ``PROBE_NODE`` run relies on — so
#: the same item is over budget on every run, on any clock.
PROBE_WORK_SECONDS = 0.2

#: One nested run starts a full interpreter; 120 s only bounds a hung one.
_PROBE_TIMEOUT_SECONDS = 120

#: The integration-marked probe. It holds one item and requests no fixture, so an
#: ``-m integration`` run over it is an interpreter start, not the compose job. The
#: body spends :data:`PROBE_WORK_SECONDS` of measured work, so the in-scope arm is
#: over the ceiling by a wide margin instead of by whatever an empty body happens to
#: measure.
INTEGRATION_PROBE = f'''"""Integration probe: the ceiling's scope decides this run's outcome."""

from __future__ import annotations

import time

import pytest

pytestmark = pytest.mark.integration

#: Measured work, so an in-scope run is over budget on any clock.
PROBE_WORK_SECONDS = {PROBE_WORK_SECONDS!r}


def test_an_out_of_scope_item_is_never_failed_by_the_default_ceiling() -> None:
    """Spend {PROBE_WORK_SECONDS!r} s: only the ceiling's scope can fail this run."""
    time.sleep(PROBE_WORK_SECONDS)
'''

#: The probe module's file name. It deliberately avoids the word "budget", so the
#: control arm's message assertion cannot pass on the file name alone.
PROBE_MODULE_NAME = "test_scope_probe.py"

#: The single test the probe module holds, and therefore the slowest test of a run.
PROBE_TEST_NAME = "test_an_out_of_scope_item_is_never_failed_by_the_default_ceiling"


class TestBudgetArithmetic:
    """U8 — the documented ceiling, its override and the report it produces."""

    def test_the_documented_ceiling_is_sixty_seconds(self) -> None:
        """The constant must be the number conventions §3 states."""
        assert DEFAULT_UNIT_BUDGET_SECONDS == 60.0, (
            "the default suite budget must be 60 s (conventions §3), "
            f"got {DEFAULT_UNIT_BUDGET_SECONDS!r}"
        )

    def test_the_override_is_a_documented_environment_variable(self) -> None:
        """A slower developer machine must be able to raise the ceiling from the shell."""
        assert UNIT_BUDGET_ENV_VAR == "OPENPIC_UNIT_BUDGET_SECONDS"

    def test_an_over_budget_run_names_the_slowest_test(self) -> None:
        """The failure must point at the test to fix, not just at the total."""
        message = budget_violation(OVER_BUDGET, DEFAULT_UNIT_BUDGET_SECONDS)

        assert message is not None, (
            f"70 s of measured work must break the {DEFAULT_UNIT_BUDGET_SECONDS} s budget"
        )
        assert SLOWEST in message, (
            f"the report must name the slowest test {SLOWEST!r}, got {message!r}"
        )
        assert "60" in message, f"the report must name the ceiling it broke, got {message!r}"

    def test_an_in_budget_run_reports_nothing(self) -> None:
        """A fast suite must not be reported as a violation."""
        assert budget_violation(OVER_BUDGET, 120.0) is None, (
            "70 s of work must fit a 120 s budget, so no violation may be reported"
        )

    def test_a_tie_breaks_on_the_node_id(self) -> None:
        """Equal durations must report the same test on every run."""
        message = budget_violation(TIED, 10.0)

        assert message is not None, "60 s of tied work must break a 10 s budget"
        assert "tests/unit/test_alpha.py::test_one" in message, (
            "a tie must break on the lexicographically first node id so the report is "
            f"stable, got {message!r}"
        )


class TestBudgetScope:
    """U8 — the 60 s ceiling belongs to the default run, not to every run."""

    @pytest.mark.parametrize(("markexpr", "expected"), BUDGET_SCOPES, ids=BUDGET_SCOPE_IDS)
    def test_the_ceiling_governs_the_default_run_only(self, markexpr: str, expected: bool) -> None:
        """A layer-scoped run must not be failed by the default suite's ceiling.

        Args:
            markexpr: The ``-m`` expression the session ran under.
            expected: Whether the budget must be enforced for that expression.

        """
        assert budget_applies_to(markexpr) is expected, (
            f"budget_applies_to({markexpr!r}) must be {expected}: conventions §3 binds the "
            "default run ('not gpu and not e2e'), while '-m integration' is the 20-minute job "
            "with the compose stack up and '-m e2e' is not the default run either"
        )


class TestBudgetScopeEndToEnd:
    """U8 — the hook that runs consults the scope rule, not only the public predicate."""

    def test_the_hook_honours_the_scope_rule_in_a_run(
        self, probe_directory: Path, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """Two runs over one integration-marked probe: out of scope, then in scope.

        The predicate alone does not close the finding: a ``pytest_sessionfinish``
        that never asks it is green against every ``TestBudgetScope`` row, while
        reddening the compose job the rule exists to protect.

        The probe body spends :data:`PROBE_WORK_SECONDS` of measured work rather than
        a bare ``assert True``: the plugin sums ``call`` durations, an empty body
        measures ~0.1 ms, and that straddles a 0.0001 s ceiling — measured at 5 above
        and 5 below in 10 runs, so the in-scope arm passed or failed by chance. At
        0.2 s the same item is over budget on every run, and the out-of-scope arm is
        still decided by the scope rule alone.

        Args:
            probe_directory: The throwaway package the probe is written to.
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        (probe_directory / PROBE_MODULE_NAME).write_text(INTEGRATION_PROBE, encoding="utf-8")
        node_id = (
            f"{probe_directory.relative_to(repo_root).as_posix()}/"
            f"{PROBE_MODULE_NAME}::{PROBE_TEST_NAME}"
        )
        environment = {
            **tool_environment,
            UNIT_BUDGET_ENV_VAR: IMPOSSIBLE_BUDGET,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [
            "uv",
            "run",
            "--frozen",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-header",
        ]

        out_of_scope = subprocess.run(
            [*command, "-m", "integration", str(probe_directory)],
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        out_of_scope_output = f"{out_of_scope.stdout}\n{out_of_scope.stderr}"

        assert out_of_scope.returncode == 0, (
            "an '-m integration' run must not be failed by the default suite's ceiling: "
            "conventions §3 bounds the default selection only, and the compose job legitimately "
            "runs for 20 minutes. A hook that measures the suite without consulting "
            "budget_applies_to fails here, which is the defect this pin names; "
            f"exit={out_of_scope.returncode}\n{out_of_scope_output}"
        )
        assert "1 passed" in out_of_scope_output, (
            "the integration-marked probe must really run, or the arm above proves nothing "
            f"about an out-of-scope item:\n{out_of_scope_output}"
        )

        in_scope = subprocess.run(
            [*command, str(probe_directory)],
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        in_scope_output = f"{in_scope.stdout}\n{in_scope.stderr}"

        assert in_scope.returncode != 0, (
            "the shipped default selection is what the ceiling governs (conventions §3), so an "
            "out-of-budget run of the same module must fail; a plugin that never fires would "
            f"pass the out-of-scope arm vacuously; exit={in_scope.returncode}\n{in_scope_output}"
        )
        assert node_id in in_scope_output, (
            "the budget failure must name the slowest test of that run, so the reader knows "
            f"where to look; {node_id!r} is missing from:\n{in_scope_output}"
        )
        assert "budget" in in_scope_output.lower(), (
            "the failure must be the budget report, not an unrelated collection error; "
            f"no budget message in:\n{in_scope_output}"
        )


class TestPluginWiring:
    """U8 — the budget hooks are registered by this session and fail a slow run."""

    def test_the_budget_hooks_are_registered(self, pytestconfig: pytest.Config) -> None:
        """The hooks must be wired, whatever mechanism the harness uses to load them."""
        implementations = pytestconfig.pluginmanager.hook.pytest_runtest_logreport.get_hookimpls()
        registered = [implementation.function for implementation in implementations]

        assert budget.pytest_runtest_logreport in registered, (
            "the session must register fixtures.budget's pytest_runtest_logreport, or a bare "
            "'pytest' run never measures itself (conventions §3)"
        )
        implementations = pytestconfig.pluginmanager.hook.pytest_sessionfinish.get_hookimpls()
        registered = [implementation.function for implementation in implementations]

        assert budget.pytest_sessionfinish in registered, (
            "the session must register fixtures.budget's pytest_sessionfinish, which is where "
            "an over-budget run is turned into a failure"
        )

    def test_an_over_budget_suite_fails_at_exit(
        self, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """The end of a slow run must be a failure that names the slow test.

        Args:
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        environment = {
            **tool_environment,
            UNIT_BUDGET_ENV_VAR: IMPOSSIBLE_BUDGET,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [
            "uv",
            "run",
            "--frozen",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-header",
            PROBE_NODE,
        ]

        result = subprocess.run(
            command,
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        output = f"{result.stdout}\n{result.stderr}"

        assert result.returncode != 0, (
            "a run over the budget must exit non-zero (conventions §3), "
            f"exit={result.returncode}\n{output}"
        )
        assert PROBE_NODE in output, (
            "the budget failure must name the slowest test of that run, so the reader knows "
            f"where to look; {PROBE_NODE!r} is missing from:\n{output}"
        )
