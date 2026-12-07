"""U6 and U7 — the AST guards that keep time, randomness and sleeps at the seam.

Contract: `docs/CONVENTIONS.md` §3 — time comes from an injected ``Clock`` and
randomness from an injected ``Random``, and "no ``sleep`` for synchronisation".
A convention that only prose states decays, so the harness ships an AST guard over
the shipped trees:

- ``fixtures.ast_guard.clock_and_random_violations(root, allowed_prefixes=...)``
  reports every **direct** read of the wall clock or the unseeded module-level
  random functions in ``*.py`` under ``root``;
- ``fixtures.ast_guard.synchronisation_sleeps(root, allowed_prefixes=...)``
  reports every timed ``asyncio.sleep``/``time.sleep`` outside the harness's own
  bounded wait helper.

A violation is a :class:`fixtures.ast_guard.Violation` with ``relpath`` (relative
to the scanned root, POSIX separators), ``lineno`` and the canonical ``call``
(``datetime.now`` written after ``from datetime import datetime`` is the same
violation as ``datetime.datetime.now`` written after ``import datetime``), so the
ledger below cannot be dodged by changing the import style.

The shipped trees already carry a few reads. They are **pinned as a ledger**, one
entry per (path, call), because they are real and the seam they need does not
exist yet: the pin is a ratchet, so a *new* read fails loudly while an entry may be
deleted as soon as its read is routed through the seam. Adding an entry is a change
to this specification file, which a reviewer sees.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import Violation, clock_and_random_violations, synchronisation_sleeps

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The file the single-module probes are written to.
SAMPLE_NAME = "sample.py"

#: A root-relative prefix the guard rows below pass to prove the exemption
#: mechanism. The shipped ledger passes none: the harness package is scanned like
#: every other tree, so a clock read or a sleep planted under `fixtures/` is
#: reported (U11).
HARNESS_PREFIX = "fixtures/"

#: The one shipped module that is the clock seam itself (OP-160,
#: `tests/unit/test_runtime_clock.py`): it reads the wall clock and awaits
#: `asyncio.sleep` because that is what the seam is. The exemption is an exact
#: module path, never a prefix, so `runtime/clock_helpers.py` is still scanned.
CLOCK_MODULE = "openpic_worker/runtime/clock.py"

#: Every direct wall-clock or unseeded-random read that exists in ``src/`` today,
#: as (root-relative path, canonical call) -> occurrences.
SHIPPED_SOURCE_READS: dict[tuple[str, str], int] = {
    # The stdout port stamps its own JSON timestamp; it is the only clock read the
    # worker has, and it is the module the injected Clock replaces.
    ("openpic_worker/logging/port.py", "datetime.datetime.now"): 1,
}

#: Every direct read that exists in ``tests/`` today. Both pins assert an instant
#: is close to "now" against a real log record; they lose that meaning only when
#: the sink takes the injected Clock.
SHIPPED_TEST_READS: dict[tuple[str, str], int] = {
    ("integration/test_log_stream.py", "datetime.datetime.now"): 2,
    ("unit/test_log_shape.py", "datetime.datetime.now"): 2,
}

#: Every timed sleep that exists in ``tests/`` today. Both wait on a simulated
#: slow upstream; they become the harness's bounded wait helper when it exists.
#: Four entries are not synchronisation at all: ``fakes/inference_engine.py`` and
#: ``fakes/inference_onnx.py`` block their thread because that blocking call *is* the
#: work the off-loop specs measure (card U6, and review finding H1 for the vendor
#: session init), and the tickers in ``unit/test_inference_lifecycle.py`` and
#: ``unit/test_inference_onnx_engine.py`` sleep for the sampling period of that same
#: measurement. A fake that awaited, or a ticker with no period, would make the claim
#: unmeasurable.
SHIPPED_TEST_SLEEPS: dict[tuple[str, str], int] = {
    ("integration/test_log_sink_ingest.py", "asyncio.sleep"): 1,
    ("unit/test_log_sink_factory_fallback.py", "asyncio.sleep"): 1,
    ("fakes/inference_engine.py", "time.sleep"): 1,
    ("fakes/inference_onnx.py", "time.sleep"): 1,
    ("unit/test_inference_lifecycle.py", "asyncio.sleep"): 1,
    ("unit/test_inference_onnx_engine.py", "asyncio.sleep"): 1,
    # The single poll of the deadline-based wait helper itself
    # (``fixtures.awaiting.wait_until``): a compose-layer condition must be
    # awaited against real services, and the one place that yields is the helper,
    # never a spec. It polls a predicate inside a bounded deadline, so it is a
    # wait on the condition rather than a delay standing in for observation.
    ("fixtures/awaiting.py", "asyncio.sleep"): 1,
}

#: One forbidden clock or random read, with the canonical call name it must report.
FORBIDDEN_READS = [
    (
        "import datetime\n\n\ndef read():\n    return datetime.datetime.now()\n",
        "datetime.datetime.now",
    ),
    (
        "from datetime import datetime\n\n\ndef read():\n    return datetime.now()\n",
        "datetime.datetime.now",
    ),
    (
        "from datetime import datetime as dt\n\n\ndef read():\n    return dt.utcnow()\n",
        "datetime.datetime.utcnow",
    ),
    ("import datetime\n\n\ndef read():\n    return datetime.date.today()\n", "datetime.date.today"),
    ("import time\n\n\ndef read():\n    return time.time()\n", "time.time"),
    ("from time import time\n\n\ndef read():\n    return time()\n", "time.time"),
    ("import random\n\n\ndef draw():\n    return random.random()\n", "random.random"),
    ("from random import randint\n\n\ndef draw():\n    return randint(1, 6)\n", "random.randint"),
]

FORBIDDEN_READ_IDS = [call for _, call in FORBIDDEN_READS]

#: The shapes that must stay legal: the injected seam, a seeded generator, a state
#: snapshot that draws nothing, a reference instead of a call, and one timed sleep
#: that is a documented yield.
ACCEPTED_SOURCES = [
    ("def read(clock):\n    return clock.now()\n"),
    ("def draw(rng):\n    return rng.random()\n"),
    ("import random\n\n\ndef draw():\n    return random.Random(0).random()\n"),
    ("import random\n\n\ndef snapshot():\n    return random.getstate()\n"),
    ("import datetime\n\nNOW = datetime.datetime.now\n"),
    ("class Reader:\n    def read(self):\n        return self._clock.now()\n"),
]

ACCEPTED_SOURCE_IDS = [
    "injected-clock",
    "injected-random",
    "seeded-generator",
    "generator-state",
    "reference",
    "method",
]


def _write(directory: Path, name: str, source: str) -> None:
    """Write one probed module under ``directory``, creating its parents.

    Args:
        directory: The scanned root.
        name: The path of the module relative to that root.
        source: The module source.

    """
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _clock_violations(
    root: Path, name: str, source: str, allowed_prefixes: Sequence[str] = ()
) -> list[Violation]:
    """Scan one module for a forbidden clock or random read.

    Args:
        root: The scanned root.
        name: The module's path relative to ``root``.
        source: The module source.
        allowed_prefixes: Root-relative prefixes the guard must exempt.

    Returns:
        The violations the guard reported.

    """
    _write(root, name, source)
    return clock_and_random_violations(root, allowed_prefixes=allowed_prefixes)


def _sleep_violations(
    root: Path, name: str, source: str, allowed_prefixes: Sequence[str] = ()
) -> list[Violation]:
    """Scan one module for a timed sleep outside the harness helper.

    Args:
        root: The scanned root.
        name: The module's path relative to ``root``.
        source: The module source.
        allowed_prefixes: Root-relative prefixes the guard must exempt.

    Returns:
        The violations the guard reported.

    """
    _write(root, name, source)
    return synchronisation_sleeps(root, allowed_prefixes=allowed_prefixes)


class TestForbiddenClockAndRandomReads:
    """U6 — a direct clock or unseeded-random read is reported, whatever the import."""

    @pytest.mark.parametrize(("source", "call"), FORBIDDEN_READS, ids=FORBIDDEN_READ_IDS)
    def test_a_direct_read_is_reported(self, tmp_path: Path, source: str, call: str) -> None:
        """Each forbidden call must be reported under its canonical name.

        Args:
            tmp_path: The scanned root.
            source: A module holding one forbidden read.
            call: The canonical call name the guard must report.

        """
        violations = _clock_violations(tmp_path, SAMPLE_NAME, source)

        assert [violation.call for violation in violations] == [call], (
            f"the guard must report {call} once for this source, got "
            f"{[(violation.relpath, violation.lineno, violation.call) for violation in violations]}"
        )

    def test_a_violation_names_its_file_and_line(self, tmp_path: Path) -> None:
        """The report must be actionable without reading the guard's source.

        Args:
            tmp_path: The scanned root.

        """
        source = (
            "import time\n\n\ndef first():\n    return 1\n\n\n"
            "def second():\n    return time.time()\n"
        )

        violations = _clock_violations(tmp_path, "pkg/deep/module.py", source)

        assert [(violation.relpath, violation.lineno) for violation in violations] == [
            ("pkg/deep/module.py", 9)
        ], f"the violation must name the file and its 1-based line, got {violations}"

    @pytest.mark.parametrize("source", ACCEPTED_SOURCES, ids=ACCEPTED_SOURCE_IDS)
    def test_the_injected_seam_is_not_a_violation(self, tmp_path: Path, source: str) -> None:
        """A read through the seam, or a seeded generator, must stay legal.

        Args:
            tmp_path: The scanned root.
            source: A module holding one accepted shape.

        """
        violations = _clock_violations(tmp_path, SAMPLE_NAME, source)

        assert violations == [], (
            "the guard must only catch direct reads, so this source must pass: "
            f"{[(violation.relpath, violation.call) for violation in violations]}"
        )

    def test_an_allowed_prefix_exempts_its_own_tree_only(self, tmp_path: Path) -> None:
        """A prefix must exempt what is under it and nothing that merely resembles it.

        Args:
            tmp_path: The scanned root.

        """
        _write(tmp_path, "fixtures/determinism.py", FORBIDDEN_READS[0][0])
        _write(tmp_path, "fixtures_helper/module.py", FORBIDDEN_READS[0][0])

        violations = clock_and_random_violations(tmp_path, allowed_prefixes=(HARNESS_PREFIX,))

        assert [violation.relpath for violation in violations] == ["fixtures_helper/module.py"], (
            "only the module outside the exempted prefix may be reported, got "
            f"{[violation.relpath for violation in violations]}"
        )

    def test_bytecode_cache_and_other_files_are_not_scanned(self, tmp_path: Path) -> None:
        """The walk must read ``*.py`` sources and skip ``__pycache__``.

        Args:
            tmp_path: The scanned root.

        """
        _write(tmp_path, "__pycache__/sample.py", FORBIDDEN_READS[0][0])
        _write(tmp_path, "notes.txt", FORBIDDEN_READS[0][0])

        assert clock_and_random_violations(tmp_path) == []

    def test_the_source_tree_carries_only_the_pinned_reads(self, repo_root: Path) -> None:
        """A new direct read in ``src/`` must fail, which is the point of the guard.

        The clock seam is exempt by its exact module path: it reads the wall clock
        because that is its contract, and a second module that does so is a new
        violation, not a new exemption.

        Args:
            repo_root: The checkout under test.

        """
        actual = Counter(
            (violation.relpath, violation.call)
            for violation in clock_and_random_violations(
                repo_root / "src", allowed_modules=(CLOCK_MODULE,)
            )
        )

        assert actual == Counter(SHIPPED_SOURCE_READS), (
            "every direct clock read in src/ must be pinned here and routed through the "
            "injected Clock; route a new read through fixtures.fixed_clock instead of adding "
            f"a ledger entry. measured {dict(actual)}, pinned {SHIPPED_SOURCE_READS}"
        )

    def test_the_tests_tree_carries_only_the_pinned_reads(self, repo_root: Path) -> None:
        """A new direct read in ``tests/`` must fail, exactly as in ``src/``.

        Args:
            repo_root: The checkout under test.

        """
        actual = Counter(
            (violation.relpath, violation.call)
            for violation in clock_and_random_violations(repo_root / "tests")
        )

        assert actual == Counter(SHIPPED_TEST_READS), (
            "a spec may not read the wall clock: pass fixtures.fixed_clock (or the "
            "deterministic seam under test) instead of adding a ledger entry. "
            f"measured {dict(actual)}, pinned {SHIPPED_TEST_READS}"
        )

    def test_only_the_exact_clock_module_is_exempt(self, tmp_path: Path) -> None:
        """The clock seam's exemption must not become a directory-wide hole.

        Args:
            tmp_path: The scanned root.

        """
        _write(tmp_path, CLOCK_MODULE, FORBIDDEN_READS[0][0])
        _write(tmp_path, "openpic_worker/runtime/clock_helpers.py", FORBIDDEN_READS[0][0])

        violations = clock_and_random_violations(tmp_path, allowed_modules=(CLOCK_MODULE,))

        assert [violation.relpath for violation in violations] == [
            "openpic_worker/runtime/clock_helpers.py"
        ], (
            "only the module named exactly must be exempt, got "
            f"{[violation.relpath for violation in violations]}"
        )


class TestSynchronisationSleeps:
    """U7 — a timed sleep outside the harness helper is reported."""

    @pytest.mark.parametrize(
        ("source", "call"),
        [
            (
                "import asyncio\n\n\nasync def wait():\n    await asyncio.sleep(0.05)\n",
                "asyncio.sleep",
            ),
            (
                "from asyncio import sleep\n\n\nasync def wait():\n    await sleep(DELAY)\n",
                "asyncio.sleep",
            ),
            ("import time\n\n\ndef wait():\n    time.sleep(1)\n", "time.sleep"),
        ],
        ids=["asyncio-literal", "asyncio-constant", "blocking"],
    )
    def test_a_timed_sleep_is_reported(self, tmp_path: Path, source: str, call: str) -> None:
        """A sleep that advances time must be reported under its canonical name.

        Args:
            tmp_path: The scanned root.
            source: A module holding one timed sleep.
            call: The canonical call name the guard must report.

        """
        violations = _sleep_violations(tmp_path, SAMPLE_NAME, source)

        assert [violation.call for violation in violations] == [call], (
            f"the guard must report {call} once for this source, got "
            f"{[(violation.relpath, violation.lineno, violation.call) for violation in violations]}"
        )

    def test_a_zero_sleep_is_a_yield_not_a_wait(self, tmp_path: Path) -> None:
        """``asyncio.sleep(0)`` hands control back without advancing the clock.

        Args:
            tmp_path: The scanned root.

        """
        source = "import asyncio\n\n\nasync def hand_over():\n    await asyncio.sleep(0)\n"

        assert _sleep_violations(tmp_path, SAMPLE_NAME, source) == []

    def test_the_harness_helper_is_exempt(self, tmp_path: Path) -> None:
        """The bounded wait helper is the one place a timed sleep is correct.

        Args:
            tmp_path: The scanned root.

        """
        source = "import asyncio\n\n\nasync def wait():\n    await asyncio.sleep(0.01)\n"
        _write(tmp_path, "fixtures/wait.py", source)

        assert synchronisation_sleeps(tmp_path, allowed_prefixes=(HARNESS_PREFIX,)) == []

    def test_the_tests_tree_carries_only_the_pinned_sleeps(self, repo_root: Path) -> None:
        """A new synchronising sleep in ``tests/`` must fail.

        Args:
            repo_root: The checkout under test.

        """
        actual = Counter(
            (violation.relpath, violation.call)
            for violation in synchronisation_sleeps(repo_root / "tests")
        )

        assert actual == Counter(SHIPPED_TEST_SLEEPS), (
            "a spec may not sleep for synchronisation (conventions §3): await the condition "
            "through the harness's bounded wait helper instead of adding a ledger entry. "
            f"measured {dict(actual)}, pinned {SHIPPED_TEST_SLEEPS}"
        )

    def test_the_source_tree_does_not_sleep(self, repo_root: Path) -> None:
        """Nothing the worker ships may block on a sleep, except the clock seam.

        Args:
            repo_root: The checkout under test.

        """
        violations = synchronisation_sleeps(repo_root / "src", allowed_modules=(CLOCK_MODULE,))

        assert violations == [], (
            "the worker must not synchronise with a sleep (conventions §3), got "
            f"{[(violation.relpath, violation.lineno, violation.call) for violation in violations]}"
        )

    def test_only_the_exact_clock_module_may_sleep(self, tmp_path: Path) -> None:
        """The seam's own sleep must not exempt a neighbouring module's wait.

        Args:
            tmp_path: The scanned root.

        """
        source = "import asyncio\n\n\nasync def wait():\n    await asyncio.sleep(0.01)\n"
        _write(tmp_path, CLOCK_MODULE, source)
        _write(tmp_path, "openpic_worker/runtime/clock_helpers.py", source)

        violations = synchronisation_sleeps(tmp_path, allowed_modules=(CLOCK_MODULE,))

        assert [violation.relpath for violation in violations] == [
            "openpic_worker/runtime/clock_helpers.py"
        ], (
            "only the module named exactly must be exempt, got "
            f"{[violation.relpath for violation in violations]}"
        )
