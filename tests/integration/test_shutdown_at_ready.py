"""SIGTERM at the ready record drains to exit 0 — the §7 disposability window.

Contract half: `docs/CONVENTIONS.md` §7 makes disposability unconditional —
"SIGTERM → stop claiming → drain → flush → exit 0 within the grace period" — and
§6.4 gives the drain its one ``worker.shutdown_drained`` line. Neither clause
exempts the moment a worker reports itself ready, so ``worker.boot.ready`` is a
legitimate moment to stop a worker: a worker stopped there must leave the same
exit code and the same drain line as one stopped a second later.

Race half: the shipped composition root installs the shutdown handlers and only
then writes ``worker.boot.ready`` (``runtime.service`` calls
``install_signal_handlers`` before it logs the ready line), so the process honours
a ``SIGTERM`` from the instant that record exists. This spec is the guard for that
ordering: it sends the signal the instant the ready record is observed, from the
reader that observes it, and the child shares the reader's CPU in the idle class
(``e2e.worker_process.shared_cpu``) so the reader is scheduled the moment the
record's write lands. A tree that moves the install back behind the ready line
reopens the window and reddens this spec.

A single boot would not be a pin: the window is so narrow that a boot on a tree
that reintroduces the defect sometimes delivers the signal after the handlers
exist and drains anyway. This spec therefore takes several independent boots and
requires every one of them to satisfy §7 — a tree with the defect makes at least
one attempt fail, and the shipped tree passes them all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from fixtures.entry_point import (
    DRAINED_EVENT,
    booted_environment,
    run_booted_entry_point,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from pymongo.database import Database

pytestmark = pytest.mark.integration

#: How many independent boots the pin measures. The signal lands after the
#: handlers exist in a minority of boots on a tree that writes the ready line
#: before it installs them, so one boot could pass for the wrong reason; six
#: independent boots make that outcome vanishingly unlikely while keeping the
#: spec inside the integration layer's budget.
BOOT_ATTEMPTS = 6


@dataclass(frozen=True)
class Attempt:
    """One booted child, signalled at its ready record, and what it left behind."""

    exit_code: int | None
    drained: Mapping[str, object] | None
    drained_lines: int
    stdout: str

    @property
    def drained_once(self) -> bool:
        """Return whether this attempt exited 0 after exactly one drain line."""
        return self.exit_code == 0 and self.drained is not None and self.drained_lines == 1


def _signal_at_ready(
    repo_root: Path, environment: Mapping[str, str], grace_seconds: float
) -> Attempt:
    """Boot one child against the stack and stop it the moment it reports ready.

    Args:
        repo_root: The checkout the child runs from.
        environment: The complete environment for the child.
        grace_seconds: The budget the drain is given, ``SHUTDOWN_GRACE_SECONDS``.

    Returns:
        The exit code, the drain record, how many drain lines it wrote and its
        captured stream.

    """
    run = run_booted_entry_point(
        repo_root,
        environment,
        share_cpu=True,
        shutdown_deadline_seconds=grace_seconds,
    )
    return Attempt(
        exit_code=run.exit_code,
        drained=run.record_by_event(DRAINED_EVENT),
        drained_lines=run.events().count(DRAINED_EVENT),
        stdout=run.stdout,
    )


def test_a_signal_at_the_ready_record_drains_on_every_attempt(
    repo_root: Path,
    worker_environment: dict[str, str],
    credentials: dict[str, str],
    mongo_database: Database[dict[str, object]],
    tmp_path: Path,
) -> None:
    """Every boot signalled at ``worker.boot.ready`` drains and exits 0.

    The child runs the shipped entry point against the real stack with the same
    environment the other boot specs use; the signal is sent as soon as the ready
    record arrives, with no later record awaited, because no later record exists
    in the window this pin owns. Each attempt must exit 0 within the grace period
    the environment sets and write exactly one ``worker.shutdown_drained``: one
    drain, not zero (the process died on the signal) and not two (the drain ran
    twice).
    """
    environment = booted_environment(
        worker_environment,
        credentials=credentials,
        database=mongo_database,
        spool_dir=tmp_path / "spool",
        cache_dir=tmp_path / "model-cache",
    )
    grace_seconds = float(environment["SHUTDOWN_GRACE_SECONDS"])

    attempts = [
        _signal_at_ready(repo_root, environment, grace_seconds) for _ in range(BOOT_ATTEMPTS)
    ]
    failed = [
        (index, attempt) for index, attempt in enumerate(attempts) if not attempt.drained_once
    ]

    assert failed == [], (
        "a SIGTERM sent at worker.boot.ready must stop claiming, drain, flush and "
        "exit 0 within the grace period (conventions §7), writing exactly one "
        f"{DRAINED_EVENT} line (§6.4), on every attempt; {len(failed)} of "
        f"{BOOT_ATTEMPTS} attempts did not. exit code / drain lines per attempt: "
        f"{[(attempt.exit_code, attempt.drained_lines) for attempt in attempts]}\n"
        f"first failing stream:\n{failed[0][1].stdout}"
    )
