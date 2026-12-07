"""The worker under test, as the process the compute plan's entrypoint starts.

Contract: `docs/CONVENTIONS.md` §7 ("SIGTERM → stop claiming → drain → flush → exit 0
within the grace period") and §6.1 (one JSON object per line on stdout), and
``openpic_worker.ports.compute.ENTRYPOINT``, which is the invocation every provider
renders — so the journey starts the worker the same way the plan, the image and the
compose service do: ``python -m openpic_worker``, as a real child process.

The helper owns four facts and no assertions:

- the environment the child is given, complete and explicit, so a value the host
  happens to export cannot change the journey;
- the captured stdout and stderr, line by line, from two reader threads;
- a bounded wait on a condition (a log line, an exit), never a fixed delay: the
  wait ends the moment the condition holds or the deadline passes;
- the signal path, so ``SIGTERM`` reaches the real handler the worker installs.

Waiting on a condition uses a ``threading.Condition``, which the harness's AST guard
allows because it is not a synchronisation *delay*: the reader thread wakes the
waiter as soon as a line arrives.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from typing import TextIO

__all__ = ["DRAINED_LINE", "WorkerProcess", "decoded_records"]

#: The event the shutdown path emits once, when the drain finished (conventions §6.4).
DRAINED_LINE = "worker.shutdown_drained"

#: How long one poll of the condition waits before re-reading the buffer.
_POLL_SECONDS = 0.05


@dataclass
class WorkerProcess:
    """One ``python -m openpic_worker`` child, its captured stream and its exit code."""

    repo_root: Path
    environment: Mapping[str, str]
    name: str = "worker"
    _process: subprocess.Popen[str] | None = field(default=None, repr=False)
    _condition: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _stdout: list[str] = field(default_factory=list, repr=False)
    _stderr: list[str] = field(default_factory=list, repr=False)
    _readers: list[threading.Thread] = field(default_factory=list, repr=False)

    def start(self) -> None:
        """Start the child and its two reader threads."""
        self._process = subprocess.Popen(
            [sys.executable, "-m", "openpic_worker"],
            cwd=str(self.repo_root),
            env=dict(self.environment),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._process.stdout is not None
        assert self._process.stderr is not None
        self._readers = [
            threading.Thread(
                target=self._read,
                args=(self._process.stdout, self._stdout),
                daemon=True,
                name=f"{self.name}-stdout",
            ),
            threading.Thread(
                target=self._read,
                args=(self._process.stderr, self._stderr),
                daemon=True,
                name=f"{self.name}-stderr",
            ),
        ]
        for reader in self._readers:
            reader.start()

    def _read(self, stream: TextIO, target: list[str]) -> None:
        """Copy one stream's lines into a list, waking every waiter per line.

        Args:
            stream: The child's pipe, read line by line until it closes.
            target: The list the lines are appended to.

        """
        while True:
            line = stream.readline()
            if not line:
                break
            with self._condition:
                target.append(line)
                self._condition.notify_all()
        with self._condition:
            self._condition.notify_all()

    @property
    def lines(self) -> tuple[str, ...]:
        """Return the stdout lines captured so far, in order."""
        with self._condition:
            return tuple(self._stdout)

    @property
    def stdout_text(self) -> str:
        """Return everything the child wrote to stdout so far."""
        return "".join(self.lines)

    @property
    def stderr_text(self) -> str:
        """Return everything the child wrote to stderr so far."""
        with self._condition:
            return "".join(self._stderr)

    def wait_for_record(
        self, predicate: Callable[[Mapping[str, object]], bool], *, deadline_seconds: float
    ) -> Mapping[str, object] | None:
        """Wait, bounded, for the first decoded record a predicate accepts.

        Args:
            predicate: The test one decoded stdout record must pass.
            deadline_seconds: The wall-clock budget of the wait.

        Returns:
            The first matching record, or ``None`` when the deadline passed.

        """
        deadline = time.monotonic() + deadline_seconds
        seen = 0
        while True:
            with self._condition:
                pending = self._stdout[seen:]
                seen = len(self._stdout)
            for line in pending:
                record = _decode(line)
                if record is not None and predicate(record):
                    return record
            if time.monotonic() >= deadline or not self.alive:
                return None
            with self._condition:
                self._condition.wait(timeout=_POLL_SECONDS)

    def wait_for_records(
        self,
        predicate: Callable[[Mapping[str, object]], bool],
        *,
        count: int,
        deadline_seconds: float,
    ) -> tuple[Mapping[str, object], ...]:
        """Wait, bounded, for ``count`` records a predicate accepts.

        Args:
            predicate: The test one decoded record must pass.
            count: How many matches the caller needs.
            deadline_seconds: The wall-clock budget of the wait.

        Returns:
            The matches found, at most ``count``; fewer when the deadline passed.

        """
        deadline = time.monotonic() + deadline_seconds
        matches: list[Mapping[str, object]] = []
        seen = 0
        while len(matches) < count:
            with self._condition:
                pending = self._stdout[seen:]
                seen = len(self._stdout)
            for line in pending:
                record = _decode(line)
                if record is not None and predicate(record):
                    matches.append(record)
            if len(matches) >= count or time.monotonic() >= deadline or not self.alive:
                break
            with self._condition:
                self._condition.wait(timeout=_POLL_SECONDS)
        return tuple(matches)

    def wait_for_exit(self, *, deadline_seconds: float) -> int | None:
        """Wait, bounded, for the child to exit and return its code.

        Args:
            deadline_seconds: The wall-clock budget of the wait.

        Returns:
            The exit code, or ``None`` when the child was still running.

        """
        assert self._process is not None
        try:
            return self._process.wait(timeout=deadline_seconds)
        except subprocess.TimeoutExpired:
            return None

    def terminate(self, *, deadline_seconds: float) -> int | None:
        """Send ``SIGTERM`` once and wait, bounded, for the exit code.

        A child that is already gone is not signalled: its exit code is read as it
        stands, which is what makes "it exited before the signal" a measured fact.

        Args:
            deadline_seconds: The wall-clock budget the drain is given.

        Returns:
            The exit code, or ``None`` when the child had to be killed.

        """
        assert self._process is not None
        if self._process.poll() is None:
            self._process.send_signal(signal.SIGTERM)
        code = self.wait_for_exit(deadline_seconds=deadline_seconds)
        if code is None:
            self._process.kill()
            code = self._process.wait()
        self._join_readers()
        return code

    def kill(self) -> int | None:
        """Kill the child outright, as an abrupt host stop would.

        Returns:
            The exit code the killed process reports.

        """
        assert self._process is not None
        if self._process.poll() is None:
            self._process.kill()
        code = self._process.wait()
        self._join_readers()
        return code

    def stop(self) -> None:
        """Make sure the child is gone; safe to call after any path."""
        if self._process is None:
            return
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        self._join_readers()

    def _join_readers(self) -> None:
        """Join the reader threads, so no line is lost after the exit."""
        for reader in self._readers:
            reader.join(timeout=5)

    @property
    def alive(self) -> bool:
        """Return whether the child is still running."""
        return self._process is not None and self._process.poll() is None


def _decode(line: str) -> Mapping[str, object] | None:
    """Return one decoded stdout record, or ``None`` for a non-JSON line.

    Args:
        line: One captured stdout line.

    Returns:
        The decoded object, or ``None`` when the line is blank or not an object.

    """
    stripped = line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        decoded = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(decoded, dict):
        return None
    return cast("Mapping[str, object]", decoded)


def decoded_records(lines: tuple[str, ...]) -> tuple[Mapping[str, object], ...]:
    """Return every stdout line decoded as the structured log stream (conventions §6.1).

    Args:
        lines: The captured stdout lines.

    Returns:
        One record per line that decoded to a JSON object, in order.

    """
    records: list[Mapping[str, object]] = []
    for line in lines:
        record = _decode(line)
        if record is not None:
            records.append(record)
    return tuple(records)
