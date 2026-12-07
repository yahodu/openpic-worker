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

A spec may name the record its signal waits for: the reader thread then sends the
one ``SIGTERM`` the instant that record is seen, before the record is buffered,
because that thread is the first observer in the process. :func:`shared_cpu`
completes the ordering for a spec that must act inside a microsecond window.

Waiting on a condition uses a ``threading.Condition``, which the harness's AST guard
allows because it is not a synchronisation *delay*: the reader thread wakes the
waiter as soon as a line arrives.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping
    from pathlib import Path
    from typing import TextIO

__all__ = ["DRAINED_LINE", "WorkerProcess", "decoded_records", "shared_cpu"]

#: The event the shutdown path emits once, when the drain finished (conventions §6.4).
DRAINED_LINE = "worker.shutdown_drained"

#: The CPU the observer and the child share inside :func:`shared_cpu`.
OBSERVER_CPU = 0

#: How long one poll of the condition waits before re-reading the buffer.
_POLL_SECONDS = 0.05


@dataclass
class WorkerProcess:
    """One ``python -m openpic_worker`` child, its captured stream and its exit code."""

    repo_root: Path
    environment: Mapping[str, str]
    name: str = "worker"
    #: The event whose record sends the one ``SIGTERM``, from the reader thread
    #: that sees it first; ``None`` leaves the signal to :meth:`terminate`.
    signal_on: str | None = None
    _process: subprocess.Popen[str] | None = field(default=None, repr=False)
    _condition: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _signalled: threading.Event = field(default_factory=threading.Event, repr=False)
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
                kwargs={"watch": self.signal_on},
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

    def _read(self, stream: TextIO, target: list[str], *, watch: str | None = None) -> None:
        """Copy one stream's lines into a list, waking every waiter per line.

        When ``watch`` names an event, the line that carries it is signalled on
        before it is buffered: this thread is the first observer of the record,
        so this is the earliest point at which a spec can act on it. The signal
        is sent once, whatever else the stream carries afterwards.

        Args:
            stream: The child's pipe, read line by line until it closes.
            target: The list the lines are appended to.
            watch: The event whose record sends ``SIGTERM``, or ``None``.

        """
        while True:
            line = stream.readline()
            if not line:
                break
            if watch is not None and self._carries(line, watch):
                self._signal()
            with self._condition:
                target.append(line)
                self._condition.notify_all()
        with self._condition:
            self._condition.notify_all()

    @staticmethod
    def _carries(line: str, event: str) -> bool:
        """Return whether one raw stdout line is the record that names an event.

        The event name is matched as a JSON string value in the raw line, so the
        check costs a substring scan and nothing else: the reader that sees the
        line first is the only observer able to act inside the window some specs
        measure, and a JSON decode there would spend a third of that window. The
        stream is one JSON object per line (conventions §6.1), so a quoted event
        name is the event field of such a record.

        Args:
            line: One raw stdout line.
            event: The dotted event name to match.

        Returns:
            ``True`` when the line carries the event name as a quoted string.

        """
        return f'"{event}"' in line

    def _signal(self) -> None:
        """Send the one ``SIGTERM`` this process gets, if it still runs."""
        if self._signalled.is_set():
            return
        self._signalled.set()
        assert self._process is not None
        with contextlib.suppress(ProcessLookupError):
            self._process.send_signal(signal.SIGTERM)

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

        The signal is sent at most once per child, whichever path sends it: a
        second ``SIGTERM`` is the crash-only forced exit of conventions §7, not a
        retry, so a watcher that already signalled leaves the wait to this call
        and nothing more. A child that is already gone is not signalled: its exit
        code is read as it stands, which is what makes "it exited before the
        signal" a measured fact.

        Args:
            deadline_seconds: The wall-clock budget the drain is given.

        Returns:
            The exit code, or ``None`` when the child had to be killed.

        """
        assert self._process is not None
        self._signal()
        code = self.wait_for_exit(deadline_seconds=deadline_seconds)
        if code is None:
            self._process.kill()
            code = self._process.wait()
        self._join_readers()
        return code

    @property
    def pid(self) -> int | None:
        """Return the child's process id, or ``None`` before it was started."""
        return None if self._process is None else self._process.pid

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


@contextlib.contextmanager
def shared_cpu(process: WorkerProcess) -> Generator[None]:
    """Share one CPU with a started child and put the child in the idle class.

    A spec that must act inside a microsecond window — a record the child writes
    and a reader that must act on it before the child can execute its next
    statement — needs the reader that observes the record to run the moment the
    write lands, instead of racing a child that may have moved on. Sharing one CPU
    and starting the child in the idle scheduling class gives exactly that
    ordering: the woken reader outranks an idle-class task, so the reader acts as
    soon as the record's write lands, where two normal tasks on two CPUs would
    race. The contract under test does not change: the same record is observed and
    the same signal is sent.

    The child's class and affinity disappear with the child; this process's
    affinity is put back however the block exits.

    Args:
        process: The child, already started, to schedule beside this process.

    Yields:
        Nothing; the ordering holds for the duration of the block.

    """
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {OBSERVER_CPU})
        pid = process.pid
        if pid is not None and process.alive:
            with contextlib.suppress(ProcessLookupError):
                os.sched_setaffinity(pid, {OBSERVER_CPU})
                os.sched_setscheduler(pid, os.SCHED_IDLE, os.sched_param(0))
        yield
    finally:
        os.sched_setaffinity(0, original)
