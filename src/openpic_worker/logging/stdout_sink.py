"""The stdout sink: one compact JSON object per line, the twelve-factor stream.

Conventions §6.1 and §7 make stdout the log stream itself; a remote sink is a
consumer of it, never its owner. The line is deliberately compact — no space
after a separator and no pretty-printing — so one record is exactly one physical
line and an operator can grep a single event name.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openpic_worker.logging.port import LogRecord

__all__ = ["StdoutSink"]


class StdoutSink:
    """Write every record to stdout as one compact JSON object per line."""

    def emit(self, record: LogRecord) -> None:
        """Write one record as a single line and flush it immediately.

        A dead stdout drops the line instead of raising into the caller: the port
        never fails the application (conventions §6.1).

        Args:
            record: The checked record the port built.

        """
        stdout = sys.stdout
        if stdout is None:
            # conventions §6.1: fd 1 closed at exec leaves no stream, so the line is dropped.
            return
        line = json.dumps(record.model_dump(exclude_none=True), separators=(",", ":"))
        try:
            stdout.write(f"{line}\n")
            stdout.flush()
        except (OSError, ValueError):
            # conventions §6.1: the sink never fails its caller; a closed stream is a dropped line.
            return

    def flush(self) -> None:
        """Flush stdout; every line is already written eagerly.

        A dead stdout drops the flush instead of raising into the caller: the
        port never fails the application (conventions §6.1).
        """
        stdout = sys.stdout
        if stdout is None:
            # conventions §6.1: fd 1 closed at exec leaves no stream, so the flush is dropped.
            return
        try:
            stdout.flush()
        except (OSError, ValueError):
            # conventions §6.1: the sink never fails its caller; a closed stream is a dropped flush.
            return

    def close(self) -> None:
        """Leave stdout open: the process owns it, not the sink."""
