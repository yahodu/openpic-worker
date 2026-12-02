"""The memory sink: the test double that records every checked record.

Conventions §6.1 lists ``memory`` as the test sink; it keeps the records verbatim
so a spec can judge exactly what the port handed on, after redaction and after
the field-dictionary check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openpic_worker.logging.port import LogRecord

__all__ = ["MemorySink"]


class MemorySink:
    """Record every checked record verbatim, in emission order."""

    def __init__(self) -> None:
        """Start with an empty record list."""
        self.records: list[LogRecord] = []

    def emit(self, record: LogRecord) -> None:
        """Append one checked record.

        Args:
            record: The checked record the port built.

        """
        self.records.append(record)

    def flush(self) -> None:
        """Do nothing: the records are already held in memory."""

    def close(self) -> None:
        """Do nothing: the records are already held in memory."""
