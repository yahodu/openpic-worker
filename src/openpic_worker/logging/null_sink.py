"""The null sink: discard every record, for benchmarks only.

Conventions §6.1 keeps this sink so a benchmark can measure the pipeline without
the serialisation cost of a real one; nothing is ever written anywhere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openpic_worker.logging.port import LogRecord

__all__ = ["NullSink"]


class NullSink:
    """Discard every checked record."""

    def emit(self, record: LogRecord) -> None:
        """Drop one record without rendering it.

        Args:
            record: The checked record the port built.

        """

    def flush(self) -> None:
        """Do nothing: there is nothing buffered."""

    def close(self) -> None:
        """Do nothing: there is nothing to release."""
