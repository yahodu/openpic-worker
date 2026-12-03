"""Read back what the logger port recorded, for any spec that asserts on a line.

Contract: `docs/CONVENTIONS.md` §6.1 (application code logs through the ``Logger``
port), §6.2 (level policy) and §6.3 (the field dictionary). This module imports
nothing from the worker's adapters, so a spec can read a sink without pulling in
the client it is about to build.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

__all__ = ["logged_text", "records_for"]

if TYPE_CHECKING:
    from openpic_worker.logging.memory_sink import MemorySink
    from openpic_worker.logging.port import LogRecord


def records_for(sink: MemorySink, event: str) -> list[LogRecord]:
    """Return the records emitted under one event name, in emission order.

    Args:
        sink: The recording sink the port wrote to.
        event: The dotted event name to select.

    Returns:
        The matching records; an absent event is an empty list.

    """
    return [record for record in sink.records if record.event == event]


def logged_text(sink: MemorySink) -> str:
    """Return every recorded line as one searchable text.

    Args:
        sink: The recording sink the port wrote to.

    Returns:
        The JSON of every record, so a spec can assert a value is absent.

    """
    return json.dumps([record.model_dump(mode="json") for record in sink.records], default=str)
