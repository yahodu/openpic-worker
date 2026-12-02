"""The one factory that chooses a log sink from ``LOG_SINK`` (conventions §6.1).

This is the only module that knows which sinks exist. A new sink is one module
plus one ``LOG_SINK`` value, and no domain module changes: callers hold a
``Logger`` and never name a sink.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.null_sink import NullSink
from openpic_worker.logging.port import Logger
from openpic_worker.logging.stdout_sink import StdoutSink

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.logging.port import Sink

__all__ = ["get_logger"]

_DEFAULT_SINK = "stdout"
_DEFAULT_LEVEL = "info"
_SINK_VARIABLE = "LOG_SINK"
_LEVEL_VARIABLE = "LOG_LEVEL"


def get_logger(
    *,
    sink: Sink | None = None,
    level: str | None = None,
    context: Mapping[str, object] | None = None,
) -> Logger:
    """Build a logger over the sink ``LOG_SINK`` selects.

    Args:
        sink: An explicit sink, used by tests; ``None`` reads ``LOG_SINK``.
        level: The threshold; ``None`` reads ``LOG_LEVEL``.
        context: The context every line carries, e.g. ``traceId`` and ``workerId``.

    Returns:
        The logger the caller holds.

    """
    return Logger(
        sink if sink is not None else _sink_from_environment(),
        level if level is not None else os.environ.get(_LEVEL_VARIABLE, _DEFAULT_LEVEL),
        context,
    )


def _sink_from_environment() -> Sink:
    """Return the sink ``LOG_SINK`` names: stdout, memory or null.

    Returns:
        The selected sink; stdout is the default and the fallback, because the
        twelve-factor stream must stay alive whatever a remote sink is set to.

    """
    name = os.environ.get(_SINK_VARIABLE, _DEFAULT_SINK).strip().lower()
    if name == "memory":
        return MemorySink()
    if name == "null":
        return NullSink()
    # shortcut: only these three sinks exist; betterstack lands in adapters/logging,
    # and an unknown value keeps the local stdout line instead of killing the boot.
    return StdoutSink()
