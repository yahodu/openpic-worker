"""The one factory that chooses a log sink from ``LOG_SINK`` (conventions §6.1).

This is the only module that knows which sinks exist. A new sink is one module
plus one ``LOG_SINK`` value, and no domain module changes: callers hold a
``Logger`` and never name a sink.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from pydantic import SecretStr

from openpic_worker.config.settings import _INTEGER_BOUNDS, Settings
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
_SINK_URL_VARIABLE = "LOG_SINK_URL"
_SINK_CREDENTIAL_VARIABLE = "LOG_SINK_TOKEN"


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
    """Return the sink ``LOG_SINK`` names: stdout, betterstack, memory or null.

    Returns:
        The selected sink; stdout is the default and the fallback, because the
        twelve-factor stream must stay alive whatever a remote sink is set to.

    """
    name = os.environ.get(_SINK_VARIABLE, _DEFAULT_SINK).strip().lower()
    if name == "memory":
        return MemorySink()
    if name == "null":
        return NullSink()
    if name == "betterstack":
        return _betterstack_sink()
    # shortcut: an unknown value is a typo, and it keeps the local stdout line
    # instead of killing the boot an operator cannot then read.
    return StdoutSink()


def _betterstack_sink() -> Sink:
    """Return the remote sink over its environment endpoint and bounds.

    The import stays here because the adapter pulls ``asyncio`` and ``httpx``,
    and importing the package must stay free of side effects (conventions §7).

    Returns:
        The sink the port tees to stdout and ships through ``httpx``.

    """
    from openpic_worker.adapters.logging.betterstack import BetterStackSink

    return BetterStackSink(
        url=os.environ.get(_SINK_URL_VARIABLE, ""),
        token=SecretStr(os.environ.get(_SINK_CREDENTIAL_VARIABLE, "")),
        batch_size=_sink_integer("LOG_SINK_BATCH_SIZE"),
        queue_max=_sink_integer("LOG_SINK_QUEUE_MAX"),
        timeout_ms=_sink_integer("LOG_SINK_TIMEOUT_MS"),
        retry_budget=_sink_integer("LOG_SINK_RETRY_BUDGET"),
    )


def _sink_integer(name: str) -> int:
    """Return one ``LOG_SINK_*`` integer, falling back to its documented default.

    ``get_logger()`` runs before ``load_settings()`` (``boot.main``), so the value
    is still unvalidated and a malformed or out-of-range one must not raise: the
    boot still owes its fatal line (conventions §6.1, §7).

    Args:
        name: The environment name, for example ``LOG_SINK_BATCH_SIZE``.

    Returns:
        The parsed value when it is inside the ``Settings`` bound, otherwise the
        default ``Settings`` documents for it.

    """
    default = int(Settings.model_fields[name.lower()].default)
    minimum, maximum = _INTEGER_BOUNDS[name]
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if minimum <= value <= maximum else default
