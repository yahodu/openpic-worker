"""The logger port: one record shape, one emit path, one redaction point.

Conventions §6.1 makes this the only surface application code logs through, so a
sink cannot be reached by a caller and a vendor swap changes one module.
Conventions §6.3 fixes the field dictionary and §6.2 the six levels. Every line
is built here, redacted here (``openpic_worker.logging.redaction``) and checked
here, so a sink receives only a line that already satisfies the contract.

Level policy (conventions §6.2):

- ``fatal`` — the process cannot continue; always emitted, whatever the threshold.
- ``error`` — a work item or a contract broke; rejected report, broken schema.
- ``warn`` — degraded but continuing; CPU fallback, lease lost, poison message.
- ``info`` — one line per lifecycle fact, and one per item completion.
- ``debug`` — scheduler decisions, retry delays and per-stage timings.
- ``trace`` — per-face geometry and per-stage internals; off in production.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openpic_worker.logging.redaction import redact_fields

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["LEVELS", "LogRecord", "Logger", "Sink", "now_rfc3339"]

#: The six levels, most severe first (conventions §6.2). The order is the
#: threshold order: a logger keeps its own level and everything more severe.
LEVELS: tuple[str, ...] = ("fatal", "error", "warn", "info", "debug", "trace")

_RANK: dict[str, int] = {name: index for index, name in enumerate(LEVELS)}

_LEVEL_REASON = f"level must be one of: {', '.join(LEVELS)}"
_ENVELOPE_REASON = (
    "the log record is missing tenantId and eventId: an item-scoped line names "
    "both (conventions §6.3)"
)
#: The time shape of conventions §6.3, with microseconds widened to milliseconds.
_TS_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"


class LogRecord(BaseModel):
    """One checked log line: the field dictionary of conventions §6.3.

    The model is frozen, so a sink cannot rewrite a record, and it accepts extra
    fields, because a line may carry a documented fact the dictionary does not
    name (``objectKeyHash``, ``variant``). ``model_dump`` serialises the field
    names as the dictionary spells them (``traceId``, ``workerId``).
    """

    model_config = ConfigDict(
        frozen=True,
        extra="allow",
        populate_by_name=True,
        serialize_by_alias=True,
    )

    ts: str
    level: str
    event: str
    trace_id: str = Field(alias="traceId")
    worker_id: str = Field(alias="workerId")
    tenant_id: str | None = Field(default=None, alias="tenantId")
    event_id: str | None = Field(default=None, alias="eventId")
    kind: str | None = None
    item_id: str | None = Field(default=None, alias="itemId")
    attempt: int | None = None
    duration_ms: int | None = Field(default=None, alias="durationMs")
    queue_key: str | None = Field(default=None, alias="queueKey")
    err: dict[str, object] | None = None

    @model_validator(mode="after")
    def _an_item_scope_names_its_envelope(self) -> Self:
        """Refuse an item-scoped line that does not name its tenant and event.

        Returns:
            The validated record.

        Raises:
            ValueError: When a line carries ``kind`` or ``itemId`` without the
                ``tenantId`` and ``eventId`` of the envelope it came from.

        """
        scoped = self.kind is not None or self.item_id is not None
        if scoped and (self.tenant_id is None or self.event_id is None):
            raise ValueError(_ENVELOPE_REASON)
        return self


class Sink(Protocol):
    """The one method a sink implements for a record the port already checked."""

    def emit(self, record: LogRecord) -> None:
        """Write one checked record."""
        ...

    def flush(self) -> None:
        """Flush buffered output, if the sink buffers."""
        ...

    def close(self) -> None:
        """Release the sink's resources, if it holds any."""
        ...


class Logger:
    """The port: six level helpers, a bound context and one redacting emit path."""

    def __init__(
        self,
        sink: Sink,
        level: str = "info",
        context: Mapping[str, object] | None = None,
    ) -> None:
        """Bind a sink, a threshold and the context every line carries.

        Args:
            sink: Where the checked records go.
            level: The threshold; the six names of conventions §6.2.
            context: The context every line carries, e.g. ``traceId``.

        """
        self.sink = sink
        self._level = _checked_level(level)
        self._context: dict[str, object] = dict(context or {})

    def log(self, level: str, event: str, **fields: object) -> None:
        """Emit one line at ``level``, or drop it below the threshold.

        Args:
            level: One of the six level names.
            event: The dotted event name; required, so a typo is a ``TypeError``.
            **fields: The caller's fields, redacted before the sink sees them.

        Raises:
            ValueError: When the level is outside the six, or the merged line
                breaks the field dictionary of conventions §6.3.

        """
        level = _checked_level(level)
        if _RANK[level] > _RANK[self._level]:
            return
        fields_ = redact_fields({**self._context, **fields}, level=level)
        record = LogRecord.model_validate(
            {"ts": now_rfc3339(), "level": level, "event": event, **fields_}
        )
        self.sink.emit(record)

    def fatal(self, event: str, **fields: object) -> None:
        """Emit a ``fatal`` line: the process cannot continue."""
        self.log("fatal", event, **fields)

    def error(self, event: str, **fields: object) -> None:
        """Emit an ``error`` line: a work item or a contract broke."""
        self.log("error", event, **fields)

    def warn(self, event: str, **fields: object) -> None:
        """Emit a ``warn`` line: degraded, but continuing."""
        self.log("warn", event, **fields)

    def info(self, event: str, **fields: object) -> None:
        """Emit an ``info`` line: one lifecycle fact."""
        self.log("info", event, **fields)

    def debug(self, event: str, **fields: object) -> None:
        """Emit a ``debug`` line: a decision, a retry delay or a stage timing."""
        self.log("debug", event, **fields)

    def trace(self, event: str, **fields: object) -> None:
        """Emit a ``trace`` line: geometry and internals, off in production."""
        self.log("trace", event, **fields)

    def bind(self, **context: object) -> Logger:
        """Return a child logger carrying one more layer of context.

        Args:
            **context: The context to merge over this logger's own.

        Returns:
            A new logger; this one is unchanged, so two children cannot race.

        """
        return Logger(self.sink, self._level, {**self._context, **context})

    def flush(self) -> None:
        """Flush the sink, if it buffers."""
        self.sink.flush()

    def close(self) -> None:
        """Close the sink, if it holds a resource."""
        self.sink.close()


def _checked_level(level: str) -> str:
    """Return a level name, refusing one outside the six (conventions §6.2).

    Args:
        level: The level name to check.

    Returns:
        The unchanged level name.

    Raises:
        ValueError: When the name is not one of the six.

    """
    if level not in _RANK:
        raise ValueError(_LEVEL_REASON)
    return level


def now_rfc3339() -> str:
    """Return the call's UTC instant as RFC 3339 with milliseconds and ``Z``.

    The shape is the one conventions §6.3 fixes, and it is public because a sink
    that writes a line of its own (the remote sink's drop line) needs the same
    timestamp shape.

    Returns:
        The current UTC instant, e.g. ``2026-12-02T00:00:00.000Z``.

    """
    return datetime.now(UTC).strftime(_TS_FORMAT)[:-3] + "Z"
