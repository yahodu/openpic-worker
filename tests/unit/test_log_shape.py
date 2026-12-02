"""U1-U6, U11-U13 — the Logger port, the record shape, the levels and the sinks.

Contract: `docs/CONVENTIONS.md` §6.1 (one port, four sinks), §6.2 (the six
levels, one ``info`` line per item completion), §6.3 (the field dictionary),
§6.6 (never ``print``, never the stdlib root logger, no vendor SDK outside the
logging package) and §7 (stdout is the twelve-factor stream).

Every spec drives the port the way the pipeline will: build a logger with
``get_logger``, emit an event, and judge what a sink received. The redaction
list has its own module, ``tests/unit/test_log_redaction.py``, so a later card
can extend the list without touching the shape.

The port does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, cast

import pytest
from openpic_worker.logging.get_logger import get_logger
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.null_sink import NullSink
from openpic_worker.logging.stdout_sink import StdoutSink
from pydantic import ValidationError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from openpic_worker.logging.port import Logger, LogRecord

pytestmark = pytest.mark.unit

#: The context every line of a work item carries (conventions §6.3).
TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"
CONTEXT: dict[str, str] = {"traceId": TRACE_ID, "workerId": WORKER_ID}

#: The six accepted levels, most severe first (conventions §6.2). ``warn`` is
#: the spelling the settings model already validates.
LEVELS: tuple[str, ...] = ("fatal", "error", "warn", "info", "debug", "trace")

#: RFC 3339, UTC, exactly three fractional digits and a Zulu offset (§6.3).
TS_PATTERN = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z\Z")

#: A tolerance wide enough that a slow host cannot flake the clock spec and
#: tight enough that a wrong clock or a non-UTC offset fails.
CLOCK_TOLERANCE = timedelta(seconds=1)

#: An HTTP client, an SDK or a datastore driver, spelled as its top-level module.
#: Domain code talks to a port, so it names none of these; an adapter owns the
#: client the port hides (conventions §1.2, §6.6).
CLIENT_LIBRARIES = frozenset(
    {
        "aiohttp",
        "boto3",
        "botocore",
        "httpx",
        "motor",
        "pymongo",
        "redis",
        "requests",
        "upstash_redis",
        "urllib3",
    }
)

#: Client submodules of the standard library, under the same rule as the above.
CLIENT_LIBRARY_PREFIXES = ("http.client", "urllib.request")

#: A vendor logging SDK spells its own record, so it bypasses the redaction the
#: port performs. Conventions §6.6 confines these to the logging adapter itself,
#: which is the one module allowed to speak a vendor's protocol.
VENDOR_LOGGING_SDKS = frozenset({"loguru", "sentry_sdk", "structlog"})

#: Calls that configure the stdlib root logger, which the port must never do.
ROOT_LOGGER_CALLS = frozenset({"basicConfig", "dictConfig", "fileConfig"})


class RejectedReportError(Exception):
    """A domain error that carries the stable ``code`` the server branches on."""

    code = "report.rejected"


def _memory_logger(level: str = "info", **context: object) -> tuple[Logger, MemorySink]:
    """Build a logger over a memory sink with the mandatory context bound.

    Args:
        level: The threshold to configure.
        context: Extra bound context, merged over the mandatory two fields.

    Returns:
        The logger and the sink it writes to.

    """
    sink = MemorySink()
    logger = get_logger(sink=sink, level=level, context={**CONTEXT, **context})
    return logger, sink


def _dump(record: LogRecord) -> dict[str, object]:
    """Return the fields a sink received, as a plain mapping.

    Args:
        record: One record held by a sink.

    Returns:
        The record's fields, absent optional fields omitted.

    """
    return cast("dict[str, object]", record.model_dump(exclude_none=True))


def _single(sink: MemorySink) -> LogRecord:
    """Return the one record a sink holds, naming what it actually holds.

    Args:
        sink: The sink to read.

    Returns:
        The only record the sink received.

    """
    records = [_dump(record) for record in sink.records]
    assert len(records) == 1, f"expected exactly one record, got {records!r}"
    return sink.records[0]


def _helper(logger: Logger, level: str) -> Callable[..., None]:
    """Return the level helper by name, so a missing helper fails as an assert.

    Args:
        logger: The logger under test.
        level: One of the six level names.

    Returns:
        The bound helper, callable with an event and keyword fields.

    """
    helper = getattr(logger, level, None)
    assert callable(helper), f"the Logger port has no {level!r} level helper (conventions §6.1)"
    return cast("Callable[..., None]", helper)


def _imported_modules(tree: ast.AST) -> set[str]:
    """Return every absolute module named by an ``import`` statement.

    Args:
        tree: The parsed module.

    Returns:
        The dotted module names, without aliases.

    """
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            modules.add(node.module)
    return modules


def _forbidden_imports(relative_module: str, source: str) -> list[str]:
    """Return the confinement breaches one module's imports make (conventions §6.6).

    Domain code reaches a vendor only through a port, so it names neither a
    client library nor a vendor logging SDK. An adapter owns its client, so
    ``adapters/**`` may import one. The logging adapter alone may also import a
    vendor logging SDK, because that vendor *is* the sink the port speaks to.

    The rule is a function of the module's path and its text, so both polarities
    are measurable without a real adapter having to exist yet.

    Args:
        relative_module: The module's path under ``src/openpic_worker``, spelled
            with forward slashes, e.g. ``adapters/mongo/store.py``.
        source: The module's text.

    Returns:
        One ``<path> imports <name>`` entry per breach, sorted by module name.

    """
    parts = PurePosixPath(relative_module).parts
    in_adapters = parts[0] == "adapters"
    logging_adapter = parts[:2] == ("adapters", "logging")
    rejected: set[str] = set() if in_adapters else set(CLIENT_LIBRARIES)
    if not logging_adapter:
        rejected |= VENDOR_LOGGING_SDKS
    return [
        f"{relative_module} imports {name}"
        for name in sorted(_imported_modules(ast.parse(source)))
        if name.split(".")[0] in rejected
        or (not in_adapters and name.startswith(CLIENT_LIBRARY_PREFIXES))
    ]


def _source_modules(repo_root: Path) -> tuple[Path, ...]:
    """Return every shipped module, and require the logging package to exist.

    The confinement rules below are only meaningful over the package that owns
    the sinks; an absent package would let them pass vacuously, so the missing
    directory is the failure the first run reports.

    Args:
        repo_root: Repository root.

    Returns:
        Every ``.py`` file under ``src/openpic_worker``.

    """
    package = repo_root / "src" / "openpic_worker"
    logging_package = tuple(sorted((package / "logging").rglob("*.py")))
    assert logging_package, (
        "the logger port must exist at src/openpic_worker/logging/ so the "
        "redaction and the vendor-import confinement can be measured"
    )
    return tuple(sorted(package.rglob("*.py")))


def _print_calls(tree: ast.AST) -> list[str]:
    """Return every bare ``print`` call in a module.

    Args:
        tree: The parsed module.

    Returns:
        One ``print`` entry per offending call.

    """
    return [
        "print"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]


def _calls_named(tree: ast.AST, names: frozenset[str]) -> list[str]:
    """Return the dotted names of attribute calls matching ``names``.

    Args:
        tree: The parsed module.
        names: The attribute names to report.

    Returns:
        One ``receiver.attribute`` spelling per offending call.

    """
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Attribute) and function.attr in names:
            receiver = function.value
            prefix = receiver.id if isinstance(receiver, ast.Name) else ""
            found.append(f"{prefix}.{function.attr}")
    return found


class TestPortSurface:
    """U1 — ``log(level, event, **fields)`` plus the level helpers and lifecycle."""

    def test_the_port_exposes_the_log_surface_level_helpers_bind_and_lifecycle(self) -> None:
        """The protocol carries one emit call, six helpers, bind, flush and close."""
        logger, _ = _memory_logger()

        members = (
            "log",
            "fatal",
            "error",
            "warn",
            "info",
            "debug",
            "trace",
            "bind",
            "flush",
            "close",
        )
        missing = [name for name in members if not callable(getattr(logger, name, None))]

        assert missing == [], f"the Logger port is missing {missing} (conventions §6.1)"

    def test_log_takes_a_level_then_a_required_event_then_keyword_fields(self) -> None:
        """``event`` has no default: a line without one is a programming error."""
        logger, _ = _memory_logger()

        parameters = inspect.signature(logger.log).parameters

        assert list(parameters)[:2] == ["level", "event"], (
            f"log must take (level, event, **fields), got {list(parameters)}"
        )
        assert parameters["event"].default is inspect.Parameter.empty, (
            "event must be a required parameter, so a call without one raises TypeError"
        )
        assert parameters["event"].kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
        assert any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()), (
            "log must accept caller fields as keyword arguments"
        )

    def test_a_call_without_an_event_raises_type_error(self) -> None:
        """The port refuses a line with no event name before any sink sees it."""
        logger, sink = _memory_logger()
        # ``event`` has no default, so the port raises TypeError before a sink.
        # The cast erases the required argument for the checker only; the call
        # still reaches the real signature at runtime.
        inform = cast("Callable[..., None]", logger.info)
        log_without_event = cast("Callable[..., None]", logger.log)

        with pytest.raises(TypeError):
            inform()
        with pytest.raises(TypeError):
            log_without_event("info")

        assert sink.records == [], "a call without an event must reach no sink"

    def test_domain_code_imports_no_http_client_or_vendor_logging_sdk(
        self, repo_root: Path
    ) -> None:
        """Only ``adapters/**`` may name an HTTP client, and only its logging twin a vendor SDK."""
        package = repo_root / "src" / "openpic_worker"
        offenders: list[str] = []

        for module in _source_modules(repo_root):
            offenders.extend(
                _forbidden_imports(
                    PurePosixPath(module.relative_to(package)).as_posix(),
                    module.read_text(encoding="utf-8"),
                )
            )

        assert offenders == [], (
            "a client library belongs behind an adapter and a vendor logging SDK in the "
            f"logging adapter (conventions §6.6), found {offenders}"
        )


class TestImportConfinement:
    """U1 — a client stays behind an adapter; a vendor SDK behind the logging sink."""

    @pytest.mark.parametrize(
        ("relative_module", "source"),
        [
            ("adapters/mongo/store.py", "import pymongo\n"),
            ("adapters/mongo/store.py", "from motor.motor_asyncio import AsyncIOMotorClient\n"),
            ("adapters/storage/s3.py", "import boto3\n"),
            ("adapters/queue/upstash.py", "import httpx\nimport upstash_redis\n"),
            ("adapters/logging/betterstack_sink.py", "import httpx\nimport sentry_sdk\n"),
        ],
        ids=["pymongo", "motor", "boto3", "httpx-and-redis", "the-logging-adapter"],
    )
    def test_an_adapter_may_import_its_client(self, relative_module: str, source: str) -> None:
        """The adapter owns the vendor the port hides (conventions §1.2, §6.6)."""
        assert _forbidden_imports(relative_module, source) == []

    @pytest.mark.parametrize(
        ("relative_module", "source", "name"),
        [
            ("pipeline/items.py", "import httpx\n", "httpx"),
            ("pipeline/items.py", "import pymongo\n", "pymongo"),
            (
                "pipeline/items.py",
                "from motor.motor_asyncio import AsyncIOMotorClient\n",
                "motor.motor_asyncio",
            ),
            ("pipeline/items.py", "import boto3\n", "boto3"),
            ("pipeline/items.py", "import http.client\n", "http.client"),
            ("pipeline/items.py", "from urllib.request import urlopen\n", "urllib.request"),
            ("pipeline/items.py", "import loguru\n", "loguru"),
            ("pipeline/items.py", "import structlog\n", "structlog"),
            ("pipeline/items.py", "from sentry_sdk import capture_exception\n", "sentry_sdk"),
        ],
        ids=[
            "httpx",
            "pymongo",
            "motor-submodule",
            "boto3",
            "http-client",
            "urllib-request",
            "loguru",
            "structlog",
            "sentry-sdk",
        ],
    )
    def test_domain_code_may_not_import_the_vendor(
        self, relative_module: str, source: str, name: str
    ) -> None:
        """A use case talks to the port, never to the library behind it (§6.6)."""
        expected = f"{relative_module} imports {name}"

        assert _forbidden_imports(relative_module, source) == [expected]

    @pytest.mark.parametrize(
        ("source", "name"),
        [
            ("import loguru\n", "loguru"),
            ("import structlog\n", "structlog"),
            ("from sentry_sdk import init\n", "sentry_sdk"),
        ],
        ids=["loguru", "structlog", "sentry-sdk"],
    )
    def test_an_adapter_outside_logging_may_not_import_a_vendor_logging_sdk(
        self, source: str, name: str
    ) -> None:
        """Only the logging adapter may speak a vendor logging SDK (§6.6)."""
        assert _forbidden_imports("adapters/mongo/store.py", source) == [
            f"adapters/mongo/store.py imports {name}"
        ]


class TestNoStdlibRootLogger:
    """U13 — the port writes the record itself and never touches the root logger."""

    def test_no_source_module_calls_print(self, repo_root: Path) -> None:
        """Ruff ``T20`` bans ``print``; the AST agrees, across every shipped module."""
        offenders: list[str] = []

        for module in _source_modules(repo_root):
            tree = ast.parse(module.read_text(encoding="utf-8"))
            offenders.extend(
                f"{module.relative_to(repo_root)} calls print" for _ in _print_calls(tree)
            )

        assert offenders == [], f"shipped code must never print (conventions §6.6), got {offenders}"

    def test_no_source_module_configures_the_stdlib_root_logger(self, repo_root: Path) -> None:
        """``logging.basicConfig`` and friends never appear in shipped code (§6.6)."""
        offenders: list[str] = []

        for module in _source_modules(repo_root):
            tree = ast.parse(module.read_text(encoding="utf-8"))
            offenders.extend(
                f"{module.relative_to(repo_root)} calls {name}"
                for name in _calls_named(tree, ROOT_LOGGER_CALLS)
            )

        assert offenders == [], (
            "the worker configures no stdlib handler or root level (conventions §6.6), "
            f"got {offenders}"
        )

    def test_ruff_selects_the_print_ban(self, repo_root: Path) -> None:
        """The lint gate stays armed: ``T20`` is in the selected rule set (§8)."""
        configuration = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))

        select = configuration["tool"]["ruff"]["lint"]["select"]

        assert "T20" in select, f"ruff must select T20 (conventions §8), got {select}"

    def test_the_worker_never_reaches_the_stdlib_root_logger(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A line through the port leaves the root logger's handler list alone."""
        logger, sink = _memory_logger(level="trace", tenantId="tenant-1", eventId="event-1")

        with caplog.at_level("DEBUG"):
            logger.info("pipeline.item.claimed", kind="event_image", itemId="item-1")
            logger.error("pipeline.item.failed", kind="event_image", itemId="item-1")

        assert len(sink.records) == 2, (
            f"the sink must still receive both lines, got {sink.records!r}"
        )
        assert caplog.records == [], (
            f"the port must not use the stdlib logger, got {caplog.records!r}"
        )
        assert caplog.text == "", f"the root logger must stay silent, got {caplog.text!r}"


class TestRecordShape:
    """U2 — one compact JSON object per line, stamped in RFC 3339 UTC."""

    def test_a_line_is_exactly_one_compact_json_object(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The stdout stream is one object per physical line, never pretty-printed."""
        logger = get_logger(sink=StdoutSink(), level="info", context=CONTEXT)

        logger.info("pipeline.item.claimed", durationMs=42)
        written = capsys.readouterr().out

        assert written.endswith("}\n"), (
            f"a line must end with one object and a newline: {written!r}"
        )
        assert written.count("\n") == 1, f"one record is one line, got {written!r}"
        assert len(written.splitlines()) == 1
        document = json.loads(written)
        assert isinstance(document, dict), f"a line must be a JSON object, got {written!r}"
        assert ", " not in written, f"the line must be compact, got {written!r}"
        assert '": ' not in written, f"the line must not be pretty-printed, got {written!r}"

    def test_the_line_carries_ts_level_event_and_the_caller_fields(self) -> None:
        """The record is exactly the dictionary fields this call supplied."""
        logger, sink = _memory_logger()

        logger.info("pipeline.image.done", durationMs=42, attempt=2, queueKey="q:image")

        fields = _dump(_single(sink))
        assert set(fields) == {
            "ts",
            "level",
            "event",
            "traceId",
            "workerId",
            "durationMs",
            "attempt",
            "queueKey",
        }, f"the record carries exactly the field dictionary, got {sorted(fields)}"
        assert fields["level"] == "info"
        assert fields["event"] == "pipeline.image.done"
        assert fields["traceId"] == TRACE_ID
        assert fields["workerId"] == WORKER_ID
        assert fields["durationMs"] == 42
        assert fields["attempt"] == 2
        assert fields["queueKey"] == "q:image"

    def test_ts_is_rfc_3339_utc_with_milliseconds_and_a_zulu_offset(self) -> None:
        """``ts`` is the moment of the call, formatted to the documented shape."""
        logger, sink = _memory_logger()

        before = datetime.now(UTC) - CLOCK_TOLERANCE
        logger.info("worker.paused")
        after = datetime.now(UTC) + CLOCK_TOLERANCE

        ts = cast("str", _dump(_single(sink))["ts"])
        assert TS_PATTERN.fullmatch(ts) is not None, (
            f"ts must be RFC 3339 UTC with milliseconds and Z, got {ts!r}"
        )
        earliest = before.strftime("%Y-%m-%dT%H:%M:%S")
        latest = after.strftime("%Y-%m-%dT%H:%M:%S")
        assert earliest <= ts[:19] <= latest, f"ts must be the call's UTC moment, got {ts!r}"


class TestMandatoryFields:
    """U3 and U6 — ``event``, ``traceId``, ``workerId`` and the envelope ids."""

    def test_a_record_without_a_bound_trace_id_is_refused(self) -> None:
        """No line may be emitted without the trace it belongs to (§6.3)."""
        sink = MemorySink()
        logger = get_logger(sink=sink, level="info", context={"workerId": WORKER_ID})

        with pytest.raises(ValueError, match="traceId"):
            logger.info("worker.paused")

        assert sink.records == [], "a refused line must reach no sink"

    def test_a_record_without_a_worker_id_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No line may be emitted without the worker that wrote it (§6.3)."""
        monkeypatch.delenv("WORKER_ID", raising=False)
        sink = MemorySink()
        logger = get_logger(sink=sink, level="info", context={"traceId": TRACE_ID})

        with pytest.raises(ValueError, match="workerId"):
            logger.info("worker.paused")

        assert sink.records == [], "a refused line must reach no sink"

    @pytest.mark.parametrize(
        "scope",
        [{"kind": "event_image"}, {"itemId": "item-1"}, {"kind": "selfie", "itemId": "item-1"}],
        ids=["kind-only", "item-only", "both"],
    )
    def test_an_item_scoped_line_without_the_envelope_ids_is_refused(
        self, scope: dict[str, str]
    ) -> None:
        """An item line names the tenant and the event it came from (§6.3)."""
        logger, sink = _memory_logger()

        with pytest.raises(ValueError) as refusal:
            logger.info("pipeline.image.done", **scope)

        message = str(refusal.value)
        assert "tenantId" in message and "eventId" in message, (
            f"the refusal must name both missing ids, got {message!r}"
        )
        assert sink.records == [], "a refused line must reach no sink"

    def test_an_item_scoped_line_with_the_envelope_ids_is_accepted(self) -> None:
        """The same call passes once the scope is complete."""
        logger, sink = _memory_logger()

        logger.info(
            "pipeline.image.done",
            kind="event_image",
            itemId="item-1",
            tenantId="tenant-1",
            eventId="event-1",
        )

        fields = _dump(_single(sink))
        assert fields["tenantId"] == "tenant-1"
        assert fields["eventId"] == "event-1"

    def test_a_line_with_no_item_scope_needs_no_envelope_ids(self) -> None:
        """A process-level fact carries neither id and is not refused."""
        logger, sink = _memory_logger()

        logger.info("worker.paused")

        fields = _dump(_single(sink))
        assert "tenantId" not in fields and "eventId" not in fields


class TestLevelPolicy:
    """U4 — the six levels, the threshold and the always-on ``fatal``."""

    @pytest.mark.parametrize("level", LEVELS)
    def test_each_level_helper_stamps_its_level(self, level: str) -> None:
        """``logger.<level>(event)`` writes that level's name into the record."""
        logger, sink = _memory_logger(level="trace")

        _helper(logger, level)("pipeline.item.claimed")

        assert _dump(_single(sink))["level"] == level

    @pytest.mark.parametrize("name", ["warning", "critical", "INFO", "err", ""])
    def test_a_level_outside_the_six_is_refused(self, name: str) -> None:
        """There is no ``warning`` and no ``critical``: the set is closed (§6.2)."""
        with pytest.raises(ValueError, match="level"):
            get_logger(sink=MemorySink(), level=name, context=CONTEXT)

    @pytest.mark.parametrize("name", ["warning", "critical"])
    def test_log_refuses_a_level_outside_the_six(self, name: str) -> None:
        """``log`` validates its level argument, not only the factory."""
        logger, sink = _memory_logger(level="trace")
        emit: Callable[..., None] = logger.log

        with pytest.raises(ValueError, match="level"):
            emit(name, "worker.paused")

        assert sink.records == []

    def test_trace_is_suppressed_unless_the_level_is_trace(self) -> None:
        """``trace`` is off in production; only ``LOG_LEVEL=trace`` enables it."""
        quiet, quiet_sink = _memory_logger(level="debug")
        quiet.trace("pipeline.face.extracted", faceIndex=0)
        assert quiet_sink.records == [], "trace must stay off below the trace threshold"

        loud, loud_sink = _memory_logger(level="trace")
        loud.trace("pipeline.face.extracted", faceIndex=0)
        assert _dump(_single(loud_sink))["level"] == "trace"

    @pytest.mark.parametrize("level", LEVELS)
    def test_fatal_is_emitted_at_every_level(self, level: str) -> None:
        """A process-ending fact is never filtered away (§6.2)."""
        logger, sink = _memory_logger(level=level)

        logger.fatal("inference.model_load_failed")

        assert [_dump(record)["level"] for record in sink.records] == ["fatal"]

    @pytest.mark.parametrize(
        ("threshold", "expected"),
        [
            ("info", ["fatal", "error", "warn", "info"]),
            ("warn", ["fatal", "error", "warn"]),
            ("error", ["fatal", "error"]),
            ("fatal", ["fatal"]),
            ("debug", ["fatal", "error", "warn", "info", "debug"]),
            ("trace", list(LEVELS)),
        ],
    )
    def test_only_levels_at_or_above_the_threshold_are_emitted(
        self, threshold: str, expected: list[str]
    ) -> None:
        """A logger keeps the threshold level and everything more severe."""
        logger, sink = _memory_logger(level=threshold)

        for level in LEVELS:
            _helper(logger, level)(f"pipeline.{level}")

        assert [_dump(record)["level"] for record in sink.records] == expected


class TestBoundContext:
    """U5 — the bound context rides every line and never leaks sideways."""

    def test_bound_context_rides_every_subsequent_line(self) -> None:
        """``bind`` puts the envelope on the line without repeating it per call."""
        logger, sink = _memory_logger(tenantId="tenant-1", eventId="event-1", kind="event_image")

        logger.info("pipeline.item.claimed", itemId="item-1")
        logger.info("pipeline.item.done", itemId="item-1")

        records = [_dump(record) for record in sink.records]
        assert [record["tenantId"] for record in records] == ["tenant-1", "tenant-1"]
        assert [record["eventId"] for record in records] == ["event-1", "event-1"]
        assert [record["kind"] for record in records] == ["event_image", "event_image"]
        assert [record["traceId"] for record in records] == [TRACE_ID, TRACE_ID]
        assert [record["workerId"] for record in records] == [WORKER_ID, WORKER_ID]

    def test_a_child_logger_does_not_leak_its_context_into_a_sibling(self) -> None:
        """Two item children of one process logger keep their own event."""
        root, sink = _memory_logger()

        first = root.bind(tenantId="tenant-a", eventId="event-a", kind="event_image")
        second = root.bind(tenantId="tenant-b", eventId="event-b", kind="selfie")
        first.info("pipeline.item.claimed", itemId="item-a")
        second.info("pipeline.item.claimed", itemId="item-b")

        records = [_dump(record) for record in sink.records]
        assert [record["tenantId"] for record in records] == ["tenant-a", "tenant-b"]
        assert [record["kind"] for record in records] == ["event_image", "selfie"]
        assert [record["itemId"] for record in records] == ["item-a", "item-b"]

    def test_binding_leaves_the_parent_and_its_earlier_children_untouched(self) -> None:
        """A later child does not rewrite a line already emitted by an earlier one."""
        root, sink = _memory_logger()

        child = root.bind(tenantId="tenant-a")
        root.info("worker.paused")
        child.info("worker.resumed")

        records = [_dump(record) for record in sink.records]
        assert "tenantId" not in records[0], "the parent must not gain the child's context"
        assert records[1]["tenantId"] == "tenant-a"

    def test_a_child_inherits_the_parent_context(self) -> None:
        """Binding a child merges over the parent's context instead of replacing it."""
        child_sink = MemorySink()
        bound = get_logger(
            sink=child_sink, level="info", context={**CONTEXT, "tenantId": "tenant-1"}
        )

        merged = bound.bind(eventId="event-1")
        merged.info("pipeline.item.claimed", kind="event_image", itemId="item-1")

        fields = _dump(_single(child_sink))
        assert fields["tenantId"] == "tenant-1"
        assert fields["eventId"] == "event-1"

    def test_bind_returns_a_new_logger_instance(self) -> None:
        """A binding is a new logger; mutating a shared one would race."""
        root, _ = _memory_logger()

        assert root.bind(tenantId="tenant-1") is not root


class TestErrField:
    """U12 — ``err`` is an object, and its stack appears only at ``error`` and above."""

    def test_err_carries_type_code_and_message(self) -> None:
        """A domain exception becomes ``{type, code, message}``."""
        logger, sink = _memory_logger()

        logger.error(
            "report.rejected",
            err=RejectedReportError("the report route refused the outcome"),
        )

        err = cast("Mapping[str, object]", _dump(_single(sink))["err"])
        assert err["type"] == "RejectedReportError"
        assert err["code"] == "report.rejected"
        assert err["message"] == "the report route refused the outcome"

    def test_err_accepts_a_mapping_and_keeps_its_fields(self) -> None:
        """An already-serialised error passes through with the same four keys."""
        logger, sink = _memory_logger()

        logger.log(
            "warn",
            "contract.unknown_enum",
            err={"type": "UnknownEnum", "code": "contract.unknown_enum", "message": "kind='party'"},
        )

        err = cast("Mapping[str, object]", _dump(_single(sink))["err"])
        assert err["type"] == "UnknownEnum"
        assert err["code"] == "contract.unknown_enum"
        assert err["message"] == "kind='party'"

    @pytest.mark.parametrize("level", ["warn", "info", "debug", "trace"])
    def test_err_has_no_stack_below_error(self, level: str) -> None:
        """A stack below ``error`` is noise and is not written (§6.3)."""
        logger, sink = _memory_logger(level="trace")

        _helper(logger, level)("queue.ship_failed", err=RuntimeError("boom"))

        err = cast("Mapping[str, object]", _dump(_single(sink))["err"])
        assert "stack" not in err, f"level {level} must not carry a stack, got {err!r}"

    @pytest.mark.parametrize("level", ["error", "fatal"])
    def test_err_has_a_stack_at_error_and_fatal(self, level: str) -> None:
        """At ``error`` and ``fatal`` the stack is the diagnosable part."""
        logger, sink = _memory_logger(level="trace")

        _helper(logger, level)("pipeline.item.failed", err=RuntimeError("boom"))

        err = cast("Mapping[str, object]", _dump(_single(sink))["err"])
        assert "RuntimeError: boom" in str(err.get("stack")), (
            f"the stack must name the failure, got {err.get('stack')!r}"
        )


class TestSinks:
    """U11 — memory, null and stdout behind one port surface, chosen by ``LOG_SINK``."""

    def test_the_memory_sink_records_every_record_verbatim(self) -> None:
        """The test sink keeps the fields the caller supplied, in order."""
        logger, sink = _memory_logger()

        logger.info("pipeline.item.claimed", durationMs=5)
        logger.log("warn", "pipeline.lease_lost", attempt=3)

        records = [_dump(record) for record in sink.records]
        assert [record["event"] for record in records] == [
            "pipeline.item.claimed",
            "pipeline.lease_lost",
        ]
        assert records[0]["durationMs"] == 5
        assert records[1]["attempt"] == 3
        assert records[0]["level"] == "info"
        assert records[1]["level"] == "warn"

    def test_a_record_is_frozen_so_a_sink_cannot_mutate_it(self) -> None:
        """A sink that rewrites a record is a bug the model refuses."""
        logger, sink = _memory_logger()
        logger.info("worker.paused")
        record = _single(sink)
        attribute = "level"

        with pytest.raises(ValidationError):
            setattr(record, attribute, "fatal")

    def test_the_memory_sink_is_selected_by_log_sink_memory(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``LOG_SINK=memory`` is the test sink and writes nothing to stdout."""
        monkeypatch.setenv("LOG_SINK", "memory")
        monkeypatch.setenv("LOG_LEVEL", "info")

        logger = get_logger(context=CONTEXT)
        sink = logger.sink
        assert isinstance(sink, MemorySink), (
            f"LOG_SINK=memory must select the memory sink, got {type(sink).__name__}"
        )
        logger.info("worker.paused")

        assert capsys.readouterr().out == "", "the memory sink must not tee to stdout"
        assert [record.event for record in sink.records] == ["worker.paused"]

    def test_the_null_sink_is_selected_by_log_sink_null(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``LOG_SINK=null`` exists for benchmarks and writes nothing anywhere."""
        monkeypatch.setenv("LOG_SINK", "null")

        logger = get_logger(context=CONTEXT)
        assert isinstance(logger.sink, NullSink), (
            f"LOG_SINK=null must select the null sink, got {type(logger.sink).__name__}"
        )
        logger.info("worker.paused")

        assert capsys.readouterr().out == "", "the null sink must write nothing"

    def test_the_stdout_sink_is_the_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unset ``LOG_SINK`` selects the twelve-factor stream (§6.1)."""
        monkeypatch.delenv("LOG_SINK", raising=False)
        monkeypatch.delenv("LOG_LEVEL", raising=False)

        logger = get_logger(context=CONTEXT)

        assert isinstance(logger.sink, StdoutSink), (
            f"stdout must be the default sink, got {type(logger.sink).__name__}"
        )

    def test_log_level_selects_the_threshold_when_none_is_given(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``LOG_LEVEL=trace`` is what an operator sets to see trace lines."""
        monkeypatch.setenv("LOG_SINK", "memory")
        monkeypatch.setenv("LOG_LEVEL", "trace")

        logger = get_logger(context=CONTEXT)
        logger.trace("pipeline.face.extracted")

        sink = logger.sink
        assert isinstance(sink, MemorySink)
        assert len(sink.records) == 1, "LOG_LEVEL=trace must let the trace helper through"

    @pytest.mark.parametrize("sink_name", ["memory", "null"])
    def test_the_test_sinks_satisfy_the_same_port_surface(
        self, monkeypatch: pytest.MonkeyPatch, sink_name: str
    ) -> None:
        """Swapping the sink changes no call site (conventions §6.1)."""
        monkeypatch.setenv("LOG_SINK", sink_name)
        logger = get_logger(context=CONTEXT)

        members = (
            "log",
            "fatal",
            "error",
            "warn",
            "info",
            "debug",
            "trace",
            "bind",
            "flush",
            "close",
        )
        missing = [name for name in members if not callable(getattr(logger, name, None))]

        assert missing == [], f"the {sink_name} sink logger is missing {missing}"
        logger.info("worker.paused")
        logger.bind(tenantId="tenant-1").flush()
        logger.close()
