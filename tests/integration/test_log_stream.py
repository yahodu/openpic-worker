"""I1-I2 — the stdout stream: one parseable record per line, one per item.

Contract: `docs/CONVENTIONS.md` §6.1 (stdout is the twelve-factor stream and
always carries the local line), §6.2 (one ``info`` line per item completion,
per-stage timings at ``debug``), §6.3 (``event`` and ``traceId`` on every line)
and §7 (the process exits 0 for a valid environment).

I1 drives the real entry point — ``python -m openpic_worker`` — as a subprocess
with a fully controlled environment: the log stream is a process boundary, so it
is measured there. A valid environment now runs the claim loop (OP-180), so the
spec waits for ``worker.boot.ready`` and then sends ``SIGTERM``: the stream it
parses is the one a booted, draining worker wrote, and its exit code is the one
the drain resolved. I2 drives the port over a memory-free stdout sink in-process
with a 500-item workload, because it measures the stream a batch produces, not
the process.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from fixtures.entry_point import booted_environment, run_booted_entry_point
from openpic_worker.logging.get_logger import get_logger
from openpic_worker.logging.stdout_sink import StdoutSink

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from pathlib import Path

    from openpic_worker.logging.port import Logger
    from pymongo.database import Database

pytestmark = pytest.mark.integration

#: The six accepted levels, so a line that claims a seventh fails I1.
LEVELS = frozenset({"fatal", "error", "warn", "info", "debug", "trace"})

#: RFC 3339, UTC, three fractional digits and a Zulu offset (conventions §6.3).
TS_PATTERN = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z\Z")

#: Four endpoints, four listeners: mongo, queue, storage, internal API, in that
#: order. A listener records any connection attempt, so "connected" is measured.
ENDPOINT_COUNT = 4

#: A boot that has not stopped by this deadline never reached its first line.
BOOT_TIMEOUT_SECONDS = 15

#: The batch size conventions §6.2 names: 500 items must not become 5,000 lines.
ITEM_COUNT = 500

#: The stages one item passes through, each with its own timing at debug.
STAGES = ("download", "thumbnail", "upload")

TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"
CONTEXT: dict[str, str] = {"traceId": TRACE_ID, "workerId": WORKER_ID}


@contextlib.contextmanager
def _listening_sockets(count: int) -> Generator[list[socket.socket]]:
    """Open ``count`` loopback TCP listeners that record connection attempts.

    Args:
        count: Number of sockets to open.

    Yields:
        The listening sockets, all bound to ``127.0.0.1`` on a free port.

    """
    listeners: list[socket.socket] = []
    try:
        for _ in range(count):
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen(8)
            listeners.append(listener)
        yield listeners
    finally:
        for listener in listeners:
            listener.close()


def _loopback_environment(base: dict[str, str], listeners: list[socket.socket]) -> dict[str, str]:
    """Return the fixture environment with every endpoint on a loopback listener.

    Args:
        base: The valid environment from the shared fixture.
        listeners: The listening sockets, mongo/queue/storage/API in order.

    Returns:
        A complete environment for ``python -m openpic_worker``.

    """
    ports = [int(listener.getsockname()[1]) for listener in listeners]
    environment = dict(base)
    environment["MONGODB_URI"] = (
        f"mongodb://127.0.0.1:{ports[0]}/openpic?replicaSet=rs0&directConnection=true"
    )
    environment["QUEUE_URL"] = f"http://127.0.0.1:{ports[1]}"
    environment["STORAGE_ENDPOINT"] = f"http://127.0.0.1:{ports[2]}"
    environment["STORAGE_ALLOWED_HOSTS"] = "127.0.0.1"
    environment["INTERNAL_API_BASE_URL"] = f"http://127.0.0.1:{ports[3]}"
    environment["LOG_SINK"] = "stdout"
    environment["LOG_LEVEL"] = "info"
    environment["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
    return environment


def _run_entry_point(repo_root: Path, environment: dict[str, str]) -> tuple[int, str, str]:
    """Run ``python -m openpic_worker`` to completion with a controlled environment.

    Args:
        repo_root: Repository root, used as the working directory.
        environment: The complete environment for the process.

    Returns:
        The exit code, stdout and stderr, decoded as text.

    """
    completed = subprocess.run(
        [sys.executable, "-m", "openpic_worker"],
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=BOOT_TIMEOUT_SECONDS,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def _records(stream: str) -> list[Mapping[str, object]]:
    """Parse a captured stdout stream as the one-JSON-object-per-line log.

    Args:
        stream: Captured stdout.

    Returns:
        One mapping per non-empty line of the stream.

    """
    records: list[Mapping[str, object]] = []
    for line in stream.splitlines():
        if not line.strip():
            continue
        document = json.loads(line)
        assert isinstance(document, dict), f"a log line must be a JSON object, got {line!r}"
        records.append(document)
    return records


def _index_by_item(records: list[Mapping[str, object]]) -> dict[str, Mapping[str, object]]:
    """Return the completion line of each item, failing on a duplicate.

    Args:
        records: The parsed stream.

    Returns:
        One record per ``itemId``.

    """
    completions: dict[str, Mapping[str, object]] = {}
    for record in records:
        item = str(record["itemId"])
        assert item not in completions, (
            f"item {item!r} logged more than one completion line: {records!r}"
        )
        completions[item] = record
    return completions


def _bound_logger(level: str) -> Logger:
    """Build a stdout logger scoped to one event, the way a work item is bound.

    Args:
        level: The threshold to configure.

    Returns:
        The logger the pipeline will hold.

    """
    return get_logger(
        sink=StdoutSink(),
        level=level,
        context={**CONTEXT, "tenantId": "tenant-1", "eventId": "event-1"},
    )


def test_the_entry_point_writes_one_parseable_record_per_line(
    repo_root: Path,
    worker_environment: dict[str, str],
    credentials: dict[str, str],
    mongo_database: Database[dict[str, object]],
    tmp_path: Path,
) -> None:
    """Every line of a booted, drained run parses and carries event and traceId.

    The run is a booted worker, not a validated environment: it reads its
    registry from the real stack, writes its ready line and runs until
    ``SIGTERM``, so the stream measured here is every line the process wrote —
    the model-load line, the ready line, the drain, and any line the loop wrote
    between the signal's record and the drain.
    """
    environment = booted_environment(
        worker_environment,
        credentials=credentials,
        database=mongo_database,
        spool_dir=tmp_path / "spool",
        cache_dir=tmp_path / "model-cache",
    )

    run = run_booted_entry_point(repo_root, environment)

    records = list(run.records)
    stdout = run.stdout
    before = datetime.now(UTC) - timedelta(seconds=BOOT_TIMEOUT_SECONDS)
    after = datetime.now(UTC) + timedelta(seconds=1)

    assert run.exit_code == 0, (
        "a valid environment must boot, drain on SIGTERM and exit 0, got "
        f"{run.exit_code}\nSTDOUT:\n{stdout}\nSTDERR:\n{run.stderr}"
    )
    assert records, f"the worker must write its stream to stdout, got {stdout!r}"
    assert len(records) == len([line for line in stdout.splitlines() if line.strip()]), (
        f"every non-empty line must be one record, got {stdout!r}"
    )
    missing = [index for index, record in enumerate(records) if not record.get("event")]
    assert missing == [], f"every line must name its event (conventions §6.3), gaps {missing}"

    trace_ids = {record.get("traceId") for record in records}
    assert len(trace_ids) == 1 and None not in trace_ids, (
        f"every line must carry one non-empty traceId, got {trace_ids!r}"
    )
    assert {record.get("workerId") for record in records} == {environment["WORKER_ID"]}, (
        f"every line must name this worker, got {records!r}"
    )
    assert {record.get("level") for record in records} <= LEVELS, (
        f"a line carries a level outside the six of §6.2: {records!r}"
    )
    for record in records:
        ts = str(record.get("ts"))
        assert TS_PATTERN.fullmatch(ts) is not None, (
            f"ts must be RFC 3339 UTC with milliseconds and Z, got {ts!r}"
        )
        assert before.strftime("%Y-%m-%dT%H:%M") <= ts[:16] <= after.strftime("%Y-%m-%dT%H:%M"), (
            f"ts must be the moment of the line, got {ts!r}"
        )

    assert "Traceback" not in run.stderr, f"a valid boot must not raise, got {run.stderr!r}"


def test_the_entry_point_writes_one_fatal_record_on_an_invalid_environment(
    repo_root: Path, worker_environment: dict[str, str]
) -> None:
    """The fatal line is a record too: it carries its event and its traceId."""
    with _listening_sockets(ENDPOINT_COUNT) as listeners:
        environment = _loopback_environment(worker_environment, listeners)
        environment["MAX_CONCURRENCY"] = "0"

        code, stdout, stderr = _run_entry_point(repo_root, environment)

    records = _records(stdout)

    assert code == 2, f"an invalid environment must exit 2, got {code}\nSTDERR:\n{stderr}"
    assert len(records) == 1, f"the boot must write exactly one fatal line, got {records!r}"
    record = records[0]
    assert record.get("level") == "fatal", f"the one line must be fatal, got {record!r}"
    assert record.get("event"), f"the fatal line must name its event, got {record!r}"
    assert record.get("traceId"), f"the fatal line must carry a traceId, got {record!r}"
    assert TS_PATTERN.fullmatch(str(record.get("ts"))) is not None, (
        f"the fatal line must be stamped like every other line, got {record!r}"
    )


def test_the_entry_point_generates_a_worker_id_when_the_environment_omits_one(
    repo_root: Path,
    worker_environment: dict[str, str],
    credentials: dict[str, str],
    mongo_database: Database[dict[str, object]],
    tmp_path: Path,
) -> None:
    """An unset ``WORKER_ID`` is generated per process and never left empty (§6.3).

    ``.env.example`` documents the key as generated when unset, and the field
    dictionary makes ``workerId`` mandatory, so a boot that omits it must still
    name the process: one generated id, stable across every line of the run —
    including the lines a booted worker writes after its ready line.
    """
    environment = booted_environment(
        worker_environment,
        credentials=credentials,
        database=mongo_database,
        spool_dir=tmp_path / "spool",
        cache_dir=tmp_path / "model-cache",
    )
    del environment["WORKER_ID"]

    run = run_booted_entry_point(repo_root, environment)

    worker_ids = [record.get("workerId") for record in run.records]

    assert run.exit_code == 0, (
        f"WORKER_ID is optional and must not fail the boot, got {run.exit_code}\n"
        f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    )
    assert run.records, f"the worker must write its stream to stdout, got {run.stdout!r}"
    assert all(isinstance(worker_id, str) and worker_id for worker_id in worker_ids), (
        "a boot without WORKER_ID must generate one and stamp every line "
        f"(conventions §6.3), got {worker_ids!r}"
    )
    assert len(set(worker_ids)) == 1, (
        f"the generated workerId is stable for the whole process, got {worker_ids!r}"
    )


def test_the_boot_fatal_record_carries_a_generated_worker_id(
    repo_root: Path, worker_environment: dict[str, str]
) -> None:
    """A fatal boot with ``WORKER_ID`` unset still writes one record, under a generated id.

    The port refuses a line that has no ``workerId`` (§6.3), so a boot with the
    key absent must mint the id first: an invalid knob owes the operator the one
    fatal line, not silence.
    """
    with _listening_sockets(ENDPOINT_COUNT) as listeners:
        environment = _loopback_environment(worker_environment, listeners)
        del environment["WORKER_ID"]
        environment["MAX_CONCURRENCY"] = "0"

        code, stdout, stderr = _run_entry_point(repo_root, environment)

    records = _records(stdout)

    assert code == 2, (
        f"an invalid environment must exit 2, got {code}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
    assert len(records) == 1, (
        f"the boot must write exactly one fatal line, got {records!r}\nSTDERR:\n{stderr}"
    )
    record = records[0]
    assert record.get("level") == "fatal", f"the one line must be fatal, got {record!r}"
    assert "MAX_CONCURRENCY" in stdout, (
        f"the fatal line must name the offending key, got {stdout!r}"
    )
    worker_id = record.get("workerId")
    assert isinstance(worker_id, str) and worker_id, (
        "the fatal line must carry the workerId the process generated for itself "
        f"(conventions §6.3), got {record!r}"
    )


def test_a_500_item_batch_writes_exactly_one_info_line_per_item(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """At ``info`` a batch of 500 items is 500 lines, not 2,000 (conventions §6.2)."""
    logger = _bound_logger("info")
    inform = logger.info
    debug = logger.debug

    for index in range(ITEM_COUNT):
        item = f"item-{index:04d}"
        for stage in STAGES:
            debug("media.stage.done", itemId=item, stage=stage, durationMs=index + 1)
        inform("pipeline.image.done", itemId=item)

    records = _records(capsys.readouterr().out)
    completions = _index_by_item(records)

    assert len(records) == ITEM_COUNT, (
        f"a batch of 500 items must write one info line per completion, got {len(records)} lines"
    )
    assert len(completions) == ITEM_COUNT, (
        f"every item must have exactly one completion line, got {len(completions)}"
    )
    assert {record["level"] for record in records} == {"info"}, (
        f"per-stage lines must stay below info, got {records!r}"
    )
    assert {record["event"] for record in records} == {"pipeline.image.done"}, (
        f"the batch must log one event per completion, got {records!r}"
    )
    assert len({record["traceId"] for record in records}) == 1, (
        "every line of the batch belongs to the run's trace"
    )


def test_per_stage_timings_appear_at_debug_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``LOG_LEVEL=debug`` adds the per-stage timings and keeps the info line."""
    logger = _bound_logger("debug")
    inform = logger.info
    debug = logger.debug

    for index in range(ITEM_COUNT):
        item = f"item-{index:04d}"
        for stage in STAGES:
            debug("media.stage.done", itemId=item, stage=stage, durationMs=index + 1)
        inform("pipeline.image.done", itemId=item)

    records = _records(capsys.readouterr().out)
    stage_lines = [record for record in records if record.get("level") == "debug"]
    completions = [record for record in records if record.get("level") == "info"]

    assert len(stage_lines) == ITEM_COUNT * len(STAGES), (
        f"each stage must write one debug line, got {len(stage_lines)}"
    )
    assert len(completions) == ITEM_COUNT, (
        f"the completion line stays at info, got {len(completions)}"
    )
    assert {record["event"] for record in stage_lines} == {"media.stage.done"}
    assert all("durationMs" in record for record in stage_lines), (
        "a per-stage line must carry its timing"
    )
