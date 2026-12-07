"""I1-I2 - the fail-fast boot path of the worker entry point (OP-154).

Contract: docs/CONVENTIONS.md §6 (one JSON object per line to stdout; ``fatal``
when the process cannot continue and ``info`` for a lifecycle fact), §7
(configuration is validated before the first claim, and a misconfigured worker
dies loudly at boot) and §9 (no secret in a log line).

Both specs drive the real entry point — ``python -m openpic_worker`` — as a
subprocess with a fully controlled environment, and the two lanes differ in what
a boot of the shipped worker still needs. A *misconfigured* boot dies before any
client is built, so its spec owns four loopback listeners and measures that every
one of them recorded zero connection attempts. A *valid* boot now runs the claim
loop (OP-180): it reads ``platformSettings`` and the ``faceModels`` registry from
the real replica set, loads the model set and runs until ``SIGTERM``, so its spec
seeds those documents through the compose-backed fixtures and measures the ready
record plus the exit code instead of a connection count.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import pytest
from fixtures.entry_point import BOOT_READY_EVENT, booted_environment, run_booted_entry_point

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from pymongo.database import Database

pytestmark = pytest.mark.integration

#: The variables that must never be echoed, in any spelling (conventions §6.5).
SECRET_ENVIRONMENT_NAMES = (
    "MONGODB_URI",
    "QUEUE_TOKEN",
    "STORAGE_ACCESS_KEY_ID",
    "STORAGE_SECRET_ACCESS_KEY",
    "LOG_SINK_TOKEN",
    "INTERNAL_API_SECRET",
)

#: The five provider selectors the boot line must resolve (card I2).
PROVIDER_ENVIRONMENT_NAMES = (
    "LOG_SINK",
    "QUEUE_PROVIDER",
    "STORAGE_PROVIDER",
    "COMPUTE_PROVIDER",
    "INFERENCE_BACKEND",
)

#: Four endpoints, four listeners: mongo, queue, storage, internal API, in that
#: order. The misconfigured-boot spec measures that all four record zero
#: connection attempts; a valid boot instead reaches the real stack.
ENDPOINT_COUNT = 4
MONGO_PORT_INDEX = 0
QUEUE_PORT_INDEX = 1
STORAGE_PORT_INDEX = 2
API_PORT_INDEX = 3

#: A boot that has not stopped by this deadline is not the process this card
#: describes: it either never reaches its first log line or ignores the signal.
BOOT_TIMEOUT_SECONDS = 15


@contextlib.contextmanager
def _listening_sockets(count: int) -> Generator[list[socket.socket]]:
    """Open ``count`` loopback TCP listeners that record connection attempts.

    A refused connection would say only that nothing is listening; a listener
    whose backlog is never drained keeps the attempt visible after the process
    exits, which is what lets the spec count it.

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


def _ports(listeners: list[socket.socket]) -> tuple[int, int, int, int]:
    """Return the four listener ports in endpoint order.

    Args:
        listeners: The listening sockets from ``_listening_sockets``.

    Returns:
        The port numbers, mongo/queue/storage/API in that order.

    """
    return (
        int(listeners[MONGO_PORT_INDEX].getsockname()[1]),
        int(listeners[QUEUE_PORT_INDEX].getsockname()[1]),
        int(listeners[STORAGE_PORT_INDEX].getsockname()[1]),
        int(listeners[API_PORT_INDEX].getsockname()[1]),
    )


def _accepted_connections(listener: socket.socket) -> int:
    """Return how many connections the listener has queued, and drain them.

    Args:
        listener: One listening socket.

    Returns:
        The number of connection attempts since the socket was opened.

    """
    listener.setblocking(False)
    accepted = 0
    while True:
        try:
            connection, _ = listener.accept()
        except BlockingIOError:
            return accepted
        connection.close()
        accepted += 1


def _loopback_environment(base: dict[str, str], ports: tuple[int, int, int, int]) -> dict[str, str]:
    """Return the fixture environment with every endpoint on a loopback listener.

    Args:
        base: The valid environment from the shared fixture.
        ports: Listener ports in mongo/queue/storage/API order.

    Returns:
        A complete environment for ``python -m openpic_worker``.

    """
    mongo_port, queue_port, storage_port, api_port = ports
    environment = dict(base)
    environment["MONGODB_URI"] = (
        f"mongodb://127.0.0.1:{mongo_port}/openpic?replicaSet=rs0&directConnection=true"
    )
    environment["QUEUE_URL"] = f"http://127.0.0.1:{queue_port}"
    environment["STORAGE_ENDPOINT"] = f"http://127.0.0.1:{storage_port}"
    environment["STORAGE_ALLOWED_HOSTS"] = "127.0.0.1"
    environment["INTERNAL_API_BASE_URL"] = f"http://127.0.0.1:{api_port}"
    # The twelve-factor stream: the operator sees the boot line without a sink.
    environment["LOG_SINK"] = "stdout"
    environment["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
    return environment


def _run_entry_point(
    repo_root: Path, environment: dict[str, str], *, timeout: float = BOOT_TIMEOUT_SECONDS
) -> tuple[int, str, str]:
    """Run ``python -m openpic_worker`` to completion with a controlled environment.

    A worker that keeps running after its boot line is stopped with SIGTERM, so
    the spec also measures the disposability contract (conventions §7): the exit
    code must be 0, not a signal death and not a hang.

    Args:
        repo_root: Repository root, used as the working directory.
        environment: The complete environment for the process.
        timeout: Seconds to wait for an exit, before and after SIGTERM.

    Returns:
        The exit code, stdout and stderr, decoded as text.

    """
    process = subprocess.Popen(
        [sys.executable, "-m", "openpic_worker"],
        cwd=repo_root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
    code = process.returncode
    assert code is not None, "the entry point must have an exit code once it was reaped"
    return int(code), stdout, stderr


def _json_records(stream: str) -> list[Mapping[str, object]]:
    """Parse stdout as the one-JSON-object-per-line log stream (conventions §6.1).

    Args:
        stream: Captured stdout.

    Returns:
        One mapping per non-empty line.

    """
    records: list[Mapping[str, object]] = []
    for line in stream.splitlines():
        if not line.strip():
            continue
        document = json.loads(line)
        assert isinstance(document, Mapping), f"a log line must be a JSON object, got {line!r}"
        records.append(cast("Mapping[str, object]", document))
    return records


def _leaked_secrets(environment: Mapping[str, str], stream: str) -> list[str]:
    """Return the secret variable names whose value appears in a stream.

    Args:
        environment: The environment the process was given.
        stream: Captured stdout and/or stderr.

    Returns:
        The names of the leaked secrets.

    """
    return [
        name
        for name in SECRET_ENVIRONMENT_NAMES
        if name in environment and environment[name] in stream
    ]


def test_an_invalid_environment_exits_two_with_one_fatal_line(
    repo_root: Path, worker_environment: dict[str, str]
) -> None:
    """A bad value stops the process before any client opens, naming the keys.

    Two independent faults (a missing secret and an out-of-range knob) must both
    appear on the single fatal line: an operator should not have to fix
    configuration one key per restart.
    """
    with _listening_sockets(ENDPOINT_COUNT) as listeners:
        environment = _loopback_environment(worker_environment, _ports(listeners))
        environment["MAX_CONCURRENCY"] = "0"
        del environment["INTERNAL_API_SECRET"]

        code, stdout, stderr = _run_entry_point(repo_root, environment)

        accepted = [_accepted_connections(listener) for listener in listeners]

    records = _json_records(stdout)
    fatal = [record for record in records if record.get("level") == "fatal"]
    lines = [line for line in stdout.splitlines() if line.strip()]

    assert code == 2, (
        "an invalid configuration must exit with code 2 (card U2); "
        f"got {code}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
    assert len(lines) == 1, f"the boot must write exactly one fatal line, got {lines}"
    assert len(fatal) == 1, f"the one line must carry level=fatal, got {records}"
    assert "INTERNAL_API_SECRET" in stdout, (
        f"the fatal line must name the missing variable, got {stdout!r}"
    )
    assert "MAX_CONCURRENCY" in stdout, (
        f"the fatal line must name the out-of-range variable, got {stdout!r}"
    )
    assert [record for record in records if record.get("level") == "info"] == [], (
        "an invalid configuration must not log a lifecycle line as if the boot succeeded"
    )
    assert _leaked_secrets(environment, f"{stdout}{stderr}") == [], (
        f"the boot must never render a secret value; got {stdout!r}{stderr!r}"
    )
    assert accepted == [0] * ENDPOINT_COUNT, (
        "a misconfigured worker must claim nothing and open no client: "
        f"connection attempts per endpoint={accepted}"
    )


def test_a_valid_environment_logs_the_resolved_providers(
    repo_root: Path,
    worker_environment: dict[str, str],
    credentials: dict[str, str],
    mongo_database: Database[dict[str, object]],
    tmp_path: Path,
) -> None:
    """A valid environment boots to one ready record naming the resolved providers.

    A valid boot now runs the claim loop, so this spec starts the process, waits
    for ``worker.boot.ready`` and then sends ``SIGTERM``: the boot has to read the
    platform settings and the model registry from the real database before it may
    report itself ready, and a valid configuration must drain and exit 0 rather
    than hang. The record the process reports itself ready with is the one line
    held to the boot contract — it names the five selectors and their values, and
    never an endpoint or a credential.

    The ``inference.model_loaded`` line that precedes it is the other lifecycle
    fact conventions §6.2 requires, and the total number of info lines is
    deliberately not capped: one info line per lifecycle fact (a loaded model set,
    a heartbeat, one per item completion) must not redden this boot pin.
    """
    environment = booted_environment(
        worker_environment,
        credentials=credentials,
        database=mongo_database,
        spool_dir=tmp_path / "spool",
        cache_dir=tmp_path / "model-cache",
    )

    run = run_booted_entry_point(repo_root, environment)

    endpoints = (
        environment["MONGODB_URI"],
        environment["QUEUE_URL"],
        environment["STORAGE_ENDPOINT"],
        environment["INTERNAL_API_BASE_URL"],
    )
    ready = [record for record in run.records if record.get("event") == BOOT_READY_EVENT]

    assert run.exit_code == 0, (
        "a valid configuration must start and exit cleanly (0), including on "
        f"SIGTERM; got {run.exit_code}\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    )
    assert len(ready) == 1, (
        "a boot reports itself ready exactly once, after it read the platform "
        f"settings and loaded the model set; got {run.events()}\n"
        f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    )
    boot_record = ready[0]
    boot_line = json.dumps(boot_record)
    missing_names = [name for name in PROVIDER_ENVIRONMENT_NAMES if name not in boot_line]
    missing_values = [
        environment[name]
        for name in PROVIDER_ENVIRONMENT_NAMES
        if environment[name] not in boot_line
    ]

    assert boot_record.get("level") == "info", (
        f"the ready record must be at level=info, got {boot_record!r}"
    )
    assert missing_names == [], (
        f"the boot record must name every resolved provider key, missing {missing_names}"
    )
    assert missing_values == [], (
        f"the boot record must carry every resolved provider value, missing {missing_values}"
    )
    assert [record for record in run.records if record.get("level") in {"error", "fatal"}] == [], (
        f"a valid configuration must log no error, got {run.records}"
    )
    assert [endpoint for endpoint in endpoints if endpoint in boot_line] == [], (
        f"the boot record must never render an endpoint, got {boot_line!r}"
    )
    assert _leaked_secrets(environment, f"{run.stdout}{run.stderr}") == [], (
        f"the boot must never render a secret value; got {run.stdout!r}{run.stderr!r}"
    )
