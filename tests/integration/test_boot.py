"""I1-I2 - the fail-fast boot path of the worker entry point (OP-154).

Contract: docs/CONVENTIONS.md §6 (one JSON object per line to stdout; ``fatal``
when the process cannot continue and ``info`` for a lifecycle fact), §7
(configuration is validated before the first claim, and a misconfigured worker
dies loudly at boot) and §9 (no secret in a log line).

Both specs drive the real entry point — ``python -m openpic_worker`` — as a
subprocess with a fully controlled environment. Every endpoint it is given points
at a loopback listener this test owns, so "opened no connection" is measured
rather than assumed: the listener's backlog records every connection attempt.
No container, daemon or network is involved, so the layer stays hermetic even
though it exercises the process boundary.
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

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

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
#: order. The API port is the only one the heartbeat may use.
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
    repo_root: Path, worker_environment: dict[str, str]
) -> None:
    """A valid environment boots to one boot record naming the resolved providers.

    The boot record is the first line of the log stream: it names the five
    selectors and their values, never an endpoint or a credential. The only
    endpoint allowed to see a connection is the internal API, because the
    heartbeat is the one outbound call the boot may start.

    The total number of info lines is deliberately not capped: conventions §6.2
    requires one info line per lifecycle fact (``heartbeat started``, ``shutdown
    drained``, one per item completion), so a later claim-loop line must not
    redden this boot pin — only the first record is held to the boot contract.
    """
    with _listening_sockets(ENDPOINT_COUNT) as listeners:
        environment = _loopback_environment(worker_environment, _ports(listeners))

        code, stdout, stderr = _run_entry_point(repo_root, environment)

        accepted = [_accepted_connections(listener) for listener in listeners]

    records = _json_records(stdout)
    endpoints = (
        environment["MONGODB_URI"],
        environment["QUEUE_URL"],
        environment["STORAGE_ENDPOINT"],
        environment["INTERNAL_API_BASE_URL"],
    )

    assert code == 0, (
        "a valid configuration must start and exit cleanly (0), including on "
        f"SIGTERM; got {code}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
    assert records, (
        "a valid configuration must log its boot record before it does anything "
        f"else, got no JSON line\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
    boot_record = records[0]
    boot_line = json.dumps(boot_record)
    missing_names = [name for name in PROVIDER_ENVIRONMENT_NAMES if name not in boot_line]
    missing_values = [
        environment[name]
        for name in PROVIDER_ENVIRONMENT_NAMES
        if environment[name] not in boot_line
    ]

    assert boot_record.get("level") == "info", (
        f"the first record must be the boot record at level=info, got {boot_record!r}"
    )
    assert missing_names == [], (
        f"the boot record must name every resolved provider key, missing {missing_names}"
    )
    assert missing_values == [], (
        f"the boot record must carry every resolved provider value, missing {missing_values}"
    )
    assert [record for record in records if record.get("level") in {"error", "fatal"}] == [], (
        f"a valid configuration must log no error, got {records}"
    )
    assert [endpoint for endpoint in endpoints if endpoint in boot_line] == [], (
        f"the boot record must never render an endpoint, got {boot_line!r}"
    )
    assert _leaked_secrets(environment, f"{stdout}{stderr}") == [], (
        f"the boot must never render a secret value; got {stdout!r}{stderr!r}"
    )
    assert accepted[MONGO_PORT_INDEX] == 0, "the boot must not open a Mongo connection"
    assert accepted[QUEUE_PORT_INDEX] == 0, "the boot must not poll the queue"
    assert accepted[STORAGE_PORT_INDEX] == 0, "the boot must not open a storage connection"
