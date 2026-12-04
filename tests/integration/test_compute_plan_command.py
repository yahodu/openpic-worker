"""I1 — ``python -m openpic_worker --plan`` prints the resolved plan and exits.

Contract: `docs/CONVENTIONS.md` §7 (configuration is validated before anything else,
and a provider is a configuration value) and §6 (`info` is a lifecycle fact; a
command's own stdout is its output, not a log stream).

The spec drives the real entry point as a subprocess with a complete environment and
four loopback listeners, so "no network call" is measured rather than assumed: the
listeners' backlogs record every connection attempt. No provider credential is set —
that is the point of a plan that is pure configuration, so the run must succeed on a
machine with no Modal account at all.

The plan is printed as one JSON object on one line: a caller (CI, a runbook, the
GREEN card's smoke check) parses it with the model and needs no second source.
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
from openpic_worker.ports.compute import ComputePlan

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

pytestmark = pytest.mark.integration

#: The credentials that must never be echoed, in any spelling (conventions §6.5).
SECRET_ENVIRONMENT_NAMES = (
    "MONGODB_URI",
    "QUEUE_TOKEN",
    "STORAGE_ACCESS_KEY_ID",
    "STORAGE_SECRET_ACCESS_KEY",
    "LOG_SINK_TOKEN",
    "INTERNAL_API_SECRET",
    "COMPUTE_TOKEN",
)

#: The provider credential I1 proves unnecessary: the command runs without it.
PROVIDER_CREDENTIAL_NAME = "COMPUTE_TOKEN"

#: The four endpoints the worker is configured with: mongo, queue, storage, API.
ENDPOINT_COUNT = 4

#: A plan command that has not exited by this deadline is not a plan command.
PLAN_TIMEOUT_SECONDS = 30

#: The provider the spec resolves, chosen because it is the one that would need a
#: credential if the plan were not pure configuration.
MODAL = "modal"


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


def _accepted_connections(listener: socket.socket) -> int:
    """Return how many connections the listener queued, and drain them.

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


def _plan_environment(base: dict[str, str], listeners: list[socket.socket]) -> dict[str, str]:
    """Point every configured endpoint at a loopback listener.

    Args:
        base: The shared valid environment.
        listeners: The four listeners, in mongo/queue/storage/API order.

    Returns:
        A complete environment for ``python -m openpic_worker --plan``.

    """
    mongo_port = int(listeners[0].getsockname()[1])
    queue_port = int(listeners[1].getsockname()[1])
    storage_port = int(listeners[2].getsockname()[1])
    api_port = int(listeners[3].getsockname()[1])
    environment = dict(base)
    environment["MONGODB_URI"] = (
        f"mongodb://127.0.0.1:{mongo_port}/openpic?replicaSet=rs0&directConnection=true"
    )
    environment["QUEUE_URL"] = f"http://127.0.0.1:{queue_port}"
    environment["STORAGE_ENDPOINT"] = f"http://127.0.0.1:{storage_port}"
    environment["STORAGE_ALLOWED_HOSTS"] = "127.0.0.1"
    environment["INTERNAL_API_BASE_URL"] = f"http://127.0.0.1:{api_port}"
    environment["COMPUTE_PROVIDER"] = MODAL
    # The point of a pure plan: the command resolves with no provider credential.
    environment.pop(PROVIDER_CREDENTIAL_NAME, None)
    environment["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
    return environment


def _run_plan(repo_root: Path, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the plan subcommand to completion with a controlled environment.

    Args:
        repo_root: Repository root, used as the working directory.
        environment: The complete environment for the process.

    Returns:
        The completed subprocess.

    """
    return subprocess.run(
        [sys.executable, "-m", "openpic_worker", "--plan"],
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=PLAN_TIMEOUT_SECONDS,
        check=False,
    )


def _single_plan_document(result: subprocess.CompletedProcess[str]) -> Mapping[str, object]:
    """Parse the one JSON object the plan command must print.

    Args:
        result: The completed plan subprocess.

    Returns:
        The decoded plan document.

    Raises:
        AssertionError: When the command failed, printed more than one line, or the
            line is not a JSON object.

    """
    assert result.returncode == 0, (
        "the plan command must resolve with no provider credential and no account; "
        f"exit={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    lines = [line for line in result.stdout.splitlines() if line.strip()]

    assert len(lines) == 1, (
        "the plan command prints exactly one JSON object and no log line, got "
        f"{lines!r}\nSTDERR:\n{result.stderr}"
    )
    document = json.loads(lines[0])

    assert isinstance(document, Mapping), f"the plan must be a JSON object, got {lines[0]!r}"
    return cast("Mapping[str, object]", document)


def test_the_plan_command_prints_the_resolved_plan_without_a_credential(
    repo_root: Path, worker_environment: dict[str, str]
) -> None:
    """The resolved plan is one JSON object that validates against the model."""
    with _listening_sockets(ENDPOINT_COUNT) as listeners:
        environment = _plan_environment(worker_environment, listeners)

        assert PROVIDER_CREDENTIAL_NAME not in environment, (
            "I1's premise: the plan command runs with no provider credential at all"
        )

        result = _run_plan(repo_root, environment)

        accepted = [_accepted_connections(listener) for listener in listeners]

    document = _single_plan_document(result)
    plan = ComputePlan.model_validate(document)
    rendered = json.dumps(document)

    assert plan.provider == MODAL, f"the plan must resolve the configured provider, got {plan!r}"
    assert plan.model_dump(mode="json") == dict(document), (
        "the printed document must be the model's own serialisation"
    )
    leaked = [
        name
        for name in SECRET_ENVIRONMENT_NAMES
        if name in environment and environment[name] in rendered
    ]
    assert leaked == [], (
        f"the plan must render no credential, got the values of {leaked}: {rendered!r}"
    )
    assert accepted == [0] * ENDPOINT_COUNT, (
        "resolving a plan must not open a connection to any configured endpoint: "
        f"attempts per endpoint={accepted}"
    )
