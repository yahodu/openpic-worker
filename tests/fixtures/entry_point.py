"""Boot the shipped entry point against the real stack, then stop it with SIGTERM.

Contract: `docs/CONVENTIONS.md` §3 (the integration layer runs against the real
compose stack: a real ``mongod`` replica set, real Redis and a real object store),
§6.1 (stdout is one JSON object per line), §6.4 (``worker.boot.ready`` is the one
``info`` line a booted worker writes before its first claim) and §7 (SIGTERM stops
claiming, drains, flushes and exits 0).

Card OP-180 wired the claim loop into ``python -m openpic_worker``, so the entry
point no longer validates its environment and exits: it reads the
``platformSettings`` singleton, resolves and loads the model set from the
``faceModels`` registry, writes its ready line and runs until a shutdown signal.
A boot pin therefore needs three things beside its environment — the two registry
documents the boot reads, a control-plane endpoint, and a signal — and this module
owns the first two plus the run itself.

The process is started and stopped by :class:`e2e.worker_process.WorkerProcess`,
the one driver that reads the structured stream as it arrives and sends the real
``SIGTERM`` to the real handler: a fixed delay would neither prove that the boot
reached its ready line nor that the drain finished.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING

from bson import ObjectId
from e2e.worker_process import WorkerProcess, decoded_records
from factories import mongo as documents
from openpic_worker.repositories.collections import FACE_MODELS, PLATFORM_SETTINGS

from fixtures.services import replica_set_uri

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from pymongo.database import Database

__all__ = [
    "BOOT_DEADLINE_SECONDS",
    "BOOT_READY_EVENT",
    "DRAINED_EVENT",
    "HEARTBEAT_OUTAGE_EVENT",
    "SHUTDOWN_DEADLINE_SECONDS",
    "BootedRun",
    "boot_environment",
    "booted_environment",
    "closed_loopback_url",
    "run_booted_entry_point",
    "seed_platform_registry",
]

#: The one line a booted worker writes before its first claim (conventions §6.4).
BOOT_READY_EVENT = "worker.boot.ready"

#: The one line the drain writes before the process exits 0 (conventions §6.4, §7).
DRAINED_EVENT = "worker.shutdown_drained"

#: The one ``warn`` the boot's only outbound call writes when it is refused. The
#: beat is posted by an auxiliary task, so a record of it proves the process is
#: inside its drain loop — and that the loop installed the signal handlers, which
#: ``serve`` does at the top of ``WorkerLifecycle.run`` *after* the ready line.
HEARTBEAT_OUTAGE_EVENT = "worker.heartbeat.failed"

#: How long the boot may take to reach its ready line from a cold child process.
BOOT_DEADLINE_SECONDS = 60.0

#: How long the drain may take after ``SIGTERM``; ``SHUTDOWN_GRACE_SECONDS`` is 25.
SHUTDOWN_DEADLINE_SECONDS = 45.0

#: The shim the Upstash-compatible queue of docker-compose.yml answers on.
QUEUE_REST_URL = "http://127.0.0.1:8079"

#: The S3-compatible store of docker-compose.yml, and its one region.
STORAGE_ENDPOINT = "http://127.0.0.1:9000"
STORAGE_REGION = "us-east-1"

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: The model key each swappable role is registered under. The fake backend adopts
#: whatever keys the registry holds, so the key only has to be one per role.
_ROLE_MODEL_KEYS: tuple[tuple[str, str], ...] = (
    ("detection", "antelopev2"),
    ("landmark2d", "landmark_2d_106"),
    ("attribute", "genderage"),
    ("recognition", "arcface_r100_512"),
)


@dataclass(frozen=True)
class BootedRun:
    """One booted child: how it exited, and the two streams it left behind."""

    exit_code: int | None
    records: tuple[Mapping[str, object], ...]
    stdout: str
    stderr: str

    def events(self) -> tuple[str, ...]:
        """Return every ``event`` name the child logged, in order."""
        return tuple(str(record.get("event")) for record in self.records)

    def record_by_event(self, name: str) -> Mapping[str, object] | None:
        """Return the first record carrying one event name, or ``None``.

        Args:
            name: The dotted event name to find.

        Returns:
            The record, or ``None`` when the run never logged it.

        """
        for record in self.records:
            if record.get("event") == name:
                return record
        return None


def seed_platform_registry(database: Database[dict[str, object]]) -> None:
    """Write the two documents the boot reads before it can report itself ready.

    The boot reads ``platformSettings.face.activeSpaceKey`` and then the four
    active ``faceModels`` rows of that space (schema §17.2, §20.4), so a database
    without them is a boot failure and not a boot pin. Every document is built by
    its ``tests/factories`` builder, so a seeded row cannot drift from the schema.

    Args:
        database: The pipeline database the child reads.

    """
    database[PLATFORM_SETTINGS].insert_one(documents.build_platform_settings_document())
    database[FACE_MODELS].insert_many(
        [
            documents.build_face_model_document(
                _id=ObjectId(documents.hex_id(f"boot-model-{role}")),
                role=role,
                modelKey=model_key,
            )
            for role, model_key in _ROLE_MODEL_KEYS
        ]
    )


def closed_loopback_url() -> str:
    """Return a loopback base URL on a port this call reserved and released.

    The boot's one outbound call is the heartbeat, which a boot pin does not want
    to answer: nothing listens on the returned port, so the beat is refused at
    once with the transport failure the client classifies as a ``warn``. Refusing
    is a fact, and a listener that never answered would instead leave the beat
    in flight until the signal cancelled it.

    Returns:
        A ``http://127.0.0.1:<port>`` base URL.

    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    return f"http://127.0.0.1:{port}"


def boot_environment(
    base: Mapping[str, str],
    *,
    credentials: Mapping[str, str],
    internal_api_url: str,
    spool_dir: Path,
    cache_dir: Path,
) -> dict[str, str]:
    """Return the complete environment a booted child is started with.

    Every service is the one the compose stack publishes on loopback, and the one
    control-plane endpoint is the refused port the caller named. The two knobs a
    boot pin must not inherit from the deployment defaults are replaced as well:
    the idle back-off, because a 60 s idle sleep would make the drain wait out its
    whole grace, and the watermark mode, because no test host carries an asset.

    Args:
        base: The suite's valid environment, one fresh copy per spec.
        credentials: The resolved compose credentials of the object store.
        internal_api_url: The loopback base URL the worker's one beat is sent to.
        spool_dir: The one directory the child may spool downloads into.
        cache_dir: The one directory the child may cache models in.

    Returns:
        The child's environment, name for name.

    """
    environment: dict[str, str] = dict(base)
    environment["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
    environment["MONGODB_URI"] = replica_set_uri()
    environment["MONGODB_DATABASE"] = MONGO_DATABASE
    environment["QUEUE_URL"] = QUEUE_REST_URL
    environment["QUEUE_TOKEN"] = credentials["UPSTASH_REDIS_REST_TOKEN"]
    environment["STORAGE_ENDPOINT"] = STORAGE_ENDPOINT
    environment["STORAGE_REGION"] = STORAGE_REGION
    environment["STORAGE_ACCESS_KEY_ID"] = credentials["MINIO_ROOT_USER"]
    environment["STORAGE_SECRET_ACCESS_KEY"] = credentials["MINIO_ROOT_PASSWORD"]
    environment["STORAGE_ALLOWED_HOSTS"] = "127.0.0.1"
    environment["INTERNAL_API_BASE_URL"] = internal_api_url
    environment["LOG_SINK"] = "stdout"
    environment["LOG_LEVEL"] = "info"
    environment["SPOOL_DIR"] = str(spool_dir)
    environment["MODEL_CACHE_DIR"] = str(cache_dir)
    environment["INFERENCE_BACKEND"] = "fake"
    environment["COMPUTE_PROVIDER"] = "local"
    environment["COMPUTE_GPU"] = "false"
    environment["WATERMARK_MODE"] = "none"
    environment["IDLE_MAX_BACKOFF_MS"] = "100"
    return environment


def booted_environment(
    base: Mapping[str, str],
    *,
    credentials: Mapping[str, str],
    database: Database[dict[str, object]],
    spool_dir: Path,
    cache_dir: Path,
) -> dict[str, str]:
    """Seed the registry documents a boot reads, and return its environment.

    Args:
        base: The suite's valid environment, one fresh copy per spec.
        credentials: The resolved compose credentials of the object store.
        database: The pipeline database the boot reads its registry from.
        spool_dir: The one directory the child may spool downloads into.
        cache_dir: The one directory the child may cache models in.

    Returns:
        The complete environment for ``python -m openpic_worker``.

    """
    seed_platform_registry(database)
    return boot_environment(
        base,
        credentials=credentials,
        internal_api_url=closed_loopback_url(),
        spool_dir=spool_dir,
        cache_dir=cache_dir,
    )


def run_booted_entry_point(
    repo_root: Path,
    environment: Mapping[str, str],
    *,
    deadline_seconds: float = BOOT_DEADLINE_SECONDS,
    shutdown_deadline_seconds: float = SHUTDOWN_DEADLINE_SECONDS,
) -> BootedRun:
    """Start the entry point, wait for its ready line, then stop it with ``SIGTERM``.

    The signal waits for two records, in order: the ready line the boot writes
    before its first claim, and the heartbeat outage the loop's first beat writes.
    The second wait is what makes the signal land on a process that owns its
    handlers: ``boot.ready`` is written just before the composition root enters
    ``WorkerLifecycle.run``, which installs them, so a signal sent the instant the
    ready record arrives would reach the process before the handler exists and
    kill it with ``SIGTERM``'s default disposition. The beat is posted from an
    auxiliary task of that loop, so its refusal is the earliest observable proof
    that the handlers are installed.

    A child that exits before its ready line is not signalled: its exit code is
    read as it stands, which is what makes "the boot died on a valid environment"
    a measured fact instead of a timeout.

    Args:
        repo_root: The checkout the child runs from.
        environment: The complete environment for the child.
        deadline_seconds: The budget for the ready line, and for the first beat.
        shutdown_deadline_seconds: The budget the drain is given after the signal.

    Returns:
        The exit code, the decoded records and the two captured streams.

    """
    process = WorkerProcess(repo_root=repo_root, environment=environment)
    process.start()
    try:
        process.wait_for_record(
            lambda record: record.get("event") == BOOT_READY_EVENT,
            deadline_seconds=deadline_seconds,
        )
        process.wait_for_record(
            lambda record: record.get("event") == HEARTBEAT_OUTAGE_EVENT,
            deadline_seconds=deadline_seconds,
        )
        exit_code = process.terminate(deadline_seconds=shutdown_deadline_seconds)
    finally:
        process.stop()
    return BootedRun(
        exit_code=exit_code,
        records=decoded_records(process.lines),
        stdout=process.stdout_text,
        stderr=process.stderr_text,
    )
