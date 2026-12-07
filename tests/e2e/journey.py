"""One journey: seed, start the shipped worker, stop it, and freeze what it left.

Contract: `docs/CONVENTIONS.md` §3 (the e2e layer proves "enqueue → claim → process →
report → observable state" against the compose stack with the fake inference
backend), §6.1 (the structured stream is the process's stdout) and §7 (SIGTERM drains
and exits 0).

The module is deliberately mechanical. It owns the environment the worker is given,
the order of the journey's steps, and the snapshot every spec asserts on; it owns no
assertion, so a journey that did not happen is reported to the spec as an observation
rather than as a fixture error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import httpx
from bson import ObjectId
from fixtures.services import (
    ObjectStore as TruncatableStore,
)
from fixtures.services import (
    flush_queue,
    truncate_all,
    truncate_buckets,
)
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    EVENT_IMAGES,
    IMAGE_FACES,
    SELFIES,
)

from e2e.control_plane_stub import ControlPlaneStub, StubConfig
from e2e.seeding import SPACE_KEY, QueueShim, SeededJourney, seed_journey
from e2e.worker_process import WorkerProcess, decoded_records

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from fixtures.services import Identities
    from pymongo.database import Database

    from e2e.seeding import ObjectStore

__all__ = [
    "ARM_COMPLETION_EVENTS",
    "INCREMENTAL_DEADLINE_SECONDS",
    "INCREMENTAL_KIND",
    "ITEM_FAILED_EVENT",
    "JOURNEY_DEADLINE_SECONDS",
    "SHUTDOWN_DEADLINE_SECONDS",
    "TRACE_HEADER",
    "JourneyObservation",
    "Stack",
    "describe_leaks",
    "describe_traces",
    "journey_environment",
    "observe",
    "reset_stack",
    "run_journey",
    "start_stub",
]

#: The id the journey's worker reports and every report must carry.
WORKER_ID = "worker-e2e-journey"

#: The database the worker is scoped to.
MONGO_DATABASE = "openpic"

#: Every endpoint the stack publishes on loopback, in the spelling the child needs.
STACK_ENDPOINTS: dict[str, str] = {
    "mongo_uri": "mongodb://127.0.0.1:27017/openpic?replicaSet=rs0&directConnection=true",
    "queue_url": "http://127.0.0.1:8079",
    "storage_endpoint": "http://127.0.0.1:9000",
    "storage_region": "us-east-1",
    "storage_host": "127.0.0.1",
}

#: The one event per arm that says the item reached its verdict (conventions §6.4).
ARM_COMPLETION_EVENTS = frozenset(
    {
        "pipeline.image.done",
        "pipeline.selfie.done",
        "pipeline.selfie.refused",
        "pipeline.selfie.failed",
        "pipeline.match.done",
    }
)

#: The one ``error`` line the scheduler writes when an item's handler raised.
ITEM_FAILED_EVENT = "pipeline.item.failed"

#: The ``kind`` a ``match_incremental`` envelope and its log lines carry (contract
#: §10.4), spelled here rather than imported from ``QueueKind``: a contract import
#: would put this module's environment builder under the fixture-library rule of
#: `tests/unit/test_no_handwritten_fixtures.py`.
INCREMENTAL_KIND = "match_incremental"

#: How long the journey may take to reach its verdicts, in seconds.
JOURNEY_DEADLINE_SECONDS = 120.0

#: How long the incremental arm may take to reach its terminal line, in seconds.
#: It is a failure on a non-Atlas server, and it settles in under a second there.
INCREMENTAL_DEADLINE_SECONDS = 30.0

#: How long the drain may take after ``SIGTERM``; ``SHUTDOWN_GRACE_SECONDS`` is 10.
SHUTDOWN_DEADLINE_SECONDS = 45.0

#: A run of at least eight comma-separated floats: a vector's serialised shape.
_VECTOR_SHAPE = re.compile(r"(?:-?\d+\.\d{4,}\s*,\s*){7,}-?\d+\.\d{4,}")

#: The spellings a signed URL carries (conventions §9: one never travels).
_SIGNED_URL_MARKERS = (
    "x-amz-signature=",
    "x-amz-credential=",
    "x-amz-security-token=",
    "signature=",
    "sig=",
    "token=",
    "expires=",
)

#: The first line of a Python stack trace (conventions §6.5: error level only).
TRACE_HEADER = "Traceback (most recent call last)"

#: The levels at which a stack trace may appear (conventions §6.2).
_ERROR_LEVELS = frozenset({"error", "fatal"})


@dataclass(frozen=True)
class Stack:
    """The running stack's handles, and the one credential the run generates."""

    repo_root: Path
    database: Database[dict[str, object]]
    store: ObjectStore
    queue: QueueShim
    monkeypatch_root: Path


@dataclass(frozen=True)
class JourneyObservation:
    """Everything one journey left behind, frozen for the specs to assert on."""

    seeded: SeededJourney
    identities: Identities
    exit_code: int | None
    stdout: str
    stderr: str
    records: tuple[Mapping[str, object], ...]
    stub_paths: tuple[str, ...]
    report_items: tuple[tuple[str, Mapping[str, object]], ...]
    applied_by_kind: Mapping[str, int]
    applied_by_event: Mapping[str, int]
    derivatives: tuple[Mapping[str, object], ...]
    derivative_objects: tuple[str, ...]
    stub_rejected_bodies: int
    states: Mapping[str, str]
    face_counts: Mapping[str, int]
    face_keys: tuple[tuple[str, int], ...]
    profile: Mapping[str, object] | None
    queue_depths: Mapping[str, int]
    environment: Mapping[str, str]

    def events(self) -> tuple[str, ...]:
        """Return every ``event`` name the worker logged, in order."""
        return tuple(str(record.get("event")) for record in self.records)

    def record_by_event(self, name: str) -> Mapping[str, object] | None:
        """Return the first record carrying one event name.

        Args:
            name: The dotted event name to find.

        Returns:
            The record, or ``None`` when the journey never logged it.

        """
        for record in self.records:
            if record.get("event") == name:
                return record
        return None


def journey_environment(
    stack: Stack,
    *,
    stub_url: str,
    secret: str,
    spool_dir: Path,
    cache_dir: Path,
    credentials: Mapping[str, str],
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the complete environment the worker child is started with.

    Every endpoint is a loopback address the stack publishes, the inference backend
    is the fake one (conventions §3), and the control-plane secret is the value this
    run generated. Nothing is inherited from the host except the four names a child
    needs to start at all.

    Args:
        stack: The stack the child talks to.
        stub_url: The loopback base URL of the control-plane stub.
        secret: The ``INTERNAL_API_SECRET`` this run generated.
        spool_dir: The one directory the child may spool downloads into.
        cache_dir: The one directory the child may cache models in.
        credentials: The resolved compose credentials of the object store.
        overrides: Values to replace after the journey's own defaults.

    Returns:
        The child's environment, name for name.

    """
    environment: dict[str, str] = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(stack.monkeypatch_root),
        "LANG": "C.UTF-8",
        "APP_ENV": "development",
        "WORKER_ID": WORKER_ID,
        "MONGODB_URI": ("mongodb://127.0.0.1:27017/openpic?replicaSet=rs0&directConnection=true"),
        "MONGODB_DATABASE": MONGO_DATABASE,
        "QUEUE_PROVIDER": "upstash",
        "QUEUE_URL": stack.queue.url,
        "QUEUE_TOKEN": stack.queue.token,
        "QUEUE_TIMEOUT_MS": "10000",
        "STORAGE_PROVIDER": "s3",
        "STORAGE_ENDPOINT": "http://127.0.0.1:9000",
        "STORAGE_REGION": "us-east-1",
        "STORAGE_ACCESS_KEY_ID": credentials["MINIO_ROOT_USER"],
        "STORAGE_SECRET_ACCESS_KEY": credentials["MINIO_ROOT_PASSWORD"],
        "STORAGE_ALLOWED_HOSTS": "127.0.0.1",
        "STORAGE_TIMEOUT_MS": "30000",
        "INTERNAL_API_BASE_URL": stub_url,
        "INTERNAL_API_SECRET": secret,
        "INTERNAL_API_TIMEOUT_MS": "10000",
        "HEARTBEAT_SECONDS": "1",
        "MAX_CONCURRENCY": "4",
        "CLAIM_BATCH_MAX": "4",
        "IDLE_MAX_BACKOFF_MS": "100",
        "QUEUE_PAUSE_DEPTH": "10000",
        "SHUTDOWN_GRACE_SECONDS": "10",
        "SPOOL_DIR": str(spool_dir),
        "SPOOL_MAX_BYTES": str(1_048_576 * 32),
        "SPOOL_MAX_AGE_SECONDS": "60",
        "LOG_SINK": "stdout",
        "LOG_LEVEL": "info",
        "COMPUTE_PROVIDER": "local",
        "COMPUTE_GPU": "false",
        "COMPUTE_TOKEN": "assigned-in-env",
        "MODEL_CACHE_DIR": str(cache_dir),
        "INFERENCE_BACKEND": "fake",
        "INCREMENTAL_LOOKBACK_SECONDS": "300",
        "WATERMARK_MODE": "none",
        "RETRY_BASE_DELAY_MS": "50",
        "RETRY_JITTER_MS": "0",
    }
    environment.update(dict(overrides or {}))
    return environment


def run_journey(
    stack: Stack,
    *,
    credentials: Mapping[str, str],
    identities: Identities,
    secrets: tuple[str, ...],
    images: int = 1,
) -> JourneyObservation:
    """Seed one journey, run the shipped worker to its verdicts, then drain it.

    Args:
        stack: The stack the child talks to.
        credentials: The resolved compose credentials of the object store.
        identities: The tenant/event pair the journey's rows belong to.
        secrets: The secret values this run generated; the returned observation
            carries them back so the log scan can look for them.
        images: How many ``event_image`` items the journey seeds.

    Returns:
        The frozen observation, whatever happened: ``exit_code`` is ``None`` when the
        child had to be killed, and every snapshot field is read from the stack, so a
        journey that never started is visible as an empty observation.

    """
    stub = ControlPlaneStub(
        secret=secrets[0],
        database=stack.database,
        worker_id=WORKER_ID,
        config=StubConfig(active_space_key=SPACE_KEY, lease_minutes=10, max_attempts=5),
    )
    stub_url = stub.start()
    seeded = seed_journey(
        stack.database, stack.store, queue=stack.queue, identities=identities, images=images
    )
    environment = journey_environment(
        stack,
        stub_url=stub_url,
        secret=secrets[0],
        spool_dir=stack.monkeypatch_root / "spool",
        cache_dir=stack.monkeypatch_root / "model-cache",
        credentials=credentials,
    )
    process = WorkerProcess(repo_root=stack.repo_root, environment=environment)
    process.start()
    process.wait_for_records(
        _is_item_verdict,
        count=_expected_verdicts(images=images),
        deadline_seconds=JOURNEY_DEADLINE_SECONDS,
    )
    # The incremental arm's terminal line is waited for on its own budget: a
    # server without Atlas answers `$vectorSearch` with a refusal, so the arm
    # ends failed and never logs the completion the item verdicts are counted by.
    process.wait_for_records(
        _is_incremental_verdict,
        count=1,
        deadline_seconds=INCREMENTAL_DEADLINE_SECONDS,
    )
    exit_code = process.terminate(deadline_seconds=SHUTDOWN_DEADLINE_SECONDS)
    observation = observe(
        stack,
        seeded=seeded,
        identities=identities,
        process=process,
        stub=stub,
        environment=environment,
        exit_code=exit_code,
    )
    stub.stop()
    return observation


def start_stub(stack: Stack, *, secret: str) -> tuple[ControlPlaneStub, str]:
    """Start one control-plane stub and return it with its loopback URL.

    Args:
        stack: The stack the stub applies its reports to.
        secret: The shared secret this run generated.

    Returns:
        The started stub and the base URL the worker is pointed at.

    """
    stub = ControlPlaneStub(
        secret=secret,
        database=stack.database,
        worker_id=WORKER_ID,
        config=StubConfig(active_space_key=SPACE_KEY, lease_minutes=10, max_attempts=5),
    )
    return stub, stub.start()


def reset_stack(stack: Stack) -> None:
    """Empty the database, the two buckets and the queue between two runs.

    Args:
        stack: The stack to empty.

    """

    def send(command: list[str]) -> object:
        """POST one Redis command to the shim, as the queue reset requires.

        Args:
            command: The command array.

        Returns:
            The decoded answer.

        """
        answer = httpx.post(
            stack.queue.url,
            headers={"authorization": f"Bearer {stack.queue.token}"},
            json=command,
            timeout=10.0,
        )
        answer.raise_for_status()
        return answer.json()

    truncate_all(stack.database)
    truncate_buckets(cast("TruncatableStore", stack.store), ("originals", "thumbnails"))
    flush_queue(send)


def _expected_verdicts(*, images: int) -> int:
    """Return how many item verdicts one journey must reach.

    One verdict per ``event_image`` item and one for the selfie. The incremental
    arm is waited for separately: on a server that does not serve
    ``$vectorSearch`` its terminal line is a failure and not a completion, so
    counting it here would make the journey wait out its whole deadline.

    Args:
        images: How many ``event_image`` items were seeded.

    Returns:
        One verdict per image, plus the selfie's.

    """
    return images + 1


def _is_item_verdict(record: Mapping[str, object]) -> bool:
    """Return whether one log record is the verdict of a queue item.

    Args:
        record: One decoded stdout record.

    Returns:
        ``True`` for an ``event_image`` or ``selfie`` verdict line, and never for
        the incremental arm's, whose terminal line is counted separately.

    """
    return (
        str(record.get("event")) in ARM_COMPLETION_EVENTS
        and str(record.get("kind")) != INCREMENTAL_KIND
    )


def _is_incremental_verdict(record: Mapping[str, object]) -> bool:
    """Return whether one log record is the incremental arm's terminal line.

    The arm completes as ``pipeline.match.done`` on a server that answers
    ``$vectorSearch``, and it ends as ``pipeline.item.failed`` everywhere else,
    because the scheduler reports a handler that raised and the search is refused
    there (contract §10.3.3).

    Args:
        record: One decoded stdout record.

    Returns:
        ``True`` for either terminal line of the ``match_incremental`` kind.

    """
    if str(record.get("kind")) != INCREMENTAL_KIND:
        return False
    event = str(record.get("event"))
    return event in ARM_COMPLETION_EVENTS or event == ITEM_FAILED_EVENT


def observe(
    stack: Stack,
    *,
    seeded: SeededJourney,
    identities: Identities,
    process: WorkerProcess,
    stub: ControlPlaneStub,
    environment: Mapping[str, str],
    exit_code: int | None,
) -> JourneyObservation:
    """Read the whole observable state back into one frozen observation.

    Args:
        stack: The stack the journey ran against.
        seeded: What the journey seeded.
        identities: The tenant/event pair the rows belong to.
        process: The child that ran.
        stub: The control-plane stub that answered it.
        environment: The environment the child was given.
        exit_code: The exit code the child reported.

    Returns:
        The frozen observation.

    """
    ids = seeded.ids
    states: dict[str, str] = {}
    face_counts: dict[str, int] = {}
    row = stack.database[EVENT_IMAGES].find_one({"_id": ObjectId(ids.event_image)})
    if row is not None:
        states[ids.event_image] = _status(row)
        face_counts[ids.event_image] = int(str(row.get("faceCount", 0)))
    selfie = stack.database[SELFIES].find_one({"_id": ObjectId(ids.selfie)})
    if selfie is not None:
        states[ids.selfie] = _status(selfie)
    faces = list(stack.database[IMAGE_FACES].find({}))
    profile = stack.database[ATTENDEE_EVENT_PROFILES].find_one({"_id": ObjectId(ids.profile)})
    face_keys = tuple(
        (str(face.get("imageId")), int(str(face.get("faceIndex", 0)))) for face in faces
    )
    return JourneyObservation(
        seeded=seeded,
        identities=identities,
        exit_code=exit_code,
        stdout=process.stdout_text,
        stderr=process.stderr_text,
        records=decoded_records(process.lines),
        stub_paths=stub.paths,
        report_items=stub.report_items(),
        applied_by_kind=stub.applied_by_kind,
        applied_by_event=stub.applied_by_event,
        derivatives=stub.derivatives,
        derivative_objects=_bucket_keys(stack.store, "thumbnails"),
        stub_rejected_bodies=stub.rejected_bodies,
        states=states,
        face_counts=face_counts,
        face_keys=face_keys,
        profile=profile,
        queue_depths={
            "q:image": stack.queue.depth("q:image"),
            "q:selfie": stack.queue.depth("q:selfie"),
        },
        environment=environment,
    )


def _bucket_keys(store: ObjectStore, bucket: str) -> tuple[str, ...]:
    """Return every object key one bucket holds.

    Args:
        store: The object store client.
        bucket: The bucket to list.

    Returns:
        The keys, in the store's order.

    """
    answer = store.list_objects_v2(Bucket=bucket)
    contents = answer.get("Contents")
    if not isinstance(contents, list):
        return ()
    return tuple(str(cast("Mapping[str, object]", entry).get("Key", "")) for entry in contents)


def _status(row: Mapping[str, object]) -> str:
    """Return one row's durable job status (schema §18.2).

    Args:
        row: The stored document.

    Returns:
        ``processing.status``, or an empty string when the row carries none.

    """
    processing = row.get("processing")
    if not isinstance(processing, Mapping):
        return ""
    return str(processing.get("status", ""))


def describe_leaks(
    text: str,
    *,
    secrets: Sequence[str],
    object_keys: Sequence[str],
) -> tuple[str, ...]:
    """Return the redacted categories one captured stream carries.

    Conventions §6.5 and §9 make five values unloggable: a credential, an embedding,
    an object key, a signed URL and (below ``error``) a stack trace. This is the scan
    the journey's spec trusts, so it names the category it found and never echoes the
    value it found it in.

    Args:
        text: The captured stdout and stderr of the run.
        secrets: The credential values this run generated.
        object_keys: The object keys this run seeded.

    Returns:
        The categories found, deduplicated and in a fixed order: ``secret``,
        ``object_key``, ``vector``, ``signed_url``. Empty when the stream is clean.

    """
    lowered = text.lower()
    found: list[str] = []
    if any(value and value in text for value in secrets):
        found.append("secret")
    if any(key and key in text for key in object_keys):
        found.append("object_key")
    if _VECTOR_SHAPE.search(text):
        found.append("vector")
    if any(marker in lowered for marker in _SIGNED_URL_MARKERS):
        found.append("signed_url")
    return tuple(found)


def describe_traces(text: str) -> tuple[str, ...]:
    """Return ``stack_trace_below_error`` when a trace escapes a low-level record.

    A structured record is one JSON object per line (conventions §6.1), so a trace
    inside an ``error`` or ``fatal`` record travels as an escaped value of that one
    line. A traceback line that is not such a record is a trace below the level the
    contract allows.

    Args:
        text: The captured stdout and stderr of the run.

    Returns:
        ``("stack_trace_below_error",)`` when one was found, otherwise ``()``.

    """
    for line in text.splitlines():
        if TRACE_HEADER not in line:
            continue
        record = _decoded(line)
        if record is None or str(record.get("level", "")) not in _ERROR_LEVELS:
            return ("stack_trace_below_error",)
    return ()


def _decoded(line: str) -> Mapping[str, object] | None:
    """Return one line decoded as a structured record, or ``None``.

    Args:
        line: One captured output line.

    Returns:
        The decoded object, or ``None`` when the line is not a JSON object.

    """
    stripped = line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        decoded = json.loads(stripped)
    except ValueError:
        return None
    return cast("Mapping[str, object]", decoded) if isinstance(decoded, dict) else None
