"""The heartbeat service under test, wired the way the boot wires it (contract §10.3.2).

Contract: `docs/API Contract.md` §10.3.2 — the heartbeat request is a strict
snapshot of the worker's own state and the answer is the worker's **config
channel** (``activeSpaceKey``, ``leaseMinutes``, ``maxAttempts``,
``pauseRequested``) — and `docs/CONVENTIONS.md` §3 (a unit spec substitutes an
in-memory fake or ``respx``, never the network), §6.1 (application code logs
through the ``Logger`` port only), §6.4 (the event names) and §7 (every backing
service sits behind a port, and every transport, clock and logger is injected).

Every builder takes its seams from the caller, so a spec hands in a scripted
control plane, a hand-driven clock, a probe queue and a recording sink. Nothing is
created at import time: a module-level client or channel would be exactly the
global the injection rule exists to forbid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from factories import build_heartbeat_response, build_model_keys
from fakes.clock import RecordingClock
from fakes.queue_probe import ProbeQueue
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.heartbeat import HeartbeatService
from openpic_worker.runtime.config_channel import ConfigChannel
from openpic_worker.runtime.metrics import WorkerMetrics

from fixtures.api_builders import internal_api
from fixtures.api_values import BASE_URL, FIXED_INSTANT, TRACE_ID, WORKER_ID

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fakes.gpu_probe import ProbeGpu
    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.contracts.heartbeat import HeartbeatResponse
    from openpic_worker.logging.port import LogRecord
    from openpic_worker.runtime.clock import Clock

__all__ = [
    "CAPACITY",
    "DETECTION_MODEL",
    "HEARTBEAT_URL",
    "IMAGE_QUEUE",
    "INITIAL_LEASE_MINUTES",
    "INITIAL_MAX_ATTEMPTS",
    "RECOGNITION_MODEL",
    "SELFIE_QUEUE",
    "SPACE_A",
    "SPACE_B",
    "VERSION",
    "HeartbeatHarness",
    "config_answer",
    "heartbeat_harness",
    "logged_text",
    "records_for",
]

#: The route the heartbeat travels (contract §10.3.2).
HEARTBEAT_URL = f"{BASE_URL}/internal/worker/heartbeat"

#: The two logical queues the worker observes (contract §10.4).
SELFIE_QUEUE = "q:selfie"
IMAGE_QUEUE = "q:image"

#: The deployment version the heartbeat reports.
VERSION = "1.4.2"

#: The two face-model keys a heartbeat reports (schema §18.2).
DETECTION_MODEL = "scrfd_10g_bnkps"
RECOGNITION_MODEL = "insightface-antelopev2-2026-03"

#: The space key the worker is configured with before a promotion.
SPACE_A = "space_detection_v1"

#: The space key a promotion moves the worker to.
SPACE_B = "space_recognition_v2"

#: The value the answer starts from; a spec changes one field at a time.
INITIAL_LEASE_MINUTES = 10

#: The attempt ceiling the answer starts from.
INITIAL_MAX_ATTEMPTS = 5

#: How many items the worker may hold in flight, as the scheduler counts them.
CAPACITY = 16


@dataclass(frozen=True)
class HeartbeatHarness:
    """Every seam of one heartbeat service, so a spec can assert from either end."""

    service: HeartbeatService
    channel: ConfigChannel
    metrics: WorkerMetrics
    client: InternalApiClient
    clock: Clock
    logger: Logger
    sink: MemorySink
    queue: ProbeQueue
    gpu: ProbeGpu | None


def config_answer(
    *,
    active_space_key: str = SPACE_A,
    lease_minutes: int = INITIAL_LEASE_MINUTES,
    max_attempts: int = INITIAL_MAX_ATTEMPTS,
    pause_requested: bool = False,
    **extras: object,
) -> dict[str, object]:
    """Return the wire body of one heartbeat answer, projected from the read model.

    Args:
        active_space_key: The space the answer promotes the worker to.
        lease_minutes: The lease length the answer sets.
        max_attempts: The attempt ceiling the answer sets.
        pause_requested: The operator's pause switch.
        **extras: Extra wire keys a spec needs to plant, e.g. a marker a lazy
            implementation would log.

    Returns:
        The validated answer's wire mapping, with the extras added unchanged.

    """
    response: HeartbeatResponse = build_heartbeat_response(
        acknowledged=True,
        active_space_key=active_space_key,
        lease_minutes=lease_minutes,
        max_attempts=max_attempts,
        pause_requested=pause_requested,
    )
    payload = cast("dict[str, object]", response.model_dump(mode="json", by_alias=True))
    payload.update(extras)
    return payload


def heartbeat_harness(
    *,
    clock: Clock | None = None,
    gpu: ProbeGpu | None = None,
    depths: Mapping[str, int] | None = None,
    failures: Mapping[str, Exception] | None = None,
    interval_seconds: int = 30,
) -> HeartbeatHarness:
    """Build one heartbeat service over hand-driven seams.

    Args:
        clock: The clock seam; a ``RecordingClock`` parked at the fixture instant.
        gpu: The compute-provider sampler; ``None`` is the no-device worker.
        depths: The depth each queue key answers; both keys default to zero.
        failures: The failure each queue key raises instead of a depth.
        interval_seconds: The cadence read from ``HEARTBEAT_SECONDS``.

    Returns:
        The service and every seam it was built from.

    """
    sink = MemorySink()
    logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    active_clock: Clock = clock if clock is not None else RecordingClock(FIXED_INSTANT)
    queue = ProbeQueue(
        depths=depths if depths is not None else {SELFIE_QUEUE: 0, IMAGE_QUEUE: 0},
        failures=failures,
    )
    client = internal_api(logger=logger, clock=active_clock)
    channel = ConfigChannel(logger=logger)
    metrics = WorkerMetrics(
        capacity=CAPACITY,
        queue=queue,
        clock=active_clock,
        logger=logger,
        gpu=gpu,
    )
    service = HeartbeatService(
        worker_id=WORKER_ID,
        version=VERSION,
        model_keys=build_model_keys(detection=DETECTION_MODEL, recognition=RECOGNITION_MODEL),
        client=client,
        channel=channel,
        metrics=metrics,
        logger=logger,
        clock=active_clock,
        interval_seconds=interval_seconds,
    )
    return HeartbeatHarness(
        service=service,
        channel=channel,
        metrics=metrics,
        client=client,
        clock=active_clock,
        logger=logger,
        sink=sink,
        queue=queue,
        gpu=gpu,
    )


def records_for(sink: MemorySink, event: str) -> list[LogRecord]:
    """Return the records emitted under one event name, in emission order.

    Args:
        sink: The recording sink the port wrote to.
        event: The dotted event name to select.

    Returns:
        The matching records; an absent event is an empty list.

    """
    return [record for record in sink.records if record.event == event]


def logged_text(sink: MemorySink) -> str:
    """Return every recorded line as one searchable text.

    Args:
        sink: The recording sink the port wrote to.

    Returns:
        The JSON of every record, so a spec can assert a value is absent.

    """
    return json.dumps([record.model_dump(mode="json") for record in sink.records], default=str)
