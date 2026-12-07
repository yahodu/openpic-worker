"""U1, U4, U5, U6, U7, U8, U9 and U10 — the heartbeat task and its degradation paths.

Contract: `docs/API Contract.md` §10.3.2 — the request body is a strict snapshot of
the worker's own state (``workerId``, ``version``, ``modelKeys``, ``inFlight``,
``capacity``, ``throughputPerMin``, ``queueDepthObserved``, ``gpu``), sent every
30 s, and the answer is the config channel — and `docs/CONVENTIONS.md` §3 (an
injected clock and no real waiting), §6.2 (level policy), §6.4 (event names),
§6.5 (no body or credential in a line), §6.6 (never log a request or a response
body) and §7 (no hard-coded tunable).

The module under test is ``openpic_worker.pipeline.heartbeat``, and the contract it
pins is:

- ``build_heartbeat_body(*, worker_id, version, model_keys, in_flight, capacity,
  throughput_per_min, queue_depth, gpu)`` is a pure function that returns the
  documented ``HeartbeatRequest`` and nothing else;
- ``HeartbeatService(*, worker_id, version, model_keys, client, channel, metrics,
  logger, clock, interval_seconds)`` beats once per ``beat()`` and loops in
  ``run(*, stop)``: beat, then ``clock.sleep(interval_seconds)``, until ``stop`` is
  set. The interval is injected — ``HEARTBEAT_SECONDS`` is the only source;
- a beat reads the queue depth from the adapter for ``q:selfie`` and then
  ``q:image``. When either read fails the depth is **unknown**: the beat is still
  sent with ``queueDepthObserved`` omitted (never a zero and never a stale
  reading), one ``warn worker.heartbeat.depth_unknown`` carries ``queueKey``, and
  the answer is applied as on a healthy tick;
- a failed beat (``429``/``5xx``/no answer) is one ``warn worker.heartbeat.failed``
  per outage — not per tick — the last known configuration stays, and the loop
  never exits. A 2xx body that breaks the pinned shape is already one
  ``error contract.upstream_drift`` from the client: the service adds no second
  line and the configuration stays;
- the worker id is the boot's single value: it is what the heartbeat body, the
  report body and every log line carry, and the service never re-derives one;
- a GPU sample that is absent or failing degrades to ``present: false`` with
  zeroed counters (a failing sampler adds one ``warn worker.heartbeat.gpu_unknown``)
  and never invents a number;
- no log line carries the answer body or the queue token;
- cancelling ``run`` propagates: no beat follows the cancellation and no
  ``CancelledError`` is swallowed.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from factories import build_gpu_state, build_model_keys, build_report_request
from fakes.clock import BlockingClock, RecordingClock
from fakes.gpu_probe import ABSENT_SAMPLE, ProbeGpu
from fakes.space_reloader import ProbeReloader
from fixtures.api_values import FIXED_INSTANT, WORKER_ID
from fixtures.heartbeat_builders import (
    CAPACITY,
    DETECTION_MODEL,
    HEARTBEAT_URL,
    IMAGE_QUEUE,
    INITIAL_LEASE_MINUTES,
    RECOGNITION_MODEL,
    SELFIE_QUEUE,
    SPACE_A,
    SPACE_B,
    VERSION,
    config_answer,
    heartbeat_harness,
    logged_text,
    records_for,
)
from openpic_worker.boot import resolve_worker_id
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.heartbeat import QueueDepth
from openpic_worker.pipeline.heartbeat import build_heartbeat_body
from openpic_worker.ports.queue import QueueTransportError

if TYPE_CHECKING:
    from collections.abc import Callable

    import respx

pytestmark = pytest.mark.unit

#: The broker endpoint a transport failure names; never a credential by itself.
BROKER_URL = "https://queue.example.test"

#: The queue credential the redactor and the service must both keep out of a line.
#: The value is the ``QUEUE_TOKEN`` credential; the constant avoids a secret-shaped
#: name only so the linter does not read a test literal as a shipped secret.
QUEUE_CREDENTIAL = "queue-token-value"

#: The delay the cadence spec expects, read from the documented default.
CADENCE_SECONDS = 30


def _body(request: httpx.Request) -> dict[str, object]:
    """Return one posted body as the mapping the server will parse.

    Args:
        request: The request the client sent.

    Returns:
        The decoded JSON object.

    """
    body = json.loads(request.content)
    assert isinstance(body, dict)
    return cast("dict[str, object]", body)


def _without(payload: dict[str, object], key: str) -> dict[str, object]:
    """Return the payload without one key, which is how a missing field is spelled.

    Args:
        payload: The wire answer.
        key: The key to drop.

    Returns:
        A copy without the key.

    """
    return {name: value for name, value in payload.items() if name != key}


def _lease_is_text(payload: dict[str, object]) -> dict[str, object]:
    """Return the answer with a string where an integer belongs.

    Args:
        payload: The wire answer.

    Returns:
        The drifted body.

    """
    return {**payload, "leaseMinutes": "ten"}


def _lease_below_bound(payload: dict[str, object]) -> dict[str, object]:
    """Return the answer with a lease length below the contract's 1-60 bound.

    Args:
        payload: The wire answer.

    Returns:
        The drifted body.

    """
    return {**payload, "leaseMinutes": 0}


def _attempts_below_bound(payload: dict[str, object]) -> dict[str, object]:
    """Return the answer with an attempt ceiling below one.

    Args:
        payload: The wire answer.

    Returns:
        The drifted body.

    """
    return {**payload, "maxAttempts": 0}


#: The four ways a 2xx answer can be outside the pinned shape, and their ids.
DRIFTS: tuple[tuple[Callable[[dict[str, object]], dict[str, object]], str], ...] = (
    (lambda payload: _without(payload, "leaseMinutes"), "missing-lease"),
    (_lease_is_text, "lease-is-text"),
    (_lease_below_bound, "lease-below-bound"),
    (_attempts_below_bound, "attempts-below-bound"),
)


@pytest.fixture
def route(egress_router: respx.MockRouter) -> respx.Route:
    """Return the heartbeat route on the harness's hermetic router.

    Args:
        egress_router: The ``respx`` router the autouse egress fixture installed.

    Returns:
        The route a spec scripts an answer on.

    """
    assert egress_router is not None
    return egress_router.post(HEARTBEAT_URL)


class TestTheBodyBuilder:
    """U1 — the body is a pure function of the worker's own state."""

    def test_the_body_is_exactly_the_documented_shape(self) -> None:
        """Every documented key is present, no other key is, and each value is the input."""
        gpu = build_gpu_state(present=True, utilization_percent=55, memory_used_mb=1024)
        depth = QueueDepth(selfie=7, image=4121)
        model_keys = build_model_keys(detection=DETECTION_MODEL, recognition=RECOGNITION_MODEL)

        request = build_heartbeat_body(
            worker_id=WORKER_ID,
            version=VERSION,
            model_keys=model_keys,
            in_flight=3,
            capacity=CAPACITY,
            throughput_per_min=220,
            queue_depth=depth,
            gpu=gpu,
        )

        assert request.model_dump(mode="json", by_alias=True) == {
            "workerId": WORKER_ID,
            "version": VERSION,
            "modelKeys": {"detection": DETECTION_MODEL, "recognition": RECOGNITION_MODEL},
            "inFlight": 3,
            "capacity": CAPACITY,
            "throughputPerMin": 220,
            "queueDepthObserved": {"selfie": 7, "image": 4121},
            "gpu": {"present": True, "utilizationPercent": 55, "memoryUsedMb": 1024},
        }

    def test_the_body_builder_holds_no_state(self) -> None:
        """The same inputs produce the same body: no counter or cache moves it."""
        model_keys = build_model_keys(detection=DETECTION_MODEL, recognition=RECOGNITION_MODEL)
        depth = QueueDepth(selfie=0, image=0)

        first = build_heartbeat_body(
            worker_id=WORKER_ID,
            version=VERSION,
            model_keys=model_keys,
            in_flight=0,
            capacity=CAPACITY,
            throughput_per_min=0,
            queue_depth=depth,
            gpu=ABSENT_SAMPLE,
        )
        second = build_heartbeat_body(
            worker_id=WORKER_ID,
            version=VERSION,
            model_keys=model_keys,
            in_flight=0,
            capacity=CAPACITY,
            throughput_per_min=0,
            queue_depth=depth,
            gpu=ABSENT_SAMPLE,
        )

        assert first == second


class TestTheCadence:
    """U4 — one beat every configured interval, measured on the injected clock."""

    async def test_the_heartbeat_runs_every_thirty_seconds(self, route: respx.Route) -> None:
        """Three beats mean three waits, each of the configured interval."""
        clock = RecordingClock(FIXED_INSTANT)
        harness = heartbeat_harness(clock=clock, interval_seconds=CADENCE_SECONDS)
        stop = asyncio.Event()
        beats: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            """Record one beat and stop the loop on the third.

            Args:
                request: The posted heartbeat.

            Returns:
                The scripted 200 answer.

            """
            beats.append(request)
            if len(beats) == 3:
                stop.set()
            return httpx.Response(200, json=config_answer())

        route.mock(side_effect=answer)

        await asyncio.wait_for(harness.service.run(stop=stop), timeout=5)

        assert len(beats) == 3
        assert clock.sleeps == [
            float(CADENCE_SECONDS),
            float(CADENCE_SECONDS),
            float(CADENCE_SECONDS),
        ]

    def test_the_configured_cadence_is_thirty_seconds(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The interval comes from ``HEARTBEAT_SECONDS``, whose documented default is 30."""
        assert load_settings(worker_environment).heartbeat_seconds == CADENCE_SECONDS

    async def test_cancelling_the_loop_propagates_and_stops_the_beats(
        self, route: respx.Route
    ) -> None:
        """A shutdown cancels the wait; no beat follows it and nothing is swallowed."""
        clock = BlockingClock(FIXED_INSTANT)
        harness = heartbeat_harness(clock=clock)
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        task = asyncio.create_task(harness.service.run(stop=asyncio.Event()))
        await asyncio.wait_for(clock.entered.wait(), timeout=5)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(route.calls) == 1


class TestAFailedBeatIsStatic:
    """U4 — an outage warns once, keeps the last configuration and never exits."""

    async def test_a_failed_heartbeat_warns_once_and_keeps_the_last_configuration(
        self, route: respx.Route
    ) -> None:
        """Two failures are one outage: one warn, the previous answer still in force."""
        harness = heartbeat_harness()
        route.mock(
            side_effect=[
                httpx.Response(200, json=config_answer(lease_minutes=10)),
                httpx.Response(503, json={"error": {"code": "service_unavailable"}}),
                httpx.Response(503, json={"error": {"code": "service_unavailable"}}),
            ]
        )

        assert await harness.service.beat() is True
        assert await harness.service.beat() is False
        assert await harness.service.beat() is False

        assert harness.channel.current is not None
        assert harness.channel.current.lease_minutes == INITIAL_LEASE_MINUTES
        failed = records_for(harness.sink, "worker.heartbeat.failed")
        assert len(failed) == 1
        assert failed[0].level == "warn"

    async def test_a_transport_failure_is_a_warn_not_an_exit(self, route: respx.Route) -> None:
        """No answer at all is the same outage, not an exception the loop dies on."""
        harness = heartbeat_harness()
        route.mock(side_effect=httpx.ConnectError("connection refused"))

        assert await harness.service.beat() is False

        failed = records_for(harness.sink, "worker.heartbeat.failed")
        assert len(failed) == 1
        assert failed[0].level == "warn"

    async def test_no_answer_ever_means_no_configuration_at_all(self, route: respx.Route) -> None:
        """The worker never falls back to a default it was not given."""
        harness = heartbeat_harness()
        route.mock(side_effect=httpx.ConnectError("connection refused"))

        assert await harness.service.beat() is False

        assert harness.channel.current is None
        assert harness.channel.generation == 0

    async def test_a_recovered_beat_reports_the_next_failure_again(
        self, route: respx.Route
    ) -> None:
        """The dedupe belongs to one outage: a new outage earns a new line."""
        harness = heartbeat_harness()
        route.mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(200, json=config_answer()),
                httpx.Response(503),
            ]
        )

        await harness.service.beat()
        await harness.service.beat()
        await harness.service.beat()

        assert len(records_for(harness.sink, "worker.heartbeat.failed")) == 2

    async def test_the_loop_keeps_beating_after_a_failure(self, route: respx.Route) -> None:
        """One outage does not end the task: the next interval beats again."""
        harness = heartbeat_harness()
        stop = asyncio.Event()
        beats: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            """Fail the first beat, succeed the second and stop there.

            Args:
                request: The posted heartbeat.

            Returns:
                The scripted answer.

            """
            beats.append(request)
            if len(beats) == 1:
                return httpx.Response(503)
            stop.set()
            return httpx.Response(200, json=config_answer(lease_minutes=15))

        route.mock(side_effect=answer)

        await asyncio.wait_for(harness.service.run(stop=stop), timeout=5)

        assert len(beats) == 2
        assert harness.channel.current is not None
        assert harness.channel.current.lease_minutes == 15
        assert len(records_for(harness.sink, "worker.heartbeat.failed")) == 1


class TestADriftingAnswer:
    """U5 — a 2xx body outside the pinned shape is one error line and no change."""

    @pytest.mark.parametrize(("mutate", "label"), DRIFTS, ids=[label for _, label in DRIFTS])
    async def test_the_drift_is_logged_at_error_and_the_configuration_is_kept(
        self,
        route: respx.Route,
        mutate: Callable[[dict[str, object]], dict[str, object]],
        label: str,
    ) -> None:
        """The client's drift line is the only line, and the last answer survives."""
        harness = heartbeat_harness()
        route.mock(
            side_effect=[
                httpx.Response(200, json=config_answer()),
                httpx.Response(200, json=mutate(config_answer())),
            ]
        )

        assert await harness.service.beat() is True
        applied = await harness.service.beat()

        assert applied is False
        assert harness.channel.current is not None
        assert harness.channel.current.lease_minutes == INITIAL_LEASE_MINUTES
        drift = records_for(harness.sink, "contract.upstream_drift")
        assert len(drift) == 1, f"{label} produced {len(drift)} drift lines"
        assert drift[0].level == "error"
        assert records_for(harness.sink, "worker.heartbeat.failed") == []


class TestThePromotionPath:
    """U6 — a model promotion travels on the answer alone."""

    async def test_a_promotion_reaches_the_worker_and_reloads_the_model(
        self, route: respx.Route
    ) -> None:
        """No redeploy and no environment change: one answer moves the space."""
        harness = heartbeat_harness()
        reloader = ProbeReloader(channel=harness.channel)
        harness.channel.subscribe(reloader)
        route.mock(return_value=httpx.Response(200, json=config_answer(active_space_key=SPACE_B)))

        assert await harness.service.beat() is True

        assert reloader.space_keys == [SPACE_B]
        assert harness.channel.current is not None
        assert harness.channel.current.active_space_key == SPACE_B

    async def test_an_answer_that_keeps_the_space_reloads_nothing(self, route: respx.Route) -> None:
        """A steady space is not a reload, however often the worker beats."""
        harness = heartbeat_harness()
        route.mock(return_value=httpx.Response(200, json=config_answer(active_space_key=SPACE_A)))
        await harness.service.beat()
        reloader = ProbeReloader(channel=harness.channel)
        harness.channel.subscribe(reloader)

        await harness.service.beat()
        await harness.service.beat()

        assert reloader.space_keys == []

    async def test_the_first_answer_loads_the_active_space(self, route: respx.Route) -> None:
        """Before the first answer there is no model, so the first one is loaded too."""
        harness = heartbeat_harness()
        reloader = ProbeReloader(channel=harness.channel)
        harness.channel.subscribe(reloader)
        route.mock(return_value=httpx.Response(200, json=config_answer(active_space_key=SPACE_A)))

        assert await harness.service.beat() is True

        assert reloader.space_keys == [SPACE_A]


class TestThePauseSwitchThroughTheService:
    """U3 — a pause arrives on the answer, and a resume arrives within one interval."""

    async def test_a_paused_worker_keeps_beating_and_resumes_in_one_interval(
        self, route: respx.Route
    ) -> None:
        """A paused worker still beats: otherwise an operator could never resume it."""
        harness = heartbeat_harness()
        route.mock(
            side_effect=[
                httpx.Response(200, json=config_answer(pause_requested=True)),
                httpx.Response(200, json=config_answer(pause_requested=False)),
            ]
        )

        assert await harness.service.beat() is True
        assert harness.channel.current is not None
        assert harness.channel.current.pause_requested is True
        assert await harness.service.beat() is True

        assert harness.channel.current is not None
        assert harness.channel.current.pause_requested is False
        assert len(route.calls) == 2
        assert len(records_for(harness.sink, "worker.paused")) == 1
        assert len(records_for(harness.sink, "worker.resumed")) == 1


class TestTheWorkerId:
    """U7 — one value from the boot, carried by the body, the report and every line."""

    def test_the_resolver_reads_and_trims_the_configured_id(self) -> None:
        """``WORKER_ID`` reaches every consumer exactly as the operator spelled it."""
        assert resolve_worker_id({"WORKER_ID": "  w-3f2a  "}) == "w-3f2a"

    @pytest.mark.parametrize(
        "environ",
        [{}, {"WORKER_ID": ""}, {"WORKER_ID": "   "}],
        ids=["absent", "empty", "blank"],
    )
    def test_the_resolver_mints_a_process_id_when_the_environment_omits_one(
        self, environ: dict[str, str]
    ) -> None:
        """A host that supplies no id still gets a stable 32-hex one for the process."""
        assert re.fullmatch(r"[0-9a-f]{32}", resolve_worker_id(environ)) is not None

    async def test_the_same_worker_id_is_on_the_body_every_line_and_the_report(
        self, route: respx.Route
    ) -> None:
        """The service never re-derives an id: one value reaches all three surfaces."""
        harness = heartbeat_harness()
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        await harness.service.beat()

        body = _body(route.calls[0].request)
        assert body["workerId"] == WORKER_ID
        assert {record.worker_id for record in harness.sink.records} == {WORKER_ID}
        assert build_report_request(worker_id=WORKER_ID).worker_id == body["workerId"]


class TestTheObservedQueueDepth:
    """U8 — the depth is read from the adapter and never fabricated."""

    async def test_the_depth_is_read_for_both_keys_and_posted(self, route: respx.Route) -> None:
        """The selfie queue is measured first, and both readings reach the body."""
        harness = heartbeat_harness(depths={SELFIE_QUEUE: 7, IMAGE_QUEUE: 4121})
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        assert await harness.service.beat() is True

        assert harness.queue.depth_reads == [SELFIE_QUEUE, IMAGE_QUEUE]
        assert _body(route.calls[0].request)["queueDepthObserved"] == {"selfie": 7, "image": 4121}

    async def test_an_unreachable_broker_omits_the_depth_and_still_beats(
        self, route: respx.Route
    ) -> None:
        """An unmeasured depth is absent from the body: the beat and the channel keep working."""
        failure = QueueTransportError(f"GET {BROKER_URL} refused", retryable=True)
        harness = heartbeat_harness(failures={IMAGE_QUEUE: failure})
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        assert await harness.service.beat() is True

        assert len(route.calls) == 1
        body = _body(route.calls[0].request)
        assert "queueDepthObserved" not in body
        assert set(body) == {
            "workerId",
            "version",
            "modelKeys",
            "inFlight",
            "capacity",
            "throughputPerMin",
            "gpu",
        }
        unknown = records_for(harness.sink, "worker.heartbeat.depth_unknown")
        assert len(unknown) == 1
        assert unknown[0].level == "warn"
        assert unknown[0].queue_key == IMAGE_QUEUE
        assert harness.channel.current is not None
        assert harness.channel.generation == 1

    async def test_the_next_interval_reads_the_depth_again(self, route: respx.Route) -> None:
        """An unknown depth is one interval, not a latch: the worker keeps beating."""
        failure = QueueTransportError(f"GET {BROKER_URL} refused", retryable=True)
        harness = heartbeat_harness(failures={SELFIE_QUEUE: failure})
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        await harness.service.beat()
        await harness.service.beat()

        assert harness.queue.depth_reads == [SELFIE_QUEUE, SELFIE_QUEUE]
        assert len(records_for(harness.sink, "worker.heartbeat.depth_unknown")) == 2


class TestTheThroughputWindow:
    """U10 — ``throughputPerMin`` is the last minute of clock time, not a running total."""

    def test_a_completion_older_than_the_window_stops_counting(self) -> None:
        """Two completions count while they are young, and neither after a minute."""
        harness = heartbeat_harness()
        clock = cast("RecordingClock", harness.clock)
        harness.metrics.record_completion()
        harness.metrics.record_completion()

        assert harness.metrics.throughput_per_min == 2, (
            "a completion at the current instant is inside the window; got "
            f"{harness.metrics.throughput_per_min}"
        )

        clock.advance(61)

        assert harness.metrics.throughput_per_min == 0, (
            "the window is the last 60 s of clock time, so a completion 61 s old has aged "
            f"out; got {harness.metrics.throughput_per_min}"
        )

    def test_only_the_completions_inside_the_window_are_counted(self) -> None:
        """A young completion and an old one are one reading apart, not one total."""
        harness = heartbeat_harness()
        clock = cast("RecordingClock", harness.clock)
        harness.metrics.record_completion()
        clock.advance(59)
        harness.metrics.record_completion()

        assert harness.metrics.throughput_per_min == 2

        clock.advance(2)

        assert harness.metrics.throughput_per_min == 1, (
            "the completion at 0 s is now 61 s old and only the one at 59 s is inside the "
            f"window; got {harness.metrics.throughput_per_min}"
        )


class TestTheGpuSample:
    """U9 — no device is a documented answer, not an exception and not a guess."""

    async def test_no_device_reports_present_false_with_zeroed_counters(
        self, route: respx.Route
    ) -> None:
        """A worker without a GPU still heartbeats, with the documented empty sample."""
        harness = heartbeat_harness()
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        assert await harness.service.beat() is True

        assert _body(route.calls[0].request)["gpu"] == {
            "present": False,
            "utilizationPercent": 0,
            "memoryUsedMb": 0,
        }

    async def test_a_failing_gpu_sample_degrades_to_the_same_zeroed_shape(
        self, route: respx.Route
    ) -> None:
        """A driver that disappears is a warn and a zeroed sample, never an exit."""
        gpu = ProbeGpu(failure=RuntimeError("CUDA driver missing"))
        harness = heartbeat_harness(gpu=gpu)
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        assert await harness.service.beat() is True

        assert _body(route.calls[0].request)["gpu"] == {
            "present": False,
            "utilizationPercent": 0,
            "memoryUsedMb": 0,
        }
        unknown = records_for(harness.sink, "worker.heartbeat.gpu_unknown")
        assert len(unknown) == 1
        assert unknown[0].level == "warn"


class TestWhatALogLineNeverCarries:
    """U10 — no answer body and no queue credential reaches a line."""

    async def test_the_answer_body_never_reaches_a_log_line(self, route: respx.Route) -> None:
        """A field the worker ignores is still not something it may echo."""
        marker = "response-body-marker-0f0f0f"
        harness = heartbeat_harness()
        route.mock(return_value=httpx.Response(200, json=config_answer(debugTrace=marker)))

        assert await harness.service.beat() is True

        assert marker not in logged_text(harness.sink)

    async def test_the_queue_token_never_reaches_a_log_line(self, route: respx.Route) -> None:
        """An adapter's failed URL is transport text; the credential stays out."""
        failure = QueueTransportError(
            f"GET {BROKER_URL}/pipeline/q:image?token={QUEUE_CREDENTIAL}", retryable=True
        )
        harness = heartbeat_harness(failures={IMAGE_QUEUE: failure})
        route.mock(return_value=httpx.Response(200, json=config_answer()))

        await harness.service.beat()

        assert QUEUE_CREDENTIAL not in logged_text(harness.sink)


class TestTheInjectedClockIsTheOnlyClock:
    """U4 — the cadence is measured on the seam, so no spec waits for real time."""

    def test_two_services_never_share_a_clock_or_a_delay_list(self) -> None:
        """Each harness owns its clock, so one spec's waits never leak into another."""
        first_clock = RecordingClock(FIXED_INSTANT)
        second_clock = RecordingClock(FIXED_INSTANT)
        heartbeat_harness(clock=first_clock)
        heartbeat_harness(clock=second_clock)

        assert first_clock is not second_clock
        assert first_clock.sleeps == []
        assert second_clock.sleeps == []
        assert first_clock.now() == FIXED_INSTANT
        assert second_clock.now() == FIXED_INSTANT
