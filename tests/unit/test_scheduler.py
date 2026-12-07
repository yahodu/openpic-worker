"""U1 to U10 and U12 — the scheduler loop: priority, capacity, back-off, pause.

Contract: `docs/API Contract.md` §10.3 ("a pull-based consumer … it must control
its own concurrency to keep download and inference pipelined and never idle"),
§10.3.2 (`pauseRequested: true` means "finish in-flight items, claim nothing new")
and §10.4 ("two logical queues, drained strictly in priority order — ``q:selfie``
before ``q:image``, because an attendee is staring at a loading spinner while an
organizer's batch can wait"), plus `docs/CONVENTIONS.md` §7 (no hard-coded tunable:
concurrency, batch size, idle back-off and the pause depth are ``Settings``
fields), §8 (bounded concurrency, cancellation honoured, nothing swallowed) and
§6.4 (the event names).

Two modules do not exist yet; this file is the specification they are written
against (conventions §2, RED).

``openpic_worker.pipeline.state``
    The scheduler's decision state as pure functions over a frozen
    ``SchedulerState(in_flight, completed, failed, empty_streak, paused,
    backpressured)``:

    - ``may_claim()`` — "not paused and not backpressured";
    - ``free_capacity(capacity)`` — the free slots, never below zero;
    - ``claim_size(state, *, capacity, batch_max)`` — the smaller of the free
      capacity and ``CLAIM_BATCH_MAX``;
    - ``with_claims(state, count)``, ``with_completion(state)``,
      ``with_failure(state)``, ``after_idle(state)``,
      ``with_observed_depth(state, *, depth, pause_depth)`` and
      ``with_pause(state, *, requested)`` — the transitions, each returning a new
      frozen state.

``openpic_worker.pipeline.scheduler``
    ``Scheduler(*, queue, handlers, channel, settings, metrics, clock, rng,
    logger)``, one ``async run(*, stop)`` and one ``state`` property.
    ``handlers`` maps every ``QueueKind`` to an ``async`` callable that takes the
    ``ClaimedMessage`` and returns when the item is done (an arm in production, a
    scripted handler here). The loop:

    - claims ``q:selfie`` until that key answers empty and only then ``q:image``;
    - claims ``min(free capacity, settings.claim_batch_max)`` payloads, so
      ``MAX_CONCURRENCY`` is the one concurrency knob;
    - acks a finished claim; logs a crash once at ``error``
      (``pipeline.item.failed``, with the ``err`` object and the item's own
      envelope) and nacks it exactly once with the shared back-off delay;
    - spends a delay **only** when the queue answered empty, and that delay is
      the shared exponential plus seeded jitter capped by
      ``settings.idle_max_backoff_ms``;
    - compares the broker's reported depth with ``settings.queue_pause_depth`` and
      warns once on the entry into a breach (``pipeline.backpressure``, with
      ``depth`` and ``threshold``) until the depth falls back;
    - reads ``channel.current.pause_requested`` every iteration: a pause stops new
      claims while the items already claimed finish, and the next unpaused
      iteration claims again;
    - treats an ``UpstreamContractError`` from ``claim`` as the adapter's poison
      path (the payload is dropped and warned about there), so it adds no second
      line and keeps the loop alive;
    - lets ``CancelledError`` out of ``run`` and cancels its item tasks, which
      retire no handle and are not logged as crashes.

``openpic_worker.runtime.retry.backoff_delay_seconds``
    The one public spelling of the back-off arithmetic that ``retry()`` and the
    scheduler share, so the nack delay and the idle delay cannot drift apart
    (`tests/unit/test_scheduler_determinism.py` pins the arithmetic itself).

The claim's lease window and the stage attempt budget already come from the live
channel (`tests/unit/test_claim.py`, `tests/unit/test_config_channel.py`,
`tests/unit/test_retry.py`); the live-configuration consumer this card adds is
the pause switch.
"""

from __future__ import annotations

import asyncio
import importlib
from typing import TYPE_CHECKING

import pytest
from factories import build_model_keys
from fixtures.api_values import WORKER_ID
from fixtures.log_records import records_for
from fixtures.scheduler_scenario import (
    CAPACITY,
    IMAGE_QUEUE,
    LEASE_MINUTES,
    MAX_ATTEMPTS,
    RETRY_BASE_DELAY_MS,
    SELFIE_QUEUE,
    SPACE_KEY,
    STOP_TIMEOUT_SECONDS,
    Scenario,
    drive,
    finish,
    start,
    wait_until,
)
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.contracts.heartbeat import GpuState
from openpic_worker.pipeline.dispatch import ROUTES
from openpic_worker.pipeline.heartbeat import build_heartbeat_body
from openpic_worker.pipeline.state import (
    SchedulerState,
    after_idle,
    claim_size,
    with_claims,
    with_completion,
    with_failure,
    with_observed_depth,
    with_pause,
)
from openpic_worker.ports.queue import UpstreamContractError
from openpic_worker.runtime.config_channel import LiveConfig

if TYPE_CHECKING:
    from openpic_worker.contracts.heartbeat import HeartbeatRequest

pytestmark = pytest.mark.unit

#: The one `warn` a depth breach emits, the one `error` a crash emits, and the
#: adapter's own line the scheduler must not duplicate.
BACKPRESSURE_EVENT = "pipeline.backpressure"
CRASHED_EVENT = "pipeline.item.failed"
POISON_EVENT = "queue.poison_message"

#: The failure message a swallowed cancellation is reported with.
SWALLOWED = "the item task was cancelled and the loop did not swallow it"


class TestStrictPriorityDrain:
    """U1 — the selfie queue is drained before a single image is claimed."""

    async def test_the_image_queue_is_never_claimed_while_a_selfie_waits(
        self, worker_environment: dict[str, str]
    ) -> None:
        """All ten selfies are claimed before the first image claim is issued."""
        scenario = Scenario(worker_environment)
        scenario.enqueue(10, kind=QueueKind.selfie)
        scenario.enqueue(5, kind=QueueKind.event_image)

        await drive(scenario, lambda: len(scenario.queue.claimed) >= 11, what="claimed an image")

        kinds = [message.envelope.kind for message in scenario.queue.claimed]
        first_image = kinds.index(QueueKind.event_image)
        assert kinds[:first_image] == [QueueKind.selfie] * 10, (
            "while the selfie queue is non-empty the image queue must never be claimed, because "
            "an attendee is waiting on a spinner; the claimed kinds before the first image were "
            f"{[kind.value for kind in kinds[:first_image]]}"
        )
        assert scenario.queue.claims[0][0] == SELFIE_QUEUE, (
            "the first claim must read q:selfie, the priority queue of §10.4; got "
            f"{scenario.queue.claims[0][0]!r}"
        )

    async def test_the_image_queue_is_claimed_once_the_selfie_queue_is_empty(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A drained selfie key lets the image key be read, in the same run."""
        scenario = Scenario(worker_environment)
        scenario.enqueue(2, kind=QueueKind.selfie)
        scenario.enqueue(2, kind=QueueKind.event_image)

        await drive(scenario, lambda: len(scenario.handled) == 4, what="drained both keys")

        keys = [key for key, _ in scenario.queue.claims]
        assert IMAGE_QUEUE in keys, (
            f"an empty selfie queue must not block the image queue; the claim order was {keys}"
        )
        assert keys.index(SELFIE_QUEUE) < keys.index(IMAGE_QUEUE), (
            f"q:selfie is claimed before q:image; got the order {keys}"
        )


class TestBoundedConcurrency:
    """U2 — the in-flight count is bounded and the claim size follows it."""

    @pytest.mark.parametrize(
        ("capacity", "batch_max", "expected"),
        [(8, 3, 3), (3, 8, 3), (5, 5, 5)],
        ids=["batch-is-smaller", "capacity-is-smaller", "equal"],
    )
    async def test_the_claim_size_is_the_smaller_of_the_free_capacity_and_the_batch_maximum(
        self, worker_environment: dict[str, str], capacity: int, batch_max: int, expected: int
    ) -> None:
        """The first claim takes ``min(free capacity, CLAIM_BATCH_MAX)`` payloads."""
        scenario = Scenario(worker_environment, capacity=capacity, batch_max=batch_max)
        scenario.enqueue(20, kind=QueueKind.event_image)

        await drive(scenario, lambda: bool(scenario.queue.productive), what="issued one claim")

        assert scenario.queue.productive[0] == (IMAGE_QUEUE, expected), (
            "the claim size is the smaller of the free capacity and the configured batch "
            f"maximum, so ({capacity}, {batch_max}) must claim {expected}; got "
            f"{scenario.queue.productive[0]}"
        )

    async def test_the_in_flight_count_never_exceeds_the_concurrency_limit(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Three slots hold three items; a fourth is never dispatched."""
        scenario = Scenario(worker_environment, capacity=3, batch_max=10)
        for envelope in scenario.enqueue(9, kind=QueueKind.event_image):
            scenario.gate(envelope.id)

        await drive(scenario, lambda: scenario.in_flight == 3, what="filled its three slots")

        assert scenario.queue.productive == [(IMAGE_QUEUE, 3)]
        assert scenario.in_flight_peak == 3, (
            "at most MAX_CONCURRENCY items may be in flight; the handlers saw "
            f"{scenario.in_flight_peak}"
        )

    async def test_the_next_claim_takes_only_the_slots_that_freed(
        self, worker_environment: dict[str, str]
    ) -> None:
        """One completed item frees exactly one slot, so the next claim is one."""
        scenario = Scenario(worker_environment, capacity=4, batch_max=10)
        envelopes = scenario.enqueue(9, kind=QueueKind.event_image)
        for envelope in envelopes:
            scenario.gate(envelope.id)

        task = start(scenario)
        assert await wait_until(lambda: scenario.in_flight == 4), (
            "the scheduler must fill its four slots before a claim size is measured"
        )
        scenario.gate(envelopes[0].id).set()
        assert await wait_until(lambda: len(scenario.handled) == 1), (
            "the released item must finish before the next claim is measured"
        )
        assert await wait_until(lambda: len(scenario.queue.productive) >= 2), (
            "the freed slot must be claimed again, not abandoned"
        )
        await finish(scenario, task)

        assert scenario.queue.productive[1] == (IMAGE_QUEUE, 1), (
            "a claim takes the free capacity, never the batch maximum, once an item finished; "
            f"got {scenario.queue.productive[1]}"
        )


class TestTheBusyPipeline:
    """U3 — consecutive items overlap their stages instead of serialising."""

    async def test_a_slow_download_on_one_item_does_not_hold_the_next_items_download(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Both items are downloading at the same time, so the pipeline stays busy."""
        scenario = Scenario(worker_environment, capacity=2, batch_max=10, two_stage=True)
        envelopes = scenario.enqueue(2, kind=QueueKind.event_image)
        for envelope in envelopes:
            scenario.gate(f"download:{envelope.id}")

        await drive(
            scenario,
            lambda: sum(1 for stage, _ in scenario.timeline if stage == "download_start") == 2,
            what="started two downloads",
        )

        starts = [key for stage, key in scenario.timeline if stage == "download_start"]
        assert starts == [envelopes[0].id, envelopes[1].id], (
            "the next item's download must start while this one is still downloading, so the "
            f"pipeline is never idle; the observed stage order was {scenario.timeline}"
        )
        ends = [
            index for index, (stage, _) in enumerate(scenario.timeline) if stage == "download_end"
        ]
        assert not ends or ends[0] > 1, (
            "no download finished before the second one began, so the two overlap; the "
            f"observed stage order was {scenario.timeline}"
        )

    async def test_a_slow_inference_on_one_item_does_not_hold_the_next_items_inference(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Both inferences run at the same time, in the other relative ordering."""
        scenario = Scenario(worker_environment, capacity=2, batch_max=10, two_stage=True)
        envelopes = scenario.enqueue(2, kind=QueueKind.event_image)
        for envelope in envelopes:
            scenario.gate(f"download:{envelope.id}").set()
            scenario.gate(f"infer:{envelope.id}")

        await drive(
            scenario,
            lambda: sum(1 for stage, _ in scenario.timeline if stage == "infer_start") == 2,
            what="started two inferences",
        )

        starts = [key for stage, key in scenario.timeline if stage == "infer_start"]
        assert starts == [envelopes[0].id, envelopes[1].id]
        ends = [index for index, (stage, _) in enumerate(scenario.timeline) if stage == "infer_end"]
        second = scenario.timeline.index(("infer_start", envelopes[1].id))
        assert not ends or ends[0] > second, (
            "the second item's inference started before the first one finished, so the two "
            f"overlap; the observed stage order was {scenario.timeline}"
        )


class TestTheLoopNeverIdles:
    """U4 — a saturated queue is drained without a single artificial delay."""

    async def test_a_saturated_queue_is_never_paid_for_with_a_clock_delay(
        self, worker_environment: dict[str, str]
    ) -> None:
        """No delay is ever paid while payloads are still waiting on the broker."""
        scenario = Scenario(worker_environment)
        scenario.enqueue(40, kind=QueueKind.event_image)
        waiting_at_sleep: list[int] = []
        scenario.clock.on_sleep = lambda: waiting_at_sleep.append(scenario.queue.waiting)

        await drive(scenario, lambda: len(scenario.handled) == 40, what="drained forty payloads")

        assert waiting_at_sleep == [], (
            "the loop must claim again immediately while work exists; it paid a delay while "
            f"{waiting_at_sleep} payloads still waited"
        )


class TestTheIdleBackoff:
    """U5 — an empty queue pays a bounded, jittered, growing delay."""

    async def test_an_empty_queue_backs_off_with_a_delay_bounded_by_the_maximum(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The exponential is capped by ``IDLE_MAX_BACKOFF_MS``, never exceeded."""
        scenario = Scenario(worker_environment, idle_max_backoff_ms=300, jitter_ms=0)

        await drive(
            scenario, lambda: len(scenario.clock.sleeps) >= 3, what="backed off three times"
        )

        sleeps = scenario.clock.sleeps[:3]
        assert sleeps == pytest.approx([0.25, 0.3, 0.3]), (
            "the idle delay is the shared exponential (250 ms doubling) capped by the configured "
            f"maximum of 300 ms; got {sleeps}"
        )

    async def test_the_idle_delay_grows_while_the_queue_stays_empty(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An empty streak lengthens the delay instead of spinning on the broker."""
        scenario = Scenario(worker_environment, jitter_ms=0)

        await drive(
            scenario, lambda: len(scenario.clock.sleeps) >= 3, what="backed off three times"
        )

        sleeps = scenario.clock.sleeps[:3]
        assert sleeps == pytest.approx([0.25, 0.5, 1.0]), (
            "each empty claim must double the back-off (base delay, multiplier 2) — one "
            f"implementation of the arithmetic, not a literal; got {sleeps}"
        )

    async def test_the_backoff_stays_bounded_over_a_long_idle(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A thousand empty claims still pay the ceiling, never an overflow."""
        scenario = Scenario(worker_environment, idle_max_backoff_ms=300, jitter_ms=0)

        await drive(
            scenario, lambda: len(scenario.clock.sleeps) >= 1_100, what="backed off 1100 times"
        )

        sleeps = scenario.clock.sleeps
        assert max(sleeps) == pytest.approx(0.3), (
            "the delay is capped by the configured maximum however long the idle lasts; got "
            f"{max(sleeps)}s at the last of {len(sleeps)} empty claims"
        )
        assert all(0 <= delay <= 0.3 for delay in sleeps)


class TestBackpressure:
    """U6 — a depth above the threshold pauses claiming with one warn."""

    async def test_a_depth_above_the_threshold_pauses_claiming_with_one_warn(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A reported depth of 7 with a threshold of 5 claims nothing and warns once."""
        scenario = Scenario(worker_environment, pause_depth=5)
        scenario.enqueue(3, kind=QueueKind.event_image)
        scenario.queue.scripted_depth = {SELFIE_QUEUE: 1, IMAGE_QUEUE: 6}

        await drive(
            scenario, lambda: len(scenario.clock.sleeps) >= 2, what="observed the depth twice"
        )

        assert scenario.queue.claims == [], (
            f"a breach must pause claiming, so no key may be read; got {scenario.queue.claims}"
        )
        warns = records_for(scenario.sink, BACKPRESSURE_EVENT)
        assert len(warns) == 1, (
            f"a breach is one warn, not one per tick while it lasts; got {len(warns)} records"
        )
        line = warns[0].model_dump(exclude_none=True)
        assert warns[0].level == "warn"
        assert line["depth"] == 7, f"the warn names the observed depth (1 + 6); got {line}"
        assert line["threshold"] == 5, f"the warn names the threshold it breached; got {line}"

    async def test_claiming_resumes_when_the_depth_falls_below_the_threshold(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A depth back at the threshold is not a breach, and claiming resumes."""
        scenario = Scenario(worker_environment, pause_depth=5)
        scenario.enqueue(3, kind=QueueKind.event_image)
        scenario.queue.scripted_depth = {SELFIE_QUEUE: 1, IMAGE_QUEUE: 6}

        task = start(scenario)
        assert await wait_until(lambda: len(scenario.clock.sleeps) >= 2), (
            "a breached depth must pause claiming rather than spin on the broker"
        )
        scenario.queue.scripted_depth = {SELFIE_QUEUE: 0, IMAGE_QUEUE: 5}
        assert await wait_until(lambda: bool(scenario.queue.claims)), (
            "claiming must resume once the depth is back at the threshold"
        )
        await finish(scenario, task)

        assert scenario.queue.productive[0][0] == IMAGE_QUEUE
        assert len(records_for(scenario.sink, BACKPRESSURE_EVENT)) == 1, (
            "only the entry into the breach is a warn; the resume is not a second one"
        )


class TestThePauseSwitch:
    """U7 — the switch stops new claims and lets the in-flight items finish."""

    async def test_the_pause_switch_stops_new_claims_while_an_in_flight_item_finishes(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A paused worker drains its two items, claims nothing, and resumes after."""
        scenario = Scenario(worker_environment, capacity=2, batch_max=10)
        first = scenario.enqueue(2, kind=QueueKind.event_image)
        waiting = scenario.enqueue(1, kind=QueueKind.event_image)
        for envelope in first:
            scenario.gate(envelope.id)

        task = start(scenario)
        assert await wait_until(lambda: scenario.in_flight == 2), "two items must be in flight"
        scenario.channel.current = LiveConfig(
            active_space_key=SPACE_KEY,
            lease_minutes=LEASE_MINUTES,
            max_attempts=MAX_ATTEMPTS,
            pause_requested=True,
        )
        for envelope in first:
            scenario.gate(envelope.id).set()

        assert await wait_until(lambda: len(scenario.handled) == 2), (
            "the items already claimed must finish while the worker is paused"
        )
        assert await wait_until(lambda: scenario.metrics.in_flight == 0), (
            "the accounting must follow the items that finished while paused"
        )
        paused_claims = list(scenario.queue.productive)
        assert await wait_until(
            lambda: bool(scenario.clock.sleeps) or len(scenario.queue.productive) > 1
        ), "a paused worker must keep looping while it claims nothing"
        assert len(paused_claims) == 1, (
            "a paused worker claims nothing new, so the third payload must still be waiting; "
            f"the claims were {paused_claims}"
        )
        assert len(scenario.queue.productive) == 1, (
            "the paused loop must not claim the third payload; it was claimed "
            f"{scenario.queue.productive}"
        )

        scenario.channel.current = LiveConfig(
            active_space_key=SPACE_KEY,
            lease_minutes=LEASE_MINUTES,
            max_attempts=MAX_ATTEMPTS,
            pause_requested=False,
        )

        assert await wait_until(lambda: waiting[0].id in scenario.started), (
            "an unpaused worker must claim the payload that waited"
        )
        await finish(scenario, task)


class TestTheSchedulerState:
    """U7 — every state transition is a pure function of the previous state."""

    def test_a_claim_raises_the_in_flight_count_and_clears_the_empty_streak(self) -> None:
        """A claim is in flight immediately, and it ends the idle streak."""
        claimed = with_claims(SchedulerState(empty_streak=3), 2)

        assert (claimed.in_flight, claimed.empty_streak) == (2, 0)

    def test_a_completion_lowers_the_in_flight_count_and_counts_once(self) -> None:
        """A finished item is counted as completed exactly once."""
        done = with_completion(SchedulerState(in_flight=2, completed=4))

        assert (done.in_flight, done.completed, done.failed) == (1, 5, 0)

    def test_a_failure_lowers_the_in_flight_count_and_is_counted_apart(self) -> None:
        """A crashed item leaves the pipeline and is never counted as a completion."""
        crashed = with_failure(SchedulerState(in_flight=2, completed=4))

        assert (crashed.in_flight, crashed.completed, crashed.failed) == (1, 4, 1)

    def test_an_idle_tick_lengthens_the_empty_streak(self) -> None:
        """Every empty claim lengthens the streak, and a claim resets it."""
        idle = after_idle(after_idle(SchedulerState(empty_streak=1)))

        assert idle.empty_streak == 3
        assert with_claims(idle, 1).empty_streak == 0

    @pytest.mark.parametrize(
        ("depth", "breached"),
        [(4, False), (5, False), (6, True)],
        ids=["below", "equal", "above"],
    )
    def test_a_depth_above_the_threshold_marks_backpressure(
        self, depth: int, breached: bool
    ) -> None:
        """The threshold is breached only when the depth exceeds it, never when it meets it."""
        state = with_observed_depth(SchedulerState(), depth=depth, pause_depth=5)

        assert state.backpressured is breached

    @pytest.mark.parametrize(
        ("paused", "allowed"), [(True, False), (False, True)], ids=["paused", "running"]
    )
    def test_the_pause_switch_decides_whether_a_claim_is_allowed(
        self, paused: bool, allowed: bool
    ) -> None:
        """A paused worker may not claim, and it keeps what is already in flight."""
        state = with_pause(SchedulerState(in_flight=3), requested=paused)

        assert state.paused is paused
        assert state.in_flight == 3, "a pause never drops an item that is already in flight"
        assert state.may_claim() is allowed

    def test_a_backpressured_state_may_not_claim(self) -> None:
        """A breach holds claiming exactly like a pause does."""
        state = with_observed_depth(SchedulerState(), depth=9, pause_depth=5)

        assert state.may_claim() is False

    def test_the_free_capacity_never_goes_negative(self) -> None:
        """Over-full state reads as zero free slots, never as a negative claim."""
        assert SchedulerState(in_flight=5).free_capacity(2) == 0
        assert SchedulerState(in_flight=2).free_capacity(5) == 3

    @pytest.mark.parametrize(
        ("in_flight", "capacity", "batch_max", "expected"),
        [(0, 8, 3, 3), (6, 8, 100, 2), (8, 8, 100, 0)],
        ids=["batch-is-smaller", "free-capacity-is-smaller", "no-free-capacity"],
    )
    def test_the_claim_size_is_the_smaller_of_the_free_capacity_and_the_batch_maximum(
        self, in_flight: int, capacity: int, batch_max: int, expected: int
    ) -> None:
        """The claim arithmetic is a pure function of the three numbers."""
        state = SchedulerState(in_flight=in_flight)

        assert claim_size(state, capacity=capacity, batch_max=batch_max) == expected


class TestTheCrashContainment:
    """U8 — one crashed item is reported once and the loop continues."""

    async def test_a_crashed_item_is_logged_once_and_the_next_item_still_runs(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The second of three items crashes; the third still completes."""
        scenario = Scenario(worker_environment)
        envelopes = scenario.enqueue(3, kind=QueueKind.event_image)
        scenario.failures[envelopes[1].id] = RuntimeError("the arm raised past its own verdict")

        await drive(scenario, lambda: len(scenario.handled) == 2, what="finished the survivors")

        assert scenario.handled == [envelopes[0].id, envelopes[2].id], (
            "a crashed item must not stop the loop, so the item after it still runs; handled "
            f"{scenario.handled}"
        )
        assert scenario.scheduler.state.failed == 1
        assert scenario.scheduler.state.in_flight == 0
        errors = records_for(scenario.sink, CRASHED_EVENT)
        assert len(errors) == 1, f"a crash is one error line, not one per tick; got {len(errors)}"
        record = errors[0]
        assert record.level == "error"
        assert record.item_id == envelopes[1].id
        assert (record.tenant_id, record.event_id) == (
            envelopes[1].tenant_id,
            envelopes[1].event_id,
        ), "an item-scoped line names the envelope its item came from"
        assert record.err is not None
        assert record.err.get("type") == "RuntimeError", (
            f"the error line carries the err object of the crash; got {record.err!r}"
        )


class TestTheCancellation:
    """U9 — cancelling the loop cancels the item and is never swallowed."""

    async def test_cancelling_the_loop_propagates_and_cancels_the_in_flight_item(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A cancelled loop raises out of ``run`` and retires no handle."""
        scenario = Scenario(worker_environment, capacity=1, batch_max=1)
        envelopes = scenario.enqueue(1, kind=QueueKind.event_image)
        scenario.gate(envelopes[0].id)

        task = start(scenario)
        assert await wait_until(lambda: scenario.in_flight == 1), SWALLOWED

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=STOP_TIMEOUT_SECONDS)

        assert scenario.cancelled.is_set(), SWALLOWED
        assert scenario.queue.acks == [], "a cancelled item is never acknowledged"
        assert scenario.queue.nacks == [], (
            f"a cancelled item is never handed back to the broker; got {scenario.queue.nacks}"
        )
        assert records_for(scenario.sink, CRASHED_EVENT) == [], (
            "cancellation is not a crash and must not be logged as one"
        )


class TestThroughputAccounting:
    """U10 — in flight, throughput and the numbers the heartbeat reports."""

    async def test_completions_are_accounted_and_reach_the_heartbeat(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Five finished items are five completions in the heartbeat body."""
        scenario = Scenario(worker_environment)
        scenario.enqueue(5, kind=QueueKind.event_image)

        await drive(scenario, lambda: len(scenario.handled) == 5, what="finished five items")

        assert scenario.metrics.in_flight == 0
        assert scenario.metrics.throughput_per_min == 5, (
            "the heartbeat's throughput is what the scheduler completed in the last minute of "
            f"clock time; got {scenario.metrics.throughput_per_min}"
        )
        body = heartbeat_body(scenario)
        assert (body.in_flight, body.capacity, body.throughput_per_min) == (0, CAPACITY, 5)

    async def test_in_flight_reflects_the_items_the_scheduler_holds(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Three held items are three in flight mid-run, and zero once they settle.

        The held count is observed **while the three gated items are still held**,
        because the stop sequence releases every gate before it sets ``stop``: a
        loop that drains its in-flight items (conventions §7, "SIGTERM → stop
        claiming → drain", and E1's own ``metrics.in_flight == 0``) reports zero by
        the time ``run`` returns, so a post-stop reading of this count could never
        be three. The same run still pins the settle: the three items complete.
        """
        scenario = Scenario(worker_environment, capacity=3, batch_max=10)
        for envelope in scenario.enqueue(3, kind=QueueKind.event_image):
            scenario.gate(envelope.id)

        task = start(scenario)
        assert await wait_until(lambda: scenario.in_flight == 3), "three items must be in flight"

        assert scenario.metrics.in_flight == 3, (
            "the heartbeat's in-flight count is the items the scheduler holds; got "
            f"{scenario.metrics.in_flight}"
        )
        assert scenario.scheduler.state.in_flight == 3, (
            f"three held items leave three in flight in the state; got {scenario.scheduler.state}"
        )

        await finish(scenario, task)

        assert scenario.metrics.in_flight == 0, (
            "a drained worker reports nothing in flight once it returns; got "
            f"{scenario.metrics.in_flight}"
        )
        assert scenario.scheduler.state.in_flight == 0, (
            f"every held item settles before the loop returns; got {scenario.scheduler.state}"
        )
        assert scenario.scheduler.state.completed == 3, (
            "a drained item is a completion, never a loss; got "
            f"{scenario.scheduler.state.completed} of 3"
        )


class TestTheBoundedNack:
    """U12 — one nack per delivery, and poison is never retried forever."""

    @pytest.mark.parametrize("max_attempts", [1, 5], ids=["budget-one", "budget-five"])
    async def test_a_crashed_delivery_is_nacked_once_with_the_shared_backoff_delay(
        self, worker_environment: dict[str, str], max_attempts: int
    ) -> None:
        """The attempt ceiling is not the nack count; the delay is the shared arithmetic."""
        scenario = Scenario(worker_environment, max_attempts=max_attempts, jitter_ms=0)
        envelopes = scenario.enqueue(1, kind=QueueKind.event_image)
        scenario.failures[envelopes[0].id] = RuntimeError("the arm raised")

        await drive(
            scenario, lambda: scenario.scheduler.state.failed == 1, what="recorded the crash"
        )

        assert len(scenario.queue.nacks) == 1, (
            "a crashed delivery is nacked at most once, and `max_attempts` is the server's "
            f"counter, not the number of nacks; got {scenario.queue.nacks}"
        )
        handle, delay = scenario.queue.nacks[0]
        assert handle == scenario.queue.claimed[0].message_id
        assert delay == pytest.approx(RETRY_BASE_DELAY_MS / 1000), (
            "the nack delay is the shared back-off arithmetic — the base delay of the policy the "
            f"live answer builds — not a literal; got {delay}s"
        )
        assert scenario.queue.acks == []

    async def test_a_poison_claim_is_not_retried_and_the_loop_continues(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The adapter's poison path drops the payload; the loop moves to the next one."""
        scenario = Scenario(worker_environment)
        envelopes = scenario.enqueue(1, kind=QueueKind.event_image)
        scenario.queue.claim_failures = [UpstreamContractError("a poison payload was dropped")]

        await drive(scenario, lambda: len(scenario.handled) == 1, what="survived the poison")

        assert scenario.handled == [envelopes[0].id]
        assert records_for(scenario.sink, POISON_EVENT) == [], (
            "the queue adapter already emits its one warn for the payload it dropped, so the "
            "scheduler must not emit a second line for the same fact"
        )
        assert scenario.queue.acks == [scenario.queue.claimed[0].message_id]
        assert scenario.queue.nacks == []


class TestTheDispatchTable:
    """The kind to arm table, and which kinds take a lease of their own."""

    def test_every_work_kind_has_one_route(self) -> None:
        """The table covers all three kinds, and each route names its own kind."""
        assert set(ROUTES) == set(QueueKind), (
            "every kind the broker can deliver must have a route, or an envelope is dropped at "
            f"dispatch; the table covers {sorted(kind.value for kind in ROUTES)}"
        )
        assert all(route.kind is kind for kind, route in ROUTES.items())

    def test_every_route_names_an_arm_module(self) -> None:
        """Each route names the arm module it dispatches to."""
        for route in ROUTES.values():
            assert route.arm.startswith("openpic_worker.pipeline.arms."), (
                f"{route.kind.value} must name an arm module; got {route.arm!r}"
            )

    def test_only_the_two_leased_kinds_claim_a_row(self) -> None:
        """``match_incremental`` names a profile, which is never leased."""
        claims = {kind: route.claims for kind, route in ROUTES.items()}

        assert claims == {
            QueueKind.event_image: True,
            QueueKind.selfie: True,
            QueueKind.match_incremental: False,
        }, (
            "a profile is never leased, so the incremental arm takes no claim while the two "
            f"media arms do; got {claims}"
        )

    def test_the_incremental_arm_is_reachable_without_a_claim(self) -> None:
        """The route the incremental arm is dispatched through names a real module."""
        route = ROUTES[QueueKind.match_incremental]

        module = importlib.import_module(route.arm)

        assert module.__name__ == route.arm
        assert route.claims is False, "the arm must not be handed to the claim path"


def heartbeat_body(scenario: Scenario) -> HeartbeatRequest:
    """Build the heartbeat body from the metrics the scheduler maintained.

    Args:
        scenario: The scenario whose metrics are read.

    Returns:
        The validated request body the control plane would receive.

    """
    return build_heartbeat_body(
        worker_id=WORKER_ID,
        version="test",
        model_keys=build_model_keys(),
        in_flight=scenario.metrics.in_flight,
        capacity=scenario.metrics.capacity,
        throughput_per_min=scenario.metrics.throughput_per_min,
        queue_depth=None,
        gpu=GpuState(present=False, utilization_percent=0, memory_used_mb=0),
    )
