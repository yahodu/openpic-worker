"""The scheduler's decision state, as pure functions over one frozen value.

Contract: `docs/API Contract.md` §10.3 — "a pull-based consumer … must control its
own concurrency to keep download and inference pipelined and never idle" — and
§10.4, the two logical queues drained in priority order; `docs/CONVENTIONS.md` §7
(concurrency, batch size and the pause depth are ``Settings`` fields) and schema
§18.1 (``processing`` is the work item's durable job state).

Every transition returns a new ``SchedulerState``: the loop replaces its own
reference and no caller can mutate a value it has already read, so the decision
arithmetic is one testable function per rule and not a property of the loop.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

__all__ = [
    "SchedulerState",
    "after_idle",
    "claim_size",
    "with_claims",
    "with_completion",
    "with_failure",
    "with_observed_depth",
    "with_pause",
]


@dataclass(frozen=True, slots=True)
class SchedulerState:
    """One decision point of the drain loop: what is held, done and allowed.

    ``in_flight`` counts the items claimed but not yet settled, so it is the
    number the heartbeat reports and the number ``free_capacity`` subtracts from
    ``MAX_CONCURRENCY``. ``empty_streak`` is the length of the current run of
    empty claims, and it is the only thing that grows the idle back-off.
    """

    in_flight: int = 0
    completed: int = 0
    failed: int = 0
    empty_streak: int = 0
    paused: bool = False
    backpressured: bool = False

    def may_claim(self) -> bool:
        """Return whether the loop may read the broker at all this tick.

        Returns:
            ``False`` while the operator paused the worker or the observed
            backlog is over the configured pause depth; an in-flight item is
            never dropped by either.

        """
        return not (self.paused or self.backpressured)

    def free_capacity(self, capacity: int) -> int:
        """Return the slots left under the concurrency limit, never below zero.

        Args:
            capacity: ``MAX_CONCURRENCY``, the one concurrency knob.

        Returns:
            The free slots; an over-full state reads as zero, not as a negative
            claim size.

        """
        return max(capacity - self.in_flight, 0)


def claim_size(state: SchedulerState, *, capacity: int, batch_max: int) -> int:
    """Return how many payloads the next claim may take.

    The size is derived from the free capacity, never from a constant, so
    ``MAX_CONCURRENCY`` is the single concurrency knob and the batch maximum can
    only make a claim smaller.

    Args:
        state: The current decision state.
        capacity: ``MAX_CONCURRENCY``, the most items that may be in flight.
        batch_max: ``CLAIM_BATCH_MAX``, the most payloads one claim may take.

    Returns:
        The smaller of the free capacity and the batch maximum.

    """
    return min(state.free_capacity(capacity), batch_max)


def with_claims(state: SchedulerState, count: int) -> SchedulerState:
    """Return the state after ``count`` payloads were claimed and dispatched.

    Args:
        state: The state before the claim.
        count: How many payloads the claim returned.

    Returns:
        The state with those items in flight and the idle streak ended.

    """
    return replace(state, in_flight=state.in_flight + count, empty_streak=0)


def with_completion(state: SchedulerState) -> SchedulerState:
    """Return the state after one item finished its own work.

    Args:
        state: The state before the item settled.

    Returns:
        The state with one fewer item in flight and one more completion.

    """
    return replace(state, in_flight=max(state.in_flight - 1, 0), completed=state.completed + 1)


def with_failure(state: SchedulerState) -> SchedulerState:
    """Return the state after one item crashed and was handed back to the broker.

    Args:
        state: The state before the item settled.

    Returns:
        The state with one fewer item in flight and one more failure; a crash is
        never counted as a completion.

    """
    return replace(state, in_flight=max(state.in_flight - 1, 0), failed=state.failed + 1)


def after_idle(state: SchedulerState) -> SchedulerState:
    """Return the state after one empty claim, one step further into the streak.

    Args:
        state: The state before the empty tick.

    Returns:
        The state whose ``empty_streak`` grew by one, lengthening the back-off.

    """
    return replace(state, empty_streak=state.empty_streak + 1)


def with_observed_depth(state: SchedulerState, *, depth: int, pause_depth: int) -> SchedulerState:
    """Return the state after the broker's reported depth was compared with the knob.

    The threshold is a ceiling, not a gate: a depth equal to it is not a breach.

    Args:
        state: The state before the probe.
        depth: The payloads waiting on both keys together.
        pause_depth: ``QUEUE_PAUSE_DEPTH``, the depth a breach pauses at.

    Returns:
        The state whose ``backpressured`` flag follows the comparison.

    """
    return replace(state, backpressured=depth > pause_depth)


def with_pause(state: SchedulerState, *, requested: bool) -> SchedulerState:
    """Return the state after the configuration channel's pause switch was read.

    Args:
        state: The state before the switch was read.
        requested: ``pauseRequested`` from the applied configuration.

    Returns:
        The state with the switch recorded; the in-flight items keep running.

    """
    return replace(state, paused=requested)
