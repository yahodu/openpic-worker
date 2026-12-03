"""The live configuration: the four channel values, replaced whole by one answer.

Contract: `docs/API Contract.md` §5.1.1 (``leaseMinutes`` is 1-60) and §10.3.2
(the heartbeat answer is the worker's **config channel**), the schema's §20.4
(``platformSettings``) and `docs/CONVENTIONS.md` §7, which names the four values
matching decisions that come from the channel and never from the environment.

There is deliberately no default: until the first answer arrives the worker holds
no lease length, no attempt ceiling, no space and no pause state. An answer
outside a documented bound is refused as drift, so the last known configuration
survives rather than a clamped or guessed one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openpic_worker.config.settings import LEASE_MINUTES_BOUNDS
from openpic_worker.contracts.ids import SpaceKey

if TYPE_CHECKING:
    from openpic_worker.contracts.heartbeat import HeartbeatResponse
    from openpic_worker.logging.port import Logger

__all__ = ["ConfigChannel", "LiveConfig", "SpaceReloader"]

#: The one line a change emits, and the three facts a refusal emits.
_APPLIED_EVENT = "worker.config.applied"
_DRIFT_EVENT = "contract.upstream_drift"
_RELOAD_FAILED_EVENT = "worker.config.reload_failed"
_PAUSED_EVENT = "worker.paused"
_RESUMED_EVENT = "worker.resumed"

#: The four channel values in field order, with the wire spelling a log names.
_CHANNEL_FIELDS: tuple[tuple[str, str], ...] = (
    ("activeSpaceKey", "active_space_key"),
    ("leaseMinutes", "lease_minutes"),
    ("maxAttempts", "max_attempts"),
    ("pauseRequested", "pause_requested"),
)

_LEASE_LOWER, _LEASE_UPPER = LEASE_MINUTES_BOUNDS

#: The wire spelling a refused key is named by, keyed by its model field.
_WIRE_BY_FIELD: dict[str, str] = {field: wire for wire, field in _CHANNEL_FIELDS}


class SpaceReloader(Protocol):
    """The pipeline-side reload a changed space key triggers before the swap."""

    async def reload(self, space_key: str) -> None:
        """Load the model for ``space_key`` before the next item is processed.

        Args:
            space_key: The space the worker is being promoted to.

        Raises:
            Exception: Whatever the model cache refuses; the channel keeps the
                previous configuration and retries on the next answer.

        """
        ...


class LiveConfig(BaseModel):
    """One applied answer: the four matching decisions, frozen (contract §10.3.2).

    ``lease_minutes`` is bounded by the contract's 1-60 and ``max_attempts`` by 1.
    The model is frozen, so a reader that kept a snapshot never observes a
    half-swapped answer: the channel replaces the whole instance instead.
    """

    model_config = ConfigDict(frozen=True)

    active_space_key: SpaceKey
    lease_minutes: int = Field(ge=_LEASE_LOWER, le=_LEASE_UPPER)
    max_attempts: int = Field(ge=1)
    pause_requested: bool


class ConfigChannel:
    """The live configuration one heartbeat answer replaces whole (contract §10.3.2).

    The scheduler and the claim path read ``current`` only. A space-key change is
    published to every subscribed reloader **before** the swap, so a promotion
    takes effect before the next item; a failed reload keeps the previous
    configuration and is retried on the next answer.
    """

    def __init__(self, *, logger: Logger) -> None:
        """Start with no configuration and no generation (conventions §7).

        Args:
            logger: The port every change, transition and refusal is logged on.

        """
        self._logger = logger
        self._reloaders: list[SpaceReloader] = []
        #: The applied configuration, or ``None`` until the first answer arrives.
        self.current: LiveConfig | None = None
        #: How many answers have been applied; a reload observes it before a swap.
        self.generation = 0

    def subscribe(self, reloader: SpaceReloader) -> None:
        """Register a reloader a changed space key is published to.

        Args:
            reloader: The pipeline-side reload the promotion triggers.

        """
        self._reloaders.append(reloader)

    async def apply(self, answer: HeartbeatResponse) -> bool:
        """Validate one answer, publish a promotion, then swap the configuration.

        Args:
            answer: The parsed heartbeat answer, validated by its route model.

        Returns:
            ``True`` when the configuration changed, ``False`` for an unchanged
            answer or a refusal that left the previous configuration in force.

        """
        config = self._validated(answer)
        if config is None:
            return False
        previous = self.current
        if previous is not None and previous == config:
            return False
        changes = _changes(previous, config)
        space_changed = previous is None or previous.active_space_key != config.active_space_key
        if space_changed and not await self._reloaded(config.active_space_key):
            return False
        self.current = config
        self.generation += 1
        self._logged_pause(previous, config)
        self._logger.info(
            _APPLIED_EVENT,
            changed=[name for name, _ in changes],
            **{name: value for name, value in changes},
        )
        return True

    def _validated(self, answer: HeartbeatResponse) -> LiveConfig | None:
        """Return the answer as a bounded configuration, or refuse it as drift.

        Args:
            answer: The parsed answer the four values are read from.

        Returns:
            The frozen configuration, or ``None`` after one ``error`` line naming
            the refused key when a value is outside its documented bound.

        """
        try:
            return LiveConfig(
                active_space_key=answer.active_space_key,
                lease_minutes=answer.lease_minutes,
                max_attempts=answer.max_attempts,
                pause_requested=answer.pause_requested,
            )
        except ValidationError as refusal:
            field = str(refusal.errors()[0]["loc"][0])
            self._logger.log("error", _DRIFT_EVENT, key=_WIRE_BY_FIELD.get(field, field))
            return None

    async def _reloaded(self, space_key: SpaceKey) -> bool:
        """Publish a promotion to every reloader, keeping the old state on failure.

        Args:
            space_key: The space being promoted to; loaded before the swap.

        Returns:
            ``True`` when every reloader loaded the model, ``False`` after one
            ``error`` line when one refused.

        """
        for reloader in self._reloaders:
            try:
                await reloader.reload(space_key)
            except Exception as failure:
                self._logger.log(
                    "error", _RELOAD_FAILED_EVENT, err={"type": type(failure).__name__}
                )
                return False
        return True

    def _logged_pause(self, previous: LiveConfig | None, config: LiveConfig) -> None:
        """Emit the one line a pause or a resume transition owes.

        A steady state is silence: only the transition is an event.

        Args:
            previous: The configuration in force before the swap, or ``None``.
            config: The configuration just applied.

        """
        paused_before = previous.pause_requested if previous is not None else False
        if config.pause_requested and not paused_before:
            self._logger.info(_PAUSED_EVENT)
        elif paused_before and not config.pause_requested:
            self._logger.info(_RESUMED_EVENT)


def _changes(previous: LiveConfig | None, config: LiveConfig) -> list[tuple[str, object]]:
    """Return each changed value under the wire spelling an operator reads.

    Args:
        previous: The configuration in force before the swap, or ``None``.
        config: The configuration just applied.

    Returns:
        The changed ``(wire name, new value)`` pairs in field order; every value
        when this is the first answer.

    """
    return [
        (wire, getattr(config, field))
        for wire, field in _CHANNEL_FIELDS
        if previous is None or getattr(previous, field) != getattr(config, field)
    ]
