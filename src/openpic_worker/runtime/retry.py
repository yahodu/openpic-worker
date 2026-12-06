"""The retry budget: the retryable set, the attempt count and the backoff.

Contract: `docs/CONVENTIONS.md` §8.1 (each taxonomy code carries its
``retryable`` flag) and §8 (cancellation is honoured and nothing is swallowed).

``retry(operation, policy, ...)`` calls ``operation`` until it returns, and gives
up on the budget or on a code the taxonomy marks non-retryable:

- every failure is classified through ``runtime.errors.to_taxonomy``, so the
  taxonomy decides and never the caller;
- only a code whose ``retryable`` flag is ``True`` earns another attempt, and the
  budget is ``policy.max_attempts`` attempts in total — never one more;
- the delay after attempt *n* is ``base_delay_ms * multiplier ** (n - 1)`` plus
  one draw from the injected generator, ``rng.uniform(-jitter_ms, +jitter_ms)``,
  awaited through the injected clock, so a spec pins the exact sequence with no
  real waiting;
- ``asyncio.CancelledError`` is never caught: it propagates untouched on the
  first attempt, and no delay is awaited after it;
- the escaped exception is always the ``ClassifiedError`` carrying the taxonomy
  code, with the raw failure as its ``__cause__``;
- ``build_retry_policy`` is the one source of a stage budget: the live snapshot's
  attempt cap plus the two host timing knobs (OP-168 F7).
"""

from __future__ import annotations

import asyncio
import math
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openpic_worker.runtime.errors import Classified, ClassifiedError, safe_message, to_taxonomy

if TYPE_CHECKING:
    import random
    from collections.abc import Awaitable, Callable

    from openpic_worker.config.settings import Settings
    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock
    from openpic_worker.runtime.config_channel import LiveConfig

__all__ = ["RetryPolicy", "backoff_delay_seconds", "build_retry_policy", "retry"]

#: The default growth of the delay per attempt.
_DEFAULT_MULTIPLIER = 2.0


class RetryPolicy(BaseModel):
    """One retry budget: the attempt cap, the base delay and the jitter."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(ge=1)
    base_delay_ms: float = Field(gt=0)
    multiplier: float = Field(default=_DEFAULT_MULTIPLIER, gt=0)
    jitter_ms: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _jitter_never_exceeds_the_base(self) -> Self:
        """Refuse a jitter that could schedule a negative delay.

        Returns:
            The validated policy.

        Raises:
            ValueError: When ``jitter_ms`` is larger than ``base_delay_ms``.

        """
        if self.jitter_ms > self.base_delay_ms:
            message = (
                f"RetryPolicy needs jitter_ms <= base_delay_ms, got {self.jitter_ms} > "
                f"{self.base_delay_ms}"
            )
            raise ValueError(message)
        return self


def build_retry_policy(*, live: LiveConfig, settings: Settings) -> RetryPolicy:
    """Build the one stage budget an item spends from the two legal sources.

    The attempt cap is the control plane's: ``live.max_attempts`` comes from the
    config channel (conventions §7). The delays are the host's: the two ``Settings``
    timing knobs. ``multiplier`` keeps this class's documented default, and no
    pipeline arm builds a policy another way.

    Args:
        live: The applied configuration, whose ``max_attempts`` is the cap.
        settings: The boot settings carrying the two delay numbers.

    Returns:
        The stage budget every arm of the item shares.

    """
    return RetryPolicy(
        max_attempts=live.max_attempts,
        base_delay_ms=settings.retry_base_delay_ms,
        jitter_ms=settings.retry_jitter_ms,
    )


def _delay_ms(policy: RetryPolicy, attempt: int, rng: random.Random) -> float:
    """Return the jittered exponential delay after a failed attempt.

    An idle streak long enough to overflow a float is the caller's ceiling, not an
    exception: the caller caps the value it spends.

    Args:
        policy: The budget the delay belongs to.
        attempt: The 1-based attempt that just failed.
        rng: The injected generator the jitter is drawn from.

    Returns:
        The delay in milliseconds: the exponential base plus one seeded draw.

    """
    try:
        exponential: float = policy.base_delay_ms * math.pow(policy.multiplier, float(attempt - 1))
    except OverflowError:
        exponential = math.inf
    delay: float = exponential + rng.uniform(-policy.jitter_ms, policy.jitter_ms)
    return delay


def backoff_delay_seconds(policy: RetryPolicy, attempt: int, *, rng: random.Random) -> float:
    """Return one delay of the shared back-off arithmetic, in seconds.

    This is the one public spelling of the delay ``retry()`` computes, so a caller
    that needs a delay outside a retry (the scheduler's nack and its idle back-off)
    spends the same arithmetic and the two cannot drift apart.

    Determinism contract: the draw comes from the injected generator, so one seed
    replays the sequence value for value; cancellation does not apply, because
    nothing here awaits.

    Args:
        policy: The budget the delay belongs to.
        attempt: The 1-based attempt the delay follows.
        rng: The injected generator the jitter is drawn from.

    Returns:
        The delay in seconds: ``base_delay_ms * multiplier ** (attempt - 1)`` plus
        one draw from ``rng.uniform(-jitter_ms, +jitter_ms)``.

    """
    return _delay_ms(policy, attempt, rng) / 1000


async def retry[Result](
    operation: Callable[[], Awaitable[Result]],
    policy: RetryPolicy,
    *,
    clock: Clock,
    rng: random.Random,
    logger: Logger,
) -> Result:
    """Run ``operation`` until it returns, within the policy's retry budget.

    Determinism contract: the attempt count, the delay sequence and every logged
    field are fixed by the injected clock and generator, so one seed replays a
    failed batch value for value. Cancellation: ``CancelledError`` is never
    classified and never retried — it propagates on the first attempt.

    Args:
        operation: The coroutine factory each attempt calls.
        policy: The attempt cap, the base delay and the jitter.
        clock: The clock the backoff delay is awaited through.
        rng: The generator the jitter is drawn from.
        logger: The port the scheduled retry and the exhaustion are logged on.

    Returns:
        The operation's value from the attempt that succeeded.

    Raises:
        ClassifiedError: When the budget is exhausted or the code is terminal,
            carrying the taxonomy code and the raw failure as ``__cause__``.

    """
    attempt = 1
    while True:
        try:
            return await operation()
        except asyncio.CancelledError:
            raise
        except Exception as failure:
            code = to_taxonomy(failure, logger=logger)
            retryable = (
                failure.retryable if isinstance(failure, Classified) else code.retryable is True
            )
            if not retryable:
                raise ClassifiedError(code, safe_message(failure), retryable=False) from failure
            if attempt >= policy.max_attempts:
                logger.log("warn", "runtime.retry.exhausted", attempt=attempt, code=code)
                raise ClassifiedError(code, safe_message(failure), retryable=True) from failure
            delay_ms = _delay_ms(policy, attempt, rng)
            logger.debug("runtime.retry.scheduled", attempt=attempt, code=code, delayMs=delay_ms)
            await clock.sleep(delay_ms / 1000)
        attempt += 1
