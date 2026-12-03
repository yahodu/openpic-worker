"""A queue port whose depth reading the spec scripts, including its failure.

Contract: `docs/API Contract.md` §10.4 (the four-method broker surface and the
``depth`` read the heartbeat uses) and `docs/CONVENTIONS.md` §3 (a backing service
is replaced by an in-memory fake in a unit spec).

The fake is a fake and not a mock: its ``depth`` answers the count the spec set
or raises the failure the spec set, and it records which key was asked for, so a
spec can assert both the value that reached the heartbeat body and the fact that
the reading came from the adapter rather than from a number the worker invented.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.ports.queue import ClaimedMessage

__all__ = ["ProbeQueue"]

#: The refusal an unused command path states, so a stray write fails loudly.
_UNUSED = "the heartbeat observes the queue and never commands it"


class ProbeQueue:
    """A broker double: scripted depths, scripted failures, recorded reads."""

    def __init__(
        self,
        *,
        depths: Mapping[str, int],
        failures: Mapping[str, Exception] | None = None,
    ) -> None:
        """Bind the depth each key answers and the failure each key raises.

        Args:
            depths: The count ``depth`` returns per queue key.
            failures: The failure ``depth`` raises per queue key instead.

        """
        self._depths = dict(depths)
        self._failures = dict(failures or {})
        #: Every queue key whose depth was read, in call order.
        self.depth_reads: list[str] = []
        self.provider = "probe"

    async def depth(self, queue_key: str) -> int:
        """Return the scripted depth, or raise the scripted failure.

        Args:
            queue_key: The key to measure.

        Returns:
            The count the spec scripted for the key.

        Raises:
            Exception: The failure the spec scripted for the key.

        """
        self.depth_reads.append(queue_key)
        failure = self._failures.get(queue_key)
        if failure is not None:
            raise failure
        return self._depths[queue_key]

    async def enqueue(self, envelope: QueueEnvelope | Mapping[str, object], queue_key: str) -> int:
        """Refuse a command: the heartbeat never pushes work.

        Args:
            envelope: Unused.
            queue_key: Unused.

        Raises:
            AssertionError: Always, because no heartbeat path may write.

        """
        del envelope, queue_key
        raise AssertionError(_UNUSED)

    async def claim(self, queue_key: str, max: int) -> tuple[ClaimedMessage, ...]:
        """Refuse a command: the heartbeat never claims work.

        Args:
            queue_key: Unused.
            max: Unused.

        Raises:
            AssertionError: Always, because no heartbeat path may claim.

        """
        del queue_key, max
        raise AssertionError(_UNUSED)

    async def ack(self, message_id: str) -> None:
        """Refuse a command: the heartbeat never retires a claim.

        Args:
            message_id: Unused.

        Raises:
            AssertionError: Always, because no heartbeat path may acknowledge.

        """
        del message_id
        raise AssertionError(_UNUSED)

    async def nack(self, message_id: str, delay_seconds: float = 0.0) -> None:
        """Refuse a command: the heartbeat never re-queues a claim.

        Args:
            message_id: Unused.
            delay_seconds: Unused.

        Raises:
            AssertionError: Always, because no heartbeat path may nack.

        """
        del message_id, delay_seconds
        raise AssertionError(_UNUSED)

    async def aclose(self) -> None:
        """Close nothing: the fake holds no client."""
        return
