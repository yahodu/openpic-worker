"""The one result-write path an item has, and the refusal that makes a late write loud.

Contract: `docs/API Contract.md` §10.3.1 — "A renewal whose filter includes
``processing.workerId == self`` and matches zero documents means **the lease was
reclaimed by the sweep** — the worker must abandon the item immediately without
writing results (``lease_lost``). Writing results after losing a lease is how
duplicate faces appear."

A spec asserts "zero writes after the flag" against this probe rather than against
a bare list: the probe has behaviour, so a write that arrives after the loss is
not silently appended to a list nobody reads — it raises, and the failure message
names the write. The duplicate-face regression therefore fails *loudly* and with
its own name, which is the card's RED criterion.
"""

from __future__ import annotations

__all__ = ["ResultWriteAfterLeaseLostError", "WriteSpy"]


class ResultWriteAfterLeaseLostError(RuntimeError):
    """A result write reached the store after the worker had lost its lease."""

    def __init__(self, label: str) -> None:
        """Name the write that arrived too late.

        Args:
            label: The write the item attempted, e.g. ``face-upsert``.

        """
        self.label = label
        super().__init__(f"a result write arrived after the lease was lost: {label}")


class WriteSpy:
    """Record an item's result writes, and refuse one that arrives after the loss.

    ``write`` is a coroutine because the real write is one: a spec awaits it from
    the item's own coroutine, so the ordering it measures is the ordering the arm
    would produce.
    """

    def __init__(self) -> None:
        """Start with the lease held and nothing written."""
        self._lost = False
        #: Every write the item made while its lease still held.
        self.writes: list[str] = []

    def lease_lost(self) -> None:
        """Close the write path: the sweep owns the item from this instant on."""
        self._lost = True

    async def write(self, label: str) -> None:
        """Record one result write, or refuse it once the lease is gone.

        Args:
            label: The write the item is making.

        Raises:
            ResultWriteAfterLeaseLostError: When the lease was already lost.

        """
        if self._lost:
            raise ResultWriteAfterLeaseLostError(label)
        self.writes.append(label)
