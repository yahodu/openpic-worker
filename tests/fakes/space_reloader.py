"""The space-reload double: records the promotion it was asked to load, and its order.

Contract: `docs/API Contract.md` §10.3.2 — ``activeSpaceKey`` is how a model
promotion reaches the worker without a redeploy — and the card's U6: a changed
key must trigger a configuration re-read *before* the next item is processed.

The fake records the hub's ``generation`` when it is called. The configuration is
swapped after the reload, so a spec proves the ordering without inspecting a
private attribute: the reload sees generation *n*, the applied configuration is
generation *n + 1*.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openpic_worker.runtime.config_channel import ConfigChannel

__all__ = ["ProbeReloader"]


class ProbeReloader:
    """A pipeline-side reloader: records each key and the hub's generation at call time."""

    def __init__(
        self, *, channel: ConfigChannel | None = None, failure: Exception | None = None
    ) -> None:
        """Bind the hub whose generation is observed and the failure to raise.

        Args:
            channel: The hub the reload is observed against; ``None`` records
                ``None`` for the generation.
            failure: The failure a reload raises instead of returning; the spec
                may clear it to model a cache that has warmed.

        """
        self._channel = channel
        #: The failure a reload raises; mutable so a spec can model recovery.
        self.failure = failure
        #: Every space key a promotion asked this reloader to load, in order.
        self.space_keys: list[str] = []
        #: The hub generation observed at the start of each reload.
        self.generations: list[int | None] = []

    async def reload(self, space_key: str) -> None:
        """Record the promotion and, when bound, raise the bound failure.

        Args:
            space_key: The space the worker is being promoted to.

        Raises:
            Exception: The failure the spec bound, unchanged.

        """
        self.space_keys.append(space_key)
        self.generations.append(self._channel.generation if self._channel is not None else None)
        if self.failure is not None:
            raise self.failure
