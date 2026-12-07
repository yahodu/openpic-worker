"""The spool: the one bounded, disposable directory an in-flight item writes.

Contract: `docs/CONVENTIONS.md` §7 — "**Processes are stateless.** Nothing that
cannot be rebuilt matters. The only local state is a bounded spool directory for
in-flight downloads, wiped at boot." — §9 (a destination is confined to the one
writable directory), §8 (no blocking call on the loop: file I/O goes through
``asyncio.to_thread``), `docs/API Contract.md` §10.3.1 (an abandoned item is the
sweep's, never a local resume source) and §6.2/§6.4 for the two lines.

A spool file has exactly one owner: ``hold`` yields the path and removes it in one
``finally``, so success, failure and cancellation alike leave no disk behind. The
boot wipe (``clear``) starts the process on an empty volume, the byte budget
(``admit``) refuses a download before its request exists, and the sweeper
(``sweep``) takes what an abandoned item left, one bounded batch per call. No line
ever renders a file name, because a name may be derived from an object key.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.ports.storage import SpoolPathRefused

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock

__all__ = [
    "SPOOL_CLEARED_EVENT",
    "SPOOL_FULL_EVENT",
    "SWEEP_BATCH",
    "Spool",
    "SpoolFull",
]

#: The one ``info`` line the boot wipe emits, carrying the bytes it reclaimed.
SPOOL_CLEARED_EVENT = "spool.cleared"
#: The one ``warn`` a refused download emits, carrying both byte counts.
SPOOL_FULL_EVENT = "pipeline.spool_full"

#: The most stale files one sweep pass removes, so a huge backlog is bounded work.
SWEEP_BATCH = 100


class SpoolFull(Exception):
    """A download that would push the spool past its byte budget.

    The refusal carries the retryable ``download_failed`` code of the taxonomy,
    so the pipeline re-queues the item instead of dropping it.
    """

    code = ErrorCode.download_failed
    retryable = True

    def __init__(self, *, requested_bytes: int, max_bytes: int) -> None:
        """Bind the refused size and the budget it would have exceeded.

        Args:
            requested_bytes: The size the refused download declared.
            max_bytes: ``SPOOL_MAX_BYTES``, the budget in force.

        """
        self.requested_bytes = requested_bytes
        self.max_bytes = max_bytes
        message = (
            f"the spool cannot admit a {requested_bytes}-byte download: "
            f"the budget is {max_bytes} bytes"
        )
        super().__init__(message)


class Spool:
    """One directory, its byte budget and its maximum file age.

    The root is created when the spool is built, because a fresh volume has no
    spool directory and the first boot must still start.
    """

    def __init__(
        self,
        *,
        root: Path,
        max_bytes: int,
        max_age_seconds: float,
        clock: Clock,
        logger: Logger,
    ) -> None:
        """Create the root and bind the two bounds and the two seams.

        Args:
            root: ``SPOOL_DIR``, the one writable directory.
            max_bytes: ``SPOOL_MAX_BYTES``, the byte budget of one admission.
            max_age_seconds: ``SPOOL_MAX_AGE_SECONDS``, the oldest file a sweep
                may remove is older than this.
            clock: The seam the sweeper reads "now" from.
            logger: The port the wipe and the refusal are reported on.

        """
        root.mkdir(parents=True, exist_ok=True)
        self._root = root.resolve()
        self._max_bytes = max_bytes
        self._max_age_seconds = max_age_seconds
        self._clock = clock
        self._logger = logger

    def usage_bytes(self) -> int:
        """Return the bytes every file under the root currently holds.

        Returns:
            The summed size of every regular file below the root.

        """
        return sum(path.stat().st_size for path in self._root.rglob("*") if path.is_file())

    def clear(self) -> int:
        """Remove every file under the root and report the bytes reclaimed.

        The boot calls this before the first claim, so it runs on the loop's
        thread and not inside it (conventions §7).

        Returns:
            The summed size of the files that were removed.

        """
        reclaimed = 0
        for path in self._root.rglob("*"):
            if not path.is_file():
                continue
            reclaimed += path.stat().st_size
            path.unlink(missing_ok=True)
        self._logger.info(SPOOL_CLEARED_EVENT, reclaimedBytes=reclaimed)
        return reclaimed

    def admit(self, size: int) -> None:
        """Refuse a download that would exceed the byte budget, before it starts.

        The bound is inclusive: a download that lands exactly on the budget fits.

        Args:
            size: The byte count the download declared.

        Raises:
            SpoolFull: When the spool's usage plus ``size`` would pass the budget.

        """
        if self.usage_bytes() + size <= self._max_bytes:
            return
        self._logger.log("warn", SPOOL_FULL_EVENT, requestedBytes=size, maxBytes=self._max_bytes)
        raise SpoolFull(requested_bytes=size, max_bytes=self._max_bytes)

    @asynccontextmanager
    async def hold(self, name: str) -> AsyncGenerator[Path]:
        """Yield one resolved path inside the root and remove it in a ``finally``.

        Success, an exception and a cancellation all take the same removal path,
        so a spool file has exactly one owner and no failure path leaks disk. The
        removal runs off the event loop (conventions §8).

        Args:
            name: A spool-relative name or an absolute path inside the root.

        Yields:
            The resolved destination; the file need not exist yet.

        Raises:
            SpoolPathRefused: When ``name`` resolves outside the root.

        """
        path = self._confine(name)
        try:
            yield path
        finally:
            await asyncio.to_thread(path.unlink, missing_ok=True)

    async def sweep(self) -> tuple[Path, ...]:
        """Remove one bounded batch of files older than the maximum age.

        The walk and the removals run off the event loop (conventions §8), and the
        age is measured on the injected clock against the file's mtime.

        Returns:
            The removed paths, at most ``SWEEP_BATCH`` of them.

        """
        return tuple(await asyncio.to_thread(self._take_stale))

    def _take_stale(self) -> list[Path]:
        """Remove up to one batch of stale files and return what went.

        Returns:
            The resolved paths that were removed, in walk order.

        """
        cutoff = self._clock.now().timestamp() - self._max_age_seconds
        taken: list[Path] = []
        for path in self._root.rglob("*"):
            if len(taken) >= SWEEP_BATCH:
                break
            if not path.is_file() or path.stat().st_mtime >= cutoff:
                continue
            path.unlink(missing_ok=True)
            taken.append(path.resolve())
        return taken

    def _confine(self, name: str) -> Path:
        """Resolve one destination inside the root, or refuse it.

        The check runs on the resolved path, so ``..`` cannot launder a name.

        Args:
            name: A spool-relative name or an absolute path.

        Returns:
            The resolved destination inside the root.

        Raises:
            SpoolPathRefused: When the destination normalises outside the root.

        """
        candidate = Path(name)
        resolved = (
            candidate.resolve() if candidate.is_absolute() else (self._root / candidate).resolve()
        )
        if not resolved.is_relative_to(self._root):
            raise SpoolPathRefused
        return resolved
