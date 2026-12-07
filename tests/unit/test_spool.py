"""U4-U7 — the spool: wiped at boot, bounded, swept, and never a place to resume.

Contract: `docs/CONVENTIONS.md` §7 — "**Processes are stateless.** Nothing that
cannot be rebuilt matters. The only local state is a bounded spool directory for
in-flight downloads, wiped at boot." — §9 (path traversal: a destination is
confined to the one writable directory), §8 (no blocking call on the loop: file
I/O goes through ``asyncio.to_thread``) and §6.2/§6.4 for the two lines.

``openpic_worker.runtime.spool`` does not exist yet; this file is the
specification it is written against (conventions §2, RED). It owns:

``Spool(*, root, max_bytes, max_age_seconds, clock, logger)``
    One directory, created if absent, and the two bounds from ``Settings``.

``clear() -> int``
    Remove every file under the root and return the bytes reclaimed; emits one
    ``info`` ``spool.cleared`` with ``reclaimedBytes`` and never a file name.

``hold(name)``
    An async context manager yielding the resolved path inside the root. It
    removes the file when the block ends — success, exception or cancellation —
    so a spool file has exactly one owner and no failure path leaks disk.

``admit(size) -> None``
    Refuse a download that would push the spool over ``max_bytes`` by raising
    ``SpoolFull``, after one ``warn`` ``pipeline.spool_full`` with
    ``requestedBytes`` and ``maxBytes``. ``SpoolFull.code`` is the retryable
    ``download_failed`` of the taxonomy, so the pipeline re-queues the item
    instead of dropping it.

``await sweep() -> tuple[Path, ...]``
    Remove at most ``SWEEP_BATCH`` files older than ``max_age_seconds`` on the
    injected clock, off the event loop, and return the paths removed.

``SpoolPathRefused`` (from ``ports.storage``) is the refusal for a name that
resolves outside the root.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING

import pytest
from fakes.clock import RecordingClock
from fixtures.api_values import FIXED_INSTANT
from fixtures.log_records import logged_text
from fixtures.shutdown import JournalSink, drained_payload, shutdown_logger
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.ports.storage import SpoolPathRefused
from openpic_worker.runtime.spool import (
    SPOOL_CLEARED_EVENT,
    SPOOL_FULL_EVENT,
    SWEEP_BATCH,
    Spool,
    SpoolFull,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The byte budget every spec starts from.
MAX_BYTES = 10

#: The age a spooled file may reach before the sweeper takes it, in seconds.
MAX_AGE_SECONDS = 3_600

#: One file's payload, whose length is the byte count the wipe reports.
FIVE_BYTES = b"12345"
SEVEN_BYTES = b"1234567"

#: How stale the sweep's fixture files are, in seconds either side of the bound.
STALE_SECONDS = 7_200
FRESH_SECONDS = 600


def spool_for(root: Path, *, sink: JournalSink, max_bytes: int = MAX_BYTES) -> Spool:
    """Build the spool under test over one root and the recording sink.

    Args:
        root: The one writable directory.
        sink: The sink the spool's lines are read from.
        max_bytes: The byte budget the spec measures.

    Returns:
        The wired spool.

    """
    return Spool(
        root=root,
        max_bytes=max_bytes,
        max_age_seconds=MAX_AGE_SECONDS,
        clock=RecordingClock(FIXED_INSTANT),
        logger=shutdown_logger(sink),
    )


def age(path: Path, seconds: int) -> None:
    """Set one file's modification time ``seconds`` before the fixed instant.

    Args:
        path: The file to age.
        seconds: How far into the past its mtime is placed.

    """
    stamp = FIXED_INSTANT.timestamp() - seconds
    os.utime(path, (stamp, stamp))


class TestTheBootWipe:
    """U4 — the spool is wiped at boot, and every file has one owner."""

    def test_the_boot_wipe_removes_every_file_and_reports_the_reclaimed_bytes(
        self, tmp_path: Path
    ) -> None:
        """Two files of 12 bytes together are gone and the line carries 12."""
        sink = JournalSink([])
        spool = spool_for(tmp_path, sink=sink)
        (tmp_path / "one.bin").write_bytes(FIVE_BYTES)
        (tmp_path / "nested").mkdir()
        (tmp_path / "nested" / "two.bin").write_bytes(SEVEN_BYTES)

        reclaimed = spool.clear()

        assert reclaimed == len(FIVE_BYTES) + len(SEVEN_BYTES), (
            f"the wipe reports every byte it reclaimed; got {reclaimed}"
        )
        assert [path for path in tmp_path.rglob("*") if path.is_file()] == [], (
            "no file may survive the boot wipe, or the container starts on a full volume"
        )
        assert spool.usage_bytes() == 0
        cleared = drained_payload(sink, SPOOL_CLEARED_EVENT)
        assert len(cleared) == 1, f"the boot wipe is one info line; got {cleared}"
        assert cleared[0]["level"] == "info"
        assert cleared[0]["reclaimedBytes"] == len(FIVE_BYTES) + len(SEVEN_BYTES), (
            f"the line carries the reclaimed byte count; got {cleared[0]}"
        )

    def test_the_boot_wipe_never_renders_a_file_name(self, tmp_path: Path) -> None:
        """A name derived from an object key never reaches a line (conventions §6.5)."""
        sink = JournalSink([])
        spool = spool_for(tmp_path, sink=sink)
        key_like = "images/ab12cd34ef56ab12cd34ef56ab12cd34.png"
        target = tmp_path / key_like
        target.parent.mkdir(parents=True)
        target.write_bytes(FIVE_BYTES)

        spool.clear()

        text = logged_text(sink)
        assert "ab12cd34ef56" not in text, (
            f"the wipe must report bytes, never a name derived from an object key; got {text}"
        )

    async def test_a_held_file_is_removed_when_the_block_succeeds(self, tmp_path: Path) -> None:
        """The success path leaves no file behind."""
        sink = JournalSink([])
        spool = spool_for(tmp_path, sink=sink)

        async with spool.hold("incoming.bin") as path:
            assert path == (tmp_path / "incoming.bin").resolve(), (
                f"the hold yields the resolved path inside the root; got {path}"
            )
            path.write_bytes(FIVE_BYTES)
            assert path.is_file()

        assert not (tmp_path / "incoming.bin").exists(), "a finished item removes its spool file"

    async def test_a_held_file_is_removed_when_the_block_raises(self, tmp_path: Path) -> None:
        """A failed item removes its spool file too, or a failure path leaks disk."""
        sink = JournalSink([])
        spool = spool_for(tmp_path, sink=sink)
        message = "the download failed"

        with pytest.raises(RuntimeError, match=message):
            async with spool.hold("incoming.bin") as path:
                path.write_bytes(FIVE_BYTES)
                raise RuntimeError(message)

        assert not (tmp_path / "incoming.bin").exists(), "a failed item removes its spool file"

    async def test_a_held_file_is_removed_when_the_block_is_cancelled(self, tmp_path: Path) -> None:
        """The shutdown path is a cancellation, so its file must go as well."""
        sink = JournalSink([])
        spool = spool_for(tmp_path, sink=sink)

        with pytest.raises(asyncio.CancelledError):
            async with spool.hold("incoming.bin") as path:
                path.write_bytes(FIVE_BYTES)
                raise asyncio.CancelledError

        assert not (tmp_path / "incoming.bin").exists(), (
            "a cancelled item removes its spool file, or the shutdown leaks the spool"
        )

    async def test_a_name_that_escapes_the_root_is_refused(self, tmp_path: Path) -> None:
        """A destination outside the one writable directory is a refusal."""
        root = tmp_path / "spool"
        sink = JournalSink([])
        spool = spool_for(root, sink=sink)

        with pytest.raises(SpoolPathRefused):
            async with spool.hold("../escape.bin"):
                pytest.fail("a refused destination must not reach the block")

        assert not (tmp_path / "escape.bin").exists(), "nothing is created outside the spool"


class TestTheByteBudget:
    """U6 — a download that cannot fit is refused, never silently dropped."""

    def test_a_download_that_would_exceed_the_budget_is_refused(self, tmp_path: Path) -> None:
        """Eight used of ten refuses three, with one warn and no new file."""
        sink = JournalSink([])
        spool = spool_for(tmp_path, sink=sink)
        (tmp_path / "already.bin").write_bytes(b"12345678")

        with pytest.raises(SpoolFull) as refusal:
            spool.admit(3)

        assert refusal.value.requested_bytes == 3
        assert refusal.value.max_bytes == MAX_BYTES
        assert [path.name for path in tmp_path.iterdir()] == ["already.bin"], (
            "the refusal is issued before the request exists, so nothing is written"
        )
        assert spool.usage_bytes() == 8, "the spool's usage is unchanged by a refusal"
        full = drained_payload(sink, SPOOL_FULL_EVENT)
        assert len(full) == 1, f"one warn per refusal; got {full}"
        assert full[0]["level"] == "warn"
        assert (full[0]["requestedBytes"], full[0]["maxBytes"]) == (3, MAX_BYTES), (
            f"the warn carries the requested size and the budget; got {full[0]}"
        )

    def test_the_refusal_is_the_retryable_download_failure_of_the_taxonomy(
        self, tmp_path: Path
    ) -> None:
        """The refusal re-queues the item instead of dropping it."""
        spool = spool_for(tmp_path, sink=JournalSink([]))
        (tmp_path / "already.bin").write_bytes(b"12345678")

        with pytest.raises(SpoolFull) as refusal:
            spool.admit(3)

        assert refusal.value.code is ErrorCode.download_failed, (
            f"a full spool is a download failure; got {refusal.value.code}"
        )
        assert refusal.value.retryable is True, (
            "the item is picked up later, never dropped, so the failure must be retryable"
        )

    def test_a_size_that_fits_the_budget_exactly_is_admitted(self, tmp_path: Path) -> None:
        """The bound is inclusive: two bytes may fill the last two of a ten-byte budget."""
        sink = JournalSink([])
        spool = spool_for(tmp_path, sink=sink)
        (tmp_path / "already.bin").write_bytes(b"12345678")

        spool.admit(2)

        assert drained_payload(sink, SPOOL_FULL_EVENT) == [], "a fitting download warns nothing"


class TestTheStaleSweeper:
    """U5 — a bounded sweeper takes the stale files and never blocks the loop."""

    async def test_a_file_older_than_the_maximum_age_is_removed_and_a_fresh_one_is_kept(
        self, tmp_path: Path
    ) -> None:
        """The age rule is the one the knob declares, on the injected clock."""
        spool = spool_for(tmp_path, sink=JournalSink([]))
        stale = tmp_path / "stale.bin"
        fresh = tmp_path / "fresh.bin"
        stale.write_bytes(FIVE_BYTES)
        fresh.write_bytes(FIVE_BYTES)
        age(stale, STALE_SECONDS)
        age(fresh, FRESH_SECONDS)

        removed = await spool.sweep()

        assert removed == (stale.resolve(),), (
            f"only the file past the maximum age is removed; got {removed}"
        )
        assert not stale.exists()
        assert fresh.is_file(), "a file inside the maximum age is still an in-flight download"

    async def test_the_sweeper_takes_at_most_one_batch_per_call(self, tmp_path: Path) -> None:
        """A huge backlog is drained a batch at a time, so one pass stays bounded."""
        spool = spool_for(tmp_path, sink=JournalSink([]))
        backlog = 2 * SWEEP_BATCH
        for index in range(backlog):
            path = tmp_path / f"stale-{index:03d}.bin"
            path.write_bytes(FIVE_BYTES)
            age(path, STALE_SECONDS)

        first = await spool.sweep()

        assert len(first) == SWEEP_BATCH, (
            f"one sweep removes one batch of {SWEEP_BATCH}; got {len(first)}"
        )
        assert spool.usage_bytes() == (backlog - SWEEP_BATCH) * len(FIVE_BYTES)

        second = await spool.sweep()

        assert len(second) == SWEEP_BATCH
        assert set(first).isdisjoint(second), "a batch never repeats a path the last one took"

    async def test_the_sweep_does_not_block_the_event_loop(self, tmp_path: Path) -> None:
        """A concurrent task keeps running while the sweeper walks the directory."""
        spool = spool_for(tmp_path, sink=JournalSink([]))
        for index in range(2 * SWEEP_BATCH):
            path = tmp_path / f"stale-{index:03d}.bin"
            path.write_bytes(FIVE_BYTES)
            age(path, STALE_SECONDS)
        ticks = [0]

        async def tick() -> None:
            """Count one turn of the event loop per yield."""
            while True:
                ticks[0] += 1
                await asyncio.sleep(0)

        ticker = asyncio.create_task(tick(), name="ticker")
        try:
            await asyncio.sleep(0)
            before = ticks[0]
            await spool.sweep()
            after = ticks[0]
        finally:
            ticker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await ticker

        assert after > before, (
            "the sweeper must hand its file I/O off the loop (conventions §8), so another "
            f"task runs while it works; the ticker advanced {after - before} turns"
        )


class TestStatelessness:
    """U7 — a restart needs nothing the previous process left behind."""

    async def test_a_restart_over_the_same_root_needs_nothing_local(self, tmp_path: Path) -> None:
        """A killed item leaves no file, and a fresh spool starts from zero bytes."""
        sink = JournalSink([])
        first = spool_for(tmp_path, sink=sink)

        with pytest.raises(asyncio.CancelledError):
            async with first.hold("killed.bin") as path:
                path.write_bytes(FIVE_BYTES)
                raise asyncio.CancelledError

        restarted_sink = JournalSink([])
        restarted = spool_for(tmp_path, sink=restarted_sink)

        assert restarted.usage_bytes() == 0, (
            "a kill during an item must leave nothing that a resume could depend on"
        )
        assert restarted.clear() == 0, "the boot wipe of a clean root reclaims nothing"
        cleared = drained_payload(restarted_sink, SPOOL_CLEARED_EVENT)
        assert [payload["reclaimedBytes"] for payload in cleared] == [0], (
            f"the wipe still reports one line, with zero bytes; got {cleared}"
        )

    def test_the_boot_wipe_creates_a_root_that_does_not_exist(self, tmp_path: Path) -> None:
        """A fresh volume has no spool directory, and the boot must still start."""
        root = tmp_path / "not-created"
        sink = JournalSink([])
        spool = spool_for(root, sink=sink)

        assert root.is_dir(), "the spool creates its root, or the first boot on a volume fails"
        assert spool.clear() == 0
        cleared = drained_payload(sink, SPOOL_CLEARED_EVENT)
        assert [payload["reclaimedBytes"] for payload in cleared] == [0], (
            f"an empty spool still reports one line, with zero bytes; got {cleared}"
        )
