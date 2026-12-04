"""U5 to U7, U9 and U10 — renewal at a third of the lease, and abandonment on loss.

Contract: `docs/API Contract.md` §10.3.1 — "For items expected to exceed
``leaseMinutes``, the worker extends ``leaseExpiresAt`` every ``leaseMinutes / 3``.
A renewal whose filter includes ``processing.workerId == self`` and matches zero
documents means **the lease was reclaimed by the sweep** — the worker must
abandon the item immediately without writing results (``lease_lost``). Writing
results after losing a lease is how duplicate faces appear." — plus
`docs/CONVENTIONS.md` §1.2 (a renewal writes ``processing.leaseExpiresAt`` and
nothing else), §3 (an injected clock; no real waiting), §6.2 (``lease lost`` is a
``warn``), §6.4 (``pipeline.lease_lost``), §7 (``leaseMinutes`` and
``maxAttempts`` come from the configuration channel), §8 (structured concurrency:
"a crashed task cancels its group"; cancellation is never swallowed) and §8.1
(``lease_lost`` is "abandon silently, write nothing").

The module under test is ``openpic_worker.pipeline.lease``, and the contract it
pins is:

- ``renew_lease(repository, envelope, *, config, worker_id)`` moves the expiry to
  the handle's injected instant plus ``config.lease_minutes`` and answers whether
  the row still carried this worker's lease; its filter names the item, the event
  and ``processing.workerId`` equal to this worker;
- ``LeaseGuard(*, repository, envelope, worker_id, attempt, clock, config,
  logger)`` renews on ``config.lease_minutes * 60 / 3`` from the injected clock,
  exposes ``lost``, and ``renew_once()`` raises ``LeaseLostError`` — whose ``code``
  is ``ErrorCode.lease_lost`` — the moment a renewal matches nothing;
- a lost lease is one ``warn pipeline.lease_lost`` carrying ``itemId``, ``kind``
  and ``attempt`` and nothing else: the item is neither reported nor re-queued,
  because the sweep owns it from that instant;
- a lost lease stops the item's own work before its result write, and the arm that
  swallows the cancellation and writes anyway is refused by name
  (``ResultWriteAfterLeaseLostError``), so "zero writes after the flag" cannot pass
  because the write path was unreachable;
- the loop renews again on **every** interval — two intervals produce two renewal
  writes — and a zero-match renewal inside the loop escapes as ``LeaseLostError``
  instead of being logged and waited over;
- the renewal task never outlives its item: it stops on its ``stop`` event, a
  cancellation propagates unchanged, and no task is left behind;
- no lease length and no attempt ceiling is a literal, and neither module reads
  ``Settings``;
- the report guard reads **both** pinned modules, so a silent claim skip has no
  report path either (U2): the same forbidden-import and forbidden-name scan that
  pins the lease-lost path applies to ``pipeline/claim.py``, and a synthetic
  module carrying either shape proves the scan still bites.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import ast
import asyncio
import re
from contextlib import suppress
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
from bson import ObjectId
from fakes.clock import BlockingClock, RecordingClock, SteppingClock
from fakes.lease_probe import ResultWriteAfterLeaseLostError, WriteSpy
from fixtures.claim_builders import (
    INSTANT,
    LEASE_MINUTES,
    WORKER_ID,
    ClaimEnvironment,
    claim_environment,
    collection_for,
    seed_document,
)
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.pipeline.lease import LeaseGuard, LeaseLostError, renew_lease

if TYPE_CHECKING:
    from pathlib import Path

    from openpic_worker.runtime.clock import Clock

pytestmark = pytest.mark.unit

#: The configured window, as the timedelta a renewal writes.
LEASE_WINDOW = timedelta(minutes=LEASE_MINUTES)

#: The write the item attempts once its lease settles: the duplicate-face path.
WRITE_LABEL = "face-upsert"

#: A hang guard, never a synchronisation device. The measured path returns in
#: milliseconds; this bound turns "the lease-lost path never abandoned the item"
#: into a named failure instead of a parked suite.
ABANDON_TIME_LIMIT_SECONDS = 5.0

#: The modules this specification pins, relative to ``src/openpic_worker``.
LEASE_MODULES = ("pipeline/claim.py", "pipeline/lease.py")

#: The names a lease-lost path must never reach: a report client or a queue.
FORBIDDEN_NAMES = frozenset(
    {"ReportBatcher", "ReportClient", "QueuePort", "ack", "enqueue", "nack"}
)

#: The packages that would let a pinned module report or re-queue an item.
FORBIDDEN_IMPORTS = (
    "openpic_worker.adapters.api.report",
    "openpic_worker.adapters.queue",
    "openpic_worker.ports.queue",
)

#: The synthetic module the import channel must report: the typed report client,
#: imported and called. This is the shape the boundary guard in
#: ``test_report_only_boundary.py`` cannot see — it publishes through
#: ``ReportClient.report``, names no ``post_signed`` and addresses no route
#: literally — so only this scan reports it.
PLANTED_REPORT_CLIENT_SOURCE = (
    "from openpic_worker.adapters.api.report import ReportBatcher, ReportClient\n"
    "\n"
    "\n"
    "async def report_the_skip(\n"
    "    client: ReportClient, batcher: ReportBatcher, request: object\n"
    ") -> object:\n"
    "    batcher.add(request)\n"
    "    return await client.report(request)\n"
)

#: The synthetic module the names channel must report: it mentions the batcher
#: without importing it, so a scan that only read imports would leave it green.
PLANTED_REPORT_NAME_SOURCE = (
    "async def report_the_skip(batcher: ReportBatcher, request: object) -> object:\n"
    "    return await batcher.flush(request)\n"
)

#: The synthetic module the import channel must report although it names no
#: forbidden root itself: the submodule is imported from its parent package, so
#: the module of the ``ImportFrom`` is ``openpic_worker.adapters.api`` and the
#: imported name is what completes the report root. This is the shape ``from
#: openpic_worker.adapters.api import report`` produces after a refactor.
PLANTED_SIBLING_IMPORT_SOURCE = (
    "from openpic_worker.adapters.api import report\n"
    "\n"
    "\n"
    "def report_module() -> object:\n"
    "    return report\n"
)

#: The synthetic module the names channel must report without any import: the
#: batcher is reached as an attribute, so it is an ``ast.Attribute`` and never an
#: ``ast.Name``. This is the reference a module makes after importing the parent
#: package, and the import channel cannot see it because the parent is no root.
PLANTED_REPORT_ATTRIBUTE_SOURCE = (
    "async def report_the_skip(report: object, request: object) -> object:\n"
    "    return await report.ReportBatcher().add(request)\n"
)

#: The control the names and import channels must leave alone: a docstring and a
#: string literal spell the report path without referencing it. Prose is a
#: constant, not an import and not an attribute, so a scan that reported these
#: would refuse a module that can reach nothing.
PLANTED_REPORT_PROSE_SOURCE = (
    '"""A module that only talks about report.ReportBatcher and never reaches it."""\n'
    "\n"
    'NOTE = "from openpic_worker.adapters.api import report; report.ReportBatcher"\n'
    "\n"
    "\n"
    "def describe() -> str:\n"
    '    """Return the prose, naming ReportClient and a queue ack without a client."""\n'
    "    return NOTE\n"
)

#: A module-level name that would make a lease window or an attempt ceiling a knob.
_KNOB_NAME = re.compile(r"(?i)(lease|attempt|interval)")


@pytest.fixture
def environment() -> ClaimEnvironment:
    """Return one event-image item, queued and unleased.

    Returns:
        The item a lease spec drives.

    """
    return claim_environment()


async def renew(environment: ClaimEnvironment) -> bool:
    """Run one renewal through the module's own entry point.

    Args:
        environment: The item under test.

    Returns:
        ``True`` when the row still carried this worker's lease.

    """
    return await renew_lease(
        environment.repository,
        environment.envelope,
        config=environment.config,
        worker_id=WORKER_ID,
    )


def guard_for(
    environment: ClaimEnvironment,
    *,
    clock: Clock | None = None,
    attempt: int = 1,
) -> LeaseGuard:
    """Build the one renewal task an item holds its lease through.

    Args:
        environment: The item under test.
        clock: The cadence clock; a recording clock when unset.
        attempt: The attempt count the claimed document reported.

    Returns:
        The guard the item's task group supervises.

    """
    return LeaseGuard(
        repository=environment.repository,
        envelope=environment.envelope,
        worker_id=WORKER_ID,
        attempt=attempt,
        clock=clock if clock is not None else RecordingClock(INSTANT),
        config=environment.config,
        logger=environment.logger,
    )


class TestOneRenewal:
    """U5 — the filter names this worker, the update moves the expiry only."""

    async def test_the_renewal_filter_names_the_item_and_the_worker(
        self, environment: ClaimEnvironment
    ) -> None:
        """A renewal may only extend a lease this worker still holds.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        await renew(environment)

        collection = collection_for(environment.envelope.kind)
        calls = environment.database.collections[collection].calls
        assert len(calls) == 1, f"one renewal is one write, got {len(calls)}"
        assert calls[0].collection == collection
        criteria = dict(calls[0].filter)
        assert criteria["tenantId"] == environment.envelope.tenant_id
        assert criteria["_id"] == ObjectId(environment.envelope.id)
        assert criteria["eventId"] == ObjectId(environment.envelope.event_id)
        assert criteria["processing.workerId"] == WORKER_ID, (
            "a renewal whose filter omits the worker would extend another worker's lease; got "
            f"{criteria!r}"
        )

    async def test_the_renewal_update_only_moves_the_expiry(
        self, environment: ClaimEnvironment
    ) -> None:
        """A renewal writes one field: rewriting the claim fields is a second claim.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        await renew(environment)

        collection = collection_for(environment.envelope.kind)
        update = environment.database.collections[collection].calls[0].update
        assert update is not None
        assert dict(update) == {"$set": {"processing.leaseExpiresAt": INSTANT + LEASE_WINDOW}}, (
            f"a renewal moves the expiry and nothing else, got {dict(update)!r}"
        )

    async def test_a_renewal_that_matches_answers_true(self, environment: ClaimEnvironment) -> None:
        """A row that still carries this worker's lease is a held lease.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        assert await renew(environment) is True

    async def test_a_renewal_that_matches_nothing_answers_false(
        self, environment: ClaimEnvironment
    ) -> None:
        """A zero-match renewal is the sweep's reclaim, reported as a false.

        Args:
            environment: The item under test.

        """
        assert await renew(environment) is False

    async def test_the_renewed_instant_is_the_injected_clock(
        self, environment: ClaimEnvironment
    ) -> None:
        """The expiry is the handle's injected instant plus the configured window.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        await renew(environment)

        collection = collection_for(environment.envelope.kind)
        update = environment.database.collections[collection].calls[0].update
        assert update is not None
        set_fields = dict(update)["$set"]
        assert isinstance(set_fields, dict)
        expiry = set_fields["processing.leaseExpiresAt"]
        assert expiry == INSTANT + LEASE_WINDOW, (
            f"the renewal instant is the injected clock plus the window, got {expiry!r}"
        )
        assert expiry.utcoffset() == timedelta(0), f"a lease instant is aware UTC, got {expiry!r}"

    @pytest.mark.parametrize("lease_minutes", [3, LEASE_MINUTES, 20])
    async def test_the_renewal_window_comes_from_the_live_configuration(
        self, lease_minutes: int
    ) -> None:
        """Two channel values yield two windows, so neither is a literal.

        Args:
            lease_minutes: The window the live configuration carries.

        """
        environment = claim_environment(lease_minutes=lease_minutes)
        seed_document(environment)

        await renew(environment)

        collection = collection_for(environment.envelope.kind)
        update = environment.database.collections[collection].calls[0].update
        assert update is not None
        set_fields = dict(update)["$set"]
        assert isinstance(set_fields, dict)
        assert set_fields["processing.leaseExpiresAt"] == INSTANT + timedelta(
            minutes=lease_minutes
        ), (
            "the renewal window is the configuration channel's leaseMinutes, not a literal; "
            f"got {set_fields['processing.leaseExpiresAt']!r} for {lease_minutes} minutes"
        )


class TestTheRenewalCadence:
    """U5 — one renewal every third of the lease, from the injected clock."""

    @pytest.mark.parametrize("lease_minutes", [3, LEASE_MINUTES, 20])
    def test_the_interval_is_a_third_of_the_lease(self, lease_minutes: int) -> None:
        """The renewal delay is the window divided by three, in seconds.

        Args:
            lease_minutes: The window the live configuration carries.

        """
        environment = claim_environment(lease_minutes=lease_minutes)

        guard = guard_for(environment)

        assert guard.renewal_interval_seconds == lease_minutes * 60 / 3, (
            "the renewal is scheduled at leaseMinutes / 3, got "
            f"{guard.renewal_interval_seconds!r} for {lease_minutes} minutes"
        )

    async def test_the_loop_waits_the_interval_before_it_renews(
        self, environment: ClaimEnvironment
    ) -> None:
        """The loop sleeps on the injected clock, then renews, until it is stopped.

        Args:
            environment: The item under test.

        """
        seed_document(environment)
        clock = BlockingClock(INSTANT)
        guard = guard_for(environment, clock=clock)
        stop = asyncio.Event()

        renewal = asyncio.create_task(guard.run(stop=stop))
        await clock.entered.wait()
        assert clock.sleeps == [LEASE_MINUTES * 60 / 3], (
            f"the first wait is one third of the lease, got {clock.sleeps}"
        )
        stop.set()
        clock.release.set()
        await asyncio.wait_for(renewal, timeout=ABANDON_TIME_LIMIT_SECONDS)
        assert renewal.done() and not renewal.cancelled()

    async def test_the_loop_renews_again_on_the_next_interval(
        self, environment: ClaimEnvironment
    ) -> None:
        """Two intervals produce two renewal writes: a long item stays leased.

        A loop that renews once and then only waits is indistinguishable from a
        correct one when the item stops at its first wait. That is the failure this
        row exists for: the lease expires mid-item, the sweep reclaims the row, and
        the worker goes on to write results it no longer owns.

        Args:
            environment: The item under test.

        """
        seed_document(environment)
        clock = SteppingClock(INSTANT)
        guard = guard_for(environment, clock=clock)
        stop = asyncio.Event()
        interval = LEASE_MINUTES * 60 / 3
        collection = collection_for(environment.envelope.kind)
        calls = environment.database.collections[collection].calls

        renewal = asyncio.create_task(guard.run(stop=stop))
        after_first = -1
        after_second = -1
        try:
            await asyncio.wait_for(clock.wait_for_wait(1), timeout=ABANDON_TIME_LIMIT_SECONDS)
            clock.release(1)
            await asyncio.wait_for(clock.wait_for_wait(2), timeout=ABANDON_TIME_LIMIT_SECONDS)
            after_first = len(calls)
            clock.release(2)
            await asyncio.wait_for(clock.wait_for_wait(3), timeout=ABANDON_TIME_LIMIT_SECONDS)
            after_second = len(calls)
        except TimeoutError:
            renewal.cancel()
            with suppress(asyncio.CancelledError):
                await renewal
            pytest.fail(
                "the renewal loop never reached its next interval, so a long item loses its "
                "lease part-way through: the sweep would reclaim a live row and this worker "
                f"would then write results it no longer owns; delays seen: {clock.sleeps}"
            )

        stop.set()
        clock.release(3)
        try:
            await asyncio.wait_for(renewal, timeout=ABANDON_TIME_LIMIT_SECONDS)
        except TimeoutError:
            renewal.cancel()
            with suppress(asyncio.CancelledError):
                await renewal
            pytest.fail(
                "the renewal loop ignored its item's stop signal, so the task would outlive "
                f"the item; delays seen: {clock.sleeps}"
            )

        assert after_first == 1, (
            "one interval is one renewal: after the first wait the row must carry exactly one "
            f"renewal write, got {after_first}"
        )
        assert after_second == 2, (
            "the lease must be extended again on the second interval; after two intervals the "
            f"row carries {after_second} renewal write(s) — a single renewal lets the lease "
            "expire while the item is still processing"
        )
        assert clock.sleeps == [interval, interval, interval], (
            f"every wait is one third of the lease, got {clock.sleeps}"
        )
        assert renewal.done() and not renewal.cancelled()


class TestALostLeaseAbandonsTheItem:
    """U6 — the correctness gate: a lost lease cancels the item before any write."""

    async def test_the_write_probe_refuses_a_write_after_the_loss(self) -> None:
        """Calibration: the probe bites, so "zero writes" cannot pass vacuously."""
        spy = WriteSpy()
        await spy.write(WRITE_LABEL)
        spy.lease_lost()

        with pytest.raises(ResultWriteAfterLeaseLostError) as caught:
            await spy.write(WRITE_LABEL)

        assert caught.value.label == WRITE_LABEL
        assert spy.writes == [WRITE_LABEL], (
            "the write made while the lease still held is recorded; the late one is not"
        )

    async def test_a_zero_match_renewal_sets_the_flag_and_raises(
        self, environment: ClaimEnvironment
    ) -> None:
        """A reclaimed row sets ``lost`` and raises, so the group can cancel.

        Args:
            environment: The item under test.

        """
        guard = guard_for(environment)

        with pytest.raises(LeaseLostError) as caught:
            await guard.renew_once()

        assert caught.value.code is ErrorCode.lease_lost, (
            f"the abandonment carries the taxonomy's lease_lost code, got {caught.value.code!r}"
        )
        assert guard.lost is True, "a zero-match renewal must set the lease-lost flag"
        operations = [call.operation for call in environment.database.calls()]
        assert operations == ["update_one"], (
            f"the loss writes nothing beyond the failed renewal, got {operations}"
        )

    async def test_a_zero_match_renewal_escapes_the_loop_as_the_loss(
        self, environment: ClaimEnvironment
    ) -> None:
        """Inside the loop, a reclaimed row ends the item as ``LeaseLostError``.

        The row is absent, so the first renewal after one interval matches nothing.
        A loop that logs the loss and goes back to waiting leaves the item running
        with no lease behind it — the exact duplicate-face window this card closes.
        The loss must leave the loop as an exception, which is what cancels the
        item's task group.

        Args:
            environment: The item under test.

        """
        clock = SteppingClock(INSTANT)
        guard = guard_for(environment, clock=clock)
        stop = asyncio.Event()

        renewal = asyncio.create_task(guard.run(stop=stop))
        try:
            await asyncio.wait_for(clock.wait_for_wait(1), timeout=ABANDON_TIME_LIMIT_SECONDS)
            clock.release(1)
        except TimeoutError:
            renewal.cancel()
            with suppress(asyncio.CancelledError):
                await renewal
            pytest.fail(
                "the renewal loop never reached its first wait, so the loss below was never "
                f"exercised; delays seen: {clock.sleeps}"
            )

        failure: LeaseLostError | None = None
        try:
            await asyncio.wait_for(renewal, timeout=ABANDON_TIME_LIMIT_SECONDS)
        except TimeoutError:
            renewal.cancel()
            with suppress(asyncio.CancelledError):
                await renewal
            pytest.fail(
                "the renewal loop swallowed the lost lease and kept waiting: a zero-match "
                "renewal must escape as LeaseLostError so the item's task group is cancelled; "
                f"after the delays {clock.sleeps} the guard still reports lost={guard.lost}"
            )
        except LeaseLostError as raised:
            failure = raised

        assert failure is not None, (
            "the renewal loop returned instead of abandoning the item: a zero-match renewal "
            "must escape as LeaseLostError, because the sweep owns the row from that instant"
        )
        assert failure.item_id == environment.envelope.id
        assert failure.code is ErrorCode.lease_lost
        assert guard.lost is True, "the loop's loss must leave the lease-lost flag set"
        assert clock.sleeps == [LEASE_MINUTES * 60 / 3], (
            f"the loop stops at the loss rather than waiting again, got the delays {clock.sleeps}"
        )
        assert [record.event for record in environment.sink.records] == ["pipeline.lease_lost"], (
            "the loss is one warn line and nothing else, got "
            f"{[record.event for record in environment.sink.records]}"
        )
        assert renewal.done() and not renewal.cancelled()

    async def test_the_lost_lease_stops_the_item_before_its_result_write(
        self, environment: ClaimEnvironment
    ) -> None:
        """The in-flight item is stopped, so the duplicate-face write never runs.

        This is the failure mode the card exists for: a worker that keeps writing
        after the sweep reclaimed the row duplicates every face it touches. The arm
        below swallows the cancellation to run its own cleanup — as a real arm does
        — and then honours the flag, so the write is reachable *only* when the guard
        stopped the work without flagging the loss first, or refused it: both are
        failures, and both are reported by name.

        Args:
            environment: The item under test.

        """
        guard = guard_for(environment)
        spy = WriteSpy()
        work_cancelled = asyncio.Event()

        async def item_work() -> None:
            """Stand in for the item's in-flight processing."""
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                work_cancelled.set()
            if guard.lost:
                spy.lease_lost()
                return
            await spy.write(WRITE_LABEL)

        async def item() -> None:
            """Run the item as the arm does: the renewal beside its own work."""
            async with asyncio.TaskGroup() as group:
                group.create_task(guard.renew_once())
                group.create_task(item_work())

        group_error: BaseExceptionGroup[BaseException] | None = None
        try:
            await asyncio.wait_for(item(), timeout=ABANDON_TIME_LIMIT_SECONDS)
        except TimeoutError:
            pytest.fail(
                "the lost lease never cancelled the item's task group: the in-flight work is "
                "still parked, so its result write would now race the sweep and duplicate a face"
            )
        except BaseExceptionGroup as raised:
            group_error = raised

        assert group_error is not None, (
            "a lost lease must abandon the item's task group, not let it finish"
        )
        assert group_error.subgroup(LeaseLostError) is not None, (
            f"the group's failure is the loss, got {group_error.exceptions!r}"
        )
        assert group_error.subgroup(ResultWriteAfterLeaseLostError) is None, (
            "a result write arrived after the lease was lost, which duplicates faces: "
            f"{group_error.exceptions!r}"
        )
        assert spy.writes == [], (
            "a result write arrived after the lease was lost, which duplicates every face it "
            f"touches; the probe recorded {spy.writes}"
        )
        assert work_cancelled.is_set(), "the item's in-flight work must be cancelled"
        assert guard.lost is True, "the abandonment must leave the lease-lost flag set"

    async def test_the_probe_refuses_the_write_of_an_arm_that_honours_the_flag(
        self, environment: ClaimEnvironment
    ) -> None:
        """Calibration of the probe, not of the abandonment.

        This row makes no claim about whether a loss cancels the item's group — the
        row above is that assertion, and it is the one that fails when a guard logs
        and flags a loss without abandoning the item. Its one job is to prove that
        the refusal which ``subgroup(ResultWriteAfterLeaseLostError) is None`` above
        would surface really exists, with the exact message, so "zero writes" can
        never pass because the probe was silent. The arm below is the duplicate-face
        path itself: it reads the flag the guard set and then writes.

        Its only dependence is stated, not hidden behind a timeout: a zero-match
        ``renew_once`` sets ``lost`` and raises, which is pinned by the row above
        it. The arm then writes anyway, and the probe must refuse that write.

        Args:
            environment: The item under test.

        """
        guard = guard_for(environment)
        spy = WriteSpy()

        with pytest.raises(LeaseLostError):
            await guard.renew_once()

        async def honour_the_flag_then_write() -> None:
            """Do what a real arm does after its cancellation, then write anyway."""
            if guard.lost:
                spy.lease_lost()
            await spy.write(WRITE_LABEL)

        with pytest.raises(ResultWriteAfterLeaseLostError) as caught:
            await honour_the_flag_then_write()

        assert caught.value.label == WRITE_LABEL
        expected = "a result write arrived after the lease was lost: face-upsert"
        assert str(caught.value) == expected, (
            "the refusal names the write, so a duplicate-face regression reports itself; got "
            f"{str(caught.value)!r}"
        )
        assert spy.writes == [], (
            "the refused write is never recorded, so a bare list would have hidden it"
        )


class TestALeaseLostItemIsNeitherReportedNorRequeued:
    """U7 — the sweep owns the item: one warn line, and no other action."""

    async def test_the_only_action_is_one_warn_line_with_the_ids_and_the_attempt(
        self, environment: ClaimEnvironment
    ) -> None:
        """The abandonment is one ``warn pipeline.lease_lost`` and nothing else.

        Args:
            environment: The item under test.

        """
        guard = guard_for(environment, attempt=3)

        with pytest.raises(LeaseLostError):
            await guard.renew_once()

        assert len(environment.sink.records) == 1, (
            f"a lost lease is one line, got {[record.event for record in environment.sink.records]}"
        )
        record = environment.sink.records[0]
        assert record.level == "warn", (
            f"a lost lease is a warn (conventions §6.2), got {record.level!r}"
        )
        assert record.event == "pipeline.lease_lost"
        assert set(record.model_dump(exclude_none=True)) == {
            "ts",
            "level",
            "event",
            "traceId",
            "workerId",
            "tenantId",
            "eventId",
            "kind",
            "itemId",
            "attempt",
        }, (
            "the lease-lost line carries the ids and the attempt only: no result, no payload "
            f"and no error text from the abandoned work; got {record.model_dump()}"
        )
        assert record.item_id == environment.envelope.id
        assert record.kind == "event_image"
        assert record.attempt == 3
        assert record.err is None

    async def test_a_second_renewal_after_the_loss_adds_no_second_line(
        self, environment: ClaimEnvironment
    ) -> None:
        """The flag is a state, so a repeated check cannot add warn noise.

        Args:
            environment: The item under test.

        """
        guard = guard_for(environment)

        with pytest.raises(LeaseLostError):
            await guard.renew_once()
        with pytest.raises(LeaseLostError):
            await guard.renew_once()

        assert len(environment.sink.records) == 1, (
            "one lost lease is one line, got "
            f"{[record.event for record in environment.sink.records]}"
        )

    @pytest.mark.parametrize("relative", LEASE_MODULES)
    def test_the_pinned_module_names_no_report_and_no_queue_client(
        self, repo_root: Path, relative: str
    ) -> None:
        """Neither pinned module can report or re-queue, because it reaches neither.

        The claim's silent skip is the half U2 leaves unmeasured by the runtime
        rows above: a ``None`` result that quietly published a report would raise
        nothing and log nothing above ``debug``. The scan is structural, so it
        holds for ``pipeline/claim.py`` and ``pipeline/lease.py`` alike.

        Args:
            repo_root: The checkout under test.
            relative: The pinned module, relative to ``src/openpic_worker``.

        """
        tree = ast.parse(
            (repo_root / "src" / "openpic_worker" / relative).read_text(encoding="utf-8")
        )
        imports = _forbidden_imports(tree)
        names = _forbidden_names(tree)

        assert imports == [], (
            f"{relative} must reach neither the report route nor a queue: a module that can "
            "would publish an item this worker no longer owns — an abandoned lease, or a "
            f"claim it skipped; got {imports}"
        )
        assert names == [], (
            f"{relative} must name no client, no broker and no acknowledgement verb; got {names}"
        )


class TestTheReportGuardBites:
    """U2 and U7 — a planted report path is reported, so the guard is not vacuous.

    The real-tree rows above only say the two pinned modules carry no report path
    today. A scan whose import or name reader had stopped matching would keep them
    green forever, so each channel is measured against a synthetic module shaped
    like the violation it exists to refuse: the typed report client imported and
    called, a bare ``ReportBatcher`` name, a submodule imported from its parent
    package, and a batcher reached as an attribute. These rows are calibrations,
    not claims about the shipped modules. The prose row is the control: a
    docstring and a string literal spell the same path without reaching it, and a
    scan that reported them would refuse a module that can reach nothing.
    """

    def test_a_planted_report_client_import_is_reported(self) -> None:
        """The import channel reports the typed report client by name."""
        tree = ast.parse(PLANTED_REPORT_CLIENT_SOURCE, filename="planted_report_client.py")
        imports = _forbidden_imports(tree)
        names = _forbidden_names(tree)

        assert imports == ["openpic_worker.adapters.api.report"], (
            "a module importing the typed report client publishes without naming post_signed, "
            f"so the import channel is the only one that sees it; got {imports}"
        )
        assert names == ["ReportBatcher", "ReportClient"], (
            f"the planted module names both report types; got {names}"
        )

    def test_a_planted_report_batcher_name_is_reported(self) -> None:
        """The names channel reports a module that only mentions the batcher."""
        tree = ast.parse(PLANTED_REPORT_NAME_SOURCE, filename="planted_report_name.py")
        imports = _forbidden_imports(tree)
        names = _forbidden_names(tree)

        assert imports == [], (
            "the planted module imports nothing, so this row measures the names channel alone: "
            f"got {imports}"
        )
        assert names == ["ReportBatcher"], (
            "a module that names the batcher can report an item whether or not it imported the "
            f"client; got {names}"
        )

    def test_a_sibling_submodule_import_is_reported(self) -> None:
        """A submodule imported from its parent package completes a forbidden root.

        ``from openpic_worker.adapters.api import report`` matches no forbidden
        root in the ``ImportFrom`` module — the parent package is not one — so the
        import channel has to read the imported name too.
        """
        tree = ast.parse(PLANTED_SIBLING_IMPORT_SOURCE, filename="planted_sibling_import.py")
        imports = _forbidden_imports(tree)
        names = _forbidden_names(tree)

        assert imports == ["openpic_worker.adapters.api.report"], (
            "the parent package is not a forbidden root, so the imported submodule is the only "
            f"thing that completes one; got {imports}"
        )
        assert names == [], (
            f"the planted module imports the submodule and names no client type; got {names}"
        )

    def test_a_planted_report_attribute_access_is_reported(self) -> None:
        """The batcher reached as an attribute is an ``ast.Attribute``, not a ``Name``."""
        tree = ast.parse(PLANTED_REPORT_ATTRIBUTE_SOURCE, filename="planted_report_attribute.py")
        imports = _forbidden_imports(tree)
        names = _forbidden_names(tree)

        assert imports == [], (
            "the planted module imports nothing, so this row measures the names channel alone: "
            f"got {imports}"
        )
        assert names == ["ReportBatcher"], (
            "the batcher is reached as an attribute, not as a bare name, so a scan that walked "
            f"only ast.Name would leave this module green; got {names}"
        )

    def test_a_docstring_or_string_literal_naming_the_report_path_is_not_reported(self) -> None:
        """Prose is a constant, not a reference, so the scan must leave it alone."""
        tree = ast.parse(PLANTED_REPORT_PROSE_SOURCE, filename="planted_report_prose.py")
        imports = _forbidden_imports(tree)
        names = _forbidden_names(tree)

        assert imports == [], f"a string literal is not an import; got {imports}"
        assert names == [], f"a docstring is not a name; got {names}"


class TestTheRenewalTaskDoesNotOutliveItsItem:
    """U9 — no leaked task, no pending-task warning, cancellation never swallowed."""

    async def test_the_renewal_task_is_gone_when_the_item_finishes(
        self, environment: ClaimEnvironment
    ) -> None:
        """The item's stop leaves no live task and no unretrieved-task report.

        Args:
            environment: The item under test.

        """
        seed_document(environment)
        clock = BlockingClock(INSTANT)
        guard = guard_for(environment, clock=clock)
        stop = asyncio.Event()
        baseline = asyncio.all_tasks()
        loop = asyncio.get_running_loop()
        reported: list[str] = []
        previous_handler = loop.get_exception_handler()

        def record(_loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
            """Record one report the loop would otherwise print.

            Args:
                _loop: The loop that reported, unused.
                context: The report's context, whose ``message`` is recorded.

            """
            reported.append(str(context.get("message")))

        loop.set_exception_handler(record)
        renewal = asyncio.create_task(guard.run(stop=stop))
        try:
            await clock.entered.wait()
            stop.set()
            clock.release.set()
            await asyncio.wait_for(renewal, timeout=ABANDON_TIME_LIMIT_SECONDS)
        finally:
            loop.set_exception_handler(previous_handler)

        assert renewal.done() and not renewal.cancelled(), (
            "the renewal returns when its item finishes, rather than being torn down"
        )
        leaked = [
            task for task in asyncio.all_tasks() - baseline if task is not asyncio.current_task()
        ]
        assert leaked == [], f"the item leaked {len(leaked)} task(s) past its own end"
        assert reported == [], f"the loop reported a task problem: {reported}"

    async def test_cancelling_the_renewal_propagates(self, environment: ClaimEnvironment) -> None:
        """A cancelled item stops its renewal; the renewal never absorbs the cancel.

        Args:
            environment: The item under test.

        """
        clock = BlockingClock(INSTANT)
        guard = guard_for(environment, clock=clock)
        stop = asyncio.Event()

        renewal = asyncio.create_task(guard.run(stop=stop))
        await clock.entered.wait()
        renewal.cancel()

        with pytest.raises(asyncio.CancelledError):
            await renewal
        assert renewal.cancelled() is True


class TestTheValuesComeFromTheChannel:
    """U10 — no lease length and no attempt ceiling is a literal or a setting."""

    def test_no_lease_literal_and_no_settings_read(self, repo_root: Path) -> None:
        """Both modules read ``lease_minutes`` from the channel and spell no window.

        Args:
            repo_root: The checkout under test.

        """
        for relative in LEASE_MODULES:
            source = (repo_root / "src" / "openpic_worker" / relative).read_text(encoding="utf-8")
            tree = ast.parse(source)
            assert _settings_reads(tree) == [], (
                f"{relative} must never read Settings: a matching-decision knob comes from "
                f"the configuration channel (conventions §7); got {_settings_reads(tree)}"
            )
            assert _literal_windows(tree) == [], (
                f"{relative} spells no lease window or attempt ceiling; got "
                f"{_literal_windows(tree)}"
            )
            assert _reads_attribute(tree, "lease_minutes"), (
                f"{relative} must read leaseMinutes from the live configuration"
            )


def _reads_attribute(tree: ast.AST, attribute: str) -> bool:
    """Return whether the module reads a named attribute anywhere.

    Args:
        tree: The parsed module.
        attribute: The attribute name to look for.

    Returns:
        ``True`` when some expression reads it.

    """
    return any(
        isinstance(node, ast.Attribute) and node.attr == attribute for node in ast.walk(tree)
    )


def _settings_reads(tree: ast.AST) -> list[str]:
    """Return every read of the environment's settings in one module.

    Args:
        tree: The parsed module.

    Returns:
        The offending names and modules, empty when the module never reads Settings.

    """
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "openpic_worker.config"
        ):
            violations.append(f"import {node.module}")
        elif isinstance(node, ast.Name) and node.id == "Settings":
            violations.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr == "settings":
            violations.append("settings")
    return violations


def _literal_windows(tree: ast.AST) -> list[str]:
    """Return every hard-coded lease window or attempt ceiling in one module.

    Args:
        tree: The parsed module.

    Returns:
        The offending expressions, empty when every knob comes from the channel.

    """
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func
            if not (isinstance(name, ast.Name) and name.id == "timedelta"):
                continue
            for keyword in node.keywords:
                value = keyword.value
                spelling = {"minutes", "seconds", "hours"}
                literal = isinstance(value, ast.Constant) and isinstance(value.value, int | float)
                if keyword.arg in spelling and literal:
                    violations.append(f"timedelta({keyword.arg}={value.value!r})")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                violations.extend(_knob_assignment(target, node.value))
        elif isinstance(node, ast.AnnAssign):
            violations.extend(_knob_assignment(node.target, node.value))
    return violations


def _knob_assignment(target: ast.expr, value: ast.expr | None) -> list[str]:
    """Return the violation a module-level knob assignment spells, if any.

    Args:
        target: The assignment's target.
        value: The assigned value, or ``None`` for a bare annotation.

    Returns:
        One message when a lease-shaped name is bound to a number.

    """
    if not isinstance(target, ast.Name) or not _KNOB_NAME.search(target.id):
        return []
    if isinstance(value, ast.Constant) and isinstance(value.value, int | float):
        return [f"{target.id} = {value.value!r}"]
    return []


def _forbidden_imports(tree: ast.AST) -> list[str]:
    """Return every import a lease-lost path must not reach.

    Both spellings of a reachable module are read: one imported directly, and a
    submodule imported from its parent package. The second names no forbidden
    root in the ``ImportFrom`` module itself — ``openpic_worker.adapters.api``
    matches none — so the imported name is what completes the root, which is the
    shape ``from openpic_worker.adapters.api import report`` produces.

    Args:
        tree: The parsed module.

    Returns:
        The offending module names, empty when the module imports neither client.

    """
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            roots = [root for root in FORBIDDEN_IMPORTS if module.startswith(root)]
            if roots:
                violations.extend(roots)
                continue
            violations.extend(
                root
                for alias in node.names
                for root in FORBIDDEN_IMPORTS
                if f"{module}.{alias.name}".startswith(root)
            )
        elif isinstance(node, ast.Import):
            violations.extend(
                alias.name for alias in node.names if alias.name.startswith(FORBIDDEN_IMPORTS)
            )
    return violations


def _forbidden_names(tree: ast.AST) -> list[str]:
    """Return every name a lease-lost path must not mention.

    A client is reachable without an import of its own: ``report.ReportBatcher``
    hangs the batcher off a module the parent package supplied, so the reference
    is an ``ast.Attribute`` whose ``attr`` is the forbidden name, and an ``ack``
    reached as ``queue.ack`` puts the forbidden name in the attribute's base. Both
    halves are read. A docstring or a string literal spelling the same word is a
    constant and carries neither node, so prose is never a violation.

    Args:
        tree: The parsed module.

    Returns:
        The offending identifiers, empty when the module names no client or verb.

    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_NAMES:
                names.add(node.attr)
            if isinstance(node.value, ast.Name) and node.value.id in FORBIDDEN_NAMES:
                names.add(node.value.id)
    return sorted(names)
