"""U1, U5, U7, U9, U11, U12, F3, F4b, F4c — the arm's order, outcomes, verdicts, lines.

Contract: `docs/API Contract.md` §10.3.1 (the claim, the lease renewal, the
idempotent upsert and "the message is a pointer"), §10.3.2 (the report item shape
and ``outcome: skipped``), §10.3.3 (the taxonomy, where zero faces is a valid
``done``), the schema's §16.3, §17.3 and §18.2, and `docs/CONVENTIONS.md` §1.2
(the closed write surface), §1.3 (the report route decides the stored status),
§6.2 (one ``info`` line per item completion, never one per stage), §6.3 (an
item-scoped line names its own envelope), §6.4 (the event names), §7 (every seam
is injected, and the attempt ceiling comes from the config channel) and §8 (an
unexpected exception is classified, never swallowed), plus ADR-0014 (an unmeasured
value is absent), ADR-0018 D1 (the face numbering a re-run must reproduce) and
ADR-0024 (an engine contract breach is a terminal ``internal_error``).

The module under test is ``openpic_worker.pipeline.arms.event_image``. Its
contract:

- ``run_event_image_item(envelope, *, wiring) -> ItemOutcome | None`` is the one
  entry point for one ``event_image`` envelope. ``None`` means the claim was lost
  — the documented silence of ``pipeline/claim.py`` — and nothing is reported.
- ``ArmWiring`` is the frozen bundle of every collaborator: ``storage``,
  ``engine`` (the async ``detect``/``embed_batch`` seam), ``model_set``,
  ``face_settings``, the three repositories (``event_images``, ``image_faces``,
  ``media_assets``), ``thumbnails`` (the sibling derivative stage), ``reports``
  (a ``ReportBatcher``-shaped sink), ``channel`` (read once per item, so a changed
  ``max_attempts`` applies to the next item), ``clock``, ``rng``, ``settings``,
  ``logger`` and ``worker_id``.
- The stage order is fixed: claim, read the ``event_images`` row, resolve the
  asset, download the original, detect and embed, upsert the faces, write the
  face count, flush the report. The lease renewal is supervised for the whole
  item, and the asset read is the one extra step the order tolerates.
- Every stage retries through ``runtime.retry.retry`` with one policy per item
  from ``build_retry_policy(*, live=channel.current, settings=settings)``, so a
  retryable fault is attempted ``live.max_attempts`` times inside the delivery
  and a terminal one is attempted once.
- The verdict goes through ``openpic_worker.pipeline.outcome.reduce_result``, so
  the worker and the server agree; the arm never writes ``processing.status``.
- The thumbnail is a sibling: its failure is logged and dropped, never folded
  into the item's verdict.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from factories import build_queue_envelope
from fakes.mongo_store import touched_paths
from fixtures.event_image_arm import (
    ARM_INSTANT,
    LEASE_MINUTES,
    MAX_ATTEMPTS,
    RETRY_BASE_DELAY_MS,
    WORKER_ID,
    ArmHarness,
    arm_harness,
    report_bodies,
)
from fixtures.log_records import records_for
from fixtures.report_builders import answer
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.report import ReportOutcome
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.arms.event_image import run_event_image_item
from openpic_worker.pipeline.derivative import DerivativeOutcome
from openpic_worker.pipeline.outcome import PipelineStatus
from openpic_worker.ports.inference import InferenceContractError
from openpic_worker.repositories.event_images import EventImagesRepository

if TYPE_CHECKING:
    from pathlib import Path

    from openpic_worker.pipeline.outcome import ItemOutcome

pytestmark = pytest.mark.unit

#: The one line a completed item emits (conventions §6.4).
DONE_EVENT = "pipeline.image.done"

#: The line the claim emits, one per claimed item (``pipeline/claim.py``).
CLAIMED_EVENT = "pipeline.item.claimed"

#: The line the report flush emits, one per posted batch.
FLUSHED_EVENT = "pipeline.report.flushed"

#: The one ``info`` line a skipped item emits, naming its ``reason`` (§6.4). The
#: claim spells the same string at ``debug`` for a lost lease (``pipeline/claim.py``),
#: so every row here asserts the level as well as the name.
SKIPPED_EVENT = "pipeline.item.skipped"

#: The seam's one retry line, at ``debug`` (conventions §6.2).
SCHEDULED_EVENT = "runtime.retry.scheduled"

#: The taxonomy's one line for an unmapped failure, at ``error``.
UNMAPPED_EVENT = "runtime.unmapped_exception"

#: The stage order the card fixes, minus the asset read and the lease renewal.
NAMED_STAGES = (
    "claim",
    "read",
    "download",
    "detect",
    "embed",
    "upsert",
    "face_count",
    "report",
)

#: The storage fake names the port's ``get_object`` as ``get``; the card calls the
#: stage a download, so the spec reads the semantic name.
_STAGE_LABEL = {"get": "download", "put": "upload"}

#: The success item's exact wire keys (contract §10.3.2).
SUCCESS_KEYS = frozenset({"kind", "id", "outcome", "faceCount", "durationMs", "modelKeys"})

#: The failure item's exact wire keys: no face count and no model keys were measured.
FAILURE_KEYS = frozenset({"kind", "id", "outcome", "error", "durationMs"})

#: The fields an error object carries (contract §10.3.3).
ERROR_KEYS = frozenset({"code", "message", "retryable"})

#: The attempt ceiling a live-cap row starts from, below the fixture's own.
LOWER_CAP = 2

#: The attempt ceiling the channel is raised to between two items.
HIGHER_CAP = 4

#: The batch size the one-line-per-item row asserts on.
BATCH_SIZE = 50

#: The collection whose write log is the closed write surface (conventions §1.2).
EVENT_IMAGES = "event_images"

#: A count already on the row, so "wrote zero" and "wrote nothing" differ.
STALE_FACE_COUNT = 3

#: The trace the envelope under test names. The fixture hard-codes another and the
#: boot logger a third, so only the envelope can explain a line carrying this one.
ENVELOPE_TRACE_ID = "trace-from-the-envelope"

#: The boot context: a process logger carries the two process fields and no item
#: scope at all (ADR-0029).
BOOT_TRACE_ID = "trace-at-boot"


async def _run(harness: ArmHarness) -> ItemOutcome | None:
    """Run the arm once over the harness's envelope and wiring.

    Args:
        harness: The item under test.

    Returns:
        The verdict the arm answered, or ``None`` for a lost claim.

    """
    return await run_event_image_item(harness.envelope, wiring=harness.wiring)


def _item(harness: ArmHarness) -> dict[str, object]:
    """Return the one report item the control plane received.

    Args:
        harness: The item under test.

    Returns:
        The decoded item mapping of the single posted batch.

    """
    bodies = report_bodies(harness)
    assert len(bodies) == 1, f"one completed item posts exactly one report, got {len(bodies)}"
    items = bodies[0]["items"]
    assert isinstance(items, list)
    assert len(items) == 1, f"the batch carries the one item, got {len(items)}"
    item = items[0]
    assert isinstance(item, dict)
    return {str(key): value for key, value in item.items()}


async def _answer_absent(
    repository: EventImagesRepository, image_id: str, *, event_id: str
) -> None:
    """Answer the arm's read as a row that vanished after a successful claim.

    ``EventImagesRepository.get`` has one caller in ``src/`` — the arm's read
    stage — so replacing the class method changes the read and nothing else.

    Args:
        repository: The repository the arm reads through; unused.
        image_id: The id the arm asked for; unused.
        event_id: The event the envelope names; unused.

    Returns:
        ``None``: the repository's documented answer for an absent or foreign row.

    """
    del repository, image_id, event_id


class TestTheStageOrder:
    """U1 — the stages run in the documented order, and a lost claim stays silent."""

    async def test_the_stages_run_in_the_documented_order(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """Claim, read, download, infer, upsert, count, report — in that order, once each."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        observed = [_STAGE_LABEL.get(stage, stage) for stage in harness.timeline]
        observed = [stage for stage in observed if stage in NAMED_STAGES]
        assert observed == list(NAMED_STAGES), (
            f"the arm's stage order is the contract's; the observed relative order was {observed}"
        )

    async def test_a_lost_claim_returns_none_and_reports_nothing(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A row another worker already finished is claimed by nobody and reported by nobody."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment)
        document = harness.store.get_collection("event_images").documents[0]
        processing = document["processing"]
        assert isinstance(processing, dict)
        processing["status"] = "done"

        outcome = await _run(harness)

        assert outcome is None, "a lost claim is silent: no verdict, no report"
        assert harness.transport.requests == []
        assert harness.faces() == ()


class TestTheLeaseSupervision:
    """F3 — the arm supervises the lease for the whole item and cleans the guard up."""

    async def test_the_lease_cadence_wait_is_requested_for_a_normal_item(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The guard awaits a third of the configured window on the injected clock."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        assert harness.clock.entered.is_set(), (
            "the renewal guard must park on the lease cadence while the item runs; the "
            f"clock recorded the delays {harness.clock.sleeps}"
        )
        assert LEASE_MINUTES * 60 / 3 in harness.clock.sleeps, (
            "the renewal cadence is ``leaseMinutes / 3`` awaited on the injected clock; "
            f"the clock recorded the delays {harness.clock.sleeps}"
        )

    async def test_the_arm_leaves_no_supervised_task_behind(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """When the item ends, the parked renewal task is cancelled and awaited."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        leftover = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        assert leftover == [], (
            "the arm cancels and awaits its supervised task before returning, so a "
            f"finished item leaks no renewal; {len(leftover)} task(s) survived: "
            f"{[task.get_name() for task in leftover]}"
        )


class TestTheZeroFaceOutcome:
    """U5 — zero faces is a done item with a count of zero, written not omitted."""

    async def test_zero_faces_is_done_with_a_written_zero(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """No face row, a stored ``faceCount`` of 0, and a ``done`` item carrying 0."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            faces=0,
            item_overrides={"faceCount": STALE_FACE_COUNT},
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        assert harness.faces() == (), "an image with no face produces no imageFaces row"
        assert (EVENT_IMAGES, "faceCount") in touched_paths(harness.store), (
            "zero is a measured result, so the run writes ``faceCount`` explicitly; the "
            f"write log was {sorted(touched_paths(harness.store))}"
        )
        assert harness.stored_item()["faceCount"] == 0, (
            "a count already on the row must be replaced by the measured zero; got "
            f"{harness.stored_item().get('faceCount')!r}"
        )
        item = _item(harness)
        assert item["outcome"] == ReportOutcome.done.value
        assert item["faceCount"] == 0
        assert "error" not in item
        assert outcome is not None
        assert outcome.status is PipelineStatus.done


class TestTheSkippedItem:
    """U7, F4b — a hidden or soft-deleted image is skipped, says why, and writes nothing.

    The third reason ``_skip_reason`` can answer, ``absent``, is a row the arm's
    read answers ``None`` for: a row can vanish between a successful claim and the
    read, or read as foreign because its ``eventId`` disagrees with the envelope,
    and ``EventImagesRepository.get`` documents both as ``None``. The claim and the
    read address the same row, so the fixture seeds every row the envelope names and
    cannot seed that state — ``TestTheAbsentItem`` patches the repository's ``get``
    instead of adding a fixture.
    """

    @pytest.mark.parametrize(
        ("overrides", "expected_reason"),
        [({"visibility": "hidden"}, "hidden"), ({"deletedAt": ARM_INSTANT}, "deleted")],
        ids=["hidden", "soft-deleted"],
    )
    async def test_an_unreadable_image_is_skipped_without_faces_or_a_count(
        self,
        tmp_path: Path,
        worker_environment: dict[str, str],
        overrides: dict[str, object],
        expected_reason: str,
    ) -> None:
        """No inference, no face rows, no count, one ``skipped`` outcome and its one line."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            item_overrides={**overrides, "faceCount": STALE_FACE_COUNT},
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        assert harness.engine.detects == 0, "an image the organizer hid spends no inference"
        assert harness.faces() == ()
        assert (EVENT_IMAGES, "faceCount") not in touched_paths(harness.store), (
            "a skipped image writes no count at all; the write log was "
            f"{sorted(touched_paths(harness.store))}"
        )
        assert harness.stored_item()["faceCount"] == STALE_FACE_COUNT, (
            "a skipped image leaves its count untouched; got "
            f"{harness.stored_item().get('faceCount')!r}"
        )
        item = _item(harness)
        assert item["outcome"] == ReportOutcome.skipped.value, (
            "a hidden or deleted image is reported skipped, as if it were absent; got "
            f"{item.get('outcome')!r}"
        )
        assert "error" not in item
        assert outcome is not None
        assert outcome.status is PipelineStatus.skipped
        assert records_for(harness.sink, DONE_EVENT) == []

        skipped = records_for(harness.sink, SKIPPED_EVENT)
        assert len(skipped) == 1, (
            "a skipped item says why exactly once: one ``pipeline.item.skipped`` line "
            f"per run; got {len(skipped)}"
        )
        line = skipped[0]
        assert line.level == "info", (
            "the skipped line is an ``info`` lifecycle fact, never the claim's "
            f"``debug`` lost-lease line of the same name; got {line.level!r}"
        )
        assert line.kind == "event_image"
        assert line.item_id == harness.envelope.id, (
            "the line names the item the envelope pointed at; got "
            f"{line.item_id!r} for {harness.envelope.id!r}"
        )
        reason = (line.model_extra or {}).get("reason")
        assert reason == expected_reason, (
            f"the line names the reason the item was skipped for, ``{expected_reason}``; "
            f"got {reason!r}"
        )


class TestTheSkippedLineNamesTheEnvelope:
    """P3 (ADR-0029) — the post-claim skip names the envelope under a boot logger.

    The organizer hides or deletes the row after the claim won it, so the run is
    the production shape: a claim line, then one ``info`` skip and nothing else.
    The caller hands in the process logger, which carries no item scope, so the
    line only exists because the arm's entry bound the envelope.
    """

    @pytest.mark.parametrize(
        ("overrides", "expected_reason"),
        [({"visibility": "hidden"}, "hidden"), ({"deletedAt": ARM_INSTANT}, "deleted")],
        ids=["hidden", "soft-deleted"],
    )
    async def test_the_skip_line_names_the_envelopes_own_scope(
        self,
        tmp_path: Path,
        worker_environment: dict[str, str],
        overrides: dict[str, object],
        expected_reason: str,
    ) -> None:
        """The claim wins, the read skips, and the one info line names the envelope.

        Args:
            tmp_path: The one writable spool directory.
            worker_environment: The validated worker environment.
            overrides: The stored state that makes the read skip.
            expected_reason: The reason the one skipped line must name.

        """
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            item_overrides=overrides,
        )
        harness.transport.answer(answer(applied=1))
        process_logger = Logger(
            harness.sink,
            "trace",
            {"traceId": BOOT_TRACE_ID, "workerId": WORKER_ID},
        )
        envelope = build_queue_envelope(
            kind="event_image",
            id=harness.envelope.id,
            tenant_id=harness.envelope.tenant_id,
            event_id=harness.envelope.event_id,
            trace_id=ENVELOPE_TRACE_ID,
            attempt=0,
        )

        outcome = await run_event_image_item(
            envelope, wiring=replace(harness.wiring, logger=process_logger)
        )

        assert outcome is not None
        assert outcome.status is PipelineStatus.skipped
        assert records_for(harness.sink, CLAIMED_EVENT) != [], (
            "this row is the post-claim path: the claim won the item before the read "
            "answered that it is hidden or deleted"
        )
        skipped = records_for(harness.sink, SKIPPED_EVENT)
        assert len(skipped) == 1, (
            "one info skip per item, got "
            f"{[(record.level, record.event) for record in harness.sink.records]}"
        )
        line = skipped[0]
        assert line.level == "info", (
            f"the post-claim skip is an info lifecycle fact, got {line.level!r}"
        )
        assert line.kind == "event_image"
        assert line.item_id == envelope.id
        assert (line.model_extra or {}).get("reason") == expected_reason
        assert line.tenant_id == envelope.tenant_id, (
            "the line names the envelope's tenant; got "
            f"{line.tenant_id!r} for {envelope.tenant_id!r}"
        )
        assert line.event_id == envelope.event_id, (
            f"the line names the envelope's event; got {line.event_id!r} for {envelope.event_id!r}"
        )
        assert line.trace_id == envelope.trace_id, (
            "the line names the envelope's trace, not the process logger's; got "
            f"{line.trace_id!r} for {envelope.trace_id!r}"
        )


class TestTheAbsentItem:
    """U7, F4c — a row the read answers ``None`` for is skipped as ``absent``.

    ``EventImagesRepository.get`` answers ``None`` for a row that is absent *or*
    foreign, so a row that vanishes between a successful claim and the arm's read
    reaches ``_skipped(image=None)``. The fixture seeds every row the envelope
    names and cannot seed that state, so this row replaces the repository's ``get``
    with ``_answer_absent`` and adds no fixture; the behaviour is the trunk's own,
    pinned as a characterization.
    """

    async def test_a_vanished_row_is_skipped_with_the_absent_reason(
        self,
        tmp_path: Path,
        worker_environment: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The claim succeeds, the read answers ``None``, and one info line says ``absent``."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))
        monkeypatch.setattr(EventImagesRepository, "get", _answer_absent)

        await _run(harness)

        assert records_for(harness.sink, CLAIMED_EVENT) != [], (
            "this row is the post-claim path: the claim succeeded and the row vanished "
            "afterwards, so the claim line precedes the arm's own skipped line"
        )
        skipped = records_for(harness.sink, SKIPPED_EVENT)
        assert len(skipped) == 1, (
            "a skipped item says why exactly once: one ``pipeline.item.skipped`` line "
            f"per run; got {len(skipped)}"
        )
        line = skipped[0]
        assert line.level == "info", (
            "the absent skipped line is an ``info`` lifecycle fact, never a ``debug`` "
            f"stage line; got {line.level!r}"
        )
        assert line.kind == "event_image"
        assert line.item_id == harness.envelope.id, (
            "the line names the item the envelope pointed at; got "
            f"{line.item_id!r} for {harness.envelope.id!r}"
        )
        reason = (line.model_extra or {}).get("reason")
        assert reason == "absent", (
            "a read that answered None is skipped for being absent, not for a state "
            f"the organizer set; got {reason!r}"
        )

    async def test_a_vanished_row_spends_no_inference_and_leaves_its_row_untouched(
        self,
        tmp_path: Path,
        worker_environment: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The verdict is skipped, and no face row, no count and no completion line follow."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            item_overrides={"faceCount": STALE_FACE_COUNT},
        )
        harness.transport.answer(answer(applied=1))
        monkeypatch.setattr(EventImagesRepository, "get", _answer_absent)

        outcome = await _run(harness)

        assert harness.engine.detects == 0, (
            "a row the read answered None cannot be measured; the engine saw "
            f"{harness.engine.detects} attempts"
        )
        assert harness.faces() == (), "a skipped image produces no imageFaces row"
        assert (EVENT_IMAGES, "faceCount") not in touched_paths(harness.store), (
            "a skipped image writes no count at all; the write log was "
            f"{sorted(touched_paths(harness.store))}"
        )
        assert harness.stored_item()["faceCount"] == STALE_FACE_COUNT, (
            "a skipped image leaves its count untouched; got "
            f"{harness.stored_item().get('faceCount')!r}"
        )
        assert outcome is not None
        assert outcome.status is PipelineStatus.skipped
        assert records_for(harness.sink, DONE_EVENT) == [], (
            "a skipped item is not done, so no completion line follows the skip"
        )


class TestTheReportItem:
    """U9 — the item is exactly the documented keys, with an error only on failure."""

    async def test_a_done_item_carries_exactly_the_documented_keys(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A measured result sends the six keys and no error object."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=2)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        item = _item(harness)
        assert frozenset(item) == SUCCESS_KEYS, (
            f"a done item carries exactly {sorted(SUCCESS_KEYS)}; got {sorted(item)}"
        )
        assert item["kind"] == "event_image"
        assert item["faceCount"] == 2
        assert isinstance(item["durationMs"], int)
        assert item["durationMs"] >= 0
        model_keys = item["modelKeys"]
        assert isinstance(model_keys, dict)
        assert set(model_keys) == {"detection", "recognition"}

    async def test_a_failed_item_carries_the_error_and_no_unmeasured_fact(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A failure sends the error object, and neither a face count nor model keys."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            detect_failure=InferenceContractError("the detections are the wrong shape"),
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        item = _item(harness)
        assert frozenset(item) == FAILURE_KEYS, (
            f"a failed item carries exactly {sorted(FAILURE_KEYS)}; got {sorted(item)}"
        )
        assert item["outcome"] == ReportOutcome.failed.value
        error = item["error"]
        assert isinstance(error, dict)
        assert frozenset(error) == ERROR_KEYS
        assert "faceCount" not in item, (
            "a face count nobody measured is absent, never a zero (ADR-0014)"
        )


class TestTheUnexpectedFailure:
    """U11 — an unexpected exception is one error line and a retryable verdict."""

    async def test_an_unmodelled_failure_is_logged_and_classified(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A ``RuntimeError`` becomes a retryable ``internal_error``, never a swallow."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            detect_failure=RuntimeError("the engine exploded"),
            max_attempts=MAX_ATTEMPTS,
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        failures = records_for(harness.sink, UNMAPPED_EVENT)
        assert len(failures) == MAX_ATTEMPTS, (
            "the taxonomy logs one error line per attempt, so the arm did not swallow the "
            f"failure; got {len(failures)} lines"
        )
        for record in failures:
            assert record.level == "error"
            assert record.err is not None
            assert set(record.err) == {"type", "code", "message"}
            assert record.err["type"] == "RuntimeError"
            assert record.err["code"] == ErrorCode.internal_error.value
            assert record.err["message"] == "the engine exploded"
        item = _item(harness)
        assert item["outcome"] == ReportOutcome.failed.value
        error = item["error"]
        assert isinstance(error, dict)
        assert error["code"] == ErrorCode.internal_error.value
        assert error["retryable"] is True, (
            "an internal_error is retryable, so the delivery budget decides; got "
            f"{error['retryable']!r}"
        )
        assert outcome is not None
        assert outcome.status is PipelineStatus.queued


class TestTheRetryBudget:
    """The retry seam: a retryable fault spends the live cap, a terminal one is one attempt."""

    async def test_a_retryable_stage_fault_is_attempted_the_live_cap_times(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A 503 on every download is attempted three times, with two awaited delays."""
        harness = arm_harness(
            spool_dir=tmp_path, environ=worker_environment, max_attempts=MAX_ATTEMPTS
        )
        harness.transport.answer(answer(applied=1))
        for _ in range(MAX_ATTEMPTS):
            harness.storage.fail_get(ErrorCode.download_failed, retryable=True)

        outcome = await _run(harness)

        downloads = [call for call in harness.storage.calls if call[0] == "get"]
        assert len(downloads) == MAX_ATTEMPTS, (
            f"the cap is {MAX_ATTEMPTS} attempts in one delivery; the store saw {len(downloads)}"
        )
        assert harness.clock.backoff_seconds() == [
            RETRY_BASE_DELAY_MS / 1000,
            RETRY_BASE_DELAY_MS * 2 / 1000,
        ], (
            "the delays are the policy's own, awaited through the injected clock; got "
            f"{harness.clock.backoff_seconds()}"
        )
        scheduled = records_for(harness.sink, SCHEDULED_EVENT)
        assert len(scheduled) == MAX_ATTEMPTS - 1, (
            f"one debug line per retry, never one per attempt; got {len(scheduled)} lines"
        )
        assert all(record.level == "debug" for record in scheduled)
        info_events = [record.event for record in harness.sink.records if record.level == "info"]
        assert set(info_events) == {CLAIMED_EVENT, FLUSHED_EVENT}, (
            "a retry path adds no info line: an info line is a lifecycle fact, so the run "
            "emits one claim and one flush and no ``pipeline.image.done`` for a queued "
            f"item; the retry run emitted {sorted(set(info_events))}"
        )
        assert info_events.count(CLAIMED_EVENT) == 1, (
            "one claim line per item, however many attempts the delivery spends: a retry "
            "must not claim a second time, so a duplicate ``pipeline.item.claimed`` is a "
            f"second lifecycle fact; the retry run emitted {info_events.count(CLAIMED_EVENT)}"
        )
        assert info_events.count(FLUSHED_EVENT) == 1, (
            "one flush line per posted batch, never one per attempt: a retry must not "
            "report a second flush, so a duplicate ``pipeline.report.flushed`` is a second "
            f"lifecycle fact; the retry run emitted {info_events.count(FLUSHED_EVENT)}"
        )
        assert info_events.count(DONE_EVENT) == 0, (
            "a queued item is not done, so no completion line survives the retry path; the "
            f"run emitted {info_events.count(DONE_EVENT)}"
        )
        item = _item(harness)
        error = item["error"]
        assert isinstance(error, dict)
        assert error["code"] == ErrorCode.download_failed.value
        assert error["retryable"] is True
        assert outcome is not None
        assert outcome.status is PipelineStatus.queued, (
            f"a retryable failure with budget left is queued, not failed; got {outcome.status}"
        )

    async def test_a_terminal_stage_fault_is_attempted_once(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """An engine contract breach is terminal: one attempt, no delay, no retry line."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            detect_failure=InferenceContractError("the detector answered a bad layout"),
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        assert harness.engine.detects == 1, (
            "a terminal fault is not retried inside the delivery; the engine saw "
            f"{harness.engine.detects} attempts"
        )
        assert harness.clock.backoff_seconds() == [], (
            f"a terminal fault awaits no delay; the clock recorded {harness.clock.sleeps}"
        )
        assert records_for(harness.sink, SCHEDULED_EVENT) == []
        item = _item(harness)
        error = item["error"]
        assert isinstance(error, dict)
        assert error["code"] == ErrorCode.internal_error.value
        assert error["retryable"] is False, (
            "a terminal fault fails in this delivery, so the report says retryable false; "
            f"got {error['retryable']!r}"
        )
        assert outcome is not None
        assert outcome.status is PipelineStatus.failed

    async def test_the_attempt_cap_is_the_live_value(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """Raising ``maxAttempts`` in the channel changes the next item's attempt count."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            max_attempts=LOWER_CAP,
            detect_failure=RuntimeError("the engine is still unhappy"),
        )
        harness.transport.answer(answer(applied=1))
        harness.transport.answer(answer(applied=1))

        await _run(harness)
        first = harness.engine.detects
        harness.requeue()
        harness.set_max_attempts(HIGHER_CAP)
        await _run(harness)
        second = harness.engine.detects - first

        assert (first, second) == (LOWER_CAP, HIGHER_CAP), (
            "the budget is rebuilt from the live answer for every item; the observed "
            f"attempt counts were {(first, second)}"
        )

    async def test_a_cancelled_item_is_not_retried(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A cancellation makes one attempt and propagates out of the arm."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            detect_failure=asyncio.CancelledError(),
        )

        with pytest.raises(asyncio.CancelledError):
            await _run(harness)

        assert harness.engine.detects == 1, (
            "the seam never catches a cancellation, and the arm must not wrap it; the "
            f"engine saw {harness.engine.detects} attempts"
        )
        assert harness.transport.requests == [], "a cancelled item reports nothing"


class TestTheCompletionLine:
    """U12 — exactly one info line per completed item, and none per stage."""

    async def test_fifty_items_produce_fifty_completion_lines_and_no_stage_noise(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A fifty-item batch is fifty ``pipeline.image.done`` lines and nothing else."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            item_ids=[f"{index:024x}" for index in range(BATCH_SIZE)],
        )
        for _ in range(BATCH_SIZE):
            harness.transport.answer(answer(applied=1))

        for envelope in harness.envelopes:
            await run_event_image_item(envelope, wiring=harness.wiring)

        done = records_for(harness.sink, DONE_EVENT)
        assert len(done) == BATCH_SIZE, (
            f"one completion line per item, so {BATCH_SIZE} items make {BATCH_SIZE} lines; "
            f"got {len(done)}"
        )
        assert all(record.level == "info" for record in done)
        info_events = [record.event for record in harness.sink.records if record.level == "info"]
        assert set(info_events) == {CLAIMED_EVENT, DONE_EVENT, FLUSHED_EVENT}, (
            "an info line is a lifecycle fact, never a stage: a per-stage info line is the "
            f"noise conventions §6.2 forbids; the batch emitted {sorted(set(info_events))}"
        )
        claimed = records_for(harness.sink, CLAIMED_EVENT)
        assert len(claimed) == BATCH_SIZE, (
            f"one claim line per item, so {BATCH_SIZE} items make {BATCH_SIZE} claims; got "
            f"{len(claimed)}"
        )
        flushed = records_for(harness.sink, FLUSHED_EVENT)
        assert len(flushed) == BATCH_SIZE, (
            f"one flush line per item's report, so {BATCH_SIZE} items make {BATCH_SIZE} "
            f"flushes; got {len(flushed)}"
        )
        assert len(harness.faces()) == BATCH_SIZE


class TestTheSiblingDerivative:
    """The thumbnail runs alongside and can never change the item's verdict."""

    async def test_a_failed_derivative_leaves_the_item_done(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The faces are the product: a broken thumbnail is logged and dropped."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            faces=1,
            outcome=DerivativeOutcome(asset_id="", code=ErrorCode.corrupt_image, retryable=False),
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        assert len(harness.thumbnails.calls) == 1, (
            "the sibling stage runs once per item; it was asked "
            f"{len(harness.thumbnails.calls)} times"
        )
        item = _item(harness)
        assert item["outcome"] == ReportOutcome.done.value, (
            f"a missing thumbnail must not fail the image item; got {item.get('outcome')!r}"
        )
        assert item["faceCount"] == 1
        assert len(harness.faces()) == 1

    async def test_the_item_verdict_survives_a_derivative_that_fails_to_render(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A derivative stage answering a retryable code still leaves the count written."""
        harness = arm_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            faces=2,
            outcome=DerivativeOutcome(asset_id="", code=ErrorCode.internal_error, retryable=True),
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        assert harness.stored_item()["faceCount"] == 2
        assert outcome is not None
        assert outcome.status is PipelineStatus.done
