"""U1, U2, U3, U4, U10 and U11 — the report client: its body, its cap and its answer.

Contract: `docs/API Contract.md` §10.3.2 (``POST /internal/worker/report``: the
body is ``{workerId, items}`` over the ``event_image | selfie`` union, capped at
100 items, and the 200 answer is ``{applied, leaseLost, rejected}``) and §10.3.3
(the taxonomy rows, including ``no_faces_detected`` and ``liveness_failed``),
`docs/CONVENTIONS.md` §1.3 (the report route is the single publisher of match
outcomes), §2 (RED before GREEN), §3 (a unit spec substitutes an in-memory fake
and never the network), §6.2 (level policy: a lost lease is ``warn``, a rejected
item is ``error``), §6.4 (``pipeline.lease_lost``), §6.5/§6.6 (no body,
credential or object key in a line) and §7 (every call carries a timeout).

The module under test is ``openpic_worker.adapters.api.report``. The contract it
pins, in one place:

- ``ReportClient(*, client: InternalApiClient, logger: Logger)`` owns the report
  route. ``report(worker_id, items)`` builds a ``ReportRequest`` first, so 101
  items is a ``ValidationError`` naming ``items`` **before** any request exists,
  then posts that one batch through the signed transport and returns an
  ``AppliedReport``.
- ``AppliedReport(applied: int, lease_lost_ids: tuple[str, ...],
  rejected_ids: tuple[str, ...])`` is what the caller branches on. The answer
  names a *count* for ``leaseLost`` and no ids, so a positive count discards
  **every** id in that batch: nothing in the answer says which, and a write after
  a lost lease is how duplicate faces appear (contract §10.3.1). A ``rejected``
  entry is discarded too, and is never retried by the client.
- ``ReportBatcher(*, client: ReportClient, worker_id: str)`` accumulates items;
  ``flush()`` posts chunks of at most ``MAX_REPORT_ITEMS`` in order and returns
  one ``AppliedReport`` per chunk. An empty flush posts nothing.
- A clean batch logs exactly one ``info pipeline.report.flushed`` carrying
  ``applied`` and ``itemIds`` — never one line per item.
- ``leaseLost > 0`` logs one ``warn pipeline.lease_lost`` per affected id whose
  only item field is the declared ``itemId`` — the §6.3 name for the work-item
  id, so an operator's ``itemId=`` query sees it, and no other field rides the
  line; a rejected entry logs one ``error pipeline.report.rejected`` carrying
  ``itemId`` and ``reason``. Both are item-scoped, so the logger the client is
  built with is bound with ``tenantId`` and ``eventId`` (§6.3).
- "Nothing else" is pinned as the line's whole key set, not its ``model_extra``.
  The port declares ``kind``, ``attempt``, ``durationMs``, ``queueKey`` and
  ``err`` as owned fields (``logging/port.py``), so a line that starts carrying
  one of them adds no extra key and would slip past a ``model_extra`` assertion.
  The set is therefore compared over what ``StdoutSink`` emits —
  ``model_dump(exclude_none=True)`` — minus the context the port and the process
  logger own; on a lease-lost line that set is exactly ``{itemId}``, on a
  rejected line ``{itemId, reason}``, and on a clean batch's flushed line
  ``{applied, itemIds}`` (§6.3, §6.6).
- Every call carries the configured timeout and the logger's ``traceId``, and the
  signed transport's ``debug internal_api.call`` line carries ``route``,
  ``status``, ``durationMs`` and ``itemIds`` and nothing else, by the same key
  set.
- A replayed batch sends byte-identical content: the body carries no nonce, no
  timestamp and no per-call field, so the server's lease predicate is the only
  thing that decides whether a second application is a no-op.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import pytest
from factories import (
    build_event_image_report_item,
    build_model_keys,
    build_rejected_item,
    build_report_error,
    build_selfie_report_item,
    build_selfie_report_liveness,
    build_selfie_report_quality,
)
from fixtures.api_values import TIMEOUT_MS, TRACE_ID, WORKER_ID
from fixtures.log_records import logged_text, records_for
from fixtures.report_builders import REPORT_URL, answer, refusal, report_harness
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.report import (
    MAX_REPORT_ITEMS,
    EventImageReportItem,
    ReportOutcome,
    SelfieReportItem,
)
from openpic_worker.ports.internal_api import InternalApiError
from pydantic import ValidationError

if TYPE_CHECKING:
    import httpx
    from openpic_worker.logging.port import LogRecord

pytestmark = pytest.mark.unit

#: Three work-item ids the report bodies name, so a log's ids are checkable.
ITEM_ONE = "6704aa000000000000000101"
ITEM_TWO = "6704aa000000000000000102"
ITEM_THREE = "6704aa000000000000000103"

#: The instant a selfie's match run started, seven seconds before the fixed clock's
#: report instant; the two are never the same value (contract §10.3.3).
RUN_STARTED_AT = datetime(2026, 9, 25, 9, 11, 53, tzinfo=UTC)

#: The wire spelling of the run start, and of the instant the report is sent.
RUN_STARTED_AT_WIRE = "2026-09-25T09:11:53.000Z"
REPORT_INSTANT_WIRE = "2026-09-25T09:12:00.000Z"

#: The id template a generated batch uses; six fixed digits and an 18-digit index
#: keep every id 24 lowercase-hex characters (contract §10.4).
_ITEM_ID_TEMPLATE = "6704aa{index:018d}"

#: The two face-model keys an item records (schema §18.2).
DETECTION_MODEL = "scrfd_10g_bnkps"
RECOGNITION_MODEL = "insightface-antelopev2-2026-03"

#: The documented item field sets of contract §10.3.2, plus ``durationMs`` on the
#: selfie arm (ADR-0011) and no ``error`` key: an error object appears exactly
#: when the outcome is ``failed``.
EVENT_IMAGE_FIELDS: frozenset[str] = frozenset(
    {"kind", "id", "outcome", "faceCount", "durationMs", "modelKeys"}
)
SELFIE_FIELDS: frozenset[str] = frozenset(
    {
        "kind",
        "id",
        "outcome",
        "quality",
        "liveness",
        "matchesCreated",
        "matchRunStartedAt",
        "durationMs",
    }
)
ERROR_FIELDS: frozenset[str] = frozenset({"code", "message", "retryable"})

#: The event names this client owns; ``internal_api.call`` is the transport's.
FLUSHED_EVENT = "pipeline.report.flushed"
LEASE_LOST_EVENT = "pipeline.lease_lost"
REJECTED_EVENT = "pipeline.report.rejected"
CALL_EVENT = "internal_api.call"

#: The keys the port and the process logger own on every line (conventions §6.3):
#: the timestamp, the level, the event name, and the process and envelope ids. A
#: line's remaining keys are the fields its caller named, so a key set over this
#: complement sees a *declared* field (``durationMs``, ``err``) that
#: ``model_extra`` cannot.
_LINE_CONTEXT: frozenset[str] = frozenset(
    {"ts", "level", "event", "traceId", "workerId", "tenantId", "eventId"}
)

#: The complete field set of a lease-lost line beyond that context (§6.3).
LEASE_LOST_LINE_FIELDS: frozenset[str] = frozenset({"itemId"})

#: The complete field set of a rejected line beyond that context (§6.3).
REJECTED_LINE_FIELDS: frozenset[str] = frozenset({"itemId", "reason"})

#: The complete field set of the transport's call line beyond that context.
CALL_LINE_FIELDS: frozenset[str] = frozenset({"durationMs", "route", "status", "itemIds"})

#: The complete field set of a clean-batch info line beyond that context (§6.3).
FLUSHED_LINE_FIELDS: frozenset[str] = frozenset({"applied", "itemIds"})


def _item_id(index: int) -> str:
    """Return the ``index``-th synthetic work-item id.

    Args:
        index: The position in a generated batch.

    Returns:
        A 24-character lowercase-hex identifier.

    """
    return _ITEM_ID_TEMPLATE.format(index=index)


def _body(request: httpx.Request) -> dict[str, object]:
    """Return one posted body as the mapping the server will parse.

    Args:
        request: The request the client sent.

    Returns:
        The decoded JSON object.

    """
    body = json.loads(request.content)
    assert isinstance(body, dict)
    return cast("dict[str, object]", body)


def _items_of(request: httpx.Request) -> list[dict[str, object]]:
    """Return the ``items`` array of one posted report body.

    Args:
        request: The request the client sent.

    Returns:
        The item mappings, in body order.

    """
    items = _body(request)["items"]
    assert isinstance(items, list)
    return cast("list[dict[str, object]]", items)


def _line_fields(record: LogRecord) -> frozenset[str]:
    """Return the keys one line carries beyond the port's own context.

    ``StdoutSink`` writes ``model_dump(exclude_none=True)``, so that dump is the
    emitted wire. Subtracting the context the port and the process logger own
    leaves exactly the fields the caller named — including a *declared* field
    such as ``durationMs`` or ``err``, which never appears in ``model_extra``.

    Args:
        record: One record a sink received.

    Returns:
        The emitted field names, in the §6.3 wire spelling.

    """
    return frozenset(record.model_dump(exclude_none=True)) - _LINE_CONTEXT


def _event_image_item(*, item_id: str = ITEM_ONE) -> EventImageReportItem:
    """Build an ``event_image`` item with every documented field set.

    Args:
        item_id: The work-item id the item answers.

    Returns:
        The validated item, on the ``done`` arm.

    """
    return build_event_image_report_item(
        id=item_id,
        outcome=ReportOutcome.done,
        face_count=3,
        duration_ms=3400,
        model_keys=build_model_keys(detection=DETECTION_MODEL, recognition=RECOGNITION_MODEL),
    )


def _selfie_item(*, item_id: str = ITEM_TWO) -> SelfieReportItem:
    """Build a ``selfie`` item with every documented field set.

    Args:
        item_id: The work-item id the item answers.

    Returns:
        The validated item, on the ``done`` arm.

    """
    return build_selfie_report_item(
        id=item_id,
        outcome=ReportOutcome.done,
        quality=build_selfie_report_quality(face_count=1, accepted=True),
        liveness=build_selfie_report_liveness(passed=True, score=0.91),
        matches_created=38,
        match_run_started_at=RUN_STARTED_AT,
        duration_ms=2100,
    )


def _failed_item(*, item_id: str = ITEM_ONE) -> EventImageReportItem:
    """Build a failed ``event_image`` item carrying the documented error object.

    Args:
        item_id: The work-item id the item answers.

    Returns:
        The validated item, on the ``failed`` arm.

    """
    return build_event_image_report_item(
        id=item_id,
        outcome=ReportOutcome.failed,
        face_count=0,
        duration_ms=900,
        model_keys=build_model_keys(detection=DETECTION_MODEL, recognition=RECOGNITION_MODEL),
        error=build_report_error(
            code=ErrorCode.corrupt_image, message="truncated JPEG", retryable=False
        ),
    )


def _batch(size: int) -> tuple[EventImageReportItem, ...]:
    """Return a ``done`` batch of ``size`` distinct items.

    Args:
        size: How many items the batch holds.

    Returns:
        The items, in generation order.

    """
    return tuple(_event_image_item(item_id=_item_id(index)) for index in range(size))


class TestReportBody:
    """U1 — the report body is exactly ``workerId`` plus ``items``, shape-exact.

    The route validates both arms with ``zod`` objects, so a field the worker
    invents is stripped and a documented field it forgets is a lost fact. The
    body this client sends is therefore pinned key for key.
    """

    async def test_the_body_carries_worker_id_and_items_only(self) -> None:
        """The top level is the contract's two keys and nothing else."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_event_image_item(),))

        body = _body(harness.transport.requests[0])
        assert set(body) == {"workerId", "items"}
        assert body["workerId"] == WORKER_ID

    async def test_an_event_image_item_carries_its_seven_documented_fields(self) -> None:
        """A populated ``event_image`` item has exactly the §10.3.2 keys."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_event_image_item(),))

        sent = _items_of(harness.transport.requests[0])[0]
        assert set(sent) == EVENT_IMAGE_FIELDS, (
            "an event_image item must carry exactly the documented fields; "
            f"missing={sorted(EVENT_IMAGE_FIELDS - set(sent))}, "
            f"unexpected={sorted(set(sent) - EVENT_IMAGE_FIELDS)}"
        )
        assert sent["id"] == ITEM_ONE
        assert sent["outcome"] == ReportOutcome.done.value
        assert sent["faceCount"] == 3

    async def test_a_selfie_item_carries_its_documented_fields(self) -> None:
        """A populated ``selfie`` item has exactly the documented keys."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_selfie_item(),))

        sent = _items_of(harness.transport.requests[0])[0]
        assert set(sent) == SELFIE_FIELDS, (
            "a selfie item must carry exactly the documented fields; "
            f"missing={sorted(SELFIE_FIELDS - set(sent))}, "
            f"unexpected={sorted(set(sent) - SELFIE_FIELDS)}"
        )
        assert sent["id"] == ITEM_TWO
        assert sent["matchesCreated"] == 38

    async def test_a_done_item_carries_no_error_object(self) -> None:
        """``error`` is optional: a non-failed outcome sends no such key at all."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_event_image_item(),))

        sent = _items_of(harness.transport.requests[0])[0]
        assert "error" not in sent, (
            "an error object crosses the boundary exactly when the outcome is failed; "
            f"a done item sent {sorted(sent)}"
        )

    async def test_a_selfie_item_carries_the_run_start_instant_on_the_wire(self) -> None:
        """The selfie arm sends the run's own start, seven seconds before the report."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_selfie_item(),))

        sent = _items_of(harness.transport.requests[0])[0]
        assert sent["matchRunStartedAt"] == RUN_STARTED_AT_WIRE
        assert sent["matchRunStartedAt"] != REPORT_INSTANT_WIRE, (
            "the run start instant is captured before the query, so it is never the "
            "instant the report is sent"
        )

    async def test_an_event_image_item_carries_no_run_instant(self) -> None:
        """Only the selfie arm owns a match run, so only it carries the field."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_event_image_item(),))

        sent = _items_of(harness.transport.requests[0])[0]
        assert "matchRunStartedAt" not in sent

    async def test_a_failed_item_carries_the_three_field_error_object(self) -> None:
        """A failed item states its code, message and retryable flag (§10.3.3)."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_failed_item(),))

        sent = _items_of(harness.transport.requests[0])[0]
        error = sent["error"]
        assert isinstance(error, dict)
        assert set(error) == ERROR_FIELDS
        assert error["code"] == ErrorCode.corrupt_image.value
        assert error["retryable"] is False


class TestReportBatchCap:
    """U2 — the batch is capped at 100 items, locally and at every flush."""

    async def test_a_hundred_and_one_items_are_refused_before_any_request(self) -> None:
        """The cap is enforced by the model, so 101 never reaches the transport."""
        harness = report_harness()
        harness.transport.answer(answer(applied=MAX_REPORT_ITEMS))

        with pytest.raises(ValidationError) as refusal_info:
            await harness.client.report(WORKER_ID, _batch(MAX_REPORT_ITEMS + 1))

        refusal = refusal_info.value.errors()
        assert refusal[0]["loc"] == ("items",)
        assert refusal[0]["type"] == "too_long"
        assert harness.transport.requests == [], (
            "a batch over the cap must be refused locally, before a request is built"
        )

    async def test_a_flush_of_two_hundred_and_fifty_items_sends_batches_of_at_most_one_hundred(
        self,
    ) -> None:
        """A flush chunks in order and never exceeds the documented cap."""
        harness = report_harness()
        for size in (100, 100, 50):
            harness.transport.answer(answer(applied=size))

        for item in _batch(250):
            harness.batcher.add(item)
        reports = await harness.batcher.flush()

        sizes = [len(_items_of(request)) for request in harness.transport.requests]
        assert sizes == [MAX_REPORT_ITEMS, MAX_REPORT_ITEMS, 50]
        assert [report.applied for report in reports] == [100, 100, 50]

    async def test_an_empty_flush_posts_nothing(self) -> None:
        """No pending item means no request and no answer to report."""
        harness = report_harness()

        reports = await harness.batcher.flush()

        assert reports == ()
        assert harness.transport.requests == []


class TestReportAnswer:
    """U3 — the answer is validated, and a lost lease discards without writing.

    The route answers a *count* for ``leaseLost`` and no ids, so the client cannot
    know which item lost its lease. It must therefore treat the whole batch as
    discarded: the answer is the one signal that says "write nothing more for
    these items" (contract §10.3.1, ``lease_lost``).
    """

    async def test_a_lost_lease_discards_the_whole_batch(self) -> None:
        """Every id in the batch is reported as one the caller must not write."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1, lease_lost=1))

        report = await harness.client.report(WORKER_ID, (_event_image_item(), _selfie_item()))

        assert report.applied == 1
        assert report.lease_lost_ids == (ITEM_ONE, ITEM_TWO)
        assert len(harness.transport.requests) == 1, (
            "a lost lease is terminal for the item: the client must not retry it"
        )

    async def test_a_lost_lease_logs_one_warn_per_id_with_ids_only(self) -> None:
        """One ``warn pipeline.lease_lost`` per affected id, and nothing else in it."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1, lease_lost=1))

        await harness.client.report(WORKER_ID, (_event_image_item(), _selfie_item()))

        warnings = records_for(harness.sink, LEASE_LOST_EVENT)
        assert len(warnings) == 2, (
            "a lost lease is one warn line per affected id, "
            f"got {[record.item_id for record in warnings]}"
        )
        assert all(record.level == "warn" for record in warnings)
        assert [record.item_id for record in warnings] == [ITEM_ONE, ITEM_TWO]
        assert warnings[0].model_dump()["itemId"] == ITEM_ONE, (
            "the item id must reach the operator under the §6.3 wire name"
        )
        item_fields = [_line_fields(record) for record in warnings]
        assert item_fields == [LEASE_LOST_LINE_FIELDS, LEASE_LOST_LINE_FIELDS], (
            "a lease-lost line names the id and nothing else: the port declares kind, "
            "attempt, durationMs, queueKey and err, so a declared field added to the "
            "line is invisible to model_extra and only the whole emitted key set pins "
            f"it (conventions §6.3, §6.6), got {item_fields}"
        )

    async def test_a_clean_answer_discards_nothing(self) -> None:
        """No lost lease and no rejection leaves nothing to abandon."""
        harness = report_harness()
        harness.transport.answer(answer(applied=2))

        report = await harness.client.report(WORKER_ID, (_event_image_item(), _selfie_item()))

        assert report.lease_lost_ids == ()
        assert report.rejected_ids == ()
        assert records_for(harness.sink, LEASE_LOST_EVENT) == []

    async def test_a_clean_batch_logs_one_info_line_and_never_one_per_item(self) -> None:
        """A three-item batch is one applied fact, so it is one line."""
        harness = report_harness()
        harness.transport.answer(answer(applied=3))
        items = (
            _event_image_item(item_id=ITEM_ONE),
            _event_image_item(item_id=ITEM_TWO),
            _event_image_item(item_id=ITEM_THREE),
        )

        await harness.client.report(WORKER_ID, items)

        flushed = records_for(harness.sink, FLUSHED_EVENT)
        assert len(flushed) == 1
        assert flushed[0].level == "info"
        assert flushed[0].trace_id == TRACE_ID
        assert flushed[0].model_extra == {
            "applied": 3,
            "itemIds": [ITEM_ONE, ITEM_TWO, ITEM_THREE],
        }
        assert _line_fields(flushed[0]) == FLUSHED_LINE_FIELDS, (
            "a flushed line names the applied count and the batch's ids and nothing "
            "else: the port declares kind, attempt, durationMs, queueKey and err, so a "
            "declared field added to the line is invisible to model_extra and only the "
            "whole emitted key set pins it (conventions §6.3, §6.6), got "
            f"{sorted(_line_fields(flushed[0]))}"
        )

    async def test_a_refused_batch_raises_and_is_not_retried_by_the_client(self) -> None:
        """A retryable status is the sweep's decision, not the client's."""
        harness = report_harness()
        harness.transport.answer(refusal(503))

        with pytest.raises(InternalApiError) as refusal_info:
            await harness.client.report(WORKER_ID, (_event_image_item(),))

        assert refusal_info.value.retryable is True
        assert len(harness.transport.requests) == 1


class TestRejectedItems:
    """U4 — a rejected entry is logged at error, discarded, and never retried.

    The route refuses an id it cannot find (``unknown_item``) and a selfie whose
    profile was withdrawn (``profile_withdrawn``); both are terminal, and neither
    may be re-sent by this client.
    """

    @pytest.mark.parametrize("reason", ["unknown_item", "profile_withdrawn"])
    async def test_a_rejected_entry_is_an_error_line_and_a_discarded_id(self, reason: str) -> None:
        """Each documented reason is one error line and one abandoned id."""
        harness = report_harness()
        harness.transport.answer(
            answer(
                applied=0,
                rejected=(build_rejected_item(index=0, id=ITEM_ONE, reason=reason),),
            )
        )

        report = await harness.client.report(WORKER_ID, (_event_image_item(),))

        assert report.rejected_ids == (ITEM_ONE,)
        assert report.lease_lost_ids == ()
        rejected = records_for(harness.sink, REJECTED_EVENT)
        assert len(rejected) == 1, "a rejected entry is one error line, not one per attempt"
        assert rejected[0].level == "error"
        assert rejected[0].item_id == ITEM_ONE
        assert rejected[0].model_dump()["itemId"] == ITEM_ONE, (
            "the item id must reach the operator under the §6.3 wire name"
        )
        assert rejected[0].model_extra == {"reason": reason}
        assert _line_fields(rejected[0]) == REJECTED_LINE_FIELDS, (
            "a rejected line names the id and its reason and nothing else: the port "
            "declares kind, attempt, durationMs, queueKey and err, so a declared field "
            "added to the line is invisible to model_extra and only the whole emitted "
            f"key set pins it (conventions §6.3, §6.6), got {sorted(_line_fields(rejected[0]))}"
        )
        assert len(harness.transport.requests) == 1, (
            "a rejected item is terminal; the client must not send it again"
        )


class TestReportCallCorrelation:
    """U10 — every call carries a timeout and a ``traceId``, and logs ids only."""

    async def test_every_call_carries_the_configured_timeout(self) -> None:
        """The deadline on the request is the client's, not httpx's default."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_event_image_item(),))

        timeout = harness.transport.requests[0].extensions["timeout"]
        assert isinstance(timeout, dict)
        assert timeout["read"] == pytest.approx(TIMEOUT_MS / 1000)
        assert harness.transport.requests[0].url == REPORT_URL

    async def test_the_call_line_carries_route_status_duration_and_item_ids_only(self) -> None:
        """The transport's one debug line is the whole record of the call."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_event_image_item(),))

        calls = records_for(harness.sink, CALL_EVENT)
        assert len(calls) == 1
        record = calls[0]
        assert record.level == "debug"
        assert record.trace_id == TRACE_ID
        assert record.duration_ms == 0
        assert record.model_extra == {
            "route": "report",
            "status": 200,
            "itemIds": [ITEM_ONE],
        }
        assert _line_fields(record) == CALL_LINE_FIELDS, (
            "the call line carries its route, its status, its duration and the item "
            "ids and nothing else, so a declared field added to it is caught "
            f"(conventions §6.3), got {sorted(_line_fields(record))}"
        )

    async def test_no_body_marker_reaches_a_log_line(self) -> None:
        """A line may name an id, never a field value from the item."""
        harness = report_harness()
        harness.transport.answer(answer(applied=2))
        marker = "item-value-marker-4f4f4f4f"
        failed = build_event_image_report_item(
            id=ITEM_ONE,
            outcome=ReportOutcome.failed,
            error=build_report_error(code=ErrorCode.corrupt_image, message=marker, retryable=False),
        )

        await harness.client.report(WORKER_ID, (_event_image_item(item_id=ITEM_TWO), failed))

        lines = logged_text(harness.sink)
        assert marker not in lines, "a request body value must never reach a log line (§6.6)"
        assert DETECTION_MODEL not in lines


class TestReportReplay:
    """U11 — a replayed batch is the same bytes, so the server can make it a no-op.

    The lease predicate rides the write filter, so a second application of the
    same body matches the same row only while the lease is still this worker's.
    That is a server fact; what the worker owns is that a replay sends the same
    body rather than one carrying a nonce, a timestamp or a per-call id.
    """

    async def test_a_replayed_batch_sends_byte_identical_content(self) -> None:
        """Two sends of one batch are indistinguishable on the wire."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))
        harness.transport.answer(answer(applied=1))
        items = (_event_image_item(), _selfie_item())

        await harness.client.report(WORKER_ID, items)
        await harness.client.report(WORKER_ID, items)

        first, second = (request.content for request in harness.transport.requests)
        assert first == second, (
            "a report body carries no nonce, timestamp or per-call id; a replay must be "
            "the same bytes, so the lease predicate alone decides it"
        )

    async def test_the_body_carries_no_per_call_field(self) -> None:
        """The whole body is the documented shape: nothing varies but the items."""
        harness = report_harness()
        harness.transport.answer(answer(applied=1))

        await harness.client.report(WORKER_ID, (_event_image_item(),))

        body = _body(harness.transport.requests[0])
        assert set(body) == {"workerId", "items"}
        assert set(_items_of(harness.transport.requests[0])[0]) == EVENT_IMAGE_FIELDS
