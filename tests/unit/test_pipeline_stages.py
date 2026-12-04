"""U10 and the per-envelope report wiring — the pipeline pump and who owns the batch.

Contract: `docs/CONVENTIONS.md` §6.3 — an item-scoped line names the envelope its
own work item came from, the process builds **one** ``InternalApiClient`` and, for
**each** claimed envelope, one ``ReportClient`` and one ``ReportBatcher`` over a
logger obtained by ``process_logger.bind(tenantId=…, eventId=…)``, flushed before
that envelope's work ends; a batch never mixes envelopes and the 100-item cap is a
per-envelope cap — and the schema's §18.1, whose division of responsibility gives
concurrency and "download and processing concurrent, adapt to whichever is slower"
to the worker, and `docs/API Contract.md` §10.3.2 for the report answer.

The module under test is ``openpic_worker.pipeline.stages``. Its contract:

- ``run_pipelined(items, *, fetch, handle) -> list[Result]`` starts the next item's
  ``fetch`` before awaiting the current item's ``handle``, so a download overlaps
  the inference of the item before it in **both** orderings of relative speed; the
  results come back in item order and a failing stage cancels the prefetch it
  started.
- ``reporter_for_envelope(envelope, *, client, logger, worker_id) -> ReportBatcher``
  builds the one client and batcher an envelope's items are flushed through, with
  the logger bound to that envelope's ``tenantId``/``eventId``, so a lease-lost
  warn or a rejected entry names the right item's envelope and nothing raises out
  of the flush.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

import httpx
import pytest
from factories import build_event_image_report_item, build_queue_envelope, build_rejected_item
from factories import mongo as documents
from fakes.api_control_plane import FakeControlPlane
from fixtures.api_builders import internal_api
from fixtures.log_records import records_for
from fixtures.report_builders import answer
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.stages import reporter_for_envelope, run_pipelined
from openpic_worker.runtime.clock import fixed_clock

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.report import RejectedItem

pytestmark = pytest.mark.unit

#: The process trace id and worker id, and nothing item-scoped (conventions §6.3).
TRACE_ID = "trace-under-test"
WORKER_ID = "worker-under-test"

#: The instant the injected clock starts from.
INSTANT = documents.CREATED_AT

#: The line a lost lease emits, at ``warn``.
LEASE_LOST_EVENT = "pipeline.lease_lost"

#: The line a rejected entry emits, at ``error``.
REJECTED_EVENT = "pipeline.report.rejected"

#: How many event-loop turns a bounded wait may take before it is a failure.
YIELD_BUDGET = 2_000

#: The two items the pump is driven with.
ITEMS = ("first", "second")


async def _wait_until(timeline: list[tuple[str, str]], predicate: Callable[[], bool]) -> bool:
    """Yield to the loop until ``predicate`` holds, within a bounded number of turns.

    Args:
        timeline: The shared event list, for the failure message.
        predicate: The condition the pump must reach.

    Returns:
        ``True`` when the condition held; ``False`` when the budget ran out, so the
        caller fails with a named reason instead of parking the suite.

    """
    for _ in range(YIELD_BUDGET):
        if predicate():
            return True
        await asyncio.sleep(0)
    del timeline
    return predicate()


def _gated_pump(
    timeline: list[tuple[str, str]],
    gates: Mapping[str, asyncio.Event],
) -> tuple[
    Callable[[str], Awaitable[str]],
    Callable[[str, str], Awaitable[str]],
]:
    """Build the two stage callables the pump drives, each gated by name.

    Args:
        timeline: The shared event list every stage appends to.
        gates: The release event each stage waits on, keyed by ``"<stage>:<item>"``.

    Returns:
        The ``fetch`` and ``handle`` callables.

    """

    async def fetch(item: str) -> str:
        """Download one item's payload, after the gate.

        Args:
            item: The item to fetch.

        Returns:
            The payload the handler receives.

        """
        timeline.append(("download_start", item))
        await gates[f"download:{item}"].wait()
        timeline.append(("download_end", item))
        return f"payload:{item}"

    async def handle(item: str, payload: str) -> str:
        """Infer one item's result from its payload, after the gate.

        Args:
            item: The item to handle.
            payload: The bytes the fetch stage produced.

        Returns:
            The result, which carries the payload so a mismatch is visible.

        """
        timeline.append(("infer_start", item))
        await gates[f"infer:{item}"].wait()
        timeline.append(("infer_end", item))
        return f"{item}<-{payload}"

    return fetch, handle


class TestThePrefetchedDownload:
    """U10 — the next item's download overlaps the current item's inference."""

    @pytest.mark.parametrize(
        "inference_finishes_first",
        [True, False],
        ids=["infer-first", "download-first"],
    )
    async def test_the_two_stages_are_in_flight_at_the_same_time(
        self, inference_finishes_first: bool
    ) -> None:
        """Both orderings show a download and an inference holding the loop together."""
        gates = {
            f"{stage}:{item}": asyncio.Event() for stage in ("download", "infer") for item in ITEMS
        }
        #: The first download must finish before inference can start, and the second
        #: inference has nothing in front of it: only the pair under test is held.
        gates[f"download:{ITEMS[0]}"].set()
        gates[f"infer:{ITEMS[1]}"].set()
        timeline: list[tuple[str, str]] = []
        fetch, handle = _gated_pump(timeline, gates)
        pump = asyncio.create_task(
            run_pipelined(ITEMS, fetch=fetch, handle=handle),
            name="pipelined-pump",
        )

        both_started = await _wait_until(
            timeline,
            lambda: (
                ("download_start", ITEMS[1]) in timeline and ("infer_start", ITEMS[0]) in timeline
            ),
        )
        if not both_started:
            pump.cancel()
            with suppress(asyncio.CancelledError):
                await pump
        assert both_started, (
            "the next item's download must start while the current item's inference runs, "
            "in both orderings of relative speed; the observed sequence was "
            f"{timeline}"
        )

        first_to_finish = (
            f"infer:{ITEMS[0]}" if inference_finishes_first else f"download:{ITEMS[1]}"
        )
        for gate in (first_to_finish, f"infer:{ITEMS[0]}", f"download:{ITEMS[1]}"):
            gates[gate].set()
        results = await asyncio.wait_for(pump, timeout=5.0)

        downloads_start = timeline.index(("download_start", ITEMS[1]))
        downloads_end = timeline.index(("download_end", ITEMS[1]))
        inferences_start = timeline.index(("infer_start", ITEMS[0]))
        inferences_end = timeline.index(("infer_end", ITEMS[0]))
        assert inferences_start < downloads_end, (
            "the inference was already running when the next item's download finished, so "
            f"the two overlap; the observed sequence was {timeline}"
        )
        assert downloads_start < inferences_end, (
            "the next item's download had started before this item's inference finished, "
            f"so the two overlap; the observed sequence was {timeline}"
        )
        assert results == [f"{ITEMS[0]}<-payload:{ITEMS[0]}", f"{ITEMS[1]}<-payload:{ITEMS[1]}"], (
            "the results come back in item order and each item keeps its own payload; got "
            f"{results}"
        )


class TestThePerEnvelopeReporter:
    """The per-envelope client: one batch per envelope, on that envelope's logger."""

    def _harness(self) -> tuple[MemorySink, Logger, FakeControlPlane]:
        """Build the process logger and the scripted control plane.

        Returns:
            The sink, the process logger (which carries no item scope) and the
            scripted transport.

        """
        sink = MemorySink()
        logger = Logger(sink, "trace", {"traceId": TRACE_ID, "workerId": WORKER_ID})
        return sink, logger, FakeControlPlane()

    def _envelope(self, *, tenant_id: str, event_id: str) -> QueueEnvelope:
        """Build an envelope scoped to one tenant and event.

        Args:
            tenant_id: The tenant the envelope names.
            event_id: The event the envelope names.

        Returns:
            The validated envelope.

        """
        return build_queue_envelope(
            kind="event_image",
            tenant_id=tenant_id,
            event_id=event_id,
            trace_id=TRACE_ID,
            attempt=0,
        )

    async def test_a_lost_lease_warns_once_per_id_on_the_envelopes_own_logger(self) -> None:
        """Every lost id is one warn, the record names its envelope, and nothing raises."""
        sink, logger, transport = self._harness()
        envelope = self._envelope(tenant_id=documents.TENANT_ID, event_id=documents.EVENT_ID)
        first = build_event_image_report_item(id="6704aa000000000000000201")
        second = build_event_image_report_item(id="6704aa000000000000000202")
        transport.answer(answer(applied=0, lease_lost=2))
        batcher = reporter_for_envelope(
            envelope,
            client=internal_api(
                httpx.MockTransport(transport), logger=logger, clock=fixed_clock(INSTANT)
            ),
            logger=logger,
            worker_id=WORKER_ID,
        )

        batcher.add(first)
        batcher.add(second)
        await batcher.flush()

        warns = records_for(sink, LEASE_LOST_EVENT)
        assert len(warns) == 2, (
            "the answer's ``leaseLost`` is a count, so the client discards every id in the "
            f"batch and warns once for each; got {len(warns)} warns"
        )
        assert all(record.level == "warn" for record in warns)
        assert {record.item_id for record in warns} == {first.id, second.id}
        dumped = [record.model_dump(exclude_none=True) for record in warns]
        for line in dumped:
            assert line["tenantId"] == envelope.tenant_id, (
                "an item-scoped line names the envelope its item came from; got "
                f"{line.get('tenantId')!r}"
            )
            assert line["eventId"] == envelope.event_id
            assert line["traceId"] == TRACE_ID
            assert line["workerId"] == WORKER_ID

    async def test_a_rejected_entry_is_one_error_on_the_envelopes_own_logger(self) -> None:
        """A refused entry names its id and reason, on the envelope's bound logger."""
        sink, logger, transport = self._harness()
        envelope = self._envelope(tenant_id=documents.TENANT_ID, event_id=documents.EVENT_ID)
        rejected: RejectedItem = build_rejected_item(
            id="6704aa000000000000000203", reason="unknown_kind", index=0
        )
        item = build_event_image_report_item(id=rejected.id)
        transport.answer(answer(applied=0, rejected=(rejected,)))
        batcher = reporter_for_envelope(
            envelope,
            client=internal_api(
                httpx.MockTransport(transport), logger=logger, clock=fixed_clock(INSTANT)
            ),
            logger=logger,
            worker_id=WORKER_ID,
        )

        batcher.add(item)
        await batcher.flush()

        errors = records_for(sink, REJECTED_EVENT)
        assert len(errors) == 1, f"one rejected entry is one error line; got {len(errors)}"
        assert errors[0].level == "error"
        assert errors[0].item_id == rejected.id
        assert (errors[0].model_extra or {}).get("reason") == rejected.reason
        line = errors[0].model_dump(exclude_none=True)
        assert line["tenantId"] == envelope.tenant_id
        assert line["eventId"] == envelope.event_id

    async def test_two_envelopes_produce_lines_that_differ_on_their_own_ids(self) -> None:
        """A batch never mixes envelopes: item *i* names envelope *i*."""
        sink, logger, transport = self._harness()
        first_envelope = self._envelope(tenant_id=documents.TENANT_ID, event_id=documents.EVENT_ID)
        second_envelope = self._envelope(
            tenant_id=documents.OTHER_TENANT_ID, event_id=documents.hex_id("other-event")
        )
        client = internal_api(
            httpx.MockTransport(transport), logger=logger, clock=fixed_clock(INSTANT)
        )
        transport.answer(answer(applied=0, lease_lost=1))
        transport.answer(answer(applied=0, lease_lost=1))

        for envelope, item_id in (
            (first_envelope, "6704aa000000000000000211"),
            (second_envelope, "6704aa000000000000000212"),
        ):
            batcher = reporter_for_envelope(
                envelope, client=client, logger=logger, worker_id=WORKER_ID
            )
            batcher.add(build_event_image_report_item(id=item_id))
            await batcher.flush()

        warns = records_for(sink, LEASE_LOST_EVENT)
        assert len(warns) == 2
        first_line = warns[0].model_dump(exclude_none=True)
        second_line = warns[1].model_dump(exclude_none=True)
        assert first_line["tenantId"] == first_envelope.tenant_id
        assert second_line["tenantId"] == second_envelope.tenant_id
        assert first_line["eventId"] == first_envelope.event_id
        assert second_line["eventId"] == second_envelope.event_id
        assert (first_line["tenantId"], first_line["eventId"]) != (
            second_line["tenantId"],
            second_line["eventId"],
        ), "two envelopes with different ids must not produce identical lines"
