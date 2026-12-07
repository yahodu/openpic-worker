"""U1-U10 — the Upstash REST adapter: the command shape and the poison discipline.

Contract: `docs/API Contract.md` §10.4 — "Upstash Redis is **transport only**.
MongoDB holds durable job state … A lost broker message is a non-event"; the
queue-swap surface is ``enqueue(envelope, queueKey)``, ``claim(queueKey, n) →
envelope[]``, ``ack(messageId)``, ``nack(messageId, delaySeconds)``; "the broker's
message id lives only in ``processing.queueRef.messageId``" — and
`docs/CONVENTIONS.md` §6.2 (``warn`` is for degraded-but-continuing and lists the
poison message), §6.4 (the event names, including ``queue.poison_message``), §6.5
(``UPSTASH_REDIS_REST_TOKEN`` is a never-log value) and §7 (every knob is a
setting, every I/O call carries a timeout, and a backing service sits behind a
port).

The adapter this module specifies does not exist yet: it is the specification the
implementation is written against. The contract it pins, in one place:

- Construction is keyword-only: ``url`` (``QUEUE_URL``), ``token`` (a
  ``SecretStr``, ``QUEUE_TOKEN``), ``timeout_ms`` (``QUEUE_TIMEOUT_MS``),
  ``clock`` (a ``Clock``), ``logger`` (a ``Logger``) and ``transport`` (an
  ``httpx.AsyncBaseTransport``; ``None`` builds the real one). Every seam is
  injected, so no client, clock or sink is reachable as module-level state.
- ``provider`` reports ``"upstash"``: the value a caller stamps into
  ``processing.queueRef.provider``.
- Every call is one ``POST`` of a JSON command array to the configured URL, with
  ``Authorization: Bearer <token>`` and the configured timeout as the request's
  deadline. ``enqueue`` sends ``["LPUSH", queueKey, envelopeJson]`` — the
  envelope's canonical JSON, keys in model order — and returns the integer the
  broker reports, which is the queue depth after the push. ``claim`` sends
  ``["RPOP", queueKey, "<count>"]``; a ``null`` (or empty-list) result is an empty
  queue and not an error.
- ``enqueue`` validates the envelope against §10.4 **before** the wire and takes
  a mapping as well as a model, because the producer of a payload is not this
  worker (conventions §4, "parse at the boundary, once"). A payload that fails
  validation is a local refusal: the broker never sees it, so the worker cannot
  publish a poison message.
- ``claim`` parses every payload of the popped batch before any of them is
  returned or retired. A payload that is not a valid §10.4 envelope is a **poison
  message**: it is dropped from the queue, every valid payload of the same batch
  is pushed back in the order the pop returned them (so the list order is
  restored and nothing behind the poison is lost), exactly one ``warn
  queue.poison_message`` names the queue key and never the body — and only then
  does the call raise ``UpstreamContractError``, so the key still drains while the
  drift stays visible to the caller. The rescued payloads come back on the next
  claim, in their original order.
- ``claim`` returns ``ClaimedMessage`` values carrying the envelope, the queue
  key and an opaque broker handle (``message_id``), oldest first.
- ``ack`` retires the local claim and sends nothing; ``nack`` pushes the payload
  back at the head with ``attempt`` one higher — one delivery spent and the other
  nine pointer fields unchanged (ADR-0028) — so it is claimed behind everything
  already enqueued. An unknown handle is a no-op for both, because a redelivered
  batch may be retired twice.
- A response that breaks the pinned shape — a non-JSON body, or a ``result`` of
  the wrong type — raises ``UpstreamContractError`` and logs exactly one ``error
  queue.upstream_contract_violation`` carrying ``provider``, ``operation`` and
  ``queueKey``, never the token.
- A transport failure is classified, not swallowed: ``QueueTransportError``
  carries ``retryable``. A connection error, an aborted request, a timeout, a 429
  and a 5xx are retryable; a 401 and a 403 are not. A non-retryable failure
  reaches the broker exactly once — the classification is acted on, not merely
  attached — while how many attempts a retryable failure spends inside the
  adapter's own bounded budget is the implementation's business and is not pinned
  here.
- ``aclose`` drains the client and is idempotent, so the boot may close an
  adapter it never used.

Nothing in this module needs a real socket: the transport is the `respx` router
the harness installs, or an in-process fake of the REST shim.
"""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from factories import build_queue_ref
from fakes.queue_rest import FakeBroker
from fixtures.queue_builders import (
    QUEUE_CREDENTIAL,
    QUEUE_URL,
    queue_logger,
    upstash_queue,
)
from fixtures.queue_contract import HIGH_KEY, NORMAL_KEY, envelope, respent
from openpic_worker.adapters.queue.upstash import UpstashQueue
from openpic_worker.contracts.envelope import Priority, QueueEnvelope, queue_key_for
from openpic_worker.ports.queue import QueueError, QueueTransportError, UpstreamContractError
from pydantic import ValidationError

if TYPE_CHECKING:
    from openpic_worker.logging.memory_sink import MemorySink
    from openpic_worker.ports.queue import ClaimedMessage, QueuePort
    from respx import MockRouter

pytestmark = pytest.mark.unit

#: The provider the adapter reports, and the value a caller stamps into
#: ``processing.queueRef.provider``.
PROVIDER = "upstash"

#: The deadline a spec configures when it judges the request's timeout.
CONFIGURED_TIMEOUT_MS = 2_500

#: The seam names the adapter's constructor must expose (conventions §3, §7).
REQUIRED_SEAMS = ("url", "token", "timeout_ms", "transport", "clock", "logger")

#: A distinctive marker inside a poison payload, so a spec can prove the body
#: never reaches a log line.
POISON_MARKER = "poison-marker-8f8f8f"

#: Poison shape one: a §10.4 envelope carrying a field the contract forbids.
POISON_EXTRA = json.dumps(
    {
        **cast("dict[str, object]", json.loads(envelope(0).model_dump_json())),
        "url": f"https://objects.example.test/{POISON_MARKER}",
    }
)

#: Poison shape two: not JSON at all, which is what a truncated write looks like.
POISON_TRUNCATED = f"}}{POISON_MARKER}"


class Recorder:
    """Record the requests a spec expects, and answer every call with one response."""

    def __init__(self, response: httpx.Response) -> None:
        """Bind the response every call is answered with.

        Args:
            response: The broker answer to return.

        """
        self.response = response
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record one request and answer it.

        Args:
            request: The POSTed command.

        Returns:
            The bound response.

        """
        self.requests.append(request)
        return self.response


class Raiser:
    """Raise one transport failure at the first call, as a broken transport does."""

    def __init__(self, error: Exception) -> None:
        """Bind the failure to raise.

        Args:
            error: The failure the transport raises.

        """
        self.error = error

    async def __call__(self, _request: httpx.Request) -> httpx.Response:
        """Raise the bound failure.

        Args:
            _request: The POSTed command, unused.

        Raises:
            Exception: The bound failure, unchanged.

        """
        raise self.error


def _commands(requests: list[httpx.Request]) -> list[list[str]]:
    """Return the command array of each recorded request.

    Args:
        requests: The requests the adapter sent.

    Returns:
        One command array per request, decoded from its JSON body.

    """
    decoded = [cast("list[object]", json.loads(request.content)) for request in requests]
    return [[str(part) for part in command] for command in decoded]


def _untrusted(**pollution: object) -> dict[str, object]:
    """Return a §10.4 envelope's wire mapping with extra keys folded in.

    Args:
        **pollution: The keys a producer added that §10.4 forbids.

    Returns:
        The mapping, which a mapping-taking boundary must refuse.

    """
    wire = cast("dict[str, object]", json.loads(envelope(0).model_dump_json()))
    return {**wire, **pollution}


async def _claim_one(queue: QueuePort, item: QueueEnvelope) -> ClaimedMessage:
    """Enqueue one envelope and claim it, for a spec that needs a live handle.

    Args:
        queue: The adapter under test.
        item: The envelope to enqueue.

    Returns:
        The claimed message, whose handle the spec acks or nacks.

    """
    await queue.enqueue(item, HIGH_KEY)
    claimed = await queue.claim(HIGH_KEY, 1)
    return claimed[0]


class TestEnqueueCommand:
    """U1-U2 — the push is one documented command, and only a valid envelope is sent."""

    async def test_enqueue_sends_the_documented_command_array(
        self, egress_router: MockRouter
    ) -> None:
        """LPUSH, the queue key and the canonical envelope JSON: nothing else."""
        recorder = Recorder(httpx.Response(200, json={"result": 3}))
        egress_router.post(QUEUE_URL).mock(side_effect=recorder)
        queue = upstash_queue(timeout_ms=CONFIGURED_TIMEOUT_MS)

        depth = await queue.enqueue(envelope(0), HIGH_KEY)
        await queue.aclose()

        assert depth == 3
        assert _commands(recorder.requests) == [
            ["LPUSH", HIGH_KEY, envelope(0).model_dump_json()],
        ]

    async def test_the_push_carries_the_token_and_the_configured_timeout(
        self, egress_router: MockRouter
    ) -> None:
        """The credential travels as the bearer header, and the deadline is the setting."""
        recorder = Recorder(httpx.Response(200, json={"result": 1}))
        egress_router.post(QUEUE_URL).mock(side_effect=recorder)
        queue = upstash_queue(timeout_ms=CONFIGURED_TIMEOUT_MS)

        await queue.enqueue(envelope(0), HIGH_KEY)
        await queue.aclose()

        request = recorder.requests[0]
        deadline = cast("dict[str, float]", request.extensions["timeout"])
        assert request.method == "POST"
        assert str(request.url).rstrip("/") == QUEUE_URL
        assert request.headers["authorization"] == f"Bearer {QUEUE_CREDENTIAL}"
        assert deadline["read"] == pytest.approx(CONFIGURED_TIMEOUT_MS / 1000)

    @pytest.mark.parametrize(
        "pollution",
        [{"url": "https://objects.example.test/leak"}, {"messageId": "broker-1"}],
        ids=["extra-url", "extra-broker-id"],
    )
    async def test_an_envelope_that_fails_validation_never_reaches_the_broker(
        self, egress_router: MockRouter, pollution: dict[str, object]
    ) -> None:
        """A local refusal is the guard: the worker cannot publish a poison message."""
        broker = FakeBroker()
        egress_router.post(QUEUE_URL).mock(side_effect=broker)
        queue = upstash_queue()

        with pytest.raises(ValidationError):
            await queue.enqueue(_untrusted(**pollution), HIGH_KEY)
        await queue.aclose()

        assert broker.commands == []

    async def test_an_envelope_missing_a_section_10_4_field_never_reaches_the_broker(
        self, egress_router: MockRouter
    ) -> None:
        """A pointer that lost a field is refused locally, never guessed at."""
        broker = FakeBroker()
        egress_router.post(QUEUE_URL).mock(side_effect=broker)
        queue = upstash_queue()
        truncated = cast("dict[str, object]", json.loads(envelope(0).model_dump_json()))
        del truncated["traceId"]

        with pytest.raises(ValidationError):
            await queue.enqueue(truncated, HIGH_KEY)
        await queue.aclose()

        assert broker.commands == []


class TestClaimCommand:
    """U3 — one RPOP with the count, and an empty answer is not an error."""

    async def test_claim_sends_rpop_with_the_key_and_the_requested_count(
        self, egress_router: MockRouter
    ) -> None:
        """The claim is one pop of exactly the batch size the caller asked for."""
        broker = FakeBroker()
        egress_router.post(QUEUE_URL).mock(side_effect=broker)
        queue = upstash_queue()

        claimed = await queue.claim(NORMAL_KEY, 2)
        await queue.aclose()

        assert claimed == ()
        assert broker.commands == [["RPOP", NORMAL_KEY, "2"]]

    @pytest.mark.parametrize(
        "answer",
        [{"result": None}, {"result": []}],
        ids=["null-result", "empty-list-result"],
    )
    async def test_an_empty_answer_is_an_empty_claim_not_an_error(
        self, egress_router: MockRouter, answer: dict[str, object]
    ) -> None:
        """A drained queue is the normal idle path, so it must not be reported as a fault."""
        logger, sink = queue_logger()
        egress_router.post(QUEUE_URL).mock(return_value=httpx.Response(200, json=answer))
        queue = upstash_queue(logger=logger)

        claimed = await queue.claim(NORMAL_KEY, 3)
        await queue.aclose()

        assert claimed == ()
        assert [record for record in sink.records if record.level in {"error", "warn"}] == []

    async def test_claim_returns_the_batch_oldest_first_with_its_handles(self) -> None:
        """The pop order is the claim order, and every message names its key."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        items = [envelope(index) for index in range(3)]

        for item in items:
            await queue.enqueue(item, NORMAL_KEY)
        claimed = await queue.claim(NORMAL_KEY, 3)
        await queue.aclose()

        assert [message.envelope for message in claimed] == items
        assert [message.queue_key for message in claimed] == [NORMAL_KEY] * 3


class TestPoisonDiscipline:
    """U4-U5 — the batch is parsed whole, and a poison payload cannot stall the key."""

    @pytest.mark.parametrize("poison", [POISON_EXTRA, POISON_TRUNCATED], ids=["json", "truncated"])
    async def test_a_poison_payload_does_not_abandon_the_valid_payloads_behind_it(
        self, poison: str
    ) -> None:
        """A raise on the first bad payload would lose the batch it already popped."""
        broker = FakeBroker()
        broker.inject_tail(NORMAL_KEY, poison)
        queue = upstash_queue(httpx.MockTransport(broker))
        first, second = envelope(0), envelope(1)

        await queue.enqueue(first, NORMAL_KEY)
        await queue.enqueue(second, NORMAL_KEY)
        with pytest.raises(UpstreamContractError):
            await queue.claim(NORMAL_KEY, 3)
        await queue.aclose()

        assert broker.depth(NORMAL_KEY) == 2
        assert broker.contents(NORMAL_KEY) == [second.model_dump_json(), first.model_dump_json()]
        assert poison not in broker.contents(NORMAL_KEY)

    async def test_the_poison_payload_is_dropped_once_and_the_order_is_restored(self) -> None:
        """The rescued payloads come back in their original order; the poison is gone."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        first, second = envelope(0), envelope(1)

        await queue.enqueue(first, NORMAL_KEY)
        broker.inject_head(NORMAL_KEY, POISON_EXTRA)
        await queue.enqueue(second, NORMAL_KEY)
        with pytest.raises(UpstreamContractError):
            await queue.claim(NORMAL_KEY, 3)
        rescued = await queue.claim(NORMAL_KEY, 3)
        await queue.aclose()

        assert [message.envelope for message in rescued] == [first, second]
        assert broker.depth(NORMAL_KEY) == 0

    async def test_exactly_one_warn_names_the_key_and_never_the_body(self) -> None:
        """One line per poison payload, carrying the queue key and no message content."""
        broker = FakeBroker()
        logger, sink = queue_logger()
        queue = upstash_queue(httpx.MockTransport(broker), logger=logger)

        await queue.enqueue(envelope(0), NORMAL_KEY)
        broker.inject_head(NORMAL_KEY, POISON_EXTRA)
        with pytest.raises(UpstreamContractError):
            await queue.claim(NORMAL_KEY, 3)
        await queue.aclose()

        poisons = [record for record in sink.records if record.event == "queue.poison_message"]
        assert len(poisons) == 1
        assert poisons[0].level == "warn"
        assert poisons[0].queue_key == NORMAL_KEY
        logged = json.dumps([record.model_dump() for record in sink.records])
        assert POISON_MARKER not in logged
        assert QUEUE_CREDENTIAL not in logged


class TestUpstreamContract:
    """U6 — an answer outside the pinned shape is a violation, and it is reported."""

    async def test_a_non_json_body_raises_upstream_contract_error(
        self, egress_router: MockRouter
    ) -> None:
        """A proxy's HTML page is not a broker answer, and must not be parsed as one."""
        logger, sink = queue_logger()
        egress_router.post(QUEUE_URL).mock(
            return_value=httpx.Response(200, content=b"<html>gateway timeout</html>")
        )
        queue = upstash_queue(logger=logger)

        with pytest.raises(UpstreamContractError) as failure:
            await queue.enqueue(envelope(0), HIGH_KEY)
        await queue.aclose()

        _assert_reported(sink, "enqueue", HIGH_KEY)
        assert QUEUE_CREDENTIAL not in str(failure.value)

    async def test_a_push_result_that_is_not_an_integer_raises_upstream_contract_error(
        self, egress_router: MockRouter
    ) -> None:
        """The push answer is a list length; a string is schema drift."""
        logger, sink = queue_logger()
        egress_router.post(QUEUE_URL).mock(return_value=httpx.Response(200, json={"result": "3"}))
        queue = upstash_queue(logger=logger)

        with pytest.raises(UpstreamContractError):
            await queue.enqueue(envelope(0), HIGH_KEY)
        await queue.aclose()

        _assert_reported(sink, "enqueue", HIGH_KEY)

    async def test_a_claim_result_that_is_not_a_list_raises_upstream_contract_error(
        self, egress_router: MockRouter
    ) -> None:
        """The pop answer is a list of payloads or null; an object is drift."""
        logger, sink = queue_logger()
        egress_router.post(QUEUE_URL).mock(
            return_value=httpx.Response(200, json={"result": {"payload": "nope"}})
        )
        queue = upstash_queue(logger=logger)

        with pytest.raises(UpstreamContractError):
            await queue.claim(HIGH_KEY, 1)
        await queue.aclose()

        _assert_reported(sink, "claim", HIGH_KEY)


def _assert_reported(sink: MemorySink, operation: str, queue_key: str) -> None:
    """Assert exactly one violation line, naming the provider and the operation.

    Args:
        sink: The sink the adapter logged through.
        operation: The operation the violation happened on.
        queue_key: The queue key the call named.

    """
    assert [record.event for record in sink.records] == ["queue.upstream_contract_violation"]
    record = sink.records[0]
    fields = record.model_dump()
    assert record.level == "error"
    assert record.queue_key == queue_key
    assert fields["provider"] == PROVIDER
    assert fields["operation"] == operation
    assert QUEUE_CREDENTIAL not in json.dumps(fields)


class TestTransportClassification:
    """U8 — a broken transport is classified retryable or not, and acted on."""

    @pytest.mark.parametrize(
        ("error", "retryable"),
        [
            (httpx.ConnectError("connection refused"), True),
            (httpx.RemoteProtocolError("peer closed the connection"), True),
            (httpx.ReadTimeout("the broker did not answer"), True),
        ],
        ids=["connection-error", "aborted-request", "timeout"],
    )
    async def test_a_broken_transport_is_retryable(
        self, egress_router: MockRouter, error: Exception, retryable: bool
    ) -> None:
        """A connection the broker never answered is worth another attempt."""
        egress_router.post(QUEUE_URL).mock(side_effect=Raiser(error))
        queue = upstash_queue()

        with pytest.raises(QueueTransportError) as failure:
            await queue.enqueue(envelope(0), HIGH_KEY)
        await queue.aclose()

        assert failure.value.retryable is retryable

    @pytest.mark.parametrize(
        "status", [429, 500, 503], ids=["throttled", "server-error", "unavailable"]
    )
    async def test_a_throttled_or_broken_broker_is_retryable(
        self, egress_router: MockRouter, status: int
    ) -> None:
        """A 429 or a 5xx is the one durable answer that may be worth repeating."""
        egress_router.post(QUEUE_URL).mock(
            return_value=httpx.Response(status, json={"error": "busy"})
        )
        queue = upstash_queue()

        with pytest.raises(QueueTransportError) as failure:
            await queue.enqueue(envelope(0), HIGH_KEY)
        await queue.aclose()

        assert failure.value.retryable is True

    @pytest.mark.parametrize("status", [401, 403], ids=["unauthorized", "forbidden"])
    async def test_a_refused_credential_is_not_retryable_and_is_not_retried(
        self, egress_router: MockRouter, status: int
    ) -> None:
        """A refused token is configuration, so the adapter must not spend another attempt."""
        route = egress_router.post(QUEUE_URL).mock(
            return_value=httpx.Response(status, json={"error": "refused"})
        )
        queue = upstash_queue()

        with pytest.raises(QueueTransportError) as failure:
            await queue.enqueue(envelope(0), HIGH_KEY)
        await queue.aclose()

        assert failure.value.retryable is False
        assert route.call_count == 1


class TestLocalClaim:
    """U7 — ack sends nothing, nack puts the payload back one attempt higher, unknown is a no-op."""

    async def test_ack_retires_the_claim_and_sends_nothing(self) -> None:
        """The broker already dropped the payload on the pop, so nothing is sent."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        message = await _claim_one(queue, envelope(0))
        sent_before = list(broker.commands)

        await queue.ack(message.message_id)
        sent_by_ack = list(broker.commands)
        again = await queue.claim(HIGH_KEY, 1)
        await queue.aclose()

        assert sent_by_ack == sent_before
        assert again == ()

    async def test_nack_re_pushes_the_payload_with_one_more_delivery_spent(self) -> None:
        """The retry is the same pointer with `attempt` one higher, not a re-generated one."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        first, second = envelope(0), envelope(1)

        await queue.enqueue(first, HIGH_KEY)
        await queue.enqueue(second, HIGH_KEY)
        message = (await queue.claim(HIGH_KEY, 1))[0]
        await queue.nack(message.message_id)
        await queue.aclose()

        assert broker.commands[-1] == ["LPUSH", HIGH_KEY, respent(first).model_dump_json()]
        assert broker.contents(HIGH_KEY) == [
            respent(first).model_dump_json(),
            second.model_dump_json(),
        ]

    async def test_a_nacked_payload_is_claimed_behind_what_was_already_enqueued(self) -> None:
        """A retry never jumps the backlog that is already waiting."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        first, second, third = envelope(0), envelope(1), envelope(2)

        await queue.enqueue(first, HIGH_KEY)
        await queue.enqueue(second, HIGH_KEY)
        message = (await queue.claim(HIGH_KEY, 1))[0]
        await queue.enqueue(third, HIGH_KEY)
        await queue.nack(message.message_id)
        rest = await queue.claim(HIGH_KEY, 3)
        await queue.aclose()

        assert [claimed.envelope for claimed in rest] == [second, third, respent(first)]

    @pytest.mark.parametrize("operation", ["ack", "nack"], ids=["ack", "nack"])
    async def test_an_unknown_handle_is_a_no_op(self, operation: str) -> None:
        """A redelivered batch may be retired twice, so a stale handle must not raise."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        item = envelope(0)

        await queue.enqueue(item, HIGH_KEY)
        sent_before = list(broker.commands)

        if operation == "ack":
            await queue.ack("no-such-broker-handle")
        else:
            await queue.nack("no-such-broker-handle")

        sent_by_retire = list(broker.commands)
        claimed = await queue.claim(HIGH_KEY, 1)
        await queue.aclose()

        assert sent_by_retire == sent_before
        assert [message.envelope for message in claimed] == [item]


class TestQueueKeys:
    """U9 — the two logical queues stay apart, and priority maps to exactly one key."""

    async def test_each_priority_drains_from_its_own_key(self) -> None:
        """High is `q:selfie`, normal is `q:image`, as §10.4 fixes them."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        high, normal = envelope(0), envelope(1)

        assert queue_key_for(Priority.high) == HIGH_KEY
        assert queue_key_for(Priority.normal) == NORMAL_KEY
        await queue.enqueue(high, queue_key_for(Priority.high))
        await queue.enqueue(normal, queue_key_for(Priority.normal))
        claimed_high = await queue.claim(queue_key_for(Priority.high), 1)
        claimed_normal = await queue.claim(queue_key_for(Priority.normal), 1)
        await queue.aclose()

        assert [message.envelope for message in claimed_high] == [high]
        assert [message.envelope for message in claimed_normal] == [normal]

    async def test_a_claim_never_reads_the_other_key(self) -> None:
        """Priority is the caller's decision, so a claim touches only the key it names."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        item = envelope(0)

        await queue.enqueue(item, HIGH_KEY)
        wrong_key = await queue.claim(NORMAL_KEY, 1)
        right_key = await queue.claim(HIGH_KEY, 1)
        await queue.aclose()

        assert wrong_key == ()
        assert [message.envelope for message in right_key] == [item]
        assert [command[:2] for command in broker.commands] == [
            ["LPUSH", HIGH_KEY],
            ["RPOP", NORMAL_KEY],
            ["RPOP", HIGH_KEY],
        ]


class TestInjection:
    """U10, U12 — the provider is reported, and the seams belong to the caller."""

    async def test_the_adapter_reports_the_upstash_provider(self) -> None:
        """The provider is a fact of the adapter, not of a call."""
        queue = upstash_queue()

        assert queue.provider == PROVIDER
        await queue.aclose()

    async def test_the_provider_and_the_handle_fill_the_queue_ref(self) -> None:
        """`processing.queueRef` is where the broker identity is allowed to live."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        item = envelope(0)

        message = await _claim_one(queue, item)
        provider = queue.provider
        await queue.aclose()

        reference = build_queue_ref(
            queue_key=message.queue_key,
            provider=provider,
            message_id=message.message_id,
        )
        assert reference.queue_key == HIGH_KEY
        assert reference.provider == PROVIDER
        assert reference.message_id == message.message_id

    async def test_two_adapters_never_share_a_transport_or_a_claim_registry(self) -> None:
        """Two workers in one process are two adapters, not one global client."""
        first_broker, second_broker = FakeBroker(), FakeBroker()
        first = upstash_queue(httpx.MockTransport(first_broker))
        second = upstash_queue(httpx.MockTransport(second_broker))

        await first.enqueue(envelope(0), HIGH_KEY)
        claimed = await second.claim(HIGH_KEY, 1)
        await first.aclose()
        await second.aclose()

        assert claimed == ()
        assert first_broker.verbs() == ["LPUSH"]
        assert second_broker.verbs() == ["RPOP"]

    async def test_the_draining_close_is_idempotent(self) -> None:
        """The boot may close an adapter it already closed."""
        queue = upstash_queue(httpx.MockTransport(FakeBroker()))
        await queue.enqueue(envelope(0), HIGH_KEY)

        first = await queue.aclose()
        second = await queue.aclose()

        assert first is None
        assert second is None

    def test_the_adapter_takes_every_seam_as_a_keyword(self) -> None:
        """A seam a caller cannot name would be a global wearing a parameter's clothes."""
        parameters = inspect.signature(UpstashQueue.__init__).parameters

        for name in REQUIRED_SEAMS:
            assert name in parameters, f"UpstashQueue.__init__ must take {name!r}"
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY, (
                f"{name!r} must be keyword-only, so a caller cannot pass a seam by position"
            )


class TestInstanceIsolation:
    """U12 — the claim registry belongs to one adapter, so handles never leak across it.

    A module-level registry would look identical from a single adapter while two
    adapters in one process shared their claims: each mints its handles from the
    same counter, so the second claim overwrites the first entry and a ``nack``
    re-pushes a payload through the wrong broker. These specs observe the two
    adapters only through the port, so any registry that is not per instance
    reddens them.
    """

    async def test_a_handle_minted_by_one_adapter_is_a_no_op_on_another(self) -> None:
        """The foreign adapter holds nothing under that handle, so it sends nothing."""
        first_broker, second_broker = FakeBroker(), FakeBroker()
        first = upstash_queue(httpx.MockTransport(first_broker))
        second = upstash_queue(httpx.MockTransport(second_broker))
        item = envelope(0)

        handle = (await _claim_one(first, item)).message_id
        await second.nack(handle)
        sent_by_second = list(second_broker.commands)
        depth_on_second = second_broker.depth(HIGH_KEY)
        await first.nack(handle)
        await first.aclose()
        await second.aclose()

        assert sent_by_second == []
        assert depth_on_second == 0
        assert first_broker.commands[-1] == ["LPUSH", HIGH_KEY, respent(item).model_dump_json()]

    async def test_ack_retires_the_claim_so_a_later_nack_sends_nothing(self) -> None:
        """A retired handle is unknown, so the retry cannot re-push an acked payload."""
        broker = FakeBroker()
        queue = upstash_queue(httpx.MockTransport(broker))
        message = await _claim_one(queue, envelope(0))
        sent_before = list(broker.commands)

        await queue.ack(message.message_id)
        await queue.nack(message.message_id)
        sent_after_retire = list(broker.commands)
        depth_after_retire = broker.depth(HIGH_KEY)
        await queue.aclose()

        assert sent_after_retire == sent_before
        assert depth_after_retire == 0

    async def test_two_adapters_mint_distinct_handles_for_their_own_claims(self) -> None:
        """Two registries minted from the same counter would hand out one handle twice."""
        first_broker, second_broker = FakeBroker(), FakeBroker()
        first = upstash_queue(httpx.MockTransport(first_broker))
        second = upstash_queue(httpx.MockTransport(second_broker))

        first_message = await _claim_one(first, envelope(0))
        second_message = await _claim_one(second, envelope(1))
        await first.aclose()
        await second.aclose()

        assert first_message.message_id
        assert second_message.message_id
        assert first_message.message_id != second_message.message_id

    async def test_a_foreign_handle_never_retires_a_local_claim(self) -> None:
        """The handle names one adapter's claim; only that adapter may act on it."""
        first_broker, second_broker = FakeBroker(), FakeBroker()
        first = upstash_queue(httpx.MockTransport(first_broker))
        second = upstash_queue(httpx.MockTransport(second_broker))
        first_item, second_item = envelope(0), envelope(1)

        first_handle = (await _claim_one(first, first_item)).message_id
        second_handle = (await _claim_one(second, second_item)).message_id
        sent_before = (first_broker.verbs(), second_broker.verbs())

        await first.nack(second_handle)
        await second.nack(first_handle)
        sent_by_foreign_nacks = (first_broker.verbs(), second_broker.verbs())
        await first.nack(first_handle)
        await second.nack(second_handle)
        await first.aclose()
        await second.aclose()

        assert sent_by_foreign_nacks == sent_before
        assert first_broker.commands[-1] == [
            "LPUSH",
            HIGH_KEY,
            respent(first_item).model_dump_json(),
        ]
        assert second_broker.commands[-1] == [
            "LPUSH",
            HIGH_KEY,
            respent(second_item).model_dump_json(),
        ]


def test_the_two_failures_share_one_base_error() -> None:
    """A caller may catch the queue's own base error for either failure mode."""
    assert issubclass(UpstreamContractError, QueueError)
    assert issubclass(QueueTransportError, QueueError)
