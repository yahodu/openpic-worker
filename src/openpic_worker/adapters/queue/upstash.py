"""The Upstash REST adapter: the one module that speaks the broker.

Contract: `docs/API Contract.md` §10.4 (Upstash Redis is transport only, the four
queue-swap methods, and "the broker's message id lives only in
``processing.queueRef.messageId``"), `docs/CONVENTIONS.md` §7 (a backing service
sits behind a port selected by ``QUEUE_PROVIDER``; every I/O call carries a
timeout) and §6 (``queue.poison_message`` at ``warn``,
``queue.upstream_contract_violation`` at ``error``; the REST token is a
never-log value).

Every command is one ``POST`` of a JSON command array to the REST endpoint, and
every answer is validated against a command-specific, strict model before the
caller sees a field of it. The transport, clock, logger and credential are
injected, so no client, clock or sink is module-level state.

Swap procedure: to move the worker to another broker, add a module beside this
one that satisfies ``openpic_worker.ports.queue.QueuePort``, register it in
``get_queue`` under a new ``QUEUE_PROVIDER`` value, and change the setting. No
domain model, no caller and no schema changes.

Poison discipline: ``claim`` parses the whole popped batch before returning
anything. A payload that fails §10.4 is dropped from the queue, the valid
payloads of the same batch are pushed back in pop order so nothing behind the
poison is lost, exactly one ``warn queue.poison_message`` names the queue key and
a payload hash (never the body), and only then the call raises
``UpstreamContractError`` once, so the key still drains.

``nack`` re-pushes the payload at the head immediately with ``attempt`` one
higher, so the nack spends exactly one delivery (ADR-0028); its other nine
fields are untouched, and byte identity with the popped payload is not a
requirement. That is the adapter behaviour that differs from a delayed queue:
the port guarantees FIFO over the enqueued messages, so a retried payload is
claimed behind the backlog, but the Upstash list has no delayed delivery and the
``delay_seconds`` argument is not honoured here. The memory adapter does honour
it.
"""

from __future__ import annotations

import hashlib
import secrets
from itertools import count
from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from openpic_worker.contracts.envelope import QueueEnvelope
from openpic_worker.ports.queue import (
    ClaimedMessage,
    QueueTransportError,
    UpstreamContractError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import SecretStr

    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock

__all__ = ["UpstashQueue"]

#: The provider value a caller stamps into ``processing.queueRef.provider``.
_PROVIDER = "upstash"

#: The event a poison payload is reported on, at ``warn`` (conventions §6.4).
_POISON_EVENT = "queue.poison_message"

#: The event a broker answer outside the pinned shape is reported on.
_VIOLATION_EVENT = "queue.upstream_contract_violation"

#: The statuses worth another attempt: a throttled or a broken endpoint.
_THROTTLED_STATUS = 429
_SERVER_ERROR_STATUS = 500


class _IntegerAnswer(BaseModel):
    """The pinned answer of a command that reports a length (``LPUSH``, ``LLEN``)."""

    model_config = ConfigDict(strict=True, extra="ignore")

    result: int


class _ClaimAnswer(BaseModel):
    """The pinned answer of ``RPOP``: payloads in pop order, or ``null``."""

    model_config = ConfigDict(strict=True, extra="ignore")

    result: list[str] | None


class UpstashQueue:
    """The Upstash Redis list behind the four-method queue port (contract §10.4).

    The adapter is transport only: the broker holds pointers, MongoDB holds the
    durable job state, and a lost message is a non-event. Every seam is a
    keyword, so a caller owns the transport, the clock, the logger and the
    credential.
    """

    def __init__(
        self,
        *,
        url: str,
        token: SecretStr,
        timeout_ms: int,
        clock: Clock,
        logger: Logger,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Bind the endpoint, the credential and the injected seams.

        Args:
            url: The REST endpoint (``QUEUE_URL``).
            token: The bearer credential (``QUEUE_TOKEN``); never logged.
            timeout_ms: The deadline of one broker call (``QUEUE_TIMEOUT_MS``).
            clock: The clock seam, for the adapter's own timing decisions.
            logger: The port the poison and violation lines go through.
            transport: The HTTP transport; ``None`` builds the real one lazily.

        """
        self._url = url
        self._token = token
        self._timeout_seconds = max(1, timeout_ms) / 1000
        self._clock = clock
        self._logger = logger
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._handles = count(1)
        #: A random per-instance component, so two adapters never mint one handle.
        self._handle_prefix = f"{_PROVIDER}:{secrets.token_hex(8)}"
        #: The handles this instance minted, so ``ack`` and ``nack`` can retire
        #: them. Per instance, so two adapters in one process own their own.
        self._claims: dict[str, ClaimedMessage] = {}
        self.provider = _PROVIDER

    async def enqueue(self, envelope: QueueEnvelope | Mapping[str, object], queue_key: str) -> int:
        """Validate the payload locally, then push it and return the new depth.

        Args:
            envelope: A validated envelope or its wire mapping. A mapping is
                validated against §10.4 before the wire, so a poison payload is
                refused locally and the broker never sees it.
            queue_key: ``q:selfie`` or ``q:image``.

        Returns:
            The queue depth the broker reports after the push.

        Raises:
            ValidationError: When the payload is not a §10.4 envelope.
            QueueTransportError: When the broker cannot be reached or refuses.
            UpstreamContractError: When the broker's answer is not a length.

        """
        validated = QueueEnvelope.model_validate(envelope)
        response = await self._post(
            ["LPUSH", queue_key, validated.model_dump_json()],
            operation="enqueue",
            queue_key=queue_key,
        )
        return self._decode(
            response, _IntegerAnswer, operation="enqueue", queue_key=queue_key
        ).result

    async def claim(self, queue_key: str, max: int) -> tuple[ClaimedMessage, ...]:
        """Pop a batch, validate it whole, and either return it or drain a poison.

        Args:
            queue_key: The key to pop from; a claim never reads another key.
            max: The most payloads one claim may take.

        Returns:
            The claimed messages, oldest first; empty when the key is drained.

        Raises:
            QueueTransportError: When the broker cannot be reached or refuses.
            UpstreamContractError: When the answer is not a list, or when a
                payload of the batch is poison. On poison the valid payloads are
                already rescued and the poison already logged.

        """
        response = await self._post(
            ["RPOP", queue_key, str(max)], operation="claim", queue_key=queue_key
        )
        answer = self._decode(response, _ClaimAnswer, operation="claim", queue_key=queue_key)
        valid, poisons = self._partition(answer.result or [])

        if poisons:
            await self._rescue(queue_key, valid)
            self._warn_poison(queue_key, poisons)
            message = f"claim on {queue_key} dropped {len(poisons)} poison payload(s)"
            raise UpstreamContractError(message)

        return tuple(self._mint(envelope, queue_key) for _payload, envelope in valid)

    async def ack(self, message_id: str) -> None:
        """Retire the local claim and send nothing.

        Args:
            message_id: The handle of a message a claim returned.

        """
        self._claims.pop(message_id, None)

    async def nack(self, message_id: str, delay_seconds: float = 0.0) -> None:
        """Push the payload back at the head, one delivery spent, behind the backlog.

        The nack spends exactly one delivery: the re-pushed JSON carries
        ``attempt`` one higher and the other nine fields unchanged, so the
        delivery budget crosses with the item (ADR-0028). An unknown handle is a
        no-op and increments nothing.

        Args:
            message_id: The handle of a message a claim returned.
            delay_seconds: Accepted for the port contract; the Upstash list has
                no delayed delivery, so the payload is re-pushed immediately.

        """
        held = self._claims.pop(message_id, None)
        if held is None:
            return
        if delay_seconds < 0:
            message = f"nack needs a non-negative delay, got {delay_seconds}"
            raise ValueError(message)
        respent = held.envelope.model_copy(update={"attempt": held.envelope.attempt + 1})
        await self._post(
            ["LPUSH", held.queue_key, respent.model_dump_json()],
            operation="nack",
            queue_key=held.queue_key,
        )

    async def depth(self, queue_key: str) -> int:
        """Return how many payloads wait on a key.

        Args:
            queue_key: The key to measure.

        Returns:
            The key's depth; zero for an absent key.

        """
        response = await self._post(["LLEN", queue_key], operation="depth", queue_key=queue_key)
        return self._decode(response, _IntegerAnswer, operation="depth", queue_key=queue_key).result

    async def aclose(self) -> None:
        """Drain the client; idempotent, so the boot may close it twice."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _http(self) -> httpx.AsyncClient:
        """Return the client, built on first use so an idle adapter owns no socket."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                timeout=self._timeout_seconds,
                headers={"Authorization": f"Bearer {self._token.get_secret_value()}"},
            )
        return self._client

    async def _post(self, command: list[str], *, operation: str, queue_key: str) -> httpx.Response:
        """Send one command array and classify a failed send.

        Args:
            command: The Redis command as a JSON array.
            operation: The port method the command belongs to.
            queue_key: The key the command names.

        Returns:
            The broker's response, when it answered with a success status.

        Raises:
            QueueTransportError: When the transport fails or the answer is an
                error status; ``retryable`` states whether another attempt may help.

        """
        try:
            response = await self._http().post(
                self._url,
                json=command,
                timeout=self._timeout_seconds,
            )
        except httpx.HTTPError as failure:
            message = f"queue transport failed on {operation} for {queue_key}"
            raise QueueTransportError(message, retryable=True) from failure

        if response.is_error:
            retryable = response.status_code == _THROTTLED_STATUS or (
                response.status_code >= _SERVER_ERROR_STATUS
            )
            message = f"queue {operation} for {queue_key} answered {response.status_code}"
            raise QueueTransportError(message, retryable=retryable)

        return response

    def _decode[Answer: BaseModel](
        self,
        response: httpx.Response,
        answer_type: type[Answer],
        *,
        operation: str,
        queue_key: str,
    ) -> Answer:
        """Validate one answer against its pinned model, or report the drift once.

        Args:
            response: The broker's success response.
            answer_type: The command-specific pinned shape.
            operation: The port method the answer belongs to.
            queue_key: The key the command named.

        Returns:
            The validated answer.

        Raises:
            UpstreamContractError: When the body is not JSON or breaks the shape;
                exactly one ``error queue.upstream_contract_violation`` is logged.

        """
        document: object = None
        try:
            document = response.json()
        except ValueError:
            document = None
        failure: ValidationError | None = None
        try:
            return answer_type.model_validate(document)
        except ValidationError as error:
            failure = error
        self._logger.error(
            _VIOLATION_EVENT,
            provider=self.provider,
            operation=operation,
            queue_key=queue_key,
        )
        message = f"{operation} on {queue_key} answered outside the pinned {self.provider} shape"
        raise UpstreamContractError(message) from failure

    def _partition(self, payloads: list[str]) -> tuple[list[tuple[str, QueueEnvelope]], list[str]]:
        """Split a popped batch into valid payloads and poison, preserving pop order.

        Args:
            payloads: The raw payloads, in the order the pop returned them.

        Returns:
            The valid ``(payload, envelope)`` pairs and the poison payloads, both
            in pop order.

        """
        valid: list[tuple[str, QueueEnvelope]] = []
        poisons: list[str] = []
        for payload in payloads:
            try:
                valid.append((payload, QueueEnvelope.model_validate_json(payload)))
            except ValidationError:
                poisons.append(payload)
        return valid, poisons

    async def _rescue(self, queue_key: str, valid: list[tuple[str, QueueEnvelope]]) -> None:
        """Push the valid payloads of a poisoned batch back in their original order.

        Args:
            queue_key: The key the batch came from.
            valid: The valid payloads, in pop order.

        """
        for payload, _envelope in valid:
            await self._post(["LPUSH", queue_key, payload], operation="claim", queue_key=queue_key)

    def _warn_poison(self, queue_key: str, poisons: list[str]) -> None:
        """Report each dropped payload at ``warn``, naming the key and a body hash.

        Args:
            queue_key: The key the poison came from.
            poisons: The dropped payloads; only their hashes reach the line.

        """
        for poison in poisons:
            self._logger.log(
                "warn",
                _POISON_EVENT,
                queue_key=queue_key,
                payloadHash=hashlib.sha256(poison.encode()).hexdigest(),
            )

    def _mint(self, envelope: QueueEnvelope, queue_key: str) -> ClaimedMessage:
        """Mint an opaque handle for a claimed payload and hold it for ack or nack.

        Args:
            envelope: The validated payload.
            queue_key: The key the payload came from.

        Returns:
            The claim carrying the handle the caller stamps into ``queueRef``.

        """
        handle = f"{self._handle_prefix}:{next(self._handles)}"
        message = ClaimedMessage(envelope=envelope, message_id=handle, queue_key=queue_key)
        self._claims[handle] = message
        return message
