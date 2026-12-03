"""An in-process S3-compatible object store, served through ``respx``.

Contract: `docs/CONVENTIONS.md` §3 — the unit and contract layers substitute
``respx`` for the wire, so no spec opens a socket — and the schema's §11.2, which
resolves a logical ``locationKey`` to a physical bucket, so the fake addresses an
object by ``(bucket, key)`` exactly as the store does.

The fake answers the two calls the storage port makes, ``PUT`` and ``GET``, in the
path-style shape a MinIO-compatible endpoint uses: ``/{bucket}/{objectKey}``. A
``PUT`` stores the exact body and answers the ETag an S3 store answers; a ``GET``
streams the stored bytes in :data:`STREAM_SLICE_BYTES` slices, so a spec can
observe *how much of the object the adapter had already written before it asked
for the next slice*. That observation is how the memory bound of the streaming
download is measured without reaching into the adapter's internals: a buffered
implementation leaves the spool empty until the last slice arrives.

An error row is scripted with :class:`ScriptedFailure`, so a spec can answer one
request with an S3 ``<Error>`` body, a broken body, a redirect or a bare status.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

__all__ = ["FakeObjectStore", "ScriptedFailure", "error_body", "observe"]

#: The slice a GET body is streamed in. Deliberately smaller than the adapter's
#: configured chunk, so a slice never hides a buffered read behind itself.
STREAM_SLICE_BYTES = 8 * 1024

#: The two path segments the fake refuses to answer, so a spec that forgot to
#: seed an object cannot mistake "absent" for "answered".
_NO_KEY_CODE = "NoSuchKey"


@dataclass(frozen=True)
class ScriptedFailure:
    """One answer the store gives instead of a success, for the error rows.

    A ``raise_after`` answer starts like a success and breaks mid-body, which is
    the shape a dropped connection takes: the status line and the first bytes
    arrive, and the transfer never completes.
    """

    status: int
    body: bytes = b""
    headers: tuple[tuple[str, str], ...] = field(default=())
    raise_after: int | None = None
    error: Exception = field(default_factory=lambda: httpx.ReadTimeout("the store stopped sending"))
    raise_immediately: Exception | None = None


def observe(yielded: int) -> None:
    """Proxy for the default observer, which records nothing.

    Args:
        yielded: The bytes the store had already streamed before this slice.

    """


class FakeObjectStore:
    """The in-process object store: state, answers and the observation seam."""

    def __init__(self, observer: Callable[[int], None] | None = None) -> None:
        """Bind the observer a streamed GET reports its progress to.

        Args:
            observer: Called with the bytes already streamed *before* each slice,
                so an observation that runs at slice ``n`` sees the spool after
                ``n`` writes. ``None`` records nothing, which is what a spec that
                only asserts the answer needs.

        """
        self.objects: dict[tuple[str, str], bytes] = {}
        self.requests: list[httpx.Request] = []
        self.failures: list[ScriptedFailure] = []
        self._observer = observer or observe

    def seed(self, bucket: str, key: str, payload: bytes) -> None:
        """Put an object in the store, as the uploader would have.

        Args:
            bucket: The physical bucket the object lives in.
            key: The object key inside that bucket.
            payload: The exact bytes the store holds.

        """
        self.objects[(bucket, key)] = payload

    def payload(self, bucket: str, key: str) -> bytes:
        """Return the bytes the store holds under one object.

        Args:
            bucket: The physical bucket.
            key: The object key.

        Returns:
            The stored bytes.

        Raises:
            KeyError: When the object is absent, which no spec may mistake for a
                successful answer.

        """
        return self.objects[(bucket, key)]

    def has(self, bucket: str, key: str) -> bool:
        """Return whether an object is stored.

        Args:
            bucket: The physical bucket.
            key: The object key.

        Returns:
            True when the object is present.

        """
        return (bucket, key) in self.objects

    def script(self, failure: ScriptedFailure) -> None:
        """Answer the next request with a failure instead of a success.

        Args:
            failure: The answer to give; one scripted answer serves one request,
                so the request after it is answered normally.

        """
        self.failures.append(failure)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one request as the store would.

        Args:
            request: The request the adapter sent.

        Returns:
            The store's answer: a stored object, a stored PUT, or the scripted
            failure.

        """
        self.requests.append(request)

        if self.failures:
            failure = self.failures.pop(0)

            if failure.raise_immediately is not None:
                raise failure.raise_immediately

            if failure.raise_after is not None:
                return httpx.Response(
                    200, content=self._truncated(failure.raise_after, failure.error)
                )

            return httpx.Response(
                failure.status, headers=dict(failure.headers), content=failure.body
            )

        bucket, _, key = request.url.path.lstrip("/").partition("/")

        if request.method == "PUT":
            return self._put(bucket, key, await request.aread())

        if request.method == "GET":
            return self._get(bucket, key)

        return httpx.Response(405)

    def _put(self, bucket: str, key: str, payload: bytes) -> httpx.Response:
        """Store one body and answer the ETag an S3 store answers.

        Args:
            bucket: The physical bucket the PUT names.
            key: The object key the PUT names.
            payload: The body the caller sent.

        Returns:
            A ``200`` carrying the object's ETag.

        """
        self.objects[(bucket, key)] = payload
        return httpx.Response(200, headers={"etag": _etag(payload)})

    def _get(self, bucket: str, key: str) -> httpx.Response:
        """Answer a GET, streaming the object in bounded slices.

        Args:
            bucket: The physical bucket the GET names.
            key: The object key the GET names.

        Returns:
            A ``200`` streaming the stored bytes, or a ``404`` carrying the S3
            ``NoSuchKey`` body the real store sends.

        """
        payload = self.objects.get((bucket, key))

        if payload is None:
            return httpx.Response(
                404, content=error_body(_NO_KEY_CODE, "The specified key does not exist.")
            )

        return httpx.Response(
            200,
            headers={"content-length": str(len(payload)), "etag": _etag(payload)},
            content=self._slices(payload),
        )

    async def _slices(self, payload: bytes) -> AsyncIterator[bytes]:
        """Yield the object in bounded slices, reporting what was already streamed.

        Args:
            payload: The stored bytes.

        Yields:
            The next slice, after the observer has seen the bytes sent before it.

        """
        for start in range(0, len(payload), STREAM_SLICE_BYTES):
            self._observer(start)
            yield payload[start : start + STREAM_SLICE_BYTES]

    async def _truncated(self, bound: int, error: Exception) -> AsyncIterator[bytes]:
        """Start a body and break it, as a connection that dies mid-transfer does.

        Args:
            bound: How many bytes of a 10 MiB body to send before breaking.
            error: The failure the transfer raises.

        Yields:
            A slice per step, until the bound is reached.

        Raises:
            Exception: The bound ``error``, unchanged, once the body is spent.

        """
        payload = bytes(range(256)) * (10 * 1024 * 1024 // 256)

        for start in range(0, bound, STREAM_SLICE_BYTES):
            self._observer(start)
            yield payload[start : min(start + STREAM_SLICE_BYTES, bound)]

        raise error


def _etag(payload: bytes) -> str:
    """Return a quoted, opaque entity tag for one body.

    The value is a digest rather than the store's own algorithm: an ETag is opaque
    to the caller (it validates presence and change, never a known value), so a
    spec compares two ETags for equality, never against a literal.

    Args:
        payload: The object body.

    Returns:
        The tag, in the quoted shape an S3 store sends.

    """
    return f'"{hashlib.sha256(payload).hexdigest()}"'


def error_body(code: str, message: str) -> bytes:
    """Return an S3 ``<Error>`` document with the two fields the port parses.

    Args:
        code: The provider's error code, e.g. ``NoSuchKey``.
        message: The provider's human-readable message.

    Returns:
        The XML body, in the shape the S3-compatible endpoints send.

    """
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Error>"
        f"<Code>{code}</Code>"
        f"<Message>{message}</Message>"
        "<RequestId>4442587FB7D0A2F9</RequestId>"
        "<HostId>store.example.test</HostId>"
        "</Error>"
    ).encode()
