"""An in-memory control plane behind the transport, for the internal-API specs.

Contract: `docs/CONVENTIONS.md` §3 — a unit spec substitutes an in-memory fake (or
``respx``) and never touches the network — and §7, which puts the control plane
behind an injected seam.

The fake is a fake and not a mock: it records every request the worker's client
sent and answers each one with the response the spec scripted, or raises the
failure the spec scripted. A spec can therefore assert both halves of the call in
one place — the bytes and headers that went out, and the answer the client had to
classify — without a socket and without patching the client itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import httpx

__all__ = ["FakeControlPlane"]


class FakeControlPlane:
    """A scripted server: records each request, answers with the queued outcome."""

    def __init__(self) -> None:
        """Start with no request recorded and no scripted answer."""
        self.requests: list[httpx.Request] = []
        self._script: list[httpx.Response | Exception] = []

    def answer(self, response: httpx.Response) -> None:
        """Queue one response to return.

        Args:
            response: The answer the next request receives.

        """
        self._script.append(response)

    def fail(self, error: Exception) -> None:
        """Queue one transport failure to raise instead of answering.

        Args:
            error: The failure the next request raises, unchanged.

        """
        self._script.append(error)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record one request and answer it from the script.

        Args:
            request: The request the client sent.

        Returns:
            The scripted response.

        Raises:
            Exception: The scripted transport failure, when the spec queued one.

        """
        self.requests.append(request)
        if not self._script:
            message = "FakeControlPlane has no scripted answer left"
            raise AssertionError(message)
        outcome = self._script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
