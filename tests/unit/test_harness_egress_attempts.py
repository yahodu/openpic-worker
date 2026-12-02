"""U2, U3 and U4 — the probes that *do* the forbidden thing and must be stopped.

Contract: `docs/CONVENTIONS.md` §3 — "**No test touches the network.**
``respx.mock(assert_all_mocked=True)`` is installed by an autouse fixture for every
test that can egress, and a session fixture patches ``socket.socket.connect`` to
raise on any non-loopback address. An unhandled request is a bug, not a warning."

This module is deliberately import-free: it names no harness symbol, so it cannot
fail on a missing harness package. Each probe *attempts* the egress and asserts
that the harness stopped it, which is what makes the guard measurable:

- **U2** — an httpx request to an unmocked URL must raise, and the refusal must be
  the transport guard's ("not mocked"), not a real connection failure.
- **U3** — a raw connection to ``192.0.2.1`` (RFC 5737 TEST-NET-1) must be refused
  with a ``RuntimeError`` naming the address. Under RED the connection reaches the
  kernel and times out: that timeout is the proof the guard is missing.
- **U4** — a loopback round trip and a unix-domain round trip must be untouched, so
  the compose services and the local fakes stay reachable.

The refusal type itself, the loopback predicate and the layer rule are pinned in
``tests/unit/test_harness_network.py``.
"""

from __future__ import annotations

import socket

import httpx
import pytest

pytestmark = pytest.mark.unit

#: An unresolvable ``.test`` name (RFC 6761 reserves the TLD), so a request that
#: escapes the guard can only fail: it can never reach a real host.
UNMOCKED_URL = "https://queue.example.test/api/v1/unmocked"

#: The RFC 5737 TEST-NET-1 address: never routed, documented for exactly this use.
PUBLIC_ADDRESS = "192.0.2.1"

#: A name no resolver can answer, used for the lookup half of the guard.
PUBLIC_HOSTNAME = "storage.example.test"

#: A refused connect must not hang the suite; the guard answers in microseconds.
CONNECT_TIMEOUT_SECONDS = 1.0


class TestUnhandledRequestIsStopped:
    """U2 — an httpx request with no route fails the test it is made in."""

    def test_an_unhandled_sync_request_is_refused(self) -> None:
        """The autouse router must turn an unmocked request into a failure."""
        with pytest.raises(AssertionError) as unhandled:
            httpx.get(UNMOCKED_URL)

        message = str(unhandled.value)

        assert "not mocked" in message, (
            "an unmocked request must be reported by the respx guard "
            f"(assert_all_mocked, conventions §3), got {message!r}"
        )
        assert not isinstance(unhandled.value, httpx.TransportError), (
            "the request must be intercepted before a transport error can replace the guard's "
            "diagnosis; a TransportError means it was attempted for real"
        )

    async def test_an_unhandled_async_request_is_refused(self) -> None:
        """The async transport must be guarded too, not only the sync client."""
        async with httpx.AsyncClient() as client:
            with pytest.raises(AssertionError) as unhandled:
                await client.get(UNMOCKED_URL)

        assert "not mocked" in str(unhandled.value), (
            "an unmocked async request must be reported by the respx guard, "
            f"got {str(unhandled.value)!r}"
        )


class TestNonLoopbackEgressIsRefused:
    """U3 — a raw connection to a non-loopback address is refused before it leaves."""

    def test_a_connection_to_a_public_address_is_refused(self) -> None:
        """``socket.create_connection`` must raise before any packet is sent."""
        with pytest.raises(RuntimeError) as refused:
            socket.create_connection((PUBLIC_ADDRESS, 9), timeout=CONNECT_TIMEOUT_SECONDS)

        assert PUBLIC_ADDRESS in str(refused.value), (
            "the refusal must name the address it blocked so the failure explains itself, "
            f"got {str(refused.value)!r}"
        )

    def test_a_socket_object_refuses_a_public_address_too(self) -> None:
        """Patching only ``create_connection`` would leave this call open."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as raw:
            raw.settimeout(CONNECT_TIMEOUT_SECONDS)

            with pytest.raises(RuntimeError) as refused:
                raw.connect((PUBLIC_ADDRESS, 9))

        assert PUBLIC_ADDRESS in str(refused.value), (
            f"the socket-level refusal must name the address, got {str(refused.value)!r}"
        )

    def test_a_public_host_name_is_refused_without_a_lookup(self) -> None:
        """The name must be refused by the guard, never by a failing DNS query."""
        with pytest.raises(RuntimeError) as refused:
            socket.getaddrinfo(PUBLIC_HOSTNAME, 443)

        message = str(refused.value)

        assert PUBLIC_HOSTNAME in message, (
            f"the refusal must name the host it blocked, got {message!r}"
        )
        assert "Name or service not known" not in message, (
            "the guard must refuse an unresolvable name itself; a resolver failure means the "
            f"lookup left the process, got {message!r}"
        )


class TestLoopbackIsAllowed:
    """U4 — loopback and unix-domain sockets stay usable under the guard."""

    def test_a_loopback_connection_is_allowed(self) -> None:
        """A real loopback round trip must survive the guard untouched."""
        with socket.create_server(("127.0.0.1", 0)) as listener:
            host, port = listener.getsockname()

            with socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_SECONDS) as peer:
                connection, _ = listener.accept()
                with connection:
                    connection.sendall(b"ping")
                    assert peer.recv(4) == b"ping"

    def test_a_unix_domain_socket_is_allowed(self) -> None:
        """A unix socket has no host to classify and must not be refused.

        The abstract namespace is used so the pin needs no filesystem path: a
        ``tmp_path`` socket would be refused by the kernel once ``TMPDIR`` is long,
        which would make the pin fail for its environment instead of its rule.
        """
        socket_name = "\0openpic-harness-probe"

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(socket_name)
            listener.listen(1)

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(CONNECT_TIMEOUT_SECONDS)
                client.connect(socket_name)

                connection, _ = listener.accept()
                with connection:
                    connection.sendall(b"pong")
                    assert client.recv(4) == b"pong"
