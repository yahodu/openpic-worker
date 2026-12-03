"""U9 and U10 — datagram egress, the hole the socket guard leaves open.

Contract: `docs/CONVENTIONS.md` §3 — "**No test touches the network.** ... a session
fixture patches ``socket.socket.connect`` to raise on any non-loopback address. An
unhandled request is a bug, not a warning."

``fixtures.network.socket_guard`` patches ``socket.socket.connect`` and
``socket.getaddrinfo`` only. Measured against the harness as shipped: a TCP
``socket.socket.connect`` to ``192.0.2.1`` is refused, while a UDP ``connect_ex``
returns errno 0 and ``socket.socket.sendto`` still hands the datagram to the kernel —
an unconnected UDP write reaches the network with no patch involved at all.

Both datagram call sites must be refused, and loopback must keep working: a guard
that breaks the real stack is as wrong as one that lets a packet out. Neither probe
needs a timeout — UDP never waits for a peer, so a RED run neither hangs nor depends
on the runner's routing table, and under GREEN the refusal is immediate.

Three spellings exist, and the guard has to own each one: ``sendto`` takes the peer
as its last argument, ``connect_ex`` returns errno instead of raising, and
``sendmsg`` takes the peer as a fourth argument after a scatter/gather buffer list.
The third was still the raw stdlib function when these rows were added — on this
interpreter ``socket.socket.sendmsg`` is the only ``sendmsg`` that exists, so the
class method is the whole surface and a module-level pin would name no symbol.

The refusal type, the loopback predicate and the TCP arms are pinned in
``tests/unit/test_harness_network.py`` and ``tests/unit/test_harness_egress_attempts.py``;
this module owns the three datagram call sites those pins never touch.
"""

from __future__ import annotations

import socket

import pytest
from fixtures.network import NetworkAccessError

pytestmark = pytest.mark.unit

#: The RFC 5737 TEST-NET-1 address: never routed, documented for exactly this use.
PUBLIC_ADDRESS = "192.0.2.1"

#: The discard port, as the existing TCP pins use it.
PUBLIC_PORT = 9

#: A loopback wait must not hang the suite; the guard answers in microseconds.
CONNECT_TIMEOUT_SECONDS = 1.0


class TestDatagramEgressIsRefused:
    """U9 — an unconnected UDP write and a UDP ``connect_ex`` are refused."""

    def test_sendto_a_public_address_is_refused(self) -> None:
        """``sendto`` on an unconnected datagram must never reach the kernel."""
        with (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram,
            pytest.raises(NetworkAccessError) as refused,
        ):
            datagram.sendto(b"probe", (PUBLIC_ADDRESS, PUBLIC_PORT))

        assert PUBLIC_ADDRESS in str(refused.value), (
            "the refusal must name the address it blocked so the failure explains itself, "
            f"got {str(refused.value)!r}"
        )

    def test_connect_ex_a_public_address_is_refused(self) -> None:
        """``connect_ex`` reports errno instead of raising, so the guard must raise."""
        with (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram,
            pytest.raises(NetworkAccessError) as refused,
        ):
            datagram.connect_ex((PUBLIC_ADDRESS, PUBLIC_PORT))

        assert PUBLIC_ADDRESS in str(refused.value), (
            "a UDP connect that returns errno 0 reads as a successful connection and leaves "
            "every later sendto unguarded; the refusal must name the address, got "
            f"{str(refused.value)!r}"
        )

    def test_sendmsg_a_public_address_is_refused(self) -> None:
        """``sendmsg`` carries its peer in a fourth argument, so it must be guarded too."""
        with (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram,
            pytest.raises(NetworkAccessError) as refused,
        ):
            datagram.sendmsg([b"probe"], [], 0, (PUBLIC_ADDRESS, PUBLIC_PORT))

        assert PUBLIC_ADDRESS in str(refused.value), (
            "sendmsg names its peer in the fourth argument of an unconnected datagram, so a "
            "guard that patches only connect/connect_ex/sendto lets the datagram reach the "
            "kernel with no address check; the refusal must name the address, got "
            f"{str(refused.value)!r}"
        )


class TestLoopbackDatagramsAreAllowed:
    """U10 — loopback datagrams stay usable under the guard."""

    def test_a_loopback_datagram_round_trip_is_allowed(self) -> None:
        """A real loopback datagram must survive the guard untouched.

        The bounded timeout belongs to the socket, not to a sleep: a datagram that the
        guard swallowed would otherwise wait for a peer that never answers.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
            server.bind(("127.0.0.1", 0))
            server.settimeout(CONNECT_TIMEOUT_SECONDS)
            host, port = server.getsockname()

            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
                client.sendto(b"ping", (host, port))
                received, _ = server.recvfrom(4)

        assert received == b"ping", (
            "the guard allows loopback and unix-domain sockets only (conventions §3), so a "
            f"loopback datagram must arrive; the listener got {received!r}"
        )

    def test_a_loopback_connect_ex_is_allowed(self) -> None:
        """A connected loopback datagram must still answer errno 0."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
            server.bind(("127.0.0.1", 0))
            _, port = server.getsockname()

            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram:
                code = datagram.connect_ex(("127.0.0.1", port))

        assert code == 0, (
            "a loopback datagram must connect, or the guard breaks the compose stack it "
            f"exists to protect (conventions §3); connect_ex returned {code}"
        )

    def test_a_loopback_sendmsg_with_an_explicit_address_is_allowed(self) -> None:
        """A guarded ``sendmsg`` must still deliver a loopback datagram.

        The bounded timeout belongs to the listener socket, not to a sleep: a
        datagram the guard swallowed would otherwise wait for a peer that never
        answers.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
            server.bind(("127.0.0.1", 0))
            server.settimeout(CONNECT_TIMEOUT_SECONDS)
            host, port = server.getsockname()

            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
                client.sendmsg([b"ping"], [], 0, (host, port))
                received, _ = server.recvfrom(4)

        assert received == b"ping", (
            "the guard allows loopback and unix-domain sockets only (conventions §3), so a "
            "loopback sendmsg must still arrive; the listener got "
            f"{received!r}"
        )
