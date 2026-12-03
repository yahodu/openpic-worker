"""The egress guards: the no-network rule as an enforced fixture, not a warning.

Contract: `docs/CONVENTIONS.md` §3 — "**No test touches the network.**
``respx.mock(assert_all_mocked=True)`` is installed by an autouse fixture for every
test that can egress, and a session fixture patches ``socket.socket.connect`` to
raise on any non-loopback address. An unhandled request is a bug, not a warning."

Two guards, both autouse:

- `socket_guard` (session) patches `socket.socket.connect`, `connect_ex`,
  `sendto`, `sendmsg` and `socket.getaddrinfo`, so a raw socket — stream or
  datagram — or a name lookup to anything but loopback raises
  :class:`NetworkAccessError` before a packet leaves the process. Loopback and
  unix-domain sockets stay reachable: the compose stack and the local fakes need
  them.
- `egress_router` (function) installs a respx router for the hermetic layers, so
  an unmocked HTTP request fails the test that made it. It is inert for
  `integration` and `e2e`, which reach the compose services over real loopback
  HTTP.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import TYPE_CHECKING, cast

import pytest
import respx

from fixtures.markers import LAYER_MARKERS, layer_marker_for_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: The layers whose traffic the respx router must answer. The compose layers are
#: deliberately absent: they talk to mongod, Redis and MinIO over loopback.
_HERMETIC_LAYERS = frozenset({"unit", "docs"})


class NetworkAccessError(RuntimeError):
    """A test tried to reach a host outside loopback."""


def is_loopback(host: str) -> bool:
    """Return whether the guard may let a connection to `host` through.

    Args:
        host: The host part of a connect target, or the name being resolved.

    Returns:
        True for `localhost`, any address in `127.0.0.0/8` and `::1`; False for
        anything else, including a `host:port` pair or a URI, which is not a host.

    """
    if host == "localhost":
        return True

    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def router_applies_to(layer: str | None) -> bool:
    """Return whether the respx router guards an item of `layer`.

    Args:
        layer: One registered layer marker, or ``None`` for an unmapped item.

    Returns:
        True only for the hermetic layers; the compose layers need their services.

    """
    return layer in _HERMETIC_LAYERS


def _item_layer(node: pytest.Item | pytest.Collector) -> str | None:
    """Return the layer an item runs under.

    Args:
        node: The collected item or collector the fixture was requested for.

    Returns:
        The layer marker the item declares, or the one its path maps to.

    """
    for mark in node.iter_markers():
        if mark.name in LAYER_MARKERS:
            return mark.name

    return layer_marker_for_path(node.path)


def _refusal(target: str) -> NetworkAccessError:
    """Build the refusal raised for a non-loopback target.

    Args:
        target: The host or address the test tried to reach.

    Returns:
        The exception naming the target, so the failure explains itself.

    """
    message = (
        f"network access to {target!r} is refused: the test harness allows loopback and "
        "unix-domain sockets only (conventions §3). Mock the request with respx, or reach "
        "the compose service over 127.0.0.1."
    )
    return NetworkAccessError(message)


@pytest.fixture(scope="session", autouse=True)
def socket_guard() -> Iterator[None]:
    """Refuse every non-loopback socket connect, datagram and name lookup.

    Yields:
        Nothing; the guard is active from the first test until the session ends.

    """
    # The stdlib signatures use private aliases; the shims keep the exact runtime
    # behaviour by passing every argument through unchanged.
    original_connect: Callable[..., object] = socket.socket.connect
    original_connect_ex: Callable[..., object] = socket.socket.connect_ex
    original_sendto: Callable[..., object] = socket.socket.sendto
    original_sendmsg: Callable[..., object] = socket.socket.sendmsg
    original_getaddrinfo: Callable[..., object] = socket.getaddrinfo

    def guard_address(address: object) -> None:
        """Refuse a non-loopback peer named by a datagram call.

        Args:
            address: The call's address argument: a `(host, port)` tuple, or the
                unix-domain path a unix socket passes.

        Raises:
            NetworkAccessError: When the address is a tuple naming a host outside
                loopback.

        """
        if isinstance(address, tuple) and not is_loopback(str(address[0])):
            raise _refusal(str(address[0]))

    def guarded_connect(sock: socket.socket, address: tuple[str, int] | str | bytes) -> None:
        guard_address(address)
        original_connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: tuple[str, int] | str | bytes) -> object:
        guard_address(address)

        return original_connect_ex(sock, address)

    def guarded_sendto(sock: socket.socket, data: bytes, *args: object) -> int:
        guard_address(args[-1] if args else None)

        return cast("Callable[..., int]", original_sendto)(sock, data, *args)

    def guarded_sendmsg(sock: socket.socket, buffers: object, *args: object) -> int:
        # sendmsg(buffers[, ancdata[, flags[, address]]]): only the fourth positional
        # argument names a peer, and only an unconnected socket passes one.
        if len(args) >= 3:
            guard_address(args[2])

        return cast("Callable[..., int]", original_sendmsg)(sock, buffers, *args)

    def guarded_getaddrinfo(
        host: str | bytes | None,
        port: str | int | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> object:
        name = host.decode() if isinstance(host, bytes) else host

        if name is not None and name != "" and not is_loopback(name):
            raise _refusal(name)

        return original_getaddrinfo(host, port, family, type, proto, flags)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", guarded_sendto)
    monkeypatch.setattr(socket.socket, "sendmsg", guarded_sendmsg)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    try:
        yield
    finally:
        monkeypatch.undo()


@pytest.fixture(autouse=True)
def egress_router(request: pytest.FixtureRequest) -> Iterator[respx.MockRouter | None]:
    """Install a respx router for a hermetic item, and nothing for a compose item.

    Args:
        request: The fixture request, whose node decides the layer.

    Yields:
        The live router when the layer is hermetic, so a spec can add its routes;
        ``None`` for the compose layers, which must reach their real services.

    """
    if not router_applies_to(_item_layer(request.node)):
        yield None
        return

    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        yield router
