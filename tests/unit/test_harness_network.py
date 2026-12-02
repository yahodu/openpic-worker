"""U2, U3 and U4 — the harness shapes behind the egress guards.

Contract: `docs/CONVENTIONS.md` §3 — "an autouse fixture for every test that can
egress, and a session fixture patches ``socket.socket.connect`` to raise on any
non-loopback address", while the compose services stay reachable.

The probes that *attempt* egress live in
``tests/unit/test_harness_egress_attempts.py`` and name no harness symbol, so they
fail by attempting even before the harness exists. This module pins the surface
those probes (and every later spec) depend on:

- ``fixtures.network.NetworkAccessError`` — the refusal is a ``RuntimeError``, so a
  spec can tell it apart from a failed assertion;
- ``fixtures.network.is_loopback(host)`` — the classification the guard applies,
  accepting ``127.0.0.0/8``, ``::1`` and ``localhost`` only;
- ``fixtures.network.router_applies_to(layer)`` — the transport guard covers the
  hermetic layers (``unit``, ``docs``) and must not cover the compose layers,
  which reach their services over real loopback HTTP;
- the autouse ``egress_router`` fixture — a respx router a spec can add routes to
  without entering a ``respx.mock`` block itself.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest
from fixtures.network import NetworkAccessError, is_loopback, router_applies_to

if TYPE_CHECKING:
    import respx

pytestmark = pytest.mark.unit

#: The URL the routed and the unmocked probes use; the TLD is unresolvable.
PROBE_URL = "https://queue.example.test/api/v1/probe"

#: The hosts the guard must classify, with the verdict it must reach.
LOOPBACK_HOSTS = [
    ("127.0.0.1", True),
    ("127.4.5.6", True),
    ("::1", True),
    ("localhost", True),
    ("127.0.0.1:27017", False),
    ("192.0.2.1", False),
    ("10.1.2.3", False),
    ("mongodb://127.0.0.1:27017", False),
    ("storage.example.test", False),
    ("", False),
]

LOOPBACK_HOST_IDS = [f"{host}={expected}" for host, expected in LOOPBACK_HOSTS]


class TestRefusalType:
    """U3 — the refusal is a documented exception a spec can catch narrowly."""

    def test_the_refusal_is_a_runtime_error(self) -> None:
        """A refused egress is not a failed assertion and must not read as one."""
        assert issubclass(NetworkAccessError, RuntimeError), (
            "NetworkAccessError must subclass RuntimeError, so pytest.raises reads a refused "
            "connection rather than an assertion"
        )


class TestLoopbackPredicate:
    """U4 — the classification the socket guard applies to each target."""

    @pytest.mark.parametrize(("host", "expected"), LOOPBACK_HOSTS, ids=LOOPBACK_HOST_IDS)
    def test_the_predicate_classifies_the_target(self, host: str, expected: bool) -> None:
        """Only a loopback literal, ``::1`` or ``localhost`` may be allowed.

        Args:
            host: The host part of a connect target.
            expected: Whether the guard must treat it as loopback.

        """
        assert is_loopback(host) is expected, (
            f"is_loopback({host!r}) must be {expected}: the guard classifies the target "
            "before any lookup happens, and a URI or a host:port pair is not a loopback host"
        )


class TestLayerRule:
    """U2 — which layers get the transport guard."""

    @pytest.mark.parametrize(
        ("layer", "expected"),
        [("unit", True), ("docs", True), ("integration", False), ("e2e", False)],
        ids=["unit", "docs", "integration", "e2e"],
    )
    def test_only_the_hermetic_layers_get_the_transport_guard(
        self, layer: str, expected: bool
    ) -> None:
        """The compose layers must keep real loopback traffic to their services.

        Args:
            layer: One registered layer marker.
            expected: Whether the autouse transport guard applies to that layer.

        """
        assert router_applies_to(layer) is expected, (
            f"the transport guard applies to {layer!r}: {expected} (conventions §3); "
            "integration and e2e reach the compose stack through real loopback HTTP"
        )


class TestAutouseRouter:
    """U2 — the autouse fixture hands a live router to the test."""

    def test_the_guard_answers_a_route_it_was_given(self, egress_router: respx.Router) -> None:
        """A route added to the fixture must be the route the client sees.

        Args:
            egress_router: The router installed by the autouse guard.

        """
        route = egress_router.get(PROBE_URL).mock(
            return_value=httpx.Response(200, json={"result": "OK"})
        )

        response = httpx.get(PROBE_URL)

        assert response.status_code == 200
        assert response.json() == {"result": "OK"}
        assert route.called, "the routed request must be recorded on the route the test built"
