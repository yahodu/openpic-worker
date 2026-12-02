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

The layer rule is pinned twice: as a pure function here, and end to end by
``TestGuardScopeEndToEnd``, which writes a unit-marked and an integration-marked
throwaway module under ``tests/``, runs them in a nested pytest, and requires the
first to be refused by the router and the second to reach a closed loopback port.
A fixture that is always on, or never on, reddens this module instead of the
compose job.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
from fixtures.network import NetworkAccessError, is_loopback, router_applies_to

if TYPE_CHECKING:
    from collections.abc import Iterator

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

#: The prefix of the throwaway directory the layer probes are written into. A leading
#: dot keeps it out of every later collection (pytest's default ``norecursedirs``
#: skips ``.*``), and the pin removes the directory when it ends.
PROBE_DIRECTORY_PREFIX = ".harness-guard-probe-"

#: A loopback port nothing listens on: the connection is refused at once, so the
#: integration arm needs neither a service nor a wait.
CLOSED_PORT_URL = "http://127.0.0.1:9/"

#: One nested run starts a full interpreter; 120 s only bounds a hung one.
_PROBE_TIMEOUT_SECONDS = 120

#: The integration-marked probe: a compose-layer item must reach loopback for real.
INTEGRATION_PROBE = '''"""Integration-marked probe: the transport guard must be inert here."""

from __future__ import annotations

import httpx
import pytest
from respx.models import AllMockedAssertionError

pytestmark = pytest.mark.integration

#: A loopback port with no listener: a real connect is refused at once.
CLOSED_PORT_URL = "http://127.0.0.1:9/"

PROBE_TIMEOUT_SECONDS = 5.0


def test_a_closed_loopback_port_raises_a_real_transport_error() -> None:
    """The guard must not answer an integration-marked item."""
    refusal: Exception | None = None

    try:
        httpx.get(CLOSED_PORT_URL, timeout=PROBE_TIMEOUT_SECONDS)
    except Exception as error:  # record what escaped, then classify it
        refusal = error

    assert refusal is not None, f"{CLOSED_PORT_URL} must refuse the connection"
    assert isinstance(refusal, httpx.TransportError), (
        "an integration-marked item must reach the network, so the transport guard must "
        f"be inert here; got {type(refusal).__name__}: {refusal}"
    )
    assert not isinstance(refusal, AllMockedAssertionError), (
        "the compose layers reach their services over real loopback HTTP (conventions §3), "
        f"so respx must not answer this item: {refusal}"
    )
'''

#: The unit-marked probe: a hermetic item must be refused by the transport guard.
UNIT_PROBE = '''"""Unit-marked probe: the transport guard must refuse an unmocked request."""

from __future__ import annotations

import httpx
import pytest

pytestmark = pytest.mark.unit

#: An unresolvable ``.test`` name, so a request that escapes can only fail.
UNMOCKED_URL = "https://queue.example.test/api/v1/unmocked"


def test_an_unmocked_request_is_refused_by_the_router() -> None:
    """A hermetic item must be answered by the transport guard."""
    with pytest.raises(AssertionError) as unhandled:
        httpx.get(UNMOCKED_URL, timeout=5.0)

    assert "not mocked" in str(unhandled.value), (
        "an unmocked request from a unit-marked item must be reported by the respx guard, "
        f"got {str(unhandled.value)!r}"
    )
'''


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


@pytest.fixture
def probe_directory(repo_root: Path) -> Iterator[Path]:
    """Create a throwaway layer-probe package under ``tests/``.

    ``tmp_path`` cannot be used here: pytest loads ``conftest.py`` only for the
    ancestors of a collected path that lie inside ``rootdir``, so a module outside
    the checkout would run without the harness's autouse fixtures and the pin would
    fail for its environment instead of its rule. The leading dot keeps the
    directory out of every later collection.

    Args:
        repo_root: The checkout under test.

    Yields:
        The probe directory, removed when the pin ends.

    """
    directory = Path(tempfile.mkdtemp(prefix=PROBE_DIRECTORY_PREFIX, dir=repo_root / "tests"))

    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


class TestGuardScopeEndToEnd:
    """U2 — the autouse fixture obeys the layer rule in a run, not only as a predicate."""

    def test_the_transport_guard_follows_the_layer_rule(
        self, probe_directory: Path, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """One run, two arms: the compose layer is inert, the hermetic layer is guarded.

        The two arms rule out both wrong shapes. A run with no transport guard lets
        the unit-marked arm reach the network, and a run whose router is always on
        answers the integration-marked arm with ``AllMockedAssertionError`` — a
        failure that would otherwise appear only in the compose job.

        Args:
            probe_directory: The throwaway package the two probes are written to.
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        (probe_directory / "test_guard_probe_integration.py").write_text(
            INTEGRATION_PROBE, encoding="utf-8"
        )
        (probe_directory / "test_guard_probe_unit.py").write_text(UNIT_PROBE, encoding="utf-8")

        environment = {**tool_environment, "PYTHONDONTWRITEBYTECODE": "1"}
        command = [
            "uv",
            "run",
            "--frozen",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--no-header",
            str(probe_directory),
        ]

        result = subprocess.run(
            command,
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        output = f"{result.stdout}\n{result.stderr}"

        assert result.returncode == 0, (
            "both arms must pass: the unit-marked item must be refused by the transport "
            "guard, and the integration-marked item must reach a closed loopback port. A "
            "unit arm that reaches the network means the guard is not installed for it; an "
            "integration arm refused by respx means the guard is always on (conventions §3)."
            f"\n{output}"
        )
        assert "2 passed" in output, (
            f"both probe arms must run, not be deselected or skipped:\n{output}"
        )
