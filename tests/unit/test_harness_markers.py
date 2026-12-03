"""U1 — the layer vocabulary and the default selection the harness must apply.

Contract: `docs/CONVENTIONS.md` §3 — "**Markers are enforced.** `unit`,
`integration`, `gpu`, `e2e`, `docs`; the default `pytest` run is
`-m "not gpu and not e2e"` and must stay under 60 s."

The existing `tests/unit/test_repo_standards.py` pins the *declared* side: every
test module names its directory's layer in `pytestmark`, and `addopts` carries the
expression. This module pins the *applied* side, which is what a run actually
selects, plus the harness module that owns the vocabulary:

- ``fixtures.markers`` (imported from ``tests/fixtures/markers.py``; pytest puts
  ``tests/`` on ``sys.path``, as it already does for ``factories``) exposes
  ``LAYER_MARKERS``, ``DEFAULT_MARKEXPR`` and ``layer_marker_for_path``;
- every collected item carries exactly one registered layer marker, and that
  marker is the one its directory maps to, so a module dropped into ``tests/e2e``
  can never run in the unit job;
- the selection is measured with a nested ``pytest --collect-only``: the e2e
  module is selected only when asked for.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from fixtures.markers import DEFAULT_MARKEXPR, LAYER_MARKERS, layer_marker_for_path

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: One nested collection is a full interpreter start; 120 s is a ceiling that only
#: a hung interpreter reaches.
_COLLECT_TIMEOUT_SECONDS = 120

#: The directory that holds the e2e layer, used as the measured selection probe.
E2E_DIRECTORY = "tests/e2e"


def _collected_node_ids(repo_root: Path, environment: dict[str, str], *arguments: str) -> list[str]:
    """Return the node ids a nested ``pytest --collect-only`` selects.

    Args:
        repo_root: The checkout to collect in.
        environment: The scrubbed toolchain environment of ``tool_environment``.
        *arguments: Extra pytest arguments, appended in order after the options.

    Returns:
        The ``tests/``-prefixed node ids pytest printed, one per selected item.

    """
    command = [
        "uv",
        "run",
        "--frozen",
        "pytest",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
        *arguments,
    ]
    result = subprocess.run(
        command,
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=_COLLECT_TIMEOUT_SECONDS,
        check=False,
    )

    return [line for line in result.stdout.splitlines() if line.startswith("tests/")]


class TestLayerVocabulary:
    """U1 — the harness's layer constants agree with the live pytest session."""

    def test_every_harness_layer_is_registered(self, pytestconfig: pytest.Config) -> None:
        """The harness vocabulary must be a subset of the registered marker set.

        ``getini('markers')`` merges the project's own markers with the built-in and
        plugin ones (``parametrize``, ``skip``, ``respx``…), so the pin is a subset
        check; ``tests/unit/test_repo_standards.py`` owns the exact five-name list.
        """
        entries = pytestconfig.getini("markers")
        declared = {entry.split(":", 1)[0].strip() for entry in entries}

        missing = sorted(name for name in LAYER_MARKERS if name not in declared)

        assert missing == [], (
            "every layer the harness names must be a registered marker "
            f"(conventions §3), unregistered {missing}"
        )

    def test_the_default_selection_is_not_gpu_and_not_e2e(self) -> None:
        """The harness constant is the expression conventions §3 states.

        The live ``-m`` option is deliberately not compared: ``pytest -m unit`` and
        ``pytest -m integration`` are legitimate invocations and must not redden this
        module, and the configured expression is already pinned from ``pyproject.toml``
        by ``tests/unit/test_repo_standards.py::TestPytestConfiguration::
        test_default_selection_excludes_gpu_and_e2e``. What a run actually selects is
        measured by ``TestCollectedItems`` below.
        """
        assert DEFAULT_MARKEXPR == "not gpu and not e2e", (
            "the default selection must be 'not gpu and not e2e' (conventions §3), "
            f"got {DEFAULT_MARKEXPR!r}"
        )


class TestPathToLayer:
    """U1 — a path maps to the layer of its directory, never to another layer."""

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("tests/unit/test_boot.py", "unit"),
            ("tests/conformance/test_log_sink.py", "unit"),
            ("tests/integration/test_compose_stack.py", "integration"),
            ("tests/e2e/test_quality_gates.py", "e2e"),
            ("/checkout/tests/unit/test_boot.py", "unit"),
            ("tests/fixtures/services.py", None),
            ("tests/conftest.py", None),
            ("src/openpic_worker/boot.py", None),
        ],
        ids=[
            "unit",
            "conformance-is-unit",
            "integration",
            "e2e",
            "absolute-path",
            "harness-support-is-not-a-layer",
            "root-conftest-is-not-a-layer",
            "src-is-not-a-layer",
        ],
    )
    def test_a_path_maps_to_its_directory_layer(self, path: str, expected: str | None) -> None:
        """The mapping must be the layer of the directory, or nothing.

        Args:
            path: A test path, relative or absolute.
            expected: The layer marker the path must resolve to, or ``None``.

        """
        assert layer_marker_for_path(path) == expected, (
            f"{path} must map to the layer marker {expected!r} (conventions §3), "
            f"got {layer_marker_for_path(path)!r}"
        )


class TestCollectedItems:
    """U1 — every item this run collected carries exactly one layer marker."""

    def test_every_collected_item_carries_exactly_one_layer_marker(
        self, request: pytest.FixtureRequest
    ) -> None:
        """An item with no marker, or with two, must be reported."""
        offenders: list[str] = []
        for item in request.session.items:
            names = sorted(mark.name for mark in item.iter_markers() if mark.name in LAYER_MARKERS)
            if len(names) != 1:
                offenders.append(f"{item.nodeid} carries {names}")

        assert offenders == [], (
            "every collected item must carry exactly one registered layer marker "
            f"(conventions §3), {len(offenders)} offenders: {offenders[:5]}"
        )

    def test_every_collected_marker_is_the_layer_of_its_directory(
        self, request: pytest.FixtureRequest
    ) -> None:
        """The applied marker must equal what the item's own path maps to."""
        offenders: list[str] = []
        for item in request.session.items:
            declared = [mark.name for mark in item.iter_markers() if mark.name in LAYER_MARKERS]
            expected = layer_marker_for_path(item.path)
            if expected is not None and declared != [expected]:
                offenders.append(f"{item.nodeid} declares {declared} but its path is {expected!r}")

        assert offenders == [], (
            "the applied layer marker must be the layer of the item's directory, "
            f"{len(offenders)} offenders: {offenders[:5]}"
        )

    def test_the_default_selection_collects_no_e2e_item(
        self, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """A bare collection of the e2e directory must select nothing."""
        selected = _collected_node_ids(repo_root, tool_environment, E2E_DIRECTORY)

        assert selected == [], (
            "the default selection must exclude the e2e layer (conventions §3), "
            f"it selected {selected[:5]}"
        )

    def test_the_e2e_layer_is_collected_when_it_is_asked_for(
        self, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """``-m e2e`` must select the layer the default run withholds."""
        selected = _collected_node_ids(repo_root, tool_environment, "-m", "e2e", E2E_DIRECTORY)

        assert selected, (
            "pytest must collect the e2e layer under '-m e2e', so the empty default "
            f"selection in the sibling pin is the marker expression and not a broken path: "
            f"{E2E_DIRECTORY}"
        )
