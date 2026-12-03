"""The layer vocabulary, and the directory that owns each layer.

Contract: `docs/CONVENTIONS.md` §3 — the five markers `unit`, `integration`,
`gpu`, `e2e` and `docs`, and the default selection `not gpu and not e2e`.

The mapping is the applied half of the marker rule: a module's directory decides
the layer, so a module dropped into `tests/e2e` can never be selected by the
default run even before its own `pytestmark` is written.
"""

from __future__ import annotations

from pathlib import PurePath

#: The five registered layer markers, in the order conventions §3 lists them.
LAYER_MARKERS = ("unit", "integration", "gpu", "e2e", "docs")

#: The expression the bare `pytest` run passes to `-m` (conventions §3).
DEFAULT_MARKEXPR = "not gpu and not e2e"

#: The `tests/` subdirectory that owns each layer. `conformance` is a unit-layer
#: suite: the conformance cases are pure and run without a backing service.
_DIRECTORY_LAYERS = {
    "unit": "unit",
    "conformance": "unit",
    "integration": "integration",
    "gpu": "gpu",
    "e2e": "e2e",
    "docs": "docs",
}


def layer_marker_for_path(path: str | PurePath) -> str | None:
    """Return the layer marker the path's directory owns.

    Args:
        path: A test path, relative to the checkout or absolute.

    Returns:
        The layer marker for the module directly under a layer directory, and
        ``None`` for the harness support files, the root conftest and anything
        outside `tests/`.

    """
    parts = PurePath(str(path)).parts

    if "tests" not in parts:
        return None

    index = parts.index("tests")

    if index + 2 >= len(parts):
        return None

    return _DIRECTORY_LAYERS.get(parts[index + 1])
