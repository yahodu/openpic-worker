"""Fixtures shared by the unit-layer pins.

``probe_directory`` writes a throwaway pytest package **inside** the checkout.
``tmp_path`` cannot be used for a nested run: pytest loads ``conftest.py`` only
for the ancestors of a collected path that lie inside ``rootdir``, so a module
outside the checkout would run without the harness's autouse fixtures and the
pin would fail for its environment instead of its rule. The leading dot keeps
the directory out of every later collection (pytest's default ``norecursedirs``
skips ``.*``), and the pin that requested it removes it when it ends.

The fixture is shared because more than one pin needs it: the transport-guard
scope pin (``test_harness_network.py``) and the budget-scope pin
(``test_harness_budget.py``). It is the one mechanism, so a defect in it reddens
both modules instead of one.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

#: The prefix of the throwaway directory a nested-run pin writes its probes into.
PROBE_DIRECTORY_PREFIX = ".harness-probe-"


@pytest.fixture
def probe_directory(repo_root: Path) -> Iterator[Path]:
    """Create a throwaway probe package under ``tests/``.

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
