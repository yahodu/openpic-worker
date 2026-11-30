"""Shared fixtures for the OpenPic worker suite (conventions §3).

The fixtures here stay deliberately thin. Every guard spec reads the artefact it
polices from disk instead of importing it, because the toolchain those guards
describe does not exist yet when the specs are written (conventions §2, RED).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

PASSED_THROUGH_VARIABLES = ("HOME", "LANG", "LC_ALL", "TMPDIR", "XDG_CACHE_HOME")
RUNTIME_PATH_DIRECTORIES = ("/usr/local/bin", "/usr/bin", "/bin")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root that holds ``pyproject.toml`` and ``src/``.

    Returns:
        The absolute path of the checkout under test, derived from this file's
        location so the suite works from any working directory.

    """
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tool_environment() -> dict[str, str]:
    """Return an environment that resolves tools only from ``uv`` and the system.

    A gate must prove the project toolchain, not a tool that happens to be on the
    interpreter's ``PATH`` because the test runner supplied it.

    Returns:
        The scrubbed environment for a toolchain subprocess.

    """
    uv = shutil.which("uv")

    assert uv is not None, "uv must be installed to run the toolchain gates"
    environment = {
        name: os.environ[name] for name in PASSED_THROUGH_VARIABLES if name in os.environ
    }
    environment["PATH"] = os.pathsep.join((str(Path(uv).parent), *RUNTIME_PATH_DIRECTORIES))
    return environment
