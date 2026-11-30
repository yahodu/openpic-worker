"""U1 — importing ``openpic_worker`` must be free of side effects.

Contract: docs/CONVENTIONS.md §7 (config comes from the environment at start-up,
never at import time) and §2 (the import must not need a configured host).

The three specs run the import in a fresh interpreter so that module-level state
from the test process cannot hide a side effect:

* the package exposes a PEP 440 ``__version__``;
* the import succeeds with an environment that holds no configuration at all;
* the import opens no socket.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

# PEP 440 public version, without a local segment that only build artefacts use.
_PEP440_PATTERN = re.compile(
    r"^(?:[1-9]\d*!)?\d+(?:\.\d+)*"
    r"(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"
    r"(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?$"
)
_IMPORT_TIMEOUT_SECONDS = 30
_MINIMAL_PATH = "/usr/bin:/bin"
_NO_SOCKET_PRELUDE = """\
import socket


def _refuse(*args, **kwargs):
    raise AssertionError("import openpic_worker opened a socket")


socket.socket = _refuse
socket.create_connection = _refuse
"""


def _run_import(repo_root: Path, *, prelude: str = "") -> subprocess.CompletedProcess[str]:
    """Import the package in a fresh interpreter and print its version.

    Args:
        repo_root: Directory to run the interpreter in.
        prelude: Statements executed before the import, used to install a guard.

    Returns:
        The completed subprocess, with stdout holding the printed version.

    """
    code = f"{prelude}\nimport openpic_worker\nprint(openpic_worker.__version__)\n"
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env={"PATH": os.environ.get("PATH", _MINIMAL_PATH)},
        capture_output=True,
        text=True,
        timeout=_IMPORT_TIMEOUT_SECONDS,
        check=False,
    )


def _assert_imported(result: subprocess.CompletedProcess[str]) -> str:
    """Assert the subprocess imported the package, and return its stdout.

    Args:
        result: The completed import subprocess.

    Returns:
        The stripped stdout of the interpreter.

    """
    assert result.returncode == 0, (
        "import openpic_worker must succeed with no side effect; "
        f"exit={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    return result.stdout.strip()


def test_version_is_a_pep440_string(repo_root: Path) -> None:
    """``openpic_worker.__version__`` must be a PEP 440 version string."""
    version = _assert_imported(_run_import(repo_root))

    assert _PEP440_PATTERN.fullmatch(version), (
        f"__version__ must be a PEP 440 version, got {version!r}"
    )


def test_the_package_imports_inside_the_test_session() -> None:
    """The suite must import the package, so coverage measures it in-process."""
    module = importlib.import_module("openpic_worker")
    version = getattr(module, "__version__", None)

    assert isinstance(version, str) and _PEP440_PATTERN.fullmatch(version), (
        f"openpic_worker.__version__ must be a PEP 440 string, got {version!r}"
    )


def test_import_reads_no_configuration(repo_root: Path) -> None:
    """The import must succeed with no configuration variable in the environment."""
    version = _assert_imported(_run_import(repo_root))

    assert version, "the import must expose a non-empty __version__"


def test_import_opens_no_socket(repo_root: Path) -> None:
    """The import must not open a socket before the worker starts."""
    version = _assert_imported(_run_import(repo_root, prelude=_NO_SOCKET_PRELUDE))

    assert version, "the import must expose a non-empty __version__"
