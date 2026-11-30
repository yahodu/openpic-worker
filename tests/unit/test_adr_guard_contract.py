"""U2 — the ADR-numbering guard must reject duplicate numbers and bad names.

Contract: docs/CONVENTIONS.md §12 (the guard is ``tests/unit/test_adr_numbering.py``)
and docs/adr/README.md (``ADR-NNNN-lowercase-slug.md``). A guard failure is a
duplicate ``NNNN`` prefix, a malformed ``ADR-*.md`` name, or a markdown file that
is neither the ledger, the template nor a numbered record.

The specs never import the guard. Each one copies it into a throw-away tree with
its own ``docs/adr`` and runs it as pytest would, from a working directory outside
that tree, so the observed behaviour is exactly what a real ADR collision produces
on the trunk and a ``Path.cwd()``-relative guard cannot pass.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GUARD_PATH = Path("tests") / "unit" / "test_adr_numbering.py"
pytestmark = pytest.mark.unit

GUARD_TIMEOUT_SECONDS = 120
TEMPLATE = "# ADR-NNNN — <decision as a noun phrase>\n"
README = "# Architecture Decision Records\n"
MALFORMED_NAMES = [
    "ADR-001-three-digits.md",
    "ADR-0001.md",
    "ADR-0001-Uppercase-Slug.md",
    "ADR-0001_underscore_slug.md",
]


def _guard_source(repo_root: Path) -> Path:
    """Return the ADR guard module, failing when it does not exist yet.

    Args:
        repo_root: Repository root.

    Returns:
        The path of ``tests/unit/test_adr_numbering.py``.

    """
    guard = repo_root / GUARD_PATH

    assert guard.is_file(), (
        "tests/unit/test_adr_numbering.py must exist: docs/CONVENTIONS.md §12 names it "
        "as the ADR guard that runs in pytest"
    )
    return guard


def _run_guard(
    repo_root: Path,
    tmp_path: Path,
    adr_files: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    """Run the ADR guard against a throw-away tree holding ``adr_files``.

    The guard runs with its working directory outside the throw-away tree, so a
    guard that resolves ``docs/adr`` from ``Path.cwd()`` cannot pass: only a
    guard anchored on its own file location can find the tree.

    Args:
        repo_root: Repository root that holds the guard.
        tmp_path: Pytest temporary directory used as the throw-away tree root.
        adr_files: Files to create under ``docs/adr``.

    Returns:
        The completed pytest subprocess for the guard module.

    """
    guard = _guard_source(repo_root)
    tree = tmp_path / "repo"
    unit = tree / "tests" / "unit"
    adr_dir = tree / "docs" / "adr"
    unit.mkdir(parents=True)
    adr_dir.mkdir(parents=True)
    shutil.copyfile(guard, unit / guard.name)
    for name, body in adr_files.items():
        (adr_dir / name).write_text(body, encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(unit / guard.name),
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=elsewhere,
        capture_output=True,
        text=True,
        timeout=GUARD_TIMEOUT_SECONDS,
        check=False,
    )


def _output(result: subprocess.CompletedProcess[str]) -> str:
    """Return stdout and stderr of a guard run as one string.

    Args:
        result: The completed guard subprocess.

    Returns:
        Combined output.

    """
    return f"{result.stdout}{result.stderr}"


def test_guard_fails_when_two_records_share_a_number(repo_root: Path, tmp_path: Path) -> None:
    """A duplicate ``ADR-NNNN`` prefix must fail the guard."""
    result = _run_guard(
        repo_root,
        tmp_path,
        {
            "ADR-0001-alpha.md": "# ADR-0001 — alpha\n",
            "ADR-0001-beta.md": "# ADR-0001 — beta\n",
        },
    )

    assert result.returncode == 1, (
        "the ADR guard must fail (pytest exit 1) on a duplicate number; "
        f"exit={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "0001" in _output(result), (
        f"the failure must name the duplicated number, got:\n{result.stdout}"
    )
    assert "no tests ran" not in result.stdout, "the guard must run a test, not fail to collect"


@pytest.mark.parametrize("name", MALFORMED_NAMES)
def test_guard_fails_on_a_malformed_adr_name(
    repo_root: Path,
    tmp_path: Path,
    name: str,
) -> None:
    """A file that does not match ``ADR-NNNN-lowercase-slug.md`` must fail the guard."""
    result = _run_guard(repo_root, tmp_path, {name: "# ADR\n", "template.md": TEMPLATE})

    assert result.returncode == 1, (
        f"the ADR guard must fail (pytest exit 1) on the malformed name {name!r}; "
        f"exit={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert name in _output(result), f"the failure must name {name!r}, got:\n{result.stdout}"
    assert "no tests ran" not in result.stdout, "the guard must run a test, not fail to collect"


def test_guard_passes_on_the_empty_tree_and_template(repo_root: Path, tmp_path: Path) -> None:
    """An empty ``docs/adr`` beside ``template.md`` and the ledger must pass."""
    result = _run_guard(
        repo_root,
        tmp_path,
        {"README.md": README, "template.md": TEMPLATE},
    )

    assert result.returncode == 0, (
        "the ADR guard must pass on the empty tree plus template.md; "
        f"exit={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_guard_fails_on_a_file_that_is_not_an_adr(repo_root: Path, tmp_path: Path) -> None:
    """``docs/adr`` holds only the ledger, the template and numbered records."""
    result = _run_guard(
        repo_root,
        tmp_path,
        {"README.md": README, "template.md": TEMPLATE, "notes.md": "# notes\n"},
    )

    assert result.returncode == 1, (
        "a markdown file in docs/adr that is neither README.md, template.md nor "
        f"ADR-NNNN-slug.md must fail the guard; exit={result.returncode}\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "notes.md" in _output(result), (
        f"the failure must name the offending file, got:\n{result.stdout}"
    )
    assert "no tests ran" not in result.stdout, "the guard must run a test, not fail to collect"
