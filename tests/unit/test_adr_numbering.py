"""Guard: ``docs/adr`` holds only well-formed, uniquely numbered records.

Contract: docs/CONVENTIONS.md §12 and docs/adr/README.md (*Naming*). The guard
fails on a duplicate ``ADR-NNNN`` prefix, on an ``ADR-*.md`` name that is not
``ADR-NNNN-lowercase-slug.md``, and on any other markdown file beside the ledger
and the template. It checks neither lane ranges nor ``origin/main``; those stay
review-time obligations.

The directory is resolved from this file's location, not from the working
directory, so the guard behaves the same whether pytest is run from the
repository root or from anywhere else.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ADR_DIRECTORY = Path(__file__).resolve().parents[2] / "docs" / "adr"
PERMITTED_NAMES = frozenset({"README.md", "template.md"})
RECORD_NAME = re.compile(r"ADR-(?P<number>\d{4})-[a-z0-9]+(?:-[a-z0-9]+)*\.md")


def _markdown_files() -> list[str]:
    """Return the markdown file names directly inside ``docs/adr``, sorted.

    Returns:
        The file names, without their directory.

    """
    return sorted(path.name for path in ADR_DIRECTORY.glob("*.md"))


def test_adr_filenames_are_unique_and_well_formed() -> None:
    """Every file is the ledger, the template, or a unique numbered record."""
    names = _markdown_files()
    malformed = [
        name for name in names if name not in PERMITTED_NAMES and not RECORD_NAME.fullmatch(name)
    ]
    numbers = [match.group("number") for name in names if (match := RECORD_NAME.fullmatch(name))]
    duplicates = sorted({number for number in numbers if numbers.count(number) > 1})

    assert malformed == [], (
        "docs/adr holds files that are neither README.md, template.md nor "
        f"ADR-NNNN-lowercase-slug.md: {', '.join(malformed)}"
    )
    assert duplicates == [], f"duplicate ADR number in docs/adr: {', '.join(duplicates)}"
