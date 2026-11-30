"""Guard: ``docs/adr`` holds well-formed records, and its ledger mirrors them.

Contract: docs/CONVENTIONS.md §12 and docs/adr/README.md (*Naming* and *Landing
rules*). The guard fails on a duplicate ``ADR-NNNN`` prefix, on an ``ADR-*.md``
name that is not ``ADR-NNNN-lowercase-slug.md``, and on any other markdown file
beside the ledger and the template. It also fails when a record has no ledger
row, when a ledger row names no record, when a row's Status cell differs from
the record's ``| Status |`` field, or when the ``Next free`` cell is malformed or
not above every record number. It checks neither lane ranges nor ``origin/main``;
those stay review-time obligations.

The directory is resolved from this file's location, not from the working
directory, so the guard behaves the same whether pytest is run from the
repository root or from anywhere else.

Each ledger property is carried by a pure helper over a :class:`LedgerView`, so
the real-tree spec and its synthetic companion run the same assertion code. A
companion builds a throw-away tree in ``tmp_path`` and mutates exactly one
property of it; that is what makes the pin demonstrably RED without editing
``docs/``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

pytestmark = pytest.mark.unit

ADR_DIRECTORY = Path(__file__).resolve().parents[2] / "docs" / "adr"
PERMITTED_NAMES = frozenset({"README.md", "template.md"})
RECORD_NAME = re.compile(r"ADR-(?P<number>\d{4})-[a-z0-9]+(?:-[a-z0-9]+)*\.md")

LEDGER_NAME = "README.md"
LEDGER_HEADING = "Ledger"
LEDGER_NUMBER = re.compile(r"`?ADR-(?P<number>\d{4})`?")
NEXT_FREE_CELL = re.compile(r"\*\*Next free:(?P<value>[^*]*)\*\*")
STATUS_FIELD = re.compile(r"^\|\s*Status\s*\|\s*(?P<status>[^|]*?)\s*\|", re.MULTILINE)

TOY_RECORD = "ADR-0001-a-toy-decision.md"
TOY_RECORD_TEXT = """# ADR-0001 — a toy decision

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-01-01 |
"""
TOY_ROW = "| `ADR-0001` | A toy decision | Accepted | 2026-01-01 |"
# The reserved-numbers table is a second table in the same document. Its row
# names no record on purpose: the ledger pin must read only the `## Ledger`
# section, so a whole-document scan cannot pass the synthetic companions.
TOY_LEDGER_TEXT = f"""# Architecture Decision Records

## Ledger

| ADR | Title | Status | Date |
| --- | ----- | ------ | ---- |
{TOY_ROW}

**Next free: 0002** — informational only.

## Reserved numbers

| ADR | Reserved for | Owner |
| --- | ------------ | ----- |
| `ADR-0007` | Q2 — reserved, no record yet | card resolving §11.1 |
"""


@dataclass(frozen=True)
class LedgerRow:
    """One row of the ledger table, whose cells are ``ADR | Title | Status | Date``."""

    number: str
    title: str
    status: str


@dataclass(frozen=True)
class Record:
    """One numbered record file, with the fields the ledger must mirror."""

    filename: str
    status: str | None


@dataclass(frozen=True)
class LedgerView:
    """Everything the ledger pins assert over, read once from one directory."""

    records: Mapping[str, Record]
    rows: Sequence[LedgerRow]
    next_free: str | None


def _markdown_files() -> list[str]:
    """Return the markdown file names directly inside ``docs/adr``, sorted.

    Returns:
        The file names, without their directory.

    """
    return sorted(path.name for path in ADR_DIRECTORY.glob("*.md"))


def _section(document: str, heading: str) -> str:
    """Return the body of the level-2 ``## <heading>`` section, or ``""``.

    Args:
        document: The markdown text to split.
        heading: The heading text after ``## ``.

    Returns:
        The lines between that heading and the next level-2 heading.

    """
    lines = document.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != f"## {heading}":
            continue
        body: list[str] = []
        for following in lines[index + 1 :]:
            if following.startswith("## "):
                break
            body.append(following)
        return "\n".join(body)
    return ""


def _ledger_rows(document: str) -> list[LedgerRow]:
    """Return the ledger rows in document order, reading only the ``## Ledger`` table.

    Args:
        document: The text of ``docs/adr/README.md``.

    Returns:
        One row per table line whose first cell names an ``ADR-NNNN``.

    """
    rows: list[LedgerRow] = []
    for line in _section(document, LEDGER_HEADING).splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        match = LEDGER_NUMBER.fullmatch(cells[0])
        if match is None:
            continue
        rows.append(
            LedgerRow(
                number=cast("str", match.group("number")),
                title=cells[1] if len(cells) > 1 else "",
                status=cells[2] if len(cells) > 2 else "",
            )
        )
    return rows


def _next_free_cell(document: str) -> str | None:
    """Return the raw ``Next free`` value of the ledger, or ``None`` when absent.

    Args:
        document: The text of ``docs/adr/README.md``.

    Returns:
        The text between ``**Next free:`` and ``**``, stripped.

    """
    match = NEXT_FREE_CELL.search(_section(document, LEDGER_HEADING))
    return None if match is None else cast("str", match.group("value")).strip()


def _record_status(document: str) -> str | None:
    """Return the record's ``| Status |`` value, or ``None`` when it has none.

    Args:
        document: The text of one record file.

    Returns:
        The status cell, stripped, so it can be compared with the ledger row.

    """
    match = STATUS_FIELD.search(document)
    return None if match is None else cast("str", match.group("status")).strip()


def _ledger_view(directory: Path) -> LedgerView:
    """Read one ``docs/adr`` directory into the values the ledger pins assert over.

    A missing ``README.md`` reads as an empty ledger: the tree contract is the
    filename spec's property, and the empty-tree guard contract
    (``tests/unit/test_adr_guard_contract.py``) runs this module against trees
    that hold no ledger.

    Args:
        directory: The ``docs/adr`` directory to read.

    Returns:
        The records by number, the ledger rows, and the ``Next free`` value.

    """
    ledger_path = directory / LEDGER_NAME
    document = ledger_path.read_text(encoding="utf-8") if ledger_path.is_file() else ""
    records: dict[str, Record] = {}
    for path in sorted(directory.glob("ADR-*.md")):
        match = RECORD_NAME.fullmatch(path.name)
        if match is None:
            continue
        records[cast("str", match.group("number"))] = Record(
            filename=path.name,
            status=_record_status(path.read_text(encoding="utf-8")),
        )
    return LedgerView(
        records=records,
        rows=_ledger_rows(document),
        next_free=_next_free_cell(document),
    )


def _record_row_problems(view: LedgerView) -> list[str]:
    """Return one problem for every record whose ledger-row count is not exactly one.

    Args:
        view: The directory under test.

    Returns:
        One message per record with 0 rows or with more than 1, naming the
        record and the count found. Empty when every record has exactly one.

    """
    counts = Counter(row.number for row in view.rows)
    return [
        f"{record.filename}: {counts[number]} ledger rows in {LEDGER_NAME}, expected exactly 1"
        for number, record in view.records.items()
        if counts[number] != 1
    ]


def _dangling_row_problems(view: LedgerView) -> list[str]:
    """Return one problem for every ledger row whose number has no record file.

    Args:
        view: The directory under test.

    Returns:
        One message per orphan row, naming the row. Empty when every row has a
        record.

    """
    return [
        f"{LEDGER_NAME} row ADR-{row.number} ({row.title}) names no record file"
        for row in view.rows
        if row.number not in view.records
    ]


def _status_mirror_problems(view: LedgerView) -> list[str]:
    """Return one problem per row whose Status cell differs from its record's.

    A row with no record is owned by :func:`_dangling_row_problems` and a record
    with no row by :func:`_record_row_problems`, so this helper skips both: it
    owns the mirrored value alone.

    Args:
        view: The directory under test.

    Returns:
        One message per mismatch, naming both values. Empty when every row
        mirrors its record.

    """
    problems: list[str] = []
    for row in view.rows:
        record = view.records.get(row.number)
        if record is None:
            continue
        if record.status is None:
            problems.append(
                f"{record.filename} has no `| Status |` field; its ledger row says {row.status!r}"
            )
        elif record.status != row.status:
            problems.append(
                f"ADR-{row.number}: ledger row Status {row.status!r} does not mirror "
                f"{record.filename} Status {record.status!r}"
            )
    return problems


def _next_free_problems(view: LedgerView) -> list[str]:
    """Return the ``Next free`` problems: four digits, above every record number.

    ``max + 1`` is deliberately not required: the ledger reserves ``0004`` and
    ``0007`` for the open contract questions and calls the cell informational, so
    an allocator that keeps a gap above the highest record must stay green.

    Args:
        view: The directory under test.

    Returns:
        One message when the cell is missing beside a record, malformed, or not
        greater than every record number. Empty otherwise.

    """
    numbers = sorted(view.records)
    if view.next_free is None:
        if not numbers:
            return []
        return [
            f"{LEDGER_NAME} carries no `**Next free: NNNN**` cell beside {len(numbers)} record(s)"
        ]
    if not re.fullmatch(r"\d{4}", view.next_free):
        return [f"`Next free` value {view.next_free!r} is not four digits"]
    if numbers and int(view.next_free) <= int(numbers[-1]):
        return [
            f"`Next free` {view.next_free} is not above the highest record number {numbers[-1]}"
        ]
    return []


def _write_toy_tree(directory: Path, ledger: str) -> Path:
    """Write a minimal conforming ADR tree, so a companion can mutate one property.

    Args:
        directory: The tree root to create ``docs/adr`` under.
        ledger: The text to write as ``docs/adr/README.md``.

    Returns:
        The ``docs/adr`` directory, which is what :func:`_ledger_view` reads.

    """
    adr_directory = directory / "docs" / "adr"
    adr_directory.mkdir(parents=True)
    (adr_directory / LEDGER_NAME).write_text(ledger, encoding="utf-8")
    (adr_directory / TOY_RECORD).write_text(TOY_RECORD_TEXT, encoding="utf-8")
    return adr_directory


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


def test_every_record_has_exactly_one_ledger_row() -> None:
    """A record with no row, or with two rows, is a Definition of Done failure."""
    problems = _record_row_problems(_ledger_view(ADR_DIRECTORY))

    assert problems == [], problems


def test_no_ledger_row_names_a_missing_record() -> None:
    """A ledger row without a record is a Definition of Done failure."""
    problems = _dangling_row_problems(_ledger_view(ADR_DIRECTORY))

    assert problems == [], problems


def test_ledger_row_status_mirrors_the_record() -> None:
    """The row's Status cell equals the record's ``| Status |`` field verbatim."""
    problems = _status_mirror_problems(_ledger_view(ADR_DIRECTORY))

    assert problems == [], problems


def test_next_free_is_greater_than_every_consumed_number() -> None:
    """``Next free`` is four digits and above every consumed number, not ``max + 1``."""
    problems = _next_free_problems(_ledger_view(ADR_DIRECTORY))

    assert problems == [], problems


@pytest.mark.parametrize(
    ("ledger", "count"),
    [
        pytest.param(TOY_LEDGER_TEXT.replace(f"{TOY_ROW}\n", ""), "0", id="row-deleted"),
        pytest.param(
            TOY_LEDGER_TEXT.replace(f"{TOY_ROW}\n", f"{TOY_ROW}\n{TOY_ROW}\n"),
            "2",
            id="row-duplicated",
        ),
    ],
)
def test_a_row_count_other_than_one_reddens_the_record_row_pin(
    tmp_path: Path, ledger: str, count: str
) -> None:
    """A record with 0 or 2 ledger rows fails the record-row pin, naming both."""
    adr_directory = _write_toy_tree(tmp_path, ledger)

    problems = _record_row_problems(_ledger_view(adr_directory))

    assert len(problems) == 1, problems
    assert TOY_RECORD in problems[0], problems
    assert f" {count} ledger rows" in problems[0], problems


def test_a_row_with_no_record_reddens_the_dangling_row_pin(tmp_path: Path) -> None:
    """A ledger row whose number has no record file fails the dangling-row pin."""
    ledger = TOY_LEDGER_TEXT.replace(
        f"{TOY_ROW}\n",
        f"{TOY_ROW}\n| `ADR-0042` | A decision nobody wrote | Accepted | 2026-01-01 |\n",
    )
    adr_directory = _write_toy_tree(tmp_path, ledger)

    problems = _dangling_row_problems(_ledger_view(adr_directory))

    assert len(problems) == 1, problems
    assert "ADR-0042" in problems[0], problems
    assert "A decision nobody wrote" in problems[0], problems


def test_a_status_mismatch_reddens_the_status_mirror_pin(tmp_path: Path) -> None:
    """A row whose Status cell differs from the record's field fails the mirror pin."""
    ledger = TOY_LEDGER_TEXT.replace(TOY_ROW, TOY_ROW.replace("Accepted", "Deprecated"))
    adr_directory = _write_toy_tree(tmp_path, ledger)

    problems = _status_mirror_problems(_ledger_view(adr_directory))

    assert len(problems) == 1, problems
    assert "'Deprecated'" in problems[0], problems
    assert "'Accepted'" in problems[0], problems


@pytest.mark.parametrize(
    ("next_free", "fragment"),
    [
        pytest.param("0000", "0001", id="below-a-record"),
        pytest.param("next", "four digits", id="not-four-digits"),
    ],
)
def test_a_bad_next_free_reddens_the_next_free_pin(
    tmp_path: Path, next_free: str, fragment: str
) -> None:
    """A ``Next free`` below a record, or not four digits, fails the Next-free pin."""
    ledger = TOY_LEDGER_TEXT.replace("**Next free: 0002**", f"**Next free: {next_free}**")
    adr_directory = _write_toy_tree(tmp_path, ledger)

    problems = _next_free_problems(_ledger_view(adr_directory))

    assert len(problems) == 1, problems
    assert next_free in problems[0], problems
    assert fragment in problems[0], problems
