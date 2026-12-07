"""D1 — the model-swap runbook and the completed environment table.

The card fixes the model-swap procedure: insert a shadow registry row with a new
space key, create the second vector index, backfill with the admin command,
evaluate, flip the active space key in the platform settings, hold, then retire
the old space and index. It also requires the environment table to be completed
from `.env.example`, so the variable surface is reviewed in the same place as the
code that reads it, and to match the settings model.

The table lives in the runbook rather than only in the pull request body,
because a claim that lives only in a pull request is not checkable by a later
reader; the card's "environment table in the pull request body" is satisfied by
repeating the same table there.

Contract: `docs/Notification and Database Design.md` §17.2 (the space
promotion), `docs/CONVENTIONS.md` §7 (config from the environment, matching
decisions from the config channel) and §9 (secrets are `SecretStr`, never in a
runbook).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from fixtures.runbook_docs import (
    ENVIRONMENT_TEMPLATE,
    MODEL_SWAP_RUNBOOK,
    Table,
    compose_only_variables,
    environment_variables,
    read_document,
    tables,
    worker_variables,
)
from openpic_worker.config.settings import Settings

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.docs

#: The one-off command the backfill step runs (conventions §7: an admin process,
#: never a boot step and never a route handler).
BACKFILL_COMMAND = "python -m openpic_worker.admin.vector_backfill"

#: The module that command runs, as a path in this checkout.
BACKFILL_MODULE = "src/openpic_worker/admin/vector_backfill.py"

#: The config-channel field the flip writes, and the collection it lives in.
ACTIVE_SPACE_KEY = "activeSpaceKey"

#: The seven variables that must arrive as `SecretStr`, so the table must mark
#: them as secrets (conventions §6.5, §9).
SECRET_VARIABLES = (
    "MONGODB_URI",
    "QUEUE_TOKEN",
    "STORAGE_ACCESS_KEY_ID",
    "STORAGE_SECRET_ACCESS_KEY",
    "LOG_SINK_TOKEN",
    "INTERNAL_API_SECRET",
    "COMPUTE_TOKEN",
)

#: The seven ordered steps, as the pattern that identifies each one in the
#: runbook's numbered list. Each pattern matches one step: `\bhold` does not
#: match inside `thresholds`, and `second vector index` does not match the
#: `vectorIndexName` field of step 1.
SWAP_STEPS = (
    pytest.param("shadow", id="shadow-registry-row"),
    pytest.param("second vector index", id="second-vector-index"),
    pytest.param("backfill", id="backfill"),
    pytest.param("evaluat", id="evaluate"),
    pytest.param("activespacekey", id="flip-the-active-space-key"),
    pytest.param(r"\bhold", id="hold"),
    pytest.param(r"\bretir", id="retire-the-old-space"),
)

#: An ordered-list item: `1.`, `2.` … at the start of its line.
_ORDERED_ITEM = re.compile(r"^\s*\d+\.\s+(?P<body>\S.*)$")

#: The env-shaped token in a table row's first cell. A name with no underscore
#: (a step label, a status word) is not read as a variable.
_FIRST_CELL_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")

#: The cells that say "not applicable" rather than a value.
_EMPTY_CELLS = {"", "-", "—"}


def _step_items(text: str) -> tuple[str, ...]:
    """Return the runbook's numbered steps, one string per item.

    A step's text is its own line plus the indented lines that follow it — a
    wrapped sentence or a fenced command — until the next heading. The runbook
    may hold other numbered lists or wrapped prose in later sections, and none of
    it belongs to a promotion step.

    Args:
        text: The model-swap runbook.

    Returns:
        The body of every ordered-list item, in document order.

    """
    items: list[list[str]] = []
    current: list[str] | None = None

    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            current = None
            continue

        found = _ORDERED_ITEM.match(line)

        if found is not None:
            current = [found.group("body").strip()]
            items.append(current)
            continue

        if current is not None and line.startswith((" ", "\t")) and line.strip():
            current.append(line.strip())

    return tuple(" ".join(item) for item in items)


def _environment_rows(text: str) -> dict[str, tuple[Table, tuple[str, ...]]]:
    """Index the table rows that name an environment variable.

    Args:
        text: The model-swap runbook.

    Returns:
        One `(table, row)` pair per variable named in a row's first cell.

    """
    rows: dict[str, tuple[Table, tuple[str, ...]]] = {}

    for table in tables(text):
        for row in table.rows:
            if not row:
                continue
            found = _FIRST_CELL_NAME.search(row[0])
            if found is not None:
                rows[found.group(0)] = (table, row)

    return rows


def _normalised(value: str) -> str:
    """Collapse a documented default to a comparison form.

    Args:
        value: A default as the template or the table writes it.

    Returns:
        The lower-cased, whitespace-collapsed value.

    """
    return " ".join(value.split()).lower()


class TestSwapProcedure:
    """D1 — the seven documented steps are present, in the documented order."""

    @pytest.mark.parametrize("pattern", SWAP_STEPS)
    def test_the_procedure_carries_the_step(self, repo_root: Path, pattern: str) -> None:
        """A promotion with a missing step is a promotion that loses vectors."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        steps = " ".join(_step_items(text)).lower()

        assert re.search(pattern.lower(), steps) is not None, (
            f"{MODEL_SWAP_RUNBOOK} must carry every step of the documented promotion as a "
            f"numbered item; no item matches `{pattern}` (steps found: {_step_items(text)})"
        )

    def test_the_steps_appear_in_the_documented_order(self, repo_root: Path) -> None:
        """Shadow, index, backfill, evaluate, flip, hold, retire — in that order."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        items = [item.lower() for item in _step_items(text)]
        markers = (
            "shadow",
            "second vector index",
            "backfill",
            "evaluat",
            "activespacekey",
            r"\bhold",
            r"\bretir",
        )
        positions: list[int] = []
        missing: list[str] = []

        for marker in markers:
            position = next(
                (index for index, item in enumerate(items) if re.search(marker, item) is not None),
                None,
            )
            if position is None:
                missing.append(marker)
            else:
                positions.append(position)

        assert missing == [], (
            f"{MODEL_SWAP_RUNBOOK} has no numbered step for {missing}; the promotion is an "
            "ordered procedure, not a checklist"
        )
        assert positions == sorted(set(positions)), (
            "the promotion steps must be numbered in the documented order, one step each "
            f"(shadow row, second index, backfill, evaluate, flip, hold, retire); the items "
            f"read {items}"
        )


class TestSwapCommands:
    """D1 — the procedure names the exact command, role and collection."""

    def test_the_backfill_step_names_the_admin_command(self, repo_root: Path) -> None:
        """The backfill is one-off `python -m` process, never a boot step."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)

        assert BACKFILL_COMMAND in text, (
            f"{MODEL_SWAP_RUNBOOK} must give the backfill as `{BACKFILL_COMMAND}`, so the "
            "operator runs the resumable command rather than a hand-written script"
        )
        assert (repo_root / BACKFILL_MODULE).is_file(), (
            f"`{BACKFILL_COMMAND}` is named but `{BACKFILL_MODULE}` is not committed"
        )

    def test_the_flip_step_names_the_config_channel_field(self, repo_root: Path) -> None:
        """The flip is a platform setting, not a redeploy (conventions §7)."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)

        assert ACTIVE_SPACE_KEY in text, (
            f"{MODEL_SWAP_RUNBOOK} must name `{ACTIVE_SPACE_KEY}`, the platform setting the "
            "flip writes; a redeploy is not the switch"
        )

    def test_the_runbook_cites_the_database_design_sections(self, repo_root: Path) -> None:
        """The procedure follows the schema design, so it cites it by section."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)

        assert "Notification and Database Design.md" in text, (
            f"{MODEL_SWAP_RUNBOOK} must name the schema design document it follows"
        )
        for section in ("§17.2", "§17.3"):
            assert section in text, (
                f"{MODEL_SWAP_RUNBOOK} must cite `{section}` of the schema design; the "
                "space promotion and the face index live there"
            )


class TestEnvironmentTable:
    """D1 — the table matches the example file and the settings model."""

    def test_every_worker_variable_has_a_row(self, repo_root: Path) -> None:
        """A setting absent from the table is a variable nobody reviewed."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        template = (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")
        rows = _environment_rows(text)
        missing = sorted(
            entry.name for entry in worker_variables(template) if entry.name not in rows
        )

        assert missing == [], (
            f"the environment table in {MODEL_SWAP_RUNBOOK} must carry one row per "
            f"`(worker)` key of .env.example; missing: {missing}"
        )

    def test_the_table_declares_no_variable_the_example_file_omits(self, repo_root: Path) -> None:
        """A row for an undeclared variable documents a setting that does not exist."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        template = (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")
        documented = {entry.name for entry in environment_variables(template)}
        invented = sorted(name for name in _environment_rows(text) if name not in documented)

        assert invented == [], (
            f"the environment table in {MODEL_SWAP_RUNBOOK} lists variables .env.example "
            f"does not declare: {invented}; the template is the surface the worker reads"
        )

    def test_every_row_names_a_settings_field(self, repo_root: Path) -> None:
        """A table row that is not a `Settings` field is a comment, not configuration."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        template = (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")
        worker = {entry.name for entry in worker_variables(template)}
        fields = {name.upper() for name in Settings.model_fields}
        rows = _environment_rows(text)
        unknown = sorted(name for name in worker if name in rows and name not in fields)

        assert unknown == [], (
            f"the environment table rows {unknown} are not Settings fields; the table and "
            "the settings model must describe the same surface"
        )

    def test_every_documented_default_matches_the_example_file(self, repo_root: Path) -> None:
        """A table default that drifts from the template is a wrong answer at 3 a.m."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        template = (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")
        rows = _environment_rows(text)
        mismatched: list[str] = []

        for entry in worker_variables(template):
            default = entry.documented_default
            if default is None:
                continue
            found = rows.get(entry.name)
            if found is None:
                continue
            table, row = found
            wanted = _normalised(default)
            # Compare the Default cell only: a default that also appears inside
            # the allowed-range or Read-by cell (`<1-1000>`) must not satisfy the
            # pin, or a wrong default stays green.
            documented = _normalised(table.cell(row, "default") or "")
            if wanted != documented:
                mismatched.append(
                    f"{entry.name}: expected {default!r}, Default column reads "
                    f"{table.cell(row, 'default')!r}"
                )

        assert mismatched == [], (
            f"the environment table in {MODEL_SWAP_RUNBOOK} must repeat the default "
            f".env.example documents; {mismatched}"
        )

    def test_the_table_marks_the_secret_variables(self, repo_root: Path) -> None:
        """A reviewed table says which values are secrets and must never be pasted."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        rows = _environment_rows(text)
        table = next(
            (candidate for candidate in tables(text) if candidate.column("secret") is not None),
            None,
        )

        assert rows, f"{MODEL_SWAP_RUNBOOK} must hold the environment table as a markdown table"
        assert table is not None, (
            "the environment table must carry a column that marks a secret value; the "
            f"tables in {MODEL_SWAP_RUNBOOK} have headers "
            f"{[candidate.header for candidate in tables(text)]}"
        )
        column = table.column("secret")
        unmarked = []
        for name in SECRET_VARIABLES:
            found = rows.get(name)
            cell = ""
            if found is not None and column is not None:
                row = found[1]
                cell = row[column] if column < len(row) else ""
            if _normalised(cell) in _EMPTY_CELLS or _normalised(cell).startswith("no"):
                unmarked.append(name)

        assert unmarked == [], (
            f"these variables must be marked as secrets in the table: {unmarked}; a "
            "credential is never pasted into a ticket, only named (conventions §6.5)"
        )

    def test_the_compose_only_variables_are_listed(self, repo_root: Path) -> None:
        """The template's compose-only keys are part of the surface, and are marked so."""
        text = read_document(repo_root, MODEL_SWAP_RUNBOOK)
        template = (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")
        missing = sorted(
            entry.name for entry in compose_only_variables(template) if entry.name not in text
        )

        assert missing == [], (
            f"{MODEL_SWAP_RUNBOOK} must list the compose-only keys of .env.example, so an "
            f"operator knows which values the stack reads and the worker does not: {missing}"
        )
