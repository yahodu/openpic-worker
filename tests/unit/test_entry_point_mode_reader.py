"""The mode reader both healthcheck pins share refuses a flag that selects nothing.

`tests/fixtures/entry_point_modes.py` is the single source of the modes the
compose healthcheck and the runbook sentence may name. A reader that accepts the
bare ``--`` end-of-options separator defeats both pins: ``--`` selects nothing,
so a probe passing it still reaches the serving call and serves until
``SIGTERM``, which is the failure OP-182 exists to prevent. The reader is
therefore pinned against a written module, so the rule cannot be weakened
without a test failing.

Contract: `docs/CONVENTIONS.md` §2 (a guard reads the artefact it polices from
disk) and §9 (the container reports its own health).
"""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

import pytest
from fixtures.entry_point_modes import ENTRY_POINT_MODULE, entry_point_mode_flags

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _write_entry_point(root: Path, source: str) -> None:
    """Write a stand-in entry point module at the contract path.

    Args:
        root: The stand-in checkout root.
        source: The module body, dedented.

    """
    module = root / ENTRY_POINT_MODULE
    module.parent.mkdir(parents=True)
    module.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")


def test_the_reader_returns_the_named_flag_the_module_spells(tmp_path: Path) -> None:
    """A ``--``-prefixed literal with a name after it is a mode the reader returns."""
    _write_entry_point(tmp_path, 'PLAN_FLAG = "--plan"\n')

    assert entry_point_mode_flags(tmp_path) == ("--plan",)


def test_the_reader_refuses_the_bare_separator_as_a_mode(tmp_path: Path) -> None:
    """`--` is the end-of-options separator: it selects no mode, so it is not returned.

    A reader that returned it would let `["python", "-m", "openpic_worker", "--"]`
    pass as a healthcheck mode while the probe serves until ``SIGTERM``.
    """
    _write_entry_point(
        tmp_path,
        """\
        PLAN_FLAG = "--plan"
        SEPARATOR = "--"
        """,
    )

    assert entry_point_mode_flags(tmp_path) == ("--plan",)
