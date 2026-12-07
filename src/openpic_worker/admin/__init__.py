"""The one-off operator commands: the index check, the coverage report and the backfill.

Contract: `docs/CONVENTIONS.md` §7 — "admin processes (index check, model
backfill, coverage report) are one-off ``python -m openpic_worker.admin.<name>``
scripts. They never run at boot and are never route handlers."

Nothing here is imported by the worker entry point, so a command cannot schedule
itself on a start; ``tests/unit/test_admin_contracts.py`` pins that.
"""

from __future__ import annotations

__all__ = ["CONFIG_ERROR_EVENT"]

#: The event a refused environment or argument is reported under (§7, §6.3).
CONFIG_ERROR_EVENT = "admin.config.invalid"
