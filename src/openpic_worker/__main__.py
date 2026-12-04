"""Run the worker entry point, or print its resolved compute plan with ``--plan``."""

from __future__ import annotations

import os
import sys

from openpic_worker.boot import main
from openpic_worker.compute.plan import resolve_plan
from openpic_worker.config.settings import load_settings

#: The subcommand that prints the plan JSON and exits without starting the worker.
PLAN_FLAG = "--plan"


def _print_plan() -> int:
    """Resolve the compute plan from the environment and print it as one JSON line.

    Returns:
        ``0`` once the plan is written.

    """
    settings = load_settings(os.environ)
    sys.stdout.write(resolve_plan(settings, settings.compute_provider).model_dump_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_print_plan() if PLAN_FLAG in sys.argv[1:] else main())
