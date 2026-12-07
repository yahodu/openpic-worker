"""The space coverage report: what a promotion would find if it were measured today.

Contract: `docs/CONVENTIONS.md` §7 (the coverage report is a one-off
``python -m openpic_worker.admin.space_coverage`` script that never runs at
boot) and the API contract's §9.6 with `openpic-webapp ADR-1015`, which fixes the
percentage a space needs before it may be promoted: half-up to two decimals, an
empty collection fully covered, and the comparison inclusive at 99.9.

The database design's §17.3 makes ``imageFaces.spaceKeys`` the field a backfill
query reads, so the report counts the rows that carry the space — the same two
counts the promotion guard's arithmetic consumes.

The report measures and never refuses: it exits zero whatever the percentage,
because the promotion gate is the surface that refuses a promotion. The command
prints counts and percentages only, never a vector, an object key or a record.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from openpic_worker.adapters.mongo.admin import count_faces
from openpic_worker.admin._shared import (
    EXIT_CONFIG_ERROR,
    EXIT_OK,
    arguments_or_fatal,
    run_admin_command,
)
from openpic_worker.admin.coverage import (
    PROMOTION_COVERAGE_THRESHOLD_PERCENT,
    backfill_coverage_percent,
    meets_promotion_coverage,
)
from openpic_worker.admin.models import SpaceCoverageArguments, SpaceCoverageReport
from openpic_worker.config.settings import load_settings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import TextIO

    from openpic_worker.adapters.mongo.admin import AdminDatabase
    from openpic_worker.logging.port import Logger

__all__ = ["main", "run_space_coverage"]


async def run_space_coverage(
    *,
    database: AdminDatabase,
    arguments: SpaceCoverageArguments,
    logger: Logger,
    out: TextIO,
) -> int:
    """Measure one embedding space's coverage and print the report.

    Args:
        database: The database handle the counts run on.
        arguments: The validated command arguments.
        logger: The port the run's lines are written through.
        out: The stream the report's one JSON line is written to.

    Returns:
        ``0``, because a measurement is not a failure.

    """
    covered, total = await count_faces(
        database, space_key=arguments.space_key, event_id=arguments.event_id
    )
    percent = backfill_coverage_percent(covered, total)
    report = SpaceCoverageReport(
        space_key=arguments.space_key,
        covered=covered,
        total=total,
        coverage_percent=percent,
        required=PROMOTION_COVERAGE_THRESHOLD_PERCENT,
        meets_promotion_coverage=meets_promotion_coverage(percent),
    )
    out.write(report.model_dump_json() + "\n")
    logger.info(
        "admin.space_coverage.done",
        spaceKey=arguments.space_key,
        covered=covered,
        total=total,
        coveragePercent=percent,
    )
    return EXIT_OK


async def _command(
    database: AdminDatabase,
    logger: Logger,
    out: TextIO,
    argv: Sequence[str],
) -> int:
    """Measure the coverage scope one command line names.

    Args:
        database: The database handle.
        logger: The process logger.
        out: The stream the report is written to.
        argv: The command line without the program name.

    Returns:
        The command's exit code.

    """
    arguments = arguments_or_fatal(SpaceCoverageArguments, _parser(), argv, logger)
    if arguments is None:
        return EXIT_CONFIG_ERROR
    return await run_space_coverage(database=database, arguments=arguments, logger=logger, out=out)


def _parser() -> argparse.ArgumentParser:
    """Return the command's parser.

    Returns:
        The parser for ``--space-key`` and the optional ``--event-id``.

    """
    parser = argparse.ArgumentParser(
        prog="python -m openpic_worker.admin.space_coverage",
        description="Report how many face rows carry an embedding space (schema §17.3).",
    )
    parser.add_argument("--space-key", required=True, help="the embedding space to measure")
    parser.add_argument(
        "--event-id", default=None, help="measure one event only; absent means every event"
    )
    return parser


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Measure one space's coverage as one bounded process.

    Args:
        argv: The command line without the program name; ``None`` reads
            ``sys.argv``.
        env: The environment to validate; ``None`` reads ``os.environ``.

    Returns:
        ``0`` once the report is printed, ``2`` when the environment or an
        argument is refused.

    """
    return run_admin_command(argv=argv, env=env, command=_command, loader=load_settings)


if __name__ == "__main__":
    raise SystemExit(main())
