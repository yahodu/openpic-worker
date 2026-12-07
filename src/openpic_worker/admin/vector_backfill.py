"""The vector backfill: one embedding space filled in bounded, resumable steps.

Contract: `docs/CONVENTIONS.md` §7 (the backfill is a one-off
``python -m openpic_worker.admin.vector_backfill`` script that never runs at
boot) and the database design's §17.2 step 3 — "backfill: worker writes
``vectors.<newSpace>`` alongside ``vectors.<oldSpace>``" — with §17.3, where
``spaceKeys`` is the list the backfill query reads and ``{imageId, faceIndex}``
is the documented unique key.

Every invocation scans at most its bound, in ``_id`` order, and answers the
cursor the next invocation resumes after, so an interrupted promotion is
restarted rather than repeated. The run adds and never removes: no ``$unset``, no
``$pull`` and no assignment of the whole ``spaceKeys`` list, because dropping the
old space or its index is the operator's step after the hold period (§17.2
step 6), never a side effect of filling the new one.

Re-embedding is an injected seam — one stored row in, one vector out — so the
command is about what it writes to the collection. A mutating run needs
``--confirm``, and ``--dry-run`` prints the plan and writes nothing.
"""

from __future__ import annotations

import argparse
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from openpic_worker.adapters.mongo.admin import backfill_page, write_space_vector
from openpic_worker.admin._shared import (
    EXIT_CONFIG_ERROR,
    EXIT_FAILURE,
    EXIT_OK,
    arguments_or_fatal,
    run_admin_command,
)
from openpic_worker.admin.models import (
    BACKFILL_DEFAULT_LIMIT,
    BackfillResult,
    VectorBackfillArguments,
)
from openpic_worker.config.settings import load_settings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import TextIO

    from openpic_worker.adapters.mongo.admin import AdminDatabase
    from openpic_worker.logging.port import Logger

__all__ = ["main", "run_vector_backfill"]

#: The re-embedding seam: one stored face row in, one vector for the new space out.
Reembed = Callable[["Mapping[str, object]"], Awaitable["Sequence[float]"]]


async def run_vector_backfill(
    *,
    database: AdminDatabase,
    arguments: VectorBackfillArguments,
    reembed: Reembed,
    logger: Logger,
    out: TextIO,
) -> int:
    """Fill one bounded page of the space, or print the plan it would fill.

    Args:
        database: The database handle the page is read and written through.
        arguments: The validated command arguments.
        reembed: The seam that turns one stored row into the new space's vector.
        logger: The port the run's lines are written through.
        out: The stream the report's one JSON line is written to.

    Returns:
        ``0`` once the page is done, ``1`` when an unconfirmed run refuses,
        ``2`` when the environment, an argument or the missing re-embedder
        refuses the run.

    """
    if not arguments.confirm and not arguments.dry_run:
        logger.error("admin.backfill.confirmation_required", spaceKey=arguments.space_key)
        return EXIT_FAILURE

    logger.info(
        "admin.backfill.started",
        spaceKey=arguments.space_key,
        limit=arguments.limit,
        dryRun=arguments.dry_run,
    )
    page, next_cursor = await backfill_page(
        database,
        space_key=arguments.space_key,
        cursor=arguments.cursor,
        limit=arguments.limit,
    )
    written = 0
    if not arguments.dry_run:
        for row in page:
            vector = await reembed(row)
            await write_space_vector(
                database,
                row.get("_id"),
                space_key=arguments.space_key,
                vector=vector,
            )
            written += 1

    report = BackfillResult(
        space_key=arguments.space_key,
        scanned=len(page),
        written=written,
        next_cursor=next_cursor,
    )
    out.write(report.model_dump_json() + "\n")
    logger.info(
        "admin.backfill.done",
        spaceKey=arguments.space_key,
        scanned=len(page),
        written=written,
        nextCursor=next_cursor,
    )
    return EXIT_OK


async def _no_reembedder(row: Mapping[str, object]) -> Sequence[float]:
    """Refuse to invent a vector for a row no re-embedder was installed for.

    Args:
        row: The stored face row the run wanted to re-embed.

    Raises:
        NotImplementedError: Always, because the real re-embedder is the model
            wiring of a separate change; a fabricated vector would be worse.

    """
    del row
    message = "no re-embedder is wired into this build"
    raise NotImplementedError(message)


async def _command(
    database: AdminDatabase,
    logger: Logger,
    out: TextIO,
    argv: Sequence[str],
) -> int:
    """Fill the page one command line names.

    The real re-embedder is the model wiring of a separate change, so a run that
    would write is refused here and ``--dry-run`` sizes it meanwhile.

    Args:
        database: The database handle.
        logger: The process logger.
        out: The stream the report is written to.
        argv: The command line without the program name.

    Returns:
        The command's exit code.

    """
    arguments = arguments_or_fatal(VectorBackfillArguments, _parser(), argv, logger)
    if arguments is None:
        return EXIT_CONFIG_ERROR
    if arguments.confirm and not arguments.dry_run:
        logger.fatal("admin.backfill.unavailable", reason="no re-embedder is wired into this build")
        return EXIT_CONFIG_ERROR
    return await run_vector_backfill(
        database=database,
        arguments=arguments,
        reembed=_no_reembedder,
        logger=logger,
        out=out,
    )


def _parser() -> argparse.ArgumentParser:
    """Return the command's parser.

    Returns:
        The parser for the space, its bound, the cursor and the two safety flags.

    """
    parser = argparse.ArgumentParser(
        prog="python -m openpic_worker.admin.vector_backfill",
        description="Fill one embedding space in bounded, resumable steps (schema §17.2).",
    )
    parser.add_argument("--space-key", required=True, help="the embedding space to fill")
    parser.add_argument(
        "--limit", type=int, default=BACKFILL_DEFAULT_LIMIT, help="the most rows this run scans"
    )
    parser.add_argument("--cursor", default=None, help="the _id the previous run reached")
    parser.add_argument("--confirm", action="store_true", help="accept that this run writes")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and write nothing")
    return parser


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Run one bounded backfill page as a process.

    Args:
        argv: The command line without the program name; ``None`` reads
            ``sys.argv``.
        env: The environment to validate; ``None`` reads ``os.environ``.

    Returns:
        ``0`` once the page is done, ``1`` when an unconfirmed run refuses,
        ``2`` when the environment or an argument is refused.

    """
    return run_admin_command(argv=argv, env=env, command=_command, loader=load_settings)


if __name__ == "__main__":
    raise SystemExit(main())
