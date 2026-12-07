"""The three admin commands' shared rules: the settings load, the logger and the exit codes.

Contract: `docs/CONVENTIONS.md` §7 (an admin process validates the same
environment the worker boots with, and never runs at boot) and §6.3 (every line
carries ``event`` and ``traceId``).

One command therefore behaves like the others: it resolves a process ``traceId``
and the host's ``WORKER_ID``, validates the environment with the worker's own
loader, reports a refused environment as one ``fatal`` line and answers the same
exit code.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from openpic_worker.adapters.mongo.client import close_client, create_client
from openpic_worker.admin import CONFIG_ERROR_EVENT
from openpic_worker.boot import resolve_worker_id
from openpic_worker.config.settings import ConfigError
from openpic_worker.logging.get_logger import get_logger

if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping, Sequence
    from typing import TextIO

    from openpic_worker.adapters.mongo.admin import AdminDatabase
    from openpic_worker.config.settings import Settings
    from openpic_worker.logging.port import Logger

__all__ = [
    "EXIT_CONFIG_ERROR",
    "EXIT_FAILURE",
    "EXIT_OK",
    "arguments_or_fatal",
    "run_admin_command",
]

#: The documented exit codes every command answers (§7).
EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_CONFIG_ERROR = 2

#: One command's body: the store it runs against, its logger, its output and its
#: own arguments.
Command = Callable[["AdminDatabase", "Logger", "TextIO", "Sequence[str]"], Awaitable[int]]

#: The one settings loader a command validates its environment with (§7).
SettingsLoader = Callable[["Mapping[str, str]"], "Settings"]


def run_admin_command(
    *,
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    command: Command,
    loader: SettingsLoader,
) -> int:
    """Validate the environment, then run one command against the document store.

    Args:
        argv: The command line without the program name; ``None`` reads
            ``sys.argv``.
        env: The environment to validate; ``None`` reads ``os.environ``.
        command: The command body, which receives the database, the logger, the
            report stream and its own arguments.
        loader: The worker's settings loader, so an admin command validates
            exactly the environment the worker boots with.

    Returns:
        The command's exit code, or ``2`` when the environment is refused.

    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    environ = dict(os.environ if env is None else env)
    logger = get_logger(
        context={"traceId": uuid.uuid4().hex, "workerId": resolve_worker_id(environ)}
    )
    try:
        settings = loader(environ)
    except ConfigError as error:
        logger.fatal(CONFIG_ERROR_EVENT, keys=list(error.keys))
        return EXIT_CONFIG_ERROR
    return asyncio.run(_connected(settings, logger, command, arguments))


async def _connected(
    settings: Settings,
    logger: Logger,
    command: Command,
    argv: Sequence[str],
) -> int:
    """Build the process's one client, run the command, and close the client.

    Args:
        settings: The validated environment.
        logger: The process logger.
        command: The command body.
        argv: The command line without the program name.

    Returns:
        The command's exit code.

    """
    client = create_client(settings)
    try:
        return await command(client[settings.mongodb_database], logger, sys.stdout, argv)
    finally:
        await close_client(client)


def arguments_or_fatal[ModelT: BaseModel](
    model: type[ModelT],
    parser: argparse.ArgumentParser,
    argv: Sequence[str],
    logger: Logger,
) -> ModelT | None:
    """Parse and validate one command's arguments, or report a refused run.

    A refused argument is reported like a refused environment: one ``fatal``
    line naming the offending keys and never their values (§6.5).

    Args:
        model: The command's argument model.
        parser: The command's parser.
        argv: The command line without the program name.
        logger: The process logger.

    Returns:
        The validated arguments, or ``None`` after the fatal line.

    """
    try:
        return model.model_validate(vars(parser.parse_args(list(argv))))
    except ValidationError as error:
        logger.fatal(CONFIG_ERROR_EVENT, keys=[_loc(item["loc"]) for item in error.errors()])
        return None


def _loc(location: Sequence[object]) -> str:
    """Return a validation error's location as the dotted key an operator greps.

    Args:
        location: The error's ``loc`` tuple.

    Returns:
        The dotted field path.

    """
    return ".".join(str(part) for part in location)
