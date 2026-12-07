"""The worker process boot: validate the environment, then emit one line.

Conventions §6 and §7 make configuration the first thing the process does. A bad
value writes one ``fatal`` line naming every offending key and exits non-zero
before a claim or a connection, so a half-configured worker can never touch an
item. A valid environment runs the startup hook — which loads the model set once
— and then writes one ``info`` line naming the resolved providers and exits 0.
A startup hook that cannot load writes its own ``fatal`` line and exits non-zero
without ever reporting the worker ready.

Both lines go through the logger port, so both carry the process ``traceId`` and
the ``workerId`` (conventions §6.3). ``WORKER_ID`` is optional: when the host does
not supply one, the process mints one and stamps it on every line, including the
boot-fatal line.
"""

from __future__ import annotations

import importlib
import os
import uuid
from typing import TYPE_CHECKING

from openpic_worker.config.settings import ConfigError, load_settings
from openpic_worker.logging.get_logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from openpic_worker.logging.port import Logger

_FATAL_EVENT = "worker.boot.failed"
_READY_EVENT = "worker.boot.ready"
_WORKER_ID_VARIABLE = "WORKER_ID"
#: The event loop module the startup hook runs on, imported when the hook runs.
EVENT_LOOP_MODULE = "asyncio"
#: The lifecycle module whose refusal the boot turns into a non-zero exit.
LIFECYCLE_MODULE = "openpic_worker.inference.lifecycle"
#: The composition root the boot runs when no startup hook replaces it.
SERVICE_MODULE = "openpic_worker.runtime.service"


def resolve_worker_id(environ: Mapping[str, str]) -> str:
    """Return the process's one worker id: ``WORKER_ID``, or one minted for it.

    The id is what the heartbeat body, the report body and every log line carry,
    so it is resolved once at the boot and never re-derived downstream.

    Args:
        environ: The process environment, or one test mapping of it.

    Returns:
        The configured id, trimmed; or a 32-hex id generated once per process
        when the key is absent, empty or blank.

    """
    return environ.get(_WORKER_ID_VARIABLE, "").strip() or uuid.uuid4().hex


async def _awaited(hook: Awaitable[None]) -> None:
    """Await one startup hook, so any awaitable can drive the loop's runner.

    Args:
        hook: The hook the boot was given; the contract types it as an
            ``Awaitable``, which the loop's runner does not itself accept.

    """
    await hook


def main(*, startup: Callable[[Logger], Awaitable[None]] | None = None) -> int:
    """Validate the environment, run the startup hook, then write one log line.

    Args:
        startup: The hook that loads the model set before the first claim; ``None``
            boots without one, so the environment alone is checked.

    Returns:
        ``2`` when the environment is invalid or the startup hook cannot load the
        model set, otherwise ``0``.

    """
    # The level is fixed so a bad LOG_LEVEL cannot crash the boot before the
    # fatal line it is owed; the sink still follows LOG_SINK (conventions §6.1).
    worker_id = resolve_worker_id(os.environ)
    logger = get_logger(
        level="info",
        context={"traceId": uuid.uuid4().hex, "workerId": worker_id},
    )
    try:
        settings = load_settings(os.environ)
    except ConfigError as error:
        logger.fatal(_FATAL_EVENT, error={"keys": list(error.keys), "message": str(error)})
        return 2
    # Both imports are deferred: `asyncio` pulls in ssl and the lifecycle
    # module pulls in asyncio, so a module-scope import would touch a socket
    # before the worker starts (tests/unit/test_package_import.py).
    event_loop = importlib.import_module(EVENT_LOOP_MODULE)
    lifecycle = importlib.import_module(LIFECYCLE_MODULE)
    providers = {
        "LOG_SINK": settings.log_sink,
        "QUEUE_PROVIDER": settings.queue_provider,
        "STORAGE_PROVIDER": settings.storage_provider,
        "COMPUTE_PROVIDER": settings.compute_provider,
        "INFERENCE_BACKEND": settings.inference_backend,
    }
    if startup is not None:
        try:
            event_loop.run(_awaited(startup(logger)))
        except lifecycle.EngineStartupError:
            # The hook has already written its one fatal line; a worker that
            # cannot serve inference must not report itself ready.
            return 2
        logger.info(_READY_EVENT, providers=providers)
        return 0
    # The shipped composition root: it loads the model set before the first
    # claim, writes the ready line itself, and runs until a shutdown signal.
    service = importlib.import_module(SERVICE_MODULE)
    try:
        return event_loop.run(service.serve(settings=settings, worker_id=worker_id, logger=logger))
    except lifecycle.EngineStartupError:
        return 2
