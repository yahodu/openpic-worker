"""The worker process boot: validate the environment, then emit one line.

Conventions §6 and §7 make configuration the first thing the process does. A bad
value writes one ``fatal`` line naming every offending key and exits non-zero
before a claim or a connection, so a half-configured worker can never touch an
item. A valid environment writes one ``info`` line naming the resolved providers
and exits 0.

Both lines go through the logger port, so both carry the process ``traceId`` and
the ``workerId`` (conventions §6.3). ``WORKER_ID`` is optional: when the host does
not supply one, the process mints one and stamps it on every line, including the
boot-fatal line.
"""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING

from openpic_worker.config.settings import ConfigError, load_settings
from openpic_worker.logging.get_logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping

_FATAL_EVENT = "worker.boot.failed"
_READY_EVENT = "worker.boot.ready"
_WORKER_ID_VARIABLE = "WORKER_ID"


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


def main() -> int:
    """Validate the environment, write one log line, and return the exit code.

    Returns:
        ``2`` when the environment is invalid, otherwise ``0``.

    """
    # The level is fixed so a bad LOG_LEVEL cannot crash the boot before the
    # fatal line it is owed; the sink still follows LOG_SINK (conventions §6.1).
    logger = get_logger(
        level="info",
        context={"traceId": uuid.uuid4().hex, "workerId": resolve_worker_id(os.environ)},
    )
    try:
        settings = load_settings(os.environ)
    except ConfigError as error:
        logger.fatal(_FATAL_EVENT, error={"keys": list(error.keys), "message": str(error)})
        return 2
    logger.info(
        _READY_EVENT,
        providers={
            "LOG_SINK": settings.log_sink,
            "QUEUE_PROVIDER": settings.queue_provider,
            "STORAGE_PROVIDER": settings.storage_provider,
            "COMPUTE_PROVIDER": settings.compute_provider,
            "INFERENCE_BACKEND": settings.inference_backend,
        },
    )
    return 0
