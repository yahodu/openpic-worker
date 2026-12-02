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

from openpic_worker.config.settings import ConfigError, load_settings
from openpic_worker.logging.get_logger import get_logger

_FATAL_EVENT = "worker.boot.failed"
_READY_EVENT = "worker.boot.ready"
_WORKER_ID_VARIABLE = "WORKER_ID"


def _worker_id() -> str:
    """Return the stable worker id: ``WORKER_ID``, or one minted for this process.

    Returns:
        The configured id, or a generated one when the key is unset or blank.

    """
    return os.environ.get(_WORKER_ID_VARIABLE, "").strip() or uuid.uuid4().hex


def main() -> int:
    """Validate the environment, write one log line, and return the exit code.

    Returns:
        ``2`` when the environment is invalid, otherwise ``0``.

    """
    # The level is fixed so a bad LOG_LEVEL cannot crash the boot before the
    # fatal line it is owed; the sink still follows LOG_SINK (conventions §6.1).
    logger = get_logger(
        level="info",
        context={"traceId": uuid.uuid4().hex, "workerId": _worker_id()},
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
