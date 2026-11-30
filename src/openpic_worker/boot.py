"""The worker process boot: validate the environment, then emit one line.

Conventions §7 makes configuration the first thing the process does. A bad
value writes one ``fatal`` line naming every offending key and exits non-zero
before a claim or a connection, so a half-configured worker can never touch an
item. A valid environment writes one ``info`` line naming the resolved
providers and exits 0.
"""

from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING

from openpic_worker.config.settings import ConfigError, load_settings

if TYPE_CHECKING:
    from collections.abc import Mapping


def _emit(record: Mapping[str, object]) -> None:
    """Write one JSON log object to stdout (conventions §6.1).

    Args:
        record: The event fields of the line.

    """
    sys.stdout.write(f"{json.dumps(record)}\n")


def main() -> int:
    """Validate the environment, write one log line, and return the exit code.

    Returns:
        ``2`` when the environment is invalid, otherwise ``0``.

    """
    try:
        settings = load_settings(os.environ)
    except ConfigError as error:
        _emit(
            {
                "level": "fatal",
                "event": "worker.boot.failed",
                "error": {"keys": list(error.keys), "message": str(error)},
            }
        )
        return 2
    _emit(
        {
            "level": "info",
            "event": "worker.boot.ready",
            "providers": {
                "LOG_SINK": settings.log_sink,
                "QUEUE_PROVIDER": settings.queue_provider,
                "STORAGE_PROVIDER": settings.storage_provider,
                "COMPUTE_PROVIDER": settings.compute_provider,
                "INFERENCE_BACKEND": settings.inference_backend,
            },
        }
    )
    return 0
