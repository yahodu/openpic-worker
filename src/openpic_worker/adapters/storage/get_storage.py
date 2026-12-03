"""The storage factory: one adapter, selected by ``STORAGE_PROVIDER``.

Contract: `docs/CONVENTIONS.md` §7 — a backing service sits behind a port
selected by the environment, so nothing else in the worker names a store — and
the schema's §11.2, where the two logical locations resolve to physical buckets
through configuration.

Swap procedure: add one adapter beside ``s3.py`` that satisfies
``openpic_worker.ports.storage.StoragePort``, add its name to ``Settings``'
``storage_provider`` literal and to the branch below, and set
``STORAGE_PROVIDER``. No caller, model or schema changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.adapters.storage.memory import MemoryStorage
from openpic_worker.adapters.storage.s3 import DEFAULT_CHUNK_BYTES, S3Storage

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings
    from openpic_worker.logging.port import Logger
    from openpic_worker.ports.storage import StoragePort
    from openpic_worker.runtime.clock import Clock

__all__ = ["get_storage"]


def get_storage(settings: Settings, *, clock: Clock, logger: Logger) -> StoragePort:
    """Build the storage adapter the environment selects.

    Args:
        settings: The validated worker environment.
        clock: The clock the adapter's signature date is read from.
        logger: The port the adapter logs through.

    Returns:
        The configured ``StoragePort``: the S3 adapter, or the memory adapter
        when ``STORAGE_PROVIDER`` is ``memory``.

    """
    locations = {
        "originals": settings.storage_bucket_originals,
        "thumbnails": settings.storage_bucket_thumbnails,
    }
    if settings.storage_provider == "memory":
        return MemoryStorage(
            spool_dir=settings.spool_dir,
            locations=locations,
            logger=logger,
        )
    return S3Storage(
        endpoint=settings.storage_endpoint,
        region=settings.storage_region,
        access_key_id=settings.storage_access_key_id,
        secret_access_key=settings.storage_secret_access_key,
        allowed_hosts=settings.storage_allowed_hosts,
        locations=locations,
        spool_dir=settings.spool_dir,
        timeout_ms=settings.storage_timeout_ms,
        chunk_size=DEFAULT_CHUNK_BYTES,
        clock=clock,
        logger=logger,
    )
