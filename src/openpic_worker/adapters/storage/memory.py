"""The memory storage adapter: an in-process double for the hermetic suites.

Contract: the same storage port every adapter satisfies (schema §11.2, and
`docs/CONVENTIONS.md` §3, which substitutes an in-memory store for a backing
service). The adapter keeps objects in a ``(bucket, key)`` map, resolves a
logical location through the injected map exactly as the production adapter
does, and applies the same key and spool refusals, so the conformance suite runs
unchanged over both.

It owns no socket and no module-level state, and ``aclose`` releases nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from openpic_worker.adapters.storage.keys import (
    destination_path,
    object_key_hash,
    resolve_bucket,
    validate_object_key,
)
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.ports.storage import StorageError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.logging.port import Logger

__all__ = ["MemoryStorage"]

#: The provider value a caller records beside a location.
_PROVIDER = "memory"

#: The events a successful call is reported on (conventions §6.4).
_DOWNLOADED_EVENT = "storage.object.downloaded"
_UPLOADED_EVENT = "media.derivative.uploaded"
_STORED_EVENT = "storage.object.uploaded"

#: The operator message for an absent object; it names no key.
_ABSENT = "storage download failed: the object is not in the store"


class MemoryStorage:
    """The storage port backed by a dictionary, for tests and local runs."""

    def __init__(
        self,
        *,
        spool_dir: Path,
        locations: Mapping[str, str],
        logger: Logger,
    ) -> None:
        """Bind the spool, the location map and the log port.

        Args:
            spool_dir: The one writable directory.
            locations: The logical location to physical bucket map (schema §11.2).
            logger: The port the adapter logs through.

        """
        self._spool_dir = spool_dir.resolve()
        self._spool_dir.mkdir(parents=True, exist_ok=True)
        self._locations = dict(locations)
        self._logger = logger
        self._objects: dict[tuple[str, str], bytes] = {}
        self.provider = _PROVIDER

    async def get_object(self, location_key: str, object_key: str, destination: str | Path) -> Path:
        """Write the stored bytes to a spool path and return it.

        Args:
            location_key: The logical location the object lives in.
            object_key: The validated object key.
            destination: A spool-relative name or an absolute spool path.

        Returns:
            The resolved path inside the spool.

        Raises:
            ObjectKeyRefused: When the key is outside the sanctioned grammar.
            SpoolPathRefused: When the destination normalises outside the spool.
            ConfigError: When the location is not configured.
            StorageError: When the object is absent.

        """
        validate_object_key(object_key)
        bucket = resolve_bucket(self._locations, location_key)
        target = destination_path(self._spool_dir, destination)
        payload = self._objects.get((bucket, object_key))
        if payload is None:
            raise StorageError(ErrorCode.corrupt_image, _ABSENT, retryable=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        self._logger.debug(
            _DOWNLOADED_EVENT,
            objectKeyHash=object_key_hash(object_key),
            locationKey=location_key,
        )
        return target

    async def put_object(
        self,
        location_key: str,
        object_key: str,
        source: bytes | Path,
        content_type: str,
        *,
        variant: str | None = None,
    ) -> str:
        """Store one object and return its opaque ETag.

        Args:
            location_key: The logical location to write into.
            object_key: The validated object key.
            source: The bytes, or a spooled file, to store.
            content_type: The MIME type the caller records; the double keeps no
                metadata beside the bytes.
            variant: The derivative variant, for the upload log line.

        Returns:
            The quoted SHA-256 of the stored bytes, which is opaque to the caller.

        Raises:
            ObjectKeyRefused: When the key is outside the sanctioned grammar.
            ConfigError: When the location is not configured.

        """
        del content_type
        validate_object_key(object_key)
        bucket = resolve_bucket(self._locations, location_key)
        payload = await asyncio.to_thread(source.read_bytes) if isinstance(source, Path) else source
        self._objects[(bucket, object_key)] = payload
        key_hash = object_key_hash(object_key)
        if variant is None:
            self._logger.debug(_STORED_EVENT, objectKeyHash=key_hash, locationKey=location_key)
        else:
            self._logger.info(
                _UPLOADED_EVENT,
                objectKeyHash=key_hash,
                locationKey=location_key,
                variant=variant,
            )
        return f'"{hashlib.sha256(payload).hexdigest()}"'

    async def aclose(self) -> None:
        """Release nothing; here so the conformance suite closes both adapters alike."""
        return
