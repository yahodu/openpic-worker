"""The storage port over a dictionary, recording every call in a shared timeline.

Contract: `docs/CONVENTIONS.md` §3 (a unit spec substitutes an in-memory fake for a
backing service, and a fake has behaviour rather than only recorded calls) and §7
(the object store sits behind the port). The schema's §11.2 resolves a logical
location to a physical store, so the fake keys an object by
``(location_key, object_key)`` exactly as the adapters do, and it applies the same
key grammar through ``validate_object_key`` and the same spool resolution through
``destination_path``: a spec can therefore observe the download landing inside the
spool without reaching into an adapter.

The fake also appends one short entry per call to a **shared timeline** the caller
supplies. Two boundaries record into the same list, which is how the ordering rule
"the upload precedes the completion report" is measured across them: neither side
can fake the order alone. A scripted failure answers one call instead of a success,
so the classification rows do not need a real store to be driven into a failure.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from openpic_worker.adapters.storage.keys import destination_path, validate_object_key
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.ports.storage import StorageError

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["RecordingStorage"]

#: The provider value a caller records beside a location.
_PROVIDER = "memory"

#: The code an absent object is reported with (ADR-0013): the bytes are gone, so
#: another attempt cannot find them.
_ABSENT_CODE = ErrorCode.corrupt_image

#: The one-line operator message a scripted or absent answer carries; it names no
#: key and no bucket (conventions §6.5).
_FAILED = "recording storage: the object is not in the store"
_SCRIPTED = "recording storage: scripted failure"


class RecordingStorage:
    """The two object operations over a dictionary, with a shared call timeline."""

    def __init__(
        self,
        *,
        spool_dir: Path,
        timeline: list[str] | None = None,
        locations: Mapping[str, str] | None = None,
    ) -> None:
        """Bind the spool, the timeline and the location map.

        Args:
            spool_dir: The one writable directory a download may land in.
            timeline: The shared call timeline; a fresh one is created when absent.
            locations: The logical location to physical store map.

        """
        self._spool_dir = spool_dir.resolve()
        self._spool_dir.mkdir(parents=True, exist_ok=True)
        self._locations = dict(locations) if locations is not None else _DEFAULT_LOCATIONS
        self.timeline: list[str] = timeline if timeline is not None else []
        self.calls: list[tuple[str, str, str]] = []
        self.content_types: list[str] = []
        self.objects: dict[tuple[str, str], bytes] = {}
        self.get_failures: list[StorageError] = []
        self.put_failures: list[StorageError] = []
        self.provider = _PROVIDER

    def seed(self, location_key: str, object_key: str, payload: bytes) -> None:
        """Put an object in the store, as the uploader would have.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key inside that location.
            payload: The exact bytes the store holds.

        """
        validate_object_key(object_key)
        self.objects[(self._locations[location_key], object_key)] = payload

    def payload(self, location_key: str, object_key: str) -> bytes:
        """Return the bytes stored under one object.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key inside that location.

        Returns:
            The stored bytes.

        Raises:
            KeyError: When the object is absent, which no spec may read as success.

        """
        return self.objects[(self._locations[location_key], object_key)]

    def keys(self, location_key: str) -> tuple[str, ...]:
        """Return every key stored under one location, sorted.

        Args:
            location_key: The logical location to list.

        Returns:
            The object keys, so "no second object" is one comparison.

        """
        bucket = self._locations[location_key]
        return tuple(sorted(key for scope, key in self.objects if scope == bucket))

    def fail_get(self, code: ErrorCode, *, retryable: bool | None = None) -> None:
        """Answer the next download with a classified failure.

        Args:
            code: The taxonomy code the adapter would classify the failure with.
            retryable: The effective flag; ``None`` takes the code's default.

        """
        self.get_failures.append(StorageError(code, _SCRIPTED, retryable=retryable))

    def fail_put(self, code: ErrorCode, *, retryable: bool | None = None) -> None:
        """Answer the next upload with a classified failure.

        Args:
            code: The taxonomy code the adapter would classify the failure with.
            retryable: The effective flag; ``None`` takes the code's default.

        """
        self.put_failures.append(StorageError(code, _SCRIPTED, retryable=retryable))

    async def get_object(self, location_key: str, object_key: str, destination: str | Path) -> Path:
        """Write the stored bytes to a spool path and return it.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key inside that location.
            destination: A spool-relative name or an absolute spool path.

        Returns:
            The resolved path inside the spool.

        Raises:
            ObjectKeyRefused: When the key is outside the sanctioned grammar.
            SpoolPathRefused: When the destination normalises outside the spool.
            StorageError: When the object is absent or a failure was scripted.

        """
        validate_object_key(object_key)
        self.calls.append(("get", location_key, object_key))
        self.timeline.append("get")
        if self.get_failures:
            raise self.get_failures.pop(0)
        payload = self.objects.get((self._locations[location_key], object_key))
        if payload is None:
            raise StorageError(_ABSENT_CODE, _FAILED, retryable=False)
        target = destination_path(self._spool_dir, destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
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
        """Store one object and return a quoted digest standing in for the ETag.

        Args:
            location_key: The logical location to write into.
            object_key: The object key inside that location.
            source: The bytes, or a spooled file, to store.
            content_type: The MIME type the caller recorded.
            variant: The derivative variant, unused by this fake.

        Returns:
            The quoted digest of the stored bytes, which is opaque to the caller.

        Raises:
            ObjectKeyRefused: When the key is outside the sanctioned grammar.
            StorageError: When a failure was scripted.

        """
        del variant
        validate_object_key(object_key)
        self.calls.append(("put", location_key, object_key))
        self.content_types.append(content_type)
        self.timeline.append("put")
        if self.put_failures:
            raise self.put_failures.pop(0)
        payload = await asyncio.to_thread(source.read_bytes) if isinstance(source, Path) else source
        self.objects[(self._locations[location_key], object_key)] = payload
        return f'"{hashlib.sha256(payload).hexdigest()}"'

    async def aclose(self) -> None:
        """Release nothing; the fake holds only a dictionary."""


#: The two logical locations the worker reads and writes (schema §11.2).
_DEFAULT_LOCATIONS: Mapping[str, str] = {"originals": "b-originals", "thumbnails": "b-thumbnails"}
