"""The storage port: two object operations, the provider name and the refusals.

Contract: the schema's §11.2 (`storage: {locationKey, objectKey, bytes,
contentType, checksum, storedAt}`, where ``locationKey`` is a logical name
"resolved by config -> provider/bucket/region") and `docs/CONVENTIONS.md` §7 (a
backing service sits behind a port), §8.1 (the taxonomy a failure is classified
with) and §9 (object keys are derived from a validated hash and are never trusted
from a body).

Nothing outside an adapter names the store: a caller reads and writes through
this module, and the logical location it passes is resolved by the adapter's
injected map. ``StorageError`` carries both halves of the classification the
retry seam and the report branch on — ``code`` and ``retryable`` — and it
satisfies ``runtime.errors.Classified`` structurally without importing the
runtime, so the port stays a leaf.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path

    from openpic_worker.contracts.errors import ErrorCode

__all__ = [
    "ObjectKeyRefused",
    "SpoolPathRefused",
    "StorageError",
    "StoragePort",
]


class ObjectKeyRefused(ValueError):
    """A caller-supplied key is outside the grammar the control plane writes.

    The refusal never renders the rejected key (conventions §6.5): it carries
    ``key_hash``, the twelve-character prefix an operator greps for instead.
    """

    def __init__(self, *, key_hash: str) -> None:
        """Bind the correlation prefix of the rejected key.

        Args:
            key_hash: The first twelve hex characters of the key's SHA-256 digest.

        """
        self.key_hash = key_hash
        super().__init__(
            "the object key is refused: a key must be a validated content hash under "
            f"an allow-listed location (key hash {key_hash})"
        )


class SpoolPathRefused(ValueError):
    """A destination resolves outside the one writable directory.

    A spool refusal is a caller's bad argument, not a storage failure, so it is
    deliberately not a ``StorageError``.
    """

    def __init__(self) -> None:
        """Build the value-free refusal."""
        super().__init__("the destination resolves outside the spool root")


class StorageError(Exception):
    """One classified storage failure.

    ``code`` is the taxonomy code, ``retryable`` is the effective flag the
    scheduler and the report branch on, and ``upstream_code`` / ``http_status``
    carry what the store answered. The message never names a URL, a bucket or an
    object key (conventions §6.5).
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        retryable: bool | None = None,
        upstream_code: str | None = None,
        http_status: int | None = None,
    ) -> None:
        """Bind the classification and the value-free operator message.

        Args:
            code: The taxonomy code the failure was classified with.
            message: The operator-facing reason; never a key, URL or credential.
            retryable: The effective flag; ``None`` takes the code's §8.1 default.
            upstream_code: The provider's own error code, when it sent one.
            http_status: The HTTP status, when the failure was an answer.

        """
        super().__init__(message)
        self.code = code
        self.retryable = code.retryable is True if retryable is None else retryable
        self.upstream_code = upstream_code
        self.http_status = http_status


class StoragePort(Protocol):
    """The two object operations, the provider name and the draining close.

    Every adapter is driven only through this surface (schema §11.2): a logical
    ``locationKey`` resolves to a physical bucket through the adapter's map, and
    an object key is a validated, content-addressed value.
    """

    provider: str

    async def get_object(self, location_key: str, object_key: str, destination: str | Path) -> Path:
        """Stream one object into the spool and return the path it landed at.

        The download is written in bounded reads, and the destination appears
        only once the object is complete.

        Args:
            location_key: The logical location the object lives in.
            object_key: The validated object key.
            destination: A spool-relative name or an absolute spool path.

        Returns:
            The resolved path inside the spool.

        """
        ...

    async def put_object(
        self,
        location_key: str,
        object_key: str,
        source: bytes | Path,
        content_type: str,
        *,
        variant: str | None = None,
    ) -> str:
        """Store one object and return the store's opaque ETag.

        Args:
            location_key: The logical location to write into.
            object_key: The validated object key.
            source: The bytes, or a spooled file, to upload.
            content_type: The MIME type the store records.
            variant: The derivative variant, for the upload log line.

        Returns:
            The store's ETag, which is opaque to the caller.

        """
        ...

    async def aclose(self) -> None:
        """Drain the adapter; idempotent, so the boot may close twice."""
        ...
