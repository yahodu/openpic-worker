"""The object key grammar and the spool path: the one place a hash becomes a key.

Contract: `docs/CONVENTIONS.md` §9 ("Object keys are derived from a validated
``Sha256Hex`` and a format allow-list; a body-supplied key is never trusted and
never accepted from a caller") and the schema's §11.2, where a logical
``locationKey`` is resolved to a physical bucket by configuration. The shipped
control plane writes one of three shapes — ``images/<64-hex>.<ext>``,
``selfies/<64-hex>`` and ``thumbnails/<64-hex>.webp`` — and this module is the
only spelling of them, recorded in ADR-0013.

A key is never taken from a request body or a queue payload: a caller supplies an
already-validated content hash, and the builder is **total** over the format
allow-list, so an unknown format is a refusal rather than a silently built key.
A location is likewise a logical name, never a bucket: the adapter resolves it
through its injected map, so one object key under two locations is two objects.

The refusal never renders the rejected value (conventions §6.5): it carries the
twelve-character hash prefix an operator greps for instead. ``spool_path`` builds
the only writable path and refuses anything that does not normalise inside the
spool root.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from openpic_worker.config.errors import ConfigError
from openpic_worker.ports.storage import ObjectKeyRefused, SpoolPathRefused

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "DERIVATIVE_FORMATS",
    "DERIVATIVE_LOCATIONS",
    "ORIGINAL_EXTENSIONS",
    "build_derivative_key",
    "build_object_key",
    "build_selfie_key",
    "destination_path",
    "object_key_hash",
    "resolve_bucket",
    "spool_path",
    "validate_object_key",
]

#: The formats the upload route accepts (`docs/API Contract.md` §5.4.2).
ORIGINAL_EXTENSIONS: frozenset[str] = frozenset(
    {"jpg", "jpeg", "png", "webp", "avif", "heic", "heif", "tiff"}
)

#: The only format a derivative may carry (`DerivativeFormat.webp`, contract §10.3.2).
DERIVATIVE_FORMATS: frozenset[str] = frozenset({"webp"})

#: The only location the worker writes a derivative into (contract §10.3.2).
DERIVATIVE_LOCATIONS: frozenset[str] = frozenset({"thumbnails"})

#: A validated SHA-256 digest: exactly 64 lowercase hex characters.
_HASH = r"[0-9a-f]{64}"
_HASH_PATTERN = re.compile(_HASH)
_EXTENSIONS = "(?:" + "|".join(sorted(ORIGINAL_EXTENSIONS)) + ")"

#: The three shapes the control plane writes, anchored by ``fullmatch`` (ADR-0013).
_KEY_PATTERNS = (
    re.compile(rf"images/{_HASH}\.{_EXTENSIONS}"),
    re.compile(rf"selfies/{_HASH}"),
    re.compile(rf"thumbnails/{_HASH}\.webp"),
)

#: The reason an unknown logical location is refused, naming only the setting.
_UNKNOWN_LOCATION = "is not a configured storage location"


def object_key_hash(object_key: str) -> str:
    """Return the twelve-character prefix an adapter logs instead of a key.

    Args:
        object_key: The object key that must never reach a log line.

    Returns:
        The first twelve hex characters of its SHA-256 digest.

    """
    return hashlib.sha256(object_key.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def build_object_key(content_hash: str, extension: str) -> str:
    """Build the ``images/`` key for one original (ADR-0013).

    Args:
        content_hash: The validated 64-lowercase-hex content hash.
        extension: One of ``ORIGINAL_EXTENSIONS``.

    Returns:
        ``images/<hash>.<extension>``.

    Raises:
        ObjectKeyRefused: When the hash is not a SHA-256 digest or the extension
            is outside the allow-list.

    """
    if _HASH_PATTERN.fullmatch(content_hash) is None:
        _refuse(content_hash)
    if extension not in ORIGINAL_EXTENSIONS:
        _refuse(extension)
    return f"images/{content_hash}.{extension}"


def build_selfie_key(content_hash: str) -> str:
    """Build the ``selfies/`` key for one selfie, which carries no extension.

    Args:
        content_hash: The validated 64-lowercase-hex content hash.

    Returns:
        ``selfies/<hash>``.

    Raises:
        ObjectKeyRefused: When the hash is not a SHA-256 digest.

    """
    if _HASH_PATTERN.fullmatch(content_hash) is None:
        _refuse(content_hash)
    return f"selfies/{content_hash}"


def build_derivative_key(location_key: str, content_hash: str, derivative_format: str) -> str:
    """Build ``<location>/<hash>.<format>`` for one derivative (ADR-0013).

    The hash is the **original asset's** ``contentHash``, never the derivative
    bytes' digest, because that is the key the control plane signs and the
    retention job erases.

    Args:
        location_key: One of ``DERIVATIVE_LOCATIONS``.
        content_hash: The validated 64-lowercase-hex content hash.
        derivative_format: One of ``DERIVATIVE_FORMATS``.

    Returns:
        The derivative key, e.g. ``thumbnails/<hash>.webp``.

    Raises:
        ObjectKeyRefused: When the hash, the location or the format is outside
            its allow-list.

    """
    if _HASH_PATTERN.fullmatch(content_hash) is None:
        _refuse(content_hash)
    if location_key not in DERIVATIVE_LOCATIONS:
        _refuse(location_key)
    if derivative_format not in DERIVATIVE_FORMATS:
        _refuse(derivative_format)
    return f"{location_key}/{content_hash}.{derivative_format}"


def validate_object_key(object_key: str) -> str:
    """Return the key unchanged when it is one of the three sanctioned shapes.

    Args:
        object_key: The key to check.

    Returns:
        The unchanged key.

    Raises:
        ObjectKeyRefused: When the key matches no sanctioned shape, so no request
            is ever built from it.

    """
    if any(pattern.fullmatch(object_key) is not None for pattern in _KEY_PATTERNS):
        return object_key
    _refuse(object_key)


def spool_path(root: Path, object_key: str) -> Path:
    """Return the only writable path for one validated key, inside ``root``.

    Args:
        root: The spool root, which need not be normalised.
        object_key: A key accepted by :func:`validate_object_key`.

    Returns:
        ``<resolved root>/<prefix>/<name>``, with the prefix directory created.

    Raises:
        ObjectKeyRefused: When the key is not a sanctioned shape.
        SpoolPathRefused: When the result would not normalise inside the root.

    """
    validate_object_key(object_key)
    root_resolved = root.resolve()
    prefix, name = object_key.split("/", 1)
    resolved = root_resolved / prefix / name
    if not resolved.is_relative_to(root_resolved):
        raise SpoolPathRefused
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def destination_path(spool_dir: Path, destination: str | Path) -> Path:
    """Resolve a caller's destination inside the spool, or refuse it.

    A relative name lands under the root; an absolute path is accepted only when
    it already normalises inside the root. The check runs on the resolved path,
    so ``..`` cannot launder a name.

    Args:
        spool_dir: The spool root.
        destination: A spool-relative name or an absolute path.

    Returns:
        The resolved destination inside the spool.

    Raises:
        SpoolPathRefused: When the destination normalises outside the root.

    """
    root = spool_dir.resolve()
    candidate = Path(destination)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise SpoolPathRefused
    return resolved


def resolve_bucket(locations: Mapping[str, str], location_key: str) -> str:
    """Resolve one logical location to its physical bucket, or refuse it.

    Args:
        locations: The injected logical-to-physical map (schema §11.2).
        location_key: The logical location a caller named.

    Returns:
        The bucket the location maps to.

    Raises:
        ConfigError: When the map carries no bucket for the location, naming the
            setting an operator fixes and never a default.

    """
    bucket = locations.get(location_key)
    if bucket is None:
        raise ConfigError([(location_key, _UNKNOWN_LOCATION)])
    return bucket


def _refuse(rejected: str) -> NoReturn:
    """Raise the value-free key refusal for one rejected value.

    Args:
        rejected: The offending hash, extension, location or key.

    Raises:
        ObjectKeyRefused: Always, carrying only the value's hash prefix.

    """
    raise ObjectKeyRefused(key_hash=object_key_hash(rejected))
