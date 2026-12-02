"""Validated identifier and time types shared by every contract boundary.

Contract: `docs/API Contract.md` §10.4 (the envelope's ids) and §10.3.2 (the
derivative's content hash), `docs/CONVENTIONS.md` §4 (identifiers and time are
validated types, not ``str``) and the schema's §16.1 and §17.2. One canonical
spelling per type: a drifted value is refused at the boundary, never coerced.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Annotated

from pydantic import AfterValidator, PlainSerializer

__all__ = ["ObjectIdHex", "Sha256Hex", "SpaceKey", "UtcDateTime"]

_OBJECT_ID_HEX = re.compile(r"[0-9a-f]{24}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
#: A path segment and an index-name fragment: starts with a letter, ends with an
#: alphanumeric, and 64 characters at most (schema §17.2).
_SPACE_KEY = re.compile(r"[a-z](?:[a-z0-9_]{0,62}[a-z0-9])?")

_OBJECT_ID_REASON = "must be exactly 24 lowercase hexadecimal characters"
_SHA256_REASON = "must be exactly 64 lowercase hexadecimal characters"
_SPACE_KEY_REASON = "must be a lowercase snake token of at most 64 characters"
_UTC_REASON = "must be an aware datetime in UTC"


def _object_id(value: str) -> str:
    """Return the value when it is a Mongo ObjectId spelled in 24 lowercase hex.

    Args:
        value: The candidate identifier.

    Returns:
        The unchanged identifier.

    Raises:
        ValueError: When the spelling is not the contract's.

    """
    if not _OBJECT_ID_HEX.fullmatch(value):
        raise ValueError(_OBJECT_ID_REASON)
    return value


def _sha256(value: str) -> str:
    """Return the value when it is a SHA-256 digest spelled in 64 lowercase hex.

    Args:
        value: The candidate digest.

    Returns:
        The unchanged digest.

    Raises:
        ValueError: When the spelling is not the contract's.

    """
    if not _SHA256_HEX.fullmatch(value):
        raise ValueError(_SHA256_REASON)
    return value


def _space_key(value: str) -> str:
    """Return the value when it is a lowercase snake token usable as a path segment.

    Args:
        value: The candidate embedding-space key.

    Returns:
        The unchanged key.

    Raises:
        ValueError: When the value is not a lowercase snake token of the documented width.

    """
    if not _SPACE_KEY.fullmatch(value):
        raise ValueError(_SPACE_KEY_REASON)
    return value


def _utc_only(value: datetime) -> datetime:
    """Return the instant when it carries an explicit UTC offset.

    Args:
        value: The parsed datetime.

    Returns:
        The instant, normalised to the ``UTC`` singleton.

    Raises:
        ValueError: When the instant is naive or carries a non-UTC offset.

    """
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(_UTC_REASON)
    return value.astimezone(UTC)


def _serialise_utc(value: datetime) -> str:
    """Render an instant as RFC 3339 UTC with milliseconds and a trailing ``Z``.

    Args:
        value: The validated UTC instant.

    Returns:
        The canonical spelling, with microseconds truncated rather than rounded.

    """
    return value.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


#: A Mongo ObjectId: exactly 24 lowercase hexadecimal characters.
type ObjectIdHex = Annotated[str, AfterValidator(_object_id)]
#: A SHA-256 digest: exactly 64 lowercase hexadecimal characters.
type Sha256Hex = Annotated[str, AfterValidator(_sha256)]
#: An embedding-space key: a lowercase snake token of at most 64 characters.
type SpaceKey = Annotated[str, AfterValidator(_space_key)]
#: An instant: timezone-aware UTC, serialised as ``YYYY-MM-DDTHH:MM:SS.mmmZ``.
type UtcDateTime = Annotated[
    datetime,
    AfterValidator(_utc_only),
    PlainSerializer(_serialise_utc, return_type=str, when_used="json"),
]
