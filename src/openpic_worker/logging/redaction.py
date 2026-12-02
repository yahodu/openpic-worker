"""The redaction the port applies to every field before a sink sees it.

Conventions §6.5 lists the values that may never reach a log line. The rules run
twice over every value — once on the field name and once on the value's shape —
because a secret pasted into an unexpected field is still a secret, while a
benign field such as ``tokenCount`` is not a token.

The scrubber is total: it never raises and never calls ``repr`` or ``str`` on a
value it does not understand, so an exotic object becomes its type name instead
of leaking through a hostile ``__repr__``. ``err`` is the one structured field:
an exception becomes ``{type, code, message, stack?}``, its text is untrusted and
passes through the same scrubber, and the stack appears only at ``error`` and
``fatal`` (conventions §6.3, §6.6).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
import traceback
from collections.abc import Mapping, Sequence
from typing import cast
from urllib.parse import parse_qsl, urlsplit, urlunsplit

__all__ = ["REDACTED", "redact_fields", "redact_value"]

#: The marker every masked value is replaced by (conventions §6.5, card U8).
REDACTED = "[REDACTED]"

#: The §6.5 field names, lowercased. The match is on the whole name, so
#: ``tokenCount`` and ``passwordAgeDays`` stay on the line.
_SECRET_NAMES = frozenset(
    {
        "password",
        "apikey",
        "accesstoken",
        "refreshtoken",
        "sessionid",
        "csrf",
        "cookie",
        "authorization",
        "set-cookie",
        "signature",
        "secret",
        "internal_api_secret",
        "x-amz-signature",
        "sig",
        "exp",
        "token",
        "mongodb_uri",
        "privatekey",
        "upstash_redis_rest_token",
    }
)

#: The query parameters §6.5 treats as a credential: a presigned URL's signature,
#: its signing material and its expiry, and the common token spellings.
_CREDENTIAL_QUERY_NAMES = frozenset(
    {
        "x-amz-signature",
        "x-amz-credential",
        "x-amz-algorithm",
        "x-amz-expires",
        "signature",
        "sig",
        "token",
        "exp",
    }
)

#: A bearer credential, kept as ``Bearer [REDACTED]`` so the shape is visible.
_BEARER = re.compile(r"(?i)\bbearer\s+\S+")
#: One URL inside free text, up to the first whitespace or quote.
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"<>]+")
#: One MongoDB connection string inside free text.
_MONGO = re.compile(r"(?i)\bmongodb(?:\+srv)?://\S+")
#: The armour a PEM block carries; both markers must be present.
_PEM_MARKERS = ("-----BEGIN", "PRIVATE KEY")

#: The face-embedding shape: 512 floats is 2048 bytes (conventions §6.5).
_MIN_VECTOR_LENGTH = 512
_MIN_VECTOR_BYTES = 2048
#: Base64 of 2048 bytes, padded as ``b64encode`` writes it.
_MIN_VECTOR_BASE64_LENGTH = 2732

#: The levels whose ``err`` carries a stack (conventions §6.3).
_STACK_LEVELS = frozenset({"error", "fatal"})


def redact_fields(fields: Mapping[str, object], *, level: str) -> dict[str, object]:
    """Return the fields as they may be logged, masking every §6.5 value.

    Args:
        fields: The bound context and the caller's fields, already merged.
        level: The record's level, which decides whether ``err`` carries a stack.

    Returns:
        The fields with every secret replaced and, when a presigned URL was
        masked, the object key's hash added for correlation.

    """
    redacted: dict[str, object] = {}
    key_hashes: list[str] = []
    for name, value in fields.items():
        try:
            key_hash = None
            if name == "err":
                redacted[name] = _error_object(value, level, set())
            else:
                redacted[name] = _scrub(name, value, set())
                key_hash = _credential_url_hash(name, value)
        except Exception:
            # Totality is the contract: a value the rules cannot judge is masked.
            redacted[name] = _error_fallback(value) if name == "err" else REDACTED
            key_hash = None
        if key_hash is not None:
            key_hashes.append(key_hash)
    if key_hashes and "objectKeyHash" not in redacted:
        redacted["objectKeyHash"] = key_hashes[0]
    return redacted


def redact_value(name: str, value: object) -> object:
    """Return one value as it may be logged under ``name``.

    Args:
        name: The field name the value is logged under.
        value: The value the caller supplied.

    Returns:
        The masked value, a scrubbed structure, or the value's type name.

    """
    try:
        return _scrub(name, value, set())
    except Exception:
        # Totality is the contract: a value the rules cannot judge is masked.
        return REDACTED


def _scrub(name: str, value: object, seen: set[int]) -> object:
    """Return one value after the name rule and the value-shape rules.

    Args:
        name: The field name, used for the name-keyed rules.
        value: The value to judge.
        seen: The containers already on the current path, so a cycle stops.

    Returns:
        The value as it may be logged.

    """
    if name.lower() in _SECRET_NAMES:
        return REDACTED
    result: object
    if isinstance(value, str):
        result = _scrub_text(value)
    elif isinstance(value, (bytes, bytearray)):
        result = REDACTED if len(value) >= _MIN_VECTOR_BYTES else type(value).__name__
    elif isinstance(value, Mapping):
        result = _scrub_mapping(value, seen)
    elif isinstance(value, (list, tuple)):
        result = _scrub_sequence(value, seen)
    elif value is None or isinstance(value, (bool, int, float)):
        result = value
    else:
        result = type(value).__name__
    return result


def _scrub_mapping(value: Mapping[object, object], seen: set[int]) -> object:
    """Return a mapping with every key and value scrubbed.

    Args:
        value: The mapping to scrub.
        seen: The containers already on the current path.

    Returns:
        The scrubbed mapping, or the redaction marker when it points at itself.

    """
    identity = id(value)
    if identity in seen:
        return REDACTED
    seen.add(identity)
    try:
        return {_key_name(key): _scrub(_key_name(key), item, seen) for key, item in value.items()}
    finally:
        seen.discard(identity)


def _scrub_sequence(value: Sequence[object], seen: set[int]) -> object:
    """Return a sequence with every element scrubbed.

    Args:
        value: The sequence to scrub.
        seen: The containers already on the current path.

    Returns:
        The scrubbed list, or the redaction marker for a vector or a cycle.

    """
    if _is_vector(value):
        return REDACTED
    identity = id(value)
    if identity in seen:
        return REDACTED
    seen.add(identity)
    try:
        return [_scrub("", item, seen) for item in value]
    finally:
        seen.discard(identity)


def _key_name(key: object) -> str:
    """Return a mapping key as a string without calling a hostile ``__str__``.

    Args:
        key: The mapping key.

    Returns:
        The key itself when it is a string, otherwise its type name.

    """
    return key if isinstance(key, str) else type(key).__name__


def _is_vector(value: Sequence[object]) -> bool:
    """Report whether a sequence carries the face-embedding shape (§6.5).

    Args:
        value: The sequence to judge.

    Returns:
        True when the sequence is long enough and purely numeric.

    """
    return len(value) >= _MIN_VECTOR_LENGTH and all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
    )


def _scrub_text(text: str) -> str:
    """Return a string with every credential-shaped span masked.

    Args:
        text: The untrusted text: a caller field, an exception message or a stack.

    Returns:
        The text with a PEM block, a credential URL or a base64 vector masked
        whole, and any embedded bearer token, credential URL or DSN scrubbed.

    """
    if _is_pem(text):
        return REDACTED
    stripped = text.strip()
    if _is_credential_url(stripped) or _is_credential_mongo(stripped):
        return REDACTED
    if _is_base64_vector(text):
        return REDACTED
    scrubbed = _BEARER.sub(f"Bearer {REDACTED}", text)
    scrubbed = _URL.sub(_mask_url, scrubbed)
    return _MONGO.sub(REDACTED, scrubbed)


def _mask_url(match: re.Match[str]) -> str:
    """Return one matched URL with a credential query string masked.

    Args:
        match: One ``_URL`` match.

    Returns:
        The URL unchanged when its query is benign, otherwise its origin and path
        followed by the redaction marker.

    """
    url = match.group(0)
    parts = urlsplit(url)
    if not _has_credential_query(parts.query):
        return url
    base = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    return f"{base}{REDACTED}"


def _has_credential_query(query: str) -> bool:
    """Report whether a query string carries a credential parameter (§6.5).

    Args:
        query: The URL query string, without the leading ``?``.

    Returns:
        True when one parameter name is on the credential list.

    """
    return any(
        name.lower() in _CREDENTIAL_QUERY_NAMES
        for name, _ in parse_qsl(query, keep_blank_values=True)
    )


def _is_credential_url(text: str) -> bool:
    """Report whether the whole text is a URL with a credential query (§6.5).

    Args:
        text: The stripped text to judge.

    Returns:
        True when the text is one URL and its query carries a credential.

    """
    if "://" not in text or any(character.isspace() for character in text):
        return False
    parts = urlsplit(text)
    if parts.password is not None:
        return True
    return _has_credential_query(parts.query)


def _is_credential_mongo(text: str) -> bool:
    """Report whether the whole text is a connection string with credentials.

    Args:
        text: The stripped text to judge.

    Returns:
        True when the text is a MongoDB URI whose authority carries a user.

    """
    if not text.startswith(("mongodb://", "mongodb+srv://")):
        return False
    return "@" in urlsplit(text).netloc


def _credential_url_hash(name: str, value: object) -> str | None:
    """Return the object key hash of a masked presigned URL (§6.5).

    Args:
        name: The field name, so a name-masked value adds no hash.
        value: The value the caller supplied.

    Returns:
        The first twelve hex characters of sha256 of the URL's path, or ``None``
        when the value is not a presigned URL with a path.

    """
    if name.lower() in _SECRET_NAMES or not isinstance(value, str):
        return None
    text = value.strip()
    if not _is_credential_url(text):
        return None
    path = urlsplit(text).path
    if not path:
        return None
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:12]


def _is_pem(text: str) -> bool:
    """Report whether the text is a PEM block.

    Args:
        text: The text to judge.

    Returns:
        True when both PEM armour markers are present.

    """
    return all(marker in text for marker in _PEM_MARKERS)


def _is_base64_vector(text: str) -> bool:
    """Report whether the text is the base64 form of a face vector (§6.5).

    Args:
        text: The text to judge.

    Returns:
        True when the text decodes as base64 to at least the vector's byte size.

    """
    if len(text) < _MIN_VECTOR_BASE64_LENGTH:
        return False
    try:
        payload = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return False
    return len(payload) >= _MIN_VECTOR_BYTES


def _error_object(value: object, level: str, seen: set[int]) -> dict[str, object]:
    """Return the ``err`` field as the field dictionary defines it.

    Args:
        value: An exception or an already-serialised error mapping.
        level: The record's level, which decides whether a stack is attached.
        seen: The containers already on the current path.

    Returns:
        ``{type, code?, message, stack?}`` with the untrusted text scrubbed.

    """
    if isinstance(value, BaseException):
        error: dict[str, object] = {
            "type": type(value).__name__,
            "message": _scrub_text(_safe_text(value)),
        }
        code = getattr(value, "code", None)
        if code is not None:
            error["code"] = _scrub("code", code, seen)
        if level in _STACK_LEVELS:
            error["stack"] = _scrub_text(_safe_stack(value))
        return error
    if isinstance(value, Mapping):
        return cast("dict[str, object]", _scrub_mapping(value, seen))
    return {"type": type(value).__name__}


def _error_fallback(value: object) -> dict[str, object]:
    """Return the ``err`` object for a value the rules could not judge.

    Args:
        value: The value the caller passed as ``err``.

    Returns:
        A type name and the redaction marker, never a rendered value.

    """
    return {"type": type(value).__name__, "message": REDACTED}


def _safe_text(error: BaseException) -> str:
    """Return an exception's text, never letting a broken ``__str__`` raise.

    Args:
        error: The exception to render.

    Returns:
        The exception's message, or its type name when it cannot be rendered.

    """
    try:
        return str(error)
    except Exception:
        return type(error).__name__


def _safe_stack(error: BaseException) -> str:
    """Return an exception's formatted stack, never raising into the caller.

    Args:
        error: The exception to render.

    Returns:
        The formatted traceback, or the exception's type name.

    """
    try:
        return "".join(traceback.format_exception(error))
    except Exception:
        return type(error).__name__
