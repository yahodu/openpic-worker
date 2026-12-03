"""The body signer: one HMAC over the exact bytes, and the four headers (§0.3).

Contract: `docs/API Contract.md` §0.3 (the `internal` auth — `Authorization:
Bearer <INTERNAL_API_SECRET>`, `X-Signature: sha256=<hex>` computed over the raw
body, and `X-Timestamp` as epoch seconds within ±300 s) and §0.12
(`Content-Type: application/json; charset=utf-8` on a body), and
`docs/CONVENTIONS.md` §6.5 (a credential or a signature never reaches a log line).

The MAC covers the body only. The shipped control plane recomputes
`createHmac("sha256", secret).update(body)` and checks `X-Timestamp` separately
(`openpic-webapp` `server/auth/internal-hmac.ts`), so folding the timestamp into
the MAC would make every call a `401 invalid_signature`.

`sign_body` is a pure function, pinned by a fixed vector, so any future
machine-to-machine route reuses the one spelling. The server compares its
recomputation in constant time, so this side must never send a signature it did
not compute over the exact bytes it sends: `canonical_body` is that single
serialiser, and the client signs and sends its one output.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import TYPE_CHECKING

from pydantic import SecretStr

if TYPE_CHECKING:
    from pydantic import BaseModel

__all__ = ["SIGNATURE_WINDOW_SECONDS", "build_headers", "canonical_body", "sign_body"]

#: The ±300 s replay window the control plane measures `X-Timestamp` against
#: (contract §0.3). The client takes its instant from the injected clock.
SIGNATURE_WINDOW_SECONDS = 300

_ALGORITHM = "sha256"
_CONTENT_TYPE = "application/json; charset=utf-8"


def _plain(secret: SecretStr | str) -> str:
    """Return a credential's text, whether it arrives wrapped or plain.

    Args:
        secret: The shared secret, as a `SecretStr` or an unwrapped string.

    Returns:
        The secret's text; only the HMAC key and the bearer header consume it.

    """
    return secret.get_secret_value() if isinstance(secret, SecretStr) else secret


def sign_body(secret: SecretStr | str, body: bytes) -> str:
    """Return `sha256=<64 lowercase hex>`: the HMAC of the exact body bytes.

    Args:
        secret: The shared secret (`INTERNAL_API_SECRET`).
        body: The exact bytes the client will send.

    Returns:
        The header value the verifier's `sha256=[0-9a-f]{64}` pattern accepts.

    """
    digest = hmac.new(_plain(secret).encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"{_ALGORITHM}={digest}"


def canonical_body(model: BaseModel) -> bytes:
    """Return the one serialisation the client both signs and sends.

    Compact separators, the model's wire (camelCase) names and UTF-8 bytes; a
    non-finite float is refused because `NaN` and `Infinity` are not JSON and the
    server's parser rejects them.

    Args:
        model: A validated contract model.

    Returns:
        The request body, as the exact bytes that go on the wire.

    Raises:
        ValueError: When the model holds a non-finite number.

    """
    return json.dumps(
        model.model_dump(mode="json", by_alias=True),
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def build_headers(*, secret: SecretStr | str, body: bytes, timestamp: int) -> dict[str, str]:
    """Return exactly the four headers one signed call carries (contract §0.3).

    Args:
        secret: The shared secret; only the bearer header carries its text.
        body: The exact bytes that will be sent, so the MAC is over them.
        timestamp: The injected clock's instant, as epoch seconds.

    Returns:
        The bearer, the signature, the stamp and the content type, nothing else.

    """
    return {
        "Authorization": f"Bearer {_plain(secret)}",
        "X-Signature": sign_body(secret, body),
        "X-Timestamp": str(timestamp),
        "Content-Type": _CONTENT_TYPE,
    }
