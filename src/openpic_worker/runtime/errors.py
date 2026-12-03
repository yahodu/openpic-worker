"""The one door from a caught exception to a taxonomy code.

Contract: `docs/CONVENTIONS.md` §8 — no bare ``except``; catch the narrowest type
and map it into the error taxonomy (§8.1), and an unexpected exception is logged
``error`` with ``err`` and converted to a retryable ``internal_error`` verdict,
never swallowed — and §5, which requires a public exception to state the stable
``code`` the server branches on.

``to_taxonomy`` is total: a ``ClassifiedError`` keeps its own code, a failure the
taxonomy already names maps silently, and anything else becomes
``internal_error`` with exactly one ``error`` line that keeps the original on the
record. It never renders a hostile ``__str__`` into a raise, so a library
exception with a broken field cannot break the mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.errors import ErrorCode, classify_exception

if TYPE_CHECKING:
    from openpic_worker.logging.port import Logger

__all__ = ["ClassifiedError", "safe_message", "to_taxonomy"]


class ClassifiedError(Exception):
    """An adapter's own failure, carrying the taxonomy code the caller branches on."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        """Bind the code and the operator-facing message.

        Args:
            code: The taxonomy code the failure was classified with.
            message: The operator-facing message; never a credential.

        """
        super().__init__(message)
        self.code = code


def safe_message(failure: BaseException) -> str:
    """Return a failure's message without letting a broken ``__str__`` raise.

    Determinism contract: none — it renders the failure it is given. It has no
    cancellation behaviour: it never awaits.

    Args:
        failure: The failure to render.

    Returns:
        The failure's message, or its type name when it cannot be rendered.

    """
    try:
        return str(failure)
    except Exception:
        # Totality: a hostile renderer must not break the mapping or the raise.
        return type(failure).__name__


def to_taxonomy(failure: BaseException, *, logger: Logger) -> ErrorCode:
    """Map a caught failure into exactly one taxonomy code.

    Determinism contract: none — it depends only on the failure's type and its
    own code attribute, and an unmapped failure emits one ``error`` line. It has
    no cancellation behaviour: it never awaits, so ``CancelledError`` is simply
    the caller's to re-raise.

    Args:
        failure: The exception a stage caught.
        logger: The port the unmapped failure is reported through.

    Returns:
        The failure's own code for a ``ClassifiedError``, the named code for a
        timeout or an exhausted memory, and ``internal_error`` otherwise — the
        last logged at ``error`` with its type, code and message on ``err``.

    """
    if isinstance(failure, ClassifiedError):
        return failure.code
    code = classify_exception(failure)
    if code is not ErrorCode.internal_error:
        return code
    logger.error(
        "runtime.unmapped_exception",
        err={
            "type": type(failure).__name__,
            "code": code.value,
            "message": safe_message(failure),
        },
    )
    return code
