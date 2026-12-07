"""The liveness seam's verdict, and the classification of its failures.

Contract: `docs/API Contract.md` §10.3.3 (``liveness_failed`` is terminal) and
`docs/CONVENTIONS.md` §7 (the seam is injected) and §8 (a failure is classified,
never swallowed), plus ADR-0026 (a liveness verdict is a property of the
photograph, so it is never retried) and the GREEN card's binding note: the seam
is not wrapped in the retry policy, so an adapter failure costs one attempt and
no in-delivery delay.

A verdict (``passed`` true or false) is returned unchanged. An adapter that
raises instead of answering is classified through the taxonomy, so the item is
reported on the failed arm with a code rather than a verdict that was never
measured (ADR-0014).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from openpic_worker.contracts.errors import classify_exception
from openpic_worker.runtime.errors import ClassifiedError, safe_message

if TYPE_CHECKING:
    from openpic_worker.contracts.report import SelfieReportLiveness

__all__ = ["LivenessSeam", "check_liveness"]


class LivenessSeam(Protocol):
    """The injected liveness check: one verdict per selfie image."""

    async def check(self, image: bytes) -> SelfieReportLiveness:
        """Answer the liveness verdict for one image.

        Args:
            image: The decoded, stripped working copy.

        Returns:
            The measured verdict.

        """
        ...


async def check_liveness(seam: LivenessSeam, image: bytes) -> SelfieReportLiveness:
    """Run the liveness check once and answer its verdict.

    The seam is deliberately not wrapped in ``runtime.retry``: a liveness verdict
    is terminal, and re-running inference cannot improve a property of the
    photograph. A seam that raises is classified by the taxonomy, so the caller
    reports an error code instead of inventing a verdict (ADR-0026).

    Args:
        seam: The injected liveness check.
        image: The decoded, stripped working copy.

    Returns:
        The verdict the seam answered.

    Raises:
        ClassifiedError: When the seam raises; the code is the taxonomy's and the
            flag is the code's own default.

    """
    try:
        return await seam.check(image)
    except Exception as failure:
        code = classify_exception(failure)
        raise ClassifiedError(
            code, safe_message(failure), retryable=code.retryable is True
        ) from failure
