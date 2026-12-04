"""Classify a provider SDK failure once, and drop the vendor's own code.

Contract: `docs/CONVENTIONS.md` §8 (catch the narrowest type and map it into the
error taxonomy), §8.1 (the eleven codes and their retryable flags) and
`docs/adr/ADR-0021` (item 4: a provider failure is ``provider_unavailable``,
retryable, and still ``internal_error``). `docs/adr/ADR-0013` is the precedent: an
adapter states its own classification, and the report boundary stays closed.

A vendor's code, sentence and type never leave this module. The scheduler branches
on the taxonomy code and the retryable flag only, so a second provider cannot mint
a twelfth reportable code by raising a new exception.
"""

from __future__ import annotations

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.runtime.errors import ClassifiedError

__all__ = ["PROVIDER_UNAVAILABLE", "ProviderUnavailable", "classify_provider_failure"]

#: The compute vocabulary value: the provider could not run this work now.
PROVIDER_UNAVAILABLE = "provider_unavailable"


class ProviderUnavailableError(ClassifiedError):
    """A provider outage, named by the runtime and retryable by the scheduler."""

    kind = PROVIDER_UNAVAILABLE

    def __init__(self, provider: str) -> None:
        """Bind the runtime that was unavailable.

        Args:
            provider: The runtime's vocabulary value, never a credential.

        """
        super().__init__(
            ErrorCode.internal_error,
            f"compute provider {provider!r} is unavailable",
            retryable=True,
        )


#: The public name the compute contract exports (ADR-0021). The concrete class
#: carries the repository's ``Error`` suffix (pep8-naming N818); the alias is the
#: vocabulary name the specs import.
ProviderUnavailable = ProviderUnavailableError


def classify_provider_failure(provider: str, _failure: BaseException) -> ProviderUnavailable:
    """Translate a provider SDK failure into the one shared classification.

    The vendor failure is deliberately not read: its code, message and type must
    not reach a domain field, a log line or a report (§8, ADR-0021).

    Args:
        provider: The runtime whose failure is classified.
        _failure: The provider's exception, dropped by design.

    Returns:
        The retryable ``provider_unavailable`` classification.

    """
    return ProviderUnavailableError(provider)
