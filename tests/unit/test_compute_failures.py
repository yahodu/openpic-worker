"""A provider failure is classified once, and its vendor code goes no further.

Contract: `docs/CONVENTIONS.md` §8 ("catch the narrowest type and map it into the
error taxonomy (§8.1)"), §8.1 (the twelve codes and their retryable flags) and
`docs/adr/ADR-0021` (the compute swap conformance suite and the Vast.ai adapter)
(the classification decision). `docs/adr/ADR-0013` is the precedent: an adapter
states its own classification, and the report boundary is still the contract's
closed table.

The property is a *translation*: whatever the provider SDK raises — an offer that
vanished, a rate limit, a token the operator has not provisioned yet — becomes one
value the worker already knows how to retry, and the vendor's own error code never
reaches a domain field, a log line or a report. A second provider must not be able
to introduce a twelfth reportable code by raising a new exception.

This module does not exist yet: it is the specification the implementation is
written against (conventions §2, RED).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from fakes.clock import RecordingClock
from fixtures.determinism import seeded_random
from fixtures.inference_contract import memory_logger
from fixtures.log_records import records_for
from openpic_worker.compute.failures import (
    PROVIDER_UNAVAILABLE,
    ProviderUnavailable,
    classify_provider_failure,
)
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.runtime.errors import ClassifiedError, to_taxonomy
from openpic_worker.runtime.retry import RetryPolicy, retry

if TYPE_CHECKING:
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The provider whose failure is classified.
PROVIDER = "vastai"

#: A vendor-side error code and message, as a provider SDK would carry them.
VENDOR_CODE = "no_such_offer"
VENDOR_MESSAGE = "offer 6995713 is no longer available"

#: The virtual instant the retry budget starts from.
START = datetime(2026, 12, 4, tzinfo=UTC)

#: The event an *unclassified* failure is logged on; a classified one emits none.
UNMAPPED_EVENT = "runtime.unmapped_exception"


class _VendorError(Exception):
    """A provider SDK failure, carrying the vendor's own code in an attribute.

    The code lives in an attribute and never in the message, so a spec can tell
    "the classification dropped the code" apart from "the SDK never wrote one".
    """

    def __init__(self, code: str, message: str) -> None:
        """Bind the vendor code and the vendor message.

        Args:
            code: The provider's own error code.
            message: The provider's own sentence.

        """
        super().__init__(message)
        self.code = code


def _failure() -> _VendorError:
    """Return the vendor failure every row in this module classifies.

    Returns:
        The provider-side exception.

    """
    return _VendorError(VENDOR_CODE, VENDOR_MESSAGE)


class TestAProviderFailureIsClassified:
    """U4 — one shared vocabulary for "the provider could not run this now".

    The scheduler branches on two facts only: which taxonomy code the failure maps
    to, and whether another attempt may succeed. Both are the classification's
    answer, so no caller reads a vendor code.
    """

    def test_the_failure_is_classified_as_provider_unavailable(self) -> None:
        """The classification names the cause, not the vendor that reported it."""
        classified = classify_provider_failure(PROVIDER, _failure())

        assert isinstance(classified, ProviderUnavailable)
        assert classified.kind == PROVIDER_UNAVAILABLE == "provider_unavailable"

    def test_the_classification_is_retryable(self) -> None:
        """A provider that was briefly unreachable earns another attempt."""
        classified = classify_provider_failure(PROVIDER, _failure())

        assert isinstance(classified, ClassifiedError), (
            "the classification must carry the taxonomy, so to_taxonomy trusts it"
        )
        assert classified.retryable is True

    def test_the_classification_carries_the_internal_error_code(self) -> None:
        """The report boundary keeps its closed table: the code stays internal_error."""
        classified = classify_provider_failure(PROVIDER, _failure())

        assert classified.code is ErrorCode.internal_error, (
            "a provider failure crosses the report boundary as the taxonomy's "
            f"unclassified code, got {classified.code!r}"
        )
        assert classified.code.retryable is True

    def test_the_vendor_code_never_reaches_the_classification(self) -> None:
        """Neither the vendor's code nor its sentence is carried into the domain."""
        classified = classify_provider_failure(PROVIDER, _failure())

        rendered = f"{classified!s} {classified!r}"

        assert VENDOR_CODE not in rendered, (
            f"the vendor code must not survive classification, got {rendered!r}"
        )
        assert VENDOR_MESSAGE not in rendered, (
            f"the vendor message must not be carried verbatim, got {rendered!r}"
        )

    def test_the_classification_names_the_provider_by_its_vocabulary_value(self) -> None:
        """The operator still learns which runtime was unavailable."""
        classified = classify_provider_failure(PROVIDER, _failure())

        assert PROVIDER in str(classified), (
            f"the classification must name the runtime it is about, got {str(classified)!r}"
        )


class TestTheClassificationReachesTheSharedTaxonomy:
    """U4 — the retry budget and the report see the taxonomy, never the provider.

    ``to_taxonomy`` is the one door from a caught exception to a code. A
    classification that reached it as an unknown exception would be logged as
    ``runtime.unmapped_exception`` and lose its retryable flag; both are asserted
    here because either one silently changes the delivery outcome.
    """

    @pytest.fixture()
    def logger(self) -> Logger:
        """Return a logger over a recording sink.

        Returns:
            The logger the classification is measured through.

        """
        logger, _sink = memory_logger()
        return logger

    def test_the_taxonomy_keeps_the_code_without_an_unmapped_line(self) -> None:
        """A classified failure needs no unmapped-exception line."""
        logger, sink = memory_logger()
        classified = classify_provider_failure(PROVIDER, _failure())

        code = to_taxonomy(classified, logger=logger)

        assert code is ErrorCode.internal_error
        assert records_for(sink, UNMAPPED_EVENT) == [], (
            "a classified failure must not be reported as unmapped, got "
            f"{[record.event for record in records_for(sink, UNMAPPED_EVENT)]}"
        )

    async def test_an_unavailable_provider_is_retried_within_the_budget(
        self, logger: Logger
    ) -> None:
        """The budget is spent on a provider outage, and the last attempt is terminal."""
        attempts: list[int] = []

        async def operation() -> str:
            """Fail with the classified provider failure, counting the attempt.

            Returns:
                Nothing: the operation never succeeds in this row.

            Raises:
                ProviderUnavailable: Always, as the adapter would raise it.

            """
            attempts.append(1)
            raise classify_provider_failure(PROVIDER, _failure())

        with pytest.raises(ClassifiedError) as raised:
            await retry(
                operation,
                RetryPolicy(max_attempts=3, base_delay_ms=10),
                clock=RecordingClock(START),
                rng=seeded_random(7),
                logger=logger,
            )

        assert len(attempts) == 3, (
            "a retryable provider failure must spend the whole budget, got "
            f"{len(attempts)} attempts"
        )
        assert raised.value.retryable is True, (
            "the escaped failure must stay retryable so the scheduler can re-queue it"
        )
        assert raised.value.code is ErrorCode.internal_error


class TestTheTaxonomyIsNotExtended:
    """U4 — the closed table stays closed: a new provider mints no code.

    `docs/API Contract.md` §10.3.3 is the control plane's table, and the webapp
    branches on `error.retryable` rather than on a code list it cannot know. A
    provider-specific code would therefore be an unread value at best and a
    cross-repository contract change at worst (ADR-0013, ADR-0021).
    """

    def test_no_provider_code_appears_in_the_taxonomy(self) -> None:
        """``provider_unavailable`` is a compute vocabulary value, not a report code."""
        codes = {code.value for code in ErrorCode}

        assert PROVIDER_UNAVAILABLE not in codes, (
            "the report boundary's code table is the control plane's; a provider "
            f"failure maps into it instead of extending it, got {sorted(codes)}"
        )

    def test_the_table_holds_the_documented_twelve_codes(self) -> None:
        """The taxonomy is the twelve §8.1 codes, and nothing grew beside them."""
        assert len(ErrorCode) == 12, (
            f"conventions §8.1 names twelve codes, got {sorted(code.value for code in ErrorCode)}"
        )
