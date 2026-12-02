"""Factories for the report body, its item union and the 200 response (contract §10.3.2).

A generated item always carries the outcome the schema can validate: ``done``
with no error object. An item built from an envelope reuses the envelope's id, so
a report and the message it answers never disagree about which work item they mean.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.report import (
    EventImageReportItem,
    RejectedItem,
    ReportError,
    ReportOutcome,
    ReportRequest,
    ReportResponse,
    SelfieReportItem,
    SelfieReportLiveness,
    SelfieReportQuality,
)
from polyfactory.factories.pydantic_factory import ModelFactory

from ._common import DEFAULT_SEED, absent, build, object_id, provide

if TYPE_CHECKING:
    from openpic_worker.contracts.envelope import QueueEnvelope


class ReportErrorFactory(ModelFactory[ReportError]):
    """A generated report error; the code is always one the route accepts."""

    __model__ = ReportError


class SelfieReportQualityFactory(ModelFactory[SelfieReportQuality]):
    """A generated selfie quality verdict; an integer count and a boolean."""

    __model__ = SelfieReportQuality


class SelfieReportLivenessFactory(ModelFactory[SelfieReportLiveness]):
    """A generated selfie liveness verdict; a boolean and a score."""

    __model__ = SelfieReportLiveness


class EventImageReportItemFactory(ModelFactory[EventImageReportItem]):
    """A generated bulk-image report item, the §10.3.2 ``event_image`` arm."""

    __model__ = EventImageReportItem


class SelfieReportItemFactory(ModelFactory[SelfieReportItem]):
    """A generated selfie report item, the §10.3.2 ``selfie`` arm."""

    __model__ = SelfieReportItem


class ReportRequestFactory(ModelFactory[ReportRequest]):
    """A generated report body, capped at the route's 100 items."""

    __model__ = ReportRequest


class RejectedItemFactory(ModelFactory[RejectedItem]):
    """A generated entry of the response's ``rejected`` array."""

    __model__ = RejectedItem


class ReportResponseFactory(ModelFactory[ReportResponse]):
    """A generated report response; the shipped route's lenient 200 body."""

    __model__ = ReportResponse


def _reportable_code(factory: type[ModelFactory[ReportError]]) -> ErrorCode:
    """Return a code the report boundary accepts, drawn from the seeded stream.

    Args:
        factory: The factory whose seeded stream picks the code.

    Returns:
        One of the nine reportable §8.1 codes.

    """
    return factory.__random__.choice([code for code in ErrorCode if code.is_reportable])


def _done(_factory: type[ModelFactory[EventImageReportItem]]) -> ReportOutcome:
    """Return ``done``, the only outcome a generated item can carry without an error.

    Args:
        _factory: Unused; the signature matches every other provider.

    Returns:
        ``done``.

    """
    return ReportOutcome.done


def _no_rejections(_factory: type[ModelFactory[ReportResponse]]) -> tuple[RejectedItem, ...]:
    """Return no rejected entries: a rejected row is a server-side condition.

    Args:
        _factory: Unused; the signature matches every other provider.

    Returns:
        The empty tuple.

    """
    return ()


def _one_selfie_item(factory: type[ModelFactory[ReportRequest]]) -> tuple[SelfieReportItem, ...]:
    """Return a one-item batch drawn from the seeded stream.

    Args:
        factory: The factory whose seeded stream picks the item's values.

    Returns:
        A tuple holding one validated selfie report item.

    """
    return (build_selfie_report_item(seed=factory.__random__.randrange(1 << 30)),)


provide(
    ReportErrorFactory,
    code=_reportable_code,
)
provide(
    EventImageReportItemFactory,
    id=object_id,
    outcome=_done,
    error=absent,
)
provide(
    SelfieReportItemFactory,
    id=object_id,
    outcome=_done,
    error=absent,
    match_run_started_at=absent,
)
provide(
    ReportRequestFactory,
    items=_one_selfie_item,
)
provide(
    RejectedItemFactory,
    id=object_id,
)
provide(
    ReportResponseFactory,
    rejected=_no_rejections,
)


def build_report_error(*, seed: int = DEFAULT_SEED, **overrides: object) -> ReportError:
    """Build a validated ``ReportError``, mirroring contract §10.3.3.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated error object.

    """
    return build(ReportErrorFactory, seed=seed, **overrides)


def build_selfie_report_quality(
    *, seed: int = DEFAULT_SEED, **overrides: object
) -> SelfieReportQuality:
    """Build a validated ``SelfieReportQuality``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated verdict.

    """
    return build(SelfieReportQualityFactory, seed=seed, **overrides)


def build_selfie_report_liveness(
    *, seed: int = DEFAULT_SEED, **overrides: object
) -> SelfieReportLiveness:
    """Build a validated ``SelfieReportLiveness``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated verdict.

    """
    return build(SelfieReportLivenessFactory, seed=seed, **overrides)


def build_event_image_report_item(
    *,
    seed: int = DEFAULT_SEED,
    envelope: QueueEnvelope | None = None,
    **overrides: object,
) -> EventImageReportItem:
    """Build a validated ``EventImageReportItem``, mirroring contract §10.3.2.

    An envelope given here supplies the work-item id the report answers.

    Args:
        seed: The generation seed.
        envelope: The message the report answers, if the caller has one.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated report item.

    """
    if envelope is not None:
        overrides.setdefault("id", envelope.id)
    return build(EventImageReportItemFactory, seed=seed, **overrides)


def build_selfie_report_item(
    *,
    seed: int = DEFAULT_SEED,
    envelope: QueueEnvelope | None = None,
    **overrides: object,
) -> SelfieReportItem:
    """Build a validated ``SelfieReportItem``, mirroring contract §10.3.2.

    An envelope given here supplies the work-item id the report answers.

    Args:
        seed: The generation seed.
        envelope: The message the report answers, if the caller has one.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated report item.

    """
    if envelope is not None:
        overrides.setdefault("id", envelope.id)
    return build(SelfieReportItemFactory, seed=seed, **overrides)


def build_report_request(*, seed: int = DEFAULT_SEED, **overrides: object) -> ReportRequest:
    """Build a validated ``ReportRequest``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated report body.

    """
    return build(ReportRequestFactory, seed=seed, **overrides)


def build_rejected_item(*, seed: int = DEFAULT_SEED, **overrides: object) -> RejectedItem:
    """Build a validated ``RejectedItem``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated entry.

    """
    return build(RejectedItemFactory, seed=seed, **overrides)


def build_report_response(*, seed: int = DEFAULT_SEED, **overrides: object) -> ReportResponse:
    """Build a validated ``ReportResponse``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated response.

    """
    return build(ReportResponseFactory, seed=seed, **overrides)
