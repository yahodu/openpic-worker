"""The factory for the derivative-complete body (contract §10.3.2).

The write model is shape-exact, so a generated body carries a validated asset id
and content hash and no storage key.
"""

from __future__ import annotations

from openpic_worker.contracts.derivative import DerivativeCompleteRequest
from polyfactory.factories.pydantic_factory import ModelFactory

from ._common import DEFAULT_SEED, build, object_id, provide, sha256


class DerivativeCompleteRequestFactory(ModelFactory[DerivativeCompleteRequest]):
    """A generated derivative-complete body; every field is a §10.3.2 value."""

    __model__ = DerivativeCompleteRequest


provide(
    DerivativeCompleteRequestFactory,
    asset_id=object_id,
    content_hash=sha256,
)


def build_derivative_complete_request(
    *, seed: int = DEFAULT_SEED, **overrides: object
) -> DerivativeCompleteRequest:
    """Build a validated ``DerivativeCompleteRequest``, mirroring contract §10.3.2.

    Args:
        seed: The generation seed; the same seed yields the same body.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated body.

    """
    return build(DerivativeCompleteRequestFactory, seed=seed, **overrides)
