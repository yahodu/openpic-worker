"""Shared providers and the build primitive every contract factory uses.

Contract: `docs/CONVENTIONS.md` §4 — every fixture is built through a
``build_x(overrides)`` factory backed by a ``polyfactory.ModelFactory``, and the
wrapper re-validates the generated mapping so a fixture can never drift from its
schema. §3 puts randomness in an injected ``Random`` and time in an injected
clock: every value below is drawn from the factory's seeded stream, and an
instant comes from the fixed fixture constant, never from the wall clock. The
static guard in ``tests/unit/test_no_handwritten_fixtures.py`` measures that.
"""

from __future__ import annotations

import hashlib
import struct
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from polyfactory import Use
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from polyfactory.factories.pydantic_factory import ModelFactory

#: The seed every wrapper uses when the caller states none; the value is arbitrary.
DEFAULT_SEED = 0

#: The embedding width of the active space (schema §17.2, ``dimensions: 512``).
EMBEDDING_DIMENSIONS = 512

#: The injected instant every generated timestamp starts from; microsecond zero
#: so it survives the contract's millisecond serialisation unchanged.
FIXTURE_INSTANT = datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

_HEX_DIGITS = "0123456789abcdef"
_SECONDS_PER_DAY = 86_400
_TWO_TO_32 = 2**32


def object_id[ModelT: BaseModel](factory: type[ModelFactory[ModelT]]) -> str:
    """Return a synthetic ObjectId in the 24 lowercase hex of contract §10.4.

    Args:
        factory: The factory whose seeded stream supplies the digits.

    Returns:
        The identifier.

    """
    return "".join(factory.__random__.choices(_HEX_DIGITS, k=24))


def sha256[ModelT: BaseModel](factory: type[ModelFactory[ModelT]]) -> str:
    """Return a synthetic SHA-256 digest in 64 lowercase hex (schema §16.1).

    Args:
        factory: The factory whose seeded stream supplies the digits.

    Returns:
        The digest.

    """
    return "".join(factory.__random__.choices(_HEX_DIGITS, k=64))


def space_key[ModelT: BaseModel](factory: type[ModelFactory[ModelT]]) -> str:
    """Return a synthetic embedding-space key, a lowercase snake token (schema §17.2).

    Args:
        factory: The factory whose seeded stream supplies the suffix.

    Returns:
        The key, shaped ``space_<12 hex>``.

    """
    return "space_" + "".join(factory.__random__.choices(_HEX_DIGITS, k=12))


def instant[ModelT: BaseModel](factory: type[ModelFactory[ModelT]]) -> datetime:
    """Return a UTC instant inside the fixture day, drawn from the seeded stream.

    Args:
        factory: The factory whose seeded stream picks the offset.

    Returns:
        The aware UTC instant.

    """
    return FIXTURE_INSTANT + timedelta(seconds=factory.__random__.randrange(_SECONDS_PER_DAY))


def absent[ModelT: BaseModel](_factory: type[ModelFactory[ModelT]]) -> None:
    """Return ``None`` for an optional field a fixture leaves empty.

    Args:
        _factory: Unused; the signature matches every other provider.

    Returns:
        ``None``.

    """
    return None


def provide[ModelT: BaseModel](
    factory: type[ModelFactory[ModelT]],
    **providers: Callable[..., object],
) -> None:
    """Install one generated value per named field on a factory class.

    Args:
        factory: The factory class to extend; a provider's name is the model field.
        **providers: One provider per field, called with the factory class so it
            can draw from that factory's seeded stream.

    """
    for name, provider in providers.items():
        setattr(factory, name, Use(provider, factory))


def build[ModelT: BaseModel](
    factory: type[ModelFactory[ModelT]], *, seed: int, **overrides: object
) -> ModelT:
    """Generate one model and re-validate its mapping, so drift is impossible.

    Args:
        factory: The factory to generate with.
        seed: The generation seed; the same seed yields the same model.
        **overrides: Model field names that replace the generated value.

    Returns:
        The validated model instance.

    Raises:
        TypeError: When an override names neither a model field nor a
            relationship the calling builder consumed.

    """
    model = factory.__model__
    unknown = sorted(name for name in overrides if name not in model.model_fields)
    if unknown:
        message = (
            f"{model.__name__} has no field {unknown[0]!r}: a relationship kwarg belongs to the "
            "builder that knows it, and a typo must not be dropped"
        )
        raise TypeError(message)
    factory.seed_random(seed)
    generated = factory.build()
    return model.model_validate({**generated.model_dump(by_alias=False), **overrides})


def build_embedding(
    *, dimensions: int = EMBEDDING_DIMENSIONS, seed: int = DEFAULT_SEED
) -> tuple[float, ...]:
    """Return a seeded synthetic embedding of exactly ``dimensions`` values.

    Every value is rounded through ``struct`` so its float32 round-trip is exact,
    which is what the stored vector carries (schema §17.2). The values are
    synthetic and carry no biometric meaning.

    Args:
        dimensions: How many values to generate.
        seed: The generation seed.

    Returns:
        The vector, one float32-exact value per dimension.

    """
    return tuple(_synthetic_value(seed, index) for index in range(dimensions))


def _synthetic_value(seed: int, index: int) -> float:
    """Return one seeded synthetic value in ``[-1, 1)``, exact in float32.

    A digest keeps the value deterministic for the seed without drawing from a
    process-wide generator, and the 32-bit fraction is rounded through ``struct``
    so storing it as float32 cannot change it.

    Args:
        seed: The generation seed.
        index: The value's position in the vector.

    Returns:
        The value.

    """
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    value = 2.0 * int.from_bytes(digest[:4], "little") / _TWO_TO_32 - 1.0
    return struct.unpack("<f", struct.pack("<f", value))[0]


def build_embedding_bytes(
    *, dimensions: int = EMBEDDING_DIMENSIONS, seed: int = DEFAULT_SEED
) -> bytes:
    """Return the BinData-shaped payload of a synthetic embedding.

    It carries one little-endian float32 per dimension (schema §17.2).

    Args:
        dimensions: How many values the payload carries.
        seed: The generation seed.

    Returns:
        The raw payload, four bytes per dimension.

    """
    return struct.pack(f"<{dimensions}f", *build_embedding(dimensions=dimensions, seed=seed))
