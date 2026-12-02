"""U1-U3 — the identifier and time types every boundary is built from.

Contract: `docs/API Contract.md` §10.4 (the envelope's ids), `docs/CONVENTIONS.md`
§4 (identifiers and time are validated types, not ``str``), schema §16.1 (a
SHA-256 content hash) and §17.2 (an embedding space key).

The field-level check — that a model states ``ObjectIdHex`` rather than ``str``
and that the refusal names the field — lives beside the models that use the
types: ``tests/unit/test_contracts_envelope.py`` for ``id``/``spaceKey`` and
``tests/unit/test_contracts_internal_routes.py`` for ``contentHash``.

The types do not exist yet: this module is the specification the implementation
is written against.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import override

import pytest
from contracts_fixtures import ASSET_ID, CONTENT_HASH, TENANT_ID
from openpic_worker.contracts.ids import ObjectIdHex, Sha256Hex, SpaceKey, UtcDateTime
from pydantic import TypeAdapter, ValidationError

pytestmark = pytest.mark.unit

#: One adapter per annotated type: the public way to validate a bare value
#: without inventing a model that has no boundary.
OBJECT_ID_ADAPTER = TypeAdapter(ObjectIdHex)
SHA256_ADAPTER = TypeAdapter(Sha256Hex)
SPACE_KEY_ADAPTER = TypeAdapter(SpaceKey)
UTC_DATETIME_ADAPTER = TypeAdapter(UtcDateTime)

#: A class that wraps a valid hex string, the shape a Mongo driver hands back.
#: ``ObjectId`` itself is not a dependency of this repository, so the probe is a
#: local stand-in with the same observable behaviour: it is not a ``str``.


class OidWrapper:
    """A non-string stand-in for a Mongo ``ObjectId`` wrapper."""

    def __init__(self, value: str) -> None:
        """Hold the hex text the wrapper would render.

        Args:
            value: The 24-hex text ``str(wrapper)`` returns.

        """
        self._value = value

    @override
    def __str__(self) -> str:
        """Return the hex text the driver would render.

        Returns:
            The wrapped hex string.

        """
        return self._value


class TestObjectIdHex:
    """U1 — an ObjectId is exactly 24 lowercase hex characters."""

    @pytest.mark.parametrize(
        "value",
        [TENANT_ID, ASSET_ID, "0123456789abcdef01234567", "f" * 24],
        ids=["tenant", "asset", "ascending", "all-f"],
    )
    def test_accepts_exactly_twenty_four_lowercase_hex_characters(self, value: str) -> None:
        """A 24-character lowercase hex string is the only accepted spelling."""
        assert OBJECT_ID_ADAPTER.validate_python(value) == value

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("0123456789ABCDEF01234567", id="uppercase"),
            pytest.param("6702f200000000000000000", id="23-characters"),
            pytest.param("6702f20000000000000000011", id="25-characters"),
            pytest.param("d1f8f1f4-0c4e-4a2e-9a3f-8c9f7b2a1b11", id="uuid"),
            pytest.param("6702f20000000000000000zz", id="non-hex"),
            pytest.param("", id="empty"),
            pytest.param(" 6702f200000000000000000", id="leading-space"),
        ],
    )
    def test_refuses_a_string_of_the_wrong_shape(self, value: str) -> None:
        """A drifted id is refused, and the refusal states the shape it wanted."""
        with pytest.raises(ValidationError, match="24 lowercase hex"):
            OBJECT_ID_ADAPTER.validate_python(value)

    def test_refuses_a_mongo_oid_wrapper_instead_of_its_hex_string(self) -> None:
        """A driver wrapper is coerced implicitly by nobody: the boundary takes the hex text."""
        wrapper = OidWrapper(TENANT_ID)

        with pytest.raises(ValidationError):
            OBJECT_ID_ADAPTER.validate_python(wrapper)


class TestSha256Hex:
    """U2 — a content hash is exactly 64 lowercase hex characters."""

    @pytest.mark.parametrize(
        "value",
        [CONTENT_HASH, "0" * 64, "f" * 64],
        ids=["fixture", "all-zero", "all-f"],
    )
    def test_accepts_exactly_sixty_four_lowercase_hex_characters(self, value: str) -> None:
        """A 64-character lowercase hex string is the only accepted spelling."""
        assert SHA256_ADAPTER.validate_python(value) == value

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(CONTENT_HASH.upper(), id="uppercase"),
            pytest.param(CONTENT_HASH[:63], id="63-characters"),
            pytest.param(f"{CONTENT_HASH}a", id="65-characters"),
            pytest.param("g" * 64, id="non-hex"),
            pytest.param("", id="empty"),
        ],
    )
    def test_refuses_a_string_of_the_wrong_shape(self, value: str) -> None:
        """A truncated or padded digest is refused, and the refusal states the width."""
        with pytest.raises(ValidationError, match="64 lowercase hex"):
            SHA256_ADAPTER.validate_python(value)


class TestSpaceKey:
    """U2 — an embedding space key is a lowercase snake token with a maximum."""

    @pytest.mark.parametrize(
        "value",
        ["arcface_r100_512", "a", "space_" + "a" * 58],
        ids=["documented", "single-character", "at-the-maximum"],
    )
    def test_accepts_a_lowercase_snake_token(self, value: str) -> None:
        """A space key is a path segment and an index-name fragment, so it stays a token."""
        assert SPACE_KEY_ADAPTER.validate_python(value) == value

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("", id="empty"),
            pytest.param("Arcface_r100_512", id="uppercase"),
            pytest.param("arcface-r100-512", id="hyphens"),
            pytest.param("_arcface", id="leading-underscore"),
            pytest.param("arcface_", id="trailing-underscore"),
            pytest.param("arcface r100", id="space"),
            pytest.param("9arcface", id="leading-digit"),
            pytest.param("space_" + "a" * 59, id="over-the-maximum"),
        ],
    )
    def test_refuses_a_value_that_is_not_a_snake_token(self, value: str) -> None:
        """A key that could escape its path segment is refused at the boundary."""
        with pytest.raises(ValidationError, match="lowercase snake"):
            SPACE_KEY_ADAPTER.validate_python(value)


class TestUtcDateTime:
    """U3 — a contract instant is timezone-aware UTC and serialises with ``Z``."""

    def test_accepts_an_aware_utc_datetime(self) -> None:
        """A ``datetime`` already in UTC passes through unchanged."""
        moment = datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

        assert UTC_DATETIME_ADAPTER.validate_python(moment) == moment

    def test_refuses_a_naive_datetime(self) -> None:
        """Without an offset an instant is a guess, and the contract does not guess."""
        naive = datetime(2026, 9, 25, 9, 12, tzinfo=UTC).replace(tzinfo=None)

        with pytest.raises(ValidationError, match="UTC"):
            UTC_DATETIME_ADAPTER.validate_python(naive)

    def test_refuses_a_non_utc_offset(self) -> None:
        """An offset instant is refused rather than silently converted."""
        ist = timezone(timedelta(hours=5, minutes=30))

        with pytest.raises(ValidationError, match="UTC"):
            UTC_DATETIME_ADAPTER.validate_python(datetime(2026, 9, 25, 9, 12, tzinfo=ist))

    def test_accepts_the_contract_rfc_3339_spelling(self) -> None:
        """The control plane's ``...000Z`` spelling parses to the same instant."""
        moment = UTC_DATETIME_ADAPTER.validate_python("2026-09-25T09:12:00.000Z")

        assert moment == datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("2026-09-25T09:12:00", id="naive-string"),
            pytest.param("2026-09-25T09:12:00+05:30", id="offset-string"),
        ],
    )
    def test_refuses_a_string_without_a_utc_offset(self, value: str) -> None:
        """The string spelling is held to the same rule as the ``datetime`` one."""
        with pytest.raises(ValidationError, match="UTC"):
            UTC_DATETIME_ADAPTER.validate_python(value)

    def test_serialises_as_rfc_3339_utc_with_milliseconds_and_z(self) -> None:
        """The canonical shape is ``YYYY-MM-DDTHH:MM:SS.mmmZ`` and nothing else."""
        moment = datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

        assert UTC_DATETIME_ADAPTER.dump_python(moment, mode="json") == "2026-09-25T09:12:00.000Z"

    def test_truncates_to_three_fractional_digits(self) -> None:
        """Milliseconds are the contract's resolution, so microseconds are cut, not rounded."""
        moment = datetime(2026, 9, 25, 9, 12, 0, 123_456, tzinfo=UTC)

        assert UTC_DATETIME_ADAPTER.dump_python(moment, mode="json") == "2026-09-25T09:12:00.123Z"
