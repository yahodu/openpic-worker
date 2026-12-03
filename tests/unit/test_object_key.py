"""U3, U11 (pure half) — the object key, the extension allow-list and the spool path.

Contract: `docs/CONVENTIONS.md` §9 — "Object keys are derived from a validated
``Sha256Hex`` and a format allow-list; a body-supplied key is never trusted and
never accepted from a caller" — the schema's §11.2, whose example object key is
``a3f9e1.../v1.jpg`` (content hash, a version segment, an extension) and whose
``objectKey`` is provider-agnostic, and `docs/API Contract.md` §5.4.2, whose
supported upload types are ``image/jpeg``, ``image/png``, ``image/webp``,
``image/avif``, ``image/heic``, ``image/heif`` and ``image/tiff``.

The key builder is the only place a caller-supplied hash becomes a key, so it is
pinned as **total**: every allow-listed extension has exactly one key, and every
value outside the allow-list is a refusal rather than a silently built key. The
refusal never renders the offending key, because an object key is a never-log
value (conventions §6.5); it carries ``ObjectKeyRefused.key_hash``, the
correlation prefix an operator greps for instead.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest
from openpic_worker.adapters.storage.keys import (
    DERIVATIVE_FORMATS,
    DERIVATIVE_LOCATIONS,
    ORIGINAL_EXTENSIONS,
    build_derivative_key,
    build_object_key,
    spool_path,
    validate_object_key,
)
from openpic_worker.ports.storage import ObjectKeyRefused

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The content hash the keys are derived from: 64 lowercase hex (contract §5.4.2).
CONTENT_HASH = hashlib.sha256(b"openpic-object-key-spec").hexdigest()

#: One character short of a SHA-256 digest, so a 63-character hash is refused.
SHORT_HASH = CONTENT_HASH[:63]


def key_prefix(text: str) -> str:
    """Return the correlation prefix a refusal carries for one offending key.

    Args:
        text: The key text that must never be rendered.

    Returns:
        The first twelve hex characters of its SHA-256 digest.

    """
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class TestObjectKeyIsDerivedFromAValidatedHash:
    """U3 — one allow-listed extension, one key, and nothing else is buildable."""

    def test_the_key_is_the_content_hash_a_version_and_the_extension(self) -> None:
        """The schema's example shape is the contract's only shape (§11.2)."""
        assert build_object_key(CONTENT_HASH, "jpg") == f"{CONTENT_HASH}/v1.jpg"

    @pytest.mark.parametrize("extension", sorted(ORIGINAL_EXTENSIONS))
    def test_every_allowed_extension_builds_exactly_one_key(self, extension: str) -> None:
        """The allow-list is total: each contract format has one spelling."""
        assert build_object_key(CONTENT_HASH, extension) == f"{CONTENT_HASH}/v1.{extension}"

    def test_the_allow_list_is_the_contract_upload_list(self) -> None:
        """A format the upload route accepts must build; a format it rejects must not."""
        assert (
            frozenset({"jpg", "jpeg", "png", "webp", "avif", "heic", "heif", "tiff"})
            == ORIGINAL_EXTENSIONS
        )

    @pytest.mark.parametrize(
        "extension",
        ["exe", "jpg.exe", "JPG", "v1", "jpg/../jpg", "", ".jpg"],
        ids=["unknown", "trailing-format", "uppercase", "version-words", "path", "empty", "dot"],
    )
    def test_an_extension_outside_the_allow_list_is_refused(self, extension: str) -> None:
        """A format the contract does not accept cannot become a key."""
        with pytest.raises(ObjectKeyRefused):
            build_object_key(CONTENT_HASH, extension)

    @pytest.mark.parametrize(
        "content_hash",
        [
            CONTENT_HASH.upper(),
            SHORT_HASH,
            f"{CONTENT_HASH}0",
            "not-a-hash",
            "",
            f"{CONTENT_HASH}/../{CONTENT_HASH}",
        ],
        ids=["uppercase", "short", "long", "not-hex", "empty", "traversal"],
    )
    def test_a_hash_that_is_not_a_sha256_hex_is_refused(self, content_hash: str) -> None:
        """The identity is a validated type, never a string (conventions §4, §9)."""
        with pytest.raises(ObjectKeyRefused):
            build_object_key(content_hash, "jpg")

    def test_a_refusal_names_no_part_of_the_rejected_value(self) -> None:
        """An object key is a never-log value, so a refusal may not render one."""
        with pytest.raises(ObjectKeyRefused) as raised:
            build_object_key(CONTENT_HASH, "exe")

        message = str(raised.value)
        assert CONTENT_HASH not in message
        assert "exe" not in message
        assert raised.value.key_hash


class TestDerivativeKey:
    """U3, U5 — a derivative is content addressed and never overwrites an original."""

    def test_the_derivative_key_is_the_content_hash_plus_the_webp_extension(self) -> None:
        """The derivative is content addressed like the original, in its own bucket."""
        assert build_derivative_key("thumbnails", CONTENT_HASH, "webp") == f"{CONTENT_HASH}/v1.webp"

    def test_the_only_derivative_format_is_webp(self) -> None:
        """The derivative route accepts one format, so the builder offers one."""
        assert frozenset({"webp"}) == DERIVATIVE_FORMATS

    def test_the_only_derivative_location_is_the_thumbnail_bucket(self) -> None:
        """Originals are read-only under the worker's storage key (conventions §9)."""
        assert frozenset({"thumbnails"}) == DERIVATIVE_LOCATIONS

    @pytest.mark.parametrize(
        "format_",
        ["png", "jpg", "gif", "webp/x", ""],
        ids=["png", "jpg", "gif", "path", "empty"],
    )
    def test_a_format_outside_the_derivative_allow_list_is_refused(self, format_: str) -> None:
        """A derivative the route would reject is refused here, not at the report."""
        with pytest.raises(ObjectKeyRefused):
            build_derivative_key("thumbnails", CONTENT_HASH, format_)

    @pytest.mark.parametrize(
        "location_key",
        ["originals", "branding", "exports", "marketing", ""],
        ids=["originals", "branding", "exports", "unknown", "empty"],
    )
    def test_a_derivative_is_refused_outside_the_derivative_location(
        self, location_key: str
    ) -> None:
        """Writing a derivative over an original would destroy the source bytes."""
        with pytest.raises(ObjectKeyRefused):
            build_derivative_key(location_key, CONTENT_HASH, "webp")

    def test_a_refusal_names_no_part_of_the_derivative_key(self) -> None:
        """The refused location is a configuration key; the object key is not rendered."""
        with pytest.raises(ObjectKeyRefused) as raised:
            build_derivative_key("originals", CONTENT_HASH, "webp")

        assert CONTENT_HASH not in str(raised.value)


class TestValidateObjectKey:
    """U3 — a crafted key is refused at the boundary, before any request exists."""

    def test_a_key_the_builders_produced_is_accepted_unchanged(self) -> None:
        """The sanctioned shape must stay legal, or the rule cannot be followed."""
        key = build_object_key(CONTENT_HASH, "jpg")

        assert validate_object_key(key) == key

    @pytest.mark.parametrize(
        "crafted",
        [
            f"{CONTENT_HASH}/../v1.jpg",
            f"{CONTENT_HASH}/v1.jpg/../../etc/passwd",
            f"/{CONTENT_HASH}/v1.jpg",
            f"{CONTENT_HASH}\x00/v1.jpg",
            f"{CONTENT_HASH}\\v1.jpg",
            f"{CONTENT_HASH}/v1.bin",
            f"{CONTENT_HASH}/v1",
            f"{CONTENT_HASH}//v1.jpg",
            "..",
            "",
        ],
        ids=[
            "dot-dot",
            "dot-dot-tail",
            "leading-slash",
            "nul-byte",
            "backslash",
            "not-an-image",
            "no-extension",
            "empty-segment",
            "bare-parent",
            "empty",
        ],
    )
    def test_a_traversal_shaped_key_is_refused(self, crafted: str) -> None:
        """Each shape the card names must fail on its own, not as a side effect."""
        with pytest.raises(ObjectKeyRefused):
            validate_object_key(crafted)

    @pytest.mark.parametrize(
        "crafted",
        [f"{CONTENT_HASH}/../v1.jpg", f"{CONTENT_HASH}\\v1.jpg", f"{CONTENT_HASH}/v1.bin"],
        ids=["dot-dot", "backslash", "not-an-image"],
    )
    def test_a_refusal_carries_the_prefix_and_never_the_key(self, crafted: str) -> None:
        """The correlation handle is a hash prefix; the key itself stays out of the error."""
        with pytest.raises(ObjectKeyRefused) as raised:
            validate_object_key(crafted)

        assert raised.value.key_hash == key_prefix(crafted)
        assert crafted not in str(raised.value)
        assert ".." not in str(raised.value)


class TestSpoolPath:
    """U11 — the only writable path is one that normalises inside the spool root."""

    def test_a_valid_key_lands_inside_the_spool_root(self, tmp_path: Path) -> None:
        """The spool path is inside the root by construction, not by convention."""
        key = build_object_key(CONTENT_HASH, "jpg")

        resolved = spool_path(tmp_path, key)

        assert resolved == tmp_path / CONTENT_HASH / "v1.jpg"
        assert resolved.is_relative_to(tmp_path)

    def test_a_traversal_key_never_resolves_outside_the_root(self, tmp_path: Path) -> None:
        """A key that would escape is a refusal, so no caller can be handed one."""
        with pytest.raises(ObjectKeyRefused):
            spool_path(tmp_path, f"../../{CONTENT_HASH}/v1.jpg")

    def test_an_unnormalised_root_still_bounds_the_result(self, tmp_path: Path) -> None:
        """The bound is decided on the resolved path, not on the root's spelling."""
        root = tmp_path / "spool" / ".." / "spool"

        resolved = spool_path(root, build_object_key(CONTENT_HASH, "jpg"))

        assert resolved.is_relative_to(tmp_path / "spool")
