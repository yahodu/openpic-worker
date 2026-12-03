"""U3, U11 (pure half) — the object key, the format allow-list and the spool path.

Contract: `docs/CONVENTIONS.md` §9 — "Object keys are derived from a validated
``Sha256Hex`` and a format allow-list; a body-supplied key is never trusted and
never accepted from a caller" — and `docs/API Contract.md` §5.4.2, whose supported
upload types are ``image/jpeg``, ``image/png``, ``image/webp``, ``image/avif``,
``image/heic``, ``image/heif`` and ``image/tiff``.

The grammar is the one the shipped control plane writes, not the schema's
illustrative example. At `openpic-webapp` ``49db4d29``:

- ``server/storage/object-key.ts:49-56`` builds ``images/<64-hex>.<ext>`` for every
  upload path, with the extensions admitted at ``:25-39``;
- ``server/attendee/selfie-submit.ts:76-78`` builds ``selfies/<64-hex>`` — no
  extension and no version segment — and the object lives in the **originals**
  location;
- ``app/api/v1/internal/media/derivative-complete/route.ts:81,90`` builds
  ``thumbnails/<64-hex>.webp`` for a thumbnail, which is exactly the key
  ``server/jobs/retention-purge.ts:131-135`` later deletes.

The schema's §11.2 example, ``a3f9e1.../v1.jpg``, is illustrative: no route writes
it, and a validator built from it would refuse every real key while stranding
every derivative outside the erasure path. The divergence and its consequences are
recorded in ADR-0013 and routed to the webapp amendment, so this module follows the
shipped grammar and refuses the schema's illustration.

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
    build_selfie_key,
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

#: One character over a SHA-256 digest, so a 65-character hash is refused.
LONG_HASH = f"{CONTENT_HASH}0"


def key_prefix(text: str) -> str:
    """Return the correlation prefix a refusal carries for one offending key.

    Args:
        text: The key text that must never be rendered.

    Returns:
        The first twelve hex characters of its SHA-256 digest.

    """
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class TestObjectKeyIsDerivedFromAValidatedHash:
    """U3 — one allow-listed extension, one ``images/`` key, and nothing else."""

    def test_the_key_is_the_images_prefix_the_hash_and_the_extension(self) -> None:
        """The shipped upload route's shape is the contract's only original shape."""
        assert build_object_key(CONTENT_HASH, "jpg") == f"images/{CONTENT_HASH}.jpg"

    @pytest.mark.parametrize("extension", sorted(ORIGINAL_EXTENSIONS))
    def test_every_allowed_extension_builds_exactly_one_key(self, extension: str) -> None:
        """The allow-list is total: each contract format has one spelling."""
        assert build_object_key(CONTENT_HASH, extension) == f"images/{CONTENT_HASH}.{extension}"

    def test_the_allow_list_is_the_contract_upload_list(self) -> None:
        """A format the upload route accepts must build; a format it rejects must not."""
        assert (
            frozenset({"jpg", "jpeg", "png", "webp", "avif", "heic", "heif", "tiff"})
            == ORIGINAL_EXTENSIONS
        )

    @pytest.mark.parametrize(
        "extension",
        ["exe", "jpg.exe", "JPG", "v1", "jpg/../jpg", "", ".jpg", "svg", "pdf"],
        ids=[
            "unknown",
            "trailing-format",
            "uppercase",
            "version-words",
            "path",
            "empty",
            "dot",
            "branding-only",
            "export-only",
        ],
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
            LONG_HASH,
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


class TestSelfieKey:
    """U3 — a selfie is content addressed under its own prefix, with no extension."""

    def test_the_selfie_key_is_the_selfies_prefix_and_the_hash(self) -> None:
        """The attendee route writes ``selfies/<hash>`` and nothing after it."""
        assert build_selfie_key(CONTENT_HASH) == f"selfies/{CONTENT_HASH}"

    def test_a_selfie_key_carries_no_extension(self) -> None:
        """The selfie write declares no MIME, so the key cannot declare one either."""
        assert "." not in build_selfie_key(CONTENT_HASH).rsplit("/", 1)[1]

    @pytest.mark.parametrize(
        "content_hash",
        [CONTENT_HASH.upper(), SHORT_HASH, LONG_HASH, "not-a-hash", "", f"../{CONTENT_HASH}"],
        ids=["uppercase", "short", "long", "not-hex", "empty", "traversal"],
    )
    def test_a_hash_that_is_not_a_sha256_hex_is_refused(self, content_hash: str) -> None:
        """A selfie key is derived from the same validated identity as an original."""
        with pytest.raises(ObjectKeyRefused):
            build_selfie_key(content_hash)

    def test_a_refusal_names_no_part_of_the_rejected_value(self) -> None:
        """The selfie key is never rendered either (conventions §6.5)."""
        with pytest.raises(ObjectKeyRefused) as raised:
            build_selfie_key(CONTENT_HASH.upper())

        assert CONTENT_HASH not in str(raised.value)
        assert raised.value.key_hash == key_prefix(CONTENT_HASH.upper())


class TestDerivativeKey:
    """U3, U5 — a derivative is content addressed and never overwrites an original."""

    def test_the_derivative_key_is_the_location_the_hash_and_the_webp_extension(self) -> None:
        """The derivative route stores ``<locationKey>/<contentHash>.<format>``."""
        assert (
            build_derivative_key("thumbnails", CONTENT_HASH, "webp")
            == f"thumbnails/{CONTENT_HASH}.webp"
        )

    def test_the_derivative_hash_is_the_original_assets_content_hash(self) -> None:
        """The route derives the key from ``asset.contentHash``, not the derivative bytes."""
        assert build_derivative_key("thumbnails", CONTENT_HASH, "webp").startswith(
            f"thumbnails/{CONTENT_HASH}."
        )

    def test_the_only_derivative_format_is_webp(self) -> None:
        """The derivative route accepts one format, so the builder offers one."""
        assert frozenset({"webp"}) == DERIVATIVE_FORMATS

    def test_the_only_derivative_location_is_the_thumbnail_bucket(self) -> None:
        """Originals are read-only under the worker's storage key (conventions §9)."""
        assert frozenset({"thumbnails"}) == DERIVATIVE_LOCATIONS

    @pytest.mark.parametrize(
        "format_",
        ["png", "jpg", "gif", "webp/x", "", ".webp"],
        ids=["png", "jpg", "gif", "path", "empty", "dot"],
    )
    def test_a_format_outside_the_derivative_allow_list_is_refused(self, format_: str) -> None:
        """A derivative the route would reject is refused here, not at the report."""
        with pytest.raises(ObjectKeyRefused):
            build_derivative_key("thumbnails", CONTENT_HASH, format_)

    @pytest.mark.parametrize(
        "location_key",
        ["originals", "branding", "exports", "marketing", "previews", ""],
        ids=["originals", "branding", "exports", "unknown", "previews", "empty"],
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

    @pytest.mark.parametrize(
        "key",
        [
            f"images/{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH}.tiff",
            f"selfies/{CONTENT_HASH}",
            f"thumbnails/{CONTENT_HASH}.webp",
        ],
        ids=["original", "tiff-original", "selfie", "thumbnail"],
    )
    def test_every_shape_the_control_plane_writes_is_accepted_unchanged(self, key: str) -> None:
        """The sanctioned shapes must stay legal, or the rule cannot be followed."""
        assert validate_object_key(key) == key

    def test_a_key_the_builders_produced_is_accepted_unchanged(self) -> None:
        """Every builder's own output must pass its validator."""
        assert validate_object_key(build_object_key(CONTENT_HASH, "jpg"))
        assert validate_object_key(build_selfie_key(CONTENT_HASH))
        assert validate_object_key(build_derivative_key("thumbnails", CONTENT_HASH, "webp"))

    @pytest.mark.parametrize(
        "crafted",
        [
            f"images/../{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH}.jpg/../../etc/passwd",
            f"/images/{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH}\x00.jpg",
            f"images\\{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH}.bin",
            f"images/{CONTENT_HASH}.jpg.exe",
            f"images/{CONTENT_HASH}..jpg",
            f"{CONTENT_HASH}/v1.jpg",
            f"previews/{CONTENT_HASH}.webp",
            f"images/{CONTENT_HASH}",
            f"images//{CONTENT_HASH}.jpg",
            f"images/./{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH.upper()}.jpg",
            f"images/{SHORT_HASH}.jpg",
            f"images/{CONTENT_HASH}.JPG",
            f"selfies/{CONTENT_HASH}.webp",
            f"thumbnails/{CONTENT_HASH}.jpg",
            "..",
            "",
        ],
        ids=[
            "dot-dot-segment",
            "dot-dot-tail",
            "leading-slash",
            "nul-byte",
            "backslash",
            "not-an-image",
            "second-dot",
            "double-dot",
            "schema-illustration",
            "preview-location",
            "no-extension",
            "empty-segment",
            "dot-segment",
            "uppercase-hash",
            "short-hash",
            "uppercase-extension",
            "selfie-with-extension",
            "thumbnail-not-webp",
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
        [
            f"images/../{CONTENT_HASH}.jpg",
            f"images\\{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH}.bin",
            f"{CONTENT_HASH}/v1.jpg",
        ],
        ids=["dot-dot", "backslash", "not-an-image", "schema-illustration"],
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

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            (f"images/{CONTENT_HASH}.jpg", ("images", f"{CONTENT_HASH}.jpg")),
            (f"selfies/{CONTENT_HASH}", ("selfies", CONTENT_HASH)),
            (f"thumbnails/{CONTENT_HASH}.webp", ("thumbnails", f"{CONTENT_HASH}.webp")),
        ],
        ids=["original", "selfie", "thumbnail"],
    )
    def test_a_valid_key_lands_inside_the_spool_root(
        self, tmp_path: Path, key: str, expected: tuple[str, str]
    ) -> None:
        """The spool path keeps the key's prefix, inside the root by construction."""
        prefix, name = expected
        root = tmp_path.resolve()

        resolved = spool_path(tmp_path, key)

        assert resolved == root / prefix / name
        assert resolved.is_relative_to(root)

    def test_a_traversal_key_never_resolves_outside_the_root(self, tmp_path: Path) -> None:
        """A key that would escape is a refusal, so no caller can be handed one."""
        with pytest.raises(ObjectKeyRefused):
            spool_path(tmp_path, f"images/../../{CONTENT_HASH}.jpg")

    def test_a_key_that_is_not_a_sanctioned_shape_is_refused(self, tmp_path: Path) -> None:
        """The spool path is built from a validated key, never from a caller's string."""
        with pytest.raises(ObjectKeyRefused):
            spool_path(tmp_path, f"{CONTENT_HASH}/v1.jpg")

    def test_an_unnormalised_root_still_bounds_the_result(self, tmp_path: Path) -> None:
        """The bound is decided on the resolved path, not on the root's spelling."""
        root = tmp_path / "spool" / ".." / "spool"

        resolved = spool_path(root, build_object_key(CONTENT_HASH, "jpg"))

        assert resolved.is_relative_to((tmp_path / "spool").resolve())
