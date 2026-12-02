"""U7-U10 — the redaction guarantee, enforced at the port (conventions §6.5).

The list below is the whole of `docs/CONVENTIONS.md` §6.5, one case per line:
a name-keyed rule for each named category, a value-shaped rule for each shape a
secret travels in, recursion through mappings, lists and exception text, and the
biometric ban on face vectors in every form.

Every case reads the emitted record, never the redactor's internals: the rule is
"the value is not in the output", so a sink or a caller cannot opt out. One
control per rule keeps the rule honest — a redactor that masks everything would
fail it.
"""

from __future__ import annotations

import base64
import hashlib
import json
from array import array
from typing import TYPE_CHECKING, cast, override

import pytest
from openpic_worker.logging.get_logger import get_logger
from openpic_worker.logging.memory_sink import MemorySink

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.logging.port import Logger, LogRecord

pytestmark = pytest.mark.unit

#: The marker every masked value is replaced by (conventions §6.5, card U8).
REDACTED = "[REDACTED]"

TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"
CONTEXT: dict[str, str] = {"traceId": TRACE_ID, "workerId": WORKER_ID}

#: §6.5, one row per category, as ``(field name, the value a caller might pass,
#: the substring that must never reach the line)``. The marker is a distinctive
#: fragment, so a hit is a leak and not a coincidence.
SECRET_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("password", "password-live-9c8b7a", "password-live-9c8b7a"),
    ("apiKey", "api-key-live-0d1e2f", "api-key-live-0d1e2f"),
    ("accessToken", "access-live-1b2c3d", "access-live-1b2c3d"),
    ("refreshToken", "refresh-live-2c3d4e", "refresh-live-2c3d4e"),
    ("sessionId", "session-live-3a4b5c", "session-live-3a4b5c"),
    ("csrf", "csrf-live-a1b2c3", "csrf-live-a1b2c3"),
    ("cookie", "session=cookie-live-4f5a6b", "cookie-live-4f5a6b"),
    ("Authorization", "Bearer auth-live-5a6b7c", "auth-live-5a6b7c"),
    ("Set-Cookie", "session=set-cookie-live-6e7f8a; HttpOnly", "set-cookie-live-6e7f8a"),
    ("signature", "webhook-sig-live-4d5e6f", "webhook-sig-live-4d5e6f"),
    ("secret", "generic-secret-live-7a8b9c", "generic-secret-live-7a8b9c"),
    ("INTERNAL_API_SECRET", "internal-api-live-0a1b2c", "internal-api-live-0a1b2c"),
    ("X-Amz-Signature", "amz-live-9e8d7c", "amz-live-9e8d7c"),
    ("sig", "sig-live-2b3c4d", "sig-live-2b3c4d"),
    ("exp", "1770000000", "1770000000"),
    ("token", "tok-live-3c4d5e", "tok-live-3c4d5e"),
    (
        "MONGODB_URI",
        "mongodb://worker:***@mongo.example.test:27017/openpic",
        "mg-live-5f6a7b",
    ),
    ("privateKey", "MIIEv-live-8b9c0d", "MIIEv-live-8b9c0d"),
    ("UPSTASH_REDIS_REST_TOKEN", "upstash-live-1d2e3f", "upstash-live-1d2e3f"),
)

#: A presigned object URL: the query string is the credential (§6.5).
PRESIGNED_PATH = "/originals/event-1/photo.jpg"
PRESIGNED_URL = (
    "https://storage.example.test" + PRESIGNED_PATH + "?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=cred-live-1a2b3c&X-Amz-Signature=amz-url-live-4c5d6e&X-Amz-Expires=900"
)

#: The correlation handle the line may keep: the object key's hash, not the URL.
OBJECT_KEY_HASH = hashlib.sha256(PRESIGNED_PATH.encode()).hexdigest()[:12]

#: A 512-element float32 vector is 2048 bytes, the face-embedding shape (§6.5).
VECTOR_LENGTH = 512


class LibraryError(RuntimeError):
    """A third-party error whose message embeds a URL and a token, as one really does."""


class ExplodingValue:
    """A value whose ``repr`` and ``str`` both raise, like a broken SDK object."""

    @override
    def __repr__(self) -> str:
        """Fail the way an object with a half-initialised state fails."""
        message = "repr-leak-1a2b"
        raise RuntimeError(message)

    @override
    def __str__(self) -> str:
        """Fail on ``str`` too, so no fallback can render the value."""
        message = "str-leak-3c4d"
        raise RuntimeError(message)


def _memory_logger(level: str = "info", **context: object) -> tuple[Logger, MemorySink]:
    """Build a logger over a memory sink with the mandatory context bound.

    Args:
        level: The threshold to configure.
        context: Extra bound context, merged over the mandatory two fields.

    Returns:
        The logger and the sink it writes to.

    """
    sink = MemorySink()
    return get_logger(sink=sink, level=level, context={**CONTEXT, **context}), sink


def _dump(record: LogRecord) -> dict[str, object]:
    """Return the fields a sink received, as a plain mapping.

    Args:
        record: One record held by a sink.

    Returns:
        The record's fields, absent optional fields omitted.

    """
    return cast("dict[str, object]", record.model_dump(exclude_none=True))


def _only(sink: MemorySink) -> dict[str, object]:
    """Return the one redacted record a sink holds, failing on any other count.

    Args:
        sink: The sink to read.

    Returns:
        The record's fields as a mapping.

    """
    records = [_dump(record) for record in sink.records]
    assert len(records) == 1, f"expected exactly one record, got {records!r}"
    return records[0]


def _line(fields: Mapping[str, object]) -> str:
    """Render a record's fields the way a sink renders them.

    Args:
        fields: The record's fields.

    Returns:
        The serialized line, as an operator would see it.

    """
    return json.dumps(fields)


def _vector() -> list[float]:
    """Build a 512-element embedding: 511 repeats and one unmistakable value.

    Returns:
        The float vector a face model would return.

    """
    values = [round(index * 0.001, 3) for index in range(VECTOR_LENGTH - 1)]
    values.append(123.4567)
    return values


def _vector_bytes(values: list[float]) -> bytes:
    """Render a vector as the float32 payload an inference backend returns.

    Args:
        values: The float vector.

    Returns:
        The little-endian float32 payload.

    """
    return array("f", values).tobytes()


VECTOR = _vector()
VECTOR_BYTES = _vector_bytes(VECTOR)
VECTOR_BASE64 = base64.b64encode(VECTOR_BYTES).decode("ascii")


class TestNameKeyedRedaction:
    """U7 — every category of conventions §6.5 is masked under its own name."""

    @pytest.mark.parametrize(
        ("field", "value", "marker"),
        SECRET_FIELDS,
        ids=[row[0] for row in SECRET_FIELDS],
    )
    def test_a_named_secret_field_never_renders_its_value(
        self, field: str, value: str, marker: str
    ) -> None:
        """The field stays on the line, masked; the value never appears."""
        logger, sink = _memory_logger()

        logger.info("storage.upload_failed", **{field: value})

        fields = _only(sink)
        line = _line(fields)
        assert marker not in line, f"the field {field!r} leaked its value: {line}"
        assert fields.get(field) == REDACTED, (
            f"the field {field!r} must be masked in place, got {fields.get(field)!r}"
        )

    @pytest.mark.parametrize(
        "field",
        ["PASSWORD", "Authorization", "AUTHORIZATION", "Set-Cookie", "set-cookie", "APIKEY"],
    )
    def test_the_name_rule_ignores_case(self, field: str) -> None:
        """A caller spelling the header its own way cannot bypass the rule."""
        logger, sink = _memory_logger()

        logger.info("internal_api.request_failed", **{field: "case-live-9z8y7x"})

        fields = _only(sink)
        assert "case-live-9z8y7x" not in _line(fields), f"the field {field!r} leaked its value"
        assert fields.get(field) == REDACTED

    def test_a_field_name_that_merely_contains_a_rule_word_is_kept(self) -> None:
        """``tokenCount`` is a count, not a token: the rule keys on the whole name."""
        logger, sink = _memory_logger()

        logger.info("pipeline.item.claimed", tokenCount=7, passwordAgeDays=30)

        fields = _only(sink)
        assert fields["tokenCount"] == 7
        assert fields["passwordAgeDays"] == 30


class TestHeaderRedaction:
    """U8 — a header is logged as its name plus ``[REDACTED]``, never its value."""

    def test_an_authorization_header_keeps_its_name_and_masks_its_value(self) -> None:
        """The operator can still see which header was there."""
        logger, sink = _memory_logger()

        logger.info(
            "media.derivative.uploaded",
            headers={
                "Authorization": "Bearer header-live-7a8b9c",
                "Content-Type": "image/jpeg",
            },
        )

        fields = _only(sink)
        headers = cast("Mapping[str, object]", fields["headers"])
        assert "header-live-7a8b9c" not in _line(fields)
        assert headers["Authorization"] == REDACTED
        assert headers["Content-Type"] == "image/jpeg", "a benign header must survive"

    @pytest.mark.parametrize("name", ["Cookie", "Set-Cookie", "authorization"])
    def test_every_credential_header_is_masked_and_keeps_its_name(self, name: str) -> None:
        """The header family is masked as one rule, not by a special case."""
        logger, sink = _memory_logger()

        logger.info("internal_api.request_failed", headers={name: "header-live-2b3c4d"})

        fields = _only(sink)
        headers = cast("Mapping[str, object]", fields["headers"])
        assert "header-live-2b3c4d" not in _line(fields)
        assert headers[name] == REDACTED


class TestPresignedUrlRedaction:
    """U8 — a presigned URL is replaced by the object key's hash and the variant."""

    def test_a_presigned_url_never_renders_its_query_string(self) -> None:
        """The signature, the credential and the expiry never reach the line."""
        logger, sink = _memory_logger()

        logger.info("media.derivative.uploaded", url=PRESIGNED_URL, variant="thumbnail")

        fields = _only(sink)
        line = _line(fields)
        assert "amz-url-live-4c5d6e" not in line, f"the signature leaked: {line}"
        assert "cred-live-1a2b3c" not in line, f"the credential leaked: {line}"
        assert "X-Amz-Signature" not in line and "?" not in line, f"the query string leaked: {line}"
        assert fields["url"] == REDACTED

    def test_a_presigned_url_is_replaced_by_the_object_key_hash(self) -> None:
        """Correlation survives as a stable hash of the path (§6.5)."""
        logger, sink = _memory_logger()

        logger.info("media.derivative.uploaded", url=PRESIGNED_URL, variant="thumbnail")

        fields = _only(sink)
        assert fields.get("objectKeyHash") == OBJECT_KEY_HASH, (
            "the line must carry sha256 of the object key path, first 12 hex characters; "
            f"expected {OBJECT_KEY_HASH!r}, got {fields.get('objectKeyHash')!r}"
        )
        assert fields.get("variant") == "thumbnail", "the derivative variant is not a secret"

    def test_two_uploads_of_the_same_key_share_one_hash(self) -> None:
        """The same object keys the same way, so the two lines can be joined."""
        logger, sink = _memory_logger()

        logger.info("media.derivative.uploaded", url=PRESIGNED_URL)
        logger.info(
            "media.derivative.uploaded",
            url="https://storage.example.test" + PRESIGNED_PATH + "?X-Amz-Signature=second-live-9",
        )

        hashes = [_dump(record).get("objectKeyHash") for record in sink.records]
        assert hashes == [OBJECT_KEY_HASH, OBJECT_KEY_HASH]

    @pytest.mark.parametrize(
        "query",
        [
            "X-Amz-Signature=amz-q-live-1",
            "sig=q-sig-live-2",
            "token=q-tok-live-3",
            "exp=1770000001",
        ],
    )
    def test_a_url_query_carrying_a_credential_is_masked(self, query: str) -> None:
        """The four query parameters §6.5 names are one rule."""
        logger, sink = _memory_logger()

        logger.info(
            "media.derivative.uploaded",
            url="https://storage.example.test" + PRESIGNED_PATH + f"?{query}",
        )

        line = _line(_only(sink))
        marker = query.split("=", 1)[1]
        assert marker not in line, f"the query value leaked: {line}"
        assert "?" not in line, f"the query string leaked: {line}"

    def test_a_plain_url_with_a_benign_query_is_kept(self) -> None:
        """Masking every URL would hide the one fact an operator needs."""
        logger, sink = _memory_logger()

        logger.info(
            "media.derivative.uploaded",
            url="https://cdn.example.test/thumbnails/a.jpg?width=600",
        )

        assert _only(sink)["url"] == "https://cdn.example.test/thumbnails/a.jpg?width=600"

    def test_a_presigned_url_nested_in_a_mapping_is_masked(self) -> None:
        """The rule follows the value into a structure, not only a top-level field."""
        logger, sink = _memory_logger()

        logger.info(
            "internal_api.request_failed",
            request={"url": PRESIGNED_URL, "method": "PUT"},
        )

        line = _line(_only(sink))
        assert "amz-url-live-4c5d6e" not in line, f"the nested signature leaked: {line}"


class TestRecursiveRedaction:
    """U9 — the rule reaches nested values, exception text and repr alike."""

    def test_a_secret_nested_in_a_mapping_is_masked(self) -> None:
        """A credential inside a request object is still a credential."""
        logger, sink = _memory_logger()

        logger.info(
            "internal_api.request_failed",
            request={
                "headers": {"Authorization": "Bearer nested-live-1"},
                "body": {"password": "nested-live-2"},
            },
        )

        fields = _only(sink)
        line = _line(fields)
        assert "nested-live-1" not in line, f"the nested header leaked: {line}"
        assert "nested-live-2" not in line, f"the nested password leaked: {line}"
        assert line.count(REDACTED) == 2, f"both values must be masked in place: {line}"

    def test_a_secret_in_a_list_of_mappings_is_masked(self) -> None:
        """An array of attempted credentials is masked per element."""
        logger, sink = _memory_logger()

        logger.info(
            "internal_api.request_failed",
            attempts=[{"apiKey": "element-live-1"}, {"accessToken": "element-live-2"}],
        )

        line = _line(_only(sink))
        assert "element-live-1" not in line and "element-live-2" not in line, (
            f"a list element leaked: {line}"
        )

    def test_a_bearer_token_in_an_unexpected_field_is_masked(self) -> None:
        """A token pasted into a free-text field is caught by its shape, not its name."""
        logger, sink = _memory_logger()

        logger.log(
            "warn",
            "internal_api.request_failed",
            detail="PUT /worker/report failed: Authorization: Bearer shape-live-1a2b",
        )

        line = _line(_only(sink))
        assert "shape-live-1a2b" not in line, f"the free-text token leaked: {line}"
        assert REDACTED in line

    def test_a_mongo_connection_string_under_an_unexpected_name_is_masked(self) -> None:
        """The value shape catches a DSN no rule name anticipates."""
        logger, sink = _memory_logger()

        logger.error(
            "storage.init_failed",
            dsn="mongodb://worker:dsn-live-3c4d@mongo.example.test:27017/openpic?replicaSet=rs0",
        )

        line = _line(_only(sink))
        assert "dsn-live-3c4d" not in line, f"the DSN password leaked: {line}"

    def test_a_pem_private_key_under_an_unexpected_name_is_masked(self) -> None:
        """A PEM block is recognisable by its armour, whatever the field is called."""
        logger, sink = _memory_logger()

        logger.error(
            "storage.init_failed",
            material="-----BEGIN PRIVATE KEY-----\npem-live-5e6f\n-----END PRIVATE KEY-----",
        )

        line = _line(_only(sink))
        assert "pem-live-5e6f" not in line, f"the private key leaked: {line}"

    def test_an_exception_message_embedding_a_token_is_masked(self) -> None:
        """Exception text is untrusted and goes through the redactor (§6.6)."""
        error = LibraryError(
            "401 Unauthorized for https://api.example.test/worker/report?token=tok-err-live-1"
        )
        logger, sink = _memory_logger()

        logger.error("internal_api.request_failed", err=error)

        fields = _only(sink)
        err = cast("Mapping[str, object]", fields["err"])
        line = _line(fields)
        assert "tok-err-live-1" not in line, f"the exception text leaked: {line}"
        assert "401" in str(err.get("message")), (
            f"the diagnosable part of the message must survive, got {err.get('message')!r}"
        )

    def test_a_presigned_url_in_an_err_message_never_renders_its_query(self) -> None:
        """A library error that quotes the URL must not quote the credential."""
        logger, sink = _memory_logger()

        logger.error(
            "storage.upload_failed",
            err={"type": "S3Error", "code": "storage.upload_failed", "message": PRESIGNED_URL},
        )

        line = _line(_only(sink))
        assert "amz-url-live-4c5d6e" not in line, f"the err message leaked: {line}"
        assert "X-Amz-Signature" not in line, f"the err message kept the query: {line}"

    def test_an_exception_repr_used_as_a_field_is_scrubbed(self) -> None:
        """A caller who passes ``repr(error)`` gets the same guarantee."""
        error = LibraryError("GET https://api.example.test/v1/jobs?token=tok-repr-live-1 failed")
        logger, sink = _memory_logger()

        logger.error("internal_api.request_failed", excRepr=repr(error))

        line = _line(_only(sink))
        assert "tok-repr-live-1" not in line, f"the exception repr leaked: {line}"

    def test_an_object_with_a_hostile_repr_is_rendered_as_its_type_name(self) -> None:
        """The redactor is total: it never calls ``repr`` on an unknown value."""
        logger, sink = _memory_logger()

        logger.info("contract.unknown_enum", payload=ExplodingValue())

        fields = _only(sink)
        line = _line(fields)
        assert "leak-1a2b" not in line and "leak-3c4d" not in line, (
            f"the hostile value was rendered: {line}"
        )
        assert fields["payload"] == "ExplodingValue", (
            f"an exotic value is its type name, got {fields['payload']!r}"
        )

    def test_a_cyclic_mapping_is_masked_instead_of_overflowing(self) -> None:
        """A structure that points at itself must not raise into the caller."""
        cyclic: dict[str, object] = {"password": "cycle-live-1a2b"}
        cyclic["self"] = cyclic
        logger, sink = _memory_logger()

        logger.info("contract.unknown_enum", payload=cyclic)

        line = _line(_only(sink))
        assert "cycle-live-1a2b" not in line, f"the cyclic secret leaked: {line}"


class TestBiometricRedaction:
    """U10 — a face vector is masked in every form and every position (§6.5)."""

    def test_a_512_float_vector_is_masked_under_any_name(self) -> None:
        """The field name is irrelevant; the shape is the biometric data."""
        logger, sink = _memory_logger()

        logger.info("pipeline.face.extracted", measurement=VECTOR)

        fields = _only(sink)
        line = _line(fields)
        assert "123.4567" not in line, f"no element of the vector may be rendered: {line}"
        assert fields["measurement"] == REDACTED, (
            f"a {VECTOR_LENGTH}-float vector must be masked, got {type(fields['measurement'])}"
        )

    def test_a_float32_payload_is_masked_under_any_name(self) -> None:
        """The raw bytes an inference backend returns are the same biometric data."""
        logger, sink = _memory_logger()

        logger.info("pipeline.face.extracted", blob=VECTOR_BYTES)

        fields = _only(sink)
        blob = fields["blob"]
        assert blob == REDACTED, (
            f"a {len(VECTOR_BYTES)}-byte float32 payload must be masked, got {type(blob).__name__}"
        )

    def test_a_base64_encoded_vector_is_masked(self) -> None:
        """Base64 is the encoding a careless adapter reaches for; it is still data."""
        logger, sink = _memory_logger()

        logger.info("pipeline.face.extracted", encoded=VECTOR_BASE64)

        fields = _only(sink)
        line = _line(fields)
        assert VECTOR_BASE64[16:48] not in line, f"the base64 marker leaked: {line[:120]}"
        assert fields["encoded"] == REDACTED, (
            f"the base64 form of a {len(VECTOR_BYTES)}-byte vector must be masked, "
            f"got {type(fields['encoded']).__name__}"
        )

    def test_a_vector_nested_in_a_mapping_or_a_list_is_masked(self) -> None:
        """The rule is positional-independent, like every other value shape."""
        logger, sink = _memory_logger()

        logger.info(
            "pipeline.face.extracted",
            faces=[{"vector": VECTOR}, {"vector": list(VECTOR_BYTES)}],
        )

        line = _line(_only(sink))
        assert "123.4567" not in line, f"a nested vector leaked elements: {line}"
        assert line.count(REDACTED) == 2, f"both vectors must be masked in place: {line}"

    def test_a_short_float_sequence_is_not_mistaken_for_a_vector(self) -> None:
        """Geometry is a few numbers; masking it would hide a real measurement."""
        logger, sink = _memory_logger(level="debug")

        logger.debug("pipeline.geometry.measured", geometry=[0.25, 0.5, 0.75])

        assert _only(sink)["geometry"] == [0.25, 0.5, 0.75]
