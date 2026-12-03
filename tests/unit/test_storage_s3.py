"""U1, U2, U4-U11 — the S3-compatible adapter, at the ``httpx`` transport layer.

Contract: the schema's §11.2 (a logical ``locationKey`` resolves to provider,
bucket and region through configuration; the object key is content-addressed) and
`docs/CONVENTIONS.md` §3 (a unit spec substitutes ``respx``), §6.2-§6.5 (the level
policy, the event names, the field dictionary and the redaction list, which names
presigned URL query strings as a never-log value), §7 (every I/O call carries a
timeout; the credential is a ``SecretStr``; the spool is the only local state),
§8.1 (the error taxonomy) and §9 (an allow-listed endpoint, a derived key and a
formatted allow-list — the SSRF and traversal boundaries this module exists for).

The adapter this module specifies does not exist yet: it is the specification the
implementation is written against. The contract it pins, in one place:

- Construction is keyword-only: ``endpoint`` (``STORAGE_ENDPOINT``), ``region``,
  ``access_key_id`` and ``secret_access_key`` (``SecretStr`` values),
  ``allowed_hosts`` (``STORAGE_ALLOWED_HOSTS``), ``locations`` (the logical
  ``locationKey`` -> physical bucket map of schema §11.2), ``spool_dir``
  (``SPOOL_DIR``), ``timeout_ms`` (``STORAGE_TIMEOUT_MS``), ``chunk_size`` (the
  streaming read size), ``clock`` (the ``Clock`` the signature date is read from)
  and ``logger`` (the ``Logger`` port). Every seam is keyword-only, so no client,
  clock, sink or path is reachable as module-level state.
- The endpoint is checked **at construction**: the host must appear in
  ``allowed_hosts`` and the scheme must be https, except a plain-http loopback
  endpoint, which is what the compose store and a local proxy need. A refusal is a
  ``ConfigError`` naming the setting an operator fixes, never the value.
- ``get_object(location_key, object_key, destination)`` streams the object into
  the spool in ``chunk_size`` reads and returns the resolved spool path. The
  destination is a spool-relative name or an absolute path that already normalises
  inside ``spool_dir``; anything else is a ``SpoolPathRefused`` before a request
  exists. The write is atomic: a temporary file is created, filled and renamed, so
  a reader never observes a partial object, and the temporary file is removed on
  every failure path.
- ``put_object(location_key, object_key, source, content_type, *, variant=None)``
  accepts ``bytes`` or a ``Path``, signs the request with SigV4 on the headers,
  and returns the store's ETag. A ``200`` without an ETag is upstream drift.
- The URL is path-style (``{endpoint}/{bucket}/{objectKey}``), carries no query
  string and no presigned parameter, so a log line can never carry a signature.
- A key that is not one of the three shapes the control plane writes —
  ``images/<validated Sha256Hex>.<allow-listed extension>``, ``selfies/<validated
  Sha256Hex>`` or ``thumbnails/<validated Sha256Hex>.webp`` — is refused before any
  request is built; a redirect is refused rather than followed, so a 3xx never
  sends the worker's signature to a host the allow-list does not name.
- Every failure is one ``StorageError`` carrying the taxonomy ``code``, the
  ``retryable`` flag the scheduler and the report both branch on, the provider's
  ``upstream_code`` when it sent one, and the ``http_status`` when the failure was
  an HTTP answer. The message never carries a URL, a bucket or an object key.
- Every successful call writes one line carrying the key's hash prefix — and, for
  a derivative upload, the variant — and never the key, the URL, a query string,
  an ``Authorization`` header or a credential.
- ``aclose`` drains the client and is idempotent; a call after it rebuilds the
  client rather than reusing a closed one.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from fakes.storage_store import FakeObjectStore, ScriptedFailure, error_body
from fixtures.storage_builders import (
    ALLOWED_HOSTS,
    BUCKETS,
    CHUNK_BYTES,
    CREDENTIAL_MARKER,
    CREDENTIAL_VALUE,
    ENDPOINT,
    SIGNED_AT,
    STORAGE_HOST,
    TIMEOUT_MS,
    UNLISTED_HOST,
    object_key_hash,
    s3_harness,
    s3_storage,
    spool_bytes,
    storage_logger,
)
from fixtures.storage_contract import (
    CONTENT_HASH,
    DERIVATIVE_BYTES,
    DERIVATIVE_CONTENT_TYPE,
    LARGE_OBJECT,
    LARGE_OBJECT_HASH,
    ORIGINAL_LOCATION,
    SMALL_OBJECT,
    THUMBNAIL_LOCATION,
)
from openpic_worker.adapters.storage.keys import build_derivative_key, build_object_key
from openpic_worker.adapters.storage.s3 import S3Storage
from openpic_worker.config.errors import ConfigError
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.ports.storage import ObjectKeyRefused, SpoolPathRefused, StorageError

if TYPE_CHECKING:
    from openpic_worker.logging.memory_sink import MemorySink
    from respx import MockRouter

pytestmark = pytest.mark.unit

#: The seam names the adapter's constructor must expose (conventions §3, §7).
REQUIRED_SEAMS = (
    "endpoint",
    "region",
    "access_key_id",
    "secret_access_key",
    "allowed_hosts",
    "locations",
    "spool_dir",
    "timeout_ms",
    "chunk_size",
    "clock",
    "logger",
)

#: The event a successful derivative upload is reported on (conventions §6.4).
UPLOAD_EVENT = "media.derivative.uploaded"

#: The event a successful download is reported on, at ``debug`` (conventions §6.2).
DOWNLOAD_EVENT = "storage.object.downloaded"

#: The two events a broken upstream answer is reported on, at ``error``.
DRIFT_EVENT = "storage.upstream_drift"
ACCESS_DENIED_EVENT = "storage.access_denied"


def derivative_key() -> str:
    """Return the thumbnail's derivative key, as the worker builds it.

    Returns:
        The content-addressed ``webp`` key inside the thumbnail location.

    """
    return build_derivative_key(THUMBNAIL_LOCATION, CONTENT_HASH, "webp")


def spool_files(spool_dir: Path) -> list[Path]:
    """Return every file the spool currently holds.

    Args:
        spool_dir: The spool root.

    Returns:
        The files under the root, in a stable order; empty for an absent root.

    """
    return sorted(path for path in spool_dir.rglob("*") if path.is_file())


def resolved(path: Path) -> Path:
    """Return the canonical form of a path, so a symlinked temp root cannot flake a row.

    Args:
        path: The path to canonicalise.

    Returns:
        The resolved path.

    """
    return path.resolve()


def rendered_lines(sink: MemorySink) -> list[str]:
    """Return every recorded line as the JSON a sink would ship.

    Args:
        sink: The recording sink an adapter logged into.

    Returns:
        One serialised record per line, in emission order.

    """
    return [record.model_dump_json() for record in sink.records]


def events(sink: MemorySink) -> list[tuple[str, str]]:
    """Return the ``(level, event)`` pair of every recorded line.

    Args:
        sink: The recording sink an adapter logged into.

    Returns:
        One pair per line, in emission order.

    """
    return [(record.level, record.event) for record in sink.records]


def etag_of(payload: bytes) -> str:
    """Return the ETag the in-process store answers for one body.

    Args:
        payload: The body a ``PUT`` sent.

    Returns:
        The quoted digest the store answers with.

    """
    return f'"{hashlib.sha256(payload).hexdigest()}"'


class TestGetObjectStreams:
    """U1 — the download is streamed into the spool, in bounded reads, with a timeout."""

    async def test_a_ten_megabyte_download_never_holds_more_than_one_chunk(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The spool grows with the wire: at most one chunk of the object is in memory.

        A buffered implementation reads the whole object before it writes anything,
        so the spool stays empty while the store is still sending; that lag is what
        this spec measures, and it is measured from outside the adapter.
        """
        observations: list[tuple[int, int]] = []

        def observe(yielded: int) -> None:
            """Record how much had arrived and how much had reached the spool."""
            observations.append((yielded, spool_bytes(tmp_path)))

        store = FakeObjectStore(observe)
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(LARGE_OBJECT_HASH, "png")
        await harness.store.seed(ORIGINAL_LOCATION, key, LARGE_OBJECT)

        written = await harness.storage.get_object(ORIGINAL_LOCATION, key, "large.png")
        await harness.aclose()

        lags = [yielded - on_disk for yielded, on_disk in observations]
        assert observations, "the store streamed nothing, so the bound was never measured"
        assert max(lags) <= CHUNK_BYTES, (
            f"the spool fell {max(lags)} bytes behind the wire, so the adapter buffered more "
            f"than the configured chunk of {CHUNK_BYTES} bytes"
        )
        assert written.stat().st_size == len(LARGE_OBJECT)
        assert hashlib.sha256(written.read_bytes()).hexdigest() == LARGE_OBJECT_HASH

    async def test_a_get_carries_the_configured_timeout(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """Every call carries a deadline, so a hung store cannot stall the loop."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        deadline = cast("dict[str, float]", store.requests[0].extensions["timeout"])
        assert deadline["read"] == pytest.approx(TIMEOUT_MS / 1000)

    async def test_a_get_addresses_the_resolved_bucket_with_no_query_string(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """Path-style addressing, and no presigned parameter to leak into a log."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        request = store.requests[0]
        assert request.method == "GET"
        assert request.url.scheme == "https"
        assert request.url.host == STORAGE_HOST
        assert request.url.path == f"/{BUCKETS['originals']}/{key}"
        assert request.url.query == b"", "a presigned query string must never be built"
        assert "X-Amz-Signature" not in str(request.url)


class TestPutObject:
    """U2 — the upload signs, states its content type and validates the ETag."""

    async def test_a_put_sends_the_documented_content_type_and_byte_length(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The derivative route accepts one content type; the length is the bytes."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = derivative_key()

        etag = await harness.storage.put_object(
            THUMBNAIL_LOCATION, key, DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE, variant="thumbnail"
        )
        await harness.aclose()

        request = store.requests[0]
        assert request.method == "PUT"
        assert request.url.path == f"/{BUCKETS[THUMBNAIL_LOCATION]}/{key}"
        assert request.url.query == b"", "a presigned query string must never be built"
        assert "X-Amz-Signature" not in str(request.url)
        assert request.headers["content-type"] == DERIVATIVE_CONTENT_TYPE
        assert request.headers["content-length"] == str(len(DERIVATIVE_BYTES))
        assert await harness.store.read(THUMBNAIL_LOCATION, key) == DERIVATIVE_BYTES
        assert etag == etag_of(DERIVATIVE_BYTES)

    async def test_a_put_is_signed_with_the_credential_scope_and_a_clocked_date(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """SigV4 is the header shape the real store accepts; the date comes from the clock."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = derivative_key()

        await harness.storage.put_object(
            THUMBNAIL_LOCATION, key, DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE
        )
        await harness.aclose()

        request = store.requests[0]
        authorization = request.headers["authorization"]
        assert authorization.startswith("AWS4-HMAC-SHA256 Credential=")
        assert f"/{SIGNED_AT[:8]}/eu-west-1/s3/aws4_request" in authorization
        assert "SignedHeaders=" in authorization
        assert "Signature=" in authorization
        assert request.headers["x-amz-date"] == SIGNED_AT
        assert (
            request.headers["x-amz-content-sha256"] == hashlib.sha256(DERIVATIVE_BYTES).hexdigest()
        )
        assert CREDENTIAL_MARKER not in str(request.headers), "the secret never travels in a header"
        assert CREDENTIAL_VALUE not in str(request.headers)

    async def test_a_put_from_a_spooled_file_sends_the_file_bytes(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A derivative that was written to disk is uploaded without a second copy."""
        source = tmp_path / "derivative.webp"
        source.write_bytes(DERIVATIVE_BYTES)
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = derivative_key()

        await harness.storage.put_object(THUMBNAIL_LOCATION, key, source, DERIVATIVE_CONTENT_TYPE)
        stored = await harness.store.read(THUMBNAIL_LOCATION, key)
        await harness.aclose()

        assert stored == DERIVATIVE_BYTES
        assert store.requests[0].headers["content-length"] == str(len(DERIVATIVE_BYTES))

    async def test_a_success_without_an_etag_is_upstream_drift(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A store that answers 200 without a tag has broken its shape, not stored."""
        logger, sink = storage_logger()
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store, logger=logger)
        store.script(ScriptedFailure(status=200))

        with pytest.raises(StorageError) as raised:
            await harness.storage.put_object(
                THUMBNAIL_LOCATION, derivative_key(), DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE
            )
        await harness.aclose()

        assert raised.value.code is ErrorCode.download_failed
        assert raised.value.retryable is True
        assert ("error", DRIFT_EVENT) in events(sink)


class TestEndpointAllowList:
    """U4 — the endpoint host is allow-listed at construction, and a redirect is refused."""

    @pytest.mark.parametrize(
        ("endpoint", "allowed_hosts"),
        [
            (f"https://{UNLISTED_HOST}", ALLOWED_HOSTS),
            (f"http://{STORAGE_HOST}", ALLOWED_HOSTS),
            (f"ftp://{STORAGE_HOST}", ALLOWED_HOSTS),
            (f"https://{STORAGE_HOST}", (UNLISTED_HOST,)),
        ],
        ids=["unlisted-host", "plain-http", "other-scheme", "host-not-in-list"],
    )
    def test_an_endpoint_outside_the_allow_list_is_refused_at_construction(
        self, tmp_path: Path, endpoint: str, allowed_hosts: tuple[str, ...]
    ) -> None:
        """SSRF is stopped where the adapter is built, not where a call is made."""
        with pytest.raises(ConfigError) as raised:
            s3_storage(tmp_path, endpoint=endpoint, allowed_hosts=allowed_hosts)

        message = str(raised.value)
        assert "STORAGE_ENDPOINT" in message or "STORAGE_ALLOWED_HOSTS" in message
        assert CREDENTIAL_MARKER not in message
        assert UNLISTED_HOST not in message

    async def test_a_plain_http_loopback_endpoint_is_accepted_and_used(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The compose store is plain http on loopback; the https rule exempts it."""
        store = FakeObjectStore()
        harness = s3_harness(
            egress_router,
            tmp_path,
            store=store,
            endpoint="http://127.0.0.1:9000",
            allowed_hosts=("127.0.0.1",),
        )
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        assert store.requests[0].url.host == "127.0.0.1"
        assert store.requests[0].url.port == 9000

    async def test_a_redirect_is_refused_rather_than_followed(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A 3xx to an unlisted host would hand the worker's signature to that host."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        store.script(
            ScriptedFailure(
                status=301,
                headers=(("location", f"https://{UNLISTED_HOST}/{BUCKETS['originals']}/{key}"),),
            )
        )

        with pytest.raises(StorageError) as raised:
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        assert raised.value.http_status == 301
        assert raised.value.retryable is False, "a refused hop is not worth another attempt"
        assert len(store.requests) == 1, (
            f"the adapter followed the redirect: {[str(request.url) for request in store.requests]}"
        )
        assert all(request.url.host == STORAGE_HOST for request in store.requests)


class TestLocationMap:
    """U5 — the location map is the only bucket resolution, and an unknown key is fatal."""

    async def test_each_location_addresses_its_own_bucket(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """One key under two locations is two requests to two buckets."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)
        await harness.store.seed(THUMBNAIL_LOCATION, key, b"thumbnail-bytes")

        await harness.storage.get_object(ORIGINAL_LOCATION, key, "one.jpg")
        await harness.storage.get_object(THUMBNAIL_LOCATION, key, "two.jpg")
        await harness.aclose()

        assert [request.url.path.split("/")[1] for request in store.requests] == [
            BUCKETS["originals"],
            BUCKETS["thumbnails"],
        ]

    async def test_an_unknown_location_is_refused_before_a_request_is_built(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The map is closed: a location nobody configured cannot fall back to a bucket."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)

        with pytest.raises(ConfigError) as raised:
            await harness.storage.put_object(
                "branding", derivative_key(), DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE
            )
        await harness.aclose()

        assert "branding" in str(raised.value)
        assert store.requests == []


class TestLoggingNeverCarriesTheKey:
    """U6 — the never-log list holds at the port, whatever the call did."""

    async def test_no_line_carries_the_key_the_url_a_query_or_a_credential(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A log line identifies an object by its hash prefix, never by its key."""
        logger, sink = storage_logger()
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store, logger=logger)
        key = derivative_key()
        original = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, original, SMALL_OBJECT)

        await harness.storage.get_object(ORIGINAL_LOCATION, original, "original.jpg")
        await harness.storage.put_object(
            THUMBNAIL_LOCATION, key, DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE, variant="thumbnail"
        )
        store.script(ScriptedFailure(status=403, body=error_body("AccessDenied", "Access Denied")))
        with pytest.raises(StorageError):
            await harness.storage.get_object(ORIGINAL_LOCATION, original, "denied.jpg")
        await harness.aclose()

        assert sink.records, "the adapter logged nothing, so nothing was proven"
        for line in rendered_lines(sink):
            assert key not in line
            assert original not in line
            assert "https://" not in line and "http://" not in line
            assert "?" not in line, "a query string must never reach a log line"
            assert CREDENTIAL_MARKER not in line
            assert "X-Amz" not in line
            assert "authorization" not in line.lower()

    async def test_the_upload_line_carries_the_key_prefix_and_the_variant(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The derivative is named by its variant and the key's hash prefix."""
        logger, sink = storage_logger()
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store, logger=logger)
        key = derivative_key()

        await harness.storage.put_object(
            THUMBNAIL_LOCATION, key, DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE, variant="thumbnail"
        )
        await harness.aclose()

        uploads = [record for record in sink.records if record.event == UPLOAD_EVENT]
        assert len(uploads) == 1, f"expected one {UPLOAD_EVENT} line, got {events(sink)}"
        line = uploads[0].model_dump()
        assert uploads[0].level == "info"
        assert line.get("objectKeyHash") == object_key_hash(key)
        assert line.get("variant") == "thumbnail"

    async def test_the_download_line_carries_the_key_prefix_and_the_location(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The download is named by its location and the key's hash prefix, at debug."""
        logger, sink = storage_logger()
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store, logger=logger)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        downloads = [record for record in sink.records if record.event == DOWNLOAD_EVENT]
        assert len(downloads) == 1, f"expected one {DOWNLOAD_EVENT} line, got {events(sink)}"
        line = downloads[0].model_dump()
        assert downloads[0].level == "debug"
        assert line.get("objectKeyHash") == object_key_hash(key)
        assert line.get("locationKey") == ORIGINAL_LOCATION


class TestErrorClassification:
    """U7-U8 — the S3 error body is parsed once, and every failure is classified."""

    @pytest.mark.parametrize(
        ("failure", "code", "retryable", "upstream_code"),
        [
            pytest.param("transport", ErrorCode.download_failed, True, None, id="transport"),
            pytest.param(
                ScriptedFailure(
                    status=503, body=error_body("SlowDown", "Reduce your request rate.")
                ),
                ErrorCode.download_failed,
                True,
                "SlowDown",
                id="slow-down",
            ),
            pytest.param(
                ScriptedFailure(
                    status=500, body=error_body("InternalError", "We encountered an error.")
                ),
                ErrorCode.download_failed,
                True,
                "InternalError",
                id="server-error",
            ),
            pytest.param(
                ScriptedFailure(
                    status=404, body=error_body("NoSuchKey", "The key does not exist.")
                ),
                ErrorCode.corrupt_image,
                False,
                "NoSuchKey",
                id="not-found-terminal",
            ),
            pytest.param(
                ScriptedFailure(status=403, body=error_body("AccessDenied", "Access Denied")),
                ErrorCode.internal_error,
                False,
                "AccessDenied",
                id="access-denied",
            ),
        ],
    )
    async def test_a_failed_download_is_classified_for_the_scheduler(
        self,
        egress_router: MockRouter,
        tmp_path: Path,
        failure: object,
        code: ErrorCode,
        retryable: bool,
        upstream_code: str | None,
    ) -> None:
        """A transient failure retries; a missing object is terminal; a credential is not."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)
        store.script(
            ScriptedFailure(
                status=0,
                raise_immediately=httpx.ConnectError("the store refused the connection"),
            )
            if failure == "transport"
            else cast("ScriptedFailure", failure)
        )

        with pytest.raises(StorageError) as raised:
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        assert raised.value.code is code
        assert raised.value.retryable is retryable
        assert raised.value.upstream_code == upstream_code

    async def test_a_well_formed_error_body_is_parsed_into_the_documented_shape(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The provider's code and status are what an operator sees, not an XML blob."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        store.script(
            ScriptedFailure(status=503, body=error_body("SlowDown", "Reduce your request rate."))
        )

        with pytest.raises(StorageError) as raised:
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        assert raised.value.upstream_code == "SlowDown"
        assert raised.value.http_status == 503
        assert str(raised.value)

    async def test_a_broken_error_body_is_logged_as_drift_and_stays_retryable(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A body outside the pinned shape is drift: log it once, retry the call."""
        logger, sink = storage_logger()
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store, logger=logger)
        key = build_object_key(CONTENT_HASH, "jpg")
        store.script(ScriptedFailure(status=503, body=b"<html>not-an-s3-error</html>"))

        with pytest.raises(StorageError) as raised:
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        drift = [pair for pair in events(sink) if pair == ("error", DRIFT_EVENT)]
        assert len(drift) == 1
        assert raised.value.code is ErrorCode.download_failed
        assert raised.value.retryable is True
        assert raised.value.upstream_code is None

    async def test_an_access_denied_is_logged_at_error(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A refused credential is a configuration failure, and it must be visible."""
        logger, sink = storage_logger()
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store, logger=logger)
        key = build_object_key(CONTENT_HASH, "jpg")
        store.script(ScriptedFailure(status=403, body=error_body("AccessDenied", "Access Denied")))

        with pytest.raises(StorageError) as raised:
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        assert ("error", ACCESS_DENIED_EVENT) in events(sink)
        assert raised.value.retryable is False

    async def test_the_failure_message_carries_no_url_bucket_or_key(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """An operator fixes a failure by its location and hash prefix, not by its key."""
        logger, _sink = storage_logger()
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store, logger=logger)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)
        store.script(
            ScriptedFailure(status=503, body=error_body("SlowDown", "Reduce your request rate."))
        )

        with pytest.raises(StorageError) as raised:
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.aclose()

        message = str(raised.value)
        assert key not in message
        assert BUCKETS["originals"] not in message
        assert STORAGE_HOST not in message
        assert "http" not in message


class TestSpoolWriteIsAtomic:
    """U9 — the destination appears complete, and no temporary file survives a failure."""

    async def test_the_destination_appears_only_when_the_object_is_complete(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A reader never observes a half-written object under the final name."""
        destination = tmp_path / "atomic" / "large.png"
        observations: list[tuple[bool, int]] = []

        def observe(_yielded: int) -> None:
            """Record whether the destination exists and how many files the spool holds."""
            observations.append((destination.exists(), len(spool_files(tmp_path))))

        store = FakeObjectStore(observe)
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(LARGE_OBJECT_HASH, "png")
        await harness.store.seed(ORIGINAL_LOCATION, key, LARGE_OBJECT)

        written = await harness.storage.get_object(ORIGINAL_LOCATION, key, "atomic/large.png")
        await harness.aclose()

        assert observations, "the store streamed nothing, so the write was never watched"
        assert [seen for seen, _files in observations] == [False] * len(observations), (
            "the destination existed while the object was still arriving"
        )
        assert max(files for _seen, files in observations) >= 1, (
            "no temporary file was ever created, so the write was not staged"
        )
        assert written.exists()
        assert [path.name for path in spool_files(tmp_path)] == ["large.png"]

    async def test_a_transfer_that_breaks_mid_body_leaves_the_spool_empty(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A dropped connection must not leave a partial object behind."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(LARGE_OBJECT_HASH, "png")
        store.script(ScriptedFailure(status=200, raise_after=200_000))

        with pytest.raises(StorageError) as raised:
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "broken.png")
        await harness.aclose()

        assert raised.value.code is ErrorCode.download_failed
        assert raised.value.retryable is True
        assert spool_files(tmp_path) == [], (
            f"a failed transfer left {[path.name for path in spool_files(tmp_path)]} behind"
        )
        assert spool_bytes(tmp_path) == 0

    async def test_a_refused_status_leaves_the_spool_empty(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A 5xx never opened a destination, so nothing is left to clean up."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        store.script(ScriptedFailure(status=500, body=error_body("InternalError", "broken")))

        with pytest.raises(StorageError):
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "refused.jpg")
        await harness.aclose()

        assert spool_files(tmp_path) == []


class TestSpoolContainment:
    """U11 — the spool is the only writable path, decided after normalisation."""

    async def test_a_destination_outside_the_spool_is_refused_before_a_request(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A caller cannot name a path outside the one writable mount."""
        escape = tmp_path.parent / "escaped-object.jpg"
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        with pytest.raises(SpoolPathRefused):
            await harness.storage.get_object(ORIGINAL_LOCATION, key, escape)
        await harness.aclose()

        assert store.requests == []
        assert not escape.exists()

    async def test_a_relative_destination_lands_under_the_spool(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A spool-relative name is resolved inside the root, never beside it."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        written = await harness.storage.get_object(ORIGINAL_LOCATION, key, "nested/download.jpg")
        await harness.aclose()

        assert written == resolved(tmp_path) / "nested" / "download.jpg"
        assert written.read_bytes() == SMALL_OBJECT

    async def test_an_absolute_destination_inside_the_spool_is_accepted(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A caller that already holds an absolute spool path must not be refused."""
        destination = tmp_path / "nested" / "absolute.jpg"
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        written = await harness.storage.get_object(ORIGINAL_LOCATION, key, destination)
        await harness.aclose()

        assert written == resolved(destination)
        assert written.read_bytes() == SMALL_OBJECT
        assert written.is_relative_to(resolved(tmp_path))

    async def test_a_destination_that_normalises_outside_the_spool_is_refused(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The check runs on the normalised path, so ``..`` cannot launder a name."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        with pytest.raises(SpoolPathRefused):
            await harness.storage.get_object(ORIGINAL_LOCATION, key, "../escaped.jpg")
        await harness.aclose()

        assert store.requests == []


class TestKeyRefusalBeforeTheWire:
    """U3 — a crafted key is refused before any request is built."""

    @pytest.mark.parametrize(
        "crafted_key",
        [
            f"images/../{CONTENT_HASH}.jpg",
            f"/images/{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH}\x00.jpg",
            f"images\\{CONTENT_HASH}.jpg",
            f"images/{CONTENT_HASH}.bin",
            f"images/{CONTENT_HASH}.jpg.exe",
            f"{CONTENT_HASH}/v1.jpg",
            "",
        ],
        ids=[
            "dot-dot",
            "leading-slash",
            "nul-byte",
            "backslash",
            "not-an-image",
            "second-dot",
            "schema-illustration",
            "empty",
        ],
    )
    async def test_a_crafted_key_never_builds_a_request(
        self, egress_router: MockRouter, tmp_path: Path, crafted_key: str
    ) -> None:
        """The refusal happens before signing, so no credential reaches a crafted URL."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)

        with pytest.raises(ObjectKeyRefused):
            await harness.storage.get_object(ORIGINAL_LOCATION, crafted_key, "crafted.jpg")
        await harness.aclose()

        assert store.requests == []

    async def test_a_crafted_key_is_refused_even_when_the_store_holds_it(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The guard is the adapter's, not the store's: a seeded crafted key is unreachable.

        The object is seeded out of band, exactly as ``FakeStoreView`` seeds any
        other, so the refusal cannot be an artefact of the object being absent.
        """
        crafted = f"images/../{CONTENT_HASH}.jpg"
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        await harness.store.seed(ORIGINAL_LOCATION, crafted, SMALL_OBJECT)

        with pytest.raises(ObjectKeyRefused):
            await harness.storage.get_object(ORIGINAL_LOCATION, crafted, "crafted.jpg")
        await harness.aclose()

        assert store.requests == []
        assert spool_files(tmp_path) == []

    async def test_a_crafted_key_never_builds_an_upload_request(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """The write arm is guarded by the same refusal as the read arm."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)

        with pytest.raises(ObjectKeyRefused):
            await harness.storage.put_object(
                THUMBNAIL_LOCATION,
                f"thumbnails/../{CONTENT_HASH}.webp",
                DERIVATIVE_BYTES,
                "image/webp",
            )
        await harness.aclose()

        assert store.requests == []


class TestClientLifecycle:
    """U10 — every request is timed, and the client is drained on shutdown."""

    async def test_both_arms_carry_the_configured_timeout(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A download and an upload are both bounded by the one setting."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        await harness.storage.get_object(ORIGINAL_LOCATION, key, "original.jpg")
        await harness.storage.put_object(
            THUMBNAIL_LOCATION, derivative_key(), DERIVATIVE_BYTES, DERIVATIVE_CONTENT_TYPE
        )
        await harness.aclose()

        deadlines = [
            cast("dict[str, float]", request.extensions["timeout"])["read"]
            for request in store.requests
        ]
        assert deadlines == [pytest.approx(TIMEOUT_MS / 1000)] * 2

    async def test_the_close_is_idempotent_and_a_later_call_rebuilds_the_client(
        self, egress_router: MockRouter, tmp_path: Path
    ) -> None:
        """A closed client is never reused, and the boot may close twice."""
        store = FakeObjectStore()
        harness = s3_harness(egress_router, tmp_path, store=store)
        key = build_object_key(CONTENT_HASH, "jpg")
        await harness.store.seed(ORIGINAL_LOCATION, key, SMALL_OBJECT)

        await harness.storage.get_object(ORIGINAL_LOCATION, key, "first.jpg")
        first = await harness.aclose()
        second = await harness.aclose()
        written = await harness.storage.get_object(ORIGINAL_LOCATION, key, "second.jpg")
        await harness.aclose()

        assert first is None
        assert second is None
        assert written.read_bytes() == SMALL_OBJECT
        assert len(store.requests) == 2


class TestConstructorSeams:
    """U10-seam — every seam is keyword-only, so no global wears a parameter's clothes."""

    def test_the_adapter_takes_every_seam_as_a_keyword(self) -> None:
        """A seam a caller cannot name would be a module-level default."""
        parameters = inspect.signature(S3Storage.__init__).parameters

        for name in REQUIRED_SEAMS:
            assert name in parameters, f"S3Storage.__init__ must take {name!r}"
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY, (
                f"{name!r} must be keyword-only, so a caller cannot pass a seam by position"
            )

    def test_a_refused_key_and_a_refused_path_are_bad_arguments(self) -> None:
        """Both refusals are a caller's mistake, so a caller may catch them as values."""
        assert issubclass(ObjectKeyRefused, ValueError)
        assert issubclass(SpoolPathRefused, ValueError)
        assert not issubclass(SpoolPathRefused, StorageError), (
            "a spool refusal is a bad argument, not a storage failure to report"
        )

    def test_the_adapter_module_bakes_no_endpoint_into_a_constant(self) -> None:
        """The endpoint is a constructor argument, never a module-level constant.

        The module's own text is read, not ``inspect.getsource(S3Storage)``: a
        module-level constant lives outside the class body, so a class-only
        inspection could not see the default this row exists to forbid.
        """
        source = Path(inspect.getfile(S3Storage)).read_text(encoding="utf-8")

        assert STORAGE_HOST not in source, (
            "the configured endpoint host must not appear in the adapter module: "
            "the endpoint is a required constructor seam (conventions §7)"
        )
        assert ENDPOINT not in source
