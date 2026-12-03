"""The S3-compatible adapter: signed, streamed and classified at the wire.

Contract: the schema's §11.2 (a logical ``locationKey`` resolves to a provider,
bucket and region through configuration, and the object key is content-addressed)
and `docs/CONVENTIONS.md` §3 (a unit spec substitutes ``respx``), §6 (the level
policy and the event names), §7 (every I/O call carries a timeout and the spool
is the only local state), §8.1 (the error taxonomy) and §9 (an allow-listed
endpoint, a derived key and a closed format list — the SSRF and traversal
boundaries this module exists for).

The adapter speaks ``httpx`` so a spec can intercept the signed request the store
receives (ADR-0012), and it signs with SigV4 on the headers so no presigned query
string is ever built. The endpoint host is checked **at construction** against
``STORAGE_ALLOWED_HOSTS`` and the scheme is https, except a plain-http loopback
endpoint, which the compose store needs. A caller-supplied key is validated
before any request exists; a redirect is refused rather than followed, so the
worker's signature never reaches an unlisted host.

Every download streams into the spool in ``chunk_size`` reads and is renamed into
place only when complete; every failure is one ``StorageError`` carrying the
taxonomy code, the effective retryable flag and the provider's own code.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, urlsplit

import httpx

from openpic_worker.adapters.storage.keys import (
    destination_path,
    object_key_hash,
    resolve_bucket,
    validate_object_key,
)
from openpic_worker.config.errors import ConfigError
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.ports.storage import StorageError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import SecretStr

    from openpic_worker.logging.port import Logger
    from openpic_worker.runtime.clock import Clock

__all__ = ["DEFAULT_CHUNK_BYTES", "S3Storage"]

#: The provider value a caller records beside a location.
_PROVIDER = "s3"

#: The default streaming read size when the factory builds the adapter.
DEFAULT_CHUNK_BYTES = 64 * 1024

#: The events a successful call and a broken answer are reported on (conventions §6.4).
_DOWNLOADED_EVENT = "storage.object.downloaded"
_UPLOADED_EVENT = "media.derivative.uploaded"
_STORED_EVENT = "storage.object.uploaded"
_DRIFT_EVENT = "storage.upstream_drift"
_ACCESS_DENIED_EVENT = "storage.access_denied"

#: The statuses the classification branches on.
_HTTP_OK_MIN = 200
_HTTP_OK_MAX = 300
_HTTP_FORBIDDEN = 403
_HTTP_NOT_FOUND = 404
_HTTP_SERVER_ERROR = 500
_THROTTLED_STATUSES = frozenset({408, 429})

#: The reasons a construction refusal states; they name a setting, never a value.
_HTTPS_REASON = "must be an https URL or a plain-http loopback URL"
_ALLOWED_HOST_REASON = "must list the endpoint host"

#: The operator messages; none carries a URL, a bucket, a key or a credential.
_ANSWER_FAILED = "storage {operation} failed: the store answered status {status}"
_TRANSPORT_DOWNLOAD = "storage download failed: the transport could not complete the transfer"
_TRANSPORT_UPLOAD = "storage upload failed: the transport could not complete the transfer"
_MISSING_ETAG = "storage upload failed: the store answered success without an entity tag"

#: SigV4 constants.
_ALGORITHM = "AWS4-HMAC-SHA256"
_SERVICE = "s3"
_REQUEST_TYPE = "aws4_request"
_SIGNED_HEADERS = "host;x-amz-content-sha256;x-amz-date"
_EMPTY_PAYLOAD_SHA256 = hashlib.sha256(b"").hexdigest()

#: The one field the S3 ``<Error>`` body is parsed for; the body is never logged.
_ERROR_CODE = re.compile(r"<Code>([^<]{1,128})</Code>")


class S3Storage:
    """The S3-compatible store behind the storage port.

    Every seam is keyword-only, so no client, clock, sink, credential or path is
    reachable as module-level state (conventions §3, §7).
    """

    def __init__(
        self,
        *,
        endpoint: str,
        region: str,
        access_key_id: SecretStr,
        secret_access_key: SecretStr,
        allowed_hosts: tuple[str, ...],
        locations: Mapping[str, str],
        spool_dir: Path,
        timeout_ms: int,
        chunk_size: int,
        clock: Clock,
        logger: Logger,
    ) -> None:
        """Check the endpoint, then bind the seams the caller owns.

        Args:
            endpoint: The store's endpoint (``STORAGE_ENDPOINT``).
            region: The signing region (``STORAGE_REGION``).
            access_key_id: The public half of the credential pair.
            secret_access_key: The secret half; never logged.
            allowed_hosts: The allow-list (``STORAGE_ALLOWED_HOSTS``).
            locations: The logical location to physical bucket map (schema §11.2).
            spool_dir: The one writable directory (``SPOOL_DIR``).
            timeout_ms: The deadline of one store call (``STORAGE_TIMEOUT_MS``).
            chunk_size: The streaming read size.
            clock: The clock the signature date is read from.
            logger: The port the adapter logs through.

        Raises:
            ConfigError: When the endpoint is not https (or plain-http loopback),
                or its host is not on the allow-list.

        """
        _check_endpoint(endpoint, allowed_hosts)
        self._endpoint = endpoint.rstrip("/")
        self._region = region
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key
        self._locations = dict(locations)
        self._spool_dir = spool_dir.resolve()
        self._spool_dir.mkdir(parents=True, exist_ok=True)
        self._timeout_seconds = max(1, timeout_ms) / 1000
        self._chunk_size = max(1, chunk_size)
        self._clock = clock
        self._logger = logger
        self._client: httpx.AsyncClient | None = None
        self.provider = _PROVIDER

    async def get_object(self, location_key: str, object_key: str, destination: str | Path) -> Path:
        """Stream one object into the spool and return its resolved path.

        Args:
            location_key: The logical location the object lives in.
            object_key: The validated object key.
            destination: A spool-relative name or an absolute spool path.

        Returns:
            The resolved path inside the spool.

        Raises:
            ObjectKeyRefused: When the key is outside the sanctioned grammar.
            SpoolPathRefused: When the destination normalises outside the spool.
            ConfigError: When the location is not configured.
            StorageError: When the store could not deliver the object.

        """
        validate_object_key(object_key)
        bucket = resolve_bucket(self._locations, location_key)
        target = destination_path(self._spool_dir, destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        url = self._url(bucket, object_key)
        headers = self._signed_headers("GET", url, _EMPTY_PAYLOAD_SHA256)
        staging: Path | None = None

        try:
            async with self._http().stream(
                "GET", url, headers=headers, timeout=self._timeout_seconds
            ) as response:
                if not _is_success(response.status_code):
                    body = await response.aread()
                    failure = self._classified(
                        response.status_code, body, object_key, operation="download"
                    )
                    raise failure
                staged = self._staging_path()
                staging = staged
                with staged.open("wb") as handle:
                    async for chunk in response.aiter_bytes(self._chunk_size):
                        handle.write(chunk)
            staged.replace(target)
            staging = None
        except httpx.HTTPError as failure:
            raise StorageError(ErrorCode.download_failed, _TRANSPORT_DOWNLOAD) from failure
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)

        self._logger.debug(
            _DOWNLOADED_EVENT,
            objectKeyHash=object_key_hash(object_key),
            locationKey=location_key,
        )
        return target

    async def put_object(
        self,
        location_key: str,
        object_key: str,
        source: bytes | Path,
        content_type: str,
        *,
        variant: str | None = None,
    ) -> str:
        """Store one object, signing the request, and return the store's ETag.

        Args:
            location_key: The logical location to write into.
            object_key: The validated object key.
            source: The bytes, or a spooled file, to upload.
            content_type: The MIME type the store records.
            variant: The derivative variant, for the upload log line.

        Returns:
            The store's ETag, which is opaque to the caller.

        Raises:
            ObjectKeyRefused: When the key is outside the sanctioned grammar.
            ConfigError: When the location is not configured.
            StorageError: When the store refused the upload or answered drift.

        """
        validate_object_key(object_key)
        bucket = resolve_bucket(self._locations, location_key)
        payload = await asyncio.to_thread(source.read_bytes) if isinstance(source, Path) else source
        url = self._url(bucket, object_key)
        headers = self._signed_headers("PUT", url, hashlib.sha256(payload).hexdigest())
        headers["content-type"] = content_type

        try:
            response = await self._http().put(
                url, content=payload, headers=headers, timeout=self._timeout_seconds
            )
        except httpx.HTTPError as failure:
            raise StorageError(ErrorCode.download_failed, _TRANSPORT_UPLOAD) from failure

        if not _is_success(response.status_code):
            failure = self._classified(
                response.status_code, response.content, object_key, operation="upload"
            )
            raise failure

        raw_etag = response.headers.get("etag")
        if not raw_etag:
            self._logger.error(_DRIFT_EVENT, objectKeyHash=object_key_hash(object_key))
            raise StorageError(ErrorCode.download_failed, _MISSING_ETAG)

        key_hash = object_key_hash(object_key)
        if variant is None:
            self._logger.debug(_STORED_EVENT, objectKeyHash=key_hash, locationKey=location_key)
        else:
            self._logger.info(
                _UPLOADED_EVENT,
                objectKeyHash=key_hash,
                locationKey=location_key,
                variant=variant,
            )
        return str(raw_etag)

    async def aclose(self) -> None:
        """Drain the client; idempotent, so the boot may close it twice."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _http(self) -> httpx.AsyncClient:
        """Return the client, built on first use so an idle adapter owns no socket."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout_seconds,
                follow_redirects=False,
            )
        return self._client

    def _url(self, bucket: str, object_key: str) -> str:
        """Return the path-style URL: endpoint, bucket, key and no query string.

        Args:
            bucket: The physical bucket the location resolved to.
            object_key: The validated object key.

        Returns:
            The URL a request is built from.

        """
        return f"{self._endpoint}/{bucket}/{object_key}"

    def _staging_path(self) -> Path:
        """Create and return a staging file inside the spool root.

        Returns:
            The staged file the body is written to before it is renamed.

        """
        with tempfile.NamedTemporaryFile(
            dir=self._spool_dir, prefix=".part-", suffix=".tmp", delete=False
        ) as handle:
            return Path(handle.name)

    def _signed_headers(self, method: str, url: str, payload_hash: str) -> dict[str, str]:
        """Return the SigV4 headers for one request, signed on the headers.

        Args:
            method: The HTTP method the signature covers.
            url: The path-style URL the request addresses.
            payload_hash: The hex SHA-256 of the body.

        Returns:
            ``x-amz-date``, ``x-amz-content-sha256`` and ``authorization``.

        """
        parts = urlsplit(url)
        amz_date = self._clock.now().strftime("%Y%m%dT%H%M%SZ")
        date_stamp = amz_date[:8]
        scope = f"{date_stamp}/{self._region}/{_SERVICE}/{_REQUEST_TYPE}"
        canonical_headers = (
            f"host:{parts.netloc}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n"
        )
        canonical_request = "\n".join(
            [
                method,
                quote(parts.path, safe="/-_.~"),
                "",
                canonical_headers,
                _SIGNED_HEADERS,
                payload_hash,
            ]
        )
        string_to_sign = "\n".join(
            [
                _ALGORITHM,
                amz_date,
                scope,
                hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
            ]
        )
        signing_key = _signing_key(
            self._secret_access_key.get_secret_value(), date_stamp, self._region
        )
        signature = hmac.new(
            signing_key, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        authorization = (
            f"{_ALGORITHM} Credential={self._access_key_id.get_secret_value()}/{scope}, "
            f"SignedHeaders={_SIGNED_HEADERS}, Signature={signature}"
        )
        return {
            "x-amz-date": amz_date,
            "x-amz-content-sha256": payload_hash,
            "authorization": authorization,
        }

    def _classified(
        self, status: int, body: bytes, object_key: str, *, operation: str
    ) -> StorageError:
        """Classify one non-success answer, logging drift or a refused credential.

        Args:
            status: The status the store answered.
            body: The answer's body, parsed for the provider's own code.
            object_key: The key the call addressed, for the log prefix only.
            operation: ``download`` or ``upload``, for the operator message.

        Returns:
            The classified failure.

        """
        upstream = _upstream_code(body)
        if body and upstream is None:
            self._logger.error(_DRIFT_EVENT, objectKeyHash=object_key_hash(object_key))
        if status == _HTTP_FORBIDDEN:
            self._logger.error(_ACCESS_DENIED_EVENT, objectKeyHash=object_key_hash(object_key))
        code, retryable = _classify_status(status)
        message = _ANSWER_FAILED.format(operation=operation, status=status)
        if upstream is not None:
            message = f"{message} (upstream {upstream})"
        return StorageError(
            code,
            message,
            retryable=retryable,
            upstream_code=upstream,
            http_status=status,
        )


def _check_endpoint(endpoint: str, allowed_hosts: tuple[str, ...]) -> None:
    """Refuse an endpoint outside the https-or-loopback rule or the allow-list.

    Args:
        endpoint: The configured endpoint (``STORAGE_ENDPOINT``).
        allowed_hosts: The configured allow-list (``STORAGE_ALLOWED_HOSTS``).

    Raises:
        ConfigError: When the scheme, the host or the allow-list is unusable,
            naming the setting and never the value.

    """
    parsed = urlsplit(endpoint)
    host = parsed.hostname or ""
    usable_scheme = parsed.scheme == "https" or (parsed.scheme == "http" and _is_loopback(host))
    if not host or not usable_scheme:
        raise ConfigError([("STORAGE_ENDPOINT", _HTTPS_REASON)])
    if host not in allowed_hosts:
        raise ConfigError([("STORAGE_ALLOWED_HOSTS", _ALLOWED_HOST_REASON)])


def _is_loopback(host: str) -> bool:
    """Return whether a host is a loopback name or address.

    Args:
        host: The host part of the endpoint.

    Returns:
        True for ``localhost`` and every loopback IP literal.

    """
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_success(status: int) -> bool:
    """Return whether a status is the 2xx range a success occupies.

    Args:
        status: The status the store answered.

    Returns:
        True for 200-299.

    """
    return _HTTP_OK_MIN <= status < _HTTP_OK_MAX


def _classify_status(status: int) -> tuple[ErrorCode, bool]:
    """Map one failed status to a taxonomy code and its effective retryable flag.

    Args:
        status: The status the store answered.

    Returns:
        ``download_failed`` and retryable for a transport-shaped failure, the
        terminal ``corrupt_image`` for an absent object, and the terminal
        ``internal_error`` override for a refused credential or a redirect.

    """
    if status >= _HTTP_SERVER_ERROR or status in _THROTTLED_STATUSES:
        return ErrorCode.download_failed, True
    if status == _HTTP_NOT_FOUND:
        return ErrorCode.corrupt_image, False
    return ErrorCode.internal_error, False


def _upstream_code(body: bytes) -> str | None:
    """Return the S3 ``<Code>`` of an error body, or ``None`` when it has none.

    Args:
        body: The answer's body, which is never logged.

    Returns:
        The provider's code when the body carries exactly one well-formed field.

    """
    match = _ERROR_CODE.search(body.decode("utf-8", "replace"))
    return str(match.group(1)) if match is not None else None


def _signing_key(secret_access_key: str, date_stamp: str, region: str) -> bytes:
    """Derive the SigV4 signing key for one day and region.

    Args:
        secret_access_key: The secret half of the credential pair.
        date_stamp: The ``YYYYMMDD`` part of the request date.
        region: The signing region.

    Returns:
        The derived key.

    """
    key = f"AWS4{secret_access_key}".encode()
    for part in (date_stamp, region, _SERVICE, _REQUEST_TYPE):
        key = hmac.new(key, part.encode("utf-8"), hashlib.sha256).digest()
    return key
