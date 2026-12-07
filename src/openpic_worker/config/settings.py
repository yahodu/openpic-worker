"""The worker's twelve-factor settings (docs/CONVENTIONS.md §7 and §9).

Every knob and secret arrives from the environment, is bounded and typed, and
is validated once before the first claim. A value that changes a matching
decision is not here: conventions §7 reads those from the config channel.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from openpic_worker.config.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic.fields import FieldInfo

__all__ = ["LEASE_MINUTES_BOUNDS", "ConfigError", "Settings", "load_settings"]

#: API Contract §5.1.1: ``leaseMinutes`` is 1-60. That bound belongs to the
#: config channel, so it is a constant here and never an environment field.
LEASE_MINUTES_BOUNDS = (1, 60)

_HTTPS_SCHEME = "https"
_HTTP_SCHEME = "http"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1"})
#: A bare hostname or IPv4 literal: no scheme, port, path or wildcard.
_HOST_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?")
#: The reasons a validator states; kept here so no raise carries a literal.
_HOST_ENTRY_REASON = "must be a bare host: no scheme, port, path or wildcard"
_HTTPS_REASON = "must be an https URL or a plain-http loopback URL"
#: Inclusive bounds of a TCP port, in port numbers.
_PORT_BOUNDS = (1, 65_535)
_PORT_REASON = f"must use a port within {_PORT_BOUNDS[0]}-{_PORT_BOUNDS[1]}"
_HOST_REASON = "must name a host: not empty and no whitespace"
_ABSOLUTE_PATH_REASON = "must be an absolute path"

#: Inclusive bounds of every integer field: ``(minimum, maximum)`` in the unit
#: ``.env.example`` documents. One table feeds both the field and its error.
_INTEGER_BOUNDS: dict[str, tuple[int, int]] = {
    "MAX_CONCURRENCY": (1, 512),
    "CLAIM_BATCH_MAX": (1, 1000),
    "IDLE_MAX_BACKOFF_MS": (0, 600_000),
    "QUEUE_PAUSE_DEPTH": (0, 1_000_000),
    "SHUTDOWN_GRACE_SECONDS": (1, 300),
    "SPOOL_MAX_BYTES": (1_048_576, 107_374_182_400),
    "SPOOL_MAX_AGE_SECONDS": (0, 86_400),
    "QUEUE_TIMEOUT_MS": (1, 300_000),
    "STORAGE_TIMEOUT_MS": (1, 300_000),
    "INTERNAL_API_TIMEOUT_MS": (1, 300_000),
    "HEARTBEAT_SECONDS": (1, 300),
    "RETRY_BASE_DELAY_MS": (1, 60_000),
    "RETRY_JITTER_MS": (0, 60_000),
    "LOG_SINK_BATCH_SIZE": (1, 1000),
    "LOG_SINK_QUEUE_MAX": (1, 100_000),
    "LOG_SINK_TIMEOUT_MS": (1, 300_000),
    "LOG_SINK_RETRY_BUDGET": (0, 10),
    "COMPUTE_TIMEOUT_SECONDS": (1, 86_400),
    "COMPUTE_RETRIES": (0, 10),
    "COMPUTE_GRACE_SECONDS": (1, 3600),
    "COMPUTE_DISK_GB": (1, 10_000),
    "INCREMENTAL_LOOKBACK_SECONDS": (0, 86_400),
    "THUMBNAIL_LONG_EDGE": (64, 4096),
    "THUMBNAIL_START_QUALITY": (1, 100),
    "THUMBNAIL_MIN_QUALITY": (1, 100),
    "THUMBNAIL_QUALITY_STEP": (1, 50),
    "THUMBNAIL_TARGET_MAX_BYTES": (1024, 10_485_760),
    "THUMBNAIL_PROCESSOR_VERSION": (1, 1000),
    "WATERMARK_OPACITY": (1, 100),
    "WATERMARK_SCALE": (1, 100),
    "WATERMARK_VERSION": (1, 1000),
    "SELFIE_MIN_FACE_PIXELS": (1, 4096),
}

#: Inclusive bounds of every score field: the unit interval, in the unit
#: ``.env.example`` documents. A score is a fraction of one, so a value above
#: 1.0 or below 0.0 is a boot error instead of a gate that refuses every selfie.
_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "SELFIE_MIN_BLUR_SCORE": (0.0, 1.0),
    "SELFIE_BRIGHTNESS_MIN": (0.0, 1.0),
    "SELFIE_BRIGHTNESS_MAX": (0.0, 1.0),
}

#: A matching decision in its environment spelling, mapped to the dotted key the
#: boot error names. The lookup key drops underscores, so every spelling of the
#: MongoDB knob (``MAX_ATTEMPTS``, ``maxAttempts``) is refused (conventions §7).
_MATCHING_DECISION_ENVIRONMENT_NAMES: dict[str, str] = {
    "thresholds": "THRESHOLDS",
    "matchlimit": "MATCH_LIMIT",
    "mindetscore": "MIN_DET_SCORE",
    "exactsearch": "EXACT_SEARCH",
    "activespacekey": "ACTIVE_SPACE_KEY",
    "leaseminutes": "LEASE_MINUTES",
    "maxattempts": "MAX_ATTEMPTS",
    "pauserequested": "PAUSE_REQUESTED",
}


def _range(environment_name: str) -> FieldInfo:
    """Return the pydantic range metadata for a bounded integer key.

    ``Field`` is untyped in pydantic's own annotations, so the cast restores the
    type it returns at runtime.

    Args:
        environment_name: The environment key the range belongs to.

    Returns:
        The field metadata carrying both inclusive bounds.

    """
    lower, upper = _INTEGER_BOUNDS[environment_name]
    return cast("FieldInfo", Field(ge=lower, le=upper))


def _score_range(environment_name: str) -> FieldInfo:
    """Return the pydantic range metadata for a score key in the unit interval.

    Args:
        environment_name: The environment key the domain belongs to.

    Returns:
        The field metadata carrying both inclusive ends of the unit interval.

    """
    lower, upper = _FLOAT_BOUNDS[environment_name]
    return cast("FieldInfo", Field(ge=lower, le=upper))


def _normalized(name: str) -> str:
    """Return the comparison form of a knob name.

    Args:
        name: An environment or MongoDB spelling of a knob.

    Returns:
        The lowercase name with its underscores removed.

    """
    return name.replace("_", "").lower()


# One module-level config, so the frozen contract is declared once.
_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")

#: The default operator-provisioned secret *name* (conventions §9): a name is not
#: a credential, which is why it may carry a default where the value may not.
_PROVISIONED_NAME = "openpic-worker-secrets"


class Settings(BaseModel):
    """The validated worker environment, frozen (docs/CONVENTIONS.md §7, §9).

    Every credential is a ``SecretStr``, so no ``repr``, dump, JSON document or
    log line can render it. Every integer is bounded, every provider selector is
    a closed ``Literal``, and a matching decision is deliberately absent: those
    read from MongoDB ``platformSettings`` and ``faceModels`` instead.
    """

    model_config = _MODEL_CONFIG

    # Worker lifecycle
    app_env: Literal["development", "staging", "production"] = "production"
    worker_id: str = ""
    max_concurrency: Annotated[int, _range("MAX_CONCURRENCY")] = 8
    claim_batch_max: Annotated[int, _range("CLAIM_BATCH_MAX")] = 100
    idle_max_backoff_ms: Annotated[int, _range("IDLE_MAX_BACKOFF_MS")] = 60_000
    queue_pause_depth: Annotated[int, _range("QUEUE_PAUSE_DEPTH")] = 10_000
    shutdown_grace_seconds: Annotated[int, _range("SHUTDOWN_GRACE_SECONDS")] = 25
    spool_dir: Path = Path("/var/lib/openpic/spool")
    spool_max_bytes: Annotated[int, _range("SPOOL_MAX_BYTES")] = 10_737_418_240
    spool_max_age_seconds: Annotated[int, _range("SPOOL_MAX_AGE_SECONDS")] = 3600

    # MongoDB
    mongodb_uri: SecretStr
    mongodb_database: str

    # Queue
    queue_provider: Literal["upstash", "memory"] = "upstash"
    queue_url: str
    queue_token: SecretStr
    queue_timeout_ms: Annotated[int, _range("QUEUE_TIMEOUT_MS")] = 10_000

    # Object storage
    storage_provider: Literal["s3", "memory"] = "s3"
    storage_endpoint: str
    storage_region: str = "us-east-1"
    storage_access_key_id: SecretStr
    storage_secret_access_key: SecretStr
    storage_allowed_hosts: tuple[str, ...]
    storage_bucket_originals: str = "originals"
    storage_bucket_thumbnails: str = "thumbnails"
    storage_timeout_ms: Annotated[int, _range("STORAGE_TIMEOUT_MS")] = 30_000

    # Internal API
    internal_api_base_url: str
    internal_api_secret: SecretStr
    internal_api_timeout_ms: Annotated[int, _range("INTERNAL_API_TIMEOUT_MS")] = 10_000
    heartbeat_seconds: Annotated[int, _range("HEARTBEAT_SECONDS")] = 30

    # Stage retry timing. Host timing, so it is a knob here; the attempt cap is a
    # matching decision and arrives from the config channel (conventions §7).
    retry_base_delay_ms: Annotated[int, _range("RETRY_BASE_DELAY_MS")] = 250
    retry_jitter_ms: Annotated[int, _range("RETRY_JITTER_MS")] = 50

    # Logging
    log_sink: Literal["stdout", "betterstack", "memory", "null"] = "stdout"
    log_level: Literal["trace", "debug", "info", "warn", "error", "fatal"] = "info"
    log_sink_url: str = ""
    log_sink_token: SecretStr = SecretStr("")
    log_sink_batch_size: Annotated[int, _range("LOG_SINK_BATCH_SIZE")] = 100
    log_sink_queue_max: Annotated[int, _range("LOG_SINK_QUEUE_MAX")] = 1000
    log_sink_timeout_ms: Annotated[int, _range("LOG_SINK_TIMEOUT_MS")] = 5000
    log_sink_retry_budget: Annotated[int, _range("LOG_SINK_RETRY_BUDGET")] = 3

    # Compute and inference. `COMPUTE_PROVIDER` selects the runtime behind the
    # compute port; the device is the separate `COMPUTE_GPU` question (ADR-0019).
    compute_provider: Literal["local", "modal", "vastai"] = "local"
    compute_gpu: bool = True
    compute_image_repository: str = "ghcr.io/yahodu/openpic-worker"
    compute_gpu_class: str = "A10G"
    compute_app_name: str = "openpic-worker"
    compute_secret_name: str = _PROVISIONED_NAME
    compute_token: SecretStr = SecretStr("")
    compute_timeout_seconds: Annotated[int, _range("COMPUTE_TIMEOUT_SECONDS")] = 1800
    compute_retries: Annotated[int, _range("COMPUTE_RETRIES")] = 2
    compute_grace_seconds: Annotated[int, _range("COMPUTE_GRACE_SECONDS")] = 120
    # The Vast.ai instance size and the ports an operator publishes (ADR-0021).
    compute_disk_gb: Annotated[int, _range("COMPUTE_DISK_GB")] = 60
    compute_ports: tuple[int, ...] = ()
    model_cache_dir: Path = Path("/var/lib/openpic/model-cache")
    inference_backend: Literal["onnxruntime", "fake"] = "onnxruntime"

    # Pipeline
    incremental_lookback_seconds: Annotated[int, _range("INCREMENTAL_LOOKBACK_SECONDS")] = 300
    thumbnail_long_edge: Annotated[int, _range("THUMBNAIL_LONG_EDGE")] = 600
    thumbnail_start_quality: Annotated[int, _range("THUMBNAIL_START_QUALITY")] = 50
    thumbnail_min_quality: Annotated[int, _range("THUMBNAIL_MIN_QUALITY")] = 40
    thumbnail_quality_step: Annotated[int, _range("THUMBNAIL_QUALITY_STEP")] = 5
    thumbnail_target_max_bytes: Annotated[int, _range("THUMBNAIL_TARGET_MAX_BYTES")] = 71_680
    thumbnail_processor_version: Annotated[int, _range("THUMBNAIL_PROCESSOR_VERSION")] = 1
    watermark_mode: Literal["event", "none"] = "event"
    watermark_asset_path: Path | None = None
    watermark_anchor: Literal["bottom-right", "bottom-left", "top-right", "top-left", "center"] = (
        "bottom-right"
    )
    watermark_opacity: Annotated[int, _range("WATERMARK_OPACITY")] = 50
    watermark_scale: Annotated[int, _range("WATERMARK_SCALE")] = 20
    watermark_version: Annotated[int, _range("WATERMARK_VERSION")] = 1

    # Selfie quality gate (ADR-0026). A photograph outside one of these bounds is
    # refused with a reason, so a refusal is a configured verdict, never a literal.
    selfie_min_face_pixels: Annotated[int, _range("SELFIE_MIN_FACE_PIXELS")] = 100
    selfie_min_blur_score: Annotated[float, _score_range("SELFIE_MIN_BLUR_SCORE")] = 0.3
    selfie_brightness_min: Annotated[float, _score_range("SELFIE_BRIGHTNESS_MIN")] = 0.2
    selfie_brightness_max: Annotated[float, _score_range("SELFIE_BRIGHTNESS_MAX")] = 0.9

    @field_validator("storage_allowed_hosts", mode="before")
    @classmethod
    def _split_allowed_hosts(cls, value: object) -> tuple[str, ...]:
        """Split the allow-list and refuse a non-bare host (conventions §9).

        Args:
            value: The raw environment value.

        Returns:
            The trimmed hosts.

        Raises:
            ValueError: When an entry carries a scheme, port, path or wildcard.

        """
        text = value if isinstance(value, str) else ""
        hosts = tuple(part.strip() for part in text.split(","))
        if not text or any(_HOST_PATTERN.fullmatch(host) is None for host in hosts):
            raise ValueError(_HOST_ENTRY_REASON)
        return hosts

    @field_validator("compute_ports", mode="before")
    @classmethod
    def _split_ports(cls, value: object) -> object:
        """Split the comma-separated port list and refuse a port the OS cannot bind.

        Args:
            value: The raw environment value, or an already-parsed tuple.

        Returns:
            The parsed ports when the raw value is a string, otherwise the value.

        Raises:
            ValueError: When an entry is not an integer in the TCP port range.

        """
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text:
            return ()
        try:
            ports = tuple(int(part.strip()) for part in text.split(",") if part.strip())
        except ValueError:
            raise ValueError(_PORT_REASON) from None
        if any(not _PORT_BOUNDS[0] <= port <= _PORT_BOUNDS[1] for port in ports):
            raise ValueError(_PORT_REASON)
        return ports

    @field_validator("internal_api_base_url")
    @classmethod
    def _must_be_a_usable_url(cls, value: str) -> str:
        """Refuse a URL the worker cannot address (conventions §9).

        The scheme must be https, or plain http on the loopback host; the host
        must be present and free of whitespace; the port, when given, must be a
        real one. Without the last two checks the worker boots and then dies at
        its first heartbeat, mid-batch.

        Args:
            value: The configured base URL.

        Returns:
            The unchanged URL when it is https or plain-http loopback and usable.

        Raises:
            ValueError: When the scheme, host or port cannot be used.

        """
        parsed = urlsplit(value)
        if not (
            parsed.scheme == _HTTPS_SCHEME
            or (parsed.scheme == _HTTP_SCHEME and parsed.hostname in _LOOPBACK_HOSTS)
        ):
            raise ValueError(_HTTPS_REASON)
        host = parsed.hostname or ""
        if not host or any(character.isspace() for character in host):
            raise ValueError(_HOST_REASON)
        try:
            port = parsed.port
        except ValueError:
            # A malformed port is a refusal, not a crash.
            raise ValueError(_PORT_REASON) from None
        if port is not None and not _PORT_BOUNDS[0] <= port <= _PORT_BOUNDS[1]:
            raise ValueError(_PORT_REASON)
        return value

    @field_validator("spool_dir", "model_cache_dir", "watermark_asset_path")
    @classmethod
    def _must_be_absolute(cls, value: Path | None) -> Path | None:
        """Refuse a path resolved against an unknown working directory.

        Args:
            value: The configured path, or ``None`` when the knob is unset.

        Returns:
            The unchanged path.

        Raises:
            ValueError: When the path is relative.

        """
        if value is not None and not value.is_absolute():
            raise ValueError(_ABSOLUTE_PATH_REASON)
        return value


def _validation_problems(error: ValidationError) -> list[tuple[str, str]]:
    """Translate pydantic errors into keyed, value-free problems.

    Args:
        error: The validation error raised by the ``Settings`` model.

    Returns:
        One ``(environment name, reason)`` pair per failure, in model order.

    """
    problems: list[tuple[str, str]] = []
    for item in error.errors():
        location = item["loc"]
        environment_name = str(location[0]).upper() if location else "SETTINGS"
        problems.append((environment_name, _reason(environment_name, item["type"], item["msg"])))
    return problems


def _bounds_for(environment_name: str) -> tuple[float, float] | None:
    """Return the inclusive bounds a knob documents, or ``None`` for a free key.

    Args:
        environment_name: The environment key the reason is stated for.

    Returns:
        Both inclusive ends of the key's range, or ``None`` when the key has none.

    """
    integer_bounds = _INTEGER_BOUNDS.get(environment_name)
    if integer_bounds is not None:
        return integer_bounds
    return _FLOAT_BOUNDS.get(environment_name)


def _reason(environment_name: str, error_type: str, message: str) -> str:
    """Return the value-free reason a boot error states for one failure.

    Args:
        environment_name: The environment key that failed.
        error_type: The pydantic error type.
        message: The pydantic message, which never contains the input value.

    Returns:
        The reason, with both bounds when the failure is a range violation.

    """
    if error_type == "missing":
        return "is required"
    bounds = _bounds_for(environment_name)
    if bounds is not None and error_type in {"greater_than_equal", "less_than_equal"}:
        lower, upper = bounds
        return f"must be within {lower}-{upper} (inclusive)"
    return message.removeprefix("Value error, ")


def _overlap_problems(settings: Settings) -> list[tuple[str, str]]:
    """Return the keys of a spool and model cache that overlap on disk.

    Args:
        settings: The validated settings.

    Returns:
        Both keys when the two directories overlap, otherwise an empty list.

    """
    spool = settings.spool_dir
    cache = settings.model_cache_dir
    if spool == cache or spool.is_relative_to(cache) or cache.is_relative_to(spool):
        reason = "must be a directory disjoint from the model cache and the spool"
        return [("SPOOL_DIR", reason), ("MODEL_CACHE_DIR", reason)]
    return []


def _retry_timing_problems(settings: Settings) -> list[tuple[str, str]]:
    """Return both retry timing keys when the jitter could exceed the base delay.

    The pair rule is stated here, not in a model validator, so the boot error can
    name the two environment keys (``_reason``'s contract).

    Args:
        settings: The validated settings.

    Returns:
        Both timing keys when ``retry_jitter_ms > retry_base_delay_ms``, otherwise
        an empty list.

    """
    if settings.retry_jitter_ms > settings.retry_base_delay_ms:
        reason = "must not exceed the base delay"
        return [("RETRY_JITTER_MS", reason), ("RETRY_BASE_DELAY_MS", reason)]
    return []


def _selfie_brightness_problems(settings: Settings) -> list[tuple[str, str]]:
    """Return both brightness keys when the band is empty or inverted.

    The gate reads a band, so a minimum that is not below the maximum would
    refuse every photograph. The pair rule is stated here, not in a model
    validator, so the boot error can name the two environment keys (``_reason``'s
    contract).

    Args:
        settings: The validated settings.

    Returns:
        Both band keys when ``selfie_brightness_min >= selfie_brightness_max``,
        otherwise an empty list.

    """
    if settings.selfie_brightness_min < settings.selfie_brightness_max:
        return []
    reason = "must be below the maximum brightness"
    return [("SELFIE_BRIGHTNESS_MIN", reason), ("SELFIE_BRIGHTNESS_MAX", reason)]


def load_settings(environ: Mapping[str, str]) -> Settings:
    """Validate one environment mapping and return the frozen settings.

    This is the single door the boot uses (conventions §7). It collects every
    offending key into one ``ConfigError`` instead of failing on the first, so
    the operator fixes the whole misconfiguration in one restart. A variable
    outside the settings surface is ignored; a matching-decision knob is refused
    by name because its value belongs to the config channel.

    Args:
        environ: The process environment, or one test mapping of it.

    Returns:
        The validated, frozen settings.

    Raises:
        ConfigError: When a key is missing, out of range, malformed, or is a
            matching decision that the environment may not supply.

    """
    provided = {name.upper(): value for name, value in environ.items()}
    problems: list[tuple[str, str]] = [
        (
            key,
            "is a matching decision; read it from the config channel, not the environment",
        )
        for name in provided
        if (key := _MATCHING_DECISION_ENVIRONMENT_NAMES.get(_normalized(name))) is not None
    ]
    payload = {
        name: provided[name.upper()] for name in Settings.model_fields if name.upper() in provided
    }
    try:
        settings = Settings.model_validate(payload)
    except ValidationError as error:
        raise ConfigError([*problems, *_validation_problems(error)]) from error
    problems.extend(_overlap_problems(settings))
    problems.extend(_retry_timing_problems(settings))
    problems.extend(_selfie_brightness_problems(settings))
    if problems:
        raise ConfigError(problems)
    return settings
