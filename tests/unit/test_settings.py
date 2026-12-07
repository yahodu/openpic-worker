"""U1-U12 - the twelve-factor configuration contract (OP-154).

Contract: docs/CONVENTIONS.md §7 (config from the environment only; every knob
is a bounded ``Settings`` field; every secret is a ``SecretStr``; a value that
changes a matching decision comes from the config channel, never from env) and
§9 (secrets are never rendered; the internal API base URL and the storage
allow-list carry the SSRF guard).

The module under test is ``openpic_worker.config.settings``. Every spec below
drives the public door — ``load_settings`` — or the public model surface
(``model_fields``, ``model_dump``, ``model_dump_json``); none reads a private
attribute. U12 keeps the environment template derivable from the model, so a
knob cannot land undocumented (the OP-153 review's requirement).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import cast

import pytest
from openpic_worker.config.settings import (
    LEASE_MINUTES_BOUNDS,
    ConfigError,
    Settings,
    load_settings,
)
from pydantic import SecretStr, ValidationError

pytestmark = pytest.mark.unit

#: The seven environment names that must arrive as ``SecretStr`` (conventions §6.5,
#: §9). ``MONGODB_URI`` is here because a replica-set URI carries credentials, and
#: ``COMPUTE_TOKEN`` because the provider credential is sourced from the environment
#: (OP-170) even though the plan only ever carries its name.
SECRET_ENVIRONMENT_NAMES = (
    "MONGODB_URI",
    "QUEUE_TOKEN",
    "STORAGE_ACCESS_KEY_ID",
    "STORAGE_SECRET_ACCESS_KEY",
    "LOG_SINK_TOKEN",
    "INTERNAL_API_SECRET",
    "COMPUTE_TOKEN",
)

#: The variables that must have no default: a worker cannot guess an endpoint or
#: a credential, so an absent one is a boot error (card U2, U6).
REQUIRED_ENVIRONMENT_NAMES = (
    "MONGODB_URI",
    "MONGODB_DATABASE",
    "QUEUE_URL",
    "QUEUE_TOKEN",
    "STORAGE_ENDPOINT",
    "STORAGE_ACCESS_KEY_ID",
    "STORAGE_SECRET_ACCESS_KEY",
    "STORAGE_ALLOWED_HOSTS",
    "INTERNAL_API_BASE_URL",
    "INTERNAL_API_SECRET",
)

#: U1 — one non-default value per non-secret field, with the exact Python value
#: the mapping must produce. The type check is strict (``type(x) is type(y)``),
#: so a string that is *not* coerced fails, and an int that stays a string fails.
FIELD_CASES: tuple[tuple[str, str, object], ...] = (
    ("APP_ENV", "staging", "staging"),
    ("LOG_LEVEL", "debug", "debug"),
    ("LOG_SINK", "betterstack", "betterstack"),
    ("LOG_SINK_URL", "https://logs.example.test/ingest", "https://logs.example.test/ingest"),
    ("LOG_SINK_BATCH_SIZE", "50", 50),
    ("LOG_SINK_QUEUE_MAX", "500", 500),
    ("LOG_SINK_TIMEOUT_MS", "2500", 2500),
    ("LOG_SINK_RETRY_BUDGET", "5", 5),
    ("WORKER_ID", "worker-from-the-environment", "worker-from-the-environment"),
    ("MAX_CONCURRENCY", "16", 16),
    ("CLAIM_BATCH_MAX", "250", 250),
    ("IDLE_MAX_BACKOFF_MS", "45000", 45000),
    ("QUEUE_PAUSE_DEPTH", "2500", 2500),
    ("SHUTDOWN_GRACE_SECONDS", "40", 40),
    ("SPOOL_DIR", "/srv/openpic/spool", Path("/srv/openpic/spool")),
    ("SPOOL_MAX_BYTES", "5368709120", 5368709120),
    ("SPOOL_MAX_AGE_SECONDS", "1800", 1800),
    ("MONGODB_DATABASE", "openpic_staging", "openpic_staging"),
    ("QUEUE_PROVIDER", "memory", "memory"),
    ("QUEUE_URL", "https://queue.example.test/v1", "https://queue.example.test/v1"),
    ("QUEUE_TIMEOUT_MS", "7500", 7500),
    ("STORAGE_PROVIDER", "memory", "memory"),
    ("STORAGE_ENDPOINT", "https://objects.example.test", "https://objects.example.test"),
    ("STORAGE_REGION", "eu-central-1", "eu-central-1"),
    (
        "STORAGE_ALLOWED_HOSTS",
        "storage.example.test, cdn.example.test",
        ("storage.example.test", "cdn.example.test"),
    ),
    ("STORAGE_BUCKET_ORIGINALS", "originals-staging", "originals-staging"),
    ("STORAGE_BUCKET_THUMBNAILS", "thumbnails-staging", "thumbnails-staging"),
    ("STORAGE_TIMEOUT_MS", "15000", 15000),
    ("INTERNAL_API_BASE_URL", "https://api.example.test/v1", "https://api.example.test/v1"),
    ("INTERNAL_API_TIMEOUT_MS", "5000", 5000),
    ("HEARTBEAT_SECONDS", "45", 45),
    # retry timing (OP-168 F7)
    ("RETRY_BASE_DELAY_MS", "1500", 1500),
    ("RETRY_JITTER_MS", "20", 20),
    ("COMPUTE_PROVIDER", "modal", "modal"),
    ("COMPUTE_GPU", "no", False),
    ("COMPUTE_IMAGE_REPOSITORY", "ghcr.io/yahodu/openpic-worker", "ghcr.io/yahodu/openpic-worker"),
    ("COMPUTE_GPU_CLASS", "A100", "A100"),
    ("COMPUTE_APP_NAME", "openpic-worker-staging", "openpic-worker-staging"),
    ("COMPUTE_SECRET_NAME", "openpic-worker-secrets-staging", "openpic-worker-secrets-staging"),
    ("COMPUTE_TIMEOUT_SECONDS", "900", 900),
    ("COMPUTE_RETRIES", "5", 5),
    ("COMPUTE_GRACE_SECONDS", "300", 300),
    ("COMPUTE_DISK_GB", "250", 250),
    ("COMPUTE_PORTS", "8080,8443", (8080, 8443)),
    ("MODEL_CACHE_DIR", "/srv/openpic/model-cache", Path("/srv/openpic/model-cache")),
    ("INFERENCE_BACKEND", "fake", "fake"),
    ("INCREMENTAL_LOOKBACK_SECONDS", "120", 120),
    ("THUMBNAIL_LONG_EDGE", "800", 800),
    ("THUMBNAIL_START_QUALITY", "60", 60),
    ("THUMBNAIL_MIN_QUALITY", "45", 45),
    ("THUMBNAIL_QUALITY_STEP", "10", 10),
    ("THUMBNAIL_TARGET_MAX_BYTES", "51200", 51200),
    ("THUMBNAIL_PROCESSOR_VERSION", "7", 7),
    ("WATERMARK_MODE", "none", "none"),
    ("WATERMARK_ANCHOR", "center", "center"),
    ("WATERMARK_OPACITY", "35", 35),
    ("WATERMARK_SCALE", "25", 25),
    ("WATERMARK_VERSION", "4", 4),
    ("WATERMARK_ASSET_PATH", "/srv/openpic/watermark.png", Path("/srv/openpic/watermark.png")),
    # the selfie quality gate (OP-175): the four bounds the gate reads, so a
    # refusal is a configured verdict and never a literal in the arm
    ("SELFIE_MIN_FACE_PIXELS", "160", 160),
    ("SELFIE_MIN_BLUR_SCORE", "0.45", 0.45),
    ("SELFIE_BRIGHTNESS_MIN", "0.25", 0.25),
    ("SELFIE_BRIGHTNESS_MAX", "0.85", 0.85),
)

#: The defaults the documentation states, so a deployment that omits a knob is
#: predictable. The minimal environment holds only the required names, and every
#: value here is the default ``.env.example`` documents for that key, so a drift
#: between the template comment and the model default reddens a case.
#:
#: Four optional keys document a behaviour rather than a literal — ``WORKER_ID``
#: is generated when unset, ``LOG_SINK_URL``/``LOG_SINK_TOKEN`` are used only by
#: the ``betterstack`` sink, and ``WATERMARK_ASSET_PATH`` is "unset means none" —
#: so their pinned default is the model's empty value, which is what "unset"
#: resolves to.
DEFAULT_CASES: tuple[tuple[str, object], ...] = (
    # worker lifecycle
    ("app_env", "production"),
    ("worker_id", ""),
    ("max_concurrency", 8),
    ("claim_batch_max", 100),
    ("idle_max_backoff_ms", 60_000),
    ("queue_pause_depth", 10_000),
    ("shutdown_grace_seconds", 25),
    ("spool_dir", Path("/var/lib/openpic/spool")),
    ("spool_max_bytes", 10_737_418_240),
    ("spool_max_age_seconds", 3600),
    # queue
    ("queue_provider", "upstash"),
    ("queue_timeout_ms", 10_000),
    # object storage
    ("storage_provider", "s3"),
    ("storage_region", "us-east-1"),
    ("storage_bucket_originals", "originals"),
    ("storage_bucket_thumbnails", "thumbnails"),
    ("storage_timeout_ms", 30_000),
    # internal API
    ("internal_api_timeout_ms", 10_000),
    ("heartbeat_seconds", 30),
    # retry timing (OP-168 F7): the stage budget's two host-timing knobs
    ("retry_base_delay_ms", 250),
    ("retry_jitter_ms", 50),
    # logging
    ("log_sink", "stdout"),
    ("log_level", "info"),
    ("log_sink_url", ""),
    ("log_sink_token", SecretStr("")),
    ("log_sink_batch_size", 100),
    ("log_sink_queue_max", 1000),
    ("log_sink_timeout_ms", 5000),
    ("log_sink_retry_budget", 3),
    # compute and inference
    ("compute_provider", "local"),
    ("compute_gpu", True),
    ("compute_image_repository", "ghcr.io/yahodu/openpic-worker"),
    ("compute_gpu_class", "A10G"),
    ("compute_app_name", "openpic-worker"),
    ("compute_secret_name", "openpic-worker-secrets"),
    ("compute_token", SecretStr("")),
    ("compute_timeout_seconds", 1800),
    ("compute_retries", 2),
    ("compute_grace_seconds", 120),
    ("compute_disk_gb", 60),
    ("compute_ports", ()),
    ("model_cache_dir", Path("/var/lib/openpic/model-cache")),
    ("inference_backend", "onnxruntime"),
    # pipeline
    ("incremental_lookback_seconds", 300),
    ("thumbnail_long_edge", 600),
    ("thumbnail_start_quality", 50),
    ("thumbnail_min_quality", 40),
    ("thumbnail_quality_step", 5),
    ("thumbnail_target_max_bytes", 71_680),
    ("thumbnail_processor_version", 1),
    ("watermark_mode", "event"),
    ("watermark_anchor", "bottom-right"),
    ("watermark_opacity", 50),
    ("watermark_scale", 20),
    ("watermark_version", 1),
    ("watermark_asset_path", None),
    # the selfie quality gate (OP-175)
    ("selfie_min_face_pixels", 100),
    ("selfie_min_blur_score", 0.3),
    ("selfie_brightness_min", 0.2),
    ("selfie_brightness_max", 0.9),
)

#: U3 — the card's four bounded knobs, with the inclusive range the error must
#: state. ``LEASE_MINUTES`` is deliberately absent: conventions §7 makes it a
#: config-channel value, so its bound is a constant, not a field (see the
#: ``test_the_lease_minutes_bound_...`` spec). The two retry timing rows are
#: OP-168 F7's: host timing is an environment knob, unlike ``maxAttempts``.
RANGE_CASES: tuple[tuple[str, str, int, int], ...] = (
    ("MAX_CONCURRENCY", "0", 1, 512),
    ("MAX_CONCURRENCY", "513", 1, 512),
    ("CLAIM_BATCH_MAX", "0", 1, 1000),
    ("CLAIM_BATCH_MAX", "1001", 1, 1000),
    ("SHUTDOWN_GRACE_SECONDS", "0", 1, 300),
    ("SHUTDOWN_GRACE_SECONDS", "301", 1, 300),
    ("RETRY_BASE_DELAY_MS", "0", 1, 60_000),
    ("RETRY_BASE_DELAY_MS", "60001", 1, 60_000),
    ("RETRY_JITTER_MS", "-1", 0, 60_000),
    ("RETRY_JITTER_MS", "60001", 0, 60_000),
)

#: The inclusive boundaries the same knobs must accept. Neither retry lower bound is
#: here: the jitter's upper bound and the base's lower bound are each refused by the
#: cross-field pair rule at the other knob's default, so the pair is pinned by
#: ``TestTheRetryTimingKnobs`` and ``TestTheRetryTimingPairIsCheckedAtBoot`` instead.
BOUNDARY_CASES: tuple[tuple[str, str, int], ...] = (
    ("MAX_CONCURRENCY", "1", 1),
    ("MAX_CONCURRENCY", "512", 512),
    ("CLAIM_BATCH_MAX", "1", 1),
    ("CLAIM_BATCH_MAX", "1000", 1000),
    ("SHUTDOWN_GRACE_SECONDS", "1", 1),
    ("SHUTDOWN_GRACE_SECONDS", "300", 300),
    ("RETRY_BASE_DELAY_MS", "60000", 60_000),
    ("RETRY_JITTER_MS", "0", 0),
)

#: Every integer knob. A negative value is meaningless for all of them, so one
#: sweep proves the "every scalar carries a bound" rule without pinning an upper
#: bound the card does not name.
NUMERIC_ENVIRONMENT_NAMES = (
    "MAX_CONCURRENCY",
    "CLAIM_BATCH_MAX",
    "IDLE_MAX_BACKOFF_MS",
    "QUEUE_PAUSE_DEPTH",
    "SHUTDOWN_GRACE_SECONDS",
    "SPOOL_MAX_BYTES",
    "SPOOL_MAX_AGE_SECONDS",
    "QUEUE_TIMEOUT_MS",
    "STORAGE_TIMEOUT_MS",
    "INTERNAL_API_TIMEOUT_MS",
    "HEARTBEAT_SECONDS",
    "RETRY_BASE_DELAY_MS",
    "RETRY_JITTER_MS",
    "LOG_SINK_BATCH_SIZE",
    "LOG_SINK_QUEUE_MAX",
    "LOG_SINK_TIMEOUT_MS",
    "LOG_SINK_RETRY_BUDGET",
    "COMPUTE_TIMEOUT_SECONDS",
    "COMPUTE_RETRIES",
    "COMPUTE_GRACE_SECONDS",
    "COMPUTE_DISK_GB",
    "INCREMENTAL_LOOKBACK_SECONDS",
    "THUMBNAIL_LONG_EDGE",
    "THUMBNAIL_START_QUALITY",
    "THUMBNAIL_MIN_QUALITY",
    "THUMBNAIL_QUALITY_STEP",
    "THUMBNAIL_TARGET_MAX_BYTES",
    "THUMBNAIL_PROCESSOR_VERSION",
    "WATERMARK_OPACITY",
    "WATERMARK_SCALE",
    "WATERMARK_VERSION",
    "SELFIE_MIN_FACE_PIXELS",
)

#: U5 — the six closed selectors and their complete legal set. An unknown value
#: must be a boot error that lists every one of these. The watermark anchor is the
#: one non-provider entry: it is a closed placement vocabulary, and an unknown
#: anchor would otherwise reach the renderer as a runtime surprise.
PROVIDER_CASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("LOG_SINK", ("stdout", "betterstack", "memory", "null")),
    ("QUEUE_PROVIDER", ("upstash", "memory")),
    ("STORAGE_PROVIDER", ("s3", "memory")),
    ("COMPUTE_PROVIDER", ("local", "modal", "vastai")),
    ("INFERENCE_BACKEND", ("onnxruntime", "fake")),
    ("WATERMARK_ANCHOR", ("bottom-right", "bottom-left", "top-right", "top-left", "center")),
)

#: One accepted value per provider selector, expanded so no test loops.
PROVIDER_VALUE_CASES: tuple[tuple[str, str], ...] = tuple(
    (env_name, legal_value)
    for env_name, legal_values in PROVIDER_CASES
    for legal_value in legal_values
)

#: U6 — the API base URL is https-only unless the host is the local dev host.
API_URL_ACCEPTED_CASES = (
    "https://api.openpic.test",
    "http://localhost:3000",
    "http://localhost",
    "http://127.0.0.1:3000",
    "http://127.0.0.1",
    # the inclusive upper bound of the port range, and a legal host carrying an
    # explicit port: the refusal of the table below is a host/port rule, not a
    # blanket ban on the ``:port`` syntax
    "http://127.0.0.1:65535",
    "https://api.openpic.test:443",
)

API_URL_REFUSED_CASES = (
    "http://api.openpic.test",
    "http://127.0.0.1.evil.test",
    "http://localhost.evil.test",
    "ftp://api.openpic.test",
    "api.openpic.test/v1",
)

#: F3 — an https URL is not enough: the worker must be able to address the host
#: and the port must be a real one. Each of these boots today and then fails at
#: the first heartbeat, the mid-batch failure OP-154 exists to prevent.
API_URL_UNUSABLE_CASES = (
    # an empty host
    "https://",
    "https:///v1",
    # a host that carries whitespace and cannot resolve
    "https:// api.example.test",
    # a port outside 1-65535
    "http://127.0.0.1:0",
    # The cross-products below (OP-154 review F-1) carry two of the shapes above
    # in one URL, so a validator that special-cases the four rows above as
    # literal strings cannot pass this table.
    # an empty host with a port present, and with the port at zero
    "https://:8443",
    "https://:0",
    # a port past the inclusive upper bound: ``urlsplit(...).port`` raises
    # ``ValueError`` here, which must become a refusal and not a crash
    "http://127.0.0.1:65536",
    # a whitespace host with a port present
    "https:// api.openpic.test:443",
)

#: U7 — a storage allow-list entry is a bare host: no scheme, no path, no port,
#: no wildcard.
STORAGE_HOST_ACCEPTED_CASES = (
    "storage.openpic.test",
    "127.0.0.1",
    "storage.openpic.test,cdn.openpic.test",
)

STORAGE_HOST_REFUSED_CASES = (
    "https://storage.openpic.test",
    "storage.openpic.test/originals",
    "storage.openpic.test:9000",
    "*.openpic.test",
    "storage.openpic.test,*",
    "",
    " ",
    ",",
)

#: U-port — a published port the OS cannot bind is a boot error naming the key
#: (conventions §7, ADR-0021), so a malformed value never reaches the
#: provisioning command.
COMPUTE_PORTS_REFUSED_CASES = (
    # a non-integer entry
    "abc",
    # one legal port cannot rescue a malformed neighbour
    "8080,abc",
    # one past the inclusive upper bound
    "70000",
    # port 0 asks the kernel to choose; it is not a port an operator publishes
    "0",
)

#: The accepted spellings that mean "publish nothing". Unset is covered by the
#: default; an empty string and whitespace are tolerated values.
COMPUTE_PORTS_BLANK_CASES = ("", "   ")

#: U-port — accepted port lists, with the exact ordered tuple they must produce.
#: Order is preserved because the plan publishes the ports in the order given.
COMPUTE_PORTS_ACCEPTED_CASES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("8080,8443", (8080, 8443)),
    ("8080", (8080,)),
    # a trailing comma is tolerated today: blank segments are dropped
    ("8080,", (8080,)),
    # duplicates are accepted today — each port is bounded, not deduplicated;
    # this row writes the current decision down so a change to it is loud
    ("8080,8080", (8080, 8080)),
)

#: U11 — the matching-decision knobs of conventions §7, in both the MongoDB
#: spelling (which must never be a field) and the environment spellings a
#: misconfigured host would try to set (which must be refused by name).
MATCHING_DECISION_NAMES = (
    "thresholds",
    "matchLimit",
    "minDetScore",
    "exactSearch",
    "activeSpaceKey",
    "leaseMinutes",
    "maxAttempts",
    "pauseRequested",
)

MATCHING_DECISION_ENVIRONMENT_CASES: tuple[tuple[str, str], ...] = (
    ("THRESHOLDS", "THRESHOLDS"),
    ("MATCH_LIMIT", "MATCH_LIMIT"),
    ("MIN_DET_SCORE", "MIN_DET_SCORE"),
    ("EXACT_SEARCH", "EXACT_SEARCH"),
    ("ACTIVE_SPACE_KEY", "ACTIVE_SPACE_KEY"),
    ("LEASE_MINUTES", "LEASE_MINUTES"),
    ("MAX_ATTEMPTS", "MAX_ATTEMPTS"),
    ("PAUSE_REQUESTED", "PAUSE_REQUESTED"),
    ("thresholds", "THRESHOLDS"),
    ("matchLimit", "MATCH_LIMIT"),
    ("minDetScore", "MIN_DET_SCORE"),
    ("exactSearch", "EXACT_SEARCH"),
    ("activeSpaceKey", "ACTIVE_SPACE_KEY"),
    ("leaseMinutes", "LEASE_MINUTES"),
    ("maxAttempts", "MAX_ATTEMPTS"),
    ("pauseRequested", "PAUSE_REQUESTED"),
)

#: The token the value-free error rendering must show for every secret.
MASKED_RENDERING = "**********"


def _minimal_environment(worker_environment: dict[str, str]) -> dict[str, str]:
    """Return only the variables that have no default.

    Args:
        worker_environment: A complete valid environment.

    Returns:
        The subset holding the required names only.

    """
    return {name: worker_environment[name] for name in REQUIRED_ENVIRONMENT_NAMES}


def _documented_names(template: str) -> set[str]:
    """Return the variable names an environment template documents.

    Args:
        template: Contents of ``.env.example``.

    Returns:
        The uppercase names of every ``NAME=value`` line.

    """
    names: set[str] = set()
    for raw_line in template.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, _ = line.partition("=")
        names.add(name.strip())
    return names


class TestEnvironmentParsing:
    """U1 — every field is populated from the environment with its type."""

    @pytest.mark.parametrize(("env_name", "raw_value", "expected"), FIELD_CASES)
    def test_every_field_takes_its_value_and_type_from_the_environment(
        self,
        worker_environment: dict[str, str],
        env_name: str,
        raw_value: str,
        expected: object,
    ) -> None:
        """A scalar keeps its declared type; a list splits and trims on commas."""
        worker_environment[env_name] = raw_value

        settings = load_settings(worker_environment)

        observed = cast("object", getattr(settings, env_name.lower()))
        assert type(observed) is type(expected), (
            f"{env_name} must load as {type(expected).__name__}, got "
            f"{type(observed).__name__} ({observed!r})"
        )
        assert observed == expected

    def test_the_field_cases_cover_every_settings_field(self) -> None:
        """Every model field must have a parsing case, so a new knob cannot hide."""
        pinned = {case[0] for case in FIELD_CASES} | set(SECRET_ENVIRONMENT_NAMES)
        declared = {name.upper() for name in Settings.model_fields}

        assert pinned == declared, (
            "the U1 parsing table must cover the whole Settings model; "
            f"uncovered={sorted(declared - pinned)}, stale={sorted(pinned - declared)}"
        )

    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        (("true", True), ("1", True), ("yes", True), ("false", False), ("0", False), ("no", False)),
    )
    def test_a_boolean_knob_accepts_the_documented_spellings(
        self, worker_environment: dict[str, str], raw_value: str, expected: bool
    ) -> None:
        """``true/1/yes`` and ``false/0/no`` are the accepted boolean spellings."""
        worker_environment["COMPUTE_GPU"] = raw_value

        settings = load_settings(worker_environment)

        assert settings.compute_gpu is expected

    def test_a_list_field_splits_on_commas_and_trims_whitespace(
        self, worker_environment: dict[str, str]
    ) -> None:
        """``STORAGE_ALLOWED_HOSTS`` is a tuple of trimmed, comma-separated hosts."""
        worker_environment["STORAGE_ALLOWED_HOSTS"] = (
            "  a.openpic.test ,b.openpic.test,  c.openpic.test  "
        )

        settings = load_settings(worker_environment)

        assert settings.storage_allowed_hosts == (
            "a.openpic.test",
            "b.openpic.test",
            "c.openpic.test",
        )

    @pytest.mark.parametrize(("field_name", "expected"), DEFAULT_CASES)
    def test_an_unset_knob_takes_its_documented_default(
        self,
        worker_environment: dict[str, str],
        field_name: str,
        expected: object,
    ) -> None:
        """A knob the deployment omits falls back to the documented default."""
        environment = _minimal_environment(worker_environment)

        settings = load_settings(environment)

        assert getattr(settings, field_name) == expected

    def test_the_default_cases_cover_every_optional_settings_field(self) -> None:
        """Every optional field must pin the default ``.env.example`` documents.

        A field with a default is one a deployment may omit, so the template's
        stated default and the model's actual default are the same promise; a
        missing case makes a drift between them invisible.
        """
        pinned = {case[0] for case in DEFAULT_CASES}
        declared = {
            name for name, field in Settings.model_fields.items() if field.is_required() is False
        }

        assert pinned == declared, (
            "every optional Settings field needs a documented-default case; "
            f"uncovered={sorted(declared - pinned)}, stale={sorted(pinned - declared)}"
        )


class TestRequiredVariables:
    """U2 — a missing required variable is a named, value-free boot error."""

    @pytest.mark.parametrize("env_name", REQUIRED_ENVIRONMENT_NAMES)
    def test_a_missing_required_variable_raises_config_error_naming_it(
        self, worker_environment: dict[str, str], env_name: str
    ) -> None:
        """``ConfigError.keys`` names the absent variable and nothing else."""
        del worker_environment[env_name]

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert env_name in error.value.keys
        assert env_name in str(error.value)

    @pytest.mark.parametrize(
        "env_name", ("MONGODB_URI", "INTERNAL_API_BASE_URL", "INTERNAL_API_SECRET")
    )
    def test_the_three_named_variables_have_no_default(
        self, worker_environment: dict[str, str], env_name: str
    ) -> None:
        """Card U6 names these three as the variables a worker may never guess."""
        del worker_environment[env_name]

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert env_name in error.value.keys

    def test_the_error_never_renders_a_secret_value(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A failed boot names keys; it never echoes a credential (conventions §6.5)."""
        worker_environment["MAX_CONCURRENCY"] = "0"
        worker_environment["SHUTDOWN_GRACE_SECONDS"] = "0"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        rendered = f"{error.value!s}\n{error.value!r}"
        leaked = [name for name in SECRET_ENVIRONMENT_NAMES if worker_environment[name] in rendered]

        assert leaked == [], f"the boot error renders secret values: {leaked}"


class TestRangeValidators:
    """U3 — a bounded knob refuses an out-of-range value, naming key and bounds."""

    @pytest.mark.parametrize(("env_name", "raw_value", "lower", "upper"), RANGE_CASES)
    def test_a_range_violation_names_the_key_and_both_bounds(
        self,
        worker_environment: dict[str, str],
        env_name: str,
        raw_value: str,
        lower: int,
        upper: int,
    ) -> None:
        """The message states the declared range, not just the bound that failed."""
        worker_environment[env_name] = raw_value

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        message = str(error.value)

        assert env_name in error.value.keys
        assert re.search(rf"\b{lower}\b", message), (
            f"the {env_name} error must state its lower bound {lower}, got {message!r}"
        )
        assert re.search(rf"\b{upper}\b", message), (
            f"the {env_name} error must state its upper bound {upper}, got {message!r}"
        )

    @pytest.mark.parametrize(("env_name", "raw_value", "expected"), BOUNDARY_CASES)
    def test_the_declared_bounds_are_inclusive(
        self, worker_environment: dict[str, str], env_name: str, raw_value: str, expected: int
    ) -> None:
        """Both ends of a declared range are legal values."""
        worker_environment[env_name] = raw_value

        settings = load_settings(worker_environment)

        assert getattr(settings, env_name.lower()) == expected

    @pytest.mark.parametrize("env_name", NUMERIC_ENVIRONMENT_NAMES)
    def test_a_numeric_knob_refuses_a_negative_value(
        self, worker_environment: dict[str, str], env_name: str
    ) -> None:
        """No count, timeout, size or age accepts a negative value."""
        worker_environment[env_name] = "-1"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert env_name in error.value.keys

    def test_every_integer_field_has_a_bound(self) -> None:
        """Each integer field must appear in the negative-value sweep above."""
        declared = {
            name.upper() for name, field in Settings.model_fields.items() if field.annotation is int
        }

        assert declared == set(NUMERIC_ENVIRONMENT_NAMES), (
            "every integer Settings field needs a bound and a case in the "
            f"negative-value sweep; uncovered={sorted(declared - set(NUMERIC_ENVIRONMENT_NAMES))}, "
            f"stale={sorted(set(NUMERIC_ENVIRONMENT_NAMES) - declared)}"
        )

    def test_the_lease_minutes_bound_is_the_config_channel_domain(self) -> None:
        """``leaseMinutes`` has no env field, but its domain bound is documented.

        Card U3 names ``LEASE_MINUTES`` among the range-validated keys while
        card U11 and conventions §7 make it a config-channel value that the env
        model must not expose. Both hold when the domain bound is a constant the
        config-channel validator reads: API Contract §5.1.1 validates
        ``leaseMinutes`` as 1-60.
        """
        assert LEASE_MINUTES_BOUNDS == (1, 60)


class TestSecretRendering:
    """U4 — a secret is a ``SecretStr`` and the masked form is never bypassed."""

    @pytest.mark.parametrize("env_name", SECRET_ENVIRONMENT_NAMES)
    def test_a_secret_field_is_a_secret_str(
        self, worker_environment: dict[str, str], env_name: str
    ) -> None:
        """A credential is a ``SecretStr`` whose value survives the round trip."""
        settings = load_settings(worker_environment)

        value = cast("object", getattr(settings, env_name.lower()))

        assert isinstance(value, SecretStr)
        assert value.get_secret_value() == worker_environment[env_name]

    @pytest.mark.parametrize("env_name", SECRET_ENVIRONMENT_NAMES)
    def test_no_secret_value_is_rendered_by_repr_str_dump_or_json(
        self, worker_environment: dict[str, str], env_name: str
    ) -> None:
        """``repr``, ``str``, ``model_dump`` and JSON show the mask, never the value."""
        secret = worker_environment[env_name]
        settings = load_settings(worker_environment)

        renderings = (
            repr(settings),
            str(settings),
            repr(settings.model_dump()),
            settings.model_dump_json(),
            str(cast("object", getattr(settings, env_name.lower()))),
        )
        leaked = [rendering for rendering in renderings if secret in rendering]

        assert leaked == [], f"{env_name} leaks into: {leaked}"
        assert MASKED_RENDERING in repr(settings), (
            "the masked form must be the only rendering of a secret field"
        )

    def test_no_secret_value_reaches_a_log_record(
        self, worker_environment: dict[str, str], caplog: pytest.LogCaptureFixture
    ) -> None:
        """A log line that renders the settings object carries no secret."""
        settings = load_settings(worker_environment)
        logger = logging.getLogger("openpic_worker.config.settings")

        with caplog.at_level(logging.INFO, logger=logger.name):
            logger.info("settings=%s repr=%r", settings, settings)

        leaked = [
            name for name in SECRET_ENVIRONMENT_NAMES if worker_environment[name] in caplog.text
        ]

        assert leaked == [], f"a log record carries these secrets: {leaked}"


class TestProviderSelectors:
    """U5 — the six closed selectors are enums with one complete legal set."""

    @pytest.mark.parametrize(("env_name", "legal_value"), PROVIDER_VALUE_CASES)
    def test_every_legal_provider_value_is_accepted(
        self, worker_environment: dict[str, str], env_name: str, legal_value: str
    ) -> None:
        """Each documented selector value resolves to itself."""
        worker_environment[env_name] = legal_value

        settings = load_settings(worker_environment)

        assert cast("object", getattr(settings, env_name.lower())) == legal_value

    @pytest.mark.parametrize(("env_name", "legal_values"), PROVIDER_CASES)
    def test_an_unknown_provider_value_is_a_boot_error_listing_the_legal_set(
        self,
        worker_environment: dict[str, str],
        env_name: str,
        legal_values: tuple[str, ...],
    ) -> None:
        """An unknown selector value names the key and every legal alternative."""
        worker_environment[env_name] = "no-such-provider"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        message = str(error.value)
        missing = [value for value in legal_values if value not in message]

        assert env_name in error.value.keys
        assert missing == [], f"the {env_name} error does not list {missing}; got {message!r}"


class TestApiBaseUrl:
    """U6 — the API base URL is https unless it points at the local dev host."""

    @pytest.mark.parametrize("base_url", API_URL_ACCEPTED_CASES)
    def test_an_https_or_loopback_api_base_url_is_accepted(
        self, worker_environment: dict[str, str], base_url: str
    ) -> None:
        """An https URL, or plain http on the local dev host, is legal."""
        worker_environment["INTERNAL_API_BASE_URL"] = base_url

        settings = load_settings(worker_environment)

        assert settings.internal_api_base_url == base_url

    @pytest.mark.parametrize("base_url", API_URL_REFUSED_CASES)
    def test_a_plain_http_api_base_url_is_refused_off_the_loopback_host(
        self, worker_environment: dict[str, str], base_url: str
    ) -> None:
        """Plain http, or a scheme-less URL, is refused by key name."""
        worker_environment["INTERNAL_API_BASE_URL"] = base_url

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert "INTERNAL_API_BASE_URL" in error.value.keys

    @pytest.mark.parametrize("base_url", API_URL_UNUSABLE_CASES)
    def test_an_unusable_api_base_url_host_or_port_is_refused(
        self, worker_environment: dict[str, str], base_url: str
    ) -> None:
        """An https URL with no usable host, or a port outside 1-65535, is refused.

        The scheme test alone passes these, and the worker then boots and dies at
        its first heartbeat; the boot error must name the key instead. The
        cross-product rows exist so a literal alternation of the four named rows
        cannot pass.
        """
        worker_environment["INTERNAL_API_BASE_URL"] = base_url

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert "INTERNAL_API_BASE_URL" in error.value.keys
        assert "INTERNAL_API_BASE_URL" in str(error.value)


class TestStorageAllowedHosts:
    """U7 — the storage allow-list is non-empty and holds bare hosts only."""

    @pytest.mark.parametrize("hosts", STORAGE_HOST_ACCEPTED_CASES)
    def test_a_bare_host_is_accepted(self, worker_environment: dict[str, str], hosts: str) -> None:
        """A hostname or IPv4 literal is the whole entry."""
        worker_environment["STORAGE_ALLOWED_HOSTS"] = hosts

        settings = load_settings(worker_environment)

        assert settings.storage_allowed_hosts

    @pytest.mark.parametrize("hosts", STORAGE_HOST_REFUSED_CASES)
    def test_a_scheme_path_port_or_wildcard_is_refused(
        self, worker_environment: dict[str, str], hosts: str
    ) -> None:
        """No SSRF target and no wildcard may hide inside an allow-list entry."""
        worker_environment["STORAGE_ALLOWED_HOSTS"] = hosts

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert "STORAGE_ALLOWED_HOSTS" in error.value.keys


class TestComputePortsAreParsedAndBounded:
    """U-port — ``COMPUTE_PORTS`` splits, tolerates an empty list and refuses a bad port."""

    @pytest.mark.parametrize("raw_value", COMPUTE_PORTS_REFUSED_CASES)
    def test_a_malformed_or_out_of_range_port_is_a_boot_error(
        self, worker_environment: dict[str, str], raw_value: str
    ) -> None:
        """A port the operator could never bind stops the boot, keyed by name."""
        worker_environment["COMPUTE_PORTS"] = raw_value

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert error.value.keys == ("COMPUTE_PORTS",), (
            f"a bad COMPUTE_PORTS must be the only refusal, got {error.value.keys}: {error.value}"
        )

    def test_an_unset_port_list_publishes_nothing(self, worker_environment: dict[str, str]) -> None:
        """No ``COMPUTE_PORTS`` in the environment is the ordinary no-port deployment."""
        worker_environment.pop("COMPUTE_PORTS", None)

        settings = load_settings(worker_environment)

        assert settings.compute_ports == ()

    @pytest.mark.parametrize("raw_value", COMPUTE_PORTS_BLANK_CASES)
    def test_a_blank_port_list_publishes_nothing(
        self, worker_environment: dict[str, str], raw_value: str
    ) -> None:
        """An empty or whitespace value means "none", not a malformed list."""
        worker_environment["COMPUTE_PORTS"] = raw_value

        settings = load_settings(worker_environment)

        assert settings.compute_ports == ()

    @pytest.mark.parametrize(("raw_value", "expected"), COMPUTE_PORTS_ACCEPTED_CASES)
    def test_a_port_list_is_split_into_an_ordered_tuple(
        self,
        worker_environment: dict[str, str],
        raw_value: str,
        expected: tuple[int, ...],
    ) -> None:
        """The tuple keeps the operator's order and drops only blank segments."""
        worker_environment["COMPUTE_PORTS"] = raw_value

        settings = load_settings(worker_environment)

        assert settings.compute_ports == expected


class TestUnknownKeys:
    """U8 — unknown environment variables are ignored; a field forbids extras."""

    def test_an_unknown_environment_variable_is_ignored(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A stray host variable must not crash the boot or reach the model."""
        worker_environment["TOTALLY_UNKNOWN_SETTING"] = "surprise"

        settings = load_settings(worker_environment)

        assert "totally_unknown_setting" not in settings.model_dump()

    def test_the_model_rejects_an_extra_key(self) -> None:
        """``extra="forbid"`` keeps a typo inside the code loud (conventions §4)."""
        with pytest.raises(ValidationError) as error:
            Settings.model_validate({"bogus_key": "1"})

        kinds = {(item["type"], item["loc"]) for item in error.value.errors()}

        assert ("extra_forbidden", ("bogus_key",)) in kinds, (
            f"an extra key must be refused as extra_forbidden, got {sorted(kinds)}"
        )


class TestFilesystemPaths:
    """U9 — the spool and the model cache are absolute, disjoint paths."""

    @pytest.mark.parametrize(
        ("env_name", "relative_path"),
        (("SPOOL_DIR", "spool"), ("SPOOL_DIR", "./spool"), ("MODEL_CACHE_DIR", "model-cache")),
    )
    def test_a_relative_directory_is_a_boot_error(
        self, worker_environment: dict[str, str], env_name: str, relative_path: str
    ) -> None:
        """A path resolved against an unknown working directory is not a spool."""
        worker_environment[env_name] = relative_path

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert env_name in error.value.keys

    @pytest.mark.parametrize(
        "spool_dir",
        (
            "/var/lib/openpic/model-cache/nested-spool",
            "/var/lib/openpic/model-cache",
        ),
    )
    def test_the_spool_may_not_be_nested_inside_the_model_cache(
        self, worker_environment: dict[str, str], spool_dir: str
    ) -> None:
        """A wiped spool must never be able to delete a cached model."""
        worker_environment["SPOOL_DIR"] = spool_dir
        worker_environment["MODEL_CACHE_DIR"] = "/var/lib/openpic/model-cache"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert "SPOOL_DIR" in error.value.keys
        assert "MODEL_CACHE_DIR" in error.value.keys

    @pytest.mark.parametrize(
        "model_cache_dir",
        (
            "/var/lib/openpic/spool/model-cache",
            "/var/lib/openpic/spool",
        ),
    )
    def test_the_model_cache_may_not_be_nested_inside_the_spool(
        self, worker_environment: dict[str, str], model_cache_dir: str
    ) -> None:
        """A spool wipe must not reach into the model cache from below either."""
        worker_environment["SPOOL_DIR"] = "/var/lib/openpic/spool"
        worker_environment["MODEL_CACHE_DIR"] = model_cache_dir

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert "SPOOL_DIR" in error.value.keys
        assert "MODEL_CACHE_DIR" in error.value.keys

    def test_sibling_directories_are_accepted(self, worker_environment: dict[str, str]) -> None:
        """Two absolute, disjoint paths are the supported layout."""
        worker_environment["SPOOL_DIR"] = "/var/lib/openpic/spool"
        worker_environment["MODEL_CACHE_DIR"] = "/var/lib/openpic/models"

        settings = load_settings(worker_environment)

        assert settings.spool_dir == Path("/var/lib/openpic/spool")
        assert settings.model_cache_dir == Path("/var/lib/openpic/models")


class TestFrozenModel:
    """U10 — a loaded configuration cannot be mutated by a later stage."""

    def test_mutating_a_field_raises_and_leaves_the_value_unchanged(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A frozen model refuses assignment with ``frozen_instance``."""
        settings = load_settings(worker_environment)

        with pytest.raises(ValidationError) as error:
            settings.max_concurrency = 4

        assert [item["type"] for item in error.value.errors()] == ["frozen_instance"]
        assert settings.max_concurrency == 8


class TestMatchingDecisionKnobs:
    """U11 — a matching decision is read from the config channel, never from env."""

    @pytest.mark.parametrize(("provided_name", "expected_key"), MATCHING_DECISION_ENVIRONMENT_CASES)
    def test_a_matching_decision_knob_is_refused_from_the_environment(
        self,
        worker_environment: dict[str, str],
        provided_name: str,
        expected_key: str,
    ) -> None:
        """Any spelling of the knob is a boot error, so it cannot silently apply."""
        worker_environment[provided_name] = "10"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert expected_key in error.value.keys

    @pytest.mark.parametrize("forbidden", MATCHING_DECISION_NAMES)
    def test_the_settings_model_exposes_no_matching_decision_field(self, forbidden: str) -> None:
        """The env model has no field whose name normalises to a decision knob."""
        normalized = forbidden.replace("_", "").lower()
        declared = {name.replace("_", "").lower() for name in Settings.model_fields}

        assert normalized not in declared, (
            f"{forbidden!r} is a config-channel value (conventions §7); the env model "
            "must not expose it"
        )


class TestEnvironmentTemplate:
    """U12 — ``.env.example`` stays derivable from the model (OP-153 review)."""

    def test_every_settings_field_is_documented_in_the_template(self, repo_root: Path) -> None:
        """A new knob cannot land without its documented environment name."""
        documented = _documented_names((repo_root / ".env.example").read_text(encoding="utf-8"))
        missing = sorted(
            name.upper() for name in Settings.model_fields if name.upper() not in documented
        )

        assert missing == [], (
            ".env.example must document every Settings field, so the environment surface "
            f"cannot drift from its documentation; missing: {missing}"
        )


#: U13 — the two host-timing knobs of OP-168 F7 (``maxAttempts`` is absent on
#: purpose: it is a matching decision the config channel supplies, conventions
#: §7). The bounds are the inclusive ranges ``.env.example`` must document.
RETRY_BASE_DELAY_ENVIRONMENT = "RETRY_BASE_DELAY_MS"
RETRY_JITTER_ENVIRONMENT = "RETRY_JITTER_MS"
RETRY_BASE_DELAY_BOUNDS = (1, 60_000)
RETRY_JITTER_BOUNDS = (0, 60_000)
RETRY_BASE_DELAY_DEFAULT = 250
RETRY_JITTER_DEFAULT = 50

#: The reason the pair rule states. It is fixed text: a boot error names keys and
#: never a value from the environment (``_reason``'s docstring).
RETRY_JITTER_PAIR_REASON = "must not exceed the base delay"

#: F3 — the three float quality knobs are scores, so each domain is the unit
#: interval, and the brightness band's two ends are a pair rule of their own
#: (conventions §7: "every knob is a ``Settings`` field with a range validator").
SELFIE_MIN_BLUR_ENVIRONMENT = "SELFIE_MIN_BLUR_SCORE"
SELFIE_BRIGHTNESS_MIN_ENVIRONMENT = "SELFIE_BRIGHTNESS_MIN"
SELFIE_BRIGHTNESS_MAX_ENVIRONMENT = "SELFIE_BRIGHTNESS_MAX"
SELFIE_SCORE_BOUNDS = (0.0, 1.0)

#: The reason the brightness pair rule states. It is fixed text: a boot error
#: names the two keys and never a value from the environment.
SELFIE_BRIGHTNESS_PAIR_REASON = "must be below the maximum brightness"

#: One out-of-domain value per score knob. A blur floor of 5.0 boots today and
#: then refuses every selfie, which is the failure this table pins.
SELFIE_SCORE_REFUSED_CASES: tuple[tuple[str, str], ...] = (
    (SELFIE_MIN_BLUR_ENVIRONMENT, "5.0"),
    (SELFIE_MIN_BLUR_ENVIRONMENT, "-0.1"),
    (SELFIE_MIN_BLUR_ENVIRONMENT, "1.1"),
    (SELFIE_BRIGHTNESS_MIN_ENVIRONMENT, "-0.1"),
    (SELFIE_BRIGHTNESS_MIN_ENVIRONMENT, "1.1"),
    (SELFIE_BRIGHTNESS_MAX_ENVIRONMENT, "-0.1"),
    (SELFIE_BRIGHTNESS_MAX_ENVIRONMENT, "1.1"),
)

#: The inclusive domain ends each score knob must accept. The band's pair rule
#: keeps ``SELFIE_BRIGHTNESS_MIN=1.0`` unusable (no maximum can exceed it), so
#: only the ends that still leave a legal band are here.
SELFIE_SCORE_ACCEPTED_CASES: tuple[tuple[str, str, str, float], ...] = (
    (SELFIE_MIN_BLUR_ENVIRONMENT, "0.0", "selfie_min_blur_score", 0.0),
    (SELFIE_MIN_BLUR_ENVIRONMENT, "1.0", "selfie_min_blur_score", 1.0),
    (SELFIE_BRIGHTNESS_MIN_ENVIRONMENT, "0.0", "selfie_brightness_min", 0.0),
    (SELFIE_BRIGHTNESS_MAX_ENVIRONMENT, "1.0", "selfie_brightness_max", 1.0),
)

#: A sentinel, so an absent field fails as an assertion that names it instead of
#: surfacing as an ``AttributeError`` from the spec's own helper.
_ABSENT = object()


def _declared(settings: Settings, field_name: str, environment_name: str) -> object:
    """Return one loaded field, failing with the environment key it must answer to.

    Args:
        settings: The one validated environment.
        field_name: The model field the card names.
        environment_name: The environment key the field reads.

    Returns:
        The loaded value.

    """
    observed: object = getattr(settings, field_name, _ABSENT)
    if observed is _ABSENT:
        pytest.fail(
            f"Settings must carry {field_name} (env {environment_name}): the stage retry "
            "budget's delay numbers are host timing, so they are environment knobs and "
            "not matching decisions"
        )
    return observed


def _quality_knob(settings: Settings, field_name: str, environment_name: str) -> float:
    """Return one loaded selfie quality score, naming the key it must answer to.

    Args:
        settings: The one validated environment.
        field_name: The model field the card names.
        environment_name: The environment key the field reads.

    Returns:
        The loaded score.

    """
    observed: object = getattr(settings, field_name, _ABSENT)
    if observed is _ABSENT:
        pytest.fail(
            f"Settings must carry {field_name} (env {environment_name}): the selfie quality "
            "gate's three scores are bounded knobs, and a score that is not a loaded field "
            "is a literal in the arm (conventions §7)"
        )
    return cast("float", observed)


class TestRetryTimingKnobs:
    """U13 — the stage budget's two timing knobs are bounded Settings fields."""

    def test_the_base_delay_defaults_to_its_documented_value(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A deployment that omits the knob still spends the documented first delay."""
        settings = load_settings(_minimal_environment(worker_environment))

        observed = _declared(settings, "retry_base_delay_ms", RETRY_BASE_DELAY_ENVIRONMENT)

        assert observed == RETRY_BASE_DELAY_DEFAULT

    def test_the_jitter_defaults_to_its_documented_value(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An omitted jitter is the documented 50 ms, never an unseeded default."""
        settings = load_settings(_minimal_environment(worker_environment))

        observed = _declared(settings, "retry_jitter_ms", RETRY_JITTER_ENVIRONMENT)

        assert observed == RETRY_JITTER_DEFAULT

    @pytest.mark.parametrize(
        ("env_name", "raw_value", "field_name", "expected"),
        (
            (RETRY_BASE_DELAY_ENVIRONMENT, "1500", "retry_base_delay_ms", 1500),
            (RETRY_JITTER_ENVIRONMENT, "20", "retry_jitter_ms", 20),
        ),
        ids=["base-delay", "jitter"],
    )
    def test_a_timing_knob_loads_its_integer_value_from_the_environment(
        self,
        worker_environment: dict[str, str],
        env_name: str,
        raw_value: str,
        field_name: str,
        expected: int,
    ) -> None:
        """The environment string arrives as an ``int``, so no delay is ever parsed."""
        worker_environment[env_name] = raw_value

        settings = load_settings(worker_environment)

        assert _declared(settings, field_name, env_name) == expected

    def test_the_base_delay_accepts_its_upper_bound(
        self, worker_environment: dict[str, str]
    ) -> None:
        """60000 is legal, so the base's upper bound is inclusive."""
        worker_environment[RETRY_BASE_DELAY_ENVIRONMENT] = "60000"

        settings = load_settings(worker_environment)

        assert _declared(settings, "retry_base_delay_ms", RETRY_BASE_DELAY_ENVIRONMENT) == 60_000

    def test_the_jitter_accepts_its_lower_bound_of_zero(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Zero is a legal jitter: a deterministic host spends no random delay."""
        worker_environment[RETRY_JITTER_ENVIRONMENT] = "0"

        settings = load_settings(worker_environment)

        assert _declared(settings, "retry_jitter_ms", RETRY_JITTER_ENVIRONMENT) == 0

    def test_the_lowest_legal_pair_is_accepted(self, worker_environment: dict[str, str]) -> None:
        """Base 1 with jitter 0 is legal, so the base's lower bound is inclusive."""
        worker_environment[RETRY_BASE_DELAY_ENVIRONMENT] = "1"
        worker_environment[RETRY_JITTER_ENVIRONMENT] = "0"

        settings = load_settings(worker_environment)

        assert _declared(settings, "retry_base_delay_ms", RETRY_BASE_DELAY_ENVIRONMENT) == 1
        assert _declared(settings, "retry_jitter_ms", RETRY_JITTER_ENVIRONMENT) == 0

    def test_the_two_upper_bounds_are_accepted_together(
        self, worker_environment: dict[str, str]
    ) -> None:
        """60000/60000 is legal, so neither upper bound is tightened to keep the pair."""
        worker_environment[RETRY_BASE_DELAY_ENVIRONMENT] = "60000"
        worker_environment[RETRY_JITTER_ENVIRONMENT] = "60000"

        settings = load_settings(worker_environment)

        assert _declared(settings, "retry_base_delay_ms", RETRY_BASE_DELAY_ENVIRONMENT) == 60_000
        assert _declared(settings, "retry_jitter_ms", RETRY_JITTER_ENVIRONMENT) == 60_000

    @pytest.mark.parametrize(
        ("env_name", "raw_value", "lower", "upper"),
        (
            (RETRY_BASE_DELAY_ENVIRONMENT, "0", 1, 60_000),
            (RETRY_BASE_DELAY_ENVIRONMENT, "60001", 1, 60_000),
            (RETRY_JITTER_ENVIRONMENT, "-1", 0, 60_000),
            (RETRY_JITTER_ENVIRONMENT, "60001", 0, 60_000),
        ),
        ids=["base-zero", "base-above", "jitter-negative", "jitter-above"],
    )
    def test_an_out_of_range_timing_knob_is_a_boot_error_naming_key_and_bounds(
        self,
        worker_environment: dict[str, str],
        env_name: str,
        raw_value: str,
        lower: int,
        upper: int,
    ) -> None:
        """The refusal names the key and states its declared range, so the fix is obvious."""
        worker_environment[env_name] = raw_value

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        message = str(error.value)

        assert env_name in error.value.keys
        assert re.search(rf"\b{lower}\b", message), (
            f"the {env_name} error must state its lower bound {lower}, got {message!r}"
        )
        assert re.search(rf"\b{upper}\b", message), (
            f"the {env_name} error must state its upper bound {upper}, got {message!r}"
        )


class TestTheRetryTimingPairIsCheckedAtBoot:
    """U14 — a jitter above the base is refused at load, not when an item runs."""

    def test_a_jitter_above_the_base_is_refused_naming_both_environment_keys(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The work-model refuses the pair; the boot must refuse it first."""
        worker_environment[RETRY_BASE_DELAY_ENVIRONMENT] = "100"
        worker_environment[RETRY_JITTER_ENVIRONMENT] = "500"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert set(error.value.keys) == {
            RETRY_BASE_DELAY_ENVIRONMENT,
            RETRY_JITTER_ENVIRONMENT,
        }
        assert RETRY_JITTER_PAIR_REASON in str(error.value), (
            f"the pair refusal must state the rule in fixed words, got {str(error.value)!r}"
        )

    def test_the_pair_error_carries_no_value_from_the_environment(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A boot error names keys and never echoes the configured numbers."""
        worker_environment[RETRY_BASE_DELAY_ENVIRONMENT] = "100"
        worker_environment[RETRY_JITTER_ENVIRONMENT] = "500"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        message = str(error.value)
        echoed = [value for value in ("100", "500") if value in message]

        assert echoed == [], f"the boot error echoes environment values: {echoed}"

    def test_a_jitter_equal_to_the_base_is_accepted(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The pair rule is ``jitter <= base``, so equality is a legal delay window."""
        worker_environment[RETRY_BASE_DELAY_ENVIRONMENT] = "100"
        worker_environment[RETRY_JITTER_ENVIRONMENT] = "100"

        settings = load_settings(worker_environment)

        assert _declared(settings, "retry_base_delay_ms", RETRY_BASE_DELAY_ENVIRONMENT) == 100
        assert _declared(settings, "retry_jitter_ms", RETRY_JITTER_ENVIRONMENT) == 100


def _comment_block_above(lines: list[str], index: int) -> str:
    """Return the contiguous comment lines directly above a template line.

    Args:
        lines: The template's lines.
        index: The index of the ``NAME=value`` line.

    Returns:
        The comment text, joined with newlines, or the empty string.

    """
    block: list[str] = []
    position = index - 1
    while position >= 0 and lines[position].strip().startswith("#"):
        block.append(lines[position].strip())
        position -= 1
    return "\n".join(reversed(block))


class TestRetryTimingEnvironmentTemplate:
    """U15 — ``.env.example`` documents both timing keys with range and default."""

    @pytest.mark.parametrize(
        ("env_name", "bounds", "default"),
        (
            (RETRY_BASE_DELAY_ENVIRONMENT, RETRY_BASE_DELAY_BOUNDS, RETRY_BASE_DELAY_DEFAULT),
            (RETRY_JITTER_ENVIRONMENT, RETRY_JITTER_BOUNDS, RETRY_JITTER_DEFAULT),
        ),
        ids=["base-delay", "jitter"],
    )
    def test_the_template_documents_the_key_its_range_and_its_default(
        self,
        repo_root: Path,
        env_name: str,
        bounds: tuple[int, int],
        default: int,
    ) -> None:
        """An operator reads the range and the default from the template, not the source."""
        lines = (repo_root / ".env.example").read_text(encoding="utf-8").splitlines()
        index = next(
            (
                position
                for position, line in enumerate(lines)
                if line.partition("=")[0].strip() == env_name
            ),
            None,
        )

        assert index is not None, (
            f".env.example must document {env_name}, because a new Settings field "
            "needs a line in the template (conventions §7)"
        )
        comment = _comment_block_above(lines, index)
        assert f"Default: {default}" in comment, (
            f"the {env_name} entry must state its default {default}, got {comment!r}"
        )
        assert f"{bounds[0]}-{bounds[1]}" in comment, (
            f"the {env_name} entry must state its range {bounds[0]}-{bounds[1]}, got {comment!r}"
        )


class TestTheSelfieQualityKnobsAreBounded:
    """F3 — every quality score is bounded, and the brightness band is a pair rule."""

    @pytest.mark.parametrize(
        ("env_name", "raw_value"),
        SELFIE_SCORE_REFUSED_CASES,
        ids=[f"{name.lower()}-{value}" for name, value in SELFIE_SCORE_REFUSED_CASES],
    )
    def test_an_out_of_domain_score_is_a_boot_error_naming_key_and_domain(
        self, worker_environment: dict[str, str], env_name: str, raw_value: str
    ) -> None:
        """A score is a fraction of one, so 5.0 and -0.1 must never boot."""
        worker_environment[env_name] = raw_value

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        message = str(error.value)
        lower, upper = SELFIE_SCORE_BOUNDS

        assert env_name in error.value.keys, (
            f"an out-of-domain {env_name} must be a boot error naming the key, got "
            f"{error.value.keys}: {message}"
        )
        assert re.search(rf"\b{lower}\b.*\b{upper}\b", message), (
            f"the {env_name} error must state its domain {lower}-{upper}, got {message!r}"
        )

    @pytest.mark.parametrize(
        ("env_name", "raw_value", "field_name", "expected"),
        SELFIE_SCORE_ACCEPTED_CASES,
        ids=[f"{name.lower()}-{value}" for name, value, _, _ in SELFIE_SCORE_ACCEPTED_CASES],
    )
    def test_the_inclusive_domain_ends_are_accepted(
        self,
        worker_environment: dict[str, str],
        env_name: str,
        raw_value: str,
        field_name: str,
        expected: float,
    ) -> None:
        """Both ends of the unit interval are legal scores, so neither is truncated."""
        worker_environment[env_name] = raw_value

        settings = load_settings(worker_environment)

        assert _quality_knob(settings, field_name, env_name) == expected

    @pytest.mark.parametrize(
        ("minimum", "maximum"),
        [("0.9", "0.1"), ("0.5", "0.5")],
        ids=["inverted", "equal"],
    )
    def test_a_band_whose_minimum_is_not_below_its_maximum_is_refused(
        self, worker_environment: dict[str, str], minimum: str, maximum: str
    ) -> None:
        """The band rule is ``MIN < MAX``, so an inverted or empty band never boots."""
        worker_environment[SELFIE_BRIGHTNESS_MIN_ENVIRONMENT] = minimum
        worker_environment[SELFIE_BRIGHTNESS_MAX_ENVIRONMENT] = maximum

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        assert set(error.value.keys) == {
            SELFIE_BRIGHTNESS_MIN_ENVIRONMENT,
            SELFIE_BRIGHTNESS_MAX_ENVIRONMENT,
        }, (
            "a pair refusal names both ends of the band, got "
            f"{sorted(error.value.keys)}: {error.value}"
        )
        assert SELFIE_BRIGHTNESS_PAIR_REASON in str(error.value), (
            f"the pair refusal must state the rule in fixed words, got {str(error.value)!r}"
        )

    def test_the_pair_error_carries_no_value_from_the_environment(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A boot error names keys and never echoes the configured fractions."""
        worker_environment[SELFIE_BRIGHTNESS_MIN_ENVIRONMENT] = "0.9"
        worker_environment[SELFIE_BRIGHTNESS_MAX_ENVIRONMENT] = "0.1"

        with pytest.raises(ConfigError) as error:
            load_settings(worker_environment)

        message = str(error.value)
        echoed = [value for value in ("0.9", "0.1") if value in message]

        assert echoed == [], f"the boot error echoes environment values: {echoed}"

    def test_the_widest_legal_band_is_accepted(self, worker_environment: dict[str, str]) -> None:
        """0.0 to 1.0 is the widest band, so neither end is tightened to keep the pair."""
        worker_environment[SELFIE_BRIGHTNESS_MIN_ENVIRONMENT] = "0.0"
        worker_environment[SELFIE_BRIGHTNESS_MAX_ENVIRONMENT] = "1.0"

        settings = load_settings(worker_environment)

        assert (
            _quality_knob(settings, "selfie_brightness_min", SELFIE_BRIGHTNESS_MIN_ENVIRONMENT)
            == 0.0
        )
        assert (
            _quality_knob(settings, "selfie_brightness_max", SELFIE_BRIGHTNESS_MAX_ENVIRONMENT)
            == 1.0
        )
