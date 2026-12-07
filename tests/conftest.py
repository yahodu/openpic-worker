"""Shared fixtures for the OpenPic worker suite (conventions §3).

The fixtures here stay deliberately thin. Every guard spec reads the artefact it
polices from disk instead of importing it, because the toolchain those guards
describe does not exist yet when the specs are written (conventions §2, RED).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from fixtures.markers import LAYER_MARKERS, layer_marker_for_path

#: The harness's pytest plugins. `fixtures.budget` is registered by module name so
#: the hook objects a spec imports are the ones the session registered, and the
#: network module carries the two autouse egress guards.
pytest_plugins = ["fixtures.budget", "fixtures.network"]

PASSED_THROUGH_VARIABLES = ("HOME", "LANG", "LC_ALL", "TMPDIR", "XDG_CACHE_HOME")
RUNTIME_PATH_DIRECTORIES = ("/usr/local/bin", "/usr/bin", "/bin")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply the directory's layer marker to an item that declares none.

    The applied marker is what the `-m` selection reads, so a module dropped into
    `tests/e2e` is excluded from the default run before its own `pytestmark` is
    written. An item that already declares a layer keeps it: this hook fills a
    gap, it never corrects a wrong declaration.

    Args:
        items: The collected items of the session.

    """
    for item in items:
        if any(mark.name in LAYER_MARKERS for mark in item.iter_markers()):
            continue

        layer = layer_marker_for_path(item.path)

        if layer is not None:
            item.add_marker(getattr(pytest.mark, layer))


#: A complete, valid worker environment for the configuration specs (OP-154).
#: Every value is an obvious test literal: hosts end in ``.test`` (RFC 6761
#: reserves it) and every credential carries a recognisable marker, so a leaked
#: secret is trivial to spot in a failure message. The specs override one key at
#: a time; a spec that needs a *minimal* environment uses only the required
#: names it selects from here.
WORKER_ENVIRONMENT: dict[str, str] = {
    # worker lifecycle
    "APP_ENV": "staging",
    "WORKER_ID": "worker-under-test",
    "MAX_CONCURRENCY": "8",
    "CLAIM_BATCH_MAX": "100",
    "IDLE_MAX_BACKOFF_MS": "60000",
    "QUEUE_PAUSE_DEPTH": "10000",
    "SHUTDOWN_GRACE_SECONDS": "25",
    "SPOOL_DIR": "/var/lib/openpic/spool",
    "SPOOL_MAX_BYTES": "10737418240",
    "SPOOL_MAX_AGE_SECONDS": "3600",
    # mongo
    "MONGODB_URI": (
        "mongodb://worker:mongodb-password-value@127.0.0.1:27017/openpic"
        "?replicaSet=rs0&directConnection=true"
    ),
    "MONGODB_DATABASE": "openpic",
    # queue
    "QUEUE_PROVIDER": "upstash",
    "QUEUE_URL": "https://queue.example.test",
    "QUEUE_TOKEN": "queue-token-value",
    "QUEUE_TIMEOUT_MS": "10000",
    # storage
    "STORAGE_PROVIDER": "s3",
    "STORAGE_ENDPOINT": "https://storage.example.test",
    "STORAGE_REGION": "eu-west-1",
    "STORAGE_ACCESS_KEY_ID": "storage-access-key-id-value",
    "STORAGE_SECRET_ACCESS_KEY": "storage-secret-access-key-value",
    "STORAGE_ALLOWED_HOSTS": "storage.example.test,cdn.example.test",
    "STORAGE_BUCKET_ORIGINALS": "originals",
    "STORAGE_BUCKET_THUMBNAILS": "thumbnails",
    "STORAGE_TIMEOUT_MS": "30000",
    # internal API
    "INTERNAL_API_BASE_URL": "https://api.example.test",
    "INTERNAL_API_SECRET": "internal-api-secret-value",
    "INTERNAL_API_TIMEOUT_MS": "10000",
    "HEARTBEAT_SECONDS": "30",
    # logging
    "LOG_SINK": "memory",
    "LOG_LEVEL": "info",
    "LOG_SINK_URL": "https://logs.example.test/ingest",
    "LOG_SINK_TOKEN": "log-sink-token-value",
    "LOG_SINK_BATCH_SIZE": "100",
    "LOG_SINK_QUEUE_MAX": "1000",
    "LOG_SINK_TIMEOUT_MS": "5000",
    "LOG_SINK_RETRY_BUDGET": "3",
    # compute and inference
    # OP-170: COMPUTE_PROVIDER selects the runtime (local|modal|vastai), and the
    # device is chosen by COMPUTE_GPU, so the two are separate questions.
    "COMPUTE_PROVIDER": "local",
    "COMPUTE_GPU": "true",
    "COMPUTE_TOKEN": "assigned-in-env",
    "MODEL_CACHE_DIR": "/var/lib/openpic/model-cache",
    "INFERENCE_BACKEND": "onnxruntime",
    # pipeline
    "INCREMENTAL_LOOKBACK_SECONDS": "300",
    "THUMBNAIL_LONG_EDGE": "600",
    "THUMBNAIL_START_QUALITY": "50",
    "THUMBNAIL_MIN_QUALITY": "40",
    "THUMBNAIL_QUALITY_STEP": "5",
    "THUMBNAIL_TARGET_MAX_BYTES": "71680",
    "WATERMARK_MODE": "event",
    "WATERMARK_ASSET_PATH": "/var/lib/openpic/watermark.png",
}


@pytest.fixture
def worker_environment() -> dict[str, str]:
    """Return a valid worker environment, one fresh copy per test.

    Returns:
        A mapping of environment-variable name to a valid value.

    """
    return dict(WORKER_ENVIRONMENT)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root that holds ``pyproject.toml`` and ``src/``.

    Returns:
        The absolute path of the checkout under test, derived from this file's
        location so the suite works from any working directory.

    """
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tool_environment() -> dict[str, str]:
    """Return an environment that resolves tools only from ``uv`` and the system.

    A gate must prove the project toolchain, not a tool that happens to be on the
    interpreter's ``PATH`` because the test runner supplied it.

    Returns:
        The scrubbed environment for a toolchain subprocess.

    """
    uv = shutil.which("uv")

    assert uv is not None, "uv must be installed to run the toolchain gates"
    environment = {
        name: os.environ[name] for name in PASSED_THROUGH_VARIABLES if name in os.environ
    }
    environment["PATH"] = os.pathsep.join((str(Path(uv).parent), *RUNTIME_PATH_DIRECTORIES))
    return environment
