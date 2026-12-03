"""The configured values one internal-API call is built from, as test literals.

Contract: `docs/API Contract.md` §0.2 (the base carries the ``/api/v1`` version
prefix) and §0.3 (``Authorization: Bearer <INTERNAL_API_SECRET>`` plus
``X-Signature``/``X-Timestamp``), and `docs/CONVENTIONS.md` §3 (time comes from an
injected clock) and §6.3 (every line carries ``traceId`` and ``workerId``).

Every value is an obvious test literal: hosts end in ``.test`` (RFC 6761 reserves
it) and the credential is the conftest value, so a leaked secret is trivial to
spot. This module imports nothing from the worker, so the signer's spec can pin a
vector without a client existing.
"""

from __future__ import annotations

from datetime import UTC, datetime

__all__ = [
    "API_CREDENTIAL",
    "BASE_URL",
    "EVENT_ID",
    "FIXED_INSTANT",
    "TENANT_ID",
    "TIMEOUT_MS",
    "TRACE_ID",
    "WORKER_ID",
]

#: The configured control-plane base, carrying the contract's version prefix
#: (`docs/API Contract.md` §0.2: ``https://openpic.in/api/v1``).
BASE_URL = "https://api.example.test/api/v1"

#: The configured shared secret, taken from ``INTERNAL_API_SECRET``.
API_CREDENTIAL = "internal-api-secret-value"

#: The process trace id and worker id the logger context carries (conventions §6.3).
TRACE_ID = "trace-0f0f0f0f0f0f0f0f"
WORKER_ID = "worker-under-test"

#: The envelope a logger is bound with while a work item is in hand: a line that
#: names one item names its tenant and event too (conventions §6.3).
TENANT_ID = "tenant-0a0a0a0a0a0a0a0a"
EVENT_ID = "event-0b0b0b0b0b0b0b0b"

#: The fixed instant the injected clock starts from; no spec reads the wall clock.
FIXED_INSTANT = datetime(2026, 9, 25, 9, 12, tzinfo=UTC)

#: The configured deadline of one control-plane call, in milliseconds.
TIMEOUT_MS = 2_500
