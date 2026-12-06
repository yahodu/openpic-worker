"""The constants one ``selfie`` item's specs share, importable without the arm.

Contract: `docs/API Contract.md` §10.3.1 (the claim and the lease window), §10.3.3
(the stage budget) and `docs/CONVENTIONS.md` §3 (time and randomness are injected),
§6.3 (the trace and worker ids every line carries) and §9 (an embedding is
biometric data).

The values live here rather than in ``fixtures.selfie_arm`` so a spec whose module
already exists — the lease-guarded ``SelfiesRepository`` — can pin the same facts
without importing the arm module the fixture builds. A spec that imports
``fixtures.selfie_arm`` cannot run until the arm exists, and a RED for the
repository must fail on the repository's behaviour, not on a sibling module's
absence (conventions §2).
"""

from __future__ import annotations

from datetime import UTC, datetime

from openpic_worker.adapters.storage.keys import build_selfie_key

__all__ = [
    "ARM_INSTANT",
    "BRIGHT_RGB",
    "DARK_RGB",
    "INSIDE_BAND_RGB",
    "LEASE_MINUTES",
    "MAX_ATTEMPTS",
    "ORIGINAL_KEY",
    "QUALITY_ENV",
    "RETRY_BASE_DELAY_MS",
    "RETRY_JITTER_MS",
    "RETRY_SEED",
    "SELFIE_VECTOR_SENTINEL",
    "SPACE_KEY",
    "TRACE_ID",
    "WORKER_ID",
]

#: The instant every injected clock answers, so a lease instant is exact.
ARM_INSTANT = datetime(2026, 12, 4, 11, 0, tzinfo=UTC)

#: The worker id the handle, the envelope and every line agree on.
WORKER_ID = "worker-under-test"

#: The trace id every recorded line carries (conventions §6.3).
TRACE_ID = "trace-under-test"

#: The lease window the live configuration carries; never a literal in the arm.
LEASE_MINUTES = 7

#: The attempt ceiling the live configuration carries (schema §18.2).
MAX_ATTEMPTS = 3

#: The two host timing knobs the stage budget spends: 250 ms doubling, no jitter,
#: so the awaited delays are the literal ``[0.25, 0.5]``.
RETRY_BASE_DELAY_MS = 250
RETRY_JITTER_MS = 0

#: The seed the jitter draws from, fixed so one run replays value for value.
RETRY_SEED = 20261204

#: The embedding space the fixture registry serves.
SPACE_KEY = "space_inference_a"

#: The content-addressed key the fixture original lives under (ADR-0013 grammar:
#: ``selfies/<64-hex>``, no extension). Derived from the builder, which is the
#: only spelling of the grammar, so a change there cannot silently break a spec.
ORIGINAL_KEY = build_selfie_key("cd" * 32)

#: An unmistakable element the stored vector carries, so a spec can prove the
#: embedding (or any form of it) never reached a log line (§6.5).
SELFIE_VECTOR_SENTINEL = 123.4567

#: The three solid uploads the gate's brightness band is measured on: a nearly
#: black one, one inside the band and a blown-out one. A solid colour makes the
#: measured luminance unambiguous whichever formula the gate uses, so "too dark"
#: is a property of the photograph and never a scripted number.
DARK_RGB = (12, 34, 56)
INSIDE_BAND_RGB = (140, 140, 140)
BRIGHT_RGB = (250, 250, 250)
#: The quality-gate knobs every spec configures, so no spec depends on a default:
#: a 100-pixel minimum face, a 0.3 blur floor and a 0.2-0.9 brightness band.
QUALITY_ENV: dict[str, str] = {
    "SELFIE_MIN_FACE_PIXELS": "100",
    "SELFIE_MIN_BLUR_SCORE": "0.3",
    "SELFIE_BRIGHTNESS_MIN": "0.2",
    "SELFIE_BRIGHTNESS_MAX": "0.9",
}
