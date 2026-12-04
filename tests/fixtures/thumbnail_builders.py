"""The thumbnail stage under test, wired the way the boot will wire it.

Contract: `docs/CONVENTIONS.md` §3 (every transport, clock, logger and generator is
injected, and no spec touches the network), §6.1 (application code logs through the
``Logger`` port only) and §7 (a backing service sits behind a port). The
completion call is the real ``DerivativeClient`` over an ``httpx`` mock transport,
so the body, the signed request and the reported line are the ones production
sends; only the object store and the control plane's answers are substituted.

The store is a fake that records into a **shared call timeline**, and the control
plane handler appends to the same list, so one assertion measures the ordering of
two different boundaries. Nothing is created at import time: a module-level client
would be the global the injection rule forbids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx
from fakes.api_control_plane import FakeControlPlane
from fakes.recording_storage import RecordingStorage
from openpic_worker.adapters.api.derivative import DerivativeClient
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.media.thumbnail import PillowRenderer, ThumbnailPreset
from openpic_worker.runtime.clock import fixed_clock
from openpic_worker.runtime.random import seeded_random

from fixtures.api_builders import internal_api
from fixtures.api_values import FIXED_INSTANT, TRACE_ID, WORKER_ID
from fixtures.derivative_builders import HANDLE_SEED

if TYPE_CHECKING:
    from pathlib import Path

    from openpic_worker.adapters.api.client import InternalApiClient
    from openpic_worker.media.thumbnail import ThumbnailRenderer, Watermark

__all__ = [
    "CONTENT_TYPE_WEBP",
    "LONG_EDGE",
    "MIN_QUALITY",
    "PROCESSOR_VERSION",
    "QUALITY_STEP",
    "START_QUALITY",
    "TARGET_MAX_BYTES",
    "WATERMARK_VERSION",
    "ThumbnailHarness",
    "thumbnail_harness",
    "thumbnail_preset",
]

#: The configured edge of the derivative (``THUMBNAIL_LONG_EDGE``).
LONG_EDGE = 600

#: The quality the adaptive loop starts at (``THUMBNAIL_START_QUALITY``).
START_QUALITY = 50

#: The quality floor the loop never goes below (``THUMBNAIL_MIN_QUALITY``).
MIN_QUALITY = 40

#: The quality step the loop reduces by (``THUMBNAIL_QUALITY_STEP``).
QUALITY_STEP = 5

#: A ceiling no fixture payload reaches, so a spec that is not about the loop
#: accepts its first encode. The loop's own specs derive their target instead.
TARGET_MAX_BYTES = 10_000_000

#: The processor and watermark versions a derivative is stamped with
#: (``THUMBNAIL_PROCESSOR_VERSION``, ``WATERMARK_VERSION``).
PROCESSOR_VERSION = 3
WATERMARK_VERSION = 2

#: The MIME type a derivative is stored and reported under (contract §10.3.2).
CONTENT_TYPE_WEBP = "image/webp"


@dataclass(frozen=True)
class ThumbnailHarness:
    """Every seam of one thumbnail stage run."""

    storage: RecordingStorage
    derivatives: DerivativeClient
    api: InternalApiClient
    transport: FakeControlPlane
    logger: Logger
    sink: MemorySink
    timeline: list[str]
    preset: ThumbnailPreset
    renderer: ThumbnailRenderer


def thumbnail_preset(
    *,
    long_edge: int = LONG_EDGE,
    start_quality: int = START_QUALITY,
    min_quality: int = MIN_QUALITY,
    quality_step: int = QUALITY_STEP,
    target_max_bytes: int = TARGET_MAX_BYTES,
    processor_version: int = PROCESSOR_VERSION,
    watermark_version: int = WATERMARK_VERSION,
    watermark: Watermark | None = None,
) -> ThumbnailPreset:
    """Build one preset from the fixture values, overriding what a spec names.

    Args:
        long_edge: The configured long side of the derivative.
        start_quality: The quality the adaptive loop starts at.
        min_quality: The quality floor.
        quality_step: The quality reduction per attempt.
        target_max_bytes: The byte ceiling the loop aims for.
        processor_version: The processor version stamped on the derivative.
        watermark_version: The watermark version stamped on the derivative.
        watermark: The watermark to apply, or ``None`` for the unwatermarked preset.

    Returns:
        The validated preset.

    """
    return ThumbnailPreset(
        long_edge=long_edge,
        start_quality=start_quality,
        min_quality=min_quality,
        quality_step=quality_step,
        target_max_bytes=target_max_bytes,
        processor_version=processor_version,
        watermark_version=watermark_version,
        watermark=watermark,
    )


def thumbnail_harness(
    *,
    spool_dir: Path,
    preset: ThumbnailPreset | None = None,
    renderer: ThumbnailRenderer | None = None,
    timeline: list[str] | None = None,
) -> ThumbnailHarness:
    """Build one stage over hand-driven seams.

    Args:
        spool_dir: The one writable directory the stage downloads into.
        preset: The derivative preset; the unwatermarked fixture preset by default.
        renderer: The render seam; the Pillow renderer over ``preset`` by default.
        timeline: The shared call timeline; a fresh one is created when absent.

    Returns:
        The stage's seams, with the store and the control plane recording into one
        timeline.

    """
    sink = MemorySink()
    logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    shared: list[str] = timeline if timeline is not None else []
    control = FakeControlPlane()

    async def record(request: httpx.Request) -> httpx.Response:
        shared.append("report")
        return await control(request)

    api = internal_api(httpx.MockTransport(record), logger=logger, clock=fixed_clock(FIXED_INSTANT))
    chosen = preset if preset is not None else thumbnail_preset()
    return ThumbnailHarness(
        storage=RecordingStorage(spool_dir=spool_dir, timeline=shared),
        derivatives=DerivativeClient(client=api, logger=logger, refs=seeded_random(HANDLE_SEED)),
        api=api,
        transport=control,
        logger=logger,
        sink=sink,
        timeline=shared,
        preset=chosen,
        renderer=renderer if renderer is not None else PillowRenderer(preset=chosen),
    )
