"""U10 — the fake backend is collected over the port's conformance suite.

Contract: `docs/CONVENTIONS.md` §3 ("Every test exercises the inference port through
a fake backend") and §7 (the backend is selected by the environment), plus the card's
U10: the fake engine "satisfies the same conformance suite as the real engine, with
identical observable behaviour for the pipeline arms".

This module only chooses the harness — the fake adapter the boot builds when
``INFERENCE_BACKEND=fake``, over a real ``ModelCache`` in a throw-away directory and
a downloader that counts. The specs themselves live in
``fixtures/inference_contract.py``, and ``tests/gpu/test_inference_onnx.py``
collects the same class over the real engine, so "identical behaviour" is one
parametrisation of one contract rather than two suites that can drift.

The module is hermetic: the fake engine imports no vendor SDK and the cache is served
by an in-memory downloader, so no spec opens a socket.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fakes.inference_engine import CountingDownloader, ProbeDevice
from fixtures.inference_contract import (
    FACE_PAYLOAD,
    InferenceHarness,
    InferencePortConformance,
    build_model_set,
    memory_logger,
)
from openpic_worker.adapters.inference.get_engine import build_engine
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.inference import Device
from openpic_worker.inference.model_cache import ModelCache

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.unit


@pytest.fixture
def build(worker_environment: dict[str, str], tmp_path: Path) -> Callable[[], InferenceHarness]:
    """Build one fake-backend harness, wired the way the boot wires it.

    Args:
        worker_environment: The valid environment from the shared fixture.
        tmp_path: The one writable directory this cache may use.

    Returns:
        The builder the shared suite opens and closes.

    """
    downloader = CountingDownloader()
    logger, sink = memory_logger()
    cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=downloader)
    engine = build_engine(
        load_settings({**worker_environment, "INFERENCE_BACKEND": "fake"}),
        logger=logger,
        probe=ProbeDevice(available=frozenset({Device.cpu})),
    )
    model_set = build_model_set()

    return lambda: InferenceHarness(
        engine=engine,
        model_set=model_set,
        cache=cache,
        image=FACE_PAYLOAD,
        logger=logger,
        sink=sink,
    )


class TestFakeEngineConformance(InferencePortConformance):
    """U10 — the fake backend, held to the contract the real backend also meets."""
