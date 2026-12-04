"""The engine's load-time taxonomy and its load line — the PR #235 review pins.

Contract: ADR-0015 (``ModelLoadFailed`` is the port's load-time refusal, and the boot
path treats it as fatal), ADR-0016 (``onnxruntime`` is an optional extra, so a host that
installed none must still import the module and reach ``load``), ADR-0017 §3
(``revision`` is provenance only, copied onto the model set and **carried into logs**)
and §7 (the provider order per device), plus conventions §6.2/§6.5/§6.3 (one ``info``
line per lifecycle fact, never a credential, the documented field dictionary).

Two findings of the PR #235 review are pinned here, each in its own class:

- **H2** — ``load`` resolved the vendor factory *outside* its ``try``, so a host without
  the extra raised ``ModuleNotFoundError`` past the port's taxonomy. The spec needs no
  vendor: this gate installs no ``onnxruntime`` (ADR-0016), so an engine with no
  injected factory already exercises the path.
- **The load line** — the adapter emitted nothing at ``load``, so an operator could not
  tell which pack or revision served. The spec reads the line through the repo's own
  ``MemorySink``, after the port's redaction and field-dictionary check.

The specs live in their own module because ``tests/unit/test_inference_onnx_engine.py``
and ``tests/fakes/inference_onnx.py`` are being extended by another card in the same
lane (the reload-session pins), and this card adds no shared plumbing. The doubles are
the delivered ones: the factory double records nothing a load spec reads, and its
script refuses to run, so a spec here proves the load path alone.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from typing import TYPE_CHECKING, cast

import pytest
from factories.inference import PACK_REPO
from fakes.inference_engine import CountingDownloader
from fakes.inference_onnx import RecordingSessionFactory, SessionPlan
from fixtures.inference_contract import build_model_set, memory_logger
from openpic_worker.adapters.inference.onnx import OnnxInferenceEngine
from openpic_worker.contracts.inference import Device
from openpic_worker.contracts.work_items import ModelSource
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.inference.registry import REQUIRED_ROLES
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from openpic_worker.inference.registry import ModelSet

pytestmark = pytest.mark.unit

#: The one lifecycle line a load writes (conventions §6.2: one line per lifecycle fact).
LOAD_EVENT = "inference.models.loaded"

#: The vendor runtime ADR-0016 makes an optional extra; the gate installs none.
VENDOR_MODULE = "onnxruntime"

#: The provider order ADR-0017 §7 pins per device, as the load line must carry it.
PROVIDERS_FOR = {
    Device.cuda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    Device.cpu: ("CPUExecutionProvider",),
}

#: The model-set attributes naming each role's cache key, in the load order.
SESSION_KEYS = (
    "detection_key",
    "landmark_key",
    "attribute_key",
    "recognition_key",
)

#: The directory name the spec's throw-away cache lives under.
CACHE_DIR_NAME = "model-cache"


def _cache(tmp_path: Path) -> ModelCache:
    """Return a model cache over an in-memory downloader, in one writable directory.

    Args:
        tmp_path: The one writable directory the cache may use.

    Returns:
        The cache, with no model file present yet.

    """
    return ModelCache(cache_dir=tmp_path / CACHE_DIR_NAME, downloader=CountingDownloader())


def _model_keys(model_set: ModelSet) -> tuple[str, ...]:
    """Return the four model keys the set carries, in the load order.

    Args:
        model_set: The resolved set whose keys are read.

    Returns:
        The four cache keys.

    """
    return tuple(cast("str", getattr(model_set, name)) for name in SESSION_KEYS)


def _never_runs(blob: np.ndarray) -> tuple[np.ndarray, ...]:
    """Refuse to answer a session run: a load spec never executes a model.

    Args:
        blob: The batch the adapter would have fed the model.

    Returns:
        Nothing; this function always raises.

    Raises:
        AssertionError: Always, naming the batch the adapter wrongly ran.

    """
    message = f"a load spec must not run a session, got a batch shaped {blob.shape}"
    raise AssertionError(message)


def _plans(model_set: ModelSet) -> dict[str, SessionPlan]:
    """Return one never-run plan per model key, so the factory can build four sessions.

    Args:
        model_set: The set whose keys name the plans.

    Returns:
        The plan for each of the four model keys.

    """
    return {
        model_key: SessionPlan(output_names=("unused",), script=_never_runs)
        for model_key in _model_keys(model_set)
    }


def _served_set() -> ModelSet:
    """Return the shipped set, with one distinct revision per role.

    The shipped fixture names one revision on all four rows, so a load line that copied
    one role's provenance four times would pass a weaker pin. Moving each role's
    revision makes "each role's own revision" measurable (ADR-0017 §3).

    Returns:
        The resolved set, its rows naming the shipped pack at a per-role revision.

    """
    sources = {
        role: ModelSource(repo=PACK_REPO, revision=f"rev-{role.value}") for role in REQUIRED_ROLES
    }
    return dataclasses.replace(build_model_set(), sources=sources)


class TestAMissingVendorExtra:
    """H2 — a host that installed no inference extra refuses through the port's taxonomy."""

    async def test_a_missing_vendor_extra_is_a_model_load_failed(self, tmp_path: Path) -> None:
        """A load must refuse as retryable infrastructure, never as an ``ImportError``.

        The gate installs no ``onnxruntime`` (ADR-0016), so an engine with no injected
        factory is the real host: the vendor factory cannot be resolved, and that
        failure is a load failure like every other one (ADR-0015). The message must
        name the missing runtime, because that is the one fact an operator needs to fix
        a boot that dies here.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        assert importlib.util.find_spec(VENDOR_MODULE) is None, (
            "this spec measures a host that installed no inference extra (ADR-0016), but "
            f"{VENDOR_MODULE} is importable here, so the refusal cannot occur"
        )
        model_set = build_model_set()
        engine = OnnxInferenceEngine(device=Device.cpu)

        try:
            with pytest.raises(ModelLoadFailed) as refusal:
                await engine.load(model_set, cache=_cache(tmp_path))
        finally:
            engine.close()

        message = str(refusal.value)
        assert VENDOR_MODULE in message, (
            "a load on a host without the extra must name the missing runtime "
            f"({VENDOR_MODULE}), got {message!r}"
        )

    async def test_the_missing_vendor_refusal_names_no_model_key(self, tmp_path: Path) -> None:
        """A load failure reaches the operator's log, so it carries no cache key.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        model_set = build_model_set()
        engine = OnnxInferenceEngine(device=Device.cpu)

        try:
            with pytest.raises(ModelLoadFailed) as refusal:
                await engine.load(model_set, cache=_cache(tmp_path))
        finally:
            engine.close()

        message = str(refusal.value)
        leaked = [token for token in (*_model_keys(model_set), str(tmp_path)) if token in message]
        assert leaked == [], (
            "the load refusal must name no model key and no cache path, got "
            f"{leaked} in {message!r}"
        )


class TestTheLoadLine:
    """The load line — one ``info`` record naming the pack, the revision and the providers."""

    @pytest.mark.parametrize(
        ("device", "expected"),
        [(Device.cuda, PROVIDERS_FOR[Device.cuda]), (Device.cpu, PROVIDERS_FOR[Device.cpu])],
        ids=["cuda", "cpu"],
    )
    async def test_load_writes_one_info_line_naming_the_pack_and_the_providers(
        self, tmp_path: Path, device: Device, expected: tuple[str, ...]
    ) -> None:
        """An operator must be able to tell which pack, revision and providers served.

        ADR-0017 §3 carries ``revision`` into the logs and §7 fixes the provider order
        per device, so one line at ``load`` states both, once, at ``info``.

        Args:
            tmp_path: The one writable directory the cache may use.
            device: The device the engine reports and configures for.
            expected: The provider order that device owes.

        """
        logger, sink = memory_logger()
        model_set = _served_set()
        factory = RecordingSessionFactory(plans=_plans(model_set))
        engine = OnnxInferenceEngine(device=device, session_factory=factory, logger=logger)

        try:
            await engine.load(model_set, cache=_cache(tmp_path))
        finally:
            engine.close()

        events = [record.event for record in sink.records]
        assert events.count(LOAD_EVENT) == 1, (
            f"load must write exactly one {LOAD_EVENT!r} line at info, got {events}"
        )
        record = next(record for record in sink.records if record.event == LOAD_EVENT)
        assert record.level == "info", (
            f"the load line is one lifecycle fact, so it is info, got {record.level!r}"
        )
        payload = record.model_dump(mode="json")
        assert payload.get("spaceKey") == model_set.space_key, (
            f"the load line must name the space it serves, got {payload.get('spaceKey')!r}"
        )
        assert payload.get("providers") == list(expected), (
            f"a {device.value} engine must log the provider order {list(expected)}, "
            f"got {payload.get('providers')!r}"
        )
        assert payload.get("models") == {
            role.value: {"repo": PACK_REPO, "revision": f"rev-{role.value}"}
            for role in REQUIRED_ROLES
        }, (
            "the load line must name each role's own repo and revision (ADR-0017 §3), "
            f"got {payload.get('models')!r}"
        )

    async def test_the_load_line_carries_no_model_path_or_cache_key(self, tmp_path: Path) -> None:
        """The line goes to the operator's sink, so it may not carry a path or a key.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        logger, sink = memory_logger()
        model_set = _served_set()
        factory = RecordingSessionFactory(plans=_plans(model_set))
        engine = OnnxInferenceEngine(device=Device.cpu, session_factory=factory, logger=logger)

        try:
            await engine.load(model_set, cache=_cache(tmp_path))
        finally:
            engine.close()

        records = [record for record in sink.records if record.event == LOAD_EVENT]
        assert len(records) == 1, (
            f"load must write exactly one {LOAD_EVENT!r} line, got "
            f"{[record.event for record in sink.records]}"
        )
        serialized = json.dumps(records[0].model_dump(mode="json"))
        leaked = [
            token for token in (*_model_keys(model_set), str(tmp_path)) if token in serialized
        ]
        assert leaked == [], (
            "the load line must name provenance, never a model path or a cache key: "
            f"got {leaked} in {serialized}"
        )
