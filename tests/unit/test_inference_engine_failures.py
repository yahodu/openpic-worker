"""The engine's load-time taxonomy: a missing vendor extra is a ``ModelLoadFailed``.

Contract: ADR-0015 (``ModelLoadFailed`` is the port's load-time refusal, and the boot
path treats it as fatal), ADR-0016 (``onnxruntime`` is an optional extra, so a host that
installed none must still import the module and reach ``load``) and conventions §6.5 (a
failure that reaches the operator's log carries no model path or credential).

Finding **H2** of the PR #235 review is pinned here: ``load`` resolved the vendor factory
*outside* its ``try``, so a host without the extra raised ``ModuleNotFoundError`` past the
port's taxonomy. The spec needs no vendor: this gate installs no ``onnxruntime``
(ADR-0016), so an engine with no injected factory already exercises the path.

The load line the same review asked for is pinned in
``tests/unit/test_inference_lifecycle.py::TestTheLoadLine``, on the one event conventions
§6.4 documents (``inference.model_loaded``): the adapter does not write a second ``info``
line for a lifecycle fact the host already reports.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, cast

import pytest
from fakes.inference_engine import CountingDownloader
from fixtures.inference_contract import build_model_set
from openpic_worker.adapters.inference.onnx import OnnxInferenceEngine
from openpic_worker.contracts.inference import Device
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from pathlib import Path

    from openpic_worker.inference.registry import ModelSet

pytestmark = pytest.mark.unit

#: The vendor runtime ADR-0016 makes an optional extra; the gate installs none.
VENDOR_MODULE = "onnxruntime"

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
