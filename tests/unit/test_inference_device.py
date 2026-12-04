"""U8 — no device present is a logged CPU fallback, never an outage.

Contract: `docs/CONVENTIONS.md` §6.2 (`warn` is "degraded but continuing: CPU
fallback, ...") and §6.4 (the event is ``inference.cpu_fallback``), §7 (the compute
provider is an environment knob: the host knows which accelerator it was given) and
§3 ("No GPU in CI ... every test exercises the inference port through a fake
backend"). `docs/API Contract.md` §10.3.2 reports the device as ``gpu.present``, so a
host that silently believed it had a GPU would report a lie to the heartbeat.

The fallback is a decision with a reason, so the specs pin four things: the device it
returns, the one warning it emits, the reason that warning names, and that the
worker keeps serving afterwards. A silent downgrade is the failure mode this card
exists to prevent, so "no warning" is itself asserted on the two paths where no
downgrade happened.

These modules do not exist yet: this file is the specification the implementation is
written against (conventions §2, RED).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fakes.inference_engine import CountingDownloader, ProbeDevice
from fixtures.inference_contract import build_model_set, memory_logger
from fixtures.log_records import records_for
from openpic_worker.adapters.inference.get_engine import build_engine
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.inference import Device
from openpic_worker.inference.device import select_device
from openpic_worker.inference.model_cache import ModelCache

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The one event a downgrade emits (conventions §6.4).
CPU_FALLBACK_EVENT = "inference.cpu_fallback"

#: The reason a worker with no device reports: the device is absent, not broken.
NO_DEVICE_REASON = "no_cuda_device"

#: The devices a host may or may not present.
NO_DEVICES = frozenset()
CUDA_PRESENT = frozenset({Device.cuda})


class TestTheDeviceSelection:
    """U8 — with no device present the engine selects CPU and says why."""

    def test_no_device_present_selects_the_cpu(self) -> None:
        """A host without an accelerator runs the engine on the CPU."""
        _logger, _sink = memory_logger()

        selected = select_device(
            Device.cuda, probe=ProbeDevice(available=NO_DEVICES), logger=_logger
        )

        assert selected is Device.cpu, (
            f"a host with no CUDA device must select the CPU, got {selected!r}"
        )

    def test_the_fallback_logs_exactly_one_warning(self) -> None:
        """One line per downgrade, at ``warn``: degraded but continuing."""
        logger, sink = memory_logger()

        select_device(Device.cuda, probe=ProbeDevice(available=NO_DEVICES), logger=logger)

        fallbacks = records_for(sink, CPU_FALLBACK_EVENT)
        assert len(fallbacks) == 1, (
            f"a downgrade owes exactly one {CPU_FALLBACK_EVENT} line, got {len(fallbacks)}"
        )
        assert fallbacks[0].level == "warn", (
            f"a CPU fallback is degraded-but-continuing, so it is a warning; "
            f"got {fallbacks[0].level!r}"
        )

    def test_the_warning_names_the_reason(self) -> None:
        """An operator must be able to tell "no device" from "device failed"."""
        logger, sink = memory_logger()

        select_device(Device.cuda, probe=ProbeDevice(available=NO_DEVICES), logger=logger)

        fallback = records_for(sink, CPU_FALLBACK_EVENT)[0]
        assert fallback.model_dump().get("reason") == NO_DEVICE_REASON, (
            f"the fallback must name its reason {NO_DEVICE_REASON!r}, got {fallback.model_dump()!r}"
        )

    def test_a_present_device_is_used_without_a_warning(self) -> None:
        """The normal path is silence: only a downgrade is an event."""
        logger, sink = memory_logger()

        selected = select_device(
            Device.cuda, probe=ProbeDevice(available=CUDA_PRESENT), logger=logger
        )

        assert selected is Device.cuda, f"a present device must be used, got {selected!r}"
        assert records_for(sink, CPU_FALLBACK_EVENT) == [], (
            "no downgrade happened, so no cpu_fallback line may be written"
        )

    def test_an_explicit_cpu_request_is_not_a_downgrade(self) -> None:
        """A requested CPU run (``COMPUTE_GPU=false``) is a choice, so it needs no warning."""
        logger, sink = memory_logger()

        selected = select_device(Device.cpu, probe=ProbeDevice(available=NO_DEVICES), logger=logger)

        assert selected is Device.cpu
        assert records_for(sink, CPU_FALLBACK_EVENT) == [], (
            "an explicitly requested CPU run is not a fallback"
        )


class TestTheExplicitCpuRequest:
    """U8/D5 — the device knob is ``COMPUTE_GPU``, not ``COMPUTE_PROVIDER``."""

    def test_a_disabled_gpu_keeps_the_engine_on_the_cpu(
        self, worker_environment: dict[str, str]
    ) -> None:
        """``COMPUTE_GPU=false`` selects the CPU even when the probe reports CUDA."""
        logger, sink = memory_logger()
        settings = load_settings(
            {**worker_environment, "INFERENCE_BACKEND": "fake", "COMPUTE_GPU": "false"}
        )

        engine = build_engine(settings, logger=logger, probe=ProbeDevice(available=CUDA_PRESENT))
        engine.close()

        assert engine.device is Device.cpu, (
            "a host that set COMPUTE_GPU=false must run on the CPU even though the probe "
            f"reports CUDA; the device is read from the wrong knob if it says {engine.device!r}"
        )
        assert records_for(sink, CPU_FALLBACK_EVENT) == [], (
            "an explicitly requested CPU run is not a downgrade, so no cpu_fallback line"
        )


class TestTheFallbackKeepsServing:
    """U8 — the fallback continues: it never crashes and never stops the engine."""

    async def test_a_worker_with_no_device_still_loads_and_detects(
        self, worker_environment: dict[str, str], tmp_path: Path
    ) -> None:
        """The degraded run is a run: a face is still found on the CPU."""
        logger, sink = memory_logger()
        settings = load_settings(
            {**worker_environment, "INFERENCE_BACKEND": "fake", "COMPUTE_GPU": "true"}
        )
        cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=CountingDownloader())

        engine = build_engine(settings, logger=logger, probe=ProbeDevice(available=NO_DEVICES))
        await engine.load(build_model_set(), cache=cache)
        detections = engine.detect(b"\xff\xd8\xff\xe0degraded-run")
        engine.close()

        assert engine.device is Device.cpu, (
            f"the built engine must report the CPU it fell back to, got {engine.device!r}"
        )
        assert len(detections) >= 1, "a degraded run still finds the face"
        assert len(records_for(sink, CPU_FALLBACK_EVENT)) == 1, (
            "the one downgrade must be reported once, not once per inference"
        )
