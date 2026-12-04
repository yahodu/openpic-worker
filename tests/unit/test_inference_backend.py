"""U1 and U10 — the inference port's surface, and the backend the environment selects.

Contract: `docs/CONVENTIONS.md` §7 ("backing services ... sit behind ports, selected
by env. Swapping a vendor touches one adapter and one ``Settings`` field") and §8
("no vendor name in a domain field or a domain vocabulary"), plus `docs/API
Contract.md` §17.2 for the model set a load is given.

The port is the swap surface, so it is pinned as a structural contract rather than
as a class name: a double that implements every member satisfies it, a double
missing one does not, and the backend the boot builds is chosen by
``INFERENCE_BACKEND`` (``fake`` here, ``onnxruntime`` on the GPU lane). The fake
backend is measured against the same conformance suite in
``tests/conformance/test_inference_port.py``, which is what makes "identical
observable behaviour" a measurement rather than a claim.

These modules do not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import pytest
from fakes.inference_engine import ProbeDevice, RecordingEngine
from fixtures.inference_contract import memory_logger
from openpic_worker.adapters.inference.fake import FakeInferenceEngine
from openpic_worker.adapters.inference.get_engine import build_engine
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.inference import Device, FaceDetection, FaceEmbedding
from openpic_worker.ports.inference import InferencePort

if TYPE_CHECKING:
    from openpic_worker.logging.port import Logger

pytestmark = pytest.mark.unit

#: The four lifecycle members the port declares (card U1).
LIFECYCLE_MEMBERS = ("load", "detect", "embed", "close")

#: The two facts an engine reports about itself, used by the heartbeat (card U11).
REPORTED_FACTS = ("device", "model_keys")


class _IncompleteEngine:
    """A double that implements every lifecycle member but the close."""

    device = Device.cpu

    async def load(self, model_set: object, *, cache: object) -> None:
        """Accept a model set, doing nothing.

        Args:
            model_set: The set that would be loaded.
            cache: The cache the models would be fetched through.

        """
        del model_set, cache

    def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Return no faces.

        Args:
            image: The image bytes.

        Returns:
            An empty tuple.

        """
        del image
        return ()

    def embed(self, image: bytes, detection: FaceDetection) -> FaceEmbedding:
        """Refuse to embed, because this double is incomplete on purpose.

        Args:
            image: The image bytes.
            detection: The face to embed.

        Raises:
            NotImplementedError: Always.

        """
        del image, detection
        raise NotImplementedError


def _settings(worker_environment: dict[str, str], **overrides: str) -> Settings:
    """Build validated settings with the inference knobs a spec replaces.

    Args:
        worker_environment: The valid environment from the shared fixture.
        **overrides: The environment keys this spec replaces.

    Returns:
        The validated settings.

    """
    return load_settings({**worker_environment, **overrides})


def _build(
    worker_environment: dict[str, str],
    *,
    logger: Logger,
    available: frozenset[Device] = frozenset({Device.cuda}),
) -> InferencePort:
    """Build the engine the boot would build, over the fake backend.

    Args:
        worker_environment: The valid environment from the shared fixture.
        logger: The logger the boot hands the factory.
        available: The devices the probe reports as present.

    Returns:
        The engine, built the way the boot builds it.

    """
    return build_engine(
        _settings(worker_environment, INFERENCE_BACKEND="fake"),
        logger=logger,
        probe=ProbeDevice(available=available),
    )


def _declared_members() -> frozenset[str]:
    """Return every member the port declares, data attributes and methods alike.

    A Protocol declares a data member as a bare annotation, so it never appears as
    an attribute of the class; reading ``__annotations__`` is what makes
    ``device`` and ``model_keys`` measurable.

    Returns:
        The declared member names.

    """
    declared = set(InferencePort.__annotations__)
    declared.update(name for name, member in vars(InferencePort).items() if callable(member))
    return frozenset(declared)


class TestThePortSurface:
    """U1 — the engine is a port with load, detect, embed and close."""

    def test_the_engine_contract_is_a_runtime_checkable_protocol(self) -> None:
        """A port is a Protocol, and a structural check needs it checkable at runtime."""
        assert Protocol in InferencePort.__mro__, (
            "the inference port must be a typing.Protocol, so any backend that "
            f"implements the surface satisfies it; got {InferencePort.__mro__}"
        )
        assert getattr(InferencePort, "_is_runtime_protocol", False) is True, (
            "the port must be @runtime_checkable, or no structural conformance check "
            "is possible and the shared suite cannot be collected over an adapter"
        )

    def test_a_double_with_every_member_satisfies_the_port(self) -> None:
        """The port is runtime-checkable, so conformance is measured, not assumed."""
        assert isinstance(RecordingEngine(), InferencePort), (
            "an engine that implements every port member must satisfy the port"
        )

    def test_a_double_missing_a_member_does_not_satisfy_the_port(self) -> None:
        """A port that every shape satisfies would pin nothing."""
        assert not isinstance(_IncompleteEngine(), InferencePort), (
            "an engine without 'close' must not satisfy the port, so the four "
            "lifecycle members are load, detect, embed and close"
        )

    @pytest.mark.parametrize("member", [*LIFECYCLE_MEMBERS, *REPORTED_FACTS])
    def test_the_port_declares_every_member_the_pipeline_needs(self, member: str) -> None:
        """Every member is on the port, so a caller never reaches into an adapter.

        Args:
            member: The member the port must declare.

        """
        assert member in _declared_members(), (
            f"the inference port must declare {member!r}, got {sorted(_declared_members())}"
        )


class TestTheBackendSelection:
    """U10 — the fake engine is selected by ``INFERENCE_BACKEND``."""

    def test_the_environment_selects_the_fake_backend(
        self, worker_environment: dict[str, str]
    ) -> None:
        """``INFERENCE_BACKEND=fake`` builds the fake adapter, through the port."""
        logger, _sink = memory_logger()

        built = _build(worker_environment, logger=logger)

        assert isinstance(built, InferencePort), (
            f"the built engine must satisfy the port, got {type(built).__name__}"
        )
        assert isinstance(built, FakeInferenceEngine), (
            f"INFERENCE_BACKEND=fake must build the fake adapter, got {type(built).__name__}"
        )

    def test_the_built_engine_reports_the_device_the_probe_answers(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The device the engine reports is the probe's answer, not a literal."""
        logger, _sink = memory_logger()

        built = _build(worker_environment, logger=logger, available=frozenset({Device.cpu}))

        assert built.device is Device.cpu, (
            f"the engine must report the probed device, got {built.device!r}"
        )
