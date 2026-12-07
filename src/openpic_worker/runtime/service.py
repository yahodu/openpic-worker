"""The composition root: one worker process, wired, running and drained.

Contract: `docs/CONVENTIONS.md` §5 (the entrypoint validates its environment and
then claims), §6.1 (the structured stream is stdout), §7 (SIGTERM stops claiming,
drains, flushes and exits 0; every backing service sits behind a port and every
seam is injected), §9 (no credential, object key or vector reaches a line) and
`docs/API Contract.md` §10.3.1/§10.3.2/§10.4 (claim, heartbeat, report and the two
priority keys), plus ADR-0004 (the report route is the single publisher) and
ADR-0007 (the incremental arm owns its profile projection).

`boot.main` builds the process's logger and validates ``Settings``; this module is
everything after that. It builds the one engine host, resolves the first model
set, starts the heartbeat (which is also the config channel), installs the
shutdown handlers, runs the scheduler inside `WorkerLifecycle` — the handlers are
armed before the ready line, so a signal at that line drains rather than killing
the process before it can — and closes the pooled MongoDB client on the way out.

Nothing here creates a task outside the scheduler: the arms, the lease renewals
and the derivative stage all run inside the loop's supervised group, and the
heartbeat is the loop's one auxiliary task, retired by the shutdown path.
"""

from __future__ import annotations

import asyncio
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from openpic_worker import __version__
from openpic_worker.adapters.api.client import InternalApiClient
from openpic_worker.adapters.api.derivative import DerivativeClient
from openpic_worker.adapters.inference.get_engine import OnnxDeviceProbe, build_engine
from openpic_worker.adapters.inference.liveness import build_liveness
from openpic_worker.adapters.mongo.client import close_client, create_client
from openpic_worker.adapters.queue.get_queue import get_queue
from openpic_worker.adapters.storage.get_storage import get_storage
from openpic_worker.config.errors import ConfigError
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.inference.lifecycle import EngineHost, start_engine
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.inference.registry import ModelRegistry
from openpic_worker.media.thumbnail import PillowRenderer, build_thumbnail_preset
from openpic_worker.pipeline.arms.event_image import ArmWiring, run_event_image_item
from openpic_worker.pipeline.arms.match_incremental import (
    MatchIncrementalArmWiring,
    run_match_incremental_item,
)
from openpic_worker.pipeline.arms.selfie import SelfieArmWiring, run_selfie_item
from openpic_worker.pipeline.dispatch import ROUTES
from openpic_worker.pipeline.heartbeat import HeartbeatService
from openpic_worker.pipeline.item_scope import item_logger
from openpic_worker.pipeline.match import MatchWiring
from openpic_worker.pipeline.scheduler import Scheduler
from openpic_worker.pipeline.stages import reporter_for_envelope
from openpic_worker.pipeline.thumbnail_stage import MediaThumbnailStage
from openpic_worker.ports.inference import ModelLoadFailed
from openpic_worker.repositories.base import platform_repo, tenant_repo
from openpic_worker.repositories.collections import PLATFORM_SETTINGS
from openpic_worker.repositories.event_images import EventImagesRepository
from openpic_worker.repositories.face_matches import FaceMatchesRepository
from openpic_worker.repositories.face_models import FaceModelsRepository, active_models
from openpic_worker.repositories.image_faces import ImageFacesRepository
from openpic_worker.repositories.media_assets import MediaAssetsRepository
from openpic_worker.repositories.platform_settings import PlatformSettingsRepository
from openpic_worker.repositories.profiles import ProfilesRepository
from openpic_worker.repositories.selfies import SelfiesRepository
from openpic_worker.runtime.clock import system_clock
from openpic_worker.runtime.config_channel import ConfigChannel
from openpic_worker.runtime.errors import ClassifiedError
from openpic_worker.runtime.lifecycle import (
    ShutdownSignal,
    WorkerLifecycle,
    install_signal_handlers,
)
from openpic_worker.runtime.metrics import WorkerMetrics
from openpic_worker.runtime.random import seeded_random

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from openpic_worker.config.settings import Settings
    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.contracts.work_items import FaceModelDoc, FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger
    from openpic_worker.media.thumbnail import ThumbnailPreset
    from openpic_worker.pipeline.liveness import LivenessSeam
    from openpic_worker.ports.queue import ClaimedMessage
    from openpic_worker.ports.storage import StoragePort
    from openpic_worker.repositories.base import TenantRepository
    from openpic_worker.runtime.clock import Clock

__all__ = ["serve"]

#: The boot's fatal line, the one the process owes when it cannot continue (§6.1).
_BOOT_FAILED_EVENT = "worker.boot.failed"

#: The one line a booted, loaded worker writes before its first claim (§6.4).
_READY_EVENT = "worker.boot.ready"


class _NoModelSource:
    """The downloader a cache with no configured source refuses a miss with.

    The GPU image provisions its four artifacts inside ``MODEL_CACHE_DIR``
    (ADR-0016), so a warm cache never reaches this class. A cold miss is a loud
    load failure naming the model, never an empty placeholder file that would be
    opened as a model later.
    """

    async def download(self, model_key: str, destination: Path) -> None:
        """Refuse to fetch a model, because the deployment configures no source.

        Args:
            model_key: The model the warm cache did not hold.
            destination: The cache file that would have been written.

        Raises:
            ModelLoadFailed: Always, naming the model but never the path.

        """
        del destination
        message = f"no model source is configured to fetch {model_key!r}"
        raise ModelLoadFailed(message)


def _seed(text: str) -> int:
    """Return a stable integer seed for one worker or one item id.

    Args:
        text: The worker id or the envelope id the stream belongs to.

    Returns:
        A non-negative seed that repeats for the same text and differs between
        two replicas or two items, so their jitter streams cannot align.

    """
    return zlib.crc32(text.encode("utf-8"))


def _providers(settings: Settings) -> dict[str, str]:
    """Return the five provider selectors the ready line names.

    Args:
        settings: The validated environment.

    Returns:
        The selector values, name for name as the boot's line has always carried
        them.

    """
    return {
        "LOG_SINK": settings.log_sink,
        "QUEUE_PROVIDER": settings.queue_provider,
        "STORAGE_PROVIDER": settings.storage_provider,
        "COMPUTE_PROVIDER": settings.compute_provider,
        "INFERENCE_BACKEND": settings.inference_backend,
    }


@dataclass(frozen=True, slots=True)
class _Shared:
    """The process-wide collaborators every envelope's wiring is built from.

    One value object instead of a wide constructor, so the per-envelope builder
    takes one argument and cannot drift from the process's seams.
    """

    tenant_handle: Callable[[str, Logger], TenantRepository]
    face_models: FaceModelsRepository
    platform_settings: PlatformSettingsRepository
    settings: Settings
    clock: Clock
    storage: StoragePort
    api: InternalApiClient
    host: EngineHost
    model_set: ModelSet
    face_settings: FaceSettings
    liveness: LivenessSeam
    preset: ThumbnailPreset
    channel: ConfigChannel
    logger: Logger
    worker_id: str


class _Pipeline:
    """The per-envelope wiring the scheduler dispatches an item through.

    Every collaborator that is not tenant-scoped is shared; the repositories, the
    logger and the report batcher are built per envelope, so a line or a write can
    never name another tenant's event (conventions §6.3, §1.3).
    """

    def __init__(self, *, shared: _Shared) -> None:
        """Bind the shared collaborators every envelope's wiring is built from.

        Args:
            shared: The process-wide seams and the boot's one worker id.

        """
        self._database = shared.tenant_handle
        self._settings = shared.settings
        self._clock = shared.clock
        self._storage = shared.storage
        self._api = shared.api
        self._host = shared.host
        self._model_set = shared.model_set
        self._face_settings = shared.face_settings
        self._liveness = shared.liveness
        self._renderer = PillowRenderer(preset=shared.preset)
        self._preset = shared.preset
        self._channel = shared.channel
        self._logger = shared.logger
        self._worker_id = shared.worker_id
        self._face_models = shared.face_models
        self._platform_settings = shared.platform_settings

    async def handle(self, message: ClaimedMessage) -> None:
        """Run one claimed item through its arm, on a logger bound to its envelope.

        Args:
            message: The claim the scheduler dispatched.

        """
        envelope = message.envelope
        bound = item_logger(self._logger, envelope)
        handle = self._database(envelope.tenant_id, bound)
        if envelope.kind is QueueKind.selfie:
            await run_selfie_item(envelope, wiring=self._selfie(handle, envelope))
            return
        if envelope.kind is QueueKind.event_image:
            await run_event_image_item(envelope, wiring=self._event_image(handle, bound, envelope))
            return
        await run_match_incremental_item(
            envelope,
            wiring=MatchIncrementalArmWiring(
                profiles=ProfilesRepository(handle),
                selfies=SelfiesRepository(handle),
                match=self._match(handle, self._logger, envelope),
                logger=self._logger,
            ),
        )

    def _event_image(
        self, handle: TenantRepository, bound: Logger, envelope: QueueEnvelope
    ) -> ArmWiring:
        """Build one event image's wiring over the tenant's repositories.

        Args:
            handle: The tenant-scoped handle every repository is built from.
            bound: The logger the per-envelope collaborators are built over; the
                arm itself is handed the process logger and binds its own entry.
            envelope: The pointer the report batch belongs to.

        Returns:
            The wiring the shipped arm is driven with.

        """
        assets = MediaAssetsRepository(handle)
        derivatives = DerivativeClient(
            client=self._api, logger=bound, refs=seeded_random(_seed(envelope.id))
        )
        return ArmWiring(
            storage=self._storage,
            engine=self._host,
            model_set=self._model_set,
            face_settings=self._face_settings,
            event_images=EventImagesRepository(handle),
            image_faces=ImageFacesRepository(handle),
            media_assets=assets,
            thumbnails=MediaThumbnailStage(
                media_assets=assets,
                storage=self._storage,
                derivatives=derivatives,
                renderer=self._renderer,
                preset=self._preset,
                logger=bound,
            ),
            reports=reporter_for_envelope(
                envelope, client=self._api, logger=self._logger, worker_id=self._worker_id
            ),
            channel=self._channel,
            clock=self._clock,
            rng=seeded_random(_seed(envelope.id)),
            settings=self._settings,
            logger=self._logger,
            worker_id=self._worker_id,
        )

    def _selfie(self, handle: TenantRepository, envelope: QueueEnvelope) -> SelfieArmWiring:
        """Build one selfie's wiring over the tenant's repositories.

        Args:
            handle: The tenant-scoped handle every repository is built from.
            envelope: The pointer the report batch belongs to.

        Returns:
            The wiring the shipped selfie arm is driven with.

        """
        return SelfieArmWiring(
            storage=self._storage,
            engine=self._host,
            liveness=self._liveness,
            model_set=self._model_set,
            face_settings=self._face_settings,
            selfies=SelfiesRepository(handle),
            media_assets=MediaAssetsRepository(handle),
            profiles=ProfilesRepository(handle),
            match=self._match(handle, self._logger, envelope),
            reports=reporter_for_envelope(
                envelope, client=self._api, logger=self._logger, worker_id=self._worker_id
            ),
            channel=self._channel,
            clock=self._clock,
            rng=seeded_random(_seed(envelope.id)),
            settings=self._settings,
            logger=self._logger,
            worker_id=self._worker_id,
        )

    def _match(
        self, handle: TenantRepository, bound: Logger, envelope: QueueEnvelope
    ) -> MatchWiring:
        """Build the match wiring one arm's search runs through.

        Args:
            handle: The tenant-scoped handle the tenant repositories are built from.
            bound: The logger the wiring is built over; both call sites hand in the
                process logger and the shared runner binds its own entry.
            envelope: The pointer the run belongs to.

        Returns:
            The wiring the shared match runner is driven with.

        """
        return MatchWiring(
            face_models=self._face_models,
            platform_settings=self._platform_settings,
            image_faces=ImageFacesRepository(handle),
            face_matches=FaceMatchesRepository(handle),
            profiles=ProfilesRepository(handle),
            channel=self._channel,
            clock=self._clock,
            rng=seeded_random(_seed(envelope.id)),
            settings=self._settings,
            logger=bound,
        )


class _FaceModelRows:
    """The registry's reader: the platform-scoped rows of one embedding space."""

    def __init__(self, repository: FaceModelsRepository) -> None:
        """Bind the repository the four role reads go through.

        Args:
            repository: The platform-scoped face-model repository.

        """
        self._repository = repository

    async def active_models(self, space_key: str) -> tuple[FaceModelDoc, ...]:
        """Return the rows one space holds, whatever their status.

        Args:
            space_key: The embedding space to read.

        Returns:
            One validated row per role present in the space.

        """
        return await active_models(self._repository, space_key)


async def serve(*, settings: Settings, worker_id: str, logger: Logger) -> int:
    """Build the worker, run it until a shutdown signal, and drain it.

    Args:
        settings: The validated environment ``boot.main`` produced.
        worker_id: The boot's one worker id, resolved once and never re-derived.
        logger: The process logger every line is written through.

    Returns:
        The exit code the shutdown path resolved: ``0`` for a drained or
        deadline-bounded shutdown, ``1`` when a second signal forced the exit,
        ``2`` when the environment cannot serve work at all.

    Raises:
        EngineStartupError: When the model set cannot be loaded; the one ``fatal``
            line is already written, and the boot turns it into exit ``2``.

    """
    clock = system_clock()
    mongo_client = create_client(settings)
    try:
        database = mongo_client[settings.mongodb_database]
        platform = platform_repo(database, logger=logger)
        settings_repository = PlatformSettingsRepository(platform)
        face_models = FaceModelsRepository(platform)
        try:
            platform_document = await settings_repository.read()
        except ClassifiedError as failure:
            logger.fatal(
                _BOOT_FAILED_EVENT,
                error={
                    "keys": ["MONGODB_URI"],
                    "message": f"the platform settings read failed: {failure.code.value}",
                },
            )
            return 2
        if platform_document is None:
            logger.fatal(
                _BOOT_FAILED_EVENT,
                error={
                    "keys": [PLATFORM_SETTINGS],
                    "message": "the platform settings singleton is absent",
                },
            )
            return 2
        try:
            preset = build_thumbnail_preset(settings)
        except ConfigError as error:
            logger.fatal(
                _BOOT_FAILED_EVENT,
                error={"keys": list(error.keys), "message": str(error)},
            )
            return 2

        queue = get_queue(settings, clock=clock, logger=logger)
        storage = get_storage(settings, clock=clock, logger=logger)
        api = InternalApiClient(
            base_url=settings.internal_api_base_url,
            secret=settings.internal_api_secret,
            timeout_ms=settings.internal_api_timeout_ms,
            clock=clock,
            logger=logger,
        )
        host = EngineHost(
            engine=build_engine(settings, logger=logger, probe=OnnxDeviceProbe()),
            resolver=ModelRegistry(
                settings=settings_repository,
                models=_FaceModelRows(face_models),
            ),
            cache=ModelCache(cache_dir=settings.model_cache_dir, downloader=_NoModelSource()),
            logger=logger,
        )
        try:
            await start_engine(host, logger)
        except ClassifiedError as failure:
            logger.fatal(
                _BOOT_FAILED_EVENT,
                error={
                    "keys": ["MONGODB_URI"],
                    "message": f"the model registry read failed: {failure.code.value}",
                },
            )
            return 2
        channel = ConfigChannel(logger=logger)
        channel.subscribe(host)
        metrics = WorkerMetrics(
            capacity=settings.max_concurrency, queue=queue, clock=clock, logger=logger
        )

        def tenant_handle(tenant_id: str, bound: Logger) -> TenantRepository:
            """Build one envelope's tenant-scoped handle on the process's database.

            Args:
                tenant_id: The envelope's tenant, which every filter carries.
                bound: The logger bound to that envelope's tenant and event.

            Returns:
                The tenant-scoped handle the item's repositories are built from.

            """
            return tenant_repo(tenant_id, database, clock=clock, logger=bound)

        pipeline = _Pipeline(
            shared=_Shared(
                tenant_handle=tenant_handle,
                face_models=face_models,
                platform_settings=settings_repository,
                settings=settings,
                clock=clock,
                storage=storage,
                api=api,
                host=host,
                model_set=host.model_set,
                face_settings=platform_document.face,
                liveness=build_liveness(settings),
                preset=preset,
                channel=channel,
                logger=logger,
                worker_id=worker_id,
            )
        )
        scheduler = Scheduler(
            queue=queue,
            handlers={route.kind: pipeline.handle for route in ROUTES.values()},
            channel=channel,
            settings=settings,
            metrics=metrics,
            clock=clock,
            rng=seeded_random(_seed(worker_id)),
            logger=logger,
        )
        heartbeat = HeartbeatService(
            worker_id=worker_id,
            version=__version__,
            model_keys=host.model_keys,
            client=api,
            channel=channel,
            metrics=metrics,
            logger=logger,
            clock=clock,
            interval_seconds=settings.heartbeat_seconds,
        )
        trigger = ShutdownSignal()
        # Armed before the ready line, so a SIGTERM that arrives the instant the
        # worker reports itself ready drains instead of meeting SIGTERM's default
        # disposition (conventions §7); WorkerLifecycle.run re-registers the same
        # trigger, which replaces the handler and is harmless.
        trigger.watch(held=lambda: scheduler.state.in_flight, now=clock.monotonic)
        install_signal_handlers(trigger)
        logger.info(_READY_EVENT, providers=_providers(settings))
        auxiliary = [asyncio.create_task(heartbeat.run(stop=trigger.stop), name="heartbeat")]
        lifecycle = WorkerLifecycle(
            drain=scheduler,
            trigger=trigger,
            auxiliary=auxiliary,
            sink=logger.sink,
            clients=(queue, storage, api),
            grace_seconds=float(settings.shutdown_grace_seconds),
            clock=clock,
            logger=logger,
        )
        return await lifecycle.run()
    finally:
        await close_client(mongo_client)
