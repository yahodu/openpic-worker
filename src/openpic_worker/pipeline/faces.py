"""The face stage: guard the bytes, detect once, embed once, order deterministically.

Contract: `docs/Notification and Database Design.md` §17.3 (the stored face) and
§17.2 (the width and the space), `docs/CONVENTIONS.md` §9 (untrusted media), §8.1
(the taxonomy), §6.2 (per-stage timings are ``debug`` and per-face geometry is
``trace``) and §6.5 (an embedding never reaches a log line), plus ADR-0014 (an
unmeasured value is absent), ADR-0018 D1 (the ordering) and D6 (the batched
pipeline seam: async ``detect`` and one async ``embed_batch`` per image), and
ADR-0015 (one load per process).

The decode guards run before any inference, so a crafted payload cannot consume GPU
time. The ordering rule lives in `detect_and_embed`'s docstring because idempotency
depends on it: a re-run over the same bytes must number the same face ``0..n-1``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Protocol

from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.faces import FaceResult, encode_embedding
from openpic_worker.media.decode import decode_image
from openpic_worker.media.guards import DEFAULT_MEDIA_LIMITS, MediaLimits, MediaRefused

if TYPE_CHECKING:
    from openpic_worker.contracts.inference import FaceDetection, FaceEmbedding
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger

__all__ = [
    "DETECTED_EVENT",
    "FILTERED_EVENT",
    "GAP_EVENT",
    "STAGE_EVENT",
    "FaceStageEngine",
    "detect_and_embed",
]

#: The one event per stage, at ``debug`` (conventions §6.2).
STAGE_EVENT = "pipeline.face.stage"

#: The one filter line per image, at ``debug``.
FILTERED_EVENT = "pipeline.face.filtered"

#: The geometry line per face, at ``trace`` and off in production.
DETECTED_EVENT = "pipeline.face.detected"

#: The upload-guard gap, at ``warn``: the container should never have been uploaded.
GAP_EVENT = "media.validation_gap"


class FaceStageEngine(Protocol):
    """The pipeline-facing engine seam: one detection call and one batch per image.

    ADR-0018 D6 adds this seam in front of the port, so the pipeline asks the engine
    once per image while ``InferencePort`` keeps its per-face ``embed`` signature.
    """

    async def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Return the faces one image holds, in whatever order the detector found them.

        Args:
            image: The stripped image bytes.

        Returns:
            One detection per face; an empty tuple when the image holds none.

        """
        ...

    async def embed_batch(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Embed every kept face of one image in one call.

        Args:
            image: The stripped image bytes.
            detections: Every kept face of this image, at once.

        Returns:
            One embedding per detection, in the order they were given.

        """
        ...


async def detect_and_embed(
    engine: FaceStageEngine,
    image: bytes,
    *,
    model_set: ModelSet,
    settings: FaceSettings,
    logger: Logger,
    limits: MediaLimits = DEFAULT_MEDIA_LIMITS,
    declared_mime: str | None = None,
) -> tuple[FaceResult, ...]:
    """Decode, detect, filter, order and embed one image's faces.

    Ordering contract: the kept detections are sorted by bounding-box **area
    descending, then ``x`` ascending**, with ``y``, ``width`` and ``height``
    ascending breaking a full tie, and ``face_index`` is the position in that order.
    The engine's own order never reaches ``faceIndex``, so a re-run over the same
    bytes writes the same ``{imageId, faceIndex}`` keys and the same vectors
    (ADR-0018 D1).

    Args:
        engine: The process engine seam.
        image: The untrusted payload.
        model_set: The resolved model set, for the embedding width.
        settings: The face tunables, for the detector floor.
        logger: The port every stage line is written on.
        limits: The media caps the decode guards apply.
        declared_mime: The MIME type a caller declared; audit data only.

    Returns:
        One result per kept face, numbered ``0..n-1``; an empty tuple when the image
        holds no face above the floor.

    Raises:
        MediaRefused: When the payload is unreadable or breaches a cap; the stage
            then spends no inference on it.

    """
    started = time.perf_counter()
    try:
        decoded = decode_image(image, declared_mime=declared_mime, limits=limits)
    except MediaRefused as refusal:
        if refusal.code is ErrorCode.unsupported_format:
            logger.log(
                "warn",
                GAP_EVENT,
                code=refusal.code.value,
                format=refusal.format.value if refusal.format is not None else None,
            )
        raise
    _debug_stage(logger, "decode", started)

    started = time.perf_counter()
    detections = await engine.detect(decoded.data)
    _debug_stage(logger, "detect", started)

    kept = tuple(detection for detection in detections if detection.score >= settings.min_det_score)
    logger.debug(
        FILTERED_EVENT,
        kept=len(kept),
        dropped=len(detections) - len(kept),
        minDetScore=settings.min_det_score,
    )
    ordered = sorted(kept, key=_order_key)
    if not ordered:
        return ()

    started = time.perf_counter()
    embeddings = await engine.embed_batch(decoded.data, tuple(ordered))
    _debug_stage(logger, "embed", started)

    return tuple(
        _face_result(index, detection, embedding, model_set=model_set, logger=logger)
        for index, (detection, embedding) in enumerate(zip(ordered, embeddings, strict=True))
    )


def _order_key(detection: FaceDetection) -> tuple[float, float, float, float, float]:
    """Return the deterministic sort key ADR-0018 D1 fixes.

    Args:
        detection: The face to key.

    Returns:
        Area descending, then ``x``, ``y``, ``width`` and ``height`` ascending.

    """
    box = detection.box
    return (-(box.width * box.height), box.x, box.y, box.width, box.height)


def _debug_stage(logger: Logger, stage: str, started: float) -> None:
    """Write the one ``debug`` timing line a stage owns.

    Args:
        logger: The log port.
        stage: The stage name, e.g. ``decode``.
        started: The ``time.perf_counter`` reading the stage began at.

    """
    duration_ms = int((time.perf_counter() - started) * 1000)
    logger.debug(STAGE_EVENT, stage=stage, durationMs=duration_ms)


def _face_result(
    index: int,
    detection: FaceDetection,
    embedding: FaceEmbedding,
    *,
    model_set: ModelSet,
    logger: Logger,
) -> FaceResult:
    """Build one result and write its trace line, which never carries the vector.

    Args:
        index: The stable ``faceIndex`` of this face.
        detection: The detector's geometry and quality signals.
        embedding: The engine's vector for this face.
        model_set: The resolved model set, for the embedding width.
        logger: The log port.

    Returns:
        The validated result.

    """
    result = FaceResult(
        face_index=index,
        bbox=detection.box,
        det_score=detection.score,
        landmark_quality=detection.landmark_quality,
        blur_score=detection.blur_score,
        yaw_pitch_roll=detection.yaw_pitch_roll,
        space_key=embedding.space_key,
        embedding=encode_embedding(embedding.vector, dimensions=model_set.dimensions),
    )
    logger.trace(DETECTED_EVENT, faceIndex=index, bbox=result.bbox.model_dump())
    return result
