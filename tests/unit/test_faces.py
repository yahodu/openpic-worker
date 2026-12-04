"""U1-U5 and U10-U12 — the face stage: ordering, encoding, batching and telemetry.

Contract: `docs/Notification and Database Design.md` §17.3 (``imageFaces``:
``faceIndex``, ``bbox``, ``detScore``, ``landmarkQuality``, ``blurScore``,
``yawPitchRoll`` and ``vectors.<spaceKey>`` as **BinData subtype 9, FLOAT32,
L2-normalised on write**), §17.2 (the recognition row fixes the width, the space
and the index) and `docs/CONVENTIONS.md` §9 (untrusted media), §8.1 (the taxonomy),
§6.2 (per-stage timings are ``debug``, per-face geometry is ``trace`` and off in
production) and §6.5 (a face embedding is biometric data and never reaches a log
line), plus ADR-0014 (an unmeasured value is absent, never a default) and
ADR-0016 (the ordering, the encoding and the guard order this file pins).

The module under test is ``openpic_worker.pipeline.faces``; the value it returns
and the encoder live in ``openpic_worker.contracts.faces``. Their contract:

- ``detect_and_embed(engine, image, *, model_set, settings, logger,
  limits=DEFAULT_MEDIA_LIMITS, declared_mime=None)`` is async. ``engine`` is the
  process engine and exposes two coroutines — ``detect(image) ->
  tuple[FaceDetection, ...]`` and ``embed_batch(image, detections) ->
  tuple[FaceEmbedding, ...]`` — so one image costs one detection call and **one**
  embedding call, whatever the face count (ADR-0016 fixes the count).
- It decodes the raw bytes through ``openpic_worker.media.decode`` first, so no
  inference is spent on a crafted payload, and it passes the **stripped** working
  copy to the engine (conventions §9).
- It drops every detection below ``settings.min_det_score`` before the embedding
  call, orders what is left by bounding-box **area descending, then x ascending**
  (the tie-break that makes ``faceIndex`` stable), and numbers the result 0..n-1.
- ``FaceResult(face_index, bbox, det_score, landmark_quality, blur_score,
  yaw_pitch_roll, space_key, embedding)`` carries the geometry and the encoded
  vector. A quality signal the engine did not measure is ``None``, never ``0.0``
  (ADR-0014), which is why ``FaceDetection`` grows three optional quality fields.
- ``encode_embedding(vector, *, dimensions)`` refuses a vector of the wrong width,
  a non-finite one and an all-zero one (``EmbeddingRefused``), L2-normalises the
  values **after** the float32 cast, and answers ``bson.Binary(payload,
  subtype=9)`` over little-endian IEEE-754 float32, so the payload is
  ``4 * dimensions`` bytes.
- Telemetry: one ``debug pipeline.face.stage`` per stage with ``stage`` and
  ``durationMs``; one ``debug pipeline.face.filtered`` with ``kept``, ``dropped``
  and ``minDetScore``; one ``trace pipeline.face.detected`` per face with its
  geometry and never its vector; one ``warn media.validation_gap`` for an
  unsupported container. No stage emits an ``info`` line (§6.2).

The modules do not exist yet: this file is the specification the implementation is
written against (conventions §2, RED).
"""

from __future__ import annotations

import base64
import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import pytest
from bson import BSON, Binary
from factories import build_face_settings
from fixtures.inference_contract import build_model_set, memory_logger
from fixtures.log_records import logged_text, records_for
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.faces import EmbeddingRefused, FaceResult, encode_embedding
from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.contracts.report import EventImageReportItem
from openpic_worker.media.guards import DEFAULT_MEDIA_LIMITS, MediaLimits, MediaRefused
from openpic_worker.pipeline.faces import detect_and_embed
from openpic_worker.pipeline.outcome import ItemResult, PipelineStatus, reduce_result
from pydantic import ValidationError

if TYPE_CHECKING:
    from openpic_worker.contracts.work_items import FaceSettings
    from openpic_worker.inference.registry import ModelSet
    from openpic_worker.logging.port import Logger, LogRecord

pytestmark = pytest.mark.unit

#: The three event names the stage owns (conventions §6.4 spelling).
STAGE_EVENT = "pipeline.face.stage"
FILTERED_EVENT = "pipeline.face.filtered"
DETECTED_EVENT = "pipeline.face.detected"
GAP_EVENT = "media.validation_gap"

#: The detector floor every spec overrides only when the floor is the subject.
MIN_DET_SCORE = 0.5

#: The width of the fixture space (schema §17.2, ``dimensions: 512``).
DIMENSIONS = 512

#: How close to one an L2 norm must be, loose enough for a float32 round trip.
NORM_TOLERANCE = 1e-5

#: A work-item id the outcome mapper is given, so the RED case has a real id.
ITEM_ID = "6704aa000000000000000201"

#: The PNG signature, so a crafted payload is sniffed as a PNG.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: The metadata markers the stage must never hand the engine (conventions §9).
GPS_MARKER = b"GPSLatitude"
CAMERA_MARKER = b"ACME Camera"

#: The header dimensions of the crafted bomb: 144 megapixels of declared pixels.
BOMB_SIDE = 12000


def _detection(
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    score: float = 0.9,
    landmark_quality: float | None = None,
    blur_score: float | None = None,
    yaw_pitch_roll: tuple[float, float, float] | None = None,
) -> FaceDetection:
    """Build one detection with the geometry a case needs.

    Args:
        x: The box's left edge, in source pixels.
        y: The box's top edge, in source pixels.
        width: The box width.
        height: The box height.
        score: The detector confidence.
        landmark_quality: The measured landmark quality, or ``None`` when absent.
        blur_score: The measured blur score, or ``None`` when absent.
        yaw_pitch_roll: The measured head pose, or ``None`` when absent.

    Returns:
        The validated detection.

    """
    return FaceDetection(
        box=BoundingBox(x=x, y=y, width=width, height=height),
        score=score,
        landmark_quality=landmark_quality,
        blur_score=blur_score,
        yaw_pitch_roll=yaw_pitch_roll,
    )


def _vector_for(detection: FaceDetection, *, dimensions: int = DIMENSIONS) -> tuple[float, ...]:
    """Return a deterministic, deliberately **non-normalised** vector for a face.

    The width is the model's own, the values are a function of the geometry so a
    reordered detection still embeds identically, and the norm is far from one so
    the encoder's normalisation is what the spec measures.

    Args:
        detection: The face the vector belongs to.
        dimensions: The width to generate.

    Returns:
        The raw vector an engine would answer.

    """
    box = detection.box
    seed = box.x + box.y * 3.0 + box.width * 7.0 + box.height * 11.0
    return tuple(0.25 + math.sin(seed + index / 16.0) for index in range(dimensions))


@dataclass
class ScriptedEngine:
    """The process engine a spec drives: scripted detections, recorded calls.

    Args:
        detections: The faces every ``detect`` call answers.
        space_key: The space the answered embeddings name.
        dimensions: The width of the answered vectors.

    """

    detections: tuple[FaceDetection, ...]
    space_key: str
    dimensions: int = DIMENSIONS
    detect_calls: list[bytes] = field(default_factory=list)
    embed_calls: list[tuple[bytes, tuple[FaceDetection, ...]]] = field(default_factory=list)

    async def detect(self, image: bytes) -> tuple[FaceDetection, ...]:
        """Record the detection call and answer the scripted faces.

        Args:
            image: The decoded image bytes.

        Returns:
            The scripted detections, in the script's own order.

        """
        self.detect_calls.append(image)
        return self.detections

    async def embed_batch(
        self, image: bytes, detections: tuple[FaceDetection, ...]
    ) -> tuple[FaceEmbedding, ...]:
        """Record the one batched embedding call and answer one vector per face.

        Args:
            image: The decoded image bytes.
            detections: Every kept face of this image, at once.

        Returns:
            One embedding per detection, in the order they were given.

        """
        self.embed_calls.append((image, detections))
        return tuple(
            FaceEmbedding(
                vector=_vector_for(detection, dimensions=self.dimensions),
                space_key=self.space_key,
            )
            for detection in detections
        )


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    """Return one PNG chunk, CRC included.

    Args:
        kind: The four-byte chunk type, e.g. ``b"IHDR"``.
        payload: The chunk's data.

    Returns:
        The chunk bytes, CRC included, so the payload stays a legal PNG.

    """
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def _png(width: int, height: int, chunks: tuple[tuple[bytes, bytes], ...] = ()) -> bytes:
    """Build a decodable PNG, with the chunks a spec inserts in front of IDAT.

    Args:
        width: The image width in pixels.
        height: The image height in pixels.
        chunks: The extra ``(type, payload)`` chunks to insert after IHDR.

    Returns:
        A PNG payload a decoder can open; the metadata is the caller's choice.

    """
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    row = b"\x00" + b"\x10\x20\x30\xff" * width
    pixels = zlib.compress(row * height)
    extra = b"".join(_png_chunk(kind, payload) for kind, payload in chunks)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + extra
        + _png_chunk(b"IDAT", pixels)
        + _png_chunk(b"IEND", b"")
    )


def _png_with_metadata() -> bytes:
    """Build a decodable PNG carrying an EXIF chunk and a camera text chunk.

    Returns:
        The crafted PNG the stage must sanitise before the engine sees it.

    """
    tiff_header = b"II*\x00" + struct.pack("<I", 8) + b"\x00\x00" + struct.pack("<I", 0)
    return _png(
        width=2,
        height=2,
        chunks=((b"eXIf", tiff_header + GPS_MARKER), (b"tEXt", b"Make\x00" + CAMERA_MARKER)),
    )


def _bomb_png() -> bytes:
    """Build a PNG whose header declares 144 megapixels but whose body is one row.

    Returns:
        The crafted payload: a real header, so a decoder measures the bomb without
        ever allocating the pixels a decode-first implementation would.

    """
    header = struct.pack(">IIBBBBB", BOMB_SIDE, BOMB_SIDE, 8, 6, 0, 0, 0)
    one_row = zlib.compress(b"\x00" + b"\x10\x20\x30\xff")
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", one_row)
        + _png_chunk(b"IEND", b"")
    )


def _face_settings() -> FaceSettings:
    """Return the face tunables the stage reads, with a known detector floor.

    Returns:
        The validated face settings.

    """
    return build_face_settings(min_det_score=MIN_DET_SCORE)


async def _run(
    engine: ScriptedEngine,
    raw: bytes,
    *,
    model_set: ModelSet,
    logger: Logger,
    settings: FaceSettings | None = None,
    limits: MediaLimits | None = None,
    declared_mime: str | None = None,
) -> tuple[FaceResult, ...]:
    """Run the stage once, with the fixture settings every case shares.

    Args:
        engine: The scripted engine.
        raw: The untrusted payload.
        model_set: The resolved model set.
        logger: The recording logger.
        settings: The face tunables, or the shared detector floor.
        limits: The media caps, or the module default.
        declared_mime: The MIME type a caller declared, if any.

    Returns:
        The stage's face results.

    """
    return await detect_and_embed(
        engine,
        raw,
        model_set=model_set,
        settings=settings or _face_settings(),
        logger=logger,
        limits=limits or DEFAULT_MEDIA_LIMITS,
        declared_mime=declared_mime,
    )


def _dump(record: LogRecord) -> dict[str, object]:
    """Return one recorded line as its field mapping.

    Args:
        record: The recorded line.

    Returns:
        The rendered fields, the port's extras included.

    """
    return dict(record.model_dump())


def _face_result(*, embedding: Binary) -> FaceResult:
    """Build one face result around a given encoded payload.

    Args:
        embedding: The payload the model must judge.

    Returns:
        The validated result.

    """
    return FaceResult(
        face_index=0,
        bbox=BoundingBox(x=0.0, y=0.0, width=10.0, height=10.0),
        det_score=0.9,
        space_key="space_inference_a",
        embedding=embedding,
    )


class TestTheFaceOrdering:
    """U1 — the ordering rule makes ``faceIndex`` stable across runs."""

    async def test_faces_are_ordered_by_area_then_by_left_edge(self) -> None:
        """Area descending, then x ascending: the rule the index depends on."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(
                _detection(x=100.0, y=100.0, width=100.0, height=100.0),
                _detection(x=0.0, y=0.0, width=10.0, height=10.0),
                _detection(x=10.0, y=100.0, width=100.0, height=100.0),
                _detection(x=50.0, y=0.0, width=10.0, height=10.0),
            ),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        assert [result.face_index for result in results] == [0, 1, 2, 3]
        assert [result.bbox.x for result in results] == [10.0, 100.0, 0.0, 50.0]
        assert [result.bbox.width * result.bbox.height for result in results] == [
            10_000.0,
            10_000.0,
            100.0,
            100.0,
        ]

    async def test_two_equal_boxes_on_one_column_are_ordered_by_their_top_edge(self) -> None:
        """A full tie below the stated rule still needs one deterministic order."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(
                _detection(x=10.0, y=50.0, width=10.0, height=10.0),
                _detection(x=10.0, y=5.0, width=10.0, height=10.0),
            ),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        assert [result.bbox.y for result in results] == [5.0, 50.0]

    async def test_a_reordered_engine_answer_yields_the_same_indexes_and_vectors(self) -> None:
        """A re-run over the same bytes is idempotent, whatever order detect answers."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        faces = (
            _detection(x=30.0, y=0.0, width=20.0, height=20.0),
            _detection(x=0.0, y=0.0, width=20.0, height=20.0),
            _detection(x=0.0, y=30.0, width=40.0, height=40.0),
        )
        first = ScriptedEngine(detections=faces, space_key=model_set.space_key)
        second = ScriptedEngine(
            detections=(faces[2], faces[0], faces[1]), space_key=model_set.space_key
        )
        raw = _png_with_metadata()

        one = await _run(first, raw, model_set=model_set, logger=logger)
        two = await _run(second, raw, model_set=model_set, logger=logger)

        assert [(r.face_index, r.bbox, r.det_score) for r in one] == [
            (r.face_index, r.bbox, r.det_score) for r in two
        ]
        assert [r.embedding for r in one] == [r.embedding for r in two]
        assert [r.face_index for r in one] == [0, 1, 2]


class TestTheQualitySignals:
    """U1 — the measured quality signals are carried, and an unmeasured one is absent."""

    async def test_a_measured_quality_signal_reaches_the_result(self) -> None:
        """The schema stores landmarkQuality, blurScore and yawPitchRoll (§17.3)."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(
                _detection(
                    x=0.0,
                    y=0.0,
                    width=10.0,
                    height=10.0,
                    landmark_quality=0.81,
                    blur_score=123.5,
                    yaw_pitch_roll=(1.5, -2.0, 0.25),
                ),
            ),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        result = results[0]
        assert result.landmark_quality == pytest.approx(0.81)
        assert result.blur_score == pytest.approx(123.5)
        assert result.yaw_pitch_roll == pytest.approx((1.5, -2.0, 0.25))

    async def test_an_unmeasured_quality_signal_is_absent_never_zero(self) -> None:
        """An unmeasured value is reported absent, never as a plausible default."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        result = results[0]
        assert result.landmark_quality is None
        assert result.blur_score is None
        assert result.yaw_pitch_roll is None


class TestTheEmbeddingEncoding:
    """U2 — float32, L2-normalised to the model width, and a bad vector is refused."""

    def test_an_encoded_vector_is_unit_norm_on_the_model_width(self) -> None:
        """Cosine similarity holds only when the stored vector has a norm of one."""
        encoded = encode_embedding([0.6, 0.8], dimensions=2)

        values = struct.unpack("<2f", encoded)

        assert isinstance(encoded, Binary)
        assert encoded.subtype == 9
        assert len(encoded) == 4 * 2
        assert math.sqrt(sum(value * value for value in values)) == pytest.approx(1.0, abs=1e-6)

    def test_the_encoder_normalises_a_vector_the_engine_did_not(self) -> None:
        """A raw model vector is normalised before it is encoded, never stored raw."""
        raw = _vector_for(_detection(x=1.0, y=2.0, width=3.0, height=4.0))

        encoded = encode_embedding(raw, dimensions=DIMENSIONS)

        values = struct.unpack(f"<{DIMENSIONS}f", encoded)
        assert math.sqrt(sum(value * value for value in values)) == pytest.approx(
            1.0, abs=NORM_TOLERANCE
        )

    def test_the_payload_is_float32_not_float64(self) -> None:
        """Four bytes per element is what makes the index payload half the size."""
        encoded = encode_embedding([0.3, 0.4, 0.5, 0.6], dimensions=4)

        assert len(encoded) == 4 * 4, "a float64 payload would be 8 bytes per element"

    def test_a_vector_of_the_wrong_width_is_refused(self) -> None:
        """A 511-wide vector cannot be written into a 512-wide space."""
        with pytest.raises(EmbeddingRefused):
            encode_embedding([0.5] * 511, dimensions=DIMENSIONS)

    def test_an_all_zero_vector_is_refused(self) -> None:
        """A zero vector has no direction and can never be normalised."""
        with pytest.raises(EmbeddingRefused):
            encode_embedding([0.0] * 8, dimensions=8)

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
    def test_a_non_finite_vector_is_refused(self, value: float) -> None:
        """A NaN or an infinity poisons every dot product it is compared with."""
        vector = [0.5] * 7 + [value]

        with pytest.raises(EmbeddingRefused):
            encode_embedding(vector, dimensions=8)

    def test_a_result_refuses_a_vector_that_is_not_normalised(self) -> None:
        """A foreign or corrupted vector must never reach the index."""
        payload = Binary(struct.pack("<2f", 2.0, 0.0), subtype=9)

        with pytest.raises(ValidationError) as refusal:
            _face_result(embedding=payload)

        assert [error["loc"] for error in refusal.value.errors()] == [("embedding",)]

    def test_a_result_refuses_a_payload_that_is_not_subtype_nine(self) -> None:
        """Plain bytes and a double array are the shapes the index cannot read."""
        payload = Binary(struct.pack("<2f", 1.0, 0.0), subtype=0)

        with pytest.raises(ValidationError) as refusal:
            _face_result(embedding=payload)

        assert [error["loc"] for error in refusal.value.errors()] == [("embedding",)]


class TestTheVectorSerialisation:
    """U3 — the vector is BSON binary subtype 9, not an array of doubles."""

    async def test_the_stage_stores_a_binary_of_four_bytes_per_dimension(self) -> None:
        """The index accepts float32 BinData; an array of doubles is a different type."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        embedding = results[0].embedding
        assert isinstance(embedding, Binary)
        assert embedding.subtype == 9
        assert len(embedding) == 4 * model_set.dimensions

    async def test_a_bson_document_round_trips_the_vector_as_subtype_nine(self) -> None:
        """The stored document, not the Python attribute, is what Atlas indexes."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )
        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)
        path = f"vectors.{model_set.space_key}"

        document = BSON.encode({"imageId": ITEM_ID, path: results[0].embedding})
        stored = BSON(document).decode()[path]

        assert type(stored) is Binary, (
            f"the stored vector must be a binary, got {type(stored).__name__}"
        )
        assert stored.subtype == 9
        assert len(stored) == 4 * model_set.dimensions

    async def test_the_binary_form_is_measurably_smaller_than_an_array_of_doubles(self) -> None:
        """The serialised size is part of why the contract fixes the encoding."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )
        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)
        values = struct.unpack(f"<{model_set.dimensions}f", results[0].embedding)

        binary = BSON.encode({"v": results[0].embedding})
        doubles = BSON.encode({"v": list(values)})

        assert type(BSON(doubles).decode()["v"]) is list, (
            "the array-of-doubles form decodes as a list, the shape the contract rejects"
        )
        assert len(binary) < len(doubles)


class TestTheDetectorScoreFloor:
    """U4 — junk detections are dropped before any inference is spent on them."""

    async def test_a_detection_below_the_floor_never_reaches_the_embedding_call(self) -> None:
        """The batch the engine receives holds the kept faces only."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        kept = (
            _detection(x=0.0, y=0.0, width=10.0, height=10.0, score=0.95),
            _detection(x=20.0, y=0.0, width=10.0, height=10.0, score=0.5),
        )
        engine = ScriptedEngine(
            detections=(
                kept[0],
                _detection(x=40.0, y=0.0, width=10.0, height=10.0, score=0.2),
                _detection(x=60.0, y=0.0, width=10.0, height=10.0, score=0.49),
                kept[1],
            ),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        assert len(engine.embed_calls) == 1
        given = engine.embed_calls[0][1]
        assert given == kept, f"only the faces at or above the floor may be embedded, got {given}"
        assert len(results) == 2

    async def test_the_drop_count_is_available_at_debug(self) -> None:
        """An operator sees how much junk a batch carried, at debug and nowhere else."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(
                _detection(x=0.0, y=0.0, width=10.0, height=10.0, score=0.95),
                _detection(x=20.0, y=0.0, width=10.0, height=10.0, score=0.1),
                _detection(x=40.0, y=0.0, width=10.0, height=10.0, score=0.2),
            ),
            space_key=model_set.space_key,
        )

        await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        records = records_for(sink, FILTERED_EVENT)
        assert len(records) == 1, f"one filter line per image, got {len(records)}"
        assert records[0].level == "debug"
        fields = _dump(records[0])
        assert fields["dropped"] == 2
        assert fields["kept"] == 1
        assert fields["minDetScore"] == MIN_DET_SCORE

    async def test_an_image_whose_every_detection_is_junk_spends_no_inference(self) -> None:
        """Nothing above the floor means no embedding call at all."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(
                _detection(x=0.0, y=0.0, width=10.0, height=10.0, score=0.1),
                _detection(x=20.0, y=0.0, width=10.0, height=10.0, score=0.2),
            ),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        assert results == ()
        assert engine.embed_calls == [], "a below-floor batch must cost no embedding call"


class TestTheImageWithoutFaces:
    """U5 — a face-free image is a result, never an exception."""

    async def test_an_image_with_no_faces_returns_an_empty_tuple(self) -> None:
        """No face is not an error: it is a done item with a zero face count."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(detections=(), space_key=model_set.space_key)

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        assert results == ()
        assert engine.embed_calls == []

    async def test_the_outcome_mapper_turns_zero_faces_into_done(self) -> None:
        """The pipeline maps the empty tuple onto ``done`` with ``faceCount: 0``."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(detections=(), space_key=model_set.space_key)

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)
        outcome = reduce_result(
            ItemResult(
                kind="event_image",
                id=ITEM_ID,
                code=ErrorCode.no_faces_detected,
                face_count=len(results),
            ),
            attempts=1,
            max_attempts=5,
        )

        assert outcome.status is PipelineStatus.done
        assert outcome.retry is False
        assert isinstance(outcome.item, EventImageReportItem)
        assert outcome.item.face_count == 0


class TestTheGuardsBeforeInference:
    """U6 and U7 — the payload is bounded and sanitised before the engine sees it."""

    async def test_a_pixel_bomb_is_refused_before_the_engine_is_asked(self) -> None:
        """No GPU time is spent on a crafted header: the cap is the deliverable."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(detections=(), space_key=model_set.space_key)
        limits = MediaLimits(max_bytes=1_048_576, max_pixels=1_000_000)

        with pytest.raises(MediaRefused) as refusal:
            await _run(
                engine,
                _bomb_png(),
                model_set=model_set,
                logger=logger,
                limits=limits,
            )

        assert refusal.value.code is ErrorCode.corrupt_image
        assert engine.detect_calls == [], "the decode guards must run before any inference"

    async def test_the_engine_receives_the_image_without_its_metadata(self) -> None:
        """EXIF is stripped from the working copy before any analysis (conventions §9)."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )
        raw = _png_with_metadata()

        await _run(engine, raw, model_set=model_set, logger=logger)

        assert GPS_MARKER in raw and CAMERA_MARKER in raw, "the fixture must carry metadata"
        assert len(engine.detect_calls) == 1
        seen = engine.detect_calls[0]
        assert b"eXIf" not in seen, "the EXIF chunk must not reach the engine"
        assert GPS_MARKER not in seen
        assert CAMERA_MARKER not in seen


class TestTheUnsupportedFormatGap:
    """U9 — an unsupported container is a validation gap the operator can see."""

    async def test_an_unsupported_container_is_terminal_and_logged_as_a_gap(self) -> None:
        """The upload guard let a container through, so the worker says so at warn."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(detections=(), space_key=model_set.space_key)

        with pytest.raises(MediaRefused) as refusal:
            await _run(
                engine,
                b"GIF89a" + b"\x00" * 16,
                model_set=model_set,
                logger=logger,
                declared_mime="image/gif",
            )

        assert refusal.value.code is ErrorCode.unsupported_format
        assert refusal.value.retryable is False
        assert engine.detect_calls == []
        records = records_for(sink, GAP_EVENT)
        assert len(records) == 1, "an unsupported container is one warn line, not silence"
        assert records[0].level == "warn"
        assert _dump(records[0])["code"] == ErrorCode.unsupported_format.value


class TestTheSingleEmbeddingCall:
    """U11 — one embedding call per image, carrying every kept face."""

    async def test_five_faces_cost_one_embedding_call(self) -> None:
        """A per-face call is one round trip per face; the batch is the requirement."""
        logger, _sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=tuple(
                _detection(x=index * 20.0, y=0.0, width=10.0, height=10.0) for index in range(5)
            ),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        assert len(engine.detect_calls) == 1, "one detection call per image"
        assert len(engine.embed_calls) == 1, (
            f"five faces must cost one embedding call, got {len(engine.embed_calls)}"
        )
        assert len(engine.embed_calls[0][1]) == 5
        assert len(results) == 5


class TestTheFaceTelemetry:
    """U10 and U12 — timings at debug, geometry at trace, and never a vector."""

    async def test_each_stage_logs_one_debug_timing_with_duration_ms(self) -> None:
        """Per-stage timings are ``debug`` with ``durationMs`` (conventions §6.2, §6.3)."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )

        await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        records = records_for(sink, STAGE_EVENT)
        assert {_dump(record)["stage"] for record in records} == {"decode", "detect", "embed"}
        for record in records:
            assert record.level == "debug", "a per-stage timing is never info"
            duration = _dump(record)["durationMs"]
            assert isinstance(duration, int) and duration >= 0, (
                f"durationMs must be an integer of milliseconds, got {duration!r}"
            )

    async def test_the_stage_never_emits_an_info_line(self) -> None:
        """One info line per item is the item's own line, never one per stage."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )

        await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        assert [record.model_dump() for record in sink.records if record.level == "info"] == [], (
            "no stage may log at info; a batch of images would flood the stream"
        )

    async def test_per_face_geometry_is_logged_at_trace_only(self) -> None:
        """Geometry is trace and off in production; no lower level may carry it."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(
                _detection(x=0.0, y=0.0, width=10.0, height=10.0),
                _detection(x=20.0, y=0.0, width=30.0, height=30.0),
            ),
            space_key=model_set.space_key,
        )

        await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)

        geometry = [(record, _dump(record)) for record in sink.records if "bbox" in _dump(record)]
        assert len(geometry) == 2, f"one trace line per face, got {len(geometry)}"
        for record, fields in geometry:
            assert record.level == "trace", (
                f"per-face geometry belongs at trace, got {record.level} for {fields['event']}"
            )
            assert fields["event"] == DETECTED_EVENT
            assert "faceIndex" in fields
            assert set(cast("dict[str, float]", fields["bbox"])) == {"x", "y", "width", "height"}

    async def test_no_log_line_carries_the_embedding(self) -> None:
        """An embedding is biometric data: it never reaches a log line (§6.5)."""
        logger, sink = memory_logger()
        model_set = build_model_set()
        engine = ScriptedEngine(
            detections=(_detection(x=0.0, y=0.0, width=10.0, height=10.0),),
            space_key=model_set.space_key,
        )

        results = await _run(engine, _png_with_metadata(), model_set=model_set, logger=logger)
        text = logged_text(sink)
        encoded = results[0].embedding
        first = struct.unpack("<f", encoded[:4])[0]

        assert encoded
        assert encoded.hex() not in text
        assert base64.b64encode(encoded).decode() not in text
        assert f"{first:.6f}" not in text
        for record in sink.records:
            fields = _dump(record)
            assert "embedding" not in fields, "no line may carry an embedding field"
            assert "vector" not in fields, "no line may carry a vector field"
