"""The engine's unmeasured refusals: a degenerate row, a stranger face, a malformed decode.

Contract: ADR-0014 (an unmeasured value is reported absent, never as a plausible
default), ADR-0015 (``ModelLoadFailed`` is the port's **retryable** load failure, so an
answer that breaks the port's contract is a different and terminal refusal), ADR-0017 §5
(a decoded detector score is a probability in ``[0, 1]``) and §6 (one crop batch per
image, so a vector belongs to the batch the same image produced), plus
`docs/CONVENTIONS.md` §5 (a public exception states the stable code the server branches
on) and §8.1 (the taxonomy is closed, so no module invents a code).

Four findings of the PR #235 review are pinned here, each in its own class:

- **L1** — ``onnx.py:_unit`` normalised a recognition row with ``norm or 1.0``, so an
  all-zero row became an all-zero "unit" vector and a non-finite row became NaN. Both
  were silent, and a zero vector makes every cosine similarity meaningless.
- **L2** — ``embed`` with a face ``detect`` did not return raised a bare ``ValueError``
  from ``tuple.index``. That is safe only because the pipeline sorts the very objects
  ``detect`` returned: a caller's accident, not a contract.
- **L3** — ``decode_detections`` assumed ``3 * len(strides)`` output arrays and never
  bounded a score, so a five-array result was an ``IndexError``, an eight-array result
  decoded silently, and a score above one left the function above one.
- **L7** — ``DEFAULT_MAX_FACES`` (the engine's documented shortcut value) is applied
  when the caller passes no cap. The delivered engine already honours it, so this one
  is a regression pin rather than a red, and it is reported as such.

The refusals are the port's own type, ``InferenceContractError``: the engine answered
something the port's contract forbids, which a retry of the same bytes and the same
artifact reproduces, so the caller must be able to tell it from a retryable
``ModelLoadFailed``. The taxonomy verdict is pinned once, in
``TestTheContractRefusal``; every other spec pins the refusal and its cause.

``tests/unit/test_inference_profiles.py`` keeps the letterbox and the decode of the
shipped shape. This module is the failure side of the same two modules, and it lives
apart because that file and ``test_inference_onnx_engine.py`` are extended by other
cards in the same lane, so a new failure spec adds no conflict to either.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from factories.inference import PACK_REPO, build_face_detection
from fakes.inference_engine import CountingDownloader
from fakes.inference_onnx import (
    DetectionBox,
    RecordingSessionFactory,
    SessionPlan,
    scrfd_outputs,
)
from fixtures.inference_contract import build_model_set, solid_image_png
from openpic_worker.adapters.inference.onnx import DEFAULT_MAX_FACES, OnnxInferenceEngine
from openpic_worker.adapters.inference.preprocess import (
    decode_detections,
    decode_frame,
    letterbox,
)
from openpic_worker.adapters.inference.profiles import select_profile
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.inference import BoundingBox, Device
from openpic_worker.contracts.work_items import FaceModelRole, ModelSource
from openpic_worker.inference.model_cache import ModelCache
from openpic_worker.ports import inference as inference_ports

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from openpic_worker.adapters.inference.preprocess import Letterboxed
    from openpic_worker.adapters.inference.profiles import DetectionProfile
    from openpic_worker.inference.registry import ModelSet

pytestmark = pytest.mark.unit

#: The detector layout the synthetic result is built with: the shipped model's three
#: feature levels and its two anchors per cell (the profiles spec pins the citation).
DETECTION_STRIDES = (8, 16, 32)
DETECTION_ANCHORS = 2

#: The nine output names a SCRFD detector declares: scores, then distances, then keypoints.
DETECTION_OUTPUT_NAMES = tuple(f"det_{index}" for index in range(9))

#: The side of every synthetic frame: the detector profile's own input side, so a decoded
#: box is already in source pixels (the profiles spec pins that size).
IMAGE_SIDE = 640

#: The source size the decode specs letterbox: a half-scale fit, so every mapped edge is
#: exactly twice its letterboxed one and a scale error cannot hide behind the geometry.
DECODE_SOURCE = (1280, 720)

#: The faces one image may report when the caller passes no cap: the engine's own
#: documented shortcut value (``onnx.py``, ``DEFAULT_MAX_FACES``), pinned here because
#: nothing measured it.
DEFAULT_FACE_CAP = 64

#: More anchors than the default cap, every one above the detector's floor.
CAP_ANCHOR_COUNT = 70

#: The grid columns the cap's anchors are laid out over; ten columns over seven rows are
#: seventy distinct cells of the first feature level.
CAP_CELL_COLUMNS = 10

#: The best score the cap's anchors carry, and the step down to the next one, so the
#: capped answer is the first ``DEFAULT_FACE_CAP`` of them in descending order.
CAP_TOP_SCORE = 0.9
CAP_SCORE_STEP = 0.005

#: A detector score a sigmoid cannot produce, used to measure the decode's bound.
OVER_RANGE_SCORE = 1.25


@dataclass(frozen=True)
class EngineHarness:
    """The engine under test, with every seam it was built from."""

    engine: OnnxInferenceEngine
    factory: RecordingSessionFactory
    model_set: ModelSet
    cache: ModelCache
    image: bytes


def _anchor(column: int, row: int, score: float, *, size: float = 0.4) -> DetectionBox:
    """Return one synthetic anchor on the first feature level.

    ``size`` is in stride units: 0.4 of the level's 8 px stride is a 3.2 px box, so two
    anchors on neighbouring cells do not overlap and NMS keeps both.

    Args:
        column: The grid column the anchor sits on.
        row: The grid row the anchor sits on.
        score: The probability the detector reports for it.
        size: The box's half-extent in stride units.

    Returns:
        The synthetic anchor.

    """
    return DetectionBox(level=0, cell=(column, row), distance=(0.0, 0.0, size, size), score=score)


def _cap_anchors() -> tuple[DetectionBox, ...]:
    """Return more non-overlapping anchors than the default cap allows.

    Returns:
        ``CAP_ANCHOR_COUNT`` anchors at descending scores, all above the floor, so the
        capped answer is the highest-scoring ``DEFAULT_FACE_CAP`` of them.

    """
    return tuple(
        _anchor(
            index % CAP_CELL_COLUMNS,
            index // CAP_CELL_COLUMNS,
            CAP_TOP_SCORE - CAP_SCORE_STEP * index,
        )
        for index in range(CAP_ANCHOR_COUNT)
    )


def _detection_script(
    boxes: Sequence[DetectionBox],
) -> Callable[[np.ndarray], Sequence[np.ndarray]]:
    """Return the detector script that answers one blob with the bound anchors.

    Args:
        boxes: The anchors the synthetic result carries.

    Returns:
        The script, which sizes the grid from the blob it is fed.

    """

    def script(blob: np.ndarray) -> Sequence[np.ndarray]:
        return scrfd_outputs(
            input_height=int(blob.shape[2]),
            input_width=int(blob.shape[3]),
            strides=DETECTION_STRIDES,
            anchors_per_cell=DETECTION_ANCHORS,
            boxes=boxes,
        )

    return script


def _distinct_rows(model_set: ModelSet) -> Callable[[np.ndarray], Sequence[np.ndarray]]:
    """Return the healthy recognition script: one distinguishable row per face.

    Args:
        model_set: The set whose width the rows carry.

    Returns:
        The script.

    """

    def script(blob: np.ndarray) -> Sequence[np.ndarray]:
        base = np.arange(model_set.dimensions, dtype=np.float32)
        return (np.stack([base + np.float32(index) for index in range(blob.shape[0])]),)

    return script


def _constant_rows(row: Sequence[float]) -> Callable[[np.ndarray], Sequence[np.ndarray]]:
    """Return a recognition script that answers every face with the same raw row.

    Args:
        row: The raw values the model returns for each face.

    Returns:
        The script.

    """
    values = np.asarray([row], dtype=np.float32)

    def script(blob: np.ndarray) -> Sequence[np.ndarray]:
        return (np.repeat(values, blob.shape[0], axis=0),)

    return script


def _zero_row(width: int) -> tuple[float, ...]:
    """Return a recognition row of zeros: the degenerate row an artifact cannot mean.

    Args:
        width: The embedding width the set declares.

    Returns:
        The row, every component zero.

    """
    return (0.0,) * width


def _non_finite_row(width: int) -> tuple[float, ...]:
    """Return a recognition row carrying NaN and both infinities.

    Args:
        width: The embedding width the set declares.

    Returns:
        The row, non-finite in its first three components.

    """
    return (float("nan"), float("inf"), float("-inf"), *((0.0,) * (width - 3)))


def _plans(
    model_set: ModelSet,
    boxes: Sequence[DetectionBox],
    recognition: Callable[[np.ndarray], Sequence[np.ndarray]],
) -> dict[str, SessionPlan]:
    """Return one scripted plan per model key, shaped as each model really answers.

    Args:
        model_set: The set whose keys name the plans.
        boxes: The anchors the detector's result carries.
        recognition: The recognition script, which decides what a face's vector is.

    Returns:
        The plan for each of the four model keys.

    """
    return {
        model_set.detection_key: SessionPlan(
            output_names=DETECTION_OUTPUT_NAMES,
            script=_detection_script(boxes),
        ),
        model_set.landmark_key: SessionPlan(
            output_names=("landmark_2d",),
            script=lambda blob: (np.zeros((blob.shape[0], 212), dtype=np.float32),),
        ),
        model_set.attribute_key: SessionPlan(
            output_names=("genderage",),
            script=lambda blob: (np.zeros((blob.shape[0], 3), dtype=np.float32),),
        ),
        model_set.recognition_key: SessionPlan(
            output_names=("embedding",),
            script=recognition,
        ),
    }


def _harness(
    tmp_path: Path,
    *,
    boxes: Sequence[DetectionBox] = (),
    row_builder: Callable[[int], Sequence[float]] | None = None,
) -> EngineHarness:
    """Build the engine over the session factory double and a throw-away model cache.

    The engine is built with no ``max_faces`` argument, so every spec here reads the
    constructor's own default and none inherits a test-only cap (L7 pins that).

    Args:
        tmp_path: The one writable directory this cache may use.
        boxes: The anchors the detector's result carries.
        row_builder: The recognition row every face is answered with; the healthy
            distinguishable rows when omitted.

    Returns:
        The engine and the seams it was built from.

    """
    model_set = build_model_set()
    recognition = (
        _distinct_rows(model_set)
        if row_builder is None
        else _constant_rows(row_builder(model_set.dimensions))
    )
    factory = RecordingSessionFactory(plans=_plans(model_set, boxes, recognition))
    cache = ModelCache(cache_dir=tmp_path / "model-cache", downloader=CountingDownloader())
    engine = OnnxInferenceEngine(device=Device.cpu, session_factory=factory)
    return EngineHarness(
        engine=engine,
        factory=factory,
        model_set=model_set,
        cache=cache,
        image=solid_image_png(IMAGE_SIDE, IMAGE_SIDE, (10, 20, 30)),
    )


async def _loaded(harness: EngineHarness) -> EngineHarness:
    """Load the harness's model set.

    Args:
        harness: The harness to load.

    Returns:
        The same harness, loaded.

    """
    await harness.engine.load(harness.model_set, cache=harness.cache)
    return harness


def _detection_profile() -> DetectionProfile:
    """Return the profile the shipped pack selects for the detector (ADR-0017 §2).

    Returns:
        The detection profile.

    """
    return cast(
        "DetectionProfile",
        select_profile(
            role=FaceModelRole.detection,
            source=ModelSource(repo=PACK_REPO),
        ),
    )


def _letterboxed(width: int, height: int, profile: DetectionProfile) -> Letterboxed:
    """Letterbox one blank frame at one source size.

    Args:
        width: The source width in pixels.
        height: The source height in pixels.
        profile: The detector's profile.

    Returns:
        The letterboxed frame, with its recorded scale.

    """
    return letterbox(decode_frame(solid_image_png(width, height, (0, 0, 0))), profile)


def _outputs(profile: DetectionProfile, boxes: Sequence[DetectionBox]) -> tuple[np.ndarray, ...]:
    """Build the synthetic detector result for one profile and one anchor set.

    Args:
        profile: The detector's profile, whose layout the result follows.
        boxes: The anchors the result carries.

    Returns:
        The nine output arrays, in the order the model declares them.

    """
    return scrfd_outputs(
        input_height=profile.input_height,
        input_width=profile.input_width,
        strides=profile.strides,
        anchors_per_cell=profile.anchors_per_cell,
        boxes=boxes,
    )


class TestTheContractRefusal:
    """The taxonomy verdict of an engine answer that breaks the port's contract."""

    async def test_the_refusal_states_a_code_and_is_never_retryable(self, tmp_path: Path) -> None:
        """A retry of the same bytes and the same artifact reproduces the refusal.

        Conventions §5 requires a public exception to state the stable code the server
        branches on, and §8.1 carries the retryable flag beside it. An engine whose own
        answer is unusable will answer the same way again, so the job must go terminal
        instead of spending the retry budget on it (ADR-0015 keeps the retryable
        refusal for a load that a later attempt may win).

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_anchor(4, 4, 0.9),), row_builder=_zero_row)
        await _loaded(harness)
        detection = harness.engine.detect(harness.image)[0]

        with pytest.raises(inference_ports.InferenceContractError) as refusal:
            harness.engine.embed(harness.image, detection)

        assert refusal.value.code is ErrorCode.internal_error, (
            "the closed §8.1 taxonomy has no model-output code, so the refusal carries "
            f"internal_error; got {refusal.value.code!r}"
        )
        assert refusal.value.retryable is False, (
            "a degenerate model answer is reproducible, so the refusal must not be "
            f"retryable; got {refusal.value.retryable!r}"
        )


class TestADegenerateRecognitionRow:
    """L1 — a row no unit vector can be built from is refused, never normalised silently."""

    async def test_a_zero_row_is_refused_instead_of_becoming_a_zero_unit_vector(
        self, tmp_path: Path
    ) -> None:
        """``norm or 1.0`` divided an all-zero row by one and stored a zero vector.

        Every cosine similarity against a zero vector is meaningless, and nothing in
        the report would have said so: the face would simply never match. The engine
        must refuse the row, naming the role whose model answered it, so the operator
        can tell a broken artifact from a busy image.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_anchor(4, 4, 0.9),), row_builder=_zero_row)
        await _loaded(harness)
        detection = harness.engine.detect(harness.image)[0]

        with pytest.raises(inference_ports.InferenceContractError) as refusal:
            harness.engine.embed(harness.image, detection)

        message = str(refusal.value)
        assert FaceModelRole.recognition.value in message, (
            f"the refusal must name the role whose row is degenerate, got {message!r}"
        )

    async def test_a_non_finite_row_never_reaches_a_face_embedding(self, tmp_path: Path) -> None:
        """A NaN norm is truthy, so a NaN row was divided by the NaN and survived.

        ``float('nan') or 1.0`` is the NaN itself, so the embedding carried NaN and
        infinities into the vector store, where every later similarity is NaN too. The
        refusal must come from the engine, before any ``FaceEmbedding`` exists.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_anchor(4, 4, 0.9),), row_builder=_non_finite_row)
        await _loaded(harness)
        detection = harness.engine.detect(harness.image)[0]

        with pytest.raises(inference_ports.InferenceContractError):
            harness.engine.embed(harness.image, detection)


class TestAFaceDetectDidNotReturn:
    """L2 — a face the detector never returned is a contract violation, not a list error."""

    async def test_embedding_a_stranger_face_is_refused_by_the_port(self, tmp_path: Path) -> None:
        """``tuple.index`` raised a bare ``ValueError`` for a face it could not find.

        The vector of a face is its row in the crop batch of the image ``detect`` saw,
        so a detection that never came from that call has no row. A ``ValueError`` from
        a sequence lookup says nothing a caller can act on, and it is not the port's
        taxonomy; the refusal must be the port's own type and say that the face did not
        come from ``detect``.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        harness = _harness(tmp_path, boxes=(_anchor(4, 4, 0.9), _anchor(20, 4, 0.8)))
        await _loaded(harness)
        detections = harness.engine.detect(harness.image)
        assert len(detections) == 2, f"the synthetic result holds two faces, got {len(detections)}"
        stranger = build_face_detection(
            box=BoundingBox(x=1.0, y=2.0, width=3.0, height=4.0),
            score=0.9,
        )

        with pytest.raises(inference_ports.InferenceContractError) as refusal:
            harness.engine.embed(harness.image, stranger)

        message = str(refusal.value).lower()
        assert "detect" in message, (
            "the refusal must tell the caller the face did not come from this image's "
            f"detect call, got {str(refusal.value)!r}"
        )


class TestAMalformedDetectorResult:
    """L3 — a result that does not match the profile's layout, and a score's bound."""

    @pytest.mark.parametrize("declared", [5, 8], ids=["five-arrays", "eight-arrays"])
    def test_a_detector_result_that_is_not_the_declared_layout_is_refused(
        self, declared: int
    ) -> None:
        """The decode indexed and trusted whatever array count the session handed it.

        The profile declares three groups of ``len(strides)`` arrays (scores, distances,
        keypoints), so nine for the shipped detector. Five raised ``IndexError`` from
        the distance group, and eight decoded silently — boxes from a layout nobody
        declared. Both are refused by name, naming the counts, so a wrong artifact
        reads as a wrong artifact.

        Args:
            declared: How many arrays the malformed result carries.

        """
        profile = _detection_profile()
        letterboxed = _letterboxed(*DECODE_SOURCE, profile)
        outputs = _outputs(profile, (_anchor(10, 20, 0.9),))

        with pytest.raises(inference_ports.InferenceContractError) as refusal:
            decode_detections(
                outputs[:declared],
                profile=profile,
                letterboxed=letterboxed,
                max_faces=None,
            )

        message = str(refusal.value)
        assert str(len(outputs)) in message, (
            f"the refusal must name the {len(outputs)} arrays the profile declares, got {message!r}"
        )
        assert str(declared) in message, (
            f"the refusal must name the {declared} arrays it was given, got {message!r}"
        )

    def test_a_score_above_one_is_clamped_to_a_probability(self) -> None:
        """ADR-0017 §5 makes a decoded score a probability in ``[0, 1]``.

        The shipped sigmoid answers inside the bound, but the port must not carry a
        value above one into a ``FaceDetection``: the pipeline's floor and the report
        both read the score as a probability, so an over-range artifact would be stored
        as a confidence no consumer can parse. An over-range score is clamped, not
        refused, because the box is real and only its number left the scale.

        """
        profile = _detection_profile()
        letterboxed = _letterboxed(*DECODE_SOURCE, profile)
        outputs = _outputs(profile, (_anchor(10, 20, OVER_RANGE_SCORE),))

        detections = decode_detections(
            outputs,
            profile=profile,
            letterboxed=letterboxed,
            max_faces=None,
        )

        assert len(detections) == 1, (
            f"an over-range score is still above the floor, so it is one face, got {detections}"
        )
        assert detections[0].score == pytest.approx(1.0), (
            "a detector score is a probability, so an artifact answering "
            f"{OVER_RANGE_SCORE} must leave as 1.0, got {detections[0].score!r}"
        )


class TestTheFaceCapDefault:
    """L7 — no ``max_faces`` argument means the engine's documented shortcut cap."""

    async def test_the_documented_default_cap_bounds_the_faces(self, tmp_path: Path) -> None:
        """The cap is the engine's own bound, and its default had never been measured.

        The delivered engine already honours it, so this spec is a regression pin: it
        fails if the default stops reaching the decode, or if the documented shortcut
        value moves without the record that would change it. It pins the engine's own
        value only — the pack carries no cap, and no pack constant is invented here.

        Args:
            tmp_path: The one writable directory the cache may use.

        """
        boxes = _cap_anchors()
        harness = _harness(tmp_path, boxes=boxes)
        await _loaded(harness)

        detections = harness.engine.detect(harness.image)

        assert DEFAULT_MAX_FACES == DEFAULT_FACE_CAP, (
            "the engine's documented shortcut cap is "
            f"{DEFAULT_FACE_CAP} faces, got {DEFAULT_MAX_FACES}"
        )
        assert len(detections) == DEFAULT_FACE_CAP, (
            f"an engine built without a cap must report {DEFAULT_FACE_CAP} of the "
            f"{len(boxes)} faces above the floor, got {len(detections)}"
        )
        expected = [CAP_TOP_SCORE - CAP_SCORE_STEP * index for index in range(DEFAULT_FACE_CAP)]
        assert [detection.score for detection in detections] == pytest.approx(expected), (
            "the default cap must keep the highest-scoring faces in descending score "
            f"order, got {[detection.score for detection in detections][:3]}..."
        )
