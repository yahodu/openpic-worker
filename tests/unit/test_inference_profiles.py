"""ADR-0017 U1-U6 — the preprocessing table is data, cited, and invertible.

Contract: ADR-0017 §2 (a profile is selected by ``(role, source.repo)``, and a missing or
unknown source is refused before a session exists), §4 (four profiles, one per shipped
role, and every numeric constant cited), §5 (one Pillow decode, RGB float32 NCHW
batch-first, a letterbox whose scale and pad are recorded and inverted, scores in
``[0, 1]``) and §7 (the same bytes and the same set produce identical tensors).

The authority for every constant is the pack's own preprocessing, which is public:
``insightface/model_zoo/scrfd.py`` (``input_mean = 127.5``, ``input_std = 128.0``, the
top-left letterbox and ``det_scale = new_height / image_height``, ``nms_thresh = 0.4``,
``det_thresh = 0.5``, ``fmc == 3`` with two anchors per cell on strides 8/16/32),
``landmark.py`` and ``attribute.py`` (``_scale = input_size / (max(w, h) * 1.5)``) and
``arcface_onnx.py``. ADR-0017 §4 forbids guessing one, so each profile carries its
citation and this module measures that it does.

Nothing here builds a session: the specs drive the preprocessing directly, so the merge
gate needs no ONNX file and no vendor import (ADR-0016).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from factories.inference import PACK_REPO, build_face_detection, build_model_documents
from fakes.inference_onnx import DetectionBox, scrfd_outputs
from fixtures.inference_contract import boxed_image_png, solid_image_png
from openpic_worker.adapters.inference.preprocess import (
    crop_batch,
    decode_detections,
    decode_frame,
    letterbox,
)
from openpic_worker.adapters.inference.profiles import MODEL_PROFILES, select_profile
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.inference import BoundingBox
from openpic_worker.contracts.work_items import FaceModelRole
from openpic_worker.inference.registry import REQUIRED_ROLES
from openpic_worker.media.guards import MediaRefused
from openpic_worker.ports.inference import ModelLoadFailed

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openpic_worker.adapters.inference.preprocess import Letterboxed
    from openpic_worker.adapters.inference.profiles import CropProfile, DetectionProfile
    from openpic_worker.contracts.inference import FaceDetection
    from openpic_worker.contracts.work_items import ModelSource

pytestmark = pytest.mark.unit

#: The three roles that see a crop of one detected face (ADR-0017 §4).
CROP_ROLES = (FaceModelRole.landmark2d, FaceModelRole.attribute, FaceModelRole.recognition)

#: The input side each shipped artifact declares. The vendor reads it from the session,
#: so it is the artifact's own shape and not a free choice (ADR-0017 §4).
INPUT_SIDES = (
    (FaceModelRole.detection, 640, 640),
    (FaceModelRole.landmark2d, 192, 192),
    (FaceModelRole.attribute, 96, 96),
    (FaceModelRole.recognition, 112, 112),
)

#: The constants ADR-0017 §4 requires a citation for, per role.
BASE_CITATIONS = ("mean", "std", "input_height", "input_width")
DETECTION_CITATIONS = (
    *BASE_CITATIONS,
    "score_threshold",
    "nms_iou_threshold",
    "strides",
    "anchors_per_cell",
)
CROP_CITATIONS = (*BASE_CITATIONS, "crop_margin")
CITED_CONSTANTS = (
    *((FaceModelRole.detection, name) for name in DETECTION_CITATIONS),
    *((role, name) for role in CROP_ROLES for name in CROP_CITATIONS),
)

#: The documentation a citation must name. A citation that names neither the pack nor one
#: of the vendor modules the constants come from is not a citation.
CITATION_TOKENS = ("insightface", "antelopev2", "scrfd", "landmark", "attribute", "arcface")

#: The source sizes the letterbox is measured over: portrait, landscape, square and odd.
SOURCE_SIZES = ((720, 1280), (1280, 720), (800, 800), (1001, 667))

#: The strips whose aspect-scaled short side rounds to zero. Both are legal images under
#: the media pixel cap, and both reached ``PIL.Image.resize`` with a zero side. Portrait
#: and landscape are both listed, so both branches of the short-side computation meet it.
DEGENERATE_SIZES = ((4000, 1), (1, 4000), (20000, 2), (2, 20000))

#: A cap far above any synthetic face count, so the cap itself is not what a decode case
#: measures.
UNCAPPED = 128

#: The cap the face-cap case enforces, which is below the number of boxes it feeds.
CAPPED_FACES = 2

#: The margin the vendor rounds a square crop up by, cited in every crop profile.
CROP_MARGIN = 1.5

#: The scale the vendor rule produces for each of ``SOURCE_SIZES``, computed by hand and
#: never re-derived here (`insightface/model_zoo/scrfd.py`, ``_detect_candidates``): fit
#: the target on the long side, so ``new_height = 640`` for a portrait and
#: ``new_height = int(640 * height / width)`` otherwise, then record
#: ``det_scale = new_height / height``. The values are the anchors, so a wrong formula
#: cannot satisfy both sides of the assertion.
#:
#: The odd size is the one that exposes the truncation: ``640 * 667 / 1001`` is
#: 426.45… and the vendor truncates it to 426, so 426/667 (0.638680…) differs from the
#: unrounded ratio (0.639360…) and from a rounded 427/667 (0.640179…) by more than the
#: assertion's tolerance.
LETTERBOX_SCALES = {
    (720, 1280): 0.5,  # 640 / 1280, the target fitted on the long side
    (1280, 720): 0.5,  # 360 / 720, 360 = int(640 * 720 / 1280)
    (800, 800): 0.8,  # 640 / 800, the square branch
    (1001, 667): 0.638680659670165,  # 426 / 667, 426 = int(640 * 667 / 1001)
}


def _source(role: FaceModelRole, *, repo: str | None = PACK_REPO) -> ModelSource | None:
    """Return the provenance one role's registry row carries (ADR-0017 §1).

    Args:
        role: The role whose row is built.
        repo: The pack repository the row names; ``None`` builds a row with no source.

    Returns:
        The row's source, or ``None`` for a row that names no provenance.

    """
    documents = build_model_documents(
        unsourced=(role,) if repo is None else (),
        repos={} if repo is None or repo == PACK_REPO else {role: repo},
    )
    return next(document for document in documents if document.role is role).source


def _profile(role: FaceModelRole, *, repo: str = PACK_REPO) -> DetectionProfile | CropProfile:
    """Return the profile the shipped pack selects for one role.

    Args:
        role: The role to select a profile for.
        repo: The pack repository the role's row names.

    Returns:
        The selected profile.

    """
    return select_profile(role=role, source=_source(role, repo=repo))


def _detection_profile() -> DetectionProfile:
    """Return the detector's profile.

    Returns:
        The detection profile.

    """
    return cast("DetectionProfile", _profile(FaceModelRole.detection))


def _letterboxed(
    width: int,
    height: int,
    profile: DetectionProfile,
    *,
    colour: tuple[int, int, int] = (10, 20, 30),
) -> Letterboxed:
    """Letterbox one solid frame at one source size.

    Args:
        width: The source width in pixels.
        height: The source height in pixels.
        profile: The detector's profile.
        colour: The RGB value every source pixel carries.

    Returns:
        The letterboxed frame, with its recorded scale.

    """
    return letterbox(decode_frame(solid_image_png(width, height, colour)), profile)


def _detections(count: int) -> tuple[FaceDetection, ...]:
    """Return evenly spaced square detections over a wide frame.

    Args:
        count: How many faces the frame holds.

    Returns:
        One detection per face, every box inside the frame.

    """
    side = 80.0
    return tuple(
        build_face_detection(
            box=BoundingBox(x=40.0 + index * 100.0, y=40.0, width=side, height=side),
            score=0.9,
        )
        for index in range(count)
    )


def _decode(
    profile: DetectionProfile,
    boxes: Sequence[DetectionBox],
    *,
    width: int = 1280,
    height: int = 720,
    max_faces: int = UNCAPPED,
) -> tuple[FaceDetection, ...]:
    """Letterbox one blank frame and decode a synthetic detector result over it.

    Args:
        profile: The detector's profile.
        boxes: The synthetic anchors the result carries.
        width: The source width in pixels.
        height: The source height in pixels.
        max_faces: The face cap the decode applies.

    Returns:
        The decoded detections.

    """
    frame = decode_frame(solid_image_png(width, height, (0, 0, 0)))
    letterboxed = letterbox(frame, profile)
    outputs = scrfd_outputs(
        input_height=profile.input_height,
        input_width=profile.input_width,
        strides=profile.strides,
        anchors_per_cell=profile.anchors_per_cell,
        boxes=boxes,
    )
    return decode_detections(outputs, profile=profile, letterboxed=letterboxed, max_faces=max_faces)


class TestTheProfileSelection:
    """U1 — a profile is opted into by data: the role and the registry source, nothing else."""

    @pytest.mark.parametrize("role", REQUIRED_ROLES, ids=[role.value for role in REQUIRED_ROLES])
    def test_every_required_role_has_a_profile_for_the_shipped_pack(
        self, role: FaceModelRole
    ) -> None:
        """Four roles, four profiles: a role without one cannot load at all.

        Args:
            role: The role the pack must cover.

        """
        profile = select_profile(role=role, source=_source(role))

        assert profile.role is role, (
            f"the profile selected for {role.value!r} must be that role's, got {profile.role!r}"
        )
        assert profile.repo == PACK_REPO, (
            f"the profile must name the pack it was selected by, got {profile.repo!r}"
        )

    def test_the_shipped_table_is_total_over_the_four_roles(self) -> None:
        """The table covers exactly the shipped pack's four roles, and no other role."""
        roles = {role for role, repo in MODEL_PROFILES if repo == PACK_REPO}

        assert roles == set(REQUIRED_ROLES), (
            "the shipped pack must have one profile per required role: "
            f"missing {sorted(role.value for role in set(REQUIRED_ROLES) - roles)}, "
            f"extra {sorted(role.value for role in roles - set(REQUIRED_ROLES))}"
        )

    def test_an_unknown_repo_is_refused_naming_the_role_and_the_repo(self) -> None:
        """A pack nobody wrote a profile for must fail loudly, not load with a guess."""
        source = _source(FaceModelRole.landmark2d, repo="hf://someone-else/other-pack")

        with pytest.raises(ModelLoadFailed) as refusal:
            select_profile(role=FaceModelRole.landmark2d, source=source)

        message = str(refusal.value)
        assert FaceModelRole.landmark2d.value in message, (
            f"the refusal must name the role it could not profile, got {message!r}"
        )
        assert "hf://someone-else/other-pack" in message, (
            f"the refusal must name the source it could not profile, got {message!r}"
        )

    def test_a_role_without_a_source_is_refused_naming_the_role(self) -> None:
        """No provenance means no profile: v1 rows load, and then say why they cannot."""
        with pytest.raises(ModelLoadFailed) as refusal:
            select_profile(role=FaceModelRole.attribute, source=None)

        message = str(refusal.value)
        assert FaceModelRole.attribute.value in message, (
            f"the refusal must name the role it could not profile, got {message!r}"
        )
        assert "source" in message.lower(), (
            f"the refusal must say the row names no source, got {message!r}"
        )


class TestTheProfileConstants:
    """U2 — every number is reviewable against the pack's own documentation."""

    @pytest.mark.parametrize(
        ("role", "name"),
        CITED_CONSTANTS,
        ids=[f"{role.value}-{name}" for role, name in CITED_CONSTANTS],
    )
    def test_every_numeric_constant_carries_a_citation(
        self, role: FaceModelRole, name: str
    ) -> None:
        """A guessed constant silently degrades every embedding, so each one is sourced.

        Args:
            role: The role whose profile is read.
            name: The constant the citation must cover.

        """
        profile = _profile(role)
        citation = profile.citations.get(name)

        assert isinstance(citation, str) and citation.strip(), (
            f"the {role.value} profile must cite its {name!r}: got {citation!r}"
        )
        assert any(token in citation.lower() for token in CITATION_TOKENS), (
            f"the {role.value} {name!r} citation must name the artifact or the pack, "
            f"got {citation!r}"
        )

    @pytest.mark.parametrize(
        ("role", "height", "width"),
        INPUT_SIDES,
        ids=[role.value for role, _height, _width in INPUT_SIDES],
    )
    def test_the_input_side_is_the_artifact_one(
        self, role: FaceModelRole, height: int, width: int
    ) -> None:
        """The tensor side comes from the artifact, so a wrong one is a wrong model.

        Args:
            role: The role whose profile is read.
            height: The input height the artifact declares.
            width: The input width the artifact declares.

        """
        profile = _profile(role)

        assert (profile.input_height, profile.input_width) == (height, width), (
            f"the {role.value} artifact takes a {height}x{width} input, got "
            f"{profile.input_height}x{profile.input_width}"
        )

    def test_the_detection_profile_normalises_with_the_pack_mean_and_std(self) -> None:
        """``scrfd.py`` pins ``input_mean = 127.5`` and ``input_std = 128.0``, per channel."""
        profile = _detection_profile()

        assert profile.mean == pytest.approx((127.5, 127.5, 127.5)), (
            f"the detector subtracts 127.5 per channel, got {profile.mean!r}"
        )
        assert profile.std == pytest.approx((128.0, 128.0, 128.0)), (
            f"the detector divides by 128.0 per channel, got {profile.std!r}"
        )

    @pytest.mark.parametrize("role", CROP_ROLES, ids=[role.value for role in CROP_ROLES])
    def test_every_crop_profile_grows_the_box_by_the_documented_margin(
        self, role: FaceModelRole
    ) -> None:
        """``_scale = input_size / (max(w, h) * 1.5)``: a 1.5 margin, no guessed default.

        Args:
            role: The crop role whose profile is read.

        """
        profile = _profile(role)

        assert profile.crop_margin == pytest.approx(CROP_MARGIN), (
            f"the {role.value} crop is the box's long side times {CROP_MARGIN}, got "
            f"{profile.crop_margin!r}"
        )


class TestTheLetterbox:
    """U3 — the detector's whole-image path, and the inverse every returned box needs."""

    @pytest.mark.parametrize(
        ("width", "height"),
        SOURCE_SIZES,
        ids=[f"{width}x{height}" for width, height in SOURCE_SIZES],
    )
    def test_the_letterbox_scale_and_pad_invert_a_box_to_source_pixels(
        self, width: int, height: int
    ) -> None:
        """A returned box is in source pixels, so the recorded scale must invert exactly.

        Args:
            width: The source width in pixels.
            height: The source height in pixels.

        """
        profile = _detection_profile()
        letterboxed = _letterboxed(width, height, profile)
        box = BoundingBox(x=80.0, y=64.0, width=160.0, height=128.0)

        mapped = letterboxed.to_source(box)
        scale = LETTERBOX_SCALES[(width, height)]

        assert (letterboxed.pad_x, letterboxed.pad_y) == (0, 0), (
            "ADR-0017 §5 fixes a zero pad: the resized image sits at the top-left, so the "
            f"inverse is one scale and no offset; got {letterboxed.pad_x}, {letterboxed.pad_y}"
        )
        assert letterboxed.scale == pytest.approx(scale), (
            f"a {width}x{height} source is resized by {scale}, got {letterboxed.scale}"
        )
        assert (mapped.x, mapped.y, mapped.width, mapped.height) == pytest.approx(
            (box.x / scale, box.y / scale, box.width / scale, box.height / scale), abs=1.0
        )

    @pytest.mark.parametrize(
        ("width", "height"),
        SOURCE_SIZES,
        ids=[f"{width}x{height}" for width, height in SOURCE_SIZES],
    )
    def test_the_letterbox_tensor_is_rgb_float32_nchw_and_contiguous(
        self, width: int, height: int
    ) -> None:
        """The session takes one batch of three float32 RGB planes (ADR-0017 §5).

        Args:
            width: The source width in pixels.
            height: The source height in pixels.

        """
        profile = _detection_profile()

        letterboxed = _letterboxed(width, height, profile)
        tensor = letterboxed.tensor

        assert tensor.shape == (1, 3, profile.input_height, profile.input_width), (
            f"the tensor must be one batch of three planes at the profile's size, got "
            f"{tensor.shape}"
        )
        assert tensor.dtype == np.float32, f"the model takes float32, got {tensor.dtype}"
        assert tensor.flags["C_CONTIGUOUS"], (
            "a strided tensor is copied by the runtime on every run"
        )

    def test_the_letterbox_normalises_an_rgb_pixel_with_the_profile_mean_and_std(self) -> None:
        """The channel order is RGB and the arithmetic is ``(pixel - mean) / std``."""
        profile = _detection_profile()
        pixel = (250, 128, 3)

        letterboxed = _letterboxed(profile.input_width, profile.input_height, profile, colour=pixel)

        expected = [
            (channel - profile.mean[channel_index]) / profile.std[channel_index]
            for channel_index, channel in enumerate(pixel)
        ]
        actual = [float(letterboxed.tensor[0, channel_index, 0, 0]) for channel_index in range(3)]

        assert actual == pytest.approx(expected), (
            "the first channel must carry the red value, normalised by the profile's own "
            f"mean and std: expected {expected}, got {actual}"
        )

    @pytest.mark.parametrize(
        ("width", "height"),
        DEGENERATE_SIZES,
        ids=[f"{width}x{height}" for width, height in DEGENERATE_SIZES],
    )
    def test_a_degenerate_aspect_ratio_is_refused_naming_its_geometry(
        self, width: int, height: int
    ) -> None:
        """A strip's short side rounds to zero, so the letterbox must refuse, not resize.

        ADR-0017 §5 fits the target on the long side, which for a 4000x1 source leaves the
        short side at zero pixels: ``PIL.Image.resize`` then raises a bare ``ValueError``
        from inside the adapter, and the pipeline maps an unmodelled failure to the
        retryable ``internal_error``, so the same image would be retried forever. The
        honest answer is the media taxonomy's terminal refusal, naming the geometry no
        square letterbox can fit.

        Args:
            width: The source width in pixels.
            height: The source height in pixels.

        """
        profile = _detection_profile()

        with pytest.raises(MediaRefused) as refusal:
            _letterboxed(width, height, profile)

        assert refusal.value.code is ErrorCode.corrupt_image, (
            "a frame no letterbox can fit is a terminal image refusal, not a retryable "
            f"failure; got {refusal.value.code!r}"
        )
        assert refusal.value.retryable is False, (
            "a degenerate aspect ratio is a property of the bytes, so a retry cannot help: "
            f"got retryable={refusal.value.retryable!r}"
        )
        message = str(refusal.value)
        assert f"{width}x{height}" in message, (
            f"the refusal must name the geometry it could not fit, got {message!r}"
        )
        assert "aspect" in message.lower(), (
            f"the refusal must name its cause, the aspect ratio, got {message!r}"
        )


class TestTheDetectionDecode:
    """U4 — the raw detector result becomes source-pixel boxes, at sane scores, deduplicated."""

    def test_a_detected_box_maps_back_to_source_pixels(self) -> None:
        """A letterboxed anchor at (80, 160) is at (160, 320) in a half-scale source."""
        profile = _detection_profile()
        anchor = DetectionBox(level=0, cell=(10, 20), distance=(0.0, 0.0, 10.0, 10.0), score=0.9)

        detections = _decode(profile, (anchor,))

        assert len(detections) == 1, f"one anchor above the floor is one face, got {detections}"
        box = detections[0].box
        assert (box.x, box.y, box.width, box.height) == pytest.approx(
            (160.0, 320.0, 160.0, 160.0), abs=1.0
        )

    def test_a_detector_score_is_the_probability_the_model_reported(self) -> None:
        """The detector's own sigmoid already answered in ``[0, 1]``; decode does not rescale."""
        profile = _detection_profile()
        anchor = DetectionBox(level=0, cell=(10, 20), distance=(0.0, 0.0, 10.0, 10.0), score=0.75)

        detections = _decode(profile, (anchor,))

        assert detections[0].score == pytest.approx(0.75), (
            f"the score must be the model's own probability, got {detections[0].score!r}"
        )
        assert 0.0 <= detections[0].score <= 1.0, "a detector score is a probability"

    def test_nms_drops_the_lower_scoring_of_two_overlapping_boxes(self) -> None:
        """Two anchors on the same cell are one face, and the better score is the face."""
        profile = _detection_profile()

        detections = _decode(
            profile,
            (
                DetectionBox(level=0, cell=(10, 20), distance=(0.0, 0.0, 10.0, 10.0), score=0.92),
                DetectionBox(
                    level=0,
                    cell=(10, 20),
                    distance=(0.0, 0.0, 10.0, 10.0),
                    score=0.71,
                    anchor=1,
                ),
                DetectionBox(level=0, cell=(40, 40), distance=(0.0, 0.0, 5.0, 5.0), score=0.6),
            ),
        )

        assert sorted(detection.score for detection in detections) == pytest.approx([0.6, 0.92]), (
            "a fully overlapping lower-score anchor must be dropped, and a disjoint one "
            f"kept: got {sorted(detection.score for detection in detections)}"
        )

    def test_the_face_cap_keeps_the_highest_scoring_faces(self) -> None:
        """The cap bounds the work per image, so it must drop the weakest, not the last."""
        profile = _detection_profile()

        detections = _decode(
            profile,
            (
                DetectionBox(level=0, cell=(4, 4), distance=(0.0, 0.0, 5.0, 5.0), score=0.6),
                DetectionBox(level=0, cell=(40, 20), distance=(0.0, 0.0, 5.0, 5.0), score=0.95),
                DetectionBox(level=0, cell=(70, 70), distance=(0.0, 0.0, 5.0, 5.0), score=0.8),
            ),
            max_faces=CAPPED_FACES,
        )

        assert sorted(detection.score for detection in detections) == pytest.approx([0.8, 0.95]), (
            f"a cap of {CAPPED_FACES} must keep the two best faces, got "
            f"{sorted(detection.score for detection in detections)}"
        )


class TestTheCropPath:
    """U5 — one crop per face, at the profile's margin and size, batched."""

    @pytest.mark.parametrize("role", CROP_ROLES, ids=[role.value for role in CROP_ROLES])
    def test_a_crop_is_the_detection_grown_by_the_margin(self, role: FaceModelRole) -> None:
        """A 100 px face becomes a 150 px crop: the margin decides how much context is seen.

        The frame is a white 100 px square on black, so the white share of the crop is the
        square of the margin's inverse, and the corners fall outside it.

        Args:
            role: The crop role whose profile is read.

        """
        profile = _profile(role)
        frame = decode_frame(boxed_image_png(640, 640, box=(200, 200, 300, 300)))
        detection = build_face_detection(
            box=BoundingBox(x=200.0, y=200.0, width=100.0, height=100.0), score=0.9
        )

        crops = crop_batch(frame, (detection,), profile)

        values = crops[0, 0].astype(np.float64)
        white = (255.0 - profile.mean[0]) / profile.std[0]
        black = (0.0 - profile.mean[0]) / profile.std[0]
        covered = float((np.abs(values - white) < np.abs(values - black)).mean())
        middle = values[values.shape[0] // 2, values.shape[1] // 2]

        assert covered == pytest.approx((1.0 / profile.crop_margin) ** 2, abs=0.05), (
            f"a {profile.crop_margin} margin leaves the face covering "
            f"{(1.0 / profile.crop_margin) ** 2:.3f} of the crop, got {covered:.3f}"
        )
        assert middle == pytest.approx(white, abs=1.0), (
            "the crop must be centred on the detection, so the middle pixel is the face"
        )
        assert values[0, 0] == pytest.approx(black, abs=1.0), (
            "the crop's corner falls outside the margin square, so it is the background"
        )

    @pytest.mark.parametrize("role", CROP_ROLES, ids=[role.value for role in CROP_ROLES])
    def test_a_crop_batch_has_one_row_per_face(self, role: FaceModelRole) -> None:
        """Three faces are one run of three crops, not three runs of one (ADR-0017 §6).

        Args:
            role: The crop role whose profile is read.

        """
        profile = _profile(role)
        frame = decode_frame(solid_image_png(1280, 720, (10, 20, 30)))

        crops = crop_batch(frame, _detections(3), profile)

        assert crops.shape == (3, 3, profile.input_height, profile.input_width), (
            f"one row per face at the profile's size, got {crops.shape}"
        )
        assert crops.dtype == np.float32, f"the model takes float32, got {crops.dtype}"
        assert crops.flags["C_CONTIGUOUS"], "a strided batch is copied on every run"


class TestDeterminism:
    """U6 — the same bytes and the same set produce identical tensors."""

    def test_the_same_bytes_produce_identical_tensors(self) -> None:
        """A redelivered item must land on the same vector, so nothing may vary per call."""
        payload_colour = (12, 34, 56)
        detection_profile = _detection_profile()
        recognition_profile = _profile(FaceModelRole.recognition)
        detections = _detections(2)

        first = _letterboxed(800, 600, detection_profile, colour=payload_colour)
        second = _letterboxed(800, 600, detection_profile, colour=payload_colour)
        frame = decode_frame(solid_image_png(800, 600, payload_colour))
        first_crops = crop_batch(frame, detections, recognition_profile)
        second_crops = crop_batch(
            decode_frame(solid_image_png(800, 600, payload_colour)), detections, recognition_profile
        )

        assert np.array_equal(first.tensor, second.tensor), (
            "the same bytes must letterbox to the same tensor"
        )
        assert (first.scale, first.pad_x, first.pad_y) == (
            second.scale,
            second.pad_x,
            second.pad_y,
        ), "the recorded geometry must be reproducible as well"
        assert np.array_equal(first_crops, second_crops), (
            "the same bytes and faces must crop to the same batch"
        )


class TestTheLetterboxInverse:
    """U7 — a small box must map back by the recorded scale, never by a truncated one.

    The scale assertions in ``TestTheLetterbox`` fix the recorded scale against a
    hand-computed value. This class fixes the other half of the inversion: a box of a few
    pixels must map back to the exact ratio, so a ``to_source`` that truncated or rounded
    a coordinate would be visible even where the 1 px tolerance of the whole-box spec
    would hide it.
    """

    @pytest.mark.parametrize(
        ("width", "height"),
        SOURCE_SIZES,
        ids=[f"{width}x{height}" for width, height in SOURCE_SIZES],
    )
    def test_a_small_box_maps_back_without_truncation(self, width: int, height: int) -> None:
        """A 3x2 px box is 4.697x3.131 px in the odd source, not 4x3 and not 4.686x3.124.

        The odd source is the discriminating one: its scale truncates to 426/667, so a
        formula that rounded the short side (427/667) or skipped the truncation lands the
        mapped width at 4.686 or 4.692 px — both far outside the tolerance below.

        Args:
            width: The source width in pixels.
            height: The source height in pixels.

        """
        profile = _detection_profile()
        scale = LETTERBOX_SCALES[(width, height)]
        box = BoundingBox(x=3.0, y=2.0, width=3.0, height=2.0)

        mapped = _letterboxed(width, height, profile).to_source(box)

        assert (mapped.x, mapped.y, mapped.width, mapped.height) == pytest.approx(
            (3.0 / scale, 2.0 / scale, 3.0 / scale, 2.0 / scale), abs=1e-9
        ), (
            f"a {width}x{height} source at scale {scale} maps its box by dividing by that "
            f"scale, got {mapped!r}"
        )
