"""Factories for the inference boundary: geometry, vectors and the registry rows.

Contract: `docs/API Contract.md` §17.2 (the ``faceModels`` registry carries one
row per swappable role, with ``vectorPath``, ``dimensions``, ``similarity`` and
``vectorIndexName``) and §20.4 (``platformSettings.face.activeSpaceKey`` is the
production switch), and `docs/CONVENTIONS.md` §4 — every boundary has a model and
every fixture is built through a ``build_x`` factory.

Each sentinel below is a *different* value per role, so a spec can prove the
resolver copies each document's own value instead of a plausible literal: a
mis-wired role shows up as another role's sentinel, never as the same string
twice. The ``suffix`` argument moves every sentinel at once, so "the model set is
read from data" is measured by changing the data.

The resolved ``ModelSet`` itself is built by ``fixtures/inference_contract.py``,
not here: it lives in the inference package, and a module-level import of that
package would turn one missing module into a suite-wide collection error for the
specs that predate it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.contracts.inference import BoundingBox, FaceDetection, FaceEmbedding
from openpic_worker.contracts.work_items import (
    FaceModelDoc,
    FaceModelRole,
    FaceModelStatus,
    PlatformSettingsDoc,
    SimilarityFunction,
)
from polyfactory.factories.pydantic_factory import ModelFactory

from ._common import DEFAULT_SEED, build
from .work_items import build_face_model, build_face_settings, build_platform_settings

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "ATTRIBUTE_KEY",
    "DETECTION_KEY",
    "DIMENSIONS",
    "INDEX_NAME",
    "LANDMARK_KEY",
    "PACK_REPO",
    "PACK_REVISION",
    "RECOGNITION_KEY",
    "SPACE_A",
    "SPACE_B",
    "VECTOR_PATH",
    "build_bounding_box",
    "build_face_detection",
    "build_face_embedding",
    "build_model_documents",
    "build_platform_settings_for",
]

#: The space the worker serves before a promotion.
SPACE_A = "space_inference_a"

#: The space a promotion moves the worker to (contract §10.3.2, ``activeSpaceKey``).
SPACE_B = "space_inference_b"

#: The detection model key: distinct from every other role's sentinel (schema §17.2).
DETECTION_KEY = "spec_scrfd_detection"

#: The landmark model key (schema §17.2, ``role: landmark2d``).
LANDMARK_KEY = "spec_landmark_2d"

#: The attribute model key (schema §17.2, ``role: attribute``).
ATTRIBUTE_KEY = "spec_attribute_net"

#: The recognition model key: the value the heartbeat and the report carry.
RECOGNITION_KEY = "spec_arcface_recognition"

#: The document path the recognition vector is written to (schema §17.2).
VECTOR_PATH = "embedding.specVectorPath"

#: The Atlas vector index the recognition model is queried through (schema §17.2).
INDEX_NAME = "imageFaces_vec_spec_detection"

#: The embedding width of the fixture space (schema §17.2, ``dimensions: 512``).
DIMENSIONS = 512

#: The suffix that moves every sentinel at once, so "read from data" is measurable.
PROMOTED_SUFFIX = "_v2"

#: The registry source every shipped ``faceModels`` row names (schema §17.2, ADR-0017 §1).
#: The adapter selects its preprocessing by ``(role, source.repo)``, so this is the one
#: repo string a model set must name to load.
PACK_REPO = "hf://openpic/antelopev2"

#: The revision the shipped rows name; provenance only, never a selector (ADR-0017 §3).
PACK_REVISION = "a91f2c"


class BoundingBoxFactory(ModelFactory[BoundingBox]):
    """A generated face rectangle (schema §17.3)."""

    __model__ = BoundingBox


class FaceDetectionFactory(ModelFactory[FaceDetection]):
    """A generated detection: a rectangle, a detector score and no landmarks."""

    __model__ = FaceDetection


class FaceEmbeddingFactory(ModelFactory[FaceEmbedding]):
    """A generated embedding: one vector and the space key it belongs to."""

    __model__ = FaceEmbedding


def build_bounding_box(*, seed: int = DEFAULT_SEED, **overrides: object) -> BoundingBox:
    """Build a validated ``BoundingBox``, mirroring schema §17.3.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated rectangle.

    """
    return build(BoundingBoxFactory, seed=seed, **overrides)


def build_face_detection(*, seed: int = DEFAULT_SEED, **overrides: object) -> FaceDetection:
    """Build a validated ``FaceDetection``, mirroring schema §17.3.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated detection.

    """
    return build(FaceDetectionFactory, seed=seed, **overrides)


def build_face_embedding(*, seed: int = DEFAULT_SEED, **overrides: object) -> FaceEmbedding:
    """Build a validated ``FaceEmbedding``, mirroring schema §17.2 and §17.3.

    Args:
        seed: The generation seed.
        **overrides: Field names that replace the generated value, e.g. the
            ``vector`` a spec pins or the ``space_key`` it belongs to.

    Returns:
        The validated embedding.

    """
    return build(FaceEmbeddingFactory, seed=seed, **overrides)


def _with_source(document: FaceModelDoc, *, repo: str) -> FaceModelDoc:
    """Attach the registry provenance ADR-0017 §1 makes part of the contract.

    ``FaceModelDoc`` is a read model, so it ignores a field it does not know: on a head
    that predates ``source`` this returns the same document, and on the head that carries
    it the row names its pack. The row is built here rather than through an override
    because the public factory refuses a field the model does not declare, and this
    fixture package must import on both sides of that boundary (conventions §2).

    Args:
        document: The row the factory already validated.
        repo: The pack repository the row's artifacts come from.

    Returns:
        The same row, with its provenance where the model accepts one.

    """
    return FaceModelDoc.model_validate(
        {
            **document.model_dump(by_alias=False),
            "source": {"repo": repo, "revision": PACK_REVISION},
        }
    )


def _role_key(
    *,
    role: FaceModelRole,
    space_key: str,
    suffix: str,
    seed: int,
    dimensions: int,
    repo: str | None,
) -> FaceModelDoc:
    """Build one active ``faceModels`` row for a role, from its sentinel.

    Args:
        role: The sub-model role this row declares.
        space_key: The embedding space the row belongs to.
        suffix: The suffix every sentinel carries, so two spaces differ.
        seed: The generation seed.
        dimensions: The embedding width the row declares.
        repo: The pack repository the row's artifacts come from, or ``None`` for a row
            that names no provenance at all.

    Returns:
        The validated registry row.

    """
    keys: dict[FaceModelRole, str] = {
        FaceModelRole.detection: DETECTION_KEY,
        FaceModelRole.landmark2d: LANDMARK_KEY,
        FaceModelRole.attribute: ATTRIBUTE_KEY,
        FaceModelRole.recognition: RECOGNITION_KEY,
    }
    document = build_face_model(
        seed=seed,
        model_key=f"{keys[role]}{suffix}",
        role=role,
        space_key=space_key,
        vector_path=f"{VECTOR_PATH}{suffix}",
        dimensions=dimensions,
        similarity=SimilarityFunction.dot_product,
        vector_index_name=f"{INDEX_NAME}{suffix}",
        status=FaceModelStatus.active,
    )
    if repo is None:
        return document
    return _with_source(document, repo=repo)


def build_model_documents(
    *,
    space_key: str = SPACE_A,
    suffix: str = "",
    seed: int = DEFAULT_SEED,
    seed_step: int = 1,
    dimensions: int = DIMENSIONS,
    repos: Mapping[FaceModelRole, str] | None = None,
    unsourced: tuple[FaceModelRole, ...] = (),
) -> tuple[FaceModelDoc, ...]:
    """Build the four active registry rows the pipeline needs for one space.

    The four roles are the ones the card names: detection, landmark, attribute
    and recognition (schema §17.2). ``landmark3d`` is deliberately absent: this
    worker loads no 3-D landmark model.

    Every row names the shipped pack as its ``source``, because ADR-0017 selects the
    preprocessing by ``(role, source.repo)``: a set without provenance cannot load, and a
    set with an unknown repo must be refused. ``repos`` moves one role onto another pack
    and ``unsourced`` leaves one role with no provenance, so both refusals are measurable
    from data.

    Args:
        space_key: The embedding space the rows belong to.
        suffix: The suffix every sentinel carries, so a promoted space differs.
        seed: The generation seed of the first row.
        seed_step: How much each following row's seed advances, so the four rows
            are distinct documents rather than one repeated four times.
        dimensions: The embedding width every row declares.
        repos: The pack repo a role's row should name, overriding the shipped one.
        unsourced: The roles whose row names no provenance at all.

    Returns:
        One active row per role, in the card's order.

    """
    roles = (
        FaceModelRole.detection,
        FaceModelRole.landmark2d,
        FaceModelRole.attribute,
        FaceModelRole.recognition,
    )
    overrides = repos or {}
    return tuple(
        _role_key(
            role=role,
            space_key=space_key,
            suffix=suffix,
            seed=seed + index * seed_step,
            dimensions=dimensions,
            repo=None if role in unsourced else overrides.get(role, PACK_REPO),
        )
        for index, role in enumerate(roles)
    )


def build_platform_settings_for(space_key: str = SPACE_A) -> PlatformSettingsDoc:
    """Build the ``platformSettings`` singleton with one active space key.

    Args:
        space_key: The value ``face.activeSpaceKey`` carries.

    Returns:
        The validated singleton.

    """
    return build_platform_settings(
        face=build_face_settings(active_space_key=space_key),
    )
