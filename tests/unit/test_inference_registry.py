"""U2 and U3 — the model set is data: the registry rows plus the platform settings.

Contract: `docs/API Contract.md` §17.2 (the ``faceModels`` registry: one row per role
with ``modelKey``, ``spaceKey``, ``vectorPath``, ``dimensions``, ``similarity``,
``vectorIndexName`` and ``status``) and §20.4 / §10.3.2 (``platformSettings.face``
and the heartbeat answer's ``activeSpaceKey`` are the same switch), and
`docs/CONVENTIONS.md` §7 — "a value that changes a *matching decision* is read from
MongoDB (``platformSettings``, ``faceModels``) — the config channel — not from env".

So a model promotion is a data change: the resolver is a pure function over the two
documents, and the registry re-reads both on every resolve, which is what makes the
next load follow a promoted ``activeSpaceKey`` with no code change. Nothing here
writes a model key, a width, a path or an index name into the source; every spec
asserts a value the *document* carried, and the ``suffix`` case moves all of them at
once so a literal would show up immediately.

These modules do not exist yet: this file is the specification the implementation is
written against (conventions §2, RED).
"""

from __future__ import annotations

import pytest
from factories.inference import (
    ATTRIBUTE_KEY,
    DETECTION_KEY,
    DIMENSIONS,
    INDEX_NAME,
    LANDMARK_KEY,
    PROMOTED_SUFFIX,
    RECOGNITION_KEY,
    SPACE_A,
    SPACE_B,
    VECTOR_PATH,
    build_model_documents,
    build_platform_settings_for,
)
from fakes.inference_registry import ProbeFaceModels, ProbeSettings
from openpic_worker.contracts.work_items import FaceModelStatus, SimilarityFunction
from openpic_worker.inference.registry import (
    ModelRegistry,
    ModelSetIncomplete,
    resolve_model_set,
)

pytestmark = pytest.mark.unit

#: The four roles the pipeline loads, in the card's order (schema §17.2).
ROLES = ("detection", "landmark", "attribute", "recognition")


def _registry(settings: ProbeSettings, models: ProbeFaceModels) -> ModelRegistry:
    """Build the registry the boot would build, over the two doubles.

    Args:
        settings: The ``platformSettings`` reader.
        models: The ``faceModels`` reader.

    Returns:
        The registry over those seams.

    """
    return ModelRegistry(settings=settings, models=models)


class TestTheResolvedModelSet:
    """U2 — every value comes from the registry rows and the platform settings."""

    def test_every_role_key_comes_from_its_own_document(self) -> None:
        """Four roles, four keys: a swapped pair is a wrong model, not a wrong string."""
        model_set = resolve_model_set(build_platform_settings_for(SPACE_A), build_model_documents())

        keys = (
            model_set.detection_key,
            model_set.landmark_key,
            model_set.attribute_key,
            model_set.recognition_key,
        )

        assert keys == (DETECTION_KEY, LANDMARK_KEY, ATTRIBUTE_KEY, RECOGNITION_KEY), (
            f"each role key must be its own document's modelKey, got {keys}"
        )
        assert len(set(keys)) == len(ROLES), (
            f"the four roles must resolve to four distinct models, got {keys}"
        )

    def test_the_recognition_row_supplies_the_path_width_similarity_and_index_name(self) -> None:
        """The vector's shape is the model's, so the query cannot disagree with it."""
        model_set = resolve_model_set(build_platform_settings_for(SPACE_A), build_model_documents())

        resolved = (
            model_set.vector_path,
            model_set.dimensions,
            model_set.similarity,
            model_set.vector_index_name,
        )

        assert resolved == (
            VECTOR_PATH,
            DIMENSIONS,
            SimilarityFunction.dot_product,
            INDEX_NAME,
        ), f"the recognition row must supply all four vector facts, got {resolved}"

    def test_the_space_key_comes_from_the_platform_settings(self) -> None:
        """The active space is the config channel's, never a default in code."""
        model_set = resolve_model_set(
            build_platform_settings_for(SPACE_B),
            build_model_documents(space_key=SPACE_B),
        )

        assert model_set.space_key == SPACE_B, (
            f"the set must serve the singleton's active space, got {model_set.space_key!r}"
        )

    def test_an_explicit_space_key_wins_over_the_stored_singleton(self) -> None:
        """A heartbeat answer promotes before the singleton is rewritten."""
        documents = (
            *build_model_documents(),
            *build_model_documents(space_key=SPACE_B, suffix=PROMOTED_SUFFIX),
        )

        model_set = resolve_model_set(
            build_platform_settings_for(SPACE_A), documents, space_key=SPACE_B
        )

        assert model_set.space_key == SPACE_B, (
            f"the promoted space must be served, got {model_set.space_key!r}"
        )
        assert model_set.recognition_key == f"{RECOGNITION_KEY}{PROMOTED_SUFFIX}", (
            f"the promoted space's own row must be loaded, got {model_set.recognition_key!r}"
        )

    def test_moving_the_registry_data_moves_the_resolved_set(self) -> None:
        """Change the documents, change the set: nothing in the source is a literal."""
        model_set = resolve_model_set(
            build_platform_settings_for(SPACE_A),
            build_model_documents(suffix=PROMOTED_SUFFIX),
        )

        moved = (
            model_set.detection_key,
            model_set.landmark_key,
            model_set.attribute_key,
            model_set.recognition_key,
            model_set.vector_path,
            model_set.vector_index_name,
        )

        assert all(value.endswith(PROMOTED_SUFFIX) for value in moved), (
            f"every value must follow its document, got {moved}"
        )

    def test_a_row_of_another_space_is_not_loaded(self) -> None:
        """Two spaces share a database; only the active one may be served."""
        documents = build_model_documents(space_key=SPACE_B, suffix=PROMOTED_SUFFIX)

        with pytest.raises(ModelSetIncomplete) as refusal:
            resolve_model_set(build_platform_settings_for(SPACE_A), documents)

        assert refusal.value.space_key == SPACE_A, (
            f"the refusal must name the space it could not serve, got {refusal.value.space_key!r}"
        )

    def test_a_missing_role_is_refused_naming_it(self) -> None:
        """Half a model set is not a degraded run; it is a startup failure."""
        documents = build_model_documents()
        without_attribute = tuple(
            document for document in documents if document.model_key != ATTRIBUTE_KEY
        )

        with pytest.raises(ModelSetIncomplete) as refusal:
            resolve_model_set(build_platform_settings_for(SPACE_A), without_attribute)

        assert refusal.value.missing_roles == ("attribute",), (
            f"the refusal must name exactly the absent role, got {refusal.value.missing_roles!r}"
        )

    def test_a_shadow_model_is_never_served(self) -> None:
        """A shadow model is being evaluated, so it must not answer a real query."""
        documents = tuple(
            document.model_copy(update={"status": FaceModelStatus.shadow})
            if document.model_key == RECOGNITION_KEY
            else document
            for document in build_model_documents()
        )

        with pytest.raises(ModelSetIncomplete) as refusal:
            resolve_model_set(build_platform_settings_for(SPACE_A), documents)

        assert refusal.value.missing_roles == ("recognition",), (
            f"a shadow row must not serve the role, got {refusal.value.missing_roles!r}"
        )


class TestTheRegistryFollowsTheChannel:
    """U3 — a promoted ``activeSpaceKey`` changes what the next load resolves."""

    async def test_the_registry_reads_the_stored_singleton_when_no_space_is_named(self) -> None:
        """Before the first answer, the stored singleton names the space."""
        settings = ProbeSettings(document=build_platform_settings_for(SPACE_A))
        models = ProbeFaceModels(by_space={SPACE_A: build_model_documents()})

        model_set = await _registry(settings, models).resolve()

        assert model_set.space_key == SPACE_A, (
            f"the singleton's active space must be served, got {model_set.space_key!r}"
        )
        assert settings.reads == 1, (
            f"the registry must read the singleton once, got {settings.reads} reads"
        )

    async def test_a_promotion_changes_what_the_next_resolve_returns(self) -> None:
        """The promotion is a data change: no restart, no redeploy, no code edit."""
        settings = ProbeSettings(document=build_platform_settings_for(SPACE_A))
        models = ProbeFaceModels(by_space={SPACE_A: build_model_documents()})
        registry = _registry(settings, models)
        before = await registry.resolve()

        settings.promote_to(SPACE_B)
        models.publish(SPACE_B, build_model_documents(space_key=SPACE_B, suffix=PROMOTED_SUFFIX))
        after = await registry.resolve()

        assert before.space_key == SPACE_A
        assert after.space_key == SPACE_B, (
            f"the promoted space must be resolved next, got {after.space_key!r}"
        )
        assert after.recognition_key == f"{RECOGNITION_KEY}{PROMOTED_SUFFIX}", (
            f"the promoted space's own row must be read, got {after.recognition_key!r}"
        )
        assert models.asked == [SPACE_A, SPACE_B], (
            f"each resolve must read the space it serves, got {models.asked}"
        )

    async def test_the_channels_space_wins_over_the_stored_singleton(self) -> None:
        """The answer arrives before the control plane rewrites the singleton."""
        settings = ProbeSettings(document=build_platform_settings_for(SPACE_A))
        models = ProbeFaceModels(
            by_space={
                SPACE_A: build_model_documents(),
                SPACE_B: build_model_documents(space_key=SPACE_B, suffix=PROMOTED_SUFFIX),
            }
        )

        model_set = await _registry(settings, models).resolve(SPACE_B)

        assert model_set.space_key == SPACE_B, (
            f"an explicit space must be served, got {model_set.space_key!r}"
        )
        assert models.asked == [SPACE_B], (
            f"exactly one space must be read per resolve, got {models.asked}"
        )

    async def test_an_absent_singleton_is_refused_rather_than_defaulted(self) -> None:
        """No space means no model set: a boot that guessed would serve nothing real."""
        settings = ProbeSettings()

        with pytest.raises(ModelSetIncomplete) as refusal:
            await _registry(settings, ProbeFaceModels()).resolve()

        assert refusal.value.missing_roles == ("platform_settings",), (
            "an absent singleton must be named as the missing input, got "
            f"{refusal.value.missing_roles!r}"
        )
