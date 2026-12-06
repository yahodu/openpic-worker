"""U1, U2, U4, U5, U6, U7, U8, U9, U10 and U11 — the match run's one pipeline.

Contract: `docs/Notification and Database Design.md` §17.2 (the registry row that
fixes the index, the path, the width, the similarity and the thresholds), §17.4
(the one ``$vectorSearch`` aggregation, the post-filters in the same pipeline, the
recovered cosine and the run-start watermark), §17.5 (``face_matches`` and its
unique key), §15.3 (the profile projection and its pointer guard) and §20.4 (the
platform singleton), `docs/API Contract.md` §10.3.1 (constraint C3: the search
runs inside MongoDB and the worker receives decisions, not candidate sets), §10.3.3
(the taxonomy, where ``vector_search_failed`` is retryable) and §10.4 (the
``match_incremental`` kind carries the ``profileId``), and `docs/CONVENTIONS.md`
§1.2 (the closed write surface), §1.3 (every filter carries the event), §6.2 (one
``info`` line per run, the counts at ``debug``), §6.5 (an embedding never reaches a
log line), §7 (every seam is injected) and §8 (an unexpected exception is
classified, never swallowed), plus ADR-0014 (an unmeasured value is absent) and
§11.1 Q2b (the incremental arm subtracts the configured lookback, because the
control plane advances the watermark before it enqueues).

The module under test is ``openpic_worker.pipeline.match``, whose contract is:

- ``build_match_pipeline(*, model, face_settings, event_id, query_vector,
  lower_bound) -> list[dict[str, object]]`` is a pure function of the registry row
  and the settings, so the aggregation's shape is asserted without a database.
- ``run_match(envelope, *, profile, selfie, query_vector, wiring)`` executes one
  run and answers a ``MatchOutcome``. ``envelope.kind`` selects the watermark
  rule: ``selfie`` searches from the profile watermark, ``match_incremental`` from
  the watermark minus ``INCREMENTAL_LOOKBACK_SECONDS``.
- ``MatchWiring`` is the frozen bundle of every collaborator: the two platform
  repositories (``face_models``, ``platform_settings``), the three tenant
  repositories (``image_faces``, ``face_matches``, ``profiles``), ``channel``
  (read once per run, so a changed attempt cap applies to the next run),
  ``clock``, ``rng``, ``settings`` and ``logger``.
- ``MatchOutcome`` carries ``matched`` (the projected decision rows the write
  consumed), ``inserted`` (rows the bulk upsert actually inserted), ``skipped``
  (the selfie is no longer the profile's active one), ``lower_bound`` and
  ``run_started_at`` — and no similarity scalar of its own, so the similarity
  lands in the stored row and is never handed back to a caller as a value.
- ``openpic_worker.repositories.face_matches.upsert_matches(repository, rows)``
  writes one unordered bulk of ``FaceMatchDoc`` rows keyed on ``{profileId,
  imageId, faceIndex}`` with ``$setOnInsert`` and answers the inserted count.
- ``MatchConfigError`` refuses a registry row or an embedding the stage cannot
  search with, before any aggregation is issued.

The module and ``MatchConfigError`` do not exist yet: this file is the
specification the implementation is written against (conventions §2, RED). Every
stage that reaches MongoDB retries through ``runtime.retry.retry`` with one policy
per run from ``build_retry_policy(*, live=channel.current, settings=settings)``,
and the escaped verdict is the classified code, never ``internal_error``.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

import pytest
from bson import ObjectId
from factories import build_face_match, build_face_settings, build_thresholds
from fixtures.log_records import logged_text, records_for
from fixtures.match_run import (
    ARM_INSTANT,
    DIMENSIONS,
    EVENT_ID,
    ITEM_IMAGE_ID,
    LOOKBACK_SECONDS,
    MATCH_LIMIT,
    MAX_ATTEMPTS,
    MIN_DET_SCORE,
    PROFILE_ID,
    SELFIE_ID,
    SPACE_KEY,
    STRONG_MATCH,
    TENANT_ID,
    THRESHOLD,
    VECTOR_INDEX_NAME,
    MatchHarness,
    decision_row,
    match_harness,
)
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.faces import encode_embedding
from openpic_worker.pipeline.match import (
    MatchConfigError,
    MatchOutcome,
    build_match_pipeline,
    run_match,
)
from openpic_worker.repositories.bson_types import Binary
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    FACE_MATCHES,
)
from openpic_worker.repositories.face_matches import upsert_matches
from openpic_worker.runtime.errors import ClassifiedError
from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from openpic_worker.contracts.face_match import FaceMatchDoc
    from openpic_worker.contracts.work_items import AttendeeEventProfileDoc, SelfieDoc

pytestmark = pytest.mark.unit

#: The one ``info`` line a completed run emits.
DONE_EVENT = "pipeline.match.done"

#: The one ``error`` line a failed search emits, carrying the taxonomy code.
FAILED_EVENT = "pipeline.match.failed"

#: The seam's one retry line, at ``debug`` (conventions §6.2).
SCHEDULED_EVENT = "runtime.retry.scheduled"

#: The taxonomy's line for an unmapped failure, which a classified code never emits.
UNMAPPED_EVENT = "runtime.unmapped_exception"

#: The insert field list U5 fixes, in the schema's own spelling.
INSERT_FIELDS = frozenset(
    {
        "tenantId",
        "eventId",
        "profileId",
        "subject",
        "imageId",
        "faceIndex",
        "selfieId",
        "similarity",
        "spaceKey",
        "modelKey",
        "confidence",
        "createdAt",
    }
)

#: The whole documented document, so a nullable field the schema allows is tolerated.
DOCUMENT_FIELDS = INSERT_FIELDS | {"seenAt", "hiddenAt"}

#: The four projected decision fields, and the only ones the pipeline may return.
DECISION_FIELDS = frozenset({"imageId", "faceIndex", "cosine", "bbox"})

#: The thresholds the guard probes the builder's source with: the fixture's own row
#: and one deliberately different row, so a hard-coded number is caught either way.
#: ``0.5`` is the fixture row's ``minDetScore``, so a detector floor baked into the
#: builder is caught exactly like a baked-in match threshold.
PROBED_THRESHOLDS = (0.38, 0.5, 0.55, 0.62, 0.71)

#: The cosine a decision row carries when the search scored 0.90615.
RECOVERED_COSINE = 0.8123

#: The score that recovers ``RECOVERED_COSINE``: ``cosine = 2 * score - 1``.
RAW_SCORE = 0.90615

#: The epoch a first run searches from (schema §17.4: ``?? new Date(0)``).
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

#: A second event image, so a batch of decisions never reuses one key.
SECOND_IMAGE_ID = "64b7f0c2a1d3e4f5a6b7c8ee"

#: The dedicated variable the Atlas lane reads, which no workflow may set (I3).
ATLAS_URI_VARIABLE = "OPENPIC_ATLAS_URI"


def _built(
    harness: MatchHarness,
    *,
    lower_bound: datetime = ARM_INSTANT,
    query_vector: Binary | None = None,
    event_id: str = EVENT_ID,
) -> list[dict[str, object]]:
    """Build the aggregation one harness's registry row and settings produce.

    Args:
        harness: The run under test.
        lower_bound: The ``createdAt`` lower bound the arm selected.
        query_vector: The query vector; the harness's own when unset.
        event_id: The event the envelope names.

    Returns:
        The aggregation stages.

    """
    return cast(
        "list[dict[str, object]]",
        build_match_pipeline(
            model=harness.model,
            face_settings=harness.platform.face,
            event_id=event_id,
            query_vector=query_vector if query_vector is not None else harness.query_vector,
            lower_bound=lower_bound,
        ),
    )


def _search(pipeline: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    """Return the ``$vectorSearch`` payload of one aggregation.

    Args:
        pipeline: The aggregation stages.

    Returns:
        The vector-search stage's payload.

    """
    stage = pipeline[0]["$vectorSearch"]
    assert isinstance(stage, Mapping), f"the first stage is not a vector search: {pipeline[0]!r}"
    return cast("Mapping[str, object]", stage)


async def _run(
    harness: MatchHarness,
    *,
    profile: AttendeeEventProfileDoc | None = None,
    selfie: SelfieDoc | None = None,
    query_vector: Binary | None = None,
) -> MatchOutcome:
    """Run one match and answer its outcome.

    Args:
        harness: The run under test.
        profile: The attendee profile, when a spec overrides it.
        selfie: The selfie, when a spec overrides it.
        query_vector: The query vector, when a spec overrides it.

    Returns:
        The run's outcome.

    """
    return await run_match(
        harness.envelope,
        profile=profile if profile is not None else harness.profile,
        selfie=selfie if selfie is not None else harness.selfie,
        query_vector=query_vector if query_vector is not None else harness.query_vector,
        wiring=harness.wiring,
    )


def _match_row(*, face_index: int = 0, cosine: float = RECOVERED_COSINE) -> FaceMatchDoc:
    """Build one validated ``face_matches`` row for the repository spec.

    Args:
        face_index: The face's index within the image.
        cosine: The recovered cosine the run computed.

    Returns:
        The row a run hands the bulk upsert.

    """
    return build_face_match(
        tenant_id=TENANT_ID,
        event_id=EVENT_ID,
        profile_id=PROFILE_ID,
        image_id=ITEM_IMAGE_ID,
        face_index=face_index,
        selfie_id=SELFIE_ID,
        similarity=cosine,
        confidence="strong" if cosine >= STRONG_MATCH else "normal",
        space_key=SPACE_KEY,
        model_key="arcface_r100_512",
        created_at=ARM_INSTANT,
    )


class TestTheAggregationIsOneVectorSearch:
    """U1 — one stage, and every one of its five inputs comes from configuration."""

    def test_the_aggregation_is_one_vector_search_stage(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Exactly one stage may be a ``$vectorSearch``, and it must open the pipeline.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        pipeline = _built(harness)

        keys = [next(iter(stage)) for stage in pipeline]
        assert keys.count("$vectorSearch") == 1, (
            f"one aggregation carries exactly one vector search, got {keys}"
        )
        assert keys[0] == "$vectorSearch", f"the search must open the pipeline, got {keys}"

    @pytest.mark.parametrize(
        ("label", "model_overrides", "limit", "exact"),
        [
            (
                "the-registry-row",
                {"vector_index_name": "imageFaces_vec_other", "vector_path": "vectors.other"},
                MATCH_LIMIT,
                False,
            ),
            ("the-platform-settings", {}, 500, True),
        ],
        ids=["index-and-path-from-the-registry", "limit-and-exact-from-the-settings"],
    )
    def test_the_vector_search_reads_the_registry_and_the_settings(
        self,
        worker_environment: dict[str, str],
        label: str,
        model_overrides: Mapping[str, object],
        limit: int,
        exact: bool,
    ) -> None:
        """The index, the path, the limit and the exact flag are never literals.

        Args:
            worker_environment: The validated worker environment.
            label: The property this row pins.
            model_overrides: Fields to replace on the registry row.
            limit: The ``matchLimit`` the platform singleton carries.
            exact: The ``exactSearch`` flag the platform singleton carries.

        """
        harness = match_harness(
            environ=worker_environment,
            model_overrides=model_overrides,
            platform_overrides={
                "face": build_face_settings(
                    active_space_key=SPACE_KEY,
                    match_limit=limit,
                    min_det_score=MIN_DET_SCORE,
                    exact_search=exact,
                )
            },
        )

        search = _search(_built(harness))

        assert search["index"] == harness.model.vector_index_name, (
            f"{label}: the index must be the registry row's, got {search['index']!r}"
        )
        assert search["path"] == harness.model.vector_path, (
            f"{label}: the path must be the registry row's, got {search['path']!r}"
        )
        assert search["limit"] == limit, (
            f"{label}: the limit must be the configured one, got {search['limit']!r}"
        )
        assert search["exact"] is exact, (
            f"{label}: the exact flag must be the configured one, got {search['exact']!r}"
        )

    def test_the_query_vector_is_the_one_the_run_was_given(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The stored selfie vector is the query, unchanged and never decoded.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)
        vector = encode_embedding(tuple(0.5 for _ in range(DIMENSIONS)), dimensions=DIMENSIONS)

        search = _search(_built(harness, query_vector=vector))

        assert search["queryVector"] == vector, "the query must be the selfie's own BinData vector"
        assert isinstance(search["queryVector"], Binary), (
            "the query vector must stay the BSON float32 payload the index accepts"
        )

    def test_the_filter_scopes_the_search_to_one_event_and_a_lower_bound(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The filter is the event id plus the watermark, and nothing else.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)
        lower_bound = ARM_INSTANT - timedelta(minutes=5)

        search = _search(_built(harness, lower_bound=lower_bound))

        assert search["filter"] == {
            "eventId": ObjectId(EVENT_ID),
            "createdAt": {"$gt": lower_bound},
        }, f"the search must be scoped to one event and one watermark, got {search['filter']!r}"
        assert isinstance(search["filter"], Mapping)
        event = search["filter"]["eventId"]
        assert isinstance(event, ObjectId), (
            "the event filter must be a BSON ObjectId, or it matches no stored face: "
            f"got {type(event).__name__}"
        )


class TestTheDecisionFiltersLiveInTheSamePipeline:
    """U2 — the score, the cosine, the two post-filters and the projection, in order."""

    def test_the_score_is_projected_from_the_vector_search_metadata(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The driver's score is read with ``$meta``, never guessed from the document.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        pipeline = _built(harness)

        assert pipeline[1] == {"$set": {"score": {"$meta": "vectorSearchScore"}}}, (
            f"the score stage must project the vector-search metadata, got {pipeline[1]!r}"
        )

    def test_the_cosine_is_recovered_as_twice_the_score_minus_one(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A normalised score ``s`` is ``(1 + cos) / 2``, so ``cos = 2s - 1``.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        pipeline = _built(harness)

        assert pipeline[2] == {
            "$set": {"cosine": {"$subtract": [{"$multiply": ["$score", 2]}, 1]}}
        }, f"the cosine stage must recover 2s - 1, got {pipeline[2]!r}"

    def test_the_match_stage_applies_the_registry_threshold_and_the_detector_floor(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Both post-filters are in the same pipeline, on the recovered value.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        pipeline = _built(harness)

        assert pipeline[3] == {
            "$match": {
                "cosine": {"$gte": THRESHOLD},
                "detScore": {"$gte": MIN_DET_SCORE},
            }
        }, f"the match stage must apply both configured cuts, got {pipeline[3]!r}"

    def test_the_projection_returns_only_the_four_decision_fields(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A decision row carries the image, the face, the cosine and the box.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        pipeline = _built(harness)

        projection = pipeline[4]["$project"]
        assert isinstance(projection, Mapping)
        kept = {key for key, flag in projection.items() if flag == 1 and key != "_id"}
        assert kept == set(DECISION_FIELDS), (
            f"the projection must return exactly {sorted(DECISION_FIELDS)}, got {sorted(kept)}"
        )
        assert projection.get("_id", 0) == 0, (
            "the projection must drop the stored _id, so the row holds only decisions"
        )

    def test_the_threshold_is_applied_after_the_search(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A threshold inside the search would bake a cut into the index; it must not.

        This is the card's second red criterion: a pipeline that applies the
        threshold before the search — or inside the ``$vectorSearch`` stage — is
        the wrong design and must not pass.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        pipeline = _built(harness)

        keys = [next(iter(stage)) for stage in pipeline]
        assert keys == ["$vectorSearch", "$set", "$set", "$match", "$project"], (
            "the stage order is search, score, cosine, match, project; "
            f"a match before the search is the design this test rejects, got {keys}"
        )
        search = _search(pipeline)
        assert "cosine" not in search, (
            f"the threshold must not be baked into the search: {search!r}"
        )
        assert "thresholds" not in search, (
            f"the threshold must not be baked into the search: {search!r}"
        )


class TestTheWatermarkCannotCreateAGap:
    """U4 — the run start is read before the query, and the bound cannot skip a face."""

    async def test_the_run_start_instant_is_captured_before_the_query(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The clock is read before the aggregation is issued.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))

        outcome = await _run(harness)

        assert "now" in harness.timeline, "the run must read the injected clock"
        assert "search" in harness.timeline, "the run must issue the search"
        assert harness.timeline.index("now") < harness.timeline.index("search"), (
            f"the run start instant must be read before the query, got timeline {harness.timeline}"
        )
        assert outcome.run_started_at == ARM_INSTANT, (
            f"the run start must be the first clock reading, got {outcome.run_started_at!r}"
        )

    async def test_the_incremental_lower_bound_is_the_watermark_minus_the_lookback(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Q2b: the sweep advanced the watermark, so the arm looks back before it.

        Args:
            worker_environment: The validated worker environment.

        """
        watermark = ARM_INSTANT - timedelta(hours=2)
        harness = match_harness(
            environ=worker_environment,
            kind=QueueKind.match_incremental,
            watermark=watermark,
        )

        outcome = await _run(harness)

        expected = watermark - timedelta(seconds=LOOKBACK_SECONDS)
        assert outcome.lower_bound == expected, (
            "the incremental arm must search from watermark - lookback, got "
            f"{outcome.lower_bound!r}"
        )
        search = _search(harness.pipeline)
        assert search["filter"] == {
            "eventId": ObjectId(EVENT_ID),
            "createdAt": {"$gt": expected},
        }, f"the incremental filter must carry the looked-back bound, got {search['filter']!r}"

    async def test_the_selfie_lower_bound_is_the_profile_watermark(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The selfie arm searches from the watermark exactly, with no lookback.

        Args:
            worker_environment: The validated worker environment.

        """
        watermark = ARM_INSTANT - timedelta(hours=2)
        harness = match_harness(environ=worker_environment, watermark=watermark)

        outcome = await _run(harness)

        assert outcome.lower_bound == watermark, (
            f"the selfie arm must search from the watermark itself, got {outcome.lower_bound!r}"
        )

    @pytest.mark.parametrize("kind", [QueueKind.selfie, QueueKind.match_incremental])
    async def test_a_first_run_searches_from_the_epoch(
        self, worker_environment: dict[str, str], kind: QueueKind
    ) -> None:
        """No watermark means no lower cut, which the schema spells ``new Date(0)``.

        Args:
            worker_environment: The validated worker environment.
            kind: The envelope kind under test.

        """
        harness = match_harness(environ=worker_environment, kind=kind, watermark=None)

        outcome = await _run(harness)

        assert outcome.lower_bound == EPOCH, (
            f"a first run must search from the epoch, got {outcome.lower_bound!r}"
        )

    async def test_the_stored_watermark_is_the_run_start_and_not_the_run_end(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A watermark read after the query is the gap the schema forbids.

        The run measures its own duration on the injected monotonic clock, so the
        wall clock need not be read twice; the watermark must therefore be the
        *first* instant the clock answered, never the last one.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            kind=QueueKind.match_incremental,
            watermark=ARM_INSTANT - timedelta(hours=2),
            decisions=(decision_row(),),
        )

        await _run(harness)

        stored = harness.stored_profile()
        assert harness.clock.instants[0] == ARM_INSTANT, (
            f"the run's first clock reading must be the run start, got "
            f"{harness.clock.instants[0]!r}"
        )
        assert stored["lastMatchRunAt"] == harness.clock.instants[0], (
            "the watermark must be the run start instant, never the run end, got "
            f"{stored['lastMatchRunAt']!r} from a run that read "
            f"{harness.clock.instants!r}"
        )

    async def test_a_face_created_during_the_query_is_scored_by_the_next_run(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The gap case: a face written mid-query must survive the watermark move.

        The first run starts at ``ARM_INSTANT`` and stores that instant, never its
        own end, as the watermark. A face written five seconds later is therefore
        above it. The sweep then advances the profile watermark to a minute past the
        first run's start *before* it enqueues the next run (Q2b), which puts the
        face below the stored watermark. Only the configured lookback brings the
        next run's bound back under the face: a run that searched from the watermark
        itself, or from a watermark it moved to its own end, scores nothing here.

        Args:
            worker_environment: The validated worker environment.

        """
        first_watermark = ARM_INSTANT - timedelta(hours=2)
        first = match_harness(
            environ=worker_environment,
            kind=QueueKind.match_incremental,
            watermark=first_watermark,
        )
        created_during_the_query = ARM_INSTANT + timedelta(seconds=5)

        first_outcome = await _run(first)

        assert first_outcome.run_started_at == ARM_INSTANT
        stored_watermark = first.stored_profile()["lastMatchRunAt"]
        assert isinstance(stored_watermark, datetime), (
            "the first run must store the run start instant as a datetime, got "
            f"{stored_watermark!r}"
        )
        assert stored_watermark == ARM_INSTANT
        assert stored_watermark < created_during_the_query, (
            "the watermark the first run stored must sit below the face it could "
            f"not see yet, got {stored_watermark!r} for a face at "
            f"{created_during_the_query!r}"
        )

        advanced = ARM_INSTANT + timedelta(minutes=1)
        assert created_during_the_query < advanced, (
            "this row is only meaningful when the sweep has advanced the watermark "
            f"past the face: face {created_during_the_query!r}, watermark {advanced!r}"
        )
        second = match_harness(
            environ=worker_environment,
            kind=QueueKind.match_incremental,
            watermark=advanced,
            start=ARM_INSTANT + timedelta(minutes=2),
        )

        second_outcome = await _run(second)

        assert second_outcome.run_started_at == ARM_INSTANT + timedelta(minutes=2), (
            "the second run starts two minutes after the first, got "
            f"{second_outcome.run_started_at!r}"
        )
        assert second_outcome.lower_bound < created_during_the_query, (
            "a face created during the first query must still be above the next "
            f"run's bound, got bound {second_outcome.lower_bound!r} for a face at "
            f"{created_during_the_query!r} while the watermark had advanced to "
            f"{advanced!r}: the configured lookback is what covers the gap"
        )


class TestTheMatchUpsertIsIdempotent:
    """U5 — the key, the inserted field set and the pointer guard."""

    async def test_the_upsert_keys_on_profile_image_and_face_index(
        self, worker_environment: dict[str, str]
    ) -> None:
        """One bulk write, keyed on the documented unique triple.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        await upsert_matches(
            harness.wiring.face_matches,
            [_match_row(), _match_row(face_index=1)],
        )

        collection = harness.store.get_collection(FACE_MATCHES)
        assert collection.bulk_calls == 1, (
            f"a run writes one bulk, got {collection.bulk_calls} calls"
        )
        keys = [dict(record.filter) for record in collection.writes]
        assert [record.collection for record in collection.writes] == [FACE_MATCHES, FACE_MATCHES]
        assert keys == [
            {
                "tenantId": TENANT_ID,
                "eventId": ObjectId(EVENT_ID),
                "profileId": ObjectId(PROFILE_ID),
                "imageId": ObjectId(ITEM_IMAGE_ID),
                "faceIndex": 0,
            },
            {
                "tenantId": TENANT_ID,
                "eventId": ObjectId(EVENT_ID),
                "profileId": ObjectId(PROFILE_ID),
                "imageId": ObjectId(ITEM_IMAGE_ID),
                "faceIndex": 1,
            },
        ], (
            "the upsert keys on {profileId, imageId, faceIndex}, scoped to the tenant and "
            f"the event; got {keys}"
        )

    async def test_the_insert_sets_the_documented_field_set(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The whole row is set on insert, and no operator rewrites a live one.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)

        await upsert_matches(harness.wiring.face_matches, [_match_row()])

        record = harness.store.get_collection(FACE_MATCHES).writes[0]
        assert set(record.update) == {"$setOnInsert"}, (
            "a match is set on insert only, so a re-run never rewrites a hidden or "
            f"seen row; got {sorted(record.update)}"
        )
        fields = record.update["$setOnInsert"]
        assert isinstance(fields, Mapping)
        assert set(fields) >= INSERT_FIELDS, (
            f"the insert must set {sorted(INSERT_FIELDS)}, missing "
            f"{sorted(INSERT_FIELDS - set(fields))}"
        )
        assert set(fields) <= DOCUMENT_FIELDS, (
            "the insert wrote fields outside the schema's document: "
            f"{sorted(set(fields) - DOCUMENT_FIELDS)}"
        )

    async def test_the_insert_carries_the_documented_values(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Every reference is the run's own tenant, event, profile, selfie and image.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)
        row = _match_row()

        await upsert_matches(harness.wiring.face_matches, [row])

        stored = harness.stored_matches()[0]
        assert stored["tenantId"] == TENANT_ID
        assert stored["eventId"] == ObjectId(EVENT_ID)
        assert stored["profileId"] == ObjectId(PROFILE_ID)
        assert stored["selfieId"] == ObjectId(SELFIE_ID)
        assert stored["imageId"] == ObjectId(ITEM_IMAGE_ID)
        assert stored["faceIndex"] == 0
        assert stored["spaceKey"] == SPACE_KEY
        assert stored["modelKey"] == "arcface_r100_512"
        assert stored["subject"] == row.subject.model_dump(by_alias=True), (
            "the stored subject must be the selfie's subject in the schema's wire spelling"
        )
        assert stored["createdAt"] == row.created_at

    @pytest.mark.parametrize(
        ("cosine", "confidence"),
        [(0.8, "strong"), (0.5, "normal")],
        ids=["at-or-above-strong", "below-strong"],
    )
    async def test_the_writer_stores_the_bucket_the_row_carries(
        self, worker_environment: dict[str, str], cosine: float, confidence: str
    ) -> None:
        """The writer writes the row's own bucket; the run owns the decision.

        The registry-driven decision itself is pinned on the run path by
        ``test_the_run_writes_the_bucket_the_registry_strong_threshold_implies``.

        Args:
            worker_environment: The validated worker environment.
            cosine: The recovered cosine the row carries.
            confidence: The bucket the row carries.

        """
        harness = match_harness(environ=worker_environment)

        await upsert_matches(harness.wiring.face_matches, [_match_row(cosine=cosine)])

        assert harness.stored_matches()[0]["confidence"] == confidence

    async def test_the_run_writes_the_bucket_the_registry_strong_threshold_implies(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A run that wrote one bucket for every row must fail here.

        The strong-match cut is the registry row's, so a cosine above it is
        ``strong`` and one below it is ``normal`` — in the same run, from the same
        writer.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            model_overrides={
                "thresholds": build_thresholds(match=THRESHOLD, strong_match=0.75, review_floor=0.3)
            },
            decisions=(
                decision_row(face_index=0, cosine=0.7),
                decision_row(face_index=1, cosine=0.9),
            ),
        )

        await _run(harness)

        buckets = {row["faceIndex"]: row["confidence"] for row in harness.stored_matches()}
        assert buckets == {0: "normal", 1: "strong"}, (
            "the bucket must follow the registry's strongMatch of 0.75 for each row: "
            f"0.7 is normal and 0.9 is strong; got {buckets}"
        )

    async def test_a_rerun_with_the_same_rows_inserts_nothing(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The unique key makes the second write a no-op, row for row.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)
        rows = [_match_row(), _match_row(face_index=1)]

        first = await upsert_matches(harness.wiring.face_matches, rows)
        second = await upsert_matches(harness.wiring.face_matches, rows)

        assert (first, second) == (2, 0), (
            f"the first write inserts both rows and the re-run none, got ({first}, {second})"
        )
        assert len(harness.stored_matches()) == 2, "a re-run must not duplicate a row"

    async def test_the_projected_match_count_advances_only_by_the_new_rows(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A decision that already has a row is not counted again.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            kind=QueueKind.match_incremental,
            watermark=ARM_INSTANT - timedelta(hours=1),
            match_count=5,
            decisions=(decision_row(face_index=0), decision_row(face_index=1)),
        )
        harness.store.seed(
            FACE_MATCHES,
            {
                "_id": ObjectId("64b7f0c2a1d3e4f5a6b7c8ff"),
                "tenantId": TENANT_ID,
                "eventId": ObjectId(EVENT_ID),
                "profileId": ObjectId(PROFILE_ID),
                "imageId": ObjectId(ITEM_IMAGE_ID),
                "faceIndex": 0,
                "selfieId": ObjectId(SELFIE_ID),
                "similarity": 0.7,
                "confidence": "strong",
                "spaceKey": SPACE_KEY,
                "modelKey": "arcface_r100_512",
                "createdAt": ARM_INSTANT,
            },
        )

        outcome = await _run(harness)

        assert outcome.inserted == 1, (
            f"one of the two decisions is already stored, so one row is new; got {outcome.inserted}"
        )
        assert harness.stored_profile()["matchCount"] == 6, (
            "the count advances by the inserted rows only, got "
            f"{harness.stored_profile()['matchCount']!r}"
        )

    async def test_a_superseded_selfie_writes_nothing(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A run whose selfie is no longer the active one must not move the profile.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            selfie_state="superseded",
            decisions=(decision_row(),),
        )

        outcome = await _run(harness)

        assert outcome.skipped is True, "a superseded selfie is a skipped run"
        assert harness.face_collection.aggregates == [], "a skipped run must not search"
        assert harness.stored_matches() == (), "a skipped run must write no match"
        assert harness.stored_profile()["lastMatchRunAt"] is None, (
            "a skipped run must not move the watermark"
        )

    async def test_an_inactive_selfie_writes_nothing(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An inactive selfie is refused exactly like a superseded one.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment, selfie_state="inactive", decisions=(decision_row(),)
        )

        outcome = await _run(harness)

        assert outcome.skipped is True
        assert harness.stored_matches() == ()

    async def test_the_incremental_arm_writes_the_pointer_guarded_projection(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Q2a: the worker owns this projection, guarded on the active selfie.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            kind=QueueKind.match_incremental,
            watermark=ARM_INSTANT - timedelta(hours=1),
            decisions=(decision_row(),),
        )

        await _run(harness)

        updates = [
            record
            for record in harness.store.get_collection(ATTENDEE_EVENT_PROFILES).writes
            if record.collection == ATTENDEE_EVENT_PROFILES
        ]
        assert len(updates) == 1, f"one guarded projection write, got {len(updates)}"
        record = updates[0]
        assert record.filter == {
            "tenantId": TENANT_ID,
            "_id": ObjectId(PROFILE_ID),
            "eventId": ObjectId(EVENT_ID),
            "activeSelfieId": ObjectId(SELFIE_ID),
            "status": {"$ne": "withdrawn"},
        }, (
            "the projection must be pointer-guarded on the selfie it was computed from "
            "and refuse a withdrawn profile, "
            f"got {dict(record.filter)!r}"
        )
        fields = record.update["$set"]
        assert isinstance(fields, Mapping)
        assert set(fields) == {"status", "matchCount", "lastMatchRunAt", "updatedAt"}, (
            f"the projection writes four fields, got {sorted(fields)}"
        )
        assert fields["lastMatchRunAt"] == ARM_INSTANT
        assert fields["matchCount"] == 1

    async def test_the_selfie_arm_writes_no_profile_projection(
        self, worker_environment: dict[str, str]
    ) -> None:
        """§1.2 allows the profile write in the ``match_incremental`` arm only.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))

        await _run(harness)

        profile_writes = [
            record
            for record in harness.store.get_collection(ATTENDEE_EVENT_PROFILES).writes
            if record.collection == ATTENDEE_EVENT_PROFILES
        ]
        assert profile_writes == [], (
            "the selfie arm's profile projection belongs to the report route, not the worker"
        )
        assert len(harness.stored_matches()) == 1, "the matches are still written"
        assert harness.stored_profile()["matchCount"] == 0


class TestTheStoredSimilarityIsTheRecoveredCosine:
    """U6 — the row stores the cosine, not the normalised score."""

    async def test_the_stored_similarity_is_the_row_cosine(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The run writes the decision's cosine, unchanged.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            decisions=(decision_row(cosine=RECOVERED_COSINE),),
        )

        await _run(harness)

        stored = harness.stored_matches()[0]["similarity"]
        assert stored == pytest.approx(RECOVERED_COSINE), (
            f"the stored similarity must be the recovered cosine, got {stored!r}"
        )
        assert stored != pytest.approx(RAW_SCORE), (
            "the stored similarity must not be the normalised score the search returned: "
            f"got {stored!r}"
        )
        assert stored != pytest.approx((1.0 + RECOVERED_COSINE) / 2), (
            "the stored similarity must not be re-normalised on the way out"
        )

    @pytest.mark.parametrize(
        ("score", "cosine"),
        [(0.5, 0.0), (0.75, 0.5), (1.0, 1.0)],
        ids=["orthogonal", "half", "identical"],
    )
    async def test_the_boundary_arithmetic_maps_the_score_to_the_cosine(
        self,
        worker_environment: dict[str, str],
        score: float,
        cosine: float,
    ) -> None:
        """The boundaries of the score range are the boundaries of the cosine range.

        Args:
            worker_environment: The validated worker environment.
            score: A normalised vector-search score.
            cosine: The cosine that score denotes.

        """
        harness = match_harness(
            environ=worker_environment,
            decisions=(decision_row(cosine=cosine),),
        )

        await _run(harness)

        recovered = 2 * score - 1
        assert harness.stored_matches()[0]["similarity"] == pytest.approx(cosine)
        assert recovered == pytest.approx(cosine), (
            f"the pipeline's 2s - 1 must map {score!r} to {cosine!r}, got {recovered!r}"
        )


class TestASearchFailureIsClassified:
    """U8 — a missing index or an Atlas error is ``vector_search_failed``, retryable."""

    @pytest.mark.parametrize(
        "failure",
        [
            OperationFailure("$vectorSearch index not found with name: imageFaces_vec_arcface"),
            OperationFailure("$vectorSearch stage is only allowed on MongoDB Atlas"),
            ServerSelectionTimeoutError("no primary available"),
        ],
        ids=["missing-index", "atlas-only", "unreachable"],
    )
    async def test_a_search_failure_escapes_as_the_classified_code(
        self, worker_environment: dict[str, str], failure: BaseException
    ) -> None:
        """The escaped verdict is the search's own code, never ``internal_error``.

        Args:
            worker_environment: The validated worker environment.
            failure: The driver failure the search raises on every attempt.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))
        harness.face_collection.fail_aggregate(failure)

        with pytest.raises(ClassifiedError) as caught:
            await _run(harness)

        escaped = caught.value
        assert escaped.code is ErrorCode.vector_search_failed, (
            f"a search failure must carry vector_search_failed, got {escaped.code!r}"
        )
        assert escaped.retryable is True, "a search failure is retryable (contract §10.3.3)"
        assert len(harness.face_collection.aggregates) == MAX_ATTEMPTS, (
            f"the search spends the live cap of {MAX_ATTEMPTS}, got "
            f"{len(harness.face_collection.aggregates)}"
        )
        assert harness.clock.sleeps == [0.25, 0.5], (
            f"the backoff must be the configured exponential sequence, got {harness.clock.sleeps}"
        )
        scheduled = records_for(harness.sink, SCHEDULED_EVENT)
        assert len(scheduled) == MAX_ATTEMPTS - 1, f"one debug line per retry, got {len(scheduled)}"
        assert {record.level for record in scheduled} == {"debug"}

    async def test_the_failure_logs_one_error_with_the_code_and_the_index(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The operator sees the code and the index, and no unmapped-exception line.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)
        harness.face_collection.fail_aggregate(OperationFailure("index not found"))

        with pytest.raises(ClassifiedError):
            await _run(harness)

        failures = records_for(harness.sink, FAILED_EVENT)
        assert len(failures) == 1, f"exactly one failure line is required, got {len(failures)}"
        record = failures[0]
        assert record.level == "error"
        fields = record.model_dump()
        assert fields["code"] == ErrorCode.vector_search_failed.value
        assert fields["indexName"] == VECTOR_INDEX_NAME, (
            f"the error line must name the index it searched, got {fields.get('indexName')!r}"
        )
        assert records_for(harness.sink, UNMAPPED_EVENT) == [], (
            "a classified failure must not also be reported as an unmapped exception"
        )


class TestTheThresholdsComeFromTheRegistry:
    """U9 — a threshold is a data change, never a rebuild or a literal."""

    @pytest.mark.parametrize(
        ("match_threshold", "min_det_score"),
        [(THRESHOLD, MIN_DET_SCORE), (0.62, 0.71)],
        ids=["the-fixture-row", "a-promoted-row"],
    )
    def test_the_match_stage_carries_the_registry_row_s_numbers(
        self,
        worker_environment: dict[str, str],
        match_threshold: float,
        min_det_score: float,
    ) -> None:
        """Both cuts are read from the row and the singleton, number for number.

        Args:
            worker_environment: The validated worker environment.
            match_threshold: The registry row's ``thresholds.match``.
            min_det_score: The platform singleton's ``minDetScore``.

        """
        harness = match_harness(
            environ=worker_environment,
            model_overrides={
                "thresholds": build_thresholds(
                    match=match_threshold, strong_match=STRONG_MATCH, review_floor=0.3
                )
            },
            platform_overrides={
                "face": build_face_settings(
                    active_space_key=SPACE_KEY,
                    match_limit=MATCH_LIMIT,
                    min_det_score=min_det_score,
                    exact_search=False,
                )
            },
        )

        pipeline = _built(harness)

        assert pipeline[3]["$match"] == {
            "cosine": {"$gte": match_threshold},
            "detScore": {"$gte": min_det_score},
        }, f"the match stage must carry the configured cuts, got {pipeline[3]['$match']!r}"

    def test_the_builder_hard_codes_no_threshold(self, repo_root: Path) -> None:
        """A float literal equal to a probed threshold fails this guard by name.

        Args:
            repo_root: The checkout that holds ``src/``.

        """
        source = (repo_root / "src/openpic_worker/pipeline/match.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        literals = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, float)
        }

        hard_coded = sorted(literals & set(PROBED_THRESHOLDS))
        assert hard_coded == [], (
            "no threshold or detector floor may be a literal in the aggregation builder, "
            f"found {hard_coded} in src/openpic_worker/pipeline/match.py"
        )


class TestTheRunNeverLogsBiometrics:
    """U10 — no similarity and no candidate count above ``debug``, no vector anywhere."""

    async def test_no_similarity_or_candidate_count_reaches_an_info_line(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Only the required counts and the duration may cross into ``info``.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            decisions=(
                decision_row(cosine=RECOVERED_COSINE),
                decision_row(image_id=SECOND_IMAGE_ID, face_index=1, cosine=RECOVERED_COSINE),
            ),
        )

        await _run(harness)

        loud = [record for record in harness.sink.records if record.level != "debug"]
        rendered = " ".join(record.model_dump_json() for record in loud)
        assert str(RECOVERED_COSINE) not in rendered, (
            f"a similarity value reached a line above debug: {rendered}"
        )
        assert "candidate" not in rendered.lower(), (
            f"the candidate count belongs at debug: {rendered}"
        )

    async def test_the_candidate_count_and_the_threshold_are_logged_at_debug(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The operator can still see why a run returned nothing, at ``debug``.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))

        await _run(harness)

        debugged = [record for record in harness.sink.records if record.level == "debug"]
        fields = [record.model_dump() for record in debugged]
        assert any("threshold" in entry for entry in fields), (
            "the threshold must be logged at debug so a silent run is diagnosable"
        )
        assert any("candidates" in entry or "candidateCount" in entry for entry in fields), (
            "the candidate count must be logged at debug"
        )

    async def test_the_query_vector_never_reaches_a_line(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An embedding is biometric data, whatever the level (conventions §6.5).

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))

        await _run(harness)

        rendered = logged_text(harness.sink)
        assert str(harness.query_vector) not in rendered, "a log line rendered the query vector"

    async def test_the_done_line_carries_the_count_and_the_duration(
        self, worker_environment: dict[str, str]
    ) -> None:
        """One ``info`` line per run, carrying the stored count and the duration.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))

        await _run(harness)

        done = records_for(harness.sink, DONE_EVENT)
        assert len(done) == 1, f"one info line per run is required, got {len(done)}"
        record = done[0]
        assert record.level == "info"
        assert record.duration_ms is not None, "the done line must carry durationMs"
        assert record.model_dump()["matchCount"] == 1, (
            "the done line must carry the match count, got "
            f"{record.model_dump().get('matchCount')!r}"
        )

    async def test_the_outcome_never_carries_a_similarity(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The similarity is written to the row and never handed back.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))

        outcome = await _run(harness)

        assert set(MatchOutcome.__dataclass_fields__) == {
            "matched",
            "inserted",
            "skipped",
            "lower_bound",
            "run_started_at",
        }, (
            "the outcome carries counts and instants only, so no similarity can leak "
            f"to a caller; got {sorted(MatchOutcome.__dataclass_fields__)}"
        )
        scalars = {
            name: value
            for name, value in vars(outcome).items()
            if isinstance(value, float) and not isinstance(value, bool)
        }
        assert scalars == {}, (
            f"the similarity lives in the stored row, never in an outcome scalar; got {scalars}"
        )
        assert not isinstance(outcome.matched, float)


class TestTheStageRefusesUnvalidatedConfiguration:
    """U11 — a row or an embedding the stage cannot search with is refused first."""

    @pytest.mark.parametrize(
        ("label", "model_overrides", "query_vector"),
        [
            ("missing-index-name", {"vector_index_name": ""}, None),
            (
                "dimension-mismatch",
                None,
                encode_embedding(tuple(0.5 for _ in range(256)), dimensions=256),
            ),
        ],
        ids=["missing-index-name", "dimension-mismatch"],
    )
    async def test_a_stage_it_cannot_build_is_refused_before_the_query(
        self,
        worker_environment: dict[str, str],
        label: str,
        model_overrides: Mapping[str, object] | None,
        query_vector: Binary | None,
    ) -> None:
        """Nothing may be sent to the database when the configuration is unusable.

        Args:
            worker_environment: The validated worker environment.
            label: The property this row pins.
            model_overrides: Fields to replace on the registry row.
            query_vector: A vector of the wrong width, when that is the defect.

        """
        harness = match_harness(
            environ=worker_environment,
            model_overrides=model_overrides,
            query_vector=query_vector,
        )

        with pytest.raises(MatchConfigError) as caught:
            await _run(harness)

        assert str(caught.value), f"{label}: the refusal must carry a reason"
        assert harness.face_collection.aggregates == [], (
            f"{label}: no aggregation may be issued before the check"
        )


class TestTheRetryBudget:
    """The orchestrator's retry decision: per-operation, live, terminal, cancellable."""

    async def test_a_retried_upsert_does_not_repeat_the_search(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The budget wraps each Mongo operation, not the whole run.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=(decision_row(),))
        matches = harness.store.get_collection(FACE_MATCHES)
        matches.fail_bulk(OperationFailure("transient bulk failure"), None)

        outcome = await _run(harness)

        assert len(harness.face_collection.aggregates) == 1, (
            "a retried upsert must not repeat the search, got "
            f"{len(harness.face_collection.aggregates)} aggregations"
        )
        assert matches.bulk_calls == 2, f"the upsert is attempted twice, got {matches.bulk_calls}"
        assert outcome.inserted == 1
        assert harness.clock.sleeps == [0.25]

    async def test_a_malformed_answer_is_terminal(self, worker_environment: dict[str, str]) -> None:
        """A drift in the search's answer is attempted once, with no delay.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            decisions=({"imageId": ObjectId(ITEM_IMAGE_ID), "faceIndex": 0},),
        )

        with pytest.raises(ClassifiedError) as caught:
            await _run(harness)

        escaped = caught.value
        assert escaped.retryable is False, "a malformed answer is terminal"
        assert escaped.code is ErrorCode.internal_error
        assert len(harness.face_collection.aggregates) == 1, "a terminal failure is attempted once"
        assert harness.clock.sleeps == [], "a terminal failure schedules no delay"
        assert records_for(harness.sink, SCHEDULED_EVENT) == []

    async def test_the_attempt_cap_is_read_live(self, worker_environment: dict[str, str]) -> None:
        """A changed ``maxAttempts`` applies to the next run, not the one in flight.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)
        harness.face_collection.fail_aggregate(OperationFailure("index not found"))

        harness.set_max_attempts(2)
        with pytest.raises(ClassifiedError):
            await _run(harness)
        assert len(harness.face_collection.aggregates) == 2

        harness.set_max_attempts(4)
        with pytest.raises(ClassifiedError):
            await _run(harness)
        assert len(harness.face_collection.aggregates) == 6, (
            "the second run must spend the new cap of 4, got "
            f"{len(harness.face_collection.aggregates) - 2}"
        )

    async def test_cancellation_propagates_on_the_first_attempt(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A cancelled search is neither classified nor retried.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment)
        harness.face_collection.fail_aggregate(asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await _run(harness)

        assert len(harness.face_collection.aggregates) == 1
        assert harness.clock.sleeps == []


class TestTheAtlasLaneNeverRunsOnAPullRequest:
    """I3 — the Atlas lane is opt-in by one variable no workflow sets."""

    def test_the_atlas_lane_is_gated_on_a_dedicated_variable(self, repo_root: Path) -> None:
        """The lane must skip unless the variable is set, and CI must never set it.

        Args:
            repo_root: The checkout that holds the tests and the workflows.

        """
        lane = (repo_root / "tests/integration/test_match_upsert.py").read_text(encoding="utf-8")
        workflows = sorted((repo_root / ".github/workflows").glob("*.yml"))

        assert f'"{ATLAS_URI_VARIABLE}"' in lane, (
            "the Atlas lane must read its dedicated variable by name"
        )
        assert "os.environ.get(ATLAS_URI_VARIABLE) is None" in lane, (
            "the Atlas lane must skip unless its dedicated variable is configured"
        )
        assert workflows, "the workflows directory must hold the CI definitions"
        leaking = [
            workflow.name
            for workflow in workflows
            if ATLAS_URI_VARIABLE in workflow.read_text(encoding="utf-8")
        ]
        assert leaking == [], (
            f"no workflow may configure the Atlas lane, or it runs on a pull request: {leaking}"
        )
