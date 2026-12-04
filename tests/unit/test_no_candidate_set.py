"""U3 — the decision path never materialises a candidate vector in Python.

Contract: `docs/API Contract.md` §10.3.1 — "Constraint C3 is binding: the vector
search runs inside MongoDB, not in Python. The worker issues one ``$vectorSearch``
aggregation per selfie ... It receives **decisions, not candidate sets**. A worker
that loads vectors into Python to compare them is a contract violation." — and
`docs/CONVENTIONS.md` §1.3, and the schema's §17.4.

The property is behavioural, not a source scan: the store double records every
document read and every aggregation it was asked to run, so this module measures
what the run *did* to the database. The ``imageFaces`` documents seeded here carry
a 512-wide vector at ``vectors.<space>``; a run that fetched them to compare
cosines itself would leave a read behind, and one that fetched them at all could
not be distinguished from one that also compares them.

Mutation probe (the card's first red criterion): with the delivered
``pipeline/match.py`` absent the module is red for the missing module; with a
deliberately written implementation that reads the candidate documents and
compares ``numpy.dot`` in Python, ``test_the_run_reads_no_face_document`` fails on
the recorded read, and removing the mutation makes it pass. The two outputs are
recorded in the pull request body.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from bson import ObjectId
from factories import mongo as documents
from fixtures.match_run import (
    ARM_INSTANT,
    ITEM_IMAGE_ID,
    SPACE_KEY,
    MatchHarness,
    decision_row,
    match_harness,
)
from openpic_worker.pipeline.match import run_match

pytestmark = pytest.mark.unit

#: A second event image, so the answered set is not one row.
SECOND_IMAGE_ID = "64b7f0c2a1d3e4f5a6b7c8ee"

#: The width of the stored vectors.
DIMENSIONS = 512

#: A distinctive element, so a rendered vector is recognisable in a failure.
MARKER_ELEMENT = 0.3141592


def _candidate(image_id: str, *, face_index: int) -> Mapping[str, object]:
    """Return one stored ``imageFaces`` document, vector included.

    Args:
        image_id: The event image the face belongs to.
        face_index: The face's index within the image.

    Returns:
        The stored document, as the writer leaves it.

    """
    return documents.build_image_face_document(
        imageId=ObjectId(image_id),
        faceIndex=face_index,
        detScore=0.99,
        vectors={SPACE_KEY: [MARKER_ELEMENT] * DIMENSIONS},
        spaceKeys=[SPACE_KEY],
        createdAt=ARM_INSTANT,
    )


async def _run(harness: MatchHarness) -> object:
    """Run one match and answer its outcome.

    Args:
        harness: The run under test.

    Returns:
        The run's outcome.

    """
    return await run_match(
        harness.envelope,
        profile=harness.profile,
        selfie=harness.selfie,
        query_vector=harness.query_vector,
        wiring=harness.wiring,
    )


def _decisions(count: int) -> tuple[Mapping[str, object], ...]:
    """Return ``count`` projected rows, the first on the fixture image.

    Args:
        count: How many decisions the search answers.

    Returns:
        The answered rows.

    """
    rows: list[Mapping[str, object]] = []
    for index in range(count):
        image_id = ITEM_IMAGE_ID if index == 0 else SECOND_IMAGE_ID
        rows.append(decision_row(image_id=image_id, face_index=index, cosine=0.8 - index / 100))
    return tuple(rows)


class TestTheDecisionPathHoldsNoCandidateSet:
    """U3 — no face document is read, and only projected rows are consumed."""

    async def test_the_run_reads_no_face_document(self, worker_environment: dict[str, str]) -> None:
        """The search is the only access to ``imageFaces``.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(
            environ=worker_environment,
            decisions=_decisions(2),
            seeded_faces=(
                _candidate(ITEM_IMAGE_ID, face_index=0),
                _candidate(SECOND_IMAGE_ID, face_index=1),
            ),
        )

        await _run(harness)

        collection = harness.face_collection
        assert collection.reads == [], (
            "the match run loaded imageFaces documents into Python, which is the "
            f"contract violation C3 forbids; recorded reads: {collection.reads}"
        )
        assert len(collection.aggregates) == 1, (
            f"exactly one aggregation per run is required, got {len(collection.aggregates)}"
        )

    async def test_the_run_consumes_the_projected_rows_and_nothing_else(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Every stored match matches one answered decision, key for key.

        Args:
            worker_environment: The validated worker environment.

        """
        decisions = _decisions(2)
        harness = match_harness(environ=worker_environment, decisions=decisions)

        await _run(harness)

        stored = harness.stored_matches()
        assert len(stored) == len(decisions), (
            f"one stored match per decision is required, got {len(stored)}"
        )
        keys = {(row["imageId"], row["faceIndex"], row["similarity"]) for row in stored}
        expected = {(row["imageId"], row["faceIndex"], row["cosine"]) for row in decisions}
        assert keys == expected, (
            "the run must store exactly the decision rows the pipeline projected; "
            f"stored {sorted(keys)}, answered {sorted(expected)}"
        )

    async def test_the_aggregation_fetches_no_second_document_stage(
        self, worker_environment: dict[str, str]
    ) -> None:
        """No lookup, unwind or facet exists, because nothing is joined in Python.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=_decisions(1))

        await _run(harness)

        stages = [next(iter(stage)) for stage in harness.pipeline]
        forbidden = sorted({stage for stage in stages if stage in {"$lookup", "$unwind", "$facet"}})
        assert forbidden == [], (
            f"the decision pipeline must not fetch a second document: found {forbidden} in {stages}"
        )
        assert stages[0] == "$vectorSearch", (
            f"one vector-search stage must open the pipeline, got {stages}"
        )


class TestTheQueryNeverCarriesTheStoredVectors:
    """U3 — the vector path is named for the index, never selected for Python."""

    async def test_the_projection_never_names_a_vector_path(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The projection is the four decision fields, with no ``vectors.`` path.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = match_harness(environ=worker_environment, decisions=_decisions(1))

        await _run(harness)

        projection = harness.pipeline[4]["$project"]
        assert isinstance(projection, Mapping)
        assert not [key for key in projection if str(key).startswith("vectors.")], (
            f"the projection selected a stored vector: {dict(projection)!r}"
        )
