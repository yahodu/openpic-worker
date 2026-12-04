"""U2, U3, U4, U6, U8 — what the arm writes, where, once and idempotently.

Contract: `docs/API Contract.md` §10.3.1 ("All result writes are upserts on unique
keys: ``{imageId, faceIndex}`` for ``imageFaces`` ... Re-processing a claimed-twice
item is therefore harmless"), the schema's §16.3 (``faceCount``), §17.3
(``imageFaces``: the geometry, the quality signals, ``vectors.<spaceKey>`` as
BinData subtype 9 and ``spaceKeys`` as the backfill driver) and §18.2 (the
``processing`` sub-document), and `docs/CONVENTIONS.md` §1.2 — the closed write
surface: ``event_images`` may be written only in ``faceCount`` and the
``processing`` lease fields, ``imageFaces`` takes full upserts on
``{imageId, faceIndex}``, and anything else is a review blocker — plus §1.3 (the
report route owns the terminal status, so the arm never writes it) and ADR-0014
(an unmeasured value is absent, never a default).

The measurements are taken off the store, never off the implementation: the
applying fake of ``fakes.mongo_store`` keeps the documents a run left and the
exact path of every update, so "the same keys are upserted", "the row count is
unchanged" and "nothing outside the closed list was touched" are three reads of
one log.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import pytest
from bson import Binary
from factories import mongo as documents
from fakes.mongo_store import touched_paths
from fixtures.event_image_arm import SPACE_KEY, ArmHarness, arm_harness
from fixtures.report_builders import answer
from openpic_worker.contracts.faces import EMBEDDING_SUBTYPE
from openpic_worker.pipeline.arms.event_image import run_event_image_item

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The one collection a face row is written to (schema §17.3).
IMAGE_FACES = "imageFaces"

#: The one collection the arm's own counters live on (schema §16.3).
EVENT_IMAGES = "event_images"

#: The full field set a stored face carries (schema §17.3).
FACE_FIELDS = frozenset(
    {
        "tenantId",
        "eventId",
        "imageId",
        "assetId",
        "faceIndex",
        "bbox",
        "detScore",
        "landmarkQuality",
        "blurScore",
        "yawPitchRoll",
        "vectors",
        "spaceKeys",
        "createdAt",
        "modelKeys",
    }
)

#: The geometry's four fields (schema §17.3).
BOX_FIELDS = frozenset({"x", "y", "w", "h"})

#: The closed write surface of conventions §1.2, as the touched paths it allows.
CLOSED_SURFACE = frozenset(
    {
        (EVENT_IMAGES, "processing.status"),
        (EVENT_IMAGES, "processing.leaseExpiresAt"),
        (EVENT_IMAGES, "processing.workerId"),
        (EVENT_IMAGES, "processing.startedAt"),
        (EVENT_IMAGES, "processing.attempts"),
        (EVENT_IMAGES, "faceCount"),
        (IMAGE_FACES, "<row>"),
    }
)

#: A second embedding space, seeded to prove ``spaceKeys`` accumulates.
BACKFILL_SPACE = "arcface_r50_512"

#: The two faces the idempotency row scripts, so a doubled count is visible.
TWO_FACES = 2


async def _run(harness: ArmHarness) -> object:
    """Run the arm once over the harness's envelope and wiring.

    Args:
        harness: The item under test.

    Returns:
        The verdict the arm answered.

    """
    return await run_event_image_item(harness.envelope, wiring=harness.wiring)


def _one_face(harness: ArmHarness) -> Mapping[str, object]:
    """Return the one stored ``imageFaces`` row.

    Args:
        harness: The item under test.

    Returns:
        The stored face document.

    """
    rows = harness.faces()
    assert len(rows) == 1, f"one detected face writes one row, got {len(rows)}"
    return rows[0]


def _seeded_backfill_row(harness: ArmHarness) -> None:
    """Seed the face row a previous embedding space already produced.

    Args:
        harness: The item under test, whose stored row names the ids to reuse.

    """
    item = harness.stored_item()
    harness.store.seed(
        IMAGE_FACES,
        documents.build_image_face_document(
            _id=item["_id"],
            tenantId=str(item["tenantId"]),
            eventId=item["eventId"],
            imageId=item["_id"],
            assetId=item["assetId"],
            faceIndex=0,
            spaceKeys=[BACKFILL_SPACE],
            vectors={BACKFILL_SPACE: Binary(b"\x00" * 8, subtype=EMBEDDING_SUBTYPE)},
        ),
    )


class TestTheFaceUpsert:
    """U2 — the upsert keys on ``{imageId, faceIndex}`` and writes the documented fields."""

    async def test_the_row_carries_the_full_documented_field_set(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """Every measured field of schema §17.3 is on the stored row, and nothing invented."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=1)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        row = _one_face(harness)
        assert frozenset(row) - {"_id"} == FACE_FIELDS, (
            "a stored face carries exactly the schema's fields (``_id`` is the document's "
            f"own); extra {sorted(frozenset(row) - {'_id'} - FACE_FIELDS)}, missing "
            f"{sorted(FACE_FIELDS - (frozenset(row) - {'_id'}))}"
        )
        item = harness.stored_item()
        assert row["faceIndex"] == 0
        assert str(row["tenantId"]) == str(item["tenantId"])
        assert str(row["eventId"]) == str(item["eventId"])
        assert str(row["imageId"]) == str(item["_id"])
        assert str(row["assetId"]) == str(item["assetId"])
        box = row["bbox"]
        assert isinstance(box, dict)
        assert frozenset(box) == BOX_FIELDS
        assert row["detScore"] == pytest.approx(0.95)
        assert row["landmarkQuality"] == pytest.approx(0.9)
        assert row["blurScore"] == pytest.approx(0.1)
        assert list(cast("list[float]", row["yawPitchRoll"])) == [0.0, 0.0, 0.0]
        assert row["spaceKeys"] == [SPACE_KEY]
        vectors = row["vectors"]
        assert isinstance(vectors, dict)
        assert frozenset(vectors) == {SPACE_KEY}
        vector = vectors[SPACE_KEY]
        assert isinstance(vector, Binary)
        assert vector.subtype == EMBEDDING_SUBTYPE
        model_keys = row["modelKeys"]
        assert isinstance(model_keys, dict)
        assert model_keys == {
            "detection": harness.model_set.detection_key,
            "recognition": harness.model_set.recognition_key,
        }

    async def test_the_face_keys_are_the_image_and_the_index(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The row's ``imageId`` is the claimed item and its index is the stable number."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=TWO_FACES)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        rows = harness.faces()
        assert [row["faceIndex"] for row in rows] == [0, 1]
        item = harness.stored_item()
        image_ids = {str(row["imageId"]) for row in rows}
        assert image_ids == {str(item["_id"])}, (
            "the unique key is ``{imageId, faceIndex}``, so every row names the claimed "
            f"item; got {image_ids}"
        )
        assert {str(row["assetId"]) for row in rows} == {str(item["assetId"])}

    async def test_an_unmeasured_quality_signal_is_absent(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A detector that measured nothing leaves the three keys off the row (ADR-0014)."""
        harness = arm_harness(
            spool_dir=tmp_path, environ=worker_environment, faces=1, quality=False
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        row = _one_face(harness)
        for absent in ("landmarkQuality", "blurScore", "yawPitchRoll", "attributes"):
            assert absent not in row, (
                f"{absent} was not measured, so it is absent, never a default (ADR-0014)"
            )


class TestTheSpaceList:
    """U3 — ``spaceKeys`` is added to, so a dual-space backfill is preserved."""

    async def test_a_second_space_is_added_and_neither_vector_is_dropped(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A face already embedded in another space keeps that space and gains this one."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=1)
        harness.transport.answer(answer(applied=1))
        _seeded_backfill_row(harness)

        await _run(harness)

        rows = harness.faces()
        assert len(rows) == 1, (
            "the upsert key is ``{imageId, faceIndex}``, so a backfill updates the row "
            f"instead of adding one; the store holds {len(rows)}"
        )
        row = rows[0]
        assert set(cast("list[str]", row["spaceKeys"])) == {BACKFILL_SPACE, SPACE_KEY}, (
            "``spaceKeys`` is an add-to-set, never a replacement: a dual-space backfill "
            f"must keep both; got {row['spaceKeys']}"
        )
        vectors = cast("Mapping[str, object]", row["vectors"])
        assert set(vectors) == {BACKFILL_SPACE, SPACE_KEY}, (
            f"both vectors survive the write; got {sorted(vectors)}"
        )


class TestTheRerun:
    """U4 — a re-delivery upserts the same keys and doubles nothing."""

    async def test_a_second_delivery_changes_no_row_count_and_no_face_count(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The same two faces are upserted twice and the store still holds two rows."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=TWO_FACES)
        harness.transport.answer(answer(applied=1))
        harness.transport.answer(answer(applied=1))

        await _run(harness)
        first_ids = sorted(str(row["_id"]) for row in harness.faces())
        first_count = harness.stored_item()["faceCount"]
        harness.requeue()
        await _run(harness)

        rows = harness.faces()
        assert len(rows) == TWO_FACES, (
            "a re-processed photo must not duplicate its faces: the same "
            f"{{imageId, faceIndex}} keys are upserted; the store holds {len(rows)} rows"
        )
        assert sorted(str(row["_id"]) for row in rows) == first_ids, (
            "the same keys keep the same documents, so the second run changed no identity"
        )
        assert harness.stored_item()["faceCount"] == TWO_FACES, (
            "the face count is set to the measured number, never doubled; got "
            f"{harness.stored_item()['faceCount']!r} after two runs"
        )
        assert first_count == TWO_FACES
        assert [row["spaceKeys"] for row in rows] == [[SPACE_KEY], [SPACE_KEY]], (
            "a second delivery must not append the same space twice (``$addToSet``)"
        )


class TestTheFaceCount:
    """U6 — the worker writes the count exactly once, and reports what it stored."""

    async def test_the_count_is_written_once_and_reported_as_stored(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """One ``faceCount`` write per item, and the wire value equals the stored value."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=TWO_FACES)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        writes = [
            record
            for record in harness.store.writes
            if record.collection == EVENT_IMAGES
            and "faceCount" in dict(record.update.get("$set") or {})
        ]
        assert len(writes) == 1, (
            f"the worker owns ``faceCount`` and writes it once per item; got {len(writes)}"
        )
        stored = harness.stored_item()["faceCount"]
        assert stored == TWO_FACES
        requests = harness.transport.requests
        assert len(requests) == 1
        body = json.loads(requests[0].content)
        assert body["items"][0]["faceCount"] == stored, (
            "the reported value is the stored value, so the gallery and the organizer's "
            f"diagnostic can never disagree; reported {body['items'][0]['faceCount']}, "
            f"stored {stored}"
        )


class TestTheClosedWriteSurface:
    """U8 — the touched paths are exactly the closed list of conventions §1.2."""

    async def test_only_the_processing_subdocument_and_the_count_are_written(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """One full run touches the lease fields, ``faceCount`` and one face upsert."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=1)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        touched = touched_paths(harness.store)
        extra = sorted(touched - CLOSED_SURFACE)
        missing = sorted(CLOSED_SURFACE - touched)
        assert touched == CLOSED_SURFACE, (
            "the worker's write surface is closed (conventions §1.2): anything else is a "
            f"review blocker; touched outside the list: {extra}, missing: {missing}"
        )
        collections = {record.collection for record in harness.store.writes}
        assert collections == {EVENT_IMAGES, IMAGE_FACES}, (
            f"the arm writes two collections and no others; it touched {sorted(collections)}"
        )

    async def test_the_arm_never_writes_the_terminal_status(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The report route owns ``processing.status`` after the claim; the arm must not."""
        harness = arm_harness(spool_dir=tmp_path, environ=worker_environment, faces=1)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        after_claim = harness.store.writes[1:]
        written_status = [
            record
            for record in after_claim
            if "processing.status" in dict(record.update.get("$set") or {})
        ]
        assert written_status == [], (
            "the terminal status is the report route's (conventions §1.3); the arm wrote "
            f"it {len(written_status)} more time(s) after the claim"
        )
        processing = harness.stored_item()["processing"]
        assert isinstance(processing, dict)
        assert processing["status"] == "processing", (
            "the row stays ``processing`` until the server applies the report; got "
            f"{processing['status']!r}"
        )
