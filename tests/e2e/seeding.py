"""The journey's seed: the documents, the bytes and the three queue pointers.

Contract: `docs/API Contract.md` §10.4 (the message is a pointer, and the two queue
keys are ``q:selfie`` and ``q:image``), §10.3.1 (the worker reads the durable row,
never the message) and the schema's §15.3, §16.1, §16.3, §16.4, §17.2, §17.3 and
§20.4, which are the documents the stubbed control plane would have written before
it enqueued the work.

The seed is the only place the journey spells a document, and it spells every one
through a ``tests/factories`` builder, so a seeded row cannot drift from the schema
the worker validates. What it adds beside the builders is the part a factory cannot
know: this run's tenant and event, the content hash that fixes each object key, the
stored float32 vector a selfie must already carry, and the deterministic ids every
assertion reaches for.

Nothing here writes a terminal state: the rows are seeded exactly as the control
plane leaves them — ``processing.status: queued`` with no lease — because the
terminal state is the thing the journey measures.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from struct import pack
from typing import TYPE_CHECKING, Protocol, cast

import httpx
from bson import Binary, ObjectId
from factories import build_queue_envelope
from factories import mongo as documents
from factories.images import solid_png
from openpic_worker.adapters.storage.keys import build_object_key
from openpic_worker.contracts.envelope import (
    QueueEnvelope,
    QueueKind,
    default_priority_for,
    queue_key_for,
)
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    EVENT_IMAGES,
    FACE_MODELS,
    IMAGE_FACES,
    MEDIA_ASSETS,
    PLATFORM_SETTINGS,
    SELFIES,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fixtures.services import Identities
    from pymongo.database import Database


class ObjectStore(Protocol):
    """The two S3 operations the journey needs: upload an original, list a bucket.

    The keyword names are botocore's (``Bucket``, ``Key``, ``Body``), which is why the
    protocol takes ``**kwargs``: the seed calls the real client with its own spelling.
    """

    def put_object(self, **kwargs: object) -> object:
        """Store one object and answer the store's response.

        Args:
            **kwargs: The client's keywords: ``Bucket``, ``Key`` and ``Body``.

        Returns:
            The store's own response, which the seed ignores.

        """
        ...

    def list_objects_v2(self, **kwargs: object) -> Mapping[str, object]:
        """List one bucket's objects.

        Args:
            **kwargs: The client's keywords, of which ``Bucket`` is the one used.

        Returns:
            The store's answer, whose ``Contents`` carries one entry per object.

        """
        ...


__all__ = [
    "ASSET_KIND_EVENT_IMAGE",
    "ASSET_KIND_SELFIE",
    "VECTOR_DIMENSIONS",
    "FaceRow",
    "QueueShim",
    "SeedIds",
    "SeededJourney",
    "seed_journey",
]

#: The embedding space the seeded registry serves (the schema's recognition space).
SPACE_KEY = "arcface_r100_512"

#: The width the recognition model fixes, and the width of every seeded vector.
VECTOR_DIMENSIONS = 512

#: The two asset kinds the schema names (schema §16.1).
ASSET_KIND_EVENT_IMAGE = "event_image"
ASSET_KIND_SELFIE = "selfie"

#: The instant every seeded document is dated from; fixed, so a run replays.
SEED_INSTANT = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

#: The watermark the profile carries, and the offset its candidate face is newer by.
WATERMARK = SEED_INSTANT
CANDIDATE_OFFSET = timedelta(hours=1)

#: The lease the stub's heartbeat answer grants, in minutes (contract §5.1.1).
LEASE_MINUTES = 10
#: The attempt ceiling the stub's heartbeat answer grants.
MAX_ATTEMPTS = 5

#: The four swappable roles a complete model set needs (schema §17.2).
_ROLE_MODEL_KEYS: tuple[tuple[str, str], ...] = (
    ("detection", "antelopev2"),
    ("landmark2d", "landmark_2d_106"),
    ("attribute", "genderage"),
    ("recognition", "arcface_r100_512"),
)

#: The payload every seeded original holds: a mid-grey PNG the guards admit and the
#: fake engine finds one face in.
PAYLOAD_SIDE = 128
PAYLOAD_COLOUR = (128, 128, 128)


@dataclass(frozen=True)
class QueueShim:
    """The Upstash-compatible REST shim the seed pushes through (contract §10.4)."""

    url: str
    token: str

    def command(self, arguments: Sequence[str]) -> object:
        """Send one Redis command and return its decoded body.

        Args:
            arguments: The command as the shim's JSON array body.

        Returns:
            The decoded answer.

        """
        response = httpx.post(
            self.url,
            headers={"authorization": f"Bearer {self.token}"},
            json=list(arguments),
            timeout=10.0,
        )
        response.raise_for_status()
        return response.json()

    def _result(self, arguments: Sequence[str]) -> object:
        """Send one command and return the ``result`` its answer carries.

        Args:
            arguments: The command as the shim's JSON array body.

        Returns:
            The value under the answer's ``result`` key.

        """
        answer = self.command(arguments)
        assert isinstance(answer, dict), f"the shim answers one JSON object, got {answer!r}"
        return cast("dict[str, object]", answer)["result"]

    def push(self, queue_key: str, envelope: QueueEnvelope) -> int:
        """Push one pointer onto a key and answer the new depth.

        Args:
            queue_key: ``q:selfie`` or ``q:image``.
            envelope: The validated pointer to push.

        Returns:
            The depth the broker reports after the push.

        """
        return int(str(self._result(["LPUSH", queue_key, envelope.model_dump_json()])))

    def depth(self, queue_key: str) -> int:
        """Return how many pointers wait on one key.

        Args:
            queue_key: The key to measure.

        Returns:
            The key's depth.

        """
        return int(str(self._result(["LLEN", queue_key])))

    def flush(self) -> None:
        """Empty the shim's database, as the harness does between journeys."""
        self.command(["FLUSHDB"])


@dataclass(frozen=True)
class SeedIds:
    """The deterministic ids every journey assertion reaches for."""

    event_image: str
    event_image_asset: str
    selfie: str
    selfie_asset: str
    profile: str
    candidate_face: str


@dataclass(frozen=True)
class FaceRow:
    """One seeded event image: its id, its asset and the object key it downloads."""

    image_id: str
    asset_id: str
    object_key: str


@dataclass(frozen=True)
class SeededJourney:
    """Everything the journey was seeded with, so a spec can name it exactly."""

    ids: SeedIds
    space_key: str
    images: tuple[FaceRow, ...]
    object_keys: tuple[str, ...]
    enqueued: tuple[str, ...]
    vector: tuple[float, ...]


def _id(label: str) -> str:
    """Return a deterministic 24-hex id for one seeded document.

    Args:
        label: A short, unique label.

    Returns:
        The id the document and the envelope both carry.

    """
    return documents.hex_id(label)


def _packed(vector: Sequence[float]) -> Binary:
    """Return a vector as the BSON subtype-9 payload the schema stores.

    Args:
        vector: The float values, already normalised.

    Returns:
        The ``Binary`` subtype-9 value a repository reads back.

    """
    return Binary(pack(f"<{len(vector)}f", *vector), 9)


def _unit_vector() -> tuple[float, ...]:
    """Return one deterministic unit vector, so a re-run reads the same bytes.

    Returns:
        ``VECTOR_DIMENSIONS`` evenly spread values of unit length.

    """
    raw = tuple(1.0 + (index % 7) / 10.0 for index in range(VECTOR_DIMENSIONS))
    norm = math.sqrt(sum(value * value for value in raw))
    return tuple(value / norm for value in raw)


def _hash(payload: bytes) -> str:
    """Return the 64-hex content hash of one payload.

    Args:
        payload: The stored original's bytes.

    Returns:
        The lowercase hash the object key is derived from (ADR-0013).

    """
    return hashlib.sha256(payload).hexdigest()


def _asset_document(
    *,
    asset_id: str,
    identities: Identities,
    kind: str,
    object_key: str,
    payload: bytes,
) -> dict[str, object]:
    """Return one ``media_assets`` row naming a stored original.

    Args:
        asset_id: The asset's 24-hex id.
        identities: The tenant/event pair the row belongs to.
        kind: ``event_image`` or ``selfie``.
        object_key: The key the bytes are stored under.
        payload: The stored bytes, for their length and content type.

    Returns:
        The stored document.

    """
    return cast(
        "dict[str, object]",
        documents.build_media_asset_document(
            _id=ObjectId(asset_id),
            tenantId=identities.tenant_id,
            eventId=ObjectId(identities.event_id),
            contentHash=_hash(payload),
            kind=kind,
            storage={
                "objectKey": object_key,
                "bytes": len(payload),
                "contentType": "image/png",
            },
            refCount=1,
        ),
    )


def _face_model_rows() -> list[dict[str, object]]:
    """Return one active ``faceModels`` row per swappable role (schema §17.2).

    Returns:
        The four registry documents the runtime resolves its model set from.

    """
    return [
        documents.build_face_model_document(
            _id=ObjectId(_id(f"face-model-{role}")),
            modelKey=model_key,
            role=role,
            spaceKey=SPACE_KEY,
            vectorPath=f"vectors.{SPACE_KEY}",
            dimensions=VECTOR_DIMENSIONS,
            vectorIndexName=f"imageFaces_vec_{SPACE_KEY}",
            status="active",
        )
        for role, model_key in _ROLE_MODEL_KEYS
    ]


def _envelope(
    kind: QueueKind, *, item_id: str, identities: Identities, trace_id: str
) -> QueueEnvelope:
    """Return one validated pointer envelope for a seeded row.

    Args:
        kind: The work kind the message names.
        item_id: The row the pointer names.
        identities: The tenant/event pair the row belongs to.
        trace_id: The trace every line of the item will carry.

    Returns:
        The envelope the seed pushes onto its priority key.

    """
    return build_queue_envelope(
        kind=kind,
        id=item_id,
        tenant_id=identities.tenant_id,
        event_id=identities.event_id,
        trace_id=trace_id,
        space_key=SPACE_KEY,
        attempt=0,
    )


def seed_journey(
    database: Database[dict[str, object]],
    store: ObjectStore,
    *,
    queue: QueueShim,
    identities: Identities,
    images: int = 1,
    include_selfie: bool = True,
    include_incremental: bool = True,
    trace_id: str = "trace-e2e-journey",
) -> SeededJourney:
    """Seed one event, its bytes, its rows and the three pointers of one journey.

    Args:
        database: The pipeline database.
        store: The boto3 client of the compose object store.
        queue: The shim the pointers are pushed through.
        identities: The tenant/event pair every row belongs to.
        images: How many ``event_image`` items to seed on ``q:image``.
        include_selfie: Whether to seed one selfie on ``q:selfie``.
        include_incremental: Whether to seed the profile the incremental arm re-runs.
        trace_id: The trace id every envelope carries.

    Returns:
        The ids, the object keys and the vector every assertion names.

    """
    payload = solid_png(PAYLOAD_SIDE, PAYLOAD_SIDE, PAYLOAD_COLOUR)
    vector = _unit_vector()
    database[PLATFORM_SETTINGS].insert_one(
        documents.build_platform_settings_document(
            face={
                "activeSpaceKey": SPACE_KEY,
                "matchLimit": 100,
                "minDetScore": 0.5,
                "exactSearch": False,
            },
            pipeline={
                "leaseMinutes": LEASE_MINUTES,
                "maxAttempts": MAX_ATTEMPTS,
                "sweepIntervalSeconds": 120,
            },
        )
    )
    database[FACE_MODELS].insert_many(_face_model_rows())

    rows: list[FaceRow] = []
    object_keys: list[str] = []
    enqueued: list[str] = []
    for index in range(images):
        image_id = _id(f"journey-image-{index}")
        asset_id = _id(f"journey-image-asset-{index}")
        object_key = build_object_key(_hash(payload + index.to_bytes(4, "little")), "png")
        store.put_object(Bucket="originals", Key=object_key, Body=payload)
        database[MEDIA_ASSETS].insert_one(
            _asset_document(
                asset_id=asset_id,
                identities=identities,
                kind=ASSET_KIND_EVENT_IMAGE,
                object_key=object_key,
                payload=payload,
            )
        )
        database[EVENT_IMAGES].insert_one(
            documents.build_event_image_document(
                _id=ObjectId(image_id),
                tenantId=identities.tenant_id,
                eventId=ObjectId(identities.event_id),
                assetId=ObjectId(asset_id),
                sequence=index + 1,
            )
        )
        rows.append(FaceRow(image_id=image_id, asset_id=asset_id, object_key=object_key))
        object_keys.append(object_key)
        envelope = _envelope(
            QueueKind.event_image, item_id=image_id, identities=identities, trace_id=trace_id
        )
        queue.push(queue_key_for(default_priority_for(QueueKind.event_image)), envelope)
        enqueued.append(queue_key_for(default_priority_for(QueueKind.event_image)))

    selfie_id = _id("journey-selfie")
    selfie_asset_id = _id("journey-selfie-asset")
    profile_id = _id("journey-profile")
    if include_selfie:
        selfie_key = build_object_key(_hash(payload + b"selfie"), "png")
        store.put_object(Bucket="originals", Key=selfie_key, Body=payload)
        database[MEDIA_ASSETS].insert_one(
            _asset_document(
                asset_id=selfie_asset_id,
                identities=identities,
                kind=ASSET_KIND_SELFIE,
                object_key=selfie_key,
                payload=payload,
            )
        )
        database[SELFIES].insert_one(
            documents.build_selfie_document(
                _id=ObjectId(selfie_id),
                tenantId=identities.tenant_id,
                eventId=ObjectId(identities.event_id),
                profileId=ObjectId(profile_id),
                assetId=ObjectId(selfie_asset_id),
                spaceKey=SPACE_KEY,
            )
        )
        object_keys.append(selfie_key)
        selfie_envelope = _envelope(
            QueueKind.selfie, item_id=selfie_id, identities=identities, trace_id=trace_id
        )
        queue.push(queue_key_for(default_priority_for(QueueKind.selfie)), selfie_envelope)
        enqueued.append(queue_key_for(default_priority_for(QueueKind.selfie)))

    candidate_face_id = _id("journey-candidate-face")
    if include_incremental:
        database[ATTENDEE_EVENT_PROFILES].insert_one(
            documents.build_attendee_event_profile_document(
                _id=ObjectId(profile_id),
                tenantId=identities.tenant_id,
                eventId=ObjectId(identities.event_id),
                status="processing",
                activeSelfieId=ObjectId(selfie_id),
                lastMatchRunAt=WATERMARK,
            )
        )
        database[SELFIES].update_one(
            {"_id": ObjectId(selfie_id)},
            {"$set": {"embedding": _packed(vector), "spaceKey": SPACE_KEY}},
        )
        database[IMAGE_FACES].insert_one(
            documents.build_image_face_document(
                _id=ObjectId(candidate_face_id),
                tenantId=identities.tenant_id,
                eventId=ObjectId(identities.event_id),
                imageId=ObjectId(rows[0].image_id) if rows else ObjectId(_id("journey-image-0")),
                assetId=(
                    ObjectId(rows[0].asset_id) if rows else ObjectId(_id("journey-image-asset-0"))
                ),
                faceIndex=0,
                vectors={SPACE_KEY: _packed(vector)},
                spaceKeys=[SPACE_KEY],
                createdAt=WATERMARK + CANDIDATE_OFFSET,
            )
        )
        incremental_envelope = _envelope(
            QueueKind.match_incremental,
            item_id=profile_id,
            identities=identities,
            trace_id=trace_id,
        )
        queue.push(
            queue_key_for(default_priority_for(QueueKind.match_incremental)),
            incremental_envelope,
        )
        enqueued.append(queue_key_for(default_priority_for(QueueKind.match_incremental)))

    return SeededJourney(
        ids=SeedIds(
            event_image=rows[0].image_id if rows else "",
            event_image_asset=rows[0].asset_id if rows else "",
            selfie=selfie_id,
            selfie_asset=selfie_asset_id,
            profile=profile_id,
            candidate_face=candidate_face_id,
        ),
        space_key=SPACE_KEY,
        images=tuple(rows),
        object_keys=tuple(object_keys),
        enqueued=tuple(enqueued),
        vector=vector,
    )
