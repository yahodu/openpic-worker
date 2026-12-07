"""Factory functions for the BSON-shaped documents a repository reads and writes.

Contract: `docs/CONVENTIONS.md` §4 — fixtures are built only through
``build_x(overrides)`` factories, and this is the one package allowed to write a
document mapping itself. The shape follows the schema's §15.3, §16.1, §16.3,
§16.4, §17.2, §17.3, §17.5 and §20.4 documents as the driver returns them: a
BSON ``_id`` where the schema stores one, camelCase keys, and aware UTC dates.

The identifier types are the shipped control plane's, not a guess: its
`tenantRepo` stamps ``tenantId`` as the **string** it was built with
(`apps/web/src/server/repos/collection.ts`), while ``eventId``, ``profileId``,
``imageId``, ``assetId`` and every other reference are ``ObjectId`` (for example
`uploads/registration.ts` writes ``tenantId: tenantKey`` beside ``eventId``, a
24-hex ``ObjectId``). A fixture that mixes the two makes a filter that matches
nothing in production look correct in a test.

Every builder takes ``**overrides`` so a spec changes one field and leaves the
rest of a valid document intact. A builder returns a plain ``dict`` on purpose:
it is the *wire* form the repository must decode, never a validated model.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from bson import ObjectId

__all__ = [
    "EVENT_ID",
    "OTHER_TENANT_ID",
    "TENANT_ID",
    "build_attendee_event_profile_document",
    "build_event_image_document",
    "build_face_match_document",
    "build_face_model_document",
    "build_image_face_document",
    "build_index_document",
    "build_media_asset_document",
    "build_platform_settings_document",
    "build_processing",
    "build_search_index_document",
    "build_selfie_document",
    "hex_id",
]

#: The tenant every spec seeds its own documents under.
TENANT_ID = "64b7f0c2a1d3e4f5a6b7c8d9"

#: The event every spec scopes its own documents to.
EVENT_ID = "64b7f0c2a1d3e4f5a6b7c8da"

#: A second tenant, seeded to prove it is invisible from every method.
OTHER_TENANT_ID = "64b7f0c2a1d3e4f5a6b7c8db"

#: A fixed instant, so no document carries a wall-clock read.
CREATED_AT = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

#: A fixed hash for the content-addressed asset documents.
CONTENT_HASH = "a" * 64

#: The embedding space of the recognition model the schema documents.
SPACE_KEY = "arcface_r100_512"


def hex_id(seed: str) -> str:
    """Return a deterministic 24-hex document id derived from ``seed``.

    The first 12 bytes of the seed's SHA-256 digest are the ObjectId, so two
    labels never collide on a shared prefix and no caller depends on the seed's
    length. An empty seed is hashed like any other, so the answer is still fixed.

    Args:
        seed: A short label.

    Returns:
        A 24-character lowercase hexadecimal identifier.

    """
    return hashlib.sha256(seed.encode("utf-8")).digest()[:12].hex()


def _processing(status: str = "queued", **overrides: object) -> dict[str, Any]:
    """Return a valid ``processing`` sub-document (schema §18.2).

    Args:
        status: The durable job state to store.
        **overrides: Fields to replace.

    Returns:
        The sub-document as the driver stores it.

    """
    document: dict[str, Any] = {
        "status": status,
        "priority": "normal",
        "attempts": 0,
        "maxAttempts": 5,
        "leaseExpiresAt": None,
        "workerId": None,
        "queuedAt": CREATED_AT,
        "startedAt": None,
        "finishedAt": None,
        "durationMs": None,
        "lastError": None,
        "queueRef": {"queueKey": "q:image", "provider": "upstash", "messageId": "1-0"},
        "modelKeys": {"detection": "antelopev2", "recognition": "arcface_r100_512"},
    }
    document.update(overrides)
    return document


def build_processing(*, status: str = "queued", **overrides: object) -> dict[str, Any]:
    """Return a ``processing`` sub-document as the driver stores it (schema §18.2).

    A spec seeds a row that is already leased — or already drained — through this
    builder, so a claim or a renewal meets the same shape production writes and no
    spec spells the sub-document itself.

    Args:
        status: The durable job state to store.
        **overrides: Fields to replace, as the driver spells them (camelCase).

    Returns:
        The sub-document the fixture document carries.

    """
    return _processing(status, **overrides)


def build_event_image_document(**overrides: object) -> dict[str, Any]:
    """Return an ``event_images`` document as the driver returns it (schema §16.3).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "_id": ObjectId(hex_id("event-image")),
        "tenantId": TENANT_ID,
        "eventId": ObjectId(EVENT_ID),
        "assetId": ObjectId(hex_id("asset")),
        "uploadedByUserId": None,
        "sequence": 1,
        "processing": _processing(),
        "faceCount": 0,
        "visibility": "visible",
        "createdAt": CREATED_AT,
        "deletedAt": None,
    }
    document.update(overrides)
    return document


def build_selfie_document(**overrides: object) -> dict[str, Any]:
    """Return a ``selfies`` document as the driver returns it (schema §16.4).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "_id": ObjectId(hex_id("selfie")),
        "tenantId": TENANT_ID,
        "eventId": ObjectId(EVENT_ID),
        "subject": {"kind": "anonymous", "attendeeSessionId": ObjectId(hex_id("session"))},
        "profileId": ObjectId(hex_id("profile")),
        "assetId": ObjectId(hex_id("selfie-asset")),
        "quality": {"faceCount": 1, "accepted": True},
        "processing": _processing("queued", priority="high"),
        "spaceKey": SPACE_KEY,
        "isActive": True,
        "createdAt": CREATED_AT,
    }
    document.update(overrides)
    return document


def build_attendee_event_profile_document(**overrides: object) -> dict[str, Any]:
    """Return an ``attendee_event_profiles`` document (schema §15.3).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "_id": ObjectId(hex_id("profile")),
        "tenantId": TENANT_ID,
        "eventId": ObjectId(EVENT_ID),
        "subject": {"kind": "anonymous", "attendeeSessionId": ObjectId(hex_id("session"))},
        "status": "processing",
        "activeSelfieId": ObjectId(hex_id("selfie")),
        "matchCount": 0,
        "lastMatchRunAt": None,
        "firstMatchNotifiedAt": None,
        "claimedAt": None,
        "createdAt": CREATED_AT,
        "updatedAt": CREATED_AT,
    }
    document.update(overrides)
    return document


def build_media_asset_document(**overrides: object) -> dict[str, Any]:
    """Return a ``media_assets`` document (schema §16.1).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "tenantId": TENANT_ID,
        "contentHash": CONTENT_HASH,
        "kind": "event_image",
        "storage": {"objectKey": "originals/ab/cd", "bytes": 1024, "contentType": "image/jpeg"},
        "status": "stored",
        "refCount": 1,
        "createdAt": CREATED_AT,
    }
    document.update(overrides)
    return document


def build_image_face_document(**overrides: object) -> dict[str, Any]:
    """Return an ``imageFaces`` document (schema §17.3).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "_id": ObjectId(hex_id("image-face")),
        "tenantId": TENANT_ID,
        "eventId": ObjectId(EVENT_ID),
        "imageId": ObjectId(hex_id("event-image")),
        "assetId": ObjectId(hex_id("asset")),
        "faceIndex": 0,
        "bbox": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
        "detScore": 0.99,
        "landmarkQuality": 0.9,
        "blurScore": 0.1,
        "yawPitchRoll": [0.0, 0.0, 0.0],
        "attributes": {"ageEstimate": 30, "genderEstimate": "unknown"},
        "vectors": {},
        "spaceKeys": [],
        "createdAt": CREATED_AT,
        "modelKeys": {"detection": "antelopev2", "recognition": "arcface_r100_512"},
    }
    document.update(overrides)
    return document


def build_face_match_document(**overrides: object) -> dict[str, Any]:
    """Return a ``face_matches`` document (schema §17.5).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "_id": ObjectId(hex_id("face-match")),
        "tenantId": TENANT_ID,
        "eventId": ObjectId(EVENT_ID),
        "profileId": ObjectId(hex_id("profile")),
        "subject": {"kind": "anonymous", "attendeeSessionId": ObjectId(hex_id("session"))},
        "imageId": ObjectId(hex_id("event-image")),
        "faceIndex": 0,
        "selfieId": ObjectId(hex_id("selfie")),
        "similarity": 0.512,
        "confidence": "normal",
        "spaceKey": SPACE_KEY,
        "modelKey": "arcface_r100_512",
        "seenAt": None,
        "hiddenAt": None,
        "createdAt": CREATED_AT,
    }
    document.update(overrides)
    return document


def build_face_model_document(**overrides: object) -> dict[str, Any]:
    """Return a ``faceModels`` document (schema §17.2).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "_id": ObjectId(hex_id("face-model")),
        "modelKey": "arcface_r100_512",
        "role": "recognition",
        "spaceKey": SPACE_KEY,
        "vectorPath": f"vectors.{SPACE_KEY}",
        "dimensions": 512,
        "similarity": "dotProduct",
        "vectorIndexName": f"imageFaces_vec_{SPACE_KEY}",
        "thresholds": {"match": 0.38, "strongMatch": 0.55, "reviewFloor": 0.3},
        "status": "active",
        "activatedAt": CREATED_AT,
        "retiredAt": None,
    }
    document.update(overrides)
    return document


def build_platform_settings_document(**overrides: object) -> dict[str, Any]:
    """Return the ``platformSettings`` singleton (schema §20.4).

    Args:
        **overrides: Fields to replace.

    Returns:
        A valid stored document.

    """
    document: dict[str, Any] = {
        "_id": "platform",
        "face": {
            "activeSpaceKey": SPACE_KEY,
            "matchLimit": 100,
            "minDetScore": 0.5,
            "exactSearch": False,
        },
        "pipeline": {"leaseMinutes": 10, "maxAttempts": 5, "sweepIntervalSeconds": 120},
        "updatedAt": CREATED_AT,
    }
    document.update(overrides)
    return document


def build_index_document(
    name: str, keys: tuple[tuple[str, int], ...], *, unique: bool = False
) -> dict[str, Any]:
    """Return one ``listIndexes`` document (schema §17.3 and §21).

    The admin commands compare the declared index specification with the live
    cluster, so the spec needs the document the driver answers rather than a
    model: the name the server generated, the key specification and the unique
    flag.

    Args:
        name: The index name the server reports.
        keys: The key specification, ``(field, direction)`` pairs in order.
        unique: Whether the index is unique.

    Returns:
        The driver's index document, whose ``key`` is the ``SON`` the driver
        answers (a mapping, iterated with ``.items()``), never a list of pairs.

    """
    return {"name": name, "key": dict(keys), "unique": unique}


def build_search_index_document(
    name: str,
    *,
    path: str,
    dimensions: int = 512,
    similarity: str = "dotProduct",
) -> dict[str, Any]:
    """Return one ``$listSearchIndexes`` document for an Atlas vector index.

    The shape is Atlas's: the index's current definition lives under
    ``latestDefinition``, and its ``fields`` carry the vector field plus the two
    filter fields the schema declares (schema §17.3).

    Args:
        name: The search index name.
        path: The dotted vector path, ``vectors.<spaceKey>``.
        dimensions: The vector width the index fixes.
        similarity: The similarity function the index fixes.

    Returns:
        The document the driver answers.

    """
    fields: list[dict[str, object]] = [
        {
            "type": "vector",
            "path": path,
            "numDimensions": dimensions,
            "similarity": similarity,
            "quantization": "scalar",
        },
        {"type": "filter", "path": "eventId"},
        {"type": "filter", "path": "createdAt"},
    ]
    return {"name": name, "type": "search", "latestDefinition": {"fields": fields}}
