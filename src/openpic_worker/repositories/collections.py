"""The one registry of collection names: every other module reads a name here.

Contract: `docs/CONVENTIONS.md` §1.2 (the closed write surface, per collection)
and the database design's §10.3 partition of tenant-scoped documents from global
ones. A collection name is a literal in exactly one module, so a rename or a typo
cannot silently create a second collection.

The two partitions are what lets a handle refuse a collection outside its scope:
a tenant handle may never read a platform document (a tenant predicate would hide
it from every tenant), and a platform handle may never read a tenant document
(there is no tenant to filter on).
"""

from __future__ import annotations

__all__ = [
    "ATTENDEE_EVENT_PROFILES",
    "EVENT_IMAGES",
    "FACE_MATCHES",
    "FACE_MODELS",
    "IMAGE_FACES",
    "MEDIA_ASSETS",
    "PLATFORM_SCOPED_COLLECTIONS",
    "PLATFORM_SETTINGS",
    "SELFIES",
    "TENANT_SCOPED_COLLECTIONS",
]

#: The tenant-scoped collections: each document carries ``tenantId``.
EVENT_IMAGES = "event_images"
SELFIES = "selfies"
IMAGE_FACES = "imageFaces"
FACE_MATCHES = "face_matches"
ATTENDEE_EVENT_PROFILES = "attendee_event_profiles"
MEDIA_ASSETS = "media_assets"

#: The platform-scoped collections: global documents with no ``tenantId``.
FACE_MODELS = "faceModels"
PLATFORM_SETTINGS = "platformSettings"

#: The collections a tenant handle may hand out.
TENANT_SCOPED_COLLECTIONS = frozenset(
    {
        EVENT_IMAGES,
        SELFIES,
        IMAGE_FACES,
        FACE_MATCHES,
        ATTENDEE_EVENT_PROFILES,
        MEDIA_ASSETS,
    }
)

#: The collections a platform handle may hand out.
PLATFORM_SCOPED_COLLECTIONS = frozenset({FACE_MODELS, PLATFORM_SETTINGS})
