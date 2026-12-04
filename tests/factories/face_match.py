"""Factory for the ``face_matches`` write model (schema §17.5).

``build_face_match`` takes a profile and an image as relationship keywords, so a
match row is built from the two documents it references instead of a hand-written
graph: the profile supplies the scope and the subject, the image supplies its id,
and a pair whose tenant or event disagree is refused because the schema cannot
hold such a row.

``build_decision_row`` is the other half of the same boundary: it builds one row
as the match pipeline's ``$project`` stage answers it, so a spec that stubs a
search answer never writes that mapping by hand (conventions §4).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from bson import ObjectId
from openpic_worker.contracts.face_match import FaceMatchDoc, MatchConfidence
from polyfactory.factories.pydantic_factory import ModelFactory

from ._common import DEFAULT_SEED, absent, build, instant, object_id, provide, space_key
from .work_items import build_subject

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.contracts.work_items import (
        AttendeeEventProfileDoc,
        EventImageDoc,
        Subject,
    )

#: The bounding box every stubbed decision row carries unless a spec overrides it.
DEFAULT_BOX: Mapping[str, float] = {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}


class FaceMatchDocFactory(ModelFactory[FaceMatchDoc]):
    """A generated ``face_matches`` row (schema §17.5)."""

    __model__ = FaceMatchDoc


def _subject(factory: type[ModelFactory[FaceMatchDoc]]) -> Subject:
    """Return a subject pointer drawn from the seeded stream.

    Args:
        factory: The factory whose seeded stream picks the nested seed.

    Returns:
        A validated subject.

    """
    return build_subject(seed=factory.__random__.randrange(1 << 30))


def _confidence(factory: type[ModelFactory[FaceMatchDoc]]) -> MatchConfidence:
    """Return one of the two documented confidence buckets.

    Args:
        factory: The factory whose seeded stream picks the member.

    Returns:
        ``strong`` or ``normal``.

    """
    return factory.__random__.choice(list(MatchConfidence))


provide(
    FaceMatchDocFactory,
    tenant_id=object_id,
    event_id=object_id,
    profile_id=object_id,
    subject=_subject,
    image_id=object_id,
    selfie_id=object_id,
    confidence=_confidence,
    space_key=space_key,
    seen_at=absent,
    hidden_at=absent,
    created_at=instant,
)


def build_face_match(
    *,
    seed: int = DEFAULT_SEED,
    profile: AttendeeEventProfileDoc | None = None,
    image: EventImageDoc | None = None,
    **overrides: object,
) -> FaceMatchDoc:
    """Build a validated ``FaceMatchDoc``, mirroring schema §17.5.

    A profile given here supplies the scope, the subject and ``profileId``; an
    image supplies the scope and ``imageId``. The row is event-scoped, so a
    profile and an image whose tenant or event disagree is refused.

    Args:
        seed: The generation seed.
        profile: The attendee's profile document, if the caller has one.
        image: The event image the match points at, if the caller has one.
        **overrides: Field names that replace the generated value.

    Returns:
        The validated document.

    Raises:
        ValueError: When the profile and the image belong to different scopes.

    """
    if profile is not None:
        overrides.setdefault("tenant_id", profile.tenant_id)
        overrides.setdefault("event_id", profile.event_id)
        overrides.setdefault("profile_id", profile.id)
        overrides.setdefault("subject", profile.subject)
    if image is not None:
        if profile is not None and (image.tenant_id, image.event_id) != (
            profile.tenant_id,
            profile.event_id,
        ):
            message = (
                "a face match cannot span two scopes: the profile and the image carry a "
                "different (tenantId, eventId) pair"
            )
            raise ValueError(message)
        overrides.setdefault("tenant_id", image.tenant_id)
        overrides.setdefault("event_id", image.event_id)
        overrides.setdefault("image_id", image.id)
    return build(FaceMatchDocFactory, seed=seed, **overrides)


def build_decision_row(
    *,
    image_id: str,
    cosine: float,
    face_index: int = 0,
    box: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Build one projected decision row, as the ``$project`` stage answers it.

    The four fields are exactly what the aggregation's last stage keeps, so a
    stubbed search answer carries no vector and no document (contract §10.3.1,
    constraint C3).

    Args:
        image_id: The 24-hex id of the event image the face was found in.
        cosine: The recovered cosine the pipeline computed.
        face_index: The face's index within that image.
        box: The bounding box, ``{x, y, w, h}``; the documented one when unset.

    Returns:
        The projected row: ``imageId``, ``faceIndex``, ``cosine`` and ``bbox``.

    """
    return {
        "imageId": ObjectId(image_id),
        "faceIndex": face_index,
        "cosine": cosine,
        "bbox": dict(DEFAULT_BOX if box is None else box),
    }
