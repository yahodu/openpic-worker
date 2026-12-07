"""The active face-model reader (schema §17.2).

Contract: `docs/CONVENTIONS.md` §1.2 and §7 (a model promotion arrives through the
platform documents, never through the environment) and the schema's §17.2. The
model is platform-scoped, so the filter names the space and the role but carries
no tenant predicate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from openpic_worker.contracts.work_items import FaceModelDoc, FaceModelRole, FaceModelStatus
from openpic_worker.repositories.collections import FACE_MODELS

if TYPE_CHECKING:
    from openpic_worker.repositories.base import PlatformRepository

__all__ = ["FaceModelsRepository", "active_models"]


class FaceModelsRepository:
    """The repository over ``faceModels`` (schema §17.2)."""

    def __init__(self, handle: object) -> None:
        """Bind the platform-scoped handle.

        The parameter is the handle object so every repository shares one
        constructor shape a guard can enumerate; it is narrowed here.

        Args:
            handle: The handle that adds no tenant predicate.

        """
        self._handle = cast("PlatformRepository", handle)

    async def active_recognition_model(self, space_key: str) -> FaceModelDoc | None:
        """Read the recognition model currently serving one embedding space.

        Args:
            space_key: The embedding space the pipeline needs a model for.

        Returns:
            The validated document, or ``None`` when no model is active.

        """
        document = await self._handle.find_one(
            FACE_MODELS,
            {
                "role": FaceModelRole.recognition.value,
                "spaceKey": space_key,
                "status": FaceModelStatus.active.value,
            },
        )
        if document is None:
            return None
        return FaceModelDoc.model_validate(document, context={"logger": self._handle.logger})


async def active_models(
    repository: FaceModelsRepository, space_key: str
) -> tuple[FaceModelDoc, ...]:
    """Read every role's row of one space, whatever its status.

    The resolver filters active rows itself, so this read answers what the
    collection holds for the space and never decides which row is served. The
    module function is the documented pattern beside the enumerated repository
    surface (`tests/unit/test_repository_isolation.py`), so a platform read that
    four roles need does not become a new tenant-facing method.

    Args:
        repository: The face-models repository the reads go through.
        space_key: The embedding space to read.

    Returns:
        One validated row per role present in the space, in role order.

    """
    found: list[FaceModelDoc] = []
    for role in FaceModelRole:
        document = await repository._handle.find_one(
            FACE_MODELS, {"role": role.value, "spaceKey": space_key}
        )
        if document is None:
            continue
        found.append(
            FaceModelDoc.model_validate(document, context={"logger": repository._handle.logger})
        )
    return tuple(found)
