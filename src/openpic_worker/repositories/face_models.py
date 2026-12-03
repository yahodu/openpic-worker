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

__all__ = ["FaceModelsRepository"]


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
