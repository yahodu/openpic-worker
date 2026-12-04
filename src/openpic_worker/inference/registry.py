"""The model registry: the resolved model set, read from the configuration channel.

Contract: `docs/API Contract.md` §17.2 (one ``faceModels`` row per swappable role,
carrying ``modelKey``, ``spaceKey``, ``vectorPath``, ``dimensions``, ``similarity``
and ``vectorIndexName``), §10.3.1 (the worker reads those documents straight from
MongoDB, never through a proxy) and §20.4 / §10.3.2
(``platformSettings.face.activeSpaceKey`` is the one production switch), and
`docs/CONVENTIONS.md` §7 — a value that changes a matching decision is read from
MongoDB through the config channel, never from the environment.

The resolver is a pure function of the two documents, so a model promotion is a data
change: the registry re-reads both on every resolve and the next load follows the new
``activeSpaceKey`` with no code change and no redeploy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from openpic_worker.contracts.work_items import FaceModelRole, FaceModelStatus

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from openpic_worker.contracts.work_items import (
        FaceModelDoc,
        ModelSource,
        PlatformSettingsDoc,
        SimilarityFunction,
    )

__all__ = [
    "PLATFORM_SETTINGS_ROLE",
    "REQUIRED_ROLES",
    "ModelRegistry",
    "ModelResolver",
    "ModelSet",
    "ModelSetIncomplete",
    "resolve_model_set",
]

#: The four roles this worker loads, in the order the card names them (schema §17.2).
REQUIRED_ROLES: tuple[FaceModelRole, ...] = (
    FaceModelRole.detection,
    FaceModelRole.landmark2d,
    FaceModelRole.attribute,
    FaceModelRole.recognition,
)

#: The missing-input name an absent ``platformSettings`` singleton is refused with.
PLATFORM_SETTINGS_ROLE = "platform_settings"


@dataclass(frozen=True, slots=True)
class ModelSet:
    """One complete set of sub-models, resolved from the registry (schema §17.2)."""

    space_key: str
    detection_key: str
    landmark_key: str
    attribute_key: str
    recognition_key: str
    vector_path: str
    dimensions: int
    similarity: SimilarityFunction
    vector_index_name: str
    sources: Mapping[FaceModelRole, ModelSource | None]


class ModelSetIncomplete(Exception):
    """The registry cannot serve a complete model set for one embedding space."""

    def __init__(self, *, space_key: str, missing_roles: tuple[str, ...]) -> None:
        """Name the space and the roles it could not supply.

        Args:
            space_key: The space the resolver was asked to serve.
            missing_roles: The absent role names, in the pipeline's role order.

        """
        message = (
            f"the model set for space {space_key!r} is incomplete: "
            f"missing {', '.join(missing_roles)}"
        )
        super().__init__(message)
        self.space_key = space_key
        self.missing_roles = missing_roles


def resolve_model_set(
    platform_settings: PlatformSettingsDoc | None,
    documents: Iterable[FaceModelDoc],
    *,
    space_key: str | None = None,
) -> ModelSet:
    """Resolve one frozen model set from the two registry documents.

    Determinism contract: it is a pure function of its arguments, so the same
    registry read resolves the same set. It does no I/O, so it has no cancellation
    behaviour of its own.

    Args:
        platform_settings: The ``platformSettings`` singleton, or ``None`` when it is
            about to be read for a space the caller already named.
        documents: The ``faceModels`` rows to resolve from; a row of another space, a
            shadow row and a retired row are never served.
        space_key: The space to serve; ``None`` takes the singleton's active space.

    Returns:
        The complete model set for that space.

    Raises:
        ModelSetIncomplete: When the space is unnamed, or a required role has no
            active row in it.

    """
    if space_key is None:
        if platform_settings is None:
            raise ModelSetIncomplete(space_key="", missing_roles=(PLATFORM_SETTINGS_ROLE,))
        space_key = platform_settings.face.active_space_key
    by_role = {
        document.role: document
        for document in documents
        if document.status is FaceModelStatus.active and document.space_key == space_key
    }
    missing = tuple(role.value for role in REQUIRED_ROLES if role not in by_role)
    if missing:
        raise ModelSetIncomplete(space_key=space_key, missing_roles=missing)
    recognition = by_role[FaceModelRole.recognition]
    return ModelSet(
        space_key=space_key,
        detection_key=by_role[FaceModelRole.detection].model_key,
        landmark_key=by_role[FaceModelRole.landmark2d].model_key,
        attribute_key=by_role[FaceModelRole.attribute].model_key,
        recognition_key=recognition.model_key,
        vector_path=recognition.vector_path,
        dimensions=recognition.dimensions,
        similarity=recognition.similarity,
        vector_index_name=recognition.vector_index_name,
        sources={role: by_role[role].source for role in REQUIRED_ROLES},
    )


class ModelResolver(Protocol):
    """The one method a host asks of the registry: resolve a space, or the active one."""

    async def resolve(self, space_key: str | None = None) -> ModelSet:
        """Return the model set one space is served by.

        Args:
            space_key: The promoted space, or ``None`` for the stored singleton's.

        Returns:
            The complete model set.

        """
        ...


class SettingsReader(Protocol):
    """The ``platformSettings`` read the registry depends on."""

    async def read(self) -> PlatformSettingsDoc | None:
        """Return the singleton, or ``None`` when the control plane wrote none yet.

        Returns:
            The singleton or ``None``.

        """
        ...


class FaceModelsReader(Protocol):
    """The ``faceModels`` read the registry depends on."""

    async def active_models(self, space_key: str) -> tuple[FaceModelDoc, ...]:
        """Return the rows one space holds, whatever their status.

        Args:
            space_key: The space to read.

        Returns:
            The rows; an empty tuple for a space with none.

        """
        ...


class ModelRegistry:
    """The config-channel resolver: re-reads both documents on every resolve (§7)."""

    def __init__(self, *, settings: SettingsReader, models: FaceModelsReader) -> None:
        """Bind the two readers the registry resolves through.

        Args:
            settings: The ``platformSettings`` reader.
            models: The ``faceModels`` reader.

        """
        self._settings = settings
        self._models = models

    async def resolve(self, space_key: str | None = None) -> ModelSet:
        """Resolve the set for a space, reading the channel exactly where needed.

        Args:
            space_key: The promoted space, or ``None`` for the stored singleton's.

        Returns:
            The complete model set.

        Raises:
            ModelSetIncomplete: When no space can be named, or a role is absent.

        """
        document = await self._settings.read() if space_key is None else None
        if space_key is None:
            if document is None:
                raise ModelSetIncomplete(space_key="", missing_roles=(PLATFORM_SETTINGS_ROLE,))
            space_key = document.face.active_space_key
        documents = await self._models.active_models(space_key)
        return resolve_model_set(document, documents, space_key=space_key)
