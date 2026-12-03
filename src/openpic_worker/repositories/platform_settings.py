"""The ``platformSettings`` singleton reader (schema §20.4).

Contract: `docs/CONVENTIONS.md` §1.2 (platform documents are global, so a tenant
predicate would hide them from every tenant) and the schema's §20.4. The two
matching tunables the worker obeys are read from here and from ``faceModels``,
never from the environment (conventions §7).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from openpic_worker.contracts.work_items import PlatformSettingsDoc
from openpic_worker.repositories.collections import PLATFORM_SETTINGS

if TYPE_CHECKING:
    from openpic_worker.repositories.base import PlatformRepository

__all__ = ["PlatformSettingsRepository"]

#: The singleton document's id (schema §20.4).
_PLATFORM_DOCUMENT_ID = "platform"


class PlatformSettingsRepository:
    """The repository over the ``platformSettings`` singleton (schema §20.4)."""

    def __init__(self, handle: object) -> None:
        """Bind the platform-scoped handle.

        The parameter is the handle object so every repository shares one
        constructor shape a guard can enumerate; it is narrowed here.

        Args:
            handle: The handle that adds no tenant predicate.

        """
        self._handle = cast("PlatformRepository", handle)

    async def read(self) -> PlatformSettingsDoc | None:
        """Read the singleton, if the control plane has written it.

        Returns:
            The validated document, or ``None`` when the singleton is absent.

        """
        document = await self._handle.find_one(PLATFORM_SETTINGS, {"_id": _PLATFORM_DOCUMENT_ID})
        if document is None:
            return None
        return PlatformSettingsDoc.model_validate(document, context={"logger": self._handle.logger})
