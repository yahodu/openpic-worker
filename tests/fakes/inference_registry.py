"""The registry doubles: the ``platformSettings`` singleton and the ``faceModels`` rows.

Contract: the schema's §17.2 (one ``faceModels`` row per swappable role) and §20.4
(``platformSettings`` is the singleton whose ``face.activeSpaceKey`` is the
production switch), and `docs/CONVENTIONS.md` §7 — both are platform documents read
through the repository seam, never from the environment.

The two doubles are deliberately separate and small: ``ProbeSettings`` answers one
singleton and counts the reads, so "the space is re-read on every resolve" is
measured; ``ProbeFaceModels`` answers the rows of one space and records which spaces
were asked for, so "the promotion reads the new space" is measured. Both can be
mutated mid-spec, which is how a promotion is modelled without a database.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from factories.inference import build_platform_settings_for

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openpic_worker.contracts.work_items import FaceModelDoc, PlatformSettingsDoc

__all__ = ["ProbeFaceModels", "ProbeSettings"]


class ProbeSettings:
    """The ``platformSettings`` reader double: one singleton, mutable, counted."""

    def __init__(self, *, document: PlatformSettingsDoc | None = None) -> None:
        """Bind the singleton the reader answers.

        Args:
            document: The singleton, or ``None`` for a control plane that has not
                written one yet.

        """
        self.document = document
        self.reads = 0

    async def read(self) -> PlatformSettingsDoc | None:
        """Return the bound singleton, counting the read.

        Returns:
            The singleton, or ``None``.

        """
        self.reads += 1
        return self.document

    def promote_to(self, space_key: str) -> None:
        """Replace the singleton with one naming another active space.

        Args:
            space_key: The space the promoted singleton names.

        """
        self.document = build_platform_settings_for(space_key)


class ProbeFaceModels:
    """The ``faceModels`` reader double: the active rows of each space, recorded."""

    def __init__(self, *, by_space: Mapping[str, tuple[FaceModelDoc, ...]] | None = None) -> None:
        """Bind the rows each space answers.

        Args:
            by_space: The active rows per space key; an unbound space holds none.

        """
        self._by_space = dict(by_space) if by_space is not None else {}
        self.asked: list[str] = []

    async def active_models(self, space_key: str) -> tuple[FaceModelDoc, ...]:
        """Return the active rows of one space, recording the space.

        Args:
            space_key: The embedding space to read.

        Returns:
            The active rows, an empty tuple for a space with none.

        """
        self.asked.append(space_key)
        return self._by_space.get(space_key, ())

    def publish(self, space_key: str, documents: tuple[FaceModelDoc, ...]) -> None:
        """Bind the rows of one space, as the control plane would write them.

        Args:
            space_key: The space the rows belong to.
            documents: The active rows.

        """
        self._by_space[space_key] = documents
