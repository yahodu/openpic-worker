"""The one bulk request the repository layer hands the driver.

Contract: `docs/CONVENTIONS.md` §6.6 and the repository boundary — a client
library belongs behind an adapter, so ``repositories/`` never names ``pymongo``.
A repository builds ``(filter, update)`` pairs and this module turns each into
the request object ``AsyncCollection.bulk_write`` accepts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymongo import UpdateOne

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["upsert_one"]


def upsert_one(criteria: Mapping[str, object], update: Mapping[str, object]) -> UpdateOne:
    """Return one upsert request for the driver's ``bulk_write``.

    Args:
        criteria: The filter the row is keyed on.
        update: The update document the repository built.

    Returns:
        The request object, which inserts the row when no document matches.

    """
    return UpdateOne(dict(criteria), dict(update), upsert=True)
