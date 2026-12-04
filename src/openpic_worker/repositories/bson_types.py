"""The one BSON value type a contract value names, re-exported behind the boundary.

OP-166's driver-import guard (`tests/unit/test_repository_guards.py`) confines
``pymongo`` and ``bson`` to the client adapter and this package, because the document
store is a repository concern. The stored embedding is a BSON ``Binary`` subtype 9
(`docs/Notification and Database Design.md` §17.3), so the type a contract value
carries is re-exported from here: the driver import stays inside the boundary, and
`openpic_worker.contracts.faces` owns the encoder and the result model.
"""

from __future__ import annotations

from bson import Binary

__all__ = ["Binary"]
