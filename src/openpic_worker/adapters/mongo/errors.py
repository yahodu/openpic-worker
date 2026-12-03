"""The driver's exception classes, named once so no repository imports the driver.

Contract: `docs/CONVENTIONS.md` §6.6 (a client library is named only inside an
adapter) and §8 (a failure is caught narrowly and mapped into the taxonomy). The
repository package needs the driver's two error classes to catch and classify its
failures, so the adapter names them here and the repository imports the classes,
not the vendor module.
"""

from __future__ import annotations

from pymongo.errors import DuplicateKeyError, PyMongoError

__all__ = ["DRIVER_ERROR", "DUPLICATE_KEY_ERROR"]

#: Every driver failure a repository classifies.
DRIVER_ERROR: type[BaseException] = PyMongoError

#: The unique-key collision an upsert retries, because another writer won the key.
DUPLICATE_KEY_ERROR: type[BaseException] = DuplicateKeyError
