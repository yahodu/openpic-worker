"""The MongoDB client adapter: one pooled client per process, built from Settings.

Contract: `docs/CONVENTIONS.md` §7 (a backing service sits behind a port, selected
by env, and one pooled client is built per process), §9 (a connection string with
credentials never reaches a log line or an exception message) and the schema's
§18.2 (the ``processing`` document every repository reads and writes).

This module is the only place the driver is constructed, and the repository
package is the only other importer of the driver. Swapping the document store is
therefore one adapter here plus the repository package, and no domain module ever
names ``pymongo``.

The connection options live here rather than at a call site: the app name
identifies the fleet in the server's own metrics, the server-selection timeout
bounds the first claim instead of stalling it, timezone-aware dates are what the
contract's ``UtcDateTime`` accepts, and one write concern applies to every
repository.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymongo import AsyncMongoClient

if TYPE_CHECKING:
    from openpic_worker.config.settings import Settings

__all__ = [
    "MONGO_APP_NAME",
    "SERVER_SELECTION_TIMEOUT_MS",
    "WRITE_CONCERN",
    "close_client",
    "create_client",
]

#: The application name the driver reports to the server, so the fleet is visible.
MONGO_APP_NAME = "openpic-worker"

#: How long a server selection may block before the call fails: 5 seconds.
SERVER_SELECTION_TIMEOUT_MS = 5_000

#: The write concern every repository shares: acknowledged by a majority of the
#: replica set, so a lease a worker believes it holds survives a primary failover.
WRITE_CONCERN = "majority"


def create_client(settings: Settings) -> AsyncMongoClient[dict[str, object]]:
    """Build the process's one asynchronous client from the valid settings.

    The URI is read off its ``SecretStr`` at the moment of construction and is
    never rendered; the driver's own ``repr`` masks it too.

    Args:
        settings: The validated worker environment.

    Returns:
        The unconnected client; the driver opens connections on first use.

    """
    return AsyncMongoClient(
        settings.mongodb_uri.get_secret_value(),
        appname=MONGO_APP_NAME,
        serverSelectionTimeoutMS=SERVER_SELECTION_TIMEOUT_MS,
        tz_aware=True,
        w=WRITE_CONCERN,
    )


async def close_client(client: AsyncMongoClient[dict[str, object]]) -> None:
    """Close the client, so the shutdown path can await it twice.

    The driver's ``close`` is idempotent, so a second signal that reaches the
    shutdown path does not raise out of it.

    Args:
        client: The client to close.

    """
    await client.close()
