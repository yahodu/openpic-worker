"""U1 and U8 — one client per process, built from the URI, and never in a log line.

Contract: `docs/CONVENTIONS.md` §7 ("backing services sit behind ports, selected
by env"; config from the environment only), §9 (a connection string with
credentials never reaches a log line or an exception message) and §3 (a real
replica set at the integration layer, a fake driver at the unit layer).

The client is the one module that owns the driver. ``create_client`` is built once
per process from ``Settings``, and ``close_client`` is what the shutdown path
awaits; the "built once" half is the AST guard in
``tests/unit/test_repository_guards.py`` (U1-ii), because it is a property of the
tree rather than of one call.

These specs never open a socket: they read the options the driver recorded at
construction and, after ``close_client``, assert that the driver refuses further
work. That refusal is the public observable of "it was closed".
"""

from __future__ import annotations

import pytest
from openpic_worker.adapters.mongo.client import (
    MONGO_APP_NAME,
    SERVER_SELECTION_TIMEOUT_MS,
    WRITE_CONCERN,
    close_client,
    create_client,
)
from openpic_worker.config.settings import Settings, load_settings
from pymongo.errors import InvalidOperation

pytestmark = pytest.mark.unit

#: A realistic connection string: a named user, a password with a marker, a
#: replica set and a direct connection, exactly as ``MONGODB_URI`` documents.
CREDENTIAL_URI = (
    "mongodb://worker:s3cr3t-worker-password@mongo.internal:27017/openpic"
    "?replicaSet=rs0&directConnection=true"
)

#: The password inside :data:`CREDENTIAL_URI`, asserted absent from every render.
FORBIDDEN_FRAGMENT = "s3cr3t-worker-password"


def _settings(worker_environment: dict[str, str], uri: str = CREDENTIAL_URI) -> Settings:
    """Build validated settings with one MongoDB URI.

    Args:
        worker_environment: The complete valid environment.
        uri: The connection string to validate.

    Returns:
        The frozen settings the client is built from.

    """
    environment = dict(worker_environment)
    environment["MONGODB_URI"] = uri
    return load_settings(environment)


class TestTheClientIsBuiltOncePerProcess:
    """U1 — built from ``MONGODB_URI`` with an app name, a timeout and a write concern."""

    def test_the_client_carries_the_documented_options(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Every option the card names must be on the client the factory returns.

        Args:
            worker_environment: The complete valid environment.

        """
        settings = _settings(worker_environment)

        client = create_client(settings)

        assert client.options.pool_options.appname == MONGO_APP_NAME, (
            "the client must identify itself by the worker's app name, got "
            f"{client.options.pool_options.appname!r}"
        )
        assert client.options.pool_options.metadata["application"]["name"] == MONGO_APP_NAME
        assert client.options.server_selection_timeout == SERVER_SELECTION_TIMEOUT_MS / 1_000, (
            "a client that never times out a server selection stalls the first claim, got "
            f"{client.options.server_selection_timeout!r}"
        )
        assert client.write_concern.document == {"w": WRITE_CONCERN}, (
            "one configured write concern must apply to every repository, got "
            f"{client.write_concern.document!r}"
        )
        assert client.options.codec_options.tz_aware is True, (
            "a stored date must arrive aware, otherwise every UtcDateTime read fails "
            "validation; got tz_aware=False"
        )

    def test_the_client_is_built_from_the_configured_uri(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The connection string's own options must reach the client.

        Args:
            worker_environment: The complete valid environment.

        """
        settings = _settings(worker_environment)

        client = create_client(settings)

        assert client.options.replica_set_name == "rs0", (
            "the client must be built from MONGODB_URI, not a hard-coded host, got "
            f"replica_set_name={client.options.replica_set_name!r}"
        )
        assert client.options.direct_connection is True

    async def test_the_client_refuses_work_once_closed(
        self, worker_environment: dict[str, str]
    ) -> None:
        """``close_client`` is what the shutdown path awaits, and it must bite.

        Args:
            worker_environment: The complete valid environment.

        """
        client = create_client(_settings(worker_environment))

        await close_client(client)

        with pytest.raises(InvalidOperation):
            await client[worker_environment["MONGODB_DATABASE"]]["event_images"].find_one({})

    async def test_closing_twice_is_a_no_op(self, worker_environment: dict[str, str]) -> None:
        """A second signal must not raise out of the shutdown path.

        Args:
            worker_environment: The complete valid environment.

        """
        client = create_client(_settings(worker_environment))

        await close_client(client)
        await close_client(client)


class TestTheConnectionStringNeverRenders:
    """U8 — a credential URI appears in no log line and no exception message."""

    def test_a_built_client_renders_no_credential(self, worker_environment: dict[str, str]) -> None:
        """The driver's own render of the client must carry no password.

        Args:
            worker_environment: The complete valid environment.

        """
        client = create_client(_settings(worker_environment))

        rendered = f"{client!r} {client.options!r} {client.write_concern!r}"

        assert FORBIDDEN_FRAGMENT not in rendered, "the client rendered its credential"
        assert "mongodb://" not in rendered, (
            f"the client rendered its connection string: {rendered}"
        )

    def test_the_settings_render_no_credential(self, worker_environment: dict[str, str]) -> None:
        """``Settings`` is the other carrier of the URI, and it is a ``SecretStr``.

        Args:
            worker_environment: The complete valid environment.

        """
        settings = _settings(worker_environment)

        rendered = f"{settings!r} {settings.model_dump()} {settings.model_dump_json()}"

        assert FORBIDDEN_FRAGMENT not in rendered, "the settings rendered the MongoDB credential"
