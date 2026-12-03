"""The compose harness's pure rules: its URI, its identities, its skip paths.

Contract: `docs/CONVENTIONS.md` §3 — integration tests run against a real mongod
replica set, every test mints its own tenant/event ids, the Mongo fixtures
truncate between tests, and a stack that is not up skips rather than fails.

Everything here is pure, so the rules always run even with the compose stack
down; `tests/integration/conftest.py` is the thin layer that wires them to real
clients. The credential source is :func:`resolve_credentials`: `docker compose`
reads `.env`, the pytest process does not, so the fixtures resolve the stack's
credentials from the `.env` text with a real export winning.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

#: The command a developer runs to start the stack the fixtures need.
COMPOSE_UP_COMMAND = "docker compose up -d"

#: The host-client URI of the initiated replica set: both parameters are required,
#: or a transaction cannot start.
REPLICA_SET_URI = "mongodb://127.0.0.1:27017/openpic?replicaSet=rs0&directConnection=true"


class _Collection(Protocol):
    """The one collection method truncation needs."""

    def delete_many(self, filter_: dict[str, object], /) -> object:
        """Delete every document matching `filter_`.

        Args:
            filter_: The filter to apply.

        Returns:
            The driver's delete result, ignored by the caller.

        """
        ...


class _Database(Protocol):
    """The two database methods the harness needs."""

    def list_collection_names(self) -> list[str]:
        """Return every collection name, as pymongo does.

        Returns:
            The collection names.

        """
        ...

    def __getitem__(self, name: str) -> _Collection:
        """Return one collection by name.

        Args:
            name: The collection name.

        Returns:
            The collection.

        """
        ...


class ObjectStore(Protocol):
    """The two S3 client methods a bucket reset needs."""

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        """Return one page of a bucket listing, as boto3 does.

        Args:
            **kwargs: The request, naming the bucket and any continuation token.

        Returns:
            One listing page, at most 1000 keys.

        """
        ...

    def delete_objects(self, **kwargs: object) -> object:
        """Delete the keys named in a request body, as boto3 does.

        Args:
            **kwargs: The request, naming the bucket and the keys to delete.

        Returns:
            The delete response, whose per-key ``Errors`` array the reset reads: S3 and
            MinIO report a failed key inside an HTTP 200, never as a raised exception.

        """
        ...


@dataclass(frozen=True)
class Identities:
    """The tenant and event scope one test owns."""

    tenant_id: str
    event_id: str


def replica_set_uri() -> str:
    """Return the host client's URI of the compose replica set.

    Returns:
        The URI carrying `replicaSet=rs0` and `directConnection=true`.

    """
    return REPLICA_SET_URI


def mint_identities() -> Identities:
    """Mint a fresh tenant and event id pair.

    Returns:
        Two distinct document ids, 24 hexadecimal characters each as the contract
        requires, so no test can reach another test's documents.

    """
    return Identities(tenant_id=secrets.token_hex(12), event_id=secrets.token_hex(12))


def truncate_all(database: _Database) -> list[str]:
    """Empty every collection of `database` without dropping one.

    Args:
        database: The database to empty.

    Returns:
        The names of the collections that were emptied. Indexes survive, because a
        collection is truncated and never dropped.

    """
    names = database.list_collection_names()

    for name in names:
        database[name].delete_many({})

    return names


def flush_queue(send: Callable[[list[str]], object]) -> None:
    """Empty the queue's whole database through the REST shim.

    Args:
        send: Sends one Redis command to the shim and returns its decoded body.

    A keyed delete cannot know which keys another test wrote, so the queue is
    reset with `FLUSHDB`, the shim's one-command reset of the database the worker
    writes to (`FLUSHALL` empties more than the harness owns).

    """
    send(["FLUSHDB"])


def truncate_buckets(store: ObjectStore, buckets: Sequence[str]) -> list[str]:
    """Delete every object of every bucket in `buckets`.

    Args:
        store: The S3-compatible client of the compose store.
        buckets: The bucket names to empty.

    Returns:
        The bucket names emptied, in the order given. `list_objects_v2` answers at
        most 1000 keys per page, so each page is deleted before the next is read
        and `NextContinuationToken` is followed to the end: memory holds one page,
        never the bucket.

    Raises:
        RuntimeError: When a delete answers 200 with a non-empty per-key ``Errors``
            array. The bucket is not emptied, so a reset that returned would report
            a clean store while the objects are still there.

    """
    emptied: list[str] = []

    for bucket in buckets:
        token: str | None = None

        while True:
            request: dict[str, object] = {"Bucket": bucket}

            if token is not None:
                request["ContinuationToken"] = token

            page = store.list_objects_v2(**request)
            contents = cast("Sequence[Mapping[str, object]]", page.get("Contents") or ())
            keys = [str(entry["Key"]) for entry in contents]

            if keys:
                response = cast(
                    "Mapping[str, object]",
                    store.delete_objects(
                        Bucket=bucket,
                        Delete={"Objects": [{"Key": key} for key in keys], "Quiet": True},
                    ),
                )
                errors = cast("Sequence[Mapping[str, object]]", response.get("Errors") or ())

                if errors:
                    failed = ", ".join(str(entry.get("Key")) for entry in errors[:5])
                    message = (
                        f"the reset could not empty bucket {bucket!r}: the store refused "
                        f"{len(errors)} key(s) inside a 200, first {failed}"
                    )
                    raise RuntimeError(message)

            continuation = page.get("NextContinuationToken")
            token = str(continuation) if continuation is not None else None

            if not bool(page.get("IsTruncated")) or token is None:
                break

        emptied.append(bucket)

    return emptied


def require_compose(services: Sequence[str], ps_output: str | None) -> None:
    """Skip with the compose hint unless every service in `services` is running.

    Args:
        services: The compose services the caller needs.
        ps_output: The output of `docker compose ps --format json`, or ``None``
            when docker itself is unavailable.

    Raises:
        pytest.skip.Exception: With a message naming the command to run and the
            services that are not up.

    """
    running = _running_services(ps_output)
    missing = [service for service in services if service not in running]

    if missing:
        pytest.skip(
            f"the compose stack must be running for the integration layer: run "
            f"`{COMPOSE_UP_COMMAND}`; not up: {', '.join(missing)}"
        )


def require_credentials(names: Sequence[str], credentials: Mapping[str, str]) -> None:
    """Skip with the missing names unless every credential is non-empty.

    Args:
        names: The environment names the caller needs.
        credentials: The resolved name -> value mapping.

    Raises:
        pytest.skip.Exception: With a message naming the missing variables and the
            template that documents them. An empty value counts as missing: the
            stack cannot accept it.

    """
    missing = [
        name for name in names if credentials.get(name) is None or credentials.get(name) == ""
    ]

    if missing:
        pytest.skip(
            "the compose credentials are unset, so the integration layer is skipped: "
            f"export {', '.join(missing)} or copy .env.example to .env"
        )


def resolve_credentials(environ: Mapping[str, str], dotenv_text: str) -> dict[str, str]:
    """Merge the `.env` text with the process environment into one credential map.

    Args:
        environ: The process environment.
        dotenv_text: The text of `.env`, as docker compose reads it.

    Returns:
        Every `NAME=VALUE` pair from the text, with a comment line skipped and an
        inline comment stripped, overridden per name by `environ`. An exported
        empty value wins too, so it stays empty and the fixture skips instead of
        falling back to a template placeholder.

    """
    parsed: dict[str, str] = {}

    for line in dotenv_text.splitlines():
        entry = line.strip()

        if not entry or entry.startswith("#") or "=" not in entry:
            continue

        name, _, value = entry.partition("=")
        parsed[name.strip()] = value.split(" #", 1)[0].strip()

    return {**parsed, **environ}


def _running_services(ps_output: str | None) -> set[str]:
    """Return the compose services the probe reported as running.

    Args:
        ps_output: One JSON object per line, as `docker compose ps` writes it.

    Returns:
        The service names whose state is `running`; empty when `ps_output` is
        ``None`` or holds no running service.

    """
    running: set[str] = set()

    for line in (ps_output or "").splitlines():
        if not line.strip():
            continue

        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        if isinstance(entry, dict) and entry.get("State") == "running":
            running.add(str(entry.get("Service")))

    return running
