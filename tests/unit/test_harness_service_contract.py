"""I1, I2 and I4 (contract half) — the service harness's pure, always-run rules.

Contract: `docs/CONVENTIONS.md` §3 — "**MongoDB integration tests run against a
real replica set**, never a mock"; "**Every test is isolated.** Fixtures create
their own tenant/event ids; no test depends on another's writes; the Redis and
Mongo fixtures truncate between tests in the integration suite."

The compose-backed fixtures live in ``tests/integration/conftest.py`` and cannot be
exercised without a running stack, so everything that decides *whether* and *how*
they act is a pure function in ``tests/fixtures/services.py`` and is pinned here,
where it always runs:

- ``replica_set_uri()`` — the host client's URI, which must carry the replica set
  and ``directConnection`` or a transaction cannot start;
- ``mint_identities()`` — a fresh tenant id and event id per call, so no test can
  reach another's documents;
- ``truncate_all(database)`` — every collection emptied with ``delete_many({})``
  and never dropped, so the indexes the harness created survive;
- ``require_compose(services, ps_output)`` — the skip path: when the stack is not
  running the service fixtures ``skip`` with a message naming
  ``docker compose up -d``, and they never fail;
- ``resolve_credentials(environ, dotenv_text)`` with ``require_credentials(names,
  credentials)`` — the **one** credential source: the compose stack's credentials
  come from the ``.env`` text CI seeds with ``cp .env.example .env``, a real export
  wins over the template, and a name neither supplies (or an exported empty value)
  skips the service instead of reaching it with a 401.

The stack-dependent half is ``tests/integration/test_harness_services.py``; this
module also proves the skip path end to end by running that module against a
compose project that cannot exist.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest
from fixtures.services import (
    COMPOSE_UP_COMMAND,
    Identities,
    mint_identities,
    replica_set_uri,
    require_compose,
    require_credentials,
    resolve_credentials,
    truncate_all,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The 24-hex identifier the contract fixes for every document id (conventions §4).
OBJECT_ID_HEX = re.compile(r"[0-9a-f]{24}")

#: The URI the host client must build against the compose replica set.
EXPECTED_URI = "mongodb://127.0.0.1:27017/openpic?replicaSet=rs0&directConnection=true"

#: A compose project name that cannot exist, used to force the "stack is down" path
#: without a test-only switch in the probe.
ABSENT_PROJECT = "openpic-harness-probe-absent"

#: The stack-dependent module the skip path is proved against.
SERVICES_MODULE = "tests/integration/test_harness_services.py"

#: One nested run starts a full interpreter; 120 s only bounds a hung one.
_PROBE_TIMEOUT_SECONDS = 120

#: ``docker compose ps --format json`` writes one JSON object per line, not an
#: array: a healthy service and the same service after it exited.
RUNNING_PS = '{"Service": "mongo", "State": "running", "Health": "healthy"}\n'

#: The same service after it exited.
EXITED_PS = '{"Service": "mongo", "State": "exited", "ExitCode": 1}\n'

#: ``.env`` text shaped like the shipped template: a comment, a non-credential key
#: and the three credentials the compose stack refuses to start without. CI writes
#: the real ``.env`` from that template, so this is the credential source.
TEMPLATE_TEXT = "\n".join(
    (
        "# --- docker compose only (never read by the worker) ---",
        "UPSTASH_REDIS_REST_URL=https://redis.example.test",
        "UPSTASH_REDIS_REST_TOKEN=<upstash-rest-token>",
        "MINIO_ROOT_USER=<minio-root-user>",
        "MINIO_ROOT_PASSWORD=<minio-root-password>",
        "",
    )
)

#: The name -> placeholder pairs :data:`TEMPLATE_TEXT` must resolve to.
TEMPLATE_CREDENTIALS = {
    "UPSTASH_REDIS_REST_TOKEN": "<upstash-rest-token>",
    "MINIO_ROOT_USER": "<minio-root-user>",
    "MINIO_ROOT_PASSWORD": "<minio-root-password>",
}


class _FakeCollection:
    """Records the truncation call a real collection would receive."""

    def __init__(self) -> None:
        """Start with no recorded deletion."""
        self.filters: list[dict[str, object]] = []

    def delete_many(self, filter_: dict[str, object]) -> None:
        """Record one ``delete_many`` filter.

        Args:
            filter_: The filter the harness passed.

        """
        self.filters.append(filter_)


class _FakeDatabase:
    """A database-shaped double that holds two collections and records truncation."""

    def __init__(self, names: Sequence[str]) -> None:
        """Build one fake collection per name.

        Args:
            names: The collection names the harness must see.

        """
        self.collections = {name: _FakeCollection() for name in names}

    def list_collection_names(self) -> list[str]:
        """Return the collection names, as pymongo does.

        Returns:
            The names of the fake collections.

        """
        return list(self.collections)

    def __getitem__(self, name: str) -> _FakeCollection:
        """Return one fake collection.

        Args:
            name: The collection name.

        Returns:
            The fake collection registered under that name.

        """
        return self.collections[name]


def _skip_message(services: Sequence[str], ps_output: str | None) -> str:
    """Run ``require_compose`` and return the skip reason it raised.

    Args:
        services: The services the fixture needs.
        ps_output: The probe's stdout, or ``None`` when docker is unavailable.

    Returns:
        The message of the raised skip.

    """
    with pytest.raises(pytest.skip.Exception) as skipped:
        require_compose(services, ps_output=ps_output)

    return str(skipped.value)


class TestReplicaSetUri:
    """I1 — the host client must speak to the initiated replica set."""

    def test_the_uri_carries_the_replica_set_and_a_direct_connection(self) -> None:
        """Without both parameters a transaction cannot start."""
        assert replica_set_uri() == EXPECTED_URI, (
            "the integration client must connect to the initiated set with "
            f"'replicaSet=rs0&directConnection=true' (conventions §3), got {replica_set_uri()!r}"
        )


class TestMintedIdentities:
    """I2 — every test mints its own tenant and event ids."""

    def test_every_call_mints_a_fresh_pair(self) -> None:
        """Two calls must never return the same value, or tests would share documents."""
        first = mint_identities()
        second = mint_identities()

        assert isinstance(first, Identities), (
            "mint_identities() must return the Identities the fixtures hand to a test"
        )
        assert first != second, f"each call must mint a fresh identity pair, got {first} twice"
        assert first.tenant_id != second.tenant_id and first.event_id != second.event_id, (
            f"both ids must be fresh on every call, got {first} and {second}"
        )

    def test_the_minted_ids_are_document_ids(self) -> None:
        """An id the contract validates must be 24 lowercase hex characters."""
        identities = mint_identities()

        assert OBJECT_ID_HEX.fullmatch(identities.tenant_id) is not None, (
            f"the tenant id must be 24-hex (conventions §4), got {identities.tenant_id!r}"
        )
        assert OBJECT_ID_HEX.fullmatch(identities.event_id) is not None, (
            f"the event id must be 24-hex (conventions §4), got {identities.event_id!r}"
        )


class TestTruncation:
    """I2 — every collection is emptied between tests, and none is dropped."""

    def test_every_collection_is_emptied(self) -> None:
        """One ``delete_many({})`` per collection is the truncation contract."""
        database = _FakeDatabase(["events", "selfies"])

        truncated = truncate_all(database)

        assert sorted(truncated) == ["events", "selfies"], (
            f"truncate_all must report every collection it emptied, got {truncated}"
        )
        for name, collection in database.collections.items():
            assert collection.filters == [{}], (
                f"collection {name!r} must be emptied with delete_many({{}}), "
                f"got {collection.filters}"
            )


class TestComposeSkipPath:
    """I4 — a down stack skips the service fixtures, naming the command to run."""

    def test_the_hint_names_the_command(self) -> None:
        """The message must be copy-pasteable."""
        assert COMPOSE_UP_COMMAND == "docker compose up -d"

    def test_an_unreachable_stack_skips_with_the_hint(self) -> None:
        """With no probe output at all, the fixture must skip and say why."""
        message = _skip_message(["mongo"], None)

        assert COMPOSE_UP_COMMAND in message, (
            f"the skip reason must name the command to run, got {message!r}"
        )
        assert "mongo" in message, (
            f"the skip reason must name the service that is missing, got {message!r}"
        )

    def test_an_exited_service_skips_with_the_hint(self) -> None:
        """A container that is not running is as unavailable as an absent one."""
        message = _skip_message(["mongo"], EXITED_PS)

        assert COMPOSE_UP_COMMAND in message, (
            f"a stopped service must skip with the command to run, got {message!r}"
        )

    def test_a_running_stack_does_not_skip(self) -> None:
        """A healthy probe must let the fixture continue."""
        require_compose(["mongo"], ps_output=RUNNING_PS)

    def test_the_stack_dependent_module_skips_and_never_fails(
        self, repo_root: Path, tool_environment: dict[str, str]
    ) -> None:
        """The end-to-end proof: a project that cannot exist leaves the layer green.

        Args:
            repo_root: The checkout to run in.
            tool_environment: The scrubbed toolchain environment.

        """
        environment = {
            **tool_environment,
            "COMPOSE_PROJECT_NAME": ABSENT_PROJECT,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [
            "uv",
            "run",
            "--frozen",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            "--no-header",
            SERVICES_MODULE,
        ]

        result = subprocess.run(
            command,
            cwd=repo_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        output = f"{result.stdout}\n{result.stderr}"

        assert result.returncode == 0, (
            "a down compose stack must skip the integration fixtures, never fail them "
            f"(conventions §3); exit={result.returncode}\n{output}"
        )
        assert "skipped" in output, (
            f"the service fixtures must report a skip, not pass silently:\n{output}"
        )
        assert COMPOSE_UP_COMMAND in output, (
            f"the skip reason must name {COMPOSE_UP_COMMAND!r}, so the reader can start the "
            f"stack:\n{output}"
        )


class TestCredentialSkipPath:
    """I3 — an unexported credential skips the service, naming what is missing.

    ``docker compose`` reads the stack's credentials from ``.env``; the pytest
    process does not, so a fixture that needs them must skip rather than reach the
    service with an empty credential and fail with a 401.
    """

    def test_a_missing_credential_skips_naming_the_variable(self) -> None:
        """The message must name the variable the operator has to export."""
        with pytest.raises(pytest.skip.Exception) as skipped:
            require_credentials(("MINIO_ROOT_USER",), {})

        message = str(skipped.value)

        assert "MINIO_ROOT_USER" in message, (
            f"the skip reason must name the unset variable, got {message!r}"
        )
        assert ".env.example" in message, (
            f"the skip reason must point at the template that names it, got {message!r}"
        )

    def test_an_empty_credential_is_missing(self) -> None:
        """An empty value is a credential the stack cannot accept."""
        with pytest.raises(pytest.skip.Exception):
            require_credentials(("UPSTASH_REDIS_REST_TOKEN",), {"UPSTASH_REDIS_REST_TOKEN": ""})

    def test_an_exported_credential_does_not_skip(self) -> None:
        """A complete environment must let the fixture continue."""
        require_credentials(
            ("MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD"),
            {"MINIO_ROOT_USER": "harness-user", "MINIO_ROOT_PASSWORD": "harness-password"},
        )


class TestCredentialSource:
    """I3 — one credential source, so the integration layer runs in CI and not only by hand.

    ``docker compose`` reads the stack's credentials from ``.env``, which the
    integration job seeds with ``cp .env.example .env`` and then runs
    ``pytest -m integration`` without exporting one. A fixture that looked only at
    ``os.environ`` would skip in the one environment that has the stack up, so the
    harness resolves the credentials once, from the process environment **and** the
    ``.env`` text, and ``require_credentials`` refuses only what neither supplies.
    """

    def test_a_missing_export_falls_back_to_the_template(self) -> None:
        """A bare process environment must still resolve all three credentials."""
        resolved = resolve_credentials({}, TEMPLATE_TEXT)

        found = {name: resolved.get(name) for name in TEMPLATE_CREDENTIALS}

        assert found == TEMPLATE_CREDENTIALS, (
            "the resolver must read NAME=VALUE lines from the .env text, so a process "
            f"environment with no credential resolves it from the template, got {found}"
        )

    def test_the_template_credentials_do_not_skip_the_services(self) -> None:
        """What the template supplies is enough for the fixtures to run, not to skip."""
        require_credentials(tuple(TEMPLATE_CREDENTIALS), resolve_credentials({}, TEMPLATE_TEXT))

    def test_the_shipped_template_supplies_every_credential(self, repo_root: Path) -> None:
        """The file CI copies to ``.env`` must satisfy the skip check on its own.

        Args:
            repo_root: The checkout under test.

        """
        template = (repo_root / ".env.example").read_text(encoding="utf-8")

        resolved = resolve_credentials({}, template)

        missing = sorted(name for name in TEMPLATE_CREDENTIALS if not resolved.get(name))
        assert missing == [], (
            "the integration job seeds .env with 'cp .env.example .env' and exports no "
            f"credential, so the template must supply all three; {missing} resolved empty"
        )
        require_credentials(tuple(TEMPLATE_CREDENTIALS), resolved)

    def test_an_empty_export_is_still_a_missing_credential(self) -> None:
        """An exported but empty value must not fall back to the template placeholder."""
        resolved = resolve_credentials({"MINIO_ROOT_USER": ""}, TEMPLATE_TEXT)

        assert resolved.get("MINIO_ROOT_USER") == "", (
            "an exported empty value is a value the stack cannot accept; it must not be "
            f"replaced by the template placeholder, got {resolved.get('MINIO_ROOT_USER')!r}"
        )
        with pytest.raises(pytest.skip.Exception):
            require_credentials(("MINIO_ROOT_USER",), resolved)

    def test_an_export_wins_over_the_template(self) -> None:
        """A real value in the process environment is the one the fixture uses."""
        resolved = resolve_credentials({"MINIO_ROOT_USER": "harness-user"}, TEMPLATE_TEXT)

        assert resolved.get("MINIO_ROOT_USER") == "harness-user", (
            "the exported value must win over the template, got "
            f"{resolved.get('MINIO_ROOT_USER')!r}"
        )
        assert resolved.get("MINIO_ROOT_PASSWORD") == "<minio-root-password>", (
            "an export for one name must not disturb the other names, got "
            f"{resolved.get('MINIO_ROOT_PASSWORD')!r}"
        )

    def test_an_inline_comment_is_not_part_of_the_value(self) -> None:
        """A trailing comment on a ``.env`` line must not become part of the credential."""
        text = "MINIO_ROOT_USER=harness-user # documented in .env.example\n"

        resolved = resolve_credentials({}, text)

        assert resolved.get("MINIO_ROOT_USER") == "harness-user", (
            "an inline comment must be stripped from the value, got "
            f"{resolved.get('MINIO_ROOT_USER')!r}"
        )
