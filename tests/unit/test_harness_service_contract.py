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

The credential source is pinned twice, for the reason the finding names: the
helper rows above stay green for a harness that ships ``resolve_credentials`` and
keeps supplying the fixtures from ``os.environ``, which skips I3 in CI, where a
skip is green. ``TestCredentialCallSite`` therefore reads
``tests/integration/conftest.py`` from disk and fails when a credential-shaped
environment read never reaches the resolver.

The harness does not exist yet: this module is the specification the
implementation is written against.
"""

from __future__ import annotations

import ast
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

#: The module that owns the compose-backed fixtures: the call site under test.
INTEGRATION_CONFTEST = "tests/integration/conftest.py"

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

#: The three names a compose fixture must take from the resolver. Derived from the
#: template table above, so the call-site pin cannot drift from what the stack needs.
COMPOSE_VARIABLES: tuple[str, ...] = tuple(TEMPLATE_CREDENTIALS)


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


def _integration_conftest(repo_root: Path) -> str:
    """Read the compose-backed fixtures' ``conftest.py``.

    Args:
        repo_root: The checkout under test.

    Returns:
        The source text of ``tests/integration/conftest.py``.

    """
    path = repo_root / INTEGRATION_CONFTEST

    assert path.is_file(), (
        f"the compose-backed service fixtures must live in {INTEGRATION_CONFTEST} "
        "(conventions §3), and that module does not exist"
    )

    return path.read_text(encoding="utf-8")


def _names_the_dotenv(text: str) -> bool:
    """Whether a literal names the ``.env`` file itself.

    ``.env.example`` is the template CI copies, and ``.env.example``'s prefix is
    also the first four characters of ``os.environ``, so a plain substring test
    would pass on a docstring. Only the path literal counts.

    Args:
        text: A string literal from the module.

    Returns:
        True for ``.env`` written alone or as the last path component.

    """
    return text == ".env" or text.endswith("/.env")


def _is_named(node: ast.AST, name: str) -> bool:
    """Whether a node names ``name``, imported bare or reached through a module.

    Args:
        node: The node to classify.
        name: The symbol to look for.

    Returns:
        True for ``name`` written as a ``Name`` or as an ``Attribute``.

    """
    if isinstance(node, ast.Name):
        return node.id == name

    if isinstance(node, ast.Attribute):
        return node.attr == name

    return False


def _constant_text(node: ast.AST) -> str | None:
    """Return the string a literal node holds.

    Args:
        node: The node to read.

    Returns:
        The literal's value, or ``None`` when the node is not a string literal.

    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value

    return None


def _parent_map(module: ast.AST) -> dict[ast.AST, ast.AST]:
    """Map every node of a module to its parent, so a read can be traced upward.

    Args:
        module: The parsed module.

    Returns:
        A node -> parent mapping; the module itself has no entry.

    """
    parents: dict[ast.AST, ast.AST] = {}

    for parent in ast.walk(module):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    return parents


def _environment_reads(module: ast.AST) -> list[ast.expr]:
    """Every node that reads the process environment.

    Both shapes count: the mapping itself (``os.environ``, also inside
    ``dict(os.environ)`` or ``os.environ.items()``) and the keyed lookup
    (``os.environ["NAME"]``, ``os.environ.get(...)``, ``os.getenv(...)``).

    Args:
        module: The parsed module.

    Returns:
        The read nodes; their order carries no meaning.

    """
    return [
        node
        for node in ast.walk(module)
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
        )
        or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "getenv"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "os"
        )
    ]


def _read_key(node: ast.expr, parents: dict[ast.AST, ast.AST]) -> str | None:
    """Return the constant key a read selects.

    Args:
        node: One node from :func:`_environment_reads`.
        parents: The parent map of the module.

    Returns:
        The literal key when the read names one, and ``None`` when it reads the
        whole mapping or a name this pin cannot resolve.

    """
    if isinstance(node, ast.Call):
        return _constant_text(node.args[0]) if node.args else None

    parent = parents.get(node)

    if isinstance(parent, ast.Subscript):
        return _constant_text(parent.slice)

    if isinstance(parent, ast.Attribute) and parent.attr in {"get", "items", "keys", "values"}:
        call = parents.get(parent)

        if isinstance(call, ast.Call) and call.args:
            return _constant_text(call.args[0])

    return None


def _inside_resolver(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether ``node`` is an argument of a ``resolve_credentials(...)`` call.

    Args:
        node: The node to trace.
        parents: The parent map of the module.

    Returns:
        True when a ``resolve_credentials`` call encloses the node.

    """
    current = node

    while current in parents:
        current = parents[current]

        if isinstance(current, ast.Call) and _is_named(current.func, "resolve_credentials"):
            return True

    return False


def _bound_name(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str | None:
    """Return the simple name the read's value is assigned to, if any.

    Args:
        node: The node to trace.
        parents: The parent map of the module.

    Returns:
        The assigned identifier, or ``None`` when the value is not bound to one.

    """
    current = node

    while current in parents:
        current = parents[current]

        if isinstance(current, ast.Assign):
            target = current.targets[0]

            return target.id if isinstance(target, ast.Name) else None

        if isinstance(current, ast.AnnAssign) and isinstance(current.target, ast.Name):
            return current.target.id

    return None


def _reaches_the_resolver(node: ast.expr, module: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether the value a read produced is handed to ``resolve_credentials``.

    The value reaches the resolver directly when the read is an argument of the
    call (possibly inside ``dict(...)``), or through a simple name whose every load
    is inside such a call.

    Args:
        node: The read to trace.
        module: The parsed module.
        parents: The parent map of the module.

    Returns:
        True when nothing but the resolver can consume the value.

    """
    if _inside_resolver(node, parents):
        return True

    bound = _bound_name(node, parents)

    if bound is None:
        return False

    loads = [
        candidate
        for candidate in ast.walk(module)
        if isinstance(candidate, ast.Name)
        and candidate.id == bound
        and isinstance(candidate.ctx, ast.Load)
    ]

    return bool(loads) and all(_inside_resolver(load, parents) for load in loads)


def _unresolved_credential_reads(relpath: str, source: str) -> list[str]:
    """Report each credential read whose value never reaches the resolver.

    A read is credential-shaped when it names one of :data:`COMPOSE_VARIABLES`, or
    when it reads the environment mapping as a whole (``os.environ``,
    ``dict(os.environ)``) — the argument ``resolve_credentials`` exists to consume.
    A read of an unrelated variable (``os.environ.get("COMPOSE_PROJECT_NAME")``) is
    not credential-shaped and is left alone.

    Args:
        relpath: The module's path, used in the report.
        source: The module source.

    Returns:
        One ``path:line: text`` entry per offending read; empty when every
        credential the fixtures use comes from the resolver.

    """
    module = ast.parse(source)
    parents = _parent_map(module)
    lines = source.splitlines()
    offending: list[str] = []

    for node in _environment_reads(module):
        key = _read_key(node, parents)

        if key is not None and key not in COMPOSE_VARIABLES:
            continue

        if _reaches_the_resolver(node, module, parents):
            continue

        lineno = node.lineno
        text = lines[lineno - 1].strip() if lineno <= len(lines) else ""
        offending.append(f"{relpath}:{lineno}: {text}")

    return offending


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

        missing = sorted(name for name in TEMPLATE_CREDENTIALS if not bool(resolved.get(name)))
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


class TestCredentialCallSite:
    """I3 — the fixtures, not only the helper, take their credentials from ``.env``.

    The helper rows above stay green for a harness that ships
    ``resolve_credentials`` and still supplies the fixtures from ``os.environ``:
    in CI, where the integration job exports no credential, that fixture skips I3
    and a skip is green. These rows pin the call site the defect lives at, in the
    same style as the other guard specs: the artefact is read from disk, so the
    check runs without the compose stack and fails at the module that owns it.
    """

    def test_the_integration_conftest_calls_the_resolver(self, repo_root: Path) -> None:
        """The module must call the resolver, not merely import it.

        Args:
            repo_root: The checkout under test.

        """
        module = ast.parse(_integration_conftest(repo_root))

        calls = [
            node
            for node in ast.walk(module)
            if isinstance(node, ast.Call) and _is_named(node.func, "resolve_credentials")
        ]

        assert calls, (
            f"{INTEGRATION_CONFTEST} must call resolve_credentials(environ, dotenv_text) (I3): "
            "docker compose reads the credentials from .env and the pytest process does not, so "
            "a fixture that reads os.environ alone skips the queue and storage rows in CI, where "
            "a skip is green"
        )

    def test_the_integration_conftest_reads_the_dotenv_text(self, repo_root: Path) -> None:
        """The resolver needs the ``.env`` text, so a literal naming it must exist.

        Args:
            repo_root: The checkout under test.

        """
        module = ast.parse(_integration_conftest(repo_root))

        literals = [
            text
            for text in (_constant_text(node) for node in ast.walk(module))
            if text is not None and _names_the_dotenv(text)
        ]

        assert literals, (
            f"{INTEGRATION_CONFTEST} must read the .env text (I3): the integration job seeds it "
            "with 'cp .env.example .env' and exports nothing, so .env is the one credential "
            "source the fixtures can use; no .env path literal was found"
        )

    def test_no_credential_is_taken_from_the_process_environment_alone(
        self, repo_root: Path
    ) -> None:
        """A credential read whose value never reaches the resolver is the defect.

        Args:
            repo_root: The checkout under test.

        """
        offending = _unresolved_credential_reads(
            INTEGRATION_CONFTEST, _integration_conftest(repo_root)
        )

        assert offending == [], (
            "the compose-backed fixtures must take MINIO_ROOT_USER, MINIO_ROOT_PASSWORD and "
            "UPSTASH_REDIS_REST_TOKEN from resolve_credentials(environ, dotenv_text), never "
            "from os.environ or os.getenv alone: the pytest process exports no credential in "
            "CI, so such a fixture skips I3 and a skip is green. Offending reads: "
            f"{offending}"
        )
