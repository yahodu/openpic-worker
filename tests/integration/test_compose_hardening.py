"""OP-153 — the compose stack stays loopback-only, credential-free and immutable.

Contract: docs/CONVENTIONS.md §3 (the integration layer runs against a real
compose stack and stays hermetic), §9 (least privilege, and a secret is never
committed — ``.env.example`` holds names and placeholders only) and §10.1 (the
merge gate re-runs this layer).

These specs pin three properties of ``docker-compose.yml`` that a local
development stack would otherwise lose one convenient edit at a time:

* every published port binds ``127.0.0.1`` and no service joins the host network
  namespace, so the stack is never reachable off-host;
* the three credential variables the shim and the object store read carry no
  committed fallback, so a missing ``.env`` fails closed instead of starting
  with a known credential;
* the ``minio`` image is resolved by digest, so a mutable tag cannot swap the
  binary under the stack.

They also pin the template half of that contract: ``.env.example`` documents the
two MinIO variables as placeholders, and ``docker compose config`` still
resolves with no ``.env`` at all.

``docker compose config`` resolves the default profile only, so a service behind
``profiles:`` would be absent from the resolved document and invisible to every
pin here. The resolution therefore enables every profile, and a membership pin
compares the resolved services against the keys the file declares, so a future
shape that hides a service again fails loudly instead of passing silently.

A credential may be written in any shape compose accepts without committing a
value: a bare mapping interpolation (``KEY: ${NAME}`` or the unbraced
``KEY: $NAME``), the same value in YAML quotes (quoting is a no-op, compose
interpolates the parsed scalar), the same value behind any number of leading
YAML anchor or tag tokens, in either order (``&a "${NAME}"``,
``!!str "${NAME}"``, ``!!str &a "${NAME}"``), each of which decorates the node
and leaves compose interpolating what follows it, a value that is only those
tokens (``KEY: &a``, ``KEY: !!str``), which has no node behind it and writes
nothing, an alias whose ``&name`` anchor writes no value (``KEY: *tok`` with
``x-token: &tok ""``, which compose resolves to ``""``), a quoted empty scalar
(``KEY: ""``), a quoted key (``"KEY": ${NAME}``), a block list entry (``- KEY``,
quoted or not), which passes the shell environment through, an
interpolation whose ``:-`` default is empty (``${NAME:-}``, which compose
resolves to ``""``), or a flow mapping (``environment: {KEY: value, …}``),
whether it fits on one line, spans several, quotes its keys or carries a
trailing comment. A shape that *does* commit a value — a ``:-`` default that
supplies one, or a non-empty literal, with or without an anchor or tag token in
front of it — is an offender. Two shapes are read past the key's own line: a
token glued to text (``KEY: &a:hunter2``, which compose reads as the anchor
``&a`` in front of ``:hunter2``) is that literal rather than a token-only value,
and a value continued on a following, more-indented line is the folded scalar
compose commits, so a literal below the key is an offender while a continuation
that interpolates stays a pass-through. ``.env.example``
is stricter than a sentinel word: its values are empty or one
``<angle-bracketed>`` token once compose's env parser has stripped one matching
quote pair and an unquoted `` #…`` comment, because ``example-password-2026``
contains a sentinel and is still a working credential.

``docker compose config`` resolves and validates the file without starting a
container, so this layer stays fast, hermetic and daemon-free.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

#: The only host interface a published port may bind (conventions §9).
LOOPBACK_ADDRESS = "127.0.0.1"

#: The profile selector that also resolves a service behind ``profiles:``.
ALL_PROFILES = "*"

#: The network mode that would publish every container port on the host,
#: bypassing the published-port pin entirely.
HOST_NETWORK_MODE = "host"

#: The services a developer has to reach from the host for local work.
BACKING_SERVICES = ("mongo", "redis", "redis-http", "minio")

#: The credential variables the compose file passes into a service. None of them
#: may carry a fallback value or a literal; each must interpolate from ``.env``.
CREDENTIAL_ENVIRONMENT_KEYS = ("SRH_TOKEN", "MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD")

#: The variables those credentials interpolate from, and therefore the ones a
#: no-``.env`` resolution must not pick up from the ambient shell either.
CREDENTIAL_SOURCE_VARIABLES = ("UPSTASH_REDIS_REST_TOKEN", *CREDENTIAL_ENVIRONMENT_KEYS)

#: The credentials the template must document for ``docker compose`` to start.
TEMPLATE_CREDENTIAL_KEYS = ("MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD")

#: A bare interpolation — ``${NAME}`` or the unbraced ``$NAME`` — with no
#: ``:-``/``-`` default and no literal text around it.
BARE_INTERPOLATION = re.compile(r"\$(?:\{[A-Z][A-Z0-9_]*\}|[A-Z][A-Z0-9_]*)")

#: The same interpolation with an *empty* fallback (``${NAME:-}`` or
#: ``${NAME-}``). Compose substitutes ``""``, exactly as it does for a variable
#: that is not set, so the shape writes no value of its own.
EMPTY_DEFAULT_INTERPOLATION = re.compile(r"\$\{[A-Z][A-Z0-9_]*(?::?-)\}")

#: One leading YAML node property on a value: an anchor (``&name``) or a tag
#: (``!!str``, ``!foo``), followed by the value the token applies to. Compose
#: parses the property away and interpolates the rest, so the token itself
#: writes nothing. A node may carry an anchor and a tag at once, in either
#: order, so the caller peels tokens until none is left rather than assuming one.
LEADING_NODE_PROPERTY = re.compile(r"(?P<property>[&!][^\s]*)\s+(?P<value>.*)", re.DOTALL)

#: One anchor (``&a``) or tag (``!!str``, ``!foo``) token on its own. An anchor
#: name ends at whitespace or at the ``:`` indicator, exactly as compose ends it,
#: so ``&a:hunter2`` is the token ``&a`` in front of the value ``:hunter2``. A
#: tag suffix may carry colons and equals signs, so a tag ends at whitespace
#: only; the verbatim ``!<…>`` tag ends at its ``>``.
NODE_PROPERTY_PATTERN = r"(?:!<[^<>]*>|![^\s]*|&[^\s:]*)"

#: A written value that is nothing but YAML node properties: one or more anchor
#: (``&a``) or tag (``!!str``, ``!foo``) tokens with no node behind them and no
#: text glued to a token. Compose resolves such a value to ``""`` or to null, so
#: it writes no credential; the same fail-closed pass-through a bare ``KEY:``
#: gets.
NODE_PROPERTY_ONLY = re.compile(rf"{NODE_PROPERTY_PATTERN}(?:\s+{NODE_PROPERTY_PATTERN})*")

#: One anchor definition written on a single line: the ``&name`` token and the node
#: it decorates. The name has to end at whitespace or the line end, so a token
#: glued to a value (``&a:hunter2``) is not read as a definition of ``a``.
ANCHOR_DEFINITION = re.compile(r"(?<![*&\w])&(?P<name>\w[\w-]*)(?=\s|$)(?:\s+(?P<node>.*))?$")

#: A YAML alias used as the whole written value: ``*name``.
ALIAS_VALUE = re.compile(r"\*(?P<name>\w[\w-]*)")

#: An anchor definition that writes a literal. An environment entry that aliases
#: it commits that literal: an alias names the definition in force above it, so a
#: later mention of the same name — a duplicate anchor or a token inside an
#: inline comment — does not change what the entry writes.
LITERAL_ANCHOR_DEFINITIONS = ('x-a: &tok "hunter2"',)

#: The credential entries that alias the literal anchor above, with the two other
#: credentials declared as bare interpolations so the report has no ``missing``
#: key to explain.
LITERAL_ANCHOR_ENTRIES = (
    "SRH_TOKEN: *tok",
    "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
    "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
)

#: An immutable image reference: a lowercase 64-hex digest at the end of the name.
IMMUTABLE_IMAGE_SUFFIX = re.compile(r"@sha256:[0-9a-f]{64}$")

#: A mapping-form environment entry in the raw compose file (``KEY: value``).
#: The key may be quoted (``"KEY"`` or ``'KEY'``), which YAML reads the same as
#: the bare form. The value is optional: ``KEY:`` passes the shell environment
#: through.
_COMPOSE_MAPPING_ENTRY = re.compile(
    r"""^\s+(?P<key>"[A-Z][A-Z0-9_]*"|'[A-Z][A-Z0-9_]*'|[A-Z][A-Z0-9_]*)\s*:\s*(?P<value>.*)$"""
)

#: The line that opens an ``environment:`` flow mapping: ``environment: {…}``.
#: The body runs to the last ``}`` on the closing line, so an interpolated
#: value's own braces (``"${NAME}"``) stay inside it.
_COMPOSE_FLOW_ENVIRONMENT = re.compile(r"^\s*environment\s*:\s*\{(?P<body>.*)$")

#: The last ``}`` that closes a flow mapping, optionally followed by a comment.
#: ``DOTALL`` lets the same pattern close a mapping that spans several lines.
_COMPOSE_FLOW_CLOSING = re.compile(r"^(?P<body>.*)\}\s*(?:#.*)?$", re.DOTALL)

#: Any YAML list item (``- item``); quoting is stripped before the entry is read.
_COMPOSE_LIST_ITEM = re.compile(r"^\s*-\s*(?P<item>.+?)\s*$")

#: An uppercase environment variable, optionally assigned: ``KEY`` or ``KEY=value``.
_ENVIRONMENT_KEY_ENTRY = re.compile(r"(?P<key>[A-Z][A-Z0-9_]*)(?:=(?P<value>.*))?")

#: A service key directly under the top-level ``services:`` table (two spaces in).
_COMPOSE_SERVICE_KEY = re.compile(r"^  (?P<name>[a-z0-9][a-z0-9._-]*):\s*$")

#: An inline comment after a value; whitespace-separated so a ``#`` in a URL stays.
_INLINE_COMMENT = re.compile(r"\s+#.*$")

#: An ``<angle-bracketed>`` placeholder, as ``.env.example`` writes its values.
_PLACEHOLDER_SEGMENT = re.compile(r"<[^<>]+>")

#: The characters YAML uses to quote a scalar; one matching pair may wrap a value.
_QUOTE_CHARACTERS = frozenset({'"', "'"})

#: The only process variables a compose resolution needs from the caller. Passing
#: these two alone keeps a developer's ``COMPOSE_FILE`` or credential shell
#: exports from changing a synthetic resolution.
RESOLUTION_PASSTHROUGH_VARIABLES = ("PATH", "HOME")

COMPOSE_TIMEOUT_SECONDS = 120


def _read(path: Path) -> str:
    """Read a repository artefact as text.

    Args:
        path: File to read.

    Returns:
        The file contents.

    """
    assert path.is_file(), f"{path.name} must exist"
    return path.read_text(encoding="utf-8")


def _resolve_compose(
    directory: Path, environment: Mapping[str, str] | None = None
) -> Mapping[str, object]:
    """Resolve a compose file into its normalised JSON document.

    Args:
        directory: Directory that holds ``docker-compose.yml`` and is the
            compose project directory.
        environment: Process environment for the resolution; ``None`` inherits
            the caller's environment.

    Returns:
        The resolved compose document.

    """
    compose_file = directory / "docker-compose.yml"
    docker = shutil.which("docker")

    assert compose_file.is_file(), f"docker-compose.yml must exist in {directory}"
    assert docker is not None, "docker must be installed to resolve the compose file"
    # Every profile is enabled: the default profile drops a service behind
    # ``profiles:`` out of the resolved document, and every pin in this module
    # reads that document.
    result = subprocess.run(
        [docker, "compose", "--profile", ALL_PROFILES, "config", "--format", "json"],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=COMPOSE_TIMEOUT_SECONDS,
        check=False,
        env=None if environment is None else dict(environment),
    )

    assert result.returncode == 0, (
        f"docker compose config must resolve docker-compose.yml in {directory}; "
        f"exit={result.returncode}\nSTDERR:\n{result.stderr}"
    )
    document = json.loads(result.stdout)
    assert isinstance(document, Mapping), "docker compose config must print a JSON object"
    return cast("Mapping[str, object]", document)


def _compose_config(repo_root: Path) -> Mapping[str, object]:
    """Resolve the repository's compose file in place.

    Args:
        repo_root: Repository root.

    Returns:
        The resolved compose document.

    """
    return _resolve_compose(repo_root)


def _compose_config_without_environment(tmp_path: Path, repo_root: Path) -> Mapping[str, object]:
    """Resolve a copy of the compose file from a directory with no ``.env``.

    The repository root may hold a developer's own ``.env``, and CI seeds one
    from the template before the integration layer runs, so a resolution that
    proves the no-``.env`` path has to happen outside that directory. The copy
    is byte-identical; only the project directory, and therefore the implicit
    ``.env`` lookup, differs.

    Args:
        tmp_path: Empty directory to resolve the copy in.
        repo_root: Repository root that holds the compose file.

    Returns:
        The resolved compose document.

    """
    source = repo_root / "docker-compose.yml"
    destination = tmp_path / "docker-compose.yml"
    shutil.copyfile(source, destination)

    assert not (tmp_path / ".env").exists(), f"the probe directory must not hold a .env: {tmp_path}"
    # The ambient shell must not supply what the missing .env would have.
    environment = {
        name: value for name, value in os.environ.items() if name not in CREDENTIAL_SOURCE_VARIABLES
    }
    return _resolve_compose(tmp_path, environment)


def _services(document: Mapping[str, object]) -> Mapping[str, object]:
    """Return the resolved ``services`` table.

    Args:
        document: Resolved compose document.

    Returns:
        The services table.

    """
    services = document.get("services")

    assert isinstance(services, Mapping), "docker-compose.yml must declare services"
    return cast("Mapping[str, object]", services)


def _service(services: Mapping[str, object], name: str) -> Mapping[str, object]:
    """Return one resolved service definition.

    Args:
        services: Resolved services table.
        name: Service key.

    Returns:
        The service definition.

    """
    assert name in services, f"docker-compose.yml must declare the {name!r} service"
    definition = services[name]

    assert isinstance(definition, Mapping), f"the {name!r} service must be a mapping"
    return cast("Mapping[str, object]", definition)


def _published_ports(definition: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Return the resolved published ports of one service.

    Args:
        definition: Resolved service definition.

    Returns:
        One mapping per published port; empty when the service publishes none.

    """
    ports = definition.get("ports")
    if ports is None:
        return []
    assert isinstance(ports, list), f"a resolved ports block must be a list, got {ports!r}"
    resolved = [cast("Mapping[str, object]", port) for port in ports if isinstance(port, Mapping)]

    assert len(resolved) == len(ports), f"each resolved port must be a mapping, got {ports!r}"
    return resolved


def _environment(definition: Mapping[str, object]) -> Mapping[str, str | None]:
    """Return the resolved environment of one service.

    A pass-through entry whose variable is unset outside the stack resolves to
    ``None``; an interpolation from a missing ``.env`` resolves to ``""``. Both
    mean that no value is committed here.

    Args:
        definition: Resolved service definition.

    Returns:
        The environment as a mapping of variable name to resolved value.

    """
    environment = definition.get("environment")

    assert isinstance(environment, Mapping), (
        f"the service must declare an environment mapping, got {environment!r}"
    )
    return cast("Mapping[str, str | None]", environment)


def _flow_mapping_assignments(body: str) -> list[tuple[str, str]]:
    """Split one YAML flow mapping into its ``(name, written value)`` entries.

    The body may span several lines and carry a comment on any of them, because
    YAML flow collections are not line-bound. A comma inside a quoted scalar
    separates nothing, and a quoted key names the same variable as a bare one.

    Args:
        body: The text between the braces of ``environment: {…}``.

    Returns:
        The entries whose name is an uppercase environment variable, in order.

    """
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    in_comment = False
    for character in body:
        if in_comment:
            in_comment = character != "\n"
        elif quote is not None:
            current.append(character)
            if character == quote:
                quote = None
        elif character in _QUOTE_CHARACTERS:
            quote = character
            current.append(character)
        elif character == "#" and (not current or current[-1] in " \t\n"):
            in_comment = True
        elif character == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(character)
    items.append("".join(current))

    assignments: list[tuple[str, str]] = []
    for item in items:
        name, separator, value = item.partition(":")
        key = _unquote(name.strip())
        if separator != ":" or _ENVIRONMENT_KEY_ENTRY.fullmatch(key) is None:
            continue
        assignments.append((key, value.strip()))
    return assignments


def _compose_environment_assignments(text: str) -> list[tuple[str, str]]:
    """Parse the environment entries written in a compose file.

    Read as text, not as YAML: the pin is about what is written on the line, and
    a resolved document has already replaced an interpolation with its value.
    The shapes read here are a block mapping entry (``KEY: value`` or ``KEY:``,
    the key bare or quoted), a block list entry (``- KEY``, ``- KEY=value``,
    quoted or not) and a flow mapping that opens on the ``environment:`` line
    (``environment: {KEY: value, …}``), whether it fits on one line, spans
    several lines, quotes its keys or is followed by a comment. Shapes compose
    accepts that this pin does not read include a flow collection that opens on
    the line after ``environment:``, even when it carries an anchor there, a
    flow sequence (``environment: [KEY, …]``), and a flow collection that opens
    on the ``environment:`` line behind an anchor or a tag
    (``environment: &env {…}``, ``environment: !!map {…}``). An ``env_file:``
    reference writes no value at this level and is not parsed, and so does a
    ``!reset``/``!override`` tag that replaces the whole ``environment:`` value.
    Neither is an alias or a merge key used as the whole ``environment:`` value.
    An alias used as a credential *value* is read and reported: the ``&name
    VALUE`` definition it names is looked up in the same file — an inline comment
    never defines one — and the node behind the anchor decides, so
    ``SRH_TOKEN: *tok`` is an offender exactly when ``x-token: &tok "literal"``
    is and is accepted when that node writes no value (``&tok ""``,
    ``&tok "${NAME:-}"``, or a bare ``&tok``). An alias whose definition is not
    written on one line — no definition at all, a node continued on the next
    line, or a name defined more than once — is not resolved and is reported as
    written, so it fails closed. A tag in front of a credential *value*
    is read the same way: every leading anchor or tag token is peeled and the
    value behind them decides, so ``SRH_TOKEN: !override "literal"`` is an
    offender exactly as that literal would be, while a value that is only those
    tokens (``SRH_TOKEN: !reset``) has no node behind it and writes nothing.

    A block mapping entry's value is folded the way YAML folds it: a following
    line indented deeper than the key, and not a mapping entry of its own,
    continues the scalar, so ``KEY:`` with ``"literal"`` below it is read as that
    literal, and a token-only value continues in whatever follows the tokens.

    Args:
        text: Contents of ``docker-compose.yml``.

    Returns:
        The ``(name, written value)`` entries in file order, comments and blanks
        removed. The value is the empty string when the file writes none, which
        is a pass-through and not a committed empty value.

    """
    assignments: list[tuple[str, str]] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        index += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        flow = _COMPOSE_FLOW_ENVIRONMENT.match(line)
        if flow is not None:
            # The mapping may continue on the following lines, so the closing
            # brace is looked for before the body is read: a continuation line
            # carries a trailing comma that the block-mapping pattern would
            # otherwise keep in the value as if it were written text.
            body = flow.group("body")
            closing = _COMPOSE_FLOW_CLOSING.match(body)
            while closing is None and index < len(lines):
                body = f"{body}\n{lines[index].rstrip()}"
                index += 1
                closing = _COMPOSE_FLOW_CLOSING.match(body)
            if closing is not None:
                assignments.extend(_flow_mapping_assignments(closing.group("body")))
            continue
        entry = _COMPOSE_MAPPING_ENTRY.match(line)
        if entry is not None:
            value = _INLINE_COMMENT.sub("", entry.group("value") or "").strip()
            value, index = _fold_continuation(value, lines, index, len(line) - len(line.lstrip()))
            assignments.append((_unquote(entry.group("key")), value))
            continue
        item = _COMPOSE_LIST_ITEM.match(line)
        if item is None:
            continue
        name, separator, value = _unquote(item.group("item")).partition("=")
        key = name.strip()
        if _ENVIRONMENT_KEY_ENTRY.fullmatch(key) is None:
            continue
        written = _INLINE_COMMENT.sub("", value).strip() if separator == "=" else ""
        assignments.append((key, written))
    return assignments


def _fold_continuation(
    value: str, lines: Sequence[str], index: int, indent: int
) -> tuple[str, int]:
    """Fold a value continued on the following, more-indented lines.

    YAML folds a line indented deeper than its key into the scalar that key
    writes, so a credential written as ``KEY:`` — or behind anchor or tag tokens
    — with its value on the next line commits that value. The continuation runs
    while the lines stay deeper than the key and are not mapping entries of
    their own; a blank or comment line between the two is skipped.

    Args:
        value: The value written on the key's own line.
        lines: The file's lines.
        index: Position of the first line after the key's line.
        indent: The key line's indentation.

    Returns:
        The folded value and the position of the first line not folded in.

    """
    while index < len(lines):
        candidate = lines[index].rstrip()
        if not candidate.strip() or candidate.lstrip().startswith("#"):
            index += 1
            continue
        if len(candidate) - len(candidate.lstrip()) <= indent:
            break
        if _COMPOSE_MAPPING_ENTRY.match(candidate) is not None:
            break
        value = f"{value} {_INLINE_COMMENT.sub('', candidate.strip()).strip()}".strip()
        index += 1
    return value, index


def _unquote(value: str) -> str:
    """Strip one matching pair of single or double quotes from a scalar.

    Args:
        value: The scalar as written.

    Returns:
        The scalar without its outer quotes, when it is wrapped in one pair.

    """
    if len(value) >= 2 and value[0] == value[-1] and value[0] in _QUOTE_CHARACTERS:
        return value[1:-1]
    return value


def _is_bare_interpolation(value: str) -> bool:
    """Report whether a written value is one bare ``$NAME`` interpolation.

    YAML quoting is a no-op for an interpolation: ``"${NAME}"`` and
    ``'${NAME}'`` parse to the same scalar, and compose interpolates that
    scalar, so neither commits a value. The unbraced ``$NAME`` form is the same
    interpolation to compose and commits nothing either.

    Args:
        value: The value as written after ``:`` or ``=``.

    Returns:
        True when the value is a bare interpolation with no default or literal.

    """
    return BARE_INTERPOLATION.fullmatch(_unquote(value.strip())) is not None


def _peel_node_property(value: str) -> str:
    """Strip every leading YAML anchor or tag token from a written value.

    ``SRH_TOKEN: &a "${NAME}"``, ``SRH_TOKEN: !!str "${NAME}"`` and
    ``SRH_TOKEN: !!str &a "${NAME}"`` are the same scalar to YAML: the anchor and
    the tag decorate the node, they are not part of its content, so compose
    interpolates the value that follows them. YAML lets one node carry an anchor
    and a tag at once, in either order, so every leading token is peeled and the
    caller only ever sees the value behind them.

    Args:
        value: The value as written after ``:`` or ``=``.

    Returns:
        The value without its leading anchor and tag tokens; unchanged when the
        value carries none.

    """
    scalar = value.strip()
    while True:
        match = LEADING_NODE_PROPERTY.match(scalar)
        if match is None:
            return scalar
        scalar = cast("str", match.group("value")).strip()


def _writes_no_value(value: str) -> bool:
    """Report whether a written value commits nothing of its own.

    A bare interpolation and an interpolation with an *empty* fallback both
    resolve to ``""`` when the variable is not set: compose reads ``${NAME:-}``
    as "no default", so neither shape can seed a working credential. Any other
    default, and any non-empty literal, supplies a value. A written *empty*
    scalar (``KEY: ""`` or ``KEY: ''``) writes nothing either: compose strips the
    quotes and resolves ``""``, so it seeds no credential where a sentinel word
    would.

    The value may carry any number of leading YAML anchor (``&a``) or tag
    (``!!str``, ``!foo``) tokens, in either order. Those tokens decorate the node
    rather than contributing to its content, so compose resolves
    ``SRH_TOKEN: !!str &a "${NAME}"`` to ``""`` exactly as it does the
    undecorated form. A value that is *only* such tokens — ``SRH_TOKEN: &a``,
    ``SRH_TOKEN: !!str`` — has no node behind them and writes nothing either. A
    token ends where compose ends it: an anchor name at whitespace or at a ``:``,
    a tag at whitespace (the verbatim ``!<…>`` tag at its ``>``). So
    ``SRH_TOKEN: &a:hunter2`` is the token ``&a`` in front of the value
    ``:hunter2`` and writes a literal rather than nothing. What is behind the
    tokens is still judged on its own, because compose resolves a default or a
    literal there too.

    An alias (``KEY: *tok``) never reaches this predicate as an alias: the caller
    resolves it to the node its anchor defines, so an alias is judged exactly as
    that node would be.

    Args:
        value: The value as written after ``:`` or ``=``, with any alias already
            resolved.

    Returns:
        True when the value is a written empty scalar, one bare interpolation or
        one interpolation whose ``:-``/``-`` fallback is empty, behind any number
        of anchor and tag tokens, or is nothing but those tokens.

    """
    scalar = _peel_node_property(value)
    if NODE_PROPERTY_ONLY.fullmatch(scalar) is not None:
        return True
    if not _unquote(scalar):
        return True
    if _is_bare_interpolation(scalar):
        return True
    return EMPTY_DEFAULT_INTERPOLATION.fullmatch(_unquote(scalar)) is not None


def _anchor_node(lines: Sequence[str], index: int, line: str, match: re.Match[str]) -> str | None:
    """Return the node written by one anchor definition.

    A definition's node is the rest of its own line, with an inline comment
    removed. A definition with nothing after the token may still have a node: YAML
    lets it continue on a following, more-indented line. This pin reads one line
    at a time, so that node is not read — the definition reports ``None`` and the
    alias that names it is reported as written, which keeps the shape fail-closed.

    Args:
        lines: The file's lines.
        index: Position of the definition's line in ``lines``.
        line: The definition's line, right-stripped.
        match: The anchor definition matched on that line.

    Returns:
        The node as written, ``""`` when the definition writes no node at all, and
        ``None`` when the node is not written on the definition's own line.

    """
    node = _INLINE_COMMENT.sub("", cast("str", match.group("node") or "")).strip()
    if node:
        return node
    indent = len(line) - len(line.lstrip())
    for raw_line in lines[index + 1 :]:
        candidate = raw_line.rstrip()
        if not candidate.strip() or candidate.lstrip().startswith("#"):
            continue
        return None if len(candidate) - len(candidate.lstrip()) > indent else ""
    return ""


def _anchor_definitions(text: str) -> dict[str, str | None]:
    """Read every ``&name`` anchor definition written on one line of the file.

    Compose replaces an alias with the node its anchor decorates, so the pin has
    to see that node to judge an alias entry by what compose commits. Definitions
    are read as text from the whole file, because YAML requires the anchor before
    the alias and a file is free to define it anywhere above.

    Args:
        text: Contents of ``docker-compose.yml``.

    Returns:
        One entry per anchor name: the node as written, ``""`` for a definition
        with no node, and ``None`` for a node this pin does not read or a name
        the file defines more than once. An inline comment defines nothing, so it
        is removed before the line is read. An anchor defined below the alias
        that names it is resolved too, which cannot let a value through because
        compose rejects such a file outright. A reused name is ambiguous: compose
        resolves the nearest definition above the alias, and this pin does not
        track position, so the alias is reported as written instead of judged by
        a node compose may not use.

    """
    definitions: dict[str, str | None] = {}
    seen: set[str] = set()
    lines = text.splitlines()
    for index, raw_line in enumerate(lines):
        line = _INLINE_COMMENT.sub("", raw_line.rstrip())
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        for match in ANCHOR_DEFINITION.finditer(line):
            name = cast("str", match.group("name"))
            if name in seen:
                definitions[name] = None
                continue
            seen.add(name)
            definitions[name] = _anchor_node(lines, index, line, match)
    return definitions


def _alias_node(value: str, definitions: Mapping[str, str | None]) -> str:
    """Return the node an alias names, or the value as written.

    Args:
        value: The value as written after ``:`` or ``=``.
        definitions: Every anchor definition the file writes.

    Returns:
        The node the alias names, or the value unchanged when it is not an alias
        or its definition is not read. An unresolved alias stays visible, so the
        caller reports it as written instead of accepting a value it never read.

    """
    scalar = _peel_node_property(value)
    match = ALIAS_VALUE.fullmatch(scalar)
    if match is None:
        return value
    node = definitions.get(cast("str", match.group("name")))
    return value if node is None else node


def _credential_report(text: str) -> tuple[list[str], list[str]]:
    """Report the credential pin's verdict over a compose file's text.

    An alias entry is judged by the node its ``&name`` anchor defines, because
    that node is what compose commits; the report always quotes the entry as
    written. An alias this pin cannot resolve is reported as written, so an
    unread value is never accepted.

    Args:
        text: Contents of ``docker-compose.yml``.

    Returns:
        ``(missing, offenders)``: the credential keys the file never passes, and
        the entries that write a value of their own.

    """
    assignments = _compose_environment_assignments(text)
    definitions = _anchor_definitions(text)
    declared = {key for key, _ in assignments}
    missing = [key for key in CREDENTIAL_ENVIRONMENT_KEYS if key not in declared]
    offenders = [
        f"{key}: {value}"
        for key, value in assignments
        if key in CREDENTIAL_ENVIRONMENT_KEYS
        and value.strip()
        and not _writes_no_value(_alias_node(value, definitions))
    ]
    return missing, offenders


def _template_assignments(text: str) -> list[tuple[str, str]]:
    """Parse ``NAME=VALUE`` lines from an environment template.

    Args:
        text: Contents of ``.env.example``.

    Returns:
        The assignments in file order, without comments or blank lines.

    """
    assignments: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")

        assert separator == "=", f".env.example line is not a NAME=VALUE assignment: {raw_line!r}"
        assignments.append((name.strip(), value.strip()))
    return assignments


def _template_value(value: str) -> str:
    """Normalise a template value the way compose's env parser reads it.

    Compose strips an unquoted `` #…`` inline comment and one matching pair of
    surrounding quotes before the value reaches the container, so a quoted or
    commented placeholder is still a placeholder and a quoted literal is still a
    literal.

    Args:
        value: The value as written after ``=``.

    Returns:
        The value without its inline comment and its outer quotes.

    """
    return _unquote(_INLINE_COMMENT.sub("", value).strip())


def _is_placeholder(value: str) -> bool:
    """Report whether a template value is a documented placeholder.

    The definition is the tightened one tests/unit/test_repo_standards.py pins
    for U7, applied to the value compose's env parser would read: empty, or
    exactly one ``<angle-bracketed>`` token once quoting and an inline comment
    are stripped. A named sentinel is not enough, because
    ``example-password-2026`` contains ``example`` and is still a working
    credential the stack would start with.

    Args:
        value: The value as written after ``=``.

    Returns:
        True when the value is a placeholder rather than a working value.

    """
    stripped = _template_value(value)
    return not stripped or _PLACEHOLDER_SEGMENT.fullmatch(stripped) is not None


def _template_report(text: str) -> tuple[list[str], list[str]]:
    """Report the template pin's verdict over an environment template.

    Args:
        text: Contents of ``.env.example``.

    Returns:
        ``(missing, offenders)``: the credentials the template never documents,
        and the entries whose value is not a placeholder.

    """
    assignments = dict(_template_assignments(text))
    missing = [key for key in TEMPLATE_CREDENTIAL_KEYS if key not in assignments]
    offenders = [
        f"{key}={assignments[key]}"
        for key in TEMPLATE_CREDENTIAL_KEYS
        if key in assignments and not _is_placeholder(assignments[key])
    ]
    return missing, offenders


def _loopback_offenders(services: Mapping[str, object]) -> list[str]:
    """Collect every published port that binds beyond the loopback interface.

    Args:
        services: Resolved services table.

    Returns:
        One readable entry per offending port; empty when all bind loopback.

    """
    return [
        (f"{name}: {port.get('published')}->{port.get('target')} host_ip={port.get('host_ip')!r}")
        for name, definition in services.items()
        if isinstance(definition, Mapping)
        for port in _published_ports(cast("Mapping[str, object]", definition))
        if port.get("host_ip") != LOOPBACK_ADDRESS
    ]


def _host_network_offenders(services: Mapping[str, object]) -> list[str]:
    """Collect every service that joins the host network namespace.

    A service in the host network namespace publishes no port entry at all, so
    the loopback pin cannot see it: its ports are reachable on every host
    interface by construction.

    Args:
        services: Resolved services table.

    Returns:
        One readable entry per offending service; empty when none uses it.

    """
    return [
        f"{name}: network_mode={definition.get('network_mode')!r}"
        for name, definition in services.items()
        if isinstance(definition, Mapping) and definition.get("network_mode") == HOST_NETWORK_MODE
    ]


def _compose_document(entries: Sequence[str]) -> str:
    """Build a minimal compose document whose only service declares ``entries``.

    The document is text, not a resolved file: these specs characterise the pin's
    verdict on each shape compose accepts, without editing the repository's own
    compose file.

    Args:
        entries: Environment entries, written as they would appear in the file.

    Returns:
        The compose document as text.

    """
    lines = [
        "services:",
        "  redis-http:",
        "    image: busybox",
        "    environment:",
        *(f"      {entry}" for entry in entries),
    ]
    return "\n".join(lines) + "\n"


def _compose_document_with_anchors(definitions: Sequence[str], entries: Sequence[str]) -> str:
    """Build a compose document whose environment entries may alias an anchor.

    YAML defines an anchor before the alias that names it, so the definitions are
    written above ``services:`` as top-level ``x-`` extension fields, which compose
    reads and then ignores as configuration.

    Args:
        definitions: Lines written at the top level, each defining one anchor.
        entries: Environment entries, written as they would appear in the file.

    Returns:
        The compose document as text.

    """
    return "".join(f"{definition}\n" for definition in definitions) + _compose_document(entries)


def _compose_flow_environment_document(token: str) -> str:
    """Build a compose document whose environment is one YAML flow mapping.

    Args:
        token: The value written for ``SRH_TOKEN`` inside the mapping.

    Returns:
        The compose document as text.

    """
    return (
        "services:\n"
        "  redis-http:\n"
        "    image: busybox\n"
        f"    environment: {{SRH_MODE: env, SRH_TOKEN: {token}, "
        'MINIO_ROOT_USER: "${MINIO_ROOT_USER}", '
        'MINIO_ROOT_PASSWORD: "${MINIO_ROOT_PASSWORD}"}\n'
    )


def _compose_document_with_flow_environment(entries: Sequence[str], comment: str = "") -> str:
    """Build a compose document whose ``environment:`` is one one-line flow mapping.

    Args:
        entries: Mapping entries, written as they appear between the braces.
        comment: Text to write as a comment after the closing brace.

    Returns:
        The compose document as text.

    """
    suffix = f"  # {comment}" if comment else ""
    return (
        "services:\n"
        "  redis-http:\n"
        "    image: busybox\n"
        f"    environment: {{{', '.join(entries)}}}{suffix}\n"
    )


def _compose_document_with_multiline_flow_environment(entries: Sequence[str]) -> str:
    """Build a compose document whose ``environment:`` flow mapping spans lines.

    One entry per line, each comma-terminated, with the closing brace on a line
    of its own: the layout a hand-wrapped ``environment:`` block takes.

    Args:
        entries: Mapping entries, one per line.

    Returns:
        The compose document as text.

    """
    body = "".join(f"      {entry},\n" for entry in entries)
    return f"services:\n  redis-http:\n    image: busybox\n    environment: {{\n{body}    }}\n"


def _resolution_environment() -> dict[str, str]:
    """Return a minimal environment for resolving a synthetic compose file.

    Returns:
        Only the process variables the docker CLI needs, so no ambient
        ``COMPOSE_*`` variable or shell credential can change the result.

    """
    return {
        name: os.environ[name] for name in RESOLUTION_PASSTHROUGH_VARIABLES if name in os.environ
    }


def _declared_service_names(text: str) -> list[str]:
    """Return the service keys declared under the top-level ``services:`` table.

    Read as text, so the pin can compare the file against its own resolution: a
    service behind ``profiles:`` is declared here, and with the default profile
    it is absent from the resolved document.

    Args:
        text: Contents of ``docker-compose.yml``.

    Returns:
        The declared service names in file order.

    """
    names: list[str] = []
    in_services = False
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            in_services = line.strip() == "services:"
            continue
        if not in_services:
            continue
        service = _COMPOSE_SERVICE_KEY.match(line)
        if service is not None:
            names.append(service.group("name"))
    return names


def _compose_profile_lines(profiles: Sequence[str] = ()) -> list[str]:
    """Render the ``profiles:`` block of a synthetic service.

    Args:
        profiles: Profile names the service is gated behind; empty for none.

    Returns:
        The lines to append to the service definition; empty when ungated.

    """
    if len(profiles) == 0:
        return []
    rendered = ", ".join(json.dumps(name) for name in profiles)
    return [f"    profiles: [{rendered}]"]


def _compose_document_with_host_network(service_name: str, profiles: Sequence[str] = ()) -> str:
    """Build a compose document whose only service joins the host network.

    Args:
        service_name: Key of the host-networked service.
        profiles: Profile names the service is gated behind; empty for none.

    Returns:
        The compose document as text.

    """
    return "\n".join(
        (
            "services:",
            f"  {service_name}:",
            "    image: busybox",
            f"    network_mode: {HOST_NETWORK_MODE}",
            *_compose_profile_lines(profiles),
            "",
        )
    )


def _compose_document_with_published_port(
    service_name: str, port: str, profiles: Sequence[str] = ()
) -> str:
    """Build a compose document whose only service publishes one port.

    Args:
        service_name: Key of the publishing service.
        port: The port mapping as it would be written in the file.
        profiles: Profile names the service is gated behind; empty for none.

    Returns:
        The compose document as text.

    """
    return "\n".join(
        (
            "services:",
            f"  {service_name}:",
            "    image: busybox",
            *_compose_profile_lines(profiles),
            "    ports:",
            f"      - {json.dumps(port)}",
            "",
        )
    )


#: The credential-free environment shapes compose accepts: each names all three
#: credentials and writes no value for any of them, so ``docker compose config``
#: resolves every one of them to ``""``. The text pin reads the file and reports
#: a missing credential for none of them; the resolution pin checks compose
#: agrees, so a shape accepted here that compose rejects or reads differently
#: cannot pass by construction.
CREDENTIAL_FREE_SHAPES = (
    pytest.param(
        _compose_document(
            (
                '"SRH_TOKEN": ${UPSTASH_REDIS_REST_TOKEN}',
                "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
                "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
            )
        ),
        id="quoted-key-block-mapping",
    ),
    pytest.param(
        _compose_document(
            (
                "'SRH_TOKEN': ${UPSTASH_REDIS_REST_TOKEN}",
                "'MINIO_ROOT_USER': ${MINIO_ROOT_USER}",
                "'MINIO_ROOT_PASSWORD': ${MINIO_ROOT_PASSWORD}",
            )
        ),
        id="single-quoted-keys-block-mapping",
    ),
    pytest.param(
        _compose_document(
            (
                '"SRH_TOKEN": ${UPSTASH_REDIS_REST_TOKEN}',
                '"MINIO_ROOT_USER": ${MINIO_ROOT_USER}',
                '"MINIO_ROOT_PASSWORD": ${MINIO_ROOT_PASSWORD}',
            )
        ),
        id="every-credential-key-quoted",
    ),
    pytest.param(
        _compose_document(
            (
                '"SRH_TOKEN": "${UPSTASH_REDIS_REST_TOKEN}"',
                '"MINIO_ROOT_USER": "${MINIO_ROOT_USER}"',
                '"MINIO_ROOT_PASSWORD": "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="quoted-keys-and-quoted-values",
    ),
    pytest.param(
        _compose_document(
            (
                "SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN:-}",
                "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
                "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
            )
        ),
        id="empty-default-block-mapping",
    ),
    pytest.param(
        _compose_document_with_flow_environment(
            (
                'SRH_TOKEN: "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: "${MINIO_ROOT_PASSWORD}"',
            ),
            comment="the shim reads this",
        ),
        id="flow-mapping-with-a-trailing-comment",
    ),
    pytest.param(
        _compose_document_with_flow_environment(
            (
                '"SRH_TOKEN": "${UPSTASH_REDIS_REST_TOKEN}"',
                '"MINIO_ROOT_USER": "${MINIO_ROOT_USER}"',
                '"MINIO_ROOT_PASSWORD": "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="flow-mapping-with-quoted-keys",
    ),
    pytest.param(
        _compose_document_with_multiline_flow_environment(
            (
                'SRH_TOKEN: "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="multi-line-flow-mapping",
    ),
    pytest.param(
        _compose_document(
            (
                'SRH_TOKEN: &a "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: &b "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: &c "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="anchor-tokens-on-the-values",
    ),
    pytest.param(
        _compose_document(
            (
                'SRH_TOKEN: !!str "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: !!str "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: !!str "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="tag-tokens-on-the-values",
    ),
    pytest.param(
        _compose_document(
            (
                'SRH_TOKEN: !foo "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: !foo "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: !foo "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="local-tag-tokens-on-the-values",
    ),
    pytest.param(
        _compose_document_with_flow_environment(
            (
                'SRH_TOKEN: &a "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: &b "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: &c "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="flow-mapping-with-anchored-values",
    ),
    pytest.param(
        _compose_document(
            (
                'SRH_TOKEN: !!str &a "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: !!str &b "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: !!str &c "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="stacked-tokens-on-the-values",
    ),
    pytest.param(
        _compose_document(
            (
                'SRH_TOKEN: &a !!str "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: &b !!str "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: &c !!str "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="stacked-tokens-anchor-first-on-the-values",
    ),
    pytest.param(
        _compose_document_with_flow_environment(
            (
                'SRH_TOKEN: &a !!str "${UPSTASH_REDIS_REST_TOKEN}"',
                'MINIO_ROOT_USER: &b !!str "${MINIO_ROOT_USER}"',
                'MINIO_ROOT_PASSWORD: &c !!str "${MINIO_ROOT_PASSWORD}"',
            )
        ),
        id="flow-mapping-with-stacked-tokens",
    ),
    pytest.param(
        _compose_document_with_anchors(
            ('x-token: &tok ""',),
            (
                "SRH_TOKEN: *tok",
                "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
                "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
            ),
        ),
        id="alias-to-an-empty-literal",
    ),
    pytest.param(
        _compose_document_with_anchors(
            ('x-token: &tok "${UPSTASH_REDIS_REST_TOKEN:-}"',),
            (
                "SRH_TOKEN: *tok",
                "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
                "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
            ),
        ),
        id="alias-to-an-empty-default",
    ),
    pytest.param(
        _compose_document_with_anchors(
            ("x-token: &tok ${UPSTASH_REDIS_REST_TOKEN}",),
            (
                "SRH_TOKEN: *tok",
                "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
                "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
            ),
        ),
        id="alias-to-a-bare-interpolation",
    ),
    pytest.param(
        _compose_document(
            (
                'SRH_TOKEN: ""',
                "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
                "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
            )
        ),
        id="empty-literal-value",
    ),
)


def test_every_published_port_binds_to_loopback(repo_root: Path) -> None:
    """No service may publish a port on an interface other than ``127.0.0.1``."""
    offenders = _loopback_offenders(_services(_compose_config(repo_root)))

    assert offenders == [], (
        "every published port must bind 127.0.0.1 so the stack is never reachable "
        f"off-host (conventions §9); these do not: {offenders}"
    )


def test_no_service_joins_the_host_network(repo_root: Path) -> None:
    """No resolved service may declare ``network_mode: host``.

    Host networking publishes every container port on every host interface
    without a ``ports`` entry, so it would slip past the loopback pin.
    """
    offenders = _host_network_offenders(_services(_compose_config(repo_root)))

    assert offenders == [], (
        "no service may declare network_mode: host, because host networking "
        "exposes every container port off-host without a published port entry "
        f"for the loopback pin to see (conventions §9): {offenders}"
    )


@pytest.mark.parametrize(
    "service_name",
    ["escape-hatch", "minio"],
    ids=["a-new-service", "a-backing-service"],
)
def test_a_host_networked_service_is_an_offender(service_name: str, tmp_path: Path) -> None:
    """A service with host networking and no ports is reported by name.

    A host-networked service carries no ``ports`` entry, so nothing else in this
    module would notice it: this is the only spec that can prove the pin bites.
    """
    compose_file = tmp_path / "docker-compose.yml"
    compose_file.write_text(_compose_document_with_host_network(service_name), encoding="utf-8")
    services = _services(_resolve_compose(tmp_path, _resolution_environment()))

    assert _host_network_offenders(services) == [f"{service_name}: network_mode='host'"]


def test_the_resolution_covers_every_service_the_file_declares(repo_root: Path) -> None:
    """Every service declared under ``services:`` must appear in the resolution.

    ``docker compose config`` resolves the default profile only, so a service
    behind ``profiles:`` drops out of the resolved document and every pin here
    goes blind to it. This membership pin is the backstop: if a future shape
    hides a service from the resolution again, it fails instead of passing.
    """
    declared = _declared_service_names(_read(repo_root / "docker-compose.yml"))
    resolved = _services(_compose_config(repo_root))

    assert declared, "docker-compose.yml must declare at least one service"
    missing = [name for name in declared if name not in resolved]

    assert missing == [], (
        "docker compose config must resolve every service the file declares, "
        "including the ones behind `profiles:`, because the port, host-network and "
        f"credential pins only see the resolved document: {missing}"
    )


def test_a_profiled_host_networked_service_is_an_offender(tmp_path: Path) -> None:
    """A host-networked service behind ``profiles:`` is resolved and reported.

    The default profile drops it from the document, so no pin would see a
    profiled escape hatch at all.
    """
    compose_file = tmp_path / "docker-compose.yml"
    compose_file.write_text(
        _compose_document_with_host_network("escape-hatch", profiles=("probe",)),
        encoding="utf-8",
    )
    services = _services(_resolve_compose(tmp_path, _resolution_environment()))

    assert _host_network_offenders(services) == ["escape-hatch: network_mode='host'"]


@pytest.mark.parametrize(
    ("port", "expected"),
    [
        ("0.0.0.0:8080:80", ["published-off-host: 8080->80 host_ip='0.0.0.0'"]),
        ("127.0.0.1:8080:80", []),
    ],
    ids=["off-loopback", "loopback"],
)
def test_a_profiled_published_port_is_judged_by_its_host_ip(
    port: str, expected: list[str], tmp_path: Path
) -> None:
    """A port behind ``profiles:`` is resolved, and only a non-loopback bind offends."""
    compose_file = tmp_path / "docker-compose.yml"
    compose_file.write_text(
        _compose_document_with_published_port("published-off-host", port, profiles=("probe",)),
        encoding="utf-8",
    )
    services = _services(_resolve_compose(tmp_path, _resolution_environment()))

    assert _loopback_offenders(services) == expected


def test_every_backing_service_publishes_a_port(repo_root: Path) -> None:
    """Each backing service must publish a port, so the loopback pin is not vacuous."""
    services = _services(_compose_config(repo_root))
    missing = [name for name in BACKING_SERVICES if not _published_ports(_service(services, name))]

    assert missing == [], (
        "these backing services publish no host port, which would let the loopback "
        f"pin pass by publishing nothing at all: {missing}"
    )


def test_credentials_carry_no_committed_fallback(repo_root: Path) -> None:
    """A credential variable must interpolate a bare name, with no default or literal."""
    missing, offenders = _credential_report(_read(repo_root / "docker-compose.yml"))

    assert missing == [], f"docker-compose.yml must pass these credentials: {missing}"
    assert offenders == [], (
        "a credential must interpolate a bare ${NAME} from .env: no ':-' default and "
        "no literal value, because either one is a committed credential "
        f"(conventions §9); these carry one: {offenders}"
    )


@pytest.mark.parametrize("document", CREDENTIAL_FREE_SHAPES)
def test_a_credential_free_shape_is_accepted(document: str) -> None:
    """A shape that names every credential and writes no value is accepted.

    Compose reads each of these as the same empty interpolation: a quoted key, a
    quoted value, an empty quoted scalar, a value behind one anchor or tag token
    or behind both at once, an alias whose anchor writes nothing, a comment after
    the flow mapping's closing brace, a flow mapping spread over several lines,
    and an empty ``:-`` default. Reporting one of them as a missing credential
    would pin a shape the file does pass.
    """
    assert _credential_report(document) == ([], [])


@pytest.mark.parametrize("document", CREDENTIAL_FREE_SHAPES)
def test_a_credential_free_shape_resolves_to_no_value(document: str, tmp_path: Path) -> None:
    """Compose resolves each accepted shape to an empty credential value.

    The text pin decides whether a shape commits a value; this pin checks the
    same claim against ``docker compose config``, so a shape the pin accepts but
    compose reads differently (or rejects outright) fails here instead of
    passing as a false negative.
    """
    (tmp_path / "docker-compose.yml").write_text(document, encoding="utf-8")
    services = _services(_resolve_compose(tmp_path, _resolution_environment()))
    environment = _environment(_service(services, "redis-http"))
    offenders = [
        f"{key}={environment.get(key)!r}"
        for key in CREDENTIAL_ENVIRONMENT_KEYS
        if environment.get(key) != ""
    ]

    assert offenders == [], (
        "without a .env every credential in this shape must resolve to no value, "
        f"so compose agrees with the text pin: {offenders}"
    )


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param("SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN}", ([], []), id="bare-mapping"),
        pytest.param(
            'SRH_TOKEN: "${UPSTASH_REDIS_REST_TOKEN}"',
            ([], []),
            id="double-quoted-mapping",
        ),
        pytest.param(
            "SRH_TOKEN: '${UPSTASH_REDIS_REST_TOKEN}'",
            ([], []),
            id="single-quoted-mapping",
        ),
        pytest.param('SRH_TOKEN: ""', ([], []), id="empty-double-quoted-literal"),
        pytest.param("SRH_TOKEN: ''", ([], []), id="empty-single-quoted-literal"),
        pytest.param(
            'SRH_TOKEN: "   "',
            ([], ['SRH_TOKEN: "   "']),
            id="whitespace-literal",
        ),
        pytest.param("SRH_TOKEN:", ([], []), id="null-mapping-pass-through"),
        pytest.param("SRH_TOKEN: &a", ([], []), id="anchor-only-value"),
        pytest.param("SRH_TOKEN: !!str", ([], []), id="tag-only-value"),
        pytest.param("SRH_TOKEN: !foo", ([], []), id="local-tag-only-value"),
        pytest.param("SRH_TOKEN: !reset", ([], []), id="reset-tag-only-value"),
        pytest.param("SRH_TOKEN: !override", ([], []), id="override-tag-only-value"),
        pytest.param("- SRH_TOKEN", ([], []), id="bare-list-pass-through"),
        pytest.param('- "SRH_TOKEN"', ([], []), id="double-quoted-list-pass-through"),
        pytest.param("- 'SRH_TOKEN'", ([], []), id="single-quoted-list-pass-through"),
        pytest.param(
            "SRH_TOKEN: $UPSTASH_REDIS_REST_TOKEN",
            ([], []),
            id="unbraced-mapping-interpolation",
        ),
        pytest.param(
            "- SRH_TOKEN=$UPSTASH_REDIS_REST_TOKEN",
            ([], []),
            id="unbraced-assigned-list-interpolation",
        ),
        pytest.param(
            "- SRH_TOKEN=${UPSTASH_REDIS_REST_TOKEN}",
            ([], []),
            id="assigned-list-interpolation",
        ),
        pytest.param(
            "SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN:-dev-token}",
            ([], ["SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN:-dev-token}"]),
            id="mapping-default",
        ),
        pytest.param(
            "- SRH_TOKEN=${UPSTASH_REDIS_REST_TOKEN:-dev-token}",
            ([], ["SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN:-dev-token}"]),
            id="list-default",
        ),
        pytest.param("SRH_TOKEN: dev-token", ([], ["SRH_TOKEN: dev-token"]), id="mapping-literal"),
        pytest.param("- SRH_TOKEN=dev-token", ([], ["SRH_TOKEN: dev-token"]), id="list-literal"),
        pytest.param(
            'SRH_TOKEN: "dev-token"',
            ([], ['SRH_TOKEN: "dev-token"']),
            id="quoted-mapping-literal",
        ),
        pytest.param(
            '"SRH_TOKEN": "dev-token"',
            ([], ['SRH_TOKEN: "dev-token"']),
            id="quoted-key-quoted-literal",
        ),
        pytest.param(
            '"SRH_TOKEN": ${UPSTASH_REDIS_REST_TOKEN:-dev-token}',
            ([], ["SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN:-dev-token}"]),
            id="quoted-key-mapping-default",
        ),
        pytest.param(
            'SRH_TOKEN: "${UPSTASH_REDIS_REST_TOKEN:-dev-token}"',
            ([], ['SRH_TOKEN: "${UPSTASH_REDIS_REST_TOKEN:-dev-token}"']),
            id="quoted-mapping-default",
        ),
        pytest.param(
            'SRH_TOKEN: &a "${UPSTASH_REDIS_REST_TOKEN:-}"',
            ([], []),
            id="anchor-empty-default",
        ),
        pytest.param(
            'SRH_TOKEN: &a "hunter2"',
            ([], ['SRH_TOKEN: &a "hunter2"']),
            id="anchor-literal",
        ),
        pytest.param(
            'SRH_TOKEN: !!str "hunter2"',
            ([], ['SRH_TOKEN: !!str "hunter2"']),
            id="tag-literal",
        ),
        pytest.param(
            'SRH_TOKEN: &a "${UPSTASH_REDIS_REST_TOKEN:-dev-token}"',
            ([], ['SRH_TOKEN: &a "${UPSTASH_REDIS_REST_TOKEN:-dev-token}"']),
            id="anchor-non-empty-default",
        ),
        pytest.param(
            'SRH_TOKEN: &a !!str "hunter2"',
            ([], ['SRH_TOKEN: &a !!str "hunter2"']),
            id="anchor-and-tag-literal",
        ),
        pytest.param(
            'SRH_TOKEN: !!str &a "hunter2"',
            ([], ['SRH_TOKEN: !!str &a "hunter2"']),
            id="tag-and-anchor-literal",
        ),
    ],
)
def test_credential_environment_verdict(entry: str, expected: tuple[list[str], list[str]]) -> None:
    """Each shape compose accepts is judged by what it writes, not how it is quoted.

    A shape that names the variable and commits nothing passes, whether it is a
    mapping interpolation, the same value in YAML quotes, a quoted key, a quoted
    empty scalar (``""`` or ``''``, which compose resolves to ``""``), or a bare
    list entry that passes the shell environment through. A shape that supplies a
    ``:-`` fallback or writes a non-empty literal is reported with the offending
    line.
    """
    entries = (
        entry,
        "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
        "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
    )

    assert _credential_report(_compose_document(entries)) == expected


def test_a_node_token_glued_to_a_value_is_reported() -> None:
    """A value glued to an anchor token is a literal, not a token-only value.

    ``NODE_PROPERTY_ONLY`` accepts any run of non-space characters behind an
    ``&``, so ``SRH_TOKEN: &a:hunter2`` is read as one token and accepted, while
    compose ends the anchor name at ``:`` and commits ``":hunter2"``. A token
    ends at whitespace — the boundary ``LEADING_NODE_PROPERTY`` already assumes —
    so whatever follows the token is a value and has to be judged as one.
    """
    document = _compose_document(
        (
            "SRH_TOKEN: &a:hunter2",
            "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
            "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
        )
    )

    missing, offenders = _credential_report(document)

    assert missing == [], (
        "the document declares both MinIO credentials on their own lines, so "
        f"neither may be reported missing: {missing}"
    )
    assert len(offenders) == 1, (
        "a value glued to an anchor token commits a literal, so exactly the "
        f"credential it writes must be reported: {offenders}"
    )
    assert "hunter2" in offenders[0], (
        f"the report must quote the value compose commits: {offenders[0]!r}"
    )


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param('SRH_TOKEN: &a\n        "hunter2"', id="anchor-token-then-a-literal"),
        pytest.param('SRH_TOKEN: !!str\n        "hunter2"', id="tag-token-then-a-literal"),
        pytest.param('SRH_TOKEN:\n        "hunter2"', id="null-then-a-literal"),
        pytest.param(
            'SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN}\n        "hunter2"',
            id="interpolation-then-a-literal",
        ),
    ],
)
def test_a_value_continued_on_the_next_line_is_read(entry: str) -> None:
    """A value on the following, more-indented line is what compose commits.

    The environment read is line-based, so a value continued below its key is
    never seen: the entry looks like a bare ``SRH_TOKEN:``, a null pass-through,
    a value that is only an anchor or tag token, or a bare interpolation, and
    passes. Compose folds the more-indented line into the scalar and commits it,
    so the folded value has to be judged like any other written value.
    """
    document = _compose_document(
        (
            entry,
            "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
            "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
        )
    )

    missing, offenders = _credential_report(document)

    assert missing == [], (
        "the document declares both MinIO credentials on their own lines, so "
        f"neither may be reported missing: {missing}"
    )
    assert len(offenders) == 1, (
        "the continuation carries the literal compose commits, so exactly that "
        f"entry must be reported: {offenders}"
    )
    assert "hunter2" in offenders[0], (
        f"the report must quote the value compose commits: {offenders[0]!r}"
    )


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(
            'SRH_TOKEN: &a\n        "${UPSTASH_REDIS_REST_TOKEN}"',
            id="anchor-token-then-an-interpolation",
        ),
        pytest.param(
            'SRH_TOKEN: &a\n        "${UPSTASH_REDIS_REST_TOKEN:-}"',
            id="anchor-token-then-an-empty-default",
        ),
    ],
)
def test_a_continued_empty_interpolation_stays_accepted(entry: str) -> None:
    """Reading the continuation must not turn a pass-through into an offender.

    Compose resolves both shapes to ``""``: the anchor decorates the folded
    interpolation, and the ``:-`` default is empty. Reading the next line
    therefore has to reach the same verdict as the one-line form does.
    """
    document = _compose_document(
        (
            entry,
            "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
            "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
        )
    )

    assert _credential_report(document) == ([], [])


def test_a_uri_tag_token_stays_accepted() -> None:
    """A ``!<uri>`` tag is one token even though the URI carries a colon.

    Compose resolves ``SRH_TOKEN: !<tag:yaml.org,2002:str>`` to ``""``: the tag
    decorates an empty scalar, so the shape writes no credential. A token
    boundary read as "ends at any colon" would split this tag and report a
    pass-through as an offender, so the shape stays pinned as accepted.
    """
    document = _compose_document(
        (
            "SRH_TOKEN: !<tag:yaml.org,2002:str>",
            "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
            "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
        )
    )

    assert _credential_report(document) == ([], [])


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("SRH_TOKEN: &a:hunter2", id="anchor-token-glued-to-a-literal"),
        pytest.param('SRH_TOKEN: &a\n        "hunter2"', id="anchor-token-then-a-literal"),
        pytest.param('SRH_TOKEN: !!str\n        "hunter2"', id="tag-token-then-a-literal"),
        pytest.param('SRH_TOKEN:\n        "hunter2"', id="null-then-a-literal"),
        pytest.param(
            'SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN}\n        "hunter2"',
            id="interpolation-then-a-literal",
        ),
    ],
)
def test_a_reported_value_resolves_to_a_committed_value_in_compose(
    entry: str, tmp_path: Path
) -> None:
    """Every entry the pin reports as an offender is a value compose commits.

    The text pin says these entries write a credential; this pin resolves the
    same document with ``docker compose config``, so the offender verdict is
    anchored to what compose really does instead of to the pin's own reading.
    Each of them resolves to a non-empty value, which is the only outcome that
    makes the entry an offender at all.
    """
    document = _compose_document(
        (
            entry,
            "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
            "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
        )
    )
    (tmp_path / "docker-compose.yml").write_text(document, encoding="utf-8")

    services = _services(_resolve_compose(tmp_path, _resolution_environment()))
    resolved = _environment(_service(services, "redis-http")).get("SRH_TOKEN")

    assert resolved is not None, (
        f"compose must commit a value here instead of passing the entry through: got {resolved!r}"
    )
    assert resolved != "", (
        "compose must commit a non-empty value here, because that is what makes "
        f"the entry an offender: got {resolved!r}"
    )


@pytest.mark.parametrize(
    ("definitions", "entry", "expected"),
    [
        pytest.param(
            'x-token: &tok "supersecretliteral"',
            "SRH_TOKEN: *tok",
            ([], ["SRH_TOKEN: *tok"]),
            id="alias-to-a-literal",
        ),
        pytest.param(
            'x-token: &tok "${UPSTASH_REDIS_REST_TOKEN:-dev-token}"',
            "SRH_TOKEN: *tok",
            ([], ["SRH_TOKEN: *tok"]),
            id="alias-to-a-non-empty-default",
        ),
        pytest.param(
            'x-token: &tok ""',
            "SRH_TOKEN: *tok",
            ([], []),
            id="alias-to-an-empty-literal",
        ),
        pytest.param(
            'x-token: &tok "${UPSTASH_REDIS_REST_TOKEN:-}"',
            "SRH_TOKEN: *tok",
            ([], []),
            id="alias-to-an-empty-default",
        ),
        pytest.param(
            "x-token: &tok ${UPSTASH_REDIS_REST_TOKEN}",
            "SRH_TOKEN: *tok",
            ([], []),
            id="alias-to-a-bare-interpolation",
        ),
        pytest.param(
            "x-token: &tok",
            "SRH_TOKEN: *tok",
            ([], []),
            id="alias-to-a-null-node",
        ),
        pytest.param(
            'x-token: &tok !!str ""',
            "SRH_TOKEN: *tok",
            ([], []),
            id="alias-to-a-tagged-empty-node",
        ),
        pytest.param(
            "",
            "SRH_TOKEN: *tok",
            ([], ["SRH_TOKEN: *tok"]),
            id="alias-with-no-definition",
        ),
        pytest.param(
            'x-token: &tok\n  "hunter2"',
            "SRH_TOKEN: *tok",
            ([], ["SRH_TOKEN: *tok"]),
            id="alias-to-a-node-continued-on-the-next-line",
        ),
    ],
)
def test_an_alias_as_a_credential_value_is_judged_by_the_node_it_names(
    definitions: str, entry: str, expected: tuple[list[str], list[str]]
) -> None:
    """An alias is judged by the node its anchor defines, not by the alias name.

    The alias itself writes nothing, so the ``&name VALUE`` definition it names
    decides what compose commits and therefore whether the entry is an offender.
    An empty literal, an empty ``:-`` default, a bare interpolation, a tagged
    empty node and a node that is nothing at all write nothing: the entry that
    aliases them passes. A literal or a non-empty default behind the anchor is
    reported, exactly as the written literal would be, and the report quotes the
    entry as written, not the node.

    An alias this pin cannot resolve is reported as written, which is the
    fail-closed direction: an undefined anchor is a file compose rejects, and a
    node continued on the next line is a value the pin has not read, so neither
    may pass as accepted.
    """
    entries = (
        entry,
        "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
        "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
    )

    assert _credential_report(_compose_document_with_anchors((definitions,), entries)) == expected


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param("", id="the-definition-in-force"),
        pytest.param('x-b: &tok ""\n', id="a-later-duplicate-anchor"),
        pytest.param(
            'x-b: whatever  # &tok ""\n',
            id="an-anchor-mentioned-in-a-later-inline-comment",
        ),
    ],
)
def test_an_alias_is_judged_by_the_definition_in_force(extra: str) -> None:
    """An alias is judged by the definition in force where it is used.

    The pin is about *which* ``&name`` definition decides, not about how the
    alias entry is worded: the entry stays ``SRH_TOKEN: *tok`` and only the node
    behind the name changes. YAML resolves an alias to the definition in force
    above it, so a duplicate anchor further down the file, or the same token
    mentioned inside an inline comment, must not replace the node the entry is
    judged by. An ambiguous name has to fail closed — reported as written —
    rather than be judged by a node compose never uses.
    """
    document = (
        _compose_document_with_anchors(LITERAL_ANCHOR_DEFINITIONS, LITERAL_ANCHOR_ENTRIES) + extra
    )

    missing, offenders = _credential_report(document)

    assert missing == [], f"the document must declare every credential: {missing}"
    assert len(offenders) == 1, (
        f"the alias must be judged by the definition in force, not the last mention: {offenders}"
    )
    assert "SRH_TOKEN" in offenders[0], f"the offending entry must name the key: {offenders[0]}"
    assert "*tok" in offenders[0], f"the offending entry must quote the alias: {offenders[0]}"


@pytest.mark.parametrize(
    "definitions",
    [
        pytest.param(
            ('x-a: &tok ""', 'x-b: whatever  # &tok "hunter2"'),
            id="a-mention-on-an-unrelated-line",
        ),
        pytest.param(
            ('x-a: &tok ""', 'x-b: &tok2 ""  # &tok "hunter2"'),
            id="a-mention-on-a-line-that-defines-another-anchor",
        ),
    ],
)
def test_an_anchor_mentioned_only_in_a_later_inline_comment_defines_nothing(
    definitions: tuple[str, ...],
) -> None:
    """An anchor named only after a ``#`` is comment text, not a definition.

    The definition in force writes no value, so the entry that aliases it writes
    nothing and must pass. A later line that mentions the same ``&name`` only
    inside an inline comment defines nothing: reading it as a second definition
    would make the name ambiguous and report a legitimate entry as an offender.
    The second row mentions the name in the comment of a line that also defines a
    different anchor, so the comment text may not leak into that definition
    either, as a node or as a name. Both documents are accepted, so the comment
    alone decides them.
    """
    document = _compose_document_with_anchors(definitions, LITERAL_ANCHOR_ENTRIES)

    missing, offenders = _credential_report(document)

    assert missing == [], f"the document must declare every credential: {missing}"
    assert offenders == [], (
        f"a comment mention defines nothing, so no entry writes a value: {offenders}"
    )


@pytest.mark.parametrize(
    ("definitions", "entry", "resolved"),
    [
        pytest.param(
            'x-token: &tok "supersecretliteral"',
            "SRH_TOKEN: *tok",
            "supersecretliteral",
            id="alias-to-a-literal",
        ),
        pytest.param('x-token: &tok ""', "SRH_TOKEN: *tok", "", id="alias-to-an-empty-literal"),
        pytest.param(
            'x-token: &tok "${UPSTASH_REDIS_REST_TOKEN:-}"',
            "SRH_TOKEN: *tok",
            "",
            id="alias-to-an-empty-default",
        ),
        pytest.param("x-token: &tok", "SRH_TOKEN: *tok", None, id="alias-to-a-null-node"),
        pytest.param(
            'x-token: &tok\n  "hunter2"',
            "SRH_TOKEN: *tok",
            "hunter2",
            id="alias-to-a-node-continued-on-the-next-line",
        ),
    ],
)
def test_an_alias_value_resolves_in_compose_as_the_pin_judges_it(
    definitions: str, entry: str, resolved: str | None, tmp_path: Path
) -> None:
    """Compose commits what the aliased node writes, which is what the pin reads.

    The text pin reports an alias entry by the node its anchor defines; this pin
    resolves the same document with ``docker compose config``, so a verdict that
    stops matching what compose commits fails here instead of passing silently.
    A node that is only a token resolves to ``None``, the same pass-through a
    bare ``KEY:`` gets.
    """
    entries = (
        entry,
        "MINIO_ROOT_USER: ${MINIO_ROOT_USER}",
        "MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}",
    )
    (tmp_path / "docker-compose.yml").write_text(
        _compose_document_with_anchors((definitions,), entries), encoding="utf-8"
    )

    services = _services(_resolve_compose(tmp_path, _resolution_environment()))
    environment = _environment(_service(services, "redis-http"))

    assert environment.get("SRH_TOKEN") == resolved


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param("", id="the-definition-in-force"),
        pytest.param('x-b: &tok ""\n', id="a-later-duplicate-anchor"),
        pytest.param(
            'x-b: whatever  # &tok ""\n',
            id="an-anchor-mentioned-in-a-later-inline-comment",
        ),
    ],
)
def test_the_definition_in_force_is_the_node_compose_resolves(extra: str, tmp_path: Path) -> None:
    """Compose resolves every one of these documents to the literal above them.

    Each document carries the same alias entry, so the text pin says each is an
    offender; this pin resolves the same document with ``docker compose config``,
    so the verdict is anchored to what compose really does instead of to the
    pin's own reading. A duplicate anchor below the alias and an anchor mentioned
    inside an inline comment both leave compose resolving ``hunter2``, which is
    the literal the entry commits.
    """
    document = (
        _compose_document_with_anchors(LITERAL_ANCHOR_DEFINITIONS, LITERAL_ANCHOR_ENTRIES) + extra
    )
    (tmp_path / "docker-compose.yml").write_text(document, encoding="utf-8")

    services = _services(_resolve_compose(tmp_path, _resolution_environment()))
    environment = _environment(_service(services, "redis-http"))

    assert environment.get("SRH_TOKEN") == "hunter2", (
        f"compose must resolve the alias to the definition in force: got {environment!r}"
    )


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        pytest.param('"${UPSTASH_REDIS_REST_TOKEN}"', ([], []), id="quoted-interpolation"),
        pytest.param("$UPSTASH_REDIS_REST_TOKEN", ([], []), id="unbraced-interpolation"),
        pytest.param('"dev-token"', ([], ['SRH_TOKEN: "dev-token"']), id="quoted-literal"),
        pytest.param(
            "${UPSTASH_REDIS_REST_TOKEN:-dev-token}",
            ([], ["SRH_TOKEN: ${UPSTASH_REDIS_REST_TOKEN:-dev-token}"]),
            id="default",
        ),
    ],
)
def test_a_flow_mapping_environment_is_judged_by_what_it_writes(
    token: str, expected: tuple[list[str], list[str]]
) -> None:
    """A one-line flow mapping is the same pass-through as the block form.

    ``environment: {SRH_TOKEN: "${…}", …}`` commits nothing; a quoted literal or
    a ``:-`` default inside the same one-line block is still an offender, so the
    shape stops being a blind spot without loosening the pin.
    """
    assert _credential_report(_compose_flow_environment_document(token)) == expected


def test_a_multi_line_flow_mapping_is_judged_by_what_it_writes() -> None:
    """A value written inside a multi-line flow mapping is still an offender.

    Wrapping the same mapping over several lines must not turn a committed value
    into an accepted shape: only the layout changes, not what compose writes.
    """
    document = _compose_document_with_multiline_flow_environment(
        (
            'SRH_TOKEN: "dev-token"',
            'MINIO_ROOT_USER: "${MINIO_ROOT_USER}"',
            'MINIO_ROOT_PASSWORD: "${MINIO_ROOT_PASSWORD}"',
        )
    )

    assert _credential_report(document) == ([], ['SRH_TOKEN: "dev-token"'])


def test_missing_environment_file_leaves_credentials_unset(tmp_path: Path, repo_root: Path) -> None:
    """With no ``.env``, the credentials resolve to no value and not to a default.

    An interpolation from a missing variable resolves to ``""``; a pass-through
    entry resolves to ``None``. Both fail closed; any other value is committed.
    """
    services = _services(_compose_config_without_environment(tmp_path, repo_root))
    offenders: list[str] = []

    for service_name, key in (
        ("redis-http", "SRH_TOKEN"),
        ("minio", "MINIO_ROOT_USER"),
        ("minio", "MINIO_ROOT_PASSWORD"),
    ):
        environment = _environment(_service(services, service_name))

        assert key in environment, f"the {service_name!r} service must pass {key} through"
        value = environment[key]
        if value is not None and value != "":
            offenders.append(f"{service_name}.{key}={value!r}")

    assert offenders == [], (
        "without a .env the credentials must resolve to no value, so a "
        f"committed fallback is the only way to get a working value: {offenders}"
    )


def test_minio_image_is_pinned_by_digest(repo_root: Path) -> None:
    """The MinIO image must end in a ``@sha256:<64 lowercase hex>`` digest."""
    image = _service(_services(_compose_config(repo_root)), "minio").get("image")

    assert isinstance(image, str) and image, "the minio service must declare an image"
    assert IMMUTABLE_IMAGE_SUFFIX.search(image), (
        "the minio image must be referenced by digest, because a mutable tag lets "
        f"the binary change under the stack: got {image!r}"
    )


def test_environment_template_documents_the_minio_credentials(repo_root: Path) -> None:
    """``.env.example`` must document both MinIO credentials as placeholders."""
    missing, offenders = _template_report(_read(repo_root / ".env.example"))

    assert missing == [], (
        "docker compose reads these from .env and fails closed without them, so the "
        f"template must document them (conventions §9): {missing}"
    )
    assert offenders == [], (
        ".env.example must hold names and placeholders only, never a working "
        f"credential: {offenders}"
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param(
            {
                "MINIO_ROOT_USER": "<minio-root-user>",
                "MINIO_ROOT_PASSWORD": "<minio-root-password>",
            },
            ([], []),
            id="angle-bracketed",
        ),
        pytest.param(
            {"MINIO_ROOT_USER": "", "MINIO_ROOT_PASSWORD": ""},
            ([], []),
            id="empty",
        ),
        pytest.param(
            {
                "MINIO_ROOT_USER": '"<minio-root-user>"',
                "MINIO_ROOT_PASSWORD": "'<minio-root-password>'",
            },
            ([], []),
            id="quoted-placeholders",
        ),
        pytest.param(
            {
                "MINIO_ROOT_USER": "<minio-root-user>",
                "MINIO_ROOT_PASSWORD": "<minio-root-password>  # choose a strong one",
            },
            ([], []),
            id="commented-placeholder",
        ),
        pytest.param(
            {
                "MINIO_ROOT_USER": "<minio-root-user>",
                "MINIO_ROOT_PASSWORD": '"example-password-2026"',
            },
            ([], ['MINIO_ROOT_PASSWORD="example-password-2026"']),
            id="quoted-sentinel-password",
        ),
        pytest.param(
            {"MINIO_ROOT_USER": "<minio-root-user>"},
            (["MINIO_ROOT_PASSWORD"], []),
            id="missing-password",
        ),
        pytest.param(
            {
                "MINIO_ROOT_USER": "<minio-root-user>",
                "MINIO_ROOT_PASSWORD": "example-password-2026",
            },
            ([], ["MINIO_ROOT_PASSWORD=example-password-2026"]),
            id="sentinel-password",
        ),
        pytest.param(
            {
                "MINIO_ROOT_USER": "<minio-root-user>",
                "MINIO_ROOT_PASSWORD": "todo-secret-2026",
            },
            ([], ["MINIO_ROOT_PASSWORD=todo-secret-2026"]),
            id="todo-password",
        ),
        pytest.param(
            {"MINIO_ROOT_USER": "example", "MINIO_ROOT_PASSWORD": "<minio-root-password>"},
            ([], ["MINIO_ROOT_USER=example"]),
            id="sentinel-user",
        ),
        pytest.param(
            {"MINIO_ROOT_USER": "minioadmin", "MINIO_ROOT_PASSWORD": "minioadmin"},
            ([], ["MINIO_ROOT_USER=minioadmin", "MINIO_ROOT_PASSWORD=minioadmin"]),
            id="default-credentials",
        ),
    ],
)
def test_environment_template_verdict(
    values: Mapping[str, str], expected: tuple[list[str], list[str]]
) -> None:
    """A sentinel word is not a placeholder: it can be part of a working credential.

    Only an empty value or one ``<angle-bracketed>`` token is a documented
    placeholder; ``example-password-2026`` satisfies MinIO's root password rules.
    """
    text = "".join(f"{name}={value}\n" for name, value in values.items())

    assert _template_report(text) == expected
