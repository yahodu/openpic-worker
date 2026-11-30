"""OP-153 — the compose stack stays loopback-only, credential-free and immutable.

Contract: docs/CONVENTIONS.md §3 (the integration layer runs against a real
compose stack and stays hermetic), §9 (least privilege, and a secret is never
committed — ``.env.example`` holds names and placeholders only) and §10.1 (the
merge gate re-runs this layer).

These specs pin three properties of ``docker-compose.yml`` that a local
development stack would otherwise lose one convenient edit at a time:

* every published port binds ``127.0.0.1``, so the stack is never reachable
  off-host;
* the three credential variables the shim and the object store read carry no
  committed fallback, so a missing ``.env`` fails closed instead of starting
  with a known credential;
* the ``minio`` image is resolved by digest, so a mutable tag cannot swap the
  binary under the stack.

They also pin the template half of that contract: ``.env.example`` documents the
two MinIO variables as placeholders, and ``docker compose config`` still
resolves with no ``.env`` at all.

``docker compose config`` resolves and validates the file without starting a
container, so this layer stays fast, hermetic and daemon-free.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

#: The only host interface a published port may bind (conventions §9).
LOOPBACK_ADDRESS = "127.0.0.1"

#: The services a developer has to reach from the host for local work.
BACKING_SERVICES = ("mongo", "redis", "redis-http", "minio")

#: The credential variables the compose file passes into a service. None of them
#: may carry a default or a literal; each must interpolate from ``.env``.
CREDENTIAL_ENVIRONMENT_KEYS = ("SRH_TOKEN", "MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD")

#: The variables those credentials interpolate from, and therefore the ones a
#: no-``.env`` resolution must not pick up from the ambient shell either.
CREDENTIAL_SOURCE_VARIABLES = ("UPSTASH_REDIS_REST_TOKEN", *CREDENTIAL_ENVIRONMENT_KEYS)

#: The credentials the template must document for ``docker compose`` to start.
TEMPLATE_CREDENTIAL_KEYS = ("MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD")

#: A bare ``${NAME}`` interpolation: no ``:-``/``-`` default, no literal text.
BARE_INTERPOLATION = re.compile(r"\$\{[A-Z][A-Z0-9_]*\}")

#: An immutable image reference: a lowercase 64-hex digest at the end of the name.
IMMUTABLE_IMAGE_SUFFIX = re.compile(r"@sha256:[0-9a-f]{64}$")

#: A mapping-form environment entry in the raw compose file (``KEY: value``).
_COMPOSE_MAPPING_ENTRY = re.compile(r"^\s+(?P<key>[A-Z][A-Z0-9_]*)\s*:\s*(?P<value>.+)$")

#: A list-form environment entry in the raw compose file (``- KEY=value``).
_COMPOSE_LIST_ENTRY = re.compile(r"^\s*-\s*(?P<key>[A-Z][A-Z0-9_]*)=(?P<value>.+)$")

#: An inline comment after a value; whitespace-separated so a ``#`` in a URL stays.
_INLINE_COMMENT = re.compile(r"\s+#.*$")

#: An ``<angle-bracketed>`` placeholder, as ``.env.example`` writes its values.
_PLACEHOLDER_SEGMENT = re.compile(r"<[^<>]+>")

#: Named sentinels a template may use in place of an angle-bracketed value.
_PLACEHOLDER_WORDS = (
    "your-",
    "change-me",
    "changeme",
    "example",
    "placeholder",
    "redacted",
    "todo",
)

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
    result = subprocess.run(
        [docker, "compose", "config", "--format", "json"],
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


def _environment(definition: Mapping[str, object]) -> Mapping[str, str]:
    """Return the resolved environment of one service.

    Args:
        definition: Resolved service definition.

    Returns:
        The environment as a mapping of variable name to resolved value.

    """
    environment = definition.get("environment")

    assert isinstance(environment, Mapping), (
        f"the service must declare an environment mapping, got {environment!r}"
    )
    return cast("Mapping[str, str]", environment)


def _compose_environment_assignments(text: str) -> list[tuple[str, str]]:
    """Parse ``KEY: value`` and ``- KEY=value`` entries from a compose file.

    Read as text, not as YAML: the pin is about what is written on the line, and
    a resolved document has already replaced an interpolation with its value.

    Args:
        text: Contents of ``docker-compose.yml``.

    Returns:
        The environment entries in file order, comments and blanks removed.

    """
    assignments: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        entry = _COMPOSE_MAPPING_ENTRY.match(line) or _COMPOSE_LIST_ENTRY.match(line)
        if entry is None:
            continue
        value = _INLINE_COMMENT.sub("", entry.group("value")).strip()
        assignments.append((entry.group("key"), value))
    return assignments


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


def _is_placeholder(value: str) -> bool:
    """Report whether a template value is a documented placeholder.

    The definition is the one tests/unit/test_repo_standards.py already pins for
    U7: empty, ``<angle-bracketed>``, a named sentinel, or ``x``/``*`` filler.

    Args:
        value: The value as written after ``=``.

    Returns:
        True when the value is a placeholder rather than a working value.

    """
    lowered = value.lower()
    if not lowered:
        return True
    if _PLACEHOLDER_SEGMENT.search(value):
        return True
    if any(word in lowered for word in _PLACEHOLDER_WORDS):
        return True
    return bool(re.fullmatch(r"[x*]+", lowered))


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


def test_every_published_port_binds_to_loopback(repo_root: Path) -> None:
    """No service may publish a port on an interface other than ``127.0.0.1``."""
    offenders = _loopback_offenders(_services(_compose_config(repo_root)))

    assert offenders == [], (
        "every published port must bind 127.0.0.1 so the stack is never reachable "
        f"off-host (conventions §9); these do not: {offenders}"
    )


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
    assignments = _compose_environment_assignments(_read(repo_root / "docker-compose.yml"))
    declared = {key for key, _ in assignments if key in CREDENTIAL_ENVIRONMENT_KEYS}
    missing = [key for key in CREDENTIAL_ENVIRONMENT_KEYS if key not in declared]
    offenders = [
        f"{key}: {value}"
        for key, value in assignments
        if key in CREDENTIAL_ENVIRONMENT_KEYS and not BARE_INTERPOLATION.fullmatch(value)
    ]

    assert missing == [], f"docker-compose.yml must pass these credentials: {missing}"
    assert offenders == [], (
        "a credential must interpolate a bare ${NAME} from .env: no ':-' default and "
        "no literal value, because either one is a committed credential "
        f"(conventions §9); these carry one: {offenders}"
    )


def test_missing_environment_file_leaves_credentials_unset(tmp_path: Path, repo_root: Path) -> None:
    """With no ``.env``, the credentials resolve to empty strings and not to a default."""
    services = _services(_compose_config_without_environment(tmp_path, repo_root))
    offenders: list[str] = []

    for service_name, key in (
        ("redis-http", "SRH_TOKEN"),
        ("minio", "MINIO_ROOT_USER"),
        ("minio", "MINIO_ROOT_PASSWORD"),
    ):
        environment = _environment(_service(services, service_name))

        assert key in environment, f"the {service_name!r} service must pass {key} through"
        if environment[key] != "":
            offenders.append(f"{service_name}.{key}={environment[key]!r}")

    assert offenders == [], (
        "without a .env the credentials must resolve to an empty string, so a "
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
    assignments = dict(_template_assignments(_read(repo_root / ".env.example")))
    missing = [key for key in TEMPLATE_CREDENTIAL_KEYS if key not in assignments]
    offenders = [
        f"{key}={assignments[key]}"
        for key in TEMPLATE_CREDENTIAL_KEYS
        if key in assignments and not _is_placeholder(assignments[key])
    ]

    assert missing == [], (
        "docker compose reads these from .env and fails closed without them, so the "
        f"template must document them (conventions §9): {missing}"
    )
    assert offenders == [], (
        ".env.example must hold names and placeholders only, never a working "
        f"credential: {offenders}"
    )
