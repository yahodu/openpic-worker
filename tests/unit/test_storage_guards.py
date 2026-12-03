"""U10 — a storage adapter that builds an HTTP client must drain it on shutdown.

Contract: `docs/CONVENTIONS.md` §7 ("Disposability: SIGTERM → stop claiming →
drain → flush → exit 0") and §3 (every seam is injected, so the client belongs to
the adapter and to nobody else). The card's U10 asks for the rule as a guard rather
than a review comment: "every request carries a timeout and the client is closed on
shutdown; a leaked client is caught by a guard test."

Two neighbouring rules already exist elsewhere and are deliberately **not** copied
here: an untimed ``httpx`` call is a build failure in
``test_runtime_guards.TestEveryHTTPCallCarriesATimeout``, and an import-time client
is a build failure in ``test_queue_guards.TestNoModuleLevelClient``. What neither
covers is the exit path, so this module owns exactly one rule:

**A storage adapter that constructs an HTTP client defines an ``async def
aclose`` that calls the client's own ``aclose``.** A synchronous ``aclose`` cannot
drain an async client, and a module with no ``aclose`` hands the boot a socket it
cannot close, which is the leak the card names.

The rule is measured three ways, so a green build is a measurement and not a
coincidence: a **report** row proves the guard bites on the shape the card names, an
**accepted** row proves it does not bite on the sanctioned shape, and the
**real-tree** row is the ratchet — the shipped adapters are clean today, and a new
adapter that leaks its client reddens it naming the file.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import canonical_name, import_aliases

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The directory the rule polices: the adapters the storage port ships.
STORAGE_ADAPTER_DIR = "src/openpic_worker/adapters/storage"

#: The fewest modules that directory must hold, so a wrong root cannot pass vacuously.
MINIMUM_STORAGE_MODULES = 2

#: The client constructors whose instance must be drained on shutdown.
CLIENT_FACTORIES = frozenset({"httpx.AsyncClient", "httpx.Client"})

#: The probe module name the single-module rows judge.
SAMPLE_NAME = "src/openpic_worker/adapters/storage/sample.py"

#: A module that builds a client and leaks it: the shape the card names.
LEAKING_ADAPTER = (
    "import httpx\n"
    "\n"
    "\n"
    "class Adapter:\n"
    "    def _http(self) -> httpx.AsyncClient:\n"
    "        return httpx.AsyncClient(timeout=1.0)\n"
)

#: A module that builds a client and drains it: the sanctioned shape.
DRAINING_ADAPTER = (
    "import httpx\n"
    "\n"
    "\n"
    "class Adapter:\n"
    "    def _http(self) -> httpx.AsyncClient:\n"
    "        return httpx.AsyncClient(timeout=1.0)\n"
    "\n"
    "    async def aclose(self) -> None:\n"
    "        if self._client is not None:\n"
    "            await self._client.aclose()\n"
)

#: The same adapter with a synchronous close, which cannot drain an async client.
SYNCHRONOUS_ADAPTER = DRAINING_ADAPTER.replace("async def aclose", "def aclose").replace(
    "await self._client.aclose()", "self._client.close()"
)


def _storage_modules(root: Path) -> dict[str, str]:
    """Return every shipped storage adapter's text, keyed by its repo-relative path.

    Args:
        root: The repository root that holds ``src/``.

    Returns:
        One ``path -> text`` entry per module, in a stable order.

    """
    directory = root / STORAGE_ADAPTER_DIR
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(directory.rglob("*.py"))
    }


def _builds_a_client(module: ast.Module) -> bool:
    """Return whether a module constructs an HTTP client anywhere.

    Args:
        module: The parsed module.

    Returns:
        True when one call names a client constructor.

    """
    aliases = import_aliases(module)
    return any(
        canonical_name(node.func, aliases) in CLIENT_FACTORIES
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
    )


def _drains_the_client(module: ast.Module) -> bool:
    """Return whether a module defines an ``async def aclose`` that closes a client.

    Args:
        module: The parsed module.

    Returns:
        True when an async ``aclose`` calls ``.aclose()`` on something, which is the
        only shape that can drain an ``httpx`` async client.

    """
    for node in ast.walk(module):
        if not isinstance(node, ast.AsyncFunctionDef) or node.name != "aclose":
            continue
        for statement in ast.walk(node):
            if (
                isinstance(statement, ast.Call)
                and isinstance(statement.func, ast.Attribute)
                and statement.func.attr == "aclose"
            ):
                return True
    return False


def unclosed_client_adapters(files: Mapping[str, str]) -> list[str]:
    """Report every module that builds a client and never drains it.

    Args:
        files: The modules to scan, keyed by path.

    Returns:
        The paths, in a stable order, of modules that construct an HTTP client
        without an ``async def aclose`` that closes it.

    """
    return sorted(
        path
        for path, text in files.items()
        if _builds_a_client(ast.parse(text)) and not _drains_the_client(ast.parse(text))
    )


class TestAClientIsDrainedOnShutdown:
    """U10 — one rule: a storage adapter that builds a client must close it."""

    def test_every_shipped_storage_adapter_drains_its_client(self, repo_root: Path) -> None:
        """A new adapter that leaks its client must fail this build, not a review."""
        files = _storage_modules(repo_root)
        assert len(files) >= MINIMUM_STORAGE_MODULES, (
            f"the scan covered {len(files)} storage modules, so the tree it judged is not the "
            f"shipped one: expected at least {MINIMUM_STORAGE_MODULES}"
        )

        assert unclosed_client_adapters(files) == [], (
            "an adapter that builds an httpx client must define `async def aclose` that "
            "awaits the client's own `aclose`, or the boot can never drain the socket"
        )

    def test_the_rule_covers_the_shipped_adapters_at_all(self, repo_root: Path) -> None:
        """The ratchet must bite the modules it judges, or it measures nothing."""
        files = _storage_modules(repo_root)
        builders = sorted(path for path, text in files.items() if _builds_a_client(ast.parse(text)))

        assert builders, (
            "no shipped storage module constructs an HTTP client, so the close rule proves "
            f"nothing about this tree: {sorted(files)}"
        )

    def test_a_leaking_adapter_is_reported(self) -> None:
        """The shape the rule exists for: a client, and no way to close it."""
        assert unclosed_client_adapters({SAMPLE_NAME: LEAKING_ADAPTER}) == [SAMPLE_NAME]

    def test_a_synchronously_closing_adapter_is_reported(self) -> None:
        """A sync close cannot await an async client, so the socket stays open."""
        assert unclosed_client_adapters({SAMPLE_NAME: SYNCHRONOUS_ADAPTER}) == [SAMPLE_NAME]

    def test_a_draining_adapter_is_accepted(self) -> None:
        """The sanctioned shape must not be reported, or the rule blocks its own subject."""
        assert unclosed_client_adapters({SAMPLE_NAME: DRAINING_ADAPTER}) == []

    def test_a_module_that_builds_no_client_needs_no_close(self) -> None:
        """A pure key builder owns no socket, so it owes no close."""
        assert (
            unclosed_client_adapters({SAMPLE_NAME: "def build() -> str:\n    return 'k'\n"}) == []
        )
