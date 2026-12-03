"""U11-U12 — the broker identity stays in the seam, and the seam is an injection.

Contract: `docs/API Contract.md` §10.4 — "the broker's message id lives only in
``processing.queueRef.messageId``. Swapping Upstash → SQS changes
``queueRef.provider`` and one adapter; **zero schema change**" — and
`docs/CONVENTIONS.md` §7 (a backing service sits behind a port, selected by the
environment), §8 ("no vendor name in a domain field or a domain vocabulary") with
§3 (time, randomness and every other seam is injected, so a spec owns it).

Two rules, both build-time rather than review-time:

- **U11 — one home for the broker handle.** The literal ``messageId`` (or its
  snake/upper spelling) may be named only where the contract puts it: the
  ``QueueRef`` declaration of the domain model, the port that carries the
  transport handle, and the two queue adapters. Any other module naming it is a
  leak, because a domain field — an envelope key, a log field, a work-item
  document, a report item — would then carry a broker identifier that a provider
  swap invalidates. A future module that writes ``processing.queueRef`` is the
  one legitimate new site, and it joins the closed list in the same PR that adds
  it: the guard is deliberately a closed list, exactly like §1.2's write surface.
- **U12 — the adapter builds no client at import time.** A client created at
  import is shared by every adapter in the process, cannot be replaced by a spec
  and cannot be closed by the boot, so the transport is an injected seam and the
  client is built lazily from it. The constructor's own seam row — every seam
  keyword-only — lives beside the adapter in ``test_queue_upstash.py``, because it
  reads the class rather than the tree. A module-level *container* is deliberately
  not policed: this repository declares constant tables that way
  (``config/settings.py`` and ``contracts/errors.py`` both hold a module-level
  ``dict``), so the rule judges the client, which is the resource that cannot be
  injected away — and the per-instance claim registry is proven behaviourally by
  ``test_two_adapters_never_share_a_transport_or_a_claim_registry``.

Each rule is measured three ways, so a green build is a measurement and not a
coincidence:

- a **report** row proves the guard bites on the shape the card names;
- an **accepted** row proves it does not bite on the sanctioned shape, so the
  guard cannot pass by reporting everything;
- the **real-tree** row is the ratchet: the shipped tree is clean today, and a
  new leak reddens it naming the file and the line.

The shapes that make U11 RED today are the two the card names, and both are
pasted in the pull request: the queue seam does not exist yet, so the handle has
no permitted home, and a planted mention in a domain module is reported.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
from fixtures.ast_guard import canonical_name, import_aliases

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The handle in every spelling a Python module can give it (contract §10.4).
BROKER_HANDLE = re.compile(r"(?i)message_?id")

#: The only modules allowed to name the broker's handle: the closed list.
PERMITTED_BROKER_HANDLE_SITES = frozenset(
    {
        # The `QueueRef` declaration §10.4 makes the single home of the handle.
        "src/openpic_worker/contracts/work_items.py",
        # The port: a claim carries the transport handle the ack needs.
        "src/openpic_worker/ports/queue.py",
        # The two adapters that mint and consume it.
        "src/openpic_worker/adapters/queue/memory.py",
        "src/openpic_worker/adapters/queue/upstash.py",
    }
)

#: The fewest shipped modules the scan must cover; a wrong root would otherwise
#: pass every rule vacuously.
MINIMUM_SOURCE_MODULES = 15

#: The client constructors that must never run at import time.
CLIENT_FACTORIES = frozenset({"httpx.Client", "httpx.AsyncClient"})

#: The probe module name the single-module rows judge.
SAMPLE_NAME = "sample.py"


def _source_files(root: Path) -> dict[str, str]:
    """Return every shipped module's text, keyed by its repo-relative path.

    Args:
        root: The repository root holding ``src/``.

    Returns:
        One ``path -> text`` entry per module, in a stable order.

    """
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted((root / "src").rglob("*.py"))
    }


def broker_handle_mentions(files: Mapping[str, str]) -> list[tuple[str, int]]:
    """Report every line that names the broker's handle.

    Args:
        files: The modules to scan, keyed by path.

    Returns:
        One ``(path, line)`` pair per mentioning line, ordered by path and line.

    """
    mentions: list[tuple[str, int]] = []

    for path, text in files.items():
        for lineno, line in enumerate(text.splitlines(), start=1):
            if BROKER_HANDLE.search(line):
                mentions.append((path, lineno))

    return sorted(mentions)


def broker_handle_leaks(files: Mapping[str, str]) -> list[tuple[str, int]]:
    """Report every mention of the broker's handle outside the closed list.

    Args:
        files: The modules to scan, keyed by path.

    Returns:
        One ``(path, line)`` pair per leaked mention, ordered by path and line.

    """
    return [
        mention
        for mention in broker_handle_mentions(files)
        if mention[0] not in PERMITTED_BROKER_HANDLE_SITES
    ]


def module_level_clients(files: Mapping[str, str]) -> list[tuple[str, int, str]]:
    """Report every HTTP client a module builds at import time.

    Args:
        files: The modules to scan, keyed by path.

    Returns:
        One ``(path, line, call)`` triple per module-level client constructor.

    """
    found: list[tuple[str, int, str]] = []

    for path, text in files.items():
        module = ast.parse(text)
        aliases = import_aliases(module)

        for statement in module.body:
            for call in _module_level_calls(statement):
                name = canonical_name(call.func, aliases)

                if name in CLIENT_FACTORIES:
                    found.append((path, call.lineno, name))

    return sorted(found)


def _module_level_calls(statement: ast.stmt) -> list[ast.Call]:
    """Return the calls a module-level statement makes directly.

    Args:
        statement: One statement of a module body.

    Returns:
        Its call expressions: an assigned value and a bare expression call run at
        import time, while the body of a function or a class does not.

    """
    value = _assigned_value(statement)

    if isinstance(value, ast.Call):
        return [value]

    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        return [statement.value]

    return []


def _assigned_value(statement: ast.stmt) -> ast.expr | None:
    """Return the value a statement binds, if it binds one.

    Args:
        statement: One statement of a module body.

    Returns:
        The value, or ``None`` for another statement shape.

    """
    if isinstance(statement, ast.Assign):
        return statement.value

    if isinstance(statement, ast.AnnAssign):
        return statement.value

    return None


class TestBrokerHandleStaysInTheSeam:
    """U11 — no domain field carries the broker identifier the contract confines."""

    def test_the_shipped_tree_leaks_the_handle_nowhere(self, repo_root: Path) -> None:
        """A domain module that names the handle would freeze a vendor into the schema."""
        files = _source_files(repo_root)

        assert len(files) >= MINIMUM_SOURCE_MODULES, (
            f"the scan covered {len(files)} modules, so the tree it judged is not the shipped "
            f"one: expected at least {MINIMUM_SOURCE_MODULES}"
        )

        leaked = sorted({path for path, _ in broker_handle_leaks(files)})

        assert leaked == [], (
            "the broker handle belongs only in `processing.queueRef`; these modules name it "
            f"and must not: {leaked}. If one of them is the queueRef write, add its path to "
            "PERMITTED_BROKER_HANDLE_SITES in the same PR that adds the write"
        )

    def test_the_queue_seam_carries_the_handle(self, repo_root: Path) -> None:
        """The handle needs a home: the port and both adapters must name it."""
        named = {path for path, _ in broker_handle_mentions(_source_files(repo_root))}
        missing = sorted(PERMITTED_BROKER_HANDLE_SITES - named)

        assert missing == [], (
            "the queue seam does not carry the broker handle, so no claim can be acked and "
            f"nothing can stamp `processing.queueRef.messageId`: {missing}"
        )

    @pytest.mark.parametrize(
        "spelling",
        ["messageId: str", "message_id: str", "MESSAGE_ID: str", "self.messageId = handle"],
        ids=["camelCase", "snake_case", "upper", "attribute"],
    )
    def test_every_spelling_is_reported(self, spelling: str) -> None:
        """A guard that only knew camelCase would miss the Python spelling."""
        files = {"src/openpic_worker/logging/port.py": f"    {spelling}\n"}

        assert broker_handle_mentions(files) == [("src/openpic_worker/logging/port.py", 1)]

    def test_a_planted_leak_in_a_domain_model_is_reported(self) -> None:
        """The leak shape the card names: an envelope that carries the identifier."""
        files = {
            "src/openpic_worker/contracts/envelope.py": "class QueueEnvelope:\n    messageId: str\n"
        }

        assert broker_handle_leaks(files) == [("src/openpic_worker/contracts/envelope.py", 2)]

    def test_a_permitted_site_is_accepted(self) -> None:
        """The sanctioned write must not be reported, or the guard blocks its own subject."""
        files = {path: "    message_id: str\n" for path in sorted(PERMITTED_BROKER_HANDLE_SITES)}

        assert broker_handle_leaks(files) == []


class TestNoModuleLevelClient:
    """U12 — the adapter builds no client at import time; the transport is injected."""

    def test_the_shipped_tree_builds_no_client_at_module_level(self, repo_root: Path) -> None:
        """An import-time client is shared by every adapter and owned by nobody."""
        assert module_level_clients(_source_files(repo_root)) == []

    def test_a_module_level_client_is_reported(self) -> None:
        """The shape the rule exists for: one client, created on import."""
        files = {SAMPLE_NAME: "import httpx\n\nCLIENT = httpx.AsyncClient(timeout=1.0)\n"}

        assert module_level_clients(files) == [(SAMPLE_NAME, 3, "httpx.AsyncClient")]

    def test_a_client_built_inside_a_method_is_accepted(self) -> None:
        """Lazy construction is the sanctioned shape, so the guard must not bite."""
        files = {
            SAMPLE_NAME: (
                "import httpx\n\n\n"
                "class Adapter:\n"
                "    def _http(self) -> httpx.AsyncClient:\n"
                "        self._client = httpx.AsyncClient(timeout=1.0)\n"
                "        return self._client\n"
            )
        }

        assert module_level_clients(files) == []
