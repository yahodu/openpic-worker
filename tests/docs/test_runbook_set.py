"""D1/D2 — the runbook set, the document map and the `docs` marker selection.

OP-182 is a documentation card: it ships three runbooks, a completed environment
table and the document-map entry, and it declares its exemption from the iron law
under `docs/CONVENTIONS.md` §2 ("a story that ships no production code ... is the
only kind that may skip this law, and it must say so in the card"). The card says
so. The specs here are the substitute for the execution a reviewer cannot repeat
in a later pull request: they pin the properties of the prose that are checkable,
so a runbook cannot lose a section, cite a record that does not exist, or paste a
credential instead of a placeholder.

Contract: `docs/CONVENTIONS.md` §2 (the exemption), §3 (the `docs` marker), §6.5
(the redaction list) and §10 (the document map is the reader's entry point).
"""

from __future__ import annotations

import re
import tomllib
from typing import TYPE_CHECKING

import pytest
from fixtures.runbook_docs import (
    ADR_DIRECTORY,
    CONTRACT_DOCUMENTS,
    MODEL_SWAP_RUNBOOK,
    OPERATIONS_RUNBOOK,
    PROVIDER_SWAP_RUNBOOK,
    adr_tokens,
    fenced_blocks,
    path_tokens,
    read_document,
    repository_path,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.docs

#: The three runbooks, by the label the failure message uses.
RUNBOOKS = (
    pytest.param(OPERATIONS_RUNBOOK, "operations", id="operations"),
    pytest.param(PROVIDER_SWAP_RUNBOOK, "provider-swap", id="provider-swap"),
    pytest.param(MODEL_SWAP_RUNBOOK, "model-swap", id="model-swap"),
)

#: The sentence shape that marks a step as not yet run against the compose stack.
_UNEXECUTED = re.compile(r"(?i)unexecuted|not\s+(?:yet\s+)?executed|never\s+executed")

#: The redaction rule each runbook must state, so an operator does not paste a
#: signed URL or a connection string into a ticket (conventions §6.5).
_REDACTION = re.compile(r"(?i)redact")

#: A credential assignment whose value must be a placeholder, never a value.
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?P<name>[A-Z][A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|ACCESS_KEY_ID|URI))"
    r"\s*=\s*(?P<value>\S+)"
)

#: The value shapes that are placeholders rather than secrets.
_PLACEHOLDER = re.compile(r"^(?:<[^<>]*>|\$\{?[A-Za-z_][\w]*\}?|\$\S+|\.{3}|[\"'][\"'])$")

#: A one-off admin command: `python -m openpic_worker.admin.<name>`.
_ADMIN_COMMAND = re.compile(r"python -m (openpic_worker[\w.]*)")

#: A compose subcommand whose next word is a service name.
_COMPOSE_SERVICE_COMMAND = re.compile(
    r"docker\s+compose\s+(?:exec|logs|restart|stop|start|scale|ps)\s+(?:-\S+\s+)*(?P<service>[\w-]+)"
)

#: The document map paragraph's opening words (conventions §10, last section).
_DOCUMENT_MAP = re.compile(r"(?im)^document map:")


def _document_map_paragraph(text: str) -> str | None:
    """Return the document map paragraph, which spans several lines.

    Args:
        text: Contents of `docs/CONVENTIONS.md`.

    Returns:
        The paragraph that opens with `Document map:`, or ``None`` when the file
        no longer carries one.

    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if _DOCUMENT_MAP.match(line) is None:
            continue
        paragraph = [line]
        for following in lines[index + 1 :]:
            if not following.strip():
                break
            paragraph.append(following)
        return "\n".join(paragraph)
    return None


def _document(root: Path, relative: Path) -> str:
    """Read a runbook through the shared reader.

    Args:
        root: The checkout root.
        relative: The runbook's path, relative to `root`.

    Returns:
        The runbook's text.

    """
    return read_document(root, relative)


def _compose_services(root: Path) -> set[str]:
    """Return the service names `docker-compose.yml` declares.

    Args:
        root: The checkout root.

    Returns:
        The service names under `services:`, before the top-level `volumes:`.

    """
    text = (root / "docker-compose.yml").read_text(encoding="utf-8")
    services: set[str] = set()
    inside_services = False

    for line in text.splitlines():
        if line.startswith("services:"):
            inside_services = True
            continue
        if inside_services and line and not line.startswith(" "):
            break
        found = re.fullmatch(r"  (?P<name>[a-z][a-z0-9-]*):", line)
        if inside_services and found is not None:
            services.add(found.group("name"))

    return services


class TestRunbookSet:
    """D1 — the three runbooks are committed, complete and self-describing."""

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_the_runbook_is_committed_and_opens_with_a_title(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """A missing or untitled runbook is the whole deliverable failing."""
        text = _document(repo_root, relative)

        first_line = next(line for line in text.splitlines() if line.strip())

        assert first_line.startswith("# "), (
            f"{relative} must open with a level-one heading naming the procedure "
            f"({label}); found {first_line!r}"
        )

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_the_runbook_cites_the_contract_document_it_depends_on(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """A runbook that cites no contract document cannot be checked against it."""
        text = _document(repo_root, relative)
        cited = [document.name for document in CONTRACT_DOCUMENTS if document.name in text]

        assert cited != [], (
            f"{relative} ({label}) must name the contract document it depends on, "
            "by file name, so the reader can check the claim: one of "
            f"{[document.name for document in CONTRACT_DOCUMENTS]}"
        )

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_the_runbook_marks_the_claims_it_has_not_executed(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """A runbook claim that was never run must say so (card purpose, D1)."""
        text = _document(repo_root, relative)

        assert _UNEXECUTED.search(text) is not None, (
            f"{relative} ({label}) must state, in words, how a step that has not been "
            "executed is marked; a runbook claim that looks like evidence without "
            "being run is the failure this card exists to prevent"
        )

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_the_runbook_states_the_redaction_rule(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """Each runbook carries the rule that stops a secret reaching a ticket."""
        text = _document(repo_root, relative)

        assert _REDACTION.search(text) is not None, (
            f"{relative} ({label}) must state the redaction rule of conventions §6.5: "
            "never paste a credential, a signed URL or a connection string into a "
            "ticket or a log line; name the variable and the place it is set"
        )

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_no_runbook_carries_a_credential_value(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """A credential line in a runbook holds a placeholder, never a value."""
        text = _document(repo_root, relative)
        leaked = [
            found.group("name")
            for line in text.splitlines()
            if (found := _CREDENTIAL_ASSIGNMENT.search(line)) is not None
            and _PLACEHOLDER.match(found.group("value")) is None
        ]

        assert leaked == [], (
            f"{relative} ({label}) assigns a value to a credential variable; keep the "
            f"placeholder and name where the value is set instead: {leaked}"
        )

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_every_cited_adr_is_committed(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """A citation of a record the tree does not hold is a broken cross-reference."""
        text = _document(repo_root, relative)
        missing = [
            token
            for token in adr_tokens(text)
            if not list((repo_root / ADR_DIRECTORY).glob(f"{token}-*.md"))
        ]

        assert missing == [], (
            f"{relative} ({label}) cites records the tree does not hold: {missing}; "
            "a claim must point at a committed record"
        )

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_every_path_a_runbook_names_resolves(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """A backticked module, test or document path is a file that exists."""
        text = _document(repo_root, relative)
        missing = [
            token for token in path_tokens(text) if not repository_path(repo_root, token).exists()
        ]

        assert missing == [], (
            f"{relative} ({label}) names paths the checkout does not hold: {missing}; "
            "an operator follows the path, so it must resolve"
        )

    @pytest.mark.parametrize(("relative", "label"), RUNBOOKS)
    def test_every_command_a_runbook_names_has_an_existing_target(
        self, repo_root: Path, relative: Path, label: str
    ) -> None:
        """A documented command names a real admin module and a real compose service."""
        text = _document(repo_root, relative)
        services = _compose_services(repo_root)
        broken: list[str] = []

        for block in fenced_blocks(text):
            for line in block.splitlines():
                module = _ADMIN_COMMAND.search(line)
                if module is not None:
                    module_path = repo_root / "src" / module.group(1).replace(".", "/")
                    if not (module_path.with_suffix(".py").is_file() or module_path.is_dir()):
                        broken.append(f"module {module.group(1)}")

                service = _COMPOSE_SERVICE_COMMAND.search(line)
                if service is not None and service.group("service") not in services:
                    broken.append(f"compose service {service.group('service')}")

        assert broken == [], (
            f"{relative} ({label}) documents commands whose target does not exist "
            f"({', '.join(sorted(set(services)))} are the compose services): {broken}"
        )


class TestDocumentMap:
    """D1 — a reader reaches the runbooks from the repository entry point."""

    def test_the_document_map_names_the_runbook_directory(self, repo_root: Path) -> None:
        """The conventions' document map is the map `AGENTS.md` sends a reader to."""
        text = _document(repo_root, CONTRACT_DOCUMENTS[0])
        paragraph = _document_map_paragraph(text)

        assert paragraph is not None, (
            "docs/CONVENTIONS.md must keep its 'Document map:' paragraph (§10)"
        )
        assert "docs/runbook" in paragraph, (
            "the document map must reach the operator runbooks: add `docs/runbook/` to "
            f"the map, which reads {paragraph!r}"
        )

    @pytest.mark.parametrize("label", ("operations", "provider-swap", "model-swap"))
    def test_the_document_map_names_each_runbook(self, repo_root: Path, label: str) -> None:
        """A map that names the directory but not its contents is not a map."""
        text = _document(repo_root, CONTRACT_DOCUMENTS[0])
        paragraph = _document_map_paragraph(text)

        assert paragraph is not None, (
            "docs/CONVENTIONS.md must keep its 'Document map:' paragraph (§10)"
        )
        assert label in paragraph, (
            f"the document map must name the {label} runbook so the reader can choose it; "
            f"the map reads {paragraph!r}"
        )


class TestDocsMarkerSelection:
    """D2 — the documentation suite runs on its own under the `docs` marker."""

    def test_the_docs_marker_is_registered_with_its_description(self, repo_root: Path) -> None:
        """`pytest -m docs` is only a selection when the marker is declared."""
        configuration = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        markers = configuration["tool"]["pytest"]["ini_options"]["markers"]

        assert any(marker.startswith("docs:") for marker in markers), (
            "pyproject.toml must register the `docs` marker, so `pytest -m docs` is a "
            f"selection rather than a warning; the registered markers are {markers}"
        )

    def test_the_documentation_suite_declares_the_docs_marker(self, repo_root: Path) -> None:
        """Every module under `tests/docs` is selected by `-m docs`."""
        modules = sorted((repo_root / "tests" / "docs").glob("*.py"))

        assert modules, (
            "tests/docs must hold the documentation guard suite, so `pytest -m docs` "
            "runs the runbook specs on their own (card D2)"
        )
        undeclared = [
            module.name
            for module in modules
            if module.name != "conftest.py"
            and "pytestmark = pytest.mark.docs" not in module.read_text(encoding="utf-8")
        ]

        assert undeclared == [], (
            "every module under tests/docs must declare `pytestmark = pytest.mark.docs`, "
            f"so the layer can be run alone; missing: {undeclared}"
        )

    def test_the_default_selection_does_not_exclude_the_docs_layer(self, repo_root: Path) -> None:
        """The runbook guards gate every pull request, not only a hand run."""
        configuration = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        addopts = configuration["tool"]["pytest"]["ini_options"]["addopts"]

        assert "docs" not in addopts, (
            "the default `pytest` selection must keep the `docs` layer (conventions §3 "
            f"excludes only gpu and e2e); addopts reads {addopts!r}"
        )
