"""U9 and U12 — the report-only boundary: its guard, and the record that licenses it.

Contract: `docs/CONVENTIONS.md` §1.3 (the report route is the single publisher of
match outcomes; the worker opens no outbox client and emits no domain event),
§11.1 Q1 (the divergence from `docs/API Contract.md` §10.3.2's
`POST /internal/domain-events`, resolved by ADR-0004) and §12 plus
`docs/adr/README.md` (a record and its ledger row land in the same pull request).

The boundary is structural, not a promise. A second publisher would double-send a
match notification, so the enforcement is a spec: the modules under ``src/`` may
import no outbox, construct no domain-event client and name no internal
domain-events route, and the route table may carry no such route. The record is
the other half — a later card cannot reopen the boundary without deleting both a
test and an accepted record.

The two typed clients own the publish surface. Each route in the table is
addressed by exactly one module, so "who may publish" is a property of the tree
rather than a convention a reviewer has to remember. The route name reaches
``post_signed`` positionally or as the ``route`` keyword, as a string literal or
a module-level string constant — annotated or not — so a reader and this guard can
see which route a module owns without running it. The record's reservation is
pinned too: a number cannot stay reserved for a later card and be consumed by
this one.

The record and the two clients do not exist yet: this file is the specification
the implementation is written against (conventions §2, RED).
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from openpic_worker.adapters.api import routes

pytestmark = pytest.mark.unit

#: The repository root, located from this file so the guard ignores the cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The package every module of the worker lives under.
SOURCE_ROOT = REPO_ROOT / "src" / "openpic_worker"

#: The two modules that own the publish surface, as repository-relative paths.
REPORT_CLIENT = "src/openpic_worker/adapters/api/report.py"
DERIVATIVE_CLIENT = "src/openpic_worker/adapters/api/derivative.py"

#: The route name each module must own, and the module that must own it.
ROUTE_OWNERS: tuple[tuple[str, str], ...] = (
    ("heartbeat", "src/openpic_worker/pipeline/heartbeat.py"),
    ("report", REPORT_CLIENT),
    ("derivative_complete", DERIVATIVE_CLIENT),
)

#: Import-path fragments that only a second publication path would carry.
FORBIDDEN_IMPORT_FRAGMENTS: tuple[str, ...] = ("outbox", "domain_event", "domainevent")

#: The client names §11.1 Q1 keeps out of the worker, whatever module they live in.
FORBIDDEN_CLIENT_NAMES: frozenset[str] = frozenset(
    {"DomainEventClient", "DomainEventsClient", "OutboxClient", "OutboxPublisher"}
)

#: The internal route §10.3.2 offers and the worker must never address.
DOMAIN_EVENTS_ROUTE = "domain-events"

#: The synthetic modules the guard must refuse, each carrying one of the three
#: shapes the card names: an outbox import, a domain-event client, the route.
PLANTED_PUBLICATION_PATHS: tuple[tuple[str, str], ...] = (
    (
        "outbox-import",
        "from openpic_worker.adapters.outbox import Publisher\n",
    ),
    (
        "domain-event-client",
        "from openpic_worker.adapters.publishing import DomainEventClient\n"
        "\n"
        "\n"
        "def publish() -> DomainEventClient:\n"
        "    return DomainEventClient()\n",
    ),
    (
        "domain-events-route",
        'DOMAIN_EVENTS_PATH = "/api/v1/internal/domain-events"\n',
    ),
)

#: The synthetic module the guard must accept: a typed client that really calls
#: ``post_signed`` with a route name a reader can resolve statically.
ACCEPTED_PUBLICATION_SOURCE = (
    "from openpic_worker.adapters.api.routes import ROUTES\n"
    "\n"
    'ROUTE = "report"\n'
    "\n"
    "\n"
    "async def publish(client: object, request: object) -> object:\n"
    "    return await client.post_signed(ROUTE, request=request)\n"
)

#: The accepted shapes, each one the guard must not report. A docstring may state
#: the rule it forbids; only code is a reference.
ACCEPTED_PUBLICATION_SOURCES: tuple[tuple[str, str], ...] = (
    ("typed-client", ACCEPTED_PUBLICATION_SOURCE),
    (
        "docstring-states-the-rule",
        '"""The report client never calls the internal domain-events route (ADR-0004)."""\n'
        "\n"
        'ROUTE = "report"\n',
    ),
)

#: One module that owns the ``report`` route, addressing it positionally: the
#: shape the tree already reads.
POSITIONAL_REPORT_PUBLISHER = (
    'ROUTE = "report"\n'
    "\n"
    "\n"
    "async def publish(client: object, request: object) -> object:\n"
    "    return await client.post_signed(ROUTE, request=request)\n"
)

#: A *second* module that reaches the owned ``report`` route through the keyword
#: form. It carries no forbidden import and no domain-event client, so only route
#: attribution can see it — which is why the guard resolves ``route=`` as well as
#: a positional argument, for a literal and for a module constant.
KEYWORD_REPORT_PUBLISHERS: tuple[tuple[str, str], ...] = (
    (
        "literal",
        "async def publish(client: object, request: object) -> object:\n"
        '    return await client.post_signed(route="report", request=request)\n',
    ),
    (
        "module-constant",
        'ROUTE = "report"\n'
        "\n"
        "\n"
        "async def publish(client: object, request: object) -> object:\n"
        "    return await client.post_signed(route=ROUTE, request=request)\n",
    ),
)

#: An annotated module constant (``ast.AnnAssign``) is still a module-level string
#: constant, so the contract reads it as a route name with no spelling attached.
ANNOTATED_CONSTANT_REPORT_PUBLISHER = (
    '_ROUTE: str = "report"\n'
    "\n"
    "\n"
    "async def publish(client: object, request: object) -> object:\n"
    "    return await client.post_signed(_ROUTE, request=request)\n"
)

#: The ADR number this card consumes, taken from the card and never from the ledger.
CONSUMED_RECORD_NUMBER = "ADR-0004"

#: The four sections `docs/adr/README.md` makes mandatory, in template order.
MANDATORY_SECTIONS: tuple[str, ...] = ("Context", "Decision", "Consequences", "Alternatives")

#: A record's filename shape (§12: four digits, lowercase hyphenated slug).
RECORD_FILENAME = re.compile(r"ADR-0004-[a-z0-9]+(?:-[a-z0-9]+)*\.md")

#: One ledger row, split on the table's pipes: number, title, status, date.
LEDGER_ROW_CELLS = 4

#: One reserved-numbers row, split on the table's pipes: number, reserved for, owner.
RESERVED_ROW_CELLS = 3

_ADR_DIRECTORY = REPO_ROOT / "docs" / "adr"
_ADR_LEDGER = _ADR_DIRECTORY / "README.md"


def _modules() -> tuple[Path, ...]:
    """Return every module of the worker package.

    Returns:
        The ``.py`` files, sorted, so a failure message is stable.

    """
    return tuple(sorted(SOURCE_ROOT.rglob("*.py")))


def _label(path: Path) -> str:
    """Return a path's repository-relative spelling.

    Args:
        path: The file to label.

    Returns:
        The path relative to the repository root, in posix form.

    """
    return path.relative_to(REPO_ROOT).as_posix()


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """Return the module-level string constants a route name may be bound to.

    Both spellings bind a name to a string: a plain assignment and an annotated
    one (``NAME: str = "report"``). The contract says "a module-level string
    constant" with no spelling attached, so a guard that read only the plain form
    would redden a conforming client.

    Args:
        tree: The parsed module.

    Returns:
        ``name -> value`` for every single-target string assignment or annotation
        at module scope.

    """
    constants: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        else:
            continue
        if (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            constants[target.id] = value.value
    return constants


def _route_argument(call: ast.Call) -> ast.expr | None:
    """Return the expression one ``post_signed`` call passes as its route.

    The argument is positional in the two clients and may be the ``route``
    keyword elsewhere; both reach the same transport parameter, so both must be
    read or a second publisher stays invisible to route attribution.

    Args:
        call: The ``post_signed`` call.

    Returns:
        The argument expression, or ``None`` when the call passes neither form.

    """
    if call.args:
        return call.args[0]
    for keyword in call.keywords:
        if keyword.arg == "route":
            return keyword.value
    return None


def _route_name(argument: ast.expr, constants: dict[str, str]) -> str | None:
    """Return the route name one argument expression names statically.

    Args:
        argument: The expression passed as the route.
        constants: The module-level string constants of the same module.

    Returns:
        The literal, or the value of the module constant it names; ``None`` when
        the argument reads a value no reader can resolve statically.

    """
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    if isinstance(argument, ast.Name):
        return constants.get(argument.id)
    return None


def _addressed_routes(tree: ast.Module) -> set[str]:
    """Return the route names one module passes to ``post_signed``.

    Args:
        tree: The parsed module.

    Returns:
        The resolved route names, positionally or through the ``route`` keyword;
        an argument that is neither a literal nor a module-level string constant
        contributes nothing, because such a call already reads a name no reader
        can resolve statically.

    """
    constants = _module_constants(tree)
    addressed: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "post_signed":
            continue
        argument = _route_argument(node)
        if argument is None:
            continue
        name = _route_name(argument, constants)
        if name is not None:
            addressed.add(name)
    return addressed


def _owners_of(sources: tuple[tuple[str, str], ...]) -> dict[str, set[str]]:
    """Return which label addresses each route, over synthetic module sources.

    This is the tree scan with the filesystem taken out, so a planted second
    publisher is attributed exactly as a real module would be.

    Args:
        sources: ``(label, source)`` per module, the tree the guard reads.

    Returns:
        ``route name -> labels``.

    """
    owners: dict[str, set[str]] = {}
    for label, source in sources:
        tree = ast.parse(source, filename=label)
        for route_name in _addressed_routes(tree):
            owners.setdefault(route_name, set()).add(label)
    return owners


def _route_owners() -> dict[str, set[str]]:
    """Return the modules that address each route of the table.

    Returns:
        ``route name -> repository-relative module paths``.

    """
    return _owners_of(
        tuple((_label(path), path.read_text(encoding="utf-8")) for path in _modules())
    )


def _docstring_names(tree: ast.Module) -> set[int]:
    """Return the node ids of every docstring literal in a module.

    A docstring may state the rule it forbids — "the worker never calls
    ``/internal/domain-events``" — so prose is not a reference. Only code is.

    Args:
        tree: The parsed module.

    Returns:
        The ``id()`` of each docstring's constant node.

    """
    names: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = node.body
        if not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            names.add(id(first.value))
    return names


def _violations(label: str, source: str) -> list[str]:
    """Return every second-publication shape one module source carries.

    A docstring may state the rule it forbids — "the worker never calls
    ``/internal/domain-events``" — so prose is not a reference; only code is.

    Args:
        label: The module's path, used as the message prefix.
        source: The module source.

    Returns:
        ``<label>:<line> <reason>`` for each violation, empty when the source
        publishes nothing outside the report and derivative routes.

    """
    tree = ast.parse(source, filename=label)
    prose = _docstring_names(tree)
    found: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(
                f"{label}:{node.lineno} imports {alias.name}"
                for alias in node.names
                if _forbidden_import(alias.name)
            )
        elif isinstance(node, ast.ImportFrom):
            found.extend(_from_import_violations(node, label))
        elif isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in FORBIDDEN_CLIENT_NAMES:
                found.append(f"{label}:{node.lineno} references {name}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in prose
            and DOMAIN_EVENTS_ROUTE in node.value
        ):
            found.append(f"{label}:{node.lineno} names the internal {DOMAIN_EVENTS_ROUTE} route")
    return found


def _forbidden_import(module: str) -> bool:
    """Return whether an imported module name is a second publication path.

    Args:
        module: The dotted module name an ``import`` bound.

    Returns:
        ``True`` when the name carries a forbidden fragment.

    """
    lowered = module.lower().replace("-", "_")
    return any(fragment in lowered for fragment in FORBIDDEN_IMPORT_FRAGMENTS)


def _from_import_violations(node: ast.ImportFrom, label: str) -> list[str]:
    """Return the violations one ``from ... import ...`` statement carries.

    Args:
        node: The import statement.
        label: The module's repository-relative path.

    Returns:
        One entry per offending imported name.

    """
    module = node.module or ""
    found: list[str] = []
    if _forbidden_import(module):
        found.append(f"{label}:{node.lineno} imports from {module}")
    found.extend(
        f"{label}:{node.lineno} imports {alias.name} from {module}"
        for alias in node.names
        if alias.name in FORBIDDEN_CLIENT_NAMES
    )
    return found


def _publication_violations(path: Path) -> list[str]:
    """Return every second-publication shape one module of the package carries.

    Args:
        path: One module of the worker package.

    Returns:
        The violations, labelled with the repository-relative path.

    """
    return _violations(_label(path), path.read_text(encoding="utf-8"))


class TestReportOnlyBoundary:
    """U9 — no module opens a second publication path, and one route has one owner.

    The boundary is the only thing standing between the worker and a duplicate
    match notification. It is enforced over the module tree and the route table,
    so a later card that adds an outbox client breaks this spec before it can
    reach a review.
    """

    @pytest.mark.parametrize(("route_name", "owner"), ROUTE_OWNERS)
    def test_a_route_is_addressed_by_exactly_one_module(self, route_name: str, owner: str) -> None:
        """Every route of the table has one owning module, and the two clients own two."""
        owners = _route_owners()

        assert owners.get(route_name) == {owner}, (
            f"the {route_name} route must be addressed by exactly {owner} and no other "
            f"module; the tree addresses it from {sorted(owners.get(route_name, set()))}"
        )

    def test_no_module_opens_a_second_publication_path(self) -> None:
        """The scanned tree is the whole package, and it publishes through nothing else."""
        scanned = {_label(path) for path in _modules()}
        assert {REPORT_CLIENT, DERIVATIVE_CLIENT} <= scanned, (
            "the guard must cover the two modules that carry the boundary; it cannot see "
            f"the report or derivative client: {sorted(scanned)}"
        )

        violations = [
            violation for path in _modules() for violation in _publication_violations(path)
        ]

        assert violations == [], (
            "the report route is the single publisher of match outcomes; no module may "
            f"import an outbox, build a domain-event client or name that route: {violations}"
        )

    def test_the_route_table_carries_no_domain_events_route(self) -> None:
        """The configured surface is the three documented routes and nothing else."""
        paths = {entry.path for entry in routes.ROUTES.values()}

        assert paths == {
            "/internal/worker/heartbeat",
            "/internal/worker/report",
            "/internal/media/derivative-complete",
        }, f"the route table carries {sorted(paths)}"
        assert not any(DOMAIN_EVENTS_ROUTE in path for path in paths), (
            "the internal domain-events route must not be configured: see ADR-0004"
        )

    @pytest.mark.parametrize(
        ("shape", "source"),
        PLANTED_PUBLICATION_PATHS,
        ids=[shape for shape, _ in PLANTED_PUBLICATION_PATHS],
    )
    def test_the_guard_refuses_a_planted_publication_path(self, shape: str, source: str) -> None:
        """Each of the three shapes the card names is reported, so the guard discriminates."""
        violations = _violations(f"{shape}.py", source)

        assert violations, f"the boundary guard accepted a planted {shape}: {source!r}"

    @pytest.mark.parametrize(
        ("shape", "source"),
        ACCEPTED_PUBLICATION_SOURCES,
        ids=[shape for shape, _ in ACCEPTED_PUBLICATION_SOURCES],
    )
    def test_the_guard_accepts_a_typed_client_over_the_route_table(
        self, shape: str, source: str
    ) -> None:
        """The accepted shapes stay accepted, so the guard is not a blanket refusal."""
        violations = _violations(f"{shape}.py", source)

        assert violations == []

    def test_the_accepted_typed_client_is_attributed_to_the_route_it_publishes(self) -> None:
        """The accepted shape resolves, so the accepted row is not a tautology."""
        owners = _owners_of((("report.py", ACCEPTED_PUBLICATION_SOURCE),))

        assert owners == {"report": {"report.py"}}

    @pytest.mark.parametrize(
        ("spelling", "source"),
        KEYWORD_REPORT_PUBLISHERS,
        ids=[spelling for spelling, _ in KEYWORD_REPORT_PUBLISHERS],
    )
    def test_a_second_module_addressing_an_owned_route_is_reported(
        self, spelling: str, source: str
    ) -> None:
        """A ``route=`` call is attributed, so a second publisher of a route is named."""
        owners = _owners_of(
            (("report.py", POSITIONAL_REPORT_PUBLISHER), ("rogue_publisher.py", source))
        )

        assert owners.get("report") == {"report.py", "rogue_publisher.py"}, (
            "a second module addresses the report route through the "
            f"{spelling} keyword form; the guard attributed the route to "
            f"{sorted(owners.get('report', set()))}"
        )

    def test_an_annotated_module_constant_binds_a_route(self) -> None:
        """``NAME: str = "..."`` is a module-level string constant, as the contract reads."""
        owners = _owners_of((("report.py", ANNOTATED_CONSTANT_REPORT_PUBLISHER),))

        assert owners == {"report": {"report.py"}}


class TestReportOnlyRecord:
    """U12 — the record exists under the consumed number, and its ledger row lands.

    `docs/adr/README.md` makes a record without a row a failed delivery, and
    `docs/CONVENTIONS.md` §11.1 Q1 reserves ADR-0004 for exactly this decision.
    """

    def test_the_record_exists_under_the_consumed_number(self) -> None:
        """One record, named for the number the card consumed."""
        records = sorted(_ADR_DIRECTORY.glob(f"{CONSUMED_RECORD_NUMBER}-*.md"))

        assert len(records) == 1, (
            f"the card consumes {CONSUMED_RECORD_NUMBER}; found {[path.name for path in records]}"
        )
        assert RECORD_FILENAME.fullmatch(records[0].name), (
            f"{records[0].name} is not {CONSUMED_RECORD_NUMBER}-<lowercase-slug>.md"
        )

    def test_the_record_carries_the_four_mandatory_sections(self) -> None:
        """Context, Decision, Consequences and Alternatives each state something."""
        record = _record_text()
        empty = [section for section in MANDATORY_SECTIONS if not _prose(_section(record, section))]

        assert empty == [], (
            f"{CONSUMED_RECORD_NUMBER} must state every mandatory section with prose; "
            f"these are empty: {empty}"
        )

    def test_the_ledger_row_lands_with_the_record(self) -> None:
        """Exactly one row names the record, and its Status mirrors the record's."""
        record = _record_text()
        rows = _ledger_rows(_ADR_LEDGER.read_text(encoding="utf-8"))
        matching = [row for row in rows if row[0] == CONSUMED_RECORD_NUMBER]

        assert len(matching) == 1, (
            f"docs/adr/README.md must carry exactly one ledger row for "
            f"{CONSUMED_RECORD_NUMBER}; found {len(matching)}"
        )
        assert matching[0][2] == _record_status(record), (
            "a ledger row mirrors its record's Status cell; the row says "
            f"{matching[0][2]!r} and the record says {_record_status(record)!r}"
        )

    def test_the_reservation_is_struck_once_the_record_exists(self) -> None:
        """One number, one home: the record and its row, never a live reservation too."""
        assert _record_text(), (
            f"{CONSUMED_RECORD_NUMBER} must exist before its reservation can be checked"
        )

        reserved = _reserved_numbers(_ADR_LEDGER.read_text(encoding="utf-8"))

        assert CONSUMED_RECORD_NUMBER not in reserved, (
            f"docs/adr/README.md still reserves {CONSUMED_RECORD_NUMBER} under "
            f"`## Reserved numbers` while the record exists; the record and its ledger row "
            f"are the single home for that number, so the stale row must go in the same "
            f"pull request: {sorted(reserved)}"
        )

    def test_the_numbering_guard_passes(self) -> None:
        """The repository's own ADR guard still accepts the tree after the record lands."""
        assert _record_text(), f"{CONSUMED_RECORD_NUMBER} must exist before the guard can run"

        command = [
            sys.executable,
            "-m",
            "pytest",
            "tests/unit/test_adr_numbering.py",
            "-q",
            "-p",
            "no:cacheprovider",
        ]
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )

        assert completed.returncode == 0, (
            "tests/unit/test_adr_numbering.py must pass over the tree that carries "
            f"{CONSUMED_RECORD_NUMBER}: {completed.stdout[-2000:]}"
        )


def _record_text() -> str:
    """Return the consumed record's text, failing when it is absent.

    Returns:
        The record, read as UTF-8.

    """
    records = sorted(_ADR_DIRECTORY.glob(f"{CONSUMED_RECORD_NUMBER}-*.md"))
    assert len(records) == 1, (
        f"the card consumes {CONSUMED_RECORD_NUMBER}; found {[path.name for path in records]}"
    )
    return records[0].read_text(encoding="utf-8")


def _section(document: str, heading: str) -> str:
    """Return the body of the level-2 ``## <heading>`` section, or ``""``.

    Args:
        document: The markdown text to split.
        heading: The heading text after ``## ``.

    Returns:
        The lines between that heading and the next level-2 heading.

    """
    lines = document.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != f"## {heading}":
            continue
        body: list[str] = []
        for following in lines[index + 1 :]:
            if following.startswith("## "):
                break
            body.append(following)
        return "\n".join(body)
    return ""


def _prose(text: str) -> str:
    """Return a section's prose with its template comments removed.

    Args:
        text: The section body.

    Returns:
        The remaining text, stripped; empty when the section holds no statement.

    """
    without_comments = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    return without_comments.strip()


def _cells(line: str) -> list[str]:
    """Return one markdown table row's cells, stripped.

    Args:
        line: One line of a pipe table.

    Returns:
        The cells; empty when the line is not a table row or is a separator.

    """
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _ledger_rows(document: str) -> list[tuple[str, str, str]]:
    """Return the ledger rows, reading only the ``## Ledger`` section.

    Args:
        document: ``docs/adr/README.md`` as written.

    Returns:
        ``(number, title, status)`` per row; a missing ledger is an empty list, so
        the real-tree pin is the one that reports an absent row.

    """
    section = _section(document, "Ledger")
    rows: list[tuple[str, str, str]] = []
    for line in section.splitlines():
        cells = _cells(line)
        if len(cells) != LEDGER_ROW_CELLS:
            continue
        number = cells[0].strip("`")
        if not number.startswith("ADR-"):
            continue
        rows.append((number, cells[1], cells[2]))
    return rows


def _reserved_numbers(document: str) -> set[str]:
    """Return the numbers ``docs/adr/README.md`` still reserves for a later card.

    `docs/adr/README.md` keeps reservations in a second table under
    ``## Reserved numbers``: a number there is *not* a record yet. Once the record
    exists, the ledger row is its only home.

    Args:
        document: ``docs/adr/README.md`` as written.

    Returns:
        The reserved ``ADR-NNNN`` numbers, with the table's backticks stripped.

    """
    numbers: set[str] = set()
    for line in _section(document, "Reserved numbers").splitlines():
        cells = _cells(line)
        if len(cells) != RESERVED_ROW_CELLS:
            continue
        number = cells[0].strip("`")
        if number.startswith("ADR-"):
            numbers.add(number)
    return numbers


def _record_status(document: str) -> str | None:
    """Return the record's ``| Status |`` cell.

    Args:
        document: The record's text.

    Returns:
        The status, or ``None`` when the record carries no Status row.

    """
    match = re.search(r"^\|\s*Status\s*\|\s*(?P<status>[^|]*?)\s*\|", document, re.MULTILINE)
    return cast("str", match.group("status")) if match else None
