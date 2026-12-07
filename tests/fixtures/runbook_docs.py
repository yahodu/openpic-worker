"""Readers the `tests/docs/` specs use to police the operator runbooks.

The runbooks are prose, so the specs in `tests/docs/` cannot import them. They
read the markdown from disk and assert over the structures the runbooks must
carry: a fenced command block, a markdown table with named columns, a
backticked module path, a backticked environment variable, a dotted event name,
the paragraph that describes the container probe, and the sentences of that
paragraph.

Every reader is pure and takes text, so a spec can hand it the document it read
without touching the filesystem a second time.

Contract: `docs/CONVENTIONS.md` §2 (a documentation-only story is the one kind
that may skip the iron law, and it must say so) and §3 (the `docs` marker).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

#: The directory the three runbooks live in, relative to the checkout root.
RUNBOOK_DIRECTORY = Path("docs") / "runbook"

#: The operations runbook: start, stop, scale, the failure-mode table.
OPERATIONS_RUNBOOK = RUNBOOK_DIRECTORY / "operations.md"

#: The provider-swap runbook: one section per port and its adapter.
PROVIDER_SWAP_RUNBOOK = RUNBOOK_DIRECTORY / "provider-swap.md"

#: The model-swap runbook, and the completed environment table.
MODEL_SWAP_RUNBOOK = RUNBOOK_DIRECTORY / "model-swap.md"

#: The example environment file the environment table is completed from.
ENVIRONMENT_TEMPLATE = Path(".env.example")

#: The worker's ADR directory, the only place a `ADR-NNNN` citation may land.
ADR_DIRECTORY = Path("docs") / "adr"

#: The contract documents a runbook may cite by section number.
CONTRACT_DOCUMENTS = (
    Path("docs") / "CONVENTIONS.md",
    Path("docs") / "API Contract.md",
    Path("docs") / "Notification and Database Design.md",
)

_HEADING = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>\S.*?)\s*$")
_FENCE = re.compile(r"^\s*(?P<fence>```|~~~)")
_BACKTICK = re.compile(r"`(?P<body>[^`\n]+)`")
_DEFAULT = re.compile(r"Default:\s*(?P<value>.+)\.\s*$")
_SEPARATOR_CELL = re.compile(r"^[-: ]+$")
_WORKER_MARKER = "# (worker)"

#: The event-name prefixes the worker actually emits (conventions §6.4). A
#: backticked token with one of these prefixes is asserted to be a real event,
#: so a runbook cannot send an operator after a name no code logs.
EVENT_PREFIXES = (
    "admin",
    "compute",
    "contract",
    "inference",
    "internal_api",
    "logging",
    "media",
    "pipeline",
    "queue",
    "runtime",
    "scheduler",
    "security",
    "spool",
    "storage",
    "worker",
)

#: The suffixes a backticked token must carry to be read as a repository path.
_PATH_SUFFIXES = (".py", ".md", ".toml", ".yml", ".yaml", ".json")


def read_document(root: Path, relative: Path) -> str:
    """Return the text of a document that must be committed.

    Args:
        root: The checkout root.
        relative: The document's path, relative to `root`.

    Returns:
        The document's text.

    """
    path = root / relative
    assert path.is_file(), (
        f"{relative} must be committed; the runbook set is the deliverable of this card"
    )
    text = path.read_text(encoding="utf-8")
    assert text.strip(), f"{relative} must not be empty"
    return text


#: The word every sentence about the container probe carries.
HEALTHCHECK_WORD = "healthcheck"

#: A blank line, which ends a paragraph.
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def healthcheck_paragraphs(text: str) -> tuple[str, ...]:
    """Return the blank-line separated paragraphs that name the healthcheck.

    The healthcheck pins are scoped to a paragraph, not to the document: a
    runbook that names the probe's mode in one paragraph still leaves the
    sentence an operator reads in another unable to reproduce the probe. Both
    healthcheck pins read the paragraphs through this function, so the unit of
    an assertion is the same on both sides.

    Args:
        text: A markdown document, normally the operations runbook.

    Returns:
        One string per paragraph naming the healthcheck, in document order.

    """
    paragraphs: list[str] = []

    for block in _PARAGRAPH_BREAK.split(text):
        stripped = block.strip()
        if HEALTHCHECK_WORD in stripped:
            paragraphs.append(stripped)

    return tuple(paragraphs)


#: A sentence ends at `.`, `!` or `?` followed by whitespace. A path such as
#: `tests/integration/test_boot.py` carries no whitespace after its dot, so it
#: stays inside one sentence: only the space after a real terminator starts the
#: next one. That is why `10 s` and a `.py` token never split a sentence.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> tuple[str, ...]:
    """Return the sentences of a paragraph, in document order.

    A healthcheck paragraph can carry several sentences, and only one of them
    need name the probe's mode: scoping an assertion to the paragraph lets a
    stale sentence sit beside the mode and pass. Splitting the paragraph first
    makes each sentence the unit of every rule over it.

    The runbook is hard-wrapped, so the whitespace a sentence carries is the
    wrap and not the text: the runs are folded to one space, which keeps a
    reported sentence readable as one line and a reflow of the document
    invisible to a caller.

    Args:
        text: A paragraph, normally one returned by `healthcheck_paragraphs`.

    Returns:
        One string per sentence, with its whitespace folded, and an empty
        trailing part dropped.

    """
    found: list[str] = []

    for part in _SENTENCE_BREAK.split(text):
        folded = " ".join(str(part).split())
        if folded:
            found.append(folded)

    return tuple(found)


@dataclass(frozen=True)
class EnvironmentVariable:
    """One `NAME=placeholder` line of `.env.example`, with its comment block."""

    name: str
    placeholder: str
    comment: tuple[str, ...]

    @property
    def worker(self) -> bool:
        """Whether the template marks this line as a `Settings` field."""
        return any(line.startswith(_WORKER_MARKER) for line in self.comment)

    @property
    def documented_default(self) -> str | None:
        """The default the comment block documents, or ``None``."""
        for line in self.comment:
            found = _DEFAULT.search(line)
            if found is not None:
                return str(found.group("value")).strip()
        return None


def environment_variables(template: str) -> tuple[EnvironmentVariable, ...]:
    """Parse the example environment template into its documented lines.

    A comment block introduces the assignments under it, and an assignment with
    no comment of its own inherits the block above it when no blank line
    separates them: `.env.example` documents a pair such as the storage
    credential with one comment, so the second name carries the same marker.

    Args:
        template: Contents of `.env.example`.

    Returns:
        One entry per `NAME=value` line, in file order.

    """
    entries: list[EnvironmentVariable] = []
    comment: list[str] = []
    previous: tuple[str, ...] = ()
    after_blank = True

    for raw_line in template.splitlines():
        line = raw_line.strip()

        if not line:
            comment = []
            after_blank = True
            continue

        if line.startswith("#"):
            comment.append(line)
            after_blank = False
            continue

        attached = tuple(comment) if comment or after_blank else previous
        name, _, placeholder = line.partition("=")
        entries.append(
            EnvironmentVariable(
                name=name.strip(),
                placeholder=placeholder.strip(),
                comment=attached,
            )
        )
        previous = attached
        comment = []
        after_blank = False

    return tuple(entries)


def worker_variables(template: str) -> tuple[EnvironmentVariable, ...]:
    """Return the template lines the file marks as `Settings` fields.

    Args:
        template: Contents of `.env.example`.

    Returns:
        The entries whose comment block carries the `(worker)` marker.

    """
    return tuple(entry for entry in environment_variables(template) if entry.worker)


def compose_only_variables(template: str) -> tuple[EnvironmentVariable, ...]:
    """Return the template lines the file marks as docker-compose-only.

    Args:
        template: Contents of `.env.example`.

    Returns:
        The entries whose comment block never carries the `(worker)` marker.

    """
    return tuple(entry for entry in environment_variables(template) if not entry.worker)


@dataclass(frozen=True)
class Table:
    """A markdown table: one header row and its body rows."""

    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def column(self, needle: str) -> int | None:
        """Return the index of the first header cell containing `needle`.

        Args:
            needle: A case-insensitive substring of the header cell.

        Returns:
            The column index, or ``None`` when no header cell carries it.

        """
        lowered = needle.lower()
        for index, cell in enumerate(self.header):
            if lowered in cell.lower():
                return index
        return None

    def cell(self, row: tuple[str, ...], needle: str) -> str | None:
        """Return `row`'s cell under the column named by `needle`.

        Args:
            row: One body row.
            needle: The header substring naming the column.

        Returns:
            The stripped cell, or ``None`` when the column or the cell is absent.

        """
        index = self.column(needle)
        if index is None or index >= len(row):
            return None
        return row[index].strip()


def _unfenced_lines(text: str) -> Iterator[str]:
    """Yield the lines of `text` that are not inside a fenced code block.

    Args:
        text: A markdown document.

    Yields:
        Every line outside a fence, in document order.

    """
    inside_fence = False

    for line in text.splitlines():
        if _FENCE.match(line):
            inside_fence = not inside_fence
            continue
        if not inside_fence:
            yield line


def _split_cells(line: str) -> tuple[str, ...]:
    """Split a table row into cells, ignoring a pipe inside a backticked span.

    A placeholder copied from `.env.example` can carry an alternation
    (``<s3|memory>``), and a naive split would shift every column after it.

    Args:
        line: One table row, with its outer pipes.

    Returns:
        The stripped cells of the row.

    """
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]

    cells: list[str] = []
    current: list[str] = []
    inside_span = False

    for character in body:
        if character == "`":
            inside_span = not inside_span
        if character == "|" and not inside_span:
            cells.append("".join(current).strip())
            current = []
            continue
        current.append(character)

    cells.append("".join(current).strip())

    return tuple(cells)


def tables(text: str) -> tuple[Table, ...]:
    """Parse every markdown table in a document, ignoring fenced code.

    Args:
        text: A markdown document.

    Returns:
        The tables in document order. A row of dashes and colons is the
        separator under a header, not a body row.

    """
    parsed: list[Table] = []
    header: tuple[str, ...] | None = None
    rows: list[tuple[str, ...]] = []

    for line in _unfenced_lines(text):
        stripped = line.strip()

        if not stripped.startswith("|"):
            if header is not None:
                parsed.append(Table(header=header, rows=tuple(rows)))
                header = None
                rows = []
            continue

        cells = _split_cells(stripped)

        if header is None:
            header = cells
            continue

        if cells and all(_SEPARATOR_CELL.match(cell) for cell in cells):
            continue

        rows.append(cells)

    if header is not None:
        parsed.append(Table(header=header, rows=tuple(rows)))

    return tuple(parsed)


def sections(text: str) -> tuple[tuple[str, str], ...]:
    """Split a document into its heading blocks.

    Args:
        text: A markdown document.

    Returns:
        One `(heading, body)` pair per heading, in document order. The body runs
        to the next heading of any level, so a sub-section is also addressable
        by the section that contains its heading.

    """
    blocks: list[tuple[str, list[str]]] = []

    for line in text.splitlines():
        found = _HEADING.match(line)

        if found is not None:
            blocks.append((found.group("title"), []))
            continue

        if blocks:
            blocks[-1][1].append(line)

    return tuple((heading, "\n".join(body)) for heading, body in blocks)


def section_containing(text: str, needle: str) -> str:
    """Return the heading and body of every section that names `needle`.

    Args:
        text: A markdown document.
        needle: The literal token the section must carry.

    Returns:
        The concatenated matching sections, joined by a blank line, so a missing
        token fails against the section rather than against the whole document.

    """
    return "\n\n".join(
        f"{heading}\n{body}"
        for heading, body in sections(text)
        if needle in heading or needle in body
    )


def backticked(text: str) -> tuple[str, ...]:
    """Return every backticked token in a document, in order.

    Args:
        text: A markdown document.

    Returns:
        The span of each `` `...` `` pair.

    """
    return tuple(str(found.group("body")).strip() for found in _BACKTICK.finditer(text))


def event_tokens(text: str) -> tuple[str, ...]:
    """Return the backticked tokens that are shaped like a worker log event.

    A token qualifies when its first segment is one of the worker's event
    prefixes and it carries at least one dot (`pipeline.lease_lost`). A dotted
    module path (`openpic_worker.admin.vector_backfill`) and a host name are
    never read as an event.

    Args:
        text: A markdown document.

    Returns:
        The event-shaped tokens, in order.

    """
    events: list[str] = []

    for token in backticked(text):
        head, _, tail = token.partition(".")
        if not tail or head not in EVENT_PREFIXES:
            continue
        if re.fullmatch(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+", token) is None:
            continue
        events.append(token)

    return tuple(events)


def path_tokens(text: str) -> tuple[str, ...]:
    """Return the backticked tokens that name a file in this repository.

    Args:
        text: A markdown document.

    Returns:
        The tokens that start with a tracked root or with the package name and
        end in a known suffix, with a trailing `:line` reference removed.

    """
    paths: list[str] = []

    for token in backticked(text):
        candidate = token.split(":", maxsplit=1)[0].strip()
        if not candidate.endswith(_PATH_SUFFIXES):
            continue
        if candidate.startswith("openpic_worker/") or re.fullmatch(
            r"(src|tests|docs|scripts|\.github)/[\w./-]+", candidate
        ):
            paths.append(candidate)

    return tuple(paths)


def repository_path(root: Path, token: str) -> Path:
    """Resolve a backticked path token against the checkout.

    Args:
        root: The checkout root.
        token: A token returned by `path_tokens`.

    Returns:
        The path the token names: `openpic_worker/...` resolves under `src/`,
        everything else under `root`.

    """
    if token.startswith("openpic_worker/"):
        return root / "src" / token
    return root / token


def adr_tokens(text: str) -> tuple[str, ...]:
    """Return every `ADR-NNNN` citation in a document, in order and deduplicated.

    Args:
        text: A markdown document.

    Returns:
        The cited record numbers, spelled `ADR-0000`.

    """
    return tuple(dict.fromkeys(re.findall(r"\bADR-\d{4}\b", text)))


def uppercase_tokens(text: str) -> tuple[str, ...]:
    """Return the backticked SCREAMING_SNAKE tokens, which are variable names.

    Args:
        text: A markdown document.

    Returns:
        The distinct tokens matching `[A-Z][A-Z0-9_]+`, in order.

    """
    found = (
        token
        for token in backticked(text)
        if re.fullmatch(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+", token) is not None
    )
    return tuple(dict.fromkeys(found))


def fenced_blocks(text: str) -> tuple[str, ...]:
    """Return the body of every fenced code block, in document order.

    Args:
        text: A markdown document.

    Returns:
        One string per fenced block.

    """
    blocks: list[str] = []
    body: list[str] | None = None

    for line in text.splitlines():
        if _FENCE.match(line):
            if body is None:
                body = []
            else:
                blocks.append("\n".join(body))
                body = None
            continue
        if body is not None:
            body.append(line)

    return tuple(blocks)
