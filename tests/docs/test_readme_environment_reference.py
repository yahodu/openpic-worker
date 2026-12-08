"""E1 — the README environment tables mirror `.env.example` and the settings model.

`README.md` carries the repository's environment reference and `.env.example` is
the template behind it. The template is pinned against the model elsewhere —
`tests/unit/test_settings.py` refuses a field the template does not document and
pins every documented default case by case — but the README was pinned by
nothing: a field added to `Settings` and to the template could ship with the
mirror stale, a default could be retyped wrong, and a field removed from the
model could linger in a table a reader trusts.

These specs are the missing half of that guard. They are characterization pins:
`main` after the README landed (PR #375) satisfies every one of them, so the
evidence is a planted defect per property rather than a red suite. The two
readers that turn a model into words (`_rendered_default`) and a heading into an
anchor (`_slug`) are pinned as well, because a wrong reader agrees with a wrong
table and leaves a green suite behind the drift it exists to catch.

Three blind spots of a name-keyed index are closed here, each with its own spec:
a second row for one variable is invisible to an index that keeps the later row
whatever its order, a compose-only key filed as a worker setting claims a knob
the worker never reads, and the two anchor readers share one fence rule so a
README snippet that documents link syntax is not read as a dead link. The
`<details>` walk carries that same fence rule: a block shape taught inside a
fenced snippet is sample text, and the real table below the closing fence is
still read. The rule is where the opener sits, not what the body holds: a real
block that shows a fenced sample inside its body is still a group, and its
summary still labels the real table below that sample.

Contract: `docs/CONVENTIONS.md` §3 (the `docs` marker and the layer that runs on
every pull request), §7 (configuration arrives from the environment, and every
knob is a `Settings` field) and §9 (a secret is a `SecretStr`, so it has no
documented default).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import pytest
from fixtures.runbook_docs import ENVIRONMENT_TEMPLATE, Table, environment_variables, tables
from openpic_worker.config.settings import Settings
from pydantic import SecretStr

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pydantic.fields import FieldInfo

pytestmark = pytest.mark.docs

#: The environment reference the README mirrors, relative to the checkout root.
README = Path("README.md")

#: The template's four docker-compose keys. The worker never reads them, and no
#: `Settings` field answers to them, so their expected rows cannot come from the
#: model: they are named here, and a removed one must not vanish from the docs.
COMPOSE_ONLY_VARIABLES = (
    "UPSTASH_REDIS_REST_URL",
    "UPSTASH_REDIS_REST_TOKEN",
    "MINIO_ROOT_USER",
    "MINIO_ROOT_PASSWORD",
)

#: The summary text of the `<details>` block that documents the compose keys.
COMPOSE_SECTION = "docker compose only"

#: The Default cell's rendering for a value a deployment may leave unset.
UNSET = "*(unset)*"

#: The Default cell's rendering for an empty sequence.
NONE = "*(none)*"

#: The Required cell's text for a variable a deployment must set.
REQUIRED = "yes"

#: A table row whose first cell is exactly one backticked environment name. The
#: underscore requirement keeps a step label, a channel name or a status word
#: from being read as a variable.
_VARIABLE_ROW = re.compile(r"^`(?P<name>[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)`$")

#: A `<details>` block, whose summary names the group of rows below it.
_DETAILS_BLOCK = re.compile(r"<details>(?P<body>.*?)</details>", re.DOTALL)

#: The summary line inside a `<details>` block.
_SUMMARY = re.compile(r"<summary>(?P<label>.*?)</summary>", re.DOTALL)

#: An HTML tag, so the `<strong>` a summary wraps its label in is not part of it.
_TAG = re.compile(r"<[^>]+>")

#: A markdown heading, at the start of its own line.
_HEADING = re.compile(r"^#{1,6}\s+(?P<title>\S.*?)\s*$")

#: A fenced code block's opening or closing fence.
_FENCE = re.compile(r"^\s*(?:```|~~~)")

#: An in-document link to a heading, written `](#anchor)`.
_ANCHOR_LINK = re.compile(r"\]\(#(?P<fragment>[^)\s]*)\)")

#: The template's section divider, `# --- Worker lifecycle ---`.
_TEMPLATE_SECTION = re.compile(r"^#\s*-{2,}\s*(?P<label>.+?)\s*-{2,}\s*$")

#: A `](#…)` link to an anchor no heading generates, as a README snippet that
#: documents link syntax would carry it inside a fence.
FENCED_ANCHOR = "lets-bootstrap-this"

#: A document whose tables sit on both sides of two `<details>` blocks: an
#: ungrouped table before the first block, one between the two blocks and one
#: after the last, plus one table inside each block. It is small enough to read
#: in a failure message and it puts the block order and the document order at
#: odds, which is the only way to tell the two readers apart.
GROUPED_DOCUMENT = """\
| Variable | Required | Default |
| --- | --- | --- |
| `OUTSIDE_EARLY` | no | *(unset)* |

<details>
<summary><strong>Worker lifecycle</strong></summary>

| Variable | Required | Default |
| --- | --- | --- |
| `INNER_LIFECYCLE` | yes | `8` |

</details>

| Variable | Required | Default |
| --- | --- | --- |
| `OUTSIDE_BETWEEN` | no | `true` |

<details>
<summary><strong>docker compose only</strong></summary>

| Variable | Required | Default |
| --- | --- | --- |
| `UPSTASH_REDIS_REST_URL` | yes | *(unset)* |

</details>

| Variable | Required | Default |
| --- | --- | --- |
| `OUTSIDE_LATE` | no | `/var/lib/openpic/spool` |
"""

#: One variable documented outside a `<details>` block first and inside one
#: later. "Keeps the later row" and "keeps the row the reader met last" are the
#: same rule on a document in order and opposite rules on a reordered sequence.
OUTSIDE_THEN_INSIDE_DOCUMENT = """\
| Variable | Required | Default |
| --- | --- | --- |
| `DUPLICATED_VARIABLE` | no | *(unset)* |

<details>
<summary><strong>Worker lifecycle</strong></summary>

| Variable | Required | Default |
| --- | --- | --- |
| `DUPLICATED_VARIABLE` | yes | `7` |

</details>
"""

#: A README that teaches the `<details>` shape inside a fenced `markdown`
#: snippet — the realistic "copy this to add a variable" example — and then
#: documents a real table below the closing fence. The snippet's table is
#: sample text, and the real table is the only table the page serves: a reader
#: that restarts its fence state per segment reports the sample and drops the
#: real one, which is the opposite of both.
FENCED_EXAMPLE_DOCUMENT = """\
To document a new variable, copy this shape:

```markdown
<details>
<summary><strong>example</strong></summary>

| Variable | Required | Default |
| --- | --- | --- |
| `EXAMPLE_ONE` | no | *(unset)* |

</details>
```

| Variable | Required | Default |
| --- | --- | --- |
| `REAL_AFTER_FENCE` | yes | `9` |
"""

#: A real `<details>` block — its opening tag sits outside every fence — that
#: shows a fenced `markdown` sample inside its body, the shape a section that
#: teaches its own table writes, and documents a real table below the sample.
#: One more table follows the block. The opener decides: the block is a group,
#: so its summary labels the real table inside it, while the sample table in the
#: fence documents nothing. A walk that drops a block because its body carries a
#: fence line loses the label and reports the inside table as ungrouped.
REAL_BLOCK_WITH_FENCED_SAMPLE_DOCUMENT = """\
<details>
<summary><strong>real</strong></summary>

```markdown
| Variable | Required | Default |
| --- | --- | --- |
| `SAMPLE_ONLY` | no | *(unset)* |
```

| Variable | Required | Default |
| --- | --- | --- |
| `REAL_IN_REAL` | yes | `9` |

</details>

| Variable | Required | Default |
| --- | --- | --- |
| `AFTER` | no | `true` |
"""


class VariableRow(NamedTuple):
    """One table row that documents an environment variable."""

    name: str
    #: The `<details>` summary the row's table sits under, or ``""`` when the
    #: table is outside a `<details>` block.
    group: str
    table: Table
    row: tuple[str, ...]


#: The `Settings` fields, keyed by the name the environment uses.
_FIELDS: dict[str, FieldInfo] = {name.upper(): info for name, info in Settings.model_fields.items()}

#: The variables a deployment must set: the model declares no default.
REQUIRED_VARIABLES = tuple(
    pytest.param(name, id=name) for name in sorted(_FIELDS) if _FIELDS[name].is_required()
)

#: The variables a deployment may omit: the model declares a default.
DEFAULTED_VARIABLES = tuple(
    pytest.param(name, id=name) for name in sorted(_FIELDS) if not _FIELDS[name].is_required()
)

#: One default per rendering the Default column can carry, so the reader cannot
#: drift from the column it reads.
RENDERED_DEFAULT_CASES = (
    pytest.param(True, "true", id="true"),
    pytest.param(False, "false", id="false"),
    pytest.param(None, UNSET, id="none"),
    pytest.param("", UNSET, id="empty-string"),
    pytest.param(SecretStr(""), UNSET, id="empty-secret"),
    pytest.param((), NONE, id="empty-tuple"),
    pytest.param(8, "8", id="integer"),
    pytest.param(0.3, "0.3", id="float"),
    pytest.param(Path("/var/lib/openpic/spool"), "/var/lib/openpic/spool", id="path"),
)

#: One heading per shape the anchor rule has to survive: plain words, an emoji
#: prefix, punctuation the slug drops, a slash, and the leading number of a step.
SLUG_CASES = (
    pytest.param("OpenPic Worker", "openpic-worker", id="plain"),
    pytest.param("🧱 Architecture", "-architecture", id="emoji"),
    pytest.param("🚀 Quickstart (local)", "-quickstart-local", id="parentheses"),
    pytest.param("🔁 CI/CD", "-cicd", id="slash"),
    pytest.param("1. Install", "1-install", id="numbered-step"),
)


@pytest.fixture(scope="module")
def readme(repo_root: Path) -> str:
    """Return the root README's text.

    Args:
        repo_root: The checkout root, from the session fixture.

    Returns:
        The README's text.

    """
    path = repo_root / README

    assert path.is_file(), (
        "README.md must hold the environment reference these specs mirror; the file is missing"
    )

    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def template(repo_root: Path) -> str:
    """Return `.env.example`'s text, the template the README mirrors.

    Args:
        repo_root: The checkout root, from the session fixture.

    Returns:
        The template's text.

    """
    return (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")


def _rendered_default(value: object) -> str:
    """Render a model default the way the README's Default column writes it.

    Args:
        value: A field's default, taken from the model.

    Returns:
        `true` or `false` for a boolean, `*(unset)*` for a secret, `None` or the
        empty string, `*(none)*` for an empty sequence, and the value's own text
        otherwise.

    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, SecretStr):
        return UNSET
    if value is None or value == "":
        return UNSET
    if isinstance(value, tuple):
        return NONE
    return str(value)


def _normalised(cell: str) -> str:
    """Collapse a table cell to its words, without markdown or wrap noise.

    Args:
        cell: One table cell, as the row splitter returned it.

    Returns:
        The cell's text, lower-cased, with the backticks, the emphasis marks and
        any run of whitespace removed.

    """
    cleaned = cell.replace("`", "").replace("*", "")
    return " ".join(cleaned.split()).lower()


def _documents_value(cell: str, value: str) -> bool:
    """Say whether a cell states `value` as its own token, not part of a longer one.

    Args:
        cell: The cell's text, markdown included.
        value: The rendered default the cell must state.

    Returns:
        ``True`` when the cell carries the value with a non-word character on
        each side, so a retyped `0.3` is not found inside `0.35` and a retyped
        `100` is not found inside `1000`.

    """
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", cell) is not None


def _variable_rows(text: str) -> tuple[VariableRow, ...]:
    """Index every table row that documents an environment variable.

    Args:
        text: A markdown document, normally the README.

    Returns:
        One record per row whose first cell is exactly one backticked variable
        name, in document order. Every row is kept, so a variable documented
        twice appears twice: a dict would keep only the later row and hide the
        duplicate that `TestNoDuplicateRows` exists to catch.

    """
    rows: list[VariableRow] = []

    for label, table in _tables_by_group(text):
        for row in table.rows:
            if not row:
                continue
            found = _VARIABLE_ROW.match(row[0])
            if found is not None:
                rows.append(VariableRow(found.group("name"), label, table, row))

    return tuple(rows)


def _rows_by_variable(text: str) -> dict[str, tuple[Table, tuple[str, ...]]]:
    """Index the table rows that document an environment variable by name.

    Args:
        text: A markdown document, normally the README.

    Returns:
        One `(table, row)` pair per variable named in a row's first cell, keyed
        by the variable's name. A variable documented twice keeps the later row,
        so no spec may rest on that: the README is pinned to hold one row per
        variable.

    """
    return {
        documented.name: (documented.table, documented.row) for documented in _variable_rows(text)
    }


def _summary_label(body: str) -> str:
    """Return the words of a `<details>` body's summary, without its markup.

    Args:
        body: The text between `<details>` and `</details>`.

    Returns:
        The summary's text, or the empty string when the block carries none.

    """
    summary = _SUMMARY.search(body)
    if summary is None:
        return ""
    return " ".join(_TAG.sub("", summary.group("label")).split())


def _fenced_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return the offset range of every fenced code block, fences included.

    The block walk needs offsets, not lines: a `<details>` match is kept or
    dropped by where it starts, so each tag is tested against these ranges
    rather than against the segment it happened to be parsed in. An opening
    fence with no closing one runs to the end of the document.

    Args:
        text: A markdown document.

    Returns:
        One `(start, end)` pair per fenced block, in document order, with the
        opening and closing fence lines inside the range.

    """
    spans: list[tuple[int, int]] = []
    opening: int | None = None
    offset = 0

    for line in text.splitlines(keepends=True):
        if _FENCE.match(line):
            if opening is None:
                opening = offset
            else:
                spans.append((opening, offset + len(line)))
                opening = None
        offset += len(line)

    if opening is not None:
        spans.append((opening, offset))

    return tuple(spans)


def _details_blocks(text: str) -> Iterator[re.Match[str]]:
    """Yield the `<details>` blocks that start outside a fenced code block.

    A README that teaches the block shape inside a fence — the realistic "copy
    this to add a variable" example — writes the tags as sample text. Reading
    them as real groups makes the rest of the document look like block bodies
    or fenced text, and either error drops the tables that follow. Skipping a
    match whose start sits inside a fence keeps the document's own pairing.

    Args:
        text: A markdown document.

    Yields:
        Every `<details> … </details>` match whose opening tag is not inside a
        fence, in document order.

    """
    fenced = _fenced_spans(text)

    for block in _DETAILS_BLOCK.finditer(text):
        if not any(start <= block.start() < end for start, end in fenced):
            yield block


def _tables_by_group(text: str) -> tuple[tuple[str, Table], ...]:
    """Pair every table with the `<details>` group it sits in, in document order.

    The group is the block's summary, so a table is read as "the rows under
    `docker compose only`" rather than as "a table whose header happens to look
    like that one".

    The walk advances one segment at a time — the text before a block, the
    block's body, the text after it — and pairs each segment's tables with the
    label that applies where they sit. Collecting the blocks first and the
    outside text afterwards would return every grouped table ahead of every
    ungrouped one, and `_rows_by_variable` keeps the later row: a variable
    documented outside and again inside would then resolve to the outside row
    whatever the order the document wrote them in.

    Only blocks that start outside a fence take part, so a `<details>` example
    a snippet teaches is sample text and not a group; dropping the match keeps
    the trailing segment outside a fence too, so the table below the closing
    fence is still read. A segment therefore begins outside a fence whenever
    the document's fences are balanced, which is the fence state `tables()`
    needs for each call.

    Args:
        text: A markdown document.

    Returns:
        One `(label, table)` pair per table, in document order, with the empty
        label for a table outside every `<details>` block.

    """
    grouped: list[tuple[str, Table]] = []
    cursor = 0

    for block in _details_blocks(text):
        grouped.extend(("", table) for table in tables(text[cursor : block.start()]))
        label = _summary_label(block.group("body"))
        grouped.extend((label, table) for table in tables(block.group("body")))
        cursor = block.end()

    grouped.extend(("", table) for table in tables(text[cursor:]))

    return tuple(grouped)


def _compose_table(text: str) -> Table | None:
    """Return the table under the `docker compose only` summary.

    Args:
        text: The README's text.

    Returns:
        The first table inside the `<details>` block whose summary names the
        compose-only group, or ``None`` when that block is gone.

    """
    for label, table in _tables_by_group(text):
        if COMPOSE_SECTION in label:
            return table
    return None


def _variable_names(table: Table) -> tuple[str, ...]:
    """Return the environment names a table names in its rows' first cells.

    Args:
        table: One parsed markdown table.

    Returns:
        The variable names, in row order.

    """
    names: list[str] = []

    for row in table.rows:
        if not row:
            continue
        found = _VARIABLE_ROW.match(row[0])
        if found is not None:
            names.append(found.group("name"))

    return tuple(names)


def _template_sections(template: str) -> dict[str, str]:
    """Map each `.env.example` key to the section divider above it.

    The template groups its keys under `# --- Worker lifecycle ---`-style
    dividers, so a failure message can send a reader to the table that belongs
    beside the key instead of to the file as a whole.

    Args:
        template: Contents of `.env.example`.

    Returns:
        The section label per key. A key before the first divider maps to the
        empty string.

    """
    sections: dict[str, str] = {}
    label = ""

    for raw_line in template.splitlines():
        line = raw_line.strip()
        divider = _TEMPLATE_SECTION.match(line)
        if divider is not None:
            label = divider.group("label")
            continue
        if not line or line.startswith("#"):
            continue
        name, _, _ = line.partition("=")
        sections[name.strip()] = label

    return sections


def _missing_row_hint(sections: dict[str, str], name: str) -> str:
    """Say which template section a missing README row belongs to.

    Args:
        sections: The template's key-to-section map.
        name: The variable that has no README row.

    Returns:
        A clause naming the template section, or saying the template omits the
        key too.

    """
    label = sections.get(name)
    if label is None:
        return ".env.example does not declare it either, so add the template line first"
    return f'.env.example groups it under "{label}"'


def _slug(title: str) -> str:
    """Return the anchor GitHub generates for a heading.

    The rule lower-cases the heading, drops every character that is not a word
    character, a hyphen or a space — which strips an emoji and leaves the space
    after it — and turns each remaining space into a hyphen, so
    `## 🧱 Architecture` anchors to `#-architecture`.

    Args:
        title: A heading's text, without its `#` markers.

    Returns:
        The anchor fragment GitHub would serve for that heading.

    """
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def _lines_outside_fences(text: str) -> Iterator[str]:
    """Yield the lines of a document that are not inside a fenced code block.

    The heading reader and the link reader share this one walk, so a `#` line
    and a `](#…)` link inside a fence are read the same way: as the sample a
    snippet teaches, not as a heading and not as a link the page serves.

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


def _heading_slugs(text: str) -> set[str]:
    """Return the anchor of every heading outside a fenced code block.

    Args:
        text: A markdown document.

    Returns:
        One anchor per heading. A `#` line inside a fence is a shell comment or
        a snippet, not a heading, so it generates no anchor.

    """
    slugs: set[str] = set()

    for line in _lines_outside_fences(text):
        found = _HEADING.match(line)
        if found is not None:
            slugs.add(_slug(found.group("title")))

    return slugs


def _anchor_fragments(text: str) -> tuple[str, ...]:
    """Return every fragment an in-document link points at.

    Args:
        text: A markdown document.

    Returns:
        The fragment of each `](#…)` link outside a fenced block, in document
        order. A `](#…)` inside a fence is the example a snippet teaches, not a
        link the page serves, so it is skipped by the same rule the heading
        reader applies to a `#` line: otherwise a README that documents link
        syntax reports a dead anchor nobody wrote.

    """
    fragments: list[str] = []

    for line in _lines_outside_fences(text):
        fragments.extend(str(found.group("fragment")) for found in _ANCHOR_LINK.finditer(line))

    return tuple(fragments)


class TestDocumentedSurface:
    """E1 — the README documents every setting, and no variable that is not one."""

    def test_every_settings_field_has_a_readme_row(self, readme: str, template: str) -> None:
        """A field with no README row is configuration nobody can look up."""
        rows = _rows_by_variable(readme)
        sections = _template_sections(template)
        missing = [
            f"{name} ({_missing_row_hint(sections, name)})"
            for name in sorted(_FIELDS)
            if name not in rows
        ]

        assert missing == [], (
            "README.md must document every Settings field: add a row whose first cell is "
            "the backticked variable name, in the table of the section that owns it — "
            f"no row for: {missing}"
        )

    def test_every_worker_key_in_the_template_has_a_readme_row(
        self, readme: str, template: str
    ) -> None:
        """The template is the source of truth, so its worker keys are documented."""
        rows = _rows_by_variable(readme)
        keys = {entry.name for entry in environment_variables(template)} & set(_FIELDS)
        missing = sorted(name for name in keys if name not in rows)

        assert missing == [], (
            "README.md must document every `.env.example` key that is a Settings field; "
            f"no row for: {missing}"
        )

    def test_every_template_key_is_a_settings_field_or_a_compose_key(self, template: str) -> None:
        """A template key the model does not read is a knob that does nothing."""
        declared = {entry.name for entry in environment_variables(template)}
        unknown = sorted(declared - set(_FIELDS) - set(COMPOSE_ONLY_VARIABLES))

        assert unknown == [], (
            ".env.example must declare only Settings fields and the four compose-only "
            f"keys; these are neither: {unknown}"
        )


class TestComposeOnlyKeys:
    """E1 — the keys compose reads and the worker never does stay visible."""

    def test_the_compose_only_keys_are_documented(self, readme: str) -> None:
        """An operator loses the schema password from the docs without this row set."""
        table = _compose_table(readme)

        assert table is not None, (
            f'README.md must keep the `<details>` block whose summary says "{COMPOSE_SECTION}", '
            "so the compose keys the worker never reads stay documented"
        )
        missing = sorted(set(COMPOSE_ONLY_VARIABLES) - set(_variable_names(table)))

        assert missing == [], (
            f'the "{COMPOSE_SECTION}" table in README.md must list every compose key '
            f"`.env.example` declares; missing: {missing}"
        )

    def test_the_compose_only_table_lists_nothing_else(self, readme: str) -> None:
        """A row under that summary claims the worker never reads the variable."""
        table = _compose_table(readme)

        assert table is not None, (
            f'README.md must keep the `<details>` block whose summary says "{COMPOSE_SECTION}"'
        )
        extra = sorted(set(_variable_names(table)) - set(COMPOSE_ONLY_VARIABLES))

        assert extra == [], (
            f'the "{COMPOSE_SECTION}" table says the worker never reads these variables, so '
            f"it must hold only the four compose keys; it also lists: {extra}"
        )

    def test_a_compose_only_key_is_not_a_row_in_a_worker_table(self, readme: str) -> None:
        """A compose key filed as a worker setting claims a knob that does not exist."""
        leaked: list[str] = []

        for label, table in _tables_by_group(readme):
            if COMPOSE_SECTION in label:
                continue
            leaked.extend(
                f"{name} (under the {label!r} group)"
                for name in _variable_names(table)
                if name in COMPOSE_ONLY_VARIABLES
            )

        assert sorted(leaked) == [], (
            "README.md must file the compose-only keys under the "
            f'"{COMPOSE_SECTION}" summary and nowhere else: the worker never reads them, '
            "so a row in a worker table claims a setting an operator would set in vain; "
            f"move these rows back under that summary: {sorted(leaked)}"
        )


class TestRequiredFlag:
    """E1 — the README says whether a deployment must set the variable."""

    @pytest.mark.parametrize("name", REQUIRED_VARIABLES)
    def test_a_required_setting_is_marked_required(self, readme: str, name: str) -> None:
        """A variable the worker refuses to boot without must read as required."""
        found = _rows_by_variable(readme).get(name)

        assert found is not None, (
            f"README.md has no row for {name}, so its required flag cannot be checked; add "
            "the row, since Settings declares no default for it"
        )
        table, row = found
        cell = table.cell(row, "required") or ""

        assert _normalised(cell) == REQUIRED, (
            f"the README row for {name} must mark it required (`**yes**`), because Settings "
            f"declares no default for it; the Required cell reads {cell!r}"
        )

    @pytest.mark.parametrize("name", DEFAULTED_VARIABLES)
    def test_a_setting_with_a_default_is_not_marked_required(self, readme: str, name: str) -> None:
        """A variable with a default boots without it, so `no` is the true answer."""
        found = _rows_by_variable(readme).get(name)

        assert found is not None, (
            f"README.md has no row for {name}, so its required flag cannot be checked; add the row"
        )
        table, row = found
        cell = table.cell(row, "required") or ""
        default = _rendered_default(_FIELDS[name].get_default(call_default_factory=True))

        assert _normalised(cell) != REQUIRED, (
            f"the README row for {name} is marked required, but Settings applies the default "
            f"{default!r}, so a deployment may omit it; the Required cell reads {cell!r}"
        )


class TestDefaultValue:
    """E1 — the documented default is the one the worker actually applies."""

    @pytest.mark.parametrize("name", DEFAULTED_VARIABLES)
    def test_the_default_cell_repeats_the_settings_default(self, readme: str, name: str) -> None:
        """A retyped default is a wrong answer for whoever sizes the deployment."""
        found = _rows_by_variable(readme).get(name)

        assert found is not None, (
            f"README.md has no row for {name}, so its default cannot be checked; add the row"
        )
        table, row = found
        cell = table.cell(row, "default") or ""
        wanted = _rendered_default(_FIELDS[name].get_default(call_default_factory=True))

        assert _documents_value(cell, wanted), (
            f"the README row for {name} must show the default Settings applies, {wanted!r}; "
            f"its Default cell reads {cell!r}"
        )


class TestNoPhantomVariables:
    """E1 — a removed field cannot linger in a table a reader trusts."""

    def test_every_documented_variable_is_a_settings_field_or_a_compose_key(
        self, readme: str
    ) -> None:
        """A row for a name nothing reads documents configuration that does not exist."""
        known = set(_FIELDS) | set(COMPOSE_ONLY_VARIABLES)
        phantom = sorted(name for name in _rows_by_variable(readme) if name not in known)

        assert phantom == [], (
            "README.md documents variables nothing reads: "
            f"{phantom}; delete the row, or add the field it claims to document"
        )


class TestNoDuplicateRows:
    """E1 — one row per variable, because a second row silently replaces the first."""

    def test_a_variable_is_documented_in_at_most_one_row(self, readme: str) -> None:
        """An index keeps the later row, so a stale row above the real one is unread."""
        rows = _variable_rows(readme)
        worker_rows = [documented for documented in rows if COMPOSE_SECTION not in documented.group]
        per_group = Counter((documented.group, documented.name) for documented in rows)
        per_name = Counter(documented.name for documented in worker_rows)
        duplicated = sorted(
            {
                f"{name} (twice under the {group!r} group)"
                for (group, name), count in per_group.items()
                if count > 1
            }
            | {
                f"{name} (twice outside the {COMPOSE_SECTION!r} group)"
                for name, count in per_name.items()
                if count > 1
            }
        )

        assert duplicated == [], (
            "README.md must document each variable in exactly one table row: a reader keyed "
            "by name keeps only the later row, so a duplicate above the real row is never "
            f"read and its stale Default goes uncontradicted; documented twice: {duplicated}"
        )


class TestTableOrder:
    """E1 — the table readers keep the document's order, so "later" means later."""

    def test_tables_by_group_lists_every_table_where_the_document_puts_it(self) -> None:
        """A grouped table is returned where it sits, not ahead of every ungrouped one."""
        seen = [(label, table.rows[0][0]) for label, table in _tables_by_group(GROUPED_DOCUMENT)]

        assert seen == [
            ("", "`OUTSIDE_EARLY`"),
            ("Worker lifecycle", "`INNER_LIFECYCLE`"),
            ("", "`OUTSIDE_BETWEEN`"),
            ("docker compose only", "`UPSTASH_REDIS_REST_URL`"),
            ("", "`OUTSIDE_LATE`"),
        ], (
            "_tables_by_group must return every table in document order, each carrying the "
            "summary of the <details> block it sits in; collecting the blocks first puts every "
            "grouped table ahead of every ungrouped one, and _rows_by_variable keeps the later "
            "row, so the sequence decides which duplicate survives"
        )

    def test_the_readme_table_sequence_is_the_document_order(self, readme: str) -> None:
        """The readers' sequence names the README's tables in the order it holds them."""
        seen = tuple(table for _, table in _tables_by_group(readme))

        assert seen == tables(readme), (
            "README.md's tables must come back from _tables_by_group in the order the document "
            "holds them, so a duplicate row is attributed to the row written later; the "
            "document's first table sits above every <details> block, so a grouped-first "
            "sequence reorders the whole list"
        )

    def test_a_variable_documented_earlier_outside_resolves_to_the_later_inside_row(self) -> None:
        """A duplicate outside (earlier) and inside (later) must resolve to the inside row."""
        found = _rows_by_variable(OUTSIDE_THEN_INSIDE_DOCUMENT).get("DUPLICATED_VARIABLE")

        assert found is not None, (
            "the fixture document documents DUPLICATED_VARIABLE twice, so the resolving reader "
            "must return a row"
        )
        table, row = found

        assert table.cell(row, "default") == "`7`", (
            "_rows_by_variable keeps the later row, and the later row is the one inside the "
            "<details> block; a grouped-first sequence hands back the outside row the document "
            "wrote earlier, which is the stale answer TestNoDuplicateRows exists to catch: the "
            f"kept Default cell reads {table.cell(row, 'default')!r}"
        )


class TestFencedDetailsExample:
    """E1 — a `<details>` taught inside a fence is sample text, not a group."""

    def test_a_details_block_inside_a_fence_documents_no_variable(self) -> None:
        """The example's table is inside a fence, so it documents nothing."""
        documented = tuple(row.name for row in _variable_rows(FENCED_EXAMPLE_DOCUMENT))

        assert "EXAMPLE_ONE" not in documented, (
            "a table inside a fenced code block is sample text a snippet teaches, not a row "
            "the page serves, so it must not be read as a documented variable; the block walk "
            "must carry the document's fence state across the segments it parses, or the "
            f"example's row is indexed as real: it was read as {documented}"
        )

    def test_a_table_after_the_closing_fence_is_returned_with_the_empty_label(self) -> None:
        """The fence's close must not swallow every table that follows it."""
        seen = [
            (label, table.rows[0][0]) for label, table in _tables_by_group(FENCED_EXAMPLE_DOCUMENT)
        ]

        assert seen == [("", "`REAL_AFTER_FENCE`")], (
            "the table below the closing fence is a real table outside every <details> block, "
            "so it must come back in document order with the empty label, and the fenced "
            "example above it must not; a walk that starts a fresh fence state per segment "
            f"reads the closing fence as the opening of the rest: it returned {seen}"
        )


class TestRealDetailsBlockWithFencedSample:
    """E1 — a real block that shows a fenced sample inside it stays a group."""

    def test_the_block_keeps_its_label_and_its_sample_is_not_a_table(self) -> None:
        """The opener is outside the fence, so the block labels the real table below the sample."""
        seen = [
            (label, table.rows[0][0])
            for label, table in _tables_by_group(REAL_BLOCK_WITH_FENCED_SAMPLE_DOCUMENT)
        ]

        assert seen == [("real", "`REAL_IN_REAL`"), ("", "`AFTER`")], (
            "a <details> block whose opening tag sits outside every fence is a real group, "
            "whatever fenced sample its body shows: its summary `real` must label the real "
            "table inside it, the fenced `SAMPLE_ONLY` table must not be returned at all, and "
            "the table below </details> must still come back with the empty label; a walk that "
            "drops a block because its body carries a fence line returns the rows ungrouped: "
            f"it returned {seen}"
        )

    def test_only_the_real_variable_is_documented_under_its_group(self) -> None:
        """The sample inside a real block documents nothing, and the real row keeps its group."""
        documented = [
            (row.name, row.group)
            for row in _variable_rows(REAL_BLOCK_WITH_FENCED_SAMPLE_DOCUMENT)
        ]

        assert documented == [("REAL_IN_REAL", "real")], (
            "the real block's table is documented under the block's summary and the fenced "
            "`SAMPLE_ONLY` sample is not documented at all; `AFTER` is a table row but not a "
            "variable row, because `_VARIABLE_ROW` requires an underscore, which other specs "
            "pin; a walk that drops the block because its body carries a fence line strips the "
            f"group from the row it holds: it read {documented}"
        )


class TestInternalAnchors:
    """E1 — the table of contents still reaches the sections it names."""

    def test_every_internal_link_resolves_to_a_heading(self, readme: str) -> None:
        """A link to an anchor no heading generates is a dead entry in the contents."""
        fragments = _anchor_fragments(readme)
        slugs = _heading_slugs(readme)

        assert fragments != (), (
            "README.md must keep its in-document links — the table of contents is how a "
            "reader reaches a section — so this spec is not vacuous"
        )
        broken = sorted({fragment for fragment in fragments if fragment not in slugs})

        assert broken == [], (
            "README.md links to anchors no heading generates: "
            f"{broken}; the anchor is the GitHub slug of the heading, so "
            "`## 🧱 Architecture` is `#-architecture`"
        )


class TestFencedAnchors:
    """E1 — one fence rule for both anchor readers, so a snippet is only a snippet."""

    def test_a_link_inside_a_fence_is_not_a_live_link(self, readme: str) -> None:
        """A README snippet that documents link syntax must not report a dead anchor."""
        live = _anchor_fragments(readme)
        snippet = (
            "```markdown\n"
            f"# see [the quickstart](#{FENCED_ANCHOR})\n"
            "```\n"
            "\n"
            "~~~markdown\n"
            f"[the quickstart](#{FENCED_ANCHOR})\n"
            "~~~\n"
        )

        assert live != (), (
            "README.md must keep its in-document links — the table of contents is how a "
            "reader reaches a section — so this spec is not vacuous"
        )
        assert _anchor_fragments(f"{snippet}\n{readme}") == live, (
            "a `](#…)` link inside a fenced block is sample text, not a link the page "
            f"serves: the fragment `#{FENCED_ANCHOR}` that no heading generates must not be "
            "collected, or a README that documents link syntax fails the anchor check; "
            "skip fenced lines the way the heading reader does"
        )


class TestRenderedDefault:
    """E1 — the rendering the Default column uses is fixed, not whatever a value prints."""

    @pytest.mark.parametrize(("value", "expected"), RENDERED_DEFAULT_CASES)
    def test_the_default_renders_as_the_readme_writes_it(
        self, value: object, expected: str
    ) -> None:
        """A reader that renders a bool as `True` agrees with a wrong row."""
        assert _rendered_default(value) == expected


class TestHeadingSlug:
    """E1 — the anchor rule is GitHub's, or the link check passes on any helper."""

    @pytest.mark.parametrize(("title", "expected"), SLUG_CASES)
    def test_a_heading_anchors_to_its_github_slug(self, title: str, expected: str) -> None:
        """An emoji strips to nothing but keeps its space, so the slug keeps the hyphen."""
        assert _slug(title) == expected
