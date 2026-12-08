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

Contract: `docs/CONVENTIONS.md` §3 (the `docs` marker and the layer that runs on
every pull request), §7 (configuration arrives from the environment, and every
knob is a `Settings` field) and §9 (a secret is a `SecretStr`, so it has no
documented default).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from fixtures.runbook_docs import ENVIRONMENT_TEMPLATE, Table, environment_variables, tables
from openpic_worker.config.settings import Settings
from pydantic import SecretStr

if TYPE_CHECKING:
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

#: A markdown heading, at the start of its own line.
_HEADING = re.compile(r"^#{1,6}\s+(?P<title>\S.*?)\s*$")

#: A fenced code block's opening or closing fence.
_FENCE = re.compile(r"^\s*(?:```|~~~)")

#: An in-document link to a heading, written `](#anchor)`.
_ANCHOR_LINK = re.compile(r"\]\(#(?P<fragment>[^)\s]*)\)")

#: The template's section divider, `# --- Worker lifecycle ---`.
_TEMPLATE_SECTION = re.compile(r"^#\s*-{2,}\s*(?P<label>.+?)\s*-{2,}\s*$")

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


def _rows_by_variable(text: str) -> dict[str, tuple[Table, tuple[str, ...]]]:
    """Index the table rows that document an environment variable.

    Args:
        text: A markdown document, normally the README.

    Returns:
        One `(table, row)` pair per variable named in a row's first cell, keyed
        by the variable's name.

    """
    rows: dict[str, tuple[Table, tuple[str, ...]]] = {}

    for table in tables(text):
        for row in table.rows:
            if not row:
                continue
            found = _VARIABLE_ROW.match(row[0])
            if found is not None:
                rows[found.group("name")] = (table, row)

    return rows


def _compose_table(text: str) -> Table | None:
    """Return the table under the `docker compose only` summary.

    Args:
        text: The README's text.

    Returns:
        The first table inside the `<details>` block whose summary names the
        compose-only group, or ``None`` when that block is gone.

    """
    for block in _DETAILS_BLOCK.finditer(text):
        body = block.group("body")
        if COMPOSE_SECTION not in body:
            continue
        return next(iter(tables(body)), None)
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


def _heading_slugs(text: str) -> set[str]:
    """Return the anchor of every heading outside a fenced code block.

    Args:
        text: A markdown document.

    Returns:
        One anchor per heading. A `#` line inside a fence is a shell comment or
        a snippet, not a heading, so it generates no anchor.

    """
    slugs: set[str] = set()
    inside_fence = False

    for line in text.splitlines():
        if _FENCE.match(line):
            inside_fence = not inside_fence
            continue
        if inside_fence:
            continue
        found = _HEADING.match(line)
        if found is not None:
            slugs.add(_slug(found.group("title")))

    return slugs


def _anchor_fragments(text: str) -> tuple[str, ...]:
    """Return every fragment an in-document link points at.

    Args:
        text: A markdown document.

    Returns:
        The fragment of each `](#…)` link, in document order.

    """
    return tuple(str(found.group("fragment")) for found in _ANCHOR_LINK.finditer(text))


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
