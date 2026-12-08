"""F1 — the README's relative links, anchors and diagram assets all resolve.

`README.md` is the repository's entry point, and nothing pinned it: the four
`tests/docs/` modules that landed before this one read the runbooks, the
environment tables and the ADR ledger, but none of them opened the README's
links, its heading anchors or the two SVGs under `docs/assets/`. A renamed
heading, a moved document, a renamed or deleted SVG, or a stale
"re-render when this block changes" note therefore passed every gate silently
and surfaced only as a dead link or a broken image on GitHub.

These specs are characterization pins: `main` satisfies every one of them on
arrival, so the evidence for each property is a planted defect in the README
(and in a throw-away tree for the reader rows), not a red suite. The reader is
hand-rolled over `re` and the standard library, because `markdown-it-py` is not
a project dependency and a one-file pin may not add one; a wrong reader would
agree with a wrong README and leave a green suite behind the drift it exists to
catch, so every rule that is not exercised by the real document is pinned as a
row over a synthetic one.

The two readers are general over the markdown GitHub accepts, not only over the
spelling the README happens to use: a `mermaid` block may open with ``` or ~~~,
may carry an info string, and closes only on its own marker; an ATX heading may
be indented by up to three spaces and may carry a closing `##`. Each of those
shapes is a row, because a reader narrower than GitHub either misses a block
that lost its note or reports a correct link as broken.

Contract: `docs/CONVENTIONS.md` §3 (the `docs` marker, the layer that runs on
every pull request) and §10.1 (the merge gate does not read prose).

Measured on the branch-cut trunk: 66 `](` occurrences — 58 links and 8 images,
of which 34 links and 2 images are relative; 20 in-document anchors; 28
headings; 2 fenced `mermaid` blocks, each with its render note.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import unquote

import pytest

pytestmark = pytest.mark.docs

#: The repository's entry point, relative to the checkout root.
README = Path("README.md")

#: The SVG root tag in the spelling `ElementTree` reports for a namespace.
SVG_ROOT_TAG = "{http://www.w3.org/2000/svg}svg"

#: The largest a rendered diagram may be before it stops being a document asset
#: anyone loads: the two on the trunk measure 25 805 B and 19 118 B.
SVG_CEILING_BYTES = 200 * 1024

#: An inline code span. A link shape inside one is sample text, not a link.
_INLINE_CODE = re.compile(r"`[^`\n]*`")

#: An image, `![alt](target)`, with its target captured.
_IMAGE = re.compile(r"!\[[^\]]*\]\((?P<target>[^)\s]*)\)")

#: A link, `[text](target)`, with its target captured. The lookbehind keeps a
#: partially masked image from being read as a link as well.
_LINK = re.compile(r"(?<!!)\[[^\]]*\]\((?P<target>[^)\s]*)\)")

#: A markdown heading, at the start of its own line. An ATX heading may be
#: indented by up to three spaces — a fourth starts an indented code block — and
#: GitHub renders and slugs it, so the reader has to see it too.
_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(?P<title>\S.*?)[ \t]*$")

#: A fenced code block's opening or closing fence.
_FENCE = re.compile(r"^\s*(?:```|~~~)")

#: The fence that opens a `mermaid` block: three or more backticks or tildes,
#: `mermaid`, and an optional info string (`title="pipeline"`). The marker is
#: captured, because only the same character closes the block.
_MERMAID_FENCE = re.compile(r"^\s*(?P<fence>`{3,}|~{3,})[ \t]*mermaid(?:[ \t]+\S.*?)?[ \t]*$")

#: A heading's closing sequence: `## Foo ##` renders as `Foo`, so the trailing
#: run of `#` is markup and not part of the title.
_CLOSING_SEQUENCE = re.compile(r"\s+#+$")

#: The render note above a `mermaid` block: `<!-- Rendered to <path>; … -->`.
_RENDER_NOTE = re.compile(r"^<!--\s*Rendered to (?P<path>[^;]+);")

#: A URL scheme. A target that carries one is not a path in this checkout.
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


@dataclass(frozen=True)
class Reference:
    """One markdown link or image target, as the document writes it."""

    line: int
    target: str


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
        "README.md must hold the links, anchors and diagrams these specs pin; the file is missing"
    )

    return path.read_text(encoding="utf-8")


def _unfenced_lines(text: str) -> tuple[tuple[int, str], ...]:
    """Return the lines of a document that are outside a fenced code block.

    A fence is the opening or closing line itself, so it is neither yielded nor
    counted as document prose: a `#` line or a link shape inside a block is a
    snippet, not a heading and not a link.

    Args:
        text: A markdown document.

    Returns:
        One `(line number, line)` pair per line outside a fence, in document
        order, with the line numbers starting at 1.

    """
    lines: list[tuple[int, str]] = []
    inside_fence = False

    for number, line in enumerate(text.splitlines(), start=1):
        if _FENCE.match(line) is not None:
            inside_fence = not inside_fence
            continue
        if not inside_fence:
            lines.append((number, line))

    return tuple(lines)


def _blank(spans: str) -> str:
    """Return `spans` as spaces of the same width.

    Masking instead of deleting keeps every later match at its document offset,
    so a failure message can name the line the author actually wrote.

    Args:
        spans: The text to blank, normally one matched code span or image.

    Returns:
        The same number of spaces.

    """
    return " " * len(spans)


def _blank_code(line: str) -> str:
    """Blank the inline code spans of one line.

    Args:
        line: One line of markdown.

    Returns:
        The line with each backticked span replaced by spaces, so a link shape
        inside a code span is sample text and not a link.

    """
    return _INLINE_CODE.sub(lambda match: _blank(match.group(0)), line)


def _blank_images(line: str) -> str:
    """Blank the images of one line, which keeps a badge's outer link readable.

    Args:
        line: One line of markdown, its code spans already blanked.

    Returns:
        The line with each `![alt](target)` replaced by spaces, so
        `[![CI](https://…)](docs/page.md)` is still read as a link to
        `docs/page.md`.

    """
    return _IMAGE.sub(lambda match: _blank(match.group(0)), line)


def _image_targets(text: str) -> tuple[Reference, ...]:
    """Return every image target outside a fenced block.

    Args:
        text: A markdown document.

    Returns:
        One reference per `![alt](target)`, in document order.

    """
    return tuple(
        Reference(line=number, target=cast("str", match.group("target")))
        for number, line in _unfenced_lines(text)
        for match in _IMAGE.finditer(_blank_code(line))
    )


def _link_targets(text: str) -> tuple[Reference, ...]:
    """Return every link target outside a fenced block.

    Args:
        text: A markdown document.

    Returns:
        One reference per `[text](target)`, in document order. An image is not a
        link: `![alt](target)` is reported by `_image_targets` instead.

    """
    return tuple(
        Reference(line=number, target=cast("str", match.group("target")))
        for number, line in _unfenced_lines(text)
        for match in _LINK.finditer(_blank_images(_blank_code(line)))
    )


def _is_external(target: str) -> bool:
    """Say whether a target leaves this checkout for another system.

    Args:
        target: A link or image target, as the document writes it.

    Returns:
        ``True`` when the target carries a URL scheme (`https:`, `mailto:`, …),
        so no file in the checkout can satisfy it.

    """
    return _SCHEME.match(target) is not None


def _split_target(target: str) -> tuple[str, str]:
    """Split a target into its path and its anchor.

    Args:
        target: A link or image target, as the document writes it.

    Returns:
        The percent-decoded path, which is empty for a bare `#anchor`, and the
        anchor without its `#`, which is empty when the target carries none.

    """
    path, _, anchor = target.partition("#")

    return unquote(path), anchor


def _relative_links(text: str) -> tuple[Reference, ...]:
    """Return the link targets that name a path in this checkout.

    Args:
        text: A markdown document.

    Returns:
        The non-external links that carry a path, so a bare `#anchor` — the
        anchor rule's subject — is not among them.

    """
    return tuple(
        reference
        for reference in _link_targets(text)
        if not _is_external(reference.target) and _split_target(reference.target)[0]
    )


def _broken_links(root: Path, text: str) -> tuple[Reference, ...]:
    """Return the relative link targets that no path in `root` satisfies.

    The check is a filesystem one, not a membership test over the tracked files:
    a link to a directory (`docs/runbook/`) is legitimate and does not appear in
    `git ls-tree -r --name-only`.

    Args:
        root: The checkout root.
        text: A markdown document.

    Returns:
        One reference per relative path that does not exist, in document order.

    """
    broken: list[Reference] = []

    for reference in _relative_links(text):
        path, _ = _split_target(reference.target)
        if not (root / path).exists():
            broken.append(reference)

    return tuple(broken)


def _slugify(title: str) -> str:
    """Return the anchor GitHub generates for a heading.

    The rule drops the heading's closing sequence, lower-cases the text, drops
    every character that is not a word character, a hyphen or a space — which
    strips the emoji and leaves the space after it — and turns each remaining
    space into a hyphen, so `## 🧱 Architecture` anchors to `#-architecture` and
    `## Foo ##` to `#foo`.

    Args:
        title: A heading's text, without its opening `#` markers.

    Returns:
        The anchor fragment the heading generates.

    """
    text = _CLOSING_SEQUENCE.sub("", title.strip())

    return re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")


def _heading_slugs(text: str) -> tuple[str, ...]:
    """Return the anchor of every heading outside a fenced code block.

    GitHub disambiguates repeated headings by appending a counter, so the
    second `## Notes` anchors to `#notes-1`; without that rule a link to the
    duplicate reads as broken while GitHub serves it.

    Args:
        text: A markdown document.

    Returns:
        One anchor per heading, in document order.

    """
    slugs: list[str] = []
    occurrences: dict[str, int] = {}

    for _, line in _unfenced_lines(text):
        found = _HEADING.match(line)
        if found is None:
            continue
        base = _slugify(cast("str", found.group("title")))
        count = occurrences.get(base)
        if count is None:
            occurrences[base] = 0
            slugs.append(base)
            continue
        occurrences[base] = count + 1
        slugs.append(f"{base}-{count + 1}")

    return tuple(slugs)


def _anchored_links(text: str) -> tuple[Reference, ...]:
    """Return the links that carry an anchor.

    Args:
        text: A markdown document.

    Returns:
        The non-external links whose target ends in a fragment, in document
        order.

    """
    return tuple(
        reference
        for reference in _link_targets(text)
        if not _is_external(reference.target) and _split_target(reference.target)[1]
    )


def _broken_anchors(root: Path, document: Path, text: str) -> tuple[tuple[Reference, str], ...]:
    """Return the anchors that no heading of their target document generates.

    A target whose path is not a readable file is left to `_broken_links`, which
    owns a missing path: this rule only judges a fragment against a document it
    could read, so one defect is reported by one spec.

    Args:
        root: The checkout root.
        document: The document `text` came from, normally the README, which is
            the target of a bare `#anchor`.
        text: A markdown document.

    Returns:
        One `(reference, reason)` pair per anchor the target document does not
        generate, in document order.

    """
    broken: list[tuple[Reference, str]] = []

    for reference in _anchored_links(text):
        path, anchor = _split_target(reference.target)
        source = root / path if path else root / document
        if not source.is_file():
            continue
        slugs = _heading_slugs(source.read_text(encoding="utf-8"))
        if anchor not in slugs:
            where = path or document.name
            broken.append((reference, f"`{anchor}` is not a heading of {where}"))

    return tuple(broken)


def _relative_images(text: str) -> tuple[Reference, ...]:
    """Return the image targets that name a path in this checkout.

    Args:
        text: A markdown document.

    Returns:
        The non-external images, in document order.

    """
    return tuple(
        reference for reference in _image_targets(text) if not _is_external(reference.target)
    )


def _diagram_assets(text: str) -> tuple[Reference, ...]:
    """Return the images whose target is an SVG, the README's rendered diagrams.

    Args:
        text: A markdown document.

    Returns:
        The relative images whose path ends in `.svg`, in document order.

    """
    return tuple(
        reference
        for reference in _relative_images(text)
        if _split_target(reference.target)[0].lower().endswith(".svg")
    )


def _committed(root: Path, references: tuple[Reference, ...]) -> tuple[Reference, ...]:
    """Return the references whose target is a committed file.

    Args:
        root: The checkout root.
        references: The references to filter.

    Returns:
        The references whose decoded path exists as a file. An absent asset is
        reported by the existence spec, so a format spec never repeats it.

    """
    return tuple(
        reference
        for reference in references
        if (root / _split_target(reference.target)[0]).is_file()
    )


def _fence_close(lines: list[str], opening: int, fence: str) -> int:
    """Return the index of the line that closes the block opened at `opening`.

    A fence closes only on the same character and at least as long as the one
    that opened it, so the other marker inside a block is content and not a
    second block.

    Args:
        lines: The document's lines.
        opening: The zero-based index of the block's opening fence.
        fence: The opening marker, as captured from `_MERMAID_FENCE`.

    Returns:
        The zero-based index of the closing fence, or ``len(lines)`` when the
        document never closes the block.

    """
    closer = re.compile(rf"^\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$")

    for cursor in range(opening + 1, len(lines)):
        if closer.match(lines[cursor]) is not None:
            return cursor

    return len(lines)


def _mermaid_openings(text: str) -> tuple[int, ...]:
    """Return the zero-based index of every line that opens a `mermaid` block.

    The scan skips each block's body to its closing fence, so a `mermaid` fence
    shape quoted inside a block is not counted as a block of its own and does
    not demand a render note.

    Args:
        text: A markdown document.

    Returns:
        One zero-based line index per block, in document order.

    """
    lines = text.splitlines()
    openings: list[int] = []
    cursor = 0

    while cursor < len(lines):
        found = _MERMAID_FENCE.match(lines[cursor])
        if found is None:
            cursor += 1
            continue
        openings.append(cursor)
        cursor = _fence_close(lines, cursor, cast("str", found.group("fence"))) + 1

    return tuple(openings)


def _mermaid_fences(text: str) -> tuple[int, ...]:
    """Return the line number of every fenced `mermaid` block.

    Args:
        text: A markdown document.

    Returns:
        The line the opening fence sits on, in document order.

    """
    return tuple(index + 1 for index in _mermaid_openings(text))


def _render_note_above(lines: list[str], index: int) -> str | None:
    """Return the path the note above the fence at `index` names.

    Args:
        lines: The document's lines.
        index: The zero-based index of a `mermaid` block's opening fence.

    Returns:
        The path named by the nearest non-blank line above the fence, when that
        line is a `<!-- Rendered to …; -->` note, and ``None`` otherwise — the
        note has to sit against the block it renders, or a block that lost its
        note would inherit the one above it and pass.

    """
    cursor = index - 1
    while cursor >= 0 and not lines[cursor].strip():
        cursor -= 1
    if cursor < 0:
        return None
    found = _RENDER_NOTE.match(lines[cursor].strip())
    if found is None:
        return None

    return cast("str", found.group("path")).strip()


def _render_notes(text: str) -> tuple[tuple[int, str], ...]:
    """Return the render note above each `mermaid` block that carries one.

    Args:
        text: A markdown document.

    Returns:
        One `(fence line, named path)` pair per block, in document order.

    """
    lines = text.splitlines()
    notes: list[tuple[int, str]] = []

    for index in _mermaid_openings(text):
        rendered = _render_note_above(lines, index)
        if rendered is not None:
            notes.append((index + 1, rendered))

    return tuple(notes)


def _blocks_without_render_note(text: str) -> tuple[int, ...]:
    """Return the `mermaid` blocks whose note is missing or not against them.

    Args:
        text: A markdown document.

    Returns:
        The opening-fence line of each block with no render note, in document
        order.

    """
    lines = text.splitlines()

    return tuple(
        index + 1 for index in _mermaid_openings(text) if _render_note_above(lines, index) is None
    )


def _described(references: tuple[Reference, ...]) -> list[str]:
    """Render references as `line N: target` strings for a failure message.

    Args:
        references: The offending references.

    Returns:
        One readable string per reference.

    """
    return [f"line {reference.line}: {reference.target}" for reference in references]


def _write_tree(root: Path, files: dict[str, str]) -> None:
    """Create a throw-away checkout that holds `files`.

    Args:
        root: The directory to write into, normally `tmp_path`.
        files: The document contents, keyed by path relative to `root`. A
            parent directory is created for each entry, so a file inside
            `docs/runbook/` also gives that directory a link target.

    """
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


#: One row per link shape the reader has to judge. The expected value is the
#: target the rule reports, so a row names the offending text as the reader's
#: failure message would.
LINK_CASES = (
    pytest.param("[page](docs/page.md)", {"docs/page.md": "# Page\n"}, (), id="relative-file"),
    pytest.param(
        "[runbooks](docs/runbook/)",
        {"docs/runbook/operations.md": "# Operations\n"},
        (),
        id="directory",
    ),
    pytest.param("[page](docs/missing.md)", {}, ("docs/missing.md",), id="missing-file"),
    pytest.param(
        "[page](docs/my%20page.md)",
        {"docs/my page.md": "# Page\n"},
        (),
        id="percent-encoded-space",
    ),
    pytest.param("[site](https://example.test/page)", {}, (), id="absolute-url"),
    pytest.param("[team](mailto:team@example.test)", {}, (), id="mailto"),
    pytest.param("[section](#-architecture)", {}, (), id="anchor-only"),
    pytest.param(
        "[section](docs/page.md#-architecture)",
        {"docs/page.md": "# Page\n"},
        (),
        id="file-and-anchor",
    ),
    pytest.param(
        "[page](docs/missing.md#-architecture)",
        {},
        ("docs/missing.md#-architecture",),
        id="missing-file-and-anchor",
    ),
    pytest.param("![diagram](docs/assets/missing.svg)", {}, (), id="image-owned-elsewhere"),
    pytest.param("```\n[page](docs/missing.md)\n```", {}, (), id="fenced-code"),
    pytest.param("`[page](docs/missing.md)`", {}, (), id="inline-code"),
    pytest.param(
        "[![CI](https://example.test/badge.svg)](docs/pipeline/)",
        {"docs/pipeline/ci.md": "# CI\n"},
        (),
        id="badge-outer-link",
    ),
    pytest.param(
        "[![CI](https://example.test/badge.svg)](docs/pipeline/)",
        {},
        ("docs/pipeline/",),
        id="badge-outer-link-missing",
    ),
)

#: One row per anchor shape the slug rule has to judge. The first value is the
#: other documents the README links into, the second the README's own text, and
#: the third the anchors the rule reports.
ANCHOR_CASES = (
    pytest.param(
        {},
        "## 🧱 Architecture\n\n[a](#-architecture)\n",
        (),
        id="emoji-strips-to-a-hyphen",
    ),
    pytest.param(
        {},
        "## 🧱 Architecture\n\n[a](#architecture)\n",
        ("#architecture",),
        id="emoji-keeps-its-space",
    ),
    pytest.param({}, "### 5. Boot\n\n[a](#5-boot)\n", (), id="numbered-step"),
    pytest.param({}, "## 🔁 CI/CD\n\n[a](#-cicd)\n", (), id="punctuation-dropped"),
    pytest.param(
        {"contract.md": "## The write surface\n"},
        "[a](contract.md#the-write-surface)\n",
        (),
        id="cross-file-heading",
    ),
    pytest.param(
        {"contract.md": "## The write surface\n"},
        "[a](contract.md#the-write-areas)\n",
        ("contract.md#the-write-areas",),
        id="cross-file-missing-heading",
    ),
    pytest.param(
        {"contract.md": "```\n## Fenced heading\n```\n"},
        "[a](contract.md#fenced-heading)\n",
        ("contract.md#fenced-heading",),
        id="heading-inside-a-fence",
    ),
    pytest.param(
        {},
        "## Notes\n\n## Notes\n\n[a](#notes-1)\n",
        (),
        id="duplicate-heading",
    ),
    pytest.param({}, "[a](missing.md#anchor)\n", (), id="unreadable-target-owned-elsewhere"),
    pytest.param({}, "[a](https://example.test/page#anchor)\n", (), id="external-anchor"),
    pytest.param(
        {},
        "   ## Indented heading\n\n[a](#indented-heading)\n",
        (),
        id="heading-indented-by-three-spaces",
    ),
    pytest.param(
        {},
        "    ## Indented heading\n\n[a](#indented-heading)\n",
        ("#indented-heading",),
        id="heading-indented-by-four-spaces-is-code",
    ),
    pytest.param({}, "## Foo ##\n\n[a](#foo)\n", (), id="heading-with-a-closing-sequence"),
)

#: One row per heading the slug rule has to survive.
SLUG_CASES = (
    pytest.param("OpenPic Worker", "openpic-worker", id="plain"),
    pytest.param("🧱 Architecture", "-architecture", id="emoji"),
    pytest.param("🚀 Quickstart (local)", "-quickstart-local", id="parentheses"),
    pytest.param("🔁 CI/CD", "-cicd", id="slash"),
    pytest.param("5. Boot", "5-boot", id="numbered-step"),
    pytest.param("README_skeleton", "readme_skeleton", id="underscore"),
    pytest.param("Foo ##", "foo", id="closing-sequence"),
)

#: One row per `mermaid` block shape the render-note rule has to judge. The
#: second value is the fence lines the rule reports as having no note against
#: them, so a note that sits two paragraphs above cannot be inherited.
MERMAID_CASES = (
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; re-render when this block changes. -->\n"
        "```mermaid\ngraph TD\n```\n",
        (),
        id="note-against-the-fence",
    ),
    pytest.param("```mermaid\ngraph TD\n```\n", (1,), id="no-note"),
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; re-render when this block changes. -->\n"
        "\nProse that separates the note from the block.\n\n"
        "```mermaid\ngraph TD\n```\n",
        (5,),
        id="note-above-prose",
    ),
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; re-render when this block changes. -->\n"
        "\n```mermaid\ngraph TD\n```\n",
        (),
        id="blank-line-between",
    ),
    pytest.param(
        "<!-- not a render note -->\n```mermaid\ngraph TD\n```\n",
        (2,),
        id="comment-that-is-not-a-note",
    ),
    pytest.param(
        "<!-- Rendered to docs/assets/gone.svg; re-render when this block changes. -->\n"
        "```mermaid\ngraph TD\n```\n",
        (),
        id="note-naming-an-absent-asset-owned-by-the-file-spec",
    ),
    pytest.param("~~~mermaid\ngraph TD\n~~~\n", (1,), id="tilde-fence-without-a-note"),
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; re-render when this block changes. -->\n"
        "~~~mermaid\ngraph TD\n~~~\n",
        (),
        id="tilde-fence-with-a-note",
    ),
    pytest.param(
        '```mermaid title="pipeline"\ngraph TD\n```\n',
        (1,),
        id="info-string-without-a-note",
    ),
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; re-render when this block changes. -->\n"
        "~~~mermaid\ngraph TD\n```mermaid\ngraph TD\n~~~\n",
        (),
        id="fence-shape-inside-a-block-is-content",
    ),
)

#: One row per render note the path reader has to read out of a comment.
MERMAID_NOTE_CASES = (
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; re-render when this block changes. -->\n"
        "```mermaid\ngraph TD\n```\n",
        ((2, "docs/assets/a.svg"),),
        id="one-block",
    ),
    pytest.param(
        "<!--   Rendered to   docs/assets/a.svg ; re-render when this block changes. -->\n"
        "```mermaid\ngraph TD\n```\n",
        ((2, "docs/assets/a.svg"),),
        id="spaces-around-the-path",
    ),
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; x -->\n```mermaid\ngraph TD\n```\n"
        "\n<!-- Rendered to docs/assets/b.svg; x -->\n```mermaid\ngraph TD\n```\n",
        ((2, "docs/assets/a.svg"), (7, "docs/assets/b.svg")),
        id="two-blocks",
    ),
    pytest.param(
        "<!-- Rendered to docs/assets/a.svg; x -->\n~~~mermaid\ngraph TD\n~~~\n",
        ((2, "docs/assets/a.svg"),),
        id="tilde-fence",
    ),
)


class TestRelativeTargets:
    """F1 — a relative link in the README reaches a path in the checkout."""

    def test_every_relative_link_target_resolves(self, readme: str, repo_root: Path) -> None:
        """A moved document leaves a dead link behind, and GitHub shows it as one."""
        relative = _relative_links(readme)
        broken = _broken_links(repo_root, readme)

        assert relative != (), (
            "README.md must keep its relative links — they are how a reader reaches the "
            "contract, the runbooks and the ADR ledger — so this spec is not vacuous"
        )
        assert broken == (), (
            "README.md points these relative links at a path that does not exist: "
            f"{_described(broken)}; fix the link, or move the document back"
        )


class TestAnchors:
    """F1 — every fragment in the README reaches a heading of its target."""

    def test_every_anchor_in_a_readme_link_resolves(self, readme: str, repo_root: Path) -> None:
        """A renamed heading leaves the table of contents unreachable."""
        anchored = _anchored_links(readme)
        broken = _broken_anchors(repo_root, README, readme)
        described = [
            f"line {reference.line}: {reference.target} ({reason})" for reference, reason in broken
        ]

        assert anchored != (), (
            "README.md must keep its anchor links — the table of contents is how a reader "
            "reaches a section — so this spec is not vacuous"
        )
        assert broken == (), (
            f"README.md links to an anchor that no heading generates: {described}; "
            "the anchor is the GitHub slug of the heading, so `## 🧱 Architecture` is "
            "`#-architecture`"
        )


class TestDiagramAssets:
    """F1 — every README image is committed, and every diagram is a small SVG.

    An absent asset is the existence spec's failure, so the two SVG specs read
    only the assets that are committed: one defect, one failure.
    """

    def test_every_image_target_resolves(self, readme: str, repo_root: Path) -> None:
        """A renamed or deleted SVG renders as a broken image on the landing page."""
        images = _relative_images(readme)
        broken = tuple(
            reference
            for reference in images
            if not (repo_root / _split_target(reference.target)[0]).exists()
        )

        assert images != (), (
            "README.md must keep the diagrams it embeds — they are the page's explanation of "
            "the claim/pipeline flow — so this spec is not vacuous"
        )
        assert broken == (), (
            "README.md embeds these images whose file is not committed: "
            f"{_described(broken)}; restore the asset, or point the image at its new path"
        )

    def test_every_diagram_is_a_well_formed_svg(self, readme: str, repo_root: Path) -> None:
        """A truncated or mis-rendered diagram is a broken image, not a document asset."""
        assets = _diagram_assets(readme)
        problems: list[str] = []

        assert assets != (), "README.md must keep at least one rendered SVG diagram"

        for reference in _committed(repo_root, assets):
            path = repo_root / _split_target(reference.target)[0]
            try:
                root = ET.fromstring(path.read_bytes())
            except ET.ParseError as error:
                problems.append(f"{reference.target} (line {reference.line}) is not XML: {error}")
                continue
            if root.tag != SVG_ROOT_TAG:
                problems.append(
                    f"{reference.target} (line {reference.line}) has root tag {root.tag!r}, "
                    f"not {SVG_ROOT_TAG!r}"
                )

        assert problems == [], (
            "README.md embeds a diagram that is not a well-formed SVG: "
            f"{problems}; re-render it, and commit the SVG the note above the block names"
        )

    def test_every_diagram_stays_under_the_size_ceiling(self, readme: str, repo_root: Path) -> None:
        """A diagram nobody can load is a page nobody reads on a slow connection."""
        assets = _diagram_assets(readme)
        oversized = [
            f"{reference.target} (line {reference.line}) is "
            f"{(repo_root / _split_target(reference.target)[0]).stat().st_size} B"
            for reference in _committed(repo_root, assets)
            if (repo_root / _split_target(reference.target)[0]).stat().st_size >= SVG_CEILING_BYTES
        ]

        assert assets != (), "README.md must keep at least one rendered SVG diagram"
        assert oversized == [], (
            f"README.md embeds a diagram at or over {SVG_CEILING_BYTES} B: {oversized}; "
            "re-render it, or split the diagram"
        )


class TestMermaidRenderNotes:
    """F1 — every `mermaid` block names the asset it was rendered to."""

    def test_every_mermaid_block_names_the_asset_it_rendered_to(self, readme: str) -> None:
        """A block that lost its note is a source nobody knows how to refresh."""
        blocks = _mermaid_fences(readme)
        uncommented = _blocks_without_render_note(readme)

        assert blocks != (), (
            "README.md must keep its fenced `mermaid` blocks — the rendered SVGs are generated "
            "from them — so this spec is not vacuous"
        )
        assert uncommented == (), (
            "these `mermaid` blocks have no `<!-- Rendered to <path>; … -->` note directly "
            f"above the fence: {[f'line {line}' for line in uncommented]}; add the note, so the "
            "block and the image the reader sees cannot drift apart"
        )

    def test_every_render_note_names_a_committed_asset(self, readme: str, repo_root: Path) -> None:
        """A note naming a deleted or renamed asset is a re-render instruction that fails."""
        notes = _render_notes(readme)
        missing = [
            f"{rendered} (note above line {line})"
            for line, rendered in notes
            if not (repo_root / rendered).exists()
        ]

        assert notes != (), "README.md must keep its render notes, one per `mermaid` block"
        assert missing == [], (
            "these render notes name a file that is not committed: "
            f"{missing}; restore the asset, or rename it in the note and in the image beside it"
        )


class TestTheRenderNoteReader:
    """F1 — the note is read against its own block, not from anywhere above it."""

    @pytest.mark.parametrize(("document", "expected"), MERMAID_CASES)
    def test_a_block_without_a_note_against_it_is_reported(
        self, document: str, expected: tuple[int, ...]
    ) -> None:
        """A block that lost its note must not inherit the note above another block."""
        assert _blocks_without_render_note(document) == expected

    @pytest.mark.parametrize(("document", "expected"), MERMAID_NOTE_CASES)
    def test_a_note_is_read_as_the_path_it_names(
        self, document: str, expected: tuple[tuple[int, str], ...]
    ) -> None:
        """The path is what the file spec looks up, so the comment noise must be dropped."""
        assert _render_notes(document) == expected


class TestTheLinkReader:
    """F1 — the path rule is the one GitHub applies, or a green suite proves nothing."""

    @pytest.mark.parametrize(("document", "files", "expected"), LINK_CASES)
    def test_a_relative_target_is_judged_by_existence(
        self, tmp_path: Path, document: str, files: dict[str, str], expected: tuple[str, ...]
    ) -> None:
        """A directory link is legitimate, and an external target is not a path here."""
        _write_tree(tmp_path, files)

        broken = _broken_links(tmp_path, document)

        assert tuple(reference.target for reference in broken) == expected


class TestTheAnchorReader:
    """F1 — the anchor rule reads the target document, not only the README."""

    @pytest.mark.parametrize(("extra", "document", "expected"), ANCHOR_CASES)
    def test_a_fragment_resolves_against_the_target_documents_headings(
        self, tmp_path: Path, extra: dict[str, str], document: str, expected: tuple[str, ...]
    ) -> None:
        """A cross-file anchor is judged against the file it names, not against the README."""
        _write_tree(tmp_path, {"README.md": document, **extra})

        broken = _broken_anchors(tmp_path, README, document)

        assert tuple(reference.target for reference, _ in broken) == expected


class TestTheSlugger:
    """F1 — the anchor rule is GitHub's, or a wrong reader agrees with a wrong heading."""

    @pytest.mark.parametrize(("title", "expected"), SLUG_CASES)
    def test_a_heading_anchors_to_its_github_slug(self, title: str, expected: str) -> None:
        """An emoji strips to nothing but keeps its space, so the slug keeps the hyphen."""
        assert _slugify(title) == expected
