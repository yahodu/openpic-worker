"""The one reader that turns a markdown document's headings into GitHub anchors.

`tests/docs/test_readme_environment_reference.py` and
`tests/docs/test_readme_links.py` both judge a link's fragment against the
headings of the document it names, and each carried its own copy of the rule:
one renamed README heading reddened two specs for one defect, and a corrected
slug had to land twice. This module owns the rule for both — the fence-aware
walk, the GitHub slug and the duplicate-heading counter — so two specs that read
a heading here cannot disagree about what GitHub serves.

The reader is general over the markdown GitHub accepts, not only over the
spelling the README happens to use: an ATX heading may be indented by up to
three spaces (a fourth starts an indented code block), may carry a closing
`##`, and a `#` line inside a fenced block is a snippet, not a heading. Each of
those shapes is pinned as a row by the specs that consume this module, because
a reader narrower than GitHub reports a correct link as broken.

Contract: `docs/CONVENTIONS.md` §3 (the `docs` marker, the layer that runs on
every pull request).
"""

from __future__ import annotations

import re

#: A fenced code block's opening or closing fence. The fence line is neither
#: prose nor content: it opens or closes a block, and the reader skips it
#: either way.
_FENCE = re.compile(r"^\s*(?:```|~~~)")

#: A markdown heading, at the start of its own line. An ATX heading may be
#: indented by up to three spaces — a fourth starts an indented code block — and
#: GitHub renders and slugs it, so the reader has to see it too.
_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(?P<title>\S.*?)[ \t]*$")

#: A heading's closing sequence: `## Foo ##` renders as `Foo`, so the trailing
#: run of `#` is markup and not part of the title.
_CLOSING_SEQUENCE = re.compile(r"\s+#+$")


def unfenced_lines(text: str) -> tuple[tuple[int, str], ...]:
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


def fenced_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return the offset range of every fenced code block, fences included.

    `unfenced_lines` answers "is this line prose?"; a reader that pairs
    delimiters across the document needs the same answer as offsets, because it
    keeps or drops a match by where the match starts. Both readings come from
    this one fence rule, so a fence shape the line walk treats as content is
    content for the span reader as well.

    Args:
        text: A markdown document.

    Returns:
        One `(start, end)` pair per fenced block, in document order, with the
        opening and closing fence lines inside the range. An opening fence with
        no closing one runs to the end of the document.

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


def heading_titles(text: str) -> tuple[str, ...]:
    """Return the text of every heading outside a fenced code block.

    The title keeps its closing sequence: `slug` is the one place that decides
    what the markup means, so a caller that only needs the headings does not
    have to know the slug rule.

    Args:
        text: A markdown document.

    Returns:
        One heading title per heading, in document order, without its opening
        `#` markers.

    """
    titles: list[str] = []

    for _, line in unfenced_lines(text):
        found = _HEADING.match(line)
        if found is not None:
            titles.append(str(found.group("title")))

    return tuple(titles)


def slug(title: str) -> str:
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


def heading_slugs(text: str) -> tuple[str, ...]:
    """Return the anchor of every heading outside a fenced code block.

    GitHub disambiguates repeated headings by appending a counter, so the
    second `## Notes` anchors to `#notes-1`; without that rule a link to the
    duplicate reads as broken while GitHub serves it.

    Args:
        text: A markdown document.

    Returns:
        One anchor per heading, in document order, with the counter GitHub
        appends to a repeated heading.

    """
    slugs: list[str] = []
    occurrences: dict[str, int] = {}

    for title in heading_titles(text):
        base = slug(title)
        count = occurrences.get(base)
        if count is None:
            occurrences[base] = 0
            slugs.append(base)
            continue
        occurrences[base] = count + 1
        slugs.append(f"{base}-{count + 1}")

    return tuple(slugs)
