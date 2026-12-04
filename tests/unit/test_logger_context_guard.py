"""Every ``Logger`` a spec builds carries the §6.3 process context.

Contract: `docs/CONVENTIONS.md` §6.3 makes ``traceId`` and ``workerId`` mandatory
on every line, and ``LogRecord`` in `src/openpic_worker/logging/port.py` enforces
it. A ``Logger`` built without that context therefore raises ``ValidationError``
on the first line a collaborator emits — from inside the port, naming ``port.py``
and never the spec. That is how three derivative-store specs reddened
``Integration (compose stack)`` on PR #276 while the requirement they broke was
prose.

So the test tree is scanned statically: every ``Logger(...)`` construction in
``tests/**/*.py`` must supply the context as the ``context=`` keyword or as the
third positional argument. The guard proves *that* an argument is supplied, never
what it holds; a value it cannot read (a module constant, a helper's parameter)
is still an argument. Two shapes are reported because the context cannot be
proven: a construction with neither form, and one that passes a star-argument or
a star-keyword in place of the third argument.

A construction that exists to prove the missing-field failure is deliberate, so
it opts out with a one-line comment that names its reason::

    # logger-context-exempt: proves LogRecord's refusal of a contextless line
    logger = Logger(sink, level="trace")

The marker sits on the line that opens the construction or on the line directly
above it, and it must state a reason. There is no file allow-list, so an
exemption is one greppable line a reviewer can see. A marker that excuses nothing
— the construction already supplies its context — is itself reported, so the
exemption list cannot rot into dead text.

The scan is an ``ast`` walk, never a regex. What it cannot see is stated rather
than tested: a ``Logger`` reached through ``getattr``, and one built inside a
helper the construction call does not name. The marker is the escape hatch for
those, not a widening of the scan.

The tree row is the ratchet: a new spec that omits the context fails here, naming
its own ``path:line`` and the two ways to repair it.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterable

pytestmark = pytest.mark.unit

#: The repository root, located from this module so the guard ignores the cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The tree the guard scans: every spec, fixture, fake and factory under tests/.
TESTS_ROOT = REPO_ROOT / "tests"

#: The comment token that opts one construction out, with the reason it does so.
EXEMPTION_MARKER = "logger-context-exempt"

#: The keyword the port accepts the context as.
CONTEXT_KEYWORD = "context"

#: The port's zero-based position of the context parameter (``Logger(sink, level, context)``).
CONTEXT_ARGUMENT_INDEX = 2

#: The package that owns ``Logger``, so an aliased import is still recognised.
LOGGER_MODULE_PREFIX = "openpic_worker.logging"

#: The label the single-module rows report, as a repository-relative path.
SAMPLE_LABEL = "tests/unit/test_probe.py"

_MARKER = re.compile(rf"{re.escape(EXEMPTION_MARKER)}:?(?P<reason>.*)$")


def logger_names(tree: ast.Module) -> frozenset[str]:
    """Return every local name a module binds to the logging port's ``Logger``.

    Args:
        tree: The parsed module.

    Returns:
        ``Logger`` plus every alias bound by ``from openpic_worker.logging …
        import Logger as <name>``, so an aliased construction is not invisible.

    """
    names = {"Logger"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = node.module or ""
        if module != LOGGER_MODULE_PREFIX and not module.startswith(f"{LOGGER_MODULE_PREFIX}."):
            continue
        names.update(
            alias.asname
            for alias in node.names
            if alias.name == "Logger" and alias.asname is not None
        )
    return frozenset(names)


def is_logger_construction(call: ast.Call, names: frozenset[str]) -> bool:
    """Return whether a call constructs the logging port's ``Logger``.

    Args:
        call: The call node.
        names: The local names :func:`logger_names` resolved.

    Returns:
        ``True`` for ``Logger(...)``, an aliased ``Port(...)`` and a qualified
        ``port.Logger(...)``.

    """
    if isinstance(call.func, ast.Name):
        return call.func.id in names
    return isinstance(call.func, ast.Attribute) and call.func.attr == "Logger"


def supplies_context(call: ast.Call) -> bool:
    """Return whether a construction proves it passes a context argument.

    Args:
        call: A ``Logger`` construction.

    Returns:
        ``True`` for a ``context=`` keyword or for a third positional argument
        whose value this scan cannot read. A starred argument in either slot
        proves nothing, so it is ``False``.

    """
    if any(keyword.arg == CONTEXT_KEYWORD for keyword in call.keywords):
        return True
    if len(call.args) <= CONTEXT_ARGUMENT_INDEX:
        return False
    return not isinstance(call.args[CONTEXT_ARGUMENT_INDEX], ast.Starred)


def _reason(comment: str) -> str | None:
    """Return the reason a marker comment states, or ``None`` without a marker.

    Args:
        comment: The comment text after its ``#``.

    Returns:
        The stripped reason; the empty string when the marker names none;
        ``None`` when no marker is present.

    """
    match = _MARKER.search(comment)
    if match is None:
        return None
    return cast("str", match.group("reason")).strip()


def line_comments(source: str) -> dict[int, str]:
    """Return each line's comment text, keyed by 1-based line number.

    Args:
        source: A module's source.

    Returns:
        The text after the ``#`` that opens a comment, per line that carries
        one. A ``#`` inside a string literal opens no comment, so its line is
        absent.

    """
    return {
        token.start[0]: token.string[1:]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    }


def exemption_reason(comments: dict[int, str], lines: list[str], lineno: int) -> str | None:
    """Return the exemption reason a construction carries, or ``None``.

    The marker is the comment tail of the line that opens the construction, or
    the whole of the line directly above it. Nothing further away exempts, and a
    string literal that spells the marker is not a comment.

    Args:
        comments: Each line's comment text, keyed by 1-based line number.
        lines: The module's physical lines, zero-based.
        lineno: The 1-based line of the ``Logger`` token.

    Returns:
        The stated reason; the empty string when the marker names none; ``None``
        when no marker is present.

    """
    opening = comments.get(lineno)
    if opening is not None:
        reason = _reason(opening)
        if reason is not None:
            return reason
    if lineno >= 2:
        previous = lines[lineno - 2].strip()
        if previous.startswith("#"):
            return _reason(previous.lstrip("#"))
    return None


def _missing_context(label: str, lineno: int) -> str:
    """Return the message for a construction that supplies no context.

    Args:
        label: The module's repository-relative path.
        lineno: The 1-based line of the construction.

    Returns:
        The violation message, naming the path, the line and the two repairs.

    """
    return (
        f"{label}:{lineno}: the Logger construction has no process context; pass "
        f"{CONTEXT_KEYWORD}={{'traceId': ..., 'workerId': ...}} as the third argument or the "
        f"{CONTEXT_KEYWORD}= keyword, because the first emit otherwise raises LogRecord's two "
        "missing fields (conventions §6.3). For a probe that proves that refusal, state "
        f"'# {EXEMPTION_MARKER}: <reason>' on the construction's line or the line above it"
    )


def _unstated_reason(label: str, lineno: int) -> str:
    """Return the message for a marker that states no reason.

    Args:
        label: The module's repository-relative path.
        lineno: The 1-based line of the construction.

    Returns:
        The violation message.

    """
    return (
        f"{label}:{lineno}: the {EXEMPTION_MARKER} marker must name the reason this construction "
        "has no process context; an exemption a reader cannot judge is not greppable"
    )


def _stale_marker(label: str, lineno: int) -> str:
    """Return the message for a marker on a construction that already has context.

    Args:
        label: The module's repository-relative path.
        lineno: The 1-based line of the construction.

    Returns:
        The violation message.

    """
    return (
        f"{label}:{lineno}: the {EXEMPTION_MARKER} marker excuses nothing, because the "
        "construction already supplies its context; delete the marker"
    )


def logger_context_violations(sources: Iterable[tuple[str, str]]) -> list[str]:
    """Return every ``Logger`` construction that cannot prove its process context.

    Args:
        sources: ``(label, source)`` per module; the label is the path a failure
            message names.

    Returns:
        One ``<label>:<line>: <reason>`` message per construction that supplies no
        context and carries no valid exemption, ordered by path and line.

    """
    found: list[tuple[str, int, str]] = []
    for label, source in sources:
        tree = ast.parse(source, filename=label)
        names = logger_names(tree)
        lines = source.splitlines()
        comments = line_comments(source)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and is_logger_construction(node, names)):
                continue
            reason = exemption_reason(comments, lines, node.lineno)
            if supplies_context(node):
                if reason is not None:
                    found.append((label, node.lineno, _stale_marker(label, node.lineno)))
            elif reason is None:
                found.append((label, node.lineno, _missing_context(label, node.lineno)))
            elif not reason:
                found.append((label, node.lineno, _unstated_reason(label, node.lineno)))
    return [message for _label, _lineno, message in sorted(found)]


def logger_constructions(sources: Iterable[tuple[str, str]]) -> list[tuple[str, int]]:
    """Return the label and 1-based line of every ``Logger`` construction.

    Args:
        sources: ``(label, source)`` per module.

    Returns:
        The construction sites, sorted, so a spec can prove the scan reads the
        tree instead of returning nothing at all.

    """
    sites: list[tuple[str, int]] = []
    for label, source in sources:
        tree = ast.parse(source, filename=label)
        names = logger_names(tree)
        sites.extend(
            (label, node.lineno)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and is_logger_construction(node, names)
        )
    return sorted(sites)


def _test_sources() -> tuple[tuple[str, str], ...]:
    """Return every module under ``tests/`` as ``(repository-relative path, source)``.

    Returns:
        The sources, sorted by path, with bytecode caches skipped.

    """
    return tuple(
        (path.relative_to(REPO_ROOT).as_posix(), path.read_text(encoding="utf-8"))
        for path in sorted(TESTS_ROOT.rglob("*.py"))
        if "__pycache__" not in path.parts
    )


def _line_of(source: str, needle: str = "Logger(") -> int:
    """Return the 1-based line carrying a needle.

    Args:
        source: The module source.
        needle: The text to locate.

    Returns:
        The first line carrying the needle.

    Raises:
        AssertionError: When the needle is absent, which means the sample is not
            shaped as the row assumes.

    """
    for lineno, line in enumerate(source.splitlines(), start=1):
        if needle in line:
            return lineno
    msg = f"the sample carries no {needle!r}: {source!r}"
    raise AssertionError(msg)


#: The shape that reddened PR #276: a level and nothing else.
INCIDENT_SOURCE = (
    "from openpic_worker.logging.port import Logger\n"
    "\n"
    "\n"
    "def build(sink: object) -> Logger:\n"
    '    return Logger(sink, level="trace")\n'
)

#: A sink only, the same omission one argument shorter.
SINK_ONLY_SOURCE = "def build(sink: object) -> object:\n    return Logger(sink)\n"

#: A keyword-only construction, so neither positional slot is filled.
KEYWORD_ONLY_SOURCE = 'logger = Logger(sink=sink, level="trace")\n'

#: A construction split over three lines, so the reported line is the opening one.
MULTILINE_SOURCE = 'logger = Logger(\n    sink,\n    level="trace",\n)\n'

#: The context supplied as the port's own keyword.
KEYWORD_CONTEXT_SOURCE = (
    'logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})\n'
)

#: A keyword context whose value the scan cannot read is still a supplied argument.
NONE_CONTEXT_SOURCE = "logger = Logger(sink, context=None)\n"

#: A third positional argument is the port's ``context`` parameter.
THIRD_POSITIONAL_SOURCE = 'logger = Logger(sink, "trace", {"traceId": T, "workerId": W})\n'

#: The same slot holding names the scan cannot resolve.
UNREADABLE_THIRD_ARGUMENT_SOURCE = "logger = Logger(sink, LEVEL, CONTEXT)\n"

#: Star forms: an argument is passed, but which parameter it fills is not provable.
STARRED_CONSTRUCTIONS: tuple[tuple[str, str], ...] = (
    ("star-args", "logger = Logger(*LOGGER_ARGUMENTS)\n"),
    ("star-third", 'logger = Logger(sink, "info", *REST)\n'),
    ("star-kwargs", "logger = Logger(sink, **OPTIONS)\n"),
)

#: A construction reached through an alias is still a construction.
ALIASED_CONSTRUCTION_SOURCE = (
    "from openpic_worker.logging.port import Logger as PortLogger\n\nlogger = PortLogger(sink)\n"
)

#: A construction reached through the module is still a construction.
QUALIFIED_CONSTRUCTION_SOURCE = (
    "from openpic_worker.logging import port\n\nlogger = port.Logger(sink)\n"
)

#: A stdlib ``Logger`` aliased under a new name is not the port's class.
STDLIB_LOGGER_SOURCE = (
    'from logging import Logger as StdlibLogger\n\nlogger = StdlibLogger("openpic_worker.probe")\n'
)

#: Logger-shaped calls that build no port record, so they need no context.
OTHER_LOGGER_CALLS_SOURCE = (
    "import logging\n"
    "\n"
    'logger = logging.getLogger("openpic_worker.probe")\n'
    "record = LogRecord(traceId=TRACE_ID, workerId=WORKER_ID)\n"
    "factory = Logger\n"
)

#: The marker as the line above the construction, which is the documented shape.
MARKED_ABOVE_SOURCE = (
    "# logger-context-exempt: proves LogRecord refuses a contextless line\n"
    'logger = Logger(sink, level="trace")\n'
)

#: The marker trailing the construction, the other documented shape.
MARKED_TRAILING_SOURCE = (
    'logger = Logger(sink, level="trace")  # logger-context-exempt: proves the refusal\n'
)

#: A marker that states no reason, so a reader cannot judge it.
UNREASONED_MARKER_SOURCE = "logger = Logger(sink)  # logger-context-exempt:\n"

#: A marker on a construction that already supplies its context.
STALE_MARKER_SOURCE = (
    "# logger-context-exempt: kept from before the context was added\n"
    'logger = Logger(sink, context={"traceId": TRACE_ID, "workerId": WORKER_ID})\n'
)

#: A marker further than one line away, which the rule does not reach.
DISTANT_MARKER_SOURCE = (
    '# logger-context-exempt: proves the refusal\n\nlogger = Logger(sink, level="trace")\n'
)

#: A string literal that spells the marker is not a comment.
MARKER_IN_A_STRING_SOURCE = (
    'NOTE = "# logger-context-exempt: proves the refusal"\nlogger = Logger(sink, level="trace")\n'
)

#: The same spoof on the construction's own line: the ``#`` that opens the
#: literal is not a comment start, so the marker is data.
MARKER_IN_A_LEVEL_STRING_SOURCE = (
    'logger = Logger(sink, level="# logger-context-exempt: spoofed")\n'
)

#: The spoof later in the line, inside a value the port never reads: the marker
#: is still string data, not a comment.
MARKER_IN_A_NOTE_STRING_SOURCE = (
    'logger = Logger(sink, note="x # logger-context-exempt: spoofed")\n'
)

#: A real trailing comment still exempts when a string on the same line holds a
#: ``#``: a line is not unexemptable just because one of its literals spells a hash.
MARKED_TRAILING_AFTER_HASH_STRING_SOURCE = (
    'logger = Logger(sink, level="#t")  # logger-context-exempt: proves the refusal\n'
)

#: The same spoof in a single-quoted literal: the delimiter style is a matter of
#: taste, so a scanner that tracks only ``"`` must not read this ``#`` as a comment.
MARKER_IN_A_SINGLE_QUOTED_STRING_SOURCE = (
    "logger = Logger(sink, level='# logger-context-exempt: spoofed')\n"
)

#: The spoof behind an escaped quote: a scanner that toggles on every ``"`` ends
#: the literal at ``\"`` and reads the marker as a comment.
MARKER_IN_AN_ESCAPED_QUOTE_STRING_SOURCE = (
    'logger = Logger(sink, level="\\"# logger-context-exempt: spoofed")\n'
)

#: The spoof inside a triple-quoted literal, which opens and closes with three
#: delimiters rather than one.
MARKER_IN_A_TRIPLE_QUOTED_STRING_SOURCE = (
    'logger = Logger(sink, level="""# logger-context-exempt: spoofed""")\n'
)

#: The spoof inside an f-string literal, whose ``f`` prefix does not make the
#: ``#`` a comment.
MARKER_IN_AN_F_STRING_SOURCE = 'logger = Logger(sink, level=f"# logger-context-exempt: spoofed")\n'

#: The spoof split across two implicitly concatenated literals: the ``#`` is in
#: the first and the marker text in the second, so neither opens a comment.
MARKER_IN_IMPLICITLY_CONCATENATED_STRINGS_SOURCE = (
    'logger = Logger(sink, level="#" "logger-context-exempt: spoofed")\n'
)

#: The spoof shapes, one row each, so a scanner that knows only one delimiter
#: style cannot answer for the rest.
MARKER_IN_OTHER_STRING_SHAPES: tuple[tuple[str, str], ...] = (
    ("single-quoted", MARKER_IN_A_SINGLE_QUOTED_STRING_SOURCE),
    ("escaped-quote", MARKER_IN_AN_ESCAPED_QUOTE_STRING_SOURCE),
    ("triple-quoted", MARKER_IN_A_TRIPLE_QUOTED_STRING_SOURCE),
    ("f-string", MARKER_IN_AN_F_STRING_SOURCE),
    ("implicit-concat", MARKER_IN_IMPLICITLY_CONCATENATED_STRINGS_SOURCE),
)

#: A real trailing comment after a single-quoted literal that holds a ``#`` still
#: exempts: neither quote style makes a line unexemptable.
MARKED_TRAILING_AFTER_SINGLE_QUOTED_HASH_SOURCE = (
    "logger = Logger(sink, level='#t')  # logger-context-exempt: proves the refusal\n"
)

#: The files the tree uses for its own logger construction sites. The scan must
#: read all three, or the empty result below would prove nothing.
KNOWN_CONSTRUCTION_FILES = frozenset(
    {
        "tests/fixtures/derivative_builders.py",
        "tests/integration/test_repository_mongo.py",
        "tests/unit/test_config_channel.py",
    }
)


class TestALoggerConstructionMustProveItsContext:
    """A construction with no ``context`` argument is reported, naming its line."""

    @pytest.mark.parametrize(
        ("shape", "source"),
        [
            ("sink-only", SINK_ONLY_SOURCE),
            ("keyword-only", KEYWORD_ONLY_SOURCE),
            ("multiline", MULTILINE_SOURCE),
        ],
        ids=["sink-only", "keyword-only", "multiline"],
    )
    def test_a_construction_without_a_context_argument_is_reported(
        self, shape: str, source: str
    ) -> None:
        """Every omission shape is reported once, whatever its argument count."""
        violations = logger_context_violations(((SAMPLE_LABEL, source),))

        assert len(violations) == 1, (
            f"the {shape} construction supplies no context, so it must be reported once, "
            f"got {violations}"
        )
        assert violations[0].startswith(f"{SAMPLE_LABEL}:{_line_of(source)}:"), (
            f"the {shape} construction's report must open with its path and line, got "
            f"{violations[0]!r}"
        )

    def test_the_incident_shape_is_reported_with_the_fix(self) -> None:
        """The PR #276 shape is reported, and the message states both repairs."""
        violations = logger_context_violations(((SAMPLE_LABEL, INCIDENT_SOURCE),))

        assert len(violations) == 1, violations
        message = violations[0]
        assert message.startswith(f"{SAMPLE_LABEL}:{_line_of(INCIDENT_SOURCE)}:")
        assert "no process context" in message, message
        assert CONTEXT_KEYWORD + "=" in message, message
        assert "traceId" in message and "workerId" in message, message
        assert EXEMPTION_MARKER in message, message

    @pytest.mark.parametrize(
        "source",
        [KEYWORD_CONTEXT_SOURCE, NONE_CONTEXT_SOURCE, THIRD_POSITIONAL_SOURCE],
        ids=["keyword-context", "none-context", "third-positional"],
    )
    def test_a_supplied_context_argument_is_not_reported(self, source: str) -> None:
        """The guard proves an argument is supplied; it never reads the value."""
        violations = logger_context_violations(((SAMPLE_LABEL, source),))

        assert violations == [], (
            f"a supplied context argument must not be reported, got {violations}: {source!r}"
        )

    def test_a_named_third_argument_is_a_supplied_context(self) -> None:
        """A name the scan cannot resolve is still the third positional argument."""
        violations = logger_context_violations(((SAMPLE_LABEL, UNREADABLE_THIRD_ARGUMENT_SOURCE),))

        assert violations == [], (
            "the third positional argument is the context, whatever value names it, got "
            f"{violations}"
        )

    @pytest.mark.parametrize(
        ("shape", "source"),
        STARRED_CONSTRUCTIONS,
        ids=[shape for shape, _ in STARRED_CONSTRUCTIONS],
    )
    def test_a_starred_argument_cannot_prove_the_context(self, shape: str, source: str) -> None:
        """A star form passes something, but not provably the context parameter."""
        violations = logger_context_violations(((SAMPLE_LABEL, source),))

        assert len(violations) == 1, (
            f"the {shape} construction cannot prove its context, so it must be reported, "
            f"got {violations}"
        )

    def test_an_aliased_logger_import_is_still_a_construction(self) -> None:
        """``from … import Logger as PortLogger`` hides the name, not the class."""
        violations = logger_context_violations(((SAMPLE_LABEL, ALIASED_CONSTRUCTION_SOURCE),))

        assert len(violations) == 1, (
            f"an aliased port Logger is still a construction, got {violations}"
        )

    def test_a_module_qualified_logger_is_still_a_construction(self) -> None:
        """``port.Logger(...)`` names the class through an attribute."""
        violations = logger_context_violations(((SAMPLE_LABEL, QUALIFIED_CONSTRUCTION_SOURCE),))

        assert len(violations) == 1, (
            f"a module-qualified port Logger is still a construction, got {violations}"
        )

    def test_a_logger_alias_from_another_module_is_not_the_port(self) -> None:
        """The alias rule is scoped to ``openpic_worker.logging``, not to the name."""
        violations = logger_context_violations(((SAMPLE_LABEL, STDLIB_LOGGER_SOURCE),))

        assert violations == [], f"a stdlib Logger alias is not the port's class, got {violations}"

    def test_other_logger_shaped_calls_are_not_constructions(self) -> None:
        """A factory call, a record and a bare reference build no port logger."""
        violations = logger_context_violations(((SAMPLE_LABEL, OTHER_LOGGER_CALLS_SOURCE),))

        assert violations == [], f"only a Logger construction needs the context, got {violations}"

    def test_the_construction_sites_are_reported_in_path_and_line_order(self) -> None:
        """Two modules are reported in a stable order, so a failure list reads deterministically."""
        sources = (
            ("tests/unit/test_b.py", SINK_ONLY_SOURCE),
            ("tests/unit/test_a.py", SINK_ONLY_SOURCE),
        )

        violations = logger_context_violations(sources)

        assert [message.split(":", 1)[0] for message in violations] == [
            "tests/unit/test_a.py",
            "tests/unit/test_b.py",
        ], f"the report must be ordered by path, got {violations}"


class TestTheExemptionMarker:
    """An exemption is one greppable comment that names its reason."""

    @pytest.mark.parametrize(
        "source",
        [MARKED_ABOVE_SOURCE, MARKED_TRAILING_SOURCE],
        ids=["line-above", "trailing"],
    )
    def test_a_marker_that_names_its_reason_exempts_the_construction(self, source: str) -> None:
        """Both documented placements exempt a deliberate refusal probe."""
        violations = logger_context_violations(((SAMPLE_LABEL, source),))

        assert violations == [], (
            f"a reasoned exemption must exempt its construction, got {violations}: {source!r}"
        )

    def test_a_marker_without_a_reason_does_not_exempt(self) -> None:
        """An exemption a reader cannot judge is a violation of its own."""
        violations = logger_context_violations(((SAMPLE_LABEL, UNREASONED_MARKER_SOURCE),))

        assert len(violations) == 1, violations
        assert "must name the reason" in violations[0], (
            f"the report must ask for the reason the marker omits, got {violations[0]!r}"
        )
        assert "pass context=" not in violations[0], (
            "a marker without a reason is its own failure, not the missing-context one: "
            f"{violations[0]!r}"
        )

    def test_a_marker_that_excuses_nothing_is_reported(self) -> None:
        """A stale exemption is reported, so the marker list cannot rot."""
        violations = logger_context_violations(((SAMPLE_LABEL, STALE_MARKER_SOURCE),))

        assert len(violations) == 1, violations
        assert "excuses nothing" in violations[0], (
            f"a marker on a construction that has its context must be reported, got "
            f"{violations[0]!r}"
        )

    def test_a_marker_further_than_one_line_does_not_exempt(self) -> None:
        """The rule reaches the construction's line and the one above it, nothing more."""
        violations = logger_context_violations(((SAMPLE_LABEL, DISTANT_MARKER_SOURCE),))

        assert len(violations) == 1, (
            f"a marker two lines away does not exempt the construction, got {violations}"
        )
        assert "no process context" in violations[0], violations[0]

    def test_a_string_that_spells_the_marker_does_not_exempt(self) -> None:
        """The marker is a comment; a string constant is data."""
        violations = logger_context_violations(((SAMPLE_LABEL, MARKER_IN_A_STRING_SOURCE),))

        assert len(violations) == 1, (
            f"a string literal spelling the marker must not exempt anything, got {violations}"
        )


class TestTheMarkerIsACommentNotAStringLiteral:
    """A ``#`` inside a string literal opens no comment, on any line.

    The documented placements, the unreasoned marker and the marker that excuses
    nothing keep their pins in :class:`TestTheExemptionMarker`. This class widens
    only the "a string is not a comment" rule to the construction's **own** line,
    so a marker spelled inside a string argument cannot buy an exemption from the
    call it means to excuse.
    """

    @pytest.mark.parametrize(
        ("shape", "source"),
        [
            ("level-string", MARKER_IN_A_LEVEL_STRING_SOURCE),
            ("note-string", MARKER_IN_A_NOTE_STRING_SOURCE),
        ],
        ids=["level-string", "note-string"],
    )
    def test_a_marker_inside_a_string_on_the_construction_line_does_not_exempt(
        self, shape: str, source: str
    ) -> None:
        """The spoof is data, so the construction is reported as missing its context."""
        violations = logger_context_violations(((SAMPLE_LABEL, source),))

        assert len(violations) == 1, (
            f"the {shape} marker is inside a string literal, so it must not exempt the "
            f"construction, got {violations}: {source!r}"
        )
        assert violations[0].startswith(f"{SAMPLE_LABEL}:{_line_of(source)}:"), (
            f"the {shape} construction's report must open with its path and line, got "
            f"{violations[0]!r}"
        )
        assert "no process context" in violations[0], (
            f"the {shape} spoof is a missing context, not a marker failure: {violations[0]!r}"
        )

    def test_a_real_trailing_comment_still_exempts_a_string_that_holds_a_hash(self) -> None:
        """A string's ``#`` must not hide the comment that follows it."""
        violations = logger_context_violations(
            ((SAMPLE_LABEL, MARKED_TRAILING_AFTER_HASH_STRING_SOURCE),)
        )

        assert violations == [], (
            "a real trailing marker must still exempt a construction whose level argument "
            f"holds a '#', got {violations}: {MARKED_TRAILING_AFTER_HASH_STRING_SOURCE!r}"
        )


class TestTheMarkerCannotHideInAnyStringLiteralShape:
    """A ``#`` inside **any** string literal opens no comment, whatever its shape.

    :class:`TestTheMarkerIsACommentNotAStringLiteral` owns the two double-quoted
    spoofs and the trailing-after-a-hash row; :class:`TestTheExemptionMarker`
    owns the documented placements, the unreasoned marker and the stale marker.
    This class widens the "a string is not a comment" rule to the remaining
    quoting shapes, so a reader that knows only one delimiter style cannot keep
    the rule green by accident.

    Each row is owned by a mutation of :func:`line_comments`, measured on this
    module. A scanner that tracks only ``"`` reddens the single-quoted row and
    no other, which is the reader the double-quoted rows above cannot see. A
    scanner that also toggles on an escaped delimiter reddens the escaped-quote
    row. The triple-quoted, f-string and implicitly concatenated rows, like the
    two double-quoted spoofs, are owned by a scanner that splits the line on the
    first ``#`` — the shape this guard replaced. The trailing row is owned by an
    over-cautious reader that refuses any line whose literal spells a hash.
    """

    @pytest.mark.parametrize(
        ("shape", "source"),
        MARKER_IN_OTHER_STRING_SHAPES,
        ids=[shape for shape, _ in MARKER_IN_OTHER_STRING_SHAPES],
    )
    def test_a_marker_inside_another_string_shape_on_the_construction_line_does_not_exempt(
        self, shape: str, source: str
    ) -> None:
        """The spoof is data, so the construction is reported as missing its context."""
        violations = logger_context_violations(((SAMPLE_LABEL, source),))

        assert len(violations) == 1, (
            f"the {shape} marker is inside a string literal, so it must not exempt the "
            f"construction, got {violations}: {source!r}"
        )
        assert violations[0].startswith(f"{SAMPLE_LABEL}:{_line_of(source)}:"), (
            f"the {shape} construction's report must open with its path and line, got "
            f"{violations[0]!r}"
        )
        assert "no process context" in violations[0], (
            f"the {shape} spoof is a missing context, not a marker failure: {violations[0]!r}"
        )

    def test_a_trailing_comment_after_a_single_quoted_hash_string_still_exempts(self) -> None:
        """The delimiter style must not decide whether a real trailing marker works."""
        violations = logger_context_violations(
            ((SAMPLE_LABEL, MARKED_TRAILING_AFTER_SINGLE_QUOTED_HASH_SOURCE),)
        )

        assert violations == [], (
            "a real trailing marker must still exempt a construction whose single-quoted "
            f"level argument holds a '#', got {violations}: "
            f"{MARKED_TRAILING_AFTER_SINGLE_QUOTED_HASH_SOURCE!r}"
        )


class TestTheTestTreeSuppliesEveryLoggerItsContext:
    """The ratchet: every construction in ``tests/`` carries the §6.3 context.

    A stale or unreasoned marker is a violation too, so this row also keeps the
    exemption list honest.
    """

    def test_no_test_module_builds_a_logger_without_the_process_context(self) -> None:
        """Every ``Logger`` in the tree must carry the two process fields."""
        violations = logger_context_violations(_test_sources())

        assert violations == [], (
            "every Logger a spec builds must carry the process context, or its first emit "
            "raises LogRecord's missing traceId/workerId inside the port (conventions §6.3). "
            "Pass the third argument or context=, or exempt a refusal probe with "
            f"'# {EXEMPTION_MARKER}: <reason>':\n" + "\n".join(violations)
        )

    def test_the_scan_sees_the_construction_sites_the_tree_uses(self) -> None:
        """The empty result above is only meaningful if the scan reads the tree."""
        labels = {label for label, _lineno in logger_constructions(_test_sources())}

        assert labels >= KNOWN_CONSTRUCTION_FILES, (
            "the guard must see the constructions the tree already carries; it missed "
            f"{sorted(KNOWN_CONSTRUCTION_FILES - labels)}"
        )
