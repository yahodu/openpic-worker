"""U8 — the untrusted-media rules are structural, so no module can opt out of them.

Contract: `docs/CONVENTIONS.md` §9 ("**Untrusted media.** Sniff magic bytes before
decode, cap decoded pixels and bytes, strip EXIF before any derivative is written,
never `pickle`, never `eval`, never `subprocess` with `shell=True`") and §2 (a
convention that only prose states decays).

The rule is read from the source, so it holds for a module the spec cannot import
and for a module that lands after this file. It is proven twice: every **planted**
module of a forbidden shape must be reported, and the shipped tree must be clean.
The planted cases are self-tests of the guard and pass before the media package
exists; the anchor case ("the guard scans a module of `openpic_worker/media/`") is
the one RED edge that keeps the rule from passing vacuously.

The guard is deliberately narrow. It names the builtin `eval`/`exec`/`compile`,
the deserialising modules and a **shell** invocation, because those are the four
constructs §9 names; an identifier that merely starts with `eval` and a fixed
argument vector run without a shell are accepted, so the rule cannot be satisfied
by renaming and cannot refuse a legal call.

`tests/unit/test_inference_guards.py` polices a different rule (no vendor SDK in
the domain, no competing process), so the two guards stay separate modules: a
planted violation reddens one file, not both.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The shipped package the guard scans, and the media sub-package it must reach.
SRC_ROOT = "src"
MEDIA_PACKAGE = "openpic_worker/media/"

#: The modules whose import is a deserialisation or a dynamic execution.
UNSAFE_MODULES = frozenset({"pickle", "_pickle", "cPickle", "dill", "marshal"})

#: The calls that evaluate untrusted input or hand a string to a shell.
UNSAFE_CALLS = frozenset({"eval", "exec", "compile", "os.system", "os.popen"})

#: The construct that defines each planted module, and the fragment a report names.
PLANTED_VIOLATIONS: tuple[tuple[str, str, str], ...] = (
    (
        "pickle",
        "import pickle\n\n\ndef restore(raw: bytes) -> object:\n    return pickle.loads(raw)\n",
        "pickle",
    ),
    (
        "eval",
        "def score(expression: str) -> object:\n    return eval(expression)\n",
        "eval",
    ),
    (
        "exec",
        "def run(script: str) -> None:\n    exec(script)\n",
        "exec",
    ),
    (
        "shell",
        "import subprocess\n\n\ndef identify(path: str) -> bytes:\n"
        "    return subprocess.run(['identify', path], shell=True).stdout\n",
        "shell",
    ),
    (
        "os-system",
        "import os\n\n\ndef identify(path: str) -> int:\n"
        "    return os.system('identify ' + path)\n",
        "os.system",
    ),
)

#: The shapes the rule must accept: a fixed argument vector, and a lookalike name.
ACCEPTED_ARGUMENT_VECTOR = """\
import subprocess


def identify(path: str) -> bytes:
    return subprocess.run(["identify", path], shell=False, check=True).stdout
"""

#: An identifier that merely starts with `eval` is not a call to `eval`.
ACCEPTED_LOOKALIKE_NAME = """\
def evaluate(score: float) -> float:
    return score * 2.0
"""


def _modules(root: Path) -> Iterator[tuple[str, Path]]:
    """Yield every module under a tree with its root-relative path.

    Args:
        root: The tree to walk.

    Yields:
        The ``(relpath, path)`` pairs, sorted, so a failure message is stable.

    """
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path.relative_to(root).as_posix(), path


def _canonical_name(node: ast.expr) -> str | None:
    """Return the dotted name of a call target, or ``None`` for a computed one.

    Args:
        node: The expression, usually a call's ``func``.

    Returns:
        The dotted name, e.g. ``os.system``, or ``None`` when it is not a name.

    """
    attributes: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        attributes.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    attributes.append(current.id)
    return ".".join(reversed(attributes))


def _is_shell_call(node: ast.Call) -> bool:
    """Report whether a call passes ``shell=True``.

    Args:
        node: The call to judge.

    Returns:
        True when the call asks the platform for a shell.

    """
    return any(
        keyword.arg == "shell" and isinstance(keyword.value, ast.Constant) and keyword.value.value
        for keyword in node.keywords
    )


def unsafe_media_constructs(root: Path) -> list[str]:
    """Report every deserialisation, dynamic execution or shell use under a tree.

    Args:
        root: The tree to scan, usually ``src``.

    Returns:
        One ``<path>:<line> <reason>`` entry per offence, sorted.

    """
    offenders: list[str] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                offenders.extend(
                    f"{relpath}:{node.lineno} imports {alias.name}"
                    for alias in node.names
                    if alias.name.split(".")[0] in UNSAFE_MODULES
                )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module.split(".")[0] in UNSAFE_MODULES:
                    offenders.append(f"{relpath}:{node.lineno} imports {node.module}")
            elif isinstance(node, ast.Call):
                name = _canonical_name(node.func)
                if name in UNSAFE_CALLS:
                    offenders.append(f"{relpath}:{node.lineno} calls {name}")
                elif _is_shell_call(node):
                    offenders.append(f"{relpath}:{node.lineno} invokes a shell")
    return sorted(offenders)


def _plant(directory: Path, name: str, source: str) -> Path:
    """Write one probed module under a directory, creating its parents.

    Args:
        directory: The scanned root.
        name: The module path relative to that root.
        source: The module source.

    Returns:
        The root the guard is asked to scan.

    """
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return directory


class TestTheUntrustedMediaGuard:
    """U8 — the untrusted-media rules are structural, and the tree obeys them."""

    @pytest.mark.parametrize(
        ("name", "source", "fragment"),
        PLANTED_VIOLATIONS,
        ids=[name for name, _source, _fragment in PLANTED_VIOLATIONS],
    )
    def test_a_planted_forbidden_construct_is_reported(
        self, tmp_path: Path, name: str, source: str, fragment: str
    ) -> None:
        """Each rule bites on the shape it names."""
        root = _plant(tmp_path, f"openpic_worker/media/{name}.py", source)

        offenders = unsafe_media_constructs(root)

        assert offenders, f"a planted {name} module must be reported"
        assert any(fragment in offender for offender in offenders), (
            f"the report must name {fragment!r}, got {offenders}"
        )

    def test_a_fixed_argument_vector_is_accepted(self, tmp_path: Path) -> None:
        """Running a binary without a shell is not the construct the rule forbids."""
        root = _plant(tmp_path, "openpic_worker/media/argv.py", ACCEPTED_ARGUMENT_VECTOR)

        assert unsafe_media_constructs(root) == [], (
            "`shell=False` with a fixed argument vector is not a shell invocation"
        )

    def test_a_lookalike_identifier_is_not_a_call_to_eval(self, tmp_path: Path) -> None:
        """`evaluate` is not `eval`: a prefix match would refuse a legal name."""
        root = _plant(tmp_path, "openpic_worker/media/quality.py", ACCEPTED_LOOKALIKE_NAME)

        assert unsafe_media_constructs(root) == [], (
            "only the builtin `eval` is forbidden, never an identifier starting with it"
        )

    def test_the_guard_scans_a_module_of_the_media_package(self, repo_root: Path) -> None:
        """An empty scan would pass every rule above vacuously."""
        scanned = [relpath for relpath, _path in _modules(repo_root / SRC_ROOT)]

        assert any(relpath.startswith(MEDIA_PACKAGE) for relpath in scanned), (
            f"the guard must scan a module of {MEDIA_PACKAGE}, so the rule is measured "
            f"there; it scanned {sorted(scanned)[:5]}"
        )

    def test_no_shipped_module_uses_a_forbidden_media_construct(self, repo_root: Path) -> None:
        """The shipped tree obeys the rule the planted cases prove (conventions §9)."""
        assert unsafe_media_constructs(repo_root / SRC_ROOT) == [], (
            "no module in src/ may import pickle, evaluate untrusted input, or invoke a shell"
        )
