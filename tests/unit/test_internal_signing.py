"""U1, U3-U5 and U7 — the signer, its canonical body and the constant-time guard.

Contract: `docs/API Contract.md` §0.3 (`internal`) — "``Authorization: Bearer
<INTERNAL_API_SECRET>`` + ``X-Signature: sha256=<hex>`` over the raw body +
``X-Timestamp`` (±300 s)" — and §0.12, which requires
``Content-Type: application/json; charset=utf-8`` on a body. `docs/CONVENTIONS.md`
§9 makes every secret comparison constant-time, §6.5 forbids a credential in a log
line and §8 bans a raw decoding failure from crossing a boundary.

The module the specs describe does not exist yet: it is the specification the
implementation is written against. The contract it pins, in one place:

- ``sign_body(secret, body)`` returns ``sha256=<64 lowercase hex>``: the
  HMAC-SHA-256 of the **exact raw body bytes**, keyed with the shared secret, and
  the secret may arrive as a ``SecretStr`` or as a plain string. The signature
  covers the body only — the shipped control plane recomputes it over the raw
  body and checks ``X-Timestamp`` separately (`openpic-webapp`
  ``server/auth/internal-hmac.ts``, ADR-0028), so folding the timestamp into the
  MAC would make every call a ``401 invalid_signature``. The GREEN card's note
  names a three-argument signer; the verifier it must satisfy signs the body, and
  an unused third argument is an ``ARG001`` failure, so the signed surface is two
  arguments and ``build_headers`` carries the timestamp.
- ``canonical_body(model)`` is the **single** serialiser: compact separators, the
  model's wire (camelCase) names, UTF-8 bytes, and no ``NaN``/``Infinity`` token,
  which is not JSON and which the server's parser refuses. The client signs these
  bytes and sends these bytes, so a re-serialised copy that differs is the defect
  U2 pins.
- ``build_headers(*, secret, body, timestamp)`` builds exactly four headers:
  ``Authorization: Bearer <secret>``, ``X-Signature``, ``X-Timestamp`` (epoch
  seconds, a decimal string) and ``Content-Type: application/json; charset=utf-8``.
- ``SIGNATURE_WINDOW_SECONDS`` is the ±300 s replay window the timestamp is
  measured against (contract §0.3). The client takes the timestamp from its
  injected ``Clock``; the window is the constant a later spec compares against.
- The U7 guard reports every equality comparison that reads a held secret, in four
  spellings: a read through ``get_secret_value()``, a parameter or attribute
  annotated ``SecretStr``, an assignment of ``SecretStr(...)`` and — the shape that
  unmasks the secret — a name or attribute assigned from
  ``get_secret_value()``, either directly, relayed through a plain local, or
  wrapped in a further method call such as ``.strip()``. The last family matters
  because copying the plain value into a local defeats a rule that only inspects
  ``.get_secret_value() == ...``, and the relay and the ``strip()`` have both
  shipped in this tree. The same reads inside ``hmac.compare_digest`` stay accepted.
- ``tests/unit/test_internal_client.py`` owns the rest of the card (U2, U6,
  U8-U15); this module owns the signer and the constant-time guard.
"""

from __future__ import annotations

import ast
import json
import re
from typing import TYPE_CHECKING

import pytest
from factories import build_heartbeat_request
from fixtures.api_values import API_CREDENTIAL
from fixtures.ast_guard import Violation, canonical_name, import_aliases
from openpic_worker.adapters.api.signing import (
    SIGNATURE_WINDOW_SECONDS,
    build_headers,
    canonical_body,
    sign_body,
)
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.report import ReportError, SelfieReportLiveness
from pydantic import SecretStr

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit

#: The fixed vector: HMAC-SHA-256 of ``VECTOR_BODY`` keyed with ``API_CREDENTIAL``.
#: Derived with ``hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()`` and
#: pinned here so a change to the keyed input, the digest or the hex case is loud.
VECTOR_BODY = b'{"workerId":"w-3f2a"}'
VECTOR_SIGNATURE = "sha256=5d0bded369635ff8cc75685ba314a637d9837ef10caf1b052bbfbd7ce451fefe"

#: The same vector with the final byte changed, so one differing byte is visible.
CHANGED_BODY = b'{"workerId":"w-3f2b"}'
CHANGED_SIGNATURE = "sha256=06c23893f8e6de0418b9e2ec94ee94f66b12e98bae6a75329ae8bdeeda578ba1"

#: The documented wire shape of the header value: the algorithm prefix, then 64
#: lowercase hex characters (contract §0.3, and the verifier's own pattern).
SIGNATURE_PATTERN = r"sha256=[0-9a-f]{64}"

#: A non-ASCII body, so the UTF-8 round trip is measured rather than assumed.
UNICODE_MESSAGE = "café — tronqué"

#: The epoch second a header spec signs at; any fixed integer works.
FIXED_TIMESTAMP = 1_790_300_000

#: The pydantic accessor a secret value is read through.
VALUE_ACCESSOR = "get_secret_value"

#: The class whose instances hold a secret; an equality on one is the defect.
CREDENTIAL_TYPE = "SecretStr"

#: The comparison operators that are not constant-time.
EQUALITY_OPERATORS = (ast.Eq, ast.NotEq)

#: The fewest shipped modules the guard must have scanned; a wrong root would
#: otherwise pass every rule vacuously.
MINIMUM_SOURCE_MODULES = 10

#: The file the synthetic guard probes are written to.
SAMPLE_NAME = "sample.py"

#: The shapes an equality comparison on a secret takes. Each one is a spelling a
#: real implementation has used, and each must be reported.
REPORTED_COMPARISONS: tuple[tuple[str, str], ...] = (
    (
        "secret-read-equality",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, presented: str) -> bool:\n"
        "    return secret.get_secret_value() == presented\n",
    ),
    (
        "secret-argument-inequality",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, other: SecretStr) -> bool:\n"
        "    return secret != other\n",
    ),
    (
        "stored-secret-attribute",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "class Checker:\n"
        "    def __init__(self, secret: SecretStr) -> None:\n"
        "        self._credential = secret\n"
        "\n"
        "    def matches(self, presented: str) -> bool:\n"
        "        return self._credential.get_secret_value() == presented\n",
    ),
    (
        "unmasked-attribute-copy",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "class Checker:\n"
        "    def __init__(self, secret: SecretStr) -> None:\n"
        "        self._raw = secret.get_secret_value()\n"
        "\n"
        "    def matches(self, presented: str) -> bool:\n"
        "        return self._raw == presented\n",
    ),
    (
        "unmasked-local-copy",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, presented: str) -> bool:\n"
        "    raw = secret.get_secret_value()\n"
        "    return raw == presented\n",
    ),
    (
        "unmasked-annotated-copy",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, presented: str) -> bool:\n"
        "    raw: str = secret.get_secret_value()\n"
        "    return raw != presented\n",
    ),
    (
        "unmasked-relayed-copy",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "class Checker:\n"
        "    def __init__(self, secret: SecretStr) -> None:\n"
        "        raw = secret.get_secret_value()\n"
        "        self._raw = raw\n"
        "\n"
        "    def matches(self, presented: str) -> bool:\n"
        "        return self._raw == presented\n",
    ),
    (
        "unmasked-normalised-copy",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "class Checker:\n"
        "    def __init__(self, secret: SecretStr) -> None:\n"
        "        self._raw = secret.get_secret_value().strip()\n"
        "\n"
        "    def matches(self, presented: str) -> bool:\n"
        "        return self._raw == presented\n",
    ),
)

#: The shapes a secret is legitimately used in. A guard that reported these would
#: be unfollowable, so each is a control on the rule.
ACCEPTED_USES: tuple[tuple[str, str], ...] = (
    (
        "constant-time-compare",
        "import hmac\n"
        "\n"
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, presented: str) -> bool:\n"
        "    return hmac.compare_digest(secret.get_secret_value(), presented)\n",
    ),
    (
        "no-comparison",
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def render(secret: SecretStr) -> int:\n"
        "    return len(repr(secret))\n",
    ),
    (
        "unmasked-copy-in-constant-time-compare",
        "import hmac\n"
        "\n"
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, presented: str) -> bool:\n"
        "    raw = secret.get_secret_value()\n"
        "    return hmac.compare_digest(raw, presented)\n",
    ),
    (
        "relayed-copy-in-constant-time-compare",
        "import hmac\n"
        "\n"
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, presented: str) -> bool:\n"
        "    raw = secret.get_secret_value()\n"
        "    relayed = raw\n"
        "    return hmac.compare_digest(relayed, presented)\n",
    ),
    (
        "normalised-copy-in-constant-time-compare",
        "import hmac\n"
        "\n"
        "from pydantic import SecretStr\n"
        "\n"
        "\n"
        "def check(secret: SecretStr, presented: str) -> bool:\n"
        "    raw = secret.get_secret_value().strip()\n"
        "    return hmac.compare_digest(raw, presented)\n",
    ),
    (
        "a-plain-integer-comparison",
        "def attempt_is_done(attempt: int, ceiling: int) -> bool:\n    return attempt == ceiling\n",
    ),
)


class TestSignatureVector:
    """U1 — the signature is the HMAC of the exact bytes, pinned by a vector."""

    def test_the_signer_reproduces_the_pinned_vector(self) -> None:
        """A changed key, body or digest must fail with both hex values in the message."""
        produced = sign_body(SecretStr(API_CREDENTIAL), VECTOR_BODY)

        assert produced == VECTOR_SIGNATURE, (
            f"the signature vector moved: expected {VECTOR_SIGNATURE}, got {produced}"
        )

    def test_the_signature_carries_the_documented_wire_shape(self) -> None:
        """``sha256=`` then 64 lowercase hex is what the verifier's pattern accepts."""
        produced = sign_body(SecretStr(API_CREDENTIAL), VECTOR_BODY)

        assert re.fullmatch(SIGNATURE_PATTERN, produced), (
            f"the signature is not sha256=<64 lowercase hex>: {produced}"
        )

    def test_one_changed_byte_changes_the_signature(self) -> None:
        """A one-byte edit must move the digest, so the body cannot be tampered with."""
        produced = sign_body(SecretStr(API_CREDENTIAL), CHANGED_BODY)

        assert produced == CHANGED_SIGNATURE, (
            f"one changed body byte must change the signature: expected {CHANGED_SIGNATURE}, "
            f"got {produced} for {CHANGED_BODY!r}"
        )
        assert produced != VECTOR_SIGNATURE, (
            f"one changed body byte left the signature unchanged: {produced}"
        )

    @pytest.mark.parametrize(
        "credential",
        [API_CREDENTIAL, SecretStr(API_CREDENTIAL)],
        ids=["plain-string", "secret-str"],
    )
    def test_the_signer_accepts_a_plain_string_or_a_secret_str(
        self, credential: str | SecretStr
    ) -> None:
        """The seam is typed ``SecretStr``, but a pure signer must not care."""
        assert sign_body(credential, VECTOR_BODY) == VECTOR_SIGNATURE


class TestCanonicalBody:
    """U3 — one serialiser produces the documented bytes for signing and sending."""

    def test_compact_separators_and_model_order(self) -> None:
        """No space after ``:`` or ``,``, and the fields in the model's own order."""
        body = canonical_body(SelfieReportLiveness(passed=True, score=0.91))

        assert body == b'{"passed":true,"score":0.91}', f"the canonical form moved: {body!r}"

    def test_a_float_is_not_reformatted(self) -> None:
        """``0.1`` must stay ``0.1``: a rounded or widened spelling is a different byte."""
        body = canonical_body(SelfieReportLiveness(passed=True, score=0.1))

        assert b'"score":0.1' in body, f"the float was reformatted: {body!r}"
        assert b"0.10000000000000001" not in body, f"a float artefact reached the wire: {body!r}"

    @pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "infinity"])
    def test_a_non_finite_number_is_refused(self, value: float) -> None:
        """``NaN`` and ``Infinity`` are not JSON, so they must never reach the wire."""
        with pytest.raises(ValueError):
            canonical_body(SelfieReportLiveness(passed=True, score=value))

    def test_the_wire_names_are_camel_case(self) -> None:
        """The body the server parses carries the contract's spelling, not the model's."""
        body = canonical_body(build_heartbeat_request())

        assert b'"workerId"' in body, f"the wire name is missing: {body!r}"
        assert b'"worker_id"' not in body, f"a python name reached the wire: {body!r}"

    def test_a_non_ascii_message_round_trips(self) -> None:
        """The bytes are UTF-8 JSON: the server parses the text, the worker signs bytes."""
        body = canonical_body(
            ReportError(
                code=ErrorCode.corrupt_image,
                message=UNICODE_MESSAGE,
                retryable=False,
            )
        )

        assert body.decode("utf-8")
        assert json.loads(body)["message"] == UNICODE_MESSAGE


class TestHeaders:
    """U4 — exactly four headers, each with the documented value."""

    def test_the_header_set_is_exactly_the_four_documented_entries(self) -> None:
        """A fifth header is not the contract, and a missing one is an unauthenticated call."""
        headers = build_headers(
            secret=SecretStr(API_CREDENTIAL),
            body=VECTOR_BODY,
            timestamp=FIXED_TIMESTAMP,
        )

        assert headers == {
            "Authorization": f"Bearer {API_CREDENTIAL}",
            "X-Signature": VECTOR_SIGNATURE,
            "X-Timestamp": str(FIXED_TIMESTAMP),
            "Content-Type": "application/json; charset=utf-8",
        }

    def test_the_timestamp_is_epoch_seconds_as_a_decimal_string(self) -> None:
        r"""The verifier parses ``/^\d+$/`` and multiplies by 1000; anything else is stale."""
        headers = build_headers(
            secret=SecretStr(API_CREDENTIAL),
            body=VECTOR_BODY,
            timestamp=FIXED_TIMESTAMP,
        )

        assert re.fullmatch(r"\d+", headers["X-Timestamp"]), (
            f"X-Timestamp is not epoch seconds: {headers['X-Timestamp']!r}"
        )
        assert int(headers["X-Timestamp"]) == FIXED_TIMESTAMP

    def test_the_timestamp_is_not_part_of_the_signed_payload(self) -> None:
        """The shipped verifier recomputes the MAC over the body alone (§0.3)."""
        early = build_headers(
            secret=SecretStr(API_CREDENTIAL), body=VECTOR_BODY, timestamp=FIXED_TIMESTAMP
        )
        late = build_headers(
            secret=SecretStr(API_CREDENTIAL),
            body=VECTOR_BODY,
            timestamp=FIXED_TIMESTAMP + SIGNATURE_WINDOW_SECONDS * 4,
        )

        assert early["X-Signature"] == late["X-Signature"], (
            "the timestamp was folded into the MAC, so the control plane would answer "
            f"401 invalid_signature: {early['X-Signature']} vs {late['X-Signature']}"
        )


class TestReplayWindow:
    """U5 — the timestamp is the clock's instant, measured against a 300 s window."""

    def test_the_window_is_the_documented_three_hundred_seconds(self) -> None:
        """The worker and the server must agree on one number (contract §0.3)."""
        assert SIGNATURE_WINDOW_SECONDS == 300


def _modules(root: Path) -> tuple[tuple[str, Path], ...]:
    """Return every Python module under a directory, with its root-relative path.

    Args:
        root: The tree to walk.

    Returns:
        The ``(relpath, path)`` pairs, sorted, so a failure message is stable.

    """
    return tuple((path.relative_to(root).as_posix(), path) for path in sorted(root.rglob("*.py")))


def _is_secret_type(annotation: ast.expr | None, aliases: dict[str, str]) -> bool:
    """Return whether an annotation names ``SecretStr``.

    Args:
        annotation: The annotation to judge, if the node declares one.
        aliases: The module's import map.

    Returns:
        ``True`` for ``SecretStr``, ``pydantic.SecretStr`` and their aliases.

    """
    if annotation is None:
        return False
    resolved = canonical_name(annotation, aliases) or ""
    return resolved.rsplit(".", 1)[-1] == CREDENTIAL_TYPE


def _target_names(target: ast.expr) -> list[str]:
    """Return the names one assignment target binds.

    Args:
        target: An assignment target, e.g. ``self._credential``.

    Returns:
        The bare name of a ``Name`` target and the attribute name of an ``Attribute``.

    """
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Attribute):
        return [target.attr]
    return []


def _is_secret_construction(value: ast.expr, aliases: dict[str, str]) -> bool:
    """Return whether an expression constructs a ``SecretStr``.

    Args:
        value: The assigned expression.
        aliases: The module's import map.

    Returns:
        ``True`` for ``SecretStr(...)`` and its qualified spelling.

    """
    if not isinstance(value, ast.Call):
        return False
    resolved = canonical_name(value.func, aliases) or ""
    return resolved.rsplit(".", 1)[-1] == CREDENTIAL_TYPE


def _is_secret_read(value: ast.expr | None, holders: frozenset[str]) -> bool:
    """Return whether an expression yields a secret's unmasked value.

    ``SecretStr.get_secret_value()`` returns the plain string, so a name bound to
    that call holds the same secret its ``SecretStr`` does — the copy a rule that
    only inspects ``.get_secret_value() == ...`` misses. Two further spellings are
    the same copy: a name assigned from a name that already holds the plain value
    (``relayed = raw``), and the call wrapped in a further method call
    (``secret.get_secret_value().strip()``, the shape ``betterstack.py`` ships).

    Args:
        value: The assigned expression, if the statement assigns one.
        holders: The names and attributes already known to hold a secret.

    Returns:
        ``True`` for a ``get_secret_value()`` call, a call chain wrapped around
        one, or a name already bound to the plain value.

    """
    if isinstance(value, ast.Name):
        return value.id in holders
    node = value
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == VALUE_ACCESSOR:
            return True
        node = node.func.value
    return False


def _secret_holders(module: ast.Module, aliases: dict[str, str]) -> frozenset[str]:
    """Return every name or attribute in a module that holds a secret.

    A secret reaches a module as an annotated parameter, an annotated attribute,
    an assigned ``SecretStr(...)`` or a copy of the plain value read through
    ``get_secret_value()`` — directly, relayed through a plain name, or wrapped in
    a further method call. All of them are collected, because a comparison on any
    of them is the same defect. The copy rules read the holders collected so far,
    so the loop repeats until a pass adds nothing: that resolves a relay of any
    length without depending on the order ``ast.walk`` happens to visit.

    Args:
        module: The parsed module.
        aliases: The module's import map.

    Returns:
        The names and attribute names that hold a secret.

    """
    holders: set[str] = set()
    found = -1
    while len(holders) != found:
        found = len(holders)
        known = frozenset(holders)
        for node in ast.walk(module):
            if isinstance(node, ast.AnnAssign) and (
                _is_secret_type(node.annotation, aliases) or _is_secret_read(node.value, known)
            ):
                holders.update(_target_names(node.target))
            elif isinstance(node, ast.Assign) and (
                _is_secret_construction(node.value, aliases) or _is_secret_read(node.value, known)
            ):
                for target in node.targets:
                    holders.update(_target_names(target))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for argument in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                    if _is_secret_type(argument.annotation, aliases):
                        holders.add(argument.arg)
    return frozenset(holders)


def _holds_a_secret(expression: ast.expr, holders: frozenset[str]) -> bool:
    """Return whether an expression reads a held secret.

    Args:
        expression: One operand of a comparison.
        holders: The names and attributes that hold a secret.

    Returns:
        ``True`` for a ``get_secret_value()`` call and for a reference to a holder.

    """
    for node in ast.walk(expression):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == VALUE_ACCESSOR
        ):
            return True
        if isinstance(node, ast.Name) and node.id in holders:
            return True
        if isinstance(node, ast.Attribute) and node.attr in holders:
            return True
    return False


def secret_comparison_violations(root: Path) -> list[Violation]:
    """Report every equality comparison that reads a held secret.

    Args:
        root: The tree to scan.

    Returns:
        One violation per offending comparison, ordered by path and line.

    """
    violations: list[Violation] = []
    for relpath, path in _modules(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = import_aliases(module)
        holders = _secret_holders(module, aliases)
        for node in ast.walk(module):
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(operation, EQUALITY_OPERATORS) for operation in node.ops):
                continue
            operands: Sequence[ast.expr] = (node.left, *node.comparators)
            if not any(_holds_a_secret(operand, holders) for operand in operands):
                continue
            violations.append(Violation(relpath, node.lineno, "equality on a held secret"))
    return sorted(violations, key=lambda violation: (violation.relpath, violation.lineno))


def _write(directory: Path, name: str, source: str) -> None:
    """Write one probed module under ``directory``, creating its parents.

    Args:
        directory: The scanned root.
        name: The module's path relative to that root.
        source: The module source.

    """
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


class TestConstantTimeSecretComparison:
    """U7 — a secret is compared with ``hmac.compare_digest``, never with ``==``."""

    def test_the_shipped_tree_compares_no_secret_with_equality(self, repo_root: Path) -> None:
        """A new ``==`` on a credential in ``src/`` must fail this build.

        Args:
            repo_root: The checkout under test.

        """
        root = repo_root / "src"
        assert len(_modules(root)) >= MINIMUM_SOURCE_MODULES, (
            f"{root} holds too few modules to measure the rule"
        )

        violations = secret_comparison_violations(root)

        assert violations == [], (
            "a secret is compared with hmac.compare_digest, never with == or !=, got "
            f"{[(violation.relpath, violation.lineno) for violation in violations]}"
        )

    @pytest.mark.parametrize(
        ("shape", "source"),
        REPORTED_COMPARISONS,
        ids=[shape for shape, _ in REPORTED_COMPARISONS],
    )
    def test_an_equality_comparison_on_a_secret_is_reported(
        self, tmp_path: Path, shape: str, source: str
    ) -> None:
        """Every spelling an author writes must be caught.

        Args:
            tmp_path: The scanned root.
            shape: The probe's name, for the failure message.
            source: A module holding one equality comparison on a secret.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        violations = secret_comparison_violations(tmp_path)

        assert [violation.call for violation in violations] == ["equality on a held secret"], (
            f"{shape}: the guard must report the comparison once, got {violations!r}"
        )

    @pytest.mark.parametrize(
        ("shape", "source"),
        ACCEPTED_USES,
        ids=[shape for shape, _ in ACCEPTED_USES],
    )
    def test_a_constant_time_or_unrelated_comparison_is_accepted(
        self, tmp_path: Path, shape: str, source: str
    ) -> None:
        """The sanctioned route must stay legal, or the rule cannot be followed.

        Args:
            tmp_path: The scanned root.
            shape: The probe's name, for the failure message.
            source: A module that compares nothing in constant-time-forbidden form.

        """
        _write(tmp_path, SAMPLE_NAME, source)

        assert secret_comparison_violations(tmp_path) == [], (
            f"{shape}: the guard reported a legal use"
        )
