"""I4 and I5 (contract half) — the reset helpers and the fixtures that call them.

Contract: `docs/CONVENTIONS.md` §3 — "**Every test is isolated.** Fixtures create
their own tenant/event ids; no test depends on another's writes; the Redis and Mongo
fixtures truncate between tests in the integration suite."

``tests/integration/test_harness_isolation.py`` proves the isolation end to end, but
those rows skip when the compose stack is down and a skip is green. Everything that
decides *how* the queue and the store are emptied is therefore a pure rule in
``tests/fixtures/services.py``, pinned here where it always runs, in the same split
``truncate_all`` already uses:

- ``flush_queue(send)`` — one whole-database flush through the REST shim. A keyed
  delete cannot know which keys another test used, so the reset of a queue is a
  flush; either spelling the shim documents (``FLUSHDB``/``FLUSHALL``) satisfies it.
- ``truncate_buckets(store, buckets)`` — every object of every bucket deleted, with
  the continuation followed: ``list_objects_v2`` answers at most 1000 keys per page,
  so a reset that reads one page leaves the rest of the volume behind. A delete the
  store answers with a per-key ``Errors`` array inside an HTTP 200 is a *failed*
  reset, not an empty bucket: the response is the only place S3 and MinIO report it.
- the two call sites in ``tests/integration/conftest.py`` — a helper the fixtures
  import but never call closes nothing, and the behaviour pins are the ones a
  developer without docker never runs.

``tests/fixtures/services.py`` does not expose either helper yet: this module is the
specification the GREEN half is written against, so ``_helper`` reports the missing
symbol as a failed assertion naming the contract rather than as an import error that
would stop the rest of the module from running.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, cast, override

import pytest
from fixtures import services

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    #: The ``delete_objects`` request body boto3 accepts, one key per object.
    DeleteRequest = dict[str, list[dict[str, str]]]

pytestmark = pytest.mark.unit

#: The module that owns the compose-backed fixtures: the call site under test.
INTEGRATION_CONFTEST = "tests/integration/conftest.py"

#: The two resets the integration fixtures must call, one per service the harness
#: leaves state in (conventions §3).
RESET_HELPERS = ["flush_queue", "truncate_buckets"]

#: The REST shim's documented spelling of "empty this database". Both are one
#: command and both empty the whole keyspace the shim serves.
FLUSH_COMMANDS = frozenset({"FLUSHALL", "FLUSHDB"})


class _RecordingSender:
    """A REST command sender that records every command it is handed."""

    def __init__(self) -> None:
        """Start with no recorded command."""
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], /) -> object:
        """Record one command instead of sending it.

        Args:
            command: The Redis command the helper built.

        Returns:
            ``None``, the shape the shim's caller ignores.

        """
        self.commands.append(list(command))
        return None


class _FakeBucketStore:
    """A store double whose listing pages over a snapshot, as S3 does.

    A real listing is a cursor over the state at the first call, not over the live
    keyspace, so a reset that deletes while it pages and one that collects first
    both see every key. The snapshot is what keeps this double from punishing either
    order: with a live index the offsets shift under a delete and a correct helper
    would skip a key.
    """

    def __init__(self, objects: dict[str, list[str]], page_size: int = 1000) -> None:
        """Hold the keys of every bucket.

        Args:
            objects: The keys each bucket holds.
            page_size: The most keys one listing page answers, as ``list_objects_v2``
                caps it at 1000.

        """
        self.objects = objects
        self.page_size = page_size
        self.snapshots: dict[str, list[str]] = {}
        self.listings: list[tuple[str, str | None]] = []

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        """Return one page of the bucket's snapshot.

        The double takes the request by keyword name, as boto3's client does, so a
        helper written against the real client runs unchanged.

        Args:
            **kwargs: The request, holding ``Bucket`` and optionally the
                ``ContinuationToken`` the previous page returned.

        Returns:
            A ``list_objects_v2`` response, truncated while keys remain.

        """
        bucket = str(kwargs["Bucket"])
        token = kwargs.get("ContinuationToken")
        snapshot = self.snapshots.setdefault(bucket, list(self.objects[bucket]))
        self.listings.append((bucket, None if token is None else str(token)))

        offset = int(str(token)) if token is not None else 0
        page = snapshot[offset : offset + self.page_size]
        response: dict[str, object] = {
            "KeyCount": len(page),
            "Contents": [{"Key": key} for key in page],
        }

        if offset + self.page_size < len(snapshot):
            response["IsTruncated"] = True
            response["NextContinuationToken"] = str(offset + self.page_size)

        return response

    def delete_objects(self, **kwargs: object) -> object:
        """Remove the named keys from the live bucket.

        Args:
            **kwargs: The request, holding ``Bucket`` and the ``Delete`` body with one
                ``{"Key": ...}`` per object.

        Returns:
            An empty response body, as boto3 returns for a delete request.

        """
        bucket = str(kwargs["Bucket"])
        request = cast("DeleteRequest", kwargs["Delete"])
        removed = {entry["Key"] for entry in request["Objects"]}

        self.objects[bucket] = [key for key in self.objects[bucket] if key not in removed]

        return {}


class _FailingDeleteStore(_FakeBucketStore):
    """A store whose per-key delete failed inside an HTTP 200 response.

    S3 and MinIO answer 200 for the request as a whole and report each key they
    could not delete in an ``Errors`` array, so a client that only reacts to a
    raised exception reads a partially emptied bucket as clean.
    """

    @override
    def delete_objects(self, **kwargs: object) -> dict[str, object]:
        """Report every requested key as failed, as a store with an outage does.

        Args:
            **kwargs: The request, holding ``Bucket`` and the ``Delete`` body with one
                ``{"Key": ...}`` per object.

        Returns:
            The 200 body of a delete that removed nothing.

        """
        request = cast("DeleteRequest", kwargs["Delete"])

        return {
            "Errors": [
                {"Key": entry["Key"], "Code": "InternalError"} for entry in request["Objects"]
            ]
        }


def _helper(name: str) -> Callable[..., object]:
    """Return one reset helper the fixtures module must expose.

    Args:
        name: The helper's name in ``fixtures.services``.

    Returns:
        The callable, so the row can drive it with a double.

    """
    helper = getattr(services, name, None)

    assert helper is not None, (
        f"fixtures.services must expose {name}(...): the integration fixtures reset the "
        "queue and the object store between tests with it (conventions §3), and until it "
        "exists every run leaves another key in Redis and another object in the compose "
        "volume"
    )

    return cast("Callable[..., object]", helper)


def _reset_failure(call: Callable[[], object]) -> RuntimeError | None:
    """Run one reset and return the ``RuntimeError`` it raised, if any.

    Args:
        call: The reset invocation under test.

    Returns:
        The raised exception, or ``None`` when the call returned instead of failing.

    """
    try:
        call()
    except RuntimeError as error:
        return error

    return None


def _integration_conftest(repo_root: Path) -> str:
    """Read the compose-backed fixtures' ``conftest.py``.

    Args:
        repo_root: The checkout under test.

    Returns:
        The source text of ``tests/integration/conftest.py``.

    """
    path = repo_root / INTEGRATION_CONFTEST

    assert path.is_file(), (
        f"the compose-backed service fixtures must live in {INTEGRATION_CONFTEST} "
        f"(conventions §3), and that module does not exist: {path}"
    )

    return path.read_text(encoding="utf-8")


def _calls(node: ast.expr, name: str) -> bool:
    """Whether a call's ``func`` names ``name``, imported bare or reached through a module.

    Args:
        node: The ``func`` expression of a call.
        name: The symbol to look for.

    Returns:
        True for ``name(...)`` and for ``services.name(...)``.

    """
    if isinstance(node, ast.Name):
        return node.id == name

    if isinstance(node, ast.Attribute):
        return node.attr == name

    return False


class TestQueueFlushHelper:
    """I4 — the queue reset is one whole-database flush, not a keyed delete."""

    def test_the_helper_flushes_the_shim_database(self) -> None:
        """The queue is emptied without knowing which keys another test wrote."""
        sender = _RecordingSender()

        _helper("flush_queue")(sender)

        assert len(sender.commands) == 1, (
            "flush_queue must send exactly one REST command, so the queue is empty before "
            f"the next test starts; it sent {sender.commands}"
        )

        command = sender.commands[0]

        assert command, f"flush_queue sent an empty command: {sender.commands}"
        assert command[0].upper() in FLUSH_COMMANDS, (
            "the queue reset must empty the shim's database with FLUSHDB or FLUSHALL: a "
            "keyed delete cannot know the keys another test used, and the key the probe "
            f"left behind would survive; got {command}"
        )


class TestStorageResetHelper:
    """I5 — both buckets are emptied, including a listing that pages."""

    def test_every_bucket_is_emptied(self) -> None:
        """No object of either bucket may survive the reset."""
        store = _FakeBucketStore({"originals": ["a.bin", "b.bin"], "thumbnails": ["c.bin"]})

        emptied = _helper("truncate_buckets")(store, ("originals", "thumbnails"))

        assert store.objects == {"originals": [], "thumbnails": []}, (
            "truncate_buckets must leave every bucket with no object: an object left behind "
            f"is the accumulation the compose volume showed, still held {store.objects}"
        )
        assert emptied == ["originals", "thumbnails"], (
            f"truncate_buckets must report the buckets it emptied, got {emptied!r}"
        )

    def test_a_paged_listing_is_followed_to_the_end(self) -> None:
        """A 1000-key page is not the whole bucket, so the continuation must be read."""
        store = _FakeBucketStore(
            {"originals": ["a.bin", "b.bin", "c.bin"], "thumbnails": []}, page_size=2
        )

        _helper("truncate_buckets")(store, ("originals", "thumbnails"))

        assert store.objects["originals"] == [], (
            "the reset must follow NextContinuationToken: list_objects_v2 answers at most "
            "1000 keys per page, so a reset that reads one page leaves the rest of the "
            f"volume behind, still held {store.objects['originals']}"
        )

    def test_a_per_key_delete_error_fails_the_reset(self) -> None:
        """A 200 response carrying ``Errors`` is a failed reset, not a clean bucket.

        S3 and MinIO do not raise for a delete they could not apply: they answer
        the request as a whole with 200 and name each failed key in ``Errors``. A
        helper that discards the response reports the bucket as emptied while the
        object is still there, which is the accumulation the reset exists to stop.
        """
        store = _FailingDeleteStore({"originals": ["a.bin"], "thumbnails": []})

        failure = _reset_failure(lambda: _helper("truncate_buckets")(store, ("originals",)))

        assert failure is not None, (
            "a per-key Errors array inside a 200 is a failed delete, so truncate_buckets must "
            "raise RuntimeError (or a subclass) naming the bucket or the failed key instead of "
            "reporting the bucket as emptied; it returned, and the bucket still holds "
            f"{store.objects['originals']}"
        )

        message = str(failure)

        assert "originals" in message or "a.bin" in message, (
            "the failure must name the bucket or the key it could not delete, or the next "
            "reader cannot tell which residue broke the isolation promise; got "
            f"{message!r}"
        )


class TestResetCallSites:
    """I4 and I5 — the integration fixtures call the resets, not only import them.

    The behaviour pins in ``tests/integration/test_harness_isolation.py`` own the
    wiring when the compose stack is up; these rows run without it, where a skip would
    otherwise report a harness that never resets as green.
    """

    @pytest.mark.parametrize("helper", RESET_HELPERS, ids=RESET_HELPERS)
    def test_the_integration_conftest_calls_the_reset(self, repo_root: Path, helper: str) -> None:
        """The module must call the helper, not merely name it in an import.

        Args:
            repo_root: The checkout under test.
            helper: The reset the fixtures must apply.

        """
        module = ast.parse(_integration_conftest(repo_root))

        calls = [
            node
            for node in ast.walk(module)
            if isinstance(node, ast.Call) and _calls(node.func, helper)
        ]

        assert calls, (
            f"{INTEGRATION_CONFTEST} must call {helper}(...) (conventions §3): Redis and the "
            "object store keep every key and object a test writes, so a helper that is only "
            "imported leaves the compose volume accumulating on every run"
        )
