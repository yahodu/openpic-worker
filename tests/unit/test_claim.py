"""U1 to U4, U8, U10 and U11 — one atomic claim, and the silence of its losers.

Contract: `docs/API Contract.md` §10.3.1 — the claim filter, the claim update and
"``if doc is None: return  # someone else holds a live lease — skip silently, not
an error``" — §10.4 ("the message is a pointer") and `docs/CONVENTIONS.md` §1.2
(the closed write surface: ``processing.{status, leaseExpiresAt, workerId,
startedAt, attempts}`` only), §6.2 (level policy), §6.3 (the field dictionary),
§6.4 (event names), §9 ("a cross-tenant document is skipped as if absent ... and
logged without the other tenant's id") and §7 (``leaseMinutes`` comes from the
configuration channel, never from a literal and never from ``Settings``).

The module under test is ``openpic_worker.pipeline.claim``, and the contract it
pins is:

- ``claim_item(repository, envelope, *, config, worker_id, logger)`` returns the
  document the claim itself read — never anything the envelope carried — or
  ``None`` when another worker holds a live lease;
- the filter is the documented predicate: this id, this event, a
  ``processing.status`` of ``queued`` or ``processing``, and a lease that is
  absent or **strictly earlier** than the claim instant;
- the update sets ``processing.status``, ``processing.leaseExpiresAt``,
  ``processing.workerId`` and ``processing.startedAt`` and increments
  ``processing.attempts`` by one, and writes nothing else;
- the lease instant is the repository handle's injected clock plus
  ``config.lease_minutes``, in UTC, so a fixed clock yields a deterministic
  instant;
- a skipped claim is silent: no exception, no report, no line above ``debug``,
  and specifically not a ``warn`` — one ``debug pipeline.item.skipped`` names the
  item and the reason ``live_lease``;
- a stored ``tenantId`` or ``eventId`` that disagrees with the envelope is excluded
  by the same predicate, so the claim answers the same silent skip a live lease
  produces: one atomic call, no second read, and no line that names the other
  tenant (``security.tenant_mismatch`` is the *read* path's line, pinned by
  ``test_repository_isolation.py``; the claim never observes the document);
- ``attempts`` is incremented by the claim itself, so a twice-claimed message
  counts twice;
- one implementation serves both arms, differing only by the collection it reads,
  and a second copy of the predicate is a build failure;
- a ``match_incremental`` envelope leases nothing: a profile row is never leased
  (conventions §1.2, question Q2a).

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import ast
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
from bson import ObjectId
from factories import build_queue_envelope
from factories.mongo import build_processing
from fixtures.claim_builders import (
    INSTANT,
    LEASE_MINUTES,
    OTHER_EVENT_ID,
    OTHER_SPACE_KEY,
    OTHER_TENANT_ID,
    OTHER_WORKER_ID,
    SPACE_KEY,
    WORKER_ID,
    ClaimEnvironment,
    claim_environment,
    collection_for,
    item_id_for,
    seed_document,
)
from fixtures.log_records import logged_text, records_for
from openpic_worker.contracts.envelope import QueueKind, queue_key_for
from openpic_worker.contracts.work_items import EventImageDoc, ProcessingStatus, SelfieDoc
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.claim import claim_item
from openpic_worker.repositories.base import tenant_repo
from openpic_worker.repositories.event_images import EventImagesRepository

if TYPE_CHECKING:
    from pathlib import Path

    from fakes.mongo import RecordedCall
    from openpic_worker.contracts.envelope import QueueEnvelope

pytestmark = pytest.mark.unit

#: The window the fixture's live configuration carries, as a timedelta.
LEASE_WINDOW = timedelta(minutes=LEASE_MINUTES)

#: The dict keys a claim predicate is built from. No other write carries both, so
#: a function that does is a claim, and a second one is the duplicate this guard
#: exists for (conventions §1.2, contract §10.3.1).
_CLAIM_PREDICATE_KEYS = frozenset({"processing.leaseExpiresAt", "processing.attempts"})

#: The one module allowed to build the claim predicate: the repository seam, where
#: the identifier conversion the driver needs already lives. The pipeline module
#: reaches it through the repository instead of rebuilding it, because
#: ``pipeline/`` may not import the driver at all (conventions §9).
CLAIM_PREDICATE_OWNER = "repositories/base.py"

#: The update operators a claim may carry, and nothing else (conventions §1.2).
CLAIM_OPERATORS = frozenset({"$set", "$inc"})


@pytest.fixture
def environment() -> ClaimEnvironment:
    """Return one event-image item, queued and unleased.

    Returns:
        The item a claim spec drives.

    """
    return claim_environment()


async def claim(environment: ClaimEnvironment) -> EventImageDoc | SelfieDoc | None:
    """Run the one claim entry point for the environment's envelope.

    Args:
        environment: The item to claim.

    Returns:
        The claimed document, or ``None`` when the claim was skipped.

    """
    return await claim_item(
        environment.repository,
        environment.envelope,
        config=environment.config,
        worker_id=WORKER_ID,
        logger=environment.logger,
    )


def _claim_call(environment: ClaimEnvironment) -> RecordedCall:
    """Return the one driver call a claim makes.

    Args:
        environment: The item under test.

    Returns:
        The recorded find-and-update call.

    """
    recorded = list(environment.database.calls())
    assert len(recorded) == 1, (
        "one claim is one atomic call, got "
        f"{[(call.collection, call.operation) for call in recorded]}"
    )
    return recorded[0]


def _claim_update(environment: ClaimEnvironment) -> dict[str, object]:
    """Return the update document the claim built.

    Args:
        environment: The item under test.

    Returns:
        The recorded update mapping, refused when the call carried none.

    """
    update = _claim_call(environment).update
    assert update is not None, "the claim's find-and-update must carry an update document"
    return dict(update)


class TestTheClaimPredicate:
    """U1 — the filter is the documented predicate, and nothing broader."""

    async def test_the_filter_is_the_documented_predicate(
        self, environment: ClaimEnvironment
    ) -> None:
        """The predicate is this id, this event, a claimable status and a dead lease.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        await claim(environment)

        criteria = dict(_claim_call(environment).filter)
        assert criteria["tenantId"] == environment.envelope.tenant_id, (
            f"the claim filter must carry the tenant id structurally, got {criteria!r}"
        )
        assert criteria["_id"] == ObjectId(environment.envelope.id), (
            f"the claim must be scoped to the message's item id, got {criteria['_id']!r}"
        )
        assert criteria["eventId"] == ObjectId(environment.envelope.event_id), (
            f"the claim must be scoped to the envelope's event, got {criteria['eventId']!r}"
        )
        assert criteria["processing.status"] == {"$in": ["queued", "processing"]}, (
            "a claim may only take a queued or a processing row, got "
            f"{criteria['processing.status']!r}"
        )
        disjunction = criteria["$or"]
        assert isinstance(disjunction, list) and len(disjunction) == 2, (
            f"the lease half of the predicate is exactly two alternatives, got {disjunction!r}"
        )
        assert {"processing.leaseExpiresAt": None} in disjunction, (
            f"a never-leased row must be claimable, got {disjunction!r}"
        )
        assert {"processing.leaseExpiresAt": {"$lt": INSTANT}} in disjunction, (
            "an expired lease is claimable and a live one is not, so the bound is strictly "
            f"earlier than the claim instant; got {disjunction!r}"
        )
        assert "processing.attempts" not in criteria, (
            "the attempt ceiling belongs to the sweep (schema §18.2 step 3), not to the "
            f"claim predicate; got {criteria!r}"
        )

    async def test_the_update_sets_the_lease_and_increments_attempts(
        self, environment: ClaimEnvironment
    ) -> None:
        """The claim writes the documented fields and nothing else.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        await claim(environment)

        update = _claim_update(environment)
        assert set(update) == CLAIM_OPERATORS, (
            f"a claim sets and increments, nothing else; got the operators {sorted(update)}"
        )
        assert update["$set"] == {
            "processing.status": "processing",
            "processing.leaseExpiresAt": INSTANT + LEASE_WINDOW,
            "processing.workerId": WORKER_ID,
            "processing.startedAt": INSTANT,
        }, f"the claim must set the documented four fields, got {update['$set']!r}"
        assert update["$inc"] == {"processing.attempts": 1}, (
            f"the claim increments the attempt count by exactly one, got {update['$inc']!r}"
        )

    async def test_the_claim_answers_the_document_after_the_update(
        self, environment: ClaimEnvironment
    ) -> None:
        """The returned document is the claimed row, not the row it replaced.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        claimed = await claim(environment)

        assert isinstance(claimed, EventImageDoc), (
            f"a claimed event image validates into its read model, got {claimed!r}"
        )
        assert claimed.id == environment.envelope.id
        assert claimed.processing.status is ProcessingStatus.processing
        assert claimed.processing.worker_id == WORKER_ID
        assert claimed.processing.attempts == 1
        assert claimed.processing.lease_expires_at == INSTANT + LEASE_WINDOW
        assert claimed.processing.started_at == INSTANT

    async def test_a_lease_that_expires_exactly_now_still_holds(
        self, environment: ClaimEnvironment
    ) -> None:
        """The bound is strictly earlier, so an expiry at the instant is live.

        Contract §10.3.1 spells ``$lt``: a lease that expires *at* the claim
        instant has not expired yet, and a ``$lte`` bound would let two workers
        claim one row in the instant it turns over.

        Args:
            environment: The item under test.

        """
        seed_document(
            environment,
            processing=build_processing(
                status="processing",
                attempts=1,
                workerId=OTHER_WORKER_ID,
                startedAt=INSTANT - LEASE_WINDOW,
                leaseExpiresAt=INSTANT,
            ),
        )

        claimed = await claim(environment)

        assert claimed is None, (
            "a lease that expires at the claim instant has not expired, so the predicate "
            "bound is $lt and never $lte; this row was claimed anyway"
        )


class TestTheLeaseInstant:
    """U8 and U10 — the window comes from the channel, the instant from the clock."""

    async def test_the_claimed_expiry_is_the_injected_instant(
        self, environment: ClaimEnvironment
    ) -> None:
        """A fixed clock yields a deterministic, aware UTC expiry.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        claimed = await claim(environment)

        assert claimed is not None
        expiry = claimed.processing.lease_expires_at
        assert expiry is not None, "a claim must leave a lease expiry on the row"
        assert expiry == INSTANT + LEASE_WINDOW, (
            f"the expiry is the injected instant plus the configured window, got {expiry!r}"
        )
        assert expiry.utcoffset() == timedelta(0), (
            f"a lease instant is aware UTC, got the offset {expiry.utcoffset()!r}"
        )

    @pytest.mark.parametrize("lease_minutes", [3, LEASE_MINUTES, 20])
    async def test_the_lease_window_comes_from_the_live_configuration(
        self, lease_minutes: int
    ) -> None:
        """Two channel values yield two windows, so neither is a literal.

        Args:
            lease_minutes: The window the live configuration carries.

        """
        environment = claim_environment(lease_minutes=lease_minutes)
        seed_document(environment)

        await claim(environment)

        set_fields = _claim_update(environment)["$set"]
        assert isinstance(set_fields, dict)
        assert set_fields["processing.leaseExpiresAt"] == INSTANT + timedelta(
            minutes=lease_minutes
        ), (
            "the lease window is the configuration channel's leaseMinutes, not a literal; got "
            f"{set_fields['processing.leaseExpiresAt']!r} for {lease_minutes} minutes"
        )


class TestASkippedClaimIsSilent:
    """U2 — a loser is silent: no raise, no report, nothing above ``debug``."""

    async def test_a_live_lease_is_a_silent_skip(self, environment: ClaimEnvironment) -> None:
        """A row another worker still holds is skipped, at ``debug`` only.

        The row is real and fails the predicate on the lease alone, so the silence
        is measured against the case the card exists for — a second worker meeting
        a live lease — and not against an empty collection.

        Args:
            environment: The item under test.

        """
        seed_document(
            environment,
            processing=build_processing(
                status="processing",
                attempts=1,
                workerId=OTHER_WORKER_ID,
                startedAt=INSTANT - LEASE_WINDOW,
                leaseExpiresAt=INSTANT + LEASE_WINDOW,
            ),
        )

        claimed = await claim(environment)

        assert claimed is None, "a live lease must answer None, never raise"
        assert all(record.level == "debug" for record in environment.sink.records), (
            "a skipped claim is never a warn and never an info, got "
            f"{[record.level for record in environment.sink.records]}"
        )
        assert not records_for(environment.sink, "pipeline.item.claimed"), (
            "a skip must not claim, so it must not emit the claimed line"
        )
        skipped = records_for(environment.sink, "pipeline.item.skipped")
        assert len(skipped) == 1, f"a skip is one debug line, got {len(skipped)}"
        record = skipped[0]
        assert record.item_id == environment.envelope.id
        assert record.kind == "event_image"
        assert record.model_extra is not None
        assert record.model_extra.get("reason") == "live_lease", (
            f"the skip reason is live_lease, got {record.model_extra.get('reason')!r}"
        )
        assert set(record.model_dump(exclude_none=True)) == {
            "ts",
            "level",
            "event",
            "traceId",
            "workerId",
            "tenantId",
            "eventId",
            "kind",
            "itemId",
            "reason",
        }, f"the skip line carries the id and the reason only, got {record.model_dump()}"

    async def test_an_absent_row_is_the_same_silent_skip(
        self, environment: ClaimEnvironment
    ) -> None:
        """A row that is not there at all is indistinguishable from a live lease.

        Args:
            environment: The item under test.

        """
        claimed = await claim(environment)

        assert claimed is None, "an absent row must answer None, never raise"
        assert len(environment.sink.records) == 1, (
            f"an absent row is one debug line, got {environment.sink.records!r}"
        )
        assert environment.sink.records[0].level == "debug"

    async def test_a_skipped_claim_never_increments_an_attempt(
        self, environment: ClaimEnvironment
    ) -> None:
        """A skip is one conditional update and no second write.

        Args:
            environment: The item under test.

        """
        await claim(environment)

        operations = [call.operation for call in environment.database.calls()]
        assert operations == ["find_one_and_update"], (
            f"a skipped claim must not write anything, got the operations {operations}"
        )


class TestTheClaimReadsTheDocument:
    """U3 — the message is a pointer: the document is re-read and judged."""

    async def test_the_message_attempt_is_not_what_the_claim_counts(self) -> None:
        """The stored attempt count wins over the one the broker stamped."""
        environment = claim_environment(attempt=7)
        seed_document(environment)

        claimed = await claim(environment)

        assert claimed is not None
        assert claimed.processing.attempts == 1, (
            "the attempt count comes from the stored row plus this claim, never from the "
            f"envelope's 7; got {claimed.processing.attempts}"
        )
        claimed_lines = records_for(environment.sink, "pipeline.item.claimed")
        assert len(claimed_lines) == 1
        assert claimed_lines[0].attempt == 1, (
            "the claimed line reports processing.attempts, not the envelope's attempt; got "
            f"{claimed_lines[0].attempt!r}"
        )

    async def test_the_stored_space_key_wins_over_the_envelope(self) -> None:
        """A selfie's space key is the stored one, so a stale message cannot pick it."""
        environment = claim_environment(kind=QueueKind.selfie)
        seed_document(environment, spaceKey=OTHER_SPACE_KEY)

        claimed = await claim(environment)

        assert isinstance(claimed, SelfieDoc), f"a claimed selfie validates, got {claimed!r}"
        assert claimed.space_key == OTHER_SPACE_KEY, (
            "every field the pipeline needs comes from the claimed document, so the stored "
            f"space key wins over the envelope's; got {claimed.space_key!r}"
        )

    async def test_a_row_of_another_tenant_is_excluded_by_the_predicate(
        self, environment: ClaimEnvironment
    ) -> None:
        """The stored tenant is a filter term, so a foreign row behaves as absent.

        The claim never sees the document: the handle's ``tenantId`` criterion
        excludes it inside the one atomic call. The refusal is therefore the
        predicate — the same silent skip a live lease produces — and never a second
        read that would open the race the claim exists to close. The read path's
        ``security.tenant_mismatch`` warn is pinned by
        ``tests/unit/test_repository_isolation.py``; a claim cannot reach it.

        Args:
            environment: The item under test.

        """
        seed_document(environment, tenantId=OTHER_TENANT_ID)

        claimed = await claim(environment)

        assert claimed is None, "a document of another tenant must be refused as absent"
        call = _claim_call(environment)
        assert call.filter["tenantId"] == environment.envelope.tenant_id, (
            "the exclusion is the filter's, so the tenant is part of the one atomic "
            f"predicate; got {dict(call.filter)!r}"
        )
        assert not records_for(environment.sink, "pipeline.item.claimed")
        skipped = records_for(environment.sink, "pipeline.item.skipped")
        assert len(skipped) == 1, (
            "a refused document is the same one debug skip a live lease produces, got "
            f"{[record.event for record in environment.sink.records]}"
        )
        assert skipped[0].level == "debug", (
            "the claim never observed the row, so it must not warn about it; a warn here "
            "would need a second read the atomic claim may not make"
        )
        assert not records_for(environment.sink, "security.tenant_mismatch"), (
            "the mismatch warn belongs to the read path; the claim's answer is 'absent'"
        )
        assert OTHER_TENANT_ID not in logged_text(environment.sink), (
            "the line must never name the other tenant, so a log cannot enumerate tenants"
        )

    async def test_a_row_of_another_event_is_excluded_by_the_predicate(
        self, environment: ClaimEnvironment
    ) -> None:
        """The stored event id is a filter term too, refused exactly like a tenant.

        Args:
            environment: The item under test.

        """
        seed_document(environment, eventId=ObjectId(OTHER_EVENT_ID))

        claimed = await claim(environment)

        assert claimed is None, "a document of another event must be refused as absent"
        call = _claim_call(environment)
        assert call.filter["eventId"] == ObjectId(environment.envelope.event_id)
        skipped = records_for(environment.sink, "pipeline.item.skipped")
        assert len(skipped) == 1, (
            "a refused document is one debug skip, got "
            f"{[record.event for record in environment.sink.records]}"
        )
        assert skipped[0].level == "debug"
        assert OTHER_EVENT_ID not in logged_text(environment.sink), (
            "the line names the item, never the other document's scope"
        )


class TestTheClaimCountsItsOwnAttempts:
    """U4 — the claim increments, so a twice-claimed message counts twice."""

    async def test_a_second_claim_counts_a_second_attempt(
        self, environment: ClaimEnvironment
    ) -> None:
        """Two claims of one row report attempt one, then attempt two.

        Args:
            environment: The item under test.

        """
        seed_document(environment)
        first = await claim(environment)
        assert first is not None
        assert first.processing.attempts == 1

        seed_document(
            environment,
            processing=build_processing(
                status="processing",
                attempts=1,
                workerId=WORKER_ID,
                startedAt=INSTANT,
                leaseExpiresAt=INSTANT - timedelta(minutes=1),
            ),
        )

        second = await claim(environment)

        assert second is not None
        assert second.processing.attempts == 2, (
            f"the second claim increments the stored count again, got {second.processing.attempts}"
        )


class TestTheClaimLine:
    """U1 (observability) — one info line per won claim, and nothing extra."""

    async def test_a_won_claim_is_one_info_line(self, environment: ClaimEnvironment) -> None:
        """The claimed line carries the trace, the ids, the attempt and the queue.

        Args:
            environment: The item under test.

        """
        seed_document(environment)

        await claim(environment)

        assert len(environment.sink.records) == 1, (
            "a won claim is exactly one line, got "
            f"{[record.event for record in environment.sink.records]}"
        )
        record = environment.sink.records[0]
        assert record.level == "info"
        assert record.event == "pipeline.item.claimed"
        assert set(record.model_dump(exclude_none=True)) == {
            "ts",
            "level",
            "event",
            "traceId",
            "workerId",
            "tenantId",
            "eventId",
            "kind",
            "itemId",
            "attempt",
            "queueKey",
        }, f"the claimed line carries the documented fields only, got {record.model_dump()}"
        assert record.item_id == environment.envelope.id
        assert record.kind == "event_image"
        assert record.attempt == 1
        assert record.queue_key == queue_key_for(environment.envelope.priority)


class TestOneImplementationForBothArms:
    """U11 — one claim, two collections, and no second predicate in the tree."""

    @pytest.mark.parametrize(
        "kind", [QueueKind.event_image, QueueKind.selfie], ids=["event_image", "selfie"]
    )
    async def test_both_kinds_claim_through_one_predicate(self, kind: QueueKind) -> None:
        """Both arms build the same filter and update; only the collection differs.

        Args:
            kind: The work kind the envelope names.

        """
        environment = claim_environment(kind=kind)
        seed_document(environment)

        claimed = await claim(environment)

        expected_model = EventImageDoc if kind is QueueKind.event_image else SelfieDoc
        assert isinstance(claimed, expected_model), (
            f"a claimed {kind} validates into {expected_model.__name__}, got {claimed!r}"
        )
        call = _claim_call(environment)
        assert call.collection == collection_for(kind), (
            f"the claim of a {kind} reads {collection_for(kind)}, got {call.collection!r}"
        )
        assert set(call.filter) == {
            "tenantId",
            "_id",
            "eventId",
            "processing.status",
            "$or",
        }, f"both arms use the documented filter, got {dict(call.filter)!r}"
        assert dict(call.update or {}) == {
            "$set": {
                "processing.status": "processing",
                "processing.leaseExpiresAt": INSTANT + LEASE_WINDOW,
                "processing.workerId": WORKER_ID,
                "processing.startedAt": INSTANT,
            },
            "$inc": {"processing.attempts": 1},
        }, f"both arms use the same update, got {call.update!r}"

    async def test_a_match_incremental_envelope_leases_nothing(self) -> None:
        """An incremental re-run names a profile, and a profile is never leased."""
        environment = claim_environment(kind=QueueKind.match_incremental)

        claimed = await claim(environment)

        assert claimed is None, "an incremental re-run has no work-item row to lease"
        assert environment.database.calls() == [], (
            "no collection is touched for an envelope with nothing to lease, got "
            f"{[(call.collection, call.operation) for call in environment.database.calls()]}"
        )

    def test_the_claim_predicate_is_written_once(self, repo_root: Path) -> None:
        """A second copy of the predicate is a build failure, not a review comment.

        Args:
            repo_root: The checkout under test.

        """
        owners = _claim_predicate_owners(repo_root / "src" / "openpic_worker")

        assert sum(len(functions) for functions in owners.values()) == 1, (
            "the claim predicate must be built in exactly one function, so the two arms "
            f"cannot drift; got {owners}"
        )
        assert list(owners) == [CLAIM_PREDICATE_OWNER], (
            "the predicate belongs to the repository seam, where the driver's identifier "
            f"conversion already lives; got {list(owners)}"
        )


def _dict_key_strings(function: ast.AST) -> set[str]:
    """Return every string used as a dict key inside one function.

    Args:
        function: The function node to walk.

    Returns:
        The string keys the function's dict literals spell, so a docstring that
        mentions a field is not mistaken for code that writes it.

    """
    keys: set[str] = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Dict):
            continue
        for key in node.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
    return keys


def _claim_predicate_owners(root: Path) -> dict[str, tuple[str, ...]]:
    """Return the functions that build a claim predicate, by module path.

    Args:
        root: The package to walk.

    Returns:
        One entry per module that holds such a function, with the function names.

    """
    owners: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        module = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(module):
            if not isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef):
                continue
            if _dict_key_strings(node) >= _CLAIM_PREDICATE_KEYS:
                owners.setdefault(path.relative_to(root).as_posix(), []).append(node.name)
    return {name: tuple(functions) for name, functions in owners.items()}


#: The scope the envelope under test names. Every value differs from the one the
#: fixture hard-codes, so a line that copies the caller's context cannot pass.
SCOPED_TENANT_ID = "64b7f0c2a1d3e4f5a6b7c8dd"
SCOPED_EVENT_ID = "64b7f0c2a1d3e4f5a6b7c8de"
SCOPED_TRACE_ID = "trace-from-the-envelope"

#: The boot context: a process logger carries the two process fields and no item
#: scope at all (ADR-0029).
BOOT_TRACE_ID = "trace-at-boot"


def _scoped_claim(
    environment: ClaimEnvironment,
) -> tuple[QueueEnvelope, Logger, EventImagesRepository]:
    """Build the boot logger, the scoped envelope and the scoped repository.

    Args:
        environment: The item under test, whose fake database is shared.

    Returns:
        The envelope the claim is driven with, the boot-shaped process logger and
        the repository that envelope's kind reads.

    """
    logger = Logger(
        environment.sink,
        "debug",
        {"traceId": BOOT_TRACE_ID, "workerId": WORKER_ID},
    )
    handle = tenant_repo(
        SCOPED_TENANT_ID,
        environment.database,
        clock=environment.clock,
        logger=logger,
    )
    envelope = build_queue_envelope(
        kind=QueueKind.event_image,
        id=item_id_for(QueueKind.event_image),
        tenant_id=SCOPED_TENANT_ID,
        event_id=SCOPED_EVENT_ID,
        space_key=SPACE_KEY,
        trace_id=SCOPED_TRACE_ID,
        attempt=0,
    )
    return envelope, logger, EventImagesRepository(handle)


def _seed_scoped(environment: ClaimEnvironment, **overrides: object) -> None:
    """Seed the one row under the scoped tenant and event.

    Args:
        environment: The item under test.
        **overrides: Fields to replace, as the driver stores them.

    """
    seed_document(
        environment,
        tenantId=SCOPED_TENANT_ID,
        eventId=ObjectId(SCOPED_EVENT_ID),
        **overrides,
    )


class TestTheClaimLinesNameTheEnvelope:
    """P2 (ADR-0029) — both claim lines name the envelope under a boot logger.

    The composition root hands the claim the process logger, and the process
    logger carries no item scope, so a lost claim must still be a quiet ``debug``
    skip and a won claim must still be one ``info`` line that names its envelope.
    """

    async def test_a_lost_claim_names_the_envelope_at_debug(
        self, environment: ClaimEnvironment
    ) -> None:
        """A live lease is a silent skip, and its one line names the envelope.

        Args:
            environment: The item under test.

        """
        _seed_scoped(
            environment,
            processing=build_processing(
                status="processing",
                attempts=1,
                workerId=OTHER_WORKER_ID,
                startedAt=INSTANT - LEASE_WINDOW,
                leaseExpiresAt=INSTANT + LEASE_WINDOW,
            ),
        )
        envelope, logger, repository = _scoped_claim(environment)

        claimed = await claim_item(
            repository,
            envelope,
            config=environment.config,
            worker_id=WORKER_ID,
            logger=logger,
        )

        assert claimed is None, "a live lease must answer None, never raise"
        assert len(environment.sink.records) == 1, (
            "a lost claim is one line and no second read, got "
            f"{[record.event for record in environment.sink.records]}"
        )
        line = environment.sink.records[0]
        assert line.level == "debug", (
            f"a lost claim is a scheduler decision, not a warn; got {line.level!r}"
        )
        assert line.event == "pipeline.item.skipped"
        assert line.kind == "event_image"
        assert line.item_id == envelope.id
        assert (line.model_extra or {}).get("reason") == "live_lease"
        assert line.tenant_id == envelope.tenant_id, (
            "the line names the envelope's tenant; got "
            f"{line.tenant_id!r} for {envelope.tenant_id!r}"
        )
        assert line.event_id == envelope.event_id, (
            f"the line names the envelope's event; got {line.event_id!r} for {envelope.event_id!r}"
        )
        assert line.trace_id == envelope.trace_id, (
            "the line names the envelope's trace, not the process logger's; got "
            f"{line.trace_id!r} for {envelope.trace_id!r}"
        )
        assert (line.tenant_id, line.event_id) == (SCOPED_TENANT_ID, SCOPED_EVENT_ID)

    async def test_a_won_claim_names_the_envelope_at_info(
        self, environment: ClaimEnvironment
    ) -> None:
        """The claimed line carries the row's attempt and the envelope's scope.

        Args:
            environment: The item under test.

        """
        _seed_scoped(environment)
        envelope, logger, repository = _scoped_claim(environment)

        claimed = await claim_item(
            repository,
            envelope,
            config=environment.config,
            worker_id=WORKER_ID,
            logger=logger,
        )

        assert claimed is not None, "the row is queued and unleased, so the claim wins it"
        claimed_lines = records_for(environment.sink, "pipeline.item.claimed")
        assert len(claimed_lines) == 1, (
            f"one info line per won claim, got {len(claimed_lines)}: "
            f"{[record.event for record in environment.sink.records]}"
        )
        line = claimed_lines[0]
        assert line.level == "info"
        assert line.kind == "event_image"
        assert line.item_id == claimed.id
        assert line.attempt == claimed.processing.attempts
        assert line.attempt == 1, "the attempt is the claimed row's, never the envelope's"
        assert line.queue_key == queue_key_for(envelope.priority)
        assert line.tenant_id == envelope.tenant_id
        assert line.event_id == envelope.event_id
        assert line.trace_id == envelope.trace_id
        assert (line.tenant_id, line.event_id) == (SCOPED_TENANT_ID, SCOPED_EVENT_ID)
        assert records_for(environment.sink, "pipeline.item.skipped") == []
