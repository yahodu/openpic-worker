"""U1-U11 — the incremental arm: resolve, skip, look back, project and report nothing.

Contract: `docs/API Contract.md` §10.3.1 (the one in-database search, the run-start
watermark and "the message is a pointer"), §10.3.2 (the report body's union is
``event_image | selfie`` only, so this kind has no report arm) and §10.4 (a
``match_incremental`` envelope carries the attendee's **profileId** in its ``id``
slot), the schema's §15.3 (the profile and its pointer guard), §16.4 (the selfie's
stored float32 vector) and §17.4 (the watermark), and `docs/CONVENTIONS.md` §1.2
(``attendee_event_profiles`` is written only in ``status``, ``matchCount``,
``lastMatchRunAt`` and ``updatedAt``, and only by this arm), §1.3 (the report route
is the single publisher of match outcomes), §6.2 (one ``info`` line per run), §6.4
(the event names) and §7 (every seam is injected), plus ADR-0007 (§11.1 Q2a: the
worker owns this projection; Q2b: the incremental bound subtracts the configured
lookback) and ADR-0014 (an unmeasured value is absent).

The module under test is ``openpic_worker.pipeline.arms.match_incremental``. Its
contract, which the implementation is written against, is:

- ``run_match_incremental_item(envelope, *, wiring) -> MatchOutcome | None`` is the
  one entry point for one ``match_incremental`` envelope. ``None`` means the
  profile was skipped as if absent: no search, no write, and exactly one ``debug``
  ``pipeline.item.skipped`` naming the reason.
- ``MatchIncrementalArmWiring`` is the frozen bundle of every collaborator:
  ``profiles`` (``ProfilesRepository``), ``selfies`` (``SelfiesRepository``),
  ``match`` (the ``MatchWiring`` the run is driven with) and ``logger``. It carries
  **no** report surface, because this kind builds no ``ReportClient`` and flushes
  no batch (conventions §6.3 applies to the arms that report).
- ``SelfiesRepository.stored_vector(selfie_id, *, event_id) -> Binary | None``
  answers the stored vector — the float32 BinData subtype 9 the selfie arm wrote —
  or ``None`` when the row is absent, foreign or was never embedded. The vector is
  biometric data: it never reaches a log line.
- The projection is written by ``run_match`` and logged by it: a guarded write that
  matched no document emits exactly one ``warn pipeline.match_run_discarded`` with
  ``reason="superseded_selfie"`` and applies nothing else.
- The module does not exist yet, and neither does ``stored_vector``: this file is
  the specification they are written against (conventions §2, RED).
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, cast

import pytest
from bson import ObjectId
from factories import build_queue_envelope
from factories import mongo as documents
from fakes.mongo import FixedInstantClock
from fakes.mongo_store import StoreDatabase, WriteRecord
from fakes.profile_writer import LostPointerRace
from fixtures.log_records import records_for
from fixtures.match_run import (
    ARM_INSTANT,
    EVENT_ID,
    LOOKBACK_SECONDS,
    PROFILE_ID,
    SELFIE_ID,
    SPACE_KEY,
    TENANT_ID,
    VECTOR,
    MatchHarness,
    ProfileCase,
    decision_row,
    incremental_harness,
)
from fixtures.route_registry import ARM_ROUTES
from openpic_worker.config.settings import Settings, load_settings
from openpic_worker.contracts.envelope import QueueKind
from openpic_worker.contracts.faces import EMBEDDING_SUBTYPE
from openpic_worker.contracts.work_items import ProfileStatus
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.pipeline.arms.match_incremental import (
    MatchIncrementalArmWiring,
    run_match_incremental_item,
)
from openpic_worker.repositories.base import TenantRepository, tenant_repo
from openpic_worker.repositories.bson_types import Binary
from openpic_worker.repositories.collections import (
    ATTENDEE_EVENT_PROFILES,
    FACE_MATCHES,
    SELFIES,
)
from openpic_worker.repositories.profiles import ProfilesRepository
from openpic_worker.repositories.selfies import SelfiesRepository

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from openpic_worker.contracts.envelope import QueueEnvelope
    from openpic_worker.pipeline.match import MatchOutcome

pytestmark = pytest.mark.unit

#: The one ``debug`` line a skipped profile emits (conventions §6.4).
SKIPPED_EVENT = "pipeline.item.skipped"

#: The one ``warn`` line a projection whose guard matched nothing emits (Q2a).
DISCARD_EVENT = "pipeline.match_run_discarded"

#: The reason a discarded projection carries when the active selfie moved.
SUPERSEDED_REASON = "superseded_selfie"

#: The completion line ``run_match`` already emits, one per run.
DONE_EVENT = "pipeline.match.done"

#: The kind every line and every repair of this arm names.
KIND = "match_incremental"

#: The pointer guard's copied guard on a withdrawn profile (§11.1 Q2a).
WITHDRAWN_GUARD = {"$ne": ProfileStatus.withdrawn.value}

#: The four profile fields the arm may write (conventions §1.2).
PROJECTION_FIELDS = frozenset({"status", "matchCount", "lastMatchRunAt", "updatedAt"})

#: The a-priori wrong vector: eight bytes wide, so a run that used it would be
#: refused by the width check instead of quietly scoring with the wrong selfie.
IMPOSTOR_VECTOR = Binary(b"\x00" * 8, subtype=EMBEDDING_SUBTYPE)

#: The skip rows U2 walks: the stored case, and the reason each one reports.
SKIP_CASES: tuple[tuple[str, ProfileCase, str], ...] = (
    ("absent-profile", ProfileCase(profile_state="absent"), "absent"),
    (
        "withdrawn-profile",
        ProfileCase(profile_status=ProfileStatus.withdrawn.value),
        "withdrawn",
    ),
    (
        "no-active-selfie",
        ProfileCase(active_selfie_pointer="none"),
        "no_active_selfie",
    ),
    ("absent-selfie", ProfileCase(selfie_state="absent"), "selfie_absent"),
    ("not-embedded", ProfileCase(vector_state="absent"), "selfie_not_embedded"),
    ("inactive-selfie", ProfileCase(selfie_state="inactive"), "selfie_inactive"),
)

#: The names a reporting arm carries into this module. None may appear.
FORBIDDEN_REPORT_NAMES = frozenset(
    {"ReportClient", "ReportBatcher", "reporter_for_envelope", "post_signed"}
)


def _incremental(
    environ: Mapping[str, str],
    *,
    decisions: Sequence[Mapping[str, object]] = (),
    match_count: int = 0,
    watermark: datetime | None = None,
    case: ProfileCase | None = None,
    lookback_seconds: int = LOOKBACK_SECONDS,
) -> MatchHarness:
    """Build one ``match_incremental`` harness.

    Args:
        environ: The validated worker environment.
        decisions: The projected rows the search answers.
        match_count: The stored matches before the run.
        watermark: The profile's stored ``lastMatchRunAt``.
        case: The stored profile, selfie and vector state.
        lookback_seconds: The configured lookback.

    Returns:
        The harness whose envelope names the profile.

    """
    return incremental_harness(
        environ=environ,
        decisions=decisions,
        match_count=match_count,
        watermark=watermark,
        case=case,
        lookback_seconds=lookback_seconds,
    )


def _arm(
    harness: MatchHarness, *, profiles: ProfilesRepository | None = None
) -> MatchIncrementalArmWiring:
    """Build the arm's wiring over one harness, optionally with a fake writer.

    Args:
        harness: The run under test.
        profiles: The profile repository the arm and the run share; the harness's
            own when unset.

    Returns:
        The wiring the arm is driven with.

    """
    match = harness.wiring if profiles is None else replace(harness.wiring, profiles=profiles)
    return MatchIncrementalArmWiring(
        profiles=match.profiles,
        selfies=harness.selfies,
        match=match,
        logger=harness.logger,
    )


async def _run(
    harness: MatchHarness, *, profiles: ProfilesRepository | None = None
) -> MatchOutcome | None:
    """Run the arm once over the harness's envelope.

    Args:
        harness: The run under test.
        profiles: The profile repository the run writes through.

    Returns:
        The outcome the arm answered, or ``None`` for a skipped profile.

    """
    return await run_match_incremental_item(
        harness.envelope,
        wiring=_arm(harness, profiles=profiles),
    )


def _search(harness: MatchHarness) -> Mapping[str, object]:
    """Return the ``$vectorSearch`` stage the one aggregation carries.

    Args:
        harness: The run under test.

    Returns:
        The search stage's own mapping.

    """
    stages = harness.pipeline
    search = stages[0]["$vectorSearch"]
    assert isinstance(search, Mapping), f"the first stage is not a vector search: {search!r}"
    return cast("Mapping[str, object]", search)


def _profile_writes(harness: MatchHarness) -> list[WriteRecord]:
    """Return every write the run issued against the profiles collection.

    Args:
        harness: The run under test.

    Returns:
        The recorded writes, in issue order.

    """
    return [
        record for record in harness.store.writes if record.collection == ATTENDEE_EVENT_PROFILES
    ]


def _logger() -> tuple[Logger, MemorySink]:
    """Build a logger and its recording sink for the repository-level rows.

    Returns:
        The logger and the sink it writes through.

    """
    sink = MemorySink()
    return Logger(sink, "trace", {"traceId": "trace-under-test", "workerId": "worker"}), sink


def _profile_handle(store: StoreDatabase) -> TenantRepository:
    """Build the tenant-scoped handle a repository is constructed from.

    Args:
        store: The applying fake store.

    Returns:
        The handle, on a fixed clock and a recording logger.

    """
    logger, _ = _logger()
    return tenant_repo(TENANT_ID, store, clock=FixedInstantClock(ARM_INSTANT), logger=logger)


def _stored_profile(store: StoreDatabase) -> Mapping[str, object]:
    """Return the one stored profile document.

    Args:
        store: The fake store the repository wrote through.

    Returns:
        The stored profile, read back after the attempt.

    """
    stored = store.documents(ATTENDEE_EVENT_PROFILES)
    assert len(stored) == 1, f"one profile is seeded, got {len(stored)} rows"
    return stored[0]


#: The scope the envelope under test names. Every value differs from the one the
#: fixture hard-codes, so a line that copies the caller's context cannot pass.
SCOPED_TENANT_ID = "64b7f0c2a1d3e4f5a6b7c8dd"
SCOPED_EVENT_ID = "64b7f0c2a1d3e4f5a6b7c8de"
SCOPED_TRACE_ID = "trace-from-the-envelope"

#: The boot context: a process logger carries the two process fields and no item
#: scope at all (ADR-0029).
BOOT_TRACE_ID = "trace-at-boot"
BOOT_WORKER_ID = "worker-at-boot"


def _scoped_rows(harness: MatchHarness) -> None:
    """Move the seeded profile and selfie rows onto the scoped tenant and event.

    A read refuses a document whose ``tenantId`` or ``eventId`` disagrees with the
    handle, so the scope a spec varies is passed on the *document* (ADR-0029),
    never on the logger.

    Args:
        harness: The run under test, whose rows are reseeded in place.

    """
    for collection in (ATTENDEE_EVENT_PROFILES, SELFIES):
        for document in harness.store.get_collection(collection).documents:
            document["tenantId"] = SCOPED_TENANT_ID
            document["eventId"] = ObjectId(SCOPED_EVENT_ID)


def _scoped_arm(harness: MatchHarness) -> tuple[QueueEnvelope, MatchIncrementalArmWiring]:
    """Build the boot logger, the scoped envelope and the arm's wiring.

    Args:
        harness: The run under test; :func:`_scoped_rows` already moved its rows.

    Returns:
        The envelope the run is driven with, and the wiring it is given. The
        wiring's logger is boot-shaped, so only the item's own entry can name the
        envelope on a line.

    """
    logger = Logger(
        harness.sink,
        "trace",
        {"traceId": BOOT_TRACE_ID, "workerId": BOOT_WORKER_ID},
    )
    handle = tenant_repo(
        SCOPED_TENANT_ID,
        harness.store,
        clock=FixedInstantClock(ARM_INSTANT),
        logger=logger,
    )
    profiles = ProfilesRepository(handle)
    envelope = build_queue_envelope(
        kind=QueueKind.match_incremental,
        id=PROFILE_ID,
        tenant_id=SCOPED_TENANT_ID,
        event_id=SCOPED_EVENT_ID,
        space_key=SPACE_KEY,
        trace_id=SCOPED_TRACE_ID,
        attempt=0,
    )
    wiring = MatchIncrementalArmWiring(
        profiles=profiles,
        selfies=SelfiesRepository(handle),
        match=replace(harness.wiring, profiles=profiles, logger=logger),
        logger=logger,
    )
    return envelope, wiring


class TestTheEnvelopeNamesTheProfile:
    """U1 — the envelope's id is the profile id, and the vector comes from the selfie."""

    async def test_the_arm_reads_the_profile_and_its_active_selfie(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The two stored rows the run needs are the profile and its active selfie.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(worker_environment, decisions=(decision_row(),))

        await _run(harness)

        profile_reads = harness.store.get_collection(ATTENDEE_EVENT_PROFILES).reads
        assert any(read.get("_id") == ObjectId(PROFILE_ID) for read in profile_reads), (
            f"the envelope's id must be read as the profile id, got filters {profile_reads!r}"
        )
        selfie_reads = harness.store.get_collection(SELFIES).reads
        assert any(read.get("_id") == ObjectId(SELFIE_ID) for read in selfie_reads), (
            "the arm must read the active selfie the profile points at, got filters "
            f"{selfie_reads!r}"
        )

    async def test_the_query_vector_is_the_active_selfies_stored_vector(
        self, worker_environment: dict[str, str]
    ) -> None:
        """An impostor selfie seeded under the profile id is never the query.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(worker_environment, decisions=(decision_row(),))
        harness.store.seed(
            SELFIES,
            documents.build_selfie_document(
                _id=ObjectId(PROFILE_ID),
                profileId=ObjectId(PROFILE_ID),
                isActive=True,
                embedding=IMPOSTOR_VECTOR,
            ),
        )

        await _run(harness)

        assert _search(harness)["queryVector"] == VECTOR, (
            "the query vector must be the active selfie's stored vector, not the row the "
            f"envelope id happens to name: got {_search(harness)['queryVector']!r}"
        )
        stored = harness.stored_matches()
        assert len(stored) == 1
        assert stored[0]["selfieId"] == ObjectId(SELFIE_ID), (
            "the written match must name the selfie the vector came from, got "
            f"{stored[0]['selfieId']!r}"
        )


class TestAnUnusableProfileIsSkipped:
    """U2 — an absent, withdrawn or unresolvable profile is skipped as if absent."""

    @pytest.mark.parametrize(
        ("case", "reason"),
        [(case, reason) for _, case, reason in SKIP_CASES],
        ids=[name for name, _, _ in SKIP_CASES],
    )
    async def test_the_arm_runs_nothing_writes_nothing_and_names_the_reason(
        self,
        worker_environment: dict[str, str],
        case: ProfileCase,
        reason: str,
    ) -> None:
        """No search, no match row, no projection, and exactly one debug line.

        Args:
            worker_environment: The validated worker environment.
            case: The stored profile, selfie and vector state.
            reason: The reason the one skipped line must name.

        """
        harness = _incremental(worker_environment, decisions=(decision_row(),), case=case)

        outcome = await _run(harness)

        assert outcome is None, f"a {reason} profile is a skipped run, got {outcome!r}"
        assert harness.face_collection.aggregates == [], f"a {reason} profile must not search"
        assert harness.stored_matches() == (), f"a {reason} profile must write no match"
        assert _profile_writes(harness) == [], f"a {reason} profile must not project anything"
        skipped = records_for(harness.sink, SKIPPED_EVENT)
        assert len(skipped) == 1, (
            f"one skipped line is required, got {len(skipped)}: "
            f"{[record.model_dump() for record in skipped]!r}"
        )
        line = skipped[0]
        assert line.level == "debug", "a skip is a scheduler decision, not a warn"
        assert line.kind == KIND
        assert line.item_id == PROFILE_ID
        assert line.model_dump().get("reason") == reason, (
            f"the skipped line must name {reason!r}, got {line.model_dump()!r}"
        )
        assert records_for(harness.sink, DONE_EVENT) == [], "a skipped run emits no done line"


class TestTheIncrementalBoundLooksBack:
    """U3 — the sweep advanced the watermark first, so the arm looks back before it."""

    async def test_the_bound_is_the_watermark_minus_the_lookback_at_the_boundary(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A watermark exactly one lookback before the run lands the bound on the instant.

        Args:
            worker_environment: The validated worker environment.

        """
        watermark = ARM_INSTANT
        harness = _incremental(worker_environment, watermark=watermark, decisions=(decision_row(),))

        outcome = await _run(harness)

        expected = watermark - timedelta(seconds=LOOKBACK_SECONDS)
        assert outcome is not None
        assert outcome.lower_bound == expected, (
            "the incremental bound must be the watermark minus the lookback, got "
            f"{outcome.lower_bound!r}"
        )
        assert watermark > outcome.lower_bound, (
            "a face created at the sweep's watermark must be above the bound, or the "
            f"lookback would not cover the trigger face: bound {outcome.lower_bound!r}"
        )
        assert _search(harness)["filter"] == {
            "eventId": ObjectId(EVENT_ID),
            "createdAt": {"$gt": expected},
        }, (
            "the filter must carry the looked-back bound as an exclusive instant, got "
            f"{_search(harness)['filter']!r}"
        )


class TestTheProjectionWrite:
    """U4 — the arm writes the four profile fields behind the pointer guard."""

    async def test_the_projection_sets_the_four_fields_behind_the_pointer_guard(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Status, count, watermark and updated instant, guarded on the selfie used.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(
            worker_environment,
            watermark=ARM_INSTANT - timedelta(hours=1),
            decisions=(decision_row(),),
        )

        await _run(harness)

        writes = _profile_writes(harness)
        assert len(writes) == 1, f"one guarded projection write, got {len(writes)}"
        record = writes[0]
        assert record.filter == {
            "tenantId": TENANT_ID,
            "_id": ObjectId(PROFILE_ID),
            "eventId": ObjectId(EVENT_ID),
            "activeSelfieId": ObjectId(SELFIE_ID),
            "status": WITHDRAWN_GUARD,
        }, (
            "the projection must be pointer-guarded on the selfie the run used and "
            f"refuse a withdrawn profile, got {dict(record.filter)!r}"
        )
        assert set(record.update) == {"$set"}, (
            f"the projection is one $set, got operators {sorted(record.update)}"
        )
        fields = record.update["$set"]
        assert isinstance(fields, Mapping)
        assert set(fields) == PROJECTION_FIELDS, (
            f"the projection writes exactly the four fields, got {sorted(fields)}"
        )
        assert fields["status"] == ProfileStatus.ready.value
        assert fields["matchCount"] == 1
        assert fields["lastMatchRunAt"] == ARM_INSTANT
        assert fields["updatedAt"] == ARM_INSTANT

    async def test_a_withdrawn_profile_is_refused_by_the_guard(
        self,
    ) -> None:
        """The update matched no document and the row is byte-identical."""
        store = StoreDatabase()
        store.seed(
            ATTENDEE_EVENT_PROFILES,
            documents.build_attendee_event_profile_document(
                _id=ObjectId(PROFILE_ID),
                status=ProfileStatus.withdrawn.value,
                activeSelfieId=ObjectId(SELFIE_ID),
                matchCount=4,
                lastMatchRunAt=ARM_INSTANT - timedelta(hours=1),
                updatedAt=ARM_INSTANT - timedelta(hours=1),
            ),
        )
        repository = ProfilesRepository(_profile_handle(store))
        before = dict(_stored_profile(store))

        written = await repository.write_match_projection(
            PROFILE_ID,
            event_id=EVENT_ID,
            active_selfie_id=SELFIE_ID,
            status=ProfileStatus.ready,
            match_count=9,
            last_match_run_at=ARM_INSTANT,
        )

        assert written is False, "a withdrawn profile must refuse the projection"
        assert dict(_stored_profile(store)) == before, (
            "a refused projection must leave the row byte-identical, got "
            f"{dict(_stored_profile(store))!r} for {before!r}"
        )


class TestTheArmReportsNothing:
    """U5 — this kind has no report arm: no client, no batcher, no publish call."""

    async def test_the_route_registry_declares_no_report_surface_for_this_kind(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The wiring has no report collaborator, and the route names none.

        Args:
            worker_environment: The validated worker environment.

        """
        routes = {route.kind: route for route in ARM_ROUTES}
        route = routes[QueueKind.match_incremental]
        assert route.report_surface is None, (
            "match_incremental has no report kind, so its route carries no report "
            f"surface; got {route.report_surface!r}"
        )
        assert routes[QueueKind.event_image].report_surface is not None, (
            "the control row: a reporting arm names its report surface"
        )
        harness = _incremental(worker_environment, decisions=(decision_row(),))
        wiring = _arm(harness)

        names = {field.name for field in dataclass_fields(wiring)}
        reporting = sorted(name for name in names if "report" in name)
        assert reporting == [], (
            "the arm's wiring must carry no report collaborator, got "
            f"{reporting} for {sorted(names)}"
        )

    async def test_the_arm_module_names_no_publish_surface(self, repo_root: Path) -> None:
        """A static scan finds no client, batcher or signed publish call.

        Args:
            repo_root: The checkout root.

        """
        route = {route.kind: route for route in ARM_ROUTES}[QueueKind.match_incremental]
        path = repo_root / "src" / (route.module.replace(".", "/") + ".py")
        assert path.is_file(), f"the arm module must exist at {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"))

        imported = sorted(
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        )
        reporting_modules = [
            module for module in imported if module.startswith("openpic_worker.adapters.api")
        ]
        assert reporting_modules == [], (
            f"the arm must import no report adapter, got {reporting_modules}"
        )
        named = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_REPORT_NAMES
        } | {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_REPORT_NAMES
        }
        assert named == set(), f"the arm must name no publish surface, got {sorted(named)}"

    async def test_a_run_emits_no_report_line(self, worker_environment: dict[str, str]) -> None:
        """The run is observable through the profile row, not through a report.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(worker_environment, decisions=(decision_row(),))

        await _run(harness)

        report_lines = [
            record.event
            for record in harness.sink.records
            if record.event.startswith("pipeline.report")
        ]
        assert report_lines == [], f"this arm flushes no report batch, got {report_lines}"


class TestADiscardedProjectionWarns:
    """U6 — a guard that matched zero documents warns once and applies nothing."""

    async def test_the_lost_pointer_race_logs_one_warn_and_writes_no_profile(
        self, worker_environment: dict[str, str]
    ) -> None:
        """The attendee switched selfie between the read and the write.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(worker_environment, decisions=(decision_row(),))
        race = LostPointerRace(_profile_handle(harness.store))

        outcome = await _run(harness, profiles=race)

        assert outcome is not None, "the run itself completed; only the projection lost"
        assert len(race.attempts) == 1, f"one guarded write is attempted, got {len(race.attempts)}"
        assert race.attempts[0]["activeSelfieId"] == SELFIE_ID
        warns = records_for(harness.sink, DISCARD_EVENT)
        assert len(warns) == 1, (
            f"exactly one discard warn is required, got {len(warns)}: "
            f"{[record.model_dump() for record in warns]!r}"
        )
        line = warns[0]
        assert line.level == "warn"
        assert line.kind == KIND
        assert line.item_id == PROFILE_ID
        assert line.model_dump().get("reason") == SUPERSEDED_REASON, (
            f"the warn must name {SUPERSEDED_REASON!r}, got {line.model_dump()!r}"
        )
        assert _profile_writes(harness) == [], (
            "the fake writer applied nothing; a second profile write would be a defect"
        )


class TestTheMatchCountAdvancesByInsertsOnly:
    """U7 — a re-run inserts nothing and leaves the count where it was."""

    async def test_a_second_run_with_the_same_decisions_leaves_the_count_unchanged(
        self, worker_environment: dict[str, str]
    ) -> None:
        """Two rows, then none: the count follows the inserted count, not the matches.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(
            worker_environment,
            watermark=ARM_INSTANT - timedelta(hours=1),
            decisions=(decision_row(), decision_row(face_index=1)),
        )

        first = await _run(harness)
        after_first = dict(harness.stored_profile())
        second = await _run(harness)
        after_second = dict(harness.stored_profile())

        assert first is not None and second is not None
        assert (first.inserted, second.inserted) == (2, 0), (
            "the second run re-upserts the same two rows and inserts none, got "
            f"{(first.inserted, second.inserted)}"
        )
        assert after_first["matchCount"] == 2
        assert after_second["matchCount"] == 2, (
            "a re-run with no new matches must not advance the count, got "
            f"{after_second['matchCount']!r}"
        )
        assert after_second["lastMatchRunAt"] == second.run_started_at, (
            "the watermark still advances to the second run's start, got "
            f"{after_second['lastMatchRunAt']!r}"
        )


class TestTheRunStartInstantIsCapturedBeforeTheQuery:
    """U8 — the run start is read first and is both the watermark and the row stamp."""

    async def test_the_watermark_and_the_rows_carry_the_first_clock_reading(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A face written during the query must stay above the next run's bound.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(
            worker_environment,
            watermark=ARM_INSTANT - timedelta(hours=1),
            decisions=(decision_row(),),
        )

        outcome = await _run(harness)

        assert outcome is not None
        assert "now" in harness.timeline and "search" in harness.timeline
        assert harness.timeline.index("now") < harness.timeline.index("search"), (
            f"the run start must be read before the query, got timeline {harness.timeline}"
        )
        assert harness.clock.instants[0] == ARM_INSTANT
        assert outcome.run_started_at == ARM_INSTANT
        assert harness.stored_profile()["lastMatchRunAt"] == ARM_INSTANT, (
            "the watermark must be the run start, never the run end, got "
            f"{harness.stored_profile()['lastMatchRunAt']!r}"
        )
        assert harness.stored_matches()[0]["createdAt"] == ARM_INSTANT, (
            "the written row must be stamped with the run start, got "
            f"{harness.stored_matches()[0]['createdAt']!r}"
        )


class TestTheTouchedPathsAreExactlyTheProjection:
    """U9 — the profile paths and the match upserts, and nothing else."""

    async def test_the_run_touches_four_profile_paths_and_the_match_rows(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A write spy reads the four fields and the one bulk, and no other write.

        Args:
            worker_environment: The validated worker environment.

        """
        harness = _incremental(
            worker_environment,
            watermark=ARM_INSTANT - timedelta(hours=1),
            decisions=(decision_row(), decision_row(face_index=1)),
        )

        await _run(harness)

        collections = {record.collection for record in harness.store.writes}
        assert collections == {ATTENDEE_EVENT_PROFILES, FACE_MATCHES}, (
            f"the run writes the profile and the match rows only, got {collections}"
        )
        profile_writes = _profile_writes(harness)
        assert len(profile_writes) == 1
        update = profile_writes[0].update
        fields = update["$set"]
        assert isinstance(fields, Mapping)
        assert set(fields) == PROJECTION_FIELDS
        match_writes = [
            record for record in harness.store.writes if record.collection == FACE_MATCHES
        ]
        assert len(match_writes) == 2, f"one upsert per inserted decision, got {len(match_writes)}"
        assert {frozenset(record.update) for record in match_writes} == {
            frozenset({"$setOnInsert"})
        }, "a match is inserted, never rewritten, so the bulk carries $setOnInsert only"
        assert {frozenset(record.filter) for record in match_writes} == {
            frozenset({"tenantId", "eventId", "profileId", "imageId", "faceIndex"})
        }, (
            "the match upsert must key on the documented triple behind the tenant "
            f"filter, got {[dict(record.filter) for record in match_writes]!r}"
        )


class TestTheRecordAndItsLedgerRow:
    """U10 — ADR-0007 lands with its four sections and its one ledger row."""

    def test_the_record_covers_the_projection_and_the_lookback(self, repo_root: Path) -> None:
        """One record named by the card's number, with the four mandatory sections.

        Args:
            repo_root: The checkout root.

        """
        directory = repo_root / "docs" / "adr"
        records = sorted(directory.glob("ADR-0007-*.md"))
        assert len(records) == 1, (
            f"ADR-0007 must exist as exactly one record, got {[p.name for p in records]}"
        )
        text = records[0].read_text(encoding="utf-8")
        for heading in ("## Context", "## Decision", "## Consequences", "## Alternatives"):
            assert heading in text, f"the record is missing its {heading!r} section"
        decision = text.split("## Decision", 1)[1].split("## Consequences", 1)[0]
        # Markdown wraps prose, so a pin on the wording must not see line breaks.
        prose = " ".join(decision.lower().split())
        assert "active selfie" in prose or "activeSelfieId" in decision, (
            "the Decision must state the pointer guard on the active selfie that the worker owns"
        )
        assert "lookback" in prose, (
            "the Decision must state the lookback the incremental bound subtracts"
        )
        assert "| Status | Accepted |" in text, (
            "the record must be Accepted to have a ledger row the guard accepts"
        )

        ledger = directory.joinpath("README.md").read_text(encoding="utf-8")
        ledger_section = ledger.split("## Ledger", 1)[1].split("**Next free", 1)[0]
        rows = [
            line
            for line in ledger_section.splitlines()
            if line.strip().startswith("|") and "`ADR-0007`" in line
        ]
        assert len(rows) == 1, (
            f"ADR-0007 must add exactly one ledger row in the same pull request, got {rows!r}"
        )
        assert "Accepted" in rows[0], f"the ledger row must be Accepted, got {rows[0]!r}"
        reserved = ledger.split("## Reserved numbers", 1)[-1]
        assert "`ADR-0007`" not in reserved.split("## ", 2)[0], (
            "a number with a record must not stay in the reserved table"
        )


class TestTheLookbackIsAConfiguredKnob:
    """U11 — the lookback has a documented default and is never a literal in the arm."""

    def test_the_default_is_documented_in_seconds(self, repo_root: Path) -> None:
        """The Settings field carries the documented default and the template its unit.

        Args:
            repo_root: The checkout root.

        """
        field = Settings.model_fields["incremental_lookback_seconds"]
        assert field.default == LOOKBACK_SECONDS, (
            f"the lookback defaults to {LOOKBACK_SECONDS} s, got {field.default!r}"
        )
        template = (repo_root / ".env.example").read_text(encoding="utf-8")
        documented = [
            line
            for line in template.splitlines()
            if line.startswith("INCREMENTAL_LOOKBACK_SECONDS=")
        ]
        assert documented, ".env.example must document INCREMENTAL_LOOKBACK_SECONDS"
        comment = template.split("INCREMENTAL_LOOKBACK_SECONDS=", 1)[0].splitlines()[-1]
        assert "s of lookback" in comment, f"the template must state the unit, got {comment!r}"

    async def test_the_configured_value_drives_the_bound(
        self, worker_environment: dict[str, str]
    ) -> None:
        """A non-default configuration moves the bound by exactly that many seconds.

        Args:
            worker_environment: The validated worker environment.

        """
        configured = 1234
        assert configured != LOOKBACK_SECONDS
        harness = _incremental(
            worker_environment,
            watermark=ARM_INSTANT,
            lookback_seconds=configured,
            decisions=(decision_row(),),
        )
        settings = load_settings(
            {**worker_environment, "INCREMENTAL_LOOKBACK_SECONDS": str(configured)}
        )
        assert settings.incremental_lookback_seconds == configured

        outcome = await _run(harness)

        assert outcome is not None
        assert outcome.lower_bound == ARM_INSTANT - timedelta(seconds=configured), (
            f"the bound must move with INCREMENTAL_LOOKBACK_SECONDS, got {outcome.lower_bound!r}"
        )

    def test_the_arm_carries_no_lookback_literal(self, repo_root: Path) -> None:
        """The arm module must read the Settings field, not hard-code the value.

        Args:
            repo_root: The checkout root.

        """
        path = repo_root / "src" / "openpic_worker" / "pipeline" / "arms" / "match_incremental.py"
        assert path.is_file(), f"the arm module must exist at {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and node.value == LOOKBACK_SECONDS
        ]
        assert offenders == [], (
            "the lookback value must come from Settings, never a literal in the arm; "
            f"found {LOOKBACK_SECONDS} at lines {offenders}"
        )


class TestTheSkipLineNamesTheEnvelopeUnderABootLogger:
    """P1 (ADR-0029) — a boot-shaped logger cannot turn a quiet skip into a nack.

    The caller passes the process logger, which carries no ``tenantId`` and no
    ``eventId``. An item-scoped line therefore only exists if the arm's entry bound
    its envelope, so a caller that forgets cannot make the port raise inside the
    item and be read as a failure.
    """

    @pytest.mark.parametrize(
        ("case", "reason"),
        [(case, reason) for _, case, reason in SKIP_CASES],
        ids=[name for name, _, _ in SKIP_CASES],
    )
    async def test_the_skipped_line_names_the_envelopes_own_scope(
        self,
        worker_environment: dict[str, str],
        case: ProfileCase,
        reason: str,
    ) -> None:
        """No exception, one debug line, and every scope field is the envelope's.

        Args:
            worker_environment: The validated worker environment.
            case: The stored profile, selfie and vector state.
            reason: The reason the one skipped line must name.

        """
        harness = _incremental(worker_environment, case=case)
        _scoped_rows(harness)
        envelope, wiring = _scoped_arm(harness)

        outcome = await run_match_incremental_item(envelope, wiring=wiring)

        assert outcome is None, f"a {reason} profile is a skipped run, got {outcome!r}"
        assert records_for(harness.sink, "security.tenant_mismatch") == [], (
            "the rows carry the envelope's own scope, so no read may be refused as foreign"
        )
        skipped = records_for(harness.sink, SKIPPED_EVENT)
        assert len(skipped) == 1, (
            f"one skipped line is required, got {len(skipped)}: "
            f"{[record.model_dump() for record in skipped]!r}"
        )
        line = skipped[0]
        assert line.level == "debug", (
            "a skip is a scheduler decision, so it is a debug line and never a level that a "
            f"delivery turns into a nack; got {line.level!r}"
        )
        assert line.kind == KIND
        assert line.item_id == envelope.id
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
        assert (line.model_extra or {}).get("reason") == reason
        assert line.tenant_id != documents.TENANT_ID, (
            "the fixture's own tenant must not satisfy this pin: the scope has to come from "
            "the envelope"
        )
