"""E1-E8 — one executed journey, against the real stack, with a stubbed control plane.

Card OP-180. Contract: `docs/CONVENTIONS.md` §3 — the e2e layer is "``pytest`` against
the docker-compose stack with a **fake** inference backend" for "multi-component
journeys: enqueue → claim → process → report → observable state" — §6.2 (one ``info``
line per item completion and per lifecycle fact), §6.5 and §9 (a secret, an
embedding, an object key and a signed URL never reach a line, and a stack trace only
at ``error``), §7 (SIGTERM drains and exits 0; a restarted process is stateless), and
`docs/API Contract.md` §10.3.2 (the three signed routes; the report route owns the
terminal ``processing.status``) and §10.4 (two keys, ``q:selfie`` before ``q:image``).

The journey is the release gate: unit coverage does not prove that the adapters talk
to a real ``mongod``, a real Redis and a real object store, so every spec reads the
state those services hold after the shipped worker ran, and the control plane is a
local stub whose request log is the assertion surface.

Every spec asserts on the observation the journey left behind, never on a fixture: a
journey that never started shows up as an empty observation and fails with the
worker's exit code and captured stream in the message.
"""

from __future__ import annotations

import secrets
import socket
from collections.abc import Mapping
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
from factories import build_queue_envelope
from fixtures.network import NetworkAccessError
from fixtures.services import mint_identities
from openpic_worker.repositories.collections import EVENT_IMAGES, IMAGE_FACES

from e2e.control_plane_stub import DERIVATIVE_PATH, HEARTBEAT_PATH, REPORT_PATH
from e2e.journey import (
    ARM_COMPLETION_EVENTS,
    INCREMENTAL_KIND,
    ITEM_FAILED_EVENT,
    JOURNEY_DEADLINE_SECONDS,
    SHUTDOWN_DEADLINE_SECONDS,
    TRACE_HEADER,
    JourneyObservation,
    Stack,
    describe_leaks,
    describe_traces,
    journey_environment,
    reset_stack,
    run_journey,
    start_stub,
)
from e2e.seeding import SPACE_KEY, WATERMARK, seed_journey
from e2e.worker_process import DRAINED_LINE, WorkerProcess, decoded_records

if TYPE_CHECKING:
    from fixtures.services import Identities

pytestmark = pytest.mark.e2e

#: The three documented paths the worker may call (contract §10.3.2).
DOCUMENTED_PATHS = frozenset({HEARTBEAT_PATH, REPORT_PATH, DERIVATIVE_PATH})

#: The terminal statuses the stub may apply to a row; anything else is not terminal.
TERMINAL_STATUSES = frozenset({"done", "failed", "skipped"})

#: The variables whose value must be a loopback endpoint (conventions §3).
ENDPOINT_VARIABLES = (
    "MONGODB_URI",
    "QUEUE_URL",
    "STORAGE_ENDPOINT",
    "INTERNAL_API_BASE_URL",
)

#: One address in the documentation range (RFC 5737): never routable, never local.
EXTERNAL_ADDRESS = "203.0.113.10"

#: The items the signal journey seeds: one process cannot finish all three at once.
RESTART_ITEMS = 3

#: The batch size and concurrency that leave work behind when the signal arrives.
SERIAL_SETTINGS = {"CLAIM_BATCH_MAX": "1", "MAX_CONCURRENCY": "1"}


def _context(observation: JourneyObservation) -> str:
    """Return the facts a failing assertion needs to explain itself.

    Args:
        observation: The journey's frozen observation.

    Returns:
        The exit code, the events the worker logged and its captured stderr.

    """
    return (
        f"exit_code={observation.exit_code!r}\n"
        f"events={list(observation.events())}\n"
        f"stub_paths={list(observation.stub_paths)}\n"
        f"states={dict(observation.states)}\n"
        f"stderr={observation.stderr[-4000:]!r}"
    )


def _terminal_ids(observation: JourneyObservation) -> tuple[str, str]:
    """Return the event image's and the selfie's id.

    Args:
        observation: The journey's frozen observation.

    Returns:
        The two ids the journey seeded.

    """
    ids = observation.seeded.ids
    return ids.event_image, ids.selfie


class TestE1TheEventImageReachesADoneState:
    """E1 — the stack starts, the worker heartbeats, and the image item reaches done."""

    def test_the_worker_heartbeats_and_the_image_row_is_done_with_its_faces(
        self, primary_journey: JourneyObservation
    ) -> None:
        """One seeded image ends ``done`` with one face row and a matching face count."""
        image_id, _selfie_id = _terminal_ids(primary_journey)
        faces = [key for key in primary_journey.face_keys if key[0] == image_id]

        assert HEARTBEAT_PATH in primary_journey.stub_paths, (
            "the worker must heartbeat before it claims: the stub received no beat\n"
            f"{_context(primary_journey)}"
        )
        assert primary_journey.states.get(image_id) == "done", (
            "the seeded image must reach the terminal done state the report applied\n"
            f"{_context(primary_journey)}"
        )
        assert primary_journey.face_counts.get(image_id) == 1, (
            "the fake backend answers exactly one face, so the stored count is one\n"
            f"{_context(primary_journey)}"
        )
        assert faces == [(image_id, 0)], (
            "the arm must upsert one face row on {imageId, faceIndex}\n"
            f"{_context(primary_journey)}"
        )


class TestE2TheSelfieIsDrainedFirst:
    """E2 — the selfie on ``q:selfie`` is drained before the pending image batch."""

    def test_the_selfie_verdict_is_logged_before_the_image_verdict(
        self, primary_journey: JourneyObservation
    ) -> None:
        """The arm completion order is selfie first, image second (contract §10.4)."""
        order = [str(event) for event in primary_journey.events() if event in ARM_COMPLETION_EVENTS]
        selfie_first = [event for event in order if event.startswith("pipeline.selfie")]

        assert selfie_first, (
            "the selfie on q:selfie must reach its verdict before the image batch\n"
            f"{_context(primary_journey)}"
        )
        assert "pipeline.image.done" in order, (
            "the image batch must reach its verdict too, or the order proves nothing; "
            f"measured order {order}\n{_context(primary_journey)}"
        )
        assert order.index(selfie_first[0]) < order.index("pipeline.image.done"), (
            f"the strict priority drain puts the selfie first; measured order {order}\n"
            f"{_context(primary_journey)}"
        )

    def test_the_selfie_report_arrives_before_the_image_report(
        self, primary_journey: JourneyObservation
    ) -> None:
        """The stub's report log shows the selfie item before the image item."""
        kinds = [kind for kind, _item in primary_journey.report_items]

        assert kinds == ["selfie", "event_image"], (
            "the report order must follow the drain order, selfie before image\n"
            f"{_context(primary_journey)}"
        )


class TestE3TheReportReachesTheControlPlane:
    """E3 — the report is applied: terminal row, recounted counters, recorded derivative."""

    def test_the_report_is_signed_and_applied_with_the_observable_state(
        self, primary_journey: JourneyObservation
    ) -> None:
        """The stub applied both reports and the rows carry the terminal status."""
        image_id, selfie_id = _terminal_ids(primary_journey)
        event_id = str(primary_journey.identities.event_id)

        assert REPORT_PATH in primary_journey.stub_paths, (
            "the item verdict leaves the worker only through the report route (ADR-0004)\n"
            f"{_context(primary_journey)}"
        )
        assert dict(primary_journey.applied_by_kind) == {"selfie": 1, "event_image": 1}, (
            f"both arms must report exactly one item each\n{_context(primary_journey)}"
        )
        assert primary_journey.applied_by_event.get(event_id) == 2, (
            "the stub recounts the event's applied items, so both belong to one event\n"
            f"counters={dict(primary_journey.applied_by_event)} event={event_id}\n"
            f"{_context(primary_journey)}"
        )
        assert primary_journey.states.get(image_id) == "done"
        assert primary_journey.states.get(selfie_id) in TERMINAL_STATUSES, (
            "the selfie must be terminal too, whatever verdict the gate reached\n"
            f"{_context(primary_journey)}"
        )
        assert primary_journey.derivatives, (
            "the derivative stage must report completion through the stub\n"
            f"{_context(primary_journey)}"
        )
        assert len(primary_journey.derivative_objects) >= 1, (
            "the uploaded derivative must be observable in the thumbnails bucket\n"
            f"{_context(primary_journey)}"
        )


class TestE4TheIncrementalArmReportsNothing:
    """E4 — the incremental arm calls no report and writes no projection it cannot."""

    def test_a_non_atlas_server_refuses_the_search_and_leaves_the_profile_untouched(
        self, primary_journey: JourneyObservation
    ) -> None:
        """The refusal is the arm's terminal line: no watermark, no projection, no report.

        ``$vectorSearch`` is an Atlas stage, so the compose ``mongo:7`` refuses it
        and ``run_match`` never reaches its projection write (ADR-0007). The
        documented outcome is therefore a retryable ``vector_search_failed`` search
        failure, an item the scheduler reports as failed, and a profile row that
        the worker left exactly as the sweep put it.
        """
        profile = primary_journey.profile
        profile_id = primary_journey.seeded.ids.profile
        events = primary_journey.events()
        reported_ids = [str(item.get("id")) for _kind, item in primary_journey.report_items]
        refusals = [
            record
            for record in primary_journey.records
            if record.get("event") == "pipeline.match.failed"
        ]
        failures = [
            record for record in primary_journey.records if record.get("event") == ITEM_FAILED_EVENT
        ]

        assert profile is not None, (
            f"the incremental arm must leave the profile row in place\n{_context(primary_journey)}"
        )
        assert profile.get("lastMatchRunAt") == WATERMARK, (
            "the run writes its projection only after a successful search, so a "
            "refused search must leave the watermark at the seeded value ADR-0007 "
            f"lets the sweep advance; profile={profile}\n{_context(primary_journey)}"
        )
        assert profile.get("status") == "processing", (
            "a refused search must not advance the profile's status either; "
            f"profile={profile}\n{_context(primary_journey)}"
        )
        assert refusals, (
            "the search failure is the arm's own error line and the journey must "
            f"carry it\n{_context(primary_journey)}"
        )
        assert {str(record.get("code")) for record in refusals} == {"vector_search_failed"}, (
            "a non-Atlas server refuses the stage with the taxonomy's retryable "
            f"code (contract §10.3.3); got {[record.get('code') for record in refusals]}\n"
            f"{_context(primary_journey)}"
        )
        assert failures, (
            "the scheduler reports the failed item, which is how the arm's terminal "
            f"state is observable\n{_context(primary_journey)}"
        )
        assert {str(record.get("kind")) for record in failures} == {INCREMENTAL_KIND}, (
            "the failed item must be the incremental one and not an image or a "
            f"selfie; got {[record.get('kind') for record in failures]}\n"
            f"{_context(primary_journey)}"
        )
        assert "pipeline.match.done" not in events, (
            "a run the server refused must never also report itself complete; "
            f"events={events}\n{_context(primary_journey)}"
        )
        assert profile_id not in reported_ids, (
            "match_incremental has no report kind (ADR-0007): the profile must not be reported\n"
            f"reported={reported_ids}\n{_context(primary_journey)}"
        )


class TestE5ASigtermDrainsAndARestartResumes:
    """E5 — SIGTERM drains and exits 0; the restart resumes with no duplicate rows."""

    def test_a_sigterm_exits_zero_and_the_restart_resumes_the_remaining_items(
        self, stack: Stack, credentials: dict[str, str], request: pytest.FixtureRequest
    ) -> None:
        """The drained process exits 0, and the resumed run duplicates no face row."""
        identities = mint_identities()
        secret = secrets.token_hex(32)
        stub, stub_url = start_stub(stack, secret=secret)
        request.addfinalizer(stub.stop)
        seeded = seed_journey(
            stack.database,
            stack.store,
            queue=stack.queue,
            identities=identities,
            images=RESTART_ITEMS,
            include_selfie=False,
            include_incremental=False,
        )
        environment = journey_environment(
            stack,
            stub_url=stub_url,
            secret=secret,
            spool_dir=stack.monkeypatch_root / "spool",
            cache_dir=stack.monkeypatch_root / "model-cache",
            credentials=credentials,
            overrides=SERIAL_SETTINGS,
        )

        first = WorkerProcess(repo_root=stack.repo_root, environment=environment)
        first.start()
        first.wait_for_records(_is_completion, count=1, deadline_seconds=JOURNEY_DEADLINE_SECONDS)
        first_code = first.terminate(deadline_seconds=SHUTDOWN_DEADLINE_SECONDS)
        drained = decoded_records(first.lines)

        assert first_code == 0, (
            "a drained shutdown exits 0 (conventions §7); "
            f"got {first_code}\nlines={list(first.lines)[-20:]}\n"
            f"stderr={first.stderr_text[-4000:]!r}"
        )
        assert any(record.get("event") == DRAINED_LINE for record in drained), (
            "the drain emits its one worker.shutdown_drained line; "
            f"events={[record.get('event') for record in drained]}"
        )
        completed = len([record for record in drained if _is_completion(record)])
        assert completed < RESTART_ITEMS, (
            "the signal must arrive while work is still queued, or the restart has "
            f"nothing to resume: {completed} of {RESTART_ITEMS} items finished"
        )

        _sweep_abandoned(stack, identities)
        second = WorkerProcess(repo_root=stack.repo_root, environment=environment)
        second.start()
        second.wait_for_records(
            _is_completion,
            count=RESTART_ITEMS - completed,
            deadline_seconds=JOURNEY_DEADLINE_SECONDS,
        )
        second_code = second.terminate(deadline_seconds=SHUTDOWN_DEADLINE_SECONDS)

        rows = list(stack.database[EVENT_IMAGES].find({}))
        statuses = {str(row["_id"]): _status_of(row) for row in rows}
        faces = list(stack.database[IMAGE_FACES].find({}))
        keys = [(str(face.get("imageId")), int(str(face.get("faceIndex", 0)))) for face in faces]
        applied = stub.applied_by_kind

        assert second_code == 0, (
            f"the resumed process must also drain and exit 0; got {second_code}\n"
            f"stderr={second.stderr_text[-4000:]!r}"
        )
        assert len(rows) == RESTART_ITEMS, f"all seeded rows survive; got {len(rows)}"
        assert sorted(statuses.values()) == ["done"] * RESTART_ITEMS, (
            f"every seeded row is terminal after the restart; got {statuses}"
        )
        assert len(keys) == len(set(keys)), (
            f"the restart must not duplicate a face row: {len(keys)} rows, {len(set(keys))} keys"
        )
        assert applied.get("event_image") == RESTART_ITEMS, (
            f"each item reports once across both runs; got {dict(applied)}"
        )
        assert len(seeded.images) == RESTART_ITEMS


class TestE6TheStreamCarriesNoRedactedValue:
    """E6 — no secret, vector, object key, signed URL or low-level stack trace."""

    def test_the_scan_finds_a_planted_leak_and_the_journey_stream_is_clean(
        self, primary_journey: JourneyObservation
    ) -> None:
        """The scan is discriminating, and the journey's own stream carries no leak."""
        stream = primary_journey.stdout + primary_journey.stderr
        object_keys = primary_journey.seeded.object_keys
        secrets_used = (primary_journey.environment["INTERNAL_API_SECRET"],)
        embedding = ", ".join(f"{value:.6f}" for value in primary_journey.seeded.vector[:12])
        planted = (
            stream
            + "\n"
            + f'{{"event":"planted.secret","level":"info","value":"{secrets_used[0]}"}}\n'
            + f'{{"event":"planted.key","level":"info","objectKey":"{object_keys[0]}"}}\n'
            + f'{{"event":"planted.vector","level":"debug","embedding":[{embedding}]}}\n'
            + '{"event":"planted.url","level":"info","url":"http://127.0.0.1:9000/o.png'
            + '?X-Amz-Signature=0f&X-Amz-Credential=AK/20261203"}\n'
            + '{"event":"planted.trace","level":"info"}\n'
            + f"{TRACE_HEADER}:\n"
        )

        assert stream.strip(), "the journey captured no output at all"
        found = describe_leaks(planted, secrets=secrets_used, object_keys=object_keys)
        assert set(found) == {"secret", "object_key", "vector", "signed_url"}, (
            "the scan must find every planted category, or a clean journey proves "
            f"nothing; found={found}"
        )
        assert describe_traces(planted) == ("stack_trace_below_error",), (
            "the scan must find a trace written below error level"
        )

        events = set(primary_journey.events())
        missing = sorted({"pipeline.image.done", DRAINED_LINE} - events)
        selfie_verdicts = [event for event in events if event.startswith("pipeline.selfie")]
        assert missing == [] and selfie_verdicts, (
            "the scan only means something over a completed journey: it must carry both "
            "item verdicts and the drain line. "
            f"missing={missing} selfie={selfie_verdicts}\n{_context(primary_journey)}"
        )
        assert describe_leaks(stream, secrets=secrets_used, object_keys=object_keys) == (), (
            f"the journey stream leaks a redacted value:\n{stream[-4000:]}"
        )
        assert describe_traces(stream) == (), (
            f"the journey stream carries a stack trace below error level:\n{stream[-4000:]}"
        )


class TestE7TheJourneyStaysOnLoopback:
    """E7 — the socket guard is active and the only control plane is the local stub."""

    def test_the_guard_refuses_a_real_host_and_every_endpoint_is_loopback(
        self, primary_journey: JourneyObservation
    ) -> None:
        """An external connect is refused, and every configured endpoint is local."""
        with pytest.raises(NetworkAccessError):
            socket.create_connection((EXTERNAL_ADDRESS, 443), timeout=2)

        external = [
            name
            for name in ENDPOINT_VARIABLES
            if EXTERNAL_ADDRESS in primary_journey.environment[name]
            or "example." in primary_journey.environment[name]
        ]

        assert external == [], (
            f"the journey must configure no host outside loopback; these name one: {external}"
        )
        assert primary_journey.stub_paths, (
            "the control plane must be the local stub, and it recorded nothing\n"
            f"{_context(primary_journey)}"
        )
        assert set(primary_journey.stub_paths) <= DOCUMENTED_PATHS, (
            "the worker may call only the three documented routes; got "
            f"{sorted(set(primary_journey.stub_paths))}"
        )


class TestE8TheJourneyIsDeterministic:
    """E8 — two consecutive runs produce the same terminal state set for the same seed."""

    def test_two_runs_of_the_same_seed_produce_the_same_terminal_states(
        self, stack: Stack, credentials: dict[str, str]
    ) -> None:
        """Both runs end in the same terminal set, which is the seed's outcome."""
        identities = mint_identities()
        first = run_journey(
            stack,
            credentials=credentials,
            identities=identities,
            secrets=(secrets.token_hex(32),),
        )
        _reset(stack)
        second = run_journey(
            stack,
            credentials=credentials,
            identities=identities,
            secrets=(secrets.token_hex(32),),
        )
        image_id, selfie_id = _terminal_ids(first)

        assert first.states.get(image_id) == "done", (
            "run one must finish the seeded image, or there is no terminal set to "
            f"compare\n{_context(first)}"
        )
        assert first.states.get(selfie_id) in TERMINAL_STATUSES, (
            "run one must finish the seeded selfie, or there is no terminal set to "
            f"compare\n{_context(first)}"
        )
        assert first.states == second.states, (
            "the same seed must produce the same terminal state set, run to run\n"
            f"run1={dict(first.states)} run2={dict(second.states)}\n{_context(second)}"
        )


def _is_completion(record: Mapping[str, object]) -> bool:
    """Return whether one record is an arm's verdict line.

    Args:
        record: One decoded stdout record.

    Returns:
        ``True`` for the journey's completion events.

    """
    return str(record.get("event")) in ARM_COMPLETION_EVENTS


def _status_of(row: Mapping[str, object]) -> str:
    """Return one row's durable job status (schema §18.2).

    Args:
        row: The stored document.

    Returns:
        ``processing.status``, or an empty string when the row carries none.

    """
    processing = row.get("processing")
    if not isinstance(processing, Mapping):
        return ""
    return str(processing.get("status", ""))


def _sweep_abandoned(stack: Stack, identities: Identities) -> None:
    """Do the sweep's two durable effects on every row the first process abandoned.

    The sweep is the control plane's, not the worker's, so the journey performs it
    itself: the lease is expired, and the same pointer is delivered again. That is
    exactly the state the server's sweep leaves behind (contract §10.3.1).

    Args:
        stack: The stack the rows live in.
        identities: The tenant/event pair the rows belong to.

    """
    rows: list[Mapping[str, object]] = list(stack.database[EVENT_IMAGES].find({}))
    for row in rows:
        processing = row.get("processing")
        if _status_of(row) in TERMINAL_STATUSES or not isinstance(processing, Mapping):
            continue
        lease = processing.get("leaseExpiresAt")
        if lease is None:
            continue
        stack.database[EVENT_IMAGES].update_one(
            {"_id": row["_id"]},
            {"$set": {"processing.leaseExpiresAt": lease - timedelta(minutes=1)}},
        )
        envelope = build_queue_envelope(
            kind="event_image",
            id=str(row["_id"]),
            tenant_id=identities.tenant_id,
            event_id=identities.event_id,
            trace_id="trace-e2e-restart",
            space_key=SPACE_KEY,
            attempt=1,
        )
        stack.queue.push("q:image", envelope)


def _reset(stack: Stack) -> None:
    """Empty the stack between two runs of the same journey.

    Args:
        stack: The stack to empty.

    """
    reset_stack(stack)
