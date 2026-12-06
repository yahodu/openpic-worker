"""U1, U2, U3, U5, U6, U7, U9, U10, U11, U12 and the retry budget — the selfie arm.

Contract: `docs/API Contract.md` §10.3.1 (the claim, the lease renewal and the
query vector as the input of the one ``$vectorSearch``), §10.3.2 (the ``selfie``
report item: ``quality``, ``liveness``, ``matchesCreated`` and
``matchRunStartedAt``) and §10.3.3 (the taxonomy, where ``liveness_failed`` is
terminal), the schema's §16.4 (the selfie document and its quality block), §17.2
(the registry row that fixes the space and the width), §17.3 (the stored vector is
BSON subtype 9 float32, L2-normalised on write) and §18.2 (the durable
``processing`` state), and `docs/CONVENTIONS.md` §1.2 (the closed write surface),
§6.2 (one ``info`` line per item completion), §6.3 (an item-scoped line names its
own envelope, and a report batch never mixes two), §6.5 (an embedding never
reaches a line), §7 (every seam injected; the attempt cap is the channel's) and §8
(a failure is classified, never swallowed), plus ADR-0014 (an unmeasured value is
absent and is never a pass), ADR-0018 D2 (the encoded vector) and ADR-0024 (an
engine contract breach is terminal).

The module under test is ``openpic_worker.pipeline.arms.selfie``. Its contract:

- ``run_selfie_item(envelope, *, wiring) -> ItemOutcome | None`` is the one entry
  point for one ``selfie`` envelope. ``None`` means the claim was lost — the
  documented silence of ``pipeline/claim.py`` — and nothing is reported.
- ``SelfieArmWiring`` is the frozen bundle of every collaborator: ``storage``,
  ``engine`` (the async ``detect``/``embed_batch`` seam), ``liveness`` (a stage
  answering ``SelfieReportLiveness``), ``model_set``, ``face_settings``, the
  repositories (``selfies``, ``media_assets``, ``profiles``), ``match`` (the
  ``MatchWiring`` ``pipeline.match.run_match`` is driven with), ``reports`` (a
  ``ReportBatcher``-shaped sink), ``channel`` (read once per item), ``clock``,
  ``rng``, ``settings``, ``logger`` and ``worker_id``.
- The stage order is fixed: claim, read the selfie, download the original,
  detect, **quality gate**, liveness, write the embedding and the space key, run
  the match, flush the report. The asset and profile reads are the extra reads
  the order tolerates.
- The quality gate runs on the detections and the decoded image, **before** any
  embedding: a photo the gate refuses spends no inference beyond the detector,
  writes no vector, runs no match and is reported ``failed`` with ``quality:
  {faceCount, accepted: false}``, ``error.code: quality_rejected`` and
  ``retryable: false`` — a verdict, not an exception and not a retry (ADR-0026).
  It logs one ``info`` line, ``pipeline.selfie.refused``, whose ``reason`` is
  ``no_face_detected`` (no face), ``multiple_faces`` (more than one) or
  ``low_quality`` (one face, refused).
- A liveness failure is reported on the ``failed`` arm as ``liveness_failed``
  with ``retryable: false``; the worker never marks it retryable, and it is
  attempted once. It logs one ``info`` line, ``pipeline.selfie.failed``, with
  ``code: liveness_failed`` and no face count, score or geometry. A liveness *adapter*
  failure (the seam raises instead of answering) is classified by
  ``classify_exception`` and reported as that code, never as a verdict; the
  liveness seam is not wrapped in the retry policy, so it is one attempt and no
  in-delivery delay (the GREEN card's binding note).
- Every stage that reaches an external system retries through
  ``runtime.retry.retry`` with one policy per item from
  ``build_retry_policy(*, live=channel.current, settings=settings)`` — the
  liveness seam excepted, per the bullet above.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import TYPE_CHECKING

import pytest
from bson import Binary
from factories import mongo as documents
from factories.inference import DIMENSIONS, SPACE_A
from fakes.mongo_store import touched_paths
from fixtures.log_records import logged_text, records_for
from fixtures.report_builders import answer
from fixtures.selfie_arm import (
    BRIGHT_RGB,
    DARK_RGB,
    INSIDE_BAND_RGB,
    LEASE_MINUTES,
    MAX_ATTEMPTS,
    QUALITY_ENV,
    RETRY_BASE_DELAY_MS,
    SELFIE_VECTOR_SENTINEL,
    TRACE_ID,
    WORKER_ID,
    SelfieHarness,
    SelfieScript,
    report_bodies,
    selfie_case,
    selfie_harness,
)
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.faces import EMBEDDING_SUBTYPE, encode_embedding
from openpic_worker.contracts.report import ReportOutcome, SelfieReportLiveness
from openpic_worker.logging.redaction import REDACTED
from openpic_worker.pipeline.arms.selfie import run_selfie_item
from openpic_worker.pipeline.outcome import PipelineStatus
from openpic_worker.ports.inference import InferenceContractError, InferenceTimeout
from openpic_worker.repositories.collections import IMAGE_FACES

if TYPE_CHECKING:
    from pathlib import Path

    from openpic_worker.pipeline.outcome import ItemOutcome

pytestmark = pytest.mark.unit

#: The one ``info`` line a completed item emits (conventions §6.4).
DONE_EVENT = "pipeline.selfie.done"

#: The one ``info`` line a quality refusal emits (ADR-0026): a verdict, not a fault.
REFUSED_EVENT = "pipeline.selfie.refused"

#: The one ``info`` line a selfie whose liveness check failed emits (ADR-0026).
FAILED_EVENT = "pipeline.selfie.failed"

#: The line the claim emits, one per claimed item (``pipeline/claim.py``).
CLAIMED_EVENT = "pipeline.item.claimed"

#: The line the report flush emits, one per posted batch.
FLUSHED_EVENT = "pipeline.report.flushed"

#: The match run's own completion line (``pipeline/match.py``, OP-174).
MATCH_DONE_EVENT = "pipeline.match.done"

#: The warn a lease-lost answer emits through the envelope's own client (§6.2).
LEASE_LOST_EVENT = "pipeline.lease_lost"

#: The seam's one retry line, at ``debug`` (conventions §6.2).
SCHEDULED_EVENT = "runtime.retry.scheduled"

#: The stage order the card fixes, minus the asset and profile reads and the renewal.
NAMED_STAGES = (
    "claim",
    "read",
    "download",
    "detect",
    "embed",
    "liveness",
    "embedding",
    "search",
    "upsert",
    "report",
)

#: The storage fake names the port's ``get_object`` as ``get``; the card calls the
#: stage a download, so the spec reads the semantic name.
_STAGE_LABEL = {"get": "download", "put": "upload"}

#: The exact wire keys a done selfie carries (contract §10.3.2).
DONE_KEYS = frozenset(
    {
        "kind",
        "id",
        "outcome",
        "quality",
        "liveness",
        "matchesCreated",
        "matchRunStartedAt",
        "durationMs",
    }
)

#: The exact wire keys a refused selfie carries: no liveness ran, no match ran.
REFUSED_KEYS = frozenset({"kind", "id", "outcome", "quality", "error", "durationMs"})

#: The exact wire keys a liveness failure carries: the gate passed, no match ran.
LIVENESS_FAILED_KEYS = frozenset(
    {"kind", "id", "outcome", "quality", "liveness", "error", "durationMs"}
)

#: The closed set of fields ``selfies`` may be written in (conventions §1.2).
SELFIE_WRITE_SURFACE = frozenset(
    {
        "embedding",
        "spaceKey",
        "processing.status",
        "processing.leaseExpiresAt",
        "processing.workerId",
        "processing.startedAt",
        "processing.attempts",
    }
)

#: The attempt ceiling a live-cap row starts from, below the fixture's own.
LOWER_CAP = 2

#: The attempt ceiling the channel is raised to between two items.
HIGHER_CAP = 4

#: The bound the hang guard waits, so a leaked supervised task fails instead of hanging.
ITEM_TIMEOUT_SECONDS = 10.0

#: The vector the engine answers for the one accepted face, encoded once here so a
#: re-delivery spec can seed an already-stored one.
STORED_VECTOR = encode_embedding(
    (*tuple(0.001 * (position + 1) for position in range(DIMENSIONS - 1)), SELFIE_VECTOR_SENTINEL),
    dimensions=DIMENSIONS,
)

#: A row the sweep already finished, so a re-delivery claims nothing.
FINISHED_PROCESSING = documents.build_processing(
    status="done", workerId=None, leaseExpiresAt=None, startedAt=None
)


async def _run(harness: SelfieHarness, index: int = 0) -> ItemOutcome | None:
    """Run one item's arm, bounded so a leaked supervised task cannot hang the suite.

    Args:
        harness: The items under test.
        index: The case to run.

    Returns:
        The verdict the arm answered, or ``None`` for a lost claim.

    Raises:
        AssertionError: When the item does not finish inside the bound.

    """
    try:
        async with asyncio.timeout(ITEM_TIMEOUT_SECONDS):
            return await run_selfie_item(harness.envelopes[index], wiring=harness.wirings[index])
    except TimeoutError as expired:
        message = (
            "the item did not finish: the arm must cancel and await its supervised lease "
            "task before it returns"
        )
        raise AssertionError(message) from expired


def _item(harness: SelfieHarness) -> dict[str, object]:
    """Return the one report item the control plane received.

    Args:
        harness: The item under test.

    Returns:
        The decoded item mapping of the single posted batch.

    """
    bodies = report_bodies(harness)
    assert len(bodies) == 1, f"one completed item posts exactly one report, got {len(bodies)}"
    items = bodies[0]["items"]
    assert isinstance(items, list)
    assert len(items) == 1, f"the batch carries the one item, got {len(items)}"
    item = items[0]
    assert isinstance(item, dict)
    return {str(key): value for key, value in item.items()}


def _error(item: dict[str, object]) -> dict[str, object]:
    """Return the item's error object, insisting it is present and shaped.

    Args:
        item: The decoded report item.

    Returns:
        The three-field error object.

    """
    error = item.get("error")
    assert isinstance(error, dict), f"a failed item states its error object; got {error!r}"
    return {str(key): value for key, value in error.items()}


class TestTheStageOrder:
    """U1 — the stages run in the documented order, and a lost claim stays silent."""

    async def test_the_stages_run_in_the_documented_order(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """Claim, read, download, detect, gate, liveness, write, match, report — once each."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        observed = [_STAGE_LABEL.get(stage, stage) for stage in harness.timeline]
        observed = [stage for stage in observed if stage in NAMED_STAGES]
        assert observed == list(NAMED_STAGES), (
            "the selfie arm's stage order is the card's, and the quality gate sits between "
            f"detection and liveness; the observed relative order was {observed}"
        )

    async def test_a_lost_claim_returns_none_and_reports_nothing(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A row another worker already finished is claimed by nobody and reported by nobody."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            item_overrides={"processing": FINISHED_PROCESSING},
        )

        outcome = await _run(harness)

        assert outcome is None, "a lost claim is silent: no verdict, no report"
        assert harness.transport.requests == []
        assert harness.engine.detects == 0
        assert harness.liveness.calls == 0


class TestTheQualityGate:
    """U2, U5 — the gate's verdicts, and the absence of every side effect it refuses."""

    @pytest.mark.parametrize(
        ("faces", "face_side", "blur", "image_rgb", "expected_count"),
        [
            (0, 200.0, 0.9, INSIDE_BAND_RGB, 0),
            (2, 200.0, 0.9, INSIDE_BAND_RGB, 2),
            (1, 40.0, 0.9, INSIDE_BAND_RGB, 1),
            (1, 200.0, 0.05, INSIDE_BAND_RGB, 1),
            (1, 200.0, 0.9, DARK_RGB, 1),
            (1, 200.0, 0.9, BRIGHT_RGB, 1),
            (1, 200.0, None, INSIDE_BAND_RGB, 1),
        ],
        ids=[
            "no-face",
            "two-faces",
            "largest-face-too-small",
            "blur-below-threshold",
            "too-dark",
            "too-bright",
            "blur-unmeasured",
        ],
    )
    async def test_a_refused_photo_writes_no_vector_and_runs_no_match(
        self,
        tmp_path: Path,
        worker_environment: dict[str, str],
        faces: int,
        face_side: float,
        blur: float | None,
        image_rgb: tuple[int, int, int],
        expected_count: int,
    ) -> None:
        """A gate refusal is a terminal verdict: no liveness, no vector, no match, no retry."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(faces=faces, face_side=face_side, blur=blur, image_rgb=image_rgb),
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        item = _item(harness)
        assert item["outcome"] == ReportOutcome.failed.value, (
            "a photo the gate refused is refused with a reason, never silently reported done; "
            f"got {item.get('outcome')!r}"
        )
        assert frozenset(item) == REFUSED_KEYS, (
            f"a refused selfie carries exactly {sorted(REFUSED_KEYS)}; got {sorted(item)}"
        )
        error = _error(item)
        assert error["retryable"] is False, (
            "a bad photograph never improves on a retry, so the refusal is terminal; got "
            f"{error.get('retryable')!r}"
        )
        assert error["code"] == "quality_rejected", (
            "a refusal carries its own taxonomy code (ADR-0026), so a corrupt image keeps "
            f"the corrupt_image signal to itself; got {error.get('code')!r}"
        )
        assert frozenset(error) == {"code", "message", "retryable"}, (
            "the refused item's error object is exactly the three wire fields of contract "
            f"§10.3.2; got {sorted(error)}"
        )
        assert item["quality"] == {"faceCount": expected_count, "accepted": False}, (
            "the reported quality carries the measured face count and the refusal; got "
            f"{item.get('quality')!r}"
        )
        assert "liveness" not in item, (
            "the gate runs before liveness, so a refused photo has no liveness verdict "
            "(ADR-0014: an unmeasured value is absent)"
        )
        assert harness.liveness.calls == 0, (
            f"a refused photo spends no liveness check; the seam saw {harness.liveness.calls}"
        )
        assert harness.engine.embeds == 0, (
            "the gate runs on the detections, so a refused photo spends no embedding; the "
            f"engine embedded {harness.engine.embeds} time(s)"
        )
        assert "embedding" not in harness.stored_selfie(), (
            "no vector at all for a rejected selfie; the row stored "
            f"{harness.stored_selfie().get('embedding')!r}"
        )
        assert harness.store.get_collection(IMAGE_FACES).aggregates == [], (
            "a refused selfie runs no vector search"
        )
        assert harness.matches() == (), "a refused selfie writes no match row"
        assert harness.clock.backoff_seconds() == [], (
            "a refusal is a verdict, not a failure, so it spends no retry budget; the clock "
            f"recorded {harness.clock.sleeps}"
        )
        assert records_for(harness.sink, SCHEDULED_EVENT) == []
        assert outcome is not None
        assert outcome.status is PipelineStatus.failed

    async def test_an_accepted_photo_reports_its_face_count_and_acceptance(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A photo inside every bound is accepted, with the measured count."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        item = _item(harness)
        assert item["outcome"] == ReportOutcome.done.value
        assert frozenset(item) == DONE_KEYS, (
            f"a done selfie carries exactly {sorted(DONE_KEYS)}; got {sorted(item)}"
        )
        assert item["quality"] == {"faceCount": 1, "accepted": True}, (
            f"the gate accepted the photo and says so; got {item.get('quality')!r}"
        )

    async def test_the_bounds_are_the_configured_ones(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The same face passes the gate when the configured minimum is lowered."""
        strict = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(face_side=40.0),
            quality_thresholds={**QUALITY_ENV, "SELFIE_MIN_FACE_PIXELS": "100"},
        )
        strict.transport.answer(answer(applied=1))
        lenient = selfie_harness(
            spool_dir=tmp_path / "lenient",
            environ=worker_environment,
            script=SelfieScript(face_side=40.0),
            quality_thresholds={**QUALITY_ENV, "SELFIE_MIN_FACE_PIXELS": "30"},
        )
        lenient.transport.answer(answer(applied=1))

        await _run(strict)
        await _run(lenient)

        assert _item(strict)["quality"] == {"faceCount": 1, "accepted": False}
        assert _item(lenient)["quality"] == {"faceCount": 1, "accepted": True}, (
            "the minimum face size is the configured value, not a literal in the arm; the "
            "same 40-pixel face must pass a 30-pixel minimum"
        )


class TestThePublishedVector:
    """U3 — the stored vector is the accepted face's, in the model's own space."""

    async def test_the_embedding_is_written_once_as_the_index_form(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """One face, one embedding call, one float32 subtype-9 vector in the row."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        assert harness.engine.embedded_counts == [1], (
            "the arm embeds exactly the one face the gate accepted; the engine was handed "
            f"{harness.engine.embedded_counts}"
        )
        stored = harness.stored_selfie()["embedding"]
        assert isinstance(stored, Binary), (
            "the selfie's embedding field is the encoded float32 payload, not a float list; "
            f"got {type(stored).__name__}"
        )
        assert stored.subtype == EMBEDDING_SUBTYPE, (
            f"the stored vector is BSON binary subtype {EMBEDDING_SUBTYPE}; got {stored.subtype}"
        )
        assert len(stored) == 4 * DIMENSIONS, (
            f"a {DIMENSIONS}-dimensional vector is {4 * DIMENSIONS} bytes; stored {len(stored)}"
        )

    async def test_the_space_key_is_the_models_own(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The row's space becomes the model set's space, not the uploaded one."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        assert harness.stored_selfie()["spaceKey"] == SPACE_A, (
            "the vector is written beside the space it is comparable in, which is the model "
            f"set's; got {harness.stored_selfie().get('spaceKey')!r}"
        )


class TestTheLivenessCheck:
    """U6 — the verdict is reported from the check, and a failure is terminal."""

    async def test_a_passed_check_is_reported_with_its_score(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The liveness object on the wire is the one the seam answered."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(verdict=SelfieReportLiveness(passed=True, score=0.91)),
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        item = _item(harness)
        assert harness.liveness.calls == 1
        assert item["liveness"] == {"passed": True, "score": 0.91}, (
            f"the reported liveness is the measured verdict; got {item.get('liveness')!r}"
        )

    async def test_a_failed_check_is_terminal_and_attempted_once(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A liveness refusal is ``liveness_failed`` with ``retryable: false``, one attempt."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(verdict=SelfieReportLiveness(passed=False, score=0.11)),
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        item = _item(harness)
        assert frozenset(item) == LIVENESS_FAILED_KEYS, (
            f"a liveness failure carries exactly {sorted(LIVENESS_FAILED_KEYS)}; got {sorted(item)}"
        )
        error = _error(item)
        assert error["code"] == ErrorCode.liveness_failed.value, (
            f"the refusal is reported as liveness_failed; got {error.get('code')!r}"
        )
        assert error["retryable"] is False, (
            "a liveness verdict is a property of the photograph, so the worker never marks it "
            f"retryable; got {error.get('retryable')!r}"
        )
        assert item["liveness"] == {"passed": False, "score": 0.11}
        assert item["quality"] == {"faceCount": 1, "accepted": True}, (
            "the photo passed the quality gate, so the quality verdict is still reported"
        )
        assert harness.liveness.calls == 1, (
            f"a liveness failure is attempted once, not retried; got {harness.liveness.calls}"
        )
        assert harness.engine.detects == 1, (
            "the whole delivery is one attempt for a terminal verdict; the engine saw "
            f"{harness.engine.detects} detections"
        )
        assert harness.clock.backoff_seconds() == [], (
            f"a terminal verdict awaits no delay; the clock recorded {harness.clock.sleeps}"
        )
        assert records_for(harness.sink, SCHEDULED_EVENT) == []
        assert "embedding" not in harness.stored_selfie(), (
            "the liveness stage runs before the vector write, so a rejected selfie stores no "
            "vector at all"
        )
        assert harness.store.get_collection(IMAGE_FACES).aggregates == []
        assert harness.matches() == ()
        assert outcome is not None
        assert outcome.status is PipelineStatus.failed


class TestTheClosedWriteSurface:
    """U7 — the arm writes only the closed selfie list; quality and liveness go on the wire."""

    async def test_the_arm_writes_only_the_closed_selfie_fields(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """No ``quality`` and no ``liveness`` write exists: the route owns those."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        touched = touched_paths(harness.store)
        written = {path for collection, path in touched if collection == "selfies"}
        assert written <= SELFIE_WRITE_SURFACE, (
            "the closed work-item surface of conventions §1.2 is embedding, spaceKey and the "
            f"processing lease fields; the arm also wrote {sorted(written - SELFIE_WRITE_SURFACE)}"
        )
        assert {"embedding", "spaceKey"} <= written, (
            f"the run must publish the vector and its space; it wrote {sorted(written)}"
        )
        assert not any(path.startswith(("quality", "liveness")) for path in written), (
            "quality and liveness reach the row only through the report route, so a direct "
            f"write is a race the server cannot arbitrate; the arm wrote {sorted(written)}"
        )


class TestTheCompletionLine:
    """U9 — one ``info`` line per selfie, naming every field the dictionary declares."""

    async def test_one_done_line_carries_the_envelopes_own_facts(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """Exactly one ``pipeline.selfie.done``, and no per-stage info line."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        done = records_for(harness.sink, DONE_EVENT)
        assert len(done) == 1, f"one completion line per selfie; got {len(done)} for one item"
        line = done[0]
        assert line.level == "info"
        assert line.kind == "selfie"
        assert line.item_id == harness.envelope.id
        assert line.attempt == 1, f"the line names the claimed attempt; got {line.attempt!r}"
        assert line.duration_ms is not None and line.duration_ms >= 0
        assert line.trace_id == TRACE_ID, (
            "the line is written through the process logger's trace context, so it carries "
            f"the envelope's trace; got {line.trace_id!r}"
        )
        assert line.worker_id == WORKER_ID, (
            f"the line names the worker that ran the item; got {line.worker_id!r}"
        )
        assert line.tenant_id == harness.cases[0].tenant_id
        assert line.event_id == harness.cases[0].event_id
        info_events = [record.event for record in harness.sink.records if record.level == "info"]
        assert set(info_events) == {
            CLAIMED_EVENT,
            DONE_EVENT,
            FLUSHED_EVENT,
            MATCH_DONE_EVENT,
        }, (
            "an info line is a lifecycle fact, never a stage: a per-stage info line is the "
            "noise conventions §6.2 forbids, and the match run names its own completion "
            f"(OP-174); the run emitted {sorted(set(info_events))}"
        )


class TestTheVerdictLine:
    """F2 — a refused item logs one refusal line; a liveness failure logs one failed line."""

    @pytest.mark.parametrize(
        ("script", "expected_count", "expected_reason"),
        [
            (SelfieScript(faces=0), 0, "no_face_detected"),
            (SelfieScript(faces=2), 2, "multiple_faces"),
            (SelfieScript(faces=1, face_side=40.0), 1, "low_quality"),
        ],
        ids=["no-face", "two-faces", "one-face-refused"],
    )
    async def test_a_refused_selfie_logs_one_refused_line_with_its_reason(
        self,
        tmp_path: Path,
        worker_environment: dict[str, str],
        script: SelfieScript,
        expected_count: int,
        expected_reason: str,
    ) -> None:
        """The refusal names its reason and face count, and never claims a done or a match."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment, script=script)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        refused = records_for(harness.sink, REFUSED_EVENT)
        assert len(refused) == 1, (
            f"one refusal line per refused item; got {len(refused)}: "
            f"{[record.event for record in harness.sink.records]}"
        )
        line = refused[0]
        assert line.level == "info", (
            "a verdict is not a fault, so the refusal is an info line and never an error; got "
            f"{line.level!r}"
        )
        assert (line.trace_id, line.worker_id) == (TRACE_ID, WORKER_ID), (
            "the refusal is written through the envelope's own logger, so it carries the "
            f"process trace and the worker id; got {(line.trace_id, line.worker_id)!r}"
        )
        assert line.kind == "selfie"
        assert line.item_id == harness.envelope.id
        assert line.attempt == 1, f"the line names the claimed attempt; got {line.attempt!r}"
        assert line.duration_ms is not None and line.duration_ms >= 0
        case = harness.cases[0]
        assert (line.tenant_id, line.event_id) == (case.tenant_id, case.event_id), (
            "an item-scoped line names the envelope its own item came from; got "
            f"{(line.tenant_id, line.event_id)!r}"
        )
        fields = line.model_dump(exclude_none=True)
        assert fields.get("reason") == expected_reason, (
            "the refusal's reason is derived from the measured faces: none, several, or one "
            "photograph that cannot be used; got "
            f"{fields.get('reason')!r} for {expected_count} face(s)"
        )
        assert fields.get("faceCount") == expected_count, (
            f"the line carries the measured face count; got {fields.get('faceCount')!r}"
        )
        info_events = [record.event for record in harness.sink.records if record.level == "info"]
        assert set(info_events) == {CLAIMED_EVENT, REFUSED_EVENT, FLUSHED_EVENT}, (
            "a refused item logs its claim, its own refusal and the report flush, and no "
            f"completion line; the run emitted {sorted(set(info_events))}"
        )
        assert records_for(harness.sink, DONE_EVENT) == [], (
            "a refused item is never done; a done line here would set the profile ready"
        )
        assert records_for(harness.sink, MATCH_DONE_EVENT) == [], (
            "the gate runs before the match, so a refused selfie names no match run"
        )
        assert [record.event for record in harness.sink.records if record.level == "error"] == [], (
            "a refusal is a verdict, not a fault: no line of it is an error"
        )

    async def test_a_liveness_failure_logs_one_failed_line_with_its_code(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The failed verdict names its code, and no face count, score or geometry."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(verdict=SelfieReportLiveness(passed=False, score=0.11)),
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        failed = records_for(harness.sink, FAILED_EVENT)
        assert len(failed) == 1, (
            f"one failed line per liveness failure; got {len(failed)}: "
            f"{[record.event for record in harness.sink.records]}"
        )
        line = failed[0]
        assert line.level == "info", (
            "a liveness verdict is not a fault, so the failure is an info line and never an "
            f"error; got {line.level!r}"
        )
        assert (line.trace_id, line.worker_id) == (TRACE_ID, WORKER_ID), (
            "the failed line is written through the envelope's own logger, so it carries the "
            f"process trace and the worker id; got {(line.trace_id, line.worker_id)!r}"
        )
        assert line.kind == "selfie"
        assert line.item_id == harness.envelope.id
        assert line.attempt == 1, f"the line names the claimed attempt; got {line.attempt!r}"
        assert line.duration_ms is not None and line.duration_ms >= 0
        case = harness.cases[0]
        assert (line.tenant_id, line.event_id) == (case.tenant_id, case.event_id), (
            "an item-scoped line names the envelope its own item came from; got "
            f"{(line.tenant_id, line.event_id)!r}"
        )
        fields = line.model_dump(exclude_none=True)
        assert fields.get("code") == "liveness_failed", (
            f"the failed line names its taxonomy code; got {fields.get('code')!r}"
        )
        assert set(fields) == {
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
            "code",
            "durationMs",
        }, (
            "the failed line's dump is exactly these twelve fields: the envelope it came "
            "from, its classification and its timing, and no measurement — no face count, "
            "score, geometry, accepted, modelKeys or quality. A later card that wants a new "
            "field here must grow this enumeration and this spec together; got "
            f"{sorted(fields)}"
        )
        info_events = [record.event for record in harness.sink.records if record.level == "info"]
        assert set(info_events) == {CLAIMED_EVENT, FAILED_EVENT, FLUSHED_EVENT}, (
            "a liveness-failed item logs its claim, its own failure and the report flush, and "
            f"no completion line; the run emitted {sorted(set(info_events))}"
        )
        assert records_for(harness.sink, DONE_EVENT) == [], (
            "a liveness failure is never done; a done line here would set the profile ready"
        )
        assert records_for(harness.sink, MATCH_DONE_EVENT) == [], (
            "the liveness stage runs before the match, so a failed check names no match run"
        )
        assert [record.event for record in harness.sink.records if record.level == "error"] == [], (
            "a liveness verdict is not a fault: no line of it is an error"
        )


class TestTheLivenessAdapterFailure:
    """F7 — a raising liveness seam is classified, never mistaken for a verdict."""

    @pytest.mark.parametrize(
        ("failure", "expected_code"),
        [
            (InferenceTimeout("the liveness model did not answer"), ErrorCode.inference_timeout),
            (RuntimeError("something nobody modelled"), ErrorCode.internal_error),
        ],
        ids=["timeout", "unclassified"],
    )
    async def test_a_raising_liveness_seam_is_classified_on_the_failed_arm(
        self,
        tmp_path: Path,
        worker_environment: dict[str, str],
        failure: BaseException,
        expected_code: ErrorCode,
    ) -> None:
        """The adapter's own exception maps into the taxonomy, and no verdict is invented."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(liveness_failure=failure),
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        item = _item(harness)
        assert frozenset(item) == REFUSED_KEYS, (
            "the seam raised instead of answering, so the item carries no liveness object, no "
            f"matchesCreated and no match start; got {sorted(item)}"
        )
        error = _error(item)
        assert error["code"] == expected_code.value, (
            "a liveness adapter failure is classified by conventions §8, never reported as the "
            f"liveness_failed verdict; got {error.get('code')!r}"
        )
        assert error["retryable"] is expected_code.retryable, (
            f"the retryable flag is the taxonomy's for {expected_code.value}; got "
            f"{error.get('retryable')!r}"
        )
        assert harness.liveness.calls == 1, (
            "the liveness seam is not wrapped in the retry policy (the GREEN card's binding note), "
            "so an adapter failure is one attempt; the seam saw "
            f"{harness.liveness.calls}"
        )
        assert harness.clock.backoff_seconds() == [], (
            "an unwrapped liveness failure awaits no in-delivery delay; the retryable flag on "
            f"the report is the scheduler's, not this stage's; clock {harness.clock.sleeps}"
        )
        assert "embedding" not in harness.stored_selfie(), (
            "the liveness stage runs before the vector write, so no vector lands for an item "
            "that never proved a live face"
        )
        assert harness.store.get_collection(IMAGE_FACES).aggregates == [], (
            "a failed liveness stage runs no vector search"
        )
        assert harness.matches() == (), "a failed liveness stage writes no match row"
        assert outcome is not None


class TestTheBiometricBan:
    """U10 — no line ever carries the vector, in any shape (§6.5)."""

    async def test_the_arm_emits_no_vector_in_any_form(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The engine's vector never reaches a recorded line, raw or encoded."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        text = logged_text(harness.sink)
        assert f"{SELFIE_VECTOR_SENTINEL}" not in text, (
            "a raw engine vector element reached a log line; the embedding is biometric data "
            "(conventions §6.5)"
        )
        for record in harness.sink.records:
            for name, value in record.model_dump(exclude_none=True).items():
                assert not (isinstance(value, (list, tuple)) and len(value) >= DIMENSIONS), (
                    f"the line {record.event!r} carries a full vector under {name!r}"
                )
                assert not (isinstance(value, bytes) and len(value) >= 4 * DIMENSIONS), (
                    f"the line {record.event!r} carries a full payload under {name!r}"
                )

    async def test_the_port_masks_the_stored_form_and_the_float_list(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The two shapes the arm holds — the encoded payload and the float list — are masked."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        measured = [0.5 for _ in range(DIMENSIONS - 1)]
        measured.append(SELFIE_VECTOR_SENTINEL)

        harness.process_logger.info("spec.vector", stored=STORED_VECTOR, measured=measured)

        line = records_for(harness.sink, "spec.vector")[0].model_dump(exclude_none=True)
        assert line["stored"] == REDACTED, (
            f"the stored payload is masked at the port; got {type(line['stored']).__name__}"
        )
        assert line["measured"] == REDACTED, (
            "a float list of the model's width is a vector, whatever its name; got "
            f"{line['measured']!r}"
        )


class TestTheDuplicateDelivery:
    """U11 — a terminal row is never claimed twice, so the vector is written once."""

    async def test_an_already_done_selfie_is_skipped_without_a_second_write(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The claim predicate excludes ``done``, so no vector, no match and no report."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            item_overrides={"processing": FINISHED_PROCESSING, "embedding": STORED_VECTOR},
        )

        outcome = await _run(harness)

        assert outcome is None, "a finished selfie is not claimed a second time"
        assert harness.stored_selfie()["embedding"] == STORED_VECTOR, (
            "the stored vector is written exactly once; a second delivery must not touch it"
        )
        assert harness.engine.detects == 0
        assert harness.transport.requests == [], "a lost claim reports nothing"
        assert records_for(harness.sink, CLAIMED_EVENT) == []


class TestTheLeaseSupervision:
    """The arm runs under the lease guard, so a reclaimed row is never written to."""

    async def test_the_lease_cadence_wait_is_requested_for_a_normal_item(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The guard awaits a third of the configured window on the injected clock."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        assert LEASE_MINUTES * 60 / 3 in harness.clock.sleeps, (
            "the renewal cadence is ``leaseMinutes / 3`` awaited on the injected clock; "
            f"the clock recorded the delays {harness.clock.sleeps}"
        )

    async def test_the_arm_leaves_no_supervised_task_behind(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """When the item ends, the parked renewal task is cancelled and awaited."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        leftover = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        assert leftover == [], (
            "the arm cancels and awaits its supervised task before returning, so a "
            f"finished item leaks no renewal; {len(leftover)} task(s) survived: "
            f"{[task.get_name() for task in leftover]}"
        )


class TestTheMatchRun:
    """U12 — the report carries the instant the match captured before its query."""

    async def test_the_report_carries_the_match_run_start_instant(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The stored run start and the reported ``matchRunStartedAt`` are one instant."""
        harness = selfie_harness(
            spool_dir=tmp_path, environ=worker_environment, clock_step_seconds=60.0
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        item = _item(harness)
        rows = harness.matches()
        assert len(rows) == 1, f"the accepted selfie's search wrote one match row; got {len(rows)}"
        recorded = rows[0]["createdAt"]
        assert isinstance(recorded, datetime)
        value = item["matchRunStartedAt"]
        assert isinstance(value, str), (
            f"the report carries an RFC 3339 instant; got {type(value).__name__}"
        )
        reported = datetime.fromisoformat(value.replace("Z", "+00:00"))
        assert reported == recorded, (
            "the report carries the run start instant the match captured before its query, "
            f"never a fresh read when the report was built; stored {recorded!r}, reported "
            f"{reported!r}"
        )
        assert item["matchesCreated"] == 1, (
            f"the report states the rows the run inserted; got {item.get('matchesCreated')!r}"
        )


class TestTheRetryBudget:
    """The retry seam: a retryable fault spends the live cap, a terminal one is one attempt."""

    async def test_a_retryable_download_is_attempted_the_live_cap_times(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A failing download is attempted three times, with two awaited delays."""
        harness = selfie_harness(
            spool_dir=tmp_path, environ=worker_environment, max_attempts=MAX_ATTEMPTS
        )
        harness.transport.answer(answer(applied=1))
        for _ in range(MAX_ATTEMPTS):
            harness.storage.fail_get(ErrorCode.download_failed, retryable=True)

        outcome = await _run(harness)

        downloads = [call for call in harness.storage.calls if call[0] == "get"]
        assert len(downloads) == MAX_ATTEMPTS, (
            f"the cap is {MAX_ATTEMPTS} attempts in one delivery; the store saw {len(downloads)}"
        )
        assert harness.clock.backoff_seconds() == [
            RETRY_BASE_DELAY_MS / 1000,
            RETRY_BASE_DELAY_MS * 2 / 1000,
        ], (
            "the delays are the policy's own, awaited through the injected clock; got "
            f"{harness.clock.backoff_seconds()}"
        )
        scheduled = records_for(harness.sink, SCHEDULED_EVENT)
        assert len(scheduled) == MAX_ATTEMPTS - 1, (
            f"one debug line per retry, never one per attempt; got {len(scheduled)} lines"
        )
        error = _error(_item(harness))
        assert error["code"] == ErrorCode.download_failed.value
        assert error["retryable"] is True
        assert outcome is not None
        assert outcome.status is PipelineStatus.queued, (
            f"a retryable failure with budget left is queued, not failed; got {outcome.status}"
        )

    async def test_a_retryable_detect_is_retried_on_the_policy(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """An inference timeout is retryable, so the detector is asked the live cap times."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            max_attempts=MAX_ATTEMPTS,
            script=SelfieScript(detect_failure=InferenceTimeout("the detector did not answer")),
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        assert harness.engine.detects == MAX_ATTEMPTS, (
            f"a retryable detect is attempted {MAX_ATTEMPTS} times; got {harness.engine.detects}"
        )
        assert harness.clock.backoff_seconds() == [
            RETRY_BASE_DELAY_MS / 1000,
            RETRY_BASE_DELAY_MS * 2 / 1000,
        ]
        error = _error(_item(harness))
        assert error["code"] == ErrorCode.inference_timeout.value
        assert error["retryable"] is True

    async def test_a_retryable_embed_is_retried_on_the_policy(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """An embedding that fails retryably is re-attempted on the live cap, in one delivery."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            max_attempts=MAX_ATTEMPTS,
            script=SelfieScript(
                embed_failure=InferenceTimeout("the recognition model did not answer")
            ),
        )
        harness.transport.answer(answer(applied=1))

        await _run(harness)

        assert harness.engine.embeds == MAX_ATTEMPTS, (
            f"a retryable embed is attempted {MAX_ATTEMPTS} times; got {harness.engine.embeds}"
        )
        assert harness.engine.detects == 1, (
            "the detector's own stage succeeded, so only the failing embed spends the "
            f"budget; the engine saw {harness.engine.detects} detections"
        )
        assert harness.clock.backoff_seconds() == [
            RETRY_BASE_DELAY_MS / 1000,
            RETRY_BASE_DELAY_MS * 2 / 1000,
        ]
        error = _error(_item(harness))
        assert error["code"] == ErrorCode.inference_timeout.value
        assert error["retryable"] is True

    async def test_a_contract_breach_is_terminal_on_the_first_attempt(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """An engine contract breach is one attempt, no delay and no retry line."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(
                detect_failure=InferenceContractError("the detector answered a bad layout")
            ),
        )
        harness.transport.answer(answer(applied=1))

        outcome = await _run(harness)

        assert harness.engine.detects == 1, (
            "a terminal fault is not retried inside the delivery; the engine saw "
            f"{harness.engine.detects} attempts"
        )
        assert harness.clock.backoff_seconds() == []
        assert records_for(harness.sink, SCHEDULED_EVENT) == []
        error = _error(_item(harness))
        assert error["code"] == ErrorCode.internal_error.value
        assert error["retryable"] is False
        assert outcome is not None
        assert outcome.status is PipelineStatus.failed

    async def test_the_attempt_cap_is_the_live_value(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """Raising ``maxAttempts`` in the channel changes the next item's attempt count."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            max_attempts=LOWER_CAP,
            script=SelfieScript(detect_failure=InferenceTimeout("the detector is still unhappy")),
        )
        harness.transport.answer(answer(applied=1))
        harness.transport.answer(answer(applied=1))

        await _run(harness)
        first = harness.engine.detects
        harness.requeue()
        harness.set_max_attempts(HIGHER_CAP)
        await _run(harness)
        second = harness.engine.detects - first

        assert (first, second) == (LOWER_CAP, HIGHER_CAP), (
            "the budget is rebuilt from the live answer for every item; the observed attempt "
            f"counts were {(first, second)}"
        )

    async def test_a_cancelled_item_is_not_retried(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A cancellation makes one attempt and propagates out of the arm."""
        harness = selfie_harness(
            spool_dir=tmp_path,
            environ=worker_environment,
            script=SelfieScript(detect_failure=asyncio.CancelledError()),
        )

        with pytest.raises(asyncio.CancelledError):
            await _run(harness)

        assert harness.engine.detects == 1, (
            "the seam never catches a cancellation, and the arm must not wrap it; the engine "
            f"saw {harness.engine.detects} attempts"
        )
        assert harness.transport.requests == [], "a cancelled item reports nothing"


class TestTheReportBinding:
    """Conventions §6.3 — one client and batcher per envelope, bound to its ids."""

    async def test_a_lost_lease_is_one_warn_on_the_envelopes_own_logger(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """A lease-lost answer warns once, names the item, and never raises out of the arm."""
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment)
        harness.transport.answer(answer(applied=0, lease_lost=1))

        outcome = await _run(harness)

        assert outcome is not None, "a lease-lost answer is a warn, never a crash"
        warns = records_for(harness.sink, LEASE_LOST_EVENT)
        assert len(warns) == 1, (
            "one warn per lost id, so a one-item batch makes one line; got "
            f"{len(warns)}: {[record.event for record in harness.sink.records]}"
        )
        record = warns[0]
        assert record.level == "warn"
        assert record.item_id == harness.envelope.id
        case = harness.cases[0]
        assert record.tenant_id == case.tenant_id, (
            "the warn is written through the envelope's own client, so it names that "
            f"envelope's tenant; got {record.tenant_id!r}"
        )
        assert record.event_id == case.event_id

    async def test_two_selfie_envelopes_each_name_their_own_ids(
        self, tmp_path: Path, worker_environment: dict[str, str]
    ) -> None:
        """The high-priority drain claims two selfies, and no batch or line mixes them."""
        cases = (selfie_case("alpha"), selfie_case("beta"))
        harness = selfie_harness(spool_dir=tmp_path, environ=worker_environment, cases=cases)
        harness.transport.answer(answer(applied=1))
        harness.transport.answer(answer(applied=1))

        for index in range(len(cases)):
            await _run(harness, index)

        bodies = report_bodies(harness)
        assert len(bodies) == len(cases), (
            f"one batch per envelope, never a mixed one; got {len(bodies)} batches"
        )
        for case, body in zip(cases, bodies, strict=True):
            items = body["items"]
            assert isinstance(items, list)
            assert {item["id"] for item in items} == {case.selfie_id}, (
                "a report batch never mixes two envelopes; batch "
                f"{[item['id'] for item in items]} is not the {case.selfie_id} item alone"
            )

        done = records_for(harness.sink, DONE_EVENT)
        assert len(done) == len(cases)
        by_item = {record.item_id: record for record in done}
        for case in cases:
            record = by_item[case.selfie_id]
            assert (record.tenant_id, record.event_id) == (case.tenant_id, case.event_id), (
                "an item-scoped line names the envelope its own work item came from, never a "
                f"sibling's; {case.selfie_id} carried "
                f"{(record.tenant_id, record.event_id)}"
            )
