"""U7 and U10-U12 — the stage's key, its ordering, its failures and its one line.

Contract: `docs/API Contract.md` §10.3.2 (the derivative-complete route and its
strict body), §0.15 (an object key never crosses the wire) and §10.3.3 (the
taxonomy), plus `docs/CONVENTIONS.md` §1.2 (the worker's closed write surface: the
report is the only way a result leaves it), §2 (the report route decides the stored
status), §6.2 (one info line per item completion), §6.4 (the event names), §6.5 (an
object key and a signed URL never reach a line), §7 (every seam is injected), §8.1
(the taxonomy a failure is mapped into) and §9 (an object key is derived from a
validated hash and never trusted from a body). ADR-0013 D2 fixes the key grammar and
the classification the store already made, and ADR-0022 the orientation the media
guards applied before this stage sees a pixel.

The module under test is ``openpic_worker.pipeline.derivative``. The contract:

- ``generate_thumbnail(*, asset_id, content_hash, original_key, storage, derivatives,
  renderer, preset, logger) -> DerivativeOutcome`` is the one entry point. It
  downloads the original, renders through the injected ``ThumbnailRenderer``,
  uploads to the content-addressed key and only then reports the completion. The
  ``preset`` carries the two versions the report stamps, so a renderer and a preset
  the boot built from one configuration cannot disagree about what was produced.
- ``DerivativeOutcome`` is a frozen value: ``asset_id``, ``code`` (``None`` on
  success), ``retryable`` and ``byte_count`` (``None`` when nothing was uploaded).
- ``DerivativeReporter`` is the seam the completion is posted through; the shipped
  ``DerivativeClient`` satisfies it.
- ``ORIGINAL_LOCATION`` is ``originals`` and ``DERIVATIVE_LOCATION`` is
  ``thumbnails``; the key is built with ``build_derivative_key``, so a hash outside
  the 64-lowercase-hex grammar is refused before any I/O.

A derivative failure is best effort: the stage returns a classified outcome, writes
no report and never changes the item's own verdict, because the faces are the product
and the thumbnail is an optimisation.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from factories.images import solid_png, unreadable_jpeg
from fixtures.log_records import logged_text, records_for
from fixtures.thumbnail_builders import (
    CONTENT_TYPE_WEBP,
    PROCESSOR_VERSION,
    WATERMARK_VERSION,
    thumbnail_harness,
)
from openpic_worker.adapters.storage.keys import build_derivative_key
from openpic_worker.contracts.errors import ErrorCode
from openpic_worker.contracts.report import ReportOutcome
from openpic_worker.pipeline.derivative import (
    DERIVATIVE_LOCATION,
    ORIGINAL_LOCATION,
    generate_thumbnail,
)
from openpic_worker.pipeline.outcome import ItemResult, PipelineStatus, reduce_result
from openpic_worker.ports.storage import ObjectKeyRefused

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from fixtures.thumbnail_builders import ThumbnailHarness
    from openpic_worker.media.thumbnail import Thumbnail
    from openpic_worker.pipeline.derivative import DerivativeOutcome

pytestmark = pytest.mark.unit

#: The media asset the item names (schema §16.1).
ASSET_ID = "6704bb000000000000000301"

#: The asset's own content hash, in the 64 lowercase hex the schema stores.
CONTENT_HASH = "d3" * 32

#: The stored key the worker must write and report, derived server-side from the
#: asset's own hash (ADR-0013, ADR-0835 §2). Built by the builder, which is the
#: only spelling of the grammar, so a change there cannot silently break a spec.
OBJECT_KEY = build_derivative_key("thumbnails", CONTENT_HASH, "webp")

#: The one event a completed derivative is reported on (conventions §6.4).
REPORTED_EVENT = "media.derivative.reported"

#: The JPEG the fixture original is seeded as.
ORIGINAL_PAYLOAD = solid_png(1200, 900, (200, 120, 40))

#: The path the completion is posted to, so a line carrying it is a leak.
DERIVATIVE_ROUTE = "/internal/media/derivative-complete"


def _original_key(payload: bytes) -> str:
    """Return the ``images/`` key one seeded original lives under.

    Args:
        payload: The original's bytes.

    Returns:
        The content-addressed key the asset document would name.

    """
    return f"images/{hashlib.sha256(payload).hexdigest()}.png"


async def _run(
    harness: ThumbnailHarness,
    *,
    content_hash: str = CONTENT_HASH,
    original_key: str | None = None,
) -> DerivativeOutcome:
    """Run the stage once over the harness's seams.

    Args:
        harness: The stage's seams.
        content_hash: The asset's own content hash.
        original_key: The key to download, or the fixture original's own key.

    Returns:
        The classified outcome.

    """
    return await generate_thumbnail(
        asset_id=ASSET_ID,
        content_hash=content_hash,
        original_key=original_key if original_key is not None else _original_key(ORIGINAL_PAYLOAD),
        storage=harness.storage,
        derivatives=harness.derivatives,
        renderer=harness.renderer,
        preset=harness.preset,
        logger=harness.logger,
    )


def _seed(harness: ThumbnailHarness, payload: bytes = ORIGINAL_PAYLOAD) -> str:
    """Seed one original in the store and return its key.

    Args:
        harness: The stage's seams.
        payload: The original's bytes.

    Returns:
        The key the stage will download.

    """
    key = _original_key(payload)
    harness.storage.seed(ORIGINAL_LOCATION, key, payload)
    return key


def _body(harness: ThumbnailHarness) -> Mapping[str, object]:
    """Return the completion body the stage posted.

    Args:
        harness: The stage's seams.

    Returns:
        The decoded JSON object of the last posted request.

    """
    assert len(harness.transport.requests) == 1, (
        f"a successful run posts exactly one completion, got {len(harness.transport.requests)}"
    )
    body = json.loads(harness.transport.requests[0].content)
    assert isinstance(body, dict)
    return cast("Mapping[str, object]", body)


class ExplodingRenderer:
    """A render seam that fails the way a broken encoder would."""

    def render(self, raw: bytes) -> Thumbnail:
        """Refuse to render, so the stage has to classify an unmodelled failure.

        Args:
            raw: The bytes the stage handed over, which are never read.

        Raises:
            RuntimeError: Always, with a message that carries no key.

        """
        del raw
        message = "the encoder exploded"
        raise RuntimeError(message)


class TestTheObjectKey:
    """U7 — the key is the location plus the asset's own hash plus the format."""

    async def test_the_upload_key_is_the_thumbnails_prefix_and_the_assets_own_hash(
        self, tmp_path: Path
    ) -> None:
        """The store holds exactly one object, under the derived key."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.transport.answer(httpx.Response(200))
        _seed(harness)

        await _run(harness)

        assert harness.storage.keys(DERIVATIVE_LOCATION) == (OBJECT_KEY,), (
            "the derivative is written to `thumbnails/<asset hash>.webp`; got "
            f"{harness.storage.keys(DERIVATIVE_LOCATION)}"
        )
        put_calls = [call for call in harness.storage.calls if call[0] == "put"]
        assert put_calls == [("put", DERIVATIVE_LOCATION, OBJECT_KEY)]
        assert harness.storage.content_types == [CONTENT_TYPE_WEBP], (
            "the stored object's content type is the WebP one, which is what the "
            f"delivery Worker serves; got {harness.storage.content_types}"
        )

    async def test_a_hash_outside_the_grammar_is_refused_before_any_call(
        self, tmp_path: Path
    ) -> None:
        """A caller-supplied hash is never trusted: no download, no upload, no report."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        _seed(harness)

        with pytest.raises(ObjectKeyRefused) as error:
            await _run(harness, content_hash="../../etc/passwd")

        assert error.value.key_hash != ""
        assert harness.storage.calls == [], (
            "the key is derived before the original is downloaded, so a refused hash "
            f"costs nothing; the store saw {harness.storage.calls}"
        )
        assert harness.transport.requests == []

    async def test_the_report_carries_the_asset_hash_and_the_webp_format(
        self, tmp_path: Path
    ) -> None:
        """The body names the asset's own hash, so the server derives the same key."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.transport.answer(httpx.Response(200))
        _seed(harness)

        await _run(harness)

        body = _body(harness)
        assert body["contentHash"] == CONTENT_HASH
        assert body["format"] == "webp"
        assert body["derivative"] == "thumbnail"


class TestTheUploadPrecedesTheReport:
    """U10 — a report without an object is a lie, so the PUT happens first."""

    async def test_the_upload_precedes_the_completion_report(self, tmp_path: Path) -> None:
        """The one timeline reads download, upload, report — in that order."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.transport.answer(httpx.Response(200))
        _seed(harness)

        await _run(harness)

        assert harness.timeline == ["get", "put", "report"], (
            "the completion may only be posted once the object exists; the observed "
            f"order was {harness.timeline}"
        )


class TestTheFailureIsClassified:
    """U11 — a derivative failure is one classified outcome and never a report."""

    async def test_an_unreachable_original_is_download_failed_and_retryable(
        self, tmp_path: Path
    ) -> None:
        """A transient store failure is retried, and nothing is uploaded or reported."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.storage.fail_get(ErrorCode.download_failed, retryable=True)

        outcome = await _run(harness)

        assert outcome.code is ErrorCode.download_failed
        assert outcome.retryable is True
        assert outcome.byte_count is None
        assert ("put", DERIVATIVE_LOCATION, OBJECT_KEY) not in harness.storage.calls
        assert harness.transport.requests == []

    async def test_an_absent_original_keeps_the_stores_terminal_classification(
        self, tmp_path: Path
    ) -> None:
        """The store already classified an absent object: the stage passes it through."""
        harness = thumbnail_harness(spool_dir=tmp_path)

        outcome = await _run(harness, original_key=_original_key(ORIGINAL_PAYLOAD))

        assert outcome.code is ErrorCode.corrupt_image
        assert outcome.retryable is False
        assert harness.transport.requests == []

    async def test_unreadable_bytes_are_corrupt_image_and_terminal(self, tmp_path: Path) -> None:
        """Allow-listed magic and an unreadable body is terminal, and nothing is stored."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        unreadable = unreadable_jpeg()
        key = _seed(harness, unreadable)

        outcome = await _run(harness, original_key=key)

        assert outcome.code is ErrorCode.corrupt_image
        assert outcome.retryable is False
        assert harness.storage.keys(DERIVATIVE_LOCATION) == ()
        assert harness.transport.requests == []

    async def test_an_unexpected_encode_failure_is_internal_error_and_retryable(
        self, tmp_path: Path
    ) -> None:
        """An unmodelled exception is retryable, logged with ``err``, and never reported."""
        harness = thumbnail_harness(spool_dir=tmp_path, renderer=ExplodingRenderer())
        _seed(harness)

        outcome = await _run(harness)

        assert outcome.code is ErrorCode.internal_error
        assert outcome.retryable is True
        assert harness.storage.keys(DERIVATIVE_LOCATION) == ()
        assert harness.transport.requests == []
        failures = [record for record in harness.sink.records if record.level == "error"]
        assert len(failures) == 1, (
            "an unclassified failure is one `error` line with `err` (conventions §8); "
            f"the sink holds {len(failures)} error records"
        )
        assert failures[0].err is not None
        assert failures[0].err.get("type") == "RuntimeError"

    async def test_a_derivative_failure_does_not_change_the_event_image_verdict(
        self, tmp_path: Path
    ) -> None:
        """The faces are the product: the item's own verdict stays done."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        unreadable = unreadable_jpeg()
        key = _seed(harness, unreadable)
        verdict = ItemResult(kind="event_image", id=ASSET_ID, face_count=2, duration_ms=900)

        outcome = await _run(harness, original_key=key)
        item = reduce_result(verdict, attempts=1, max_attempts=3)

        assert outcome.code is ErrorCode.corrupt_image
        assert item.status is PipelineStatus.done, (
            "a missing thumbnail must not fail the image item; the faces were written "
            f"and the verdict is {item.status}"
        )
        assert item.item.outcome is ReportOutcome.done
        assert item.retry is False


class TestTheReportedFacts:
    """U6 and U9 — the report's numbers are the encoded file's, and the versions are configured."""

    async def test_the_report_carries_the_encoded_facts(self, tmp_path: Path) -> None:
        """Bytes and dimensions come from the stored file, not from the resize."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.transport.answer(httpx.Response(200))
        _seed(harness)

        await _run(harness)

        stored = harness.storage.payload(DERIVATIVE_LOCATION, OBJECT_KEY)
        body = _body(harness)
        assert body["bytes"] == len(stored), (
            "the reported byte count must be the object the store holds; reported "
            f"{body['bytes']}, stored {len(stored)}"
        )
        assert (body["width"], body["height"]) == (600, 450)
        assert body["assetId"] == ASSET_ID

    async def test_the_versions_are_stamped_from_the_preset(self, tmp_path: Path) -> None:
        """The processor and watermark versions are the configured ones."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.transport.answer(httpx.Response(200))
        _seed(harness)

        await _run(harness)

        body = _body(harness)
        assert body["processorVersion"] == PROCESSOR_VERSION
        assert body["watermarkVersion"] == WATERMARK_VERSION


class TestTheDerivativeLine:
    """U12 — one line names the asset, the variant and the size, and nothing secret."""

    async def test_the_completion_line_names_the_asset_the_variant_and_the_bytes(
        self, tmp_path: Path
    ) -> None:
        """The reported line is one info line with exactly the three documented facts."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.transport.answer(httpx.Response(200))
        _seed(harness)

        await _run(harness)

        stored = harness.storage.payload(DERIVATIVE_LOCATION, OBJECT_KEY)
        reported = records_for(harness.sink, REPORTED_EVENT)
        assert len(reported) == 1, "a completed derivative is one info line (conventions §6.2)"
        assert reported[0].level == "info"
        assert reported[0].model_extra == {
            "assetId": ASSET_ID,
            "derivative": "thumbnail",
            "bytes": len(stored),
        }

    async def test_no_object_key_and_no_signed_url_reach_a_line(self, tmp_path: Path) -> None:
        """The key, the asset hash and the signed route stay out of every record."""
        harness = thumbnail_harness(spool_dir=tmp_path)
        harness.transport.answer(httpx.Response(200))
        _seed(harness)

        await _run(harness)

        lines = logged_text(harness.sink)
        assert OBJECT_KEY not in lines, "an object key must never reach a log line (§6.5)"
        assert CONTENT_HASH not in lines, "the key's material is not a log field either"
        assert DERIVATIVE_ROUTE not in lines, "the signed URL stays out of a line (§6.5)"
        assert "sig=" not in lines
