"""U7 and U8 — the derivative-complete client: ten strict fields, an opaque handle.

Contract: `docs/API Contract.md` §10.3.2 (``POST
/internal/media/derivative-complete``: ``assetId``, ``derivative``,
``objectKeyRef``, ``bytes``, ``width``, ``height``, ``format``,
``processorVersion``, ``watermarkVersion``, ``contentHash``) and §0.15 (an object
key never crosses the wire: the stored key is derived server-side from the
asset's own hash), `docs/CONVENTIONS.md` §1.3 and §3 (every transport, clock and
generator is injected), §6.5 (a presigned URL, an object key and a handle stay out
of a log line) and §7 (every call carries a timeout).

The shipped route validates the body with ``z.strictObject`` and refuses a
``contentHash`` that disagrees with the stored asset
(``openpic-webapp`` ``apps/web/src/app/api/v1/internal/media/derivative-complete/route.ts``),
so the body is pinned key for key: an unknown key is a contract violation and a
wrong hash is a refused completion.

The module under test is ``openpic_worker.adapters.api.derivative``. The contract
it pins:

- ``DerivativeClient(*, client: InternalApiClient, logger: Logger, refs: Random)``
  owns the derivative route. ``report(*, asset_id, derivative, object_key,
  content_hash, byte_count, width, height, format, processor_version,
  watermark_version)`` builds the strict body and posts it through the signed
  transport; the route answers no body, so the call returns ``None``.
- ``objectKeyRef`` is a correlation id drawn from the injected generator. It is
  not the key, it is not derived from the key, and it never reaches a log line.
- The one ``info media.derivative.reported`` line names the asset id and the
  variant only; the object key and the handle stay out of every line.

The module does not exist yet: this file is the specification the implementation
is written against (conventions §2, RED).
"""

from __future__ import annotations

import json
from typing import cast

import httpx
import pytest
from fixtures.api_values import TIMEOUT_MS, WORKER_ID
from fixtures.derivative_builders import DERIVATIVE_URL, derivative_harness
from fixtures.log_records import logged_text, records_for
from openpic_worker.adapters.storage.keys import build_derivative_key
from openpic_worker.contracts.derivative import DerivativeFormat, DerivativeKind

pytestmark = pytest.mark.unit

#: Two media assets the worker completes a derivative for.
ASSET_ID = "6704bb000000000000000301"
OTHER_ASSET_ID = "6704bb000000000000000302"

#: The asset's own content hash, in the 64 lowercase hex of schema §16.1.
CONTENT_HASH = "d3" * 32
OTHER_CONTENT_HASH = "e4" * 32

#: The stored keys the worker wrote, derived server-side as ``<location>/<hash>.<fmt>``
#: (ADR-0013 grammar: ``thumbnails/<64-hex>.webp``). Built by the builder, which is
#: the only spelling of the grammar, so a change there cannot silently break a spec.
OBJECT_KEY = build_derivative_key("thumbnails", CONTENT_HASH, "webp")
OTHER_OBJECT_KEY = build_derivative_key("thumbnails", OTHER_CONTENT_HASH, "webp")

#: The ten keys the route's ``z.strictObject`` accepts, in contract §10.3.2 order.
DERIVATIVE_FIELDS: frozenset[str] = frozenset(
    {
        "assetId",
        "derivative",
        "objectKeyRef",
        "bytes",
        "width",
        "height",
        "format",
        "processorVersion",
        "watermarkVersion",
        "contentHash",
    }
)

#: The one event this client emits; the transport keeps its own ``internal_api.call``.
REPORTED_EVENT = "media.derivative.reported"

#: The reported derivative's measured facts.
BYTE_COUNT = 48_120
WIDTH = 600
HEIGHT = 900
PROCESSOR_VERSION = 3
WATERMARK_VERSION = 2


def _body(request: httpx.Request) -> dict[str, object]:
    """Return one posted body as the mapping the server will parse.

    Args:
        request: The request the client sent.

    Returns:
        The decoded JSON object.

    """
    body = json.loads(request.content)
    assert isinstance(body, dict)
    return cast("dict[str, object]", body)


def _reported_key(body: dict[str, object]) -> str:
    """Return the ``objectKeyRef`` a body carries.

    Args:
        body: The decoded body.

    Returns:
        The opaque handle the worker sent.

    """
    handle = body["objectKeyRef"]
    assert isinstance(handle, str)
    return handle


class TestDerivativeBody:
    """U7 — the body is exactly the ten strict fields, and carries no storage key.

    The route's ``z.strictObject`` refuses an unknown key, and its hash check
    refuses a body whose ``contentHash`` is not the asset's: the worker may not
    choose the key's material (ADR-0835 §2).
    """

    async def test_the_body_is_exactly_the_ten_documented_fields(self) -> None:
        """No field is missing and no field is invented."""
        harness = derivative_harness()
        harness.transport.answer(httpx.Response(200))

        await harness.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        body = _body(harness.transport.requests[0])
        assert set(body) == DERIVATIVE_FIELDS, (
            "the derivative body is a strict object; "
            f"missing={sorted(DERIVATIVE_FIELDS - set(body))}, "
            f"unexpected={sorted(set(body) - DERIVATIVE_FIELDS)}"
        )
        assert body["assetId"] == ASSET_ID
        assert body["bytes"] == BYTE_COUNT
        assert body["width"] == WIDTH
        assert body["height"] == HEIGHT
        assert body["format"] == DerivativeFormat.webp.value
        assert body["processorVersion"] == PROCESSOR_VERSION
        assert body["watermarkVersion"] == WATERMARK_VERSION
        assert harness.transport.requests[0].url == DERIVATIVE_URL

    async def test_a_raw_object_key_is_never_sent(self) -> None:
        """The key stays server-side: the body carries a handle, never key material."""
        harness = derivative_harness()
        harness.transport.answer(httpx.Response(200))

        await harness.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        body = _body(harness.transport.requests[0])
        assert "objectKey" not in body
        assert OBJECT_KEY not in body.values(), (
            "a raw storage key must never cross the wire; got "
            f"{sorted(str(value) for value in body.values())}"
        )

    async def test_the_call_carries_the_configured_timeout(self) -> None:
        """The deadline is the shared client's, so the derivative call cannot hang."""
        harness = derivative_harness()
        harness.transport.answer(httpx.Response(200))

        await harness.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        timeout = harness.transport.requests[0].extensions["timeout"]
        assert isinstance(timeout, dict)
        assert timeout["read"] == pytest.approx(TIMEOUT_MS / 1000)

    async def test_the_content_hash_sent_is_the_assets_own(self) -> None:
        """A body claiming another hash is refused before any write."""
        harness = derivative_harness()
        harness.transport.answer(httpx.Response(200))

        await harness.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        body = _body(harness.transport.requests[0])
        assert body["contentHash"] == CONTENT_HASH
        assert body["contentHash"] != OTHER_CONTENT_HASH


class TestOpaqueHandle:
    """U8 — ``objectKeyRef`` is a correlation id, not key material.

    §0.15 keeps object keys server-side, so the handle identifies the processor's
    own report and nothing else. A handle derived from the key would carry key
    material across the wire and into any line that names it.
    """

    async def test_the_handle_differs_from_the_object_key(self) -> None:
        """The two values never coincide and neither contains the other."""
        harness = derivative_harness()
        harness.transport.answer(httpx.Response(200))

        await harness.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        handle = _reported_key(_body(harness.transport.requests[0]))
        assert handle != OBJECT_KEY
        assert handle not in OBJECT_KEY
        assert OBJECT_KEY not in handle
        assert CONTENT_HASH not in handle, "a handle carrying the asset hash is key material"

    async def test_the_handle_does_not_depend_on_the_object_key(self) -> None:
        """The same generator state mints the same handle for either key.

        A handle computed from the key would change with it; a drawn handle does
        not. That is the observable difference between a correlation id and a
        derived value.
        """
        first = derivative_harness()
        second = derivative_harness()
        first.transport.answer(httpx.Response(200))
        second.transport.answer(httpx.Response(200))

        await first.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )
        await second.client.report(
            asset_id=OTHER_ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OTHER_OBJECT_KEY,
            content_hash=OTHER_CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        first_handle = _reported_key(_body(first.transport.requests[0]))
        second_handle = _reported_key(_body(second.transport.requests[0]))
        assert first_handle == second_handle, (
            "the handle is drawn from the injected generator, not computed from the key; "
            f"two different keys gave {first_handle!r} and {second_handle!r}"
        )

    async def test_two_generator_states_mint_different_handles(self) -> None:
        """A constant would correlate nothing, so the handle varies with its seed."""
        first = derivative_harness()
        second = derivative_harness(handle_seed=1)
        first.transport.answer(httpx.Response(200))
        second.transport.answer(httpx.Response(200))

        await first.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )
        await second.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        first_handle = _reported_key(_body(first.transport.requests[0]))
        second_handle = _reported_key(_body(second.transport.requests[0]))
        assert first_handle != second_handle

    async def test_the_log_line_names_the_asset_the_variant_and_the_size(self) -> None:
        """The key and the handle stay out of every line; the three facts stay in."""
        harness = derivative_harness()
        harness.transport.answer(httpx.Response(200))

        await harness.client.report(
            asset_id=ASSET_ID,
            derivative=DerivativeKind.thumbnail,
            object_key=OBJECT_KEY,
            content_hash=CONTENT_HASH,
            byte_count=BYTE_COUNT,
            width=WIDTH,
            height=HEIGHT,
            format=DerivativeFormat.webp,
            processor_version=PROCESSOR_VERSION,
            watermark_version=WATERMARK_VERSION,
        )

        body = _body(harness.transport.requests[0])
        handle = _reported_key(body)
        reported = records_for(harness.sink, REPORTED_EVENT)
        assert len(reported) == 1, "a completed derivative is one info line"
        assert reported[0].level == "info"
        assert reported[0].model_extra == {
            "assetId": ASSET_ID,
            "derivative": DerivativeKind.thumbnail.value,
            "bytes": BYTE_COUNT,
        }

        lines = logged_text(harness.sink)
        assert OBJECT_KEY not in lines, "an object key must never reach a log line (§6.5)"
        assert handle not in lines, "the handle is not a log field either"
        assert WORKER_ID in lines, "every line carries the worker id (§6.3)"
