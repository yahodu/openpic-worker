"""I1, I2 and the journey — the derivative against the real MinIO store.

Contract: `docs/CONVENTIONS.md` §3 (the integration layer runs against a real
MinIO/S3-compatible store and a real replica set, so "the signature and the header
shape are proven, not just mocked"; a multi-component journey is the layer's job),
`docs/API Contract.md` §10.3.2 (the completion body and its route) and §0.15 (the
key never crosses the wire), and `docs/Thumbnail Generation and Cache flow.md` §4.4
(the processor's nine steps, ending in the stored derivative and the `READY`
transition).

Three claims live here, and none of them can be made at the transport layer:

- **I1** a real multi-megapixel JPEG round-trips through the stage into the store,
  and the stored object's size and dimensions are the ones the worker reported;
- **I2** a second run over the same item overwrites the same content-addressed key,
  so a redelivered message adds no second object;
- **the journey** — the report the worker sent is one the shipped route accepts (it
  is applied by the route's reducer), the asset advances to ``derivatives_ready``,
  and the derivative is retrievable under the key derived from the asset's own hash.

The control plane is the only fake: the compose stack holds no Next.js server, so the
route's reducer in ``tests/fakes/derivative_route.py`` mirrors the shipped route and
applies the transition. The signature date comes from the system clock, because a
fixed clock signs a stale request and the real store would refuse it.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import httpx
import pytest
from botocore.exceptions import ClientError
from factories.images import texture_jpeg, watermark_png
from fakes.derivative_route import AssetState, DerivativeRoute
from fixtures.api_builders import internal_api
from fixtures.api_values import BASE_URL, FIXED_INSTANT, TRACE_ID, WORKER_ID
from fixtures.storage_builders import s3_storage
from fixtures.thumbnail_builders import thumbnail_preset
from openpic_worker.adapters.api.derivative import DerivativeClient
from openpic_worker.adapters.storage.keys import build_derivative_key
from openpic_worker.logging.memory_sink import MemorySink
from openpic_worker.logging.port import Logger
from openpic_worker.media.thumbnail import PillowRenderer, Watermark
from openpic_worker.pipeline.derivative import (
    DERIVATIVE_LOCATION,
    ORIGINAL_LOCATION,
    generate_thumbnail,
)
from openpic_worker.runtime.clock import fixed_clock, system_clock
from openpic_worker.runtime.random import seeded_random
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from botocore.client import BaseClient
    from openpic_worker.adapters.storage.s3 import S3Storage
    from openpic_worker.media.thumbnail import ThumbnailPreset
    from openpic_worker.pipeline.derivative import DerivativeOutcome

pytestmark = pytest.mark.integration

#: The endpoint of the compose MinIO service, on the loopback interface.
MINIO_ENDPOINT = "http://127.0.0.1:9000"

#: The loopback host the allow-list must carry for the compose store.
MINIO_HOST = "127.0.0.1"

#: The signing region `docker compose` starts the store with.
MINIO_REGION = "us-east-1"

#: The media asset the item names (schema §16.1).
ASSET_ID = "6704bb000000000000000301"

#: The derivative route the completion is posted to.
DERIVATIVE_PATH = "/internal/media/derivative-complete"

#: The 404 spellings a store answers for an object it does not hold.
_ABSENT_CODES = frozenset({"404", "NoSuchKey", "NotFound"})

#: The handler shape the internal client's mock transport takes.
_Handler = "Callable[[httpx.Request], Coroutine[object, object, httpx.Response]]"

#: The seed the completion handle is drawn from.
HANDLE_SEED = 20261204


class ReadableBody(Protocol):
    """The one method boto3's response body is read through."""

    def read(self) -> bytes:
        """Read the whole body.

        Returns:
            The object's bytes.

        """
        ...


class StoreClient(Protocol):
    """The four S3 client calls the journey needs, as boto3 spells them."""

    def put_object(self, **kwargs: object) -> dict[str, object]:
        """Upload one object.

        Args:
            **kwargs: The request, as boto3 spells it.

        Returns:
            The store's answer.

        """
        ...

    def get_object(self, **kwargs: object) -> dict[str, object]:
        """Download one object.

        Args:
            **kwargs: The request, as boto3 spells it.

        Returns:
            The store's answer, whose ``Body`` is the object.

        """
        ...

    def head_object(self, **kwargs: object) -> dict[str, object]:
        """Probe one object's presence.

        Args:
            **kwargs: The request, as boto3 spells it.

        Returns:
            The store's answer; an absent object raises ``ClientError``.

        """
        ...

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        """List one bucket prefix.

        Args:
            **kwargs: The request, as boto3 spells it.

        Returns:
            The store's answer, whose ``Contents`` names the keys it holds.

        """
        ...


class MinioStore:
    """The real store seen from outside the port, so a spec can seed and check it."""

    def __init__(self, client: StoreClient, buckets: Mapping[str, str]) -> None:
        """Bind the boto3 client and the location-to-bucket map.

        Args:
            client: The session client the compose fixture provisioned.
            buckets: The logical location to physical bucket map.

        """
        self._client = client
        self._buckets = buckets

    def seed(self, location_key: str, object_key: str, payload: bytes) -> None:
        """Upload an object with the store's own client, not with the port.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key inside that location.
            payload: The bytes to store.

        """
        self._client.put_object(Bucket=self._buckets[location_key], Key=object_key, Body=payload)

    def read(self, location_key: str, object_key: str) -> bytes:
        """Download one object with the store's own client.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key inside that location.

        Returns:
            The stored bytes.

        """
        answer = self._client.get_object(Bucket=self._buckets[location_key], Key=object_key)
        body = cast("ReadableBody", answer["Body"])
        return body.read()

    def has(self, location_key: str, object_key: str) -> bool:
        """Return whether the store holds one object.

        Args:
            location_key: The logical location the object lives in.
            object_key: The object key inside that location.

        Returns:
            True when the object is present; a missing object answers 404.

        """
        try:
            self._client.head_object(Bucket=self._buckets[location_key], Key=object_key)
        except ClientError as failure:
            if str(failure.response.get("Error", {}).get("Code", "")) in _ABSENT_CODES:
                return False
            raise
        return True

    def keys(self, location_key: str) -> tuple[str, ...]:
        """Return every key the store holds under one location, sorted.

        Args:
            location_key: The logical location to list.

        Returns:
            The object keys, so "no second object" is one comparison.

        """
        answer = self._client.list_objects_v2(Bucket=self._buckets[location_key])
        contents = cast("list[Mapping[str, object]]", answer.get("Contents", []))
        return tuple(sorted(str(entry["Key"]) for entry in contents))


@dataclass(frozen=True)
class Stage:
    """One thumbnail stage wired to the real store and the route's reducer."""

    storage: S3Storage
    derivatives: DerivativeClient
    renderer: PillowRenderer
    preset: ThumbnailPreset
    logger: Logger
    sink: MemorySink
    route: DerivativeRoute


def _stage(
    *,
    spool_dir: Path,
    locations: Mapping[str, str],
    credentials: Mapping[str, str],
    route: DerivativeRoute,
    logger: Logger,
    sink: MemorySink,
) -> Stage:
    """Build the stage the boot would build, over the real store.

    Args:
        spool_dir: The one writable directory the stage downloads into.
        locations: The logical location to bucket map the store was provisioned with.
        credentials: The compose credentials the store started with.
        route: The control plane's reducer, behind a mock transport.
        logger: The port every line is written on.
        sink: The sink the lines are recorded in.

    Returns:
        The stage's seams.

    """

    async def handler(request: httpx.Request) -> httpx.Response:
        return await route(request)

    api = internal_api(
        httpx.MockTransport(handler), logger=logger, clock=fixed_clock(FIXED_INSTANT)
    )
    preset = thumbnail_preset(
        watermark=Watermark(asset=watermark_png(256), anchor="bottom-right", opacity=50, scale=20)
    )
    return Stage(
        storage=s3_storage(
            spool_dir,
            endpoint=MINIO_ENDPOINT,
            region=MINIO_REGION,
            allowed_hosts=(MINIO_HOST,),
            locations=locations,
            access_key_id=credentials["MINIO_ROOT_USER"],
            secret_access_key=credentials["MINIO_ROOT_PASSWORD"],
            clock=system_clock(),
            logger=logger,
        ),
        derivatives=DerivativeClient(client=api, logger=logger, refs=seeded_random(HANDLE_SEED)),
        renderer=PillowRenderer(preset=preset),
        preset=preset,
        logger=logger,
        sink=sink,
        route=route,
    )


async def _run(stage: Stage, *, content_hash: str, original_key: str) -> DerivativeOutcome:
    """Run the stage once over the real store.

    Args:
        stage: The stage's seams.
        content_hash: The asset's own content hash.
        original_key: The key the original lives under.

    Returns:
        The classified outcome.

    """
    return await generate_thumbnail(
        asset_id=ASSET_ID,
        content_hash=content_hash,
        original_key=original_key,
        storage=stage.storage,
        derivatives=stage.derivatives,
        renderer=stage.renderer,
        preset=stage.preset,
        logger=stage.logger,
    )


def _reported(stage: Stage) -> Mapping[str, object]:
    """Return the completion body the stage posted.

    Args:
        stage: The stage's seams.

    Returns:
        The decoded JSON object of the accepted request.

    """
    assert stage.route.requests, "the stage posted no completion at all"
    body = json.loads(stage.route.requests[0].content)
    assert isinstance(body, dict)
    return cast("Mapping[str, object]", body)


async def test_a_multi_megapixel_jpeg_round_trips_into_the_store(
    credentials: dict[str, str],
    storage_buckets: tuple[str, str],
    s3_client: BaseClient,
    tmp_path: Path,
) -> None:
    """I1: the stored object's size and dimensions are the ones the worker reported.

    The original is 2400x1600 — 3.84 megapixels — so the derivative is a real decode,
    a real resize and a real WebP encode, and the assertion compares the object the
    store holds with the body the control plane accepted.
    """
    locations: Mapping[str, str] = {
        "originals": storage_buckets[0],
        "thumbnails": storage_buckets[1],
    }
    store = MinioStore(cast("StoreClient", s3_client), locations)
    payload = texture_jpeg(2400, 1600)
    content_hash = hashlib.sha256(payload).hexdigest()
    original_key = f"images/{content_hash}.jpeg"
    store.seed(ORIGINAL_LOCATION, original_key, payload)
    sink = MemorySink()
    logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    route = DerivativeRoute({ASSET_ID: AssetState(ASSET_ID, content_hash)})
    stage = _stage(
        spool_dir=tmp_path,
        locations=locations,
        credentials=credentials,
        route=route,
        logger=logger,
        sink=sink,
    )

    outcome = await _run(stage, content_hash=content_hash, original_key=original_key)
    await stage.storage.aclose()

    assert outcome.code is None, f"the stage refused a legal JPEG: {outcome.code}"
    key = build_derivative_key("thumbnails", content_hash, "webp")
    assert store.has(DERIVATIVE_LOCATION, key)
    stored = store.read(DERIVATIVE_LOCATION, key)
    body = _reported(stage)

    assert outcome.byte_count == len(stored)
    assert body["bytes"] == len(stored), (
        "the reported byte count must be the object the store holds; reported "
        f"{body['bytes']}, stored {len(stored)}"
    )
    with Image.open(io.BytesIO(stored)) as image:
        assert image.format == "WEBP"
        assert image.size == (600, 400), (
            f"2400x1600 must become 600x400, the store holds {image.size}"
        )
        assert (body["width"], body["height"]) == image.size


async def test_a_second_run_overwrites_the_same_key_and_adds_no_object(
    credentials: dict[str, str],
    storage_buckets: tuple[str, str],
    s3_client: BaseClient,
    tmp_path: Path,
) -> None:
    """I2: the derivative is idempotent, so a redelivered message adds no object."""
    locations: Mapping[str, str] = {
        "originals": storage_buckets[0],
        "thumbnails": storage_buckets[1],
    }
    store = MinioStore(cast("StoreClient", s3_client), locations)
    payload = texture_jpeg(1200, 900)
    content_hash = hashlib.sha256(payload).hexdigest()
    original_key = f"images/{content_hash}.jpeg"
    store.seed(ORIGINAL_LOCATION, original_key, payload)
    sink = MemorySink()
    logger = Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID})
    route = DerivativeRoute({ASSET_ID: AssetState(ASSET_ID, content_hash)})
    stage = _stage(
        spool_dir=tmp_path,
        locations=locations,
        credentials=credentials,
        route=route,
        logger=logger,
        sink=sink,
    )

    first = await _run(stage, content_hash=content_hash, original_key=original_key)
    key = build_derivative_key("thumbnails", content_hash, "webp")
    stored_once = store.read(DERIVATIVE_LOCATION, key)
    second = await _run(stage, content_hash=content_hash, original_key=original_key)
    stored_twice = store.read(DERIVATIVE_LOCATION, key)
    await stage.storage.aclose()

    assert (first.code, second.code) == (None, None)
    assert store.keys(DERIVATIVE_LOCATION) == (key,), (
        "a second run over one item must overwrite the same content-addressed key; "
        f"the store holds {store.keys(DERIVATIVE_LOCATION)}"
    )
    assert stored_twice == stored_once, (
        "the same bytes must be produced twice, otherwise the key stops describing "
        "the object it names"
    )
    assert first.byte_count == second.byte_count == len(stored_twice)


async def test_the_report_advances_the_asset_and_the_derivative_is_retrievable(
    credentials: dict[str, str],
    storage_buckets: tuple[str, str],
    s3_client: BaseClient,
    tmp_path: Path,
) -> None:
    """The journey: one item in, one derivative stored, one asset advanced to ready.

    The asset starts in ``processing``; after the stage's report the route's reducer
    has written ``derivatives.thumbnail`` and moved the asset to
    ``derivatives_ready``, and the object is retrievable under exactly that key.
    """
    locations: Mapping[str, str] = {
        "originals": storage_buckets[0],
        "thumbnails": storage_buckets[1],
    }
    store = MinioStore(cast("StoreClient", s3_client), locations)
    payload = texture_jpeg(1200, 900)
    content_hash = hashlib.sha256(payload).hexdigest()
    original_key = f"images/{content_hash}.jpeg"
    store.seed(ORIGINAL_LOCATION, original_key, payload)
    asset = AssetState(ASSET_ID, content_hash)
    route = DerivativeRoute({ASSET_ID: asset})
    sink = MemorySink()
    stage = _stage(
        spool_dir=tmp_path,
        locations=locations,
        credentials=credentials,
        route=route,
        logger=Logger(sink, level="trace", context={"traceId": TRACE_ID, "workerId": WORKER_ID}),
        sink=sink,
    )

    outcome = await _run(stage, content_hash=content_hash, original_key=original_key)
    await stage.storage.aclose()

    assert outcome.code is None
    assert asset.status == "derivatives_ready", (
        "the completion the worker posted must be one the route accepts; the asset is "
        f"still {asset.status!r}"
    )
    derived = build_derivative_key("thumbnails", asset.content_hash, "webp")
    assert asset.derivatives == {"thumbnail": derived}, (
        f"the route derives the key from the asset's own hash; it stored {asset.derivatives}"
    )
    assert store.has(DERIVATIVE_LOCATION, derived), (
        f"the reported derivative must be retrievable at {derived!r}"
    )
    assert len(store.read(DERIVATIVE_LOCATION, derived)) == outcome.byte_count
    assert str(route.requests[0].url) == f"{BASE_URL}{DERIVATIVE_PATH}", (
        "the completion goes under the configured base, so the version prefix is part "
        f"of the URL (API Contract §0.2); it went to {route.requests[0].url}"
    )
