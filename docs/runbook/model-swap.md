# Model-swap runbook and environment table

A recognition model defines an **embedding space**, and the vector is stored at a
space-specific path, because an Atlas vector index has a fixed dimension count
and similarity function. Promoting a new model is therefore a data change with a
flip, not a redeploy: `docs/Notification and Database Design.md` §17.2 fixes the
procedure and §17.3 fixes the collection the vectors live in.

**Status.** The commands below are **unexecuted**: no Atlas cluster is reachable
from this repository, so a step is marked with the test that pins its mechanics
where one exists, and left unexecuted where none does. Do not read this runbook
as evidence that a promotion has been performed.

**Redaction rule.** Never paste a connection string, a vector, an object key or a
signed URL into a ticket (§6.5). The commands below print counts and keys only;
if a command errors, quote the error code and the `spaceKey`, never the payload.

## 1. The promotion procedure

`docs/Notification and Database Design.md` §17.2 fixes six steps; this runbook
splits them into seven so the evaluation is its own gate rather than a clause of
the backfill. In this order: steps 1, 2, 3 and 5 have a command or a pinned
behaviour; steps 4, 6 and 7 are operator judgements and are marked
**unexecuted**.

1. Insert a **shadow** registry row into `faceModels`: the new `modelKey`, the new
   `spaceKey`, and the `vectorPath`, `dimensions`, `similarity` and
   `vectorIndexName` that follow from it, with `status: "shadow"` and per-model
   `thresholds`. The active row is not touched, so a promotion that stops here
   changes nothing for a user. The row is a write model of
   `openpic_worker/repositories/face_models.py` (§17.2).
2. Create the **second vector index** on the new path, named exactly as the row's
   `vectorIndexName` says, on the collection §17.3 defines. Then check the
   declaration against the cluster — the check is read-only and creates nothing:

   ```bash
   python -m openpic_worker.admin.index_check
   ```

3. **Backfill** the new space, one bounded and resumable run at a time. Print the
   plan first, then write, then resume from the cursor the run answered:

   ```bash
   python -m openpic_worker.admin.vector_backfill --space-key <newSpace> --limit 1000 --dry-run
   python -m openpic_worker.admin.vector_backfill --space-key <newSpace> --limit 1000 --confirm
   python -m openpic_worker.admin.vector_backfill --space-key <newSpace> --limit 1000 --confirm --cursor <next_cursor from the previous run>
   ```

   The run adds and never removes: it writes `vectors.<newSpace>` alongside the
   active space's path, never `$unset`s or replaces the `spaceKeys` list, and
   refuses to write without `--confirm` (§17.2 step 3, §17.3).
4. **Evaluate** the two spaces on the labelled set: precision, recall and the
   refusal rate at the row's own `thresholds.match`, because a threshold is not
   transferable across models. Measure coverage first, which is the same
   arithmetic the promotion gate consumes:

   ```bash
   python -m openpic_worker.admin.space_coverage --space-key <newSpace>
   ```

5. **Flip** `platformSettings.face.activeSpaceKey` to the new key. This is the
   only production switch (§17.2 step 5, §18). The worker applies it on the next
   heartbeat and logs `worker.config.applied`; no restart and no redeploy is
   needed, and the old vectors stay where they are.
6. **Hold** for the agreed window before any cleanup: one full freshness cycle at
   minimum, watching the refusal rate and the match count. A bad flip is undone by
   setting the key back — the old space is still complete, which is why the
   hold exists.
7. **Retire** the old space: `$unset` the old `vectors.<oldSpace>` path, drop the
   old index, and set the old row `status: "retired"` with `retiredAt`. This step
   is irreversible and is the reason steps 5 and 6 are separate.

## 2. Guard rails

- Every step except the flip is a one-off admin process, never a boot step and
  never a route handler (§7). A worker that ran a backfill at startup would turn a
  restart into a write storm.
- The backfill is idempotent per `{imageId, faceIndex}`: re-running a page rewrites
  the same vector, so an interrupted promotion is resumed, not repeated.
- Nothing in this procedure edits a threshold in code: `thresholds` live on the
  `faceModels` row, so a promotion that needs a different cut-off is a row change
  and a recorded decision.
- A promotion is not a schema change. If a step below needs a new field, stop:
  that is a control-plane card, not an operation.

## 3. The environment table

The variable surface the worker reads, completed from `.env.example`, so it can
be reviewed in the same place as the code that reads it. Every row is a `Settings`
field (`openpic_worker/config/settings.py`) and a `(worker)` key of the template;
a new field needs a line in both, or the boot validation refuses the container.
`Default` is the value the template documents; `Secret` marks a `SecretStr` that
is never printed, never logged and never pasted into a ticket.

| Variable | Read by | Default | Secret |
| --- | --- | --- | --- |
| `APP_ENV` | Worker lifecycle: `<development|staging|production>` | production | no |
| `WORKER_ID` | Worker lifecycle: `<worker-id>` | — | no |
| `MAX_CONCURRENCY` | Worker lifecycle: `<1-512>` | 8 | no |
| `CLAIM_BATCH_MAX` | Worker lifecycle: `<1-1000>` | 100 | no |
| `IDLE_MAX_BACKOFF_MS` | Worker lifecycle: `<0-600000>` | 60000 | no |
| `QUEUE_PAUSE_DEPTH` | Worker lifecycle: `<0-1000000>` | 10000 | no |
| `SHUTDOWN_GRACE_SECONDS` | Worker lifecycle: `<1-300>` | 25 | no |
| `SPOOL_DIR` | Worker lifecycle: `<absolute-path>` | /var/lib/openpic/spool | no |
| `SPOOL_MAX_BYTES` | Worker lifecycle: `<bytes>` | 10 GiB | no |
| `SPOOL_MAX_AGE_SECONDS` | Worker lifecycle: `<0-86400>` | 3600 | no |
| `MONGODB_URI` | MongoDB: `<mongodb-replica-set-uri>` | — | yes |
| `MONGODB_DATABASE` | MongoDB: `<database-name>` | — | no |
| `QUEUE_PROVIDER` | Queue: `<upstash|memory>` | upstash | no |
| `QUEUE_URL` | Queue: `<https-url>` | — | no |
| `QUEUE_TOKEN` | Queue: `<queue-token>` | — | yes |
| `QUEUE_TIMEOUT_MS` | Queue: `<1-300000>` | 10000 | no |
| `STORAGE_PROVIDER` | Object storage: `<s3|memory>` | s3 | no |
| `STORAGE_ENDPOINT` | Object storage: `<https-url>` | — | no |
| `STORAGE_REGION` | Object storage: `<region>` | us-east-1 | no |
| `STORAGE_ACCESS_KEY_ID` | Object storage: `<access-key-id>` | — | yes |
| `STORAGE_SECRET_ACCESS_KEY` | Object storage: `<secret-access-key>` | — | yes |
| `STORAGE_ALLOWED_HOSTS` | Object storage: `<host,host>` | — | no |
| `STORAGE_BUCKET_ORIGINALS` | Object storage: `<bucket-name>` | originals | no |
| `STORAGE_BUCKET_THUMBNAILS` | Object storage: `<bucket-name>` | thumbnails | no |
| `STORAGE_TIMEOUT_MS` | Object storage: `<1-300000>` | 30000 | no |
| `INTERNAL_API_BASE_URL` | Internal API: `<internal-api-base-url>` | — | no |
| `INTERNAL_API_SECRET` | Internal API: `<internal-api-secret>` | — | yes |
| `INTERNAL_API_TIMEOUT_MS` | Internal API: `<1-300000>` | 10000 | no |
| `HEARTBEAT_SECONDS` | Internal API: `<1-300>` | 30 | no |
| `RETRY_BASE_DELAY_MS` | Stage retry timing: `<1-60000>` | 250 | no |
| `RETRY_JITTER_MS` | Stage retry timing: `<0-60000>` | 50 | no |
| `LOG_SINK` | Logging: `<stdout|betterstack|memory|null>` | stdout | no |
| `LOG_LEVEL` | Logging: `<trace|debug|info|warn|error|fatal>` | info | no |
| `LOG_SINK_URL` | Logging: `<https-url>` | — | no |
| `LOG_SINK_TOKEN` | Logging: `<log-sink-token>` | — | yes |
| `LOG_SINK_BATCH_SIZE` | Logging: `<1-1000>` | 100 | no |
| `LOG_SINK_QUEUE_MAX` | Logging: `<1-100000>` | 1000 | no |
| `LOG_SINK_TIMEOUT_MS` | Logging: `<1-300000>` | 5000 | no |
| `LOG_SINK_RETRY_BUDGET` | Logging: `<0-10>` | 3 | no |
| `COMPUTE_PROVIDER` | Compute and inference: `<local|modal|vastai>` | local | no |
| `COMPUTE_GPU` | Compute and inference: `<true|false>` | true | no |
| `COMPUTE_IMAGE_REPOSITORY` | Compute and inference: `<image-repository>` | ghcr.io/yahodu/openpic-worker | no |
| `COMPUTE_GPU_CLASS` | Compute and inference: `<gpu-class>` | A10G | no |
| `COMPUTE_APP_NAME` | Compute and inference: `<app-name>` | openpic-worker | no |
| `COMPUTE_SECRET_NAME` | Compute and inference: `<secret-name>` | openpic-worker-secrets | no |
| `COMPUTE_TOKEN` | Compute and inference: `<provider-token>` | — | yes |
| `COMPUTE_TIMEOUT_SECONDS` | Compute and inference: `<1-86400>` | 1800 | no |
| `COMPUTE_RETRIES` | Compute and inference: `<0-10>` | 2 | no |
| `COMPUTE_GRACE_SECONDS` | Compute and inference: `<1-3600>` | 120 | no |
| `COMPUTE_DISK_GB` | Compute and inference: `<1-10000>` | 60 | no |
| `COMPUTE_PORTS` | Compute and inference: `<port,port>` | none | no |
| `MODEL_CACHE_DIR` | Compute and inference: `<absolute-path>` | /var/lib/openpic/model-cache | no |
| `INFERENCE_BACKEND` | Compute and inference: `<onnxruntime|fake>` | onnxruntime | no |
| `INCREMENTAL_LOOKBACK_SECONDS` | Pipeline: `<0-86400>` | 300 | no |
| `THUMBNAIL_LONG_EDGE` | Pipeline: `<64-4096>` | 600 | no |
| `THUMBNAIL_START_QUALITY` | Pipeline: `<1-100>` | 50 | no |
| `THUMBNAIL_MIN_QUALITY` | Pipeline: `<1-100>` | 40 | no |
| `THUMBNAIL_QUALITY_STEP` | Pipeline: `<1-50>` | 5 | no |
| `THUMBNAIL_TARGET_MAX_BYTES` | Pipeline: `<bytes>` | 71680 | no |
| `THUMBNAIL_PROCESSOR_VERSION` | Pipeline: `<1-1000>` | 1 | no |
| `WATERMARK_MODE` | Pipeline: `<event|none>` | event | no |
| `WATERMARK_ASSET_PATH` | Pipeline: `<absolute-path>` | — | no |
| `WATERMARK_ANCHOR` | Pipeline: `<bottom-right|bottom-left|top-right|top-left|center>` | bottom-right | no |
| `WATERMARK_OPACITY` | Pipeline: `<1-100>` | 50 | no |
| `WATERMARK_SCALE` | Pipeline: `<1-100>` | 20 | no |
| `WATERMARK_VERSION` | Pipeline: `<1-1000>` | 1 | no |
| `SELFIE_MIN_FACE_PIXELS` | Selfie quality gate: `<1-4096>` | 100 | no |
| `SELFIE_MIN_BLUR_SCORE` | Selfie quality gate: `<0.0-1.0>` | 0.3 | no |
| `SELFIE_BRIGHTNESS_MIN` | Selfie quality gate: `<0.0-1.0>` | 0.2 | no |
| `SELFIE_BRIGHTNESS_MAX` | Selfie quality gate: `<0.0-1.0>` | 0.9 | no |

## 4. docker compose only

These four are read by `docker-compose.yml`, never by the worker: the REST shim's
token and the MinIO root credential. They belong in `.env` for the stack and in a
secret store for a deployment; they are not part of the worker's configuration and
a missing one fails the stack closed, not the worker.

| Variable | Read by | Default | Secret |
| --- | --- | --- | --- |
| `UPSTASH_REDIS_REST_URL` | docker compose: `<upstash-rest-url>` | — | yes |
| `UPSTASH_REDIS_REST_TOKEN` | docker compose: `<upstash-rest-token>` | — | yes |
| `MINIO_ROOT_USER` | docker compose: `<minio-root-user>` | — | yes |
| `MINIO_ROOT_PASSWORD` | docker compose: `<minio-root-password>` | — | yes |

## 5. What this runbook does not cover

- **A provider swap** (the log sink, the broker, the store, the compute provider,
  the inference engine): `docs/runbook/provider-swap.md`.
- **Everyday operations** (start, stop, scale, the failure-mode table):
  `docs/runbook/operations.md`.
- **The threshold values themselves** — they are a matching decision on the config
  channel, and changing one is a recorded decision, not a runbook step.
