# OpenPic Worker

[![CI](https://github.com/yahodu/openpic-worker/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yahodu/openpic-worker/actions/workflows/ci.yml)
[![CodeQL](https://github.com/yahodu/openpic-worker/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/yahodu/openpic-worker/actions/workflows/codeql.yml)
[![python](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![coverage](https://img.shields.io/badge/coverage-%E2%89%A590%25-brightgreen.svg)](pyproject.toml)
[![tests](https://img.shields.io/badge/tests-unit%20%C2%B7%20integration%20%C2%B7%20e2e%20%C2%B7%20gpu-informational.svg)](tests)
[![license](https://img.shields.io/badge/license-proprietary-red.svg)](LICENSE)

> **Pull face-recognition work off two priority queues, run it on a GPU host, and report a verdict — inside a closed write surface, with idempotent upserts and a crash-only shutdown.**

The OpenPic worker is the long-running, pull-based consumer behind the OpenPic
face pipeline. It claims a work item from `q:selfie` before `q:image`, leases the
item in MongoDB, downloads the original from an S3-compatible object store, runs
detection and recognition, writes the faces and matches, generates the thumbnail
derivative, and reports the outcome to the control plane through one route.

This repository is the worker only. The Next.js control plane, the web app and
the notification fan-out live in `openpic-webapp`.

## At a glance

| | |
| --- | --- |
| **Role** | Background worker — pull-based consumer, not a web service |
| **Language / runtime** | Python 3.12, `asyncio`, Pydantic v2; managed with `uv` |
| **Entry point** | `python -m openpic_worker` (`--plan` prints the compute plan) |
| **Work sources** | `q:selfie` (drained first), `q:image`, `match_incremental` envelopes |
| **Durable state** | MongoDB (direct writes, closed field list) + a bounded local spool |
| **Media** | S3-compatible object store (originals read, thumbnails write) |
| **Verdict path** | `POST /api/v1/internal/worker/report` — the single publisher |
| **Deployment** | Container image (`INFERENCE_RUNTIME=cpu\|gpu`) on Modal or vast.ai, one process per GPU |
| **Tests** | `unit · integration · e2e · docs · gpu`, coverage floor 90 % |
| **License** | [Proprietary](LICENSE) — see [§ License](#-license) |

## 📖 Table of contents

1. [What this service is](#-what-this-service-is) · [what it is not](#what-it-is-not) · [write surface](#-the-write-surface-is-a-closed-list)
2. [Architecture](#-architecture) · [pipeline](#-the-pipeline)
3. [Requirements](#-requirements)
4. [Quickstart](#-quickstart-local)
5. [Configuration and environment variables](#-configuration-and-environment-variables)
6. [Operating the worker](#-operating-the-worker)
7. [Tests and quality gates](#-tests-and-quality-gates)
8. [Repository layout](#-repository-layout)
9. [CI/CD](#-cicd)
10. [Documentation map](#-documentation-map)
11. [Contributing](#-contributing) · [Security](#-security) · [License](#-license)
12. [For automated agents](#-for-automated-agents)

## 🎯 What this service is

The worker owns five things and nothing else:

1. **Claim** — it takes an item atomically out of MongoDB, with a lease, so N
   workers never process the same row (`docs/API Contract.md` §10.3.1).
2. **Process** — it downloads the original, guards it, decodes it, and runs the
   configured inference roles over it.
3. **Write** — it upserts `imageFaces` and `face_matches` on their unique keys,
   so re-processing a claimed-twice item is harmless.
4. **Derive** — it produces the watermarked thumbnail derivative and reports it.
5. **Report** — it posts one verdict per item to the internal report route, plus
   a heartbeat every `HEARTBEAT_SECONDS`.

### What it is not

| Not this | Because |
| --- | --- |
| A web service | It has no route and no health endpoint. The compose healthcheck runs the entry point in `--plan` mode instead. |
| A scheduler | The control plane enqueues; the worker only claims. Recovery of a lost message is the sweep's job, not the worker's. |
| A notification producer | `POST /api/v1/internal/worker/report` is the single publisher of match outcomes (`ADR-0004`). No outbox, no vendor notification client. |
| A vector-comparison engine | `$vectorSearch` runs **inside MongoDB**; the worker receives decisions, not candidate sets (contract constraint C3). |

### 🔒 The write surface is a closed list

The worker writes to MongoDB directly, and only these fields. Anything else goes
through the report route (`docs/CONVENTIONS.md` §1.2).

| Collection | What the worker may write |
| --- | --- |
| `event_images` | `faceCount`; `processing.{status: processing, leaseExpiresAt, workerId, startedAt, attempts}` on claim and renewal |
| `selfies` | `embedding`, `spaceKey`; the same `processing.…` lease fields |
| `imageFaces` | Full upserts on `{imageId, faceIndex}` |
| `face_matches` | Full upserts on `{profileId, imageId, faceIndex}` |
| `attendee_event_profiles` | **Only** in the `match_incremental` arm: `status`, `matchCount`, `lastMatchRunAt`, `updatedAt` (`ADR-0007`) |

Everything else — the terminal `processing.status`, `quality`, `liveness`, the
event-image recount trigger, the selfie→profile projection — belongs to the
report route. Writing it twice creates a race the server cannot arbitrate.

## 🧱 Architecture

The message is a **pointer**: no payload, no URL, no embedding and no broker id
travel in a domain field, so a message that sits in the queue for an hour is
never stale. All state is re-read from MongoDB at claim time.

![The worker's architecture: claim, lease, process, report](docs/assets/worker-architecture.svg)

<!-- Rendered to docs/assets/worker-architecture.svg; re-render when this block changes. -->
```mermaid
flowchart LR
    CP["Control plane<br/>Next.js API"] -->|"1 · insert work item<br/>processing.status = queued"| DB[("MongoDB<br/>replica set")]
    CP -->|"2 · enqueue pointer"| Q[("q:selfie ▸ q:image<br/>Upstash-compatible REST")]
    Q -->|"3 · claim batch"| W["openpic_worker<br/>one process per GPU"]
    W -->|"4 · lease queued → processing"| DB
    W -->|"5 · download original"| OBJ[("S3-compatible<br/>object store")]
    W -->|"6 · upsert imageFaces / face_matches<br/>run $vectorSearch"| DB
    W -->|"thumbnail derivative"| OBJ
    W -->|"7 · report outcome<br/>8 · heartbeat → config channel"| API["Internal API<br/>/api/v1/internal/worker"]
    API --> CP
```

Every backing service sits behind a port and is selected by an environment
variable, so swapping a vendor touches one adapter and one `Settings` field:

| Port | Adapter selected by | Local compose service |
| --- | --- | --- |
| Queue | `QUEUE_PROVIDER` (`upstash`, `memory`) | `redis` + `redis-http` REST shim on `:8079` |
| Object storage | `STORAGE_PROVIDER` (`s3`, `memory`) | MinIO on `:9000` (console `:9001`) |
| Document store | `MONGODB_URI` / `MONGODB_DATABASE` | `mongo:7` replica set `rs0` on `:27017` |
| Internal API | `INTERNAL_API_BASE_URL` | none — the control plane, or the e2e stub |
| Inference | `INFERENCE_BACKEND` (`onnxruntime`, `fake`) | `fake` in tests |
| Compute | `COMPUTE_PROVIDER` (`local`, `modal`, `vastai`) | `local` |
| Log sink | `LOG_SINK` (`stdout`, `betterstack`, `memory`, `null`) | `stdout` |

The full component map, the tenancy model and the upload/thumbnail flows are
diagrammed in [`docs/Diagrams.md`](docs/Diagrams.md); the normative contract is
[`docs/API Contract.md`](docs/API%20Contract.md) §10.3–§10.4.

### 🔄 The pipeline

![The worker's pipeline: claim, download, guard, analyse, match, report](docs/assets/worker-pipeline.svg)

<!-- Rendered to docs/assets/worker-pipeline.svg; re-render when this block changes. -->
```mermaid
flowchart TD
    A["claim item<br/>(lease in MongoDB)"] --> B["download to the bounded spool"]
    B --> C["guard: magic bytes · size · pixel cap · unsupported format"]
    C --> D["strip EXIF · apply orientation"]
    D --> E["detect → landmarks → attributes → recognition embedding"]
    E --> F{"work kind"}
    F -->|event_image| G["upsert imageFaces<br/>count faces · thumbnail · report"]
    F -->|selfie| H["quality gate · liveness<br/>$vectorSearch match · report"]
    F -->|match_incremental| I["re-run the search over faces<br/>newer than the watermark · report nothing"]
```

The twelve-row error taxonomy, the retryable flag on each row, and the rule that
`no_faces_detected` is a **done** verdict rather than a failure are in
[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) §8.1.

## 📋 Requirements

| Requirement | Why |
| --- | --- |
| **Python 3.12.x** | `requires-python = ">=3.12,<3.13"` — the pin is deliberate, not a floor. |
| **[`uv`](https://docs.astral.sh/uv/)** | Dependency resolution and the run interface; `uv.lock` is committed and CI never re-locks. |
| **Docker with Compose v2** | The integration and e2e layers run against real services (MongoDB replica set, Redis, MinIO), never mocks. |
| **One ONNX runtime extra** | `inference` (CPU) **or** `inference-gpu` (CUDA) — one import, two distributions. Never `--all-extras`. |
| **GPU (optional locally)** | `COMPUTE_GPU=false` plus `INFERENCE_BACKEND=fake` runs the whole pipeline on a laptop with no CUDA device. |

## 🚀 Quickstart (local)

> [!IMPORTANT]
> The worker is a **GPU-bound daemon that expects a seeded database**. A fresh
> clone boots into a non-zero exit until the three preconditions in
> [step 5](#5-boot) exist. That is the design: a worker that cannot serve
> inference must not report itself ready.

### 1. Install

```bash
git clone https://github.com/yahodu/openpic-worker.git
cd openpic-worker
uv sync --frozen --extra inference      # CPU runtime; use --extra inference-gpu on a CUDA host
```

`uv sync --frozen` installs exactly `uv.lock`. Never re-lock locally to make
something pass — a stale lock is a failed build, which is the point.

### 2. Configure

```bash
cp .env.example .env      # placeholders only; fill it in on the host
```

`.env` is git-ignored and must stay that way. The template is the authoritative
list of names, placeholders and legal ranges; the
[configuration tables](#-configuration-and-environment-variables) below
mirror it.

The ten values with **no default** are the ones a host must always supply:
`MONGODB_URI`, `MONGODB_DATABASE`, `QUEUE_URL`, `QUEUE_TOKEN`,
`STORAGE_ENDPOINT`, `STORAGE_ACCESS_KEY_ID`, `STORAGE_SECRET_ACCESS_KEY`,
`STORAGE_ALLOWED_HOSTS`, `INTERNAL_API_BASE_URL` and `INTERNAL_API_SECRET`.
A missing one is a start-up refusal, not a degraded mode.

### 3. Start the backing services

```bash
docker compose up -d        # mongo:7 replica set, redis, redis-http, minio
docker compose ps           # every service reports healthy before you continue
```

Every port binds loopback only. The compose file also builds and runs the worker
itself; for the rest of this section we run the worker from the source tree.

### 4. Check the configuration

```bash
uv run python -m openpic_worker --plan
```

`--plan` loads and validates `Settings`, prints the resolved compute plan as one
JSON line, and exits. It opens **no** connection, so it is safe as a probe — the
compose healthcheck is exactly this command. A bad value prints one `fatal` line
naming the offending keys and exits `2`.

### 5. Boot

The worker exits `2` until these exist:

| Precondition | Where it comes from |
| --- | --- |
| The `platformSettings` singleton | A database document, not an environment variable. Absent → `worker.boot.failed` with `keys: ["platformSettings"]`. |
| One active `faceModels` row per role — `detection`, `landmark2d`, `attribute`, `recognition` — in the space named by `face.activeSpaceKey` | Absent → `inference.model_load_failed` naming the missing role. |
| Model artifacts in `MODEL_CACHE_DIR`, and a readable asset at `WATERMARK_ASSET_PATH` when `WATERMARK_MODE=event` (the default) | The image ships **no** downloader: a cold cache is a fatal boot error, not a slow first item (`ADR-0016`). |

`tests/e2e/seeding.py` is the worked example that writes each of them, and
[`docs/runbook/operations.md`](docs/runbook/operations.md) §1 is the operator's
version of this list.

```bash
uv run python -m openpic_worker          # serve until SIGTERM
docker compose logs -f worker            # the same stream, when run in compose
```

A healthy start writes one `worker.boot.ready` line carrying `workerId` and the
resolved providers.

### Run it with no GPU and no model artifacts

The fake inference backend is the supported way to exercise the whole pipeline
without a CUDA device. It is what the integration and e2e layers use:

```bash
INFERENCE_BACKEND=fake COMPUTE_PROVIDER=local COMPUTE_GPU=false \
WATERMARK_MODE=none \
  uv run python -m openpic_worker
```

`WATERMARK_MODE=none` removes the asset precondition; `INFERENCE_BACKEND=fake`
removes the model-cache one. `platformSettings` and `faceModels` are still
required — they are pipeline state, not inference state.

### Stop and scale

```bash
docker compose stop worker          # SIGTERM: stop claiming → drain → flush → exit 0
docker compose up -d --scale worker=2
```

The drain is bounded by `SHUTDOWN_GRACE_SECONDS`, which must stay inside the
compose `stop_grace_period`. `MAX_CONCURRENCY` bounds work **inside** one
process; replicas are the scale-out knob, and one process per GPU is the design —
two replicas on one device contend for the same CUDA context.

> [!TIP]
> To stop claiming without stopping the process, set `pauseRequested: true` in
> `platformSettings`. The next heartbeat applies it and the worker logs
> `worker.paused`; **no environment variable does this**. Matching-decision knobs
> live on the config channel, never in the environment.

## 🧩 Configuration and environment variables

There are two channels, and confusing them is a bug:

| Channel | Carries | Examples |
| --- | --- | --- |
| **Environment** (this repository's `.env.example`) | What the host knows: endpoints, credentials, concurrency, paths, bounds | `MONGODB_URI`, `MAX_CONCURRENCY`, `SPOOL_DIR` |
| **Config channel** (MongoDB `platformSettings` + `faceModels`, returned by the heartbeat) | What changes a *matching decision* | `thresholds.match`, `minDetScore`, `matchLimit`, `exactSearch`, `activeSpaceKey`, `leaseMinutes`, `maxAttempts`, `pauseRequested` |

The worker **refuses** the config-channel names from the environment at boot, so
a redeploy can never quietly pin a matching decision.

Every value is validated once, before the first claim:

- typed, bounded and frozen in `src/openpic_worker/config/settings.py`;
- every credential is a `SecretStr` — it cannot appear in a `repr`, a dump, a log
  line or an error body;
- a bad value exits `2` with one `fatal` line naming **every** offending key, so
  a half-configured worker never touches an item;
- `STORAGE_ALLOWED_HOSTS` must be bare hosts (no scheme, port, path or wildcard),
  and `INTERNAL_API_BASE_URL` must be `https` unless the host is `localhost` or
  `127.0.0.1`.

`.env.example` is the authoritative template. The tables below mirror it; if the
two ever disagree, the template wins.

<details>
<summary><strong>Worker lifecycle</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `APP_ENV` | Deployment environment label: `development`, `staging`, `production`. | `production` | no |
| `WORKER_ID` | Stable id sent with the heartbeat and the report. Minted when unset. | *(unset)* | no |
| `MAX_CONCURRENCY` | 1–512 concurrent items inside one process. | `8` | no |
| `CLAIM_BATCH_MAX` | 1–1000 items per claim. | `100` | no |
| `IDLE_MAX_BACKOFF_MS` | 0–600000 ms maximum back-off between empty claims. | `60000` | no |
| `QUEUE_PAUSE_DEPTH` | 0–1000000 payloads waiting on both keys before claiming pauses. | `10000` | no |
| `SHUTDOWN_GRACE_SECONDS` | 1–300 s: SIGTERM → stop claiming → drain → exit 0. | `25` | no |
| `SPOOL_DIR` | Absolute path of the in-flight download spool, wiped at boot. | `/var/lib/openpic/spool` | no |
| `SPOOL_MAX_BYTES` | 1048576–107374182400 bytes of in-flight downloads. | `10737418240` | no |
| `SPOOL_MAX_AGE_SECONDS` | 0–86400 s a spooled file may live. | `3600` | no |

</details>

<details>
<summary><strong>MongoDB</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `MONGODB_URI` | Connection string; credentials inside it are redacted everywhere. Against the local stack use `?replicaSet=rs0&directConnection=true`. | — | **yes** |
| `MONGODB_DATABASE` | The pipeline database the worker is scoped to. | — | **yes** |

</details>

<details>
<summary><strong>Queue (Upstash-compatible REST)</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `QUEUE_PROVIDER` | `upstash` or `memory`. | `upstash` | no |
| `QUEUE_URL` | REST endpoint of the queue. Local stack: `http://127.0.0.1:8079`. | — | **yes** |
| `QUEUE_TOKEN` | Bearer token of the queue. | — | **yes** |
| `QUEUE_TIMEOUT_MS` | 1–300000 ms per queue call. | `10000` | no |

</details>

<details>
<summary><strong>Object storage (S3-compatible)</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `STORAGE_PROVIDER` | `s3` or `memory`. | `s3` | no |
| `STORAGE_ENDPOINT` | Endpoint of the object store. Local stack: `http://127.0.0.1:9000`. | — | **yes** |
| `STORAGE_REGION` | Region the buckets live in. | `us-east-1` | no |
| `STORAGE_ACCESS_KEY_ID` | First half of the credential pair; the originals bucket is read-only for this key. | — | **yes** |
| `STORAGE_SECRET_ACCESS_KEY` | Second half of the same credential pair. | — | **yes** |
| `STORAGE_ALLOWED_HOSTS` | Comma-separated bare hosts: no scheme, no port, no path, no wildcard. | — | **yes** |
| `STORAGE_BUCKET_ORIGINALS` | Bucket for originals. | `originals` | no |
| `STORAGE_BUCKET_THUMBNAILS` | Bucket for thumbnails. | `thumbnails` | no |
| `STORAGE_TIMEOUT_MS` | 1–300000 ms per storage call. | `30000` | no |

</details>

<details>
<summary><strong>Internal API</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `INTERNAL_API_BASE_URL` | Base URL of the control plane's internal endpoints; `https` unless the host is `localhost`/`127.0.0.1`. | — | **yes** |
| `INTERNAL_API_SECRET` | Shared secret of the internal endpoints. | — | **yes** |
| `INTERNAL_API_TIMEOUT_MS` | 1–300000 ms per internal API call. | `10000` | no |
| `HEARTBEAT_SECONDS` | 1–300 s between heartbeats — the config channel's period. | `30` | no |

</details>

<details>
<summary><strong>Stage retry timing</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `RETRY_BASE_DELAY_MS` | 1–60000 ms before the first stage retry. Host timing, so it is exempt from the config channel. | `250` | no |
| `RETRY_JITTER_MS` | 0–60000 ms jitter; must not exceed `RETRY_BASE_DELAY_MS`. | `50` | no |

</details>

<details>
<summary><strong>Logging</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `LOG_SINK` | `stdout`, `betterstack`, `memory` or `null`. | `stdout` | no |
| `LOG_LEVEL` | `trace`, `debug`, `info`, `warn`, `error` or `fatal`. | `info` | no |
| `LOG_SINK_URL` | Ingest URL of the remote sink; required only for `betterstack`. | *(unset)* | no |
| `LOG_SINK_TOKEN` | Source token of the remote sink. | *(unset)* | no |
| `LOG_SINK_BATCH_SIZE` | 1–1000 records per ship. | `100` | no |
| `LOG_SINK_QUEUE_MAX` | 1–100000 buffered records before the oldest is dropped. | `1000` | no |
| `LOG_SINK_TIMEOUT_MS` | 1–300000 ms per ship attempt. | `5000` | no |
| `LOG_SINK_RETRY_BUDGET` | 0–10 ship retries before the batch is dropped. | `3` | no |

</details>

<details>
<summary><strong>Compute and inference</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `COMPUTE_PROVIDER` | `local`, `modal` or `vastai`: the runtime behind the compute port. | `local` | no |
| `COMPUTE_GPU` | Use the CUDA device; `false` keeps the engine on the CPU. | `true` | no |
| `COMPUTE_IMAGE_REPOSITORY` | The published image repository the plan deploys. | `ghcr.io/yahodu/openpic-worker` | no |
| `COMPUTE_GPU_CLASS` | The accelerator class the provider requests. | `A10G` | no |
| `COMPUTE_APP_NAME` | The provider-side app/function name. | `openpic-worker` | no |
| `COMPUTE_SECRET_NAME` | The operator-provisioned secret injected by name; never its value. | `openpic-worker-secrets` | no |
| `COMPUTE_TOKEN` | The provider credential, sourced from the environment; unset means none. | *(unset)* | no |
| `COMPUTE_TIMEOUT_SECONDS` | 1–86400 s per provider task. | `1800` | no |
| `COMPUTE_RETRIES` | 0–10 provider retries per task. | `2` | no |
| `COMPUTE_GRACE_SECONDS` | 1–3600 s the provider waits before killing a task. | `120` | no |
| `COMPUTE_DISK_GB` | 1–10000 GB of instance disk the provider rents. | `60` | no |
| `COMPUTE_PORTS` | Comma-separated host ports a provider publishes, same number on both sides. | *(none)* | no |
| `MODEL_CACHE_DIR` | Absolute path of the model cache; a sibling of the spool. | `/var/lib/openpic/model-cache` | no |
| `INFERENCE_BACKEND` | `onnxruntime` or `fake`. | `onnxruntime` | no |

</details>

<details>
<summary><strong>Pipeline</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `INCREMENTAL_LOOKBACK_SECONDS` | 0–86400 s of lookback under the watermark (`docs/CONVENTIONS.md` §11.1 Q2b). | `300` | no |
| `THUMBNAIL_LONG_EDGE` | 64–4096 px on the long side. | `600` | no |
| `THUMBNAIL_START_QUALITY` | 1–100 starting WebP quality. | `50` | no |
| `THUMBNAIL_MIN_QUALITY` | 1–100 quality floor when shrinking to the byte target. | `40` | no |
| `THUMBNAIL_QUALITY_STEP` | 1–50 quality decrement per attempt. | `5` | no |
| `THUMBNAIL_TARGET_MAX_BYTES` | 1024–10485760 byte ceiling of a thumbnail. | `71680` | no |
| `THUMBNAIL_PROCESSOR_VERSION` | 1–1000 processor version stamped on a derivative. | `1` | no |
| `WATERMARK_MODE` | `event` or `none`: apply the event's branding watermark. | `event` | no |
| `WATERMARK_ASSET_PATH` | Absolute path of a default watermark asset; unset means none. | *(unset)* | no |
| `WATERMARK_ANCHOR` | `bottom-right`, `bottom-left`, `top-right`, `top-left` or `center`. | `bottom-right` | no |
| `WATERMARK_OPACITY` | 1–100 percent blend of the watermark over the photo. | `50` | no |
| `WATERMARK_SCALE` | 1–100 watermark width as a percent of the long side. | `20` | no |
| `WATERMARK_VERSION` | 1–1000 watermark asset version stamped on a derivative. | `1` | no |

</details>

<details>
<summary><strong>Selfie quality gate (ADR-0026)</strong></summary>

| Variable | Purpose | Default | Required |
| --- | --- | --- | --- |
| `SELFIE_MIN_FACE_PIXELS` | 1–4096 px minimum side of the accepted face. | `100` | no |
| `SELFIE_MIN_BLUR_SCORE` | 0.0–1.0 measured blur floor; unmeasured blur is a refusal. | `0.3` | no |
| `SELFIE_BRIGHTNESS_MIN` | 0.0–1.0 lower bound of the brightness band; must be below the maximum. | `0.2` | no |
| `SELFIE_BRIGHTNESS_MAX` | 0.0–1.0 upper bound of the brightness band; must exceed the minimum. | `0.9` | no |

</details>

<details>
<summary><strong>docker compose only — never read by the worker</strong></summary>

| Variable | Purpose | Required |
| --- | --- | --- |
| `UPSTASH_REDIS_REST_URL` | REST URL the local `redis-http` shim is reached at. | compose only |
| `UPSTASH_REDIS_REST_TOKEN` | Token the shim checks (as `SRH_TOKEN`). Set `QUEUE_TOKEN` to the same value so the worker can reach the local stack. | compose only |
| `MINIO_ROOT_USER` | MinIO root user for the local stack — also the `STORAGE_ACCESS_KEY_ID` the journey uses. | compose only |
| `MINIO_ROOT_PASSWORD` | MinIO root password for the local stack — also the `STORAGE_SECRET_ACCESS_KEY`. | compose only |

</details>

> [!CAUTION]
> `uv sync --all-extras` installs **both** ONNX distributions, which share one
> `onnxruntime` module. Pick `--extra inference` (CPU) or `--extra inference-gpu`
> (CUDA), never both (`ADR-0016`). The `Dockerfile` encodes the same rule behind
> the `INFERENCE_RUNTIME` build argument.

## 🔧 Operating the worker

| Task | Command |
| --- | --- |
| Validate the environment, print the compute plan | `uv run python -m openpic_worker --plan` |
| Serve | `uv run python -m openpic_worker` |
| Follow the log | `docker compose logs -f worker` |
| Stop (drain, then exit 0) | `docker compose stop worker` |
| Scale out | `docker compose up -d --scale worker=2` |
| Check the declared indexes against the cluster | `uv run python -m openpic_worker.admin.index_check` |
| Report embedding-space coverage before a promotion | `uv run python -m openpic_worker.admin.space_coverage` |
| Backfill one embedding space in bounded steps | `uv run python -m openpic_worker.admin.vector_backfill` |

Every log line is one JSON object on stdout carrying `event` and `traceId`;
`worker.boot.ready`, `pipeline.item.claimed` and `worker.shutdown_drained` are the
three an operator greps first. No credential, embedding, object key, signed URL
or stack trace ever reaches a line.

The operator surface — failure modes, the pause switch, credential rotation, the
GPU-host runbooks — is [`docs/runbook/`](docs/runbook/): `operations.md`,
`provider-swap.md`, `model-swap.md`, plus
[`docs/GPU Runner Provisioning.md`](docs/GPU%20Runner%20Provisioning.md).

### 🚢 Deployment

The image is the deployable artifact and is tagged by commit SHA:

```bash
docker build -t openpic-worker:dev .                                     # CPU runtime
docker build --build-arg INFERENCE_RUNTIME=gpu -t openpic-worker:gpu .    # CUDA runtime
```

`cd.yml` builds `linux/amd64` only (every targeted GPU host is x86_64), scans the
image with Trivy at `CRITICAL,HIGH`, attests its provenance, and deploys to Modal
behind the `production` environment's required reviewers. With the repository
variable `DEPLOY_ENABLED` unset it builds and scans but ships nothing — a fresh
fork cannot deploy by accident. Details, secrets and variables in
[`.github/CI-CD.md`](.github/CI-CD.md).

## 🧪 Tests and quality gates

The suite is the specification. Five markers, five layers
(`docs/CONVENTIONS.md` §3):

| Layer | Command | Needs |
| --- | --- | --- |
| unit | `uv run pytest -q -m unit` | nothing — hermetic, no network |
| integration | `uv run pytest -q -m integration` | `docker compose up -d` (real replica set, Redis, MinIO) |
| e2e | `uv run pytest -q -m e2e` | the compose stack plus a fake inference backend |
| docs | `uv run pytest -q -m docs` | nothing |
| gpu | `uv run pytest -q -m gpu` | a CUDA device — `workflow_dispatch` only, never on `pull_request` |

```bash
uv run pytest -q            # the default: everything except gpu and e2e, under 60 s
uv run pytest --cov         # coverage-instrumented run; floor is 90 %
uv run ruff check .         # lint
uv run ruff format --check .# format
uv run ty check             # types, strict
```

The rules the gates enforce are not negotiable, and they are the same for a human
and an agent:

- **TDD** — a failing test first, minimum code to green, then refactor.
- **No test edits to make a suite pass.** A green suite built on a rewritten test
  is a failed delivery; raise a dispute with evidence.
- **No test-environment branches** and no fixture-specific special cases in
  production code.
- **No network in tests** — `respx` plus a socket guard that refuses any
  non-loopback connection.
- **No GPU in CI** — the device layer runs through the fake backend; the real
  engine is `gpu.yml` on a self-hosted runner.
- **Determinism** — time comes from an injected `Clock`, randomness from an
  injected `Random`, never from `sleep` or the wall clock.
- **Coverage only goes up** — the floor is `fail_under` in `pyproject.toml`;
  a shortfall is fixed with tests, never by lowering the number.

> [!NOTE]
> The default selection's 60 s budget is calibrated for a run **without** the
> compose stack, where the integration layer skips. With the stack up, raise it
> with `OPENPIC_UNIT_BUDGET_SECONDS=600` — that is a different workload, not a
> regression (`ADR-0027`, `ADR-0030`).

## 📁 Repository layout

```text
.
├── src/openpic_worker/
│   ├── boot.py              # validate the environment, then hand over to the service
│   ├── runtime/             # the composition root, scheduler, spool, clock and randomness seams
│   ├── config/              # Settings: every env knob, bounded and typed
│   ├── contracts/           # Pydantic models for every boundary (envelope, work item, report)
│   ├── pipeline/            # claim · lease · dispatch · arms · stages · outcome
│   ├── inference/           # role selection, pre-processing, engine lifecycle
│   ├── media/               # decode guards, EXIF stripping, thumbnails, watermarking
│   ├── repositories/        # MongoDB reads and the closed write surface
│   ├── ports/               # queue, storage, inference, logger, clock — the seams
│   ├── adapters/            # one adapter per port: mongo, queue, storage, api, inference, logging
│   └── admin/               # one-off `python -m openpic_worker.admin.<name>` commands
├── tests/
│   ├── unit/ integration/ e2e/ gpu/ docs/
│   ├── fixtures/ fakes/ factories/
│   └── conformance/         # the compute-swap conformance suite
├── docs/
│   ├── CONVENTIONS.md       # the authoritative engineering standard
│   ├── API Contract.md      # the normative control-plane contract
│   ├── Diagrams.md          # component, tenancy and flow diagrams
│   ├── adr/                 # one record per expensive-to-reverse decision
│   ├── assets/              # the README's two diagrams, rendered to SVG
│   └── runbook/             # operator runbooks
├── .github/                 # seven workflows, CI-CD.md, PR template, dependabot
├── Dockerfile               # digest-pinned, non-root, read-only root filesystem
├── docker-compose.yml       # mongo replica set, redis + REST shim, MinIO, the worker
├── .env.example             # the authoritative environment template
├── pyproject.toml           # dependencies, markers, ruff, coverage floor, ty
└── uv.lock                  # the commit-pinned dependency graph
```

## 🔁 CI/CD

| Workflow | Trigger | Blocks merge | Purpose |
| --- | --- | --- | --- |
| `ci.yml` | PR, push to `main` | yes | lint, format, types, tests, merge-ref re-run, integration, e2e, image build, runtime dependency audit, secret scan |
| `pr-checks.yml` | PR | yes | branch name, conventional PR title, lockfile consistency, env-var documentation |
| `codeql.yml` | PR, push, weekly | yes (Security tab) | static analysis of the Python surface |
| `security.yml` | PR, push, weekly | yes (dependency review) | dependency review, OpenSSF Scorecard |
| `cd.yml` | push to `main`, manual | — | image build/scan/attest, Modal deploy, smoke test |
| `gpu.yml` | manual | no | the real ONNX engine on a self-hosted CUDA runner |
| `pr-closure-notifier.yml` | PR closed | — | one Discord embed on merge or on close-without-merge |

Actions are pinned to full commit SHAs, `uv.lock` is committed, and `gitleaks`
scans every pull request — see [`AGENTS.md`](AGENTS.md) §8 and
[`.github/CI-CD.md`](.github/CI-CD.md).

## 📚 Documentation map

| You want | Read |
| --- | --- |
| The rules, and what "done" means | [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) |
| The contract this worker is held to | [`docs/API Contract.md`](docs/API%20Contract.md) — §10.3 worker, §10.4 queue envelope |
| Why something is the way it is | [`docs/adr/`](docs/adr/README.md) |
| How the pieces fit | [`docs/Diagrams.md`](docs/Diagrams.md) |
| Uploads, thumbnails, notifications | [`docs/Upload flow.md`](docs/Upload%20flow.md) · [`docs/Thumbnail Generation and Cache flow.md`](docs/Thumbnail%20Generation%20and%20Cache%20flow.md) · [`docs/Notification and Database Design.md`](docs/Notification%20and%20Database%20Design.md) |
| Running it in production | [`docs/runbook/operations.md`](docs/runbook/operations.md) |
| Changing the model or the provider | [`docs/runbook/model-swap.md`](docs/runbook/model-swap.md) · [`docs/runbook/provider-swap.md`](docs/runbook/provider-swap.md) |
| What CI enforces | [`.github/CI-CD.md`](.github/CI-CD.md) |
| What changed | [`CHANGELOG.md`](CHANGELOG.md) |
| How to contribute | [`CONTRIBUTING.md`](CONTRIBUTING.md) |

## 🤝 Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) first — the conventions win over any
other document. The short version:

- **One logical change per pull request**, on a branch named
  `OP-<number>-<feature|bug|task>-<slug>` or `<type>/<slug>`, squash-merged into
  `main` with a Conventional Commit title.
- **TDD is mandatory.** Paste the RED and GREEN output in the pull request body.
  A documentation-only change is the one kind that may skip it, and it must say
  so.
- **The tests belong to the Test Author.** Never edit, skip, weaken, `xfail` or
  delete a test to make a suite pass.
- **An expensive-to-reverse decision needs an ADR** in `docs/adr/`, with its
  row in `docs/adr/README.md`, in the same pull request.
- Contributions are accepted from contributors the owner added to the
  repository. Unsolicited pull requests may be closed without review.

Autonomous agents follow the same rules plus the operating rules in
[`AGENTS.md`](AGENTS.md): stay in the worktree you were given, never write to
`main`, never modify tests, and report what you measured rather than what you
expect.

## 🔐 Security

Do **not** open a public issue for a vulnerability. Use
[GitHub private security advisories](https://github.com/yahodu/openpic-worker/security/advisories/new)
with the affected component, a reproduction and the impact — see
[`SECURITY.md`](SECURITY.md) for scope and the credential material this
repository handles.

This repository runs on third-party GPU hosts, so the credential material is
worth more than the code: no secret in a commit, an image layer, a log line, a
report body or an issue. `.env.example` carries names and placeholders only.

## 📄 License

[OpenPic Proprietary License](LICENSE) — Copyright © 2026 OpenPic. All rights
reserved.

The software is not open source. Use, modification and distribution are governed
by the license terms; contributions are accepted under the licence grant in
`LICENSE` §6 (see [`CONTRIBUTING.md`](CONTRIBUTING.md) §10). For licensing or
commercial use, contact <https://openpic.in>.

## 🤖 For automated agents

The non-interactive path, in order, with the failure each step prevents:

```bash
uv sync --frozen --extra inference            # never --all-extras (both ONNX distributions)
cp .env.example .env                          # placeholders only; .env stays untracked
docker compose up -d && docker compose ps     # wait for every service to be healthy
uv run python -m openpic_worker --plan        # config-only probe: exits 2 and names the bad keys
uv run pytest -q                              # default selection: unit/docs, no gpu, no e2e
uv run python -m openpic_worker               # serve; SIGTERM drains and exits 0
```

Rules that save a wasted run:

1. **Read [`AGENTS.md`](AGENTS.md) before writing anything**, then
   `docs/CONVENTIONS.md` §1 (what the worker may write), §11.1 (the open contract
   questions — do not "fix" them in a worker PR), and the test that defines your
   change.
2. **The suite is the specification, and the tests are not yours to edit.**
3. **Configuration is not a free-for-all**: a matching decision comes from the
   config channel, never from a new environment variable, and a new `Settings`
   field needs a line in `.env.example`.
4. **The e2e and integration layers need the compose stack up.** With it up, the
   default selection runs the integration layer for real and can exceed its 60 s
   budget — that is a workload difference, not a regression; raise the ceiling
   with `OPENPIC_UNIT_BUDGET_SECONDS`.
5. **Never commit a secret, an object key or a signed URL.** A secret scan runs
   on every pull request.
