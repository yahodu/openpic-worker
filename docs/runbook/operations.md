# Operations runbook

The OpenPic worker is a long-running, pull-based consumer: one process per GPU,
two logical queues (`q:selfie` before `q:image`), a bounded spool for in-flight
downloads and a model cache. It is not a web service — it has no route, no
health endpoint and no scheduler of its own (`docs/CONVENTIONS.md` §1.1, §7).

This runbook is the operator's surface: start, stop, scale, restart, read the
log, and recover from the eight failure modes in §3. Where a behaviour is
pinned by a test, the entry names the test; a step that has **not** been run
against the compose stack is marked **unexecuted**, because a claim that has
never been executed reads like evidence.

**Redaction rule.** Never paste a credential, a signed URL, an object key or a
connection string into a ticket, a chat or a log line. Name the variable and the
place it is set (`docs/CONVENTIONS.md` §6.5). The worker already redacts the
seven `SecretStr` values and every `Authorization` header at the port; a log
line you quote is safe only after that filter, and a command line you paste is
not.

## 1. Start, stop, scale and rolling restart

The stack is the compose file in this repository (`docker-compose.yml`): mongo
with a single-node replica set, redis plus the Upstash-compatible REST shim,
MinIO, and the worker itself. Every port binds loopback only.

A fresh stack is not runnable until three things exist that `docker compose up`
does not create. **Boot preconditions**, in the order the boot reads them:

1. **The `platformSettings` singleton.** It is a database document, not an
   environment variable. Without it the worker exits 2 and logs
   `worker.boot.failed` with `keys: ["platformSettings"]`
   (`docs/Notification and Database Design.md` §20.4).
2. **One active `faceModels` row per required role** — `detection`,
   `landmark2d`, `attribute` and `recognition` — in the space the singleton's
   `face.activeSpaceKey` names. A missing row exits 2 and logs
   `inference.model_load_failed` with the role that is absent, not
   `worker.boot.failed` (`docs/Notification and Database Design.md` §17.2).
3. **The model artifacts in `MODEL_CACHE_DIR`, and a readable watermark asset at
   `WATERMARK_ASSET_PATH`.** The cache is a mount, not a seed: this image has no
   downloader, so with the `onnxruntime` backend (the default) a cold cache is a
   fatal `inference.model_load_failed` at boot and not a slow first item
   (ADR-0016). Only `INFERENCE_BACKEND=fake` loads without artifacts, which is
   how CI and the journey run. `WATERMARK_ASSET_PATH` is required whenever
   `WATERMARK_MODE` is `event`, which is the default.

`tests/e2e/seeding.py` is the worked example: it writes the singleton, the four
`faceModels` rows and the objects the journey reads, so the shape of each
precondition is there to copy.

Then start the stack:

```bash
cp .env.example .env       # then fill in the placeholders; never commit .env
docker compose up -d       # backing services first, then the worker
docker compose ps          # healthy only once the preconditions above exist
```

The worker validates its whole environment configuration at boot and exits
non-zero on a bad value **before it claims anything**: a container that cannot
start is a configuration error, not a crash. On success it logs one
`worker.boot.ready` with `workerId`; on failure it logs `worker.boot.failed` with
the offending environment keys (`tests/integration/test_boot.py`). The
healthcheck runs that same entry point in its non-serving `--plan` mode — it
loads the settings, prints the compute plan and exits — so a probe never boots a
second worker, and an unconfigured container reports itself unhealthy instead of
being killed at the 10 s timeout.

Stop with a signal, never with a kill:

```bash
docker compose stop worker       # SIGTERM: stop claiming, drain, flush, exit 0
docker compose logs -f worker    # the last line of a clean stop is worker.shutdown_drained
```

SIGTERM starts the drain, and the drain is bounded by `SHUTDOWN_GRACE_SECONDS`
(default 25, allowed 1–300) which must stay inside the compose file's
`stop_grace_period` of 30 s. An idle stop spends that whole budget: with nothing
in flight, a measured stop logged `worker.shutdown_drained durationMs=25004
count=0`, so `docker compose stop` waits about 25 s even on an empty queue. A
second signal exits immediately, because the process is crash-only on purpose: a
stuck in-flight item must not hold a container open
(`tests/unit/test_shutdown.py`, `tests/integration/test_shutdown_at_ready.py`).

Scale out by adding replicas, never by raising the concurrency past the GPU's
budget:

```bash
docker compose up -d --scale worker=2
```

`replicas` is the only scale knob; `MAX_CONCURRENCY` (default 8, allowed 1–512)
bounds the work **inside** one process. One process per GPU is the design
(§7 concurrency): two replicas on one device will contend for the same CUDA
context and the second one's engine load fails.

Two filesystems are writable, and only two: `SPOOL_DIR` (default
`/var/lib/openpic/spool`, wiped at boot) and `MODEL_CACHE_DIR` (default
`/var/lib/openpic/model-cache`). The compose service mounts them as
`worker-spool` and `worker-model-cache`, runs `read_only: true` and runs as uid
10001. A path outside those two is a permission error at the first upload, not a
deployment bug (§9 least privilege).

### 1.1 The pause switch

The worker stops claiming on request without a restart. The switch is
`pauseRequested` in `platformSettings` — a matching decision on the **config
channel**, never an environment variable (§7):

```bash
# set platformSettings.pauseRequested = true; the next heartbeat applies it
docker compose logs -f worker | grep -E 'worker.paused|worker.resumed'
```

`worker.paused` at `info` means it finished the in-flight items and claims
nothing new; `worker.resumed` means it is claiming again. Use it before draining
a database or rotating a credential (`tests/unit/test_config_channel.py`).

### 1.2 Reading the log

Every line is one JSON object on stdout with `event` and `traceId`; the level
policy is §6.2 and the field dictionary is §6.3. To follow one work item:

```bash
docker compose logs worker | grep '"traceId":"<the traceId from the claim line>"'
```

The quick filters an operator actually needs:

```bash
docker compose logs worker | grep 'pipeline.item.claimed'    # throughput
docker compose logs worker | grep '"level":"error"'          # what broke
docker compose logs worker | grep 'pipeline.item.abandoned'  # what was given up
```

## 2. Where the configuration comes from

Two channels, and they must not be confused:

- **Environment** — endpoints, credentials, concurrency, paths, bounds. Every
  key is a `Settings` field with a range validator, and `.env.example` is the
  template (`docs/CONVENTIONS.md` §7). A new key needs a line there and a
  `Settings` field, or the boot validation refuses it.
- **Config channel** — `platformSettings` in the database, applied on the
  heartbeat every `HEARTBEAT_SECONDS` (default 30, allowed 1–300): thresholds,
  `matchLimit`, `minDetScore`, `exactSearch`, `activeSpaceKey`, `leaseMinutes`,
  `maxAttempts`, `pauseRequested`. The worker refuses these names from the
  environment at boot, so a stale `.env` cannot silently override a decision.

A successful apply logs one `worker.config.applied`; a body that no longer
matches its schema logs `worker.config.reload_failed` and the **previous**
configuration stays in force. That is deliberate: a bad config must not take the
fleet down (`tests/unit/test_heartbeat.py`).

## 3. Failure modes

One row per symptom the operator can see. The **Grep** column is the filter you
append to `docker compose logs worker | …`; the action is what you do next.
Every row names the contract section it comes from, and the event name is the
one the code emits — the emitting module is in the table after this one.

| Event | What you see | Grep | Action | Contract |
| --- | --- | --- | --- | --- |
| `pipeline.lease_lost` | another worker took the item; nothing was written | `grep pipeline.lease_lost` | do nothing: the item is abandoned by design and will be claimed again. If it repeats for one `itemId`, check for two workers with the same `WORKER_ID` | §8.1 |
| `queue.poison_message` | a payload that cannot be parsed; the message is lost, once | `grep queue.poison_message` | read the `queueKey` and the parse reason, fix the producer or the envelope, then re-enqueue from the source of truth. Do **not** requeue the same bytes | §10.4 |
| `logging.sink_dropped` | the remote sink refused a batch; stdout still has every line | `grep logging.sink_dropped` | check `LOG_SINK_URL` and `LOG_SINK_TOKEN`, then look at `droppedCount`. The local stdout stream is the fallback, so tail the container until the sink recovers | §6.1 |
| `pipeline.backpressure` | the queue is deeper than the pause depth; claiming pauses | `grep pipeline.backpressure` | raise `QUEUE_PAUSE_DEPTH` only with a GPU budget for it, otherwise scale out or let the backlog drain; `pipeline.backpressure.cleared` says it resumed | §7 |
| `contract.unknown_enum` | upstream sent an enum value the model does not know, and a documented default was used | `grep contract.unknown_enum` | open a contract amendment on the control-plane lane; never add the value to the worker first. The item still completes on the safe default | §4 |
| `contract.upstream_drift` | a payload no longer matches its pinned schema | `grep contract.upstream_drift` | stop treating that arm's results as correct, capture the shape (ids and field names only, never values) and open the amendment. Expect the same line for every item until it is fixed | §4 |
| `inference.cpu_fallback` | no CUDA device, or the engine did not bind to one; the worker runs on the CPU and is slow | `grep inference.cpu_fallback` | run `nvidia-smi` in the container, check `COMPUTE_GPU`, restart the container. Results stay correct; only latency and throughput change | §6.2 |
| `pipeline.spool_full` | the spool is at `SPOOL_MAX_BYTES` and uploads are refused | `grep pipeline.spool_full` | let the batch finish, raise `SPOOL_MAX_BYTES` only with disk headroom, or reduce `MAX_CONCURRENCY`. The spool is wiped at boot, so a restart is always a safe last resort | §7 |

The emitting modules:

| Event | Module |
| --- | --- |
| `pipeline.lease_lost` | `openpic_worker/pipeline/lease.py` |
| `queue.poison_message` | `openpic_worker/adapters/queue/upstash.py` |
| `logging.sink_dropped` | `openpic_worker/runtime/lifecycle.py` |
| `pipeline.backpressure` | `openpic_worker/pipeline/scheduler.py` |
| `contract.unknown_enum` | `openpic_worker/contracts/work_items.py` |
| `contract.upstream_drift` | `openpic_worker/runtime/config_channel.py` |
| `inference.cpu_fallback` | `openpic_worker/inference/device.py` |
| `pipeline.spool_full` | `openpic_worker/runtime/spool.py` |

Every one of those names is a string literal in the module beside it, so a
renamed event is a compile-time-looking wire break, not a silent blind spot.

## 4. Recovery actions

| Symptom | Action |
| --- | --- |
| the container restarts in a loop with `worker.boot.failed` | the `keys` list names the environment key that failed: fix that line in `.env`; the value itself is never printed |
| `worker.boot.failed` carries `keys: ["platformSettings"]` | the database singleton is absent, not an environment value: seed `platformSettings` (§1). An unreadable singleton is the same exit 2 and names `MONGODB_URI` instead |
| the container exits 2 with `inference.model_load_failed` | the registry or the cache is incomplete, not a bad environment value: check that the active space has one active `faceModels` row per required role and that `MODEL_CACHE_DIR` holds the artifacts (§1). The line names the missing roles |
| no work at all, queue non-empty | check `worker.heartbeat.failed` (the control plane is unreachable) and `worker.heartbeat.depth_unknown` (the queue depth cannot be read) before touching the worker |
| items claim and never finish | look for `runtime.retry.exhausted` and `pipeline.item.failed`; a single item that repeats is a poison payload, a whole batch is a backing service |
| the model cache is empty after a restart | not expected at runtime: `start_engine` loads the model set before the first claim, so with the `onnxruntime` backend an empty `MODEL_CACHE_DIR` is a fatal `inference.model_load_failed` at boot (`_NoModelSource`, ADR-0016). Provision the artifacts before starting (§1) |
| a promotion is half-done | stop claiming with `pauseRequested`, then run the index and space commands below; both are read-only |

The one-off admin commands, none of which run at boot (§7):

```bash
python -m openpic_worker.admin.index_check
python -m openpic_worker.admin.space_coverage --space-key <spaceKey>
```

## 5. What this runbook does not cover

- **Provider or model swaps** — see `docs/runbook/provider-swap.md` and
  `docs/runbook/model-swap.md`.
- **GPU host provisioning** — see `docs/GPU Runner Provisioning.md`; a host is an
  operator's job, and the worker never rents or provisions one at boot.
- **The control plane** — the report route owns the terminal state, the selfie
  projection and the match notifications. A notification that did not arrive is
  a control-plane investigation, never a worker one (`docs/CONVENTIONS.md` §1.2,
  §1.3).
