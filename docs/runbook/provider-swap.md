# Provider-swap runbook

Every backing service sits behind a port, and the implementation behind a port is
chosen by one environment variable (`docs/CONVENTIONS.md` §7: "swapping a vendor
touches one adapter and one `Settings` field"). The configuration half of every
swap is one field in `openpic_worker/config/settings.py`; the adapter half is one
module that implements an interface in `openpic_worker/ports/` or
`openpic_worker/logging/port.py`.

This runbook is one section per seam: the module, the variable, the conformance
suite that proves the new adapter, the rollback, and what the swap leaves alone.

**Status.** The rollback commands and the conformance runs below are the ones the
suites execute in CI, so they are **tested**; the provider-side provisioning
steps are **unexecuted** — no Modal or Vast.ai account is reachable from this
repository, and nothing here has been run against one.

**Redaction rule.** Never paste a credential, a provider token, a signed URL or a
connection string into a ticket. Name the variable and the place it is set
(§6.5). A provider token is a `SecretStr`; the worker never logs it, and neither
does the operator.

**The shape of every swap.** Stop claiming (`pauseRequested` in
`platformSettings`), change the variable on the host, restart the worker, run the
conformance suite for that seam, then resume. The pipeline, the contracts and the
database schema do not change — that is the whole point of the port.

## 1. The log sink

- **Port:** `openpic_worker/logging/port.py` — one `log(level, event, **fields)`
  surface. Application code never imports a vendor SDK (§6.6).
- **Switch:** `LOG_SINK`, one of `stdout` (default), `betterstack`, `memory`,
  `null`. `memory` and `null` exist for tests and benchmarks; a production host
  says `stdout` or `betterstack`.
- **Shipped adapters:** `openpic_worker/logging/stdout_sink.py` (one JSON object
  per line — the twelve-factor stream and the fallback when a remote sink is
  down) and `openpic_worker/adapters/logging/betterstack.py` (tees to stdout and
  ships batches over `httpx`).
- **Its settings:** `LOG_SINK_URL`, `LOG_SINK_TOKEN`, `LOG_SINK_BATCH_SIZE`,
  `LOG_SINK_QUEUE_MAX`, `LOG_SINK_TIMEOUT_MS`, `LOG_SINK_RETRY_BUDGET`.
- **Prove it:**

```bash
uv run --frozen pytest -q tests/conformance/test_log_sink.py
uv run --frozen pytest -q tests/unit/test_log_sink_swap_surface.py
```

- **Rollback:** set `LOG_SINK` back to `stdout` and restart. Nothing is lost: a
  failed ship already logs `warn logging.sink_dropped` with `droppedCount` and
  discards the batch after `LOG_SINK_RETRY_BUDGET`, so the local stream was always
  the record of truth.
- **What does not change:** the pipeline, the contracts and the database schema.
  A new vendor is a new module behind the port plus one value; no event name
  moves, because the event vocabulary is the contract's (§6.4).

## 2. The broker

- **Port:** `openpic_worker/ports/queue.py` — claim, ack, nack, depth. The
  message is a pointer to a leased document, never a payload (§10.4 of
  `docs/API Contract.md`).
- **Switch:** `QUEUE_PROVIDER`, `upstash` (default) or `memory`.
- **Shipped adapters:** `openpic_worker/adapters/queue/upstash.py` (the
  Upstash-compatible REST protocol, which is what the compose stack's shim
  speaks) and `openpic_worker/adapters/queue/memory.py` (a process-local queue
  for tests).
- **Its settings:** `QUEUE_URL`, `QUEUE_TOKEN`, `QUEUE_TIMEOUT_MS`.
- **Prove it:**

```bash
uv run --frozen pytest -q tests/conformance/test_queue_port.py
```

- **Rollback:** set `QUEUE_PROVIDER` back to `upstash` and point `QUEUE_URL` at
  the previous endpoint. A message claimed under the old broker is not lost by the
  swap itself: the lease is in MongoDB and expires, so the item is claimable
  again (§18.2 of `docs/Notification and Database Design.md`).
- **What does not change:** the pipeline, the contracts and the database schema.
  The two queue keys (`q:selfie` then `q:image`), the envelope and the claim
  semantics are the port's, not the vendor's.

## 3. The object store

- **Port:** `openpic_worker/ports/storage.py` — presigned read, presigned write,
  delete, over two buckets.
- **Switch:** `STORAGE_PROVIDER`, `s3` (default) or `memory`.
- **Shipped adapters:** `openpic_worker/adapters/storage/s3.py` (any
  S3-compatible endpoint: MinIO locally, R2 or S3 in production) and
  `openpic_worker/adapters/storage/memory.py` (an in-process store for tests).
- **Its settings:** `STORAGE_ENDPOINT`, `STORAGE_REGION`,
  `STORAGE_ACCESS_KEY_ID`, `STORAGE_SECRET_ACCESS_KEY`, `STORAGE_ALLOWED_HOSTS`,
  `STORAGE_BUCKET_ORIGINALS`, `STORAGE_BUCKET_THUMBNAILS`, `STORAGE_TIMEOUT_MS`.
- **Prove it:**

```bash
uv run --frozen pytest -q tests/conformance/test_storage.py
```

- **Rollback:** restore the previous `STORAGE_ENDPOINT` and the key that reads
  the previous buckets. Objects written to the new store are already reported to
  the control plane, so a rollback must leave the new bucket readable until the
  in-flight items finish; the derivative record is the list of what was written.
- **What does not change:** the pipeline, the contracts and the database schema.
  The key grammar is derived from a validated hash and a format allow-list
  (`openpic_worker/adapters/storage/keys.py`, ADR-0013), so the same object lands
  at the same key in any S3-compatible store. The specs run at the httpx
  transport layer, not against a vendor (ADR-0012).
- **Hard rules:** the credential can read the originals bucket and write the
  thumbnails bucket only (§9 least privilege), and `STORAGE_ALLOWED_HOSTS` is a
  bare-host allow-list — a scheme, a port or a wildcard in that value is a boot
  error, because the worker never fetches a URL a message supplied.

## 4. The compute provider

- **Port:** `openpic_worker/ports/compute.py` — a pure plan in, a task out. The
  plan is built by `openpic_worker/compute/plan.py` and carries no credential
  (ADR-0019).
- **Switch:** `COMPUTE_PROVIDER`, `local` (default), `modal` or `vastai`.
- **Shipped adapters:** `openpic_worker/adapters/compute/local.py`,
  `openpic_worker/adapters/compute/modal.py` and
  `openpic_worker/adapters/compute/vastai.py`, selected by
  `openpic_worker/adapters/compute/get_provider.py`.
- **Its settings:** `COMPUTE_GPU`, `COMPUTE_IMAGE_REPOSITORY`,
  `COMPUTE_GPU_CLASS`, `COMPUTE_APP_NAME`, `COMPUTE_SECRET_NAME`,
  `COMPUTE_TOKEN`, `COMPUTE_TIMEOUT_SECONDS`, `COMPUTE_RETRIES`,
  `COMPUTE_GRACE_SECONDS`, `COMPUTE_DISK_GB`, `COMPUTE_PORTS`.
- **Order.** Modal is the preferred provider; Vast.ai is the second.
- **Provisioning is an operator action, never something the worker does at boot.**
  For Modal: create the app, push the published image, create the secret named by
  `COMPUTE_SECRET_NAME`, then set `COMPUTE_PROVIDER` and `COMPUTE_APP_NAME`. For
  Vast.ai: create the account key, pre-provision the template, then set the same
  two variables. The worker reads a plan and submits a task; it never rents
  hardware, never creates a secret and never calls a provider at startup, so a
  missing account is a task failure (retryable) and not a boot failure.
- **Prove it:**

```bash
uv run --frozen pytest -q tests/conformance/test_compute_provider.py
uv run --frozen pytest -q tests/unit/test_compute_plan.py
```

- **Rollback:** set `COMPUTE_PROVIDER` back to `local` and restart. Tasks the
  provider still runs are independent of the worker; the lease expires and the
  item is claimable again, so an abandoned provider task costs one retry
  (ADR-0021).
- **What does not change:** the pipeline, the contracts and the database schema.
  The provider never sees a vector, a signed URL or a credential: it gets a plan
  that names an image, a class and a secret **name** (ADR-0019).

## 5. The inference engine

- **Port:** `openpic_worker/ports/inference.py` — detect, embed, liveness, one
  model load per process.
- **Switch:** `INFERENCE_BACKEND`, `onnxruntime` (default) or `fake`.
- **Shipped adapters:** `openpic_worker/adapters/inference/onnx.py` (the real
  engine) and `openpic_worker/adapters/inference/fake.py` (deterministic bytes in,
  detections out — what CI and the e2e journey use), selected by
  `openpic_worker/adapters/inference/get_engine.py`.
- **Its settings:** `COMPUTE_GPU` (false keeps the engine on the CPU),
  `MODEL_CACHE_DIR` (where the weights live, alongside the spool mount).
- **Prove it:**

```bash
uv run --frozen pytest -q tests/conformance/test_inference_port.py
```

- **Rollback:** set `INFERENCE_BACKEND` back to `onnxruntime` (or `fake` on a host
  without a device) and restart. The engine is loaded once at boot, so a restart
  is the rollback — a failed load is a `fatal` log and a non-zero exit, never a
  half-loaded process (ADR-0015).
- **What does not change:** the pipeline, the contracts and the database schema.
  The pre-processing is selected by role and by the registry source, not by the
  backend (ADR-0017), and an engine contract breach is a terminal
  `internal_error` for that item (ADR-0024). `onnxruntime` is an optional extra
  and the CUDA image build is opt-in (ADR-0016), so a host without a GPU runs the
  same code with `COMPUTE_GPU` false and logs `inference.cpu_fallback`.

## 6. What a swap never touches

- **The pipeline.** The stages, the arms and the queues are above the ports.
- **The contracts.** The envelope, the work-item documents and the report body
  are pinned by `docs/API Contract.md`; a vendor swap changes no field.
- **The database schema.** The collections, the indexes and the config channel
  are in `docs/Notification and Database Design.md`.
- **The environment surface elsewhere.** Add a key to `.env.example` and to
  `openpic_worker/config/settings.py` or the boot validation refuses it; never
  read a new name straight from the environment (§7).
