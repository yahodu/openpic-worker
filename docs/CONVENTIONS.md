# Engineering Conventions — OpenPic Python Worker

Authoritative engineering standard for this repository. Every story, every PR and
every autonomous agent is held to it. `AGENTS.md` is the agent entry point; this
file is the detail it links to.

If a convention creates friction, raise it via an ADR (`docs/adr/`) — never bypass
it silently. When two documents disagree, apply §11.

---

## 1. Scope, and the contract this worker is held to

### 1.1 What the worker is

A long-running, pull-based, GPU-bound consumer of the OpenPic face pipeline. It
claims work from two logical queues (`q:selfie` before `q:image`), leases the work
item in MongoDB, downloads the original from object storage, runs detection and
recognition, writes faces and matches, generates the thumbnail derivative, and
reports the verdict to the control plane.

It is **not** a web service, **not** a scheduler, and **not** a notification
producer. Those are the Next.js control plane's jobs (contract §10.2, §10.3;
`openpic-webapp` ADR-0808, ADR-0830, ADR-0849).

### 1.2 The worker's write surface — closed list

The worker writes to MongoDB directly, and only these fields. Anything else is a
review blocker.

| Collection | What the worker may write | Why |
|---|---|---|
| `event_images` | `faceCount`; `processing.{status:processing, leaseExpiresAt, workerId, startedAt, attempts}` on claim/renewal | §4.4 returns `faceCount`; §18.2 makes `processing` the durable job state |
| `selfies` | `embedding`, `spaceKey`; `processing.{…}` lease fields on claim/renewal | The query vector must survive for reuse and incremental runs |
| `imageFaces` | Full upserts on `{imageId, faceIndex}` | §17.3; the only producer of this collection |
| `face_matches` | Full upserts on `{profileId, imageId, faceIndex}` | §17.5; the only producer of this collection |
| `attendee_event_profiles` | **Only** in the `match_incremental` arm: `status`, `matchCount`, `lastMatchRunAt`, `updatedAt`, pointer-guarded (ADR-0007) | No `match_incremental` report kind exists; every other transition is the report route's |

Everything else goes through `POST /api/v1/internal/worker/report`: the terminal
`processing.status`, `quality`, `liveness`, the event-image recount trigger and
the selfie→profile projection. Writing those twice creates a race the server
cannot arbitrate (ADR-0830 §7, ADR-0834 §3, ADR-0837).

### 1.3 Hard rules

- **The vector search runs inside MongoDB.** The worker builds a `$vectorSearch`
  aggregation and receives decisions, not candidate sets (contract §10.3.1,
  "constraint C3"). Loading vectors into Python to compare them is a contract
  violation, not an optimisation.
- **The message is a pointer.** No payload, no URL, no embedding, no broker id in
  a domain field (contract §10.4).
- **No notification client, no domain-event producer.** The report route is the
  single publisher of match outcomes (`attendee.matches.ready` / `.new`); §10.3.2
  offers `/internal/domain-events` and the shipped server has narrowed that to
  report-only. Recorded divergence: ADR-0004, to be ratified by a contract
  amendment — do not "fix" it in a worker PR. See §11.1 for this and the other
  open questions before touching the pipeline.
- **Every tenant-scoped filter carries `tenantId`.** A filter without it is a
  review blocker (§9).
- **The worker never trusts the envelope for state.** It re-reads the document at
  claim time and rejects a document whose `tenantId`/`eventId` disagree with the
  envelope (§10.4).

---

## 2. TDD iron law

- **Never write production code without a failing test.** Work in vertical tracer
  bullets: one failing test → minimal code to green → refactor.
- Order of operations: write the test (**RED**), confirm it fails for the right
  reason, write the minimum code (**GREEN**), run the single test, then the full
  suite, then **REFACTOR** while staying green.
- Run the single test first — `uv run pytest tests/unit/test_claim.py::test_two_claims_one_winner -q`
  — then the whole suite before commit.
- **Paste the RED and GREEN command output in the PR description.** A PR without
  both is not reviewable. RED output must show the assertion failure, not an
  import error from a module that should already exist.
- Tests are owned by the Test Author. Implementers and agents never edit, skip,
  weaken, `xfail`, or delete a test to make the suite pass. A green suite built on
  a rewritten test is a failed delivery — raise a dispute instead.
- A story that ships no production code (documentation, runbook, ADR only) is the
  only kind that may skip this law, and it must say so in the card.
- Every bug fix starts with a regression test that fails on the current trunk.

---

## 3. Test pyramid and doubles

| Layer | Tooling | Use for |
|---|---|---|
| Unit | `pytest`, `pytest-asyncio`, `pytest-mock`, `polyfactory` | Pure builders, mappers, validators, redaction, threshold maths, pipeline-stage construction |
| Integration / contract | `pytest` + a real `mongod` **replica set**, real Redis, real MinIO/S3-compatible store, `respx` | Claim/lease races, transactions, unique-index idempotency, queue semantics, signed requests, end-to-end item processing |
| E2E | `pytest` against the docker-compose stack with a **fake** inference backend | Multi-component journeys: enqueue → claim → process → report → observable state |

- **The e2e layer is a merge gate, not a local extra.** `CI / E2E (compose stack)`
  boots the same compose services the integration job boots on every PR. It runs
  `uv run --frozen pytest -q -m e2e tests/e2e/test_quality_gates.py` first, with
  the stack down, so §3's plain ceiling bounds the nested default selection as
  calibrated (`ADR-0030`), then
  `uv run --frozen pytest -q -m e2e --deselect tests/e2e/test_quality_gates.py`
  against the live stack. It is a G3 gating name (§10.1), so a journey regression,
  or a return of the deadline burn the layer's own budgets cap, reddens the PR
  head instead of waiting for a hand run.
- **MongoDB integration tests run against a real replica set**, never a mock —
  multi-document transactions and `findOneAndUpdate` semantics are the thing under
  test. `mongodb-memory-server` is a Node package; here the fixture starts
  `mongo:7` with `--replSet` through `docker compose` and calls `rs.initiate()`.
- **No test touches the network.** `respx.mock(assert_all_mocked=True)` is
  installed by an autouse fixture for every test that can egress, and a session
  fixture patches `connect`, `connect_ex`, `sendto`, `sendmsg` and
  `getaddrinfo` to raise `NetworkAccessError` on any non-loopback address: a
  raw socket — stream or datagram — or a name lookup cannot egress, while
  loopback and unix-domain sockets stay reachable for the compose stack. An
  unhandled request is a bug, not a warning.
- **No GPU in CI.** GitHub-hosted runners have no CUDA device. Every test
  exercises the inference port through a fake backend. Anything that genuinely
  needs a GPU carries `@pytest.mark.gpu` and runs only on a self-hosted runner
  through `workflow_dispatch` — never on `pull_request`.
- **Markers are enforced.** `unit`, `integration`, `gpu`, `e2e`, `docs`; the
  default `pytest` run is `-m "not gpu and not e2e"` and must stay under 60 s.
  That 60 s bounds the default selection **as it runs without the backing
  services** — the workload `ADR-0027` calibrated it on, where the integration
  layer skips (the CI `Tests` and merge-result steps). With the compose stack up
  the same command executes that layer for real and is a **different workload**:
  the plain ceiling does not bound it, CI must not assert it against one, and the
  `E2E (compose stack)` job runs the gate specs with the stack down and the
  journey specs with it up (`ADR-0030`). A developer who runs the default command
  with the stack up raises the ceiling with `OPENPIC_UNIT_BUDGET_SECONDS` or reads
  the report as a workload note, not a regression.
  The coverage-instrumented run carries its own ceiling: `pytest --cov` — the
  command the CI `Tests` step runs — must stay under 90 s, because coverage's
  tracer observes every line the suite executes and inflates the measured `call`
  total by a load-dependent factor: +10.9 % to +126.6 % (1.11×–2.27×) across
  every session recorded so far — thirteen back-to-back pairs — so the inflation
  is a spread, not a constant, and no narrower band reproduces across sessions;
  the ceiling is calibrated on CI's absolute instrumented run, never on the ratio
  (`ADR-0027` amendments).
  Measured with every test passing: 61.6 s on PR #297 head
  `3e431e7` (3204 tests), 63.1 s on `main` `2dfd222` (3129 tests) and 62.7 s
  locally with the exact CI command, against a plain run of the same selection
  that stays inside 60 s. Both ceilings are enforced by
  `tests/fixtures/budget.py`, chosen from the command line rather than from the
  machine, and `OPENPIC_UNIT_BUDGET_SECONDS` overrides whichever applies
  (`ADR-0027`). A violation names the ceiling it broke and, for an instrumented
  run, the instrument, so a report can never be read against the wrong number.
- **Determinism.** No `sleep` for synchronisation, no wall-clock assertions, no
  ordering assumptions that the contract does not state. Time comes from an
  injected `Clock`; randomness from an injected `Random`/seeded jitter.
- **Every test is isolated.** Fixtures create their own tenant/event ids; no test
  depends on another's writes; the Mongo, Redis and object-store fixtures reset
  between tests in the integration suite. Both buckets (`originals`,
  `thumbnails`) are emptied before and after every integration test, and the
  queue is emptied with `FLUSHDB` through the Upstash-compatible REST shim.
- **Coverage** floor lives in `[tool.coverage.report].fail_under` (90), and
  `openpic_worker/adapters/**` may be excluded only for lines that cannot execute
  in CI — with the exclusion named in the module docstring.
- **Playwright is not used here.** The worker has no browser surface. Do not add
  `pytest-playwright` "for completeness".
- **Spec labels are class-owned.** Each spec class in
  `tests/unit/test_repo_standards.py` owns one unique `U<n>` label in its own
  docstring; the module docstring carries no numbered list; labels are never
  renumbered or reused, and a new class takes `max + 1`. The pin
  `TestSpecLabelDiscipline` enforces it (`ADR-0008`).

---

## 4. Pydantic contracts and fixtures

- Every boundary has a model: the queue envelope, every work-item document the
  worker reads, every command it writes, every request and response of the
  internal API, every third-party payload (storage XML/headers, Better Stack
  responses), and the worker's own configuration.
- **Write models are strict** (`extra="forbid"`, `frozen=True`). **Read models are
  forward-compatible** (`extra="ignore"`) because the control plane may add
  fields in `v1`; an unknown field must not crash a worker mid-batch. This is the
  only place the two differ, and the reason is stated in the model docstring.
- Unknown **enum values** on read fall back to a documented safe default and log
  `warn contract.unknown_enum`; unknown enum values on write are a validation
  error. Never guess a value.
- **Parse at the boundary, once.** `Model.model_validate(raw)` on ingress; never
  index into a raw `dict` in domain code. Upstream payloads are untrusted.
- **Identifiers and time are validated types**, not `str`: 24-hex `ObjectIdHex`,
  timezone-aware UTC `datetime`, `Sha256Hex`, `SpaceKey`. A model that accepts
  `str` where the contract says ObjectId is a defect.
- **Fixtures are built only through `build_x(overrides)` factories** backed by
  `polyfactory.ModelFactory` and calling `model_validate` on their own output, so
  a fixture can never drift from its schema. Never hand-write a fixture dict.
- **No `dict[str, Any]` in a domain signature.** Model the type or narrow it.
  A genuinely open payload (the domain-event payload the worker never sends) is
  not a licence to use one elsewhere.
- Serialisation is canonical: RFC 3339 UTC with milliseconds and `Z`; ints for
  bytes/durations; `null` means "known absent", never "unknown".

---

## 5. Docstrings and comments

- Docstrings on every module, public function, class, method, and every port
  implementation. Google style; enforced by ruff `D` + `ANN`.
- Each docstring states **purpose**, `Args:`, `Returns:`, `Raises:` with the
  exception type, and `Example:` for a non-trivial utility.
- Every module that implements part of the contract cites it:
  `Contract: §10.3.1 (claim and lease).` Every module that exists because of a
  decision cites the record: `ADR-0003`.
- Comment the **WHY**, not the WHAT. If the code needs a WHAT comment, rename it.
  A comment that restates the line is noise and is deleted in review.
- Public exceptions document the stable `code` they map to, because the server
  branches on `code` (contract §10.3.3).

---

## 6. Logging

### 6.1 The port, and why there is one

Application code logs through the `Logger` protocol only. It has a single
`log(level, event, **fields)` surface plus level helpers; it never knows whether
the sink is stdout, Better Stack, or a test list. The Better Stack adapter is one
module behind the port, selected by `LOG_SINK`; swapping vendors changes that
module and one env var, nothing else.

- `stdout` (default) emits one JSON object per line. This is the twelve-factor
  stream and the fallback when a remote sink is down.
- `betterstack` tees to the port's stdout **and** ships batches over `httpx` to
  the Better Stack ingesting endpoint.
- `memory` is the test sink; it records every record verbatim.
- `null` exists only for benchmarks.

A remote sink never blocks the event loop, never raises into the caller, and
never loses the local line: a failed ship logs `warn logging.sink_dropped` with
`droppedCount` and the batch is discarded after the retry budget.

No sink raises into its caller. A closed stdout drops the line — a dead stream
is a dropped line, never an exception at the call site — and a dead stdout never
latches the sink off: the next line that can be written still is.

### 6.2 Level policy

| Level | Use when |
|---|---|
| `fatal` | The process cannot continue: model load failed at startup, config invalid at boot |
| `error` | A work item or a contract broke: upstream schema drift, invariant violation, report rejected, unhandled exception in a task |
| `warn` | Degraded but continuing: CPU fallback, lease lost, poison message dead-lettered, sink dropped, CPU/GPU pressure, pause requested |
| `info` | One line per lifecycle fact: claimed, done, skipped, space switched, heartbeat started, shutdown drained |
| `debug` | Scheduler decisions, retry delays, per-stage timings |
| `trace` | Per-face geometry and per-stage internals; **off in production** |

One `info` line per item completion, not one per stage. A batch of 500 images
must not produce 5,000 info lines.

### 6.3 Field dictionary

| Field | Required | Type | Meaning |
|---|---|---|---|
| `event` | yes | string | Dotted event name, e.g. `pipeline.image.done` |
| `traceId` | yes | string | The envelope's `traceId`, propagated to every line and to the report |
| `workerId` | yes | string | Stable per process; the same value the heartbeat and report send |
| `tenantId` | no | string | When the event is tenant-bound |
| `eventId` | no | string | When the event is event-bound |
| `kind` | no | string | `event_image` / `selfie` / `match_incremental` |
| `itemId` | no | string | The work item id (never a raw object key or URL) |
| `attempt` | no | int | `processing.attempts` at the time of the line |
| `durationMs` | no | int | Elapsed time for the stage or item |
| `queueKey` | no | string | `q:selfie` / `q:image` |
| `err` | no | object | `{type, code, message, stack?}`; stack only at `error`+ |

`event` and `traceId` are mandatory on every line. A tenant- or event-scoped line
that lacks `tenantId`/`eventId` when they are known is a defect.

An item-scoped line names the envelope its own work item came from:
`tenantId` and `eventId` are that envelope's, never a sibling item's, and
`traceId` is the envelope's too. The scope is bound **once, at the item's entry**,
by `pipeline/item_scope.py`'s `item_logger`: `run_event_image_item`,
`run_selfie_item`, `run_match_incremental_item` and `run_match` each replace the
logger they were handed before their first line, and `claim_item` and
`LeaseGuard` bind the envelope they already hold. The composition root hands each
arm the process logger and never threads a scope through the arm; the logging
`handlers` mapping stays one mapping built at boot (ADR-0029). The bind is
idempotent, so a caller that already bound the same envelope loses nothing.

A tenant-scoped repository handle binds its own `tenantId` (`tenant_repo` in
`repositories/base.py`), so a mismatch or failure line names the tenant the
handle read under even when the caller handed in the process logger. A read with
no event scope of its own still names the scope it was bound to — the handle's
`tenantId`, the `traceId` of the logger in hand (the item's when the item's bind
is in hand) and, when that logger carries one, its `eventId` — and it withholds
`kind`/`itemId` because the read has no work item of its own: an asset is shared
across a tenant's events. The port refuses an item-scoped line that cannot name
its event.

Fields are passed explicitly only where no envelope is in hand — the scheduler's
own settlement lines.

The report path (§1.3) is the measured case: the process builds one
`InternalApiClient`, and per envelope one `ReportClient` and `ReportBatcher`
over `item_logger(process_logger, envelope)` — the same helper — flushed before
that envelope's work ends. A report batch never mixes
envelopes, so the 100-item cap of contract §10.3.2 is a per-envelope cap and
never a reason to combine two envelopes in one call: the answer's `leaseLost`
is a bare count, so a mixed batch would charge one item's lost lease to
every item in it.

### 6.4 Event names

`<domain>.<subject>.<verb>`, past tense for facts, present for decisions:
`pipeline.item.claimed`, `pipeline.image.done`, `pipeline.selfie.done`,
`pipeline.item.skipped`, `pipeline.lease_lost`, `pipeline.report.flushed`,
`pipeline.report.rejected`, `queue.poison_message`,
`inference.model_loaded`, `inference.cpu_fallback`,
`inference.session.release_failed`, `media.derivative.uploaded`,
`media.derivative.reported`,
`worker.paused`, `worker.resumed`, `worker.shutdown_drained`,
`worker.config.applied`, `worker.config.reload_failed`,
`worker.heartbeat.failed`, `worker.heartbeat.depth_unknown`,
`worker.heartbeat.gpu_unknown`, `contract.unknown_enum`,
`contract.upstream_drift`.

### 6.5 Redaction list

These values MUST never appear in a log field, message, error serialisation or
exception `repr`:

- passwords, API keys, access/refresh tokens, session ids, CSRF tokens, cookies
- `Authorization`, `Cookie`, `Set-Cookie` header values — log the header *name*
  and `[REDACTED]`, never the value
- webhook signing secrets and signatures; `INTERNAL_API_SECRET`
- presigned URL query strings (`X-Amz-Signature`, `sig`, `token`, `exp`) — log the
  object key's *hash* or the derivative variant, never the URL
- private keys, connection strings (`MONGODB_URI` with credentials,
  `UPSTASH_REDIS_REST_TOKEN`)
- payment card numbers, government identifiers, health data — out of scope for
  this worker, and therefore never to be accepted into it
- face embeddings and vectors, in any form, raw or base64 (biometric data)

Where correlation is needed, log a stable hash or the last four characters. The
redaction filter is applied at the port, so no adapter can bypass it; tests in
`tests/unit/test_log_redaction.py` are the enforcement.

### 6.6 Rules

- Never `print`, never `logging.basicConfig`, never `console.*`-equivalents. Ruff
  `T20` is selected and enforced.
- Never import a vendor logging SDK outside `openpic_worker/adapters/logging/`.
- Never log the request body of an internal API call, the queue payload, or the
  contents of a work-item document. Log ids.
- Exception text is untrusted: a library error may embed a URL or a token. It goes
  through the redactor before it is formatted.

---

## 7. Twelve-factor

- **Config** from environment only. No config files, no hard-coded tunables.
  Every knob is a `Settings` field with a range validator; every secret is a
  `SecretStr`. A value that changes a *matching decision* (`thresholds.match`,
  `minDetScore`, `matchLimit`, `exactSearch`, `activeSpaceKey`, `leaseMinutes`,
  `maxAttempts`, `pauseRequested`) is read from MongoDB (`platformSettings`,
  `faceModels`) — the config channel — not from env. Env carries what the host
  knows (endpoints, credentials, concurrency, paths).
- **Processes are stateless.** Nothing that cannot be rebuilt matters. The only
  local state is a bounded spool directory for in-flight downloads, wiped at boot.
  Scale-out is `replicas += 1`; behaviour must not change.
- **Logs** are an event stream to stdout; Better Stack is a consumer, not a
  dependency.
- **Backing services** (MongoDB, Redis, object storage, the internal API, the log
  sink, the inference backend) sit behind ports, selected by env. Swapping a
  vendor touches one adapter and one `Settings` field.
- **Admin processes** (index check, model backfill, coverage report) are one-off
  `python -m openpic_worker.admin.<name>` scripts. They never run at boot and are
  never route handlers.
- **Dev/prod parity.** The same adapters run everywhere; tests substitute
  doubles (`respx`, fake engine, memory queue), they never branch on `APP_ENV`.
  The one allowed difference is log verbosity.
- **Disposability.** SIGTERM → stop claiming → drain → flush → exit 0 within the
  grace period. Crash-only: a second signal exits immediately.
- **Concurrency** is one process per GPU, with bounded async concurrency inside
  it. Do not spawn a subprocess per item to "get parallelism".

---

## 8. Code

- **TypeScript-era rules, Python spelling.** `ty` in strict mode over `src/` and
  `tests/`. **No `Any`** — model the type or narrow it. `# type: ignore` needs a
  comment naming the reason and is capped at zero in `src/` (a third-party stub
  gap is the only accepted case, and it lives in `typings/`).
- **Ruff is the only linter and formatter.** `select` is broad and explicit
  (`E,F,W,I,N,UP,B,SIM,ASYNC,S,DTZ,TC,TID,RUF,PL,PERF,LOG,G,TRY,EM,ARG,PTH,D,ANN,T20`);
  every `ignore` has a one-line reason in `pyproject.toml`. Line length 100.
- **Immutability by default.** `frozen=True` models, `tuple` over mutated `list`
  in return values, no in-place mutation of a function argument. Local mutation
  inside a pure function is fine.
- **KISS, DRY, YAGNI.** Build only what a test demands. A "framework" for two
  work kinds is speculative and is rejected in review.
- **Verb–noun names**: `claim_item`, `renew_lease`, `build_match_pipeline`,
  `report_outcome`. No `Manager`, `Helper`, `Util` classes.
- **Async discipline:**
  - every I/O call has a timeout; a call without one is a bug;
  - no blocking call on the loop — decode, inference and file I/O go through
    `asyncio.to_thread` or a dedicated single-thread executor;
  - bounded concurrency with a `Semaphore`, never `asyncio.gather` over an
    unbounded input;
  - structured concurrency with `TaskGroup`; a crashed task cancels its group;
  - cancellation is honoured: no `except Exception: pass`, no swallowing
    `CancelledError`;
  - `asyncio.sleep(0)` is not a yield strategy for a busy loop.
- **No bare `except`.** Catch the narrowest type and map it into the error
  taxonomy (§8.1). An unexpected exception is logged `error` with `err` and
  converted to a retryable `internal_error` verdict — never swallowed.
- **No vendor name in a domain field or a domain vocabulary.** `StoragePort`, not
  `R2Client`; `LogSink`, not `BetterStackLogger`.
- **Dependencies are pinned** in `uv.lock`; no `*`, no git URLs without a commit
  SHA; a new runtime dependency needs a line in the PR body saying why.

### 8.1 Error taxonomy

The worker's errors are **twelve** closed rows. **Ten** may cross the report
boundary; the two that may not are `no_faces_detected` (a `done` verdict) and
`lease_lost` (abandon silently). Both internal codes cross on the `failed` arm
(`ADR-0010`), and `quality_rejected` is ADR-0026's row:

| Code | Retryable | Meaning |
|---|---|---|
| `download_failed` | yes | transient storage failure |
| `corrupt_image` | no | unreadable bytes |
| `unsupported_format` | no | upload guard gap — log as a validation gap |
| `no_faces_detected` | — | **not an error**: `done` with `faceCount: 0` — `event_images` only; a selfie with zero faces is a `quality_rejected` refusal |
| `model_load_failed` | yes | infrastructure |
| `inference_timeout` | yes | |
| `oom` | yes | retry elsewhere |
| `vector_search_failed` | yes | Atlas index unavailable |
| `lease_lost` | — | abandon silently, write nothing |
| `liveness_failed` | no | terminal even if the engine says retryable |
| `internal_error` | yes | unclassified; always logged with `err` |
| `quality_rejected` | no | the quality gate refused the photograph; retake |

---

## 9. Security

- **Tenant isolation.** Every query filter includes `tenantId`, structurally: the
  repository constructor takes the tenant id and there is no method that builds a
  filter without it. A cross-tenant document is skipped as if absent and logged
  `warn security.tenant_mismatch` without the other tenant's id.
- **Never-return / never-log.** No embedding, no object key, no signed URL, no
  provider token, no stack trace, no Mongo query text in a log line or an API
  body. The report carries ids, counts and timings only (contract §0.15).
- **Constant-time comparison** for every secret comparison (`hmac.compare_digest`),
  never `==`.
- **SSRF.** Storage endpoints come from an allow-list of hosts; the internal API
  base URL must be `https` (except an explicit `localhost` dev override). The
  worker never fetches a URL supplied by a queue message.
- **Path traversal.** Object keys are derived from a validated `Sha256Hex` and a
  format allow-list; a body-supplied key is never trusted and never accepted from
  a caller.
- **Untrusted media.** Sniff magic bytes before decode, cap decoded pixels and
  bytes, strip EXIF before any derivative is written, never `pickle`, never
  `eval`, never `subprocess` with `shell=True`.
- **Least privilege.** The container runs as a non-root uid, with a read-only root
  filesystem and **exactly two** writable mounts: the bounded spool and the model
  cache. The Mongo user is
  scoped to the pipeline database; the storage key can read originals and write
  thumbnails only.
- **Secrets** are `SecretStr`, never in `repr`, never in a Docker layer, never in
  a log. `.env.example` holds names and placeholders only.
- **Supply chain.** `uv.lock` is committed and CI runs `uv sync --frozen`;
  `pip-audit` blocks on runtime advisories; `gitleaks` scans every PR; workflow
  actions are pinned to full commit SHAs.

---

## 10. Definition of Done

A story is complete only when **all** of the following hold:

- [ ] Tests were written first and are green (RED + GREEN output in the PR).
- [ ] `uv run pytest` passes; coverage is at or above the configured threshold.
- [ ] `uv run ruff check .` and `uv run ruff format --check .` are clean.
- [ ] `uv run ty check` is clean.
- [ ] Docstrings are present on every public symbol and contract module.
- [ ] Structured logs were added for the new behaviour (§6), with the right level.
- [ ] Pydantic models and `build_x` factories exist, and the factories parse.
- [ ] The relevant contract section and ADR are cited in the module docstring.
- [ ] No hard-coded tunable: every knob is env or the config channel.
- [ ] No new dependency without a stated reason; `pip-audit` clean.
- [ ] An ADR was added in `docs/adr/` for any new decision.
- [ ] The ADR number is the `Consumes` value reserved in the card body — never
      derived from `docs/adr/README.md` — and no same-lane ADR-minting sibling is
      in flight.
- [ ] The ADR record carries its own `docs/adr/README.md` ledger row **in the same
      PR** (§12).
- [ ] The merge gate printed PASS on the exact head SHA and its output is in the
      PR (§10.1).
- [ ] The merged PR's head is archived to `refs/prhead/<n>` and its local branch
      released in the merge step, with the assertions printed (§10.2).

This list is mirrored, copy-pasteably, in `.github/pull_request_template.md`.

### 10.1 The merge gate

The merging agent evaluates these seven conditions against the PR's **current
head SHA** and pastes the output into the PR before `gh pr merge`.

- **G1** `mergeable == "MERGEABLE"` and `mergeStateStatus` ∉ {`DIRTY`, `UNKNOWN`};
  re-poll up to 5 × 3 s when `UNKNOWN`.
  **Up-to-date rider.** `MERGEABLE` alone is not enough: GitHub builds the PR's
  merge ref only when a run starts, and a push to `main` starts no PR run, so a
  behind-base head can carry a green rollup from a merge ref built against an
  older `main` — the tree the squash will produce was never run. Before G1 is
  accepted, the gate block fetches `origin/main` and then `git merge-base
  --is-ancestor origin/main "$SHA"` must succeed; the local remote-tracking ref
  is only as fresh as that fetch, and `HEAD` is the lander's checkout, not
  necessarily the PR head. When it fails, merge `origin/main` into the branch,
  push, wait for a fresh run that builds the new merge ref, and re-evaluate
  G1–G7 on the new head. That push dismisses the standing approval, because the
  `main` ruleset sets `pull_request.dismiss_stale_reviews_on_push: true`, so a
  fresh approval — or the owner's `--admin` bypass — is needed before the merge.
  **The rider is re-run immediately before `gh pr merge`**, not only when G1 is
  accepted: a `main` push between the two lands a tree no PR run built, as on PR
  #312, where the merge-ref job `146257623785` passed 21:37:46Z–21:38:56Z
  against `main = e1548da`, `#310` squash `aa71b10` landed `main` at 21:41:17Z,
  and `#312` merged at 21:43:13Z — 116 s later, behind base, on the stale PASS —
  so its squash `b91d860` was built by no PR run; a moved `main` takes the
  remedy above before the merge.
  G6 is unchanged; the repository-level equivalent is the owner's "Require
  branches to be up to date before merging" toggle on the `main` ruleset, which
  binds only merges that do not bypass the ruleset — every board merge is
  `gh pr merge --admin`, so the toggle could not enforce freshness for an agent
  merge — and the owner **declined** it on 2026-12-07 (owner card `t_b1370abb`,
  plan cannot enforce rule sets), so **no owner action is pending** and the
  re-check above is the sole enforcement for board merges; `--admin` is
  authorized only after G1–G7 PASS on an up-to-date head, and a failing gate is
  fixed and re-run, never merged (measured on PR #316: 0 reviews, `BLOCKED` at
  22:04:57Z, merged four seconds later).
- **G2** reads **per check name**, not per rollup entry: collapse the head's
  `statusCheckRollup` to one run per **workflow-qualified** name —
  `workflowName` + `" / "` + `name`, the spelling G3 uses; a `StatusContext`
  carries no `workflowName` and is keyed on its bare `name` — the latest run per
  key by `startedAt` (a `StatusContext` carries `createdAt` instead), ties broken
  on the greater check-run id; that is the run GitHub's own required-check
  evaluation sees when a key appears more than once. Grouping on the bare
  `name` is wrong: one `name` can carry two gating workflows. `Detect project
  layout` is the measured case on PR #65 head `e0405f6` — `CI`
  (runs/46477619948/job/142055944446) and `CodeQL`
  (runs/46477619922/job/142055943462), both started `2026-11-30T17:49:48Z` — so
  a per-`name` collapse keeps one and silently drops the other, and a red
  `CodeQL / Detect project layout` prints as the green
  `CI / Detect project layout`. Every gating name — the G3 set plus any
  branch-protection required check-run — must have that run `status:
  COMPLETED` with `conclusion: SUCCESS`. A name whose latest run is `FAILURE`,
  `PENDING` or `CANCELLED` fails G2. A `SKIPPED` entry fails only on a gating
  name; `OpenSSF Scorecard` (push, schedule and branch-protection only)
  and `Dependency audit (dev toolchain, non-blocking)` (deliberately
  non-blocking, `pip-audit … || true`) are not gating names, so their `SKIPPED`
  is not a G2 failure. A skipped gating name is never a pass; see the bootstrap
  carve-out under G3.
  **Superseded-run carve-out.** A `CANCELLED` entry left by a run that a later
  run of the same name superseded is not gating, and its presence in the raw
  rollup is not a G2 failure. `.github/workflows/pr-checks.yml` fires on both
  `opened` and `labeled`, and a `dependabot[bot]` PR arrives carrying two
  labels, so two `PR Checks` runs start in the same second on the same head;
  concurrency `pr-checks-<n>` with `cancel-in-progress: true` cancels the first
  mid-flight, leaving `Lockfile consistency` `CANCELLED` beside the surviving
  run's `SUCCESS` (measured on the bot heads `c508e36` of PR #48
  and `0dbb5b5` of PR #17: two runs per name, the later one green). The
  carve-out is bounded by the per-name rule — a name whose *latest* run is
  `CANCELLED` still fails G2 — so it excuses only a superseded duplicate. Do not
  delete, re-run or hide the superseded run to clean the rollup; quote the
  per-name evaluation and the raw entries beside it.
  On a `dependabot[bot]` head, the three `PR Checks` names
  `.github/workflows/pr-checks.yml` exempts — `Branch name`,
  `PR title (conventional commits)`, `Env var documentation` — are not gating
  names, so their `SKIPPED` is not a G2 failure; `Branch name` is likewise
  exempt on any `dependabot/` or `renovate/` head.
- **G3** the gating name set is present on the head:
  `CI / Detect project layout`, `CI / Lint & format`,
  `CI / Type check`, `CI / Tests`, `CI / Merge result (merge ref)`,
  `CI / Dependency audit (runtime)`,
  `CI / Integration (compose stack)`, `CI / E2E (compose stack)`,
  `CI / Image build (worker)`,
  `CI / Secret scan (gitleaks)`, `PR Checks / Branch name`,
  `PR Checks / PR title (conventional commits)`,
  `PR Checks / Lockfile consistency`,
  `PR Checks / Env var documentation`, `CodeQL / Analyze (python)`,
  `CodeQL / Detect project layout`, `Security / Dependency review`.
  **Bootstrap carve-out (G2 and G3).** Each Python name follows its own
  detector. While `CI / Detect project layout` reports no Python project
  (`pyproject.toml` absent), the eight `CI / …` names — `CI / Lint & format`,
  `CI / Type check`, `CI / Tests`, `CI / Merge result (merge ref)`,
  `CI / Dependency audit (runtime)`,
  `CI / Integration (compose stack)`, `CI / E2E (compose stack)`,
  `CI / Image build (worker)` — report
  `SKIPPED` and are neither a G2
  failure nor required by G3: *not applicable*, never passing.
  `CodeQL / Analyze (python)` follows `CodeQL / Detect project
  layout`, which also requires at least one `.py` source, so it is exempt on
  the same terms while that detector reports no Python project — no
  `pyproject.toml` or no `.py` file on the head. Every other gating name, and
  each `Detect project layout`, must still be `SUCCESS`. A head that clears a
  detector re-enables its names, and they are evaluated under the full set.
- **G4 (audit freshness)** No commit on `origin/main` in
  `<merge-base>..origin/main` may touch the audit input surface — `uv.lock`,
  `pyproject.toml`, `Dockerfile`, `.github/workflows/ci.yml` — with a commit date
  later than the head's `audit` check `completedAt`. If one did, the green
  predates a change in what `audit` means: **STALE**.
- **G5** `git diff --quiet <merge-base> origin/main -- uv.lock pyproject.toml Dockerfile .github/workflows/ci.yml`
  — if false, the merge would change the audited tree.
- **G6** on any failure: **do not merge**, do not rebase, do not `gh run rerun`,
  do not `--admin`. Comment the failing condition and route it — merge
  `origin/main` in, push, get a fresh run, re-evaluate G1–G7 on the new head.
- **G7 (ADR-carrying PRs only)** the ADR number the PR **adds** appears at **no
  other open PR head** — re-swept at the merge instant. A hit is a failure under
  G6; the lander renumbers its own unmerged record and re-runs.

```
# The G1 rider and the G4/G5 range read the local origin/main ref: refresh it
# first, and paste the fetched sha beside the rest of the gate output.
git fetch origin main
git rev-parse origin/main
N=<pr>; SHA=$(gh pr view "$N" --json headRefOid -q .headRefOid)
gh pr view "$N" --json mergeable,mergeStateStatus
gh pr view "$N" --json statusCheckRollup \
  -q '.statusCheckRollup[] | "\(.workflowName // "-")\t\(.name)\t\(.status)\t\(.conclusion)\t\(.completedAt)"'
# G2 reads the latest run of each workflow-qualified name, not every rollup
# entry (superseded duplicates stay in the raw dump above). This is the
# collapse G2 judges: group by workflow *and* job, never by .name alone.
gh pr view "$N" --json statusCheckRollup -q '
  [.statusCheckRollup | group_by([(.workflowName // ""), .name])[]
   | sort_by([(.startedAt // .createdAt // ""), (.id // 0)]) | last]
  | .[] | "\(if (.workflowName // "") == "" then "" else "\(.workflowName) / " end)\(.name)\t\(.status)\t\(.conclusion)"'
BASE=$(git merge-base "$SHA" origin/main)
# G1 up-to-date rider: a behind-base head means the last PR run built its merge
# ref against an older `main`; merge origin/main, push, and re-evaluate.
git merge-base --is-ancestor origin/main "$SHA" || echo G1-STALE
git log --format='%cI %h %s' "$BASE"..origin/main -- \
  uv.lock pyproject.toml Dockerfile .github/workflows/ci.yml
git diff --quiet "$BASE" origin/main -- \
  uv.lock pyproject.toml Dockerfile .github/workflows/ci.yml && echo G5-pass
# G7 (ADR-carrying PRs only): the number this PR adds must be absent from every other open head
N=<pr>; NUM=<NNNN>
for p in $(gh pr list --state open --json number -q '.[].number'); do
  [ "$p" = "$N" ] && continue
  sha=$(gh pr view "$p" --json headRefOid -q .headRefOid)
  gh api "repos/yahodu/openpic-worker/contents/docs/adr?ref=$sha" --jq '.[].name' |
    grep -E "^ADR-${NUM}-" && echo "COLLISION: PR #$p holds ADR-${NUM}"
done
```

### 10.2 The post-merge step

`delete_branch_on_merge` is `true` on this repository, so a merge deletes the
remote head and the local branch is the only survivor. After the squash lands, in
the same run, before the merging card completes:

1. **Read the reviewed tip from the pull ref, never from the branch:**
   `HEAD_SHA=$(git ls-remote origin "refs/pull/$N/head" | cut -f1)`
2. **Archive first** (only when the ref is absent):
   `git update-ref "refs/prhead/$N" "$HEAD_SHA"`.
3. **Release the holder, then delete with compare-and-delete:**
   `git update-ref -d "refs/heads/<head-branch>" "$HEAD_SHA"` — never
   `git branch -D`, which refuses while checked out and cannot express "only if
   the tip is still the reviewed SHA". A worktree on the branch detaches first.
4. **Assert, and quote the four lines:** `refs/heads/<head-branch>` prints
   nothing; `refs/prhead/$N` prints one line; its SHA equals `HEAD_SHA`;
   `git worktree prune --dry-run` is empty.

Release only when the PR is `MERGED` and the squash commit is an ancestor of
`origin/main`; the archived tip is served verbatim by `refs/pull/<n>/head` or is
already an ancestor of `origin/main` (a moved tip is **kept and reported**); the
branch is local-only (`git ls-remote --heads origin` is empty); no worktree is on
it and no other non-`done` board row names it. A **dirty** worktree is never
removed and its branch is never deleted — record it as a skipped head.

**Liveness.** A board row is live when its `status` is not `done`/`archived` **or**
it has a run with `ended_at IS NULL`, because the dispatcher keeps a worker
process alive for up to `TERMINAL_WORKER_REAP_GRACE_SECONDS` after handoff. Every
live row other than the merging card's own keeps its branch.

**Exception.** Every unmerged PR is out of scope — a RED-by-design pin PR, a PR
held for a dependency, a PR closed as superseded — and keeps its branch and
worktree. The rule is authorised by a **merge**, never by a card completing.

**One live writer per shared guard module.** At most one non-`done` card writes
`tests/unit/test_repo_standards.py` at a time. A new card on that file is created
with `parents=[<the live writer>]`; the board graph is the serialisation, not prose
in a card body (`ADR-0008`). Two cards that write the file are never siblings, and
each of them uses its own worktree — never a shared path.

**Exception — a serialized merge/review card reuses the writer's worktree.** A card
whose only job is to verify and land the branch a writer pushed may use that
writer's worktree: git refuses to check out one branch in two worktrees
(`fatal: '<branch>' is already used by worktree at '<path>'`), and the merge must
land the tree the writer pushed. The exception holds only with all three of:
`parents=[<the writer>]`; the same branch, at the head the writer reported; and an
entry check — `git status --porcelain` empty and `HEAD` equal to that head, else the
card stops and reports. A merge/review card that edits the file **is** a writer and
does not qualify. Measured on PR #152 (`84dbaa0`): `t_8fe399a8` wrote and
`t_33102b05` merged in `.worktrees/pr-size-drop` under a `parents` edge.

**One card, one worktree, decided at creation time.** Every card is created with
`workspace_kind='worktree'` and its own `<repo>/.worktrees/<card-id>` path (for
this repository's cards, `<repo>` is `/root/openpic/openpic-worker`), and the
creator reads the
row back before the card leaves `todo`:
`kanban_create(workspace_kind="worktree")` defaulted `workspace_path` to
`/root/openpic/openpic-webapp` — the **webapp's** shared main checkout — for a card
that edits this repository, and the row had to be repointed (comment on
`t_9cafb196`, 2026-12-06 20:48). No card is created on another card's path. A card
that must use an existing `dir` worktree is serialised by the graph, not by a note
in its body (`ADR-0008`): it is created with `parents=[<the live holder>]` and
takes the exception above — the holder's branch at the head the holder reported,
and the entry check — or it stops and reports rather than proceed on an unknown
tree.

**Measured on the OP-175 lane, 2026-12-06.** `t_60161ec9` (FIX Critical) and
`t_d882c7a1` (DOCS Medium) were both minted with `dir` and `.worktrees/t_b5290025`
and both dispatched; the DOCS worker checked out
`OP-175-task-adr-0026-citation-amendment` in the lane while the FIX worker was
still finishing (HEAD moved `afd1544` → `33c68d3`, tree clean), and nothing was
lost only because the implementer happened to check. `t_35ef3767` and `t_430abe6f`
were `ready` with `dir` and the same path while `t_d882c7a1` was `running` there,
with `t_ae446595` / `t_d5c89751` carrying the same path behind them; any dispatcher
tick in that window would have put two workers in one checkout (`git switch` over a
live branch, `.git/index` contention).

### 10.3 Protected agent-instruction files

`AGENTS.md`, `CLAUDE.md`, `SOUL.md` and `.cursorrules` are protected. Hermes
blocks `write_file`/`patch` on those basenames and asks a human to approve; a
headless Kanban worker has no human at that prompt, so the guard waits out its
timeout and refuses. The protocol:

1. Stop at the first refusal. Do not retry, do not route around it.
2. Publish the exact diff and `sha256sum` of the patch file on the card.
3. `kanban_block(kind="needs_input", reason=…)` naming the file and the hash.
4. Wait for an explicit board-owner comment naming the file, after the diff.
5. Apply the approved diff unchanged; prove the applied hash equals the published
   hash and the file's `git diff` equals the published diff.
6. Record the owner comment ids, the patch hash and the landed commit in the
   handoff.

Only a published diff may be applied; the change is additive or clarificatory; the
landing reviewer re-derives the applied-vs-published diff. A rule that is removed
or weakened is the owner's own commit, never a worker's. If the rule fits in this
file or an ADR, write it there and let the protected file point at it.

---

## 11. Authority order when documents conflict

1. **MongoDB schema and Notification design** (highest)
2. **API contract**
3. **Shipped `openpic-webapp` behaviour** — evidence, not authority
4. **This file and the worker's ADRs**

When (3) contradicts (1) or (2), stop and raise it: the worker follows the
contract, and the divergence is recorded in `docs/adr/` and routed to the webapp
lane as a contract amendment. Do not silently pick a side, and do not "fix" the
control plane in a worker PR.

### 11.1 Open contract questions — check these before the first feature PR

These are unresolved differences between the contract and the shipped control
plane. Grep `11.1 Open contract question` to find them. Each one names its
evidence, what the worker does **until** it is resolved, and who owns the
resolution. Do not close one by editing worker code alone: the deliverable is an
ADR in this repo **and** an amendment request on the webapp lane.

**Q1 — does the worker emit domain events, or does the report route publish
every outcome?**
§10.3.2 documents `POST /internal/domain-events` as available to the worker and
the §10.3 diagram shows the call, but the shipped report route publishes the arm
itself (the `attendee.selfie.rejected` emit at `report/route.ts:297-318` at
`4d77827c`, now `:307-328`, `eventKey` `:310`, at `8124b208`; match outcomes per
ADR-0808 §3) and no worker producer exists.

- **Evidence:** `openpic-webapp` `apps/web/src/app/api/v1/internal/worker/report/route.ts`,
ADR-0808 §3, ADR-0830 §1.
- **Until resolved:** report-only. The worker opens no outbox client and emits
nothing; a second publisher would double-send match notifications.
- **Route:** ADR-0004 here; ask the webapp lane to amend §10.3.2.

**Q2a — `match_incremental` has no report kind, so how is the profile projection
written?**
The report body's union is `event_image | selfie` only, and its lease predicate
cannot match a profile row that was never leased.

- **Evidence:** `report/route.ts:70-90` (union), `report/route.ts:255-285`
(pointer-guarded profile write, selfie arm only).
- **Until resolved:** the worker writes `status`, `matchCount` and `lastMatchRunAt`
directly for this kind, pointer-guarded on `activeSelfieId`, and reports nothing.
- **Route:** ADR-0007 here; ask for a `match_incremental` report kind or an explicit
"the worker owns this projection" clause.

**Q2b — the sweep advances the watermark before enqueueing, so the run's own
trigger is below its lower bound.**
The sweep sets `lastMatchRunAt = now` as its claim *before* it enqueues
(`pipeline-sweep.ts:300-305`). The worker queries `createdAt > lastMatchRunAt`,
so faces created between the last run and the sweep's `now` — exactly the ones
that triggered the run — fall below the bound and are never scored. §10.3.1's
watermark rule assumes the worker owns that write.

- **Evidence:** `apps/web/src/server/jobs/pipeline-sweep.ts` step 4; §10.3.1
"watermark rule"; schema §18.1.
- **Until resolved:** query from `lastMatchRunAt - INCREMENTAL_LOOKBACK_SECONDS`
(default 300 s). Upserts are idempotent, so re-scoring is free; the only cost is
a larger candidate set.
- **Route:** ADR-0007 here; the durable fix is the sweep carrying the pre-claim
  watermark in the envelope (a §10.4 change), which needs a webapp lane card.

**Q3 — the contract's §10.3.3 table lists nine codes; the worker reports ten
reportable ones, three of which that table omits.**
§10.3.3 names seven reportable codes: its nine rows minus the two that are not
errors (`no_faces_detected`, `lease_lost`). The worker reports three more —
`liveness_failed` (retryable no), `internal_error` (retryable yes) and
`quality_rejected` (retryable no, ADR-0026) — and all three cross the boundary on
the `failed` arm. None appears in §10.3.3, yet the shipped reducer treats
`liveness_failed` as terminal and the route accepts any non-empty `error.code`.

- **Evidence:** `docs/API Contract.md` §10.3.3 (`:3515-3527` at `70bf7e1e`);
  `openpic-webapp` `apps/web/src/server/internal/worker-report.ts:72` with
  `reduceReportItem` at `:80-104`, both at `4d77827c` and now `:99` and `:107-131`
  at `8124b208`; and
  `apps/web/src/app/api/v1/internal/worker/report/route.ts:53-57`, unchanged at
  `8124b208`; `tests/unit/test_contracts_errors.py:25-38` here.
- **Until resolved:** report all three on the `outcome: "failed"` arm. Without
  them the item never goes terminal — §1.2 makes the route the owner of
  `processing.status`, so an expired lease requeues it forever.
- **Route:** ADR-0010 and ADR-0026 here; ask the webapp lane to amend §10.3.3
  (card `t_338c89e5`).

**Q4 — §10.3.2's report sample omits the top-level `workerId` the shipped route
requires.**
The sample shows `{ "items": [...] }` only. The shipped body schema is
`{ workerId: z.string().min(1), items }`, and every item is matched against its
row's `processing.workerId`: a mismatch is counted in `leaseLost` and applies
nothing, and a missing `workerId` fails validation before any item is read.

- **Evidence:** `openpic-webapp`
  `apps/web/src/app/api/v1/internal/worker/report/route.ts:86-90`, `:119-159`;
  `apps/web/src/test/integration/internal-worker-endpoints.test.ts:17-22`;
  `tests/unit/test_contracts_report.py:75-97` here.
- **Until resolved:** send `workerId` on every report; it is the same value the
  heartbeat carries (§6.3).
- **Route:** ADR-0010 here; ask the webapp lane to amend §10.3.2.

Two further ownership facts are **not** open — they were verified in code and are
binding here: the report route owns the terminal `processing.status`, the selfie
`quality`/`liveness` patch and the profile projection on the selfie arm
(`report/route.ts:180-290`), and nothing in the control plane writes
`event_images.faceCount` after upload (`uploads/registration.ts:102` seeds 0), so
the worker writes it (§1.2).

When one of these is resolved, amend this section **and** the ADR in the same PR;
a note left behind after the contract changes is how the next agent inherits a
stale rule.

| Question | The divergence | Evidence | Behaviour until resolved | Route |
|---|---|---|---|---|
| **Q1** | Does the worker emit domain events, or does the report route publish every outcome? §10.3.2 documents `POST /internal/domain-events` as available to the worker and the §10.3 diagram shows the call; the shipped report route publishes the arm itself (the `attendee.selfie.rejected` emit at `report/route.ts:297-318` at `4d77827c`, now `:307-328`, `eventKey` `:310`, at `8124b208`; match outcomes per ADR-0808 §3) and no worker producer exists. | `openpic-webapp` `apps/web/src/app/api/v1/internal/worker/report/route.ts`, ADR-0808 §3, ADR-0830 §1 | **Report-only.** The worker opens no outbox client and emits nothing; a duplicate publisher would double-send match notifications. | ADR-0004 here; ask the webapp lane to amend §10.3.2 (remove the worker's outbox option or scope it to future events). |
| **Q2a** | `match_incremental` has no report kind, so how is the profile projection (`status`, `matchCount`, `lastMatchRunAt`) written? The report body's discriminated union is `event_image \| selfie` only, and its lease predicate cannot match a profile row that was never leased. | `report/route.ts:70-90` (union), `report/route.ts:255-285` (pointer-guarded profile write on the selfie arm only) | The worker writes the projection directly for this kind, pointer-guarded on `activeSelfieId`, and reports nothing. | ADR-0007 here; ask for a `match_incremental` report kind or an explicit "the worker owns this projection" clause. |
| **Q2b** | The sweep sets `lastMatchRunAt = now` **before** enqueueing, as its claim (`pipeline-sweep.ts:300-305`). The worker's incremental query uses that field as its lower bound, so the faces that triggered the run — created between the last run and the sweep's `now` — fall below it and are never scored. §10.3.1's watermark rule assumes the worker owns the write. | `apps/web/src/server/jobs/pipeline-sweep.ts` step 4; §10.3.1 "watermark rule"; schema §18.1 | Query from `lastMatchRunAt - INCREMENTAL_LOOKBACK_SECONDS` (default 300 s), relying on idempotent upserts to make re-scoring free. | ADR-0007 here; the durable fix is the sweep carrying the pre-claim watermark in the envelope (a §10.4 change), which needs a webapp lane card. |
| **Q3** | The contract's §10.3.3 table names nine codes, two of which are not errors (`no_faces_detected`, `lease_lost`), so it names seven reportable ones. The worker reports ten: it adds `liveness_failed` (retryable no), `internal_error` (retryable yes) and `quality_rejected` (retryable no, ADR-0026), all on the `failed` arm, and none of them appears in §10.3.3. | `docs/API Contract.md` §10.3.3 (`:3515-3527` at `70bf7e1e`); `openpic-webapp` `worker-report.ts:72`, `report/route.ts:53-57` (both at `4d77827c`; now `worker-report.ts:99`, `reduceReportItem` `:107-131`, and `report/route.ts:53-57` unchanged, at `8124b208`); `tests/unit/test_contracts_errors.py:25-38` here | Report all three on the `outcome: "failed"` arm; without them the item never goes terminal (§1.2 makes the route the owner of `processing.status`) and an expired lease requeues it forever. | ADR-0010 and ADR-0026 here; ask the webapp lane to amend §10.3.3. |
| **Q4** | §10.3.2's report sample shows `{ "items": [...] }` only, but the shipped body schema is `{ workerId: z.string().min(1), items }` and every item is matched against its row's `processing.workerId`: a mismatch counts in `leaseLost` and writes nothing, and a missing `workerId` fails validation before any item is read. | `report/route.ts:86-90`, `:119-159`; `apps/web/src/test/integration/internal-worker-endpoints.test.ts:17-22`; `tests/unit/test_contracts_report.py:75-97` here | Send `workerId` on every report; it is the same value the heartbeat carries (§6.3). | ADR-0010 here; ask the webapp lane to amend §10.3.2. |

Two further ownership facts are **not** open — they were verified in code and are
binding here: the report route owns the terminal `processing.status`, the selfie
`quality`/`liveness` patch and the profile projection on the selfie arm
(`report/route.ts:180-290`), and nothing in the control plane writes
`event_images.faceCount` after upload (`uploads/registration.ts:102` seeds 0), so
the worker writes it (§1.2).

When one of these is resolved, amend this table **and** the ADR in the same PR;
a table entry left behind after the contract changes is how the next agent
inherits a stale rule.

---

## 12. ADR numbering

ADR numbers live in `docs/adr/README.md`, a single table. The rules:

- **Reserve at card creation, never derive at branch cut.** The allocator writes
  `**Consumes: NNNN**` into the card body (`none` for a card that mints no
  number). The worker takes the number as given. It never reads the ledger tail,
  the `Next free` cell, or the highest file on disk to compute one.
- **In-flight-aware allocation.** Before handing out a number the allocator
  enumerates (a) every live worktree's `docs/adr/`, (b)
  `git rev-list --objects --all -- docs/adr`, (c) non-`done` cards' `Consumes`
  values, and (d) **every open PR head** (`git fetch origin <branch>` before
  `git ls-tree <sha> docs/adr/`). A branch outside the ticket prefix and an
  unpushed commit are invisible to a remote listing, so (d) is not optional.
- **A card that finds `Consumes` missing or `TBD` comments and blocks** — it never
  invents a number.
- **The file number equals the body's `Consumes` value.** A mismatch is returned
  by the reviewer, not worked around.
- **A ledger row lands in the same PR as the record.** A record with no row, or a
  row with no record, is a DoD failure.
- **The note mirrors the record, not its own history.** Amending a record amends
  its note in the same PR. A deliberately historical statement lives inside the
  record, dated.
- **Index-only conflicts resolve as a union** — keep both sides' rows in
  ascending order, then `Next free = max(consumed) + 1`; never pick a side,
  because a pick-a-side resolution silently drops a row.
- **The guard** is `tests/unit/test_adr_numbering.py`: it fails on a duplicate
  `ADR-NNNN` prefix, a malformed `ADR-*.md` name, a markdown file that is
  neither the ledger, the template nor a numbered record, a record with no
  ledger row or with more than one, a ledger row naming no record, a row whose
  Status differs from the record's `| Status |`, or a malformed or not-above-max
  `**Next free: NNNN**` cell, and it runs in `pytest`. It does not check lane
  ranges or `origin/main`; those stay review-time obligations.
- **Citations of the webapp's records are qualified**: `openpic-webapp ADR-0318`,
  never a bare `ADR-0318`, because both repos have a number `0318`.
- **A citation of a worker record that has not landed names its reserving
  card.** A record sometimes has to point at a decision still in flight — another
  card's `Consumes` number, not yet a file. Name the reserving card
  (`t_xxxxxxxx`) at the citation, and where it matters say, dated, that the
  number was a reservation when the citing record was written. A merged tree
  never cites a worker record it does not hold without that qualification.
  Prefer the dated statement to a file-absence claim (`the trunk holds no
  ADR-NNNN`): the claim goes stale the moment another lane merges. Precedent:
  `ADR-0018` cites the provisioning record as `ADR-0017 (t_d7d61982)`, in flight
  when that record was written. The guard does not scan record cross-references;
  this stays a review-time obligation.
- **A typo in an accepted record stays the owner's call, case by case.** The
  prohibition stays absolute for a worker: a token-level typo is an edit of an
  accepted record, not an exception. The record is immutable **in substance**,
  so the owner may authorise a form-only edit for that one occurrence; the
  closing sentence of `docs/adr/README.md` (*anything else is a superseding
  ADR*) does not oblige a superseding record for a typo. A worker that finds a
  typo does not edit the file: it publishes the exact diff and `sha256sum` on
  the card, blocks with `kind="needs_input"` (§10.3 steps 2–3), and applies the
  approved diff unchanged. Precedent: PR #155 deleted one stray token from
  `ADR-0009` on the owner's one-time permission. A correction of fact stays a
  dated amendment; every other change stays a superseding ADR.

Reserved worker range: `0001`–`0999`. A record above `0999` needs a new range row.

---

## Appendix — command cheat-sheet

```
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -q
uv run pytest -q -m "not gpu and not e2e"
uv run pytest -q -m integration          # needs docker compose up -d
uv run pytest tests/unit/test_x.py::test_y -q
uv run python -m openpic_worker          # the worker
uv run python -m openpic_worker.admin.index_check
```

Document map: `AGENTS.md` (agent entry point) · `docs/CONVENTIONS.md` (this file)
· `docs/adr/` (decisions) · `docs/user-stories/` (the delivery plan)
· `docs/runbook/` (operator runbooks: `operations.md`, `provider-swap.md`,
`model-swap.md`) · `.github/pull_request_template.md` (PR + DoD).
