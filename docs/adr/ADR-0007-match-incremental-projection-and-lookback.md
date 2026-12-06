# ADR-0007 — The worker owns the incremental match projection and looks back under the watermark

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-06 |
| Ticket | OP-176 |
| Deciders | worker lane |
| Supersedes | — |

## Context

`docs/CONVENTIONS.md` §11.1 Q2a records two shipped facts. First, the report body's
discriminated union is `event_image | selfie` only
(`apps/web/src/app/api/v1/internal/worker/report/route.ts:70-90`), so a
`match_incremental` envelope has no report kind to name. Second, the route's
profile write is lease-guarded on the item's own row and pointer-guarded on the
selfie (`report/route.ts:255-285`), and a profile row was never leased, so the
predicate cannot match one. §10.3.2 offers this arm no way to report, and
`docs/API Contract.md` §10.4 carries only the `profileId` as a pointer.

§11.1 Q2b records the second force. The control-plane sweep writes
`lastMatchRunAt = now` as its claim **before** it enqueues
(`apps/web/src/server/jobs/pipeline-sweep.ts:300-305` step 4), while §10.3.1's
watermark rule has the worker query `createdAt > lastMatchRunAt`. The faces that
triggered the run are therefore created between the previous run and the sweep's
instant, and a strict lower bound leaves every one of them unscored. §10.3.1
assumes the worker owns that write; the shipped sweep does not.

Both questions are routed rather than silently kept: resolving either durably
needs a control-plane amendment (a `match_incremental` report kind or an explicit
"the worker owns this projection" clause, and a sweep that carries the pre-claim
watermark in the envelope). That amendment request belongs to the webapp lane, so
this record states the worker's behaviour until it lands.

## Decision

The `match_incremental` arm writes the profile projection itself and reports
nothing. `ProfilesRepository.write_match_projection` is one pointer-guarded
update: its filter names `_id`, `eventId`, `activeSelfieId` and
`status: {$ne: "withdrawn"}`, and its `$set` writes exactly `status`,
`matchCount`, `lastMatchRunAt` and `updatedAt`. The pointer guard on the active selfie
is what a stale run cannot pass, and the run start instant — captured before the
query — is the value it stores, so a face created during the query stays above
the next run's bound.

Because no report kind exists, the arm has no `ReportClient` and flushes no
batch; the profile row is its only observable. A projection whose filter matched
no document emits one `warn pipeline.match_run_discarded` with
`reason="superseded_selfie"` and writes nothing further. The worker never writes
a profile's terminal `processing` status: those transitions stay with the report
route.

The incremental bound is the stored watermark minus the configured lookback
(`INCREMENTAL_LOOKBACK_SECONDS`, default 300 s):
`lower_bound = lastMatchRunAt - lookback`. The lookback covers the trigger faces
§11.1 Q2b describes, and match upserts are idempotent, so re-scoring a face is
free; the only cost is a larger candidate set per run.

## Consequences

- A new face on an event produces a match for every affected profile without a
  second selfie upload, and the run needs no response from the control plane.
- Re-scoring is free because the `face_matches` upsert is keyed on
  `{profileId, imageId, faceIndex}`; the second run inserts nothing and the
  `matchCount` advances by the inserted rows only.
- The worker now writes four `attendeeEventProfiles` fields directly, which is
  the closed list of conventions §1.2. A reviewer must not move them back into a
  report item: no report kind can carry them (Q2a evidence), and the write is
  guarded on the pointer the run used.
- The lookback makes some work repetitive by design: a run re-scores up to
  `INCREMENTAL_LOOKBACK_SECONDS` of faces that a previous run already scored. A
  larger lookback costs candidate set, a smaller one risks losing a slow trigger
  face.
- Reversal needs a superseding ADR **and** the control-plane amendment: either a
  `match_incremental` report kind whose lease predicate can match an unleased
  profile row, or a sweep that passes the pre-claim watermark in the envelope.

## Alternatives

### Extend the report union with a `match_incremental` kind

- **What it was:** add a third arm to the report body's discriminated union and
  report `{status, matchCount, lastMatchRunAt}` on it.
- **Rejected because:** the union is `event_image | selfie` only in the shipped
  route (`report/route.ts:70-90`), an unshipped kind is rejected before any item
  is read, and the route's profile write is lease-guarded on the item row, which
  a profile row can never satisfy (`report/route.ts:255-285`). The worker cannot
  change either.

### Let the sweep own the projection

- **What it was:** the sweep writes `status`, `matchCount` and
  `lastMatchRunAt` after enqueuing, so the worker never touches the profile.
- **Rejected because:** the sweep advances the watermark as its claim before it
  enqueues (`pipeline-sweep.ts:300-305`), so it cannot also record what the run
  found, and a second writer of the same four fields from another lane is exactly
  the double-writer the closed write surface of conventions §1.2 forbids.

### A strict lower bound plus a separate run ledger

- **What it was:** query from `createdAt > lastMatchRunAt` and keep a worker-owned
  ledger of the faces each run consumed, so the sweep's early watermark could not
  hide the trigger faces.
- **Rejected because:** the faces that triggered the run are written before the
  sweep's claim, so no ledger of what the worker consumed can make them fall
  inside a bound that excludes them; the gap is in the watermark, not in the
  run's bookkeeping. It would also add a collection outside the closed write
  surface for a problem the lookback solves in one subtraction.
