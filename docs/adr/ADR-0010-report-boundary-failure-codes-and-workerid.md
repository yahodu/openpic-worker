# ADR-0010 — The report boundary follows the shipped route: two extra reportable codes and a top-level `workerId`

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-02 |
| Ticket | OP-157 |
| Deciders | openpic-orchestrator (board decision on t_5695924c) |
| Supersedes | — |

## Context

The worker's only channel for a terminal outcome is
`POST /api/v1/internal/worker/report` (conventions §1.2). Three documents describe
that boundary, and at `70bf7e1e` (`openpic-webapp` `origin/main`) and `a1cdfec`
(PR #173, the OP-157 RED spec) they disagree in both directions.

**The contract's error table omits two codes the worker reports.**
`docs/API Contract.md` §10.3.3 (`:3515-3527`) lists nine `error.code` rows, two of
which are not errors — `no_faces_detected` is a `done` verdict with
`faceCount: 0`, and `lease_lost` says "do not report" — so it names seven
reportable codes. The shipped reducer names an eighth and the worker's own error
rule a ninth. `apps/web/src/server/internal/worker-report.ts:72` holds
`TERMINAL_FAILURE_CODES = new Set(["liveness_failed"])`, and `reduceReportItem`
there (`:80-104`) sets `retry` only when the error is retryable, is not in that
set, and `attempts < maxAttempts`; otherwise it stores `failed` with
`finishedAt`. The route accepts any non-empty `error.code` string
(`apps/web/src/app/api/v1/internal/worker/report/route.ts:53-57`), and the
webapp's own outcome spec reports `error.code: "liveness_failed"` on a failed
selfie item (`apps/web/src/test/unit/worker-report-outcome.test.ts:156,173`). So
a liveness verdict is a report the shipped control plane already handles, while
§10.3.3's table cannot express it — and the same is true of the `internal_error`
that conventions §8's "no bare `except`" rule produces for an unclassified
failure.

**The contract's report sample omits a field the shipped schema requires.**
§10.3.2's sample (`docs/API Contract.md:3457-3488`) shows `{ "items": [ … ] }`
only. The shipped body schema (`report/route.ts:86-90`) is
`z.object({ workerId: z.string().min(1), items: … })`, and the handler
(`:119-159`) compares `lease.workerId !== workerId` for every item, counts a
mismatch through `loseLease` (`:131-140`) as `leaseLost` and writes nothing —
never as `rejected`. The webapp's integration contract
(`apps/web/src/test/integration/internal-worker-endpoints.test.ts:17-22`)
states the same rule from the other side. A body without `workerId` fails
validation before any item is read.

**This repository's own §8.1 contradicts its table.** The lead-in sentence
(`docs/CONVENTIONS.md:334-335`) says the worker's errors are the contract's "plus
internal ones that never cross the boundary", while the eleven-row table
directly beneath it lists `liveness_failed` and `internal_error` and marks
neither as boundary-free.

**Authority.** Conventions §11 puts the API contract (2) above shipped webapp
behaviour (3), and tells the worker to stop and raise a divergence rather than
pick a side. The contract therefore outranks the shipped route; the divergence
is recorded here, and the closing step is a contract amendment on the webapp
lane, not a worker change. This record governs the worker until that amendment
lands, and the OP-157 spec pins it now on the spec branch `a1cdfec` (PR #173):
`tests/unit/test_contracts_errors.py:32-51,73-85` and
`tests/unit/test_contracts_report.py:5,75-97` there.

**The route is not optional for this worker.** §10.3.2 calls it "Optional — for
workers that prefer not to write `processing` directly"
(`docs/API Contract.md:3455`). §1.2 of the conventions makes it the only writer
of the terminal `processing.status`, so the worker never takes the option: every
terminal outcome, including the two codes above, must be expressible in the
report body.

## Decision

**The report boundary's write model is the shipped report route's schema and
outcome map, not the literal text of `docs/API Contract.md` §10.3.2/§10.3.3**,
until the contract is amended to match the route.

**D1 — two codes the contract's §10.3.3 table omits are reportable and cross the
boundary.** The reportable set is **nine** codes: the seven reportable codes of
§10.3.3 (its nine rows minus the two non-errors, `no_faces_detected` and
`lease_lost`), plus `liveness_failed` (retryable **no**) and `internal_error`
(retryable **yes**). Both travel on the `outcome: "failed"` arm. In testable
terms: `ErrorCode(code).is_reportable` is `True` for exactly those nine values
and `False` for `no_faces_detected` and `lease_lost`; each code carries the
`retryable` flag above; and the report error object is `{code, message,
retryable}` only. The reason is §1.2: the report route owns the terminal
`processing.status`, so without these two codes a liveness verdict or an
unclassified failure cannot be reported at all, the item never goes terminal,
and its expired lease requeues it forever.

**D2 — the report body carries a top-level non-empty `workerId` beside `items`.**
One lease is held by one worker process, so the id is top-level and not per
item. The route matches it against each item row's `processing.workerId`; a row
naming a different `workerId` is counted in `leaseLost` and applies nothing. In
testable terms: the report request requires `workerId`, refuses it when missing
or empty, serialises it as `workerId`, and its batch is capped at 100 items
discriminated on `kind` (§10.3.2's sample, which shows `{ "items": [...] }`
only, is stale). The same value is already the heartbeat's top-level `workerId`;
§6.3 of the conventions names it "the same value the heartbeat and report send".

## Consequences

- The reportable set is nine, and two of them (`liveness_failed`,
  `internal_error`) are not in the contract's §10.3.3 table. A reader who trusts
  that table alone will under-count what the wire can carry.
- A retryable `internal_error` is retried until `maxAttempts` and then fails,
  while `liveness_failed` is terminal whatever its `retryable` flag says: the
  route's `TERMINAL_FAILURE_CODES` overrides the flag for that one code. A
  `retryable: false` error of any other code jumps straight to `failed` (§10.3.2).
- A report without `workerId`, or with one that does not match the row's lease,
  applies nothing: the first is a validation failure for the whole batch, the
  second is a per-item `leaseLost` and a warn line, never a `rejected` entry and
  never a write.
- §10.3.3 and §10.3.2 are now known to be stale. The amendment on the webapp
  lane (§10.3.3 gains the two rows, §10.3.2's sample gains `workerId`) is the
  closing step; this record is what the worker is held to in the meantime.
  Dropping the amendment leaves this record as the only statement of the rule,
  which is the degradation to avoid.
- §8.1's lead-in sentence now matches its table; the table itself is unchanged,
  so no code's `retryable` flag moves.
- **Reversal:** a superseding ADR that states the replacement boundary, with the
  superseded record's status set to `Superseded by ADR-NNNN`; never an edit of
  this record.

## Alternatives

### (a) Edit the worker to match the literal §8.1 sentence and drop both codes

- **What it was:** keep the reportable set at the contract's seven and treat
  `liveness_failed` and `internal_error` as internal-only, never reported.
- **Rejected because:** it makes a liveness verdict and an unclassified failure
  unreportable. The item then never reaches a terminal `processing.status`,
  because §1.2 reserves that write to the report route, and its expired lease
  requeues it forever — a poison item that burns GPU time on every sweep.

### (b) Write the two codes into `processing` directly and leave the route out

- **What it was:** let the worker set `processing.status` and
  `processing.lastError` itself for these two outcomes, as it does for the
  `match_incremental` projection.
- **Rejected because:** §1.2 closes the direct write surface to the lease fields
  and reserves the terminal status to the report route. A second writer creates
  a race the server cannot arbitrate: the route's lease check and the worker's
  direct write would both claim the transition, and the last writer would win
  silently.

### (c) Infer `workerId` from the lease per item instead of sending it

- **What it was:** omit the top-level `workerId` and let the route derive the
  owning worker from each row's `processing.workerId`, which the worker itself
  wrote when it claimed the item.
- **Rejected because:** one lease is held by one worker process, so a top-level
  field is the smaller surface, and the shipped schema already requires it: a
  worker that inferred the id could not tell a row it still holds from one it
  lost and reclaimed elsewhere. The report has to name the reporter for the
  mismatch to be detectable at all.
