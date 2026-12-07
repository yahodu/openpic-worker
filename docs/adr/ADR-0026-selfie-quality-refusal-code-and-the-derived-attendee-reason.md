# ADR-0026 — A quality refusal gets its own code, and the server derives the attendee reason

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-06 |
| Ticket | OP-175 |
| Deciders | openpic-orchestrator (board decision on `t_8edc0786`) |
| Supersedes | — |

## Context

The OP-175 pins (`tests/unit/test_selfie_arm.py::TestTheQualityGate`, PR #294 at
`57e8c56`) send a quality refusal across the report boundary as `outcome: "failed"`
with an `error` object, and `_ErrorWhenFailed` refuses a failed item without one
(`src/openpic_worker/contracts/report.py:114-117`). `ReportError.code` is the closed
eleven-row table of conventions §8.1 (`src/openpic_worker/contracts/errors.py:17-30`
at `2dfd222`),
whose only non-retryable codes are `corrupt_image` (unreadable bytes),
`unsupported_format` (an upload-guard gap) and `liveness_failed` (a property of the
photograph's liveness). None of them means "the photograph was refused by the quality
gate", so the GREEN would otherwise pick a code silently.

§8.1's `no_faces_detected` row is a `done` verdict with `faceCount: 0`, and that
reading is about `event_images`, whose empty result is a valid answer. A selfie is a
query: `done` makes the report route set the profile `ready`
(`apps/web/src/app/api/v1/internal/worker/report/route.ts:258-273` at
`4d77827c`), which §6.4 renders as `no_match` ("we haven't found you yet",
`apps/web/src/server/attendee/status-detail.ts:116-119` at `4d77827c`) — the
wrong screen for a photo that must be retaken.

The attendee reason is never written: the route publishes
`attendee.selfie.rejected` with `reason: row.quality?.rejectionReason ?? null`
(`route.ts:310` at `4d77827c`) while its `$set` writes only `quality.faceCount`
and `quality.accepted` (`:234-239` at `4d77827c`), and conventions §1.2 forbids
the worker writing `selfies.quality` at all, so the payload carries `null`. The
webapp already fixes the vocabulary: `REJECTION_DETAILS` maps `no_face_detected`,
`multiple_faces` and `low_quality` to §6.4 copy (`status-detail.ts:60-79` at
`4d77827c`) and collapses anything unknown to `processing_failed` (`:93-98` at
`4d77827c`). The wire carries exactly two quality facts, which is exactly enough
to derive those three.

**Amendment, 2026-12-06.** This record was written against `openpic-webapp`
`4d77827c` and worker main `2dfd222`, and every citation in it — including the
two in D3 — is exact at those trees. The webapp's own OP-175 GREEN then landed
D3 as PR #1086 (`ecc2e4c6`): the row read stays `route.ts:144`, the quality `$set`
moves to `:242-247` and now also writes the derived reason at `:249`, the profile
projection moves to `:269-283`, and `attendee.selfie.rejected` publishes the
derived value at `:320` instead of `:310`; `worker-report.ts` gains
`selfieRejectionReason` (`:81-91`) and moves `TERMINAL_FAILURE_CODES` to `:99` and
`reduceReportItem` to `:107-131`; `status-detail.ts` did not move. Those current
numbers are read at webapp `8124b208`. D1–D3 are unchanged — #1086 implements D3.

## Decision

D1: the taxonomy gains a twelfth code, `quality_rejected`, retryable **no**,
reportable, always on the `failed` arm, appended as the twelfth row of §8.1 after
`internal_error`.

D2: for a selfie, `faceCount: 0` is a refusal, not a `no_faces_detected` done
verdict — that code stays a `done` verdict for `event_images` only, and §8.1's row
gains that scope sentence.

D3: the server owns `selfies.quality.rejectionReason`, derived from the reported
quality block by one rule (`0` → `no_face_detected`, `> 1` → `multiple_faces`, `1`
and not accepted → `low_quality`, otherwise absent), and the route must use the same
computed value for both its `$set` and the `attendee.selfie.rejected` payload — the
payload is built from the row read before the write (`route.ts:144` vs `:310`), so a
re-read or a second derivation would republish the stale `null`. The worker neither
sends nor writes the field.

The refusal is logged once, at `info`, as `pipeline.selfie.refused` with the derived
reason: a refusal is a verdict, not a fault, so it is never an `error` line.

## Consequences

The reportable set becomes ten and §8.1 has twelve rows; the two merged count pins
(`tests/unit/test_contracts_errors.py`, `tests/unit/test_compute_failures.py`) move
with it in this PR. The webapp contract §10.3.3 gains the row and the zero-face
scope as the closing step, routed to card `t_338c89e5` → its GREEN `t_0628ce2a`
(ADR-0010's precedent); until it lands, this record governs the worker.

`no_faces_detected` and `no_face_detected` both exist and differ by one letter — the
first is a `done` verdict for `event_images` that never crosses the boundary, the
second an attendee-facing §6.4 detail code the server derives; a later "cleanup"
that unifies them breaks one or the other.

A quality refusal is not corruption, so ops must not count it in the corrupt-image
bucket — that is why this is a new row. The derivation is duplicated by necessity
(the wire carries two fields), so this record publishes the mapping as the single
table both sides are checked against.

Reversal: a superseding ADR that also amends §8.1 and the webapp table; the enum
member is never removed by an edit.

## Alternatives

### Reuse `corrupt_image`

- **What it was:** report the refusal with the existing non-retryable code.
- **Rejected because:** it means unreadable bytes and drives `pipeline.image.failed`,
  so a decodable photo refused on quality would poison the corrupt-image count and
  the operator's validation-gap signal, and `processing.lastError.code` is the field
  ops filter on. The pins assert only `retryable: false`, so a reuse would have
  passed the suite while being wrong — the silent choice this record prevents.

### Reuse `liveness_failed`

- **What it was:** report the quality refusal with the other terminal verdict code.
- **Rejected because:** the gate runs before liveness, so a refused photo has no
  liveness verdict at all (the pins assert the key's absence), and §6.4 renders
  `liveness_failed` from `lastError.code`, so the attendee would be told their photo
  was not taken live.

### Send a third wire field, e.g. `quality.reason`

- **What it was:** carry the reason itself on the refusal.
- **Rejected because:** the pins fix the refusal's key set to
  `{kind,id,outcome,quality,error,durationMs}` and the webapp's selfie quality schema
  is exactly `{faceCount, accepted}`; a third field is a second contract change for a
  value the server derives completely in three cases.

### Report the refusal as `done` with `faceCount: 0`

- **What it was:** keep the §8.1 zero-face reading for the selfie too.
- **Rejected because:** `done` sets the profile `ready` and §6.4 renders `no_match`,
  so an attendee who must retake is told they simply have no matches yet, and the
  2-face and low-quality refusals would report success on a refused photo.

### Keep `no_faces_detected` global and send it for the 0-face selfie

- **What it was:** use the existing zero-face code for the selfie as well.
- **Rejected because:** it is non-reportable by construction (`ReportError` refuses
  it) and maps to `done`, so it cannot travel on the `failed` arm at all.
