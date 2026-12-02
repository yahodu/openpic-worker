# ADR-0011 — Selfie report items carry `durationMs`, and the report route writes it on both arms

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-02 |
| Ticket | OP-157 |
| Deciders | openpic-orchestrator (board decision on t_324d78c7) |
| Supersedes | — |

## Context

The selfie path is the latency-sensitive one: an attendee waits on a spinner
while the item runs, so the time the item took is the only measurement of that
path's health. Two documents disagree about whether a selfie report item carries
it. The API contract's report body shows `durationMs` on the `event_image` item
only (`docs/API Contract.md` §10.3.2), while the schema defines `processing` as
an **identical shape on `eventImages` and `selfies`**, listing `durationMs: null`
(`docs/Notification and Database Design.md` §18.2, lines 1562–1580). Conventions
§11 ranks the schema first, the API contract second, and shipped behaviour as
evidence rather than authority, so the schema decides and the contract's selfie
sample is incomplete, not prohibitive.

The shipped control plane follows the sample rather than the schema.
`openpic-webapp` `apps/web/src/app/api/v1/internal/worker/report/route.ts` at
`70bf7e1e` declares `durationMs: z.number().int().nonnegative().optional()` on
`eventImageItemSchema` (`:65`) and nothing on `selfieItemSchema` (`:71-82`); the
event-image write sets `"processing.durationMs": item.durationMs ?? null`
(`:211`), and the selfie `$set` (`:230-244`) carries no such key, so a selfie row
keeps the stored `null`. Both arms are a plain `z.object`, so the unknown selfie
key is **stripped** rather than refused: no `422`, no error, the duration is
silently lost. That is the divergence §11 requires raised as an ADR here and
routed to the webapp lane, never patched in a worker pull request.

The approved OP-157 RED contract (branch `OP-157-task-domain-contracts-red`,
draft PR #173) pins the field on the worker side: `tests/unit/contracts_fixtures.py:386`
(`selfie_report_fields` carries `"durationMs": 900`),
`tests/unit/test_contracts_serialisation.py:75-81` (milliseconds are an `int`),
and the `processing` read model at `tests/unit/contracts_fixtures.py:109`
(`durationMs: None`). A worker model without the field would contradict the
fixtures its own tests ship.

## Decision

Both report-item arms accept an optional `durationMs`: a non-negative integer
number of milliseconds, written on the `event_image` item and the `selfie` item
alike. The report route writes `processing.durationMs` for a `selfie` item
exactly as it does for an `event_image` item (`item.durationMs ?? null`), and a
selfie item that omits the field records `null`.

## Consequences

- A dashboard that sums `processing.durationMs` counts selfies as well as event
  images, so the latency-sensitive path is observable without a second field or
  a join.
- The event-image write is unchanged: the key, its `null` fallback and its
  position in the `$set` stay as they are.
- A selfie item without `durationMs` still stores `null`, so absence stays
  distinguishable from zero.
- Until the webapp lane amends `selfieItemSchema` and its `$set`, the field is
  stripped by the report route: the worker sends the measurement, the stored row
  stays `null`, and nothing reports the loss. That interim is bounded by a
  webapp-lane card; it is the accepted cost of following the schema instead of
  the sample.
- **Reversal:** supersede this record. Dropping the field later means a new ADR
  that also amends the schema's §18.2 shape, not an edit to this record.

## Alternatives

### (a) Drop `durationMs` from the worker's selfie model and fixtures

- **What it was:** option B — keep the worker's report contract at the shipped
  route's shape, so a selfie item carries no duration.
- **Rejected because:** §18.2 defines the field identically on both work-item
  collections, so the worker's read model would contradict the
  highest-authority document, and it discards the measurement of the one path an
  attendee waits on.

### (b) Keep the worker pin and accept the control plane's `null` as the end state

- **What it was:** send the field, store nothing, and treat the stored `null` as
  the resolved behaviour rather than as a control-plane gap.
- **Rejected because:** that is silent data loss with no error to observe — zod
  strips the key without a `422`, so the loss has no symptom to alert on. The
  divergence is routed to the webapp lane instead.
