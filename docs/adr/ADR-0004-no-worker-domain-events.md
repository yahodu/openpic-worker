# ADR-0004 — No worker domain events: the report route publishes every outcome

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-03 |
| Ticket | OP-165 |
| Deciders | worker lane |
| Supersedes | — |

## Context

`docs/API Contract.md` §10.3.2 documents `POST /api/v1/internal/domain-events`
as available to the worker, and it also allows the worker to insert
`domainEvents` directly. The shipped control plane has narrowed that: the report
route publishes the match outcome itself (`attendee.matches.ready` /
`attendee.matches.new`, per `openpic-webapp` ADR-0808 §3 and ADR-0830 §1) and the
selfie rejection arm (`attendee.selfie.rejected` at
`apps/web/src/app/api/v1/internal/worker/report/route.ts:296`). No worker
producer exists, so the documented outbox route has no caller and no consumer.

Two publishers of one outcome would double-send every match notification, which
is a user-visible defect the server cannot deduplicate: the report route's
publication is part of its write, not a separate deduplicated event. The worker
therefore follows the shipped route and records the divergence here rather than
"fixing" it in worker code (conventions §11.1 Q1).

## Decision

The worker opens no outbox client, constructs no domain-event client, emits no
domain event and writes no `domainEvents` document. Every outcome leaves the
worker through exactly two routes: `POST /internal/worker/report` for a match
verdict and `POST /internal/media/derivative-complete` for a generated
derivative. The route table carries no `domain-events` route, and
`tests/unit/test_report_only_boundary.py` enforces both halves — no module
addresses the route, and each configured route has exactly one owning module.

## Consequences

- A duplicate publisher cannot be added without deleting a test and this record,
  so the boundary is structural rather than a convention a reviewer must
  remember.
- The worker's write surface stays the closed list of conventions §1.2; the
  report route remains the owner of `processing.status`, `quality`, `liveness`
  and the profile projection.
- The worker cannot publish a future event of its own until the contract is
  amended and this record is superseded; that is the intended cost, because an
  uncoordinated second publisher is how duplicate notifications reach users.
- Reversal needs a superseding ADR plus the webapp lane's §10.3.2 amendment, not
  a worker-only change.

## Alternatives

### A worker outbox client

- **What it was:** a client that posts `pipeline.*` events to
  `POST /internal/domain-events`, as §10.3.2 documents.
- **Rejected because:** the report route already publishes the same outcome, so a
  second publisher double-sends every match notification; the documented route
  has no worker producer and no consumer in the shipped tree
  (`report/route.ts:296`, `openpic-webapp` ADR-0808 §3).

### A batched domain-event call from the pipeline

- **What it was:** one batched `POST /internal/domain-events` per pipeline flush,
  absorbing the report verdict into an event payload.
- **Rejected because:** the `202 {accepted, deduped, rejected}` path is unused by
  the shipped control plane, and the same outcome would still be published twice:
  once by the batch and once by the report route's own write.

### A direct `domainEvents` insert

- **What it was:** the worker writes `domainEvents` documents through its Mongo
  client, which §10.3.2 also permits.
- **Rejected because:** it writes a collection outside the closed §1.2 list, and
  it duplicates the publication the report route performs in the same
  transaction as the status write, so the duplicate notification is recreated
  with an even weaker ordering guarantee.
