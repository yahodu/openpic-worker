# ADR-0029 — An item's log scope is bound once, at the item's entry

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-07 |
| Ticket | OP-180 (`t_71fe1bf7`; ruling in decision card `t_8d2ffa41`) |
| Deciders | openpic-worker-testcase-writer (card `t_8d2ffa41` delegated the choice) |
| Supersedes | — |

## Context

Conventions §6.3 requires an item-scoped line (`kind`/`itemId`) to name the
envelope it came from, and `logging/port.py:78-93` enforces it: a record with
`kind` or `itemId` and no `tenantId`/`eventId` raises `ValidationError`. The
process logger built at boot carries `traceId` and `workerId` and no item scope,
so every item line depends on the item's own scope being attached somewhere.

Twelve item-scoped sites in `src/` existed without one: `pipeline/claim.py:84,91`,
`pipeline/arms/event_image.py:479,607`, `pipeline/arms/match_incremental.py:78`,
`pipeline/match.py:285,292`, `pipeline/lease.py:170`,
`pipeline/arms/selfie.py:722,750,777` and `repositories/base.py:878`. The measured
failure on three paths — the claim lines, the lost-lease line and the
`security.tenant_mismatch` line — was the `ValidationError` itself, raised inside
the item and read as a failure rather than a quiet skip. The pin card measured 13
pins red and 129 existing rows flipping once the test fixtures stopped carrying
scope on the process logger; 128 surfaced the quoted `ValidationError` and the
129th (`tests/unit/test_lease.py:621`) surfaced it as an `AssertionError` from the
same root cause.

Section §6.3 also fixes `traceId` as the envelope's, while every item line carried
the process logger's. Attaching the scope by hand on each line would have had to
restate the envelope's trace at every one of the twelve sites, and would leave the
next added line free to forget it.

## Decision

`pipeline/item_scope.py` exports one function, `item_logger(logger, envelope)`,
returning `logger.bind(traceId=…, tenantId=…, eventId=...)` from the envelope. It
is applied once, at each item's entry: `run_event_image_item`, `run_selfie_item`,
`run_match_incremental_item` and `run_match` replace the logger they were handed
with `item_logger(wiring.logger, envelope)` before their first line; `claim_item`
and `LeaseGuard` bind the envelope they already hold. The composition root hands
each arm the process logger and the per-envelope report/derivative collaborators
bind through the same helper, so there is one rule and one helper. The bind is
idempotent, so a caller that already bound the same envelope loses nothing.

`tenant_repo` binds `tenantId` on the logger it is handed, and `_read`'s
`security.tenant_mismatch` line passes `eventId` explicitly. A read with no event
scope — `get_asset` on a content-addressed `MediaAssetDoc`, schema §16.1 — names
its tenant only and carries no `kind`/`itemId`, which is the shape the port
accepts. A required `event_id` on that read was rejected: it would hide one shared
asset from every event but the one that uploaded it.

## Consequences

Every item-scoped line below an entry is correct without a new parameter, and a
new stage cannot forget the scope because it is already on the logger it receives.
The cost is one extra `Logger` allocation per item per entry (six binds on the
longest path) and a second scope attach for an item whose caller already bound the
envelope — measured as harmless and idempotent. `pipeline/scheduler.py`'s own
settlement lines keep passing `tenantId`/`eventId` explicitly, because no envelope
is in hand there; that is the only place the explicit shape is allowed. Reversing
this means returning the twelve sites to explicit fields and accepting that §6.3's
`traceId` is restated by hand at each one.

## Alternatives

### Explicit `tenantId`/`eventId`/`traceId` on each of the twelve lines

- **What it was:** Leave the logger alone and pass the three envelope fields as
  keyword arguments wherever an item line is emitted.
- **Rejected because:** it is twelve restatements of one fact, and every future
  item line is a new chance to omit one — which is the shipped defect this record
  fixes. The bind also carries the envelope's `traceId`, so the explicit shape
  would have corrected that by hand at each site too.

### Bind at the composition root only

- **What it was:** Keep `runtime/service.py`'s per-envelope `bind` and rely on it
  for every line.
- **Rejected because:** a caller other than the composition root — a test, a
  one-off run, a future runner — then produces `ValidationError` inside the item.
  P2 drives `claim_item` straight with a boot logger and fails under this option.
  The entry is the lowest frame that always holds the envelope.

### A required `event_id` on the eventless asset read

- **What it was:** Give `MediaAssetsRepository.get_by_content_hash` an
  `event_id` parameter so the mismatch line could always name an event.
- **Rejected because:** `MediaAssetDoc` has no `eventId` (schema §16.1); one
  content-addressed asset is shared across a tenant's events, so any event
  predicate would hide it from the others.
