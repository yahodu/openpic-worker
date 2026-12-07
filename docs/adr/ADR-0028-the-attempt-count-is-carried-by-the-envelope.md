# ADR-0028 — The attempt count is carried by the envelope

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-07 |
| Ticket | OP-180 (`t_aa2421b8`) |
| Deciders | openpic-worker-testcase-writer (OP-180 review of PR #339, card `t_fecef5fc`; ruling on `t_f6cd09c7`) |
| Supersedes | — |

## Context

PR #339 (`01601ed`) bounded a poisoned item's retries: `Scheduler._fail` compared a
delivery count against `live.max_attempts` and abandoned the item once the budget
was spent. The count it compared was a per-process dict,
`self._attempts: dict[str, int]`, keyed by `envelope.id`
(`src/openpic_worker/pipeline/scheduler.py:153` at `01601ed`), read as
`spent = max(self._attempts.get(envelope.id, 0), envelope.attempt)` (`:316`) and
advanced with `self._attempts[envelope.id] = spent + 1` (`:331`). The reason it
kept a count at all was real: both shipped adapters nacked by re-pushing the
payload they held unchanged, so `Envelope.attempt` could not grow across a
worker-driven retry.

The dict fails in three ways:

1. **N replicas spend N budgets.** The count is invisible to another process, so
   two workers over one broker each grant the item the full `max_attempts`.
2. **A restart grants a fresh budget.** The process that held the count is gone,
   and the payload that comes back carries no record of the deliveries spent.
3. **A foreign-settled nack leaves a permanent entry.** An entry is removed only
   when the same process settles that item; an item settled elsewhere (or never
   again, after an abandonment another replica performed) leaves its id in the
   dict for the life of the process. Nothing per-item may grow without bound.

`docs/CONVENTIONS.md:320-322` is decisive: "**Processes are stateless.** Nothing
that cannot be rebuilt matters. … Scale-out is `replicas += 1`; behaviour must
not change." A per-process retry count is exactly the state that rule forbids; it
changes behaviour with the replica count.

The payload is the only carrier a worker controls. Both adapters nack by
re-pushing what they held (`src/openpic_worker/adapters/queue/memory.py:119`,
`src/openpic_worker/adapters/queue/upstash.py:208`), and the control plane already
seeds the field the worker needs: `attempt`
(`src/openpic_worker/contracts/envelope.py:75`, `Field(ge=0)`) is stamped by the
sweep at re-enqueue as `attempt: row.processing.attempts ?? 0` (`openpic-webapp
apps/web/src/server/jobs/pipeline-sweep.ts:163`). The envelope already is the
budget; nothing was reading it.

Accepted records constrain the shape of the fix: `docs/API Contract.md` §10.4 pins
the ten pointer fields and the four queue methods, and §10.4 states no rule for
`attempt`, so its meaning can be settled without touching the contract document.

## Decision

1. **Meaning.** `Envelope.attempt` is the number of deliveries already spent before
   the delivery in hand. The control plane seeds it at enqueue; the worker adds to
   it on every nack.
2. **No schema change.** The envelope keeps its ten fields and
   `attempt: int = Field(ge=0)`. No field is added and no type is new.
3. **The increment lives in the adapters.** `nack` re-pushes the same ten fields
   with `attempt + 1` (ADR-0028's spend). Both shipped adapters do this:
   `src/openpic_worker/adapters/queue/memory.py:136` and
   `src/openpic_worker/adapters/queue/upstash.py:228`. The port gains no method.
   An unknown handle stays a no-op and increments nothing.
4. **The scheduler reads only the envelope.** `_fail` sets
   `spent = envelope.attempt` (`src/openpic_worker/pipeline/scheduler.py:313`),
   abandons when `spent >= live.max_attempts`, and holds no local count: no
   `max()` against local state and no fallback local count.
5. **Two counters, two jobs.** `processing.attempts` (MongoDB, `$inc` at claim)
   stays the durable claim count; `Envelope.attempt` is its snapshot on the
   pointer, advanced one per nack and re-seeded by the sweep at re-enqueue. The
   claim and the nack each advance one copy by one, so they cannot drift. The
   scheduler does not write `processing.attempts`.

Measured on this tree, with a real `MemoryQueue`, the durable claim — an item
arriving at `attempt = 2` under a ceiling of 3 is delivered twice (attempts 2 and
3) and abandoned once; one arriving at `attempt = 3` is abandoned on its first
delivery. Two loops over one broker spend the ceiling once: the journal is
`[0, 1, 2, 3]` for a ceiling of 3
(`tests/unit/test_scheduler_shared_budget.py`).

## Consequences

- **One budget across replicas.** Two workers, or one worker and its replacement,
  read the same number from the same payload, so `replicas += 1` no longer
  multiplies the retries.
- **A restart grants nothing.** The count travels with the item, so a process that
  dies mid-retry loses no budget information.
- **Nothing per-item grows.** The scheduler holds no dict keyed by item id, so an
  item settled elsewhere cannot leave an entry behind.
- **A new adapter must spend one delivery per nack.** An adapter that re-pushes
  `attempt` unchanged inherits an unbounded retry: the scheduler sees the same
  `spent` on every delivery. The conformance row
  `test_a_nack_spends_exactly_one_delivery`
  (`tests/fixtures/queue_contract.py`) is the proof, and it runs over every
  adapter.
- **The two counters stay separable.** `processing.attempts` remains the durable
  claim count; the envelope carries its snapshot. Neither the scheduler nor a
  handler writes the other's copy.
- **Reversal is one squash.** Restore the dict and drop the `attempt + 1` in both
  adapters; no other behaviour depends on this decision, because the delay
  arithmetic, the event names and fields, and `attempt=live.max_attempts` on the
  abandonment line are unchanged.

## Alternatives

### Keep the per-process dict and document the deviation

- **What it was:** leave `Scheduler._attempts` in place and note in §7 that the
  count is per process.
- **Rejected because:** conventions §7 states "Scale-out is `replicas += 1`;
  behaviour must not change" (`docs/CONVENTIONS.md:322`). A documented deviation
  weakens the rule it cites, and the memory growth in failure 3 has no fix inside
  the dict.

### Read `processing.attempts` inside `_fail`

- **What it was:** load the durable claim count from MongoDB when a handler
  crashes.
- **Rejected because:** the scheduler has no repository seam (its constructor
  takes the queue, handlers, channel, settings, metrics, clock, rng and logger,
  `src/openpic_worker/pipeline/scheduler.py:117-152`), and the claim has already
  `$inc`ed the field, so the number read would count the current delivery twice.

### Add a new envelope field for the delivery count

- **What it was:** mint `deliveryCount` beside `attempt` and increment that.
- **Rejected because:** it is a §10.4 schema change beyond the meaning of the
  existing field, and `attempt` is already seeded from `processing.attempts` by
  the control plane — the field, not the semantics, was missing a reader.

### Rely on a broker-side delivery count

- **What it was:** let the broker number the deliveries instead of the payload.
- **Rejected because:** the Upstash list carries no delivery count, and the port
  stays four methods (contract §10.4), so no adapter could honour it without a
  fifth method and a broker that provides one.
