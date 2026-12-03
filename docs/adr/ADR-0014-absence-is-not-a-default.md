# ADR-0014 — An unmeasured value is reported as absent, never as a default

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-03 |
| Ticket | OP-164 |
| Deciders | openpic-orchestrator, board ruling t_bc308eec |
| Supersedes | — |

## Context

`POST /api/v1/internal/worker/heartbeat` is two contracts at once: the worker's
telemetry, and the only channel that carries the operator's configuration
(`activeSpaceKey`, `leaseMinutes`, `maxAttempts`, `pauseRequested`) — `docs/API
Contract.md` §10.3.2. The halves travel in opposite directions and fail
independently: the depth in the request comes from the queue adapter; the answer
comes from the control plane. Nothing couples those two upstreams.

`queueDepthObserved` is a required pair of integers on the worker's strict write
model (`src/openpic_worker/contracts/heartbeat.py:42`, `extra="forbid"`), so the
worker's own model has no spelling for "unknown". The shipped control plane,
however, validates it as `queueDepthObserved: z.record(z.string(), z.number()).optional()`
(`openpic-webapp` `apps/web/src/app/api/v1/internal/worker/heartbeat/route.ts:37`):
the field is **optional on the wire today**, and no production consumer reads it
yet. `null` is a different matter — `zod.optional()` admits a missing key, not
`null`, and `canonical_body` (`src/openpic_worker/adapters/api/signing.py:88`)
serialises without `exclude_none`, so a `None` field would go out as JSON `null`
and be refused with `422 validation_failed`.

The OP-164 RED (PR #208) pinned a stronger rule than the ticket: when a depth
read failed, no beat was sent at all. That rule costs more than it buys. It
suppresses every other field (`inFlight`, `capacity`, `throughputPerMin`, `gpu`)
and the whole answer, so during a broker outage the operator loses both the
telemetry and the pause/configuration channel. §10.3.2 also says a missing
heartbeat raises `admin.queue.backlog` and shows on `/admin/pipeline/health`, so
a live worker becomes indistinguishable from a dead one.

The ticket text states the right rule, and the wire can express it: "when the
broker is unreachable the field is reported as unknown rather than zero". Absence
is the unknown spelling the shipped validator already accepts.

## Decision

An unmeasured value is absent. It is never stood in for by a default, a zero or a
stale reading.

Applied to the heartbeat:

- A beat is sent every interval whenever the control plane is reachable. A failed
  queue-depth read never suppresses it.
- `queueDepthObserved` is **omitted** from the request body when either queue read
  fails. The pair is one value: a partial read drops the whole field, so no
  consumer reads a map that is silently missing a queue.
- `HeartbeatRequest.queue_depth_observed` is `QueueDepth | None = None` and the
  key is dropped on serialisation. The healthy path always sends it.
- One `warn worker.heartbeat.depth_unknown` carries `queueKey` per failed read.
- The answer is applied exactly as on a healthy tick.

Applied to the configuration channel:

- `ConfigChannel.current is None` and `generation == 0` until the first answer. No
  environment default and no literal: nothing is claimed, and no lease length or
  attempt ceiling exists, before the control plane has stated one.

Event names are not decided here; `docs/CONVENTIONS.md` §6.4 is their canonical
home.

## Consequences

- A broker outage no longer silences worker telemetry or the pause switch.
  Liveness (`lastSeenAt`) stays true while the worker is alive.
- A missing depth is visible as a missing key, not as `0`. A consumer that wants a
  number must handle absence; `/admin/pipeline/health` must render an absent or
  old depth as unknown, never as zero. The route's `$set` upsert
  (`route.ts:73`) leaves the last stored value in place, so `lastSeenAt` is the
  freshness signal, not the depth itself. That rendering is a webapp concern and
  is not implemented yet.
- One `warn` line per failed read, per interval (not deduped per outage): about
  120 lines an hour per worker during a broker outage. Accepted as the price of
  the signal.
- The request model is one field less strict than the §10.3.2 example. This is
  deliberate: the control plane's validator is the authority, and it already
  allows absence.
- Forbidden from now on: zero-filling a depth, sending a last-known depth, and
  skipping a beat because a non-control-plane upstream is down.
- Reversal: if the control plane later accepts an explicit unknown
  (`queueDepthObserved: null` or a sentinel), the field returns to required and the
  omission is replaced by that spelling — a new ADR, because the predicate "no
  invented number" does not change.

## Alternatives

### Send no beat at all (the delivered RED pin)

- **What it was:** `beat()` returns `False` without posting when a depth read
  fails; `route.calls == []`; `channel.current is None`.
- **Rejected because:** it silences the only configuration channel and every other
  telemetry field during an incident, and it makes a live worker indistinguishable
  from a dead one (§10.3.2: missing heartbeats raise `admin.queue.backlog`). It
  also contradicts the ticket text, which asks for the field to be reported as
  unknown.

### Send `queueDepthObserved: null`

- **What it was:** keep the beat, spell unknown as JSON `null`.
- **Rejected because:** the shipped validator's `.optional()` admits a missing key,
  not `null` (`route.ts:37`), and `canonical_body` does not exclude `None`
  (`signing.py:88`). It would need an `openpic-webapp` change for a spelling the
  wire already has.

### Send the last known depth

- **What it was:** keep beating with the previous reading and one warn.
- **Rejected because:** the wire carries no staleness marker, so the control plane
  cannot tell a stale reading from a current one. That is the fabricated number U8
  forbids, with an audit trail that says otherwise.

### Make the field optional in the control plane too

- **What it was:** change the webapp schema to accept `null` as unknown.
- **Rejected because:** the field is already optional there, and the change would be
  a cross-repo edit with no behavioural gain.
