# ADR-0025 — A failed session release is named on one warn line

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-168 |
| Deciders | openpic-worker-coder (card `t_f2dec013`) + the review lane |
| Supersedes | — (this record scopes ADR-0023's “constructor logger seam” alternative to the load line; ADR-0023's text is unchanged) |

## Context

PR #275 ships `OnnxInferenceEngine._release` as best effort (`onnx.py:286-311`): it runs
after the promoted set is installed and after `load` has returned normally
(`onnx.py:274-284`), so one raising `session.close()` never fails the load and never
un-promotes the new set. That is correct. The defect is that the failure is
**silent**: the retired session and its ≈1 GB of mappings and threads are held for the
rest of the process's life, and an operator sees a reload that returned normally — the
leak is indistinguishable from a healthy reload.

ADR-0023's *Alternatives → “A constructor `logger` seam on the adapter”* rejects giving
`OnnxInferenceEngine` an optional `logger` keyword because “the host is the only
production load path and already holds the logger”. That premise holds for the **load**
line — the host calls `load` and can log what it returns. It does not hold on the
**release** line: `load` reports nothing about a failed release because it must not
fail, so the host never observes the fact that the adapter alone sees. The rejection is
therefore correct for loading and does not cover releasing.

## Decision

`OnnxInferenceEngine` gains an optional keyword-only `logger: Logger | None = None`,
stored as `self._logger`; `build_engine` passes the logger the boot already owns. On the
release path only, `_release` emits exactly **one** `warn` per failed `session.close()`,
never one per reload and never for a clean one:

- event `inference.session.release_failed` (conventions §6.4),
- `role` — the `FaceModelRole.value` whose release raised, so the host knows which model
  leaked,
- `err` — `{"type": <exception class name>}` only; the vendor message is never carried
  because it may embed the model path (conventions §6.5).

A `None` logger stays silent, so tests and any host that passes no logger keep today's
behaviour. A failed close still does not stop the remaining releases, still does not
fail `load`, and still does not un-promote the set. `close()` — the shutdown path — is
out of scope: a warn there needs its own record.

This narrows ADR-0023's rejection of the seam to the **load** line. It is not a
re-decision of that rejection, and ADR-0023 is left byte-identical.

## Consequences

- A leaked session is now one greppable `warn` per failed release, so an operator — and
  an alert keyed on `inference.session.release_failed` — can tell it from a healthy
  reload.
- A `None` logger keeps graded tests and hosts that supply none silent; the seam is
  optional and release-only, so nothing else changes shape.
- The line names no cache path, no model key and no image byte; `err.type` is a class
  name the adapter constructs, not vendor text.
- Cost: the adapter now holds one more reference and one more optional constructor
  argument. Reversal is deleting the seam and returning to a silent best-effort release,
  which needs a new record.

## Alternatives

### A dated amendment inside ADR-0023

- **What it was:** add a dated correction to ADR-0023 instead of a new record.
- **Rejected because:** conventions §12 and `docs/adr/README.md` reserve a dated
  amendment for a correction of **fact**; this reverses a **decision**, which needs a
  superseding record. The new §6.4 event would otherwise also have no record.

### A return channel from `load` the host logs

- **What it was:** have `load` return the set of failed releases and let the host log
  them.
- **Rejected because:** `load` must not fail or change its port shape for a best-effort
  fact, and widening `InferencePort` for one line is heavier than one optional seam.

### `error` level

- **What it was:** log the failed release at `error`.
- **Rejected because:** conventions §6.2 puts degraded-but-continuing at `warn`; the
  engine keeps serving the promoted set, so nothing broke.

### `err` carrying the vendor `message`

- **What it was:** include `str(error)` in `err` so the operator sees why it failed.
- **Rejected because:** a vendor message can embed the model path, which conventions
  §6.5 forbids and the redactor cannot recognise in arbitrary text (precedent:
  `runtime/config_channel.py:184-186`).
