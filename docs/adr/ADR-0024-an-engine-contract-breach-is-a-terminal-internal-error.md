# ADR-0024 — An engine answer that breaks the port's contract is a terminal internal error

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-168 |
| Deciders | openpic-orchestrator (F6 ruling, card `t_88595beb`); OP-168 RED pins (PR #268) and its round-1 review (`t_fcda3c9a`) |
| Supersedes | — (an addition: ADR-0015's `InferenceTimeout`, `OutOfMemory` and `ModelLoadFailed` keep their text, and ADR-0017 §5's score bound is given a handler rather than changed) |

## Context

Three review findings of PR #235 (L1, L2, L3) are the same failure: the engine
answered something `InferencePort` forbids, and the surface turned it into a
Python accident instead of a classified failure.

- `onnx._unit` (`src/openpic_worker/adapters/inference/onnx.py:507`) normalised a
  recognition row with `norm or 1.0`, so an all-zero row became an all-zero "unit"
  vector and a NaN row stayed NaN — silently, into the vector store.
- `onnx._embed` (`src/openpic_worker/adapters/inference/onnx.py:359`) looked the
  face up in the crop batch with `tuple.index`, so a detection `detect` never
  returned raised a bare `ValueError` that says nothing a caller can act on.
- `preprocess.decode_detections` (`src/openpic_worker/adapters/inference/preprocess.py:176`)
  assumed `3 * len(strides)` output arrays, so five raised `IndexError` and eight
  decoded silently from a layout no profile declares.

ADR-0013 already fixes the **mechanism**: a failure that carries `code` and
`retryable` satisfies the `Classified` protocol, and the retry budget believes the
carried flag over the code's §8.1 default (`src/openpic_worker/runtime/errors.py:30`,
`src/openpic_worker/runtime/retry.py:132`). What ADR-0013 does not fix is **which**
flag these failures carry, and the taxonomy's default is the wrong one: the closed
§8.1 set has no code for a model answer, so the only fitting member is
`internal_error`, whose retryable flag is `True` (`src/openpic_worker/contracts/errors.py:54`,
conventions §8.1). Retrying is exactly wrong here — the same bytes through the same
loaded artifact reproduce the same answer — so the queue would spend its full budget
on a permanent condition and the item would never close.

The port's third failure type makes the collision concrete: `ModelLoadFailed` is
deliberately retryable (`src/openpic_worker/ports/inference.py:110-114`), because a
load is a later attempt that may win. A caller therefore cannot tell "load again"
from "this answer is unusable" on the retryable flag alone. This lane records
retryability verdicts rather than leaving them to defaults — ADR-0023 D1 for a
terminal media refusal, ADR-0021 D4 for a retryable provider outage — so the verdict
for an engine contract breach belongs in a record too.

Separately, ADR-0017 §5 states that a decoded score is a probability in `[0, 1]`.
The shipped sigmoid answers inside the bound, but nothing bounded an artifact that
returns `1.25`, and both the pipeline's floor and the report read the field as a
probability.

The number `0024` was allocated by card `t_88595beb` after an in-flight-aware sweep:
it was absent from every live worktree's `docs/adr/`, from every object reachable by
`git rev-list --objects --all -- docs/adr`, from the `Consumes` values of the
board's non-`done` cards, and from every open pull-request head at allocation. The
merging agent must re-run the §10.1 G7 sweep.

## Decision

1. `src/openpic_worker/ports/inference.py` exports `InferenceContractError(Exception)`
   with `code: ErrorCode = ErrorCode.internal_error` and `retryable: bool = False`.
   It is the port's fourth public failure type and its only terminal one; it is
   listed in `__all__` beside `InferenceTimeout`, `OutOfMemory` and `ModelLoadFailed`.
2. The type is raised at the three contract breaches: `onnx._unit` on a row whose
   norm is zero or non-finite (the message names the role whose model answered),
   `onnx._embed` on a detection the image's `detect` call did not return (the message
   says so), and `preprocess.decode_detections` on an array count other than
   `3 * len(strides)` (the message names both counts). No message carries image bytes,
   a vector, an object key or a signed URL.
3. An over-range detector score is **clamped** into `[0, 1]`, not refused: the box is
   real and only its number left the scale, so `decode_detections` returns the face
   with a probability a consumer can parse.
4. No `ErrorCode` member is added: the reportable set stays closed (ADR-0010,
   conventions §8.1), and the reducer branches on `error.retryable`, not on an open
   code set.

The shapes are pinned by `tests/unit/test_inference_engine_refusals.py`:
`TestTheContractRefusal::test_the_refusal_states_a_code_and_is_never_retryable`
(the one taxonomy verdict), `TestADegenerateRecognitionRow` (L1),
`TestAFaceDetectDidNotReturn` (L2), `TestAMalformedDetectorResult` (L3) and
`TestAMalformedDetectorResult::test_a_score_above_one_is_clamped_to_a_probability`.

## Consequences

- An item whose engine answer is unusable fails **once**, with `internal_error` and
  `retryable: false` on the report, instead of looping on bytes and an artifact that
  can only answer the same way again. That is the difference between an item the
  pipeline closes and a retry budget spent for nothing (ADR-0023 D1's test).
- A caller can now separate the three inference outcomes by type — `InferenceTimeout`
  and `ModelLoadFailed` (retryable), `InferenceContractError` (terminal) — which a
  retryable-only surface could not express.
- A transposed or truncated model now closes every item it touches instead of
  flapping the queue. The operator sees the failure on the first item and in the
  engine's message; the cost is that a misload produces terminal items rather than
  retries, which is the intended trade.
- Losing the type silently restores the loop: a bare `ValueError`/`IndexError` falls
  through `to_taxonomy` to the retryable `internal_error`, so a refactor that removes
  the guard is a behaviour change, not a cleanup.
- The clamp is a deliberate asymmetry with the refusals: an over-range number from a
  real box is repaired; a row no unit vector can be built from has nothing to repair.
  Do not "make it consistent" by refusing the score or clamping the row.
- Reversal: flipping `retryable` to `True` is one line of code but changes the retry
  budget, the wire's `retryable` flag and the item's terminality, so it needs a new
  record; adding a taxonomy code is a control-plane change, not this repository's call.

## Alternatives

### Let the bare `ValueError` / `IndexError` reach the pipeline

- **What it was:** leave the three sites as delivered and let `to_taxonomy` classify
  the accident.
- **Rejected because:** an unmodelled failure maps to the **retryable**
  `internal_error` (`src/openpic_worker/contracts/errors.py:54`), so the queue
  retries bytes and an artifact that can only answer the same way, and the item never
  reaches a terminal outcome — the exact loop ADR-0023 D1 removed for media.

### Reuse `ModelLoadFailed`

- **What it was:** raise the port's existing failure type from the three sites.
- **Rejected because:** ADR-0015 makes it retryable — a later load may win — which is
  the wrong verdict for a reproducible answer, and its message describes a load the
  engine already completed.

### Add an `ErrorCode` member for model-output drift

- **What it was:** extend the closed §8.1 table with a twelfth code.
- **Rejected because:** the code set is the control plane's (ADR-0010, conventions
  §8.1), and the webapp reducer branches on `error.retryable` rather than on an open
  set; a new code buys nothing the existing one does not, and changes a contract this
  repository does not own.

### Raise `MediaRefused(ErrorCode.corrupt_image)`, as ADR-0023 does

- **What it was:** reuse the terminal media refusal for a bad engine answer.
- **Rejected because:** `corrupt_image` asserts a property of the bytes (ADR-0023 D1's
  own reasoning). These bytes are fine — a different artifact answers correctly — so
  the media code would report a cause the operator can disprove by swapping the model.

### Refuse an over-range score instead of clamping it

- **What it was:** treat `1.25` as a contract breach like a degenerate row.
- **Rejected because:** the box is real and only its number left the scale. Nothing
  downstream can consume a value above one — the floor and the report both read a
  probability — so there is no information to preserve, and a refusal would drop a
  real face for a formatting artifact.

### No record: ADR-0013 already fixes how a carried flag is believed

- **What it was:** ship the type without a record, on the argument that the mechanism
  is settled.
- **Rejected because:** ADR-0013 settles that a carried flag wins, not which flag to
  carry, and the §8.1 default for the only fitting code is the opposite of this
  verdict. Without the record, `retryable = False` beside `internal_error` reads as a
  bug to the next reader, and "the engine answer is terminal" is a choice the
  pipeline and the wire branch on.
