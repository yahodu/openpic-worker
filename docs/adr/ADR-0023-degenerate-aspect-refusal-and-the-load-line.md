# ADR-0023 — A degenerate aspect ratio is a terminal media refusal, and the load line names the pack it serves

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-168 |
| Deciders | openpic-worker-testcase-writer (the pins of `t_d6cbd8fc`), review of PR #267 (rounds 1–3), allocation card `t_5160e2e3` |
| Supersedes | — (an addition: ADR-0017 §3, §5 and §7, and ADR-0015's `load`/`detect`/`embed`/`close`, keep their text and are scoped below) |

## Context

`preprocess.letterbox` fits the detector's square input on the source's long
side and records the inverse scale (`adapters/inference/preprocess.py:110-126`,
ADR-0017 §5, `insightface/model_zoo/scrfd.py`). The short side is computed with
`int(...)`: for a 4000×1 or 20000×2 strip — legal under the media pixel cap
(ADR-0018 D3's guard order, ADR-0016's decode rule) — it is zero, and
`_resize` (`adapters/inference/preprocess.py:230-245`) then calls
`Image.resize((width, 0))`, which raises a bare `ValueError` from inside the
adapter. `runtime/errors.to_taxonomy` (`runtime/errors.py:79-110`) maps an
unmodelled failure to `internal_error`, and that code is marked retryable
(`contracts/errors.py:54`), so the same bytes are retried forever and no item
ever reaches the terminal `corrupt_image` outcome the media taxonomy already
carries (`contracts/errors.py:45`).

Separately, ADR-0017 §3 makes `revision` provenance that is "carried into
logs". The only load line is `inference.model_loaded`
(`inference/lifecycle.py:43`), written by `EngineHost._load`
(`inference/lifecycle.py:171-190`) on every successful load. It carries
`models` = role → model key (`inference/lifecycle.py:191-206`), `device`,
`dimensions` and `duration_ms`: it names neither the space it serves, nor any
role's `repo`/`revision`, nor the execution-provider order. The engine does
know that order (`OnnxInferenceEngine._providers()`,
`adapters/inference/onnx.py:382-389`, ADR-0017 §7), but the host holds the
engine only as `InferencePort` (`ports/inference.py`), which reports `device`
and `model_keys` and nothing else — so the host cannot ask, and re-deriving
ADR-0017 §7's table inside the host would be a second copy of the mapping that
drifts from the first.

## Decision

1. `letterbox` refuses **before** resizing: when the aspect-scaled short side
   is zero, it raises `MediaRefused(ErrorCode.corrupt_image, reason)`
   (`media/guards.py:203`) whose `reason` names the geometry as
   `"<width>x<height>"` and the cause as the aspect ratio. The refusal is
   terminal — `retryable is False` — because a strip that no square letterbox
   can fit is a property of the bytes, so a retry cannot help.
2. `InferencePort` gains one reported member,
   `requested_providers: tuple[str, ...]` — the order the engine asked its
   runtime for. `OnnxInferenceEngine` reports its `_providers()` (ADR-0017
   §7's table for the bound device); `FakeInferenceEngine` reports the same
   order for its bound device. The port is `@runtime_checkable`, so every
   backend implements the member or `isinstance(engine, InferencePort)` reds.
3. One load writes one `info` record, and it stays the documented
   `inference.model_loaded` (conventions §6.4) — never a second event for the
   same lifecycle fact (§6.2). The line gains `spaceKey`,
   `executionProviders` = `list(engine.requested_providers)` (the **requested**
   order, read from the engine and never re-derived in the host) and `packs` =
   `{role.value: {"repo": <repo>, "revision": <revision>}}` for the four
   `REQUIRED_ROLES`, each pair read from that role's own `model_set.sources`
   entry. `models` (role → model key), `device`, `dimensions` and `duration_ms`
   stay as delivered.
4. The line carries no model path, no cache path, no presigned URL and no
   secret (conventions §6.5). The four registry model keys are not on that
   list, so they stay: the delivered `models` fact is not redacted.
5. `packs` keys every role by `ModelRole.value`, so the landmark role is
   spelled `landmark2d` there while the delivered `models` fact spells it
   `landmark`. Both spellings are pinned as delivered; aligning them is a new
   record, not a cleanup.

The three shapes are pinned by
`tests/unit/test_inference_profiles.py::TestTheLetterbox::test_a_degenerate_aspect_ratio_is_refused_naming_its_geometry`,
`tests/unit/test_inference_lifecycle.py::TestTheLoadLine` and
`tests/unit/test_inference_lifecycle.py::TestTheProviderOrderTheEngineReports`.

## Consequences

- A strip that cannot be letterboxed fails an item **once**, with a reason
  naming its geometry, instead of looping on bytes that can never succeed. That
  is the difference between a report item the pipeline closes and a retry loop
  it never escapes.
- An operator can correlate a served pack and its revision, and the provider
  order the engine asked for, from the one boot line (ADR-0015 loads once per
  process). A swapped pack is visible in the log without a debugger.
- The line reports the **requested** provider order, not the providers a
  session actually serves (`Session.get_providers()`). A session-level fallback
  therefore does not show on this line; reporting the active order instead is a
  new record.
- The port gains a third reported fact. ADR-0017's closing sentence — "The port
  surface is unchanged" — is scoped by this record to one reported member;
  ADR-0015's methods keep their text and nothing else in ADR-0017 changes.
- Every backend, including the fake one, implements `requested_providers`; a
  backend that omits it reds the runtime-checkable `isinstance` spec instead of
  failing at the first load.
- The line adds three fields to an `info` record that already exists, so the
  cost is three small mappings once per process — no new event and no second
  record per load.
- Reversal: clamp the short side to one pixel and accept an anisotropic scale
  (rejected below); move the refusal into the media guard before decode; drop
  the port member and duplicate the provider table in the host; or emit a
  second adapter event. Each reverses one decision and needs a new record.

## Alternatives

### A one-pixel minimum tensor

- **What it was:** clamp the short side to one pixel and enlarge it in the
  tensor, so `Image.resize` never sees a zero side.
- **Rejected because:** the recorded inverse is `scale = new_height /
  source_height` (`adapters/inference/preprocess.py:126`), which is then
  anisotropic: every decoded box maps back with the wrong vertical scale and the
  mismatch is silent. This repository treats a plausible-but-wrong value as
  worse than a refusal (ADR-0014's rule), and a wrong box invalidates every
  embedding measured from it.

### Leave `PIL.Image.resize` to raise

- **What it was:** keep the current behaviour and let the adapter's caller deal
  with the `ValueError`.
- **Rejected because:** the taxonomy turns an unmodelled failure into the
  retryable `internal_error` (`runtime/errors.py:79-110`,
  `contracts/errors.py:54`), so the queue retries bytes that can never succeed
  and the item never closes.

### Raise `ModelLoadFailed` from `preprocess`

- **What it was:** reuse the load-time refusal the adapter already raises.
- **Rejected because:** `ModelLoadFailed` is the port's load-time refusal
  (ADR-0015) and it is retryable, which is exactly wrong for a property of one
  image's bytes.

### A second adapter event, `inference.models.loaded`

- **What it was:** let the adapter write its own provenance line beside the
  host's `inference.model_loaded`.
- **Rejected because:** one lifecycle fact would emit two `info` records
  (conventions §6.2), and the drafted field names — `models` and `providers` —
  collide with the surviving `models` (role → model key) on this line and with
  the five service providers on the ready line (`boot.py:105-112`).

### A constructor `logger` seam on the adapter

- **What it was:** give `OnnxInferenceEngine` an optional `logger` keyword and
  write the line from inside the adapter.
- **Rejected because:** the host is the only production load path and already
  holds the logger, so the adapter would need a second logging surface for a
  fact the host can already see — and the seam kept `ty` and CodeQL red on a
  tests-only pin.

### No port member; the host re-derives the device → provider table

- **What it was:** leave `InferencePort` untouched and let the host map `device`
  to ADR-0017 §7's order itself.
- **Rejected because:** that duplicates the table the adapter already owns, and
  a drift between the two copies would report a provider order the engine never
  asked for — the exact failure this decision exists to make impossible.
