# ADR-0018 — The face stage orders by geometry, encodes the vector as BSON subtype 9, and batches one embedding call per image at the pipeline seam

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-169 |
| Deciders | openpic-worker-testcase-writer (OP-169 RED), operator routing note on t_5abfe3e0 |
| Supersedes | — (an addition: ADR-0015's per-face `embed` clause stays true) |

## Context

`docs/Notification and Database Design.md` §17.3 fixes the stored shape of a face:
`faceIndex` is `0..n-1` within an image and, with `imageId`, the unique key every
upsert is idempotent on; `bbox`, `detScore`, `landmarkQuality`, `blurScore` and
`yawPitchRoll` carry the geometry and the quality signals; `vectors.<spaceKey>` is
**BinData subtype 9, FLOAT32, L2-normalised on write**, because the Atlas vector
index accepts that form and an `Array<double>` costs roughly three times the bytes.
`docs/CONVENTIONS.md` §9 makes the guards around untrusted bytes mandatory —
sniff the magic, cap the decoded pixels and the bytes, strip EXIF before any
derivative or analysis, never `pickle`, never `eval`, never a shell — and §8.1
gives every refusal a taxonomy code.

Three forces meet here.

1. **Idempotency depends on an order the engine does not promise.** A detector
   returns faces in whatever order its own post-processing found them. If that
   order reached `faceIndex`, a re-run over the same bytes would write a different
   index for the same face and the unique upsert would duplicate instead of
   replace.
2. **The index form is a serialisation, not a conversion at query time.** A
   vector that leaves this process as a list of Python floats has to be converted
   somewhere, and the contract says the stored form is the index form.
3. **ADR-0015 and the card disagree about `embed`.** ADR-0015 records
   "embedding is one call per face, because the port's pinned signature takes one
   detection", while OP-169's U11 requires "embed is called once per image with
   all crops batched: a five-face image produces one call, not five". The OP-168
   follow-up (t_5abfe3e0) pins the port surface as `load`, `detect`,
   `embed(image, detection)`, `close`. That record is reserved as
   ADR-0017 (`t_d7d61982`, in flight when this record was written, so the number
   named a reservation and not a file) — its engine card is written against that
   surface, so this record may not reopen the port. It resolves the disagreement
   by adding a **pipeline-level** batched seam, so ADR-0015 stays true as written
   and nothing in it is superseded.

The decoder question is settled outside this record: the runtime will carry
`Pillow` and `numpy` as runtime dependencies and `onnxruntime`/`onnxruntime-gpu`
as optional extras (operator routing note on t_5abfe3e0), so the untrusted-media
layer targets **Pillow** and adds no second decoder. This RED adds no dependency
and no `pyproject.toml` edit; the provisioning PR is gated on it.

## Decision

**D1 — the ordering rule is geometry, not engine order.** `detect_and_embed`
orders the kept detections by bounding-box **area descending, then `x` ascending**,
and breaks a full tie by `y`, `width` and `height` ascending. `faceIndex` is the
position in that order. The rule is measured by a re-run over the same bytes with
the engine answering a different order: the indexes and the encoded vectors must
be identical (`tests/unit/test_faces.py::TestTheFaceOrdering`).

**D2 — the vector is encoded once, in the form the index stores.**
`encode_embedding(vector, *, dimensions)` casts to IEEE-754 float32
(little-endian), **then** L2-normalises the float32 values, then returns
`bson.Binary(payload, subtype=9)`; the payload is exactly `4 * dimensions` bytes.
It refuses a vector of the wrong width, a non-finite element and an all-zero
vector (`EmbeddingRefused`). `FaceResult` refuses a payload that is not subtype 9
or whose decoded norm is not one within `1e-5`, so a foreign vector cannot be
written under the model's own space key. The pinned specs are
`TestTheEmbeddingEncoding`, `TestTheVectorSerialisation` (a BSON round trip, and
the measured size difference against the `Array<double>` form).

**D3 — the guards run in this order, and the order is observable.** `sniff_magic`
decides the container from the bytes (a PNG named `jpg` is a PNG);
`enforce_limits` applies the byte cap **before any parse** and the pixel cap
**before the pixel decode**; `strip_exif` removes the JPEG `APP1` Exif segment and
the PNG `eXIf`/`tEXt`/`iTXt`/`zTXt` chunks; only then is the image decoded, and
only the stripped working copy is handed to the engine. `decode_image` takes an
injected `ImageDecoder` (measure, then decode) precisely so a spec can prove the
order and inject a transient failure without a real bomb.

**D4 — every refusal carries the taxonomy, and a cap breach is `corrupt_image`.**
`unsupported_format` (unknown container) and `corrupt_image` (unreadable bytes, a
byte-cap or pixel-cap breach) are terminal; `oom` and `inference_timeout` are
retryable, and `TimeoutError` must be mapped before `OSError` because it is one.
An unsupported container is also one `warn media.validation_gap`, because it is
an upload-guard defect the operator can see.

**D5 — the caps are positive security constants, not an environment knob.**
`MediaLimits(max_bytes, max_pixels)` refuses a non-positive value, so `0` cannot
spell "no cap". `DEFAULT_MEDIA_LIMITS.max_bytes` is the contract's `maxFileBytes`
(104 857 600), and `max_pixels` is 50 000 000: raising the untrusted-media bound
is a code-and-record change, deliberately not an operator setting, because a
config edit must not silently disable a denial-of-service guard.

**D6 — one embedding call per image at the pipeline seam, and the port is
untouched.** A new pipeline-facing protocol (`FaceStageEngine`: async `detect`
and async `embed_batch`) is what `detect_and_embed` drives; `EngineHost`
implements it with one off-loop call that fans out to the port's per-face
`embed`. `InferencePort` keeps `embed(image, detection)` exactly as the record
reserved as ADR-0017 (`t_d7d61982`) fixes it, so no adapter changes and no engine
card has to invent a method.
**This adds a seam; it supersedes nothing in ADR-0015.** ADR-0015's sentence —
"embedding is one call per face, because the port's pinned signature takes one
detection" — stays true, because the host's batch fans out to exactly those
per-face port calls; what is new is that the *pipeline* asks the engine once
instead of once per face. The load-once decision, the model-set resolution and
the one-process-per-GPU rule are untouched. The measured spec is
`TestTheSingleEmbeddingCall` (five faces, one `embed_batch` call, zero per-face
calls).

**D7 — the quality signals are carried or absent, never fabricated.**
`FaceDetection` grows three optional fields (`landmark_quality`, `blur_score`,
`yaw_pitch_roll`); `FaceResult` copies them, and an unmeasured signal is `None`,
never `0.0` (ADR-0014). Specs: `TestTheQualitySignals`.

**D8 — telemetry is split by level.** `debug pipeline.face.stage` (one per stage,
with `stage` and `durationMs`), `debug pipeline.face.filtered` (`kept`,
`dropped`, `minDetScore`), `trace pipeline.face.detected` (per-face geometry) and
`warn media.validation_gap`. The stage emits no `info` line, and no line carries a
vector in any form.

**D9 — the structural guard is its own test module.** OP-169's U8 is a
repository-wide rule, and ADR-0008 serialises `tests/unit/test_repo_standards.py`
to one live writer. The rule therefore lives in
`tests/unit/test_untrusted_media_guard.py`, following the precedent of
`tests/unit/test_inference_guards.py`: it imports nothing from the package it
polices, so its planted-violation proof runs before the media package exists, and
a violation reddens one file instead of the shared guard module.

## Consequences

- A re-run of the same bytes writes the same `{imageId, faceIndex}` keys and the
  same vectors, which is the whole basis of the incremental design (§17.4).
- A crafted image costs at most a header parse: the byte cap runs before any
  parser, and the pixel cap before any allocation.
- The stored document is the index form; no query-time conversion exists, so a
  vector that was not encoded here cannot be searched.
- The port stays as ADR-0017 (`t_d7d61982`) pins it, so the onnx adapter and the
  fake keep one surface, and the batching requirement is met by the host the
  pipeline drives.
- A container the stripper cannot sanitise (TIFF, AVIF, HEIC/HEIF) currently
  keeps its metadata: `strip_exif` covers JPEG and PNG only, so those three
  formats are a recorded gap and need their own card before the upload allow-list
  is treated as fully sanitised. This is a known, stated limitation, not a
  silent pass.
- Raising either cap, or changing the ordering key, is a test change first.
- **Reversal:** supersede this record with a new one that states the replacement
  rule; do not edit it.

### Amendment 2026-12-04 — the unstrippable-container bullet above is history

The bullet above states the tree before `49bde82` (OP-169 F1, PR #238). Since
that squash, `decode_image` refuses an allow-listed TIFF, AVIF, HEIC or HEIF as
`unsupported_format` (`src/openpic_worker/media/decode.py:173-174`), before
`enforce_limits`, the strip and the decode, so those bytes never reach the
engine; `strip_exif` (`src/openpic_worker/media/guards.py:200`) covers JPEG and
PNG only. `sniff_magic` (`guards.py:144`) still allow-lists all seven containers,
so the refusal is a code-level answer, not a narrowed allow-list.

Two facts from that commit stay true as history. An allow-listed WebP was still
uncovered: it was decoded with its Exif intact and handed to the engine, a leak
pinned as TEST `t_95fdf65b` → GREEN `t_7075446b`. The TIFF and AVIF arm of the
refusal was **transient**: decision card `t_bfb598e5` chose byte-level strips for
WebP, TIFF and AVIF, so only HEIC/HEIF keep the refusal — the outcome `ADR-0016`
D6 already records. That posture is recorded as `ADR-0020 (t_0cfefc90)`, whose
number named a reservation and not a file when this amendment was written.

This amendment records the landed fact only. It decides no format-support
posture and pre-empts no record: D1–D9 above stand unchanged.

## Alternatives

### Read the ordering from the detector's own output

- **What it was:** number the faces in the order the engine answered, so no sort
  exists.
- **Rejected because:** the detector's order is not part of any contract this
  worker owns, so `{imageId, faceIndex}` would move between runs and the
  idempotent upsert would duplicate.

### Store the vector as `Array<double>` and let the server convert it

- **What it was:** write the Python floats and rely on the index or the server to
  convert.
- **Rejected because:** §17.3 fixes BinData subtype 9 as the stored form, the
  array form is roughly three times larger, and the worker is the only producer
  of `imageFaces` (conventions §1.2) — there is nowhere else for the conversion
  to happen.

### Give the port a batched `embed` method

- **What it was:** add `embed_batch` to `InferencePort` and implement it in both
  adapters.
- **Rejected because:** the port is the swap surface ADR-0017 (`t_d7d61982`) pins
  and the engine card is written against it; changing it would force a test edit
  of the delivered conformance doubles and reopen a decision for no gain. The
  seam the pipeline drives can batch without touching the port.

### Keep the per-face call and narrow U11 to the detection call

- **What it was:** read U11 as "one detect call per image" and accept N embedding
  calls.
- **Rejected because:** it leaves the measured defect the card names in place —
  five faces cost five round trips — and it would make the card's U11 assertion
  untestable as written.

### Put the cap values in the environment

- **What it was:** `MEDIA_MAX_BYTES` and `MEDIA_MAX_PIXELS` in `Settings`.
- **Rejected because:** conventions §7 puts host-known values in the environment
  but §9 makes these bounds a security control; an operator should not be able to
  disable a denial-of-service guard with a config edit. The contract maximum is
  still pinned to §5.1.1 by a spec.

### Re-encode the pixels to drop the metadata

- **What it was:** decode to pixels and encode a fresh container, so no metadata
  can survive any format.
- **Rejected because:** it needs a full decode before the strip, it destroys the
  original digest the report and the storage key are built on, and it would make
  the byte-level guarantees depend on an encoder's defaults. Byte-level stripping
  covers the two containers that carry Exif in practice; the rest is the recorded
  gap above.

### Register `FaceResult` as a boundary contract model

- **What it was:** make it a `ContractModel`, so the fixture registry and the
  wire round-trip spec cover it.
- **Rejected because:** it carries a `bson.Binary`, which has no JSON wire form:
  the round-trip spec would fail for a value that never crosses a JSON boundary.
  It is an internal pipeline value, declared as a frozen `BaseModel` in
  `contracts/faces.py`.
