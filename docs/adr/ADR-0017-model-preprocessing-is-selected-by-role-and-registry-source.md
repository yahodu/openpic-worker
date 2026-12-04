# ADR-0017 — Model preprocessing is selected by role and registry source

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-168 |
| Deciders | openpic-worker-coder (implementer), OP-168 provisioning decision (card t_5abfe3e0) |
| Supersedes | — |

## Context

ADR-0015 pins the engine's lifecycle and its port surface (`load`, `detect`,
`embed`, `close`) but not the step before it: how one image becomes one tensor.
The four roles have four different input contracts — a detector takes a
letterboxed whole image at its own resolution with its own mean and standard
deviation, while the landmark, attribute and recognition models each take a crop
normalised for that model. A wrong mean, a wrong input side or a missing crop
margin does not raise: it silently degrades every embedding, which is the worst
defect this worker can ship because the pipeline stays green and the matches get
worse.

The selector exists in the registry already. Schema §17.2 carries
`source: { repo, revision }` on every `faceModels` row
(`docs/Notification and Database Design.md` §17.2, e.g.
`{ repo: "hf://openpic/antelopev2", revision: "a91f2c" }`), and the read model
drops it today: `FaceModelDoc` (`src/openpic_worker/contracts/work_items.py:503`)
carries the key, role, space, paths, dimensions, similarity, thresholds and
status but no `source`, so the resolved `ModelSet`
(`src/openpic_worker/inference/registry.py:55`) cannot tell the adapter which
preprocessing a row's artifacts need.

Three candidate selectors were measured against the shipped data and lost:

- **A model-key prefix** fails on the key shapes the contract actually uses.
  Production keys are space-level (`insightface-antelopev2-2026-03`) and the
  fixture keys are deliberate sentinels (`spec_scrfd_detection`), so a prefix
  match either misses or forces the adapter to spell a vendor string in source.
- **The ONNX file's own metadata** has no field guaranteed on all four
  artifacts, and it cannot be checked offline at review time, so it would move
  the decision out of the repository.
- **One global profile** is arithmetically impossible: the four roles have four
  different input resolutions and normalisations.

The port's own surface is fixed by ADR-0015 and by the delivered conformance
suite (seven `InferencePortConformance` specs, plus G1), so this record must not
change it.

## Decision

1. `FaceModelDoc` gains an optional `source` read field — `repo: str`,
   `revision: str | None = None` — and the resolved `ModelSet` carries each
   role's source as one `sources: Mapping[FaceModelRole, ModelSource | None]`.
   `resolve_model_set` copies it and stays a pure function of the two registry
   documents.
2. The adapter selects a preprocessing profile by **`(role, source.repo)`**. A
   missing source, an unknown source, or no profile for the pair raises
   `ModelLoadFailed` naming the role and the source, **before any session is
   created**. There is no guessed default: a profile is opted into by data.
3. `revision` is provenance only. It is copied onto the model set and carried
   into logs; it never selects a profile and is never parsed for a version.
4. There are four profiles, one per shipped role (detection, `landmark2d`,
   attribute, recognition). Every numeric constant — mean, standard deviation,
   input height and width, crop margin — carries a citation to the pack's
   documented preprocessing **in the profile module**. A guessed constant is a
   review defect, not a shortcut.
5. Geometry: decode each image once with Pillow, apply EXIF orientation, and
   produce RGB float32 NCHW, batch-first. Detection is letterboxed with the
   scale and pad recorded and the inverse applied to every returned box, so a
   returned box is in source-image pixels within 1 px. Scores are in `[0, 1]`
   after decode and NMS.
6. `load` creates one session per role; a request makes one `session.run` per
   role per image — detection one call per image, crops one call carrying every
   face. The single-thread executor is created with the engine (ADR-0015), never
   per item.
7. Session options: `ORT_SEQUENTIAL`, `intra_op_num_threads=1`,
   `inter_op_num_threads=1`; providers `["CUDAExecutionProvider",
   "CPUExecutionProvider"]` on cuda and `["CPUExecutionProvider"]` on cpu. The
   same bytes with the same model set produce identical tensors.
8. The adapter imports `onnxruntime` **lazily inside `load`**. The engine
   factory imports the adapter module unconditionally, so a module-scope vendor
   import would break every host that did not install the extra (ADR-0016).

The port surface is unchanged: `detect` and `embed` stay as ADR-0015 pins them.
A batched port (`embed_many`) is OP-169's decision (its U11 pins one embed call
per image) and is not settled here.

## Consequences

- **A model pack is swappable as data only when it can name its preprocessing.**
  A promoted `faceModels` row without a `source`, or with one no profile knows,
  fails `load` loudly, naming role and repo. That is the intended price of never
  guessing a mean: a promotion that needs a new profile is a code change, and
  the refusal is what makes that visible.
- **The read model grows one optional field** and the resolver copies it, so
  nothing that already reads `FaceModelDoc` changes behaviour; a v1 document
  without `source` still validates and then fails at `load` rather than at read
  time.
- **Every number in a profile is reviewable** against the pack's documentation,
  which is the only defence against a silent accuracy regression.
- **The adapter is tied to the four shipped artifacts.** A fifth artifact needs
  a profile before it can load; that is a deliberate coupling, recorded here so
  nobody "cleans it up" into a fallback.
- **One run per role per image bounds latency and VRAM**, and the executor stays
  single-threaded, so a new spec can count the runs rather than benchmark them.
- **Determinism is measurable**: same bytes plus the same set → identical
  tensors, so a tolerance in a spec is a defect rather than a knob.
- **Until the fixture model set carries a `source`, G1 cannot load.** That is
  fail-closed by design; extending the fixture is the engine RED's, not this
  record's.
- **Reversal** is a superseding record plus a profile change. Deleting the
  refusal to make a promotion load is the change this record exists to prevent,
  so reversal means deleting the refusal's test as well.

### Amendment 2026-12-04 — the citation covers the crop scale, not the vendor's alignment

Decision 4 requires a citation for every numeric constant, and the crop profiles
cite `landmark.py`, `attribute.py` and `arcface_onnx.py` for
`_scale = input_size / (max(w, h) * 1.5)`. In those modules `_scale` is an
argument to `face_align.transform(img, landmark, image_size, _scale)`: a
similarity transform driven by the detector's five keypoints, which also
rotates the crop.

The adapter delivered with this record (`adapters/inference/preprocess.py`)
grows the detected rectangle by the same 1.5 margin and resizes the square
crop. It does not align or rotate, because `FaceDetection` carries only the
rectangle and `decode_detections` discards the detector's keypoint group. The
citation therefore covers the scale alone, and the docstring that compares the
crop path to `face_align.transform` overstates what the code does.

Consequences while this holds: a vector from this adapter is not byte-identical
to the vendor reference, and an off-axis face is normalised from an unaligned
crop. G1 — the real-artifact measurement — is the check that settles whether
that divergence changes a match, and G1 has not run. Until it does, no reader
should assume the vendor transform is implemented. Adding it is a contract
change (keypoints on `FaceDetection`, a decode that keeps them) and needs its
own record, not a local edit inside this one.

## Alternatives

### Select the profile by model-key prefix

- **What it was:** read `modelKey`, take the first hyphen-separated token, and
  look up a profile for that vendor name.
- **Rejected because:** the contract's keys are space-level
  (`insightface-antelopev2-2026-03`) and the fixture keys are sentinels
  (`spec_scrfd_detection`), so the prefix is either ambiguous or a vendor string
  re-encoded in source; both make a swap a code change disguised as a data
  change.

### Read the preprocessing from the ONNX file's metadata

- **What it was:** store mean, std and input side in the artifact's own
  metadata and read them at `load`.
- **Rejected because:** no metadata field is guaranteed across the four
  artifacts, the value cannot be verified offline at review time, and a broken
  artifact would then define the preprocessing instead of the repository.

### One global preprocessing profile

- **What it was:** one mean, one standard deviation and one input side for all
  four roles.
- **Rejected because:** the detection model takes a letterboxed whole image and
  the other three take normalised crops at different resolutions, so a single
  profile is arithmetically wrong for at least three roles.

### A guessed default when `source` is missing

- **What it was:** fall back to the pack's "usual" preprocessing so an
  under-specified registry row still loads.
- **Rejected because:** the failure mode is an embedding that is plausible but
  wrong — the pipeline stays green and matches silently degrade. A refusal that
  names the role and the repo is the only honest behaviour.

### Use the vendor package's preprocessing (torch / `insightface`)

- **What it was:** let `insightface` build the tensors the way its model zoo
  expects.
- **Rejected because:** it drags `torch` and its CUDA stack into the image, which
  ADR-0016 rejected; the port is ONNX, so the preprocessing belongs beside the
  ONNX adapter.
