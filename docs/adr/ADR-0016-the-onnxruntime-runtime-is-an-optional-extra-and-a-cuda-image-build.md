# ADR-0016 — The onnxruntime runtime is an optional extra and a CUDA image build

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-168 |
| Deciders | openpic-worker-coder (implementer), OP-168 provisioning decision (card t_5abfe3e0) |
| Supersedes | — |

## Context

The worker's face engine is ONNX. At the base commit `61e45f0` the tree declared
no vendor runtime and no image decoder: `pyproject.toml` carried `httpx`,
`pydantic` and `pymongo` only, and `uv.lock` held no `numpy`, `Pillow` or
`onnxruntime` entry. `src/openpic_worker/adapters/inference/onnx.py` refused
every load with `ModelLoadFailed`, `tests/gpu/test_inference_onnx.py` skipped at
`_cuda_providers()`, and `.github/workflows/` held no GPU workflow even though
`.github/CI-CD.md` already described the manual `runs-on: [self-hosted, gpu]`
shape. No self-hosted runner is registered — `gh api
repos/yahodu/openpic-worker/actions/runners` → `total_count: 0` — and no
`ModelDownloader` adapter exists in `src/`, so the runner's cache must be warm.

Two facts make this a decision rather than an obvious dependency add:

- `onnxruntime` and `onnxruntime-gpu` are two distributions that install the
  **same** import name (`onnxruntime`). They cannot coexist in one environment,
  and they differ by host: the CPU wheel offers `CPUExecutionProvider`, the CUDA
  wheel adds `CUDAExecutionProvider`. A wheel-level pin therefore cannot serve
  both a laptop and a GPU image, and `uv sync --all-extras` breaks the
  environment by installing both.
- The two consumers are different hosts. The merge gate must stay vendor-free
  (conventions §3: no GPU in CI; §9: `uv sync --frozen` from the committed lock),
  while the deployed image serves one process per GPU and needs the CUDA wheel.

The adapter also decodes: it reads bytes with Pillow and prepares tensors with
numpy, so those two are needed on **every** host that imports it, whatever
runtime is installed.

Measured at decision time with the host's uv 0.12.23: both extras resolve to
`onnxruntime` 1.32.0 and `onnxruntime-gpu` 1.32.0, with `numpy` 2.5.5 and
`pillow` 13.0.0. `uv lock` pins the union of the extras, so `pip-audit` and
Dependabot see both wheels, and the default `uv sync --frozen` installs neither.

The decoder is narrower than the upload contract. `docs/API Contract.md` §5.1.1
allow-lists `image/heic` and `image/heif`, but Pillow 13.0.0's
`Image.registered_extensions()` maps `.png .jpg .jpeg .webp .tiff .avif` and
returns `None` for `.heic` and `.heif` (measured 2026-12-04). With Pillow as the
only decoder, a contract-legal HEIC upload cannot be read.

## Decision

1. `numpy>=2.5` and `pillow>=13` are **runtime dependencies** in
   `[project].dependencies`. They are model-agnostic CPU wheels, the adapter
   imports them on every host, and OP-172's thumbnail lane reuses Pillow for
   EXIF handling and WebP output.
2. The ONNX runtime is **two mutually exclusive optional extras**:
   `inference = ["onnxruntime>=1.32,<1.33"]` and
   `inference-gpu = ["onnxruntime-gpu>=1.32,<1.33"]`. A host installs exactly
   one. **`uv sync --all-extras` is forbidden everywhere** — workflow, image and
   docs — because it installs both distributions under one module name.
3. The image picks its extra at build time: `ARG INFERENCE_RUNTIME=cpu`, then
   `cpu` → `uv sync --frozen --no-dev --extra inference`, `gpu` →
   `uv sync --frozen --no-dev --extra inference-gpu`, any other value → exit 2
   with a message naming the argument. `.github/workflows/cd.yml` passes
   `INFERENCE_RUNTIME=gpu`, so the published image carries the CUDA wheel; the
   default keeps a local or compose build small. The digest-pinned base, the
   non-root `USER`, the `ENTRYPOINT` and the first `--no-install-project` sync
   are unchanged.
4. `.github/dependabot.yml` ignores `onnxruntime-gpu` beside `torch` and
   `nvidia-*`: a CUDA-linked wheel must match the host driver, so its bump is
   deliberate, never grouped.
5. `.github/workflows/gpu.yml` is the one real-engine measurement: `name: GPU`,
   `workflow_dispatch` only, `runs-on: [self-hosted, gpu]`, one job
   `G1 (onnxruntime on CUDA)`. It syncs `--extra inference-gpu`, runs a
   preflight that **fails, never skips** (CUDA provider present, `nvidia-smi`
   exits 0, the fixture photo exists, the four fixture cache keys exist under
   `MODEL_CACHE_DIR`), then `pytest -m gpu`, then asserts the junit carries 8
   tests and 0 skips. After the sync it never calls `uv run`, which would
   re-sync without the extra and remove the CUDA wheel.
6. Pillow is the **only** decoder this record provisions. HEIC/HEIF are
   recognised by a magic-byte sniff and **cannot be decoded**: the live arm is
   that such an upload is reported as an unsupported format, never as corrupt
   bytes, until a HEIF plugin is provisioned. The plugin is a follow-up record,
   not a silent dependency add.
7. `.github/CI-CD.md` records the seventh workflow and points at
   `docs/GPU Runner Provisioning.md`, which carries the runner registration, the
   CUDA/cuDNN pairing, the warm-cache keys, the operator-supplied fixture photo
   and the rule that the job must never be a required check.

This record does **not** create an engine at boot. No caller of `start_engine`
or `build_engine` exists in `src/`; assembling the pipeline is the pipeline
lane's work.

## Consequences

- **The merge gate stays vendor-free.** `uv sync --frozen` installs numpy and
  Pillow only; `import onnxruntime` raises `ModuleNotFoundError` there
  (measured with a probe on the base environment), so CI cannot accidentally
  measure the CUDA path.
- **A CPU-serving host installs the extra** (`uv sync --frozen --extra
  inference`) and gets `CPUExecutionProvider`. Measured: the 1.32.0 CPU wheel
  also advertises an `AzureExecutionProvider` stub, so device selection must
  test **membership** of the CUDA provider, never list equality — a probe
  asserting `providers == ["CPUExecutionProvider"]` fails on this wheel.
- **The published image is built with the GPU extra**, so the deployment
  artifact differs from the build environment in exactly one wheel. A local
  `docker build` and `docker compose` keep the CPU default.
- **`pip-audit` and Dependabot cover both locked wheels**, because both are in
  `uv.lock`; the CUDA wheel's version is pinned by the range and exempt from
  automated bumps.
- **G1 is the only real-engine measurement and is dispatch-only.** It is not in
  conventions §10.1 G3 and must not be added to branch protection: a required
  check that only a human can start would hold every pull request open. A green
  G1 therefore proves the wheel, the driver, the fixture photo and the warm
  cache together; a red one names the item that is missing.
- **The workflow is idle until an operator registers a runner** (`total_count:
  0` at decision time) and supplies two things an agent cannot: a consented
  face photo and roughly a gigabyte of model weights.
- **HEIC/HEIF uploads are refused as unsupported, not as corrupt.** That is a
  deliberate narrowing: it is visible in the error code and in the
  `media.validation_gap` signal rather than being misread as unreadable bytes.
  The cost is that a format the upload contract allows is not processed until a
  HEIF plugin lands.
- **Reversal** is a superseding record plus a lock change: adding the runtime as
  a hard dependency, or changing the decoder, changes what every host installs,
  so it is not a configuration change.

### Amendment 2026-12-04 — the byte cap classifies an over-cap HEIC/HEIF first

D6's in-cap arm stands unchanged: a HEIC/HEIF payload the caps admit is still
reported as `unsupported_format` and logged as one `warn media.validation_gap`
line, never as corrupt bytes, until a HEIF plugin is provisioned. Since ADR-0018
D3/D4 (the later record) the byte cap classifies a payload before any container
question, so a HEIC/HEIF **over** the byte cap answers `corrupt_image` — the cap
breach — and emits no `media.validation_gap` line. The refusal also carries the
container `sniff_magic` identified, so the gap line names it and "not
allow-listed" stays distinguishable from "allow-listed but unstrippable".

D6's sentence is read as scoped to a payload the caps admit. Nothing in D6 is
retracted, and no other decision above changes.

### Correction 2026-12-04 — the container sniff runs first; the byte cap decides inside the allow-list

The Amendment above misstates the mechanism of one clause. `sniff_magic` runs
first in `decode_image` and **is** the container question: a payload whose magic
names no allow-listed container answers `unsupported_format` with `format=None`
whatever its size, because the byte cap is never reached. The byte cap therefore
classifies an **allow-listed** payload **before any parse** of it — not "before
any container question" — and that clause is corrected. The Amendment's
observable claim is unchanged.

Inside the allow-list the byte cap runs before the unstrippable-container
refusal. A HEIC/HEIF payload **over** the cap answers `corrupt_image` — the cap
breach — carries `format=heic`/`heif`, and emits no `media.validation_gap` line.
A HEIC/HEIF payload **within** the caps answers `unsupported_format`, carries the
container the sniff identified, and logs one `warn media.validation_gap` line.

ADR-0018 D3/D4 stand unchanged: "the byte cap **before any parse**" is accurate
as written, because a magic sniff is not a parse.

The guard order measured in `src/openpic_worker/media/decode.py::decode_image`
is `sniff_magic` → `enforce_limits(raw, 0, …)` → `_UNSTRIPPABLE_FORMATS` refusal
→ measure → pixel cap → strip → decode. Four probes ran against the merged tree,
the two unrecognised rows and the over-cap HEIC row with `max_bytes = 1` and the
in-cap HEIC row with a 1024-byte cap, all at `max_pixels = 50_000_000`:

| payload | size | answer | `format` |
| --- | --- | --- | --- |
| unrecognised magic | 4 B | `unsupported_format` — "the payload is not a container the upload allow-list names" | `None` |
| unrecognised magic | 4096 B | `unsupported_format` — the same reason | `None` |
| HEIC | 24 B, over the 1-byte cap | `corrupt_image` — "the payload is 24 bytes, over the 1-byte cap" | `heic` |
| HEIC | 24 B, within the caps | `unsupported_format` — "the container is allow-listed but its metadata cannot be stripped" | `heic` |

Nothing else in this record changes: D6's scoping sentence stands, the status
stays `Accepted`, and no other line above is touched.

## Alternatives

### onnxruntime as a hard dependency

- **What it was:** add `onnxruntime` to `[project].dependencies` and let the GPU
  image install `onnxruntime-gpu` over it.
- **Rejected because:** the two distributions provide the same module, so the
  image would carry the CPU wheel until the GPU wheel replaced it (a layer that
  exists only to be deleted), and every development install and every CI job
  would download a vendor runtime the merge gate must not have.

### One extra plus an image-only, hash-pinned requirements file

- **What it was:** one `inference` extra, and the image installs
  `onnxruntime-gpu` from a separate `requirements-gpu.txt` pinned by hash.
- **Rejected because:** it creates a second pinning mechanism outside
  `uv.lock`, which `pip-audit` and the lockfile-consistency gate do not read,
  and a fourth Dependabot ecosystem; two files would then state one version.

### `opencv-python-headless` as the decoder

- **What it was:** decode with OpenCV, which also does resize and colour
  conversion.
- **Rejected because:** it is roughly ten times the installed size of Pillow and
  a much larger CVE surface for operations Pillow already performs; Pillow
  already owns the EXIF handling and WebP encoding OP-172's thumbnail lane
  needs.

### The `insightface` package

- **What it was:** use the vendor package's preprocessing and detection classes.
- **Rejected because:** the port is an ONNX port (`docs/CONVENTIONS.md` §7,
  ADR-0015) and `insightface` drags `torch` and its CUDA stack into the image —
  the wheel the merge gate must not have, and the driver pairing this record
  keeps controllable.

### Pillow plus a HEIF plugin (`pi-heif` / `pillow-heif`)

- **What it was:** add a HEIF plugin so the contract's `image/heic` /
  `image/heif` uploads decode.
- **Rejected because:** it is a second distribution with its own libheif CVE
  surface and its own wheel matrix, no test demands it yet, and the narrowing is
  recorded above so the gap is visible instead of silent. It is the follow-up
  this record names, not a dependency this PR adds.

### Keep G1 skip-only, with no workflow

- **What it was:** leave `tests/gpu` as it was — a layer that skips everywhere
  and measures nothing.
- **Rejected because:** a lane that cannot run is a claim nobody can verify. The
  preflight and the junit assertion exist so a green G1 means measured, and a
  skip fails the job.

### Commit the fixture photo

- **What it was:** put `tests/gpu/assets/face.jpg` in the repository so the
  layer is reproducible.
- **Rejected because:** a face photo needs a consent and a licence that a
  repository cannot record. The operator supplies it on the runner and records
  its sha256 with the provisioning ticket.

### Run the real engine in `ci.yml`

- **What it was:** drop the `gpu` marker and let the merge gate exercise the
  real engine.
- **Rejected because:** conventions §3 forbids a CUDA requirement on a
  pull-request runner and GitHub-hosted runners have no device; the job would
  either skip (a green that proves nothing) or fail every pull request.
