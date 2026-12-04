# GPU runner provisioning

`gpu.yml` (job `G1 (onnxruntime on CUDA)`) is the only place the real ONNX
engine runs: the merge gate has no CUDA device (conventions §3), so the layer
carries `@pytest.mark.gpu` and runs only on a self-hosted runner through
`workflow_dispatch`. The decision and its alternatives are in ADR-0016.

**Status: idle.** Measured at decision time,
`gh api repos/yahodu/openpic-worker/actions/runners` → `total_count: 0`, so the
workflow has never run. Register a runner and provision it with the four items
below before dispatching it.

## 1. Register the runner

On the GPU host, install a GitHub Actions runner scoped to this repository and
give it exactly the two labels the workflow selects on:

```bash
./config.sh --url https://github.com/yahodu/openpic-worker \
  --token <registration-token> --labels self-hosted,gpu
sudo ./svc.sh install && sudo ./svc.sh start
```

The registration token comes from Settings → Actions → Runners → New
self-hosted runner; it expires, so run `config.sh` in the same session. The
runner executes this repository's code under its own OS account, so it belongs
to the owner, not to a contributor, and it must not be shared with another
repository.

**Never add `GPU / G1 (onnxruntime on CUDA)` to branch protection or to the
required-check fence.** It is dispatch-only: a required check that only a
human can start would hold every pull request open forever, and conventions
§10.1 G3's list is the authority for what may be required.

## 2. Host prerequisites

| Item | Requirement |
| ---- | ----------- |
| GPU + driver | A CUDA device whose driver makes `nvidia-smi` exit 0; the preflight runs `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`. |
| CUDA | 13.x. The 1.32.0 wheel is a CUDA 13.0 build: `onnxruntime/capi/build_and_package_info.py` reports `cuda_version = '13.0'`, and `libonnxruntime_providers_cuda.so` NEEDs `libcudart.so.13`, `libcublas.so.13` and `libcublasLt.so.13`. |
| cuDNN | 9.x. The CUDA provider dlopens cuDNN instead of linking it, and its own version gates name 9.13–9.25, so the wheel runs against the cuDNN 9 series. |

The pair has not been exercised on a GPU host — this repository's host has no
device — so read the wheel's release notes before bumping `onnxruntime-gpu` in
`pyproject.toml`, and move the host with it. The CUDA/cuDNN pair must match the
wheel, not the other way round: a wheel built for one CUDA major cannot load its
CUDA provider on a host with another and serves from the CPU instead, which looks
like a slow worker rather than a broken install.

**The preflight's provider check does not prove the CUDA libraries load.** The
CUDA build advertises `CUDAExecutionProvider` even where its CUDA runtime is
absent: on this CPU-only host the GPU image reports
`['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`
while `ldd libonnxruntime_providers_cuda.so` reports `libcudart.so.13 => not
found`. A host with the wrong CUDA or cuDNN major therefore passes the preflight
and falls back to CPU at session creation, with one warning in the log. Read the
first dispatch's log for that warning — it is the only real check this lane has
until the engine asserts its session's providers.

Python needs no provisioning: `astral-sh/setup-uv` installs 3.12 and `uv sync`
builds the environment.

## 3. Warm the model cache

The workflow reads the mount from the `MODEL_CACHE_DIR` repository variable and
falls back to `/var/lib/openpic/model-cache`, the compose default. There is no
downloader on a GPU runner: `tests/gpu`'s `_ColdCacheDownloader` refuses every
fetch, so a cold cache fails the job instead of reaching the network.

The cache holds one file per model key, and the file **name is the key**
(`inference/model_cache.py`). G1 resolves the fixture registry rows, so the four
fixture keys must be present verbatim:

```
spec_scrfd_detection
spec_landmark_2d
spec_attribute_net
spec_arcface_recognition
```

Populate them from the antelopev2 pack's four ONNX artifacts (detection,
`landmark2d`, attribute, recognition), renamed to the keys above:

```bash
install -d -m 0755 /var/lib/openpic/model-cache
install -m 0644 <detection>.onnx  /var/lib/openpic/model-cache/spec_scrfd_detection
install -m 0644 <landmark2d>.onnx /var/lib/openpic/model-cache/spec_landmark_2d
install -m 0644 <attribute>.onnx  /var/lib/openpic/model-cache/spec_attribute_net
install -m 0644 <recognition>.onnx /var/lib/openpic/model-cache/spec_arcface_recognition
```

The keys are the *fixture* sentinels, not production keys: the layer measures
the engine against the same model set the fake engine is held to. The
production `faceModels` rows carry their own `modelKey`s and reach the worker
through the configuration channel (schema §17.2), not through this file.

The preflight names the first absent item, so a cache that lost one file fails
with that key in the log rather than as a confusing load error later.

## 4. Supply the fixture photo

G1 reads `tests/gpu/assets/face.jpg`: one consenting adult face, no EXIF, taken
for this purpose. It is **not in git** — a face photo needs a consent and a
licence that a repository cannot record, and an agent cannot supply one. The
operator copies it in on the runner and records its digest with the
provisioning ticket:

```bash
install -d -m 0755 tests/gpu/assets
install -m 0644 <the-consented-photo>.jpg tests/gpu/assets/face.jpg
sha256sum tests/gpu/assets/face.jpg   # record this line with the ticket
```

The digest is the record of which photo the lane measured; a replacement photo
is a new digest, announced in the same ticket. Nothing in this repository pins
it, because the file it would pin is not distributed here.

## 5. Run it

```bash
gh workflow run gpu.yml --ref main
gh run watch "$(gh run list --workflow gpu.yml --limit 1 --json databaseId -q '.[0].databaseId')"
```

Dispatch `--ref main` and nothing else: `workflow_dispatch` executes the
workflow file from the ref it is given, so another ref would hand the GPU host
an unmerged branch's code on a runner that belongs to the owner.

The run is green only when the preflight passes, `pytest -m gpu` runs, and the
junit assertion reports `tests=8 skipped=0`: the seven
`InferencePortConformance` cases plus
`test_g1_a_cuda_engine_embeds_a_face_as_a_normalised_float32_vector`. A nonzero
skip count fails the job, so an unprovisioned runner can never report an
all-skipped green.

## 6. Rules that keep the lane honest

- **Never call `uv run` after the sync.** Without `--extra inference-gpu` it
  re-syncs the environment and uninstalls the CUDA wheel; every later command
  uses `.venv/bin/python`. The workflow already does.
- **Never `uv sync --all-extras`.** It installs `onnxruntime` beside
  `onnxruntime-gpu`, which both provide the same module (ADR-0016).
- **Never make the preflight skip.** A lane that reports green while it skipped
  is worse than a lane that reports red.
- **Never put the job on `pull_request`.** An arbitrary pull request would get
  the GPU host.
