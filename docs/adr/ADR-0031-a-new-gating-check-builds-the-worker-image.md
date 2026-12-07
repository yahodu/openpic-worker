# ADR-0031 — A new gating check builds the worker image

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-07 |
| Ticket | `t_c1731343` |
| Deciders | openpic-orchestrator (shape (a), ruling on `t_c0afb3a0`) |
| Supersedes | — |

## Context

No check that gated a pull request built the image this repository ships.
`CI / Integration (compose stack)` starts the four backing services only
(`.github/workflows/ci.yml:225`), and the one image build is `build-image` in
`.github/workflows/cd.yml` on `push` to `main` — after the merge. Measured on
dependabot PR #229 (`python:3.12-slim` → `python:3.15-slim` against
`requires-python = ">=3.12,<3.13"`): the image could not build while every gating
name on that head reported SUCCESS, and the PR was closed by hand.

`tests/unit/test_image_build_gate.py` pins the property hermetically — a
`pull_request` workflow runs `docker build` of `./Dockerfile` from the
repository root and does not push — and
`tests/integration/test_worker_image_build.py` proves the real build and that
`python -c "import onnxruntime"` works inside it. A pin over workflow text cannot
know the check-run name, and §10.1 G3 is the list the merge gate evaluates, so
naming the check is this record's job. `Consumes: 0031` was allocated for it.

## Decision

1. `.github/workflows/ci.yml` gains the job `image-build` with
   `name: Image build (worker)`, so the check-run is
   `CI / Image build (worker)`. It follows the house style: `needs: project`,
   `if: needs.project.outputs.python == 'true'`, `runs-on: ubuntu-latest`,
   `timeout-minutes: 10`.
2. The job's one step is
   `docker build --build-arg INFERENCE_RUNTIME=cpu --tag openpic-worker:gate .` —
   a `run:` command against the repository-root `Dockerfile`, CPU extra
   (ADR-0016). It never pushes: publishing is `build-image` in `cd.yml`, the only
   job holding a registry credential.
3. `CI / Image build (worker)` is registered, with that one spelling, in
   `docs/CONVENTIONS.md` §10.1 G3 and in the recommended required-check list in
   `.github/CI-CD.md`. It joins the bootstrap carve-out, because it hangs off the
   same `project` detector and reports SKIPPED without a Python project.
4. The GPU build (`INFERENCE_RUNTIME=gpu`) stays CD-only.

## Consequences

- A base image outside `requires-python`, a lockfile that no longer resolves, or a
  broken `Dockerfile` reddens the pull-request head instead of the merge — the
  PR #229 shape becomes a failing check rather than a CD discovery.
- Cost: one extra job on every pull-request run. A cold (`--no-cache`) build
  measured 16 s on the development host and 27.7 s in the pin run's
  CI-class measurement, with both base images and two `uv sync` resolutions; a
  GitHub-hosted runner keeps no image cache between runs, so every run pays that
  build, and the 10-minute timeout leaves ample headroom for a slower mirror.
- The gate builds but does not run the image, so `import onnxruntime` inside the
  container stays the integration pin's job, not this gate's.
- The build step is a `run:` command rather than `docker/build-push-action`,
  because the pin reads command text and that action's export paths include
  pushing. A future reader must not "modernise" it to the action.
- Reversal costs the pin too: deleting the job reddens
  `tests/unit/test_image_build_gate.py`, so this decision can only be undone by
  taking that pin with it.
- `.github/CI-CD.md` already says required checks are added by hand; when the
  owner turns them on, this name goes on that list like the rest.

## Alternatives

### (a) Widen `CI / Integration (compose stack)`

- **What it was:** add the build as a step of the existing integration job.
- **Rejected because:** that name is a G3 gating name whose scope is the backing
  services, so a build failure would surface under a check about compose services
  and change a gating name's scope — exactly the ambiguity a named check exists
  to remove.

### (b) Fold the build into `CI / Tests`

- **What it was:** run `docker build` inside the tests job.
- **Rejected because:** a check named `Tests` would hide a build, and the tests
  job would gain a Docker dependency inside its existing 20-minute budget.

### (c) `docker/build-push-action` in the new job

- **What it was:** reuse the CD action shape for the build.
- **Rejected because:** the pin reads `run:` text, and the action's output paths
  include registry exports where a plain `docker build` has no way to publish.
