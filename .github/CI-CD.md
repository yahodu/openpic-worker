# CI/CD

Seven workflows, one job each per concern. Everything is triggered by the
branch model this repo runs on: `main` is the only long-lived branch, work
lands there through a PR, and `main` is what deploys.

| Workflow | Trigger | Blocks merge | Purpose |
| -------- | ------- | ------------ | ------- |
| `ci.yml` | PR, push to `main` | yes | lint, format, types, tests, the merge result, integration and e2e against the compose stack, the image build, runtime dependency audit, secret scan |
| `pr-checks.yml` | PR | yes | branch name, conventional PR title, lockfile consistency, env docs |
| `codeql.yml` | PR, push to `main`, weekly | yes (Security tab) | static analysis of the Python surface |
| `security.yml` | PR, push to `main`, weekly, branch-protection changes | yes (dependency review) | dependency review on PRs, OpenSSF Scorecard |
| `cd.yml` | push to `main`, manual | — | image build/scan/attest, Modal deploy, smoke test |
| `pr-closure-notifier.yml` | PR closed | — | Discord embed on merge, or on a close without merging |
| `gpu.yml` | manual | no | G1: the real ONNX engine on a CUDA device, on a self-hosted GPU runner |

## Current state: the gates are live

The Python surface is on the trunk — `pyproject.toml`, `uv.lock`, `src/`,
`tests/` and the `Dockerfile` are all present — so `Detect project layout`
emits `python=true` and the Python jobs run instead of skipping. They are the
merge gate, not a preview of one: `CI / Lint & format`, `CI / Type check`,
`CI / Tests`, `CI / Merge result (merge ref)`, `CI / Integration (compose stack)`,
`CI / E2E (compose stack)`, `CI / Image build (worker)`,
`CI / Dependency audit (runtime)` and `CI / Secret scan (gitleaks)` are
among the names §10.1 G3 requires on a PR head, and the table above records
`ci.yml` as blocking.

`Merge result (merge ref)` checks out `refs/pull/<n>/merge` and re-runs ruff,
format, ty, and the default test selection on the tree a squash produces. GitHub
starts no PR run when `main` moves, so the check alone cannot see a merge ref
built against an older base — §10.1 G1's up-to-date rider (merge `origin/main`
in, push, re-evaluate) is what forces the fresh run. The repository-level
equivalent, "Require branches to be up to date before merging" on the `main`
ruleset, binds only merges that do not bypass the ruleset — every board merge is
`gh pr merge --admin` — and the owner declined it on 2026-12-07 (owner card
`t_b1370abb`, plan cannot enforce rule sets), so no owner action is pending and
the G1 rider above stays the sole enforcement for board merges.

`Detect project layout` stays. It is the switch the Python jobs hang off —
its `python` output gates `lint`, `typecheck`, `test`, `merge-result`,
`integration`, `image-build`, `e2e`, `audit` and `audit-dev` in `ci.yml`, `verify` in `cd.yml`, and
`analyze` in `codeql.yml` — and §10.1 G3's bootstrap carve-out keys off the same output:
while it reports no Python project, those names are *not applicable* under G2
and G3 rather than passing. Removing it would take the carve-out with it, so
it is load-bearing, not dead weight.

`pr-checks.yml`, `security.yml` and the secret scan are live **now** — they
apply to docs, workflows and config as well as to Python. `secret-scan` sits
outside the `project` gate, so it reports on every PR whether or not the layout
probe finds a Python project.

## Toolchain assumptions

- **uv** for dependency resolution (`uv.lock`, `uv sync --frozen`). CI never
  re-locks; a stale lockfile is a failed build, which is the point.
- **ruff** for lint *and* format. One tool, one config block, no Black/isort
  stack.
- **ty** for types, in strict mode (conventions §8).
- **pytest** with coverage; the threshold lives in `[tool.coverage.report].
  fail_under`, so the policy is next to the code rather than in YAML.
- **pip-audit** for advisories, split into a blocking runtime audit and a
  non-blocking dev-toolchain audit.
- **gitleaks**, two arms against one pinned engine, `GITLEAKS_VERSION` `8.30.1`,
  both fed by a `fetch-depth: 0` checkout (the action downloads the binary
  itself, so pinning only the action SHA would leave the scanner floating; the
  CLI arm fetches the same release and verifies its sha256 first):
  - the licensed **`gitleaks-action`** runs whenever `GITLEAKS_LICENSE` is
    present — the free licence for an organisation-owned repository is
    provisioned as the repository secret `GITLEAKS_LICENSE` — and annotates the
    offending line in the PR, writes a job summary and emits a SARIF artifact;
  - the licence-free **CLI arm** (`gitleaks git . --redact`) runs when the
    licence is absent — every `dependabot[bot]`-triggered run, because
    repository secrets are not delivered to them — and scans every commit
    reachable from `HEAD`. It is log-only, which is the accepted cost of
    scanning a bot head at all.

  §10.1 G2 is unchanged: `Secret scan (gitleaks)` is still published
  unconditionally and a real leak is still a fatal `FAILURE`; §9's "`gitleaks`
  scans every PR" is unchanged too.

  Both arms read one repository configuration, `.gitleaks.toml`, through the
  `GITLEAKS_CONFIG` job environment value — that is the action's v3 input and
  the CLI's own variable, so neither arm can scan with a different ruleset. The
  file extends the default ruleset rather than replacing it. Its only exclusion
  allows the fixture module that assembles its planted values from two quoted
  halves; it names no source directory, which
  `tests/unit/test_no_committed_secrets.py` enforces.

## Settings that live outside the repo

- **`DISCORD_WEBHOOK_URL` is a repository secret**, and
  `pr-closure-notifier.yml` posts one embed to it on every PR close. With it
  unset the step emits a `::notice::` naming the missing secret and exits 0, so
  the close run stays green and the channel simply goes quiet.
- **CodeQL default setup is disabled** on this repository. It was enabled
  before these workflows existed, ran a second, untunable analysis, and
  failed on the empty tree. `codeql.yml` replaces it and is reviewable like
  anything else. Re-enable default setup only if you delete `codeql.yml`;
  running both duplicates every alert.
- **Dependabot security updates** are enabled; `dependabot.yml` adds the
  version-update PRs on top. All three update ecosystems are active — `uv`
  (root `uv.lock`), `docker` (root `Dockerfile`) and `github-actions` —
  because each names a manifest that exists, so the "no files found"
  *scheduled error* cannot fire.


## GitHub-hosted runners have no GPU

Every job here runs on `ubuntu-latest`, which has no CUDA device. Consequences
worth designing around:

- Unit tests must exercise the device layer through a fake/mock backend. A test
  that needs `torch.cuda.is_available()` to be true belongs nowhere in this
  pipeline.
- Container builds are CPU-only. A CUDA *base image* is fine; running a kernel
  in CI is not.
- Real GPU validation happens after deploy (the smoke test) or in `gpu.yml`, the
  manual lane that runs on a self-hosted runner. `gpu.yml` is `workflow_dispatch`
  only — never put it on `pull_request`, or an arbitrary PR gets a GPU. It is
  not a required check and must never be added to branch protection.

### GPU validation (manual)

`gpu.yml` is the only real-engine measurement: it syncs the `inference-gpu`
extra, checks the runner's CUDA driver, fixture image and warm model cache in a
preflight that **fails** rather than skips, runs `pytest -m gpu`, and then
asserts the run carried all eight cases with zero skips. It stays idle until an
operator registers a `[self-hosted, gpu]` runner and provisions it — measured at
decision time: `gh api repos/yahodu/openpic-worker/actions/runners` →
`total_count: 0`. Run it with `gh workflow run gpu.yml`; provisioning steps,
the required CUDA/cuDNN pairing and the cache keys are in
[`docs/GPU Runner Provisioning.md`](../docs/GPU%20Runner%20Provisioning.md).

## What deploying requires

### Environments

Create `production` (Settings → Environments) and make it worth the name:

- **Required reviewers** — this is the control that stops `main` from rolling
  straight to live.
- **Deployment branches: `main` only.**
- Environment secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.

### Repository variables

| Variable | Required | Purpose |
| -------- | -------- | ------- |
| `DEPLOY_ENABLED` | yes, to deploy | `true` arms the deploy job. Anything else and CD builds and scans but ships nothing — deliberate, so a fresh repo cannot deploy by accident. |
| `MODAL_ENTRYPOINT` | no | Modal app file, default `app.py`. |
| `MODAL_ENVIRONMENT` | no | Modal environment name; unset means Modal's default. |
| `MODAL_CLI_VERSION` | recommended | Pins the Modal CLI. It runs with production credentials, so pin it. |
| `WORKER_HEALTH_URL` | recommended | Post-deploy smoke test target. Without it, the smoke test skips and nobody pretends otherwise. |

### Branch protection

The existing `main` ruleset already requires a PR, one approval, linear
history and no force-push. Add required status checks once the workflows have
run at least once:

```
CI / Detect project layout
CI / Lint & format
CI / Type check
CI / Tests
CI / Merge result (merge ref)
CI / Integration (compose stack)
CI / E2E (compose stack)
CI / Image build (worker)
CI / Dependency audit (runtime)
CI / Secret scan (gitleaks)
PR Checks / Branch name
PR Checks / PR title (conventional commits)
PR Checks / Lockfile consistency
PR Checks / Env var documentation
CodeQL / Analyze (python)
CodeQL / Detect project layout
Security / Dependency review
```

Do not add `Scorecard` — it runs on `main`, not on PRs, so requiring it would
block every PR.

## Deliberate omissions from the web app repo

Ported in spirit, not by copy: the web app's `ci_evidence_guard.yml` exists
because a *conflicting* PR gets no `pull_request` run at all, leaving a fake
green rollup. That matters only when required status checks exist; this repo
has none yet, so the guard would be ceremony. Reconsider it at the same time
you turn on required checks.

Not ported at all, and why:

- **The web app's remaining notification workflows**
  (`pr_related_notification_scheduler`, `production_deployment_monitor`,
  `production_deployment_failed_notification_scheduler`) — the two deployment
  monitors track Vercel, and there is no Vercel here. The PR status digest
  needs an external scheduler to dispatch its `pr-status-check` event, and the
  web app's own scheduler stopped on 2026-10-01, so there is nothing in use to
  port. Its `pr_closure_notifier` *is* ported, as
  `pr-closure-notifier.yml` — see the workflow table above.
- **`version_bump.yml`** (semantic-release) — the web app ships a library-ish
  artifact where versions matter to consumers. A worker is deployed, not
  depended on; the image is tagged by commit SHA, which is a precise enough
  identity and needs no bot commit on a branch-protected `main`. If you later
  want released versions and a changelog, `python-semantic-release` is the
  Python-shaped equivalent.
- **`new_branch_flow.yml`** (auto-draft PR on branch create) — convenient, but
  it makes a PR the side effect of `git push` and creates noise for branches
  that never become PRs. `gh pr create` is one command.
- **Any PR size gate** — the web app has its 500-line limit commented out, and
  this repo's own warn-at-400/block-at-1000 gate with a `large-pr` waiver was
  removed on the owner's instruction (ADR-0009). Size is judged in review, not
  by a check whose only escape is a label.

## Why actions are pinned to SHAs

A tag like `@v4` is movable: whoever controls the action's repository can point
it at new code, and that code runs with this repo's token and, in the deploy
job, production credentials. Pinning to a 40-character commit SHA is the only
version of "use v4" that cannot change underneath you. Dependabot updates the
pins weekly and writes the new SHA in the PR, so this costs nothing to
maintain.
