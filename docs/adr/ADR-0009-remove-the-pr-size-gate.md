# ADR-0009 — The PR size gate is removed from `pr-checks.yml`

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-01 |
| Ticket | none — owner instruction on 2026-12-01 |
| Deciders | repository owner (`getwithashish`) |
| Supersedes | — |

## Context

`pr-checks.yml` carried a `pr-size` job that failed any pull request adding more
than 1000 lines and warned above 400, with a `large-pr` label as the only way
past the failure (`.github/workflows/pr-checks.yml:94` at `132f541`). The job was
one of the fifteen names conventions §10.1 G3 required on every PR head, and one
of the fifteen `.github/CI-CD.md` recommended as required status checks.

The gate was inherited from this repo's port of the web app's check set, where
its hard limit is already commented out
(`.github/CI-CD.md` *Deliberate omissions*). It judged a proxy for reviewability
— raw added lines — which this repository's own history contradicts:
`tests/unit/test_repo_standards.py` is a single guard module that grows by
hundreds of lines per card, so a legitimate spec PR crosses 400 lines routinely
and its author reaches for `large-pr` to unblock the merge. A gate whose
documented answer is "add the label" is a click, not a control.

The owner's instruction on 2026-12-01: remove the PR size checking from the
PR-checks workflow. That is a rule removal, so it is recorded here rather than
done silently, and every document that named the check moves in the same pull
request.

## Decision

The repository has no PR size check. `pr-checks.yml` keeps four jobs — `Branch
name`, `PR title (conventional commits)`, `Lockfile consistency`, `Env var
documentation` — and no job reads a diff line count, a `large-pr` label or a
size threshold. `PR Checks / PR size` is removed from the conventions §10.1 G3
gating-name set and from `.github/CI-CD.md`'s recommended required-check list, so
the two lists still name the same fourteen checks and §10.1 G2's superseded-run
example names `Lockfile consistency` alone.

PR size is a review conversation. The reviewer may still ask for a split, but the
request is a comment on the pull request, not a red check.

## Consequences

- A large pull request can merge without a label. The reviewer's judgement is the
  only size control, so review load is now an explicit human cost instead of a
  YAML cost.
- Fourteen gating names remain, not fifteen. Every guard that compares the G3
  set with `.github/CI-CD.md`'s fence, and every guard that resolves a gating
  name to a real workflow job, stays satisfied because both sides move together.
- Reversing this decision means restoring the job, restoring the name in both
  lists, and superseding this record. Nothing outside the repository blocks it:
  the `main` ruleset requires a PR, one approval and linear history, and no
  required status checks are configured yet — if they are added later,
  `PR Checks / PR size` must not be in that list, because no job produces it and
  the merge would wait on a check that never reports.
- The `large-pr` label keeps no special meaning in this repository. It is an
  ordinary label; a workflow that later reads it would be reintroducing the gate
  this record removes.
- What becomes harder: a 5000-line pull request is now bounded by nothing but
  reviewer attention. That is the accepted cost, and it is the reason the
  omission is written down in `.github/CI-CD.md` rather than left implicit.

## Alternatives

### Keep the gate, raise the threshold

- **What it was:** keep `pr-size` and lift the failure limit above the size of a
  routine `test_repo_standards.py` card (for example 2000 lines).
- **Rejected because:** it keeps a second, numeric definition of "reviewable"
  that drifts from the real one. The owner asked for the check to go, and a
  higher number still fails the same legitimate spec PR at a later line count.

### Keep the job as a warning only

- **What it was:** delete the `exit 1` branch and keep the `::warning::` above
  400 lines.
- **Rejected because:** a warning-only job still publishes a check-run named
  `PR Checks / PR size`, so it stays a G3 gating name and §10.1 would keep
  requiring a check whose verdict nobody acts on. A non-blocking variant al
  contradicts §10.1's rule that a gating name is never merely advisory; the
  repository already models that distinction with
  `Dependency audit (dev toolchain, non-blocking)`, which is deliberately not
  gating.

### Port the web app's commented-out 500-line limit instead

- **What it was:** adopt the web app's number and leave it commented out, so the
  policy lives in YAML as a comment.
- **Rejected because:** a commented-out gate is dead configuration that reads as
  policy. Removing the job and recording the decision here leaves one statement
  of the outcome instead of two that disagree.
