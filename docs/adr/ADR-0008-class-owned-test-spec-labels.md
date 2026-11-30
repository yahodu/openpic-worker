# ADR-0008 — Test-spec labels are class-owned, and one card writes a guard module at a time

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-11-30 |
| Ticket | OP-153 |
| Deciders | openpic-orchestrator (board decision on t_fa41e789) |
| Supersedes | — |

## Context

`tests/unit/test_repo_standards.py` is the single guard module for the repository
standard: every spec in it reads the artefact it polices instead of importing it.
It was 2319 lines at `537a3c2`, and it is 6620 lines at `20a7044`.

Six pull requests rewrote that one file inside about 85 minutes — `#37`, `#40`,
`#42`, `#44`, `#46`, `#47` (`git log --oneline origin/main --
tests/unit/test_repo_standards.py`). Each appended a `U<n>` bullet to the **same
list in the module docstring**, so every merge conflicted on that one hunk. Two
implementations reported it independently; the #44 implementer's `git merge
origin/main` at `a08dbbe` recorded: "the only conflict was the module docstring
U-list".

The serial order also collided the namespace. On `537a3c2` the string `U11 —`
appears **five** times: in module bullets 14 and 15, and in the class docstrings
of `TestLockfileConsistencyGuard`, `TestSecretScanWorkflow` and
`TestSecretScanClassifier`. Repair card `t_0eb30d1f` gave every class its own
label (squash `d1f70a4`): `U3` through `U18`, each exactly twice.

Three further cards were live on the same file when the decision was taken
(`t_573a4d96`, `t_9b8b0a23`, `t_95c163ef`), so the next append would have
conflicted again.

The cost is not the conflict resolution itself but its amplification. The module
docstring is the first hunk every card touches, so one shared line serialises
work that has no logical dependency, and a hand resolution of that line is where
duplicate labels are introduced.

## Decision

**D1 — labels are class-owned.** Every spec class in
`tests/unit/test_repo_standards.py` owns one `U<n>` label, written in its own
class docstring. The module docstring carries **no** numbered list. A label is
unique inside the module, is never renumbered and is never reused; a new spec
class takes `max + 1`. A pin in the module, `TestSpecLabelDiscipline`, enforces
presence, uniqueness, contiguity and the absence of the module list.

**D2 — one live writer per shared guard module.** At most one non-`done` card
writes `tests/unit/test_repo_standards.py` at a time. A new card on that file is
created with `parents=[<the live writer>]`, or with the last writer in the chain.
Every card uses its **own** worktree; one worktree path is never shared by two
concurrent cards. The board graph is the serialisation, not prose in a card body.

## Consequences

- The shared append anchor is gone. Two cards that add specs to different
  classes edit different docstrings and no longer conflict on the module
  preamble.
- An end-of-file append of a brand-new class is still a smaller single-hunk
  hotspot, and D2 is what covers it.
- Labels become stable citations: a card, a PR body or a comment can name `U15`
  and the reference does not move when another class lands. That holds only
  because D1 forbids renumbering — the `t_0eb30d1f` repair was a one-off
  correction of a collision, not a routine operation.
- The guard's structure can no longer drift back to a shared list without
  reddening the pin.
- Cost: adding a spec class now means opening that class's docstring instead of
  the top of the file, and the label list is no longer readable in one place.
  That is the price of removing the anchor.
- Enforcement lands with the test that writes it. The module list is deleted and
  `TestSpecLabelDiscipline` is added by card `t_942376fc`, immediately after this
  record, because a behaviour change needs its test first.
- **Reversal:** supersede this record with a new ADR that states the replacement
  rule, and set this record's status to `Superseded by ADR-NNNN` with its ledger
  row updated in the same pull request. Do not edit this record.

## Alternatives

### (a) Serialise only, as the routing card offered

- **What it was:** keep the shared list, and route every card that touches the
  module through one lane, one after another.
- **Rejected because:** the three cards that option named had already merged
  their file work (`#46` → `7580db2`, `#47` → `537a3c2`); the one in-flight
  writer (`t_9b8b0a23`, PR #49) cannot be re-linked or repointed truthfully; and
  pointing several cards at one lane worktree breaks the board rule "one
  worktree path per concurrent card". The serialisation part of that option
  survives as D2.

### (b) Split the module into several files

- **What it was:** one file per guard family, so that cards touch different
  files and never share a hunk.
- **Rejected because:** not rejected in principle, but not measured here, and it
  needs its own decision. The helpers (`_job_block_by_name`, `_toml_table_lines`,
  `_is_placeholder`) are shared across the spec classes, so a split has to state
  where they live before it can be specified as a test.

### (c) A generated index in the module docstring

- **What it was:** keep a list at the top of the module, but generate it from the
  class docstrings instead of maintaining it by hand.
- **Rejected because:** the index still has to be regenerated and committed by
  every card that adds a class, so the same single hunk is touched by every
  card — the anchor is recreated in generated form.
