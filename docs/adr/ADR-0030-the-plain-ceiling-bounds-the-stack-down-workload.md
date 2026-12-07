# ADR-0030 — The plain ceiling bounds the stack-down workload

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-07 |
| Ticket | OP-180 (`t_4cbd3881`) |
| Deciders | openpic-worker-testcase-writer (ruling on `t_7e65d5fb`) |
| Supersedes | — |

## Context

Conventions §3 states that the default `pytest` run — `-m "not gpu and not e2e"` — must
stay under 60 s, enforced at session end by `tests/fixtures/budget.py` (`ADR-0027`).
`ADR-0027` calibrated that number on the work the CI `Tests` step runs, and established
that the ceiling is selected from the command line alone — `--cov` on it, nothing else.

The environment can change the workload without changing the command. With the compose
stack down, the integration layer skips, and the default selection is 3450–3451 passed
and 267 skipped. With the stack up, the same command executes that layer for real:
3716–3698 passed, 1 skipped. No test changed, no argument changed; the skip count did.

Measured on PR #349's `E2E (compose stack)` job `146502869741`, stack live, with every
test green:

- the default selection took 63.5 s and 63.9 s of `call` time on two runs, 3698 passed /
  1 skipped, returncode 1;
- the untouched `test_gate_command_passes[pytest-default]` fails identically on that
  job, so the failure is the ceiling, not the command;
- the same job's stack-down run in `146487812860` printed no `budget:` line, so it was
  under 60 s.

Split measured back to back on one 2-vCPU `ubuntu-latest` runner, job `146531114160`
(run `47790429028`), both runs forced over the ceiling with
`OPENPIC_UNIT_BUDGET_SECONDS=0.0001` so each report names its total:

```
T_stack_down   = 40.5 s   (3450 passed, 267 skipped, 1 failed by the override, 22 deselected, 48.90 s wall)
T_compose_live = 54.1 s   (3716 passed,   1 skipped, 1 failed by the override, 22 deselected, 65.03 s wall)
delta          = +13.6 s (+33.6 %)
```

The `1 failed` in both runs is the same spec in both arms — the 0.0001 override leaked
into a nested pytest subprocess — so it is symmetric and does not affect the split; the
clean stack-down count is `3451 passed, 267 skipped` from the same run's `Tests` job
`146531114024`. The compose-live figure swings between jobs: 63.5 s / 63.9 s on
`146502869741` against 54.1 s on `146531114160`, about 9.4 s, and an under-budget run
prints no `budget:` line at all.

So the two runs are not one workload at two speeds. §3's 60 s was calibrated on the
stack-down selection, where the integration layer skips (`ADR-0027`). The environment,
not the command line, changed the workload, and holding the compose-live run to the
stack-down number measures the integration layer's external round trips rather than the
unit suite it was chosen for.

Card `t_7e65d5fb` carried no `Consumes` value; the reservation `0030` was made by the
orchestrator and this card consumes it. Independently, `0030` was verified free on the
four surfaces §12 names before the record was written: every live worktree's `docs/adr/`
(none), `git rev-list --objects --all -- docs/adr` (no record), every open pull-request
head (16 at the time of writing, none carries an `ADR-0030` file), and the board's
non-`done` cards' `Consumes` values (only this card names `0030`). The merging agent
must re-run the §10.1 G7 sweep. Precedent for minting under a card that carries no
reservation of its own: `ADR-0019` / `ADR-0027`.

## Decision

1. §3's 60 s ceiling bounds the default selection in the workload it was calibrated on:
   the selection **as it runs without the backing services**, where the integration
   layer skips — the CI `Tests` step and the `Merge result (merge ref)` step.
2. A default selection run with the compose stack up executes the integration layer for
   real. It is a **different workload** and it is **not bounded by** the 60 s ceiling.
   It is not given a ceiling of its own either: `DEFAULT_UNIT_BUDGET_SECONDS` stays at
   60 s, `COVERAGE_UNIT_BUDGET_SECONDS` stays at 90 s, and the instrument keeps
   selecting its ceiling from the command line alone, never from the machine
   (`ADR-0027`).
3. The `E2E (compose stack)` job runs the e2e layer in two steps: first
   `Run the quality gates (stack down)`, which runs the four gate commands
   (`tests/e2e/test_quality_gates.py`, including the nested default selection) with the
   stack down; then `Run the journey layer (stack live)`, which runs
   `-m e2e --deselect tests/e2e/test_quality_gates.py` with the stack up. Both exit-code
   assertions stay, each now in the environment it is calibrated on.
4. `OPENPIC_UNIT_BUDGET_SECONDS` remains the documented remedy for a compose-live local
   run: it raises whichever ceiling applies (`ADR-0027`).
5. `tests/unit/test_duration_scope.py` pins §3 and this record, and the job's two-step
   shape, back against this decision, so the scope sentence and the job shape cannot
   drift.

## Consequences

- The `E2E (compose stack)` job runs the four gate commands twice overall — once in its
  own gate step and once in the merge-result step. Accepted: `test_quality_gates.py` is
  the only CI place the four commands are asserted, so the cost buys the only guard the
  commands have.
- The integration layer's own cost stays bounded by the `Integration (compose stack)`
  job's timeout, which is where a slow integration layer is caught. The default
  selection is no longer a second, accidental home for that measurement.
- A developer who runs the default command with the stack up sees the plain ceiling fire
  and uses the documented override; the report now reads as a workload note, not a
  regression against the unit suite.
- The two numbers in §3 are unchanged, so every card, comment and amendment that quotes
  them stays true. Reversal is cheap: deleting this record and §3's scope paragraph
  returns the tree to the one-ceiling reading, at the price of a compose-live default run
  that cannot be run at all.
- A new instrument still brings its own ceiling and its own constant; this record adds no
  third number and no new selection input.

## Alternatives

### (a) Make the compose-live default run fit 60 s

- **What it was:** optimise the integration layer until the compose-live selection is
  under the plain ceiling.
- **Rejected because:** it would need 9.5 s or more off a 63.5 s run (about 15 %), and
  not down to 60 s but down to roughly 54 s — the fastest measurement of the same
  workload on the same runner class — before the ~9.4 s job-to-job swing could not put it
  back over the line. The time is spent in external round trips (the slowest
  compose-live spec is `tests/integration/test_shutdown_at_ready.py`), so the work would
  optimise the test harness against services rather than the unit suite the ceiling was
  chosen for.

### (b) Widen the single ceiling to cover the compose-live workload

- **What it was:** raise 60 s to a number that fits the integration layer as well.
- **Rejected because:** it lets the plain, stack-down run grow by the integration layer's
  whole cost silently, and the plain run is where a regression in test cost should be
  caught (`ADR-0027`'s amendment history exists because that ceiling is load-sensitive
  enough already).

### (c) Drop the nested default-selection assertion from the e2e job

- **What it was:** run only the journey layer in `E2E (compose stack)` and let the
  merge-result step be the four commands' guard.
- **Rejected because:** `tests/e2e/test_quality_gates.py` is the only CI place the four
  gate commands are asserted, and the e2e job is the only job that has a stack at all, so
  dropping the assertion would remove the guard rather than scope it.

### (d) Select a third ceiling from whether integration ran

- **What it was:** let the hook pick a larger number when it detects that the integration
  layer executed.
- **Rejected because:** `ADR-0027` rejected selecting a ceiling from anything but the
  command line, and a selection keyed on the environment would make the same command mean
  two things on two machines — the failure this record exists to remove.

### (e) Run the e2e job with the stack down

- **What it was:** keep one step and start no services.
- **Rejected because:** the journey layer needs the stack; it is the whole point of the
  job.
