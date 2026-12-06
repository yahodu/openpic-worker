# ADR-0027 — The coverage-instrumented suite carries its own duration ceiling

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-06 |
| Ticket | OP-175 (`t_a44f5973`) |
| Deciders | openpic-worker-testcase-writer (card `t_a44f5973` delegated the choice) |
| Supersedes | — |

## Context

Conventions §3 stated one ceiling: "the default `pytest` run is `-m "not gpu and not
e2e"` and must stay under 60 s", enforced at session end by
`tests/fixtures/budget.py`. The CI `Tests` step runs a different workload —
`uv run --frozen pytest -q --cov --cov-report=term-missing` (`.github/workflows/ci.yml`,
step "Run tests"). It passes no `-m`, so `budget_applies_to("")` is true and the 60 s
ceiling governed a **coverage-instrumented** run, where coverage's tracer observes every
line the suite executes and inflates each measured `call` phase.

Measured with every test green — no assertion failed in any of the three:

- 61.6 s on PR #297 head `3e431e7`, 3204 passed, `CI / Tests` exit 1;
- 63.1 s on `main` `2dfd222`, job `145159951119`, 3129 passed;
- 62.7 s locally with the exact CI command, 3204 passed.

So the gate was red on `main` itself, not on a feature branch, and §10.1 G2 could not
pass on any head: the merge gate rejected `main`'s own tree. A plain run of the same
selection stayed inside 60 s (no violation line, 3204 passed), which located the
difference in the instrument and not in the suite.

The harness already documented `OPENPIC_UNIT_BUDGET_SECONDS` as the shell override. The
card preferred declaring `env: OPENPIC_UNIT_BUDGET_SECONDS: 90` on the CI step. That
cannot be taken on this pull request: §10.1 **G5** fails the merge when
`.github/workflows/ci.yml` differs from `origin/main`, and **G4** makes the `audit`
evidence stale for the same file, so a workflow edit here would trade one red gate for
two. It would also not fix the identical local command, which never reads the workflow.

Card `t_a44f5973` carried no `Consumes` value. The number `0027` was verified free on the
four surfaces §12 names before it was minted: every live worktree's `docs/adr/` (no
record), `git rev-list --objects --all -- docs/adr` (no record), the board's non-`done`
cards' `Consumes` values (none names `0027`), and every open pull-request head at branch
cut (14 heads, none carries an `ADR-0027` file). The merging agent must re-run the §10.1
G7 sweep. Precedent for minting under a card that carries no reservation: `ADR-0019`.

## Decision

1. The **plain** default run keeps the 60 s ceiling. It is the number §3 has always
   stated and the number a developer meets on a bare `pytest`.
2. The **coverage-instrumented** run carries **90 s**. The ceiling is selected from the
   command line — `--cov` seen on the parsed `cov_source` option pytest-cov leaves on the
   config — never from the machine, from `CI`, or from a workflow variable, so the same
   command means the same thing everywhere and one host cannot quietly relax the gate.
3. `OPENPIC_UNIT_BUDGET_SECONDS` still overrides whichever ceiling applies, so a slower
   machine raises the gate it actually runs.
4. A violation names the ceiling it broke and, for an instrumented run, the instrument:
   `budget: the suite took 91.6 s, over the 90 s budget (coverage-instrumented run);
   slowest test: …`. Without the label a 90 s report reads as a 60 s regression.
5. `tests/fixtures/budget.py` exports the selection as one pure function
   (`unit_budget_seconds(*, coverage_instrumented, environ)`) plus the predicate
   (`coverage_requested(cov_sources)`), because a ceiling chosen by an expression inside
   the hook is a ceiling no spec can read. `budget_violation` and `budget_applies_to`
   keep their scope: the 60 s ceiling is unbounded for `-m integration` and `-m e2e` as
   before, and the RED of both ceilings stays reachable through the nested probes.
6. §3 states both numbers, and `tests/unit/test_harness_budget.py` reads the document,
   the harness constants and the CI step back against each other
   (`TestTheSuiteDurationContract`), so the three statements of the one contract cannot
   drift again.

## Consequences

- `CI / Tests` has 46 % headroom over its measured 61.6 s instead of being 3 % under its
  ceiling; the plain run keeps the tight 60 s, which is where a regression in test cost
  should be caught.
- The suite can grow by a further ~28 s of instrumented work before the gate speaks, so
  this is a correction, not a licence: the next crossing is a suite-size decision.
- A new instrument (mutation testing, a parallel runner) must bring its own ceiling and
  its own constant rather than borrow this one; the selection stays a closed function of
  the command line.
- No workflow change, so `G4`/`G5` stay clean on this pull request and CI exercises the
  selection rather than an environment override that masks it.
- Cost: two numbers in §3 instead of one, and one more pure function in the harness.

## Alternatives

- **Raise the single ceiling to 90 s.** Rejected: it lets the plain run grow by 50 %
  silently, and the 60 s number is what the document and every card have quoted.
- **Make the selection fit 60 s under coverage.** Rejected: the suite gains tests on
  every card that lands, so a ceiling that must be re-earned each card will be loosened
  anyway; and the only cheap candidate — moving the nested-interpreter specs out of the
  unit layer — would hide guards from the job that must run them.
- **`env: OPENPIC_UNIT_BUDGET_SECONDS: 90` on the CI step.** Rejected for this pull
  request by `G4`/`G5`; it also leaves the local command red and hides the selection
  behind a variable, so CI would stop proving the rule it is supposed to enforce.
- **Select on "am I in CI".** Rejected: the same command would then mean two different
  things on two machines, and §3 has to be readable from the command line alone.
