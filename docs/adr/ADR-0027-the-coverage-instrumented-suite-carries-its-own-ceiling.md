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

### Amendment 2026-12-06 — the measured coverage inflation (review `t_a44f5973`)

This corrects two figures against measurement. It changes no decision: the plain run
keeps 60 s, the instrumented run keeps 90 s, and the ceiling is still selected from
the command line.

- **The inflation is about a third, not "roughly half".** Conventions §3 said
  "roughly half" (and the harness docstring repeats it); this record's Context stated
  the inflation without a figure. Measured on the shared host at the squash
  `4486667`, exact CI command, same selection, back to back, each run forced over
  its ceiling with `OPENPIC_UNIT_BUDGET_SECONDS=0.0001` so the report names the
  total: `budget: the suite took 53.5 s, over the 0.0001 s budget; …` plain and
  `budget: the suite took 71.4 s, over the 0.0001 s budget (coverage-instrumented
  run); …` under `--cov` → **33.5 %**. A second pair on the same host under a
  different load measured 61.0 s and 82.9 s → **35.9 %**, so the ratio is stable at
  about a third. The 90 s ceiling is unaffected: it is calibrated on CI's 61.6 s
  instrumented run, and this host's absolute seconds say nothing about CI's.
- **The remaining headroom is about 22 s, not 28 s.** The Consequences line "can
  grow by a further ~28 s" counted `90 − 61.6`. The two nested-interpreter arms that
  this record's fix added spend measured `call` time themselves — 3.53 s and 2.39 s
  on the same host — so the room left above the CI measurement is about 22 s.

Amended by card `t_2cc0c120` (review finding F2 on `t_a44f5973`).

### Amendment 2026-12-06 — the coverage-inflation figure is a spread, not a constant

This corrects one figure from the amendment above. It changes no decision and does
not retract that amendment's bullets: the plain run keeps 60 s, the instrumented run
keeps 90 s, and the ceiling is still selected from the command line.

- **The ratio is a spread, not "stable at about a third".** The amendment above closed
  with "so the ratio is stable at about a third". Re-measured on the merged tree that
  carries that amendment (squash `32c0421`), two back-to-back pairs with the same
  recipe — `OPENPIC_UNIT_BUDGET_SECONDS=0.0001` to force the report, the plugin's own
  `budget: the suite took <N> s` `call`-sum read from each run — measured 46.0 s plain
  against 68.6 s instrumented → **+49.1 %**, and 45.7 s against 74.9 s → **+63.9 %**.
- **Every pair recorded so far, paired back to back.** The record's own two pairs
  (53.5/71.4 → +33.5 %, 61.0/82.9 → +35.9 %), the three measured in review
  `t_2fd04b91` on the same merged tree (50.2/73.1 → +45.6 %, 45.0/73.3 → +62.9 %,
  50.7/73.3 → +44.6 %) and the two above span **+33.5 % to +63.9 %, 1.33×–1.64×**.
  The inflation follows host load, so it is not a measurable constant and no ceiling
  may be derived from it.
- **The calibration never used the ratio.** The 90 s ceiling comes from CI's absolute
  instrumented measurement — 61.6 s when it was chosen (Context above), and the
  section above's own CI figures — and that is what this record and conventions §3
  cite; this host's seconds say nothing about CI's.

Amended by card `t_57e6bdd8` (review finding F5 on `t_2fd04b91`).

### Amendment 2026-12-06 — the inflation has no reproducible band; the figure is a span

This corrects one figure from the amendment above. It changes no decision and does
not retract either amendment's bullets: the plain run keeps 60 s, the instrumented run
keeps 90 s, and the ceiling is still selected from the command line.

- **The band is withdrawn.** The amendment above closed with "+33.5 % to +63.9 %,
  1.33×–1.64×". Two fresh pairs on the merged tree that carries it (squash `1581b38`),
  same recipe, one session, measured 62.2 s plain against 70.1 s instrumented →
  **+12.7 %** at host load ≈3.6, and 62.4 s against 74.3 s → **+19.1 %** at ≈3.5. Both
  fall below the band, so the band is dropped rather than widened a third time: a
  figure a fresh pair contradicts by being simply outside it is not worth stating.
- **What is stated instead: the observed span and what it counts.** The inflation
  follows host load, so nothing is derived from it and no narrower band reproduces
  across sessions. Over every session recorded so far — **thirteen back-to-back
  pairs**: the two in the first amendment, the two in the second, the three in review
  `t_2fd04b91`, the two in review `t_57e6bdd8`, the two in card `t_a44f5973` and the two
  above — it spans **+10.9 % to +126.6 % (1.11×–2.27×)**. Both ends come from review
  `t_57e6bdd8` at similar load (63.3 s / 70.2 s and 54.9 s / 124.4 s), so the spread is
  not one load level either, and a pair outside the span is not evidence of a
  regression.
- **The calibration never used the ratio.** The 90 s ceiling comes from CI's absolute
  instrumented measurement — 61.6 s when it was chosen (Context above), and this
  record's own CI figures — and that is what this record and conventions §3 cite; this
  host's seconds say nothing about CI's.

Amended by card `t_c3833c39` (review findings F1/F2 on `t_57e6bdd8`).
