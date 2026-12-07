# Architecture Decision Records

An ADR is a short, dated record of a decision that is expensive to reverse: the
forces at play, the choice made, and what it costs. It is not a design document
and not a tutorial — it exists so that the next person does not have to guess why
an obvious-looking alternative was rejected.

`docs/CONVENTIONS.md` §12 is normative for numbering and landings; this file is
the ledger it refers to.

## Ledger

The worker is being rebuilt from an empty tree. Every accepted record has one row
here, landing in the same pull request as the record.

| ADR | Title | Status | Date |
| --- | ----- | ------ | ---- |
| `ADR-0004` | No worker domain events: the report route publishes every outcome | Accepted | 2026-12-03 |
| `ADR-0007` | The worker owns the incremental match projection and looks back under the watermark | Accepted | 2026-12-06 |
| `ADR-0008` | Test-spec labels are class-owned, and one card writes the guard module at a time | Accepted | 2026-11-30 |
| `ADR-0009` | The PR size gate is removed from `pr-checks.yml` | Accepted | 2026-12-01 |
| `ADR-0010` | The report boundary follows the shipped route: two extra reportable codes and a top-level workerId | Accepted | 2026-12-02 |
| `ADR-0011` | Selfie report items carry `durationMs`, and the report route writes it on both arms | Accepted | 2026-12-02 |
| `ADR-0012` | Storage specs run at the httpx transport layer, over one in-process store and one conformance class | Accepted | 2026-12-03 |
| `ADR-0013` | The storage key grammar and the storage error classification follow the shipped control plane | Accepted | 2026-12-03 |
| `ADR-0014` | An unmeasured value is reported as absent, never as a default | Accepted | 2026-12-03 |
| `ADR-0015` | The face engine loads once per process and batches one call per image | Accepted | 2026-12-04 |
| `ADR-0016` | The onnxruntime runtime is an optional extra and a CUDA image build | Accepted | 2026-12-04 |
| `ADR-0017` | Model preprocessing is selected by role and registry source | Accepted | 2026-12-04 |
| `ADR-0018` | The face stage orders by geometry, encodes the vector as BSON subtype 9, and batches one embedding call per image at the pipeline seam | Accepted | 2026-12-04 |
| `ADR-0019` | The compute provider is a port with a pure plan, and COMPUTE_PROVIDER selects the runtime | Accepted | 2026-12-04 |
| `ADR-0020` | TIFF and AVIF join the supported set, stripped byte-level, and only HEIC/HEIF stay refused | Accepted | 2026-12-04 |
| `ADR-0021` | The provider swap is proved by one conformance suite, and a provider failure maps into the existing taxonomy | Accepted | 2026-12-04 |
| `ADR-0022` | EXIF orientation is applied to the stripped working copy before the engine sees it | Accepted | 2026-12-04 |
| `ADR-0023` | A degenerate aspect ratio is a terminal media refusal, and the load line names the pack it serves | Accepted | 2026-12-04 |
| `ADR-0024` | An engine answer that breaks the port's contract is a terminal internal error | Accepted | 2026-12-04 |
| `ADR-0025` | A failed session release is named on one warn line through an optional logger seam | Accepted | 2026-12-04 |
| `ADR-0026` | A quality refusal gets its own code, and the server derives the attendee reason | Accepted | 2026-12-06 |
| `ADR-0027` | The coverage-instrumented suite carries its own 90 s duration ceiling | Accepted | 2026-12-06 |
| `ADR-0028` | The attempt count is carried by the envelope | Accepted | 2026-12-07 |
| `ADR-0029` | An item's log scope is bound once, at the item's entry | Accepted | 2026-12-07 |
| `ADR-0030` | The plain ceiling bounds the stack-down workload | Accepted | 2026-12-07 |
| `ADR-0031` | A new gating check builds the worker image | Accepted | 2026-12-07 |

**Next free: 0032** — informational only. Never derive a number from this cell;
see *Allocation* below.

## Reserved numbers

These numbers are already spoken for by the open contract questions in
`docs/CONVENTIONS.md` §11.1. They are **not** records yet: the card that resolves
each question mints the record and adds its ledger row together. Do not take one
for unrelated work, and do not renumber them.

None are outstanding: every reserved number has landed as a record above.

## Naming

```
docs/adr/ADR-NNNN-lowercase-slug.md
```

- `NNNN` is four digits, zero-padded. This repository's reserved range is
  `0001`–`0999`; a record above `0999` needs a new range row here first.
- The slug is lowercase words joined by hyphens, no dates, no ticket numbers, no
  author names.
- The number in the filename must equal the `Consumes` value recorded in the
  card. A mismatch is returned by the reviewer, not worked around.

## Allocation

1. **Reserve at card creation, never derive at branch cut.** The allocator writes
   `**Consumes: NNNN**` into the card body (`none` for a card that mints no
   number). The worker takes the number as given — it never reads the ledger tail,
   the `Next free` cell, or the highest file on disk.
2. Allocation is **in-flight aware**: it accounts for live worktrees, all objects
   reachable from `docs/adr`, `Consumes` values on non-`done` cards, and every
   open PR head. An unpushed local commit is invisible to a remote listing, which
   is why the open-PR sweep is not optional.
3. A card whose `Consumes` is missing or `TBD` blocks. It never invents a number.

## Landing rules

- **One record and one ledger row, in the same PR.** A record without a row, or a
  row without a record, is a Definition of Done failure.
- **Never edit an accepted record.** Supersede it: write a new ADR, set the old
  one's status to `Superseded by ADR-NNNN`, and update its ledger row.
- **The note mirrors the record.** Amending a record amends its row in the same
  PR. A deliberately historical statement belongs inside the record, dated.
- **Index-only conflicts resolve as a union.** Keep both sides' rows in ascending
  order, then set `Next free` to `max(consumed) + 1`. Never pick a side: a
  pick-a-side resolution silently drops a row.
- **Merge-time collision sweep.** The merging agent confirms the number the PR
  adds appears at no other open PR head (conventions §10.1, G7). A hit is a
  failure; the lander renumbers its own unmerged record and re-runs.
- **The guard** is `tests/unit/test_adr_numbering.py`. It fails on a duplicate
  `ADR-NNNN` prefix, a malformed `ADR-*.md` name, a markdown file that is
  neither the ledger, the template nor a numbered record, a record with no
  ledger row or with more than one, a ledger row naming no record, a row whose
  Status differs from the record's `| Status |`, or a malformed or not-above-max
  `**Next free: NNNN**` cell. It does not check lane ranges or `origin/main` —
  those stay review-time obligations.
- **Citations across repositories are qualified**: `openpic-webapp ADR-0318`,
  never a bare `ADR-0318`, because both repositories have a `0318`.

## Record shape

Start from [`template.md`](template.md). The four sections are mandatory:

1. **Context** — the forces, the constraint, the evidence (file and line
   references where behaviour is the evidence).
2. **Decision** — what the worker does now, stated so a test can be written
   against it.
3. **Consequences** — what becomes easier, what becomes harder, what is now
   forbidden, and how the decision would be reversed.
4. **Alternatives** — what was considered and why it lost. This is the section
   that saves the next reader the most time; an empty one is a warning sign, not
   a shortcut.

Accepted records are immutable in substance. A correction of fact is allowed only
as a dated amendment inside the record; anything else is a superseding ADR.
