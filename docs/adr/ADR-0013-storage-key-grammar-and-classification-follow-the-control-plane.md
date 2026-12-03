# ADR-0013 — The storage key grammar and the storage error classification follow the shipped control plane

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-03 |
| Ticket | OP-162 |
| Deciders | openpic-worker-testcase-writer (board card t_1e5f4107), openpic-orchestrator (decision card t_5f3cb095) |
| Supersedes | — |

## Context

OP-162 puts originals and derivatives behind a storage port, and its RED round 1
took the object key from the schema's illustrative example
(`docs/Notification and Database Design.md` §11.2, which shows
`objectKey: "a3f9e1.../v1.jpg"`) and the storage error code from the taxonomy's
default flag. A review of the artifact measured that both choices contradict the
shipped system.

**The key grammar.** At `openpic-webapp` `49db4d29`, every writer produces one of
three shapes:

- `apps/web/src/server/storage/object-key.ts:49-56` returns
  `` `images/${contentHash}.${extension}` ``, and every upload completion route
  uses it (`app/api/v1/uploads/[uploadSessionId]/complete/route.ts:118`,
  `app/api/v1/uploads/multipart/route.ts:148`,
  `app/api/v1/uploads/batch-resolve/route.ts:258`,
  `app/api/v1/uploads/params/route.ts:128`);
- `apps/web/src/server/attendee/selfie-submit.ts:76-78` returns
  `` `selfies/${contentHash}` `` — no extension and no version segment — and the
  object lives in the **originals** location;
- `apps/web/src/app/api/v1/internal/media/derivative-complete/route.ts:81,90`
  returns `` `<derivative>s/${asset.contentHash}.${format}` ``; with the only
  accepted variant `thumbnail` and the only format `webp` (`:31-35`) that is
  `thumbnails/<64-hex>.webp`, which is exactly the key
  `apps/web/src/server/jobs/retention-purge.ts:131-135` erases.

No route writes the schema's `<hash>/v1.<ext>` shape. A validator built from it
would refuse every real original, every selfie and every derivative, and would
build a derivative key that is never signed and therefore never purged — an
erasure gap, not a style difference. §11 requires a record and a control-plane
amendment when the two documents diverge; the amendment is card `t_4508527c`
(OP-183), and this record is the worker-side half.

**The classification.** The taxonomy's per-code `retryable` flag is a default,
not a total function: the shipped report already carries a per-item override
(`apps/web/src/app/api/v1/internal/worker/report/route.ts`'s `ReportError`,
`src/openpic_worker/contracts/report.py:48-54`) and the reducer branches on
`error.retryable`, never on the code
(`openpic-webapp apps/web/src/server/internal/worker-report.ts:91-95`). At
`openpic-worker` `7560175`, `runtime/errors.py:81-93` relabels every failure
that is not a `ClassifiedError` as `internal_error` and logs
`runtime.unmapped_exception`, and `runtime/retry.py:130-131` decides on
`code.retryable`. Measured on a stand-in carrying the storage attributes:

```
to_taxonomy(download_failed / retryable=True)   -> internal_error / retryable=True   unmapped_lines=1
to_taxonomy(corrupt_image / retryable=False)    -> internal_error / retryable=True   unmapped_lines=1
to_taxonomy(internal_error / retryable=False)   -> internal_error / retryable=True   unmapped_lines=1
retry(max_attempts=3), exception retryable=False -> attempts=3
```

So a 404 would be retried after its budget was already spent, a 403 would never
be classed as a configuration failure, and a `download_failed` would reach the
report as `internal_error` — all three contradict U8 and §8.1's reportable set.

## Decision

**D1 — `validate_object_key` accepts exactly the three shapes the control plane
writes, anchored and full-matched; everything else is `ObjectKeyRefused`:**

| shape | grammar |
| --- | --- |
| originals | `images/<64 lower-hex>.<ext>`, `ext ∈ ORIGINAL_EXTENSIONS` = jpg, jpeg, png, webp, avif, heic, heif, tiff |
| selfies | `selfies/<64 lower-hex>` — no extension, no version segment |
| thumbnails | `thumbnails/<64 lower-hex>.webp` |

Refused, each on its own assertion: the schema's `<hash>/v1.<ext>`, a leading
`/`, any `..` or `.` segment, a NUL, a backslash, an empty or doubled segment, an
uppercase, short or long hash, an extension outside `ORIGINAL_EXTENSIONS`, a
second dot inside one segment (`images/<hash>.jpg.exe`), and `previews/…`. The
last is refused deliberately: `derivative-complete` accepts `derivative:
"preview"` (`route.ts:31-35`) but `previews` is not in
`apps/web/src/server/storage/locations.ts:12-20`'s closed location vocabulary,
so no bucket resolves for it today; card `t_4508527c` records the latent defect.

Builders, pinned total over the allow-lists:

- `build_object_key(hash, ext) -> images/<hash>.<ext>`;
- `build_derivative_key(location, hash, format) -> <location>/<hash>.<format>`,
  with `DERIVATIVE_LOCATIONS == {"thumbnails"}` and
  `DERIVATIVE_FORMATS == {"webp"}`, and the hash being the **original asset's**
  `contentHash` (`route.ts:75,90`);
- `build_selfie_key(hash) -> selfies/<hash>`;
- `spool_path(root, key) -> <resolved root>/<prefix>/<file>`, e.g.
  `root/images/<hash>.jpg`, `root/selfies/<hash>`,
  `root/thumbnails/<hash>.webp`, and refused unless it normalises inside the
  root.

**D2 — an exception that carries `code` and `retryable` is believed at the
runtime seam.** `runtime/errors.py` declares the structural protocol `Classified`
(`code: ErrorCode`, `retryable: bool`); `ClassifiedError` gains `retryable`,
defaulting to `code.retryable is True` and overridable per instance;
`to_taxonomy` returns a carried code and logs no `runtime.unmapped_exception` for
it; `retry` decides on the effective flag and re-raises
`ClassifiedError(code, …, retryable=<effective>)` on a terminal code or on
exhaustion. §8.1 is untouched (`ErrorCode.internal_error.retryable` stays
`True`), which is what keeps a 403 terminal by override while an unclassified
failure stays retryable. `ports/storage.py`'s `StorageError` satisfies the
protocol structurally and imports nothing from `runtime`.

**The harness — the conformance suite seeds sanctioned keys only.** The shared
crafted-key row asserts the refusal without seeding an object: a refusal must
precede every lookup, so a seeded object could not change the answer, and the
memory double has no out-of-band write arm (its only store is the port, whose
write arm refuses the same crafted key). The S3 layer keeps one row that seeds
the crafted key through the in-process store's own state, so "refused even when
the store holds it" stays measured where the state is reachable. This narrows
ADR-0012's D4 harness description for the memory view only: it is seeded through
the port, with sanctioned keys, and the out-of-band claim is measured on the
S3 in-process store instead.

## Consequences

- The worker can read the objects the control plane actually writes and erase
  the derivatives the retention job actually deletes. A future grammar change is
  one validator and one amendment card in the other repository, not a silent
  mismatch.
- The schema's §11.2 example stays illustrative. A reader who "fixes" the key
  grammar to match it will redden 20-odd rows naming the real shapes, which is
  the intended friction; the record, not the prose, carries the reason.
- `StorageError` is the first carried classification, so `retry()` no longer
  spends a 404's budget and a 403 reaches the report as
  `internal_error`/`retryable=false`. A future adapter that classifies its own
  failures gets the same behaviour with no runtime change.
- Cost: `ClassifiedError` and the protocol are two ways to state a code, and the
  protocol is structural — a typo'd attribute name silently falls back to the
  taxonomy default. The seam rows in `tests/unit/test_storage_retry_seam.py` pin
  both attributes on a stand-in, so a rename is a failing build.
- Forbidden: deriving a key from a request body, accepting a caller's string as
  a key, or widening the grammar to `previews/` before the control plane names a
  bucket for it.
- Reversal: supersede this record with one that names the replacement grammar or
  classification seam, and land the matching validator change plus the webapp
  amendment in the same change set. Do not edit this record.

## Alternatives

### (a) Follow the schema's `<hash>/v1.<ext>` example and amend the control plane

- **What it was:** keep round 1's grammar and ask `openpic-webapp` to move every
  writer to the versioned shape.
- **Rejected because:** it would break every stored `mediaAssets` document's
  `objectKey`, which §11.2 exists to keep stable ("not one of the millions of
  documents changes"), and it would leave the retention purge deleting a key
  nobody writes until the webapp changed. The schema itself calls the field
  illustrative; the shipped writers are the contract.

### (b) Accept both grammars during a migration window

- **What it was:** `validate_object_key` accepts `images/…`, `selfies/…`,
  `thumbnails/…` and `<hash>/v1.<ext>`.
- **Rejected because:** a validator with two grammars is two validators, and the
  card's U3 pins a refusal for the versioned shape on purpose. The worker has no
  stored objects to migrate; only the control plane does.

### (c) Make `internal_error` consistently retryable and keep the code-only mapping

- **What it was:** option (b) of the decision card — leave `to_taxonomy` alone
  and make every storage failure `internal_error`, retryable.
- **Rejected because:** `download_failed` and `corrupt_image` would still reach
  the report as `internal_error`, contradicting U8 and §8.1's reportable set, and
  a 404 would be retried.

### (d) Convert every storage failure at its call site

- **What it was:** option (c) of the decision card — each scheduler call site
  wraps a storage failure into the right `ClassifiedError`.
- **Rejected because:** that is every future call site's obligation with no pin
  today, and a direct `retry()` around a storage read would still retry a 404.
