# ADR-0012 — Storage specs run at the httpx transport layer, over one in-process store and one conformance class

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-03 |
| Ticket | OP-162 |
| Deciders | openpic-worker-testcase-writer (board card t_1e5f4107) |
| Supersedes | — |

## Context

Card OP-162 puts originals and derivatives behind a storage port and requires three
claims that cannot be made by reading code: a download streams inside a memory
bound, a write is atomic in the spool, and the object key and endpoint host are
security boundaries. The card also fixes the wire the specs run on — "unit_respx"
for the adapter and "integration_minio" for the round trip — and its
`red_criteria` says the refusal rows must fail "by actually attempting the
traversal or the unlisted host", and that I1 "must run against the real store so
the signature and the header shape are proven, not just mocked".

Three constraints collide with a naive layout.

- `docs/CONVENTIONS.md` §3 sanctions exactly one HTTP double, `respx`, installed by
  an autouse fixture with `assert_all_mocked=True`; a spec that reaches the wire
  any other way bypasses the harness's egress guard.
- `boto3` is a dev dependency already, and
  `tests/unit/test_log_shape.py:362` lists `adapters/storage/s3.py` importing
  `boto3` as an *accepted* shape, so nothing in the repository forbids the vendor
  SDK. But a boto3 client speaks through botocore's own HTTP stack, so `respx`
  cannot intercept it, and a spec written against it would pin the SDK's behaviour
  instead of the signed request the store actually receives.
- The memory bound (U1, I2) and the atomic write (U9) are properties of *when*
  bytes reach the disk. Asserting them against a mocked port method would assert
  the spec's own fake, and asserting them from an adapter's internal buffer would
  pin an implementation detail that a legitimate refactor may change.
- The conformance claim (I3) needs the *same* specs to run over the memory
  adapter, the S3 adapter and the real MinIO store. Two copies of the suite drift
  the moment one copy gains a case.

## Decision

**D1 — the unit and conformance layers speak `httpx`, and `respx` is the only
double.** `S3Storage` builds an `httpx.AsyncClient`; specs inject no transport seam
and register their answers on the autouse `respx` router. `boto3` appears only in
the integration layer, as the fixture client that seeds and inspects the real
store (a spec that seeded *through* the port under test could not tell a broken
read from a broken write).

**D2 — one in-process store, `tests/fakes/storage_store.py`, answers every
hermetic call.** `FakeObjectStore` holds `(bucket, key) -> bytes`, answers path-style
`PUT`/`GET`, streams a body in 8 KiB slices and can be scripted with one failure
per request: an S3 `<Error>` body, a body outside the schema, a redirect, a bare
status, a connection that dies mid-body, or a transport exception. Its request log
is what the SSRF and redirect rows assert on (`len(requests) == 1`), and its
script is what the classification rows drive.

**D3 — the memory bound is measured by progressive spool write-through, and the
integration row adds a tracer ceiling.** The fake's slice loop calls an observer
*before* each slice, so a spec reads the spool's byte count at every step: the
adapter must be no more than one configured chunk behind the wire, which is only
true if it writes each chunk before asking for the next. A buffered implementation
leaves the spool at zero while the object arrives, and the row fails with the
measured lag in bytes. I2 keeps the same idea honest over the real socket and adds
`tracemalloc`: the peak traced allocation of a 10 MB download must stay under
4 MiB.

**D4 — one conformance class, `StoragePortConformance` in
`tests/fixtures/storage_contract.py`, collected by two modules.** It drives only the
port (`get_object`, `put_object`, `provider`, `aclose`) plus two harness facts (the
location map it was built with, and a store view that seeds and reads outside the
port). `tests/conformance/test_storage.py` collects it over the memory adapter and
the S3 adapter behind the fake; `tests/integration/test_storage_minio.py` collects
the same class over the real MinIO store, with the system clock, because a fixed
clock would sign a stale request and the store would refuse it.

**D5 — the storage guards live in `tests/unit/test_storage_guards.py`, not in
`tests/unit/test_repo_standards.py`.** That file has one live writer at a time
(ADR-0008 D2), and the storage rules are per-feature ratchets. The close rule is
measured three ways (a planted leaking module, a planted synchronous close, the
shipped tree), and the two neighbouring repo-wide rules — an untimed `httpx` call
and an import-time client — are cited, never copied.

## Consequences

- A spec can assert the signed request the store receives: the `Authorization`
  scope, `x-amz-date` from the injected `Clock`, `x-amz-content-sha256`, and the
  absence of a query string.
- The signature's *correctness* is proven only by I1 against MinIO. That is
  deliberate: pinning a canonical-request literal in a unit spec would freeze an
  algorithm the store, not the repo, owns.
- The memory bound is proven without `tracemalloc` in the fast layer, so the unit
  suite cannot flake on allocator behaviour; I2 keeps a tracer ceiling as the
  second, independent measurement.
- A future R2/S3 swap is one adapter plus one conformance harness. A new adapter
  that forgets the key guard, the location map or the atomic spool write reddens
  the shared class on the same day, because it is the same class.
- Cost: the fake answers only the two calls the port makes, so a third verb (for
  example `HEAD`) needs a fake row before it can be specified. The integration
  layer needs the compose stack for four rows, and a developer without docker sees
  one skip naming `docker compose up -d`.
- **Forbidden:** asserting on an adapter's private client, buffer or temporary file
  name. Every row observes the wire, the spool, the log lines or the raised
  classification.
- **Reversal:** supersede this record with one that names the replacement double
  and moves `tests/fixtures/storage_contract.py` in the same pull request. Do not
  edit this record.

## Alternatives

### (a) `boto3` with botocore's `Stubber` in the unit layer

- **What it was:** the adapter would use a boto3 client and specs would script
  `Stubber` answers.
- **Rejected because:** botocore does not route through `httpx`, so the harness's
  autouse `respx` router and its egress guard would be bypassed
  (`docs/CONVENTIONS.md` §3), and a `Stubber` answers at the SDK layer — the
  version of the request the worker never sees. The card fixes `respx` as the unit
  wire and `httpx` as the client.

### (b) A real MinIO container for every row

- **What it was:** run the whole adapter suite against the compose store.
- **Rejected because:** the unit layer must stay under 60 s and run without docker
  (§3), and the security rows assert on the *absence* of a request, which a real
  store can only show as an object that does not exist — weaker than a request log
  with `len(requests) == 1`.

### (c) Mock the adapter's own methods

- **What it was:** assert `get_object` was called with the right key and patched
  the writer.
- **Rejected because:** that asserts the spec's fake, not the behaviour. The row
  would pass for an adapter that buffers the object, writes outside the spool or
  logs the key, which is exactly what U1, U9, U11 and U6 exist to catch.

### (d) `tracemalloc` only, in the fast layer

- **What it was:** measure the memory bound with a tracer in the unit row.
- **Rejected because:** the peak also counts the harness's own allocations, so the
  threshold would have to be loose enough to pass a partly buffered implementation,
  and a tracer makes a fast spec sensitive to the runner. The write-through
  observation is exact and free; the tracer stays in I2, where the socket is real.
