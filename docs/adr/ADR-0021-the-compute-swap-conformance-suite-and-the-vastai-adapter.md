# ADR-0021 — The provider swap is proved by one conformance suite, and a provider failure maps into the existing taxonomy

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-171 |
| Deciders | openpic-worker-testcase-writer (RED contract) |
| Supersedes | — |

## Context

OP-170 made the GPU host a port with one pure plan (ADR-0019) and shipped two
adapters, Modal and local. OP-171 adds the second real vendor, Vast.ai, and the card
is explicit that the **deliverable is the proof of swap, not the adapter**: a second
provider is only useful if moving the fleet to it is an environment change plus an
operator provisioning step, proven before it is needed.

The card carries `consumes_adr: none`. This record is minted by the RED stage because
four decisions below are expensive to reverse and are not stated by any accepted
record: how the swap is proved, what the adapter's rendered command is, what a
provider failure is classified as, and how a plan may express "no GPU". The number
`0021` was allocated to this lane by cleanup card `t_f19c3b15` after `ADR-0020` was
consumed by the OP-169 record at `964237a`; it was absent from every open pull
request head and every live worktree at allocation, and the merging agent must re-run
the §10.1 G7 sweep.

Three facts drive the decisions:

1. **A vendor error must not become a report code.** `docs/API Contract.md` §10.3.3
   is the control plane's closed table of nine codes, and `docs/CONVENTIONS.md` §8.1
   adds two (`liveness_failed`, `internal_error`). ADR-0010 and ADR-0013 already
   settled that the worker maps into that table rather than extending it, and the
   webapp reducer branches on `error.retryable`, not on an open code set.
2. **CI has no cloud account and no GPU.** The suite that proves the swap has to run
   in the default `unit` selection of every pull request, so the Vast.ai adapter must
   render its provisioning command without the CLI installed, without an offer id and
   without a token.
3. **A plan cannot lie about the device.** The plan's `gpu` field carried the
   configured class unconditionally, so a CPU host would report `A10G` while running
   on the CPU — the same lie `inference.cpu_fallback` exists to prevent at the
   heartbeat (`docs/API Contract.md` §10.3.2 reports `gpu.present`).

## Decision

1. **The conformance suite is the swap proof.** `tests/conformance/test_compute_provider.py`
   is parametrised over the port's closed set `("local", "modal", "vastai")`; every
   property (name, port satisfaction, plan validation, mounts, uid, root filesystem,
   entrypoint, grace, determinism, offline resolution) runs once per adapter, and
   `TestTheSwapIsOneEnvironmentVariable` loads a fresh environment with only
   `COMPUTE_PROVIDER` replaced for each value and asserts the three plans differ in
   exactly `provider`. A fourth provider is one module and one tuple entry.
2. **The Vast.ai adapter is a renderer, not an executor.**
   `adapters/compute/vastai.py::VastaiComputeProvider` exposes the port plus
   `offer_filters()` and `render_command(offer_id)`; the command is the documented
   `vastai create instance <offer-id> --image … --disk … --ssh --direct --env … --onstart-cmd …`
   vector, asserted exactly and never executed. The env clause carries `-e <name>`
   per plan secret and `-p <port>:<port>` per configured port, so **no value and no
   credential reaches a command line** (§9). The onstart command is
   `" ".join(plan.entrypoint)`, so the one entrypoint definition in `ports/compute.py`
   stays the only one.
3. **The instance size and ports are configuration.** `COMPUTE_DISK_GB` (1–10,000,
   default 60) and `COMPUTE_PORTS` (comma-separated, default empty) join the eight
   knobs OP-170 added. `num_gpus=1` is a policy constant, not a knob: conventions §7
   fixes one process per GPU. `.env.example` gains both rows, because
   `test_settings.py` derives the documented surface from the model.
4. **A provider failure is `provider_unavailable`, retryable, and still
   `internal_error`.** `compute/failures.py` exports `PROVIDER_UNAVAILABLE`,
   `ProviderUnavailable(ClassifiedError)` and
   `classify_provider_failure(provider, failure)`: the classification names the
   runtime, carries `ErrorCode.internal_error` with `retryable=True`, and **drops the
   vendor code and the vendor message**. `to_taxonomy` therefore keeps the code
   without emitting `runtime.unmapped_exception`, and `retry` spends its budget on
   the outage. `ErrorCode` gains no member: a twelfth reportable code is a
   control-plane change, not an adapter's decision.
5. **The plan's GPU class follows the selected device.**
   `resolve_plan(settings, provider, *, device=None)` takes the device the engine
   selected and carries the CPU class, `Device.cpu.value` (`"cpu"`), when it is the
   CPU; with no device argument the configured `COMPUTE_GPU` decides. A degraded
   host therefore logs exactly one `inference.cpu_fallback` (through the existing
   `select_device`) and reports a plan that does not name an accelerator class it
   does not have.
6. **The plan is a digest.** `compute/digest.py::plan_digest(plan)` is
   `sha256(plan.model_dump_json())`, so two deployments compare as one short value and
   a reordered or re-spelled plan cannot hide in a JSON diff.
7. **A nested mount pair is a plan error.** `ComputePlan` refuses a mount path inside
   the other, so a cache inside the spool (or the reverse) is a boot `ValidationError`
   even for a caller that built `Settings` without the `load_settings` door, where the
   collision is already refused by name.

Test decisions recorded with the contract (this card is the RED stage):

- the provider **name guard** (`TestTheProviderNameIsAdapterVocabulary`) reports a
  provider string literal anywhere outside `adapters/compute/`, `ports/compute.py`
  and `config/settings.py`, and asserts that exactly one module branches on
  `settings.compute_provider` — the factory. Docstrings are excluded by identity, so a
  module may explain which adapter sits behind the port;
- the **domain vocabulary guard** (`TestTheDomainVocabularyIsVendorFree`) scans
  `contracts/` and `pipeline/` string literals and identifiers for five vendor
  families (provider, queue, storage, log-sink, GPU), each with a planted row. Both
  guards are characterization pins on artefacts that already comply: the shipped tree
  reports nothing, and the evidence they bite is a mutation each (measured below), not
  a red row;
- the **image-build guard** is a text parse of the Dockerfile (every `FROM` digest
  pinned, every `uv sync --frozen`, no `:latest`), calibrated by a planted
  Dockerfile, for the same reason: the shipped file already complies;
- the **Satisfiability probe** was a throwaway implementation in a scratch copy of the
  tree: `180 passed` for the six hermetic spec files (the integration module skipped
  while the compose stack was down), then `5 passed` once `.env` was seeded as CI
  does. Every mutation reddens the rows it owns: the disk flag dropped → 2, the env
  clause assigned a value → 2, a CPU plan filtering by GPU name → 1, a constant digest
  → 5 (every row that owns the digest), the nested-mount refusal removed → 2, the
  device ignored → 2, the vendor message carried → 1, the factory falling back to
  local → 2, a planted provider literal in `pipeline/` → 2 (both real-tree scans: it
  violates both rules by design), a planted vendor field in `contracts/` → 1.

## Consequences

- **A swap is one environment variable plus one operator step.** `COMPUTE_PROVIDER=vastai`
  selects the adapter; the operator runs the rendered vector once. The pipeline,
  the contracts and the schema are untouched.
- **The proof runs on every pull request**, in the unit selection, with no account,
  no GPU and no CLI installed.
- **A vendor code can no longer reach the report**, because the classification is the
  only door and it drops it. Reversal means editing `compute/failures.py` and the
  specs that name the mapping.
- **A CPU deployment reports `cpu`**, so the heartbeat and the plan agree with the
  device that actually runs. The one breaking change is that a plan for a host with
  no accelerator no longer names its configured class.
- **Two new knobs and two `.env.example` rows** are the configuration cost.
- **Cost:** one adapter, one failure module, one digest module, two guards and one
  parametrisation. The digest is a module rather than a model method so the plan
  resolver stays a pure settings function.

## Alternatives

### Prove the swap by a CI matrix that sets COMPUTE_PROVIDER in the workflow

- **What it was:** three workflow jobs, one per provider, each exporting the variable.
- **Rejected because:** the workflow would prove that the *factory* accepts a value,
  not that every property holds for the third adapter, and it would not run on the
  default pull-request selection. The parametrised suite is the same evidence, runs
  everywhere, and costs one tuple entry per provider.

### Mint `provider_unavailable` as a twelfth reportable code

- **What it was:** add the code to `ErrorCode` so the report carries the real cause.
- **Rejected because:** §10.3.3 is the control plane's table and the webapp branches
  on `retryable`, so a new code is a cross-repository contract change for a cause the
  reducer does not read. ADR-0013 set the precedent: the adapter states its own
  classification and the taxonomy code stays `internal_error`.

### Let the adapter choose an offer (search then create)

- **What it was:** `render_command()` with no arguments, doing the search itself.
- **Rejected because:** choosing a machine is an operator decision with a price
  attached, and a search needs a token and a network. The adapter renders
  `offer_filters()` and takes the offer id, which is what keeps it a pure value.

### Give the plan an `Optional[str]` GPU class

- **What it was:** `gpu: str | None`, `None` meaning the CPU.
- **Rejected because:** every mount, secret and field validator already refuses
  "absent means default"; `null` in the plan JSON would be read as "unknown" by the
  next consumer (ADR-0014). The CPU is a named class, `"cpu"`, and the field stays a
  non-empty string.
