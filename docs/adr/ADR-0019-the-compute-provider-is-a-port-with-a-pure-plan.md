# ADR-0019 — The compute provider is a port with a pure plan, and COMPUTE_PROVIDER selects the runtime

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-170 |
| Deciders | openpic-worker-testcase-writer (RED contract), openpic-orchestrator (allocator note t_158590ed) |
| Supersedes | — |

## Context

Modal is the preferred GPU runtime, and the fleet must be able to move to another
host (OP-171 adds Vast.ai) without touching the pipeline. That is only true if the
runtime is a **port**: one protocol, one plan value, one adapter per provider, and
one environment variable to choose between them. `docs/CONVENTIONS.md` §7 already
requires backing services to sit behind ports selected by env; this record applies
that rule to the host itself.

Three facts make this a decision rather than an obvious adapter:

1. **The environment name is already taken.** OP-154 shipped
   `compute_provider: Literal["cuda", "cpu"]` as the *device* selector
   (`src/openpic_worker/config/settings.py:178` at `efd59af`), consumed by
   `adapters/inference/get_engine.py:37` as `Device(settings.compute_provider)`.
   The card reserves `COMPUTE_PROVIDER` for the *runtime*
   (`local | modal | vastai`). Two different questions cannot share one key: a
   host that sets `COMPUTE_PROVIDER=modal` would otherwise ask for a device named
   "modal" and die in the engine factory.
2. **A provider must be assertable with no account.** The deployment shape (image,
   GPU class, mounts, secret names, grace, entrypoint, concurrency) is the thing CI
   must police, and CI has no Modal token. So the shape has to be a *pure value*
   computed from the settings, and the vendor SDK has to be absent at import time.
3. **`conventions §9` already fixes the runtime contract**: non-root uid, read-only
   root filesystem, exactly two writable mounts (the bounded spool and the model
   cache), secrets never in an image layer. `docker-compose.yml` and the
   `Dockerfile` already implement it for the local host, so the plan has to be the
   same statement in a form a test can read.

The allocator's routing note (`t_158590ed` comment, 2026-12-04) adds one more
constraint: the plan's image build must preserve the `ARG INFERENCE_RUNTIME=cpu|gpu`
shape of ADR-0016 and must not move the vendor runtime back into the wheel. The plan
therefore names the *published image* and never the runtime install; the image build
keeps its argument.

This card consumed no reserved number: the card body carries
`consumes_adr: request from the allocator` rather than a `Consumes` value. `0019` was
verified absent from every live worktree's `docs/adr/` and from every open pull
request head at branch cut; the record is minted here and the merging agent must
re-run the §10.1 G7 sweep.

## Decision

1. **`ports/compute.py` owns the port and the plan.** `ComputeProvider` is a
   `@runtime_checkable` Protocol with the data member `name` and seven members —
   `build_image()`, `gpu_spec()`, `mounts()`, `secrets()`, `entrypoint()`,
   `grace_seconds()`, `plan()` — so a new provider cannot satisfy the conformance
   suite with a plan alone.
2. **`ComputePlan` is the single description of one deployment**, a frozen pydantic
   model with `extra="forbid"` and the fields `provider`, `image`, `gpu`, `mounts`,
   `secrets`, `grace_seconds`, `entrypoint`, `timeout_seconds`, `retries`,
   `concurrency`, `function`, `user`, `root_filesystem_read_only`. The model itself
   refuses an unknown field, a mutable (`:latest`) image, an empty GPU class, a
   count of mounts other than exactly two, a read-only mount, a relative mount path,
   an empty or value-shaped secret, a root uid (by number or by name), a grace or
   timeout below one, negative retries, a non-`python` entrypoint and a writable
   root filesystem.
3. **`compute/plan.py::resolve_plan(settings, provider)` is a pure function.** It
   reads only `Settings`, imports no SDK, opens no socket, and returns the validated
   plan. `plan.grace_seconds` is `max(compute_grace_seconds,
   shutdown_grace_seconds)`, so a provider kill can never precede the SIGTERM drain
   even when an operator sets the provider knob too low. The image is
   `f"{compute_image_repository}:{__version__}"`, never `:latest`.
4. **`COMPUTE_PROVIDER` selects the runtime** over the closed set
   `local | modal | vastai` and defaults to `local` (the compose stack). An unknown
   value is a boot `ConfigError` that names every legal value, because Pydantic's
   literal error lists them.
5. **The device is selected by `COMPUTE_GPU`.** `compute_provider` no longer means
   `cuda|cpu`; `adapters/inference/get_engine.py` builds
   `Device.cuda if settings.compute_gpu else Device.cpu`. This is the one breaking
   configuration change in the record: a host that set `COMPUTE_PROVIDER=cuda` fails
   its boot loudly, naming the legal set, instead of silently selecting nothing.
6. **The SDK import is deferred.** `adapters/compute/modal.py` resolves `modal` on
   first use (`importlib.import_module("modal")`), so importing the worker, the
   factory or the adapter with no Modal installed is a no-op. The adapter accepts an
   optional injected `sdk` for the conformance suite; production passes nothing.
7. **Secrets are names.** `ComputePlan.secrets` holds operator-provisioned secret
   names only; the adapter injects them with `Secret.from_name(settings.
   compute_secret_name)` and never reads a credential field out of `Settings`. The
   provider token is `SecretStr` (`COMPUTE_TOKEN`), optional, and is not part of the
   plan.
8. **One entrypoint, one definition.** `ports/compute.py` exports
   `ENTRYPOINT = ("python", "-m", "openpic_worker")` and `CONTAINER_USER =
   "10001:10001"`; the Dockerfile's `ENTRYPOINT` must equal the first, and no other
   module may write either spelling.
9. **`python -m openpic_worker --plan` prints the plan and exits.** The subcommand
   resolves the plan directly (not through the factory, which logs) and writes one
   JSON object to stdout, so CI asserts the deployment shape with no credential, no
   account and no connection.
10. **The startup line is `compute.provider.selected` at `info`**, carrying
    `provider`, `gpu` and `function`; no token, app id, endpoint or signed URL.

Test decisions recorded with the contract (this card is the RED stage):

- the Modal SDK is replaced by `tests/fakes/modal_sdk.py`, a recorder that keeps
  **what was called with which arguments** and never the SDK's object graph, so a
  legitimate change to how the adapter composes the image does not break the spec
  as long as the pinned value still reaches the provider;
- four rules are AST/text guards over `src/` with a report row, an accepted row and a
  real-tree row each (vendor import outside `adapters/compute`, credential shapes in
  the adapter, a second entrypoint, and one fresh-interpreter import audit), because
  a convention that only prose states decays;
- the container arm of I2 is **not** delivered: `python -m openpic_worker` validates
  its environment and exits, and the heartbeat starts with the claim loop (OP-173).
  I2 pins the resolved compose service against the resolved plan instead (read-only
  root, the plan's uid, exactly the plan's two mount targets, a stop grace that
  covers the drain), which is the half that can go green in this card.

## Consequences

- **A provider swap is one environment variable plus an operator provisioning
  step.** The pipeline, the contracts and the schema are untouched; OP-171 adds one
  module and one conformance parametrisation.
- **CI asserts the deployment shape with no cloud credential.** The plan is a pure
  value and the plan subcommand is hermetic; the four listeners in I1 prove it opens
  no connection.
- **The compose stack and the Modal image can no longer drift on mounts, uid or
  root filesystem**: I2 compares the resolved compose service with the resolved plan.
- **`COMPUTE_PROVIDER=cuda|cpu` is now a boot error**, recorded above. The
  `.env.example` entry moves to `local|modal|vastai` and the device stays on
  `COMPUTE_GPU`; the two device specs that used the old spelling were repointed at
  `COMPUTE_GPU` by the same card, so their meaning is unchanged.
- **A third writable mount, a writable root, a root uid or a second entrypoint is a
  validation or guard failure**, not a review comment. Adding one is a decision to be
  recorded, not a configuration change.
- **The Modal SDK is a runtime-only dependency of one adapter.** It is not installed
  by `uv sync --frozen`; a host that runs Modal installs it, and the merge gate never
  sees it. Reversal is a superseding record.
- **Cost:** two seams per provider (the plan and the adapter) and an import audit
  that runs two subprocesses. The audit is the price of "the package imports on a
  host with no SDK", which is what makes the merge gate vendor-free.

## Alternatives

### Keep `COMPUTE_PROVIDER` as the device selector and add `COMPUTE_HOST`

- **What it was:** leave `compute_provider: Literal["cuda", "cpu"]` alone and add a
  second key for `local | modal | vastai`.
- **Rejected because:** the card, and OP-171's guard that "switching providers
  changes exactly one environment variable", name `COMPUTE_PROVIDER` as the runtime
  switch. Two keys meaning "where it runs" would make the operator choose twice and
  leave the reserved name doing the less important job. `COMPUTE_GPU` already
  existed for the device question, so the split costs one documented boot error and
  no test meaning.

### One plan model per provider

- **What it was:** `ModalPlan`, `LocalPlan`, `VastaiPlan`, each with its own fields.
- **Rejected because:** the swap is only proven if the two plans are the same shape;
  OP-171's U9 exists to catch a field that is provider-specific by accident. A
  shared frozen model with `extra="forbid"` makes that impossible rather than
  reviewable.

### Import Modal at module scope in the adapter

- **What it was:** `import modal` at the top of `adapters/compute/modal.py`.
- **Rejected because:** the package would then require the SDK on every host,
  including the merge gate and a CPU-only development machine, which is the coupling
  the port exists to remove (`tests/unit/test_package_import.py` already pins the
  import-time rule).

### A rendered command vector instead of a plan

- **What it was:** each adapter renders the provider CLI command (as OP-171 does for
  Vast.ai) and the plan is that string.
- **Rejected for this card:** a command is not assertable without knowing the CLI's
  grammar, and the executor is an operator step, not the worker's. The plan is the
  data; rendering is the provider's own method, which OP-171 adds where it is
  needed.

### Write the grace rule as a boot error instead of a `max()`

- **What it was:** refuse a `COMPUTE_GRACE_SECONDS` below `SHUTDOWN_GRACE_SECONDS`
  at boot.
- **Rejected because:** `SHUTDOWN_GRACE_SECONDS` is legal up to 300 s
  (`tests/unit/test_settings.py`, `BOUNDARY_CASES`), so the refusal would make an
  environment OP-154 accepts unbootable, and the operator's only repair is to raise
  a knob they did not touch. `max()` satisfies "at least the shutdown grace" without
  a new illegal combination.
