# ADR-0015 — The face engine loads once per process and batches one call per image

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-168 |
| Deciders | openpic-worker-coder (implementer), OP-168 RED review |
| Supersedes | — |

## Context

`docs/API Contract.md` §17.2 makes the model set data: a `faceModels` row per
swappable role plus `platformSettings.face.activeSpaceKey`, and §10.3.2 carries the
two model keys on the heartbeat. `docs/CONVENTIONS.md` §7 says the values that change
a matching decision come from that configuration channel, never from the environment,
and §8 forbids a blocking call on the event loop and a pool built per item.

A model is roughly a gigabyte. Loading it per item, or per batch, would put a reload
in front of every face; spawning an executor, a process or a download per item is the
same cost with more moving parts. A swap must also be a data change, so the engine
cannot bake a model key, a width or an index name into the source.

The delivered specs pin the shapes this record covers:
`tests/unit/test_inference_lifecycle.py::TestTheLoadOnceRule` (fifty items, one load,
one resolver read), `tests/unit/test_inference_registry.py` (the set is a pure
function of the two documents) and `tests/conformance/test_inference_port.py` (one
port every backend satisfies).

## Decision

One engine instance per process, built once by `build_engine`
(`src/openpic_worker/adapters/inference/get_engine.py`) from `INFERENCE_BACKEND` and
the device probe.

- `EngineHost` (`src/openpic_worker/inference/lifecycle.py`) resolves the model set
  once through `ModelRegistry`, loads it once, and makes a second `load()` a no-op.
- The registry re-reads `platformSettings` and `faceModels` on every resolve, so a
  promoted `activeSpaceKey` changes the next load with no redeploy and no code change.
  `EngineHost.reload(space_key)` is the only other load in a process.
- Detection is one engine call per image and returns every face it found; embedding
  is one call per face, because the port's pinned signature takes one detection. The
  vendor adapter (if provisioned) runs both on one dedicated single-thread executor
  created with the engine, never on the loop and never one per item.
- The model cache fetches each model once per process and reuses the file across
  restarts (`MODEL_CACHE_DIR`).

## Consequences

- A batch of fifty items costs one resolve, one load and one download per model; a
  per-item resolve or reload is a defect the fifty-item spec measures.
- A promotion is one `reload`, and a failed reload keeps serving the previous set.
- The engine cannot be swapped for another vendor without a new adapter module; the
  ports and every arm stay untouched.
- The worker cannot be scaled by adding an engine per item; capacity is
  `replicas += 1` (conventions §7), one process per GPU.
- Reversal is a code change in the lifecycle, not a configuration change: the record
  is what the specs would have to be rewritten against.

## Alternatives

### Load the model set on every resolve

- **What it was:** call `load` whenever a work item starts, so a promotion is picked
  up immediately.
- **Rejected because:** it puts a model download in front of every face, which is the
  outage the card exists to prevent; the fifty-item spec pins one load for fifty items.

### Build the executor per inference call

- **What it was:** create a `ThreadPoolExecutor` inside `detect`, so the loop is never
  blocked.
- **Rejected because:** a pool per item competes with the deployment's one process per
  GPU and is reported by the shipped AST guard
  (`tests/unit/test_inference_guards.py::TestTheCompetingProcessGuard`).

### Read the model set from the environment

- **What it was:** put `ACTIVE_SPACE_KEY` and the model keys in `Settings`.
- **Rejected because:** conventions §7 makes the channel the only source for a
  matching decision, and `tests/unit/test_config_channel.py` refuses the environment
  spelling outright; a promotion would become a redeploy.
