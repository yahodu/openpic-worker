"""The end-to-end layer: journeys that start the shipped worker against the stack.

Contract: `docs/CONVENTIONS.md` §3 — the e2e layer is `pytest` against the
docker-compose stack with a **fake** inference backend, for multi-component
journeys ("enqueue → claim → process → report → observable state").

A module of this layer is a journey, not a unit: it starts a real ``mongod``, a real
Redis, a real object store and a stubbed control plane, seeds the documents the
control plane would have written, starts ``python -m openpic_worker`` and reads back
what the process left behind.
"""
