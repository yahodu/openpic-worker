"""The runtime seams: the clock, randomness, retries and bounded concurrency.

Contract: `docs/CONVENTIONS.md` §3 (time comes from an injected ``Clock`` and
randomness from an injected ``Random``) and §8 (a retry honours its
classification, concurrency is bounded and a crashed task cancels its group).
No module here reads the wall clock, draws from the process-global generator,
or fans out without a bound; ``tests/unit/test_runtime_guards.py`` enforces it.
"""
