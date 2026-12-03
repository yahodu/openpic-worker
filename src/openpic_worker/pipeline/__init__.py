"""The pipeline: the scheduled heartbeat and the work it keeps alive.

Contract: `docs/API Contract.md` §10.3.2 (the heartbeat request and the config
channel its answer carries) and `docs/CONVENTIONS.md` §3 (an injected clock, so a
spec never waits for real time).
"""

from __future__ import annotations
