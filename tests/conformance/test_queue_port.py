"""I4 — the port conformance suite, collected unchanged over both adapters.

Contract: `docs/API Contract.md` §10.4, the queue-swap surface
(``enqueue``/``claim``/``ack``/``nack``), and `docs/CONVENTIONS.md` §7 — a backing
service sits behind a port selected by the environment, so swapping Upstash for
SQS touches one adapter and one setting.

The specs themselves live in `fixtures/queue_contract.py`; this module only
chooses the harnesses, which is the whole claim the card makes: the port is the
only swap surface. The two collected harnesses are

- ``memory`` — the in-memory double a spec substitutes for the broker;
- ``upstash-rest-fake`` — the production adapter over an in-process fake of the
  Upstash REST shim, so its ordering, ack and nack behaviour is measured with
  list semantics instead of a recorded call list.

Both are hermetic: neither opens a socket, and the fake broker's state is what
the specs assert against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from fixtures.queue_builders import broker_harness, memory_harness
from fixtures.queue_contract import QueuePortConformance

if TYPE_CHECKING:
    from collections.abc import Callable

    from fixtures.queue_contract import QueueHarness

pytestmark = pytest.mark.unit

#: The adapters the conformance suite is collected over, and their ids.
BUILDERS: tuple[Callable[[], QueueHarness], ...] = (memory_harness, broker_harness)
BUILDER_IDS = ("memory", "upstash-rest-fake")


@pytest.fixture(params=BUILDERS, ids=BUILDER_IDS)
def build(request: pytest.FixtureRequest) -> Callable[[], QueueHarness]:
    """Return the harness builder of this parametrisation.

    Args:
        request: The fixture request carrying the harness builder.

    Returns:
        The builder the shared suite opens and closes.

    """
    return cast("Callable[[], QueueHarness]", request.param)


class TestQueuePortConformance(QueuePortConformance):
    """I4 — one contract, every adapter: the port is the only swap surface."""
