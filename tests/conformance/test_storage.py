"""I3 — the storage port conformance suite, collected over both adapters.

Contract: the schema's §11.2 (a logical ``locationKey`` resolves to a provider,
bucket and region through configuration, so one adapter swap changes no document)
and `docs/CONVENTIONS.md` §7 (a backing service sits behind a port selected by the
environment).

The specs themselves live in `fixtures/storage_contract.py`; this module only
chooses the harnesses, which is the whole claim the card makes: the port is the
only swap surface, so the memory adapter and the production adapter are proven by
one parametrisation. The two collected harnesses are

- ``memory`` — the in-memory double a spec substitutes for the store;
- ``s3-in-process-store`` — the production adapter over an in-process store served
  through ``respx``, so its signing, streaming and error classification are
  measured at the transport layer with a real ``httpx`` client.

Both are hermetic: neither opens a socket.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast

import pytest
from fixtures.storage_builders import memory_harness, s3_harness
from fixtures.storage_contract import StoragePortConformance

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fixtures.storage_contract import StorageHarness
    from respx import MockRouter

pytestmark = pytest.mark.unit

#: The adapters the conformance suite is collected over, and their ids. The
#: signature is deliberately loose: the memory harness ignores the router a
#: hermetic layer hands it, because it opens no socket.
BUILDERS: tuple[Callable[..., StorageHarness], ...] = (
    memory_harness,
    s3_harness,
)
BUILDER_IDS = ("memory", "s3-in-process-store")


@pytest.fixture(params=BUILDERS, ids=BUILDER_IDS)
def build(
    request: pytest.FixtureRequest, egress_router: MockRouter, tmp_path: Path
) -> Callable[[], StorageHarness]:
    """Return the harness builder of this parametrisation.

    Args:
        request: The fixture request carrying the harness builder.
        egress_router: The ``respx`` router the autouse egress fixture installed.
        tmp_path: The spool root this test downloads into.

    Returns:
        The builder the shared suite opens and closes.

    """
    builder = cast("Callable[..., StorageHarness]", request.param)
    return cast("Callable[[], StorageHarness]", partial(builder, egress_router, tmp_path))


class TestStoragePortConformance(StoragePortConformance):
    """I3 — one contract, every adapter: the port is the only swap surface."""
