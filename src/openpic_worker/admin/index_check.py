"""The read-only index check: the declared index set against the live cluster.

Contract: `docs/CONVENTIONS.md` §7 (the index check is a one-off
``python -m openpic_worker.admin.index_check`` script that never runs at boot)
and the database design's §17.3, which declares the four regular ``imageFaces``
indexes and one Atlas vector index per embedding space, with §21's summary.

The check compares the declaration with the cluster and writes nothing: no index
is created, repaired or dropped and no document is touched, because a check that
repaired would hide the drift it exists to report. A deployment that is not
Atlas cannot answer ``$listSearchIndexes`` at all, so a vector index there is
reported as unsupported rather than missing, which keeps the command useful in
the compose stack and in CI.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openpic_worker.adapters.mongo.admin import (
    read_face_models,
    read_regular_indexes,
    read_search_indexes,
)
from openpic_worker.admin._shared import (
    EXIT_FAILURE,
    EXIT_OK,
    run_admin_command,
)
from openpic_worker.admin.models import IndexCheckReport, IndexSpec
from openpic_worker.config.settings import load_settings
from openpic_worker.contracts.work_items import FaceModelDoc

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import TextIO

    from openpic_worker.adapters.mongo.admin import AdminDatabase
    from openpic_worker.logging.port import Logger

__all__ = ["DECLARED_REGULAR_INDEXES", "main", "run_index_check"]

#: The four regular indexes schema §17.3 declares on ``imageFaces``, in schema
#: order. Each name is the one MongoDB generates from the keys, so the live
#: catalogue can be matched by name.
DECLARED_REGULAR_INDEXES: tuple[IndexSpec, ...] = (
    IndexSpec(name="imageId_1_faceIndex_1", keys=(("imageId", 1), ("faceIndex", 1)), unique=True),
    IndexSpec(name="eventId_1_createdAt_1", keys=(("eventId", 1), ("createdAt", 1))),
    IndexSpec(name="tenantId_1_eventId_1", keys=(("tenantId", 1), ("eventId", 1))),
    IndexSpec(name="eventId_1_spaceKeys_1", keys=(("eventId", 1), ("spaceKeys", 1))),
)


async def run_index_check(
    *,
    database: AdminDatabase,
    face_models: Sequence[FaceModelDoc],
    logger: Logger,
    out: TextIO,
) -> int:
    """Compare the declared index set with the cluster and report the drift.

    Args:
        database: The database handle the catalogue reads go through.
        face_models: The recognition models, each declaring one vector index.
        logger: The port the run's lines are written through.
        out: The stream the report's one JSON line is written to.

    Returns:
        ``0`` when every index is present and matches, ``1`` on drift.

    """
    live = {name: (keys, unique) for name, keys, unique in await read_regular_indexes(database)}
    missing: list[str] = []
    mismatched: list[str] = []
    unsupported: list[str] = []
    checked = 0

    for spec in DECLARED_REGULAR_INDEXES:
        found = live.get(spec.name)
        if found is None:
            missing.append(spec.name)
            continue
        checked += 1
        if found != (spec.keys, spec.unique):
            mismatched.append(spec.name)

    search_indexes = await read_search_indexes(database)
    if search_indexes is None:
        for model in face_models:
            unsupported.append(model.vector_index_name)
            logger.log(
                "warn",
                "admin.index_check.unsupported",
                index=model.vector_index_name,
                reason="the deployment is not Atlas and cannot report a search index",
            )
    else:
        declared = dict(search_indexes)
        for model in face_models:
            vector_fields = declared.get(model.vector_index_name)
            if vector_fields is None:
                missing.append(model.vector_index_name)
                continue
            checked += 1
            if dict(vector_fields).get(model.vector_path) != model.dimensions:
                mismatched.append(model.vector_index_name)

    report = IndexCheckReport(
        ok=not missing and not mismatched,
        checked=checked,
        missing=tuple(missing),
        mismatched=tuple(mismatched),
        unsupported=tuple(unsupported),
    )
    out.write(report.model_dump_json() + "\n")
    logger.info(
        "admin.index_check.done",
        ok=report.ok,
        checked=checked,
        missing=len(missing),
        mismatched=len(mismatched),
        unsupported=len(unsupported),
    )
    return EXIT_OK if report.ok else EXIT_FAILURE


async def _command(
    database: AdminDatabase,
    logger: Logger,
    out: TextIO,
    argv: Sequence[str],
) -> int:
    """Run the check as a process: read the in-service models, then compare.

    Args:
        database: The database handle.
        logger: The process logger.
        out: The stream the report is written to.
        argv: The command line; the check takes no arguments.

    Returns:
        The command's exit code.

    """
    del argv
    models = [FaceModelDoc.model_validate(row) for row in await read_face_models(database)]
    return await run_index_check(database=database, face_models=models, logger=logger, out=out)


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Run the index check as one bounded process.

    Args:
        argv: The command line without the program name; ``None`` reads
            ``sys.argv``.
        env: The environment to validate; ``None`` reads ``os.environ``.

    Returns:
        ``0`` when the index set is as declared, ``1`` on drift, ``2`` when the
        environment is refused.

    """
    return run_admin_command(argv=argv, env=env, command=_command, loader=load_settings)


if __name__ == "__main__":
    raise SystemExit(main())
