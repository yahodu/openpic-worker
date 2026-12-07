"""The image this repository ships must build, and the build must run.

Contract: `docs/CONVENTIONS.md` §9 ("

**Least privilege.** The container runs as a non-root uid, with a read-only root
filesystem and **exactly two** writable mounts") and §10's Definition of Done —
`CI /`'s gate must print PASS on the head, so the artefact the repository ships
must be the artefact a check exercised.

This is the daemon half of the pin. Its sibling,
`tests/unit/test_image_build_gate.py`, asserts hermetically that a workflow which
reports on the `pull_request` head runs `docker build` of `./Dockerfile`; this
module runs that build for real and proves the result is a worker image rather
than a layer stack that merely resolved. Measured harm it closes: dependabot PR
#229 bumped the base image past `requires-python` and every gating name on that
head reported SUCCESS while `uv sync --frozen --no-dev` failed inside the image.

The layer is `integration` because the build needs a Docker daemon and pulls the
pinned base images, which the unit layer may not do (conventions §3). Inside this
directory the autouse `compose_services` fixture already skips the module when
the stack is down, and `CI / Integration (compose stack)` is the job that runs
this layer with a daemon and a warm image cache.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.integration

#: The build definition the shipped image is built from, relative to the root.
DOCKERFILE = "Dockerfile"

#: The runtime the compose and local builds install (`.env`/ADR-0016). The GPU
#: extra is `cd.yml`'s build for the GPU hosts, never a pull-request gate.
BUILD_ARGUMENT = "INFERENCE_RUNTIME=cpu"

#: One cold build pulls two pinned base images and two `uv sync` resolutions, so a
#: hang has to be bounded well inside the job's own timeout.
BUILD_TIMEOUT_SECONDS = 900

#: A container start on a built image is a second, so a hang here is a defect.
RUN_TIMEOUT_SECONDS = 120

#: The import that proves the CPU extra installed: `onnxruntime` is the module the
#: `inference` extra carries and the one the inference adapter imports.
RUNTIME_PROBE = "import onnxruntime"

#: How much of a failed command's output a failure message quotes.
FAILURE_TAIL_LINES = 40


@dataclass(frozen=True)
class ImageBuild:
    """The outcome of one `docker build` of the shipped image.

    Attributes:
        tag: The local tag the build was given.
        command: The argument vector, so a failure can print exactly what ran.
        returncode: The build's exit status, ``-1`` when it exceeded the timeout.
        output: The build's stdout and stderr, concatenated.

    """

    tag: str
    command: list[str]
    returncode: int
    output: str


def _tail(output: str) -> str:
    """Return the last lines of a build log, for a failure message.

    Args:
        output: The command's combined stdout and stderr.

    Returns:
        The final ``FAILURE_TAIL_LINES`` lines, newline joined.

    """
    return "\n".join(output.splitlines()[-FAILURE_TAIL_LINES:])


def _require_docker() -> str:
    """Return the docker binary, failing the spec when it is absent.

    The layer already skips without the compose stack, so an absent binary inside
    a running integration job is a broken runner, not a local convenience gap.

    Returns:
        The resolved path of the docker executable.

    """
    docker = shutil.which("docker")

    assert docker is not None, (
        "the integration layer runs where a Docker daemon exists, so the docker binary "
        "must be on PATH; it was not found"
    )
    return docker


@pytest.fixture(scope="module")
def image_build(repo_root: Path) -> Iterator[ImageBuild]:
    """Build the shipped image once for the module, then release the tag.

    The tag carries the process id so two worktrees sharing one daemon do not
    overwrite each other's image mid-run. The tag is removed afterwards without
    judging the removal: a run that failed the build must not be turned into a
    different failure by leftover state, and a runner that cannot remove an image
    still produced the evidence the specs read.

    Args:
        repo_root: The checkout under test, which is the build context.

    Yields:
        The build's outcome, judged by the specs rather than by this fixture.

    """
    docker = _require_docker()
    tag = f"openpic-worker:image-build-pin-{os.getpid()}"
    command = [
        docker,
        "build",
        "--file",
        DOCKERFILE,
        "--build-arg",
        BUILD_ARGUMENT,
        "--tag",
        tag,
        ".",
    ]

    try:
        try:
            result = subprocess.run(
                command,
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=BUILD_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as expired:
            captured = expired.stdout if isinstance(expired.stdout, str) else ""
            yield ImageBuild(
                tag=tag,
                command=command,
                returncode=-1,
                output=f"{captured}\nthe build exceeded {BUILD_TIMEOUT_SECONDS} s and was killed",
            )
            return

        yield ImageBuild(
            tag=tag,
            command=command,
            returncode=result.returncode,
            output=f"{result.stdout}\n{result.stderr}",
        )
    finally:
        subprocess.run(
            [docker, "image", "rm", "--force", tag],
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_SECONDS,
            check=False,
        )


def _require_success(build: ImageBuild) -> None:
    """Fail with the command and the log tail unless the build succeeded.

    Args:
        build: The build under judgement.

    """
    assert build.returncode == 0, (
        "the image this repository ships does not build: a Dockerfile that cannot build "
        "must fail the pull request, not surface on `main` after the merge. "
        f"`{' '.join(build.command)}` exited {build.returncode}; last lines:\n"
        f"{_tail(build.output)}"
    )


def test_the_shipped_dockerfile_builds_the_worker_image(image_build: ImageBuild) -> None:
    """The build the gate runs must exit zero on the shipped build definition."""
    _require_success(image_build)


def test_the_built_image_imports_the_inference_runtime(image_build: ImageBuild) -> None:
    """A build that resolved but ships no runtime, or no working interpreter, is not an image.

    This is the spec that catches the quieter PR #229 shape: ``uv sync`` installs
    an interpreter of its own when the base image's is outside ``requires-python``,
    the build succeeds, and the image's ``python`` then cannot start — the
    ``init_fs_encoding`` failure measured on a ``python:3.13-slim`` base.
    """
    _require_success(image_build)
    docker = _require_docker()

    result = subprocess.run(
        [docker, "run", "--rm", "--entrypoint", "python", image_build.tag, "-c", RUNTIME_PROBE],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_SECONDS,
        check=False,
    )

    assert result.returncode == 0, (
        f"the built image must run `python -c {RUNTIME_PROBE!r}`, which is what the "
        f"`{BUILD_ARGUMENT}` extra installs and the inference adapter imports at runtime. "
        f"A non-zero exit means the image is not runnable — a missing extra, or an "
        f"interpreter the base image does not ship (the PR #229 shape). It exited "
        f"{result.returncode}:\n{_tail(f'{result.stdout}\n{result.stderr}')}"
    )
