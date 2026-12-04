"""The compute port: one plan every runtime renders, and the protocol behind it.

Contract: `docs/CONVENTIONS.md` §7 (the twelve-factor rule that every backing
service — including the GPU host — sits behind a port selected by environment, so
swapping a vendor touches one adapter and one ``Settings`` field), §9 (non-root
uid, a read-only root filesystem, exactly two writable mounts, and no secret in an
image layer or a command line) and
`docs/adr/ADR-0019-the-compute-provider-is-a-port-with-a-pure-plan.md`.

The plan is a pure value derived from ``Settings`` (``compute/plan.py``), so CI can
assert the deployment shape with no credential, no vendor SDK and no socket. The
provider-swap runbook is therefore one environment variable plus one operator
provisioning step: the adapter changes, the plan's shape does not.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "CONTAINER_USER",
    "ENTRYPOINT",
    "ComputeMount",
    "ComputePlan",
    "ComputeProvider",
]

#: The one command that starts the worker, rendered by every provider and matched
#: by the image's ``ENTRYPOINT``. It is defined here exactly once.
ENTRYPOINT: tuple[str, ...] = ("python", "-m", "openpic_worker")

#: The non-root uid:gid every provider runs the container as (conventions §9).
CONTAINER_USER = "10001:10001"

#: The provider names the port is closed over; the device is a separate question.
Providers = Literal["local", "modal", "vastai"]

_MUTABLE_TAG = ":latest"
_MOUNT_COUNT = 2
_ABSOLUTE_PATH_REASON = "must be an absolute container path"
_IMMUTABLE_IMAGE_REASON = "must be a non-empty image reference with an immutable tag"
_MOUNT_COUNT_REASON = "must declare exactly two writable mounts"
_DUPLICATE_MOUNT_REASON = "must not mount two volumes at the same path"
_NESTED_MOUNT_REASON = "must not mount one writable path inside the other"
_READ_ONLY_MOUNT_REASON = "the delivered contract has no read-only mount"
_NAME_ONLY_REASON = "must be the name of an operator-provisioned value, not the value"
_GPU_CLASS_REASON = "must name an accelerator class"
_ENTRYPOINT_REASON = "must start the worker with python"
_FUNCTION_REASON = "must name the provider-side function"
_USER_REASON = "must run as a non-root user"
_READ_ONLY_ROOT_REASON = "the root filesystem must stay read-only"

#: The frozen config, declared as a constant for the reason `contracts/_base.py`
#: states: a type checker that models ``frozen`` statically then refuses the spec
#: that proves immutability by assigning inside ``pytest.raises``. Runtime semantics
#: are unchanged.
_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")


class ComputeMount(BaseModel):
    """One writable mount the container is given (conventions §9)."""

    model_config = _MODEL_CONFIG

    path: Path
    read_only: bool = False

    @field_validator("path")
    @classmethod
    def _must_be_absolute(cls, value: Path) -> Path:
        """Refuse a relative mount path, which resolves against an unknown cwd.

        Args:
            value: The configured container path.

        Returns:
            The unchanged path.

        Raises:
            ValueError: When the path is relative.

        """
        if not value.is_absolute():
            raise ValueError(_ABSOLUTE_PATH_REASON)
        return value


class ComputePlan(BaseModel):
    """The validated single description of one deployment, rendered by any provider.

    The model is the only shape a provider may build from, so an unknown field, a
    mutable image tag, a third mount, a writable root or a root uid is a validation
    error rather than a provider-specific surprise.
    """

    model_config = _MODEL_CONFIG

    provider: Providers
    image: str
    gpu: str
    mounts: tuple[ComputeMount, ...]
    secrets: tuple[str, ...]
    grace_seconds: int = Field(ge=1)
    entrypoint: tuple[str, ...]
    timeout_seconds: int = Field(ge=1)
    retries: int = Field(ge=0)
    concurrency: int = Field(ge=1)
    function: str
    user: str
    root_filesystem_read_only: bool

    def __init__(self, **data: object) -> None:
        """Validate one keyword set into the plan.

        The constructor is typed loosely because a plan is also built from
        heterogeneous mappings (a settings document, a JSON document, a spec's
        override table); every value is validated by the model, so the loose
        annotation costs no runtime check.

        Args:
            **data: The field values to validate.

        """
        super().__init__(**data)

    @field_validator("image")
    @classmethod
    def _must_be_an_immutable_reference(cls, value: str) -> str:
        """Refuse an empty image or a mutable ``:latest`` tag.

        Args:
            value: The image reference the plan deploys.

        Returns:
            The unchanged reference.

        Raises:
            ValueError: When the reference is empty or points at ``:latest``.

        """
        if not value or value.endswith(_MUTABLE_TAG):
            raise ValueError(_IMMUTABLE_IMAGE_REASON)
        return value

    @field_validator("gpu")
    @classmethod
    def _must_name_a_class(cls, value: str) -> str:
        """Refuse an empty accelerator class.

        Args:
            value: The configured GPU class.

        Returns:
            The unchanged class.

        Raises:
            ValueError: When the class is blank.

        """
        if not value.strip():
            raise ValueError(_GPU_CLASS_REASON)
        return value

    @field_validator("mounts")
    @classmethod
    def _must_be_the_two_writable_mounts(
        cls, value: tuple[ComputeMount, ...]
    ) -> tuple[ComputeMount, ...]:
        """Refuse anything but exactly two writable mounts at distinct paths.

        Args:
            value: The declared mounts, in plan order.

        Returns:
            The unchanged mounts.

        Raises:
            ValueError: When there are not two, a path repeats, or one is read-only.

        """
        if len(value) != _MOUNT_COUNT:
            raise ValueError(_MOUNT_COUNT_REASON)
        if len({mount.path for mount in value}) != len(value):
            raise ValueError(_DUPLICATE_MOUNT_REASON)
        if _mounts_nest(value):
            raise ValueError(_NESTED_MOUNT_REASON)
        if any(mount.read_only for mount in value):
            raise ValueError(_READ_ONLY_MOUNT_REASON)
        return value

    @field_validator("secrets")
    @classmethod
    def _must_be_secret_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse an empty list or an entry that carries a value.

        Args:
            value: The operator-provisioned secret names.

        Returns:
            The unchanged names.

        Raises:
            ValueError: When the list is empty or an entry is empty or value-shaped.

        """
        if not value or any(not name.strip() or "=" in name for name in value):
            raise ValueError(_NAME_ONLY_REASON)
        return value

    @field_validator("entrypoint")
    @classmethod
    def _must_start_the_worker(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse an entrypoint that is not the shared python invocation.

        Args:
            value: The entrypoint argument vector.

        Returns:
            The unchanged vector.

        Raises:
            ValueError: When the vector is empty or starts with another program.

        """
        if not value or value[0] != ENTRYPOINT[0]:
            raise ValueError(_ENTRYPOINT_REASON)
        return value

    @field_validator("function")
    @classmethod
    def _must_name_a_function(cls, value: str) -> str:
        """Refuse a blank provider-side function name.

        Args:
            value: The configured function name.

        Returns:
            The unchanged name.

        Raises:
            ValueError: When the name is blank.

        """
        if not value.strip():
            raise ValueError(_FUNCTION_REASON)
        return value

    @field_validator("user")
    @classmethod
    def _must_be_non_root(cls, value: str) -> str:
        """Refuse a root uid, by number or by name.

        Args:
            value: The ``uid:gid`` or user name the container runs as.

        Returns:
            The unchanged user.

        Raises:
            ValueError: When the user part is empty, ``0`` or ``root``.

        """
        user = value.split(":", 1)[0].strip()
        if not user or user in {"0", "root"}:
            raise ValueError(_USER_REASON)
        return value

    @field_validator("root_filesystem_read_only")
    @classmethod
    def _must_be_read_only(cls, value: bool) -> bool:
        """Refuse a writable root filesystem: least privilege forbids it outright.

        Args:
            value: The requested root-filesystem mode.

        Returns:
            The unchanged mode (always ``True``).

        Raises:
            ValueError: When the root filesystem would be writable.

        """
        if not value:
            raise ValueError(_READ_ONLY_ROOT_REASON)
        return value


def _mounts_nest(mounts: tuple[ComputeMount, ...]) -> bool:
    """Report whether one mount path sits inside another.

    Args:
        mounts: The declared mounts, already known to have distinct paths.

    Returns:
        True when one path is a prefix of another, which would let the spool and
        the cache write into each other at runtime.

    """
    paths = [mount.path for mount in mounts]
    return any(
        first.is_relative_to(second) or second.is_relative_to(first)
        for index, first in enumerate(paths)
        for second in paths[index + 1 :]
    )


@runtime_checkable
class ComputeProvider(Protocol):
    """The runtime surface: one name, one plan, and the seven facts it renders."""

    name: str

    def build_image(self) -> str:
        """Return the image reference the provider will run.

        Returns:
            The plan's immutable image reference.

        """
        ...

    def gpu_spec(self) -> str:
        """Return the accelerator class the provider requests.

        Returns:
            The plan's GPU class.

        """
        ...

    def mounts(self) -> tuple[ComputeMount, ...]:
        """Return the writable mounts the provider renders.

        Returns:
            The plan's two mounts, in plan order.

        """
        ...

    def secrets(self) -> tuple[str, ...]:
        """Return the secret names the provider injects.

        Returns:
            The operator-provisioned names, never a value.

        """
        ...

    def entrypoint(self) -> tuple[str, ...]:
        """Return the command the provider starts.

        Returns:
            The shared entrypoint vector.

        """
        ...

    def grace_seconds(self) -> int:
        """Return the time the provider waits before killing the task.

        Returns:
            The plan's grace budget.

        """
        ...

    def plan(self) -> ComputePlan:
        """Return the validated plan every other member is derived from.

        Returns:
            The plan for this provider and configuration.

        """
        ...
