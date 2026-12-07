"""D1 — the provider-swap runbook: one section per seam, exact and reversible.

The card asks for one section per seam, each naming `the exact module, the
environment variable, the conformance suite to run and the rollback`: the log
sink, the broker, the object store, the compute provider and the inference
engine. Each section must also state what does not change, which is the point of
the port (`docs/CONVENTIONS.md` §7: "swapping a vendor touches one adapter and
one `Settings` field").

A seam is checked against the tree: the variable must be a documented template
key and a `Settings` field, the port and adapter modules must exist, and the
conformance suite must be a committed module. The compute section additionally
records Modal as the preferred provider and Vast.ai as the second, and states
that provisioning is an operator action and never something the worker does at
boot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from fixtures.runbook_docs import (
    ENVIRONMENT_TEMPLATE,
    PROVIDER_SWAP_RUNBOOK,
    environment_variables,
    read_document,
    section_containing,
    uppercase_tokens,
)
from openpic_worker.config.settings import Settings

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.docs

#: The settings model module, the one file a swap edits on the configuration side.
SETTINGS_MODULE = "openpic_worker/config/settings.py"


@dataclass(frozen=True)
class Seam:
    """One portable seam: its switch, its port, its adapters and its suite."""

    label: str
    environment: str
    port: str
    adapters: tuple[str, ...]
    conformance: str


#: The five seams the runbook must cover, each checked against a real port, at
#: least one real adapter, and the conformance suite that class owns.
SEAMS = (
    Seam(
        label="log sink",
        environment="LOG_SINK",
        port="openpic_worker/logging/port.py",
        adapters=(
            "openpic_worker/adapters/logging/betterstack.py",
            "openpic_worker/logging/stdout_sink.py",
        ),
        conformance="tests/conformance/test_log_sink.py",
    ),
    Seam(
        label="broker",
        environment="QUEUE_PROVIDER",
        port="openpic_worker/ports/queue.py",
        adapters=(
            "openpic_worker/adapters/queue/upstash.py",
            "openpic_worker/adapters/queue/memory.py",
        ),
        conformance="tests/conformance/test_queue_port.py",
    ),
    Seam(
        label="object store",
        environment="STORAGE_PROVIDER",
        port="openpic_worker/ports/storage.py",
        adapters=(
            "openpic_worker/adapters/storage/s3.py",
            "openpic_worker/adapters/storage/memory.py",
        ),
        conformance="tests/conformance/test_storage.py",
    ),
    Seam(
        label="compute provider",
        environment="COMPUTE_PROVIDER",
        port="openpic_worker/ports/compute.py",
        adapters=(
            "openpic_worker/adapters/compute/modal.py",
            "openpic_worker/adapters/compute/vastai.py",
            "openpic_worker/adapters/compute/local.py",
        ),
        conformance="tests/conformance/test_compute_provider.py",
    ),
    Seam(
        label="inference engine",
        environment="INFERENCE_BACKEND",
        port="openpic_worker/ports/inference.py",
        adapters=(
            "openpic_worker/adapters/inference/onnx.py",
            "openpic_worker/adapters/inference/fake.py",
        ),
        conformance="tests/conformance/test_inference_port.py",
    ),
)

#: The words a rollback is stated with.
_ROLLBACK = re.compile(r"(?i)rollback|roll\s+back|revert")

#: The words a "what does not change" statement is made of.
_UNCHANGED = re.compile(
    r"(?i)does\s+not\s+change|do\s+not\s+change|not\s+change|unchanged|nothing\s+else\s+changes"
)


def _seam_section(text: str, seam: Seam) -> str:
    """Return the runbook section that documents `seam`.

    Args:
        text: The provider-swap runbook.
        seam: The seam being read.

    Returns:
        The sections naming the seam's environment variable, joined.

    """
    return section_containing(text, seam.environment)


class TestSeamSwitches:
    """D1 — every seam names its exact switch, and the switch is real."""

    @pytest.mark.parametrize("seam", SEAMS, ids=[seam.label for seam in SEAMS])
    def test_the_seam_names_its_environment_variable(self, repo_root: Path, seam: Seam) -> None:
        """The variable is the swap; a section that omits it is an investigation."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)

        assert seam.environment in _seam_section(text, seam), (
            f"the {seam.label} section of {PROVIDER_SWAP_RUNBOOK} must name "
            f"`{seam.environment}` under a heading of its own, so the swap is one "
            "variable rather than a search"
        )

    @pytest.mark.parametrize("seam", SEAMS, ids=[seam.label for seam in SEAMS])
    def test_the_seam_variable_is_a_documented_worker_setting(
        self, repo_root: Path, seam: Seam
    ) -> None:
        """A runbook that names an undeclared variable documents a swap that cannot be made."""
        template = (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")
        documented = {entry.name for entry in environment_variables(template) if entry.worker}
        fields = {name.upper() for name in Settings.model_fields}

        assert seam.environment in documented, (
            f"{seam.environment} is named by the {seam.label} section but is not a "
            "`(worker)` key of .env.example (conventions §7)"
        )
        assert seam.environment in fields, (
            f"{seam.environment} must be a Settings field, because a swap touches one "
            "adapter and one Settings field (conventions §7)"
        )

    @pytest.mark.parametrize("seam", SEAMS, ids=[seam.label for seam in SEAMS])
    def test_the_seam_names_its_port_and_an_adapter_module(
        self, repo_root: Path, seam: Seam
    ) -> None:
        """The exact module is the deliverable: a port and the adapter behind it."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)
        section = _seam_section(text, seam)

        assert seam.port in section, (
            f"the {seam.label} section must name the port module `{seam.port}`, so the "
            "reader knows which interface the new adapter implements"
        )
        assert any(adapter in section for adapter in seam.adapters), (
            f"the {seam.label} section must name at least one shipped adapter module "
            f"({' or '.join(seam.adapters)}), so the reader has a worked example"
        )

    @pytest.mark.parametrize("seam", SEAMS, ids=[seam.label for seam in SEAMS])
    def test_the_seam_names_the_conformance_suite_to_run(self, repo_root: Path, seam: Seam) -> None:
        """A swap is proven by the suite that class owns, not by a smoke test."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)
        section = _seam_section(text, seam)

        assert seam.conformance in section, (
            f"the {seam.label} section must name `{seam.conformance}` as the suite that "
            "proves the new adapter, and every step a test covers names that test"
        )
        assert (repo_root / seam.conformance).is_file(), (
            f"`{seam.conformance}` is named by the {seam.label} section but is not "
            "committed; a conformance suite the runbook sends an operator to must exist"
        )


class TestSeamConsequences:
    """D1 — each seam states the rollback and what the swap leaves alone."""

    @pytest.mark.parametrize("seam", SEAMS, ids=[seam.label for seam in SEAMS])
    def test_the_seam_states_its_rollback(self, repo_root: Path, seam: Seam) -> None:
        """A swap without a documented undo is a one-way door."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)
        section = _seam_section(text, seam)

        assert _ROLLBACK.search(section) is not None, (
            f"the {seam.label} section must state the rollback: the value to restore and "
            "what to re-run, so a failed swap is reversible in one step"
        )

    @pytest.mark.parametrize("seam", SEAMS, ids=[seam.label for seam in SEAMS])
    def test_the_seam_states_what_does_not_change(self, repo_root: Path, seam: Seam) -> None:
        """The port's promise is that the pipeline, the contracts and the schema hold."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)
        section = _seam_section(text, seam)

        assert _UNCHANGED.search(section) is not None, (
            f"the {seam.label} section must state what does not change (the pipeline, the "
            "contracts and the database schema); that invariance is the point of the port"
        )


class TestProviderRecommendation:
    """D1 — the compute section records the provider order and who provisions it."""

    def test_the_compute_section_records_modal_first_and_vastai_second(
        self, repo_root: Path
    ) -> None:
        """The preferred provider and its second are a decision, so the runbook states it."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)
        section = _seam_section(text, SEAMS[3])

        assert re.search(r"(?i)modal", section) is not None, (
            "the compute section must name Modal as the preferred provider"
        )
        assert re.search(r"(?i)vast\.?ai", section) is not None, (
            "the compute section must name Vast.ai as the second provider"
        )

    def test_the_compute_section_states_provisioning_is_an_operator_action(
        self, repo_root: Path
    ) -> None:
        """The worker never provisions a provider at boot; the runbook says so."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)
        section = _seam_section(text, SEAMS[3])

        assert re.search(r"(?i)provision", section) is not None, (
            "the compute section must state the provisioning step for each provider"
        )
        assert re.search(r"(?i)operator", section) is not None, (
            "the compute section must say that provisioning is an operator action"
        )
        assert re.search(r"(?i)(never|not).{0,60}boot", section) is not None, (
            "the compute section must state that provisioning never happens at boot; the "
            "worker validates its configuration and claims, it does not rent hardware"
        )


class TestRunbookTruthfulness:
    """D1 — every switch, module and record the runbook names is real."""

    def test_every_variable_the_runbook_names_is_a_documented_key(self, repo_root: Path) -> None:
        """The document's subject is variable names, so an unknown one is a typo."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)
        template = (repo_root / ENVIRONMENT_TEMPLATE).read_text(encoding="utf-8")
        documented = {entry.name for entry in environment_variables(template)}
        unknown = sorted(token for token in uppercase_tokens(text) if token not in documented)

        assert unknown == [], (
            f"{PROVIDER_SWAP_RUNBOOK} names variables .env.example does not declare: "
            f"{unknown}; the reader would set a variable the worker never reads"
        )

    def test_the_runbook_names_the_settings_module_a_swap_edits(self, repo_root: Path) -> None:
        """The configuration half of a swap is one file, and the runbook names it."""
        text = read_document(repo_root, PROVIDER_SWAP_RUNBOOK)

        assert SETTINGS_MODULE in text, (
            f"{PROVIDER_SWAP_RUNBOOK} must name `{SETTINGS_MODULE}`, because the Settings "
            "field is the configuration half of every swap and a later reader needs the "
            "path, not a description of it"
        )
