"""Clean 6-stage active-learning pipeline handlers (train -> explore -> select -> label -> evaluate -> dataset)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from ase import Atoms

from NepTrain.config.schema import ProjectConfig
from NepTrain.workflow.workspace import WorkflowWorkspace


@dataclass(frozen=True)
class StageOutcome:
    artifacts: dict[str, Path] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    pause_reason: str | None = None
    pause_detail: str = ""
    disposition: str | None = None  # continue | finalize | pause


class WorkflowRuntime(Protocol):
    """Pluggable scientific runtime (real backends for production, toy double for smoke)."""

    def train(
        self,
        *,
        config: ProjectConfig,
        train_file: Path,
        work_dir: Path,
        output_model: Path,
        parent_checkpoint: Path | None,
        generation: int,
    ) -> tuple[Path, Path | None, dict[str, Any]]: ...

    def run_md_attempt(
        self,
        *,
        config: ProjectConfig,
        atoms: Atoms,
        model_file: Path,
        work_dir: Path,
        temperature: float,
        pressure_gpa: float,
        steps: int,
        seed: int,
        template_path: Path,
    ) -> dict[str, Any]: ...

    def label_batch(
        self,
        *,
        config: ProjectConfig,
        structures_file: Path,
        work_dir: Path,
        output_file: Path,
    ) -> tuple[Path, int]: ...

    def predict(
        self,
        model_file: Path,
        frames: Sequence[Atoms],
        inference_backend: str = "auto",
    ) -> Mapping[str, Any]: ...

    def descriptors(
        self,
        model_file: Path,
        frames: Sequence[Atoms],
        *,
        reduction: str,
        elements: Sequence[str],
        inference_backend: str = "auto",
    ) -> Any: ...


@dataclass(frozen=True)
class StageContext:
    workspace: WorkflowWorkspace
    config: ProjectConfig
    runtime: WorkflowRuntime
    generation: int
    generation_kind: str  # acquisition | finalization
    config_revision: int
    previous_artifacts: Mapping[str, Path]
    previous_signals: Mapping[str, Any]
    current_artifacts: Mapping[str, Path]
    muted_scenarios: tuple[str, ...] = ()
    consecutive_rollbacks: int = 0
    released_scenarios: tuple[str, ...] = ()
