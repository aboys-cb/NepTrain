"""Strong typed persistent state models for Layout v5 workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping
import uuid

from NepTrain import NepTrainError
from NepTrain.runtime.persistence import atomic_write_json, file_lock
from NepTrain.runtime.protocol import TaskHandle


class WorkflowError(RuntimeError, NepTrainError):
    """Raised when workflow state, lifecycle, or stage invariants fail."""


class StageName(str, Enum):
    TRAIN = "train"
    EXPLORE = "explore"
    SELECT = "select"
    LABEL = "label"
    EVALUATE = "evaluate"
    DATASET = "dataset"


ACQUISITION_STAGES: tuple[StageName, ...] = (
    StageName.TRAIN,
    StageName.EXPLORE,
    StageName.SELECT,
    StageName.LABEL,
    StageName.EVALUATE,
    StageName.DATASET,
)

FINALIZATION_STAGES: tuple[StageName, ...] = (
    StageName.TRAIN,
    StageName.EXPLORE,
)

STAGE_DIR_NAMES: dict[StageName, str] = {
    StageName.TRAIN: "01_train",
    StageName.EXPLORE: "02_explore",
    StageName.SELECT: "03_select",
    StageName.LABEL: "04_label",
    StageName.EVALUATE: "05_evaluate",
    StageName.DATASET: "06_dataset",
}


class WorkflowRunState(str, Enum):
    PREPARED = "prepared"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    COMPLETED = "completed"
    FAILED = "failed"


class PauseReason(str, Enum):
    ACTIVATION_REGRESSION = "activation_regression"
    MD_REPEATED_FAILURE = "md_repeated_failure"
    COVERAGE_EXHAUSTED = "coverage_exhausted"
    BUDGET_EXHAUSTED = "budget_exhausted"
    SUBMISSION_REJECTED = "submission_rejected"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class TaskItem:
    """One executable unit inside a StageRun (single or grouped)."""

    item_id: str
    display_name: str
    target_name: str
    bundle_dir: str
    status: str = "pending"  # pending | running | completed | failed_scientific | failed_runtime | cancelled_by_user
    handle: dict[str, Any] | None = None
    collected: bool = False
    memory_tier: int = 0
    attempts: int = 0
    detail: str = ""
    failure_kind: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def task_handle(self) -> TaskHandle | None:
        return TaskHandle.from_mapping(self.handle) if self.handle else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskItem":
        return cls(
            item_id=str(data["item_id"]),
            display_name=str(data.get("display_name", data["item_id"])),
            target_name=str(data["target_name"]),
            bundle_dir=str(data["bundle_dir"]),
            status=str(data.get("status", "pending")),
            handle=dict(data["handle"]) if data.get("handle") else None,
            collected=bool(data.get("collected", False)),
            memory_tier=int(data.get("memory_tier", 0)),
            attempts=int(data.get("attempts", 0)),
            detail=str(data.get("detail", "")),
            failure_kind=str(data["failure_kind"]) if data.get("failure_kind") else None,
            payload=dict(data.get("payload") or {}),
        )


@dataclass
class StageRun:
    """Active in-flight execution for one stage (1 task or N tasks uniformly)."""

    generation: int
    stage: str
    attempt: int = 1
    tasks: list[TaskItem] = field(default_factory=list)
    started_at: str = field(default_factory=utc_now)
    submission_limit: int | None = None
    input_checkpoint_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "stage": self.stage,
            "attempt": self.attempt,
            "started_at": self.started_at,
            "submission_limit": self.submission_limit,
            **({"input_checkpoint_sha256": self.input_checkpoint_sha256} if self.input_checkpoint_sha256 else {}),
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageRun":
        return cls(
            generation=int(data["generation"]),
            stage=str(data["stage"]),
            attempt=int(data.get("attempt", 1)),
            started_at=str(data.get("started_at", utc_now())),
            submission_limit=data.get("submission_limit"),
            input_checkpoint_sha256=data.get("input_checkpoint_sha256"),
            tasks=[TaskItem.from_dict(t) for t in data.get("tasks", ())],
        )


@dataclass
class CommittedStage:
    stage: str
    artifacts: dict[str, str] = field(default_factory=dict)
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    committed_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CommittedStage":
        return cls(
            stage=str(data["stage"]),
            artifacts={str(k): str(v) for k, v in (data.get("artifacts") or {}).items()},
            artifact_hashes={
                str(k): str(v) for k, v in (data.get("artifact_hashes") or {}).items()
            },
            metrics=dict(data.get("metrics") or {}),
            committed_at=str(data.get("committed_at", "")),
        )


@dataclass
class GenerationRecord:
    generation: int
    kind: str = "acquisition"  # acquisition | finalization
    complete: bool = False
    accepted: bool | None = None
    disposition: str | None = None  # continue | finalize | pause
    config_sha256: str = ""
    stages: dict[str, CommittedStage] = field(default_factory=dict)

    @property
    def stage_sequence(self) -> tuple[StageName, ...]:
        return FINALIZATION_STAGES if self.kind == "finalization" else ACQUISITION_STAGES

    def next_stage(self) -> StageName | None:
        for stage in self.stage_sequence:
            if stage.value not in self.stages:
                return stage
        return None

    def all_artifacts(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for stage in self.stage_sequence:
            committed = self.stages.get(stage.value)
            if committed:
                merged.update(committed.artifacts)
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "kind": self.kind,
            "complete": self.complete,
            "accepted": self.accepted,
            "disposition": self.disposition,
            "config_sha256": self.config_sha256,
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GenerationRecord":
        return cls(
            generation=int(data["generation"]),
            kind=str(data.get("kind", "acquisition")),
            complete=bool(data.get("complete", False)),
            accepted=data.get("accepted"),
            disposition=data.get("disposition"),
            config_sha256=str(data.get("config_sha256", "")),
            stages={
                str(k): CommittedStage.from_dict(v)
                for k, v in (data.get("stages") or {}).items()
            },
        )


@dataclass
class LedgerState:
    workflow_id: str
    generations: dict[int, GenerationRecord] = field(default_factory=dict)
    latest_accepted_generation: int | None = None
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    def get_generation(self, gen: int) -> GenerationRecord | None:
        return self.generations.get(int(gen))

    def ensure_generation(self, gen: int, *, kind: str = "acquisition", config_sha256: str = "") -> GenerationRecord:
        rec = self.generations.get(int(gen))
        if rec is None:
            rec = GenerationRecord(generation=int(gen), kind=kind, config_sha256=config_sha256)
            self.generations[int(gen)] = rec
        return rec

    def has_committed_labels(self) -> bool:
        return any(
            StageName.LABEL.value in rec.stages
            and int(rec.stages[StageName.LABEL.value].metrics.get("labeled_count", 0)) > 0
            for rec in self.generations.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": "neptrain.ledger.v5",
            "workflow_id": self.workflow_id,
            "latest_accepted_generation": self.latest_accepted_generation,
            "generations": {str(k): v.to_dict() for k, v in sorted(self.generations.items())},
            "audit_log": list(self.audit_log),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LedgerState":
        return cls(
            workflow_id=str(data["workflow_id"]),
            latest_accepted_generation=(
                int(data["latest_accepted_generation"])
                if data.get("latest_accepted_generation") is not None
                else None
            ),
            generations={
                int(k): GenerationRecord.from_dict(v)
                for k, v in (data.get("generations") or {}).items()
            },
            audit_log=list(data.get("audit_log") or ()),
        )


@dataclass
class WorkflowState:
    workflow_id: str
    run_state: str = WorkflowRunState.PREPARED.value
    pause_reason: str | None = None
    reason: str = ""
    current_generation: int = 1
    current_stage: str | None = None
    active_run: StageRun | None = None
    muted_scenarios: list[str] = field(default_factory=list)
    config_revision: int = 1
    config_sha256: str = ""
    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": "neptrain.state.v5",
            "workflow_id": self.workflow_id,
            "instance_id": self.instance_id,
            "run_state": self.run_state,
            "pause_reason": self.pause_reason,
            "reason": self.reason,
            "current_generation": self.current_generation,
            "current_stage": self.current_stage,
            "active_run": self.active_run.to_dict() if self.active_run else None,
            "muted_scenarios": list(self.muted_scenarios),
            "config_revision": self.config_revision,
            "config_sha256": self.config_sha256,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkflowState":
        return cls(
            workflow_id=str(data["workflow_id"]),
            instance_id=str(data.get("instance_id") or uuid.uuid4().hex[:12]),
            run_state=str(data.get("run_state", WorkflowRunState.PREPARED.value)),
            pause_reason=str(data["pause_reason"]) if data.get("pause_reason") else None,
            reason=str(data.get("reason", "")),
            current_generation=int(data.get("current_generation", 1)),
            current_stage=str(data["current_stage"]) if data.get("current_stage") else None,
            active_run=(
                StageRun.from_dict(data["active_run"])
                if data.get("active_run")
                else None
            ),
            muted_scenarios=[str(s) for s in (data.get("muted_scenarios") or ())],
            config_revision=int(data.get("config_revision", 1)),
            config_sha256=str(data.get("config_sha256", "")),
            updated_at=str(data.get("updated_at", utc_now())),
        )


class StateStore:
    """Sole owner of .neptrain/state.json and .neptrain/ledger.json persistence."""

    def __init__(self, internal_dir: Path) -> None:
        self.internal_dir = internal_dir
        self.state_file = internal_dir / "state.json"
        self.ledger_file = internal_dir / "ledger.json"
        self.lock_file = internal_dir / "locks" / "state.lock"

    def load_state(self) -> WorkflowState:
        if not self.state_file.is_file():
            raise WorkflowError(f"workflow state missing: {self.state_file}")
        return WorkflowState.from_dict(json.loads(self.state_file.read_text(encoding="utf-8")))

    def save_state(self, state: WorkflowState) -> None:
        state.updated_at = utc_now()
        with file_lock(self.lock_file):
            atomic_write_json(self.state_file, state.to_dict())

    def load_ledger(self) -> LedgerState:
        if not self.ledger_file.is_file():
            raise WorkflowError(f"workflow ledger missing: {self.ledger_file}")
        return LedgerState.from_dict(json.loads(self.ledger_file.read_text(encoding="utf-8")))

    def save_ledger(self, ledger: LedgerState) -> None:
        with file_lock(self.lock_file):
            atomic_write_json(self.ledger_file, ledger.to_dict())
