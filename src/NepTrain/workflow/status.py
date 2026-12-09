"""Pure read-only workflow status projection (never mutates state or queries Slurm)."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
import shlex
import json
from NepTrain.config.schema import ProjectConfig
from NepTrain import NepTrainError
from NepTrain.runtime.content_addressing import file_sha256
from typing import Any

from NepTrain.config.loader import load_project_config
from .daemon import read_controller_pid
from .state import StageName
from .workspace import WorkflowWorkspace


@dataclass(frozen=True)
class WorkflowStatusReport:
    workflow_id: str
    root: str
    run_state: str
    pause_reason: str | None
    reason: str
    generation: int
    sampling_budget: int
    current_stage: str | None
    controller_pid: int | None
    completed_generations: int
    latest_model: str | None
    latest_train: str | None
    show_history: bool = False
    config_error: str = ""
    verification_errors: list[str] = field(default_factory=list)
    spin: bool = False
    muted_scenarios: list[str] = field(default_factory=list)
    recent_evaluations: list[dict[str, Any]] = field(default_factory=list)
    active_jobs: list[dict[str, Any]] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    task_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_workflow_status(
    workflow_dir: str | Path, *, include_jobs: bool = False, details: bool = False, verify: bool = False
) -> WorkflowStatusReport:
    ws = WorkflowWorkspace.locate(workflow_dir)
    config_error = ""
    try:
        cfg = load_project_config(ws.project_file, resolve_paths=True)
    except (NepTrainError, ValueError, OSError) as exc:
        approved = json.loads((ws.internal_dir / "approved_config.json").read_text())
        approved["labeling"].pop("content_hashes", None)
        cfg = ProjectConfig.from_mapping(approved)
        config_error = str(exc)
    state = ws.state_store.load_state()
    ledger = ws.state_store.load_ledger()
    pid = read_controller_pid(ws)

    evals: list[dict[str, Any]] = []
    verification_errors = []
    def check(key, path, digest):
        try:
            if path.is_file() and file_sha256(path) == digest:
                return
        except OSError as error:
            verification_errors.append(f"{key}: {error}")
            return
        verification_errors.append(f"{key}: {path}")

    manifest = ws.internal_dir / "input-hashes.json"
    if verify and manifest.exists():
        for relative, digest in json.loads(manifest.read_text()).items():
            check(relative, ws.root / relative, digest)
    completed = 0
    for gen_num, rec in sorted(ledger.generations.items()):
        if verify:
            for stage in rec.stages.values():
                for key, digest in stage.artifact_hashes.items():
                    path = Path(stage.artifacts[key])
                    check(f"g{gen_num:03d}/{stage.stage}/{key}", path, digest)
        if rec.complete:
            completed += 1
        ev = rec.stages.get(StageName.EVALUATE.value)
        ds = rec.stages.get(StageName.DATASET.value)
        if ev or ds:
            evals.append(
                {
                    "generation": gen_num,
                    "kind": rec.kind,
                    "dataset_count": (ds.metrics.get("dataset_count") if ds else None),
                    "added_count": (ds.metrics.get("added_count") if ds else None),
                    "metrics": (ev.metrics.get("metrics") if ev else {}),
                    "streak": (ev.metrics.get("streak") if ev else None),
                    "production_ready": (ev.metrics.get("production_ready") if ev else None),
                }
            )

    latest_model = ws.latest_dir / "nep.txt"
    latest_train = ws.latest_dir / "train.xyz"

    actions: list[str] = []
    if state.run_state == "paused":
        if state.pause_reason == "activation_regression":
            actions.append(f"neptrain workflow accept {ws.root}")
            actions.append(f"Edit {ws.project_file} and run: neptrain workflow restart {ws.root} --from train")
        elif state.pause_reason == "budget_exhausted":
            actions.append(
                f"neptrain workflow extend {ws.root} {cfg.workflow.max_model_generations + 1}"
            )
            actions.append(f"neptrain workflow resume {ws.root}")
        elif state.pause_reason == "md_repeated_failure":
            actions.append(f"neptrain workflow resume {ws.root} --release-scenario <scenario_id>")
            actions.append(f"neptrain workflow mute-scenario {ws.root} <scenario_id>")
            actions.append(f"neptrain workflow resume {ws.root}")
        else:
            actions.append(f"Edit {ws.project_file} and run: neptrain workflow resume {ws.root}")
    elif state.run_state == "failed" and state.active_run is not None and any(
        task.status == "failed_runtime" for task in state.active_run.tasks
    ):
        run = state.active_run
        actions.append(
            f"neptrain workflow restart {shlex.quote(str(ws.root))} "
            f"--generation {run.generation} --from {run.stage}"
        )
    elif state.run_state in {"prepared", "stopped", "failed"}:
        actions.append(f"neptrain workflow resume {ws.root}")

    active_jobs: list[dict[str, Any]] = []
    if include_jobs and state.active_run is not None:
        for item in state.active_run.tasks:
            h = item.handle or {}
            active_jobs.append(
                {
                    "generation": state.active_run.generation,
                    "stage": state.active_run.stage,
                    "item_id": item.item_id,
                    "display_name": item.display_name,
                    "target": item.target_name,
                    "job_id": h.get("job_id") or h.get("pid"),
                    "status": item.status,
                    "collected": item.collected,
                    "memory_tier": item.memory_tier,
                    "attempts": item.attempts,
                    "detail": item.detail,
                }
            )

    return WorkflowStatusReport(
        workflow_id=state.workflow_id,
        root=str(ws.root),
        run_state=state.run_state,
        pause_reason=state.pause_reason,
        reason=state.reason,
        generation=state.current_generation,
        sampling_budget=cfg.workflow.max_model_generations,
        current_stage=state.current_stage,
        controller_pid=pid,
        completed_generations=completed,
        latest_model=str(latest_model) if latest_model.exists() else None,
        latest_train=str(latest_train) if latest_train.exists() else None,
        spin=bool(cfg.md.spin),
        muted_scenarios=list(state.muted_scenarios),
        recent_evaluations=evals if details else evals[-5:],
        show_history=details, config_error=config_error, verification_errors=verification_errors,
        active_jobs=active_jobs,
        task_counts=dict(Counter(t.status for t in state.active_run.tasks)) if state.active_run else {},
        next_actions=actions,
    )
