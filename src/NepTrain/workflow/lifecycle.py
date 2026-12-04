"""High-level workflow lifecycle commands (prepare/start/resume/accept/mute/restart/extend/stop)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any

from NepTrain.config.diff import config_with_content_hashes, review_config_changes
from NepTrain.config.loader import (
    load_project_config,
    update_yaml_field_preserving_comments,
)
from NepTrain.runtime.content_addressing import canonical_sha256
from NepTrain.runtime.persistence import atomic_write_json, atomic_write_text, file_lock
from .controller import WorkflowController
from .daemon import (
    is_controller_running,
    read_controller_pid,
    run_controller_foreground,
    spawn_controller_background,
    stop_controller_process,
)
from .stages import WorkflowRuntime
from .state import (
    ACQUISITION_STAGES,
    FINALIZATION_STAGES,
    GenerationRecord,
    LedgerState,
    PauseReason,
    StageName,
    WorkflowError,
    WorkflowRunState,
    WorkflowState,
    utc_now,
)
from .workspace import WorkflowWorkspace


@dataclass(frozen=True)
class LifecycleResult:
    workflow_id: str
    action: str
    root: str
    run_state: str
    generation: int
    stage: str | None = None
    controller_pid: int | None = None
    config_changes: list[dict[str, Any]] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _approved_config_file(ws: WorkflowWorkspace) -> Path:
    return ws.internal_dir / "approved_config.json"


def _save_approved_config(
    ws: WorkflowWorkspace,
    config_dict: dict[str, Any],
    *,
    preserve_content_hashes: bool = False,
) -> str:
    payload = (
        dict(config_dict)
        if preserve_content_hashes
        else config_with_content_hashes(config_dict, ws.root)
    )
    atomic_write_json(_approved_config_file(ws), payload)
    return canonical_sha256(payload)


def _load_approved_config(ws: WorkflowWorkspace) -> dict[str, Any] | None:
    path = _approved_config_file(ws)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def prepare_workflow(
    project_yaml: str | Path,
    output_dir: str | Path,
) -> LifecycleResult:
    """Create a fresh Layout v5 workspace and freeze initial inputs."""
    cfg = load_project_config(project_yaml, resolve_paths=True)
    ws = WorkflowWorkspace.create(output_dir)
    snap = ws.snapshot_initial_inputs(cfg)
    resolved_snap = load_project_config(ws.project_file, resolve_paths=True)
    cfg_sha = _save_approved_config(ws, resolved_snap.to_dict())

    ledger = LedgerState(workflow_id=snap.workflow.id)
    state = WorkflowState(
        workflow_id=snap.workflow.id,
        run_state=WorkflowRunState.PREPARED.value,
        current_generation=1,
        config_revision=1,
        config_sha256=cfg_sha,
    )
    ws.state_store.save_ledger(ledger)
    ws.state_store.save_state(state)
    return LifecycleResult(
        workflow_id=snap.workflow.id,
        action="prepare",
        root=str(ws.root),
        run_state=state.run_state,
        generation=1,
        detail=f"Prepared Layout v5 workflow at {ws.root}",
    )


def _adopt_project_edits(
    ws: WorkflowWorkspace,
    *,
    allow_protocol_change: bool = False,
) -> list[dict[str, Any]]:
    """Review and adopt edits made to project.yaml against the approved baseline."""
    state = ws.state_store.load_state()
    ledger = ws.state_store.load_ledger()
    new_cfg = load_project_config(ws.project_file, resolve_paths=True)
    new_dict = config_with_content_hashes(new_cfg.to_dict(), ws.root)
    new_sha = canonical_sha256(new_dict)
    if new_sha == state.config_sha256:
        return []

    approved = _load_approved_config(ws)
    if approved is None:
        prev_cfg_path = ws.generation_config_file(max(1, state.current_generation))
        if not prev_cfg_path.is_file() and state.current_generation > 1:
            prev_cfg_path = ws.generation_config_file(state.current_generation - 1)
        approved = (
            config_with_content_hashes(
                load_project_config(prev_cfg_path, resolve_paths=True).to_dict(), ws.root
            )
            if prev_cfg_path.is_file()
            else new_dict
        )
    diff = review_config_changes(
        approved,
        new_dict,
        has_committed_labels=ledger.has_committed_labels(),
        allow_protocol_change=allow_protocol_change,
    )
    if diff.has_changes:
        state.config_revision += 1
        state.config_sha256 = _save_approved_config(
            ws, new_dict, preserve_content_hashes=True
        )
        ledger.audit_log.append(
            {
                "timestamp": utc_now(),
                "action": "config_updated",
                "revision": state.config_revision,
                "changes": diff.to_list(),
            }
        )
        ws.state_store.save_ledger(ledger)
        ws.state_store.save_state(state)
    return diff.to_list()


def start_workflow(
    target: str | Path,
    *,
    output_dir: str | Path | None = None,
    prepare_only: bool = False,
    foreground: bool = False,
    runtime: WorkflowRuntime | None = None,
) -> LifecycleResult:
    """Prepare (if given project.yaml) and start a workflow."""
    src = Path(target).expanduser().resolve()
    if src.is_file():
        if output_dir is not None:
            out = Path(output_dir).expanduser().resolve()
        else:
            cfg = load_project_config(src, resolve_paths=False)
            out = (src.parent / cfg.workflow.id).expanduser().resolve()
        prep = prepare_workflow(src, out)
        if prepare_only:
            return prep
        ws = WorkflowWorkspace.locate(out)
    else:
        ws = WorkflowWorkspace.locate(src)
        if prepare_only:
            state = ws.state_store.load_state()
            return LifecycleResult(
                workflow_id=state.workflow_id,
                action="prepare",
                root=str(ws.root),
                run_state=state.run_state,
                generation=state.current_generation,
            )

    with file_lock(ws.control_lock):
        if is_controller_running(ws):
            raise WorkflowError("workflow controller is already running")
        # Adopt & audit any project.yaml edits made to an existing workspace so
        # `workflow run DIR --foreground` cannot bypass DFT protocol protection!
        changes = _adopt_project_edits(ws, allow_protocol_change=False)
        state = ws.state_store.load_state()
        if state.run_state == WorkflowRunState.COMPLETED.value:
            return LifecycleResult(
                workflow_id=state.workflow_id,
                action="noop",
                root=str(ws.root),
                run_state=state.run_state,
                generation=state.current_generation,
                config_changes=changes,
                detail="Workflow is already completed.",
            )

    if foreground or runtime is not None:
        if runtime is not None:
            final_state = WorkflowController(ws, runtime=runtime).run_until_stop()
        else:
            final_state = run_controller_foreground(ws)
        return LifecycleResult(
            workflow_id=final_state.workflow_id,
            action="run",
            root=str(ws.root),
            run_state=final_state.run_state,
            generation=final_state.current_generation,
            stage=final_state.current_stage,
            detail=final_state.reason,
        )

    pid = spawn_controller_background(ws)
    state = ws.state_store.load_state()
    return LifecycleResult(
        workflow_id=state.workflow_id,
        action="start",
        root=str(ws.root),
        run_state=WorkflowRunState.RUNNING.value,
        generation=state.current_generation,
        stage=state.current_stage,
        controller_pid=pid,
    )


def resume_workflow(
    workflow_dir: str | Path,
    *,
    foreground: bool = False,
    allow_protocol_change: bool = False,
    _start_event: str | None = None,
    runtime: WorkflowRuntime | None = None,
) -> LifecycleResult:
    """Adopt any project.yaml edits and resume a paused/stopped/failed workflow."""
    ws = WorkflowWorkspace.locate(workflow_dir)
    with file_lock(ws.control_lock):
        if is_controller_running(ws):
            raise WorkflowError("workflow controller is already running")
        changes = _adopt_project_edits(ws, allow_protocol_change=allow_protocol_change)
        state = ws.state_store.load_state()
        if state.run_state == WorkflowRunState.COMPLETED.value:
            return LifecycleResult(
                workflow_id=state.workflow_id,
                action="noop",
                root=str(ws.root),
                run_state=state.run_state,
                generation=state.current_generation,
                config_changes=changes,
                detail="Workflow is already completed.",
            )
        if (
            state.pause_reason == PauseReason.SUBMISSION_REJECTED.value
            and state.active_run is not None
        ):
            for task in state.active_run.tasks:
                if task.failure_kind == "permanent_submission_error":
                    task.status = "pending"
                    task.failure_kind = None
                    task.detail = "retrying after user resumed from submission rejection"
        start_event = _start_event or ("recovered" if state.run_state == "running" else "resumed")
        state.run_state = WorkflowRunState.RUNNING.value
        state.pause_reason = None
        state.reason = ""
        ws.state_store.save_state(state)

    if foreground or runtime is not None:
        if runtime is not None:
            final_state = WorkflowController(ws, runtime=runtime).run_until_stop(start_event=start_event)
        else:
            final_state = run_controller_foreground(ws, start_event)
        return LifecycleResult(
            workflow_id=final_state.workflow_id,
            action="resume",
            root=str(ws.root),
            run_state=final_state.run_state,
            generation=final_state.current_generation,
            stage=final_state.current_stage,
            config_changes=changes,
            detail=final_state.reason,
        )

    pid = spawn_controller_background(ws, start_event)
    state = ws.state_store.load_state()
    return LifecycleResult(
        workflow_id=state.workflow_id,
        action="resume",
        root=str(ws.root),
        run_state=WorkflowRunState.RUNNING.value,
        generation=state.current_generation,
        stage=state.current_stage,
        controller_pid=pid,
        config_changes=changes,
    )


def accept_workflow_candidate(
    workflow_dir: str | Path,
    *,
    note: str = "accepted manually by user",
    resume: bool = True,
    foreground: bool = False,
    runtime: WorkflowRuntime | None = None,
) -> LifecycleResult:
    """In-place manual override: activate a rolled-back candidate model and continue."""
    ws = WorkflowWorkspace.locate(workflow_dir)
    with file_lock(ws.control_lock):
        if is_controller_running(ws):
            raise WorkflowError("stop the running controller before calling accept")
        ctrl = WorkflowController(ws, runtime=runtime)
        state = ctrl.accept_candidate(note=note)
    if not resume:
        return LifecycleResult(
            workflow_id=state.workflow_id,
            action="accept",
            root=str(ws.root),
            run_state=state.run_state,
            generation=state.current_generation,
            stage=state.current_stage,
            detail=state.reason,
        )
    return resume_workflow(ws.root, foreground=foreground, runtime=runtime, _start_event="resumed")


def mute_workflow_scenario(
    workflow_dir: str | Path,
    scenario_id: str,
    *,
    note: str = "",
) -> LifecycleResult:
    """Mute one repeatedly failing scenario so the workflow can continue cleanly."""
    ws = WorkflowWorkspace.locate(workflow_dir)
    with file_lock(ws.control_lock):
        if is_controller_running(ws):
            raise WorkflowError("stop the running controller before muting a scenario")
        ctrl = WorkflowController(ws)
        state = ctrl.mute_scenario(scenario_id, note=note)
    return LifecycleResult(
        workflow_id=state.workflow_id,
        action="mute-scenario",
        root=str(ws.root),
        run_state=state.run_state,
        generation=state.current_generation,
        detail=state.reason,
    )


def restart_workflow(
    workflow_dir: str | Path,
    *,
    from_stage: str,
    generation: int | None = None,
    dry_run: bool = False,
    foreground: bool = False,
    allow_protocol_change: bool = False,
    runtime: WorkflowRuntime | None = None,
    executor_factory: Any = None,
) -> LifecycleResult:
    """Rewind the latest generation (or specified generation) to ``from_stage`` and rerun cleanly."""
    target_stage = StageName(from_stage)
    ws = WorkflowWorkspace.locate(workflow_dir)
    with file_lock(ws.control_lock):
        if is_controller_running(ws):
            raise WorkflowError("stop the running controller before restarting a stage")
        state = ws.state_store.load_state()
        ledger = ws.state_store.load_ledger()
        gen = int(generation) if generation is not None else state.current_generation
        rec = ledger.get_generation(gen)
        if rec is None:
            if gen != state.current_generation or state.current_stage is None:
                raise WorkflowError(f"generation g{gen:03d} does not exist in ledger")
            # A generation reaches the ledger when its first stage commits.
            kind = WorkflowController._next_generation_kind(ledger, gen)
            rec = GenerationRecord(generation=gen, kind=kind)
        seq = rec.stage_sequence
        if target_stage not in seq:
            raise WorkflowError(
                f"stage {target_stage.value!r} is not part of g{gen:03d} ({rec.kind})"
            )
        idx = seq.index(target_stage)
        # Refuse jumping ahead past an uncommitted/in-flight earlier stage (e.g. restart --from select
        # while explore is still running/uncommitted)!
        next_uncommitted = rec.next_stage()
        if next_uncommitted is not None and idx > seq.index(next_uncommitted):
            raise WorkflowError(
                f"cannot restart g{gen:03d} from {target_stage.value!r} because earlier stage "
                f"{next_uncommitted.value!r} has not been committed yet"
            )
        if state.active_run is not None and state.active_run.generation == gen:
            active_st = StageName(state.active_run.stage)
            if active_st in seq and idx > seq.index(active_st):
                raise WorkflowError(
                    f"cannot restart g{gen:03d} from {target_stage.value!r} while earlier stage "
                    f"{active_st.value!r} has an active run"
                )
        to_drop = [s.value for s in seq[idx:]]
        if dry_run:
            return LifecycleResult(
                workflow_id=state.workflow_id,
                action="restart-dry-run",
                root=str(ws.root),
                run_state=state.run_state,
                generation=gen,
                stage=target_stage.value,
                detail=f"Would rewind g{gen:03d} and rerun stages: {', '.join(to_drop)}",
            )

        changes = _adopt_project_edits(ws, allow_protocol_change=allow_protocol_change)
        # Cancel/clear any in-flight active_run belonging to dropped stages or newer generations
        # so old label/explore tasks can NEVER be committed as the rewound stage!
        state_now = ws.state_store.load_state()
        if state_now.active_run is not None:
            active_gen = state_now.active_run.generation
            active_stage = state_now.active_run.stage
            if active_gen > gen or (active_gen == gen and active_stage in to_drop):
                ctrl = WorkflowController(ws, runtime=runtime, executor_factory=executor_factory)
                # 1. Reconcile any interrupted claim-before-sbatch submissions FIRST
                #    so an already-accepted Slurm job is never forgotten & duplicated!
                has_submitting = any(
                    t.status == "submitting" and t.handle is None
                    for t in state_now.active_run.tasks
                )
                if has_submitting:
                    resolved = ctrl.reconcile_submitting_tasks(state_now)
                    if not resolved:
                        raise WorkflowError(
                            "cannot restart while interrupted Slurm submission reconciliation "
                            "is unresolved; retry once scheduler is reachable"
                        )
                    state_now = ws.state_store.load_state()
                # 2. Cancel any live/cancelling jobs and confirm terminal state.
                has_live = (
                    state_now.active_run is not None
                    and any(
                        t.status in {"running", "cancelling"} and t.handle is not None
                        for t in state_now.active_run.tasks
                    )
                )
                if has_live:
                    ctrl.cancel_active_jobs()
                state_now = ws.state_store.load_state()
                still_active = (
                    state_now.active_run is not None
                    and any(
                        t.status in {"running", "cancelling", "submitting"}
                        and (t.handle is not None or t.status == "submitting")
                        for t in state_now.active_run.tasks
                    )
                )
                if still_active:
                    raise WorkflowError(
                        "cannot restart while remote Slurm cancellation is still unconfirmed; "
                        "retry after scheduler confirms job termination"
                    )
                state_now.active_run = None
                ws.state_store.save_state(state_now)

        # Drop any generations strictly newer than `gen` plus stages from `target_stage` onward.
        for newer in [g for g in list(ledger.generations) if g > gen]:
            ledger.generations.pop(newer, None)
            shutil.rmtree(ws.generation_dir(newer), ignore_errors=True)
        for st_name in to_drop:
            rec.stages.pop(st_name, None)
            st_dir = ws.stage_dir(gen, st_name)
            shutil.rmtree(st_dir, ignore_errors=True)
        rec.complete = False
        rec.accepted = None
        rec.disposition = None
        gen_cfg = ws.generation_config_file(gen)
        gen_cfg.unlink(missing_ok=True)
        ledger.audit_log.append(
            {
                "timestamp": utc_now(),
                "action": "restart",
                "generation": gen,
                "from_stage": target_stage.value,
                "dropped_stages": to_drop,
            }
        )
        ws.state_store.save_ledger(ledger)

        state = ws.state_store.load_state()
        state.current_generation = gen
        state.current_stage = target_stage.value
        state.active_run = None
        state.run_state = WorkflowRunState.STOPPED.value
        state.pause_reason = None
        state.reason = f"Rewound g{gen:03d} to {target_stage.value}."
        ws.state_store.save_state(state)

    result = resume_workflow(
        ws.root,
        foreground=foreground,
        allow_protocol_change=allow_protocol_change,
        runtime=runtime,
        _start_event="restarted",
    )
    return LifecycleResult(
        workflow_id=result.workflow_id,
        action="restart",
        root=result.root,
        run_state=result.run_state,
        generation=result.generation,
        stage=result.stage,
        controller_pid=result.controller_pid,
        config_changes=changes,
        detail=result.detail,
    )


def extend_workflow(
    workflow_dir: str | Path,
    new_max_generations: int,
) -> LifecycleResult:
    """Increase workflow.max_model_generations while preserving ALL comments in project.yaml."""
    ws = WorkflowWorkspace.locate(workflow_dir)
    with file_lock(ws.control_lock):
        if is_controller_running(ws):
            raise WorkflowError("stop the controller before extending the generation budget")
        cfg = load_project_config(ws.project_file, resolve_paths=True)
        current_budget = cfg.workflow.max_model_generations
        if int(new_max_generations) <= current_budget:
            raise WorkflowError(
                f"new budget ({new_max_generations}) must exceed current budget ({current_budget})"
            )
        update_yaml_field_preserving_comments(
            ws.project_file,
            ("workflow", "max_model_generations"),
            int(new_max_generations),
        )
        state = ws.state_store.load_state()
        # Adopt ONLY the budget increase into approved_config.json!
        # Any other pending edits in project.yaml (e.g. kspacing/DFT protocol)
        # remain unapproved and MUST still pass review_config_changes on resume!
        approved = _load_approved_config(ws)
        if approved is not None:
            approved["workflow"]["max_model_generations"] = int(new_max_generations)
            state.config_sha256 = _save_approved_config(
                ws, approved, preserve_content_hashes=True
            )
        if state.pause_reason == "budget_exhausted":
            state.run_state = WorkflowRunState.STOPPED.value
            state.pause_reason = None
            state.reason = f"Extended budget {current_budget} -> {new_max_generations}; ready to resume."
        ws.state_store.save_state(state)
    return LifecycleResult(
        workflow_id=state.workflow_id,
        action="extend",
        root=str(ws.root),
        run_state=state.run_state,
        generation=state.current_generation,
        detail=f"Extended sampling budget: {current_budget} -> {new_max_generations} (comments preserved)",
    )


def stop_workflow(
    workflow_dir: str | Path,
    *,
    cancel_jobs: bool = True,
    grace_seconds: float = 30.0,
    executor_factory=None,
) -> LifecycleResult:
    """Stop the running controller cleanly under control_lock and optionally cancel active jobs."""
    ws = WorkflowWorkspace.locate(workflow_dir)
    with file_lock(ws.control_lock):
        before = ws.state_store.load_state()
        pid = read_controller_pid(ws)
        if pid is not None:
            atomic_write_text(ws.stop_request, str(pid))
        try:
            stopped = stop_controller_process(ws, grace_seconds=grace_seconds)
        finally:
            ws.stop_request.unlink(missing_ok=True)
        ctrl = WorkflowController(ws, executor_factory=executor_factory)
        try:
            cancelled = ctrl.cancel_active_jobs() if cancel_jobs else 0
            state = ws.state_store.load_state()
            if state.run_state == WorkflowRunState.RUNNING.value or (stopped and state.reason == "stopped by signal"):
                state.run_state = WorkflowRunState.STOPPED.value
                state.reason = "stopped by user"
                ws.state_store.save_state(state)
            parts = ["Controller stopped." if stopped else "Controller was not running."]
            if cancel_jobs:
                parts.append(f"Confirmed cancellations: {cancelled}. Check workflow status --jobs for remaining handles.")
            else:
                parts.append("Kept submitted jobs running (--keep-jobs).")
            if stopped or before.run_state == WorkflowRunState.RUNNING.value or cancelled:
                ctrl.notifier.lifecycle(state, "stopped" if cancel_jobs else "paused (jobs retained)",
                                        " ".join(parts), color="orange")
        except Exception as error:
            ctrl.notifier.lifecycle(ws.state_store.load_state(), "stop incomplete", str(error), color="red")
            raise
        finally:
            ctrl.notifier.close()
    return LifecycleResult(
        workflow_id=state.workflow_id,
        action="stop",
        root=str(ws.root),
        run_state=state.run_state,
        generation=state.current_generation,
        stage=state.current_stage,
        detail=" ".join(parts),
    )
