"""High-level workflow lifecycle commands (prepare/start/resume/accept/mute/restart/extend/stop)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import re
import shlex
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any, Callable

from NepTrain.backends.labeling.resource_selection import project_resources
from .material import prepare_material, template_notes
from NepTrain.config.schema import ProjectConfig, validated_poll_interval
from .scenario import plan_generation_attempts
from NepTrain.config.diff import config_with_content_hashes, review_config_changes
from NepTrain.config.loader import (
    load_project_config,
    update_yaml_field_preserving_comments,
)
from NepTrain.runtime.content_addressing import canonical_sha256, file_sha256
from NepTrain.runtime.persistence import atomic_write_json, atomic_write_text, file_lock
from .restart import archive_rewind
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
    archive: str | None = None
    restart_plan: dict[str, Any] = field(default_factory=dict)
    initial_sampling: dict[str, Any] = field(default_factory=dict)
    sampling_preview: list[dict[str, Any]] = field(default_factory=list)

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


def _resource_summary(labeling):
    path = labeling.potcar_manifest_path or labeling.resource_manifest_path
    if not path or not Path(path).is_file():
        return {}
    data = json.loads(Path(path).read_text())
    return {symbol: record.get("path") or ", ".join(v["path"] for v in record.values() if isinstance(v, dict))
            for symbol, record in data.get("elements", {}).items()}


def prepare_workflow(
    project_yaml: str | Path,
    output_dir: str | Path,
    *, initial_training: str | Path | None = None, workflow_id: str | None = None,
) -> LifecycleResult:
    """Create a fresh Layout v5 workspace and freeze initial inputs."""
    cfg = load_project_config(project_yaml, resolve_paths=True)
    if initial_training is not None:
        cfg = replace(cfg, training=replace(cfg.training, initial_path=str(Path(initial_training).resolve())))
    if workflow_id:
        cfg = replace(cfg, workflow=replace(cfg.workflow, id=workflow_id))
    source_digest = canonical_sha256(cfg.to_dict())
    with TemporaryDirectory(prefix="neptrain-prepare-") as cache:
        cfg = prepare_material(cfg, project_yaml, cache)
        attempts, _ = plan_generation_attempts(cfg, generation=1)
        preview = [dict(route=a.route_id, structure=a.structure_name, temperature=a.temperature,
                        steps=a.steps, replica=a.replica,
                        target=cfg.execution.target_for_stage("sampling", route_id=a.route_id).name)
                   for a in attempts]
        ws = WorkflowWorkspace.create(output_dir)
        atomic_write_json(ws.internal_dir / "source.json", {"project": str(Path(project_yaml).resolve()),
                          "config_sha256": source_digest})
        snap = ws.snapshot_initial_inputs(cfg)
    atomic_write_json(ws.internal_dir / "input-hashes.json", {
        str(p.relative_to(ws.root)): file_sha256(p) for p in ws.inputs_dir.rglob("*") if p.is_file()
    })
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
    ws.remember_output(Path(project_yaml).resolve())
    return LifecycleResult(
        workflow_id=snap.workflow.id,
        action="prepare",
        root=str(ws.root),
        run_state=state.run_state,
        generation=1,
        sampling_preview=preview,
        initial_sampling=dict(generation_budget=cfg.workflow.max_model_generations, resources=_resource_summary(resolved_snap.labeling), notes=template_notes(cfg),
                              templates=[r.template_path for r in cfg.sampling.routes],
                              targets={stage: cfg.execution.target_for_stage(stage).name for stage in ("training", "labeling")},
                              trajectories=len(attempts), max_selected=cfg.sampling.selection.max_selected,
                              max_extra_selected=cfg.sampling.selection.max_extra_selected,
                              convergence_enabled=cfg.workflow.convergence is not None),
        detail=f"Prepared Layout v5 workflow at {ws.root}",
    )


def _adopt_project_edits(
    ws: WorkflowWorkspace,
    *,
    allow_protocol_change: bool = False,
    validate_only: bool = False,
    config: ProjectConfig | None = None,
) -> list[dict[str, Any]]:
    """Review and adopt edits made to project.yaml against the approved baseline."""
    state = ws.state_store.load_state()
    ledger = ws.state_store.load_ledger()
    new_cfg = config or load_project_config(ws.project_file, resolve_paths=True)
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
    # Re-resolve an edited selection in an automatically pinned workspace.
    # Use a temporary file for the preview so a rejected edit leaves the snapshot intact.
    replacement = None
    lb = new_cfg.labeling
    if lb.backend in {"vasp", "abacus"}:
        field = "potcar_manifest_path" if lb.backend == "vasp" else "resource_manifest_path"
        pinned = getattr(lb, field)
        old_label = approved.get("labeling", {})
        selection_changed = lb.resources != old_label.get("resources")
        auto_pinned = pinned and re.fullmatch(r"(vasp|abacus)-[0-9a-f]{64}\.json", Path(pinned).name)
        if not pinned or (auto_pinned and selection_changed and pinned == old_label.get(field)):
            with TemporaryDirectory() as temp:
                proposal = replace(new_cfg, labeling=replace(lb, **{field: None}))
                resolved = project_resources(proposal, ws.project_file, cache=temp)
                manifest = Path(getattr(resolved.labeling, field))
                target = ws.inputs_dir / "dft" / field.removesuffix("_path") / manifest.name
                replacement = (field, target, manifest.read_text())
                new_dict["labeling"][field] = str(target)
                new_dict["labeling"]["content_hashes"][field] = file_sha256(manifest)
        elif selection_changed:
            project_resources(new_cfg, ws.project_file)
    diff = review_config_changes(
        approved,
        new_dict,
        has_committed_labels=ledger.has_committed_labels(),
        allow_protocol_change=allow_protocol_change,
    )
    if diff.has_changes and not validate_only:
        if replacement:
            field, target, content = replacement
            atomic_write_text(target, content)
            update_yaml_field_preserving_comments(ws.project_file, ["labeling", field], str(target.relative_to(ws.root)))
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
    initial_training: str | Path | None = None,
    workflow_id: str | None = None,
    prepare_only: bool = False,
    poll_interval: float | None = None,
    foreground: bool = False,
    runtime: WorkflowRuntime | None = None,
    on_prepared: Callable[[LifecycleResult], None] | None = None,
) -> LifecycleResult:
    """Prepare (if given project.yaml) and start a workflow."""
    if poll_interval is not None:
        poll_interval = validated_poll_interval(poll_interval)
    src = Path(target).expanduser().resolve()
    if src.is_file():
        if output_dir is not None:
            out = Path(output_dir).expanduser().resolve()
        else:
            cfg = load_project_config(src, resolve_paths=False)
            out = (src.parent / (workflow_id or cfg.workflow.id)).expanduser().resolve()
        source_file = out / ".neptrain" / "source.json"
        if source_file.is_file():
            provenance = json.loads(source_file.read_text())
            original = load_project_config(src)
            if initial_training:
                original = replace(original, training=replace(original.training, initial_path=str(Path(initial_training).resolve())))
            if workflow_id:
                original = replace(original, workflow=replace(original.workflow, id=workflow_id))
            if provenance.get("project") != str(src):
                raise WorkflowError(f"workspace belongs to another project: {out}")
            workspace = WorkflowWorkspace.locate(out)
            if provenance.get("config_sha256") != canonical_sha256(original.to_dict()):
                changed = [str(src)]
            else:
                changed = workspace.changed_source_inputs(original)
            if changed:
                new_output = out.with_name(out.name + "-new")
                while new_output.exists():
                    new_output = new_output.with_name(new_output.name + "-new")
                args = ["neptrain", "workflow", "run", str(src), "-o", str(new_output)]
                if initial_training:
                    args.extend(["--initial-training", str(initial_training)])
                if workflow_id:
                    args.extend(["--workflow-id", workflow_id])
                raise WorkflowError("Source inputs changed since preparation:\n  " + "\n  ".join(changed)
                                    + f"\nUse the prepared inputs: neptrain workflow run {shlex.quote(str(out))}"
                                    + f"\nPrepare the updated inputs: {shlex.join(args)} --prepare-only")
            workspace.remember_output(src)
            return start_workflow(out, foreground=foreground, prepare_only=prepare_only, runtime=runtime,
                                  poll_interval=poll_interval)
        prep = prepare_workflow(src, out, initial_training=initial_training, workflow_id=workflow_id)
        if prepare_only:
            return prep
        if on_prepared:
            on_prepared(prep)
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

    initial_plan = ({"initial_sampling": prep.initial_sampling, "sampling_preview": prep.sampling_preview}
                    if src.is_file() and on_prepared is None else {})
    if foreground or runtime is not None:
        if runtime is not None:
            final_state = WorkflowController(ws, runtime=runtime).run_until_stop(poll_interval=poll_interval)
        else:
            final_state = run_controller_foreground(ws, poll_interval=poll_interval)
        return LifecycleResult(
            workflow_id=final_state.workflow_id,
            action="run",
            root=str(ws.root),
            run_state=final_state.run_state,
            generation=final_state.current_generation,
            stage=final_state.current_stage,
            detail=final_state.reason,
            **initial_plan,
        )

    pid = spawn_controller_background(ws, poll_interval=poll_interval)
    state = ws.state_store.load_state()
    return LifecycleResult(
        workflow_id=state.workflow_id,
        action="start",
        root=str(ws.root),
        run_state=WorkflowRunState.RUNNING.value,
        generation=state.current_generation,
        stage=state.current_stage,
        controller_pid=pid,
        **initial_plan,
    )


def resume_workflow(
    workflow_dir: str | Path,
    *,
    poll_interval: float | None = None,
    foreground: bool = False,
    allow_protocol_change: bool = False,
    release_scenarios: tuple[str, ...] = (),
    _start_event: str | None = None,
    runtime: WorkflowRuntime | None = None,
) -> LifecycleResult:
    """Adopt any project.yaml edits and resume a paused/stopped/failed workflow."""
    if poll_interval is not None:
        poll_interval = validated_poll_interval(poll_interval)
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
        if release_scenarios:
            ids = set(release_scenarios)
            from .scenario import plan_generation_attempts
            _, known = plan_generation_attempts(load_project_config(ws.project_file), generation=state.current_generation)
            if ids - (set(known) | set(state.muted_scenarios)):
                raise WorkflowError("unknown scenario: " + ", ".join(sorted(ids - set(known) - set(state.muted_scenarios))))
            state.muted_scenarios = [sid for sid in state.muted_scenarios if sid not in ids]
            ledger = ws.state_store.load_ledger()
            current = ledger.get_generation(state.current_generation)
            effective = state.current_generation + int(bool(current and "evaluate" in current.stages))
            ledger.audit_log.append({"action": "release_scenarios", "effective_generation": effective, "scenarios": sorted(ids),
                                     "generation": state.current_generation, "timestamp": utc_now()})
            ws.state_store.save_ledger(ledger)
        start_event = _start_event or ("recovered" if state.run_state == "running" else "resumed")
        state.run_state = WorkflowRunState.RUNNING.value
        state.pause_reason = None
        state.reason = ""
        ws.state_store.save_state(state)

    if foreground or runtime is not None:
        if runtime is not None:
            final_state = WorkflowController(ws, runtime=runtime).run_until_stop(start_event=start_event, poll_interval=poll_interval)
        else:
            final_state = run_controller_foreground(ws, start_event, poll_interval=poll_interval)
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

    pid = spawn_controller_background(ws, start_event, poll_interval=poll_interval)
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
    tasks: str = "failed",
    force: bool = False,
    poll_interval: float | None = None,
    dry_run: bool = False,
    foreground: bool = False,
    allow_protocol_change: bool = False,
    runtime: WorkflowRuntime | None = None,
    executor_factory: Any = None,
) -> LifecycleResult:
    """Rewind the latest generation (or specified generation) to ``from_stage`` and rerun cleanly."""
    if poll_interval is not None:
        poll_interval = validated_poll_interval(poll_interval)
    if tasks not in {"failed", "all"}:
        raise WorkflowError("restart tasks must be failed or all")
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
        changes = _adopt_project_edits(ws, allow_protocol_change=allow_protocol_change, validate_only=True)
        if dry_run:
            later = sorted(g for g in ledger.generations if g > gen)
            active = state.active_run
            jobs = ([dict(item=item.item_id, status=item.status, collected=item.collected,
                          job_id=(item.handle or {}).get("job_id")) for item in active.tasks]
                    if active and (active.generation > gen or
                        (active.generation == gen and active.stage in to_drop)) else [])
            plan = dict(tasks=tasks, force=force, preserved_stages=[s.value for s in seq[:idx]],
                        archived_stages=to_drop, later_generations=later, active_jobs=jobs)
            return LifecycleResult(
                workflow_id=state.workflow_id,
                action="restart-dry-run",
                restart_plan=plan,
                root=str(ws.root),
                run_state=state.run_state,
                generation=gen,
                stage=target_stage.value,
                config_changes=changes,
                detail=(f"Would archive g{gen:03d} stages {', '.join(to_drop)} and later generations {later}. "
                        f"Task policy: {tasks}. Active submissions are reconciled when applied."),
            )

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
                if has_submitting and not force:
                    resolved = ctrl.reconcile_submitting_tasks(state_now)
                    if not resolved and not force:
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
                if has_live and not force:
                    ctrl.cancel_active_jobs(collect_finished=True)
                state_now = ws.state_store.load_state()
                still_active = (
                    state_now.active_run is not None
                    and any(
                        t.status in {"running", "cancelling", "submitting"}
                        and (t.handle is not None or t.status == "submitting")
                        for t in state_now.active_run.tasks
                    )
                )
                if still_active and not force:
                    raise WorkflowError(
                        "cannot restart while remote Slurm cancellation is still unconfirmed; "
                        "retry after scheduler confirms job termination"
                    )


        ledger = ws.state_store.load_ledger()
        rec = ledger.get_generation(gen) or rec
        archive = archive_rewind(ws, state_now, ledger, rec, to_drop, tasks=tasks, changes=changes,
                                 force=force, pre_cancel_state=state.to_dict())

    result = resume_workflow(
        ws.root,
        foreground=foreground,
        allow_protocol_change=allow_protocol_change,
        runtime=runtime,
        _start_event="restarted",
        poll_interval=poll_interval,
    )
    return LifecycleResult(
        workflow_id=result.workflow_id,
        action="restart",
        archive=str(ws.root / archive),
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
