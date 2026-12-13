"""Unified Layout v5 workflow controller with full Slurm/SSH distributed dispatch.

Supports both:
- **Distributed execution** (Slurm single/array & SSH targets via ``NepTrain.runtime``
  and ``neptrain stage-worker``):
  - Batched ``launch_array`` for ``02_explore`` and ``04_label`` with ``max_concurrent``.
  - Batched ``inspect_many`` / ``collect_many`` / ``cancel_many``.
  - Transient ``ExecutionError`` (SSH exit 255 / Slurm outage) backs off cleanly
    without killing jobs or incrementing lost-job counters.
  - In-session consecutive ``unknown`` counter (never wall-clock persisted across
    stop/resume) prevents false job termination.
  - Universal ``memory_ladder`` OOM escalation on ANY stage whose target configures it.
  - Clean ``cancelled_by_user`` vs ``failed_scientific`` separation so stopping and
    resuming a partially completed ``label`` stage NEVER drops unfinished DFT jobs.
- **Direct local execution** (local ``process`` targets or injected ``ToyRuntime``)
  producing the exact same Layout v5 artifacts and ledger invariants.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import shlex
import shutil
import tempfile
import time
from typing import Any, Callable, Iterable, Iterator, Mapping
import uuid

from NepTrain.config.loader import load_project_config, save_project_config
from NepTrain.config.schema import ConfigError, DEFAULT_PROCESS_LABEL_CONCURRENCY, ExecutionTarget, ProjectConfig
from NepTrain.runtime.bundle import SharedBundleInput, build_task_bundle, load_task_result
from NepTrain.runtime.bundle_recovery import checkpoint_bundles, restore_pending_bundles
from NepTrain.runtime.content_addressing import canonical_sha256, file_sha256
from NepTrain.runtime.executors import build_executor
from NepTrain.runtime.persistence import atomic_copy_file, atomic_write_json
from NepTrain.runtime.protocol import (
    ExecutionError,
    PermanentExecutionError,
    SubmissionDeferred,
    TaskExecutor,
    TaskHandle,
)
from NepTrain.scientific.data import optional_dataset_issue
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from .notifications import WorkflowNotifier
from .restart import restart_source
from .scenario import (
    PlannedAttempt,
    all_active_scenarios_production_ready,
    load_route_structures,
    plan_generation_attempts,
    route_fingerprint,
    update_scenario_progress,
)
from .stages import StageContext, StageOutcome, WorkflowRuntime
from .stages.dataset import run_dataset_stage
from .stages.evaluate import load_predictions_npz, run_evaluate_stage
from .stages.explore import has_trajectory, run_explore_stage, write_candidates
from .stages.label import run_label_stage
from .stages.runtime_adapters import ProductionRuntime
from .stages.select import run_select_stage
from .stages.train import (
    _prepare_training_dataset,
    finalize_train_stage,
    publish_training_plots,
    maybe_reuse_previous_model,
    prepare_effective_train_config,
    run_train_stage,
    training_input_fingerprint,
)
from .state import (
    CommittedStage,
    GenerationRecord,
    LedgerState,
    PauseReason,
    StageName,
    StageRun,
    TaskItem,
    WorkflowError,
    WorkflowRunState,
    WorkflowState,
    utc_now,
)
from .workspace import WorkflowWorkspace


logger = logging.getLogger(__name__)

_STAGE_TO_TARGET_ROLE: dict[StageName, str] = {
    StageName.TRAIN: "training",
    StageName.EXPLORE: "sampling",
    StageName.SELECT: "selection",
    StageName.LABEL: "labeling",
    StageName.EVALUATE: "analysis",
    StageName.DATASET: "analysis",
}

_DISTRIBUTABLE_STAGES = frozenset(
    {
        StageName.TRAIN,
        StageName.EXPLORE,
        StageName.SELECT,
        StageName.LABEL,
        StageName.EVALUATE,
    }
)

_MAX_CONSECUTIVE_UNKNOWN = 6

STAGE_HANDLERS: dict[StageName, Callable[[StageContext], StageOutcome]] = {
    StageName.TRAIN: run_train_stage,
    StageName.EXPLORE: run_explore_stage,
    StageName.SELECT: run_select_stage,
    StageName.LABEL: run_label_stage,
    StageName.EVALUATE: run_evaluate_stage,
    StageName.DATASET: run_dataset_stage,
}


ExecutorFactory = Callable[[ExecutionTarget], TaskExecutor]


def _poll_batches(
    groups: Iterable[tuple[ExecutionTarget, list[TaskItem]]],
) -> Iterator[tuple[ExecutionTarget, list[TaskItem]]]:
    # Bound filesystem probes, SSH argument size, and result collection per request.
    for target, items in groups:
        for start in range(0, len(items), 128):
            yield target, items[start:start + 128]


def _pack_md_by_steps(items: list[TaskItem], width: int) -> list[TaskItem]:
    """Fill same-step groups first, then pack neighboring step counts together."""
    by_steps: dict[int, list[TaskItem]] = {}
    for item in items:
        by_steps.setdefault(item.payload["attempt"]["steps"], []).append(item)
    full_groups = []
    remainder = []
    for steps in sorted(by_steps, reverse=True):
        tasks = by_steps[steps]
        split = len(tasks) - len(tasks) % width
        full_groups.extend(tasks[:split])
        remainder.extend(tasks[split:])
    partial = len(remainder) % width
    if not partial or len(remainder) <= width:
        return full_groups + remainder

    step_counts = [item.payload["attempt"]["steps"] for item in remainder]

    def gap(boundary: int) -> int:
        return step_counts[boundary - 1] - step_counts[boundary]

    # Moving the partial group past one full group changes only their shared boundary.
    # Maximize gaps between groups to minimize the sum of step ranges within groups.
    best_start = best_gain = gain = 0
    for start in range(0, len(remainder) - partial, width):
        gain += gap(start + width) - gap(start + partial)
        if gain > best_gain:
            best_start, best_gain = start + width, gain
    end = best_start + partial
    # Slurm packs by fixed width, so the underfilled group must be submitted last.
    return full_groups + remainder[:best_start] + remainder[end:] + remainder[best_start:end]


class WorkflowController:
    """Drives one Layout v5 workflow through acquisition and finalization generations."""

    def __init__(
        self,
        workspace: WorkflowWorkspace,
        *,
        runtime: WorkflowRuntime | None = None,
        notifier: WorkflowNotifier | None = None,
        executor_factory: ExecutorFactory | None = None,
    ) -> None:
        self.workspace = workspace
        self._custom_runtime = runtime is not None
        self.runtime: WorkflowRuntime = runtime or ProductionRuntime()
        self.config: ProjectConfig = load_project_config(workspace.project_file)
        self.store = workspace.state_store
        self.notifier = notifier or WorkflowNotifier(
            self.config.notifications.feishu, workspace.notification_state
        )
        self._executor_factory = executor_factory
        self._executors: dict[str, TaskExecutor] = {}
        # Strictly in-session counter (never persisted across stop/resume).
        self._unknown_streaks: dict[str, int] = {}
        self._waiting_for_config = False
        self._transport_error = ""
        self._instance_id: str | None = None

    def reload_config(self) -> ProjectConfig:
        self.config = load_project_config(self.workspace.project_file)
        self._executors.clear()
        return self.config

    def _workflow_instance_id(self) -> str:
        if self._instance_id is None:
            try:
                self._instance_id = self.store.load_state().instance_id
            except Exception:
                self._instance_id = uuid.uuid4().hex[:12]
        return self._instance_id

    def _remote_namespace(self) -> str:
        """Instance-isolated remote namespace so two workspaces with the same workflow.id never collide."""
        inst = self._workflow_instance_id()[:8]
        return f"{self.config.workflow.id}-{inst}"

    def _executor_for_target(self, target: ExecutionTarget) -> TaskExecutor:
        key = f"{target.name}:{canonical_sha256(target.to_dict())[:16]}"
        if key not in self._executors:
            if self._executor_factory is not None:
                self._executors[key] = self._executor_factory(target)
            else:
                self._executors[key] = build_executor(
                    target, workflow_id=self._remote_namespace()
                )
        return self._executors[key]

    def _pinned_target_for_item(self, item: TaskItem) -> ExecutionTarget:
        """Resolve the exact ExecutionTarget recorded at submission time (falling back to current config)."""
        snap = item.payload.get("target_snapshot")
        if isinstance(snap, Mapping):
            raw = dict(snap)
            tname = str(raw.pop("name", item.target_name))
            return ExecutionTarget.from_mapping(tname, raw)
        return self.config.execution.targets[item.target_name]

    def _executor_for_item(self, item: TaskItem) -> TaskExecutor:
        return self._executor_for_target(self._pinned_target_for_item(item))

    def _executor(self, target_name: str) -> TaskExecutor:
        return self._executor_for_target(self.config.execution.targets[target_name])

    def _should_dispatch(self, stage: StageName) -> bool:
        if self._custom_runtime or stage not in _DISTRIBUTABLE_STAGES:
            return False
        if self._executor_factory is not None:
            return True
        if stage == StageName.EXPLORE:
            for route in self.config.sampling.routes:
                t = self.config.execution.target_for_stage("sampling", route_id=route.id)
                if t.executor == "slurm" or t.is_remote:
                    return True
            return False
        role = _STAGE_TO_TARGET_ROLE[stage]
        t = self.config.execution.target_for_stage(role)
        return t.executor == "slurm" or t.is_remote

    def _worker_command(self, target: ExecutionTarget, local_bundle: Path) -> str:
        neptrain_cmd = target.command or "neptrain"
        if target.is_remote:
            base = target.work_root or "~/.neptrain-remote"
            remote_bundle = f"{base.rstrip('/')}/{self._remote_namespace()}/tasks/{local_bundle.name}"
            return f"{neptrain_cmd} stage-worker {shlex.quote(remote_bundle)}"
        return f"{neptrain_cmd} stage-worker {shlex.quote(str(local_bundle.resolve()))}"

    def _verify_committed_artifacts(self, rec: GenerationRecord, *, label: str) -> None:
        """Verify committed artifact SHA-256 digests before downstream consumption."""
        for stage_name, committed in rec.stages.items():
            for key, expected_sha in committed.artifact_hashes.items():
                raw_path = committed.artifacts.get(key)
                if not raw_path or not expected_sha:
                    continue
                path = Path(raw_path)
                if not path.is_file():
                    raise WorkflowError(
                        f"Committed artifact missing for {label}.{stage_name}.{key}: {path}"
                    )
                actual_sha = file_sha256(path)
                if actual_sha != expected_sha:
                    raise WorkflowError(
                        f"Committed artifact checksum mismatch for {label}.{stage_name}.{key} "
                        f"({path}): expected {expected_sha}, got {actual_sha}"
                    )
            if stage_name == StageName.TRAIN.value and "active_model" not in committed.artifact_hashes:
                expected_model_sha = str(committed.metrics.get("active_model_sha256") or "")
                raw_model = committed.artifacts.get("active_model")
                if raw_model and len(expected_model_sha) == 64:
                    path = Path(raw_model)
                    if not path.is_file():
                        raise WorkflowError(
                            f"Committed active_model missing for {label}.train: {path}"
                        )
                    actual_sha = file_sha256(path)
                    if actual_sha != expected_model_sha:
                        raise WorkflowError(
                            f"Committed active_model checksum mismatch for {label}.train "
                            f"({path}): expected {expected_model_sha}, got {actual_sha}"
                        )

    def _previous_generation_context(
        self, ledger: LedgerState, generation: int
    ) -> tuple[dict[str, Path], dict[str, Any], int]:
        if generation <= 1:
            return {}, {}, 0
        prev = ledger.get_generation(generation - 1)
        if prev is None:
            return {}, {}, 0
        self._verify_committed_artifacts(prev, label=f"g{prev.generation:03d}")
        artifacts = {k: Path(v) for k, v in prev.all_artifacts().items()}
        signals_stage = prev.stages.get(StageName.DATASET.value)
        signals = dict(signals_stage.metrics) if signals_stage else {}
        train_stage = prev.stages.get(StageName.TRAIN.value)
        if train_stage:
            if "training_input_fingerprint" in train_stage.metrics:
                signals["previous_training_fingerprint"] = train_stage.metrics[
                    "training_input_fingerprint"
                ]
            signals["previous_candidate_activated"] = bool(
                train_stage.metrics.get("candidate_activated", True)
            )
        rollbacks = (
            int(train_stage.metrics.get("consecutive_rollbacks", 0))
            if train_stage
            else 0
        )
        return artifacts, signals, rollbacks

    @staticmethod
    def _next_generation_kind(ledger: LedgerState, generation: int) -> str:
        if generation <= 1:
            return "acquisition"
        prev = ledger.get_generation(generation - 1)
        if prev and prev.disposition == "finalize":
            return "finalization"
        return "acquisition"

    def _commit_stage(
        self,
        ledger: LedgerState,
        rec: GenerationRecord,
        stage: StageName,
        outcome: StageOutcome,
    ) -> None:
        art_paths = {k: str(v) for k, v in outcome.artifacts.items()}
        art_hashes = {
            k: file_sha256(v) for k, v in outcome.artifacts.items() if Path(v).is_file()
        }
        rec.stages[stage.value] = CommittedStage(
            stage=stage.value,
            artifacts=art_paths,
            artifact_hashes=art_hashes,
            metrics=dict(outcome.metrics),
        )
        if outcome.disposition:
            rec.disposition = outcome.disposition
        if rec.next_stage() is None:
            rec.complete = True
            if rec.kind == "finalization":
                final_ok = bool(
                    rec.stages.get(StageName.EXPLORE.value, CommittedStage("explore")).metrics.get(
                        "final_passed", False
                    )
                )
                rec.accepted = final_ok
                if final_ok:
                    ledger.latest_accepted_generation = rec.generation
            else:
                rec.accepted = True
                ledger.latest_accepted_generation = rec.generation
            atomic_write_json(
                self.workspace.generation_dir(rec.generation) / "summary.json",
                rec.to_dict(),
            )
        self.store.save_ledger(ledger)

    # ------------------------------------------------------------------
    # Distributed StageRun preparation & finalization
    # ------------------------------------------------------------------

    def _checkpoint_stage_inputs(self, generation: int, stage: StageName, tasks: list[TaskItem]) -> StageRun:
        path = self.workspace.stage_dir(generation, stage) / "task-inputs.zip"
        _, reusable = restart_source(path.parent, self.workspace.root)
        for task in tasks:
            bundle = Path(task.bundle_dir)
            archived = reusable.get(bundle.name)
            if archived is None:
                continue
            try:
                result, artifacts = load_task_result(archived)
            except PermanentExecutionError:
                continue
            if result["task_id"] != Path(task.bundle_dir).name:
                continue
            if stage == StageName.EXPLORE and (
                not result.get("metrics", {}).get("completed") or not has_trajectory(artifacts.get("trajectory"))
            ):
                continue
            if stage == StageName.LABEL and (
                "labeled" not in artifacts or len(read_structures(artifacts["labeled"], allow_empty=True))
                != task.payload["requested"]
            ):
                continue
            for artifact in artifacts.values():
                atomic_copy_file(artifact, bundle / artifact.relative_to(archived))
            atomic_write_json(bundle / "result.json", result)
            task.status, task.collected = "completed", True
        digest = checkpoint_bundles(path, (Path(task.bundle_dir) for task in tasks))
        return StageRun(generation, stage.value, tasks=tasks, input_checkpoint_sha256=digest)

    def _prepare_stage_run(self, ctx: StageContext, stage: StageName) -> StageRun | StageOutcome:
        """Build content-addressed task bundle(s) for a distributed stage."""
        gen = ctx.generation
        tasks: list[TaskItem] = []

        if stage == StageName.TRAIN:
            stage_dir = self.workspace.stage_dir(gen, StageName.TRAIN)
            train_xyz, train_sha, _ = _prepare_training_dataset(ctx, stage_dir)
            input_fp = training_input_fingerprint(ctx.config, train_sha=train_sha)
            reused = maybe_reuse_previous_model(
                ctx,
                stage_dir=stage_dir,
                train_xyz=train_xyz,
                train_sha=train_sha,
                input_fingerprint=input_fp,
            )
            if reused is not None:
                return reused
            parent_ckpt = ctx.previous_artifacts.get("active_checkpoint")
            has_ckpt = bool(parent_ckpt and parent_ckpt.is_file())
            effective_cfg = prepare_effective_train_config(
                ctx.config, stage_dir, has_parent_checkpoint=has_ckpt
            )
            t = ctx.config.training
            inputs: dict[str, str | Path] = {
                "train.xyz": train_xyz,
                "nep.in": effective_cfg,
            }
            if t.test_path:
                tp = Path(t.test_path)
                issue = optional_dataset_issue(tp, role="training.test_path")
                if issue is not None:
                    logger.warning("%s", issue)
                else:
                    inputs["test.xyz"] = tp
            if t.response_path:
                rp = Path(t.response_path)
                if not rp.is_file():
                    raise WorkflowError(f"configured training.response_path does not exist: {rp}")
                inputs["response.xyz"] = rp
            if t.restart and has_ckpt and parent_ckpt is not None:
                inputs["checkpoint.pt"] = parent_ckpt
            bundle = build_task_bundle(
                self.workspace.tasks_dir,
                kind="stage_train",
                payload={
                    "backend": t.backend,
                    "device": t.device,
                    "torch_backend": t.torch_backend,
                    "precision": t.precision,
                    "use_compile": t.use_compile,
                    "restart": bool(t.restart and has_ckpt),
                    "continue_steps": int(t.restart_steps or 10000),
                    "seed": int(ctx.config.workflow.seed) + gen,
                },
                input_files=inputs,
                extra_id_seed={"generation": gen},
            )
            target = ctx.config.execution.target_for_stage("training")
            tasks.append(
                TaskItem(
                    item_id="train",
                    display_name=f"g{gen:03d}_train",
                    target_name=target.name,
                    bundle_dir=str(bundle.bundle_dir),
                    payload={"train_xyz": str(train_xyz), "train_sha": train_sha},
                )
            )
            return StageRun(generation=gen, stage=stage.value, tasks=tasks)

        if stage == StageName.EXPLORE:
            stage_dir = self.workspace.stage_dir(gen, StageName.EXPLORE)
            is_final = ctx.generation_kind == "finalization"
            if is_final and not ctx.current_artifacts.get("candidate_activated_flag", True):
                return StageOutcome(
                    artifacts={},
                    metrics={"final_passed": False, "workflow_converged": False},
                    pause_reason=PauseReason.ACTIVATION_REGRESSION.value,
                    pause_detail="Finalization training candidate failed activation guard; skipped canary MD.",
                )
            prev_maturity_path = ctx.previous_artifacts.get("maturity")
            prev_history = (
                json.loads(prev_maturity_path.read_text(encoding="utf-8")).get("scenarios", {})
                if prev_maturity_path and prev_maturity_path.is_file()
                else {}
            )
            planned, progress = plan_generation_attempts(
                ctx.config,
                generation=gen,
                history=prev_history, released_scenarios=ctx.released_scenarios,
                muted_scenarios=ctx.muted_scenarios,
                finalization=is_final,
            )
            plan_file = atomic_write_json(
                stage_dir / "plan.json",
                {
                    "generation": gen,
                    "kind": ctx.generation_kind,
                    "attempts": [a.to_dict() for a in planned],
                },
            )
            if not planned and not is_final:
                ready = all_active_scenarios_production_ready(
                    progress, ctx.config, muted_scenarios=ctx.muted_scenarios
                )
                maturity_file = atomic_write_json(
                    stage_dir / "maturity.json",
                    {
                        "generation": gen,
                        "production_ready": ready,
                        "scenarios": {k: v.to_dict() for k, v in progress.items()},
                    },
                )
                paused = [sid for sid, r in progress.items() if r.diagnosis.get("status") == "paused_for_diagnosis"
                          and sid not in ctx.muted_scenarios]
                return StageOutcome(
                    artifacts={"plan": plan_file, "maturity": maturity_file},
                    metrics={"attempt_count": 0, "candidate_count": 0, "production_ready": ready},
                    pause_reason=PauseReason.MD_REPEATED_FAILURE.value if paused else PauseReason.COVERAGE_EXHAUSTED.value,
                    pause_detail=(
                        "Release diagnosed scenarios with --release-scenario: " + ", ".join(paused) if paused
                        else "All active scenarios reached production_ready." if ready
                        else "No active sampling attempts remain in the current configuration."
                    ),
                )
            route_structs = {
                route.id: load_route_structures(route)
                for route in ctx.config.sampling.routes
            }
            tasks_dir = self.workspace.tasks_dir
            tasks_dir.mkdir(parents=True, exist_ok=True)
            with (
                tempfile.TemporaryDirectory(prefix="neptrain-explore-stage-") as structures_dir,
                tempfile.TemporaryDirectory(prefix=".shared-explore-", dir=tasks_dir) as snapshots_dir,
            ):
                snapshots = Path(snapshots_dir)
                active_model = SharedBundleInput.snapshot(
                    ctx.current_artifacts["active_model"], snapshots / "model"
                )
                template_paths = dict.fromkeys(attempt.template_path for attempt in planned)
                templates = {
                    path: SharedBundleInput.snapshot(path, snapshots / f"template-{index}")
                    for index, path in enumerate(template_paths)
                }
                def prepare_attempt(attempt: PlannedAttempt) -> TaskItem:
                    _, seed_atoms = route_structs[attempt.route_id][attempt.structure_index]
                    struct_file = Path(structures_dir) / f"{attempt.attempt_id}.xyz"
                    write_extxyz(struct_file, [seed_atoms])
                    target = ctx.config.execution.target_for_stage("sampling", route_id=attempt.route_id)
                    bundle = build_task_bundle(
                        tasks_dir,
                        kind="stage_explore",
                        recoverable=True,
                        payload={
                            "backend": ctx.config.md.backend,
                            "temperature": attempt.temperature,
                            "pressure_gpa": attempt.pressure_gpa,
                            "steps": attempt.steps,
                            "seed": attempt.seed,
                            "replica": int(attempt.replica),
                            "route_id": attempt.route_id,
                            "route_fingerprint": attempt.route_fingerprint,
                            "spin": ctx.config.md.spin,
                            "inference_backend": ctx.config.md.inference_backend,
                            "mpi_ranks": max(1, int(target.mpi_ranks or 1)),
                            "pre_failure_frames": ctx.config.sampling.candidate_pool.pre_failure_frames,
                            "bad_tail_frames": max(1, ctx.config.sampling.candidate_pool.bad_tail_frames),
                            "health": ctx.config.sampling.candidate_pool.health.__dict__,
                        },
                        input_files={
                            "structure.xyz": struct_file,
                            "nep.txt": active_model,
                            "template.in": templates[attempt.template_path],
                        },
                        extra_id_seed={"attempt_id": attempt.attempt_id},
                    )
                    return TaskItem(
                        item_id=attempt.attempt_id,
                        display_name=attempt.display_name,
                        target_name=target.name,
                        bundle_dir=str(bundle.bundle_dir),
                        payload={"attempt": attempt.to_dict()},
                    )

                # Overlap independent filesystem commits while retaining plan order.
                with ThreadPoolExecutor(max_workers=4) as pool:
                    tasks = list(pool.map(prepare_attempt, planned))
            return self._checkpoint_stage_inputs(gen, stage, tasks)

        if stage == StageName.SELECT:
            from .stages.select import _dft_protocol_context, build_route_seeds

            sel = ctx.config.sampling.selection
            dft_backend, dft_protocols = _dft_protocol_context(ctx)
            seeds_map = build_route_seeds(ctx)
            candidates = ctx.current_artifacts["candidates"]
            # Older committed candidate pools were writable. Seal only our own published file.
            if candidates == self.workspace.stage_dir(gen, StageName.EXPLORE) / "candidates.xyz" and not candidates.is_symlink():
                mode = candidates.stat().st_mode
                if mode & 0o222:
                    candidates.chmod(mode & 0o555)
            tmp_sel = Path(tempfile.mkdtemp(prefix="neptrain-select-stage-"))
            try:
                sel_inputs: dict[str, str | Path | SharedBundleInput] = {
                    "candidates.xyz": SharedBundleInput.from_published(candidates),
                    "train.xyz": SharedBundleInput.from_published(ctx.current_artifacts["train_xyz"]),
                    "nep.txt": ctx.current_artifacts["active_model"],
                }
                seed_keys: list[list[str]] = []
                if seeds_map:
                    seed_list = []
                    for (rfp, ssid), satoms in seeds_map.items():
                        sc = satoms.copy()
                        sc.info["_neptrain_seed_route_fp"] = rfp
                        sc.info["_neptrain_seed_struct_id"] = ssid
                        seed_list.append(sc)
                        seed_keys.append([rfp, ssid])
                    seeds_file = tmp_sel / "seeds.xyz"
                    write_extxyz(seeds_file, seed_list)
                    sel_inputs["seeds.xyz"] = seeds_file
                bundle = build_task_bundle(
                    self.workspace.tasks_dir,
                    kind="stage_select",
                    payload={
                        "max_selected": sel.max_selected,
                        "max_extra_selected": sel.max_extra_selected,
                        "novelty": sel.novelty,
                        "descriptor_reduction": sel.descriptor_reduction,
                        "element_count_quotas": dict(sel.element_count_quotas),
                        "inference_backend": sel.inference_backend or ctx.config.evaluation.inference_backend,
                        "seed": int(ctx.config.workflow.seed) + gen,
                        "compatible_dft_backend": dft_backend,
                        "compatible_dft_protocols": list(dft_protocols),
                        "seed_keys": seed_keys,
                        "seed_route_ids": {route_fingerprint(r): r.id for r in ctx.config.sampling.routes},
                    },
                    input_files=sel_inputs,
                    extra_id_seed={"generation": gen},
                )
            finally:
                shutil.rmtree(tmp_sel, ignore_errors=True)
            target = ctx.config.execution.target_for_stage("selection")
            tasks.append(
                TaskItem(
                    item_id="select",
                    display_name=f"g{gen:03d}_select",
                    target_name=target.name,
                    bundle_dir=str(bundle.bundle_dir),
                )
            )
            return StageRun(generation=gen, stage=stage.value, tasks=tasks)

        if stage == StageName.LABEL:
            stage_dir = self.workspace.stage_dir(gen, StageName.LABEL)
            selected_frames = read_structures(ctx.current_artifacts["selected"], allow_empty=True)
            if not selected_frames:
                labeled_path = write_extxyz(stage_dir / "labeled.xyz", [])
                report_file = atomic_write_json(
                    stage_dir / "report.json",
                    {"generation": gen, "requested_count": 0, "labeled_count": 0, "batches": []},
                )
                return StageOutcome(
                    artifacts={"labeled": labeled_path, "label_report": report_file},
                    metrics={"requested_count": 0, "labeled_count": 0, "failed_batches": 0},
                )
            lb = ctx.config.labeling
            target = ctx.config.execution.target_for_stage("labeling")
            batch_size = max(1, int(lb.structures_per_job))
            tasks_dir = self.workspace.tasks_dir
            tasks_dir.mkdir(parents=True, exist_ok=True)
            with (
                tempfile.TemporaryDirectory(prefix="neptrain-label-stage-") as scratch,
                tempfile.TemporaryDirectory(prefix=".shared-label-", dir=tasks_dir) as snapshots,
            ):
                common_paths = {
                    "input_file": lb.input_path,
                    "manifest.json": lb.potcar_manifest_path or lb.resource_manifest_path,
                    "teacher_model": lb.model_path,
                }
                common = {
                    name: SharedBundleInput.snapshot(path, Path(snapshots) / name)
                    for name, path in common_paths.items() if path and Path(path).is_file()
                }
                for b_idx, start in enumerate(range(0, len(selected_frames), batch_size), start=1):
                    chunk = selected_frames[start : start + batch_size]
                    chunk_file = Path(scratch) / f"batch_{b_idx:03d}.xyz"
                    write_extxyz(chunk_file, chunk)
                    res_dir = target.labeling_resource_path or lb.resource_path
                    bundle = build_task_bundle(
                        self.workspace.tasks_dir,
                        kind="stage_label",
                        recoverable=True,
                        payload={
                            "backend": lb.backend,
                            "resource_dir": str(res_dir) if res_dir else None,
                            "kpoint_mode": lb.kpoint_mode,
                            "kpoints": list(lb.kpoints) if lb.kpoints else None,
                            "kspacing": lb.kspacing,
                            "gamma_centered": lb.gamma_centered,
                            "constrained_elements": list(lb.constrained_elements),
                            "hubbard": lb.hubbard,
                            "model_name": lb.model_name,
                            "runner": lb.runner,
                            "device": lb.device,
                            "precision": lb.precision,
                            "n_cpu": max(1, int(target.cpus_per_task or 1)),
                        },
                        input_files={"structures.xyz": chunk_file, **common},
                        extra_id_seed={"generation": gen, "batch": b_idx},
                    )
                    provenance = [
                        {
                            k: f.info[k]
                            for k in ("route_id", "scenario_id", "attempt_id", "scenario_attempt_id")
                            if k in f.info
                        }
                        for f in chunk
                    ]
                    tasks.append(
                        TaskItem(
                            item_id=f"batch_{b_idx:03d}",
                            display_name=f"batch_{b_idx:03d}",
                            target_name=target.name,
                            bundle_dir=str(bundle.bundle_dir),
                            payload={
                                "batch": b_idx,
                                "requested": len(chunk),
                                "provenance": provenance,
                            },
                        )
                    )
            return self._checkpoint_stage_inputs(gen, stage, tasks)

        if stage == StageName.EVALUATE:
            labeled_path = ctx.current_artifacts["labeled"]
            labeled_frames = read_structures(labeled_path, allow_empty=True)
            if not labeled_frames:
                return run_evaluate_stage(ctx)
            bundle = build_task_bundle(
                self.workspace.tasks_dir,
                kind="stage_evaluate",
                payload={
                    "inference_backend": ctx.config.evaluation.inference_backend,
                },
                input_files={
                    "labeled.xyz": labeled_path,
                    "nep.txt": ctx.current_artifacts["active_model"],
                },
                extra_id_seed={"generation": gen},
            )
            target = ctx.config.execution.target_for_stage("analysis")
            tasks.append(
                TaskItem(
                    item_id="evaluate",
                    display_name=f"g{gen:03d}_evaluate",
                    target_name=target.name,
                    bundle_dir=str(bundle.bundle_dir),
                )
            )
            return StageRun(generation=gen, stage=stage.value, tasks=tasks)

        raise WorkflowError(f"stage {stage.value!r} is not distributable")

    def _finalize_stage_run(self, ctx: StageContext, run: StageRun) -> StageOutcome:
        """Assemble verified collected bundles into clean Layout v5 stage outputs."""
        stage = StageName(run.stage)
        gen = run.generation
        stage_dir = self.workspace.stage_dir(gen, stage)

        if stage == StageName.TRAIN:
            item = run.tasks[0]
            if not item.collected:
                raise WorkflowError(f"g{gen:03d} train failed: {item.detail}")
            res_meta, artifacts = load_task_result(item.bundle_dir)
            self.workspace.link_run(gen, stage, Path(item.bundle_dir) / "output")
            publish_training_plots(stage_dir / "plots", artifacts)
            return finalize_train_stage(
                ctx,
                stage_dir=stage_dir,
                train_xyz=Path(item.payload["train_xyz"]),
                train_sha=str(item.payload["train_sha"]),
                candidate_model_path=artifacts["model"],
                trained_ckpt=artifacts.get("checkpoint"),
                train_metrics=res_meta.get("metrics") or {},
                loss_file=artifacts.get("loss"),
            )

        if stage == StageName.EXPLORE:
            is_final = ctx.generation_kind == "finalization"
            prev_maturity_path = ctx.previous_artifacts.get("maturity")
            prev_history = (
                json.loads(prev_maturity_path.read_text(encoding="utf-8")).get("scenarios", {})
                if prev_maturity_path and prev_maturity_path.is_file()
                else {}
            )
            _, progress = plan_generation_attempts(
                ctx.config,
                generation=gen,
                history=prev_history, released_scenarios=ctx.released_scenarios,
                muted_scenarios=ctx.muted_scenarios,
                finalization=is_final,
            )
            attempts_report: list[dict[str, Any]] = []
            for item in run.tasks:
                attempt = dict(item.payload["attempt"])
                run_link = self.workspace.link_run(
                    gen, stage, Path(item.bundle_dir) / "output", run_name=item.display_name
                )
                metrics = {}
                completed = False
                failure_reason = item.detail
                traj_file: Path | None = None
                if item.collected:
                    res_meta, artifacts = load_task_result(item.bundle_dir)
                    metrics = res_meta.get("metrics") or {}
                    completed = bool(metrics.get("completed", False))
                    failure_reason = str(metrics.get("failure_reason", "") or "")
                    traj_file = artifacts.get("trajectory")
                    if completed and not has_trajectory(traj_file):
                        completed = False
                        failure_reason = "missing or empty MD trajectory"
                attempts_report.append(
                    {
                        **attempt,
                        "run_dir": str(run_link.relative_to(self.workspace.root)),
                        "completed": completed,
                        "failure_reason": failure_reason,
                        "diagnostic": metrics.get("diagnostic", {}),
                        "trajectory_file": str(traj_file) if traj_file else None,
                    }
                )

            plan_file = stage_dir / "plan.json"
            attempts_file = atomic_write_json(
                stage_dir / "attempts.json", {"generation": gen, "attempts": attempts_report}
            )
            if is_final:
                checks = []
                all_ok = bool(attempts_report)
                for row in attempts_report:
                    rec = progress.get(row["scenario_id"])
                    certified = bool(rec and rec.certified_model_sha256)
                    ok = bool(row["completed"]) and certified
                    if not ok:
                        all_ok = False
                    checks.append(
                        {
                            "scenario_id": row["scenario_id"],
                            "completed": bool(row["completed"]),
                            "certified": certified,
                            "passed": ok,
                        }
                    )
                final_file = atomic_write_json(
                    stage_dir / "final_checks.json", {"passed": all_ok, "checks": checks}
                )
                return StageOutcome(
                    artifacts={"plan": plan_file, "attempts": attempts_file, "final_checks": final_file},
                    metrics={"attempt_count": len(attempts_report), "final_passed": all_ok, "workflow_converged": all_ok},
                    disposition="finalize",
                )
            candidates_file = stage_dir / "candidates.xyz"
            candidate_count = write_candidates(candidates_file, attempts_report, ctx.config.sampling.excluded_compositions)
            failure_checked, diagnosis_needed = update_scenario_progress(
                progress,
                attempts_report,
                active_model_sha256=str(ctx.current_artifacts.get("active_model_sha256") or ""),
                config=ctx.config,
                evidence_accepted=False,
            )
            baseline_file = atomic_write_json(
                stage_dir / "maturity_baseline.json",
                {
                    "generation": gen,
                    "diagnosis_needed": diagnosis_needed,
                    "scenarios": {k: v.to_dict() for k, v in failure_checked.items()},
                },
            )
            return StageOutcome(
                artifacts={
                    "plan": plan_file,
                    "attempts": attempts_file,
                    "candidates": candidates_file,
                    "maturity_baseline": baseline_file,
                },
                metrics={
                    "attempt_count": len(attempts_report),
                    "completed_attempts": sum(1 for r in attempts_report if r["completed"]),
                    "all_md_completed": all(r["completed"] for r in attempts_report),
                    "candidate_count": candidate_count,
                    "diagnosis_needed": diagnosis_needed,
                },
                pause_reason=PauseReason.MD_REPEATED_FAILURE.value if diagnosis_needed else None,
                pause_detail=(
                    f"Scenario(s) repeatedly failed MD: {', '.join(diagnosis_needed)}"
                    if diagnosis_needed
                    else ""
                ),
            )

        if stage == StageName.SELECT:
            item = run.tasks[0]
            if not item.collected:
                raise WorkflowError(f"g{gen:03d} select failed: {item.detail}")
            res_meta, artifacts = load_task_result(item.bundle_dir)
            self.workspace.link_run(gen, stage, Path(item.bundle_dir) / "output")
            sel_dst = atomic_copy_file(artifacts["selected"], stage_dir / "selected.xyz")
            rep_dst = atomic_copy_file(artifacts["report"], stage_dir / "report.json")
            out_arts: dict[str, Path] = {"selected": sel_dst, "select_report": rep_dst}
            if "coverage" in artifacts:
                out_arts["coverage"] = atomic_copy_file(
                    artifacts["coverage"], stage_dir / "coverage.npz"
                )
            if "pca_chart" in artifacts:
                out_arts["pca_chart"] = atomic_copy_file(
                    artifacts["pca_chart"], stage_dir / "plots" / "selection-pca.png"
                )
            return StageOutcome(artifacts=out_arts, metrics=dict(res_meta.get("metrics") or {}))

        if stage == StageName.LABEL:
            all_labeled = []
            batches_report: list[dict[str, Any]] = []
            failed_batches = 0
            for item in run.tasks:
                run_link = self.workspace.link_run(
                    gen, stage, Path(item.bundle_dir) / "output", run_name=item.display_name
                )
                if item.collected:
                    _, artifacts = load_task_result(item.bundle_dir)
                    frames = read_structures(artifacts["labeled"], allow_empty=True)
                    for prov, frame in zip(item.payload.get("provenance") or (), frames):
                        for k, v in prov.items():
                            frame.info.setdefault(k, v)
                    all_labeled.extend(frames)
                    batches_report.append(
                        {
                            "batch": item.payload["batch"],
                            "requested": item.payload["requested"],
                            "labeled": len(frames),
                            "status": "completed",
                            "run_dir": str(run_link.relative_to(self.workspace.root)),
                        }
                    )
                else:
                    failed_batches += 1
                    batches_report.append(
                        {
                            "batch": item.payload["batch"],
                            "requested": item.payload["requested"],
                            "labeled": 0,
                            "status": item.status,
                            "error": item.detail,
                            "run_dir": str(run_link.relative_to(self.workspace.root)),
                        }
                    )
            labeled_path = write_extxyz(stage_dir / "labeled.xyz", all_labeled)
            report_file = atomic_write_json(
                stage_dir / "report.json",
                {
                    "generation": gen,
                    "requested_count": sum(int(t.payload["requested"]) for t in run.tasks),
                    "labeled_count": len(all_labeled),
                    "failed_batches": failed_batches,
                    "batches": batches_report,
                },
            )
            return StageOutcome(
                artifacts={"labeled": labeled_path, "label_report": report_file},
                metrics={
                    "requested_count": sum(int(t.payload["requested"]) for t in run.tasks),
                    "labeled_count": len(all_labeled),
                    "failed_batches": failed_batches,
                },
            )

        if stage == StageName.EVALUATE:
            item = run.tasks[0]
            if not item.collected:
                raise WorkflowError(f"g{gen:03d} evaluate failed: {item.detail}")
            _, artifacts = load_task_result(item.bundle_dir)
            self.workspace.link_run(gen, stage, Path(item.bundle_dir) / "output")
            predictions = load_predictions_npz(artifacts["predictions"])
            return run_evaluate_stage(ctx, precomputed_predictions=predictions)

        raise WorkflowError(f"cannot finalize unknown distributed stage: {run.stage}")

    def reconcile_submitting_tasks(self, state: WorkflowState) -> bool:
        """Reconcile any claim-before-sbatch ``submitting`` tasks via scheduler query.

        Returns True iff every ``submitting`` task was resolved (either adopted into
        ``running`` with a full handle including ``remote_bundle``, or confirmed absent
        in the scheduler and returned to ``pending``). Returns False if any scheduler
        query failed transiently so callers never double-submit or drop in-flight jobs.
        """
        run = state.active_run
        if run is None:
            return True
        all_resolved = True
        for item in run.tasks:
            if item.status == "submitting" and item.handle is None:
                target = self._pinned_target_for_item(item)
                executor = self._executor_for_target(target)
                tag = str(item.payload.get("submission_tag") or "")
                arr_idx = item.payload.get("array_index")
                bpath = Path(item.bundle_dir)
                reconciled_id = None
                adopted_handle: TaskHandle | None = None
                if tag and hasattr(executor, "find_job_by_name"):
                    try:
                        import inspect as _inspect

                        sig = _inspect.signature(executor.find_job_by_name)
                        if "array_index" in sig.parameters:
                            reconciled_id = executor.find_job_by_name(
                                tag, array_index=int(arr_idx) if arr_idx is not None else None
                            )
                        else:
                            reconciled_id = executor.find_job_by_name(tag)
                    except ExecutionError as error:
                        self._transport_error = f"{target.name}: {error}"
                        logger.warning(
                            "Cannot reconcile submitting task %s yet: %s", item.item_id, error
                        )
                        all_resolved = False
                        continue
                elif hasattr(executor, "reconcile_bundle"):
                    try:
                        remote_bundle = item.payload.get("remote_bundle")
                        if not remote_bundle and target.is_remote and hasattr(executor, "transport"):
                            remote_bundle = executor.transport.remote_bundle_path(
                                bpath, self._remote_namespace()
                            )
                        adopted_handle = executor.reconcile_bundle(
                            bpath,
                            remote_bundle=str(remote_bundle) if remote_bundle else None,
                            memory_tier=item.memory_tier,
                        )
                    except ExecutionError as error:
                        self._transport_error = f"{target.name}: {error}"
                        logger.warning(
                            "Cannot reconcile submitting process task %s yet: %s",
                            item.item_id,
                            error,
                        )
                        all_resolved = False
                        continue
                if adopted_handle is not None:
                    item.handle = adopted_handle.to_dict()
                    item.status = "running"
                    item.detail = (
                        f"reconciled interrupted process submission "
                        f"(pid {adopted_handle.pid})"
                        if adopted_handle.pid is not None
                        else "reconciled interrupted process submission"
                    )
                elif reconciled_id:
                    remote_bundle = item.payload.get("remote_bundle")
                    if not remote_bundle and target.is_remote and hasattr(executor, "transport"):
                        remote_bundle = executor.transport.remote_bundle_path(
                            bpath, self._remote_namespace()
                        )
                    item.handle = TaskHandle(
                        task_id=bpath.name,
                        executor=target.executor,
                        target_name=target.name,
                        local_bundle=str(bpath),
                        remote_bundle=str(remote_bundle) if remote_bundle else None,
                        job_id=reconciled_id,
                        host=target.host,
                        memory_tier=item.memory_tier,
                    ).to_dict()
                    item.status = "running"
                    item.detail = f"reconciled interrupted submission (job {reconciled_id})"
                else:
                    # Confirmed not running on target/scheduler -> safe to retry submission.
                    item.status = "pending"
                self.store.save_state(state)
        return all_resolved

    def _tick_active_run(
        self, state: WorkflowState, ctx: StageContext, *, freshly_prepared: bool = False
    ) -> StageOutcome | None:
        """Advance an in-flight distributed StageRun by one non-blocking poll/launch tick."""
        run = state.active_run
        assert run is not None
        stage = StageName(run.stage)

        # 0. Reconcile any interrupted submissions (claim-before-sbatch) before launching!
        self.reconcile_submitting_tasks(state)

        # 1. Launch any pending or user-cancelled tasks (NEVER drop cancelled_by_user tasks!).
        launchable_by_target: dict[str, list[TaskItem]] = {}
        for item in run.tasks:
            if not item.collected and item.status in {"pending", "cancelled_by_user"}:
                launchable_by_target.setdefault(item.target_name, []).append(item)

        if run.input_checkpoint_sha256 and launchable_by_target and not freshly_prepared:
            restore_pending_bundles(
                self.workspace.stage_dir(run.generation, stage) / "task-inputs.zip",
                run.input_checkpoint_sha256,
                (Path(item.bundle_dir) for items in launchable_by_target.values() for item in items),
            )

        inst_prefix = self._workflow_instance_id()[:8]
        remote_ns = self._remote_namespace()

        label_limit = self.config.labeling.max_concurrent
        if label_limit is None:
            # Slurm schedules the full group. Process workers still share host resources.
            label_target = self.config.execution.target_for_stage("labeling")
            label_limit = DEFAULT_PROCESS_LABEL_CONCURRENCY if label_target.executor == "process" else len(run.tasks)
        slots = label_limit - sum(
            t.status in {"running", "submitting", "cancelling"} for t in run.tasks
        )
        for target_name, items in launchable_by_target.items():
            if stage == StageName.LABEL:
                if slots <= 0:
                    break
                # One homogeneous array enforces its own limit through Slurm %N.
                # For overlapping arrays or individual launches, reserve actual slots.
                target = self.config.execution.targets[target_name]
                if (slots < label_limit or len(launchable_by_target) > 1
                        or not hasattr(self._executor_for_target(target), "launch_array")
                        or len({t.memory_tier for t in items}) > 1):
                    items = items[:slots]
            if run.submission_limit:
                items = items[:run.submission_limit]
            slots -= len(items)
            target = self.config.execution.targets[target_name]
            target_snapshot = {"name": target.name, **target.to_dict()}
            executor = self._executor_for_target(target)
            try:
                if (
                    len(items) > 1
                    and hasattr(executor, "launch_array")
                    and all(i.memory_tier == items[0].memory_tier for i in items)
                ):
                    pack_width = max(1, int(target.tasks_per_job or 1))
                    if stage == StageName.EXPLORE and pack_width > 1:
                        items = _pack_md_by_steps(items, pack_width)
                    bundles = [Path(i.bundle_dir) for i in items]
                    cmds = [self._worker_command(target, b) for b in bundles]
                    max_conc = (
                        self.config.labeling.max_concurrent
                        if stage == StageName.LABEL
                        else None
                    )
                    nonce = uuid.uuid4().hex[:6]
                    arr_tag = f"nep-{inst_prefix}-g{run.generation:03d}-{stage.value[:6]}-a{items[0].attempts + 1}-{nonce}"
                    num_groups = (len(items) + pack_width - 1) // pack_width
                    use_array_indices = not (pack_width > 1 and num_groups == 1)
                    for idx, item in enumerate(items):
                        item.status = "submitting"
                        item.payload["submission_tag"] = arr_tag
                        if use_array_indices:
                            item.payload["array_index"] = (idx // pack_width) + 1
                        else:
                            item.payload.pop("array_index", None)
                        item.payload["target_snapshot"] = dict(target_snapshot)
                        if target.is_remote and hasattr(executor, "transport"):
                            item.payload["remote_bundle"] = executor.transport.remote_bundle_path(
                                Path(item.bundle_dir), remote_ns
                            )
                    self.store.save_state(state)
                    handles = executor.launch_array(
                        bundles,
                        worker_commands=cmds,
                        max_concurrent=max_conc,
                        memory_tier=items[0].memory_tier,
                        job_name=arr_tag,
                    )
                    for item, handle in zip(items, handles):
                        item.handle = handle.to_dict()
                        item.status = "running"
                        item.attempts += 1
                        item.detail = ""
                        item.failure_kind = None
                else:
                    for item in items:
                        bpath = Path(item.bundle_dir)
                        nonce = uuid.uuid4().hex[:6]
                        tag = f"nep-{inst_prefix}-g{run.generation:03d}-{item.item_id[:12]}-a{item.attempts + 1}-{nonce}"
                        item.status = "submitting"
                        item.payload["submission_tag"] = tag
                        item.payload.pop("array_index", None)
                        item.payload["target_snapshot"] = dict(target_snapshot)
                        if target.is_remote and hasattr(executor, "transport"):
                            item.payload["remote_bundle"] = executor.transport.remote_bundle_path(
                                bpath, remote_ns
                            )
                        self.store.save_state(state)
                        handle = executor.launch(
                            bpath,
                            worker_command=self._worker_command(target, bpath),
                            memory_tier=item.memory_tier,
                            job_name=tag,
                        )
                        item.handle = handle.to_dict()
                        item.status = "running"
                        item.attempts += 1
                        item.detail = ""
                        item.failure_kind = None
            except SubmissionDeferred as deferred:
                if len(items) > 1:
                    run.submission_limit = max(1, len(items) // 2)
                for item in items:
                    if item.status == "submitting" and item.handle is None:
                        item.status = "pending"
                logger.warning("Submission deferred on %s: %s", target_name, deferred)
            except PermanentExecutionError as error:
                # Explicit scheduler rejection (e.g. Invalid account / partition / QOS):
                # pause immediately with full diagnostics instead of infinitely retrying!
                for item in items:
                    if item.status == "submitting" and item.handle is None:
                        item.status = "failed_runtime"
                        item.failure_kind = "permanent_submission_error"
                        item.detail = str(error)
                self._pause(state, PauseReason.SUBMISSION_REJECTED.value,
                            f"Permanent submission rejection on {target_name}: {error}")
                return None
            except ExecutionError as error:
                self._transport_error = f"{target.name}: {error}"
                # Keep `submitting` status so next tick reconciles job_name via squeue/sacct
                # before ever re-submitting (prevents duplicate Slurm jobs on SSH drop!).
                logger.warning("Transient launch error on %s (will reconcile): %s", target_name, error)
            self.store.save_state(state)

        self._poll_submitted_tasks(state, run, stage)

        # 3. Check if all tasks reached terminal states (no pending/running/submitting/cancelling/cancelled_by_user).
        still_active = any(
            item.status in {"pending", "running", "submitting", "cancelling", "cancelled_by_user"}
            for item in run.tasks
        )
        if still_active:
            return None

        # Any unrecoverable runtime failure on train/select/label fails the tick cleanly.
        runtime_failures = [i for i in run.tasks if i.status == "failed_runtime"]
        if runtime_failures:
            details = "; ".join(f"{i.display_name}: {i.detail}" for i in runtime_failures[:3])
            raise WorkflowError(f"g{run.generation:03d} {stage.value} runtime failure: {details}")

        outcome = self._finalize_stage_run(ctx, run)
        # Keep state.active_run persisted until step() commits the stage to the ledger
        # so a crash between finalization and ledger commit never re-submits the stage!
        return outcome

    def _poll_submitted_tasks(self, state: WorkflowState, run: StageRun, stage: StageName) -> None:
        # 2. Poll running and cancelling tasks batched per PINNED submission target.
        running_groups: dict[str, tuple[ExecutionTarget, list[TaskItem]]] = {}
        for item in run.tasks:
            if item.status in {"running", "cancelling"} and item.handle is not None:
                pinned = self._pinned_target_for_item(item)
                gkey = f"{pinned.name}:{canonical_sha256(pinned.to_dict())[:16]}"
                if gkey not in running_groups:
                    running_groups[gkey] = (pinned, [])
                running_groups[gkey][1].append(item)

        last_checkpoint = time.monotonic()
        for target, items in _poll_batches(running_groups.values()):
            target_name = target.name
            executor = self._executor_for_target(target)
            handles = [TaskHandle.from_mapping(i.handle) for i in items if i.handle]
            try:
                statuses = executor.inspect_many(handles)
            except ExecutionError as error:
                self._transport_error = f"{target.name}: {error}"
                # Transient SSH/Slurm outage: NEVER fail jobs, NEVER increment unknown streak!
                logger.warning("Transient inspect error on %s (keeping jobs alive): %s", target_name, error)
                continue

            to_collect: list[TaskItem] = []
            for item in items:
                h = item.task_handle()
                assert h is not None
                st = statuses.get(h.task_id)
                if st is None:
                    continue
                if st.state == "unknown":
                    streak = self._unknown_streaks.get(item.item_id, 0) + 1
                    self._unknown_streaks[item.item_id] = streak
                    item.detail = f"unknown ({streak}/{_MAX_CONSECUTIVE_UNKNOWN}): {st.detail}"
                    if streak >= _MAX_CONSECUTIVE_UNKNOWN:
                        item.status = "failed_runtime"
                        item.failure_kind = "job_lost"
                else:
                    self._unknown_streaks.pop(item.item_id, None)
                    item.detail = st.detail
                    item.failure_kind = st.failure_kind
                    if st.state == "completed":
                        to_collect.append(item)
                    elif st.state in {"failed", "cancelled"}:
                        if item.status == "cancelling":
                            # Scheduler confirmed terminal exit after a prior cancel error -> now safe to resubmit!
                            item.handle = None
                            item.status = "cancelled_by_user"
                            item.detail = "scheduler confirmed cancellation"
                        elif (
                            st.failure_kind == "out_of_memory"
                            and target.memory_ladder
                            and item.memory_tier + 1 < len(target.memory_ladder)
                        ):
                            item.memory_tier += 1
                            item.handle = None
                            item.status = "pending"
                            bdir = Path(item.bundle_dir)
                            for stale_name in ("execution.json", "result.json"):
                                (bdir / stale_name).unlink(missing_ok=True)
                            item.detail = (
                                f"OOM detected; escalating memory_ladder to tier {item.memory_tier} "
                                f"({target.memory_ladder[item.memory_tier]})"
                            )
                            logger.info("Task %s %s", item.item_id, item.detail)
                        elif stage in {StageName.LABEL, StageName.EXPLORE}:
                            item.status = "failed_scientific"
                        else:
                            item.status = "failed_runtime"

            if to_collect:
                collect_handles = [TaskHandle.from_mapping(i.handle) for i in to_collect if i.handle]
                try:
                    executor.collect_many(collect_handles)
                    for item in to_collect:
                        item.collected = True
                        item.status = "completed"
                        item.detail = ""
                except PermanentExecutionError as error:
                    # Isolate corrupted bundles individually.
                    for item in to_collect:
                        try:
                            executor.collect(TaskHandle.from_mapping(item.handle))
                            item.collected = True
                            item.status = "completed"
                        except PermanentExecutionError as item_err:
                            item.status = (
                                "failed_scientific"
                                if stage in {StageName.LABEL, StageName.EXPLORE}
                                else "failed_runtime"
                            )
                            item.detail = str(item_err)
                except ExecutionError as error:
                    self._transport_error = f"{target.name}: {error}"
                    logger.warning("Transient collect error on %s (will retry): %s", target_name, error)

            if time.monotonic() - last_checkpoint >= 30:
                self.store.save_state(state)
                last_checkpoint = time.monotonic()
        if running_groups:
            self.store.save_state(state)

    # ------------------------------------------------------------------
    # Main state-machine tick
    # ------------------------------------------------------------------

    def _pause(self, state: WorkflowState, reason: str, detail: str) -> WorkflowState:
        state.run_state = WorkflowRunState.PAUSED.value
        state.pause_reason = reason
        state.reason = detail
        self.store.save_state(state)
        self.notifier.lifecycle(state, f"paused ({reason})", detail, color="orange")
        return state

    def step(self) -> WorkflowState:
        """Advance the workflow by ONE stage (or one distributed poll/launch tick)."""
        state = self.store.load_state()
        ledger = self.store.load_ledger()

        if state.run_state in {
            WorkflowRunState.COMPLETED.value,
            WorkflowRunState.PAUSED.value,
            WorkflowRunState.STOPPED.value,
            WorkflowRunState.FAILED.value,
        }:
            return state

        # Crash-recovery idempotency: if a previous controller crashed AFTER
        # committing a distributed stage to the ledger and BEFORE clearing
        # state.active_run, drop the already-committed active_run safely here.
        if state.active_run is not None:
            active_rec = ledger.get_generation(state.active_run.generation)
            if active_rec is not None and state.active_run.stage in active_rec.stages:
                state.active_run = None
                self.store.save_state(state)

        try:
            self.reload_config()
        except ConfigError as error:
            # Keep observing existing handles using the last valid configuration.
            # Leave pending jobs and stage transitions untouched until the edit is fixed.
            self._waiting_for_config = True
            state.reason = f"Waiting for valid {self.workspace.project_file}: {error}"
            if state.active_run:
                self.reconcile_submitting_tasks(state)
                self._poll_submitted_tasks(state, state.active_run, StageName(state.active_run.stage))
            self.store.save_state(state)
            return state
        if self._waiting_for_config:
            self._waiting_for_config = False
            state.reason = ""
            self.store.save_state(state)
        # Enforce config/DFT protocol audit (including INCAR/manifest content hashes)
        # if files were edited outside resume/restart.
        if state.config_sha256:
            from NepTrain.config.diff import config_with_content_hashes

            disk_sha = canonical_sha256(
                config_with_content_hashes(self.config.to_dict(), self.workspace.root)
            )
            if disk_sha != state.config_sha256:
                from .lifecycle import _adopt_project_edits

                _adopt_project_edits(self.workspace, allow_protocol_change=False, config=self.config)
                # Re-read the adopted configuration (including any re-pinned inputs) on the next tick.
                return self.store.load_state()
        budget = self.config.workflow.max_model_generations
        gen = state.current_generation
        kind = self._next_generation_kind(ledger, gen)

        if kind == "acquisition" and gen > budget and state.active_run is None:
            return self._pause(
                state, PauseReason.BUDGET_EXHAUSTED.value,
                f"Reached sampling generation budget ({budget}). "
                f"Run `neptrain workflow extend {self.workspace.root} {budget + 1}` and resume to continue.",
            )

        cfg_sha = canonical_sha256(self.config.to_dict())
        rec = ledger.ensure_generation(gen, kind=kind, config_sha256=cfg_sha)
        gen_cfg_file = self.workspace.generation_config_file(gen)
        if not gen_cfg_file.is_file():
            save_project_config(self.config, gen_cfg_file)

        next_stage = rec.next_stage()
        if next_stage is None:
            if rec.kind == "finalization":
                final_ok = bool(
                    rec.stages.get(StageName.EXPLORE.value, CommittedStage("explore")).metrics.get(
                        "workflow_converged", False
                    )
                )
                if final_ok:
                    train_stage = rec.stages[StageName.TRAIN.value]
                    self.workspace.update_latest(
                        generation=gen,
                        model_path=Path(train_stage.artifacts["active_model"]),
                        train_path=Path(train_stage.artifacts["train_xyz"]),
                        metrics={"generation": gen, "converged": True, "kind": "finalization"},
                        summary_markdown=(
                            f"# NepTrain Workflow Converged\n\n"
                            f"- Final certified generation: `g{gen:03d}`\n"
                            f"- Final model: `latest/nep.txt`\n"
                            f"- Final dataset: `latest/train.xyz`\n"
                        ),
                    )
                    state.run_state = WorkflowRunState.COMPLETED.value
                    state.reason = f"Workflow converged and passed finalization at g{gen:03d}."
                    state.pause_reason = None
                    self.store.save_state(state)
                    self.notifier.lifecycle(state, "converged", f"{state.reason} Final model: latest/nep.txt",
                                            color="green")
                    return state
                return self._pause(state, PauseReason.ACTIVATION_REGRESSION.value,
                                   f"Finalization at g{gen:03d} did not pass certification.")

            state.current_generation = gen + 1
            state.current_stage = None
            self.store.save_state(state)
            return state

        state.run_state = WorkflowRunState.RUNNING.value
        state.current_stage = next_stage.value
        state.pause_reason = None
        state.reason = ""
        self.store.save_state(state)

        prev_artifacts, prev_signals, rollbacks = self._previous_generation_context(ledger, gen)
        self._verify_committed_artifacts(rec, label=f"g{gen:03d}")
        curr_artifacts: dict[str, Any] = {k: Path(v) for k, v in rec.all_artifacts().items()}
        train_committed = rec.stages.get(StageName.TRAIN.value)
        if train_committed:
            curr_artifacts["active_model_sha256"] = train_committed.metrics.get(
                "active_model_sha256"
            )
            curr_artifacts["candidate_activated_flag"] = bool(
                train_committed.metrics.get("candidate_activated", True)
            )

        ctx = StageContext(
            workspace=self.workspace,
            config=self.config,
            runtime=self.runtime,
            generation=gen,
            generation_kind=rec.kind,
            config_revision=state.config_revision,
            previous_artifacts=prev_artifacts,
            previous_signals=prev_signals,
            current_artifacts=curr_artifacts,
            muted_scenarios=tuple(state.muted_scenarios),
            consecutive_rollbacks=rollbacks,
            released_scenarios=tuple(sid for event in ledger.audit_log if event.get("action") == "release_scenarios"
                                     and event.get("effective_generation") == gen for sid in event["scenarios"]),
        )

        # Distributed Slurm / SSH execution path
        if state.active_run is not None or self._should_dispatch(next_stage):
            if state.active_run is None:
                prepared = self._prepare_stage_run(ctx, next_stage)
                if isinstance(prepared, StageOutcome):
                    outcome: StageOutcome | None = prepared
                else:
                    state.active_run = prepared
                    self.store.save_state(state)
                    outcome = self._tick_active_run(state, ctx, freshly_prepared=True)
            else:
                outcome = self._tick_active_run(state, ctx)
            if outcome is None:
                return state
        else:
            outcome = STAGE_HANDLERS[next_stage](ctx)

        # Do NOT commit an explore stage that paused with COVERAGE_EXHAUSTED (0 planned
        # attempts and no candidates.xyz) OR a finalization explore skipped due to
        # ACTIVATION_REGRESSION (train candidate rolled back), so resuming or running
        # `workflow accept` re-runs explore cleanly instead of reading a stale failure!
        skip_commit = next_stage == StageName.EXPLORE and (
            outcome.pause_reason == PauseReason.COVERAGE_EXHAUSTED.value
            or (outcome.pause_reason == PauseReason.MD_REPEATED_FAILURE.value and not outcome.metrics.get("attempt_count"))
            or (
                rec.kind == "finalization"
                and outcome.pause_reason == PauseReason.ACTIVATION_REGRESSION.value
            )
        )
        if not skip_commit:
            self._commit_stage(ledger, rec, next_stage, outcome)
            if next_stage == StageName.DATASET:
                self.notifier.notify_generation(self.config.workflow.id, budget, rec)

        # Clear active_run ONLY AFTER the ledger commit succeeded so a crash before
        # commit resumes from already-collected bundles instead of re-submitting jobs.
        if state.active_run is not None:
            state.active_run = None
            self.store.save_state(state)

        if outcome.pause_reason:
            return self._pause(state, outcome.pause_reason, outcome.pause_detail)

        if rec.next_stage() is None:
            if rec.kind == "finalization":
                return self.step()
            state.current_generation = gen + 1
            state.current_stage = None
            self.store.save_state(state)
        return state

    def run_until_stop(
        self,
        *,
        start_event: str | None = None,
        stop_requested: Callable[[], bool] | None = None,
        should_stop: Callable[[], bool] | None = None,
        poll_interval: float | None = None,
    ) -> WorkflowState:
        """Run until completed, paused, failed, or stopped (polling smoothly between ticks)."""
        state = self.store.load_state()
        if start_event is None:
            start_event = {"prepared": "started", "running": "recovered", "stopped": "resumed"}.get(state.run_state)
        if state.run_state in {WorkflowRunState.PREPARED.value, WorkflowRunState.STOPPED.value}:
            state.run_state = WorkflowRunState.RUNNING.value
            self.store.save_state(state)
        try:
            if start_event:
                self.notifier.lifecycle(state, start_event, color="green")
            while True:
                if should_stop and should_stop():
                    state = self.store.load_state()
                    state.run_state = WorkflowRunState.STOPPED.value
                    state.reason = "stopped by signal"
                    self.store.save_state(state)
                    if not (stop_requested and stop_requested()):
                        self.notifier.lifecycle(state, "interrupted", "Controller stopped by signal; submitted jobs retained.", color="orange")
                    return state
                self._transport_error = ""
                state = self.step()
                if state.run_state == WorkflowRunState.RUNNING.value:
                    self.notifier.monitoring(state, self._transport_error)
                if state.run_state in {
                    WorkflowRunState.COMPLETED.value,
                    WorkflowRunState.PAUSED.value,
                    WorkflowRunState.STOPPED.value,
                    WorkflowRunState.FAILED.value,
                }:
                    return state
                if state.active_run is not None or self._waiting_for_config:
                    interval = (
                        poll_interval
                        if poll_interval is not None
                        else self.config.execution.poll_interval
                    )
                    deadline = time.monotonic() + max(0.05, float(interval))
                    while time.monotonic() < deadline:
                        if should_stop and should_stop():
                            break
                        time.sleep(min(0.2, max(0.01, deadline - time.monotonic())))
        except Exception as error:
            state = self.store.load_state()
            state.run_state = WorkflowRunState.FAILED.value
            state.reason = f"{type(error).__name__}: {error}"
            self.store.save_state(state)
            self.notifier.lifecycle(state, "failed", state.reason, color="red")
            raise
        finally:
            self.notifier.close()

    def cancel_active_jobs(self, *, collect_finished: bool = False) -> int:
        """Reconcile any unconfirmed submissions, cancel all running jobs on their PINNED
        submission targets, and mark unfinished tasks cancelled_by_user.

        Preserves every already-collected task untouched so resuming re-runs ONLY
        the unfinished tasks (never dropping DFT labels).
        """
        state = self.store.load_state()
        run = state.active_run
        if run is None:
            return 0
        # Reconcile any interrupted claim-before-sbatch submissions FIRST so `stop`
        # never misses an accepted job whose receipt was lost!
        if any(t.status == "submitting" and t.handle is None for t in run.tasks):
            self.reconcile_submitting_tasks(state)
            state = self.store.load_state()
            run = state.active_run
            if run is None:
                return 0

        running_groups: dict[str, tuple[ExecutionTarget, list[TaskItem]]] = {}
        cancelled_count = 0
        for item in run.tasks:
            if item.collected:
                continue
            if item.status in {"running", "cancelling"} and item.handle is not None:
                pinned = self._pinned_target_for_item(item)
                gkey = f"{pinned.name}:{canonical_sha256(pinned.to_dict())[:16]}"
                if gkey not in running_groups:
                    running_groups[gkey] = (pinned, [])
                running_groups[gkey][1].append(item)
            elif item.status == "pending":
                item.status = "cancelled_by_user"
                item.detail = "stopped before launch"
                cancelled_count += 1

        def collect_terminal(executor, item, handle):
            try:
                executor.collect(handle)
            except PermanentExecutionError as error:
                item.status, item.detail = "failed_runtime", str(error)
            else:
                item.status, item.collected = "completed", True

        for _gkey, (target, items) in running_groups.items():
            target_name = target.name
            executor = self._executor_for_target(target)
            handles = [TaskHandle.from_mapping(i.handle) for i in items if i.handle]
            if collect_finished:
                observed = executor.inspect_many(handles)
                for item, handle in zip(items, handles):
                    if observed[handle.task_id].state == "completed":
                        collect_terminal(executor, item, handle)
                    elif observed[handle.task_id].state in {"failed", "cancelled"}:
                        item.status = "failed_runtime"
                        item.detail = observed[handle.task_id].detail
                self.store.save_state(state)
                items = [item for item in items if item.status in {"running", "cancelling"}]
                handles = [TaskHandle.from_mapping(item.handle) for item in items]
                if not items:
                    continue
            try:
                executor.cancel_many(handles)
            except ExecutionError as error:
                # Cancellation failed/unconfirmed: KEEP handles intact & mark `cancelling`
                # so resume verifies scheduler terminal state before ever resubmitting!
                logger.warning("Error cancelling jobs on %s (retaining handles): %s", target_name, error)
                for item in items:
                    item.status = "cancelling"
                    item.detail = f"cancel failed; awaiting scheduler confirmation: {error}"
                self.store.save_state(state)
                continue
            # Even after `scancel` is accepted, verify whether the scheduler has actually
            # terminated each job before releasing its handle (prevents concurrent duplicate
            # jobs writing the same bundle if user runs `stop` -> `resume` immediately!).
            verified_statuses: Mapping[str, Any] | None = None
            if hasattr(executor, "inspect_many"):
                try:
                    verified_statuses = executor.inspect_many(handles)
                except ExecutionError:
                    verified_statuses = None
            for item in items:
                h = item.task_handle()
                st = verified_statuses.get(h.task_id) if (verified_statuses and h) else None
                if st is not None and st.state in {"cancelled", "failed"}:
                    item.handle = None
                    item.status = "cancelled_by_user"
                    item.detail = "cancelled by workflow stop"
                    cancelled_count += 1
                elif st is not None and st.state == "completed":
                    # Job finished before cancellation took effect.
                    if collect_finished:
                        collect_terminal(executor, item, h)
                        continue
                    item.status = "running"
                    item.detail = "completed during workflow stop; awaiting collection"
                else:
                    # Scheduler has not yet confirmed terminal exit -> retain handle & wait!
                    item.status = "cancelling"
                    item.detail = "cancel requested; awaiting scheduler terminal confirmation"
            self.store.save_state(state)

        self.store.save_state(state)
        return cancelled_count

    def accept_candidate(self, *, note: str = "accepted manually by user") -> WorkflowState:
        """In-place escape hatch: activate a rolled-back candidate model AND its checkpoint."""
        state = self.store.load_state()
        ledger = self.store.load_ledger()
        gen = state.current_generation
        rec = ledger.get_generation(gen)
        if rec is None or StageName.TRAIN.value not in rec.stages:
            raise WorkflowError(f"no trained candidate model found for g{gen:03d}")
        train_stage = rec.stages[StageName.TRAIN.value]
        cand_path = Path(train_stage.artifacts["candidate_model"])
        active_path = Path(train_stage.artifacts["active_model"])
        if not cand_path.is_file():
            raise WorkflowError(f"candidate model file missing: {cand_path}")

        atomic_copy_file(cand_path, active_path)
        cand_sha = file_sha256(cand_path)
        train_stage.artifact_hashes["active_model"] = cand_sha
        train_stage.metrics["active_model_sha256"] = cand_sha
        # Switch active_checkpoint to the candidate's checkpoint so training.restart
        # continues from the accepted candidate weights, not the stale parent!
        cand_ckpt_raw = train_stage.artifacts.get("candidate_checkpoint")
        if cand_ckpt_raw and Path(cand_ckpt_raw).is_file():
            active_ckpt = active_path.parent / "checkpoint.pt"
            atomic_copy_file(Path(cand_ckpt_raw), active_ckpt)
            train_stage.artifacts["active_checkpoint"] = str(active_ckpt)
            train_stage.artifact_hashes["active_checkpoint"] = file_sha256(active_ckpt)
        train_stage.metrics["candidate_activated"] = True
        train_stage.metrics["consecutive_rollbacks"] = 0
        train_stage.metrics["manual_override"] = True
        train_stage.metrics["manual_override_note"] = note

        # If a finalization generation previously recorded an unverified/skipped
        # explore outcome while the candidate was rejected, invalidate it so the
        # accepted candidate runs canary verification cleanly on resume.
        if rec.kind == "finalization" and StageName.EXPLORE.value in rec.stages:
            exp_stage = rec.stages[StageName.EXPLORE.value]
            if not bool(exp_stage.metrics.get("workflow_converged", False)):
                rec.stages.pop(StageName.EXPLORE.value, None)
                rec.complete = False
                rec.accepted = None

        ledger.audit_log.append(
            {
                "timestamp": utc_now(),
                "action": "accept_candidate",
                "generation": gen,
                "model_sha256": cand_sha,
                "note": note,
            }
        )
        self.store.save_ledger(ledger)

        state.run_state = WorkflowRunState.RUNNING.value
        state.pause_reason = None
        state.reason = f"Manually activated g{gen:03d} candidate ({cand_sha[:12]})."
        self.store.save_state(state)
        return state

    def mute_scenario(self, scenario_id: str, *, note: str = "") -> WorkflowState:
        """Suspend one repeatedly failing scenario so remaining routes keep converging."""
        state = self.store.load_state()
        ledger = self.store.load_ledger()
        if scenario_id not in state.muted_scenarios:
            state.muted_scenarios.append(scenario_id)
        ledger.audit_log.append(
            {
                "timestamp": utc_now(),
                "action": "mute_scenario",
                "scenario_id": scenario_id,
                "note": note,
            }
        )
        self.store.save_ledger(ledger)
        if state.pause_reason == PauseReason.MD_REPEATED_FAILURE.value:
            state.run_state = WorkflowRunState.STOPPED.value
            state.pause_reason = None
            state.reason = f"Muted scenario {scenario_id}; ready to resume."
        self.store.save_state(state)
        return state
