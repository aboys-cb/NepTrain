"""Persistent, scheduler-independent controller for NepTrain workflows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import fcntl
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Mapping

from .xyz import read_atoms

from .content_addressing import canonical_sha256, file_sha256
from .scientific_data import optional_dataset_issue
from .persistence import atomic_write_json
from .workflow_workspace import WorkflowWorkspace
from .config import (
    ConfigError,
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_STRUCTURES_PER_LABEL_JOB,
    load_config,
    validated_poll_interval,
)
from .execution import (
    ExecutionError,
    ExecutionHandle,
    ExecutionStatus,
    ExecutionTarget,
    PermanentExecutionError,
    StageExecutor,
    SubmissionDeferred,
    build_stage_task,
    executor_for,
    load_stage_result,
    verified_task_descriptor,
)
from .generation_policy import LEGACY_GENERATION_PROTOCOL
from .generation_policy import (
    generation_disposition,
    generation_stage_sequence,
    generation_stop_state,
)
from .iteration import GenerationController, GenerationPlan, IterationError, StageOutcome


class ControllerError(RuntimeError):
    """Raised when a workflow controller cannot safely make progress."""


# ``stop_controller`` writes this marker before it sends SIGTERM, which is the
# only way the controller can tell an intentional stop apart from an external
# signal (a node reboot or a site reaper sends the same signal).
STOP_REQUEST_NAME = "controller.stop-request"

# Transient controller faults are retried in place so a hiccup on shared
# storage does not end a multi-day run; the bound keeps a genuinely broken
# workflow from spinning forever instead of failing loudly.
MAX_INTERNAL_FAILURES = 10


_RESOURCE_FOR_STAGE = {
    "train": "training",
    "validate": "analysis",
    "explore": "sampling",
    "select": "analysis",
    "label": "labeling",
    "diagnose": "analysis",
    "merge": "analysis",
    "retrain": "training",
    "evaluate": "analysis",
    "update": "analysis",
}
_EXECUTION_UNKNOWN_GRACE_SECONDS = 300.0
_MAX_PARALLEL_OBSERVATIONS = 4
_MAX_PARALLEL_LAUNCHES = 4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(
    path: Path,
    default: Mapping[str, Any] | None = None,
    *,
    role: str = "controller state",
) -> dict[str, Any]:
    if not path.is_file():
        if default is not None:
            return dict(default)
        raise ControllerError(f"required controller state file is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ControllerError(
            f"cannot read {role} JSON at {path}: {error}"
        ) from error
    if not isinstance(value, Mapping):
        raise ControllerError(
            f"{role} JSON at {path} must contain an object"
        )
    return dict(value)


def _record_matches(record: Mapping[str, Any]) -> bool:
    path = Path(str(record["path"]))
    if record.get("kind", "file") == "file":
        return path.is_file() and file_sha256(path) == record.get("sha256")
    if not path.is_dir():
        return False
    entries = [
        {"path": str(item.relative_to(path)), "sha256": file_sha256(item)}
        for item in sorted(path.rglob("*"))
        if item.is_file()
    ]
    digest = canonical_sha256(entries)
    return digest == record.get("sha256")


def _freeze_input(cache: Path, record: Mapping[str, Any]) -> Path:
    source = Path(record["path"])
    target = cache / record["sha256"] / source.name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            staged = Path(temporary) / source.name
            if record.get("kind") == "directory":
                shutil.copytree(source, staged)
            else:
                shutil.copy2(source, staged)
            if not _record_matches({**record, "path": staged}):
                raise ControllerError(f"Prepared input changed while copying: {source}")
            try:
                staged.rename(target)
                return target
            except OSError:
                if not target.exists():
                    raise
                # Another controller may have materialized the same digest.
    if not _record_matches({**record, "path": target}):
        raise ControllerError(f"Accepted workflow input is damaged: {target}")
    return target


def _plan(path: Path) -> GenerationPlan:
    value = _read_json(path, role="generation plan")
    return GenerationPlan(**value)


def _controller_command() -> list[str]:
    return [sys.executable, "-m", "NepTrain.cli.cli"]


def _process_field(pid: int, field: str) -> str:
    environment = os.environ.copy()
    environment["COLUMNS"] = "10000"
    environment["LC_ALL"] = "C"
    environment["TZ"] = "UTC"
    try:
        completed = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", field],
            capture_output=True,
            text=True,
            check=False,
            env=environment,
        )
    except OSError:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _process_matches(pid: int, project: Path) -> bool:
    state = _read_json(project / ".neptrain" / "controller.json", {})
    if state.get("process_birth"):
        return (state.get("pid") == pid and state.get("host") == os.uname().nodename
                and state["process_birth"] == _process_field(pid, "lstart="))
    # Controllers started before process birth times were recorded used this command.
    command = _process_field(pid, "command=")
    return bool(command and "controller" in command and str(project) in command)


def controller_running(project: str | Path) -> bool:
    workspace = WorkflowWorkspace.locate(project)
    if not workspace.controller_lock.exists():
        return False
    with workspace.controller_lock.open("r+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    return False


ExecutorFactory = Callable[[ExecutionTarget], StageExecutor]


@dataclass(frozen=True)
class ControllerTick:
    state: str
    generation: int | None = None
    stage: str | None = None
    target: str | None = None
    execution_id: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class RestartPlan:
    generation: int
    from_stage: str
    task_scope: str
    reused_stages: tuple[str, ...]
    restarted_stages: tuple[str, ...]
    preserved_tasks: int = 0
    retried_tasks: int = 0
    force: bool = False
    unconfirmed_jobs: tuple[Mapping[str, Any], ...] = ()
    collectable_tasks: int = 0


class _WorkflowExecutions:
    """Persist execution handles and reconcile scheduler submissions."""

    def __init__(
        self, workspace: WorkflowWorkspace, workflow_id: str,
        executor_factory: ExecutorFactory,
    ):
        self.workspace = workspace
        self.workflow_id = workflow_id
        self.executor_factory = executor_factory
        self.targets: dict[str, ExecutionTarget] = {}
        self.state = _read_json(
            self.workspace.controller_file,
            {
                "protocol": "neptrain.controller.v1",
                "workflow_id": self.workflow_id,
                "state": "idle",
                "history": [],
                "current": None,
            },
        )
        if self.state.get("workflow_id") != self.workflow_id:
            raise ControllerError("controller state belongs to a different workflow")

    @staticmethod
    def _execution_config(
        config: Mapping[str, Any], base_dir: Path
    ) -> tuple[dict[str, ExecutionTarget], dict[str, str], dict[str, str]]:
        execution = config.get("execution", {})
        raw_targets = execution.get("targets", {})
        routes = {
            str(key): str(value)
            for key, value in dict(execution.get("stage_targets", {})).items()
        }
        sampling_route_targets = {
            str(key): str(value)
            for key, value in dict(
                execution.get("sampling_route_targets", {})
            ).items()
        }
        required = {"training", "sampling", "labeling", "analysis"}
        missing = sorted(required - set(routes))
        if missing:
            raise ControllerError(
                "execution.stage_targets is missing " + ", ".join(missing)
            )
        targets = {}
        for name, value in dict(raw_targets).items():
            normalized = dict(value)
            setup = normalized.get("setup_script")
            if setup:
                candidate = Path(setup).expanduser()
                local = (base_dir / candidate).resolve() if not candidate.is_absolute() else candidate
                if local.is_file():
                    normalized["setup_script"] = str(local)
            targets[str(name)] = ExecutionTarget.from_mapping(str(name), normalized)
        unknown = sorted(
            (set(routes.values()) | set(sampling_route_targets.values()))
            - set(targets)
        )
        if unknown:
            raise ControllerError(
                "execution target mapping refers to unknown targets: "
                + ", ".join(unknown)
            )
        return targets, routes, sampling_route_targets

    def _task_target(self, record: Mapping[str, Any]) -> ExecutionTarget:
        """Keep prepared tasks on their saved launcher, with current resources."""
        target = self.targets[str(record["target"])]
        bundle = Path(record["bundle"])
        descriptor = _read_json(bundle / "task.json", {})
        saved = descriptor.get("target")
        if not saved:
            return target
        setup = saved.get("setup_script")
        if setup == "target-setup.sh":
            setup = str(bundle / setup)
        return replace(
            target, command=saved.get("command", target.command),
            tasks_per_job=saved.get("tasks_per_job", 1),
            mpi_ranks=saved.get("mpi_ranks"),
            environment=saved.get("environment", {}), setup_script=setup,
        )

    def _save(self) -> None:
        self.state["heartbeat_at"] = _now()
        atomic_write_json(self.workspace.controller_file, self.state)

    @staticmethod
    def _pending_submission_key(current: Mapping[str, Any]) -> str:
        return f"pending_{current.get('stage')}_submission"

    def _resolve_slurm_submission(
        self,
        current: dict[str, Any],
        *,
        recovering: bool = True,
        close_unsubmitted: bool = False,
    ) -> int:
        from .execution import StageTask

        pending_key = self._pending_submission_key(current)
        intent = current[pending_key]
        by_id = {item["task_id"]: item for item in current["tasks"]}
        items = [by_id[task_id] for task_id in intent["task_ids"]]
        executor = self.executor_factory(self._task_target(items[0]))
        launch_batch = getattr(executor, "launch_stage_batch", None)
        if not callable(launch_batch):
            raise ExecutionError("the saved submission requires a Slurm batch executor")
        tasks = [
            StageTask(
                item["task_id"],
                self.workflow_id,
                int(current["generation"]),
                str(current["stage"]),
                item["target"],
                Path(item["bundle"]),
            )
            for item in items
        ]
        handles = launch_batch(
            tasks, intent["id"], recovering=recovering, close_unsubmitted=close_unsubmitted,
        )
        if handles or not close_unsubmitted:
            if len(handles) != len(items):
                raise ControllerError("Slurm returned an incomplete submission")
            for item, handle in zip(items, handles, strict=True):
                item.update(handle=asdict(handle), submitted_at=_now())
        current.pop(pending_key)
        self.state.pop("last_submission_error", None)
        self.state.pop("reason", None)
        self._save()
        return len(handles)


class PersistentController(_WorkflowExecutions):
    """Advance one workflow through portable stage tasks.

    The ledger remains the scientific source of truth.  This module owns only
    execution intent and remote handles, so restarting it cannot repeat an
    already committed scientific stage.
    """

    def __init__(
        self,
        project: str | Path,
        *,
        executor_factory: ExecutorFactory = executor_for,
        _sampling_restart: bool = False,
        _allow_config_edits: bool = False,
        _reviewed_manifest: Mapping[str, Any] | None = None,
        freeze_inputs: bool = True,
    ):
        self.workspace = WorkflowWorkspace.locate(project)
        if self.workspace.version != 4:
            raise ControllerError(
                "persistent controllers require workflow layout v4"
            )
        from .workflow import WorkflowError, _normalise_manifest, _resolved_config
        from .workflow_config import WorkflowConfigError, check_finalization_policy, inspect_config, inspect_setup_changes

        try:
            self.manifest = _normalise_manifest(
                _reviewed_manifest if _reviewed_manifest is not None else
                _read_json(self.workspace.manifest, role="workflow manifest"),
                self.workspace.manifest,
            )
        except WorkflowError as error:
            raise ControllerError(str(error)) from error
        if self.manifest.get("orchestration") != "controller":
            raise ControllerError(
                "workflow was not prepared for the current controller"
            )
        try:
            inspect_config(self.manifest["config"], sampling_restart=_sampling_restart)
            if inspect_setup_changes(self.manifest) and not (_sampling_restart or _allow_config_edits):
                raise WorkflowConfigError(
                    "Launch scripts have unapplied edits; use workflow resume to review and apply them."
                )
        except WorkflowConfigError as error:
            raise ControllerError(str(error)) from error
        if not (_sampling_restart or _allow_config_edits) and not _record_matches(self.manifest["config"]):
            raise ControllerError(
                "Project has unapplied configuration edits; use workflow resume "
                "(or workflow run for a prepared workflow) to review and apply them."
            )
        accepted_paths: dict[str, str] = {}
        self.accepted_input_hashes: dict[Path, str] = {}
        skipped_optional = set()
        for record in [
            self.manifest["initial_training"],
            *self.manifest.get("plans", []),
            *self.manifest.get("dependencies", []),
        ]:
            # Planning/reopening only; snapshots below still validate old launch inputs.
            # The public restart adopts edited inputs after discarding sampling evidence.
            if (_sampling_restart or _allow_config_edits) and record.get("role", "").startswith("execution_setup_"):
                continue
            if record.get("role") in {"training_test", "evaluation_validation"}:
                issue = optional_dataset_issue(Path(record["path"]), role=record["role"])
                if issue:
                    logging.getLogger(__name__).warning(issue)
                    skipped_optional.add(record["role"])
                    continue
            if not _record_matches(record):
                raise ControllerError(
                    f"prepared workflow artifact drifted: {record['path']}"
                )
            role = record.get("role", "")
            science_input = record is self.manifest["initial_training"] or (role and not role.startswith("execution_setup_"))
            if freeze_inputs and science_input:
                frozen = _freeze_input(self.workspace.internal_dir / "accepted-inputs", record)
                accepted_paths[str(Path(record["path"]).resolve())] = str(frozen)
                self.accepted_input_hashes[frozen] = record["sha256"]
        self.workflow_id = str(self.manifest["workflow_id"])
        try:
            config_path = self.workspace.project_file
            if not (_sampling_restart or _allow_config_edits) and self.manifest["config"].get("snapshot"):
                config_path = self.workspace.root / self.manifest["config"]["snapshot"]
            self.config, _ = load_config(config_path)
            if "training_test" in skipped_optional:
                self.config.get("training", {}).pop("test_path", None)
            if "evaluation_validation" in skipped_optional:
                self.config.get("evaluation", {}).pop("validation_path", None)
            if freeze_inputs:
                self.config = _resolved_config(self.config, self.workspace.root, accepted_paths)
        except ConfigError as error:
            raise ControllerError(f"invalid project configuration: {error}") from error
        if self.manifest.get("convergence_revision"):
            try:
                check_finalization_policy(self.manifest, self._ledger(), self.config)
            except WorkflowConfigError as error:
                raise ControllerError(str(error)) from error
        self.config["_convergence_revision"] = int(
            self.manifest.get("convergence_evidence_revision", 0)
        )
        self.config["_convergence_policy_revision"] = int(
            self.manifest.get("convergence_revision", 0)
        )
        self.plans = tuple(_plan(Path(item["path"])) for item in self.manifest["plans"])
        initial = self.manifest["initial_training"]["path"]
        self.initial_training = Path(accepted_paths.get(str(Path(initial).resolve()), initial))
        self.generation_controller = GenerationController(
            self.workspace.root,
            self.workflow_id,
            read_only_init=_allow_config_edits,
            generation_protocol=str(
                self.manifest.get(
                    "generation_protocol", LEGACY_GENERATION_PROTOCOL
                )
            ),
        )
        super().__init__(self.workspace, self.workflow_id, executor_factory)
        self.targets, self.stage_targets, self.sampling_route_targets = self._execution_config(
            self.config, self.workspace.root
        )
        # Edits to project scripts are adopted on resume, never midway through
        # a controller run. New tasks copy this accepted, versioned script.
        for record in self.manifest.get("dependencies", []):
            role = record.get("role", "")
            if role.startswith("execution_setup_") and record.get("snapshot"):
                name = role.removeprefix("execution_setup_")
                snapshot = self.workspace.root / record["snapshot"]
                if not snapshot.is_file() or file_sha256(snapshot) != record["sha256"]:
                    raise ControllerError(f"Saved launch script is missing or damaged: {snapshot}")
                self.accepted_input_hashes[snapshot] = record["sha256"]
                self.targets[name] = replace(self.targets[name], setup_script=str(snapshot))
        self.config["_diagnosis_releases"] = self.state.get("diagnosis_releases", {})
        self._check_committed_current = True

    def _task_target_key(self, record: Mapping[str, Any]) -> str:
        target = self._task_target(record)
        setup = target.setup_script
        if setup and Path(setup).is_file():
            setup = file_sha256(Path(setup))
        return canonical_sha256({
            "target": target.name, "command": target.command,
            "environment": dict(target.environment), "setup": setup,
            "tasks_per_job": target.tasks_per_job, "mpi_ranks": target.mpi_ranks,
        })

    def _ledger(self) -> dict[str, Any]:
        return _read_json(
            self.workspace.ledger,
            {"version": 1, "workflow_id": self.workflow_id, "generations": {}},
            role="scientific ledger",
        )

    def _stage_dir(self, generation: int, stage: str) -> Path:
        if stage != "explore":
            return self.workspace.stage_dir(generation, stage)
        record = self._ledger().get("generations", {}).get(str(generation))
        sequence = (
            generation_stage_sequence(record)
            if isinstance(record, Mapping)
            else None
        )
        return self.workspace.stage_dir(
            generation,
            stage,
            stage_sequence=sequence,
        )

    def _next(self) -> tuple[GenerationPlan, str, Any] | None:
        ledger = self._ledger()
        sampling_budget = int(
            self.manifest.get("sampling_generation_budget", len(self.plans))
        )
        latest_generation = max(map(int, ledger["generations"]), default=0)
        for plan in self.plans:
            record = ledger.get("generations", {}).get(str(plan.generation), {})
            if plan.generation > sampling_budget and not record:
                previous = ledger.get("generations", {}).get(
                    str(plan.generation - 1), {}
                )
                if generation_disposition(previous) != "finalize":
                    break
            if record.get("complete"):
                terminal = generation_stop_state(
                    record, latest=plan.generation == latest_generation,
                    releases=self.state.get("diagnosis_releases"),
                )
                if terminal:
                    if terminal == "complete":
                        self.state["completed_generation"] = plan.generation
                        reason = f"workflow converged after model generation {plan.generation}"
                    elif terminal == "rejected":
                        reason = f"generation {plan.generation} failed evaluation"
                    elif terminal == "diagnosis_required":
                        paused = record["stages"]["update"]["metrics"]["paused_scenarios"]
                        reason = "Open production conditions require diagnosis: " + ", ".join(paused)
                    else:
                        reason = ("acquisition accuracy is still outside target and repeated "
                                  "production probes found no useful model update")
                    self.state.update(state=terminal, reason=reason, current=None)
                    self._save()
                    return None
                continue
            stage, context = self.generation_controller.stage_context(plan)
            train = record.get("stages", {}).get("train", {}).get("metrics", {})
            if stage == "explore" and train.get("activation_diagnosis"):
                self.state.update(
                    state="diagnosis_required", current=None,
                    activation_diagnosis_generation=plan.generation,
                    reason=f"G{plan.generation}: {train['activation_diagnosis']} Inspect train/model-evaluation.json.",
                )
                self._save()
                return None
            return plan, stage, context
        self.state["state"] = "budget_exhausted"
        self.state["reason"] = (
            "maximum model generations reached before the production trust envelope "
            "and acquisition accuracy targets both converged"
        )
        self.state["current"] = None
        self._save()
        return None

    def _attempt(self, generation: int, stage: str) -> int:
        attempts = [
            int(item.get("attempt", 1))
            for item in self.state.get("history", [])
            if int(item.get("generation", -1)) == generation and item.get("stage") == stage
        ]
        current = self.state.get("current")
        if current and int(current.get("generation", -1)) == generation and current.get("stage") == stage:
            return int(current.get("attempt", max(attempts, default=0) + 1))
        return max(attempts, default=0) + 1

    def _install_result(
        self,
        *,
        plan: GenerationPlan,
        stage: str,
        attempt: int,
        bundle: Path,
    ) -> Any:
        try:
            _, outcome = load_stage_result(bundle)
        except ExecutionError as error:
            raise ControllerError(f"completed stage returned an invalid result: {error}") from error
        return self._install_outcome(
            plan=plan,
            stage=stage,
            attempt=attempt,
            outcome=outcome,
        )

    def _retry_selection_with_more_memory(
        self,
        current: dict[str, Any],
        target: ExecutionTarget,
    ) -> None:
        generation = int(current["generation"])
        plan = next(item for item in self.plans if item.generation == generation)
        _, context = self.generation_controller.stage_context(plan, "select")
        new_attempt = int(current.get("attempt", 1)) + 1
        memory_tier = int(current.get("memory_tier", 0)) + 1
        archived = dict(current)
        archived["failed_at"] = _now()
        archived["automatic_retry"] = "oom_memory_ladder"
        self.state.setdefault("history", []).append(archived)
        task = build_stage_task(
            self.workspace.tasks_dir,
            workflow_root=self.workspace.root,
            workflow_id=self.workflow_id,
            workflow_instance_id=self.manifest["instance_id"],
            accepted_input_hashes=self.accepted_input_hashes,
            generation=generation,
            stage="select",
            attempt=new_attempt,
            target=target,
            plan=plan,
            config=self.config,
            initial_training=self.initial_training,
            context=context,
            stage_input={"memory_tier": memory_tier},
        )
        self.state["current"] = {
            "task_id": task.task_id,
            "generation": generation,
            "stage": "select",
            "resource": str(current["resource"]),
            "target": target.name,
            "attempt": new_attempt,
            "memory_tier": memory_tier,
            "bundle": str(task.bundle),
            "handle": None,
            "created_at": _now(),
        }
        self.state["state"] = "launching"
        self.state.pop("reason", None)
        self._save()

    def _install_outcome(
        self,
        *,
        plan: GenerationPlan,
        stage: str,
        attempt: int,
        outcome: StageOutcome,
    ) -> Any:
        root = self._stage_dir(plan.generation, stage)
        installed = {}
        for name, source in outcome.artifacts.items():
            destination = root / source.name
            existing_name = next(
                (
                    artifact_name
                    for artifact_name, artifact_path in installed.items()
                    if artifact_path == destination
                ),
                None,
            )
            if existing_name is not None:
                if file_sha256(source) != file_sha256(destination):
                    raise ControllerError(
                        f"stage artifacts {existing_name} and {name} both "
                        f"publish as {destination.name}"
                    )
                installed[name] = destination
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.resolve() != destination.resolve():
                temporary = destination.with_suffix(destination.suffix + ".tmp")
                shutil.copy2(source, temporary)
                temporary.replace(destination)
            installed[name] = destination
        current = self.state.get("current")
        self._check_committed_current = True
        return self.generation_controller.commit_stage(
            plan,
            stage,
            StageOutcome(artifacts=installed, metrics=outcome.metrics),
            task_ids_sha256=self._task_ids_hash(current) if current else None,
        )

    @staticmethod
    def _task_ids_hash(current: Mapping[str, Any]) -> str:
        return canonical_sha256([task["task_id"] for task in current.get("tasks", [current])])

    def _reconcile_committed(self, current: dict[str, Any]) -> bool:
        generation, stage = int(current["generation"]), str(current["stage"])
        record = self._ledger().get("generations", {}).get(str(generation), {})
        committed = record.get("stages", {}).get(stage)
        if committed is None:
            return False
        task_hash = committed.get("task_ids_sha256")
        if task_hash is not None and task_hash != self._task_ids_hash(current):
            raise ControllerError(f"G{generation} {stage} was committed by different tasks")
        if task_hash is None:
            if current.get("kind") == "task_group":
                if not all(t.get("collected_bundle") or t.get("terminal_failure") for t in current["tasks"]):
                    raise ControllerError(f"G{generation} {stage} still has unconfirmed tasks")
            else:
                try:
                    result, outcome = load_stage_result(current["bundle"])
                except ExecutionError as error:
                    raise ControllerError(f"Cannot verify committed G{generation} {stage} result: {error}") from error
                hashes = {key: item["sha256"] for key, item in result["artifacts"].items()}
                expected = {key: item["sha256"] for key, item in committed["artifacts"].items()}
                if (result["task_id"] != current["task_id"] or outcome.metrics != committed["metrics"]
                        or hashes != expected):
                    raise ControllerError(f"G{generation} {stage} result disagrees with the committed stage")
        plan = next(plan for plan in self.plans if plan.generation == generation)
        # Verify the committed prefix and repair its result links before clearing the handle.
        self.generation_controller.next_stage(plan)
        self._archive_completed(current, committed["metrics"])
        return True

    def _archive_completed(self, current: Mapping[str, Any], metrics: Mapping[str, Any]) -> None:
        archived = {**current, "completed_at": _now(), "metrics": dict(metrics)}
        self.state.setdefault("history", []).append(archived)
        self.state["current"] = None
        self.state["state"] = "idle"
        self.state.pop("reason", None)
        self.state.pop("preserve_current_on_retry", None)
        self._save()

    def _publish_calculation_link(
        self,
        *,
        generation: int,
        stage: str,
        bundle: Path,
        grouped: bool = False,
        link_name_override: str | None = None,
    ) -> Path | None:
        work = bundle / "output"
        if not work.is_dir():
            work = bundle / "work"
        if not work.is_dir():
            return None
        target = work
        link_name = target.name
        preferred = {
            "train": "training",
            "retrain": "retraining",
            "label": "calculation",
        }.get(stage)
        if preferred is not None:
            candidates = sorted(
                path
                for path in work.iterdir()
                if path.is_dir() and path.name.startswith(preferred)
            )
            if len(candidates) == 1:
                target = candidates[0]
                link_name = target.name
        elif stage == "explore":
            candidates = sorted(
                path for path in (work / "md").glob("*") if path.is_dir()
            )
            if len(candidates) == 1:
                target = candidates[0]
            attempts = work / "md-attempts.json"
            if attempts.is_file():
                values = _read_json(attempts, {}).get("attempts", [])
                if len(values) == 1 and values[0].get("source_id"):
                    link_name = str(values[0]["source_id"])
            if link_name == work.name:
                link_name = bundle.name

        stage_root = self._stage_dir(generation, stage)
        if link_name_override is not None:
            if not link_name_override or Path(link_name_override).name != link_name_override:
                raise ControllerError("calculation link name must be a simple name")
            link_name = link_name_override
        if grouped and stage == "label":
            link = stage_root / link_name
        elif grouped:
            link = stage_root / "calculations" / link_name
        else:
            link = stage_root / "calculation"
        link.parent.mkdir(parents=True, exist_ok=True)
        relative_target = Path(os.path.relpath(target, start=link.parent))
        if link.is_symlink():
            if Path(os.readlink(link)) == relative_target:
                return link
            link.unlink()
        elif link.exists():
            raise ControllerError(
                f"cannot publish calculation link over existing path: {link}"
            )
        temporary = link.with_name(link.name + ".tmp")
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(relative_target, target_is_directory=True)
        temporary.replace(link)
        return link

    @staticmethod
    def _unknown_became_lost(
        record: dict[str, Any],
        state: str,
    ) -> bool:
        if state != "unknown":
            record.pop("unknown_since", None)
            record.pop("unknown_observations", None)
            return False
        since = record.get("unknown_since")
        if since is None:
            since = time.time()
            record["unknown_since"] = since
            record["unknown_observations"] = 1
        else:
            record["unknown_observations"] = int(
                record.get("unknown_observations", 0)
            ) + 1
        return (
            time.time() - float(since)
            >= _EXECUTION_UNKNOWN_GRACE_SECONDS
        )

    @staticmethod
    def _mark_group_task_failure(
        item: dict[str, Any],
        *,
        stage: str,
        detail: str,
        failure_kind: str,
    ) -> None:
        item["terminal_failure"] = True
        item["failure_kind"] = failure_kind
        item["retryable"] = stage != "label"
        item["failure"] = detail

    def _append_label_tasks(self, current, plan, context, frames):
        size = int(
            self.config.get("labeling", {}).get(
                "structures_per_job", DEFAULT_STRUCTURES_PER_LABEL_JOB
            )
        )
        target_name = self.stage_targets["labeling"]
        tasks = []
        for offset in range(0, len(frames), size):
            stop = min(offset + size, len(frames))
            indices = list(range(offset, stop))
            batch = len(current["tasks"]) + len(tasks) + 1
            stage_input = {"batch_index": batch, "frame_indices": indices}
            task = build_stage_task(
                self.workspace.tasks_dir,
                workflow_root=self.workspace.root,
                workflow_id=self.workflow_id,
                generation=plan.generation,
                stage="label",
                attempt=current["attempt"],
                target=self.targets[target_name],
                plan=plan,
                config=self.config,
                initial_training=self.initial_training,
                context=context,
                workflow_instance_id=self.manifest["instance_id"],
                accepted_input_hashes=self.accepted_input_hashes,
                stage_input=stage_input,
            )
            name = (
                f"{offset + 1:06d}-{frames[offset].get_chemical_formula()}"
                if len(indices) == 1
                else f"{offset + 1:06d}-{stop:06d}"
            )
            tasks.append(
                {
                    "task_id": task.task_id,
                    "batch_index": batch,
                    "frame_indices": indices,
                    "display_name": name,
                    "target": target_name,
                    "bundle": str(task.bundle),
                    "handle": None,
                }
            )
        current["tasks"].extend(tasks)

    @staticmethod
    def _label_request_context(current, context):
        if current.get("request_path"):
            path = Path(current["request_path"])
            if file_sha256(path) != current["request_sha256"]:
                raise ControllerError(
                    "floating label request manifest changed after dispatch"
                )
            context = replace(
                context, artifacts={**context.artifacts, "selected_input": path}
            )
        return context

    def _tick_task_group(
        self,
        current: dict[str, Any],
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> ControllerTick:
        from .execution import StageTask

        stage = str(current["stage"])
        slurm_arrays = current.get(f"slurm_{stage}_arrays", False)
        pending_key = self._pending_submission_key(current)
        maximum = int(current.get("max_concurrent", len(current["tasks"])))
        if stage == "label":
            maximum = int(self.config.get("labeling", {}).get(
                "max_concurrent", DEFAULT_MAX_CONCURRENT
            ))
            # Existing handles stay intact even when the new limit is lower.
            current["max_concurrent"] = maximum
        group_failed = any(
            item.get("terminal_failure") and item.get("retryable", True)
            for item in current["tasks"]
        )
        running = 0
        unknown = 0
        submission_deferred = False

        observed_items = [
            item
            for item in current["tasks"]
            if item.get("handle") is not None
            and not item.get("collected_bundle")
            and not item.get("terminal_failure")
        ]

        def observe(item):
            target = self._task_target(item)
            executor = self.executor_factory(target)
            handle = ExecutionHandle.from_mapping(item["handle"])
            status = executor.inspect(handle)
            return item, executor, handle, status

        def apply_observation(observation):
            nonlocal group_failed, running, unknown
            (
                item,
                executor,
                handle,
                status,
                collected,
                collection_error,
            ) = observation
            item["observed_state"] = status.state
            item["observed_at"] = _now()
            item["detail"] = status.detail
            lost = self._unknown_became_lost(item, status.state)
            if status.state in {"failed", "cancelled"} or lost:
                failure_kind = status.failure_kind
                if failure_kind is None:
                    failure_kind = (
                        "cancelled"
                        if status.state == "cancelled"
                        else "execution_failure"
                    )
                self._mark_group_task_failure(
                    item,
                    stage=stage,
                    detail=(
                        "execution remained unknown beyond the recovery grace "
                        f"period: {status.detail}"
                        if lost
                        else status.detail
                    )
                    or f"{stage} task {item['task_id']} failed",
                    failure_kind=failure_kind,
                )
                if stage != "label":
                    group_failed = True
                else:
                    collect_failure = getattr(executor, "collect_failure", None)
                    if collect_failure is not None:
                        try:
                            item["failure_bundle"] = str(
                                collect_failure(handle)
                            )
                        except ExecutionError as error:
                            item["failure_collection_error"] = str(error)
                self._save()
                return
            if status.state in {"running", "unknown"}:
                if status.state == "unknown":
                    unknown += 1
                else:
                    running += 1
                return
            if collection_error is not None:
                self._mark_group_task_failure(
                    item,
                    stage=stage,
                    detail=str(collection_error),
                    failure_kind="result_validation_failure",
                )
                if stage != "label":
                    group_failed = True
                elif hasattr(executor, "collect_failure"):
                    try:
                        item["failure_bundle"] = str(
                            executor.collect_failure(handle)
                        )
                    except ExecutionError as collection_error:
                        item["failure_collection_error"] = str(
                            collection_error
                        )
                self._save()
                return
            if collected is None:
                raise ControllerError(
                    f"{stage} task {item['task_id']} completed without a result"
                )
            item["collected_bundle"] = str(collected)
            self._publish_calculation_link(
                generation=int(current["generation"]),
                stage=str(current["stage"]),
                bundle=Path(collected),
                grouped=True,
                link_name_override=item.get("display_name"),
            )
            item["completed_at"] = _now()
            self._save()

        if observed_items:
            observations = []
            observed_by_target: dict[str, list[dict[str, Any]]] = {}
            for item in observed_items:
                observed_by_target.setdefault(self._task_target_key(item), []).append(
                    item
                )

            def observe_target(target_items):
                target = self._task_target(target_items[0])
                executor = self.executor_factory(target)
                inspect_many = getattr(executor, "inspect_many", None)
                if callable(inspect_many):
                    handles = [
                        ExecutionHandle.from_mapping(item["handle"])
                        for item in target_items
                    ]
                    statuses = inspect_many(handles)
                    if len(statuses) != len(target_items):
                        raise ControllerError(
                            "batch executor returned the wrong number of "
                            "inspection results"
                        )
                    return [
                        (item, executor, handle, status)
                        for item, handle, status in zip(
                            target_items,
                            handles,
                            statuses,
                            strict=True,
                        )
                    ]
                with ThreadPoolExecutor(
                    max_workers=min(
                        _MAX_PARALLEL_OBSERVATIONS,
                        len(target_items),
                    )
                ) as pool:
                    return list(pool.map(observe, target_items))

            target_groups = list(observed_by_target.values())
            with ThreadPoolExecutor(max_workers=len(target_groups)) as pool:
                for target_observations in pool.map(
                    observe_target,
                    target_groups,
                ):
                    observations.extend(target_observations)

            completed = [
                observation
                for observation in observations
                if observation[3].state
                not in {
                    "failed",
                    "cancelled",
                    "running",
                    "unknown",
                }
            ]
            collections: dict[
                int,
                tuple[Path | None, PermanentExecutionError | None],
            ] = {}
            grouped: dict[str, list[tuple[Any, ...]]] = {}
            for observation in completed:
                grouped.setdefault(
                    self._task_target_key(observation[0]),
                    [],
                ).append(observation)
            for target_observations in grouped.values():
                executor = target_observations[0][1]
                collect_many = getattr(executor, "collect_many", None)
                if callable(collect_many):
                    outputs = collect_many(
                        [
                            observation[2]
                            for observation in target_observations
                        ]
                    )
                    if len(outputs) != len(target_observations):
                        raise ControllerError(
                            "batch executor returned the wrong number of "
                            "collection results"
                        )
                    for observation, output in zip(
                        target_observations,
                        outputs,
                        strict=True,
                    ):
                        if isinstance(output, Path):
                            collections[id(observation[0])] = (
                                output,
                                None,
                            )
                        elif isinstance(
                            output,
                            PermanentExecutionError,
                        ):
                            collections[id(observation[0])] = (
                                None,
                                output,
                            )
                        else:
                            raise ControllerError(
                                "batch executor returned an invalid "
                                "collection result"
                            )
                    continue

                def collect_one(observation):
                    try:
                        return (
                            observation,
                            observation[1].collect(observation[2]),
                            None,
                        )
                    except PermanentExecutionError as error:
                        return observation, None, error

                with ThreadPoolExecutor(
                    max_workers=min(
                        _MAX_PARALLEL_OBSERVATIONS,
                        len(target_observations),
                    )
                ) as pool:
                    for observation, collected, error in pool.map(
                        collect_one,
                        target_observations,
                    ):
                        collections[id(observation[0])] = (
                            collected,
                            error,
                        )

            for item, executor, handle, status in observations:
                collected, collection_error = collections.get(
                    id(item),
                    (None, None),
                )
                apply_observation(
                    (
                        item,
                        executor,
                        handle,
                        status,
                        collected,
                        collection_error,
                    )
                )

        inflight = len(observed_items)
        if slurm_arrays:
            inflight = sum(
                not item.get("collected_bundle") and not item.get("terminal_failure")
                for item in observed_items
            )
        slots = max(0, maximum - inflight)
        launch_candidates = [
            item
            for item in current["tasks"]
            if item.get("handle") is None
            and not item.get("terminal_failure")
        ][:slots]

        def launch(item):
            target = self._task_target(item)
            executor = self.executor_factory(target)
            task = StageTask(
                str(item["task_id"]),
                self.workflow_id,
                int(current["generation"]),
                str(current["stage"]),
                str(item["target"]),
                Path(item["bundle"]),
            )
            try:
                return item, executor.launch(task), None
            except SubmissionDeferred as error:
                return item, None, error
            except PermanentExecutionError as error:
                return item, None, error
            except Exception as error:
                return item, None, error

        def record_launch_results(results):
            nonlocal running, submission_deferred, group_failed
            transport_error: Exception | None = None
            for item, handle, error in results:
                if handle is None and error is None:
                    continue
                if error is None:
                    item["handle"] = asdict(handle)
                    item["submitted_at"] = _now()
                    self.state.pop("last_submission_error", None)
                    self.state.pop("reason", None)
                    running += 1
                elif isinstance(error, SubmissionDeferred):
                    submission_deferred = True
                    self.state["state"] = "waiting"
                    self.state["reason"] = (
                        "Slurm submission capacity is temporarily exhausted; "
                        "the same task will be submitted again"
                    )
                    self.state["last_submission_error"] = str(error)
                elif isinstance(error, PermanentExecutionError):
                    self._mark_group_task_failure(
                        item,
                        stage=stage,
                        detail=str(error),
                        failure_kind="submission_failure",
                    )
                    item["retryable"] = True
                    group_failed = True
                elif transport_error is None:
                    transport_error = error
            self._save()
            if transport_error is not None:
                raise transport_error

        used_bulk_launch = False
        if slurm_arrays and not (should_stop is not None and should_stop()):
            recovering = pending_key in current
            batch_limit_key = f"{stage}_submission_limit"
            if not recovering and launch_candidates and not group_failed:
                first = next(
                    (item for item in launch_candidates
                     if self.targets[item["target"]].executor == "slurm"),
                    None,
                )
                if first is not None and callable(getattr(
                    self.executor_factory(self._task_target(first)), "launch_stage_batch", None,
                )):
                    target_key = self._task_target_key(first)
                    batch_limit = current.get(batch_limit_key, maximum)
                    task_ids = [
                        item["task_id"]
                        for item in launch_candidates
                        if self._task_target_key(item) == target_key
                    ][:batch_limit]
                    current[pending_key] = {
                        "id": uuid.uuid4().hex,
                        "task_ids": task_ids,
                    }
                    self._save()
            intent = current.get(pending_key)
            if intent is not None:
                used_bulk_launch = True
                try:
                    running += self._resolve_slurm_submission(
                        current,
                        recovering=recovering,
                        close_unsubmitted=recovering and len(intent["task_ids"]) > slots,
                    )
                except (SubmissionDeferred, PermanentExecutionError) as error:
                    task_ids = current.pop(pending_key)["task_ids"]
                    if isinstance(error, SubmissionDeferred) and len(task_ids) > 1:
                        current[batch_limit_key] = len(task_ids) // 2
                    first = next(
                        item for item in current["tasks"]
                        if item["task_id"] == task_ids[0]
                    )
                    record_launch_results([(first, None, error)])

        if (
            not used_bulk_launch
            and launch_candidates
            and not group_failed
            and not submission_deferred
            and not (should_stop is not None and should_stop())
            and len(
                {self._task_target_key(item) for item in launch_candidates}
            )
            == 1
        ):
            target = self._task_target(launch_candidates[0])
            executor = self.executor_factory(target)
            launch_many = getattr(executor, "launch_many", None)
            if callable(launch_many):
                tasks = [
                    StageTask(
                        str(item["task_id"]),
                        self.workflow_id,
                        int(current["generation"]),
                        str(current["stage"]),
                        str(item["target"]),
                        Path(item["bundle"]),
                    )
                    for item in launch_candidates
                ]
                outputs = launch_many(tasks)
                if len(outputs) != len(tasks):
                    raise ControllerError(
                        "batch executor returned the wrong number of launch results"
                    )
                results = []
                for item, output in zip(
                    launch_candidates,
                    outputs,
                    strict=True,
                ):
                    if isinstance(output, ExecutionHandle):
                        results.append((item, output, None))
                    elif isinstance(output, Exception):
                        results.append((item, None, output))
                    elif output is None:
                        results.append((item, None, None))
                    else:
                        raise ControllerError(
                            "batch executor returned an invalid launch result"
                        )
                record_launch_results(results)
                used_bulk_launch = True

        for start in range(
            0,
            0 if used_bulk_launch else len(launch_candidates),
            _MAX_PARALLEL_LAUNCHES,
        ):
            if (
                group_failed
                or submission_deferred
                or (should_stop is not None and should_stop())
            ):
                break
            batch = launch_candidates[
                start : start + _MAX_PARALLEL_LAUNCHES
            ]
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                results = list(pool.map(launch, batch))
            record_launch_results(results)

        failures = [
            item
            for item in current["tasks"]
            if item.get("terminal_failure")
            and item.get("retryable", True)
        ]
        skipped_failures = [
            item
            for item in current["tasks"]
            if item.get("terminal_failure")
            and not item.get("retryable", True)
        ]
        active = any(
            item.get("handle") is not None
            and not item.get("collected_bundle")
            and not item.get("terminal_failure")
            for item in current["tasks"]
        )
        if failures and not active:
            self.state["state"] = "failed"
            self.state["reason"] = (
                f"{len(failures)} of {len(current['tasks'])} {stage} tasks failed; "
                "retry will preserve completed task results"
            )
            self._save()
            return ControllerTick(
                "failed",
                int(current["generation"]),
                stage,
                detail=self.state["reason"],
            )
        if any(
            not item.get("collected_bundle")
            and not item.get("terminal_failure")
            for item in current["tasks"]
        ):
            self.state["state"] = (
                "waiting"
                if submission_deferred
                else ("degraded" if unknown else "running")
            )
            if not submission_deferred:
                self.state.pop("last_submission_error", None)
                self.state.pop("reason", None)
            self._save()
            return ControllerTick(
                str(self.state["state"]),
                int(current["generation"]),
                str(current["stage"]),
                detail=(
                    f"{sum(bool(item.get('collected_bundle')) for item in current['tasks'])}/"
                    f"{len(current['tasks'])} {stage} tasks complete; "
                    f"{running} running"
                ),
            )

        plan = next(
            item
            for item in self.plans
            if item.generation == int(current["generation"])
        )
        _, context = self.generation_controller.stage_context(plan, stage)
        context = self._label_request_context(current, context)
        collected_items = [
            item for item in current["tasks"] if item.get("collected_bundle")
        ]
        outcomes: list[StageOutcome] = []
        successful_items = []
        invalid_results = []
        check_receipts = stage == "label" and "coverage_features" in context.artifacts
        if check_receipts:
            from .scientific_data import ScientificDataError, structure_id
            from .workflow_iteration import WorkflowIterationAdapter, WorkflowIterationError
            requested_ids = [structure_id(f) for f in read_atoms(context.artifacts["selected_input"], index=":")]
            protocol = json.loads(context.artifacts["selection_result"].read_text()).get("dft_protocol_sha256")
        for item in collected_items:
            try:
                _, outcome = load_stage_result(item["collected_bundle"])
                if check_receipts:
                    try:
                        received = WorkflowIterationAdapter.dft_receipt(
                            outcome.artifacts, backend=self.config["labeling"]["backend"], protocol=protocol)
                        if list(received) != [requested_ids[i] for i in item["frame_indices"]]:
                            raise WorkflowIterationError("label receipt belongs to a different requested input")
                    except (WorkflowIterationError, ScientificDataError, ValueError, KeyError, OSError) as error:
                        raise ExecutionError(str(error)) from error
            except ExecutionError as error:
                invalid_bundle = item.pop("collected_bundle")
                item.pop("completed_at", None)
                item["invalid_bundle"] = invalid_bundle
                self._mark_group_task_failure(
                    item,
                    stage=stage,
                    detail=str(error),
                    failure_kind="result_validation_failure",
                )
                invalid_results.append(item)
                continue
            outcomes.append(outcome)
            successful_items.append(item)
        if invalid_results:
            self._save()
            if stage != "label":
                self.state["state"] = "failed"
                self.state["reason"] = (
                    f"{len(invalid_results)} collected {stage} task results "
                    "failed validation"
                )
                self._save()
                return ControllerTick(
                    "failed",
                    int(current["generation"]),
                    stage,
                    detail=self.state["reason"],
                )
            skipped_failures = [
                item
                for item in current["tasks"]
                if item.get("terminal_failure")
                and not item.get("retryable", True)
            ]
        if not successful_items:
            self.state["state"] = "stalled"
            self.state["reason"] = (
                f"all {len(skipped_failures)} label tasks failed, were "
                "cancelled, or returned invalid labels; failure evidence "
                "was preserved"
            )
            self._save()
            return ControllerTick(
                "stalled",
                int(current["generation"]),
                stage,
                detail=self.state["reason"],
            )
        from .workflow_iteration import (
            WorkflowIterationAdapter,
            WorkflowIterationError,
        )

        adapter = WorkflowIterationAdapter(
            self.config,
            initial_training=self.initial_training,
            base_dir=self.workspace.root,
        )
        try:
            if stage == "explore":
                merged = adapter.merge_explore_outcomes(context, outcomes)
            elif stage == "label":
                merged = adapter.merge_label_outcomes(
                    context,
                    outcomes,
                    base_count=current.get("base_count") if plan.max_extra_selected else None,
                    successful_frame_indices=[
                        int(index)
                        for item in successful_items
                        for index in item["frame_indices"]
                    ],
                    failures=[
                        {
                            "task_id": str(item["task_id"]),
                            "batch_index": int(item["batch_index"]),
                            "frame_indices": list(item["frame_indices"]),
                            "failure_kind": str(
                                item.get("failure_kind", "unknown")
                            ),
                            "detail": str(item.get("failure", "")),
                            "failure_bundle": item.get("failure_bundle")
                            or item.get("invalid_bundle"),
                            "failure_collection_error": item.get(
                                "failure_collection_error"
                            ),
                        }
                        for item in skipped_failures
                    ],
                )
            else:
                raise ControllerError(f"unsupported grouped stage: {stage}")
        except WorkflowIterationError as error:
            current["merge_failure"] = str(error)
            if stage == "explore" and str(error).startswith(
                "MD exploration produced no safe candidate frames"
            ):
                self.state["state"] = "stalled"
                self.state["reason"] = str(error)
            elif stage == "label":
                for item in successful_items:
                    item["invalid_bundle"] = item.pop("collected_bundle")
                    item.pop("completed_at", None)
                    self._mark_group_task_failure(
                        item,
                        stage=stage,
                        detail=str(error),
                        failure_kind="label_validation_failure",
                    )
                self.state["state"] = "stalled"
                self.state["reason"] = (
                    f"label batch results could not be validated: {error}; "
                    "failure evidence was preserved"
                )
            else:
                self.state["state"] = "failed"
                self.state["reason"] = (
                    f"{stage} results could not be merged: {error}"
                )
            self._save()
            return ControllerTick(
                str(self.state["state"]),
                int(current["generation"]),
                stage,
                detail=self.state["reason"],
            )
        summary = self._install_outcome(
            plan=plan,
            stage=stage,
            attempt=int(current["attempt"]),
            outcome=merged,
        )
        self._archive_completed(current, summary.metrics)
        return ControllerTick(
            "idle",
            plan.generation,
            stage,
            detail=(
                f"merged {len(outcomes)} {stage} tasks; "
                f"{len(skipped_failures)} failed tasks skipped"
            ),
        )

    def tick(
        self,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> ControllerTick:
        self.state = _read_json(self.workspace.controller_file, self.state)
        current = self.state.get("current")
        if self._check_committed_current:
            if current and self._reconcile_committed(current):
                current = None
            self._check_committed_current = False
        if current is not None:
            if current.get("kind") == "task_group":
                result = self._tick_task_group(
                    current,
                    should_stop=should_stop,
                )
                if self.state.get("current") is not None:
                    return result
                current = None
        if current is not None:
            target = self._task_target(current)
            executor = self.executor_factory(target)
            bundle = Path(current["bundle"])
            handle_value = current.get("handle")
            if handle_value is None:
                from .execution import StageTask

                task = StageTask(
                    str(current["task_id"]),
                    self.workflow_id,
                    int(current["generation"]),
                    str(current["stage"]),
                    str(current["target"]),
                    bundle,
                )
                try:
                    handle = executor.launch(task)
                except SubmissionDeferred as error:
                    self.state["state"] = "waiting"
                    self.state["reason"] = (
                        "Slurm submission capacity is temporarily exhausted; "
                        "the same task will be submitted again"
                    )
                    self.state["last_submission_error"] = str(error)
                    self._save()
                    return ControllerTick(
                        "waiting",
                        task.generation,
                        task.stage,
                        task.target,
                        detail=self.state["reason"],
                    )
                except PermanentExecutionError as error:
                    current["terminal_failure"] = True
                    current["failure_kind"] = "submission_failure"
                    current["failure"] = str(error)
                    self.state["state"] = "failed"
                    self.state["reason"] = str(error)
                    self._save()
                    return ControllerTick(
                        "failed",
                        task.generation,
                        task.stage,
                        task.target,
                        detail=str(error),
                    )
                current["handle"] = asdict(handle)
                current["submitted_at"] = _now()
                self.state["state"] = "running"
                self.state.pop("last_transport_error", None)
                self.state.pop("last_submission_error", None)
                self.state.pop("reason", None)
                self._save()
                return ControllerTick(
                    "running",
                    task.generation,
                    task.stage,
                    task.target,
                    handle.execution_id,
                    "submitted",
                )
            handle = ExecutionHandle.from_mapping(handle_value)
            status = executor.inspect(handle)
            current["observed_state"] = status.state
            current["observed_at"] = _now()
            current["detail"] = status.detail
            lost = self._unknown_became_lost(current, status.state)
            if lost:
                status = type(status)(
                    "failed",
                    "execution remained unknown beyond the recovery grace "
                    f"period: {status.detail}",
                )
            if status.state in {"running", "unknown"}:
                self.state["state"] = (
                    "degraded" if status.state == "unknown" else "running"
                )
                if status.state == "unknown":
                    self.state["last_transport_error"] = (
                        status.detail or "execution state is temporarily unknown"
                    )
                self._save()
                return ControllerTick(
                    str(self.state["state"]),
                    int(current["generation"]),
                    str(current["stage"]),
                    str(current["target"]),
                    handle.execution_id,
                    status.detail,
                )
            if status.state in {"failed", "cancelled"}:
                failure_kind = status.failure_kind or (
                    "cancelled" if status.state == "cancelled" else "unknown"
                )
                current["failure_kind"] = failure_kind
                current["failure"] = status.detail or "stage execution failed"
                if (
                    str(current["stage"]) == "select"
                    and failure_kind == "out_of_memory"
                    and int(current.get("memory_tier", 0)) + 1
                    < len(target.memory_ladder)
                ):
                    self.state["reason"] = (
                        f"selection exceeded memory tier "
                        f"{target.memory_ladder[int(current.get('memory_tier', 0))]}; "
                        "retrying with the next configured tier"
                    )
                    self._retry_selection_with_more_memory(current, target)
                    return self.tick(should_stop=should_stop)
                self.state["state"] = "failed"
                self.state["reason"] = current["failure"]
                self._save()
                return ControllerTick(
                    "failed",
                    int(current["generation"]),
                    str(current["stage"]),
                    str(current["target"]),
                    handle.execution_id,
                    self.state["reason"],
                )
            try:
                collected = executor.collect(handle)
            except PermanentExecutionError as error:
                current["terminal_failure"] = True
                current["failure_kind"] = "result_validation_failure"
                current["failure"] = str(error)
                self.state["state"] = "failed"
                self.state["reason"] = str(error)
                self._save()
                return ControllerTick(
                    "failed",
                    int(current["generation"]),
                    str(current["stage"]),
                    str(current["target"]),
                    handle.execution_id,
                    str(error),
                )
            plan = next(
                item for item in self.plans if item.generation == int(current["generation"])
            )
            self._publish_calculation_link(
                generation=plan.generation,
                stage=str(current["stage"]),
                bundle=Path(collected),
            )
            summary = self._install_result(
                plan=plan,
                stage=str(current["stage"]),
                attempt=int(current["attempt"]),
                bundle=collected,
            )
            self._archive_completed(current, summary.metrics)
            if summary.generation_complete and summary.accepted is False:
                self.state["state"] = "rejected"
                self.state["reason"] = f"generation {plan.generation} failed evaluation"
                self._save()
                return ControllerTick("rejected", plan.generation, summary.stage)

        next_value = self._next()
        if next_value is None:
            terminal_state = str(self.state["state"])
            return ControllerTick(
                terminal_state,
                generation=(
                    self.state.get("completed_generation")
                    if terminal_state == "complete"
                    else None
                ),
                detail=str(self.state.get("reason", "")),
            )
        plan, stage, context = next_value
        if stage == "explore":
            from .workflow_iteration import WorkflowIterationAdapter

            adapter = WorkflowIterationAdapter(
                self.config,
                initial_training=self.initial_training,
                base_dir=self.workspace.root,
            )
            attempt_specs = adapter.plan_explore_attempts(context)
            if not attempt_specs:
                self.state["state"] = "coverage_exhausted"
                self.state["reason"] = (
                    "sampling coverage is exhausted for the active model, "
                    "but acquisition evidence has not established workflow "
                    "convergence"
                )
                self.state["current"] = None
                self._save()
                return ControllerTick(
                    "coverage_exhausted",
                    plan.generation,
                    stage,
                    detail=self.state["reason"],
                )
            attempt = self._attempt(plan.generation, stage)
            tasks = []
            for spec in attempt_specs:
                target_name = self.sampling_route_targets.get(
                    str(spec["route_id"]),
                    self.stage_targets["sampling"],
                )
                target = self.targets[target_name]
                task = build_stage_task(
                    self.workspace.tasks_dir,
                    workflow_root=self.workspace.root,
                    workflow_id=self.workflow_id,
                    generation=plan.generation,
                    stage=stage,
                    attempt=attempt,
                    target=target,
                    plan=plan,
                    config=self.config,
                    initial_training=self.initial_training,
                    context=context,
                    workflow_instance_id=self.manifest["instance_id"],
                    accepted_input_hashes=self.accepted_input_hashes,
                    stage_input={
                        "route_id": spec["route_id"],
                        "attempt_ids": [spec["attempt_id"]],
                        "allow_empty": True,
                    },
                )
                tasks.append(
                    {
                        "task_id": task.task_id,
                        "route_id": spec["route_id"],
                        "route_fingerprint": spec["route_fingerprint"],
                        "scenario_attempt_id": spec["attempt_id"],
                        "temperature": spec["temperature"],
                        "steps": spec["steps"],
                        "target_level": spec["target_level"],
                        "replica": spec["replica"],
                        "target": target_name,
                        "bundle": str(task.bundle),
                        "handle": None,
                    }
                )
            self.state["current"] = {
                "kind": "task_group",
                "generation": plan.generation,
                "stage": stage,
                "resource": "sampling",
                "attempt": attempt,
                "tasks": tasks,
                "created_at": _now(),
            }
            if self.config.get("md", {}).get("backend", "lammps") == "lammps" and any(
                self.targets[item["target"]].executor == "slurm" for item in tasks
            ):
                self.state["current"]["slurm_explore_arrays"] = True
            self.state["state"] = "launching"
            self._save()
            return self.tick(should_stop=should_stop)
        if stage == "label" and self.config.get("labeling", {}).get("backend", "vasp") in {"vasp", "abacus"}:
            source = context.artifacts["selected_input"]
            frames = read_atoms(source, index=":") if source.stat().st_size else []
            base_count = len(frames)
            if plan.max_extra_selected and "selection_result" in context.artifacts:
                base_count = _read_json(context.artifacts["selection_result"], {}).get("base_count", len(frames))
            target_name = self.stage_targets["labeling"]
            target = self.targets[target_name]
            current = {
                "kind": "task_group", "generation": plan.generation, "stage": stage,
                "resource": "labeling", "attempt": self._attempt(plan.generation, stage),
                "max_concurrent": int(self.config.get("labeling", {}).get("max_concurrent", DEFAULT_MAX_CONCURRENT)),
                "tasks": [], "created_at": _now(), "base_count": base_count,
            }
            if plan.max_extra_selected:
                current["extra_count"] = len(frames) - base_count
            if target.executor == "slurm":
                current["slurm_label_arrays"] = True
            if frames:
                self._append_label_tasks(current, plan, context, frames)
            if current["tasks"]:
                self.state["current"] = current
                self.state["state"] = "launching"
                self._save()
                return self.tick(should_stop=should_stop)
        empty_label = bool(
            stage == "label"
            and context.artifacts["selected_input"].stat().st_size == 0
        )
        resource = (
            "analysis"
            if empty_label
            else _RESOURCE_FOR_STAGE[stage]
        )
        target_name = self.stage_targets[resource]
        target = self.targets[target_name]
        attempt = self._attempt(plan.generation, stage)
        memory_tier = 0
        if stage == "select" and target.memory_ladder:
            memory_tier = max(
                (
                    int(item.get("memory_tier", 0))
                    for item in self.state.get("history", [])
                    if int(item.get("generation", -1)) == plan.generation
                    and item.get("stage") == "select"
                ),
                default=0,
            )
        task = build_stage_task(
            self.workspace.tasks_dir,
            workflow_root=self.workspace.root,
            workflow_id=self.workflow_id,
            generation=plan.generation,
            stage=stage,
            attempt=attempt,
            target=target,
            plan=plan,
            config=self.config,
            initial_training=self.initial_training,
            context=context,
            workflow_instance_id=self.manifest["instance_id"],
            accepted_input_hashes=self.accepted_input_hashes,
            stage_input=(
                {"empty_selection": True}
                if empty_label
                else ({"memory_tier": memory_tier} if stage == "select" and target.memory_ladder else None)
            ),
        )
        self.state["current"] = {
            "task_id": task.task_id,
            "generation": plan.generation,
            "stage": stage,
            "resource": resource,
            "target": target_name,
            "attempt": attempt,
            **(
                {"memory_tier": memory_tier}
                if stage == "select" and target.memory_ladder
                else {}
            ),
            "bundle": str(task.bundle),
            "handle": None,
            "created_at": _now(),
        }
        self.state["state"] = "launching"
        self._save()
        # Launch in the same tick; the persisted intent makes this retry-safe.
        return self.tick(should_stop=should_stop)

    def retry(self, *, recover_rejected: bool = False) -> None:
        state = str(self.state.get("state", "idle"))
        current = self.state.get("current") or {}
        if state == "complete":
            raise ControllerError("workflow is already complete")
        if state == "rejected" and not recover_rejected:
            raise ControllerError("workflow is rejected; explicit recovery is required")
        if current and self._reconcile_committed(current):
            current = {}
            if not recover_rejected:
                return
        if not recover_rejected and state == "failed" and (
            self.state.pop("preserve_current_on_retry", False)
            or current.get(self._pending_submission_key(current))
        ):
            self.state["state"] = "launching"
            self.state.pop("reason", None)
            self._save()
            return
        if recover_rejected:
            ledger = self._ledger()
            rejected = [
                plan
                for plan in self.plans
                if ledger.get("generations", {})
                .get(str(plan.generation), {})
                .get("accepted")
                is False
            ]
            if not rejected:
                raise ControllerError("controller says rejected but ledger has no rejected generation")
            self.generation_controller.reopen_rejected(rejected[0])
        current = self.state.get("current")
        if current is not None:
            if current.get("kind") == "task_group":
                plan = next(
                    plan
                    for plan in self.plans
                    if plan.generation == int(current["generation"])
                )
                _, context = self.generation_controller.stage_context(
                    plan,
                    str(current["stage"]),
                )
                context = self._label_request_context(current, context)
                new_attempt = int(current.get("attempt", 1)) + 1
                retried = 0
                for item in current["tasks"]:
                    if item.get("collected_bundle") or not item.get(
                        "retryable", True
                    ):
                        continue
                    handle = item.get("handle")
                    item.setdefault("retry_history", []).append(
                        {
                            "task_id": item["task_id"],
                            "bundle": item["bundle"],
                            "handle": handle,
                            "failed_at": _now(),
                            "failure": item.get("detail")
                            or self.state.get("reason", "manual retry"),
                            "failure_kind": item.get("failure_kind"),
                            "failure_bundle": item.get("failure_bundle"),
                            "invalid_bundle": item.get("invalid_bundle"),
                            "failure_collection_error": item.get(
                                "failure_collection_error"
                            ),
                        }
                    )
                    target_name = str(item["target"])
                    target = self.targets[target_name]
                    if current["stage"] == "explore":
                        stage_input = {
                            "route_id": item["route_id"],
                            "attempt_ids": [
                                item["scenario_attempt_id"]
                            ],
                            "allow_empty": True,
                        }
                    elif current["stage"] == "label":
                        stage_input = {
                            "batch_index": item["batch_index"],
                            "frame_indices": list(item["frame_indices"]),
                        }
                    else:
                        raise ControllerError(
                            f"unsupported grouped retry stage: "
                            f"{current['stage']}"
                        )
                    task = build_stage_task(
                        self.workspace.tasks_dir,
                        workflow_root=self.workspace.root,
                        workflow_id=self.workflow_id,
                        workflow_instance_id=self.manifest["instance_id"],
                        accepted_input_hashes=self.accepted_input_hashes,
                        generation=plan.generation,
                        stage=str(current["stage"]),
                        attempt=new_attempt,
                        target=target,
                        plan=plan,
                        config=self.config,
                        initial_training=self.initial_training,
                        context=context,
                        stage_input=stage_input,
                    )
                    item["task_id"] = task.task_id
                    item["bundle"] = str(task.bundle)
                    item["handle"] = None
                    item.pop("terminal_failure", None)
                    item.pop("failure", None)
                    item.pop("observed_state", None)
                    item.pop("observed_at", None)
                    item.pop("detail", None)
                    item.pop("failure_kind", None)
                    item.pop("retryable", None)
                    item.pop("failure_bundle", None)
                    item.pop("invalid_bundle", None)
                    item.pop("failure_collection_error", None)
                    item.pop("completed_at", None)
                    item.pop("cancellation", None)
                    item.pop("cancellation_requested_at", None)
                    retried += 1
                if not retried:
                    if any(
                        item.get("collected_bundle")
                        for item in current["tasks"]
                    ):
                        current["merge_retry_count"] = int(
                            current.get("merge_retry_count", 0)
                        ) + 1
                        self.state["state"] = "launching"
                        self.state.pop("reason", None)
                        self._save()
                        return
                    raise ControllerError(
                        f"{current['stage']} task group has no failed or "
                        "unfinished tasks to retry"
                    )
                current["attempt"] = new_attempt
                current.pop("cancellations", None)
                self.state["state"] = "launching"
                self.state.pop("reason", None)
                self._save()
                return
            archived = dict(current)
            archived["failed_at"] = _now()
            archived["failure"] = self.state.get("reason", "manual retry")
            self.state.setdefault("history", []).append(archived)
        self.state["current"] = None
        self.state["state"] = "idle"
        self.state.pop("reason", None)
        self._save()

    @staticmethod
    def _current_execution_is_terminal(current: Mapping[str, Any]) -> bool:
        if current.get("kind") == "task_group":
            return not current.get(PersistentController._pending_submission_key(current)) and all(
                item.get("collected_bundle")
                or item.get("terminal_failure")
                or item.get("observed_state")
                in {"completed", "failed", "cancelled"}
                for item in current.get("tasks", [])
            )
        if current.get("handle") is None:
            return True
        return current.get("observed_state") in {
            "completed",
            "failed",
            "cancelled",
        }

    def _inspect_restart_current(self) -> dict[str, Any] | None:
        """Refresh a copy only: previews never collect, cancel, submit, or save."""
        current = deepcopy(self.state.get("current"))
        if current is None:
            return None
        tasks = current.get("tasks", []) if current.get("kind") == "task_group" else [current]
        pending: dict[str, list[dict[str, Any]]] = {}
        for item in tasks:
            if item.get("collected_bundle") or item.get("terminal_failure"):
                continue
            if item.get("observed_state") in {"completed", "failed", "cancelled"}:
                continue
            if item.get("handle") is not None:
                pending.setdefault(self._task_target_key(item), []).append(item)
        for items in pending.values():
            try:
                executor = self.executor_factory(self._task_target(items[0]))
                handles = tuple(ExecutionHandle.from_mapping(item["handle"]) for item in items)
                inspect_many = getattr(executor, "inspect_many", None)
                statuses = tuple(inspect_many(handles)) if callable(inspect_many) else tuple(
                    executor.inspect(handle) for handle in handles
                )
                if len(statuses) != len(items):
                    raise ExecutionError("scheduler returned an incomplete job status response")
            except ExecutionError as error:
                statuses = tuple(ExecutionStatus("unknown", str(error)) for _ in items)
            for item, status in zip(items, statuses):
                item.update(observed_state=status.state, observed_at=_now(), detail=status.detail)
        return current

    def plan_restart(
        self, *, generation: int | None = None, from_stage: str,
        task_scope: str = "failed", force: bool = False,
    ) -> RestartPlan:
        """Inspect execution state and preview a restart without writing anything."""
        plan, _ = self._plan_restart(
            generation=generation, from_stage=from_stage, task_scope=task_scope, force=force,
        )
        return plan

    def _plan_restart(
        self,
        *,
        generation: int | None = None,
        from_stage: str,
        task_scope: str = "failed",
        force: bool = False,
    ) -> tuple[RestartPlan, dict[str, Any] | None]:
        """Validate and describe an explicit restart without changing state."""

        if task_scope not in {"failed", "all"}:
            raise ControllerError("restart task scope must be 'failed' or 'all'")
        ledger = self._ledger()
        records = ledger.get("generations", {})
        entered = sorted(
            int(key)
            for key, value in records.items()
            if isinstance(value, Mapping) and value.get("stages") is not None
        )
        if not entered:
            raise ControllerError("no generation has started")
        if generation is None:
            generation = entered[-1]
        if generation not in entered:
            raise ControllerError(f"generation {generation} has not started")
        if generation != entered[-1]:
            raise ControllerError(
                "restart only supports the latest entered generation; "
                f"generation {entered[-1]} already depends on generation {generation}"
            )
        record = records[str(generation)]
        if record.get("complete") and record.get("accepted") is True:
            raise ControllerError(
                "restart does not rewrite an accepted generation; start or "
                "extend the workflow with a new generation instead"
            )
        try:
            sequence = generation_stage_sequence(record)
        except ValueError as error:
            raise ControllerError(str(error)) from error
        if from_stage not in sequence:
            raise ControllerError(
                f"stage {from_stage!r} is not part of generation {generation}; "
                f"choose one of: {', '.join(sequence)}"
            )
        stage_records = record.get("stages", {})
        completed_count = 0
        while (
            completed_count < len(sequence)
            and sequence[completed_count] in stage_records
        ):
            completed_count += 1
        if any(stage in stage_records for stage in sequence[completed_count + 1 :]):
            raise ControllerError(
                f"generation {generation} has a non-contiguous stage ledger"
            )
        start = sequence.index(from_stage)
        if start > completed_count:
            expected = sequence[completed_count]
            raise ControllerError(
                f"generation {generation} has not reached {from_stage}; "
                f"its next stage is {expected}"
            )

        current = self._inspect_restart_current()
        unconfirmed = []
        preserved_tasks = 0
        collectable_tasks = 0
        retried_tasks = 0
        if current is not None:
            current_generation = int(current.get("generation", -1))
            current_stage = str(current.get("stage", ""))
            if current_generation != generation:
                raise ControllerError(
                    "controller execution does not belong to the requested generation"
                )
            if not self._current_execution_is_terminal(current):
                tasks = current.get("tasks", []) if current.get("kind") == "task_group" else [current]
                for item in tasks:
                    if (item.get("collected_bundle") or item.get("terminal_failure")
                            or item.get("observed_state") in {"completed", "failed", "cancelled"}):
                        continue
                    unconfirmed.append({
                        "execution_id": (item.get("handle") or {}).get("execution_id"),
                        "target": item.get("target"),
                        "state": item.get("observed_state", "unknown"),
                        "detail": item.get("detail", "execution has no confirmed terminal state"),
                    })
                if not force:
                    details = "; ".join(
                        f"job {job['execution_id'] or 'unknown'} on target {job['target']}: {job['detail']}"
                        for job in unconfirmed[:8]
                    )
                    raise ControllerError(
                        f"restart is waiting for {len(unconfirmed)} execution(s): {details}. "
                        "Cancellation may still be cleaning up on the node. Retry after cleanup, "
                        "or use --force to abandon these attempts and start in new directories. "
                        "--force does not cancel old jobs; they may still consume resources."
                    )
            if current_stage == from_stage and current.get("kind") == "task_group":
                tasks = current["tasks"]
                if task_scope == "failed":
                    preserved_tasks = sum(bool(item.get("collected_bundle")) for item in tasks)
                    collectable_tasks = sum(self._awaiting_collection(item) for item in tasks)
                    if preserved_tasks == len(tasks):
                        raise ControllerError(f"{from_stage} has no failed or unfinished tasks to retry")
                retried_tasks = len(tasks) - preserved_tasks - collectable_tasks

        return RestartPlan(
            generation=generation,
            from_stage=from_stage,
            task_scope=task_scope,
            reused_stages=tuple(sequence[:start]),
            restarted_stages=tuple(sequence[start:]),
            preserved_tasks=preserved_tasks,
            collectable_tasks=collectable_tasks,
            retried_tasks=retried_tasks,
            force=force,
            unconfirmed_jobs=tuple(unconfirmed),
        ), current

    @staticmethod
    def _awaiting_collection(item: Mapping[str, Any]) -> bool:
        return bool(item.get("handle") and not item.get("collected_bundle")
                    and not item.get("terminal_failure") and item.get("observed_state") == "completed")

    def restart_from(
        self,
        *,
        generation: int | None = None,
        from_stage: str,
        task_scope: str = "failed",
        force: bool = False,
    ) -> RestartPlan:
        """Restart the latest unfinished generation from a chosen stage."""

        plan, current = self._plan_restart(
            generation=generation,
            from_stage=from_stage,
            task_scope=task_scope,
            force=force,
        )
        return self._apply_restart(plan, current)

    def _apply_restart(self, plan: RestartPlan, current: dict[str, Any] | None) -> RestartPlan:
        """Apply the scheduler observations validated under the workflow control lock."""
        generation, from_stage, task_scope = plan.generation, plan.from_stage, plan.task_scope
        generation_plan = next(
            item for item in self.plans if item.generation == generation
        )
        retry_current_group = bool(
            task_scope == "failed"
            and current is not None
            and int(current.get("generation", -1)) == generation
            and current.get("stage") == from_stage
            and current.get("kind") == "task_group"
        )

        if retry_current_group and plan.collectable_tasks:
            for item in current["tasks"]:
                if not self._awaiting_collection(item):
                    continue
                handle = ExecutionHandle.from_mapping(item["handle"])
                try:
                    bundle = self.executor_factory(self._task_target(item)).collect(handle)
                    try:
                        result, _ = load_stage_result(bundle)
                    except ExecutionError as error:
                        raise PermanentExecutionError(str(error)) from error
                    if result["task_id"] != item["task_id"]:
                        raise PermanentExecutionError("collected result belongs to another task")
                except PermanentExecutionError as error:
                    item.update(failure_kind="result_validation_failure", detail=str(error))
                    plan = replace(plan, retried_tasks=plan.retried_tasks + 1,
                                   collectable_tasks=plan.collectable_tasks - 1)
                    continue
                except (ExecutionError, OSError) as error:
                    raise ControllerError(f"Could not collect job {handle.execution_id}; retry restart: {error}") from error
                item.update(collected_bundle=str(bundle), completed_at=_now())
                self._publish_calculation_link(generation=generation, stage=from_stage,
                                              bundle=Path(bundle), grouped=True,
                                              link_name_override=item.get("display_name"))

        try:
            self.generation_controller.reopen_from(
                generation_plan,
                from_stage=from_stage,
            )
        except IterationError as error:
            raise ControllerError(str(error)) from error
        self.state["current"] = current
        if retry_current_group:
            assert current is not None
            if plan.unconfirmed_jobs:
                archived = deepcopy(current)
                archived["abandoned_at"] = _now()
                archived["abandoned_jobs"] = list(plan.unconfirmed_jobs)
                self.state.setdefault("history", []).append(archived)
            current.pop(self._pending_submission_key(current), None)
            for item in current["tasks"]:
                if not item.get("collected_bundle"):
                    item["retryable"] = True
            self.state["state"] = "failed"
            self.state["reason"] = "explicit stage restart"
            self.retry()
            return plan

        if current is not None:
            archived = deepcopy(current)
            archived["superseded_at"] = _now()
            archived["superseded_by"] = {
                "generation": generation,
                "from_stage": from_stage,
                "task_scope": task_scope,
            }
            if plan.unconfirmed_jobs:
                archived["abandoned_at"] = _now()
                archived["abandoned_jobs"] = list(plan.unconfirmed_jobs)
            self.state.setdefault("history", []).append(archived)
        self.state["current"] = None
        self.state["state"] = "idle"
        self.state.pop("reason", None)
        self.state.pop("preserve_current_on_retry", None)
        self.state.pop("activation_diagnosis_generation", None)
        self._save()
        return plan

    def resume_stopped(self) -> None:
        """Reconcile stop/cancel state before a controller is restarted."""

        current = self.state.get("current")
        if current and self._reconcile_committed(current):
            return
        if self.state.get("state") != "stopped":
            return
        if current is None:
            self.state["state"] = "idle"
            self.state.pop("reason", None)
            self._save()
            return
        if current.get("kind") == "task_group":
            stage = str(current["stage"])
            cancellation_seen = False
            for item in current["tasks"]:
                if item.get("collected_bundle"):
                    continue
                cancellation = item.get("cancellation")
                if cancellation is None:
                    continue
                cancellation_seen = True
                handle_value = item.get("handle")
                if handle_value is None:
                    self._mark_group_task_failure(
                        item,
                        stage=stage,
                        detail="task was stopped before launch",
                        failure_kind="cancelled",
                    )
                    continue
                executor = self.executor_factory(
                    self._task_target(item)
                )
                handle = ExecutionHandle.from_mapping(handle_value)
                recorded_state = item.get("observed_state")
                if recorded_state in {"completed", "failed", "cancelled"}:
                    status = ExecutionStatus(
                        str(recorded_state),
                        str(item.get("detail") or ""),
                        item.get("failure_kind"),
                    )
                else:
                    status = executor.inspect(handle)
                item["observed_state"] = status.state
                item["observed_at"] = _now()
                item["detail"] = status.detail
                if status.state == "completed":
                    try:
                        collected = executor.collect(handle)
                    except PermanentExecutionError as error:
                        self._mark_group_task_failure(
                            item,
                            stage=stage,
                            detail=str(error),
                            failure_kind="result_validation_failure",
                        )
                        continue
                    item["collected_bundle"] = str(collected)
                    item["completed_at"] = _now()
                    self._publish_calculation_link(
                        generation=int(current["generation"]),
                        stage=str(current["stage"]),
                        bundle=Path(collected),
                        grouped=True,
                        link_name_override=item.get("display_name"),
                    )
                elif status.state in {"failed", "cancelled"}:
                    self._mark_group_task_failure(
                        item,
                        stage=stage,
                        detail=(
                            status.detail
                            or "cancelled execution is terminal"
                        ),
                        failure_kind=status.failure_kind or "cancelled",
                    )
                else:
                    self._save()
                    raise ControllerError(
                        "workflow cancellation is not terminal yet; run resume "
                        "again after the scheduler finishes cancelling current jobs"
                    )
            if cancellation_seen and any(
                item.get("terminal_failure") for item in current["tasks"]
            ):
                if stage == "label":
                    if not any(
                        item.get("collected_bundle")
                        for item in current["tasks"]
                    ):
                        for item in current["tasks"]:
                            if item.get("cancellation") is not None:
                                item["retryable"] = True
                        self.state["state"] = "failed"
                        self.state["reason"] = (
                            "stopped label task group has no collected labels; "
                            "retrying cancelled tasks with a new attempt"
                        )
                        self._save()
                        self.retry()
                        return
                    self.state["state"] = "launching"
                    self.state.pop("reason", None)
                    self._save()
                    return
                self.state["state"] = "failed"
                self.state["reason"] = (
                    "stopped task group is terminal; retrying only unfinished "
                    "tasks with a new attempt"
                )
                self._save()
                self.retry()
                return
            self.state["state"] = "launching"
            self.state.pop("reason", None)
            self._save()
            return

        cancellation = current.get("cancellation")
        if cancellation is None:
            self.state["state"] = "running"
            self.state.pop("reason", None)
            self._save()
            return
        handle_value = current.get("handle")
        if handle_value is None:
            self.state["state"] = "failed"
            self.state["reason"] = "stopped task has no execution handle"
            self._save()
            self.retry()
            return
        executor = self.executor_factory(
            self._task_target(current)
        )
        handle = ExecutionHandle.from_mapping(handle_value)
        status = executor.inspect(handle)
        current["observed_state"] = status.state
        current["observed_at"] = _now()
        current["detail"] = status.detail
        if status.state == "completed":
            self.state["state"] = "running"
            self.state.pop("reason", None)
            self._save()
            return
        if status.state in {"failed", "cancelled"}:
            self.state["state"] = "failed"
            self.state["reason"] = (
                status.detail or "cancelled execution is terminal"
            )
            self._save()
            self.retry()
            return
        self._save()
        raise ControllerError(
            "workflow cancellation is not terminal yet; run resume again after "
            "the scheduler finishes cancelling the current job"
        )


def run_controller(project: str | Path, *, poll_interval: float | None = None) -> int:
    """Hold the workflow controller lock and supervise until a terminal state."""

    workspace = WorkflowWorkspace.locate(project)
    interval = poll_interval
    if interval is None:
        config, _ = load_config(workspace.project_file)
        interval = config.get("execution", {}).get("poll_interval", 30.0)
    try:
        interval = validated_poll_interval(interval)
    except ConfigError as error:
        raise ControllerError(str(error)) from error
    stop_event = threading.Event()
    stop_signals: list[int] = []

    def request_stop(signum, _frame) -> None:
        stop_signals.append(int(signum))
        stop_event.set()

    previous_handlers = {
        signum: signal.getsignal(signum)
        for signum in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        for signum in previous_handlers:
            signal.signal(signum, request_stop)
        with workspace.controller_lock.open("a+", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ControllerError(
                    "workflow controller is already running"
                ) from error
            if workspace.restart_checkpoint.exists():
                raise ControllerError("An interrupted restart must be recovered with workflow resume or workflow restart before launching a controller.")
            workspace.controller_pid.write_text(
                f"{os.getpid()}\n", encoding="utf-8"
            )
            controller = PersistentController(workspace.root)
            previous_state = str(controller.state.get("state") or "")
            previous_reason = str(controller.state.get("reason") or "")
            start_context = controller.state.pop("notification_start", {})
            start_kind = start_context.get("kind") or (
                "recovered" if previous_state in {"running", "launching", "degraded", "waiting"}
                or "external signal" in previous_reason else
                "resumed" if previous_state == "stopped" else "started"
            )
            controller.state["notification_session"] = uuid.uuid4().hex
            stop_marker = workspace.internal_dir / STOP_REQUEST_NAME
            if stop_marker.exists():
                # Any marker left over belongs to a stop that already finished.
                try:
                    stop_marker.unlink()
                except OSError:
                    pass
            controller.state["pid"] = os.getpid()
            controller.state["host"] = os.uname().nodename
            controller.state["process_birth"] = _process_field(os.getpid(), "lstart=")
            controller.state["started_at"] = _now()
            controller.state["state"] = "running"
            controller.state.pop("reason", None)
            controller._save()
            try:
                from .notifications import build_workflow_notifier

                notifier = build_workflow_notifier(
                    controller.config,
                    workspace,
                )
            except Exception as error:
                notifier = None
                print(
                    f"NepTrain notification warning: cannot initialize "
                    f"notifications: {error}",
                    file=sys.stderr,
                    flush=True,
                )

            def report_progress(tick: ControllerTick) -> None:
                if notifier is None:
                    return
                try:
                    notifier.observe(
                        workflow_id=controller.workflow_id,
                        plans=controller.plans,
                        controller_state=controller.state,
                        tick=tick,
                    )
                except Exception as error:
                    print(
                        f"NepTrain notification warning: {error}",
                        file=sys.stderr,
                        flush=True,
                    )

            def report_controller_event(kind: str, detail: str = "") -> None:
                if notifier is None:
                    return
                try:
                    from .notifications import _lifecycle_event
                    notifier.enqueue(_lifecycle_event(
                        controller.workflow_id, workspace.root, kind,
                        {**controller.state, "notification_start": start_context},
                        controller.state["notification_session"], detail=detail,
                    ))
                except Exception as error:
                    print(f"NepTrain notification warning: {error}", file=sys.stderr, flush=True)

            startup_reported = False
            try:
                while not stop_event.is_set():
                    try:
                        tick = controller.tick(
                            should_stop=stop_event.is_set,
                        )
                        if tick.state != "degraded":
                            recovered = controller.state.pop(
                                "last_transport_error", None
                            )
                            if recovered is not None or controller.state.get(
                                "transport_failures", 0
                            ):
                                controller.state["transport_failures"] = 0
                                controller._save()
                            if controller.state.get("internal_failures"):
                                controller.state["internal_failures"] = 0
                                controller.state.pop("last_internal_error", None)
                                controller._save()
                    except ExecutionError as error:
                        failures = (
                            int(controller.state.get("transport_failures", 0))
                            + 1
                        )
                        controller.state["transport_failures"] = failures
                        controller.state["last_transport_error"] = str(error)
                        # A scheduler/SSH timeout says nothing about the
                        # scientific task's state. Keep the immutable handle
                        # and continue observing it until transport recovers
                        # or the scheduler reports a real terminal result.
                        controller.state["state"] = "degraded"
                        controller.state.pop("reason", None)
                        controller._save()
                        tick = ControllerTick(
                            "degraded",
                            detail=str(error),
                        )
                    except Exception as error:
                        # A transient fault (shared-storage hiccup, malformed
                        # scheduler reply, ...) must not end a multi-day run;
                        # the workflow keeps its immutable handles and retries.
                        failures = (
                            int(controller.state.get("internal_failures", 0))
                            + 1
                        )
                        controller.state["internal_failures"] = failures
                        controller.state["last_internal_error"] = (
                            f"{type(error).__name__}: {error}"
                        )
                        controller.state["state"] = "degraded"
                        controller.state.pop("reason", None)
                        controller._save()
                        tick = ControllerTick("degraded", detail=str(error))
                        if failures >= MAX_INTERNAL_FAILURES:
                            raise
                    if not startup_reported and tick.state not in {
                        "complete", "rejected", "failed", "stalled", "budget_exhausted", "coverage_exhausted", "diagnosis_required",
                    }:
                        report_controller_event(start_kind, start_context.get("detail", ""))
                        startup_reported = True
                    report_progress(tick)
                    if tick.state in {
                        "complete",
                        "rejected",
                        "failed",
                        "stalled",
                        "budget_exhausted",
                        "coverage_exhausted", "diagnosis_required",
                    }:
                        return 0 if tick.state == "complete" else 2
                    stop_event.wait(min(interval, threading.TIMEOUT_MAX))
                # A stop request is recorded on disk by stop_controller(); the
                # same SIGTERM without that marker comes from outside the
                # workflow (site reaper, node shutdown, ...) and is reported.
                requested = (workspace.internal_dir / STOP_REQUEST_NAME).exists()
                if requested:
                    try:
                        (workspace.internal_dir / STOP_REQUEST_NAME).unlink()
                    except OSError:
                        pass
                    controller.state["state"] = "stopped"
                    controller.state["reason"] = "controller stopped by user"
                    controller._save()
                    return 0
                name = (
                    signal.Signals(stop_signals[-1]).name
                    if stop_signals
                    else "unknown"
                )
                controller.state["state"] = "stopped"
                controller.state["reason"] = (
                    f"controller terminated by an external signal ({name})"
                )
                controller._save()
                report_controller_event(
                    "interrupted", f"The controller received external signal {name}, not a workflow stop request.",
                )
                return 1
            except Exception as error:
                # An internal controller failure does not say that a submitted
                # scheduler task failed.  Preserve immutable handles so resume
                # reconciles the existing work instead of submitting duplicates.
                if controller.state.get("current") is not None:
                    controller.state["preserve_current_on_retry"] = True
                controller.state["state"] = "failed"
                controller.state["reason"] = str(error)
                controller._save()
                report_progress(
                    ControllerTick(
                        "failed",
                        detail=str(error),
                    )
                )
                raise
            finally:
                if notifier is not None:
                    try:
                        notifier.close()
                    except Exception as error:
                        print(
                            "NepTrain notification warning: cannot stop "
                            f"notification thread: {error}",
                            file=sys.stderr,
                            flush=True,
                        )
                try:
                    if (
                        workspace.controller_pid.read_text(
                            encoding="utf-8"
                        ).strip()
                        == str(os.getpid())
                    ):
                        workspace.controller_pid.unlink()
                except FileNotFoundError:
                    pass
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def start_controller(
    project: str | Path,
    *,
    foreground: bool = False,
    poll_interval: float | None = None,
) -> int:
    workspace = WorkflowWorkspace.locate(project)
    if workspace.restart_checkpoint.exists():
        raise ControllerError("An interrupted restart must be recovered with workflow resume or workflow restart before launching a controller.")
    if controller_running(workspace.root):
        raise ControllerError("workflow controller is already running")
    if foreground:
        return run_controller(workspace.root, poll_interval=poll_interval)
    command = [*_controller_command(), "controller", str(workspace.root)]
    if poll_interval is not None:
        command.extend(["--poll-interval", str(poll_interval)])
    workspace.controller_log.parent.mkdir(parents=True, exist_ok=True)
    log = workspace.controller_log.open("ab")
    environment = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[2])
    python_path = [
        str(Path(item).expanduser().resolve())
        for item in environment.get("PYTHONPATH", "").split(os.pathsep)
        if item
    ]
    if source_root not in python_path:
        python_path.insert(0, source_root)
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    try:
        process = subprocess.Popen(
            command,
            cwd=workspace.root,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )
    finally:
        log.close()
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if workspace.controller_pid.is_file() and controller_running(workspace.root):
            try:
                state = _read_json(workspace.controller_file)
            except ControllerError:
                state = {}
            # The controller can finish its first tick before the parent gets
            # scheduled again.  In that case a live, lock-owning controller is
            # already ``launching`` or ``waiting`` rather than ``running``.
            # Matching the recorded pid is the durable readiness signal; an
            # already-terminal state still belongs on the startup error path.
            if (
                int(state.get("pid", -1)) == process.pid
                and state.get("state")
                not in {
                    "failed",
                    "stalled",
                    "rejected",
                    "budget_exhausted",
                    "coverage_exhausted", "diagnosis_required",
                    "complete",
                    "stopped",
                }
            ):
                return process.pid
        if process.poll() is not None:
            detail = workspace.controller_log.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise ControllerError(f"controller failed to start: {detail.strip()}")
        time.sleep(0.05)
    process.terminate()
    raise ControllerError("controller did not acquire its lock within 8 seconds")


def stop_controller(project: str | Path) -> None:
    workspace = WorkflowWorkspace.locate(project)
    if not controller_running(workspace.root):
        raise ControllerError("workflow controller is not running")
    try:
        pid = int(workspace.controller_pid.read_text(encoding="utf-8").strip())
    except (FileNotFoundError, ValueError) as error:
        raise ControllerError("running controller has no valid pid record") from error
    if not _process_matches(pid, workspace.root):
        raise ControllerError("refusing to signal a pid that is not this workflow controller")
    # Record that the incoming SIGTERM is an intentional stop; without this
    # marker the controller treats the signal as an external termination and
    # reports it.
    marker = workspace.internal_dir / STOP_REQUEST_NAME
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(_now(), encoding="utf-8")
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if not controller_running(workspace.root):
            return
        time.sleep(0.05)
    if not _process_matches(pid, workspace.root):
        raise ControllerError(
            "controller did not stop gracefully and its pid identity changed"
        )
    os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not controller_running(workspace.root):
            return
        time.sleep(0.05)
    raise ControllerError("controller did not stop after SIGTERM and SIGKILL")


def _append_execution_event(
    workspace: WorkflowWorkspace,
    event: Mapping[str, Any],
) -> None:
    manifest = _read_json(
        workspace.manifest,
        role="workflow manifest",
    )
    workflow_id = str(manifest.get("workflow_id", ""))
    if not workflow_id:
        raise ControllerError("workflow manifest has no workflow_id")
    with workspace.ledger_lock.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        ledger = _read_json(
            workspace.ledger,
            {
                "version": 1,
                "workflow_id": workflow_id,
                "generations": {},
            },
            role="scientific ledger",
        )
        if ledger.get("workflow_id") != workflow_id:
            raise ControllerError(
                "cannot record stop: scientific ledger belongs to another workflow"
            )
        records = ledger.setdefault("execution_events", [])
        if not isinstance(records, list):
            raise ControllerError(
                "scientific ledger execution_events must be a list"
            )
        records.append(
            {
                "sequence": len(records) + 1,
                "recorded_at": _now(),
                **dict(event),
            }
        )
        atomic_write_json(workspace.ledger, ledger)


def _accepted_config(workspace: WorkflowWorkspace, manifest: Mapping[str, Any]) -> dict[str, Any]:
    record = manifest["config"]
    path = workspace.root / record.get("snapshot", record["path"])
    if not record.get("snapshot"):
        saved = workspace.internal_dir / "configurations" / f"{record['sha256']}.yaml"
        if saved.is_file() and file_sha256(saved) == record["sha256"]:
            path = saved
    if not path.is_file() or file_sha256(path) != record["sha256"]:
        raise ControllerError(f"Cannot verify accepted workflow configuration: {path}")
    try:
        config, _ = load_config(path)
    except ConfigError as error:
        raise ControllerError(f"Cannot read accepted workflow configuration: {error}") from error
    return config


def _saved_cancellation_targets(
    workspace: WorkflowWorkspace, manifest: Mapping[str, Any], current: Mapping[str, Any],
) -> dict[str, ExecutionTarget]:
    from .workflow import _manifest_instance_id

    instance_id = _manifest_instance_id(manifest, workspace.manifest)
    pending = set(current.get(_WorkflowExecutions._pending_submission_key(current), {}).get("task_ids", []))
    targets: dict[str, ExecutionTarget] = {}
    for task in current.get("tasks", [current]):
        handle = task.get("handle")
        if task.get("collected_bundle") or (not handle and task.get("task_id") not in pending):
            continue
        bundle_path = task.get("bundle") or (handle or {}).get("local_bundle")
        try:
            if not bundle_path:
                raise ValueError("task bundle location is missing")
            bundle = Path(bundle_path).resolve()
            bundle.relative_to(workspace.tasks_dir)
            descriptor = verified_task_descriptor(bundle)
            name = task["target"]
            target = ExecutionTarget.from_mapping(name, descriptor["target"])
            expected = {"workflow_id": manifest["workflow_id"], "workflow_instance_id": instance_id,
                        "target": name, "generation": current["generation"], "stage": current["stage"]}
            if (descriptor["task_id"] != task["task_id"] or descriptor["target"]["name"] != name or
                    any(descriptor["identity"].get(key) != value for key, value in expected.items())):
                raise ValueError("task identity disagrees with this workflow execution")
            if handle and (handle["task_id"] != task["task_id"] or handle["target"] != name
                           or handle["executor"] != target.executor or Path(handle["local_bundle"]).resolve() != bundle):
                raise ValueError("saved handle disagrees with the task descriptor")
            prior = targets.get(name)
            if prior and (prior.executor, prior.host, prior.work_root) != (target.executor, target.host, target.work_root):
                raise ValueError("tasks on the same target have conflicting execution locations")
            targets[name] = target
        except (ExecutionError, OSError, KeyError, ValueError, TypeError) as error:
            raise ControllerError(
                f"Cannot verify the original execution target for {bundle_path or task.get('task_id')}: {error}. "
                f"Restore its task.json from backup or restore {workspace.project_file} to SHA-256 "
                f"{manifest['config']['sha256']}, then run neptrain workflow stop again. Recorded job handles were retained."
            ) from error
    return targets


def stop_workflow(
    project: str | Path,
    *,
    cancel_jobs: bool = True,
    executor_factory: ExecutorFactory = executor_for,
) -> dict[str, Any]:
    """Stop the controller and cancel its current execution by default.

    ``cancel_jobs=False`` keeps the current execution for a later resume.
    A successfully cancelled task is archived and removed from ``current`` so
    a later resume creates a new, traceable attempt.
    """

    workspace = WorkflowWorkspace.locate(project)
    was_running = controller_running(workspace.root)
    if was_running:
        stop_controller(workspace.root)

    # Legacy manifests have no comparison baseline. Capture the still-valid
    # project before the user edits it; never bless an already modified file.
    from .workflow_config import WorkflowConfigError, remember_config

    config_warning = None
    try:
        remember_config(workspace.root)
    except (OSError, ValueError, KeyError, WorkflowConfigError) as error:
        config_warning = f"Could not save a configuration baseline: {error}"

    result: dict[str, Any] = {
        "project": str(workspace.root),
        "controller": "stopped" if was_running else "already_stopped",
        "current_execution": None,
    }
    if config_warning:
        result["config_warning"] = config_warning

    if not was_running:
        prior_state = (
            _read_json(workspace.controller_file, role="controller state")
            if workspace.controller_file.is_file()
            else {}
        )
        prior_current = prior_state.get("current")
        prior_name = str(prior_state.get("state", "prepared"))
        no_op_states = {
            "prepared",
            "idle",
            "stopped",
            "complete",
            "failed",
            "rejected",
            "stalled",
            "budget_exhausted",
            "coverage_exhausted", "diagnosis_required",
        }
        if prior_current is None and prior_name in no_op_states:
            result["current_execution"] = {
                "action": "none",
                "detail": (
                    "workflow has no active execution; its existing state "
                    f"{prior_name!r} was left unchanged"
                ),
            }
            return result
        if not cancel_jobs:
            result["current_execution"] = {
                "action": "preserved",
                "detail": (
                    "controller was already stopped; the recorded current "
                    "execution was left unchanged"
                ),
            }
            return result

    def finish(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
        _append_execution_event(
            workspace,
            {
                "event": "workflow_stop",
                "cancel_jobs": bool(cancel_jobs),
                "controller": result["controller"],
                "current_execution": result["current_execution"],
            },
        )
        notifier = None
        try:
            from .notifications import build_workflow_notifier, _lifecycle_event
            if config is None:
                config = _accepted_config(workspace, _read_json(workspace.manifest, role="workflow manifest"))
            notifier = build_workflow_notifier(config, workspace)
            if notifier is not None:
                state = _read_json(workspace.controller_file, {})
                execution = result.get("current_execution") or {}
                details = ""
                if cancel_jobs:
                    records = execution.get("tasks", []) if isinstance(execution, Mapping) else []
                    details = f"Cancellation result: {execution.get('action', 'see workflow status')}."
                    if records:
                        from collections import Counter
                        counts = Counter(str(item.get("action", "unknown")) for item in records)
                        details += " " + ", ".join(f"{key}: {value}" for key, value in sorted(counts.items()))
                    details += " Check workflow status --jobs for scheduler confirmation."
                notifier.enqueue(_lifecycle_event(
                    state.get("workflow_id", workspace.root.name), workspace.root,
                    "stopped" if cancel_jobs else "paused", state, uuid.uuid4().hex, detail=details,
                ))
        except Exception as error:
            print(f"NepTrain notification warning: cannot report stop: {error}", file=sys.stderr, flush=True)
        finally:
            if notifier is not None:
                try:
                    notifier.close()
                except Exception as error:
                    print(f"NepTrain notification warning: cannot close sender: {error}", file=sys.stderr, flush=True)
        return result

    if not cancel_jobs:
        return finish()

    with workspace.controller_lock.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:  # pragma: no cover - race protection
            raise ControllerError(
                "workflow controller restarted before jobs could be cancelled"
            ) from error
        manifest = _read_json(workspace.manifest, role="workflow manifest")
        controller = _WorkflowExecutions(workspace, manifest["workflow_id"], executor_factory)
        current = controller.state.get("current")
        if current is None:
            controller.state["state"] = "stopped"
            controller.state["reason"] = (
                "controller stopped by user; no current execution to cancel"
            )
            controller._save()
            result["current_execution"] = {"action": "none"}
            return finish()
        try:
            accepted_config = _accepted_config(workspace, manifest)
        except ControllerError:
            if manifest["config"].get("snapshot"):
                raise
            controller.targets = _saved_cancellation_targets(workspace, manifest, current)
            accepted_config = {}  # Worker bundles deliberately omit notification credentials.
        else:
            controller.targets, _, _ = controller._execution_config(accepted_config, workspace.root)
        if current.get("kind") == "task_group":
            if current.get(controller._pending_submission_key(current)):
                try:
                    controller._resolve_slurm_submission(current, close_unsubmitted=True)
                except ExecutionError as error:
                    raise ControllerError(
                        f"cannot cancel tasks before confirming their Slurm submission: {error}"
                    ) from error
            records_by_task: dict[str, dict[str, Any]] = {}
            cancellable_by_target: dict[
                str,
                list[tuple[dict[str, Any], ExecutionHandle]],
            ] = {}
            for item in current["tasks"]:
                handle_value = item.get("handle")
                if item.get("collected_bundle"):
                    records_by_task[str(item["task_id"])] = {
                        "target": item["target"],
                        "execution_id": (
                            (handle_value or {}).get("execution_id")
                        ),
                        "action": "completed",
                        "detail": "result was already collected and preserved",
                    }
                    continue
                if handle_value is None:
                    record = {
                        "target": item["target"],
                        "execution_id": None,
                        "action": "cancelled_before_launch",
                        "detail": "task had not been submitted",
                    }
                    item["cancellation"] = record
                    item["cancellation_requested_at"] = _now()
                    item["terminal_failure"] = True
                    item["failure"] = record["detail"]
                    records_by_task[str(item["task_id"])] = record
                    continue
                target_name = str(item["target"])
                handle = ExecutionHandle.from_mapping(handle_value)
                cancellable_by_target.setdefault(target_name, []).append(
                    (item, handle)
                )

            for target_name, target_items in cancellable_by_target.items():
                executor = controller.executor_factory(
                    controller.targets[target_name]
                )
                try:
                    cancel_many = getattr(executor, "cancel_many", None)
                    handles = tuple(handle for _, handle in target_items)
                    statuses = (
                        tuple(cancel_many(handles))
                        if callable(cancel_many)
                        else tuple(executor.cancel(handle) for handle in handles)
                    )
                except ExecutionError as error:
                    raise ControllerError(
                        f"failed to cancel {target_name} task group: {error}"
                    ) from error
                if len(statuses) != len(target_items):
                    raise ControllerError(
                        "batch executor returned the wrong number of "
                        "cancellation results"
                    )
                for (item, handle), status in zip(
                    target_items,
                    statuses,
                    strict=True,
                ):
                    record = {
                        "target": target_name,
                        "executor": handle.executor,
                        "execution_id": handle.execution_id,
                        "action": status.state,
                        "detail": status.detail,
                    }
                    item["cancellation"] = record
                    item["cancellation_requested_at"] = _now()
                    item["observed_state"] = status.state
                    item["observed_at"] = _now()
                    item["detail"] = status.detail
                    records_by_task[str(item["task_id"])] = record
                    if status.state not in {
                        "cancelled",
                        "failed",
                        "completed",
                        "cancelling",
                    }:
                        raise ControllerError(
                            f"{current['stage']} task cancellation returned "
                            f"unsafe state {status.state}"
                        )
                    if status.state in {"cancelled", "failed"}:
                        item["terminal_failure"] = True
                        item["failure"] = (
                            status.detail or "execution cancelled by user"
                        )
                    elif status.state == "completed":
                        item.pop("cancellation_requested_at", None)
            records = [
                records_by_task[str(item["task_id"])]
                for item in current["tasks"]
            ]
            current["cancellations"] = records
            current["stopped_at"] = _now()
            controller.state["state"] = "stopped"
            controller.state["reason"] = (
                f"controller stopped; cancellation state for current "
                f"{current['stage']} task group is preserved"
            )
            controller._save()
            result["current_execution"] = {
                "action": "group_cancellation_requested",
                "tasks": records,
            }
            return finish(accepted_config)
        handle_value = current.get("handle")
        if handle_value is None:
            raise ControllerError(
                "current task has no execution handle; cancellation cannot "
                "safely determine whether submission completed"
            )
        target_name = str(current["target"])
        target = controller.targets[target_name]
        handle = ExecutionHandle.from_mapping(handle_value)
        executor = controller.executor_factory(target)
        try:
            status = executor.cancel(handle)
        except ExecutionError as error:
            raise ControllerError(
                f"failed to cancel {target_name} execution "
                f"{handle.execution_id}: {error}"
            ) from error

        record = {
            "target": target_name,
            "executor": handle.executor,
            "execution_id": handle.execution_id,
            "action": status.state,
            "detail": status.detail,
        }
        result["current_execution"] = record
        current.update(observed_state=status.state, observed_at=_now(), detail=status.detail)
        if status.state == "completed":
            controller.state["state"] = "stopped"
            controller.state["reason"] = (
                "controller stopped by user; current execution completed "
                "before cancellation and remains available for collection"
            )
            controller._save()
            return finish(accepted_config)
        if status.state == "cancelling":
            current["cancellation_requested_at"] = _now()
            current["cancellation"] = record
            controller.state["state"] = "stopped"
            controller.state["reason"] = (
                "controller stopped; current execution cancellation was "
                "accepted but is not terminal yet"
            )
            controller._save()
            return finish(accepted_config)
        if status.state not in {"cancelled", "failed"}:
            raise ControllerError(
                f"execution cancellation returned unsafe state {status.state}"
            )
        archived = dict(current)
        archived["cancelled_at"] = _now()
        archived["cancellation"] = record
        controller.state.setdefault("history", []).append(archived)
        controller.state["current"] = None
        controller.state["state"] = "stopped"
        controller.state["reason"] = (
            "controller stopped and current execution cancelled by user"
            if status.state == "cancelled"
            else "controller stopped; current execution had already failed"
        )
        controller._save()
        return finish(accepted_config)


__all__ = [
    "ControllerError",
    "ControllerTick",
    "PersistentController",
    "controller_running",
    "run_controller",
    "start_controller",
    "stop_controller",
    "stop_workflow",
]
