"""Classify project edits and adopt operational changes at controller restart."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import tempfile
from typing import Any, TYPE_CHECKING

from .config import ConfigError, load_config, save_config
from .content_addressing import file_sha256, is_regular_file
from .persistence import atomic_write_json, staged_output
from .sampling_route import normalized_progression
from .workflow_transaction import stopped_workflow_lock as stopped_workflow_lock, workflow_lock
from .workflow_workspace import WorkflowConfigError, WorkflowError, WorkflowWorkspace
from .workflow_inputs import (
    additional_generation_plans,
    dependency_record,
    resolve_config_paths,
    validate_labeled_dataset,
    workflow_dependencies,
)

if TYPE_CHECKING:
    from .iteration import GenerationPlan


_RESOURCE_FIELDS = {
    "partition", "qos", "time", "cpus_per_task", "gpus_per_node",
    "memory_ladder", "directives",
}
_LAUNCH_FIELDS = {"command", "environment", "setup_script", "tasks_per_job", "mpi_ranks"}
_TRAINING_INPUT_ROLES = {
    "training.config_path": "training_config",
    "training.response_path": "training_response",
    "training.supplement_path": "training_supplement",
}
_LAUNCH_SCOPE = "new task bundles; prepared and submitted tasks keep their launch settings"
_LAUNCH_WARNING = (
    "Launch settings can change the software or numerical environment. "
    "Existing results retain their original provenance and are not recomputed."
)
# Directives that only choose resources, without changing the worker command,
# environment, working directory, or output/collection contract.
_RESOURCE_DIRECTIVES = {
    "--nodes", "--ntasks", "--ntasks-per-node", "--cpus-per-task",
    "--mem", "--mem-per-cpu", "--mem-per-gpu", "--account", "--constraint",
    "--nodelist", "--exclude", "--reservation", "--hint", "--exclusive",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _save_snapshot(path: Path, data: bytes, expected: str, *, preview: bool, damaged: str) -> None:
    """Verify an existing baseline or publish a complete, private copy."""
    if is_regular_file(path):
        if _sha(path.read_bytes()) != expected:
            raise WorkflowConfigError(f"{damaged}: {path}")
    elif not preview:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with staged_output(path) as pending:
            pending.write_bytes(data)
            pending.chmod(0o600)
            if file_sha256(pending) != expected:
                raise WorkflowConfigError(f"{damaged}: {path}")


def snapshot_config(record: Mapping[str, Any], *, recover_existing: bool = False, preview: bool = False) -> dict[str, Any]:
    """Keep a hash-verified baseline without changing the editable project file."""
    path = Path(record["path"])
    relative = Path(".neptrain/configurations") / f"{record['sha256']}.yaml"
    snapshot = path.parent / relative
    source = snapshot if recover_existing and snapshot.is_file() else path
    data = source.read_bytes()
    if _sha(data) != record["sha256"]:
        if source == snapshot:
            raise WorkflowConfigError(f"Configuration baseline is damaged: {snapshot}")
        raise WorkflowConfigError("Project changed while saving its configuration baseline; retry.")
    _save_snapshot(snapshot, data, record["sha256"], preview=preview, damaged="Configuration baseline is damaged")
    return {**record, "snapshot": str(relative)}


def _differences(before: Any, after: Any, path: tuple[str, ...] = ()):
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        for key in sorted(before.keys() | after.keys()):
            yield from _differences(before.get(key), after.get(key), (*path, str(key)))
    elif (
        isinstance(before, list) and isinstance(after, list)
        and len(before) == len(after)
        and all(isinstance(item, Mapping) for item in [*before, *after])
    ):
        for index, (old, new) in enumerate(zip(before, after)):
            yield from _differences(old, new, (*path, str(index)))
    elif before != after:
        # Descend into additions/removals too, so adding a target cannot evade
        # the executor/host restrictions.
        if isinstance(before, Mapping) and after is None:
            yield from _differences(before, {}, path)
        elif before is None and isinstance(after, Mapping):
            yield from _differences({}, after, path)
        else:
            yield path, before, after


def _scope(path: tuple[str, ...], before: Any, after: Any) -> str | None:
    if path[:1] == ("notifications",):
        return "controller restart"
    if path == ("execution", "poll_interval"):
        return "controller restart"
    if ".".join(path) in _TRAINING_INPUT_ROLES:
        return "next training task bundle; prepared jobs and prior results retained"
    if path == ("labeling", "max_concurrent"):
        return "new submissions, including the current labeling group"
    if path == ("labeling", "structures_per_job"):
        return "new labeling groups"
    if len(path) >= 4 and path[:2] == ("execution", "targets") and path[3] in _LAUNCH_FIELDS:
        return _LAUNCH_SCOPE
    if len(path) == 4 and path[:2] == ("execution", "targets") and path[3] in _RESOURCE_FIELDS:
        if path[3] == "directives":
            for value in (before, after):
                for item in value or []:
                    try:
                        tokens = shlex.split(str(item).removeprefix("#SBATCH "))
                    except ValueError:
                        return None
                    if not tokens or tokens[0].split("=", 1)[0] not in _RESOURCE_DIRECTIVES:
                        return None
                    if any(
                        token.startswith("-") and token.split("=", 1)[0] not in _RESOURCE_DIRECTIVES
                        for token in tokens[1:]
                    ):
                        return None
        return "newly submitted jobs"
    return None


def _before_first_labeling(project: Path) -> bool:
    """Fail closed when any label preparation/execution/evidence already exists."""
    state = project.parent / ".neptrain"
    try:
        ledger = json.loads((state / "ledger.json").read_text())
        controller = json.loads((state / "controller.json").read_text())
        if controller.get("state") != "stopped":
            return False
        for generation in ledger["generations"].values():
            if "label" in generation.get("stages", {}):
                return False
        records = [controller.get("current"), *controller.get("history", [])]
        if any(r and r.get("stage") == "label" for r in records):
            return False
        # Bundles are durable even if a controller crashed before recording submission.
        jobs = state / "jobs"
        if not jobs.is_dir():
            return False
        for bundle in jobs.iterdir():
            if "-label-" in bundle.name:
                return False
            task = bundle / "task.json"
            if task.is_file():
                spec = json.loads(task.read_text())
                if spec.get("identity", spec).get("stage") == "label":
                    return False
        if any((project.parent / "generations").glob("*/label*")):
            return False
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def _before_sampling(project: Path) -> bool:
    """No current execution or current-generation sampling evidence may survive."""
    from .generation_policy import generation_stage_sequence

    state = project.parent / ".neptrain"
    try:
        controller = json.loads((state / "controller.json").read_text())
        if controller.get("current") is not None or controller.get("state") not in {"idle", "stopped"}:
            return False
        records = json.loads((state / "ledger.json").read_text())["generations"]
        entered = [int(k) for k, v in records.items() if v.get("stages") is not None]
        if not entered:
            return False
        record = records[str(max(entered))]
        if record.get("complete"):
            return False
        sequence = generation_stage_sequence(record)
        preceding = set(sequence[:sequence.index("explore")])
        return bool(record.get("stages")) and set(record["stages"]) <= preceding
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _sampling_policy_boundary(project: Path) -> bool:
    """A stopped controller may change future sampling, never an existing pool.

    A retained training job owns its packaged input and can finish unchanged.
    New route fingerprints invalidate maturity evidence from the old protocol.
    """
    state = project.parent / ".neptrain"
    try:
        controller = json.loads((state / "controller.json").read_text())
        if controller.get("state") not in {"stopped", "diagnosis_required"}:
            return False
        records = json.loads((state / "ledger.json").read_text())["generations"]
        if not records:
            return False
        generation = max(map(int, records))
        record = records[str(generation)]
        current = controller.get("current")
        if current is not None and (
            current.get("generation") != generation or current.get("stage") != "train"
        ):
            return False
        if not record.get("complete") and set(record.get("stages", {})) - {"train"}:
            return False
        # A crash may leave a submitted sampling bundle without a current intent.
        for bundle in (state / "jobs").glob("*"):
            task = bundle / "task.json"
            if not task.is_file():
                continue
            spec = json.loads(task.read_text())
            identity = spec.get("identity", spec)
            if (not record.get("complete") and identity.get("generation") == generation
                    and identity.get("stage") not in {None, "train"}):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _reopened_sampling_boundary(project: Path) -> bool:
    """Accept a new template after an explicit explore restart archived its pool."""
    if not _before_sampling(project):
        return False
    try:
        records = json.loads((project.parent / ".neptrain/ledger.json").read_text())["generations"]
        entered = [int(k) for k, v in records.items() if v.get("stages") is not None]
        record = records[str(max(entered))]
        recoveries = record.get("recovery_attempts", [])
        return bool(recoveries) and recoveries[-1].get("from_stage") == "explore"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _convergence_policy_boundary(project: Path, before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    """A stopped workflow may change criteria before its next accuracy stage."""
    from .generation_policy import generation_disposition, stage_for_role

    state = project.parent / ".neptrain"
    try:
        controller_file = state / "controller.json"
        controller = (
            json.loads(controller_file.read_text())
            if controller_file.is_file()
            else {"state": "prepared", "current": None}
        )
        if controller.get("state") not in {"prepared", "stopped", "idle", "budget_exhausted"}:
            return False
        current = controller.get("current")
        ledger_file = state / "ledger.json"
        if not ledger_file.is_file():
            return controller.get("state") == "prepared" and current is None
        records = json.loads(ledger_file.read_text())["generations"]
        if not records:
            return current is None
        generation = max(map(int, records))
        record = records[str(generation)]
        if record.get("kind") == "finalization" or generation_disposition(record) == "finalize":
            if _invalidates_finalization(before, after):
                manifest = json.loads((state / "manifest.json").read_bytes())
                if check_finalization_policy(manifest, {"generations": records}, after):
                    return True
                raise WorkflowConfigError(
                    "Final training has already been selected by the accepted acquisition "
                    "generation. Restore the previous convergence requirements to finish "
                    "this run, or prepare a new workflow with the merged training set "
                    "to evaluate the revised requirements."
                )
            return True
        if record.get("complete"):
            return current is None
        evaluation_stage = stage_for_role(record, "evaluate")
        if evaluation_stage is None or evaluation_stage in record.get("stages", {}):
            return False
        if current is not None and (
            int(current.get("generation", -1)) != generation
            or current.get("stage") == evaluation_stage
        ):
            return False
        for bundle in (state / "jobs").glob("*"):
            task = bundle / "task.json"
            if not task.is_file():
                continue
            identity = json.loads(task.read_text()).get("identity", {})
            if (
                int(identity.get("generation", -1)) == generation
                and identity.get("stage") == evaluation_stage
            ):
                return False
        return True
    except WorkflowConfigError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _invalidates_prior_accuracy(change: Mapping[str, Any]) -> bool:
    """Only a stricter per-generation test can invalidate an earlier pass."""
    field = str(change["field"])
    before, after = change["before"], change["after"]
    if field.startswith("workflow.convergence.acquisition_max_rmse.") or field == (
        "workflow.convergence.max_outlier_fraction"
    ):
        return after is not None and (before is None or float(after) < float(before))
    if field.startswith("workflow.convergence.acquisition_min_r2.") or field == (
        "workflow.convergence.group_min_force_r2"
    ):
        return after is not None and (before is None or float(after) > float(before))
    if field == "workflow.convergence.min_selected":
        return int(after if after is not None else 1) > int(
            before if before is not None else 1
        )
    # Consecutive generations and production coverage are aggregate requirements;
    # changing them does not turn an earlier passing accuracy generation into a fail.
    return False


def _invalidates_finalization(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    old = before["workflow"].get("convergence", {})
    new = after["workflow"].get("convergence", {})
    if not new or any(
        _invalidates_prior_accuracy({"field": ".".join(parts), "before": previous, "after": current})
        for parts, previous, current in _differences(old, new, ("workflow", "convergence"))
    ):
        return True
    if any(new.get(field, default) > old.get(field, default) for field, default in (
        ("consecutive_generations", 1), ("production_min_coverage", 1.0),
    )):
        return True
    # An omitted replica minimum means all production replicas for that route.
    old_min = old.get("production_min_successful_replicas")
    new_min = new.get("production_min_successful_replicas")
    for route in after["sampling"]["routes"]:
        replicas = normalized_progression(route.get("progression"))["replicas"]["production_ready"]
        if (new_min or replicas) > (old_min or replicas):
            return True
    return False


def check_finalization_policy(
    manifest: Mapping[str, Any], ledger: Mapping[str, Any] | None, config: Mapping[str, Any],
) -> bool:
    """Return true for a verified historical policy, raising on a confirmed mismatch."""
    from .generation_policy import generation_disposition, stage_for_role

    revision = manifest.get("convergence_revision", 0)
    generations = (ledger or {}).get("generations", {})
    if not revision or not generations:
        return False
    generation = max(map(int, generations))
    record = generations[str(generation)]
    if record.get("kind") == "finalization":
        generation -= 1
        record = generations.get(str(generation), {})
    if record.get("kind") != "acquisition" or generation_disposition(record) != "finalize":
        return False
    update = record["stages"].get(stage_for_role(record, "update"), {}).get("metrics", {})
    decided_at = update.get("acquisition_policy_revision")
    if not isinstance(decided_at, int) or not 0 <= decided_at < revision:
        return False
    updates = [
        entry for entry in manifest.get("config_updates", [])
        if any(c["field"].startswith("workflow.convergence.") for c in entry.get("changes", []))
    ]
    if len(updates) != revision:
        return False  # Older manifests may lack comparable policy history.
    baseline = updates[decided_at].get("before", {})
    if not baseline.get("snapshot"):
        return False
    path = Path(manifest["config"]["path"]).parent / baseline["snapshot"]
    if not path.is_file() or _sha(path.read_bytes()) != baseline.get("sha256"):
        raise WorkflowConfigError(f"Finalization policy snapshot is missing or damaged: {path}")
    previous, _ = load_config(path)
    if _invalidates_finalization(previous, config):
        raise WorkflowConfigError(
            f"G{generation} selected final training under convergence policy revision {decided_at}. "
            f"The revised requirements need new acquisition evidence. Restore workflow.convergence "
            f"from {path} or prepare a new workflow using the merged training set."
        )
    return True


def inspect_config(
    record: Mapping[str, Any], *, sampling_restart: bool = False, extension_total: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Read-only classification; never accept changes or rewrite hashes here."""
    path = Path(record["path"])
    try:
        current_hash = _sha(path.read_bytes())
    except OSError as error:
        raise WorkflowConfigError(f"Cannot read workflow project: {path}: {error}") from error
    snapshot_name = record.get("snapshot")
    if not snapshot_name:
        if current_hash == record["sha256"]:
            return ()
        raise WorkflowConfigError(
            "This workflow has no saved configuration baseline. Restore its original "
            "project.yaml, run workflow stop --keep-jobs with the updated NepTrain, "
            "then edit project.yaml and resume. Existing results need not be deleted."
        )
    snapshot = path.parent / snapshot_name
    if not snapshot.is_file() or _sha(snapshot.read_bytes()) != record["sha256"]:
        raise WorkflowConfigError(f"Configuration baseline is missing or damaged: {snapshot}")
    if current_hash == record["sha256"]:
        return ()
    try:
        before, _ = load_config(snapshot)
        after, _ = load_config(path)
    except ConfigError as error:
        raise WorkflowConfigError(f"Invalid edited project configuration: {error}") from error
    changes = []
    old_targets = before.get("execution", {}).get("targets", {})
    new_targets = after.get("execution", {}).get("targets", {})
    blocked = [
        f"execution.targets.{name}"
        for name in sorted(old_targets.keys() ^ new_targets.keys())
    ]
    sampling_boundary = (
        sampling_restart or _sampling_policy_boundary(path)
        or _reopened_sampling_boundary(path)
    )
    differences = tuple(_differences(before, after))
    convergence_boundary = any(
        parts[:2] == ("workflow", "convergence") for parts, _, _ in differences
    ) and _convergence_policy_boundary(path, before, after)
    for parts, old, new in differences:
        if parts == ("workflow", "max_model_generations") and new == extension_total and extension_total is not None:
            # A retry can observe the new YAML before its manifest was committed.
            continue
        scope = _scope(parts, old, new)
        if parts[:2] == ("workflow", "convergence") and convergence_boundary:
            scope = "next accuracy evaluation; prior results retained"
        if sampling_boundary and parts in {
            ("training", "restart_steps"), ("training", "finetune_lr"), ("training", "finetune_lr_scale")
        }:
            scope = "next newly packaged training job; existing checkpoints and jobs retained"
        if (len(parts) == 4 and parts[:2] == ("sampling", "routes")
                and parts[3] == "template_path" and sampling_boundary):
            scope = "future sampling only; existing training and labels retained"
        if (len(parts) == 6 and parts[:2] == ("sampling", "routes")
                and parts[3:5] == ("progression", "steps") and sampling_boundary):
            scope = "future sampling only; route maturity restarts under the new fingerprint"
        if parts[:3] == ("sampling", "candidate_pool", "health") and (
            sampling_boundary or _before_sampling(path)
        ):
            scope = "sampling and downstream stages rebuilt; earlier training retained"
        if (parts[:2] == ("labeling", "hubbard") or parts == ("labeling", "input_path")) and after.get("labeling", {}).get("hubbard") is not None and _before_first_labeling(path):
            scope = "first labeling only; existing training jobs and results are retained"
        field = ".".join(parts)
        if scope is None:
            blocked.append(field)
        else:
            secret = (
                parts[:1] == ("notifications",) and parts[-1] in {"secret", "webhook"}
            ) or (parts[:2] == ("execution", "targets") and parts[3:4] == ("environment",))
            changes.append({
                "field": field,
                "before": "[redacted]" if secret else old,
                "after": "[redacted]" if secret else new,
                "applies_to": scope,
                **({"warning": _LAUNCH_WARNING} if scope == _LAUNCH_SCOPE else {}),
            })
    if blocked:
        hint = (
            "Use workflow extend to change the generation budget. "
            if "workflow.max_model_generations" in blocked else ""
        )
        if all(field.startswith("workflow.convergence.") for field in blocked):
            raise WorkflowConfigError(
                "These convergence changes cannot be applied at the current "
                "workflow boundary: " + ", ".join(blocked)
                + ". Stop the controller with --keep-jobs before the next "
                "accuracy evaluation, then edit "
                "project.yaml. Existing results are retained; no edits were accepted."
            )
        raise WorkflowConfigError(
            "These configuration changes cannot be applied to an existing workflow: "
            + ", ".join(blocked)
            + ". They may change scientific evidence or task execution identity. "
            + hint
            + "Restore these fields to continue this run, or prepare a new workflow "
            "with the revised settings and the existing merged training set. "
            "No edits were accepted; existing results are retained."
        )
    return tuple(changes)


def setup_records(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Describe the launch scripts referenced by the current editable project."""
    project = Path(manifest["config"]["path"])
    config, _ = load_config(project)
    records = []
    for name, target in config.get("execution", {}).get("targets", {}).items():
        value = target.get("setup_script")
        if not value or value == "auto":
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = project.parent / path
        try:
            data = path.read_bytes()
        except OSError as error:
            raise WorkflowConfigError(f"Cannot read launch script for target {name}: {path}: {error}") from error
        records.append({"role": f"execution_setup_{name}", "kind": "file", "path": str(path.resolve()), "sha256": _sha(data)})
    return records


def inspect_setup_changes(
    manifest: Mapping[str, Any], *, records: list[dict[str, Any]] | None = None
) -> tuple[dict[str, Any], ...]:
    before = {r["role"]: r for r in manifest.get("dependencies", []) if r.get("role", "").startswith("execution_setup_")}
    after = {r["role"]: r for r in (setup_records(manifest) if records is None else records)}
    changes = []
    for role in sorted(before.keys() | after.keys()):
        old, new = before.get(role), after.get(role)
        if old and new and all(old[k] == new[k] for k in ("path", "sha256")):
            continue
        name = role.removeprefix("execution_setup_")
        changes.append({
            "field": f"execution.targets.{name}.setup_script.contents",
            "path": (new or old)["path"],
            "before": old["sha256"][:12] if old else None,
            "after": new["sha256"][:12] if new else None,
            "applies_to": _LAUNCH_SCOPE,
            "warning": _LAUNCH_WARNING,
        })
        # Older submissions may still source the editable project path. We
        # cannot rewrite Slurm's stored batch script or recover an overwritten
        # file on behalf of that job; surface this limitation without blocking.
        state_path = Path(manifest["config"]["path"]).parent / ".neptrain/controller.json"
        if old and state_path.is_file():
            current = json.loads(state_path.read_text(encoding="utf-8")).get("current") or {}
            tasks = current.get("tasks", [current])
            for task in tasks:
                if task.get("target") != name or not task.get("handle") or task.get("collected_bundle"):
                    continue
                script = Path(task["bundle"]) / "submit.sh"
                if script.is_file() and old["path"] in script.read_text(encoding="utf-8"):
                    changes[-1]["warning"] += (
                        " A previously submitted job still references the editable script. "
                        "Its launch environment may change if it has not started yet."
                    )
                    break
    return tuple(changes)


def snapshot_setup_records(root: Path, records: list[dict[str, Any]], *, preview: bool = False) -> list[dict[str, Any]]:
    result = []
    for record in records:
        if not record.get("role", "").startswith("execution_setup_"):
            result.append(record)
            continue
        data = Path(record["path"]).read_bytes()
        if _sha(data) != record["sha256"]:
            raise WorkflowConfigError("Launch script changed while saving its version; retry.")
        relative = Path(".neptrain/launch-inputs") / f"{record['sha256']}.sh"
        snapshot = root / relative
        _save_snapshot(snapshot, data, record["sha256"], preview=preview, damaged="Saved launch script is damaged")
        result.append({**record, "snapshot": str(relative)})
    return result


def accept_config_changes(root: Path, *, total_generations: int | None = None) -> tuple[dict[str, Any], ...]:
    """Validate and publish edits under the stopped workflow's locks."""
    from .workflow import accept_config_changes as accept

    return accept(root, total_generations=total_generations)


@dataclass
class ConfigRevision:
    """Reviewed configuration and the inputs needed to publish it under the workflow lock."""

    manifest: dict[str, Any]
    changes: tuple[dict[str, Any], ...]
    launch_records: list[dict[str, Any]]
    needs_publication: bool
    plans: tuple[GenerationPlan, ...] = ()
    extended_project: dict[str, Any] | None = None

    def stage_inputs(self, workspace: WorkflowWorkspace) -> None:
        """Save validated inputs and plan files before constructing new task attempts."""
        if not self.needs_publication:
            return
        snapshot_setup_records(workspace.root, self.launch_records)
        for plan in self.plans:
            path = workspace.plans_dir / f"generation-{plan.generation}.json"
            atomic_write_json(path, plan.to_dict())
            self.manifest["plans"].append({"path": str(path), "sha256": file_sha256(path)})
        record = self.manifest["config"]
        if self.extended_project is not None:
            with tempfile.NamedTemporaryFile(dir=workspace.root, suffix=".yaml.tmp", delete=False) as stream:
                staged_project = Path(stream.name)
            try:
                save_config(self.extended_project, staged_project)
                shutil.copymode(workspace.project_file, staged_project)
                if file_sha256(workspace.project_file) != record["sha256"]:
                    raise WorkflowConfigError("Project changed during configuration review; retry.")
                record["sha256"] = file_sha256(staged_project)
                staged_project.replace(workspace.project_file)
            finally:
                staged_project.unlink(missing_ok=True)
        self.manifest["config"] = snapshot_config(record)
        if self.extended_project is not None:
            self.manifest["config_updates"][-1]["after"] = dict(self.manifest["config"])

    def publish(self, workspace: WorkflowWorkspace) -> None:
        """Recheck the editable inputs and make the staged revision authoritative."""
        if file_sha256(workspace.project_file) != self.manifest["config"]["sha256"]:
            raise WorkflowConfigError("Project changed during configuration review; retry.")
        if self.launch_records != setup_records(self.manifest):
            raise WorkflowConfigError("Launch script changed during configuration review; retry.")
        if not self.needs_publication:
            return
        if self.extended_project is not None and workspace.controller_file.is_file():
            state = json.loads(workspace.controller_file.read_bytes())
            if state.get("state") == "budget_exhausted":
                state.update(state="idle", current=None)
                state.pop("reason", None)
                atomic_write_json(workspace.controller_file, state)
        atomic_write_json(workspace.manifest, self.manifest)


def review_config_revision(
    workspace: WorkflowWorkspace, manifest: dict[str, Any], *,
    total_generations: int | None = None, sampling_restart: bool = False,
) -> ConfigRevision:
    """Build a candidate revision without changing files.

    Parameters
    ----------
    workspace : WorkflowWorkspace
        Stopped workflow whose metadata locks the caller holds.
    manifest : dict
        Freshly validated manifest owned by this review.
    total_generations : int, optional
        New sampling budget for an explicit extension.
    sampling_restart : bool, optional
        Allow edits that require rebuilding all sampling evidence.

    Returns
    -------
    ConfigRevision
        Candidate metadata, changes and inputs to stage before publication.
    """
    root = workspace.root
    budget = int(manifest.get("sampling_generation_budget", len(manifest["plans"])))
    record = manifest["config"]
    try:
        current_hash = file_sha256(workspace.project_file)
    except OSError as error:
        raise WorkflowError(f"Cannot read workflow project: {workspace.project_file}: {error}") from error
    try:
        project_changes = inspect_config(record, extension_total=total_generations, sampling_restart=sampling_restart)
        launch_records = setup_records(manifest)
        changes = (*project_changes, *inspect_setup_changes(manifest, records=launch_records))
    except WorkflowConfigError as error:
        raise WorkflowError(str(error)) from error
    if launch_records != setup_records(manifest):
        raise WorkflowConfigError("Launch script changed during configuration review; retry.")
    if _sha(workspace.project_file.read_bytes()) != current_hash:
        raise WorkflowConfigError("Project changed during configuration review; retry.")
    old_launch = [r for r in manifest.get("dependencies", []) if r.get("role", "").startswith("execution_setup_")]
    portable_config, _ = load_config(workspace.project_file)
    needs_reserve = bool(portable_config.get("workflow", {}).get("convergence")) and len(manifest["plans"]) <= budget
    if (
        total_generations is None and not needs_reserve
        and current_hash == record["sha256"] and record.get("snapshot") and not changes
        and all(r.get("snapshot") for r in old_launch)
    ):
        return ConfigRevision(manifest, (), launch_records, needs_publication=False)
    new_label_inputs = None
    old_label_inputs = [r for r in manifest.get("dependencies", []) if r.get("role") == "labeling_input"]
    if any(c["field"].startswith("labeling.hubbard") or c["field"] == "labeling.input_path" for c in changes):
        from NepTrain.backends.labeling.vasp.native import validate_vasp_input_file
        config = resolve_config_paths(portable_config, workspace.root)
        label = config["labeling"]
        validate_vasp_input_file(label["input_path"], hubbard=label.get("hubbard"))
        new_label_inputs = [r for r in workflow_dependencies(config) if r.get("role") == "labeling_input"]
    old_sampling = [r for r in manifest.get("dependencies", [])
                    if r.get("role", "").startswith("sampling_route_")]
    new_sampling = None
    new_routes = None
    if any(c["field"].startswith("sampling.routes.") for c in changes):
        from .sampling_route import load_sampling_routes
        config = resolve_config_paths(portable_config, workspace.root)
        new_sampling = [r for r in workflow_dependencies(config)
                        if r.get("role", "").startswith("sampling_route_")]
        new_routes = [{"route_id": route.route_id,
                       "route_fingerprint": route.fingerprint,
                       "template_sha256": route.template_sha256,
                       "structure_source_sha256": list(route.structure_source_sha256)}
                      for route in load_sampling_routes(config["sampling"], base_dir=root)]
    training_roles = {_TRAINING_INPUT_ROLES[c["field"]] for c in changes
                      if c["field"] in _TRAINING_INPUT_ROLES}
    old_training = [r for r in manifest.get("dependencies", []) if r.get("role") in training_roles]
    new_training = []
    if training_roles:
        config = resolve_config_paths(portable_config, workspace.root)
        for field, role in _TRAINING_INPUT_ROLES.items():
            if role not in training_roles:
                continue
            path = config["training"].get(field.removeprefix("training."))
            if path is None:
                continue
            source = Path(path)
            if not source.is_file():
                raise WorkflowConfigError(f"{field} does not exist: {source}")
            if role == "training_supplement":
                validate_labeled_dataset(
                    source, role=field, expect_spin=bool(config.get("md", {}).get("spin"))
                )
            new_training.append(dependency_record(role, source))
    new_launch = snapshot_setup_records(root, launch_records, preview=True)
    extra_plans = ()
    if total_generations is not None or needs_reserve:
        portable_config.setdefault("workflow", {})["max_model_generations"] = total_generations or budget
        extra_plans = additional_generation_plans(manifest, portable_config)
    if total_generations is not None:
        changes = (*changes, {
            "field": "workflow.max_model_generations", "before": budget, "after": total_generations,
            "applies_to": "new generation plans (workflow extend)",
        })
        manifest["sampling_generation_budget"] = total_generations
        manifest.setdefault("extensions", []).append({
            "created_at": datetime.now(timezone.utc).isoformat(),
            "from_generations": budget, "to_generations": total_generations,
        })
    updated = snapshot_config({**record, "sha256": current_hash}, preview=True)
    if current_hash != record["sha256"] or changes:
        manifest.setdefault("config_updates", []).append({
            "created_at": datetime.now(timezone.utc).isoformat(),
            "before": dict(record),
            "after": dict(updated),
            "changes": list(changes),
            "format_only": not changes,
            "sampling_inputs_before": old_sampling,
            "sampling_inputs_after": new_sampling if new_sampling is not None else old_sampling,
            "launch_inputs_before": old_launch,
            "launch_inputs_after": new_launch,
            **({"training_inputs_before": old_training, "training_inputs_after": new_training}
               if training_roles else {}),
            "label_inputs_before": old_label_inputs,
            "label_inputs_after": new_label_inputs if new_label_inputs is not None else old_label_inputs,
        })
    convergence_changes = [
        change for change in changes
        if change["field"].startswith("workflow.convergence.")
    ]
    if convergence_changes:
        manifest["convergence_revision"] = int(
            manifest.get("convergence_revision", 0)
        ) + 1
        if any(_invalidates_prior_accuracy(change) for change in convergence_changes):
            manifest["convergence_evidence_revision"] = int(
                manifest.get("convergence_evidence_revision", 0)
            ) + 1
    if new_label_inputs is not None:
        manifest["dependencies"] = [r for r in manifest.get("dependencies", []) if r.get("role") != "labeling_input"] + new_label_inputs
    if new_sampling is not None:
        manifest["dependencies"] = [r for r in manifest.get("dependencies", [])
                                    if not r.get("role", "").startswith("sampling_route_")] + new_sampling
        manifest["sampling_routes"] = new_routes
    if training_roles:
        manifest["dependencies"] = [
            r for r in manifest.get("dependencies", []) if r.get("role") not in training_roles
        ] + new_training
    manifest["config"] = updated
    manifest["dependencies"] = [
        r for r in manifest.get("dependencies", []) if not r.get("role", "").startswith("execution_setup_")
    ] + new_launch
    return ConfigRevision(
        manifest, changes, launch_records, needs_publication=True, plans=extra_plans,
        extended_project=portable_config if total_generations is not None else None,
    )


def remember_config(root: Path) -> None:
    """Give unchanged legacy workflows a baseline before their first edit."""
    workspace = WorkflowWorkspace.locate(root)
    with workflow_lock(root):
        manifest = json.loads(workspace.manifest.read_text(encoding="utf-8"))
        record = manifest["config"]
        if record.get("snapshot") or _sha(workspace.project_file.read_bytes()) != record["sha256"]:
            return
        manifest["config"] = snapshot_config(record)
        atomic_write_json(workspace.manifest, manifest)
