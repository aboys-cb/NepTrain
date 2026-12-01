"""High-level preparation and control for persistent iteration workflows."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import wraps
import fcntl
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import shlex
import shutil
from typing import Any, Mapping
import uuid

from .content_addressing import canonical_sha256, file_sha256
from .scientific_data import optional_dataset_issue
from .generation_policy import (
    stage_sequence_for_kind,
    ACTIVE_LEARNING_GENERATION_PROTOCOL,
    ACTIVE_LEARNING_V3_PROTOCOL,
    ADAPTIVE_GENERATION_PROTOCOL,
    LEGACY_GENERATION_PROTOCOL,
)
from .generation_policy import generation_disposition, generation_stage_sequence, generation_stop_state, stage_for_role
from .persistence import atomic_write_json
from .workflow_workspace import WorkflowWorkspace
from .sampling_route import load_sampling_routes
from .scientific_data import STRUCTURE_ID_VERSION
from .workflow_config import (
    WorkflowConfigError,
    accept_config_changes,
    _update_config_locked,
    stopped_workflow_lock,
    check_finalization_policy,
    inspect_config,
    inspect_setup_changes,
    snapshot_config,
    snapshot_setup_records,
)


class WorkflowError(RuntimeError):
    """Raised when workflow preparation or submission is inconsistent."""


@dataclass(frozen=True)
class WorkflowPreparation:
    workflow_id: str
    output_dir: Path
    config_file: Path
    initial_training: Path
    plans: tuple[Path, ...]
    manifest: Path
    config_changes: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class WorkflowResume:
    workflow_id: str
    action: str
    manifest: Path
    controller_pid: int | None = None
    controller_exit_code: int | None = None
    config_changes: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class WorkflowRestart:
    workflow_id: str
    action: str
    manifest: Path
    generation: int
    from_stage: str
    task_scope: str
    reused_stages: tuple[str, ...]
    restarted_stages: tuple[str, ...]
    preserved_tasks: int = 0
    retried_tasks: int = 0
    force: bool = False
    unconfirmed_jobs: tuple[Mapping[str, Any], ...] = ()
    controller_pid: int | None = None
    controller_exit_code: int | None = None
    collectable_tasks: int = 0
    config_changes: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class WorkflowStatus:
    workflow_id: str
    project_path: str
    state: str
    completed_generations: int
    total_generations: int
    generation: int | None
    stage: str | None
    reason: str
    next_action: str | None
    generations: tuple[Mapping[str, Any], ...]
    jobs: tuple[Mapping[str, Any], ...]
    notifications: Mapping[str, Any] | None
    updated_at: str | None
    sampling_routes: tuple[Mapping[str, Any], ...]
    precision_basis: str | None
    convergence_configured: bool | None = None
    convergence_policy: Mapping[str, Any] | None = None
    training_progress: Mapping[str, Any] | None = None
    pending_config_changes: tuple[Mapping[str, Any], ...] = ()
    convergence_revision: int = 0
    integrity_check: str = "sha256"
    config_error: str | None = None


_STAGES = (
    "train",
    "explore",
    "select",
    "label",
    "diagnose",
    "merge",
    "retrain",
    "evaluate",
)
_LEDGER_UNSET = object()


@contextmanager
def _workflow_lock(output_dir: Path):
    """Serialize scheduler side effects and manifest updates per workflow."""

    try:
        lock_path = WorkflowWorkspace.locate(output_dir).manifest_lock
    except FileNotFoundError:
        lock_path = output_dir / ".workflow-manifest.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _serialize_controller_action(action):
    """Serialize competing launches through worker startup, including foreground runs."""
    @wraps(action)
    def guarded(output_dir, *args, **kwargs):
        from .config import ConfigError, validated_poll_interval

        try:
            if kwargs.get("poll_interval") is not None:
                kwargs["poll_interval"] = validated_poll_interval(kwargs["poll_interval"])
            try:
                workspace = WorkflowWorkspace.locate(output_dir)
            except FileNotFoundError as error:
                manifest = Path(output_dir).expanduser().resolve() / ".neptrain/manifest.json"
                raise WorkflowError(f"prepared workflow manifest does not exist: {manifest}") from error
            path = workspace.internal_dir / ".control.lock"
            preview = kwargs.get("dry_run", False)
            if preview and not path.exists():
                return action(output_dir, *args, **kwargs)
            with path.open("r+" if preview else "a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise WorkflowError("workflow is already running or another controller action is in progress") from error
                return action(output_dir, *args, **kwargs)
        except (ConfigError, WorkflowConfigError) as error:
            raise WorkflowError(str(error)) from error
    return guarded


def _copy_restart_metadata(source: Path, target: Path) -> None:
    try:
        target.hardlink_to(source)  # These three files are replaced atomically by their writers.
    except OSError:
        shutil.copy2(source, target)


def _recover_restart_checkpoint(workspace: WorkflowWorkspace, *, preview: bool = False) -> None:
    """Restore before launch, leaving the original backups intact until all replacements succeed."""
    pending = workspace.restart_checkpoint
    staging = pending.with_name(".restart-staging")
    if pending.exists():
        if preview:
            raise WorkflowError("An interrupted restart must be recovered. Run workflow resume or repeat the restart without --dry-run.")
        paths = (workspace.manifest, workspace.ledger, workspace.controller_file)
        for path in paths:
            backup = pending / path.name
            if backup.is_file() == (pending / (path.name + ".absent")).is_file():
                raise WorkflowError(f"Restart checkpoint is incomplete: {backup}. Restore it before continuing.")
        staging.mkdir(mode=0o700, exist_ok=True)
        scratch = staging / "restore.tmp"
        for path in paths:
            backup = pending / path.name
            if backup.is_file():
                scratch.unlink(missing_ok=True)
                _copy_restart_metadata(backup, scratch)
                scratch.replace(path)
            else:
                path.unlink(missing_ok=True)
        pending.rename(staging / "before")
    if not preview and staging.exists():
        shutil.rmtree(staging)


@contextmanager
def _restart_checkpoint(workspace: WorkflowWorkspace, plan):
    """The directory rename commits all three metadata files before any worker starts."""
    pending = workspace.restart_checkpoint
    staging = pending.with_name(".restart-staging")
    staging.mkdir(mode=0o700)
    before = staging / "before"
    before.mkdir(mode=0o700)
    try:
        for path in (workspace.manifest, workspace.ledger, workspace.controller_file):
            if path.is_file():
                _copy_restart_metadata(path, before / path.name)
            else:
                (before / (path.name + ".absent")).touch()
        atomic_write_json(before / "restart.json", {
            "generation": plan.generation, "from_stage": plan.from_stage, "task_scope": plan.task_scope,
        })
        before.rename(pending)
        yield
        pending.rename(before)
    except BaseException:
        _recover_restart_checkpoint(workspace)
        raise
    shutil.rmtree(staging, ignore_errors=True)


def _read_json(path: Path, *, role: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkflowError(
            f"cannot read {role} JSON at {path}: {error}"
        ) from error
    if not isinstance(value, Mapping):
        raise WorkflowError(f"{role} JSON at {path} must contain an object")
    return dict(value)


def _manifest_instance_id(
    manifest: Mapping[str, Any],
    manifest_path: Path,
) -> str:
    value = str(manifest.get("instance_id", "")).strip()
    if value:
        return value
    # One release of read compatibility for v5 workflows.  The path prevents a
    # historical task from another workflow directory being treated as the
    # same instance, while all newly prepared workflows receive a random id.
    legacy = f"{manifest_path.resolve()}:{manifest.get('spec_sha256', '')}"
    return "legacy-" + hashlib.sha256(legacy.encode()).hexdigest()[:32]


def _normalise_manifest(
    manifest: Mapping[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    value = dict(manifest)
    if (
        value.get("version") != 7
        or value.get("structure_id_version") != STRUCTURE_ID_VERSION
    ):
        raise WorkflowError(
            "unsupported workflow manifest or structure identity version; "
            "create a new workflow with the current NepTrain"
        )
    required_records = ("config", "initial_training")
    if (
        value.get("orchestration") != "controller"
        or not isinstance(value.get("workflow_id"), str)
        or not value["workflow_id"]
        or any(not isinstance(value.get(name), Mapping) for name in required_records)
        or not isinstance(value.get("plans"), list)
        or not value["plans"]
        or any(not isinstance(item, Mapping) for item in value["plans"])
        or not isinstance(value.get("dependencies", []), list)
    ):
        raise WorkflowError(
            f"workflow manifest is incomplete or malformed: {manifest_path}"
        )
    generation_protocol = str(
        value.get("generation_protocol", LEGACY_GENERATION_PROTOCOL)
    )
    if generation_protocol not in {
        LEGACY_GENERATION_PROTOCOL,
        ADAPTIVE_GENERATION_PROTOCOL,
        ACTIVE_LEARNING_GENERATION_PROTOCOL,
        ACTIVE_LEARNING_V3_PROTOCOL,
    }:
        raise WorkflowError(
            f"workflow manifest has unsupported generation protocol: "
            f"{generation_protocol}"
        )
    value["generation_protocol"] = generation_protocol
    value["instance_id"] = _manifest_instance_id(value, manifest_path)
    return value


def _path_record(role: str, path: Path) -> dict[str, Any]:
    if path.is_file():
        return {
            "role": role,
            "kind": "file",
            "path": str(path),
            "sha256": file_sha256(path),
            "size": path.stat().st_size,
        }
    if path.is_dir():
        files = sorted(item for item in path.rglob("*") if item.is_file())
        entries = [
            {"path": str(item.relative_to(path)), "sha256": file_sha256(item)}
            for item in files
        ]
        return {
            "role": role,
            "kind": "directory",
            "path": str(path),
            "sha256": canonical_sha256(entries),
            "file_count": len(entries),
        }
    raise WorkflowError(f"workflow dependency does not exist: {path}")


def _record_matches(record: Mapping[str, Any], *, verify: bool = True) -> bool:
    path = Path(record["path"])
    if record.get("kind", "file") == "file":
        return (
            path.is_file()
            and ("size" not in record or path.stat().st_size == record["size"])
            and (not verify or file_sha256(path) == record["sha256"])
        )
    if not verify:
        return path.is_dir()
    if not path.is_dir():
        return False
    current = _path_record(str(record.get("role", "dependency")), path)
    return current["sha256"] == record["sha256"]


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return path


def _absolute_path(value: Any, base_dir: Path) -> str | None:
    if value in {None, ""}:
        return None
    path = Path(value).expanduser()
    return str((base_dir / path).resolve() if not path.is_absolute() else path.resolve())


def _resolved_config(
    config: Mapping[str, Any], base_dir: Path, accepted: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    def resolve(value):
        if accepted is not None and value == "auto":
            return value
        absolute = _absolute_path(value, base_dir)
        return accepted.get(absolute, absolute) if accepted else absolute

    resolved = json.loads(json.dumps(config))
    training = resolved.get("training", {})
    if accepted is not None and training.get("initial_path"):
        training["initial_path"] = resolve(training["initial_path"])
    for key in ("config_path", "test_path", "response_path", "supplement_path"):
        if training.get(key):
            training[key] = resolve(training[key])
    for route in resolved.get("sampling", {}).get("routes", []):
        route["structures"] = [
            resolve(value)
            for value in route.get("structures", [])
        ]
        if route.get("template_path"):
            route["template_path"] = resolve(route["template_path"])
    labeling = resolved.get("labeling", {})
    for key in (
        "input_path",
        "resource_path",
        "potcar_manifest_path",
        "resource_manifest_path",
        "model_path",
    ):
        if labeling.get(key):
            labeling[key] = resolve(labeling[key])
    evaluation = resolved.get("evaluation", {})
    if evaluation.get("validation_path"):
        evaluation["validation_path"] = resolve(evaluation["validation_path"])
    for profile in resolved.get("execution", {}).get("targets", {}).values():
        if profile.get("setup_script"):
            profile["setup_script"] = resolve(profile["setup_script"])
    return resolved


def _plans(
    settings: Mapping[str, Any], sampling: Mapping[str, Any]
) -> tuple[Any, ...]:
    from .iteration import progressive_plans

    selection = dict(sampling.get("selection") or {})
    novelty = selection.get("novelty", "auto")
    if novelty == "auto":
        selection_threshold = 0.0
        completion_threshold = 0.0
    else:
        selection_threshold = float(novelty["selection_threshold"])
        completion_threshold = float(novelty["completion_threshold"])
    sampling_generations = int(settings.get("max_model_generations", 1))
    plans = progressive_plans(
        sampling_generations + (1 if settings.get("convergence") else 0),
        seed=int(settings.get("seed", 20260721)),
        max_selected=int(selection.get("max_selected", 100)),
        max_extra_selected=selection.get("max_extra_selected", 0),
        selection_novelty_threshold=selection_threshold,
        completion_coverage_threshold=completion_threshold,
    )
    return plans


def _sampling_frames(config: Mapping[str, Any]) -> list[Any]:
    from .xyz import read_atoms

    frames = []
    for route in config["sampling"]["routes"]:
        for raw_source in route["structures"]:
            source = Path(raw_source)
            paths = [source]
            if source.is_dir():
                paths = sorted(
                    {
                        path
                        for pattern in ("*.xyz", "*.extxyz", "*.vasp", "POSCAR*")
                        for path in source.glob(pattern)
                        if path.is_file()
                    }
                )
            for path in paths:
                try:
                    loaded = read_atoms(path, index=":")
                except Exception as error:
                    raise WorkflowError(
                        f"cannot read sampling structure while validating DFT "
                        f"resources: {path}: {error}"
                    ) from error
                frames.extend(loaded if isinstance(loaded, list) else [loaded])
    if not frames:
        raise WorkflowError(
            "DFT resource validation found no sampling structures"
        )
    return frames


def _sampling_frames_by_order(
    frames: list[Any],
    order_for,
) -> dict[tuple[str, ...], Any]:
    frames_by_order: dict[tuple[str, ...], Any] = {}
    for frame in frames:
        frames_by_order.setdefault(order_for(frame), frame)
    return frames_by_order


def _validate_labeled_dataset_for_preparation(
    path: Path,
    *,
    role: str,
    expect_spin: bool,
) -> None:
    from .scientific_data import ScientificDataError, validate_labeled_frames
    from .spin import SpinDataError, validate_spin_dataset
    from .structures import StructureReadError, read_structures

    try:
        frames = read_structures(path)
        validate_labeled_frames(frames)
        total, spin_frames = validate_spin_dataset(
            frames,
            require_mforce=True,
        )
    except (StructureReadError, ScientificDataError, SpinDataError, ValueError) as error:
        raise WorkflowError(f"{role} dataset is invalid at {path}: {error}") from error
    if (spin_frames == total) != expect_spin:
        expected = "spin/mforce" if expect_spin else "ordinary"
        raise WorkflowError(
            f"{role} dataset must contain {expected} labels to match md.spin"
        )


def _optional_labeled_dataset_issue(
    path: Path | None, *, role: str, expect_spin: bool
) -> str | None:
    """Explain why optional labels should be skipped without blocking preparation."""
    issue = optional_dataset_issue(path, role=role)
    if issue:
        return issue
    try:
        _validate_labeled_dataset_for_preparation(
            path, role=role, expect_spin=expect_spin
        )
    except Exception as error:
        return (
            f"{role} skipped: unreadable data or invalid labels; path: {path}; "
            f"{type(error).__name__}: {error}. The workflow can continue."
        )
    return None


def _validate_vasp_preparation(
    config: Mapping[str, Any],
    *,
    labeling_target: Mapping[str, Any],
    sampling_frames: list[Any],
) -> None:
    if config.get("labeling", {}).get("backend") != "vasp":
        return
    from .dft.vasp.resources import (
        VaspResourceError,
        validate_vasp_manifest_elements,
        validate_vasp_resources,
        vasp_element_order,
    )
    from .dft.vasp.native import (
        NativeVaspError,
        validate_vasp_input_file,
        validate_vasp_structure,
    )

    labeling = config["labeling"]
    manifest_path = Path(str(labeling["potcar_manifest_path"]))
    frames_by_order = _sampling_frames_by_order(
        sampling_frames,
        vasp_element_order,
    )
    try:
        input_path = labeling.get("input_path")
        electronic_mode = (
            validate_vasp_input_file(input_path, hubbard=labeling.get("hubbard"), symbols={s for frame in frames_by_order.values() for s in frame.get_chemical_symbols()})
            if input_path
            else "non_spin_polarized"
        )
        for frame in frames_by_order.values():
            validate_vasp_structure(
                frame,
                electronic_mode=electronic_mode,
            )
        validate_vasp_manifest_elements(manifest_path, frames_by_order)
        if not labeling_target.get("host"):
            resource_root = (
                labeling_target.get("labeling_resource_path")
                or labeling.get("resource_path")
            )
            for frame in frames_by_order.values():
                validate_vasp_resources(
                    str(resource_root),
                    manifest_path,
                    frame,
                )
    except (NativeVaspError, VaspResourceError) as error:
        raise WorkflowError(str(error)) from error


def _validate_abacus_preparation(
    config: Mapping[str, Any],
    *,
    labeling_target: Mapping[str, Any],
    sampling_frames: list[Any],
) -> None:
    if config.get("labeling", {}).get("backend") != "abacus":
        return
    from .dft.abacus.io import read_input_file
    from .dft.abacus.native import (
        NativeAbacusError,
        validate_abacus_spin_contract,
    )
    from .dft.abacus.resources import (
        AbacusResourceError,
        validate_abacus_manifest_elements,
        validate_abacus_resources,
    )

    labeling = config["labeling"]
    manifest_path = Path(str(labeling["resource_manifest_path"]))
    frames_by_order = _sampling_frames_by_order(
        sampling_frames,
        lambda frame: tuple(dict.fromkeys(frame.get_chemical_symbols())),
    )
    input_path = labeling.get("input_path")
    parameters = read_input_file(str(input_path)) if input_path else {}
    require_orbitals = (
        str(parameters.get("basis_type", "pw")).strip().lower() == "lcao"
    )
    try:
        validate_abacus_spin_contract(
            dict(parameters),
            spin_frame=bool(config.get("md", {}).get("spin", False)),
        )
        validate_abacus_manifest_elements(manifest_path, frames_by_order)
        if not labeling_target.get("host"):
            resource_root = (
                labeling_target.get("labeling_resource_path")
                or labeling.get("resource_path")
            )
            for frame in frames_by_order.values():
                validate_abacus_resources(
                    str(resource_root),
                    manifest_path,
                    frame,
                    require_orbitals=require_orbitals,
                )
    except (AbacusResourceError, NativeAbacusError) as error:
        raise WorkflowError(str(error)) from error


def _dependencies(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    paths: list[tuple[str, Path]] = []
    training = config.get("training", {})
    sampling = config.get("sampling", {})
    labeling = config.get("labeling", {})
    evaluation = config.get("evaluation", {})
    for role, value in (
        ("training_config", training.get("config_path")),
        ("training_test", training.get("test_path")),
        ("training_response", training.get("response_path")),
        ("training_supplement", training.get("supplement_path")),
        ("labeling_input", labeling.get("input_path")),
        (
            "labeling_potcar_manifest",
            labeling.get("potcar_manifest_path"),
        ),
        (
            "labeling_resource_manifest",
            labeling.get("resource_manifest_path"),
        ),
        ("labeling_model", labeling.get("model_path")),
        ("evaluation_validation", evaluation.get("validation_path")),
    ):
        if value and value != "auto":
            paths.append((role, Path(value)))
    for route in sampling.get("routes", []):
        route_id = str(route["id"])
        paths.append(
            (
                f"sampling_route_{route_id}_template",
                Path(route["template_path"]),
            )
        )
        paths.extend(
            (
                f"sampling_route_{route_id}_structure_{index}",
                Path(value),
            )
            for index, value in enumerate(route["structures"])
        )
    for name, target in config.get("execution", {}).get("targets", {}).items():
        setup_script = target.get("setup_script")
        if setup_script and setup_script != "auto":
            paths.append((f"execution_setup_{name}", Path(setup_script)))
    return [_path_record(role, path) for role, path in paths]


def _preparation_from_manifest(path: Path, *, config_changes=()) -> WorkflowPreparation:
    manifest = _normalise_manifest(
        _read_json(path, role="workflow manifest"),
        path,
    )
    workspace = WorkflowWorkspace.locate(path)
    return WorkflowPreparation(
        workflow_id=manifest["workflow_id"],
        output_dir=workspace.root,
        config_file=Path(manifest["config"]["path"]),
        initial_training=Path(manifest["initial_training"]["path"]),
        plans=tuple(Path(record["path"]) for record in manifest["plans"]),
        manifest=path,
        config_changes=config_changes,
    )


def _coerce_preparation(
    preparation: WorkflowPreparation | str | Path,
) -> WorkflowPreparation:
    if isinstance(preparation, WorkflowPreparation):
        return preparation
    path = Path(preparation).expanduser().resolve()
    try:
        manifest = WorkflowWorkspace.locate(path).manifest
    except FileNotFoundError:
        manifest = path if path.is_file() else path / ".neptrain" / "manifest.json"
    if not manifest.is_file():
        raise WorkflowError(f"prepared workflow manifest does not exist: {manifest}")
    return _preparation_from_manifest(manifest)


def prepare_workflow(
    config_path: str | Path,
    initial_training: str | Path,
    output_dir: str | Path,
    *,
    workflow_id: str | None = None,
) -> WorkflowPreparation:
    """Prepare immutable plans for the persistent workflow controller."""

    from .config import ConfigError, load_config, save_config

    source_config = Path(config_path).expanduser().resolve()
    initial = Path(initial_training).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not initial.is_file():
        raise WorkflowError(f"initial training set does not exist: {initial}")
    try:
        config, _ = load_config(source_config)
    except ConfigError as error:
        raise WorkflowError(f"invalid project configuration: {error}") from error
    config = _resolved_config(config, source_config.parent)
    expect_spin = bool(config.get("md", {}).get("spin", False))
    _validate_labeled_dataset_for_preparation(
        initial,
        role="initial training",
        expect_spin=expect_spin,
    )
    training = config["training"]
    if training.get("response_path") and not Path(training["response_path"]).is_file():
        raise WorkflowError(f"training.response_path does not exist: {training['response_path']}")
    if training.get("supplement_path"):
        _validate_labeled_dataset_for_preparation(
            Path(training["supplement_path"]), role="training.supplement_path",
            expect_spin=expect_spin,
        )
    for section, key, role in (
        ("training", "test_path", "Training test dataset"),
        ("evaluation", "validation_path", "Optional evaluation dataset"),
    ):
        raw_path = config.get(section, {}).get(key)
        if raw_path:
            path = Path(str(raw_path))
            issue = _optional_labeled_dataset_issue(
                path, role=role, expect_spin=expect_spin
            )
            if issue:
                logging.getLogger(__name__).warning(issue)
                config[section].pop(key, None)
                continue
    labeling_target_name = config["execution"]["stage_targets"]["labeling"]
    labeling_target = config["execution"]["targets"][labeling_target_name]
    labeling_backend = config["labeling"]["backend"]
    labeling_resource = labeling_target.get(
        "labeling_resource_path",
        config["labeling"].get("resource_path"),
    )
    if (
        labeling_backend in {"vasp", "abacus"}
        and not labeling_resource
    ):
        raise WorkflowError(
            f"{labeling_backend} workflows require labeling.resource_path or "
            "execution.targets.<labeling>.labeling_resource_path"
        )
    sampling_frames = _sampling_frames(config)
    from .spin import SpinDataError, validate_spin_dataset

    try:
        total_frames, spin_frames = validate_spin_dataset(
            sampling_frames,
            require_mforce=False,
        )
    except SpinDataError as error:
        raise WorkflowError(
            f"sampling structure spin contract is invalid: {error}"
        ) from error
    expected_spin = expect_spin
    if (spin_frames == total_frames) != expected_spin:
        expected = "canonical spin:R:3" if expected_spin else "ordinary"
        raise WorkflowError(
            f"sampling structures must all be {expected} frames to match md.spin"
        )
    _validate_vasp_preparation(
        config,
        labeling_target=labeling_target,
        sampling_frames=sampling_frames,
    )
    _validate_abacus_preparation(
        config,
        labeling_target=labeling_target,
        sampling_frames=sampling_frames,
    )
    settings = config.get("workflow", {})
    # Missing accuracy thresholds disable automatic convergence, not the v3 flow.
    generation_protocol = ACTIVE_LEARNING_GENERATION_PROTOCOL
    if (
        (output / "workflow-manifest.json").is_file()
        or (output / ".neptrain" / "layout.json").is_file()
    ):
        existing_workspace = WorkflowWorkspace.locate(output)
        if existing_workspace.restart_checkpoint.exists():
            # A run started from its source YAML checks the prepared manifest before start_workflow.
            with stopped_workflow_lock(output):
                pass
        if existing_workspace.manifest.is_file():
            generation_protocol = str(
                _normalise_manifest(
                    _read_json(
                        existing_workspace.manifest,
                        role="workflow manifest",
                    ),
                    existing_workspace.manifest,
                )["generation_protocol"]
            )
    selected_id = workflow_id or str(settings.get("id", output.name))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", selected_id):
        raise WorkflowError(
            "workflow id must be 1-64 safe characters: letters, numbers, "
            "dot, underscore, or hyphen, and must start with a letter or number"
        )
    plans = _plans(settings, config["sampling"])
    command = "neptrain"
    source_dependencies = _dependencies(config)
    # Size is advisory metadata added after v7; retain the original preparation identity.
    for record in source_dependencies:
        record.pop("size", None)
    spec = {
        "workflow_id": selected_id,
        "generation_protocol": generation_protocol,
        "structure_id_version": STRUCTURE_ID_VERSION,
        "config": config,
        "initial_training": str(initial),
        "initial_training_sha256": file_sha256(initial),
        "plans": [plan.to_dict() for plan in plans],
        "command": command,
        "dependencies": source_dependencies,
    }
    spec_sha256 = canonical_sha256(spec)
    if (output / "workflow-manifest.json").is_file():
        workspace = WorkflowWorkspace.locate(output)
    elif (output / ".neptrain" / "layout.json").is_file():
        workspace = WorkflowWorkspace.locate(output)
    else:
        try:
            workspace = WorkflowWorkspace.create(output)
        except ValueError as error:
            raise WorkflowError(str(error)) from error
    manifest_path = workspace.manifest
    if manifest_path.exists():
        existing = _normalise_manifest(
            _read_json(manifest_path, role="workflow manifest"),
            manifest_path,
        )
        if (
            existing.get("orchestration") != "controller"
        ):
            raise WorkflowError(
                "existing workflow uses an unsupported test-phase manifest; "
                "choose a new output directory"
            )
        if existing.get("spec_sha256") != spec_sha256:
            raise WorkflowError(
                "workflow preparation changed; choose a new output directory or "
                "restore the original inputs"
            )
        preparation = _preparation_from_manifest(manifest_path)
        _validated_manifest(preparation)
        return preparation

    resolved_config = workspace.project_file
    portable_config, initial_snapshot = workspace.snapshot_inputs(config, initial)
    save_config(portable_config, resolved_config)
    runtime_config = _resolved_config(portable_config, workspace.root)
    dependencies = _dependencies(runtime_config)
    sampling_routes = [
        {
            "route_id": route.route_id,
            "route_fingerprint": route.fingerprint,
            "template_sha256": route.template_sha256,
            "structure_source_sha256": list(
                route.structure_source_sha256
            ),
        }
        for route in load_sampling_routes(
            runtime_config["sampling"], base_dir=workspace.root
        )
    ]
    plan_paths: list[Path] = []
    for plan in plans:
        plan_path = workspace.plans_dir / f"generation-{plan.generation}.json"
        atomic_write_json(plan_path, plan.to_dict())
        plan_paths.append(plan_path)
    manifest = {
        "version": 7,
        "layout_version": workspace.version,
        "structure_id_version": STRUCTURE_ID_VERSION,
        "orchestration": "controller",
        "generation_protocol": generation_protocol,
        "sampling_generation_budget": int(
            settings.get("max_model_generations", 1)
        ),
        "workflow_id": selected_id,
        "instance_id": uuid.uuid4().hex,
        "spec_sha256": spec_sha256,
        "config": {"path": str(resolved_config), "sha256": file_sha256(resolved_config)},
        "initial_training": {
            "path": str(initial_snapshot),
            "sha256": file_sha256(initial_snapshot),
            "size": initial_snapshot.stat().st_size,
        },
        "plans": [
            {"path": str(path), "sha256": file_sha256(path)} for path in plan_paths
        ],
        "dependencies": dependencies,
        "sampling_routes": sampling_routes,
    }
    manifest["config"] = snapshot_config(manifest["config"])
    manifest["dependencies"] = snapshot_setup_records(workspace.root, manifest["dependencies"])
    atomic_write_json(manifest_path, manifest)
    return _preparation_from_manifest(manifest_path)


def initial_sampling_summary(preparation: WorkflowPreparation) -> dict[str, Any]:
    """Describe the first MD wave before training creates its model and seeds."""
    from .config import load_config
    from .iteration import GenerationPlan
    from .workflow_iteration import WorkflowIterationAdapter

    config, _ = load_config(preparation.config_file)
    plan = GenerationPlan(**_read_json(preparation.plans[0], role="generation plan"))
    adapter = WorkflowIterationAdapter(
        config, base_dir=preparation.output_dir, initial_training=None, active_stage="explore",
    )
    # The model hash determines attempt IDs and seeds, not first-wave counts.
    frontier = adapter.sampling_frontier(plan, model_id="preview", previous_routes={})
    targets = config["execution"]
    groups = {}
    for attempt in frontier:
        key = (attempt["route_id"], attempt["temperature"], attempt["steps"])
        groups.setdefault(key, []).append(attempt)
    routes = []
    for (route, temperature, steps), attempts in sorted(groups.items()):
        structures = len({item["structure_id"] for item in attempts})
        routes.append({
            "route": route, "temperature": temperature, "steps": steps,
            "structures": structures, "replicas": len(attempts) // structures,
            "trajectories": len(attempts),
            "target": targets.get("sampling_route_targets", {}).get(route, targets["stage_targets"]["sampling"]),
        })
    return {
        "routes": routes, "max_selected": plan.max_selected,
        "max_extra_selected": plan.max_extra_selected,
        "convergence_enabled": bool(config.get("workflow", {}).get("convergence")),
    }


def extend_workflow(
    preparation: WorkflowPreparation | str | Path,
    total_generations: int,
) -> WorkflowPreparation:
    """Append immutable generations to a valid workflow generation prefix."""

    preparation = _coerce_preparation(preparation)
    try:
        changes = accept_config_changes(preparation.output_dir, total_generations=total_generations)
    except WorkflowConfigError as error:
        raise WorkflowError(str(error)) from error
    return _preparation_from_manifest(preparation.manifest, config_changes=changes)


def _append_generation_plans(
    workspace: WorkflowWorkspace, manifest: dict[str, Any], config: Mapping[str, Any], *, preview: bool = False
) -> None:
    """Keep the committed prefix, including a reserve for final training when enabled."""
    plans = _plans(config["workflow"], config["sampling"])
    existing = manifest["plans"]
    for plan, record in zip(plans, existing):
        value = _read_json(Path(record["path"]), role="generation plan")
        if canonical_sha256(plan.to_dict()) != canonical_sha256(value):
            raise WorkflowError("workflow extension changed an existing generation plan")
    if preview:
        return
    for plan in plans[len(existing):]:
        path = workspace.plans_dir / f"generation-{plan.generation}.json"
        atomic_write_json(path, plan.to_dict())
        existing.append({"path": str(path), "sha256": file_sha256(path)})


def _validated_manifest(
    preparation: WorkflowPreparation, *, extension_total: int | None = None,
    sampling_restart: bool = False, verify: bool = True, check_config: bool = True,
) -> dict[str, Any]:
    manifest = _normalise_manifest(
        _read_json(preparation.manifest, role="workflow manifest"),
        preparation.manifest,
    )
    if manifest.get("orchestration") != "controller":
        raise WorkflowError(
            "unsupported workflow manifest; create a new workflow with the current NepTrain"
        )
    try:
        if extension_total is not None and not manifest["config"].get("snapshot"):
            # An interrupted extension of an older run can leave only its hash-named snapshot.
            manifest["config"] = snapshot_config(manifest["config"], recover_existing=True)
        if check_config:
            inspect_config(manifest["config"], extension_total=extension_total, sampling_restart=sampling_restart)
            inspect_setup_changes(manifest)
    except WorkflowConfigError as error:
        raise WorkflowError(str(error)) from error
    plan_paths = {record["path"] for record in manifest["plans"]}
    for record in [
        manifest["initial_training"],
        *manifest["plans"],
        *manifest.get("dependencies", []),
    ]:
        if record.get("role", "").startswith("execution_setup_"):
            continue  # Editable launch inputs are reviewed separately above.
        if record.get("role") in {"training_test", "evaluation_validation"}:
            issue = optional_dataset_issue(Path(record["path"]), role=record["role"])
            if issue:
                logging.getLogger(__name__).warning(issue)
                continue
        if not _record_matches(record, verify=verify or record["path"] in plan_paths):
            raise WorkflowError(
                f"prepared workflow artifact drifted: {record['path']}"
            )
    return manifest


@dataclass(frozen=True)
class _WorkflowProgress:
    state: str
    completed_generations: int
    generation: int | None
    stage: str | None
    reason: str


def _read_workflow_ledger(
    preparation: WorkflowPreparation,
) -> Mapping[str, Any] | None:
    ledger_path = WorkflowWorkspace.locate(preparation.output_dir).ledger
    if not ledger_path.exists():
        return None
    ledger = _read_json(ledger_path, role="scientific ledger")
    if ledger.get("workflow_id") != preparation.workflow_id:
        raise WorkflowError("workflow_id does not match the existing ledger")
    if not isinstance(ledger.get("generations", {}), Mapping):
        raise WorkflowError("workflow generations must be a mapping")
    return ledger


def _workflow_progress(
    preparation: WorkflowPreparation,
    manifest: Mapping[str, Any],
    *,
    ledger: Mapping[str, Any] | None | object = _LEDGER_UNSET,
    verify: bool = True,
) -> _WorkflowProgress:
    plans = [
        _read_json(Path(record["path"]), role="generation plan")
        for record in manifest["plans"]
    ]
    if ledger is _LEDGER_UNSET:
        ledger = _read_workflow_ledger(preparation)
    if ledger is None:
        return _WorkflowProgress(
            "prepared", 0, int(plans[0]["generation"]), "train", "ledger not started"
        )
    assert isinstance(ledger, Mapping)
    generations = ledger.get("generations", {})
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    latest_accepted: tuple[int, Mapping[str, Any]] | None = None

    def damaged(
        generation: int,
        stage: str | None,
        reason: str,
    ) -> _WorkflowProgress:
        return _WorkflowProgress(
            "damaged",
            max(0, generation - 1),
            generation,
            stage,
            reason,
        )

    def projection_damage() -> _WorkflowProgress | None:
        if latest_accepted is None:
            return None
        generation, record = latest_accepted
        publication = record.get("publication")
        if not isinstance(publication, Mapping):
            return damaged(
                generation,
                None,
                f"accepted generation {generation} uses the legacy result "
                "projection and must be migrated by resume",
            )
        issues = workspace.publication_issues(
            publication,
            check_projection=True, verify=verify,
        )
        if issues:
            return damaged(generation, None, "; ".join(issues))
        return None

    for plan in plans:
        generation = int(plan["generation"])
        record = generations.get(str(generation))
        if record is None:
            issue = projection_damage()
            if issue is not None:
                return issue
            budget = int(manifest.get("sampling_generation_budget", len(plans)))
            if generation > budget and generation_disposition(generations.get(str(generation - 1))) != "finalize":
                break
            return _WorkflowProgress(
                "incomplete",
                generation - 1,
                generation,
                "train",
                f"generation {generation} has not started",
            )
        if record.get("plan_sha256") != canonical_sha256(plan):
            raise WorkflowError(
                f"generation {generation} plan changed after it entered the ledger"
            )
        stages = record.get("stages", {})
        completed = []
        missing_seen = False
        try:
            sequence = generation_stage_sequence(record)
        except ValueError as error:
            raise WorkflowError(str(error)) from error
        for stage in sequence:
            if stage not in stages:
                missing_seen = True
            elif missing_seen:
                raise WorkflowError(
                    "generation stage ledger is not a contiguous prefix"
                )
            else:
                completed.append(stage)
                stage_record = stages[stage]
                if not isinstance(stage_record, Mapping):
                    return damaged(
                        generation,
                        stage,
                        f"generation {generation} stage {stage} metadata is invalid",
                    )
                artifacts = stage_record.get("artifacts", {})
                if not isinstance(artifacts, Mapping):
                    return damaged(
                        generation,
                        stage,
                        f"generation {generation} stage {stage} artifacts are invalid",
                    )
                for name, artifact_record in artifacts.items():
                    if not isinstance(artifact_record, Mapping):
                        return damaged(
                            generation,
                            stage,
                            f"artifact {name} has invalid ledger metadata",
                        )
                    path = Path(str(artifact_record.get("path", "")))
                    try:
                        path.resolve().relative_to(workspace.root)
                    except ValueError:
                        return damaged(
                            generation,
                            stage,
                            f"committed artifact path escapes the workflow: {path}",
                        )
                    if (
                        not path.is_file()
                        or ("size" in artifact_record and path.stat().st_size != artifact_record["size"])
                        or (verify and file_sha256(path) != artifact_record.get("sha256"))
                    ):
                        return damaged(
                            generation,
                            stage,
                            f"committed artifact drifted or is missing: {path}",
                        )
        if len(completed) < len(sequence):
            if record.get("complete"):
                raise WorkflowError(
                    "generation is marked complete before all stages finished"
                )
            stage = sequence[len(completed)]
            issue = projection_damage()
            if issue is not None:
                return issue
            return _WorkflowProgress(
                "incomplete",
                generation - 1,
                generation,
                stage,
                f"generation {generation} is waiting for stage {stage}",
            )
        if not record.get("complete"):
            raise WorkflowError(
                f"generation {generation} has all stages but is not marked complete"
            )
        if record.get("accepted") is False:
            issue = projection_damage()
            if issue is not None:
                return issue
            return _WorkflowProgress(
                "rejected",
                generation - 1,
                generation,
                None,
                f"generation {generation} failed its evaluation acceptance gate",
            )
        if record.get("accepted") is not True:
            raise WorkflowError(
                f"generation {generation} completion is missing accepted=true/false"
            )
        publication = record.get("publication")
        if isinstance(publication, Mapping):
            issues = workspace.publication_issues(
                publication,
                check_projection=False, verify=verify,
            )
            if issues:
                return damaged(generation, None, "; ".join(issues))
        latest_accepted = (generation, record)
        if generation_stop_state(record, latest=False) == "complete":
            issue = projection_damage()
            if issue is not None:
                return issue
            return _WorkflowProgress(
                "complete",
                generation,
                None,
                None,
                f"workflow finalized in model generation {generation}",
            )
    issue = projection_damage()
    if issue is not None:
        return issue
    return _WorkflowProgress(
        "budget_exhausted",
        latest_accepted[0] if latest_accepted else 0,
        None,
        None,
        "sampling budget exhausted without confirmed workflow convergence",
    )


def _generation_science(
    plan: Mapping[str, Any], record: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Normalize one ledger generation into a stable scientific summary."""

    stages = {} if record is None else record.get("stages", {})
    if not isinstance(stages, Mapping):
        raise WorkflowError("generation stages must be a mapping")

    def metrics(stage: str) -> Mapping[str, Any]:
        stage_record = stages.get(stage, {})
        if not isinstance(stage_record, Mapping):
            raise WorkflowError(f"generation stage {stage} must be a mapping")
        value = stage_record.get("metrics", {})
        if not isinstance(value, Mapping):
            raise WorkflowError(f"generation stage {stage} metrics must be a mapping")
        return value

    train = metrics("train")
    explore = metrics("explore")
    select = metrics("select")
    label = metrics("label")
    acquisition_evaluate_stage = (
        None if record is None else stage_for_role(record, "evaluate")
    )
    update_stage = None if record is None else stage_for_role(record, "update")
    validate_stage = (
        None if record is None else stage_for_role(record, "validate")
    )
    diagnose = metrics(acquisition_evaluate_stage or "diagnose")
    merge = metrics(update_stage or "merge")
    retrain = metrics("retrain")
    evaluate = metrics(validate_stage or "evaluate")

    if validate_stage == "explore":
        evaluate = {**train, **evaluate}
        # Completion requires a committed final-model MD wave.
        evaluate["workflow_converged"] = explore.get("workflow_converged", False)
    if record is None:
        state = "not_started"
    elif record.get("complete") and record.get("accepted") is True:
        state = "accepted"
    elif record.get("complete") and record.get("accepted") is False:
        state = "rejected"
    else:
        state = "in_progress"

    metric_names = (
        "energy_rmse",
        "force_rmse",
        "virial_rmse",
        "mforce_rmse",
    )
    acquisition_basis = diagnose.get("prediction_metric_basis")
    validation_basis = evaluate.get("prediction_metric_basis")
    acquisition_rmse = {
        name: (
            diagnose.get(f"current_model_{name}")
            if acquisition_basis == "per_atom_v1"
            else None
        )
        for name in metric_names
    }
    validation_rmse = {
        name: (
            evaluate.get(name)
            if validation_basis == "per_atom_v1"
            else None
        )
        for name in metric_names
    }
    decision = merge if (record or {}).get("kind") == "acquisition" else evaluate
    acquisition_r2 = {
        name: diagnose.get(f"current_model_{name}")
        for name in ("energy_r2", "force_r2", "virial_r2", "mforce_r2")
    }
    sequence = _STAGES if record is None else generation_stage_sequence(record)
    return {
        "generation": int(plan["generation"]),
        "kind": None if record is None else record.get("kind", "legacy"),
        "state": state,
        "completed_stages": tuple(stage for stage in sequence if stage in stages),
        "stage_sequence": sequence,
        "plan": {
            "max_selected": int(plan["max_selected"]),
            "max_extra_selected": int(plan.get("max_extra_selected", 0)),
            "selection_novelty_threshold": float(
                plan.get("selection_novelty_threshold", 0.0)
            ),
            "completion_coverage_threshold": float(
                plan.get("completion_coverage_threshold", 0.0)
            ),
        },
        "sampling": {
            "trajectory_health": explore.get("trajectory_health"),
            "candidate_count": explore.get("candidate_count"),
            "candidate_counts_by_window": dict(
                explore.get("candidate_counts_by_window", {})
            ),
            "scheduled_source_count": explore.get("scheduled_source_count"),
            "completed_source_count": explore.get("completed_source_count"),
            "failed_source_count": explore.get("failed_source_count"),
            "candidate_count_before_deduplication": select.get(
                "candidate_count_before_deduplication"
            ),
            "candidate_count_after_deduplication": select.get(
                "candidate_count_after_deduplication"
            ),
            "duplicate_candidate_count": select.get("duplicate_candidate_count"),
            "selected_count": select.get("selected_count"),
            "regular_batch_minimum": select.get("regular_batch_minimum"),
            "batch_kind": select.get("batch_kind"),
            "uncovered_trajectory_count": select.get("uncovered_trajectory_count"),
            "selection_reason": select.get("selection_reason"),
            "sampling_model_sha256": explore.get("sampling_model_sha256"),
            "counts_by_stratum": dict(select.get("counts_by_stratum", {})),
            "labeled_count": label.get("labeled_count"),
            "regular_requested": label.get("regular_requested", select.get("base_count", select.get("selected_count"))),
            "extra_requested": label.get("extra_requested", select.get("extra_count", 0)),
        },
        "training": {
            "before_count": train.get("training_count"),
            "merged_count": merge.get("training_count"),
            "after_count": merge.get(
                "training_count",
                retrain.get("training_count", train.get("training_count")),
            ),
            "added_count": evaluate.get(
                "added_training_count", merge.get("added_count")
            ),
            "model_updated": evaluate.get(
                "model_updated", retrain.get("model_updated")
            ),
            "active_model_sha256": evaluate.get("active_model_sha256"),
        },
        "quality": {
            "acquisition_count": diagnose.get("evaluated_count"),
            "acquisition_evidence_count": decision.get("acquisition_evidence_count"),
            "acquisition_min_selected": decision.get("acquisition_min_selected"),
            "production_status_by_route": dict(
                decision.get("production_status_by_route", {})
            ),
            "element_force_r2": dict(diagnose.get("element_force_r2", {})),
            "condition_force_r2": dict(diagnose.get("condition_force_r2", {})),
            "outlier_fraction": dict(diagnose.get("outlier_fraction", {})),
            "attempt_metrics": dict(diagnose.get("attempt_metrics", {})),
            "acquisition_rmse": acquisition_rmse,
            "acquisition_r2": acquisition_r2,
            "validation_rmse": validation_rmse,
            "acquisition_metric_basis": acquisition_basis,
            "validation_metric_basis": validation_basis,
            "acquisition_accepted": decision.get("acquisition_accepted"),
            "acquisition_policy_revision": decision.get(
                "acquisition_policy_revision", 0
            ),
            "acquisition_convergence_basis": decision.get(
                "acquisition_convergence_basis"
            ),
            "acquisition_convergence_streak": decision.get(
                "acquisition_convergence_streak"
            ),
            "acquisition_convergence_required": decision.get(
                "acquisition_convergence_required"
            ),
            "generation_disposition": decision.get("generation_disposition"),
            "accepted": evaluate.get("accepted"),
            "validation_count": evaluate.get("evaluated_count"),
            "validation_thresholds_met": evaluate.get("validation_thresholds_met"),
            "validation_independent": evaluate.get("validation_independent"),
            "validation_warnings": list(evaluate.get("validation_warnings", [])),
            "convergence_reasons": list(decision.get("convergence_reasons", [])),
            "paused_scenarios": decision.get("paused_scenarios", {}),
            "final_model_checks": decision.get("final_model_checks", []),
            "production_ready": decision.get("production_ready"),
            "workflow_converged": decision.get("workflow_converged"),
            "finalization_pending": decision.get("finalization_pending"),
            "spin_validation_count": evaluate.get("spin_frame_count"),
        },
        "scenarios": {
            "target_maturities": tuple(explore.get("scenario_targets", ())),
            "attempted_steps": tuple(explore.get("scenario_steps", ())),
            "attempted_temperatures": tuple(explore.get("scenario_temperatures", ())),
            "attempted_temperatures_by_route": {
                str(route_id): tuple(values)
                for route_id, values in dict(
                    explore.get("scenario_temperatures_by_route", {})
                ).items()
            },
            "counts_by_maturity": dict(decision.get("scenario_counts_by_maturity", {})),
        },
    }


def _convergence_summary_lines(quality: Mapping[str, Any]) -> list[str]:
    """Summarize recorded decisions for people; never recompute acceptance."""

    lines = []
    count = quality.get("acquisition_evidence_count")
    required = quality.get("acquisition_min_selected")
    saturated = (
        quality.get("acquisition_convergence_basis")
        == "no_new_labels_after_passing_accuracy"
    )
    if count is not None and required is not None:
        lines.append(
            "Accuracy evidence: 0 new labels this round; no new accuracy measurement"
            if saturated
            else f"Accuracy evidence: {count}/{required} required new labels"
        )
    streak = quality.get("acquisition_convergence_streak")
    streak_required = quality.get("acquisition_convergence_required")
    passing = quality.get("acquisition_accepted") is True
    if saturated:
        lines.append(
            "Accuracy: No new labels this round; previous passing evidence and "
            "stable production coverage closed sampling"
        )
    if passing and streak is not None and streak_required is not None:
        lines.append(
            f"Accuracy: Passed this round; consecutive passing generations {streak}/{streak_required}"
        )

    coverage_reasons = []
    other_reasons = []
    for reason in quality.get("convergence_reasons", []):
        if (
            ": historical production coverage is " in reason
            or ": production coverage for the current model is " in reason
        ):
            coverage_reasons.append(reason)
        elif (
            reason.startswith("Insufficient evidence: evaluated ")
            and count is not None
            and required is not None
        ):
            continue
        elif (
            reason.startswith("Accuracy criteria met this round;")
            and passing
            and streak is not None
            and streak_required is not None
        ):
            continue
        elif saturated and reason.startswith("No new labels after stable sampling"):
            continue
        else:
            other_reasons.append(reason)
    # Preserve failures and unfamiliar reasons, but keep long diagnostics out of
    # notifications. The complete, unchanged reasons remain in status --details.
    lines.extend(f"Convergence: {reason}" for reason in other_reasons[:2])
    if len(other_reasons) > 2:
        lines.append(
            f"Convergence: Additional checks needing attention: {len(other_reasons) - 2}"
        )

    routes = quality.get("production_status_by_route", {})
    if routes:
        total = complete = 0
        for status in routes.values():
            for cell in status.get("by_temperature", {}).values():
                total += 1
                complete += int(
                    cell["total"] > 0
                    and cell["coverage"] >= status["minimum_coverage"]
                )
        if total:
            points = (
                "temperature points" if len(routes) == 1 else "route-temperature points"
            )
            lines.append(
                f"Production validation (historical): {complete}/{total} {points} complete"
            )
    elif coverage_reasons:
        # Older ledgers only record unmet points: they cannot supply a denominator.
        lines.append(
            f"Production validation (historical): {len(coverage_reasons)} route-temperature points below required coverage"
        )
    elif quality.get("production_ready") is True:
        lines.append("Production validation (historical): Requirements met")
    return lines


def _scientific_progress(
    preparation: WorkflowPreparation,
    manifest: Mapping[str, Any],
    *,
    ledger: Mapping[str, Any] | None | object = _LEDGER_UNSET,
    verify: bool = True,
) -> tuple[Mapping[str, Any], ...]:
    plans = [
        _read_json(Path(record["path"]), role="generation plan")
        for record in manifest["plans"]
    ]
    generations: Mapping[str, Any] = {}
    if ledger is _LEDGER_UNSET:
        ledger = _read_workflow_ledger(preparation)
    if ledger is not None:
        assert isinstance(ledger, Mapping)
        generations = ledger.get("generations", {})
    summaries = []
    for plan in plans:
        record = generations.get(str(plan["generation"]))
        summary = _generation_science(plan, record)
        if record is None:
            protocol = manifest.get("generation_protocol", LEGACY_GENERATION_PROTOCOL)
            summary["stage_sequence"] = stage_sequence_for_kind(
                "legacy" if protocol == LEGACY_GENERATION_PROTOCOL else "acquisition",
                protocol,
            )
        summary["reports"] = []
        for stage in (record or {}).get("stages", {}).values():
            for name, artifact in stage.get("artifacts", {}).items():
                if not isinstance(artifact, Mapping):
                    continue
                path = Path(str(artifact.get("path", "")))
                if name not in {"scenario_plan", "scenario_maturity"} and not (
                    path.name.endswith("-report.json")
                    and any(
                        token in path.name
                        for token in ("parity", "selection-pca", "training-report")
                    )
                ):
                    continue
                try:
                    path.resolve().relative_to(preparation.output_dir.resolve())
                    if not _record_matches(artifact, verify=verify):
                        continue
                    if name == "scenario_plan":
                        summary["scenarios"]["routes"] = _read_json(
                            path, role=name
                        ).get("routes", [])
                    elif name == "scenario_maturity":
                        summary["scenarios"]["maturity"] = _read_json(
                            path, role=name
                        ).get("routes", {})
                        if not summary["quality"]["production_status_by_route"]:
                            summary["quality"]["production_status_by_route"] = {
                                route_id: route["production_status"]
                                for route_id, route in summary["scenarios"]["maturity"].items()
                                if "production_status" in route
                            }
                    elif path.name.endswith("-report.json") and any(
                        token in path.name
                        for token in ("parity", "selection-pca", "training-report")
                    ):
                        # The PCA JSON includes coordinates for the entire candidate pool.
                        chart = path.with_name("selection-pca.png")
                        published_pca = stage["artifacts"].get("selection_pca", {})
                        if (not verify and name == "selection_pca_report"
                                and published_pca.get("path") == str(chart) and chart.is_file()):
                            report = {"status": "ready", "chart": chart.name}
                        else:
                            report = _read_json(path, role=name)
                            chart = path.parent / str(report.get("chart") or "")
                        summary["reports"].append(
                            {
                                "report": str(path),
                                "status": report.get("status"),
                                "chart": (
                                    str(chart)
                                    if report.get("chart") and chart.is_file()
                                    else None
                                ),
                                "reason": report.get("reason"),
                            }
                        )
                except (OSError, ValueError, WorkflowError):
                    # The ledger integrity check owns damage reporting. Status
                    # must still explain a damaged workflow without a traceback.
                    continue
        summaries.append(summary)
    return tuple(summaries)


def _md_timestep_ps(
    route: Mapping[str, Any],
    *,
    backend: str,
    base_dir: Path,
) -> float | None:
    template_value = route.get("template_path")
    if not template_value:
        return 0.001
    template = Path(str(template_value))
    if not template.is_absolute():
        template = base_dir / template
    try:
        text = template.read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    # Workflow requests use MdRequest's default 0.001 ps unless the template
    # supplies a fixed value. Resolve only timing placeholders for this view.
    from .md.template import VARIABLE

    text = VARIABLE.sub(
        lambda match: {"timestep_ps": "0.001", "timestep_fs": "1.0"}.get(
            match.group(1), match.group(0)
        ),
        text,
    )
    lines = text.splitlines()
    command = "time_step" if backend == "gpumd" else "timestep"
    commands = [
        raw.split("#", 1)[0].strip().split()
        for raw in lines
    ]
    if backend == "lammps":
        units = [
            parts[1]
            for parts in commands
            if len(parts) >= 2 and parts[0] == "units"
        ]
        if not units or units[-1] != "metal":
            return None
    values = []
    for parts in commands:
        if len(parts) < 2 or parts[0] != command:
            continue
        try:
            value = float(parts[1])
        except ValueError:
            return None
        if value <= 0:
            return None
        values.append(value)
    if not values:
        return 0.001
    return values[-1] / 1000.0 if backend == "gpumd" else values[-1]


def _active_md_output(task: Mapping[str, Any]) -> Path | None:
    roots = [task.get("bundle")]
    handle = task.get("handle")
    if isinstance(handle, Mapping):
        roots.append(handle.get("remote_bundle"))
    candidates = []
    for value in roots:
        if not value:
            continue
        root = Path(str(value)).expanduser()
        if not root.is_dir():
            continue
        candidates.extend(
            item
            for item in root.glob(".output-building-*")
            if item.is_dir()
        )
        output = root / "output"
        if output.is_dir():
            candidates.append(output)
    if not candidates:
        return None
    try:
        return max(candidates, key=lambda item: item.stat().st_mtime_ns)
    except OSError:
        return candidates[-1]


def _tail_text(path: Path, *, maximum_bytes: int = 2_000_000) -> str | None:
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - maximum_bytes))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None


def _lammps_last_step(path: Path) -> int | None:
    dump = _tail_text(path / "dump.lammpstrj")
    if dump is not None:
        values = re.findall(r"ITEM:\s+TIMESTEP\s+(\d+)", dump)
        if values:
            return int(values[-1])
    log = _tail_text(path / "log.lammps")
    if log is None:
        return None
    lines = log.splitlines()
    last_step = None
    in_thermo = False
    for raw in lines:
        parts = raw.split()
        if parts and parts[0] == "Step":
            in_thermo = True
            continue
        if in_thermo and parts:
            try:
                last_step = int(parts[0])
            except ValueError:
                if raw.startswith(("Loop time", "ERROR:")):
                    in_thermo = False
    return last_step


def _gpumd_time_ps(path: Path) -> float | None:
    text = _tail_text(path / "dump.xyz")
    if text is None:
        return None
    values = re.findall(
        r"(?:^|\s)Time=([-+0-9.eE]+)(?:\s|$)",
        text,
        flags=re.MULTILINE,
    )
    if not values:
        return None
    try:
        return float(values[-1]) / 1000.0
    except ValueError:
        return None


def _sampling_task_state(task: Mapping[str, Any]) -> str:
    if task.get("collected_bundle"):
        return "complete"
    if task.get("terminal_failure"):
        return "failed"
    cancellation = task.get("cancellation")
    if isinstance(cancellation, Mapping) and cancellation:
        return "failed"
    if not task.get("handle"):
        return "waiting"
    observed = str(task.get("observed_state", "running")).lower()
    if observed in {"completed", "complete"}:
        return "complete"
    if observed in {"failed", "cancelled", "skipped"}:
        return "failed"
    if observed in {
        "pending",
        "submitted",
        "submitting",
        "launching",
        "queued",
        "not_submitted",
    }:
        return "waiting"
    return "running" if observed == "running" else "unknown"


def _sampling_progress(
    config: Mapping[str, Any],
    controller: Mapping[str, Any],
    generations: tuple[Mapping[str, Any], ...],
    *,
    base_dir: Path,
) -> tuple[Mapping[str, Any], ...]:
    routes = config.get("sampling", {}).get("routes", ())
    if not isinstance(routes, list):
        return ()
    route_ids = [
        str(route.get("id", "default"))
        for route in routes
        if isinstance(route, Mapping)
    ]
    backend = str(config.get("md", {}).get("backend", "lammps"))
    latest_routes = {}
    maturities = {}
    attempted_by_route: dict[str, set[float]] = {}
    for generation in generations:
        scenarios = generation.get("scenarios", {})
        for route in scenarios.get("routes", []):
            latest_routes[str(route["route_id"])] = route
        maturities.update(scenarios.get("maturity", {}))
        for route_id, temperatures in scenarios.get(
            "attempted_temperatures_by_route", {}
        ).items():
            attempted_by_route.setdefault(route_id, set()).update(
                map(float, temperatures)
            )
        if not scenarios.get("attempted_temperatures_by_route") and len(route_ids) == 1:
            attempted_by_route.setdefault(route_ids[0], set()).update(
                map(float, scenarios.get("attempted_temperatures", ()))
            )
    current = controller.get("current")
    current_tasks = (
        current.get("tasks", ())
        if isinstance(current, Mapping)
        and current.get("stage") == "explore"
        and isinstance(current.get("tasks"), list)
        else ()
    )
    tasks_by_condition: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for raw in current_tasks:
        if not isinstance(raw, Mapping):
            continue
        try:
            route_id = str(raw["route_id"])
            temperature = float(raw["temperature"])
            steps = int(raw["steps"])
        except (KeyError, TypeError, ValueError):
            continue
        task = dict(raw)
        task["state"] = _sampling_task_state(raw)
        task["steps"] = steps
        output = _active_md_output(raw)
        if output is None:
            task["current_ps"] = None
        elif backend == "gpumd":
            task["current_ps"] = _gpumd_time_ps(output)
        else:
            task["last_step"] = _lammps_last_step(output)
            task["current_ps"] = None
        tasks_by_condition.setdefault((route_id, temperature), []).append(task)

    summaries = []
    for raw_route in routes:
        if not isinstance(raw_route, Mapping):
            continue
        route_id = str(raw_route.get("id", "default"))
        raw_path = raw_route.get("conditions", {}).get(
            "temperature_path", ()
        )
        temperatures = [float(value) for value in raw_path]
        timestep_ps = _md_timestep_ps(
            raw_route,
            backend=backend,
            base_dir=base_dir,
        )
        cells = []
        historical = latest_routes.get(route_id, {})
        route_maturity = maturities.get(route_id, {})
        for temperature in temperatures:
            tasks = tasks_by_condition.get((route_id, temperature), [])
            live = bool(tasks)
            if not live:
                tasks = [
                    {
                        **attempt,
                        "state": (
                            "complete"
                            if historical.get("completed", {}).get(
                                attempt["attempt_id"]
                            )
                            is True
                            else "failed"
                        ),
                    }
                    for attempt in historical.get("attempts", [])
                    if float(attempt["temperature"]) == temperature
                ]
            states = [str(task["state"]) for task in tasks]
            completed = states.count("complete")
            failed = states.count("failed")
            if live:
                state = (
                    "active"
                    if any(
                        value in {"running", "waiting", "unknown"} for value in states
                    )
                    else "collected" if not failed else "failed"
                )
            elif tasks:
                state = "complete" if completed == len(tasks) else "failed"
            elif temperature in attempted_by_route.get(route_id, set()):
                state = "attempted"
            else:
                state = "pending"
            levels = {}
            for scenario in (
                route_maturity.get("history", {}).get("scenarios", {}).values()
            ):
                if float(scenario["temperature"]) == temperature:
                    level = scenario["maturity"]
                    levels[level] = levels.get(level, 0) + 1
            coverage = (
                route_maturity.get("production_status", {})
                .get("by_temperature", {})
                .get(f"{temperature:g}")
            )
            target_ps_values = [
                task["steps"] * timestep_ps
                for task in tasks
                if timestep_ps is not None
            ]
            current_ps_values = []
            for task in tasks:
                value = task.get("current_ps")
                if isinstance(value, int | float):
                    current_ps_values.append(float(value))
                elif task.get("last_step") is not None and timestep_ps is not None:
                    current_ps_values.append(
                        int(task["last_step"]) * timestep_ps
                    )
            cells.append(
                {
                    "temperature": temperature,
                    "state": state,
                    "completed": completed,
                    "failed": failed,
                    "total": len(tasks),
                    "current_ps": min(current_ps_values, default=None),
                    "current_ps_max": max(current_ps_values, default=None),
                    "target_ps": max(target_ps_values, default=None),
                    "target_ps_min": min(target_ps_values, default=None),
                    "readable": len(current_ps_values),
                    "live": live,
                    "waiting": states.count("waiting"),
                    "running": states.count("running"),
                    "unknown": states.count("unknown"),
                    "target_levels": sorted(
                        {task.get("target_level", "unknown") for task in tasks}
                    ),
                    "maturities": levels,
                    "production_coverage": coverage,
                    "production_model_sha256": route_maturity.get("history", {}).get(
                        "last_model_id"
                    ),
                }
            )
        summaries.append(
            {
                "route_id": route_id,
                "pressure": raw_route.get("conditions", {}).get("pressure", 0),
                "temperatures": tuple(cells),
                "failed": sum(cell["failed"] for cell in cells),
            }
        )
    return tuple(summaries)


def _training_progress(
    controller: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any] | None:
    current = controller.get("current")
    if not isinstance(current, Mapping) or current.get("stage") not in {
        "train",
        "retrain",
    }:
        return None
    output = _active_md_output(current)
    if output is None:
        return None
    path = output / "loss.out"
    text = _tail_text(path)
    if text is None:
        return None
    for line in reversed(text.splitlines()):
        try:
            values = [float(value) for value in line.split()]
        except ValueError:
            continue
        if len(values) >= 2 and all(math.isfinite(value) for value in values):
            try:
                updated = datetime.fromtimestamp(
                    path.stat().st_mtime, timezone.utc
                ).isoformat()
            except OSError:
                updated = None
            return {
                "step": values[0],
                "loss": values[1],
                "backend": config.get("training", {}).get("backend"),
                "path": str(path),
                "updated_at": updated,
            }
    return None


def _restart_status(workspace: WorkflowWorkspace) -> WorkflowStatus | None:
    """While publication is in flight, only report the previously committed generation prefix."""
    from .controller import controller_running

    pending = workspace.restart_checkpoint
    if not pending.is_dir():
        return None
    try:
        intent = _read_json(pending / "restart.json", role="restart checkpoint")
        original = _read_json(pending / "manifest.json", role="committed workflow manifest")
    except WorkflowError:
        if not pending.exists():  # Publication finished during this read.
            return None
        raise
    generation = intent["generation"]
    active = controller_running(workspace.root)
    path = shlex.quote(str(workspace.root))
    return WorkflowStatus(
        workflow_id=original["workflow_id"], project_path=str(workspace.root),
        state="restarting" if active else "restart_interrupted",
        generation=generation, stage=intent["from_stage"], total_generations=len(original["plans"]),
        completed_generations=generation - 1, jobs=(), generations=(), notifications=None,
        updated_at=None, sampling_routes=(), precision_basis=None, integrity_check="restart_checkpoint",
        reason=("A stage restart is in progress." if active else
                "The previous restart stopped before the new state was committed. Repeat the restart to restore the checkpoint and retry."),
        next_action=(f"neptrain workflow status {path}" if active else
                     f"neptrain workflow restart {path} --generation {generation} "
                     f"--from {intent['from_stage']} --tasks {intent['task_scope']}"),
    )


def workflow_status(
    output_dir: str | Path, *, verify: bool = True,
    report_config_errors: bool = False, _controller_active: bool | None = None,
) -> WorkflowStatus:
    """Summarize committed evidence; the CLI may report pending edits independently."""
    from .config import ConfigError, load_config

    try:
        workspace = WorkflowWorkspace.locate(output_dir)
    except FileNotFoundError:
        workspace = None
    if workspace and (checkpoint_status := _restart_status(workspace)) is not None:
        return checkpoint_status

    preparation = _coerce_preparation(output_dir)
    manifest = _validated_manifest(preparation, verify=verify, check_config=False)
    ledger = _read_workflow_ledger(preparation)
    config_record = manifest["config"]
    project = Path(config_record["path"])
    config: Mapping[str, Any] = {}
    pending_config_changes = ()
    config_error = None
    try:
        baseline = project.parent / config_record["snapshot"] if config_record.get("snapshot") else project
        if not baseline.is_file() or file_sha256(baseline) != config_record["sha256"]:
            inspect_config(config_record)  # Retain migration guidance for older workflows.
            raise WorkflowConfigError(f"Configuration baseline is missing or damaged: {baseline}")
        config, _ = load_config(baseline)
        pending_config_changes = (*inspect_config(config_record), *inspect_setup_changes(manifest))
        reviewed_config = load_config(project)[0] if pending_config_changes else config
        check_finalization_policy(manifest, ledger, reviewed_config)
    except (ConfigError, WorkflowConfigError, OSError) as error:
        if not report_config_errors:
            raise WorkflowError(str(error)) from error
        # YAML parser diagnostics include source lines which can contain credentials.
        config_error = str(error).splitlines()[0]
        pending_config_changes = ()

    progress = _workflow_progress(preparation, manifest, ledger=ledger, verify=verify)
    generations = _scientific_progress(preparation, manifest, ledger=ledger, verify=verify)
    from .controller import controller_running

    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    controller = (
        _read_json(workspace.controller_file, role="controller state")
        if workspace.controller_file.is_file()
        else {}
    )
    history = controller.get("history", [])
    current = controller.get("current")
    if (
        not isinstance(history, list)
        or any(not isinstance(item, Mapping) for item in history)
        or (current is not None and not isinstance(current, Mapping))
        or not isinstance(controller.get("state", "prepared"), str)
    ):
        raise WorkflowError(
            f"controller state is malformed: {workspace.controller_file}"
        )
    if ledger is None:
        generation_evidence = any(
            item.is_file() or item.is_symlink()
            for item in workspace.generations_dir.rglob("*")
        )
        accepted_evidence = any(
            (workspace.results_dir / "accepted").iterdir()
        )
        if history or generation_evidence or accepted_evidence:
            progress = _WorkflowProgress(
                "damaged",
                0,
                1,
                None,
                "scientific ledger is missing while workflow result or "
                "execution evidence still exists",
            )
    active = controller_running(workspace.root) if _controller_active is None else _controller_active
    controller_state = str(controller.get("state", "prepared"))
    jobs = []
    for item in history:
        task_records = (
            item.get("tasks", []) if item.get("kind") == "task_group" else [item]
        )
        for task_record in task_records:
            if task_record.get("collected_bundle"):
                execution_state = "COMPLETED"
            elif (
                task_record.get("terminal_failure")
                and not task_record.get("retryable", True)
            ):
                execution_state = "SKIPPED"
            elif item.get("cancelled_at"):
                execution_state = "CANCELLED"
            elif item.get("completed_at"):
                execution_state = "COMPLETED"
            else:
                execution_state = "FAILED"
            handle = task_record.get("handle") or {}
            jobs.append(
                {
                    "generation": item.get("generation"),
                    "stage": item.get("stage"),
                    "attempt": f"attempt-{item.get('attempt', 1)}",
                    "script": (
                        f"{task_record.get('target', '-')}/" f"{item.get('stage', '-')}"
                    ),
                    "job_id": handle.get("execution_id"),
                    "bundle": task_record.get("bundle") or handle.get("bundle"),
                    "dependency": None,
                    "state": execution_state,
                    "current": False,
                    "observed_at": task_record.get("observed_at"),
                    "target": task_record.get("target"),
                    "detail": task_record.get("failure")
                    or task_record.get("detail")
                    or item.get("failure")
                    or (item.get("cancellation") or {}).get("detail"),
                }
            )
    if current:
        task_records = (
            current.get("tasks", [])
            if current.get("kind") == "task_group"
            else [current]
        )
        for task_record in task_records:
            handle = task_record.get("handle") or {}
            cancellation = task_record.get("cancellation") or {}
            if task_record.get("collected_bundle"):
                observed = "COMPLETED"
            elif cancellation.get("action") in {
                "cancelled",
                "failed",
                "cancelled_before_launch",
            }:
                observed = "CANCELLED"
            elif cancellation:
                observed = "CANCELLING"
            elif (
                task_record.get("terminal_failure")
                and not task_record.get("retryable", True)
            ):
                observed = "SKIPPED"
            elif task_record.get("terminal_failure"):
                observed = "FAILED"
            else:
                observed = str(
                    task_record.get("observed_state", controller_state)
                ).upper()
            jobs.append(
                {
                    "generation": current.get("generation"),
                    "stage": current.get("stage"),
                    "attempt": f"attempt-{current.get('attempt', 1)}",
                    "script": (
                        f"{task_record.get('target', '-')}/"
                        f"{current.get('stage', '-')}"
                    ),
                    "job_id": handle.get("execution_id"),
                    "bundle": task_record.get("bundle") or handle.get("bundle"),
                    "dependency": None,
                    "state": observed,
                    "current": True,
                    "observed_at": task_record.get("observed_at"),
                    "target": task_record.get("target"),
                    "detail": task_record.get("detail") or cancellation.get("detail"),
                }
            )

    next_action = None
    state = progress.state
    reason = progress.reason
    workflow_path = shlex.quote(str(preparation.output_dir))
    if not active and not current and controller_state in {"idle", "prepared"} and ledger:
        records = ledger.get("generations", {})
        if records:
            latest = records[str(max(map(int, records)))]
            controller_state = generation_stop_state(latest, releases=controller.get("diagnosis_releases")) or controller_state
    if progress.state == "damaged":
        state = "damaged"
        reason = progress.reason
        next_action = f"neptrain workflow resume {workflow_path}"
    elif controller_state == "complete":
        if progress.state != "complete":
            state = "damaged"
            reason = (
                "controller says complete but the scientific ledger is "
                f"{progress.state}: {progress.reason}"
            )
            next_action = f"neptrain workflow resume {workflow_path}"
        else:
            state = "complete"
            reason = str(
                controller.get("reason", "workflow trust envelope converged")
            )
    elif controller_state == "budget_exhausted" or (
        progress.state == "budget_exhausted" and controller_state in {"idle", "prepared"}
        and not current and not active
    ):
        budget = int(manifest.get("sampling_generation_budget", len(preparation.plans)))
        records = (ledger or {}).get("generations", {})
        last_sample = records.get(str(budget), {})
        if (
            last_sample.get("complete") and last_sample.get("accepted") is True
            and not active and not current and not records.get(str(budget + 1))
            and config.get("workflow", {}).get("convergence")
            and generation_disposition(last_sample) == "finalize"
        ):
            state = "paused"
            reason = "The last sampling generation requested final training. Resume to run its reserved generation."
            next_action = f"neptrain workflow resume {workflow_path}"
        else:
            state = "budget_exhausted"
            reason = str(controller.get("reason") or progress.reason)
            next_action = f"neptrain workflow extend {workflow_path} {budget + 1}"
    elif controller_state == "diagnosis_required":
        state = "diagnosis_required"
        reason = str(controller.get("reason", "A production condition requires diagnosis"))
        next_action = (
            f"Review model-evaluation.json, revise training settings, then run neptrain workflow resume {workflow_path}"
            if controller.get("activation_diagnosis_generation") else
            f"neptrain workflow resume {workflow_path} --release-scenario SCENARIO_ID"
        )
    elif controller_state == "coverage_exhausted":
        state = "coverage_exhausted"
        reason = str(
            controller.get(
                "reason", "no sampling tasks remain; convergence is not established"
            )
        )
        next_action = (
            "Review workflow.convergence and sampling coverage. Convergence criteria "
            "for a future evaluation can be edited in this run's project.yaml; "
            "structure or sampling policy changes may require a new workflow."
        )
    elif controller_state == "stalled":
        state = "stalled"
        reason = str(controller.get("reason", "workflow made no progress"))
        next_action = (
            f"Inspect {workflow_path}/logs and the latest generation logs. After fixing the issue, preview the restart scope with "
            f"neptrain workflow restart {workflow_path} --generation "
            f"{progress.generation or progress.completed_generations or 1} "
            "--from <failed-stage> --dry-run."
        )
    elif progress.state == "rejected" or controller_state == "rejected":
        state = "rejected"
        reason = str(controller.get("reason", progress.reason))
        next_action = f"neptrain workflow resume {workflow_path}"
    elif active:
        state = (
            controller_state
            if controller_state in {"degraded", "waiting"}
            else "running"
        )
        reason = str(
            controller.get("last_transport_error")
            or controller.get("reason")
            or "persistent controller is active"
        )
        next_action = f"neptrain workflow status {workflow_path}"
    elif controller_state == "failed":
        state = "failed"
        reason = str(controller.get("reason", "controller failed"))
        next_action = f"neptrain workflow resume {workflow_path}"
    elif controller_state == "stopped":
        state = "paused"
        reason = str(controller.get("reason", "controller is stopped"))
        next_action = f"neptrain workflow resume {workflow_path}"
    elif controller_state in {"running", "launching", "degraded", "waiting"}:
        state = "paused"
        reason = "controller process is not running; remote work is preserved"
        next_action = f"neptrain workflow resume {workflow_path}"
    elif progress.state == "complete":
        state = "complete"
        reason = progress.reason
    elif progress.state == "incomplete" and (
        history or current or (ledger and any(r.get("stages") for r in ledger["generations"].values()))
    ):
        state = "paused"
        reason = "controller stopped between stages; committed results are retained"
        next_action = f"neptrain workflow resume {workflow_path}"
    else:
        state = "prepared"
        reason = "workflow is prepared and controller has not started"
        next_action = f"neptrain workflow run {workflow_path}"

    if config_error and not active and state != "complete":
        next_action = f"Resolve the configuration error in {project} before continuing."
    notification_summary = None
    settings = config.get("notifications", {}).get("feishu", {})
    if settings or workspace.notification_state.is_file():
        from .notifications import notification_summary as summarize_notifications
        notification_summary = summarize_notifications(settings, workspace)

    return WorkflowStatus(
        workflow_id=preparation.workflow_id,
        convergence_configured=bool(config.get("workflow", {}).get("convergence")) if config else None,
        integrity_check="sha256" if verify else "metadata",
        config_error=config_error,
        project_path=str(preparation.output_dir),
        state=state,
        completed_generations=progress.completed_generations,
        total_generations=len(preparation.plans),
        generation=int(current["generation"]) if current else progress.generation,
        stage=str(current["stage"]) if current else progress.stage,
        reason=reason,
        next_action=next_action,
        generations=generations,
        jobs=tuple(jobs),
        notifications=notification_summary,
        updated_at=(
            str(controller.get("heartbeat_at") or controller.get("started_at"))
            if controller.get("heartbeat_at") or controller.get("started_at")
            else None
        ),
        sampling_routes=_sampling_progress(
            config,
            controller,
            generations,
            base_dir=workspace.root,
        ),
        precision_basis="acquisition",
        convergence_policy=dict(config.get("workflow", {}).get("convergence", {})),
        convergence_revision=int(manifest.get("convergence_revision", 0)),
        training_progress=_training_progress(controller, config),
        pending_config_changes=pending_config_changes,
    )


def _repair_damaged_workflow(preparation: WorkflowPreparation) -> tuple[str, ...]:
    """Restore hash-identical committed files and rebuild derived projections."""

    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    ledger = _read_workflow_ledger(preparation)
    if ledger is None:
        return ()

    candidates: dict[str, list[Path]] = {}

    def add_candidate(path: Path, expected: Any) -> None:
        sha256 = str(expected)
        try:
            resolved = path.resolve()
            resolved.relative_to(workspace.root)
        except (OSError, ValueError):
            return
        if resolved.is_file():
            candidates.setdefault(sha256, []).append(resolved)

    for result_path in workspace.tasks_dir.glob("*/result.json"):
        try:
            result = _read_json(result_path, role="stage result")
        except WorkflowError:
            continue
        artifacts = result.get("artifacts", {})
        if not isinstance(artifacts, Mapping):
            continue
        for record in artifacts.values():
            if not isinstance(record, Mapping):
                continue
            relative = Path(str(record.get("path", "")))
            if relative.is_absolute() or ".." in relative.parts:
                continue
            add_candidate(result_path.parent / relative, record.get("sha256"))

    accepted_root = workspace.results_dir / "accepted"
    for publication_path in accepted_root.glob("*/publication.json"):
        try:
            publication = _read_json(
                publication_path,
                role="accepted publication",
            )
        except WorkflowError:
            continue
        files = publication.get("files", {})
        if not isinstance(files, Mapping):
            continue
        for record in files.values():
            if not isinstance(record, Mapping):
                continue
            relative = Path(str(record.get("path", "")))
            if relative.is_absolute() or ".." in relative.parts:
                continue
            add_candidate(
                publication_path.parent / relative,
                record.get("sha256"),
            )

    repaired = []
    damaged_root = (
        workspace.internal_dir
        / "damaged"
        / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    )
    generations = ledger.get("generations", {})
    for generation in generations.values():
        if not isinstance(generation, Mapping):
            continue
        stages = generation.get("stages", {})
        if not isinstance(stages, Mapping):
            continue
        for stage in stages.values():
            if not isinstance(stage, Mapping):
                continue
            artifacts = stage.get("artifacts", {})
            if not isinstance(artifacts, Mapping):
                continue
            for record in artifacts.values():
                if not isinstance(record, Mapping):
                    continue
                destination = Path(str(record.get("path", "")))
                expected = str(record.get("sha256", ""))
                try:
                    destination.parent.resolve().relative_to(workspace.root)
                    relative_destination = destination.absolute().relative_to(
                        workspace.root
                    )
                except (OSError, ValueError):
                    continue
                if destination.is_file() and file_sha256(destination) == expected:
                    continue
                source = next(
                    (
                        item
                        for item in candidates.get(expected, [])
                        if item.is_file() and file_sha256(item) == expected
                    ),
                    None,
                )
                if source is None:
                    continue
                if destination.exists() or destination.is_symlink():
                    quarantine = damaged_root / relative_destination
                    quarantine.parent.mkdir(parents=True, exist_ok=True)
                    destination.replace(quarantine)
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".repair")
                shutil.copy2(source, temporary)
                temporary.replace(destination)
                if file_sha256(destination) != expected:
                    raise WorkflowError(
                        f"restored artifact failed its ledger hash: {destination}"
                    )
                repaired.append(str(destination))

    # GenerationController owns the ledger lock and the publication protocol.
    # Calling next_stage on completed generations is an idempotent projection
    # repair; it cannot accept a new scientific result.
    from .controller import PersistentController

    controller = PersistentController(preparation.output_dir)
    for plan in controller.plans:
        record = ledger.get("generations", {}).get(str(plan.generation), {})
        if isinstance(record, Mapping) and record.get("complete"):
            controller.generation_controller.next_stage(plan)
    return tuple(repaired)


def _release_paused_scenarios(controller, requested):
    from .sampling_route import load_sampling_routes
    from .scenario_diagnosis import health_policy_hash

    if controller.state.get("current"):
        raise WorkflowError("Release scenarios only at a stopped boundary without an active job")
    ledger = controller._ledger().get("generations", {})
    updates = [r["stages"]["update"]["metrics"] for _, r in sorted(
        ledger.items(), key=lambda pair: int(pair[0])) if "update" in r.get("stages", {})]
    paused = updates[-1].get("paused_scenarios", {}) if updates else {}
    unknown = set(requested) - paused.keys()
    if unknown:
        raise WorkflowError("Unknown paused scenario: " + ", ".join(sorted(unknown)))
    routes = {route.route_id: route for route in load_sampling_routes(
        controller.config["sampling"], base_dir=controller.workspace.root)}
    health = health_policy_hash(controller.config)
    releases = controller.state.setdefault("diagnosis_releases", {})
    for sid, item in paused.items():
        route = routes.get(item["route"])
        if (sid in requested or item["baseline"]["health_hash"] != health
                or route is None or item.get("maturity_fingerprint") != route.maturity_fingerprint):
            releases[sid] = item["paused_generation"]
    return any(releases.get(sid, -1) >= item["paused_generation"] for sid, item in paused.items())


@_serialize_controller_action
def resume_workflow(
    output_dir: str | Path,
    *,
    release_scenarios: tuple[str, ...] = (),
    foreground: bool = False,
    poll_interval: float | None = None,
) -> WorkflowResume:
    """Recover one workflow that has already been started."""

    output = Path(output_dir).expanduser().resolve()
    from .controller import (
        PersistentController,
        controller_running,
        start_controller,
    )

    if controller_running(output):
        raise WorkflowError("workflow is already running")
    with stopped_workflow_lock(output) as workspace:
        preparation = _coerce_preparation(output)
        status = workflow_status(output, _controller_active=False)
        if status.state == "complete":
            if release_scenarios:
                raise WorkflowError("The completed workflow has no paused scenario to release")
            return WorkflowResume(
                preparation.workflow_id,
                "complete",
                preparation.manifest,
            )
        if status.state == "prepared":
            raise WorkflowError(
                "workflow has not been started; use "
                f"neptrain workflow run {shlex.quote(str(output))}"
            )
        if status.state == "budget_exhausted":
            raise WorkflowError(
                "workflow exhausted its model-generation budget; use "
                f"neptrain workflow extend {shlex.quote(str(output))} "
                f"{len(preparation.plans) + 1}"
            )
        if status.state == "stalled":
            raise WorkflowError(
                f"workflow is scientifically stalled. {status.next_action}"
            )
        config_changes = _update_config_locked(workspace)
        if status.state == "damaged":
            repair_error = None
            try:
                _repair_damaged_workflow(preparation)
            except Exception as error:
                repair_error = str(error)
            repaired_status = workflow_status(output, _controller_active=False)
            if repaired_status.state == "damaged":
                detail = repaired_status.reason
                if repair_error:
                    detail += f"; repair attempt failed: {repair_error}"
                raise WorkflowError(
                    "workflow has authoritative damage and resume was refused "
                    f"before launching work: {detail}. Restore the missing files "
                    "from backup or create a new workflow"
                )
            status = repaired_status
            if status.state == "complete":
                return WorkflowResume(
                    preparation.workflow_id,
                    "repair",
                    preparation.manifest,
                )
        diagnosing = bool(release_scenarios or status.state == "diagnosis_required")
        controller = PersistentController(output)
        blocked_generation = controller.state.get("activation_diagnosis_generation") if diagnosing else None
        if blocked_generation:
            from .workflow_iteration import WorkflowIterationAdapter
            if release_scenarios:
                raise WorkflowError("This diagnosis concerns model training. Review the paired prediction checks.")
            adapter = WorkflowIterationAdapter(controller.config, base_dir=output, initial_training=None,
                                               active_stage="train", active_generation_kind="acquisition")
            train = controller._ledger()["generations"][str(blocked_generation)]["stages"]["train"]["metrics"]
            if adapter.training_settings_hash() == train["attempted_training_settings_sha256"]:
                return WorkflowResume(preparation.workflow_id, "diagnosis_required", preparation.manifest,
                                      config_changes=config_changes)
            controller.restart_from(generation=blocked_generation, from_stage="train", task_scope="all")
        elif diagnosing and not _release_paused_scenarios(controller, release_scenarios):
            return WorkflowResume(preparation.workflow_id, "diagnosis_required", preparation.manifest,
                                  config_changes=config_changes)
        recovery = controller.state.get("state") in {"running", "launching", "waiting", "degraded"} or (
            "external signal" in str(controller.state.get("reason", ""))
        )
        retained_execution = bool(controller.state.get("preserve_current_on_retry"))
        action = "resume"
        if status.state == "failed":
            controller.retry()
            action = "retry"
        elif status.state == "rejected":
            controller.retry(recover_rejected=True)
            action = "recover_rejected"
        elif status.state == "paused":
            controller.resume_stopped()
            action = "resume"
        controller.state["notification_start"] = {
            "kind": "recovered" if recovery else "resumed",
            "detail": (
                "The controller will recheck retained jobs and results before continuing."
                if retained_execution else
                "Failed tasks will be retried; completed results are retained."
                if action in {"retry", "recover_rejected"} else ""
            ),
        }
        controller._save()
    try:
        controller_result = start_controller(
            output,
            foreground=foreground,
            poll_interval=poll_interval,
        )
    except Exception as error:
        raise WorkflowError(str(error)) from error
    return WorkflowResume(
        preparation.workflow_id,
        action,
        preparation.manifest,
        controller_pid=None if foreground else controller_result,
        controller_exit_code=controller_result if foreground else None,
        config_changes=config_changes,
    )


@_serialize_controller_action
def restart_workflow(
    output_dir: str | Path,
    *,
    generation: int | None = None,
    from_stage: str,
    task_scope: str = "failed",
    dry_run: bool = False,
    force: bool = False,
    foreground: bool = False,
    poll_interval: float | None = None,
) -> WorkflowRestart:
    """Restart the latest unfinished generation from an explicit stage."""

    output = Path(output_dir).expanduser().resolve()
    from .controller import (
        ControllerError,
        PersistentController,
        controller_running,
        start_controller,
    )

    sampling_restart = from_stage == "explore" and task_scope == "all"
    if controller_running(output):
        raise WorkflowError("workflow is running; stop it before choosing a restart stage")
    options = dict(generation=generation, from_stage=from_stage, task_scope=task_scope, force=force)
    with stopped_workflow_lock(output, preview=dry_run) as workspace:
        preparation = _coerce_preparation(output)
        try:
            planner = PersistentController(output, _allow_config_edits=True,
                                           _sampling_restart=sampling_restart, freeze_inputs=False)
            plan, current = planner._plan_restart(**options)
            progress = _workflow_progress(preparation, planner.manifest)
            if progress.state == "damaged":
                raise WorkflowError(f"Restart requires valid workflow artifacts: {progress.reason}. Use workflow resume to repair.")

            def reopen(manifest):
                nonlocal plan
                # Construct new attempts from the validated revision. Publish that revision only after rollback succeeds.
                controller = PersistentController(output, _reviewed_manifest=manifest)
                plan = controller._apply_restart(plan, current)
                controller.state["notification_start"] = {
                    "kind": "restarted", "generation": plan.generation, "stage": from_stage,
                    "detail": f"Restarting from G{plan.generation} / {from_stage}; task scope: {task_scope}. Completed earlier stages are retained.",
                }
                controller._save()

            with nullcontext() if dry_run else _restart_checkpoint(workspace, plan):
                changes = _update_config_locked(workspace, sampling_restart=sampling_restart,
                                                preview=dry_run, before_commit=None if dry_run else reopen)
        except ControllerError as error:
            raise WorkflowError(str(error)) from error

    controller_result = None
    action = "restart_preview" if dry_run else "restart"
    if not dry_run:
        try:
            controller_result = start_controller(output, foreground=foreground, poll_interval=poll_interval)
        except ControllerError as error:
            raise WorkflowError(str(error)) from error

    return WorkflowRestart(
        workflow_id=preparation.workflow_id,
        action=action,
        manifest=preparation.manifest,
        generation=plan.generation,
        from_stage=plan.from_stage,
        task_scope=plan.task_scope,
        reused_stages=plan.reused_stages,
        restarted_stages=plan.restarted_stages,
        preserved_tasks=plan.preserved_tasks,
        retried_tasks=plan.retried_tasks,
        collectable_tasks=plan.collectable_tasks,
        config_changes=changes,
        force=plan.force,
        unconfirmed_jobs=plan.unconfirmed_jobs,
        controller_pid=(
            None if dry_run or foreground else controller_result
        ),
        controller_exit_code=(
            controller_result if not dry_run and foreground else None
        ),
    )


@_serialize_controller_action
def start_workflow(
    output_dir: str | Path,
    *,
    foreground: bool = False,
    poll_interval: float | None = None,
) -> WorkflowResume:
    """Start exactly one prepared workflow and reject recovery states."""

    output = Path(output_dir).expanduser().resolve()
    from .controller import controller_running, start_controller

    if controller_running(output):
        raise WorkflowError("workflow is already running")
    with stopped_workflow_lock(output) as workspace:
        preparation = _coerce_preparation(output)
        status = workflow_status(output, _controller_active=False)
        if status.state != "prepared":
            if status.state == "complete":
                next_action = f"neptrain workflow status {shlex.quote(str(output))}"
            elif status.state == "budget_exhausted":
                next_action = (
                    f"neptrain workflow extend {shlex.quote(str(output))} "
                    f"{len(preparation.plans) + 1}"
                )
            else:
                next_action = f"neptrain workflow resume {shlex.quote(str(output))}"
            raise WorkflowError(
                f"workflow run only starts a prepared workflow; current state is "
                f"{status.state}. Use {next_action}"
            )
        config_changes = _update_config_locked(workspace)
    try:
        controller_result = start_controller(
            output,
            foreground=foreground,
            poll_interval=poll_interval,
        )
    except Exception as error:
        raise WorkflowError(str(error)) from error
    return WorkflowResume(
        preparation.workflow_id,
        "start",
        preparation.manifest,
        controller_pid=None if foreground else controller_result,
        controller_exit_code=controller_result if foreground else None,
        config_changes=config_changes,
    )



def _sampling_health_lines(sampling: Mapping[str, Any]) -> list[str]:
    """Human-readable sampling evidence, shared by status and notifications."""
    health = sampling.get("trajectory_health")
    if not health:
        return []
    unknown = health.get("process_unknown", 0)
    return [
        f"MD runs: {health['process_completed']} completed, {health['process_failed']} interrupted"
        + (f", {unknown} with no process status" if unknown else ""),
        f"Trajectory stability: {health['stable_trajectories']} passed, "
        f"{health['unstable_trajectories']} not established",
        f"Frame filtering: {health['usable_frames']} usable, "
        f"{health['spin_filtered_frames']} spin outliers excluded, "
        f"{health['bad_tail_frames']} in quarantined tails",
    ]


__all__ = [
    "WorkflowError",
    "WorkflowPreparation",
    "WorkflowRestart",
    "WorkflowResume",
    "WorkflowStatus",
    "workflow_status",
    "extend_workflow",
    "prepare_workflow",
    "restart_workflow",
    "resume_workflow",
    "start_workflow",
]
