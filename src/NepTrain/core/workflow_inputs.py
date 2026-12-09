"""Resolve, validate and fingerprint inputs shared by preparation and config review."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING

from .content_addressing import canonical_sha256, file_sha256
from .scientific_data import optional_dataset_issue
from .workflow_workspace import WorkflowError, read_workflow_json

if TYPE_CHECKING:
    from ase import Atoms
    from .iteration import GenerationPlan


def dependency_record(role: str, path: Path) -> dict[str, Any]:
    """Fingerprint a file or directory using the existing manifest representation."""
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


def read_workflow_frames(path: Path, *, allow_empty: bool = False) -> list[Atoms]:
    """Load structure frames or raise the workflow stage's input error."""
    from .iteration import WorkflowIterationError
    from .structures import StructureReadError, read_structures

    try:
        return read_structures(path, allow_empty=allow_empty)
    except StructureReadError as error:
        raise WorkflowIterationError(str(error)) from error


def resolve_optional_input(value: str | Path | None, base_dir: Path) -> Path | None:
    """Resolve an explicit stage input relative to the project directory."""
    if value in {None, "", "auto"}:
        return None
    return (base_dir / Path(value).expanduser()).resolve()


def _absolute_path(value: Any, base_dir: Path) -> str | None:
    if value in {None, ""}:
        return None
    path = Path(value).expanduser()
    return str((base_dir / path).resolve() if not path.is_absolute() else path.resolve())


def resolve_config_paths(
    config: Mapping[str, Any], base_dir: Path, accepted: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve the data, backend and launcher paths in a portable project.

    Parameters
    ----------
    config : mapping
        Validated project settings as loaded from YAML.
    base_dir : Path
        Directory against which relative paths are interpreted.
    accepted : mapping of str to str, optional
        Absolute source paths mapped to frozen workflow inputs. During
        execution the initial dataset also participates in this mapping.

    Returns
    -------
    dict
        An independent configuration with the selected paths resolved.
    """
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


def generation_plans(
    settings: Mapping[str, Any], sampling: Mapping[str, Any]
) -> tuple[GenerationPlan, ...]:
    """Build sampling plans and, when convergence is enabled, a final training reserve."""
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


def validate_labeled_dataset(
    path: Path,
    *,
    role: str,
    expect_spin: bool,
) -> None:
    """Validate frames and verify their spin-label contract against the project."""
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


def load_sampling_frames(config: Mapping[str, Any]) -> list[Any]:
    """Read route structures in stable file order for DFT resource validation."""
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


def optional_labeled_dataset_issue(
    path: Path | None, *, role: str, expect_spin: bool
) -> str | None:
    """Explain why optional labels should be skipped without blocking preparation."""
    issue = optional_dataset_issue(path, role=role)
    if issue:
        return issue
    try:
        validate_labeled_dataset(
            path, role=role, expect_spin=expect_spin
        )
    except Exception as error:
        return (
            f"{role} skipped: unreadable data or invalid labels; path: {path}; "
            f"{type(error).__name__}: {error}. The workflow can continue."
        )
    return None


def workflow_dependencies(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Fingerprint scientific inputs and launch scripts from a resolved project."""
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
    return [dependency_record(role, path) for role, path in paths]


def additional_generation_plans(
    manifest: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[GenerationPlan, ...]:
    """Return new plans after verifying the committed prefix, including any reserve."""
    plans = generation_plans(config["workflow"], config["sampling"])
    existing = manifest["plans"]
    for plan, record in zip(plans, existing):
        value = read_workflow_json(Path(record["path"]), role="generation plan")
        if canonical_sha256(plan.to_dict()) != canonical_sha256(value):
            raise WorkflowError("workflow extension changed an existing generation plan")
    return plans[len(existing):]
