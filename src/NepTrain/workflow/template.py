"""Zero-ceremony project scaffolding supporting local/Slurm, LAMMPS/GPUMD, VASP/ABACUS/teachers."""

from __future__ import annotations

import json
import re
from importlib.resources import as_file, files
from pathlib import Path

from ruamel.yaml.comments import CommentedMap

from NepTrain import NepTrainError
from NepTrain.backends.md.template import check_custom_ensemble, is_starter_template, starter_template
from NepTrain.runtime.persistence import atomic_copy_file, atomic_write_text
from NepTrain.backends.registry import registry
from NepTrain.config.loader import load_project_config, load_yaml_mapping, save_project_config
from .workspace import WorkflowWorkspace
from .material import create_starter_nep, declared_elements, starter_nep
from NepTrain.config.schema import (
    ProjectConfig,
    CURRENT_SCHEMA_VERSION,
    DEFAULT_PROCESS_LABEL_CONCURRENCY,
    DEFAULT_STRUCTURES_PER_LABEL_JOB,
    DEFAULT_STRUCTURES_PER_MODEL_JOB,
    TEACHER_BACKENDS,
)


def _workflow_id(directory):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", directory.name).lstrip("-._") or "workflow"


def _save_starter_project(cfg, path):
    ProjectConfig.from_mapping(cfg)
    labeling = cfg["labeling"]
    backend = labeling.get("backend")
    if backend in {"vasp", "abacus"} and not labeling.get("resources"):
        labeling = CommentedMap(labeling)
        labeling.pop("resources", None)
        example = (
            "resources:\n  Fe: Fe_pv/POTCAR"
            if backend == "vasp" else
            "resources:\n  Fe:\n    pseudopotential: Fe.upf\n    orbital: Fe.orb  # LCAO or constrained spin (including PW)"
        )
        # Keep the optional block visible and inactive for automatic discovery.
        labeling.yaml_set_comment_before_after_key(
            "resource_path", before="Unique matches are automatic. For multiple matches, use paths relative to resource_path:\n" + example,
            indent=2,
        )
        cfg["labeling"] = labeling
    if "REPLACE" in str(labeling.get("resource_path", "")):
        if not isinstance(labeling, CommentedMap):
            labeling = CommentedMap(labeling)
        labeling.yaml_add_eol_comment("REQUIRED: set your DFT resource directory.", "resource_path")
        cfg["labeling"] = labeling
    for name, target in cfg.get("execution", {}).get("targets", {}).items():
        if "REPLACE" in str(target.get("partition", "")):
            target = CommentedMap(target)
            target.yaml_add_eol_comment("REQUIRED: set your Slurm partition.", "partition")
            if target.get("setup_script"):
                target.yaml_add_eol_comment("Load NepTrain and this target's executables here.", "setup_script")
            cfg["execution"]["targets"][name] = target
    save_project_config(cfg, path)


def init_project(
    profile: str,
    destination: str | Path,
    *,
    training_backend: str = "torchnep",
    md_backend: str = "lammps",
    ensemble: str | None = None,
    spin: bool = False,
    labeling_backend: str = "vasp",
    force: bool = False,
    source: str | Path | None = None,
) -> Path:
    """Scaffold a clean minimal schema-v9 project."""
    if profile not in {"local", "slurm"}:
        raise ValueError("profile must be local or slurm")
    if training_backend not in {"torchnep", "gpumd"}:
        raise ValueError("training_backend must be torchnep or gpumd")
    if md_backend not in {"lammps", "gpumd"}:
        raise ValueError("md_backend must be lammps or gpumd")
    requested_ensemble = ensemble
    ensemble = ensemble or "npt"
    if ensemble not in {"npt", "nvt"}:
        raise ValueError("ensemble must be npt or nvt")
    if labeling_backend not in {"vasp", "abacus", *TEACHER_BACKENDS}:
        raise ValueError("labeling_backend must be vasp, abacus, mace, deepmd, or tace")

    root = Path(destination).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    project_file = root / "project.yaml"
    tmpl_filename = "lammps.in" if md_backend == "lammps" else "gpumd.in"
    if project_file.exists() and not force:
        raise NepTrainError(f"{project_file} already exists. Run the project or choose a new directory.")
    if (root / ".neptrain/layout.json").exists():
        raise NepTrainError("choose a new material directory outside the prepared workspace")
    if source is not None:
        return _reuse_project(Path(source).expanduser().resolve(), project_file)
    if spin and not registry.labeling(labeling_backend).supports_spin:
        raise NepTrainError(f"{labeling_backend} does not support spin labels")
    conditions: dict = {"temperature_path": [300]}
    if ensemble == "npt":
        conditions["pressure_gpa"] = 0.0

    if labeling_backend in TEACHER_BACKENDS:
        labeling_cfg: dict = {
            "backend": labeling_backend,
            "model_path": f"./{labeling_backend}-model.pt",
            "structures_per_job": DEFAULT_STRUCTURES_PER_MODEL_JOB,
            "device": "cuda",
        }
    elif labeling_backend == "vasp":
        labeling_cfg = {
            "backend": "vasp",
            "input_path": "./INCAR",
            "resource_path": "/REPLACE/WITH/potpaw_PBE",
            "kpoint_mode": "auto",
            "structures_per_job": DEFAULT_STRUCTURES_PER_LABEL_JOB,
        }
    else:
        labeling_cfg = {
            "backend": "abacus",
            "input_path": "./INPUT",
            "resource_path": "/REPLACE/WITH/abacus_resources",
            "kpoint_mode": "auto",
            "structures_per_job": DEFAULT_STRUCTURES_PER_LABEL_JOB,
        }

    if profile == "local":
        labeling_cfg["max_concurrent"] = 4 if labeling_backend in TEACHER_BACKENDS else DEFAULT_PROCESS_LABEL_CONCURRENCY

    cfg: dict = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "training": {
            "backend": training_backend,
            "initial_path": "./train.xyz",
            "config_path": "./nep.in",
            "device": "cuda",
            "restart": True,
        },
        "md": {
            "backend": md_backend,
            "inference_backend": "auto",
            "spin": spin,
        },
        "sampling": {
            "routes": [
                {
                    "id": "default",
                    "structures": ["./structures"],
                    "template_path": f"./{tmpl_filename}",
                    "conditions": conditions,
                }
            ]
        },
        "labeling": labeling_cfg,
        "workflow": {
            "id": _workflow_id(root),
            "max_model_generations": 1,
            "seed": 20260721,
            "activation_guard": "balanced",
        },
    }
    if profile == "slurm":
        cfg["execution"] = {
            "poll_interval": 10,
            "default_target": "cpu",
            "stage_targets": {
                "training": "gpu",
                "sampling": "gpu" if md_backend == "gpumd" else "cpu",
                "labeling": "gpu" if labeling_backend in TEACHER_BACKENDS else "cpu",
                "analysis": "cpu",
            },
            "targets": {
                "gpu": {
                    "executor": "slurm",
                    "partition": "REPLACE_GPU_PARTITION",
                    "time": "24:00:00",
                    "gpus_per_node": 1,
                    "setup_script": "./env-gpu.sh",
                },
                "cpu": {
                    "executor": "slurm",
                    "partition": "REPLACE_CPU_PARTITION",
                    "time": "08:00:00",
                    "cpus_per_task": 16,
                    "setup_script": "./env-cpu.sh",
                },
            },
        }

    md_path = root / tmpl_filename
    desired = starter_template(md_backend, spin, ensemble)
    previous_text = md_path.read_text() if md_path.is_file() else None
    replace_template = previous_text is None or (force and is_starter_template(previous_text, md_backend))
    if requested_ensemble and previous_text is not None and not replace_template:
        check_custom_ensemble(md_path, previous_text, md_backend, ensemble)

    _save_starter_project(cfg, project_file)
    with project_file.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n# Optional automatic convergence gate (uncomment and tune for your system):\n"
            "# workflow:\n"
            "#   convergence:\n"
            "#     acquisition_max_rmse:\n"
            "#       energy_rmse: 0.01  # eV/atom\n"
            "#       force_rmse: 0.10   # eV/Angstrom\n"
            + ("#       mforce_rmse: 0.05  # eV/mu_B\n" if spin else "")
            + "#     min_selected: 10\n"
            "#     consecutive_generations: 2\n"
        )

    (root / "structures").mkdir(exist_ok=True)
    if replace_template:
        atomic_write_text(md_path, desired)

    if labeling_backend in {"vasp", "abacus"}:
        name = "INCAR" if labeling_backend == "vasp" else "INPUT"
        target = root / name
        if not target.exists():
            template = "INCAR.deltaspin" if spin and name == "INCAR" else name
            with as_file(files(f"NepTrain.backends.labeling.{labeling_backend}").joinpath(template)) as src:
                atomic_copy_file(src, target)

    if profile == "slurm":
        for name in ("env-gpu.sh", "env-cpu.sh"):
            script = root / name
            if not script.exists():
                script.write_text(
                    "#!/bin/bash\n# Load modules and activate your NepTrain environment here.\n",
                    encoding="utf-8",
                )
                script.chmod(0o755)

    create_starter_nep(load_project_config(project_file))
    return project_file


def _reuse_project(source: Path, destination: Path) -> Path:
    if source == destination:
        raise NepTrainError("choose a different directory for the new material")
    raw = load_yaml_mapping(source)
    old = load_project_config(source)
    root = destination.parent

    def reuse_input(original, name):
        path = Path(original)
        local = root / name
        if not local.exists():
            if not path.is_file():
                raise NepTrainError(f"provide {local} (source input missing: {path})")
            atomic_copy_file(path, local)
        return f"./{local.name}"

    training = raw.setdefault("training", {})
    # Validation, response and supplement sets belong to the source material.
    for key in ("response_path", "test_path", "supplement_path"):
        training.pop(key, None)
    training["initial_path"] = "./train.xyz"
    training["config_path"] = "./nep.in"
    old_nep = Path(old.training.config_path)
    if not (root / "nep.in").exists() and old_nep.is_file():
        content = old_nep.read_text()
        if content != starter_nep(declared_elements(content), old.training.backend):
            atomic_copy_file(old_nep, root / "nep.in")

    if raw.get("evaluation"):
        raw["evaluation"].pop("validation_path", None)
    raw.setdefault("workflow", {})["id"] = _workflow_id(root)
    routes = raw["sampling"]["routes"]
    for route, previous in zip(routes, old.sampling.routes):
        # A reused project must never sample the source material by accident.
        if len(routes) == 1:
            structure_dir = Path("structures")
        else:
            structure_dir = Path("structures") / route["id"]
        (root / structure_dir).mkdir(parents=True, exist_ok=True)
        route["structures"] = [f"./{structure_dir}"]
        relative = Path(route["template_path"])
        if relative.is_absolute() or ".." in relative.parts:
            relative = Path("templates") / route["id"] / relative.name
        default_template = Path(f"{old.md.backend}.in")
        if len(routes) == 1 and (root / default_template).is_file():
            relative = default_template
        local = root / relative
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            atomic_copy_file(previous.template_path, local)
        route["template_path"] = f"./{relative}"

    lb = raw.setdefault("labeling", {})
    if old.labeling.input_path:
        lb["input_path"] = reuse_input(old.labeling.input_path, "INCAR" if old.labeling.backend == "vasp" else "INPUT")
    if old.labeling.resource_path:
        lb["resource_path"] = old.labeling.resource_path
    if old.labeling.model_path:
        lb["model_path"] = f"./{Path(old.labeling.model_path).name}"
    previous_labeling = old.labeling
    saved = WorkflowWorkspace.last_output_for(source, old.workflow.id)
    if saved and (saved / "project.yaml").is_file():
        snapshot = load_project_config(saved / "project.yaml")
        if snapshot.labeling.backend == old.labeling.backend:
            previous_labeling = snapshot.labeling
    for key in ("potcar_manifest_path", "resource_manifest_path"):
        explicit = lb.pop(key, None)
        manifest_path = getattr(old.labeling if explicit else previous_labeling, key)
        if manifest_path:
            manifest = json.loads(Path(manifest_path).read_text())
            for symbol, record in manifest["elements"].items():
                choice = (record["path"] if old.labeling.backend == "vasp" else
                          {kind: data["path"] for kind, data in record.items() if data})
                lb.setdefault("resources", {}).setdefault(symbol, choice)
    for name, settings in raw.get("execution", {}).get("targets", {}).items():
        previous = old.execution.targets[name]
        setup = previous.setup_script
        if setup and setup != "auto":
            script = Path(setup)
            if script.is_file() and script.is_relative_to(source.parent):
                relative = script.relative_to(source.parent)
                local = root / relative
                if not local.exists():
                    atomic_copy_file(script, local)
                settings["setup_script"] = f"./{relative}"
            else:
                settings["setup_script"] = setup
        for key in ("labeling_resource_path", "work_root"):
            if settings.get(key):
                settings[key] = getattr(previous, key)
    _save_starter_project(raw, destination)
    create_starter_nep(load_project_config(destination))
    return destination
