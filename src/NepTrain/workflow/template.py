"""Zero-ceremony project scaffolding supporting local/Slurm, LAMMPS/GPUMD, VASP/ABACUS/teachers."""

from __future__ import annotations

from importlib.resources import as_file, files
import json
from pathlib import Path
import shlex
import shutil

from NepTrain.config.loader import save_project_config
from NepTrain.config.schema import (
    CURRENT_SCHEMA_VERSION,
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_STRUCTURES_PER_LABEL_JOB,
    DEFAULT_STRUCTURES_PER_MODEL_JOB,
    TEACHER_BACKENDS,
)


def init_project(
    profile: str,
    destination: str | Path,
    *,
    md_backend: str = "lammps",
    ensemble: str = "npt",
    spin: bool = False,
    labeling_backend: str = "vasp",
    force: bool = False,
) -> Path:
    """Scaffold a clean minimal schema-v9 project."""
    if profile not in {"local", "slurm"}:
        raise ValueError("profile must be local or slurm")
    if md_backend not in {"lammps", "gpumd"}:
        raise ValueError("md_backend must be lammps or gpumd")
    if ensemble not in {"npt", "nvt"}:
        raise ValueError("ensemble must be npt or nvt")
    if labeling_backend not in {"vasp", "abacus", *TEACHER_BACKENDS}:
        raise ValueError("labeling_backend must be vasp, abacus, mace, deepmd, or tace")

    root = Path(destination).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    project_file = root / "project.yaml"
    tmpl_filename = "lammps.in" if md_backend == "lammps" else "gpumd.in"
    planned_files = [project_file, root / tmpl_filename]
    if labeling_backend == "vasp":
        planned_files.extend([root / "INCAR", root / "vasp-resources.json"])
    elif labeling_backend == "abacus":
        planned_files.extend([root / "INPUT", root / "abacus-resources.json"])
    if profile == "slurm":
        planned_files.extend([root / "env-gpu.sh", root / "env-cpu.sh"])
    existing = [p.name for p in planned_files if p.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Project files already exist in {root}: {', '.join(existing)}; pass --force to overwrite."
        )
    conditions: dict = {"temperature_path": [300]}
    if ensemble == "npt":
        conditions["pressure_gpa"] = 0.0

    if labeling_backend in TEACHER_BACKENDS:
        labeling_cfg: dict = {
            "backend": labeling_backend,
            "model_path": f"./{labeling_backend}-model.pt",
            "structures_per_job": DEFAULT_STRUCTURES_PER_MODEL_JOB,
            "max_concurrent": 4,
            "device": "cuda",
        }
    elif labeling_backend == "vasp":
        labeling_cfg = {
            "backend": "vasp",
            "input_path": "./INCAR",
            "resource_path": "/REPLACE/WITH/potpaw_PBE",
            "potcar_manifest_path": "./vasp-resources.json",
            "kpoint_mode": "auto",
            "structures_per_job": DEFAULT_STRUCTURES_PER_LABEL_JOB,
            "max_concurrent": DEFAULT_MAX_CONCURRENT,
        }
    else:
        labeling_cfg = {
            "backend": "abacus",
            "input_path": "./INPUT",
            "resource_path": "/REPLACE/WITH/abacus_resources",
            "resource_manifest_path": "./abacus-resources.json",
            "kpoint_mode": "auto",
            "structures_per_job": DEFAULT_STRUCTURES_PER_LABEL_JOB,
            "max_concurrent": DEFAULT_MAX_CONCURRENT,
        }

    cfg: dict = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "training": {
            "backend": "torchnep",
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
            "id": root.name or "workflow",
            "max_model_generations": 12,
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

    save_project_config(cfg, project_file)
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
    # Copy MD template safely via importlib.resources.as_file (works inside zip wheels too).
    if md_backend == "lammps":
        tname = f"{'spin-' if spin else ''}{ensemble}.in"
        res = files("NepTrain.backends.md").joinpath(f"templates/{tname}")
        with as_file(res) as src_path:
            shutil.copy2(src_path, root / tmpl_filename)
    else:
        dump_fields = "force spin" if spin else "force"
        (root / tmpl_filename).write_text(
            "potential {{ model_file }}\n"
            "velocity {{ temperature }}\n"
            "time_step 1.0\n"
            + (
                "ensemble npt_scr {{ temperature }} {{ temperature }} 100 {{ pressure }} {{ pressure }} {{ pressure }} 0 0 0 1000\n"
                if ensemble == "npt"
                else "ensemble nvt_nhc {{ temperature }} {{ temperature }} 100\n"
            )
            + f"dump_xyz {{{{ dump_interval }}}} dump.xyz {dump_fields}\n"
            "run {{ steps }}\n",
            encoding="utf-8",
        )

    if labeling_backend == "vasp":
        res = files("NepTrain.backends.labeling.vasp").joinpath(
            "INCAR.deltaspin" if spin else "INCAR"
        )
        with as_file(res) as src_path:
            shutil.copy2(src_path, root / "INCAR")
        manifest = root / "vasp-resources.json"
        if not manifest.exists() or force:
            manifest.write_text(
                json.dumps(
                    {
                        "protocol": "neptrain.vasp-resources.v1",
                        "family": "PAW_PBE",
                        "release": "REPLACE_OR_RUN_neptrain_resources_pin",
                        "elements": {},
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
    elif labeling_backend == "abacus":
        res = files("NepTrain.backends.labeling.abacus").joinpath("INPUT")
        with as_file(res) as src_path:
            shutil.copy2(src_path, root / "INPUT")
        manifest = root / "abacus-resources.json"
        if not manifest.exists() or force:
            manifest.write_text(
                json.dumps(
                    {
                        "protocol": "neptrain.abacus-resources.v1",
                        "release": "REPLACE_OR_RUN_neptrain_resources_pin",
                        "elements": {},
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

    if profile == "slurm":
        for name in ("env-gpu.sh", "env-cpu.sh"):
            script = root / name
            if not script.exists() or force:
                script.write_text(
                    "#!/bin/bash\n# Load modules and activate your NepTrain environment here.\n",
                    encoding="utf-8",
                )
                script.chmod(0o755)

    return project_file
