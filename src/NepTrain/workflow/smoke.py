"""Deterministic end-to-end smoke test exercising the real Layout v5 workflow engine."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np

from NepTrain.config.loader import save_project_config
from NepTrain.scientific.xyz import write_extxyz
from .lifecycle import start_workflow
from .stages.runtime_adapters import ToyRuntime
from .status import inspect_workflow_status


def run_workflow_smoke(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run a complete multi-generation active-learning workflow using ToyRuntime."""
    base = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else Path(tempfile.mkdtemp(prefix="neptrain-smoke-"))
    )
    base.mkdir(parents=True, exist_ok=True)
    seed_dir = base / "seed"
    seed_dir.mkdir(exist_ok=True)

    # Create deterministic Al FCC seed structures & initial labeled dataset.
    rng = np.random.default_rng(2026)
    base_atoms = bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))
    init_frames = []
    for _ in range(6):
        f = base_atoms.copy()
        f.positions = f.positions + rng.normal(0.0, 0.03, size=f.positions.shape)
        e, forces, virial = ToyRuntime._true_energy_and_forces(f)
        f.calc = SinglePointCalculator(f, energy=e, forces=forces)
        f.info["virial"] = virial
        init_frames.append(f)

    train_xyz = seed_dir / "train.xyz"
    write_extxyz(train_xyz, init_frames)

    struct_dir = seed_dir / "structures"
    struct_dir.mkdir(exist_ok=True)
    write_extxyz(struct_dir / "al_fcc.xyz", [base_atoms])

    nep_in = seed_dir / "nep.in"
    nep_in.write_text("type 1 Al\nversion 4\ngeneration 10\n", encoding="utf-8")

    tmpl_in = seed_dir / "md.in"
    tmpl_in.write_text("# toy md template\n", encoding="utf-8")

    project_yaml = seed_dir / "project.yaml"
    save_project_config(
        {
            "schema_version": 9,
            "training": {
                "backend": "toy",
                "initial_path": "./train.xyz",
                "config_path": "./nep.in",
                "device": "cpu",
            },
            "md": {"backend": "toy", "spin": False},
            "sampling": {
                "routes": [
                    {
                        "id": "al-npt",
                        "structures": ["./structures/al_fcc.xyz"],
                        "template_path": "./md.in",
                        "conditions": {"temperature_path": [300.0], "pressure_gpa": 0.0},
                        "progression": {
                            "steps": {
                                "smoke_passed": 10,
                                "short_stable": 20,
                                "long_stable": 40,
                                "production_ready": 80,
                            },
                            "replicas": {
                                "smoke_passed": 1,
                                "short_stable": 1,
                                "long_stable": 1,
                                "production_ready": 1,
                            },
                        },
                    }
                ],
                "selection": {"max_selected": 4, "novelty": 0.0},
            },
            "labeling": {"backend": "toy", "structures_per_job": 2},
            "workflow": {
                "id": "smoke-workflow",
                "max_model_generations": 6,
                "seed": 20260727,
                "activation_guard": "balanced",
                "convergence": {
                    "acquisition_max_rmse": {"energy_rmse": 0.05, "force_rmse": 0.1},
                    "min_selected": 1,
                    "consecutive_generations": 1,
                },
            },
        },
        project_yaml,
    )

    wf_dir = base / "workflow"
    res = start_workflow(
        project_yaml,
        output_dir=wf_dir,
        foreground=True,
        runtime=ToyRuntime(),
    )
    status = inspect_workflow_status(wf_dir)
    return {
        "ok": res.run_state == "completed",
        "workflow_dir": str(wf_dir),
        "result": res.to_dict(),
        "status": status.to_dict(),
    }
