"""Boundary-penetrating regression tests covering all 23 findings from the v5 expert review.

Every test exercises the real backend/parser/state-machine boundaries rather than
hiding behind ToyRuntime or superficial mocks.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.backends.labeling.abacus.resources import (
    validate_abacus_manifest_elements,
    validate_abacus_resources,
)
from NepTrain.backends.labeling.interface import LabelRequest, label
from NepTrain.backends.labeling.vasp.resources import (
    validate_vasp_manifest_elements,
    validate_vasp_resources,
)
from NepTrain.backends.md.gpumd_io import RunInput
from NepTrain.backends.md.lammps import LammpsRunResult
from NepTrain.backends.md.run import MdRequest, run_md
from NepTrain.backends.training.runner import TrainingRequest, TrainingResult, train
from NepTrain.cli.resources import pin_abacus_resources, pin_vasp_resources
from NepTrain.config.loader import load_project_config, save_project_config
from NepTrain.config.schema import ConfigError, ConvergenceConfig, FeishuConfig, ProjectConfig
from NepTrain.manual.runner import (
    ManualTaskError,
    inspect_manual_operation,
    run_manual_label,
    run_manual_md,
    run_manual_train,
)
from NepTrain.runtime.bundle import build_task_bundle, load_task_result, write_execution_state, write_task_result
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.runtime.protocol import ExecutionError, TaskHandle, TaskStatus
from NepTrain.scientific.composition import reduced_composition
from NepTrain.scientific.select import select_structures
from NepTrain.scientific.spin import write_spin_extxyz
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.acquisition import assess_new_labels
from NepTrain.workflow.controller import WorkflowController, WorkflowError
from NepTrain.workflow.daemon import read_controller_pid
from NepTrain.workflow.lifecycle import (
    accept_workflow_candidate,
    extend_workflow,
    prepare_workflow,
    restart_workflow,
    resume_workflow,
    start_workflow,
)
from NepTrain.workflow.notifications import WorkflowNotifier
from NepTrain.workflow.scenario import (
    ScenarioProgress,
    plan_generation_attempts,
    update_scenario_progress,
)
from NepTrain.workflow.stage_worker import run_stage_worker
from NepTrain.workflow.stages import StageContext
from NepTrain.workflow.stages.evaluate import run_evaluate_stage
from NepTrain.workflow.stages.explore import run_explore_stage
from NepTrain.workflow.stages.label import run_label_stage
from NepTrain.workflow.stages.runtime_adapters import ProductionRuntime, ToyRuntime
from NepTrain.workflow.stages.select import run_select_stage
from NepTrain.workflow.state import CommittedStage, GenerationRecord, StageName, StageRun, TaskItem
from NepTrain.workflow.status import inspect_workflow_status
from NepTrain.workflow.template import init_project
from NepTrain.workflow.workspace import WorkflowWorkspace


def _labeled_al_frames(count: int = 4, *, seed: int = 42) -> list[Atoms]:
    rng = np.random.default_rng(seed)
    base = bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))
    frames: list[Atoms] = []
    for _ in range(count):
        f = base.copy()
        f.positions = f.positions + rng.normal(0.0, 0.02, size=f.positions.shape)
        e, forces, virial = ToyRuntime._true_energy_and_forces(f)
        f.calc = SinglePointCalculator(f, energy=e, forces=forces)
        f.info["virial"] = virial
        frames.append(f)
    return frames


def _build_minimal_project(
    seed_dir: Path,
    *,
    md_backend: str = "toy",
    train_backend: str = "toy",
    label_backend: str = "toy",
    restart: bool = False,
    kspacing: float | None = None,
    max_gens: int = 4,
    temperature_path: list[float] | None = None,
    production_temperatures: list[float] | None = None,
    activation_guard: Any = "balanced",
    excluded_compositions: list[str] | None = None,
) -> Path:
    seed_dir.mkdir(parents=True, exist_ok=True)
    train_xyz = seed_dir / "train.xyz"
    write_extxyz(train_xyz, _labeled_al_frames(6))
    struct_dir = seed_dir / "structures"
    struct_dir.mkdir(exist_ok=True)
    write_extxyz(struct_dir / "al.xyz", [bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))])
    (seed_dir / "nep.in").write_text("type 1 Al\nversion 4\ngeneration 10\n", encoding="utf-8")
    (seed_dir / "md.in").write_text("# template\n", encoding="utf-8")

    labeling: dict[str, Any] = {"backend": label_backend, "structures_per_job": 2}
    if label_backend == "vasp":
        (seed_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")
        pot_root = seed_dir / "potpaw"
        (pot_root / "Al").mkdir(parents=True, exist_ok=True)
        (pot_root / "Al" / "POTCAR").write_text(
            "PAW_PBE Al 04Jan2001\nTITEL = PAW_PBE Al 04Jan2001\nVRHFIN =Al: s2p1\n",
            encoding="utf-8",
        )
        manifest = seed_dir / "vasp-resources.json"
        pin_vasp_resources(pot_root, output_path=manifest, elements=["Al"])
        labeling.update(
            {
                "input_path": "./INCAR",
                "resource_path": str(pot_root),
                "potcar_manifest_path": "./vasp-resources.json",
                "kpoint_mode": "kspacing",
                "kspacing": float(kspacing if kspacing is not None else 0.2),
            }
        )

    cond: dict[str, Any] = {
        "temperature_path": list(temperature_path or [300.0]),
        "pressure_gpa": 0.0,
    }
    if production_temperatures is not None:
        cond["production_temperatures"] = list(production_temperatures)

    raw = {
        "schema_version": 9,
        "training": {
            "backend": train_backend,
            "initial_path": "./train.xyz",
            "config_path": "./nep.in",
            "device": "cpu",
            "restart": restart,
        },
        "md": {"backend": md_backend, "spin": False},
        "sampling": {
            "routes": [
                {
                    "id": "al-route",
                    "structures": ["./structures/al.xyz"],
                    "template_path": "./md.in",
                    "conditions": cond,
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
            "selection": {"max_selected": 2, "novelty": 0.0},
            "excluded_compositions": list(excluded_compositions or []),
        },
        "labeling": labeling,
        "workflow": {
            "id": "test-wf",
            "max_model_generations": max_gens,
            "seed": 20260727,
            "activation_guard": activation_guard,
            "convergence": {
                "acquisition_max_rmse": {"energy_rmse": 0.05, "force_rmse": 0.1},
                "min_selected": 1,
                "consecutive_generations": 1,
            },
        },
    }
    project_yaml = seed_dir / "project.yaml"
    save_project_config(raw, project_yaml)
    return project_yaml


# ---------------------------------------------------------------------------
# [P0] Backend dispatch across manual, ProductionRuntime, stage_worker + VASP/ABACUS imports
# ---------------------------------------------------------------------------


def test_loss_axis_keeps_epochs_with_missing_optional_metrics(tmp_path):
    from NepTrain.scientific.reporting import _read_loss, _training_figure

    loss = tmp_path / "loss.out"
    loss.write_text(
        "# epoch loss rmse_e(eV/atom) rmse_f(eV/A) response_loss rmse_e_test(eV/atom)\n"
        "1 2 0.3 0.4 nan 0.5\n2 1 0.2 inf nan 0.4\n3 0.5 0.1 0.2 0.01 0.3\n"
        "nan 1 1 1 1 1\n"
    )
    rows, columns = _read_loss(loss, "torchnep")
    figure, _ = _training_figure(rows, "torchnep", columns)
    axis = figure.axes[0]
    lines = {line.get_label(): line for line in axis.lines}
    assert axis.get_xlim() == (1, 3)
    np.testing.assert_array_equal(lines["total_loss"].get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(lines["force_train"].get_ydata(), [0.4, np.nan, 0.2])
    np.testing.assert_allclose(lines["energy_test"].get_ydata(), [0.5, 0.4, 0.3])


def test_p0_backend_dispatch_train_md_label_all_three_entrypoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exercise manual CLI, ProductionRuntime, and stage_worker through real backend interfaces."""
    frames = _labeled_al_frames(3)
    train_xyz = tmp_path / "train.xyz"
    write_extxyz(train_xyz, frames)
    struct_xyz = tmp_path / "struct.xyz"
    write_extxyz(struct_xyz, [frames[0]])
    nep_in = tmp_path / "nep.in"
    nep_in.write_text("type 1 Al\nversion 4\ngeneration 5\n", encoding="utf-8")
    lmp_in = tmp_path / "lammps.in"
    lmp_in.write_text(
        "units metal\nfix 1 all npt temp {{ temperature }} {{ temperature }} 0.1 iso {{ pressure }} {{ pressure }} 1.0\nrun {{ steps }}\n",
        encoding="utf-8",
    )

    # 1) TRAIN boundary: stub ONLY leaf _train_gpumd + _validate_adapter_model so real
    #    train(TrainingRequest, "gpumd"), _validate_training_data, TrainingResult, and reports execute!
    train_calls: list[TrainingRequest] = []

    def fake_train_gpumd(req: TrainingRequest, elements: tuple[str, ...], *, spin: bool) -> TrainingResult:
        train_calls.append(req)
        req.output_dir.mkdir(parents=True, exist_ok=True)
        model = req.output_dir / "nep.txt"
        model.write_text("nep4 1 Al\n", encoding="utf-8")
        ckpt = req.output_dir / "checkpoint.pt"
        ckpt.write_text("ckpt-bytes", encoding="utf-8")
        loss = req.output_dir / "loss.out"
        loss.write_text("100 0.2\n200 0.1\n")
        energy = req.output_dir / "energy_train.out"
        energy.write_text("1.1 1.0\n2.0 2.1\n")
        return TrainingResult(
            backend="gpumd",
            best_model=model,
            final_model=model,
            checkpoint=ckpt,
            outputs={"loss.out": loss, "energy_train.out": energy},
        )

    monkeypatch.setattr("NepTrain.backends.training.runner._train_gpumd", fake_train_gpumd)
    monkeypatch.setattr(
        "NepTrain.backends.training.runner._validate_adapter_model",
        lambda model_path, *, expects_spin: None,
    )

    # 1a. Manual CLI train
    m_train = run_manual_train(
        train_xyz,
        config_file=nep_in,
        output_path=tmp_path / "manual_train" / "nep.txt",
        backend="gpumd",
        workdir=tmp_path / "manual_train" / "work",
    )
    assert m_train.state == "completed"
    assert m_train.output_path is not None and Path(m_train.output_path).is_file()

    # 1b. ProductionRuntime train
    proj_yaml = _build_minimal_project(
        tmp_path / "seed_prod", md_backend="lammps", train_backend="gpumd", label_backend="toy"
    )
    cfg = load_project_config(proj_yaml)
    rt = ProductionRuntime()
    p_model, p_ckpt, _ = rt.train(
        config=cfg,
        train_file=train_xyz,
        work_dir=tmp_path / "prod_train",
        output_model=tmp_path / "prod_train" / "out_nep.txt",
        parent_checkpoint=None,
        generation=1,
    )
    assert p_model.is_file() and p_ckpt is not None and p_ckpt.is_file()

    plots = p_model.parent / "plots"
    assert json.loads((plots / "training-report.json").read_text())["first_step"] == 100
    assert (plots / "training-parity-train.png").is_file()

    # 1c. stage_worker train
    train_bundle = build_task_bundle(
        tmp_path / "bundles",
        kind="stage_train",
        payload={"backend": "gpumd", "device": "cpu", "seed": 7},
        input_files={"train.xyz": train_xyz, "nep.in": nep_in},
    )
    assert run_stage_worker(train_bundle.bundle_dir) == 0
    assert (train_bundle.bundle_dir / "output" / "nep.txt").is_file()
    _, returned = load_task_result(train_bundle.bundle_dir)
    for name in ("training-convergence.png", "training-report.json",
                 "training-parity-train.png", "training-parity-train-report.json"):
        assert returned[name].read_bytes() == (plots / name).read_bytes()
    assert len(train_calls) == 3

    # 2) MD boundary: stub ONLY leaf run_lammps so real run_md(MdRequest, "lammps") runs!
    md_calls: list[dict[str, Any]] = []

    def fake_run_lammps(**kwargs: Any) -> LammpsRunResult:
        md_calls.append(kwargs)
        out_file = Path(kwargs["output_file"])
        out_dir = Path(kwargs["output_dir"])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_extxyz(out_file, [kwargs["atoms"]])
        return LammpsRunResult(
            trajectory=out_file,
            input_file=out_dir / "lammps.in",
            log_file=out_dir / "log.lammps",
            backend="nep_cpu",
            pair_style="nep",
            completed=True,
            last_step=int(kwargs["variables"]["steps"]),
        )

    monkeypatch.setattr("NepTrain.backends.md.run.run_lammps", fake_run_lammps)

    # 2a. Manual CLI md
    m_md = run_manual_md(
        struct_xyz,
        model_file=p_model,
        output_path=tmp_path / "manual_md" / "traj.xyz",
        backend="lammps",
        temperatures=(350.0,),
        pressure_gpa=0.0001,
        steps=20,
        template_path=lmp_in,
        workdir=tmp_path / "manual_md" / "work",
    )
    assert m_md.state == "completed"
    assert m_md.output_path is not None and Path(m_md.output_path).is_file()

    # 2b. ProductionRuntime md
    p_md = rt.run_md_attempt(
        config=cfg,
        atoms=frames[0],
        model_file=p_model,
        work_dir=tmp_path / "prod_md",
        temperature=350.0,
        pressure_gpa=0.0001,
        steps=20,
        seed=11,
        template_path=lmp_in,
    )
    assert p_md["completed"] is True
    assert Path(p_md["trajectory_file"]).is_file()

    # 2c. stage_worker md
    md_bundle = build_task_bundle(
        tmp_path / "bundles",
        kind="stage_explore",
        payload={"backend": "lammps", "temperature": 350.0, "pressure_gpa": 0.0001, "steps": 20, "seed": 12},
        input_files={"structure.xyz": struct_xyz, "nep.txt": p_model, "template.in": lmp_in},
    )
    assert run_stage_worker(md_bundle.bundle_dir) == 0
    assert (md_bundle.bundle_dir / "output" / "trajectory.xyz").is_file()
    assert len(md_calls) == 3

    # 3) LABEL boundary: ZERO stubs for real backend="toy" across all 3 entry points!
    m_lbl = run_manual_label(
        struct_xyz,
        output_path=tmp_path / "manual_lbl" / "labeled.xyz",
        backend="toy",
        workdir=tmp_path / "manual_lbl" / "work",
    )
    assert m_lbl.state == "completed"
    assert m_lbl.output_path is not None and len(read_structures(m_lbl.output_path)) == 1

    p_lbl_path, p_lbl_count = rt.label_batch(
        config=cfg,
        structures_file=struct_xyz,
        work_dir=tmp_path / "prod_lbl",
        output_file=tmp_path / "prod_lbl" / "labeled.xyz",
    )
    assert p_lbl_count == 1 and p_lbl_path.is_file()

    lbl_bundle = build_task_bundle(
        tmp_path / "bundles",
        kind="stage_label",
        payload={"backend": "toy"},
        input_files={"structures.xyz": struct_xyz},
    )
    assert run_stage_worker(lbl_bundle.bundle_dir) == 0
    assert len(read_structures(lbl_bundle.bundle_dir / "output" / "labeled.xyz")) == 1

    # 4) VASP & ABACUS native labeling import regression (must NOT import deleted NepTrain.backends.dft)
    seen_dft: list[str] = []

    def fake_run_vasp(ns: Any) -> list[Atoms]:
        seen_dft.append("vasp")
        write_extxyz(Path(ns.out_file_path), [frames[0]])
        return [frames[0]]

    def fake_run_abacus(ns: Any) -> list[Atoms]:
        seen_dft.append("abacus")
        write_extxyz(Path(ns.out_file_path), [frames[0]])
        return [frames[0]]

    monkeypatch.setattr("NepTrain.backends.labeling.vasp.run.run_vasp", fake_run_vasp)
    monkeypatch.setattr("NepTrain.backends.labeling.abacus.run.run_abacus", fake_run_abacus)

    ab_root = tmp_path / "ab_res_p0"
    ab_root.mkdir()
    (ab_root / "Al_ONCV_PBE-1.0.upf").write_text('<PP_HEADER element="Al"/>\n', encoding="utf-8")
    ab_manifest = tmp_path / "abacus-resources.json"
    pin_abacus_resources(ab_root, output_path=ab_manifest, elements=["Al"])
    ab_input = tmp_path / "INPUT"
    ab_input.write_text("INPUT_PARAMETERS\ncalculation scf\n", encoding="utf-8")

    v_res = dispatch_label(
        backend="vasp",
        structures_file=struct_xyz,
        work_dir=tmp_path / "vasp_lbl",
        output_file=tmp_path / "vasp_lbl" / "labeled.xyz",
    )
    a_res = dispatch_label(
        backend="abacus",
        structures_file=struct_xyz,
        work_dir=tmp_path / "abacus_lbl",
        output_file=tmp_path / "abacus_lbl" / "labeled.xyz",
        input_file=ab_input,
        resource_dir=ab_root,
        manifest_file=ab_manifest,
    )
    assert seen_dft == ["vasp", "abacus"]
    assert len(v_res.frames) == 1 and len(a_res.frames) == 1


# ---------------------------------------------------------------------------
# [P1] Schema v8 LAMMPS pressure 1 bar must stay 1 bar (not 10,000 bar)
# ---------------------------------------------------------------------------


def test_p1_v8_lammps_pressure_bar_to_gpa_and_rendered_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seed_dir = tmp_path / "v8_proj"
    seed_dir.mkdir()
    write_extxyz(seed_dir / "train.xyz", _labeled_al_frames(2))
    write_extxyz(seed_dir / "al.xyz", [bulk("Al", "fcc", a=4.05)])
    (seed_dir / "nep.in").write_text("type 1 Al\n", encoding="utf-8")
    lmp_tmpl = seed_dir / "lammps.in"
    lmp_tmpl.write_text(
        "units metal\nfix 1 all npt temp {{ temperature }} {{ temperature }} 0.1 iso {{ pressure }} {{ pressure }} 1.0\nrun {{ steps }}\n",
        encoding="utf-8",
    )
    v8_yaml = seed_dir / "project.yaml"
    save_project_config(
        {
            "schema_version": 8,
            "training": {"backend": "gpumd", "initial_path": "./train.xyz", "config_path": "./nep.in"},
            "md": {"backend": "lammps"},
            "sampling": {
                "routes": [
                    {
                        "id": "r1",
                        "structures": ["./al.xyz"],
                        "template_path": "./lammps.in",
                        "conditions": {"temperature_path": [300.0], "pressure": 1.0},
                    }
                ]
            },
            "labeling": {"backend": "toy"},
        },
        v8_yaml,
    )
    cfg_v8 = load_project_config(v8_yaml)
    assert cfg_v8.sampling.routes[0].conditions.pressure_gpa == pytest.approx(1e-4)

    captured_vars: dict[str, Any] = {}

    def fake_run_lammps(**kwargs: Any) -> LammpsRunResult:
        captured_vars.update(kwargs["variables"])
        out = Path(kwargs["output_file"])
        out_dir = Path(kwargs["output_dir"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_extxyz(out, [kwargs["atoms"]])
        return LammpsRunResult(
            trajectory=out,
            input_file=out_dir / "lammps.in",
            log_file=out_dir / "log.lammps",
            backend="nep_cpu",
            pair_style="nep",
            completed=True,
            last_step=10,
        )

    monkeypatch.setattr("NepTrain.backends.md.run.run_lammps", fake_run_lammps)
    model_file = tmp_path / "nep.txt"
    model_file.write_text("nep4 1 Al\n", encoding="utf-8")
    dispatch_md(
        backend="lammps",
        atoms=bulk("Al", "fcc", a=4.05),
        model_file=model_file,
        work_dir=tmp_path / "md_v8",
        output_file=tmp_path / "md_v8" / "traj.xyz",
        temperature=300.0,
        pressure_gpa=cfg_v8.sampling.routes[0].conditions.pressure_gpa,
        steps=10,
        template_path=lmp_tmpl,
    )
    assert captured_vars["pressure"] == pytest.approx(1.0)
    assert captured_vars["pressure_gpa"] == pytest.approx(1e-4)

    # Confirm v8 GPUMD stays in GPa (no /10000 scaling)
    cfg_gpumd_v8 = ProjectConfig.from_mapping(
        {
            "schema_version": 8,
            "training": {"backend": "gpumd", "initial_path": str(seed_dir / "train.xyz"), "config_path": str(seed_dir / "nep.in")},
            "md": {"backend": "gpumd"},
            "sampling": {
                "routes": [
                    {
                        "id": "r1",
                        "structures": [str(seed_dir / "al.xyz")],
                        "template_path": str(lmp_tmpl),
                        "conditions": {"temperature_path": [300.0], "pressure": 2.5},
                    }
                ]
            },
            "labeling": {"backend": "toy"},
        }
    )
    assert cfg_gpumd_v8.sampling.routes[0].conditions.pressure_gpa == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# [P1] Magnetic EXTXYZ write succeeds and never truncates existing output on error
# ---------------------------------------------------------------------------


def test_p1_magnetic_extxyz_write_and_atomic_no_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fe = bulk("Fe", "bcc", a=2.87)
    fe.arrays["spin"] = np.array([[0.0, 0.0, 2.2123456789012345]], dtype=float)
    fe.arrays["mforce"] = np.array([[0.01, -0.02, 0.03]], dtype=float)
    fe.calc = SinglePointCalculator(fe, energy=-8.3, forces=np.zeros((1, 3)))

    out = tmp_path / "fe_spin.xyz"
    write_spin_extxyz(out, [fe])
    loaded = read_structures(out)
    assert len(loaded) == 1
    assert np.allclose(loaded[0].arrays["spin"], fe.arrays["spin"], atol=1e-12)
    assert np.allclose(loaded[0].arrays["mforce"], fe.arrays["mforce"], atol=1e-12)

    # Existing output must NOT be truncated if serialization fails mid-write
    sentinel = out.read_text(encoding="utf-8")

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated mid-write serialization failure")

    monkeypatch.setattr("NepTrain.scientific.spin._ase_write", boom)
    with pytest.raises(RuntimeError, match="simulated mid-write"):
        write_spin_extxyz(out, [fe])
    assert out.read_text(encoding="utf-8") == sentinel


# ---------------------------------------------------------------------------
# [P1] restart --from train clears stale active_run from label
# ---------------------------------------------------------------------------


def test_p1_restart_from_train_clears_stale_label_active_run(tmp_path: Path):
    proj_yaml = _build_minimal_project(tmp_path / "seed", max_gens=2)
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    state = ws.state_store.load_state()

    # Build a completed label bundle and plant it as active_run in g001/label
    labeled_src = tmp_path / "fake_labeled.xyz"
    write_extxyz(labeled_src, _labeled_al_frames(2))
    bundle = build_task_bundle(
        ws.tasks_dir,
        kind="stage_label",
        payload={"backend": "toy"},
        input_files={"structures.xyz": labeled_src},
    )
    bundle_out_labeled = bundle.bundle_dir / "output" / "labeled.xyz"
    bundle_out_labeled.parent.mkdir(parents=True, exist_ok=True)
    write_extxyz(bundle_out_labeled, _labeled_al_frames(2))
    write_task_result(
        bundle.bundle_dir,
        task_id=bundle.task_id,
        artifacts={"labeled": bundle_out_labeled},
        metrics={"labeled_count": 2},
    )
    write_execution_state(bundle.bundle_dir, "COMPLETED")

    ledger = ws.state_store.load_ledger()
    ledger.ensure_generation(1)
    ws.state_store.save_ledger(ledger)
    state.current_generation = 1
    state.current_stage = StageName.LABEL.value
    state.active_run = StageRun(
        generation=1,
        stage=StageName.LABEL.value,
        tasks=[
            TaskItem(
                item_id="batch-001",
                display_name="g001_label_b001",
                target_name="local",
                bundle_dir=str(bundle.bundle_dir),
                status="completed",
                collected=True,
            )
        ],
    )
    ws.state_store.save_state(state)

    res = restart_workflow(
        wf_dir,
        from_stage="train",
        generation=1,
        foreground=True,
        runtime=ToyRuntime(),
    )
    assert res.run_state in {"completed", "paused"}
    reloaded = ws.state_store.load_state()
    assert reloaded.active_run is None
    ledger_after = ws.state_store.load_ledger()
    g1_train = ledger_after.get_generation(1).stages["train"]
    assert "active_model" in g1_train.artifacts
    assert "labeled" not in g1_train.artifacts
    assert "label_report" not in g1_train.artifacts


@pytest.mark.parametrize("failure", [None, "upload", "card_image"])
def test_generation_card_with_evaluate_image(tmp_path, monkeypatch, failure):
    from NepTrain.workflow import notifications

    chart = tmp_path / "evaluation-parity.png"
    chart.write_bytes(b"test PNG")
    record = GenerationRecord(1, stages={
        name: CommittedStage(name) for name in ("explore", "select", "label", "train", "evaluate", "dataset")
    })
    evaluate = record.stages["evaluate"]
    evaluate.artifacts["eval_parity_chart"] = str(chart)
    evaluate.artifact_hashes["eval_parity_chart"] = file_sha256(chart)
    record.stages["dataset"].metrics.update(
        dataset_count=5, added_count=1, streak=0, required_streak=2, production_ready=False, metrics={},
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NEPTRAIN_FEISHU_APP_ID", raising=False)
    monkeypatch.delenv("NEPTRAIN_FEISHU_APP_SECRET", raising=False)
    if failure == "card_image":
        monkeypatch.setenv("NEPTRAIN_FEISHU_APP_ID", "app")
        monkeypatch.setenv("NEPTRAIN_FEISHU_APP_SECRET", "secret")
    else:
        credentials = tmp_path / ".config/neptrain/feishu.json"
        credentials.parent.mkdir(mode=0o700, parents=True)
        credentials.touch(mode=0o600)
        credentials.write_text(json.dumps({"app_id": "app", "app_secret": "secret"}))
    calls = []

    def request(method, url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/internal"):
            data = {"code": 0, "tenant_access_token": "token"}
        elif url.endswith("/images"):
            data = {"code": 0, "data": {"image_key": "img_example"}} if failure != "upload" else {"code": 999}
        elif failure == "card_image" and len(calls) == 3:
            data = {"code": 200570, "msg": "invalid image key"}
        else:
            data = {"code": 0}
        return SimpleNamespace(status=200, data=json.dumps(data).encode())

    pool = SimpleNamespace(request=request, clear=lambda: None)
    monkeypatch.setattr(notifications.urllib3, "PoolManager", lambda: pool)
    monkeypatch.setattr(notifications.time, "sleep", lambda _: None)
    notifier = WorkflowNotifier(FeishuConfig(webhook="https://example.test/webhook"), tmp_path / "events.json")
    notifier.notify_generation("test", 1, record)
    notifier.close()
    auth, upload, *webhooks = calls
    assert len(webhooks) == (2 if failure == "card_image" else 1)
    assert auth[1]["json"] == {"app_id": "app", "app_secret": "secret"}
    assert upload[1]["headers"]["Authorization"] == "Bearer token"
    assert upload[1]["fields"]["image"] == (chart.name, chart.read_bytes(), "image/png")
    elements = json.loads(webhooks[-1][1]["body"])["card"]["elements"]
    assert "Training set: 5" in elements[0]["text"]["content"]
    assert [e["img_key"] for e in elements if e["tag"] == "img"] == ([] if failure else ["img_example"])
    if failure:
        assert "Evaluation image" in elements[0]["text"]["content"]
    assert json.loads(notifier.state_file.read_text())["events"][0]["ok"]


def test_private_feishu_credentials_are_never_exported(tmp_path, monkeypatch):
    from NepTrain.workflow import notifications
    import subprocess
    import sys

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NEPTRAIN_FEISHU_APP_SECRET", raising=False)
    path = tmp_path / ".config/neptrain/feishu.json"
    path.parent.mkdir(mode=0o700, parents=True)
    path.write_text('{"app_id":"bot","app_secret":"test-secret"}')
    path.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        notifications._feishu_upload_credentials()
    path.chmod(0o600)
    assert notifications._feishu_upload_credentials()["app_id"] == "bot"
    subprocess.run([sys.executable, "-c",
                    "import os; assert 'NEPTRAIN_FEISHU_APP_SECRET' not in os.environ"], check=True)


def test_completed_acquisition_generation_sends_one_card(tmp_path: Path, monkeypatch):
    proj_yaml = _build_minimal_project(tmp_path / "seed", max_gens=1)
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cards = []

    def accept_card(config, *, title, lines, color, pool):
        gen = ws.state_store.load_ledger().get_generation(1)
        cards.append((title, lines, gen is not None and gen.complete))
        return True, "ok"

    monkeypatch.setattr("NepTrain.workflow.notifications.send_feishu_card", accept_card)
    feishu = FeishuConfig(webhook="https://open.feishu.cn/open-apis/bot/v2/hook/test")
    notifier = WorkflowNotifier(feishu, ws.notification_state)
    controller = WorkflowController(ws, runtime=ToyRuntime(), notifier=notifier)

    controller.run_until_stop()

    [(title, lines, committed)] = [card for card in cards if "g001/1" in card[0]]
    assert title.endswith("complete") and committed
    assert any("Training set:" in line for line in lines)
    assert any("Accuracy streak:" in line for line in lines)


@pytest.mark.parametrize("partial", [False, True])
def test_generation_card_reports_sampled_temperatures(tmp_path, monkeypatch, partial):
    rows = [{"temperature": t, "completed": True} for t in (300, 50, 300)]
    if partial:
        rows += [
            {"temperature": 150, "completed": False, "trajectory_file": "partial.xyz"},
            {"temperature": 900, "completed": False, "trajectory_file": None},
        ]
    attempts = tmp_path / "attempts.json"
    attempts.write_text(json.dumps({"attempts": rows}))
    record = GenerationRecord(1, stages={
        "explore": CommittedStage("explore", artifacts={"attempts": str(attempts)},
                                  metrics={"all_md_completed": not partial}),
        "select": CommittedStage("select"),
        "label": CommittedStage("label"),
        "train": CommittedStage("train"),
        "dataset": CommittedStage("dataset", metrics=dict(dataset_count=3, added_count=1,
                                  streak=0, required_streak=2, production_ready=False, metrics={})),
    })
    notifier = WorkflowNotifier(FeishuConfig(webhook="unused"), tmp_path / "notifications.json")
    cards = []
    monkeypatch.setattr(notifier, "notify", lambda title, lines, **kw: cards.append((title, lines)))
    notifier.notify_generation("test", 2, record)
    [(title, lines)] = cards
    assert title.endswith("partial results" if partial else "complete")
    expected = "50, 150, 300" if partial else "50, 300"
    assert f"MD sampling temperatures (target): {expected} K" in lines


def test_restart_first_stage_when_no_generation_has_been_committed(tmp_path: Path):
    proj_yaml = _build_minimal_project(tmp_path / "seed", max_gens=1)
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    state = ws.state_store.load_state()
    state.run_state = "failed"
    state.current_stage = "train"
    state.active_run = StageRun(
        generation=1,
        stage="train",
        tasks=[
            TaskItem("train", "g001_train", "train", str(ws.tasks_dir), status="failed_runtime")
        ],
    )
    ws.state_store.save_state(state)

    preview = restart_workflow(wf_dir, from_stage="train", generation=1, dry_run=True)
    assert preview.action == "restart-dry-run"
    assert ws.state_store.load_state().active_run is not None
    assert ws.state_store.load_ledger().get_generation(1) is None
    assert inspect_workflow_status(wf_dir).next_actions == [
        f"neptrain workflow restart {wf_dir} --generation 1 --from train"
    ]

    result = restart_workflow(wf_dir, from_stage="train", generation=1, runtime=ToyRuntime())

    assert result.action == "restart"
    assert ws.state_store.load_state().active_run is None
    assert "train" in ws.state_store.load_ledger().get_generation(1).stages


# ---------------------------------------------------------------------------
# [P1] extend must NOT bypass DFT protocol audit on resume
# ---------------------------------------------------------------------------


def test_p1_extend_preserves_dft_protocol_audit_on_resume(tmp_path: Path):
    proj_yaml = _build_minimal_project(
        tmp_path / "seed_vasp", label_backend="vasp", kspacing=0.2, max_gens=2
    )
    wf_dir = tmp_path / "wf_vasp"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    ledger = ws.state_store.load_ledger()
    rec1 = ledger.ensure_generation(1)
    rec1.stages[StageName.LABEL.value] = CommittedStage(
        stage=StageName.LABEL.value,
        metrics={"labeled_count": 4},
    )
    ws.state_store.save_ledger(ledger)

    # Edit kspacing 0.2 -> 0.4 in project.yaml
    edited_text = ws.project_file.read_text(encoding="utf-8").replace("0.2", "0.4")
    ws.project_file.write_text(edited_text, encoding="utf-8")

    # Direct resume must reject unapproved DFT protocol change
    with pytest.raises(ConfigError):
        resume_workflow(wf_dir, foreground=True, runtime=ToyRuntime())

    # extend updates ONLY max_model_generations in approved_config.json
    extend_workflow(wf_dir, 4)

    # Resume MUST STILL detect and reject kspacing 0.2 -> 0.4!
    with pytest.raises(ConfigError):
        resume_workflow(wf_dir, foreground=True, runtime=ToyRuntime())


# ---------------------------------------------------------------------------
# [P1] Scientific convergence gates: group_min_force_r2, max_outlier_fraction, virial_rmse
# ---------------------------------------------------------------------------


def test_p1_acquisition_convergence_gates_group_r2_outlier_and_virial(tmp_path: Path):
    frames = _labeled_al_frames(4)
    for f in frames:
        f.info["temperature"] = 300.0
        f.info["pressure_gpa"] = 0.0
    model = tmp_path / "dummy.txt"
    model.write_text("dummy", encoding="utf-8")

    # Case 1: Zero predicted forces -> negative/zero group_force_r2 -> rejected by group_min_force_r2=0.99
    def zero_force_predict(_m, fs, _b):
        return {
            "energy": np.array([f.get_potential_energy() for f in fs], dtype=float),
            "forces": [np.zeros((len(f), 3), dtype=float) for f in fs],
            "virial": [np.asarray(f.info["virial"], dtype=float) / len(f) for f in fs],
        }

    conv_group = ConvergenceConfig(
        acquisition_max_rmse={"energy_rmse": 10.0, "force_rmse": 10.0},
        group_min_force_r2=0.99,
        min_selected=1,
        consecutive_generations=1,
    )
    a1 = assess_new_labels(
        frames,
        model=model,
        predict_fn=zero_force_predict,
        convergence=conv_group,
        production_ready=True,
        all_md_completed=True,
    )
    assert a1.converged is False
    assert a1.acquisition_accepted is False
    assert any("group" in r for r in a1.reasons)

    # Case 2: max_outlier_fraction independently rejects when RMSE passes (1 of 20 frames = 5% > 1%)
    many_frames = _labeled_al_frames(20)
    for f in many_frames:
        f.info["temperature"] = 300.0
        f.info["pressure_gpa"] = 0.0

    def outlier_predict(_m, fs, _b):
        energies = [f.get_potential_energy() for f in fs]
        energies[0] += 5.0 * len(fs[0])  # 5 eV/atom > 3 * 1.5 = 4.5, overall RMSE = 1.118 <= 1.5
        return {
            "energy": np.array(energies, dtype=float),
            "forces": [f.get_forces() for f in fs],
            "virial": [np.asarray(f.info["virial"], dtype=float) / len(f) for f in fs],
        }

    conv_out = ConvergenceConfig(
        acquisition_max_rmse={"energy_rmse": 1.5, "force_rmse": 1.0},
        max_outlier_fraction=0.01,
        min_selected=1,
        consecutive_generations=1,
    )
    a2 = assess_new_labels(
        many_frames,
        model=model,
        predict_fn=outlier_predict,
        convergence=conv_out,
        production_ready=True,
        all_md_completed=True,
    )
    assert a2.metrics["energy_rmse"] < 1.5
    assert a2.outlier_fraction == pytest.approx(0.05)
    assert a2.converged is False
    assert any("outlier_fraction" in r for r in a2.reasons)

    # Case 3: Exact matching virials + virial_rmse=0.1 -> metrics["virial_rmse"] == 0.0 -> converged=True
    def exact_predict(_m, fs, _b):
        return {
            "energy": np.array([f.get_potential_energy() for f in fs], dtype=float),
            "forces": [f.get_forces() for f in fs],
            "virial": [np.asarray(f.info["virial"], dtype=float) / len(f) for f in fs],
        }

    conv_virial = ConvergenceConfig(
        acquisition_max_rmse={"energy_rmse": 0.05, "force_rmse": 0.1, "virial_rmse": 0.1},
        group_min_force_r2=0.95,
        max_outlier_fraction=0.05,
        min_selected=1,
        consecutive_generations=1,
    )
    a3 = assess_new_labels(
        frames,
        model=model,
        predict_fn=exact_predict,
        convergence=conv_virial,
        production_ready=True,
        all_md_completed=True,
    )
    assert a3.metrics["virial_rmse"] == pytest.approx(0.0)
    assert a3.converged is True


# ---------------------------------------------------------------------------
# [P1] Scenario certification requires evidence, coverage, replicas + sequential temp_path
# ---------------------------------------------------------------------------


def test_p1_scenario_certification_requires_evidence_and_replicas_plus_temp_path(tmp_path: Path):
    proj_yaml = _build_minimal_project(
        tmp_path / "seed_tpath",
        temperature_path=[300.0, 600.0],
        production_temperatures=[600.0],
    )
    cfg = load_project_config(proj_yaml)
    # Require 2 successful replicas for production_ready
    cfg.sampling.routes[0].progression["replicas"]["production_ready"] = 2

    # Gen 1 plan must schedule ONLY 300.0 (600.0 is locked until 300.0 passes smoke_passed)
    plan1, prog0 = plan_generation_attempts(cfg, generation=1, history={})
    assert [a.temperature for a in plan1] == [300.0]

    # Explore-only MD completion (evidence_accepted=False) must NOT advance 300.0!
    att1 = {**plan1[0].to_dict(), "completed": True}
    prog_no_ev, _ = update_scenario_progress(
        prog0,
        [att1],
        active_model_sha256="sha-1",
        config=cfg,
        evidence_accepted=False,
    )
    assert prog_no_ev[plan1[0].scenario_id].level_index == 0

    # Covered + evidence_accepted advances 300.0 to smoke_passed (level_index=1) -> unlocks 600.0!
    prog1, _ = update_scenario_progress(
        prog0,
        [att1],
        active_model_sha256="sha-1",
        config=cfg,
        evidence_accepted=True,
        attempt_coverage={plan1[0].attempt_id: True},
    )
    assert prog1[plan1[0].scenario_id].level_index == 1
    assert prog1[plan1[0].scenario_id].is_production_temperature is False

    # Gen 2 plan must now schedule ONLY 600.0 (300.0 is pathfinder-only and done at smoke_passed!)
    plan2, prog2_init = plan_generation_attempts(
        cfg, generation=2, history={k: v.to_dict() for k, v in prog1.items()}
    )
    assert [a.temperature for a in plan2] == [600.0]

    # Advance 600.0 to long_stable (level_index=3), then test production_ready with coverage & replicas
    sid600 = plan2[0].scenario_id
    prog_long = dict(prog2_init)
    prog_long[sid600] = ScenarioProgress(
        scenario_id=sid600,
        route_id="al-route",
        structure_hash=plan2[0].structure_hash,
        temperature=600.0,
        pressure_gpa=0.0,
        is_production_temperature=True,
        level_index=3,
    )
    plan_prod, prog_prod_init = plan_generation_attempts(
        cfg, generation=5, history={k: v.to_dict() for k, v in prog_long.items()}
    )
    assert len(plan_prod) == 2  # 2 replicas required

    # Both replicas completed MD, but trajectory coverage is False -> MUST NOT certify production_ready!
    prog_uncov_prod, _ = update_scenario_progress(
        prog_prod_init,
        [{**a.to_dict(), "completed": True} for a in plan_prod],
        active_model_sha256="sha-5",
        config=cfg,
        evidence_accepted=True,
        attempt_coverage={a.attempt_id: False for a in plan_prod},
    )
    assert prog_uncov_prod[sid600].level_index == 3
    assert prog_uncov_prod[sid600].certified_model_sha256 is None

    # Only 1 of 2 replicas succeeded -> MUST NOT certify production_ready
    prog_one_rep, _ = update_scenario_progress(
        prog_prod_init,
        [{**plan_prod[0].to_dict(), "completed": True}, {**plan_prod[1].to_dict(), "completed": False}],
        active_model_sha256="sha-5",
        config=cfg,
        evidence_accepted=True,
        attempt_coverage={plan_prod[0].attempt_id: True},
    )
    assert prog_one_rep[sid600].level_index == 3
    assert prog_one_rep[sid600].certified_model_sha256 is None

    # Both replicas succeeded & covered -> certifies production_ready (level_index=4)!
    prog_two_rep, _ = update_scenario_progress(
        prog_prod_init,
        [{**a.to_dict(), "completed": True} for a in plan_prod],
        active_model_sha256="sha-5",
        config=cfg,
        evidence_accepted=True,
        attempt_coverage={a.attempt_id: True for a in plan_prod},
    )
    assert prog_two_rep[sid600].level_index == 4
    assert prog_two_rep[sid600].certified_model_sha256 == "sha-5"


# ---------------------------------------------------------------------------
# Regressions: FPS auto novelty, 0-byte XYZ read -> label -> eval, DFT protocol dedup
# ---------------------------------------------------------------------------


def test_regression_fps_auto_novelty_zero_selected_and_dft_protocol_dedup(tmp_path: Path):
    frames = _labeled_al_frames(4)
    refs = frames[:2]
    cands = frames[2:]
    rt = ToyRuntime()
    model = tmp_path / "m.txt"
    model.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")
    r_desc = rt.descriptors(model, refs, reduction="global_mean", elements=["Al"])
    c_desc = rt.descriptors(model, cands, reduction="global_mean", elements=["Al"])

    # 1) novelty="auto" with 2+ reference frames must NOT raise TypeError
    sel_res = select_structures(
        cands,
        references=refs,
        candidate_descriptors=c_desc,
        reference_descriptors=r_desc,
        max_selected=2,
        novelty="auto",
        output_path=tmp_path / "sel_auto.xyz",
        report_path=tmp_path / "sel_auto.json",
    )
    assert sel_res.report["candidate_count"] == 2

    # 2) Zero selected frames -> 0-byte selected.xyz -> read_structures(allow_empty=True) -> label -> evaluate
    empty_xyz = write_extxyz(tmp_path / "selected_empty.xyz", [])
    assert empty_xyz.stat().st_size == 0
    assert read_structures(empty_xyz, allow_empty=True) == []

    proj_yaml = _build_minimal_project(tmp_path / "seed_empty")
    wf_dir = tmp_path / "wf_empty"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    ctx = StageContext(
        workspace=ws,
        config=cfg,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        runtime=ToyRuntime(),
        previous_artifacts={},
        current_artifacts={
            "selected": empty_xyz,
            "active_model": model,
            "active_model_sha256": "sha1",
            "train_xyz": Path(cfg.training.initial_path),
        },
        previous_signals={},
    )
    lbl_out = run_label_stage(ctx)
    assert lbl_out.metrics["labeled_count"] == 0
    ctx.current_artifacts["labeled"] = lbl_out.artifacts["labeled"]
    eval_out = run_evaluate_stage(ctx)
    assert eval_out.metrics["evaluated_count"] == 0

    # 3) Only compatible labels deduplicate inputs, but all training frames anchor FPS.
    identical_cand = refs[0].copy()
    teacher_ref = refs[0].copy()
    teacher_ref.info["neptrain_label_origin"] = "teacher"
    teacher_ref.info["neptrain_label_backend"] = "mace"

    other_dft_ref = refs[0].copy()
    other_dft_ref.info["neptrain_label_origin"] = "dft"
    other_dft_ref.info["neptrain_label_backend"] = "vasp"
    other_dft_ref.info["neptrain_dft_protocol_sha256"] = "proto_old"

    same_dft_ref = refs[0].copy()
    same_dft_ref.info["neptrain_label_origin"] = "dft"
    same_dft_ref.info["neptrain_label_backend"] = "vasp"
    same_dft_ref.info["neptrain_dft_protocol_sha256"] = "proto_new"

    d_one = rt.descriptors(model, [identical_cand], reduction="global_mean", elements=["Al"])
    res_incompat = select_structures(
        [identical_cand],
        references=[teacher_ref, other_dft_ref],
        candidate_descriptors=d_one,
        reference_descriptors=np.vstack([d_one, d_one]),
        max_selected=1,
        novelty=0.0,
        compatible_dft_backend="vasp",
        compatible_dft_protocols=("proto_new",),
    )
    assert res_incompat.report["eligible_count"] == 1
    assert len(res_incompat.selected_frames) == 0

    res_compat = select_structures(
        [identical_cand],
        references=[same_dft_ref],
        candidate_descriptors=d_one,
        reference_descriptors=d_one,
        max_selected=1,
        novelty=0.0,
        compatible_dft_backend="vasp",
        compatible_dft_protocols=("proto_new",),
    )
    assert res_compat.report["eligible_count"] == 0
    assert len(res_compat.selected_frames) == 0


# ---------------------------------------------------------------------------
# Regression: Real TrajectoryCoverage in stages/select.py (no swallowed errors)
# ---------------------------------------------------------------------------


def test_regression_real_coverage_extra_selection_no_swallowed_error(tmp_path: Path):
    proj_yaml = _build_minimal_project(tmp_path / "seed_cov")
    wf_dir = tmp_path / "wf_cov"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    cfg = replace(
        cfg,
        sampling=replace(
            cfg.sampling,
            selection=replace(
                cfg.sampling.selection,
                novelty=0.05,
                max_selected=1,
                max_extra_selected=2,
            ),
        ),
    )

    cands = _labeled_al_frames(4, seed=99)
    for idx, f in enumerate(cands):
        f.positions = f.positions + (idx + 1) * 0.25
        f.info["attempt_id"] = f"att-{idx % 2}"
        f.info["scenario_attempt_id"] = f"att-{idx % 2}"
    cand_xyz = write_extxyz(tmp_path / "cands.xyz", cands)
    model = tmp_path / "m.txt"
    model.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")

    ctx = StageContext(
        workspace=ws,
        config=cfg,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        runtime=ToyRuntime(),
        previous_artifacts={},
        current_artifacts={
            "candidates": cand_xyz,
            "train_xyz": Path(cfg.training.initial_path),
            "active_model": model,
        },
        previous_signals={},
    )
    out = run_select_stage(ctx)
    assert "coverage" in out.artifacts and out.artifacts["coverage"].is_file()
    assert out.metrics["total_trajectories"] == 2
    assert len(out.metrics["uncovered_attempts"]) == 2


# ---------------------------------------------------------------------------
# Regression: accept_candidate switches BOTH active_nep.txt AND checkpoint.pt
# ---------------------------------------------------------------------------


def test_regression_accept_candidate_switches_checkpoint_too(tmp_path: Path):
    proj_yaml = _build_minimal_project(
        tmp_path / "seed_ckpt",
        restart=True,
        max_gens=3,
        activation_guard={"mode": "strict", "max_consecutive_rollbacks": 1},
    )
    wf_dir = tmp_path / "wf_ckpt"
    # Inject regression at g002 -> strict guard pauses immediately at g002 with candidate rolled back!
    res = start_workflow(
        proj_yaml,
        output_dir=wf_dir,
        foreground=True,
        runtime=ToyRuntime(force_regression_generation=2),
    )
    assert res.run_state == "paused"
    ws = WorkflowWorkspace(wf_dir)
    g2_dir = ws.stage_dir(2, StageName.TRAIN)
    cand_ckpt = g2_dir / "candidate_checkpoint.pt"
    assert cand_ckpt.is_file()
    ledger_before = ws.state_store.load_ledger()
    active_ckpt_before_path = Path(ledger_before.get_generation(2).stages["train"].artifacts["active_checkpoint"])
    assert json.loads(active_ckpt_before_path.read_text(encoding="utf-8"))["gen"] == 1

    accept_workflow_candidate(wf_dir, resume=False)
    ledger_after = ws.state_store.load_ledger()
    active_ckpt_after_path = Path(ledger_after.get_generation(2).stages["train"].artifacts["active_checkpoint"])
    active_ckpt_after = active_ckpt_after_path.read_text(encoding="utf-8")
    assert json.loads(active_ckpt_after)["gen"] == 2
    assert active_ckpt_after == cand_ckpt.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Regression: Slurm submit receipt loss reconciliation & cancel failure handling
# ---------------------------------------------------------------------------


def test_regression_slurm_submit_receipt_loss_and_cancel_failure_recovery(tmp_path: Path):
    proj_yaml = _build_minimal_project(tmp_path / "seed_slurm")
    wf_dir = tmp_path / "wf_slurm"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    class ReconcileFakeExecutor:
        def __init__(self) -> None:
            self.launch_calls = 0
            self.fail_cancel = True

        def find_job_by_name(self, job_name: str) -> str | None:
            return "99901"

        def launch(self, *args: Any, **kwargs: Any) -> TaskHandle:
            self.launch_calls += 1
            raise AssertionError("launch() must NOT be called when find_job_by_name finds existing job")

        def inspect_many(self, handles: Any) -> dict[str, TaskStatus]:
            return {
                h.task_id: TaskStatus(state="running", detail="adopted")
                for h in handles
            }

        def cancel_many(self, handles: Any) -> None:
            if self.fail_cancel:
                raise ExecutionError("scancel SSH timeout")

        def collect(self, handle: Any, dest: Path) -> Path:
            return dest

    fake_exec = ReconcileFakeExecutor()
    ctrl = WorkflowController(ws, executor_factory=lambda _target: fake_exec)

    bundle = build_task_bundle(
        ws.tasks_dir,
        kind="stage_train",
        payload={"backend": "toy"},
        input_files={"train.xyz": Path(cfg.training.initial_path), "nep.in": Path(cfg.training.config_path)},
    )
    run = StageRun(
        generation=1,
        stage=StageName.TRAIN.value,
        tasks=[
            TaskItem(
                item_id="train",
                display_name="g001_train",
                target_name="local",
                bundle_dir=str(bundle.bundle_dir),
                status="submitting",
                payload={"submission_tag": "nt-g001-train"},
            )
        ],
    )
    state = ws.state_store.load_state()
    state.active_run = run
    ws.state_store.save_state(state)

    ctx = StageContext(
        workspace=ws,
        config=cfg,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        runtime=ToyRuntime(),
        previous_artifacts={},
        current_artifacts={},
        previous_signals={},
    )
    # 1) Tick active run -> adopts existing Slurm job 99901 without calling launch()!
    outcome = ctrl._tick_active_run(state, ctx)
    assert outcome is None
    assert fake_exec.launch_calls == 0
    assert run.tasks[0].handle is not None and run.tasks[0].handle["job_id"] == "99901"
    assert run.tasks[0].status == "running"

    # 2) Cancel active jobs when scancel fails -> MUST retain handle and mark status="cancelling"!
    state.active_run = run
    ws.state_store.save_state(state)
    ctrl.cancel_active_jobs()
    reloaded = ws.state_store.load_state()
    assert reloaded.active_run is not None
    t0 = reloaded.active_run.tasks[0]
    assert t0.handle is not None and t0.handle["job_id"] == "99901"
    assert t0.status == "cancelling"


# ---------------------------------------------------------------------------
# Regression: daemon PID verification, init overwrite guard, GPUMD templates, async manual overwrite
# ---------------------------------------------------------------------------


def test_regression_daemon_pid_ownership_init_overwrite_and_async_manual_overwrite(tmp_path: Path):
    # 1) daemon PID verification: live PID of pytest is NOT a workflow-controller for ws.root
    proj_yaml = _build_minimal_project(tmp_path / "seed_pid")
    wf_dir = tmp_path / "wf_pid"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    ws.controller_pid.write_text(f"{os.getpid()}\n", encoding="utf-8")
    assert read_controller_pid(ws) is None

    # 2) workflow init without --force refuses to overwrite pre-existing INCAR even without project.yaml
    init_dir = tmp_path / "init_existing"
    init_dir.mkdir()
    incar = init_dir / "INCAR"
    incar.write_text("# user custom INCAR\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        init_project("local", init_dir, labeling_backend="vasp", md_backend="gpumd", force=False)
    assert incar.read_text(encoding="utf-8") == "# user custom INCAR\n"

    # 3) Generated GPUMD ordinary & spin templates pass real RunInput parser & validator!
    for spin_mode in (False, True):
        tdir = tmp_path / f"init_gpumd_{spin_mode}"
        init_project("local", tdir, labeling_backend="vasp", md_backend="gpumd", spin=spin_mode)
        ri = RunInput(tdir / "nep.txt")
        ri.read_run(tdir / "gpumd.in")
        ri.configure(temperature=300.0, pressure=0.0, steps=1000, timestep_fs=1.0, seed=42)
        assert ri.dump_interval(require_spin=spin_mode) > 0
        assert ri.timestep_fs() > 0

    # 4) Async manual operation refuses to overwrite user-created output on result publication
    op_dir = tmp_path / "async_op"
    op_dir.mkdir()
    user_out = tmp_path / "user_labeled.xyz"
    bundle_dir = op_dir / "bundle"
    staged_labeled = bundle_dir / "output" / "labeled.xyz"
    staged_labeled.parent.mkdir(parents=True)
    write_extxyz(staged_labeled, _labeled_al_frames(1))
    write_task_result(
        bundle_dir,
        task_id="op-1",
        artifacts={"output": staged_labeled},
        metrics={"labeled_count": 1},
    )
    write_execution_state(bundle_dir, "COMPLETED")
    atomic_write_json(
        op_dir / "operation.json",
        {
            "operation_id": "op-1",
            "kind": "label",
            "state": "running",
            "output_path": str(user_out),
            "force": False,
            "target": {"name": "local", "executor": "process"},
            "bundle_dir": str(bundle_dir),
            "handle": TaskHandle(
                task_id="op-1",
                executor="process",
                target_name="local",
                local_bundle=str(bundle_dir),
            ).to_dict(),
        },
    )
    # User creates a file at user_out AFTER submission
    user_out.write_text("# user data must not be overwritten\n", encoding="utf-8")
    with pytest.raises(ManualTaskError):
        inspect_manual_operation(op_dir)
    assert user_out.read_text(encoding="utf-8") == "# user data must not be overwritten\n"


# ---------------------------------------------------------------------------
# Regression: resources pin real validators, Hubbard int L, excluded_compositions formula
# ---------------------------------------------------------------------------


def test_regression_resources_pin_hubbard_int_L_and_excluded_compositions_formula(tmp_path: Path):
    # 1) resources pin -> passes REAL VASP & ABACUS resource validators
    vasp_root = tmp_path / "potpaw_PBE"
    (vasp_root / "Fe").mkdir(parents=True)
    (vasp_root / "Fe" / "POTCAR").write_text(
        "PAW_PBE Fe 06Sep2000\nTITEL = PAW_PBE Fe 06Sep2000\nVRHFIN =Fe: d7 s1\n",
        encoding="utf-8",
    )
    v_out = tmp_path / "vasp-resources.json"
    vres = pin_vasp_resources(vasp_root, output_path=v_out, elements=["Fe"])
    assert "variant" not in vres["manifest"]["elements"]["Fe"]
    validate_vasp_manifest_elements(v_out, [["Fe"]])
    validate_vasp_resources(vasp_root, v_out, Atoms("Fe"))

    ab_root = tmp_path / "abacus_res"
    ab_root.mkdir()
    (ab_root / "Fe_ONCV_PBE-1.0.upf").write_text('<PP_HEADER element="Fe"/>\n', encoding="utf-8")
    (ab_root / "Fe_gga_8au.orb").write_text("Element Fe\n", encoding="utf-8")
    a_out = tmp_path / "abacus-resources.json"
    pin_abacus_resources(ab_root, output_path=a_out, elements=["Fe"])
    validate_abacus_manifest_elements(a_out, [["Fe"]])
    validate_abacus_resources(ab_root, a_out, Atoms("Fe"), require_orbitals=True)

    # 2) DFT+U Hubbard preserves int L (not float 2.0)
    seed = tmp_path / "seed_u"
    seed.mkdir()
    write_extxyz(seed / "train.xyz", _labeled_al_frames(2))
    write_extxyz(seed / "al.xyz", [bulk("Al", "fcc", a=4.05)])
    (seed / "nep.in").write_text("type 1 Al\n", encoding="utf-8")
    (seed / "md.in").write_text("# md\n", encoding="utf-8")
    cfg_u = ProjectConfig.from_mapping(
        {
            "schema_version": 9,
            "training": {"backend": "toy", "initial_path": str(seed / "train.xyz"), "config_path": str(seed / "nep.in")},
            "md": {"backend": "toy"},
            "sampling": {
                "routes": [
                    {
                        "id": "r1",
                        "structures": [str(seed / "al.xyz")],
                        "template_path": str(seed / "md.in"),
                        "conditions": {"temperature_path": [300.0]},
                    }
                ]
            },
            "labeling": {
                "backend": "toy",
                "hubbard": {"Fe": {"L": 2, "U": 4.0, "J": 0.0}},
            },
        }
    )
    assert cfg_u.labeling.hubbard is not None
    assert type(cfg_u.labeling.hubbard["Fe"]["L"]) is int
    assert cfg_u.labeling.hubbard["Fe"]["L"] == 2

    # 3) excluded_compositions parses formula strings ("FeNi" -> "FeNi", NOT "FNei")
    assert reduced_composition("FeNi") == "FeNi"
    assert reduced_composition("Fe2Ni2") == "FeNi"
    assert reduced_composition(["Fe", "Ni"]) == "FeNi"

    # End-to-end explore filtering of FeNi frames
    seed_feni = tmp_path / "seed_feni"
    seed_feni.mkdir()
    feni = bulk("Fe", "bcc", a=2.87).repeat((2, 1, 1))
    feni.symbols = ["Fe", "Ni"]
    write_extxyz(seed_feni / "train.xyz", _labeled_al_frames(2))
    write_extxyz(seed_feni / "feni.xyz", [feni])
    (seed_feni / "nep.in").write_text("type 2 Fe Ni\n", encoding="utf-8")
    (seed_feni / "md.in").write_text("# md\n", encoding="utf-8")
    pyaml = seed_feni / "project.yaml"
    save_project_config(
        {
            "schema_version": 9,
            "training": {"backend": "toy", "initial_path": "./train.xyz", "config_path": "./nep.in"},
            "md": {"backend": "toy"},
            "sampling": {
                "routes": [
                    {
                        "id": "r1",
                        "structures": ["./feni.xyz"],
                        "template_path": "./md.in",
                        "conditions": {"temperature_path": [300.0]},
                    }
                ],
                "excluded_compositions": ["FeNi"],
            },
            "labeling": {"backend": "toy"},
        },
        pyaml,
    )
    wf_feni = tmp_path / "wf_feni"
    prepare_workflow(pyaml, output_dir=wf_feni)
    ws_feni = WorkflowWorkspace(wf_feni)
    cfg_feni = load_project_config(ws_feni.project_file)
    model = tmp_path / "m_feni.txt"
    model.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")
    ctx_feni = StageContext(
        workspace=ws_feni,
        config=cfg_feni,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        runtime=ToyRuntime(),
        previous_artifacts={},
        current_artifacts={"active_model": model, "active_model_sha256": "sha-feni"},
        previous_signals={},
    )
    exp_out = run_explore_stage(ctx_feni)
    assert exp_out.metrics["candidate_count"] == 0


@pytest.fixture
def notified_workspace(tmp_path, monkeypatch):
    seed = _build_minimal_project(tmp_path / "seed", max_gens=1)
    with seed.open("a") as f:
        f.write("\nnotifications:\n  feishu:\n    webhook: https://open.feishu.cn/open-apis/bot/v2/hook/test-only\n")
    ws = WorkflowWorkspace(tmp_path / "wf")
    prepare_workflow(seed, output_dir=ws.root)
    monkeypatch.setattr("NepTrain.workflow.notifications.send_feishu_card", lambda *a, **kw: (True, "ok"))
    return ws


@pytest.mark.parametrize(("command", "event"), [
    ("stop", "stopped"), ("keep", "paused (jobs retained)"), ("signal", "interrupted"),
])
def test_feishu_controller_stop_and_resume(notified_workspace, command, event):
    import signal
    import subprocess
    import sys
    import time
    from NepTrain.workflow.lifecycle import stop_workflow

    ws = notified_workspace
    # Exercise the real daemon lock, signal handler and separate CLI notifier, entirely offline.
    child = """
import sys, time
from pathlib import Path
import NepTrain.workflow.notifications as notifications
from NepTrain.workflow.controller import WorkflowController
from NepTrain.workflow.daemon import run_controller_foreground
from NepTrain.workflow.workspace import WorkflowWorkspace
notifications.send_feishu_card = lambda *a, **kw: (True, 'ok')
def idle(self):
    time.sleep(.02)
    return self.store.load_state()
WorkflowController.step = idle
run_controller_foreground(WorkflowWorkspace(Path(sys.argv[1])))
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.Popen([sys.executable, "-c", child, str(ws.root)], env=env)
    try:
        deadline = time.monotonic() + 15
        while not ws.notification_state.exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(.05)
        if command == "signal":
            proc.send_signal(signal.SIGTERM)
        else:
            stop_workflow(ws.root, cancel_jobs=command == "stop")
        assert proc.wait(timeout=15) == 0
        stop_workflow(ws.root, cancel_jobs=False)  # a repeated stop is a no-op
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    def events():
        return [entry["title"].split(" ", 3)[-1] for entry in json.loads(ws.notification_state.read_text())["events"]]
    assert events() == ["started", event]
    resume_workflow(ws.root, runtime=ToyRuntime())
    assert events()[2] == "resumed"
    assert events().count("resumed") == 1
    assert any(e.startswith("paused") for e in events()[3:])


def test_feishu_monitor_outage_recovery_and_retry(notified_workspace, monkeypatch):
    ws = notified_workspace
    state = ws.state_store.load_state()
    config = FeishuConfig(webhook="https://open.feishu.cn/open-apis/bot/v2/hook/test-only")
    sender = WorkflowNotifier(config, ws.notification_state)
    clock = [1000.0]
    monkeypatch.setattr("NepTrain.workflow.notifications.time.time", lambda: clock[0])
    sender.monitoring(state, "SSH offline")
    clock[0] += 299
    sender.monitoring(state, "SSH offline")
    assert not ws.notification_state.exists()
    clock[0] += 1
    sender.monitoring(state, "SSH offline")
    sender.monitoring(state, "SSH offline")
    sender.close()
    sender = WorkflowNotifier(config, ws.notification_state)
    sender.monitoring(state, "")
    sender.monitoring(state, "")
    sender.close()
    records = json.loads(ws.notification_state.read_text())["events"]
    assert [e["title"].split(" ", 3)[-1] for e in records] == ["monitoring unavailable", "monitoring restored"]

    with monkeypatch.context() as patch:
        patch.setattr("NepTrain.workflow.notifications.send_feishu_card", lambda *a, **kw: (False, "timeout"))
        patch.setattr("NepTrain.workflow.notifications.time.sleep", lambda _: None)
        offline = WorkflowNotifier(config, ws.notification_state)
        offline.lifecycle(state, "interrupted", "external signal")
        offline.close()
        assert not json.loads(ws.notification_state.read_text())["events"][-1]["ok"]
    online = WorkflowNotifier(config, ws.notification_state)
    online.lifecycle(state, "recovered")
    online.close()
    records = json.loads(ws.notification_state.read_text())["events"]
    assert records[-2]["ok"] and records[-2]["title"].endswith("interrupted")
    assert records[-1]["title"].endswith("recovered")
    assert not list(ws.notification_state.with_suffix(".pending").glob("*.json"))


def test_feishu_recover_and_restart_events(notified_workspace):
    ws = notified_workspace
    state = ws.state_store.load_state()
    state.run_state = "running"  # previous controller disappeared without recording a stop
    ws.state_store.save_state(state)
    resume_workflow(ws.root, runtime=ToyRuntime())
    restart_workflow(ws.root, generation=1, from_stage="train", runtime=ToyRuntime())
    titles = [e["title"].split(" ", 3)[-1] for e in json.loads(ws.notification_state.read_text())["events"]]
    assert titles[0] == "recovered" and titles.count("restarted") == 1
    assert "resumed" not in titles
