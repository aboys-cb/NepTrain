"""Boundary-penetrating regression tests for ALL 18 round-4 expert review findings."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.backends.labeling.abacus.native import _render_case as render_abacus_case
from NepTrain.backends.md.lammps import run_lammps
from NepTrain.backends.md.run import MdRequest, MdResult
from NepTrain.backends.training.runner import TrainingError, _validate_training_data
from NepTrain.cli.cli import _build_parser as build_parser
from NepTrain.cli.resources import pin_vasp_resources
from NepTrain.config.loader import load_project_config, save_project_config
from NepTrain.config.schema import (
    ConvergenceConfig,
    ExecutionTarget,
    ProjectConfig,
)
from NepTrain.manual.runner import (
    ManualTaskError,
    inspect_manual_operation,
    run_manual_md,
    run_manual_worker,
    _submit_async_operation,
)
from NepTrain.runtime.bundle import build_task_bundle, load_task_result
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.executors.slurm import SlurmExecutor
from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.runtime.protocol import (
    ExecutionError,
    PermanentExecutionError,
    TaskHandle,
    TaskStatus,
)
from NepTrain.runtime.slurm import SlurmScheduler
from NepTrain.runtime.transport import Transport
from NepTrain.scientific.coverage import TrajectoryCoverage
from NepTrain.scientific.data import ScientificDataError, structure_id
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.acquisition import assess_new_labels
from NepTrain.workflow.controller import WorkflowController
from NepTrain.workflow.lifecycle import prepare_workflow, restart_workflow
from NepTrain.workflow.scenario import (
    ScenarioProgress,
    all_active_scenarios_production_ready,
    plan_generation_attempts,
    route_fingerprint,
    update_scenario_progress,
)
from NepTrain.workflow.stage_worker import run_stage_worker
from NepTrain.workflow.stages import StageContext
from NepTrain.workflow.stages.evaluate import run_evaluate_stage
from NepTrain.workflow.stages.explore import run_explore_stage
from NepTrain.workflow.stages.runtime_adapters import ToyRuntime
from NepTrain.workflow.stages.select import _dft_protocol_context, run_select_stage
from NepTrain.workflow.stages.train import (
    _prepare_training_dataset,
    finalize_train_stage,
    run_train_stage,
)
from NepTrain.workflow.state import (
    CommittedStage,
    PauseReason,
    StageName,
    StageRun,
    TaskItem,
    WorkflowError,
    WorkflowRunState,
)
from NepTrain.workflow.workspace import WorkflowWorkspace


def _labeled_al_frames(count: int = 3, *, seed: int = 19) -> list[Atoms]:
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


def _build_project(
    seed_dir: Path,
    *,
    workflow_id: str = "r4-wf",
    labeling_backend: str = "vasp",
    prod_steps: int = 80,
    temperature_path: list[float] | None = None,
    max_extra_selected: int = 0,
    novelty: float | str = 0.3,
    target_overrides: dict[str, Any] | None = None,
    route_id: str = "r1",
    seed_atoms_list: list[Atoms] | None = None,
) -> Path:
    seed_dir.mkdir(parents=True, exist_ok=True)
    write_extxyz(seed_dir / "train.xyz", _labeled_al_frames(3))
    sdir = seed_dir / "structures"
    sdir.mkdir(exist_ok=True)
    write_extxyz(
        sdir / "al.xyz",
        seed_atoms_list or [bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))],
    )
    (seed_dir / "nep.in").write_text("type 1 Al\nversion 4\ngeneration 10\n", encoding="utf-8")
    (seed_dir / "md.in").write_text("# md\n", encoding="utf-8")

    labeling_cfg: dict[str, Any] = {"backend": labeling_backend}
    if labeling_backend == "vasp":
        (seed_dir / "INCAR").write_text("ENCUT = 400\nKSPACING = 0.2\n", encoding="utf-8")
        pot_root = seed_dir / "potpaw"
        (pot_root / "Al").mkdir(parents=True, exist_ok=True)
        (pot_root / "Al" / "POTCAR").write_text(
            "PAW_PBE Al 04Jan2001\nTITEL = PAW_PBE Al 04Jan2001\nVRHFIN =Al: s2p1\n",
            encoding="utf-8",
        )
        pin_vasp_resources(pot_root, output_path=seed_dir / "vasp-resources.json", elements=["Al"])
        labeling_cfg.update(
            {
                "input_path": "./INCAR",
                "resource_path": str(pot_root),
                "potcar_manifest_path": "./vasp-resources.json",
                "kpoint_mode": "kspacing",
                "kspacing": 0.2,
            }
        )
    elif labeling_backend == "mace":
        model_f = seed_dir / "teacher.model"
        model_f.write_text("dummy-mace-model\n", encoding="utf-8")
        labeling_cfg.update({"model_path": "./teacher.model"})

    target_cfg: dict[str, Any] = {"executor": "process"}
    if target_overrides:
        target_cfg.update(target_overrides)

    temps = temperature_path or [300.0]
    proj_yaml = seed_dir / "project.yaml"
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
                        "id": route_id,
                        "structures": ["./structures/al.xyz"],
                        "template_path": "./md.in",
                        "conditions": {
                            "temperature_path": temps,
                            "production_temperatures": temps,
                        },
                        "progression": {
                            "steps": {"production_ready": prod_steps},
                            "replicas": {"production_ready": 1},
                        },
                    }
                ],
                "selection": {
                    "max_selected": 4,
                    "max_extra_selected": max_extra_selected,
                    "novelty": novelty,
                },
            },
            "labeling": labeling_cfg,
            "workflow": {"id": workflow_id, "max_model_generations": 4, "seed": 7},
            "execution": {"default_target": "local", "targets": {"local": target_cfg}},
        },
        proj_yaml,
    )
    return proj_yaml


# ---------------------------------------------------------------------------
# 1. [P1] Evaluate keeps revoked certificate revoked after failed retest MD
# ---------------------------------------------------------------------------


def test_certification_uses_current_seeds_and_keeps_retired_history(tmp_path: Path):
    seed = bulk("Al", "fcc", a=4.05)
    seed.set_array("spin", np.array([[0.0, 0.0, 1.0]]))
    project = _build_project(tmp_path, seed_atoms_list=[seed], temperature_path=[300, 900])
    cfg = load_project_config(project)
    _, previous = plan_generation_attempts(cfg, generation=1)
    history = {sid: rec.to_dict() for sid, rec in previous.items()}

    seed.arrays["spin"] *= 0.5
    write_extxyz(Path(cfg.sampling.routes[0].structures[0]), [seed])
    planned, progress = plan_generation_attempts(cfg, generation=2, history=history)
    current = sorted(progress.keys() - previous.keys(), key=lambda sid: progress[sid].temperature)
    assert len(current) == 2
    assert {a.scenario_id for a in planned} == {current[0]}
    for sid in current:
        progress[sid] = replace(progress[sid], level_index=4, certified_model_sha256="model")
    assert all_active_scenarios_production_ready(progress, cfg)
    assert {sid: progress[sid].to_dict() for sid in previous} == history

    del progress[current[1]]
    assert not all_active_scenarios_production_ready(progress, cfg)
    assert all_active_scenarios_production_ready(progress, cfg, muted_scenarios=[current[1]])
    assert not all_active_scenarios_production_ready(progress, cfg, muted_scenarios=current)


def test_r4_1_revoked_cert_stays_revoked_in_evaluate_after_md_failure(tmp_path: Path):
    proj_yaml = _build_project(tmp_path / "seed", prod_steps=80)
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg80 = load_project_config(ws.project_file)
    route80 = cfg80.sampling.routes[0]

    # Gen 1 certified at 80 steps
    plan1, prog1 = plan_generation_attempts(cfg80, generation=1, history={})
    sid = plan1[0].scenario_id
    prog1[sid] = replace(
        prog1[sid],
        level_index=4,
        certified_model_sha256="sha_g1",
        certified_replicas=1,
        certified_steps=80,
        certified_route_fingerprint=route_fingerprint(route80),
    )
    g1_mat = atomic_write_json(
        ws.stage_dir(1, StageName.EVALUATE) / "maturity.json",
        {
            "generation": 1,
            "production_ready": True,
            "scenarios": {k: v.to_dict() for k, v in prog1.items()},
        },
    )

    # Raise production_ready steps 80 -> 8000 for Gen 2
    raw8000 = cfg80.to_dict()
    raw8000["sampling"]["routes"][0]["progression"]["steps"]["production_ready"] = 8000
    cfg8000 = ProjectConfig.from_mapping(raw8000)

    model_path = ws.stage_dir(2, StageName.TRAIN) / "active_nep.txt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text('{"noise_scale": 0.01}\n', encoding="utf-8")

    # Gen 2 explore runs 8000-step retest -> MD FAILS!
    class _FailMdRuntime(ToyRuntime):
        def run_md_attempt(self, *, work_dir, steps, **kwargs):
            work_dir.mkdir(parents=True, exist_ok=True)
            return {
                "completed": False,
                "trajectory_file": None,
                "failure_reason": "bond_explosion",
                "requested_steps": steps,
            }

    explore_ctx = StageContext(
        workspace=ws,
        config=cfg8000,
        runtime=_FailMdRuntime(),
        generation=2,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={"maturity": g1_mat},
        previous_signals={},
        current_artifacts={"active_model": model_path},
    )
    exp_out = run_explore_stage(explore_ctx)

    # Gen 2 evaluate runs after failed MD (0 labeled frames)
    labeled_empty = write_extxyz(ws.stage_dir(2, StageName.LABEL) / "labeled.xyz", [])
    sel_rep = atomic_write_json(
        ws.stage_dir(2, StageName.SELECT) / "report.json", {"novelty_converged": False}
    )
    eval_ctx = StageContext(
        workspace=ws,
        config=cfg8000,
        runtime=ToyRuntime(),
        generation=2,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={"maturity": g1_mat},
        previous_signals={},
        current_artifacts={
            "active_model": model_path,
            "labeled": labeled_empty,
            "select_report": sel_rep,
            "attempts": exp_out.artifacts["attempts"],
            "maturity_baseline": exp_out.artifacts["maturity_baseline"],
        },
    )
    eval_out = run_evaluate_stage(eval_ctx)
    mat2 = json.loads(eval_out.artifacts["maturity"].read_text(encoding="utf-8"))
    assert mat2["production_ready"] is False
    sc2 = mat2["scenarios"][sid]
    assert sc2["certified_model_sha256"] is None
    assert sc2["level_index"] < 4
    assert sc2["consecutive_failures"] == 1  # Incremented ONCE, NOT double-counted!


# ---------------------------------------------------------------------------
# 2. [P1] Model SHA binding prevents cross-model accuracy carry-forward & reuses unchanged model
# ---------------------------------------------------------------------------


def test_r4_2_model_sha_binding_and_unchanged_training_reuse(tmp_path: Path):
    # 2a. Zero-new-label assessment refuses to carry forward Model A's pass onto Model B
    conv = ConvergenceConfig(
        acquisition_max_rmse={"energy_rmse": 0.05},
        consecutive_generations=1,
    )
    prev_signals_a = {
        "config_revision": 1,
        "streak": 1,
        "acquisition_accepted": True,
        "evaluated_model_sha256": "a" * 64,
    }
    res_wrong_model = assess_new_labels(
        [],
        model="model_b",
        predict_fn=lambda *a, **k: {},
        convergence=conv,
        previous_signals=prev_signals_a,
        novelty_converged=True,
        production_ready=True,
        all_md_completed=True,
        config_revision=1,
        model_sha256="b" * 64,
    )
    assert res_wrong_model.converged is False
    assert res_wrong_model.acquisition_accepted is False
    assert res_wrong_model.streak == 0

    res_same_model = assess_new_labels(
        [],
        model="model_a",
        predict_fn=lambda *a, **k: {},
        convergence=conv,
        previous_signals=prev_signals_a,
        novelty_converged=True,
        production_ready=True,
        all_md_completed=True,
        config_revision=1,
        model_sha256="a" * 64,
    )
    assert res_same_model.converged is True
    assert res_same_model.evaluated_model_sha256 == "a" * 64

    # 2b. Identical training data & settings across G1 -> G2 reuses active model without retraining!
    proj_yaml = _build_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    train_calls = 0

    class _CountingRuntime(ToyRuntime):
        def train(self, **kwargs):
            nonlocal train_calls
            train_calls += 1
            return super().train(**kwargs)

    rt = _CountingRuntime()
    ctx1 = StageContext(
        workspace=ws,
        config=cfg,
        runtime=rt,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={},
    )
    out1 = run_train_stage(ctx1)
    assert train_calls == 1

    ctx2 = StageContext(
        workspace=ws,
        config=cfg,
        runtime=rt,
        generation=2,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={
            "dataset_train": out1.artifacts["train_xyz"],
            "active_model": out1.artifacts["active_model"],
        },
        previous_signals={
            "previous_training_fingerprint": out1.metrics["training_input_fingerprint"],
            "previous_candidate_activated": True,
        },
        current_artifacts={},
    )
    out2 = run_train_stage(ctx2)
    assert train_calls == 1  # Reused without invoking runtime.train a second time!
    assert out2.metrics["reused_active_model"] is True
    assert out2.metrics["active_model_sha256"] == out1.metrics["active_model_sha256"]


# ---------------------------------------------------------------------------
# 3. [P1] ABACUS explicit k-point mode strips template kspacing and writes KPT
# ---------------------------------------------------------------------------


def test_r4_3_abacus_explicit_kpoints_strips_kspacing_and_writes_kpt(tmp_path: Path):
    case_dir = tmp_path / "abacus_case"
    case_dir.mkdir()
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    (res_dir / "Fe.upf").write_text("UPF", encoding="utf-8")
    fe = Atoms("Fe", positions=[[0.0, 0.0, 0.0]], cell=[2.0, 2.0, 2.0], pbc=True)

    render_abacus_case(
        case_dir,
        fe,
        {"calculation": "scf", "basis_type": "pw", "kspacing": "0.2"},
        resource_dir=res_dir,
        pp_files={"Fe": "Fe.upf"},
        orb_files={},
        use_gamma=True,
        kpoint_mode="explicit",
        kspacing=None,
        ka=(4, 4, 4),
        resource_provenance={},
    )
    input_text = (case_dir / "INPUT").read_text(encoding="utf-8")
    assert "kspacing" not in input_text.lower()
    kpt_file = case_dir / "KPT"
    assert kpt_file.is_file()
    assert "2 2 2" in kpt_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4 & 18. [P1/P2] Manual MD pressure/ensemble/template check + target MPI & custom lmp
# ---------------------------------------------------------------------------


def test_r4_4_and_18_manual_md_pressure_npt_ensemble_and_target_mpi_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # CLI accepts --pressure-gpa and --ensemble npt (and rejects ambiguous --pressure)
    parser = build_parser()
    args = parser.parse_args(
        ["md", "in.xyz", "--model", "nep.txt", "--pressure-gpa", "8", "--ensemble", "npt", "-o", "out.xyz"]
    )
    assert args.ensemble == "npt"
    assert args.pressure_gpa == pytest.approx(8.0)

    s_file = tmp_path / "al.xyz"
    m_file = tmp_path / "nep.txt"
    write_extxyz(s_file, [bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))])
    m_file.write_text("nep4 1 Al\n", encoding="utf-8")

    # Non-zero pressure with explicit ensemble="nvt" MUST fail with actionable error!
    with pytest.raises(ManualTaskError, match="Non-zero pressure"):
        run_manual_md(
            s_file,
            model_file=m_file,
            output_path=tmp_path / "bad.xyz",
            backend="lammps",
            pressure_gpa=8.0,
            ensemble="nvt",
        )

    # Non-zero pressure with default ensemble switches to NPT and passes real 80,000 bar + target mpi_ranks=8 + NEPTRAIN_LMP_COMMAND!
    monkeypatch.setenv("NEPTRAIN_LMP_COMMAND", "/opt/custom/lmp_kk")
    monkeypatch.setenv("NEPTRAIN_MPIEXEC", "srun")
    captured_req: list[MdRequest] = []
    rendered_lmp: list[str] = []
    captured_cmd: list[list[str]] = []

    class _FakeModelInfo:
        elements = ("Al",)

        def supports(self, cap: str) -> bool:
            return False

    def _capture_lammps_subprocess(cmd, cwd, **kwargs):
        captured_cmd.append(list(cmd))
        rendered_lmp.append((Path(cwd) / "lammps.in").read_text(encoding="utf-8"))
        raise RuntimeError("stop-after-render")

    monkeypatch.setattr("nep_adapters.inspect_model", lambda *_a, **_k: _FakeModelInfo())
    monkeypatch.setattr("NepTrain.backends.md.lammps.subprocess.run", _capture_lammps_subprocess)
    monkeypatch.setattr("NepTrain.backends.md.lammps.resolve_backend", lambda *_a, **_k: "cpu")

    # Capture MdRequest first, then let real run_md -> run_lammps render the LAMMPS input!
    from NepTrain.backends.md.run import run_md as real_run_md

    def _spy_run_md(req: MdRequest, backend: str) -> MdResult:
        captured_req.append(req)
        return real_run_md(req, backend)

    monkeypatch.setattr("NepTrain.backends.dispatch.run_md", _spy_run_md)
    local_target = ExecutionTarget.from_mapping("local", {"executor": "process", "mpi_ranks": 8})
    with pytest.raises(Exception, match="stop-after-render"):
        run_manual_md(
            s_file,
            model_file=m_file,
            output_path=tmp_path / "npt.xyz",
            backend="lammps",
            pressure_gpa=8.0,
            steps=100,
            target=local_target,
        )
    assert captured_req
    assert captured_req[0].ensemble == "npt"
    assert captured_req[0].mpi_ranks == 8
    assert captured_req[0].lmp_command == "/opt/custom/lmp_kk"
    assert captured_req[0].mpiexec == "srun"
    assert captured_cmd and captured_cmd[0][:4] == ["srun", "-np", "8", "/opt/custom/lmp_kk"]
    assert rendered_lmp
    assert "npt" in rendered_lmp[0].lower()
    assert "80000" in rendered_lmp[0]

    # Remote async payload also preserves ensemble & mpi_ranks into manual worker!
    captured_worker_req: list[MdRequest] = []

    def _fake_worker_run_md(req: MdRequest, backend: str) -> MdResult:
        captured_worker_req.append(req)
        write_extxyz(req.output_file, [req.atoms])
        return MdResult(backend=backend, trajectory=req.output_file, run_directory=req.output_dir, completed=True)

    monkeypatch.setattr("NepTrain.backends.dispatch.run_md", _fake_worker_run_md)
    md_bundle = build_task_bundle(
        tmp_path / "worker_md",
        kind="md",
        payload={
            "backend": "lammps",
            "temperatures": [300.0],
            "pressure_gpa": 8.0,
            "ensemble": "npt",
            "steps": 100,
            "mpi_ranks": 8,
        },
        input_files={"structures.xyz": s_file, "nep.txt": m_file},
    )
    assert run_manual_worker(md_bundle.bundle_dir) == 0
    assert captured_worker_req and captured_worker_req[0].ensemble == "npt"
    assert captured_worker_req[0].mpi_ranks == 8


# ---------------------------------------------------------------------------
# 5. [P1] Broken parent + candidate exceeding limits pauses IMMEDIATELY (never hands broken parent to MD)
# ---------------------------------------------------------------------------


def test_r4_5_broken_parent_and_bad_candidate_pauses_immediately(tmp_path: Path):
    proj_yaml = _build_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    raw = load_project_config(ws.project_file).to_dict()
    raw["workflow"]["activation_guard"] = {"mode": "balanced", "max_consecutive_rollbacks": 3}
    raw["workflow"]["convergence"] = {"acquisition_max_rmse": {"energy_rmse": 0.05}}
    cfg = ProjectConfig.from_mapping(raw)

    parent_model = tmp_path / "broken_parent.txt"
    cand_model = tmp_path / "bad_cand.txt"
    parent_model.write_text("broken\n", encoding="utf-8")
    cand_model.write_text("bad\n", encoding="utf-8")
    anchors = write_extxyz(tmp_path / "anchors.xyz", _labeled_al_frames(2))
    train_xyz = write_extxyz(tmp_path / "train.xyz", _labeled_al_frames(2))

    class _BrokenParentRuntime(ToyRuntime):
        def predict(self, model_file, frames, inference_backend="auto"):
            if Path(model_file) == parent_model:
                raise RuntimeError("corrupted parent model")
            return {
                "energy": [float(f.get_potential_energy()) + 100.0 * len(f) for f in frames],
                "forces": [np.asarray(f.get_forces(), dtype=float) for f in frames],
                "virial": [np.asarray(f.info["virial"], dtype=float) / len(f) for f in frames],
            }

    ctx = StageContext(
        workspace=ws,
        config=cfg,
        runtime=_BrokenParentRuntime(),
        generation=2,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={"active_model": parent_model, "anchors": anchors},
        previous_signals={},
        current_artifacts={},
        consecutive_rollbacks=0,
    )
    out = finalize_train_stage(
        ctx,
        stage_dir=ws.stage_dir(2, StageName.TRAIN),
        train_xyz=train_xyz,
        train_sha=file_sha256(train_xyz),
        candidate_model_path=cand_model,
        trained_ckpt=None,
        train_metrics={},
    )
    assert out.metrics["candidate_activated"] is False
    assert out.pause_reason == PauseReason.ACTIVATION_REGRESSION.value


# ---------------------------------------------------------------------------
# 6. [P1] Virial & mforce outlier frames caught by max_outlier_fraction
# ---------------------------------------------------------------------------


def test_r4_6_virial_and_mforce_outlier_frames_caught_by_convergence():
    frames = _labeled_al_frames(100, seed=101)
    pred_e = [float(f.get_potential_energy()) for f in frames]
    pred_f = [np.asarray(f.get_forces(), dtype=float) for f in frames]
    pred_v = [np.asarray(f.info["virial"], dtype=float) / len(f) for f in frames]
    # Perturb ONLY frame 0 virial by +5.0 eV/atom on all 9 components -> overall RMSE = 0.5 <= 1.0,
    # while outlier fraction = 1/100 = 0.01 > 0.005!
    pred_v[0] = pred_v[0] + 5.0

    conv = ConvergenceConfig(
        acquisition_max_rmse={"virial_rmse": 1.0},
        max_outlier_fraction=0.005,
    )
    res = assess_new_labels(
        frames,
        model="m",
        predict_fn=lambda *a, **k: {"energy": pred_e, "forces": pred_f, "virial": pred_v},
        convergence=conv,
        production_ready=True,
    )
    assert res.metrics["virial_rmse"] == pytest.approx(0.5, abs=1e-6)
    assert res.observable_outlier_fractions["virial"] == pytest.approx(0.01)
    assert res.outlier_fraction is not None and res.outlier_fraction >= 0.01
    assert res.converged is False


# ---------------------------------------------------------------------------
# 7. [P1] Contradictory labels in initial dataset caught BEFORE training starts
# ---------------------------------------------------------------------------


def test_r4_7_contradictory_labels_rejected_before_training_and_consistent_weight_allowed(
    tmp_path: Path,
):
    base = _labeled_al_frames(1, seed=71)[0]
    e0 = float(base.get_potential_energy())
    f0 = np.asarray(base.get_forces(), dtype=float)
    v0 = np.asarray(base.info["virial"], dtype=float)

    bad_dup = base.copy()
    bad_dup.calc = SinglePointCalculator(bad_dup, energy=e0 + 20.0, forces=f0)
    bad_dup.info["virial"] = v0
    bad_train = write_extxyz(tmp_path / "bad_train.xyz", [base, bad_dup])

    # 7a. Real training backend preflight rejects contradictory initial dataset
    with pytest.raises(TrainingError, match="conflicting"):
        _validate_training_data(bad_train)

    # 7b. Workflow train stage assembly rejects contradictory initial dataset before training
    proj_yaml = _build_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    write_extxyz(Path(cfg.training.initial_path), [base, bad_dup])
    ctx = StageContext(
        workspace=ws,
        config=cfg,
        runtime=ToyRuntime(),
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={},
    )
    with pytest.raises(ScientificDataError, match="conflicting"):
        _prepare_training_dataset(ctx, ws.stage_dir(1, StageName.TRAIN))

    # 7c. Consistent weighted duplicate passes both backend preflight and workflow assembly
    good_dup = base.copy()
    good_dup.calc = SinglePointCalculator(good_dup, energy=e0, forces=f0)
    good_dup.info["virial"] = v0
    good_dup.info["Weight"] = 5.0
    good_train = write_extxyz(tmp_path / "good_train.xyz", [base, good_dup])
    _validate_training_data(good_train)
    write_extxyz(Path(cfg.training.initial_path), [base, good_dup])
    txyz, _sha, cnt = _prepare_training_dataset(ctx, ws.stage_dir(1, StageName.TRAIN))
    assert cnt == 2
    assert any(float(f.info.get("Weight", 1.0)) == pytest.approx(5.0) for f in read_structures(txyz))


# ---------------------------------------------------------------------------
# 8. [P1] Teacher workflow with max_extra_selected > 0 keeps production certification True
# ---------------------------------------------------------------------------


def test_r4_8_teacher_workflow_extra_selection_does_not_block_certification(tmp_path: Path):
    for extra_budget in (0, 1):
        proj_yaml = _build_project(
            tmp_path / f"seed_mace_{extra_budget}",
            labeling_backend="mace",
            max_extra_selected=extra_budget,
            novelty=0.1,
        )
        wf_dir = tmp_path / f"wf_mace_{extra_budget}"
        prepare_workflow(proj_yaml, output_dir=wf_dir)
        ws = WorkflowWorkspace(wf_dir)
        cfg = load_project_config(ws.project_file)

        cand = _labeled_al_frames(1, seed=88)[0]
        cand.info["neptrain_label_backend"] = "mace"
        cand.info["attempt_id"] = "g001-0001"
        cand.info["scenario_attempt_id"] = "g001-0001"
        cand.info["scenario_id"] = "sc1"
        cand.info["route_id"] = "r1"
        train_xyz = write_extxyz(ws.stage_dir(1, StageName.TRAIN) / "train.xyz", [cand])
        cand_xyz = write_extxyz(ws.stage_dir(1, StageName.EXPLORE) / "candidates.xyz", [cand])
        model_path = ws.stage_dir(1, StageName.TRAIN) / "active_nep.txt"
        model_path.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")

        sel_ctx = StageContext(
            workspace=ws,
            config=cfg,
            runtime=ToyRuntime(),
            generation=1,
            generation_kind="acquisition",
            config_revision=1,
            previous_artifacts={},
            previous_signals={},
            current_artifacts={
                "candidates": cand_xyz,
                "train_xyz": train_xyz,
                "active_model": model_path,
            },
        )
        sel_out = run_select_stage(sel_ctx)
        assert sel_out.metrics["selected_count"] == 0

        # Evaluate at production_ready level -> BOTH extra=0 and extra=1 MUST certify!
        plan1, prog1 = plan_generation_attempts(cfg, generation=1, history={})
        sid = plan1[0].scenario_id
        prog1[sid].level_index = 3
        att_id = plan1[0].attempt_id
        # Align attempt_id in candidates if coverage was generated
        base_mat = atomic_write_json(
            ws.stage_dir(1, StageName.EXPLORE) / "maturity_baseline.json",
            {"generation": 1, "scenarios": {k: v.to_dict() for k, v in prog1.items()}},
        )
        attempts_json = atomic_write_json(
            ws.stage_dir(1, StageName.EXPLORE) / "attempts.json",
            {
                "generation": 1,
                "attempts": [{**plan1[0].to_dict(), "completed": True, "requested_steps": 80}],
            },
        )
        labeled_empty = write_extxyz(ws.stage_dir(1, StageName.LABEL) / "labeled.xyz", [])
        eval_arts: dict[str, Path] = {
            "active_model": model_path,
            "labeled": labeled_empty,
            "select_report": sel_out.artifacts["select_report"],
            "attempts": attempts_json,
            "maturity_baseline": base_mat,
        }
        if "coverage" in sel_out.artifacts:
            eval_arts["coverage"] = sel_out.artifacts["coverage"]
        eval_ctx = StageContext(
            workspace=ws,
            config=cfg,
            runtime=ToyRuntime(),
            generation=1,
            generation_kind="acquisition",
            config_revision=1,
            previous_artifacts={},
            previous_signals={},
            current_artifacts=eval_arts,
        )
        eval_out = run_evaluate_stage(eval_ctx)
        assert eval_out.metrics["production_ready"] is True, f"failed for max_extra_selected={extra_budget}"


# ---------------------------------------------------------------------------
# 9. [P2] Strain-route near-neighbor DFT labels provide coverage (local & worker)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loading", ["explicit", "route", "template"])
def test_r4_9_strain_route_seeds_enable_near_neighbor_dft_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loading
):
    seed_cell = bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))
    seed_cell.info["phase"] = "fcc"
    route_id = "custom" if loading == "template" else "fcc_tension"
    proj_yaml = _build_project(
        tmp_path / "seed_strain",
        labeling_backend="vasp",
        route_id=route_id,
        novelty=0.3,
        seed_atoms_list=[seed_cell],
    )
    if loading == "template":
        (proj_yaml.parent / "md.in").write_text("fix path all deform 1 x erate 0.005 remap x\n")
    wf_dir = tmp_path / "wf_strain"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    route = cfg.sampling.routes[0]
    rfp = route_fingerprint(route)
    ssid = structure_id(seed_cell)

    base_ctx = StageContext(
        workspace=ws,
        config=cfg,
        runtime=ToyRuntime(),
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={},
    )
    dft_backend, dft_protocols = _dft_protocol_context(base_ctx)

    # Create 2 strained DFT reference frames from 2 independent sources + 4 strained candidates
    def _strained_frame(dx: float, *, step: int, source_tag: str, is_ref: bool) -> Atoms:
        f = seed_cell.copy()
        f.set_cell(f.cell @ np.diag([1.05, 1.0, 1.0]), scale_atoms=True)
        f.positions[0, 0] += dx
        f.info["route_id"] = route_id
        f.info["route_fingerprint"] = "historical-" + rfp
        f.info["scenario_structure_id"] = ssid
        f.info["phase"] = "fcc"
        if loading == "explicit":
            f.info["loading_branch"] = "uniaxial_x"
        f.info["md_step"] = step
        f.info["frame_step"] = step
        if is_ref:
            e, forces, vir = ToyRuntime._true_energy_and_forces(f)
            f.calc = SinglePointCalculator(f, energy=e, forces=forces)
            f.info["virial"] = vir
            f.info["neptrain_label_origin"] = "dft"
            f.info["neptrain_label_backend"] = dft_backend
            f.info["neptrain_dft_protocol_sha256"] = dft_protocols[0]
            f.info["scenario_attempt_id"] = source_tag
        else:
            f.info["attempt_id"] = "att_strain"
            f.info["scenario_attempt_id"] = "att_strain"
        return f

    refs = [
        _strained_frame(0.01, step=10, source_tag="src_A", is_ref=True),
        _strained_frame(0.02, step=20, source_tag="src_B", is_ref=True),
    ]
    cands = [
        _strained_frame(0.10 + 0.01 * i, step=100 * (i + 1), source_tag="att_strain", is_ref=False)
        for i in range(4)
    ]

    train_xyz = write_extxyz(ws.stage_dir(1, StageName.TRAIN) / "train.xyz", refs)
    cand_xyz = write_extxyz(ws.stage_dir(1, StageName.EXPLORE) / "candidates.xyz", cands)
    model_path = ws.stage_dir(1, StageName.TRAIN) / "active_nep.txt"
    model_path.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")

    # Descriptor map: refs at [0, 0] (src_A) and [2, 0] (src_B) -> std=1.0, so
    # normalized distance for cands at [0.2, 0] (near src_A) and [1.8, 0] (near src_B) is exactly 0.2 < 0.3!
    desc_map = {
        structure_id(refs[0]): np.array([0.0, 0.0]),
        structure_id(refs[1]): np.array([2.0, 0.0]),
        structure_id(cands[0]): np.array([0.2, 0.0]),
        structure_id(cands[1]): np.array([0.2, 0.0]),
        structure_id(cands[2]): np.array([1.8, 0.0]),
        structure_id(cands[3]): np.array([1.8, 0.0]),
    }

    def _fake_desc(frames, **kwargs):
        return np.vstack([desc_map[structure_id(f)] for f in frames])

    class _DetRuntime(ToyRuntime):
        def descriptors(self, model_file, frames, **kwargs):
            return _fake_desc(frames)

    # Local select
    sel_ctx = replace(
        base_ctx,
        runtime=_DetRuntime(),
        current_artifacts={
            "candidates": cand_xyz,
            "train_xyz": train_xyz,
            "active_model": model_path,
        },
    )
    local_out = run_select_stage(sel_ctx)
    cov_local = TrajectoryCoverage(
        local_out.artifacts["coverage"], model=file_sha256(model_path)
    )
    assert cov_local.strain.all() and all(cov_local.loading)
    assert np.all(np.isfinite(cov_local.distance))
    assert cov_local.summary(cov_local.attempts["att_strain"])["covered"] is True

    # Distributed select worker via controller._prepare_stage_run(SELECT)
    monkeypatch.setattr("NepTrain.workflow.stage_worker.compute_structure_descriptors", _fake_desc)
    ctrl = WorkflowController(ws)
    train_xyz.chmod(0o444)
    def unexpected_controller_read(*args, **kwargs):
        pytest.fail("controller parsed a published selection input")
    monkeypatch.setattr("NepTrain.workflow.controller.read_structures", unexpected_controller_read)
    run = ctrl._prepare_stage_run(sel_ctx, StageName.SELECT)
    assert isinstance(run, StageRun)
    inputs = Path(run.tasks[0].bundle_dir) / "inputs"
    assert (inputs / "candidates.xyz").samefile(cand_xyz)
    assert (inputs / "train.xyz").samefile(train_xyz)
    assert not (cand_xyz.stat().st_mode & 0o222)
    assert run_stage_worker(run.tasks[0].bundle_dir) == 0
    _wdata, warts = load_task_result(run.tasks[0].bundle_dir)
    cov_worker = TrajectoryCoverage(warts["coverage"], model=file_sha256(model_path))
    assert cov_worker.strain.all() and all(cov_worker.loading)
    assert np.all(np.isfinite(cov_worker.distance))
    assert cov_worker.summary(cov_worker.attempts["att_strain"])["covered"] is True


# ---------------------------------------------------------------------------
# 10. [P2] Fractional temperatures get distinct scenario IDs & run directories
# ---------------------------------------------------------------------------


def test_r4_10_fractional_temperatures_have_distinct_scenarios_and_dirs(tmp_path: Path):
    proj_yaml = _build_project(tmp_path / "seed_frac", temperature_path=[300.1, 300.4])
    cfg = load_project_config(proj_yaml)
    plan1, prog1 = plan_generation_attempts(cfg, generation=1, history={})
    assert len(prog1) == 2
    sids = sorted(prog1.keys())
    assert sids[0] != sids[1]
    assert any("T300.1" in s for s in sids)
    assert any("T300.4" in s for s in sids)

    # Unlock 300.4 by passing smoke_passed on 300.1 -> verify distinct display_name dirs!
    sid1 = plan1[0].scenario_id
    prog1[sid1].level_index = 1
    plan2, _ = plan_generation_attempts(
        cfg, generation=2, history={k: v.to_dict() for k, v in prog1.items()}
    )
    displays = {a.display_name for a in plan2}
    assert len(displays) == 2
    assert any("T300.1" in d for d in displays)
    assert any("T300.4" in d for d in displays)


# ---------------------------------------------------------------------------
# 11. [P1] Distinct workflow instances have distinct Slurm tags & isolated remote dirs
# ---------------------------------------------------------------------------


def test_r4_11_workflow_instance_isolation_slurm_tags_and_remote_dirs(tmp_path: Path):
    # 11a. Similar names `experiment_alpha` and `experiment_beta` MUST NOT collide on job_name!
    p_a = _build_project(
        tmp_path / "seed_a",
        workflow_id="experiment_alpha",
        target_overrides={"executor": "slurm", "host": "hpc.example", "work_root": "/scratch"},
    )
    p_b = _build_project(
        tmp_path / "seed_b",
        workflow_id="experiment_beta",
        target_overrides={"executor": "slurm", "host": "hpc.example", "work_root": "/scratch"},
    )
    wf_a = tmp_path / "wf_a"
    wf_b = tmp_path / "wf_b"
    prepare_workflow(p_a, output_dir=wf_a)
    prepare_workflow(p_b, output_dir=wf_b)

    # Also test IDENTICAL YAML prepared into two independent workspaces -> distinct remote dirs!
    wf_a2 = tmp_path / "wf_a2"
    prepare_workflow(p_a, output_dir=wf_a2)

    ws_a = WorkflowWorkspace(wf_a)
    ws_b = WorkflowWorkspace(wf_b)
    ws_a2 = WorkflowWorkspace(wf_a2)
    assert ws_a.state_store.load_state().instance_id != ws_b.state_store.load_state().instance_id
    assert ws_a.state_store.load_state().instance_id != ws_a2.state_store.load_state().instance_id

    seen_tags: list[str] = []
    seen_remote_cmds: list[str] = []

    class _SpySlurm:
        def launch(self, bundle_dir, *, worker_command, memory_tier=0, job_name=None):
            seen_tags.append(str(job_name))
            seen_remote_cmds.append(str(worker_command))
            return TaskHandle(
                task_id=Path(bundle_dir).name,
                executor="slurm",
                target_name="local",
                local_bundle=str(bundle_dir),
                job_id="555",
            )

        def inspect_many(self, handles):
            return {h.task_id: TaskStatus("running") for h in handles}

    for ws in (ws_a, ws_b, ws_a2):
        st = ws.state_store.load_state()
        st.run_state = WorkflowRunState.RUNNING.value
        ws.state_store.save_state(st)
        WorkflowController(ws, executor_factory=lambda _t: _SpySlurm()).step()

    assert len(set(seen_tags)) == 3  # All 3 job_names strictly unique!
    assert seen_remote_cmds[0] != seen_remote_cmds[2]  # Identical YAML -> distinct remote dirs!


# ---------------------------------------------------------------------------
# 12. [P1] Stop/poll cancels on PINNED submission target (not edited target)
# ---------------------------------------------------------------------------


def test_r4_12_cancel_targets_pinned_submission_cluster_after_target_edit(tmp_path: Path):
    proj_yaml = _build_project(
        tmp_path / "seed_pin",
        target_overrides={"executor": "slurm", "host": "cluster-a.example", "work_root": "/a"},
    )
    wf_dir = tmp_path / "wf_pin"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    st = ws.state_store.load_state()
    st.run_state = WorkflowRunState.RUNNING.value
    ws.state_store.save_state(st)

    cancelled_hosts: list[tuple[str | None, str]] = []

    class _HostAwareExec:
        def __init__(self, target: ExecutionTarget) -> None:
            self.target = target

        def launch(self, bundle_dir, *, worker_command, memory_tier=0, job_name=None):
            return TaskHandle(
                task_id=Path(bundle_dir).name,
                executor="slurm",
                target_name=self.target.name,
                local_bundle=str(bundle_dir),
                job_id="900",
                host=self.target.host,
            )

        def inspect_many(self, handles):
            return {h.task_id: TaskStatus("running") for h in handles}

        def cancel_many(self, handles):
            for h in handles:
                cancelled_hosts.append((self.target.host, str(h.job_id)))
            return {h.task_id: TaskStatus("cancelled") for h in handles}

    ctrl = WorkflowController(ws, executor_factory=lambda t: _HostAwareExec(t))
    ctrl.step()  # Submits job 900 to cluster-a.example

    # User edits project.yaml: points target `local` from cluster-a -> cluster-b!
    raw = load_project_config(ws.project_file).to_dict()
    raw["execution"]["targets"]["local"]["host"] = "cluster-b.example"
    save_project_config(raw, ws.project_file)

    ctrl2 = WorkflowController(ws, executor_factory=lambda t: _HostAwareExec(t))
    ctrl2.cancel_active_jobs()
    assert cancelled_hosts == [("cluster-a.example", "900")]


# ---------------------------------------------------------------------------
# 13. [P1] No missed jobs on restart-ahead / stop-while-submitting / squeue-fail+empty-sacct
# ---------------------------------------------------------------------------


def test_r4_13_restart_ahead_blocked_stop_reconciles_submitting_and_squeue_fail_raises(
    tmp_path: Path,
):
    # 13a. squeue failure + empty sacct MUST raise ExecutionError (not return None!)
    class _SqueueFailTransport:
        def run(self, argv, *, check=False, **kwargs):
            if argv[0] == "squeue":
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr="slurmctld down")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    sched = SlurmScheduler(_SqueueFailTransport())  # type: ignore[arg-type]
    with pytest.raises(ExecutionError, match="squeue failed"):
        sched.find_job_by_name("nep-test-job")

    # 13b. restart --from select while explore is active/uncommitted MUST be refused & keep job 777!
    proj_yaml = _build_project(
        tmp_path / "seed_r13",
        target_overrides={"executor": "slurm", "partition": "cpu"},
    )
    wf_dir = tmp_path / "wf_r13"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    ledger = ws.state_store.load_ledger()
    rec1 = ledger.ensure_generation(1)
    rec1.stages[StageName.TRAIN.value] = CommittedStage(stage="train")
    ws.state_store.save_ledger(ledger)
    st = ws.state_store.load_state()
    st.current_generation = 1
    st.current_stage = StageName.EXPLORE.value
    st.active_run = StageRun(
        generation=1,
        stage=StageName.EXPLORE.value,
        tasks=[
            TaskItem(
                item_id="att1",
                display_name="att1",
                target_name="local",
                bundle_dir=str(tmp_path),
                status="running",
                handle=TaskHandle("att1", "slurm", "local", str(tmp_path), job_id="777").to_dict(),
            )
        ],
    )
    ws.state_store.save_state(st)
    with pytest.raises(WorkflowError, match="has not been committed|active run"):
        restart_workflow(wf_dir, from_stage="select", generation=1, foreground=True)
    assert ws.state_store.load_state().active_run is not None
    assert ws.state_store.load_state().active_run.tasks[0].handle["job_id"] == "777"

    # 13c. stop (cancel_active_jobs) reconciles `submitting` task & cancels job 888!
    st2 = ws.state_store.load_state()
    st2.active_run = StageRun(
        generation=1,
        stage=StageName.EXPLORE.value,
        tasks=[
            TaskItem(
                item_id="att1",
                display_name="att1",
                target_name="local",
                bundle_dir=str(tmp_path / "b888"),
                status="submitting",
                payload={"submission_tag": "nep-sub-888"},
            )
        ],
    )
    ws.state_store.save_state(st2)
    cancelled: list[str] = []

    class _ReconcileCancelExec:
        def find_job_by_name(self, name: str, *, array_index=None):
            return "888" if name == "nep-sub-888" else None

        def cancel_many(self, handles):
            for h in handles:
                cancelled.append(str(h.job_id))
            return {h.task_id: TaskStatus("cancelled") for h in handles}

        def inspect_many(self, handles):
            return {h.task_id: TaskStatus("cancelled") for h in handles}

    ctrl = WorkflowController(ws, executor_factory=lambda _t: _ReconcileCancelExec())
    n_cancelled = ctrl.cancel_active_jobs()
    assert n_cancelled == 1
    assert cancelled == ["888"]


# ---------------------------------------------------------------------------
# 14. [P1] Two SSH Slurm arrays on same host/work_root never overwrite each other's setup_script
# ---------------------------------------------------------------------------


def test_r4_14_concurrent_ssh_arrays_do_not_overwrite_setup_script(tmp_path: Path):
    env_a = tmp_path / "env_a.sh"
    env_b = tmp_path / "env_b.sh"
    env_a.write_text("export ENV_ROLE=A\n", encoding="utf-8")
    env_b.write_text("export ENV_ROLE=B\n", encoding="utf-8")
    b1 = build_task_bundle(tmp_path / "b", kind="stage_label", payload={"i": 1}, input_files={})
    b2 = build_task_bundle(tmp_path / "b", kind="stage_label", payload={"i": 2}, input_files={})

    shared_fs: dict[str, str] = {}

    class _SharedHostTransport:
        def remote_bundle_path(self, local_bundle: Path, workflow_id: str) -> str:
            return f"/shared/work/{workflow_id}/tasks/{local_bundle.name}"

        def deploy_many(self, bundles, *, workflow_id: str = "default") -> dict[Path, str]:
            return {Path(b): self.remote_bundle_path(Path(b), workflow_id) for b in bundles}

        def upload_text(self, remote_path: str, content: str, *, mode: str = "0644") -> None:
            shared_fs[remote_path] = content

        def run(self, argv, *, check=False, **kwargs):
            return subprocess.CompletedProcess(argv, 0, stdout="1001\n", stderr="")

    t_a = ExecutionTarget.from_mapping(
        "t_a", {"executor": "slurm", "host": "hpc.edu", "work_root": "/shared/work", "setup_script": str(env_a)}
    )
    t_b = ExecutionTarget.from_mapping(
        "t_b", {"executor": "slurm", "host": "hpc.edu", "work_root": "/shared/work", "setup_script": str(env_b)}
    )
    tr = _SharedHostTransport()
    ex_a = SlurmExecutor(t_a, workflow_id="shared_wf")
    ex_b = SlurmExecutor(t_b, workflow_id="shared_wf")
    ex_a.transport = tr  # type: ignore[assignment]
    ex_a.scheduler = SlurmScheduler(tr)  # type: ignore[arg-type]
    ex_b.transport = tr  # type: ignore[assignment]
    ex_b.scheduler = SlurmScheduler(tr)  # type: ignore[arg-type]

    ex_a.launch_array([b1.bundle_dir, b2.bundle_dir], worker_commands=["cmd1", "cmd2"], job_name="arrA")
    ex_b.launch_array([b1.bundle_dir, b2.bundle_dir], worker_commands=["cmd1", "cmd2"], job_name="arrB")

    setup_paths = sorted(k for k in shared_fs if "/.neptrain-setup-" in k)
    assert len(setup_paths) == 2
    assert any("ENV_ROLE=A" in shared_fs[p] for p in setup_paths)
    assert any("ENV_ROLE=B" in shared_fs[p] for p in setup_paths)


# ---------------------------------------------------------------------------
# 15. [P1] Manual async operation keeps `submitting` on receipt loss & reconciles (no double submit)
# ---------------------------------------------------------------------------


def test_r4_15_manual_async_receipt_loss_blocks_double_submit_and_reconciles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    in_file = write_extxyz(tmp_path / "in.xyz", _labeled_al_frames(1))
    op_dir = tmp_path / "manual_op"
    target = ExecutionTarget.from_mapping("hpc", {"executor": "slurm", "partition": "cpu"})

    launch_calls = 0
    captured_tag: list[str] = []

    class _FlakyManualExec:
        def launch(self, bundle_dir, *, worker_command, job_name=None):
            nonlocal launch_calls
            launch_calls += 1
            captured_tag.append(str(job_name))
            raise ExecutionError("SSH drop right after sbatch accepted job 600")

        def find_job_by_name(self, name: str):
            return "600" if name == captured_tag[0] else None

        def inspect(self, handle: TaskHandle) -> TaskStatus:
            return TaskStatus("running", f"job {handle.job_id} running")

    monkeypatch.setattr("NepTrain.manual.runner.build_executor", lambda *a, **k: _FlakyManualExec())

    # First submit: transport drops after sbatch accepted -> operation.json stays as `submitting`!
    with pytest.raises(ExecutionError, match="SSH drop"):
        _submit_async_operation(
            kind="label",
            target=target,
            output_path=tmp_path / "out.xyz",
            payload={"backend": "vasp"},
            input_files={"structures.xyz": in_file},
            workdir=op_dir,
        )
    assert (op_dir / "operation.json").is_file()
    op_data = json.loads((op_dir / "operation.json").read_text(encoding="utf-8"))
    assert op_data["state"] == "submitting"

    # Retrying in the same workdir MUST refuse instead of launching a duplicate job!
    with pytest.raises(ManualTaskError, match="already contains operation"):
        _submit_async_operation(
            kind="label",
            target=target,
            output_path=tmp_path / "out.xyz",
            payload={"backend": "vasp"},
            input_files={"structures.xyz": in_file},
            workdir=op_dir,
        )
    assert launch_calls == 1

    # Inspecting the operation reconciles job 600 cleanly!
    res = inspect_manual_operation(op_dir)
    assert res.state == "running"
    op_reconciled = json.loads((op_dir / "operation.json").read_text(encoding="utf-8"))
    assert op_reconciled["handle"]["job_id"] == "600"

    # Explicit PermanentExecutionError DOES release the workdir!
    op_dir_perm = tmp_path / "manual_op_perm"

    class _PermRejectExec:
        def launch(self, *a, **k):
            raise PermanentExecutionError("Invalid account")

    monkeypatch.setattr("NepTrain.manual.runner.build_executor", lambda *a, **k: _PermRejectExec())
    with pytest.raises(PermanentExecutionError, match="Invalid account"):
        _submit_async_operation(
            kind="label",
            target=target,
            output_path=tmp_path / "out2.xyz",
            payload={"backend": "vasp"},
            input_files={"structures.xyz": in_file},
            workdir=op_dir_perm,
        )
    assert not (op_dir_perm / "operation.json").exists()


# ---------------------------------------------------------------------------
# 16. [P2] Permanent Slurm rejection pauses immediately instead of infinite retry loop
# ---------------------------------------------------------------------------


def test_r4_16_permanent_slurm_rejection_pauses_without_retry_loop(tmp_path: Path, monkeypatch):
    proj_yaml = _build_project(
        tmp_path / "seed_perm",
        target_overrides={"executor": "slurm", "partition": "gpu", "directives": ["--account=bad_acct"]},
    )
    wf_dir = tmp_path / "wf_perm"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    st = ws.state_store.load_state()
    st.run_state = WorkflowRunState.RUNNING.value
    ws.state_store.save_state(st)

    launches = 0

    class _PermSlurmExec:
        def launch(self, *a, **k):
            nonlocal launches
            launches += 1
            raise PermanentExecutionError("sbatch: error: Invalid account or account/partition combination")

    ctrl = WorkflowController(ws, executor_factory=lambda _t: _PermSlurmExec())
    alerts = []
    monkeypatch.setattr(ctrl.notifier, "lifecycle",
                        lambda state, event, detail, **kw: alerts.append((event, detail)))
    s1 = ctrl.step()
    assert s1.run_state == WorkflowRunState.PAUSED.value
    assert s1.pause_reason == PauseReason.SUBMISSION_REJECTED.value
    assert "Invalid account" in s1.reason
    assert launches == 1

    # 3 more ticks MUST NOT submit again!
    ctrl.step()
    ctrl.step()
    ctrl.step()
    assert launches == 1
    assert alerts == [(f"paused ({s1.pause_reason})", s1.reason)]


# ---------------------------------------------------------------------------
# 17. [P1] Tampered committed active_model detected via SHA-256 before downstream explore
# ---------------------------------------------------------------------------


def test_r4_17_tampered_committed_model_detected_before_explore(tmp_path: Path):
    proj_yaml = _build_project(tmp_path / "seed_tamper")
    wf_dir = tmp_path / "wf_tamper"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    st = ws.state_store.load_state()
    st.run_state = WorkflowRunState.RUNNING.value
    ws.state_store.save_state(st)

    ctrl = WorkflowController(ws, runtime=ToyRuntime())
    # Step 1: commit g001/01_train
    ctrl.step()
    active_model = ws.stage_dir(1, StageName.TRAIN) / "active_nep.txt"
    assert active_model.is_file()

    # Replace committed active_nep.txt (read-only hardlink) with another valid model!
    active_model.unlink()
    active_model.write_text('{"noise_scale": 0.99999}\n', encoding="utf-8")

    # Step 2 (explore): MUST fail loudly with checksum mismatch pointing to active_nep.txt!
    with pytest.raises(WorkflowError, match="checksum mismatch.*active_nep.txt"):
        ctrl.step()


def test_poll_timeout_retains_handles_and_collects_other_batches(tmp_path, monkeypatch):
    root = tmp_path / "workflow"
    prepare_workflow(_build_project(tmp_path / "seed"), output_dir=root)
    ws = WorkflowWorkspace(root)
    sizes = []

    class Executor:
        def inspect_many(self, handles):
            sizes.append(len(handles))
            if len(sizes) == 1:
                def timeout(argv, **kwargs):
                    raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

                with monkeypatch.context() as patch:
                    patch.setattr(subprocess, "run", timeout)
                    Transport(ctrl.config.execution.targets["local"]).run_script("exit 0", *["bundle"] * 128)
            return {h.task_id: TaskStatus("completed" if len(sizes) == 2 else "running") for h in handles}

        def collect_many(self, handles):
            assert [h.task_id for h in handles] == ["128"]

    ctrl = WorkflowController(ws, executor_factory=lambda _: Executor())
    state = ws.state_store.load_state()
    tasks = []
    for i in range(129):
        h = TaskHandle(str(i), "slurm", "local", str(root / str(i)), job_id=f"23_{i}")
        tasks.append(TaskItem(str(i), str(i), "local", h.local_bundle, status="running", handle=h.to_dict()))
    state.active_run = StageRun(generation=1, stage="explore", tasks=tasks)
    ctx = StageContext(ws, ctrl.config, ctrl.runtime, 1, "acquisition", 1, {}, {}, {})
    assert ctrl._tick_active_run(state, ctx) is None
    saved = ws.state_store.load_state().active_run.tasks
    assert sizes == [128, 1] and saved[-1].collected
    assert all(t.status == "running" and t.handle["job_id"] == f"23_{i}" for i, t in enumerate(saved[:-1]))
    assert "timed out after 120s" in ctrl._transport_error and "bundle" not in ctrl._transport_error
    assert ctrl._tick_active_run(state, ctx) is None
    assert sizes == [128, 1, 128]


def test_slurm_inspection_only_requests_missing_accounting(tmp_path, monkeypatch):
    for cmd, body in {
        "squeue": "echo '21_0|PENDING|Resources'",
        "sacct": "echo \"$4\" >> \"$ACCOUNTING_LOG\"\necho '23_0|23_0|TIMEOUT|0:0'",
    }.items():
        script = tmp_path / cmd
        script.write_text("#!/bin/sh\n" + body + "\n")
        script.chmod(0o755)
    log = tmp_path / "accounting.log"
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("ACCOUNTING_LOG", str(log))
    (tmp_path / "execution.json").write_text('{"state":"COMPLETED"}')
    scheduler = SlurmScheduler(Transport(ExecutionTarget(name="local", executor="slurm")))
    entries = [("queued", "21_0", str(tmp_path)), ("done", "22_0", str(tmp_path))]
    statuses = scheduler.inspect_many(entries)
    assert statuses["queued"].state == "running" and statuses["done"].state == "completed"
    assert not log.exists()
    statuses = scheduler.inspect_many([*entries, ("missing", "23_0", str(tmp_path / "unseen"))])
    assert statuses["missing"].failure_kind == "timeout"
    assert log.read_text().splitlines() == ["23"]
