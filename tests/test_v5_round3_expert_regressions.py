"""Boundary-penetrating regression tests for ALL 22 round-3 expert review findings."""

from __future__ import annotations

from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.backends.labeling.interface import LabelRequest, LabelResult, label as backend_label
from NepTrain.backends.labeling.vasp.native import NativeVaspRequest, run_native_vasp
from NepTrain.backends.md.run import MdRequest, MdResult
from NepTrain.backends.training.runner import TrainingError, TrainingRequest, TrainingResult
from NepTrain.cli.cli import _build_parser as build_parser, main as cli_main
from NepTrain.cli.resources import pin_vasp_resources
from NepTrain.config.loader import load_project_config, save_project_config
from NepTrain.config.schema import (
    ActivationGuardConfig,
    ConfigError,
    ConvergenceConfig,
    ExecutionTarget,
    ProjectConfig,
)
from NepTrain.manual.runner import run_manual_label
from NepTrain.runtime.bundle import build_task_bundle, load_task_result
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.executors.process import ProcessExecutor
from NepTrain.runtime.executors.slurm import SlurmExecutor
from NepTrain.runtime.persistence import atomic_write_json, file_lock
from NepTrain.runtime.protocol import ExecutionError, TaskHandle, TaskStatus
from NepTrain.runtime.slurm import SlurmScheduler
from NepTrain.scientific.data import (
    ScientificDataError,
    compatible_dft_reference,
    dft_protocol_ids,
    structure_id,
)
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.acquisition import assess_new_labels
from NepTrain.workflow.activation import evaluate_activation_guard
from NepTrain.workflow.controller import WorkflowController
from NepTrain.workflow.daemon import read_controller_pid
from NepTrain.workflow.lifecycle import (
    extend_workflow,
    prepare_workflow,
    restart_workflow,
    resume_workflow,
)
from NepTrain.workflow.scenario import (
    ScenarioProgress,
    plan_generation_attempts,
    route_fingerprint,
    update_scenario_progress,
)
from NepTrain.workflow.stage_worker import run_stage_worker
from NepTrain.workflow.stages import StageContext, StageOutcome
from NepTrain.workflow.stages.dataset import run_dataset_stage
from NepTrain.workflow.stages.explore import run_explore_stage
from NepTrain.workflow.stages.runtime_adapters import ToyRuntime
from NepTrain.workflow.stages.select import _dft_protocol_context, run_select_stage
from NepTrain.workflow.stages.train import prepare_effective_train_config
from NepTrain.workflow.state import (
    CommittedStage,
    StageName,
    StageRun,
    TaskItem,
    WorkflowError,
    WorkflowRunState,
)
from NepTrain.workflow.workspace import WorkflowWorkspace


def _labeled_al_frames(count: int = 3, *, seed: int = 11) -> list[Atoms]:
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


def _build_vasp_project(
    seed_dir: Path,
    *,
    kpoint_mode: str = "kspacing",
    kspacing: float | None = 0.2,
    kpoints: list[int] | None = None,
    max_gens: int = 3,
    extra_training: dict[str, Any] | None = None,
    target_overrides: dict[str, Any] | None = None,
    novelty: float | str = "auto",
) -> Path:
    seed_dir.mkdir(parents=True, exist_ok=True)
    write_extxyz(seed_dir / "train.xyz", _labeled_al_frames(3))
    sdir = seed_dir / "structures"
    sdir.mkdir(exist_ok=True)
    write_extxyz(sdir / "al.xyz", [bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))])
    (seed_dir / "nep.in").write_text("type 1 Al\nversion 4\ngeneration 10\n", encoding="utf-8")
    (seed_dir / "md.in").write_text("# md\n", encoding="utf-8")
    (seed_dir / "INCAR").write_text("ENCUT = 400\nKSPACING = 0.2\n", encoding="utf-8")
    pot_root = seed_dir / "potpaw"
    (pot_root / "Al").mkdir(parents=True, exist_ok=True)
    (pot_root / "Al" / "POTCAR").write_text(
        "PAW_PBE Al 04Jan2001\nTITEL = PAW_PBE Al 04Jan2001\nVRHFIN =Al: s2p1\n",
        encoding="utf-8",
    )
    pin_vasp_resources(pot_root, output_path=seed_dir / "vasp-resources.json", elements=["Al"])

    training_cfg: dict[str, Any] = {
        "backend": "toy",
        "initial_path": "./train.xyz",
        "config_path": "./nep.in",
        "device": "cpu",
    }
    if extra_training:
        training_cfg.update(extra_training)

    labeling_cfg: dict[str, Any] = {
        "backend": "vasp",
        "input_path": "./INCAR",
        "resource_path": str(pot_root),
        "potcar_manifest_path": "./vasp-resources.json",
        "kpoint_mode": kpoint_mode,
    }
    if kspacing is not None:
        labeling_cfg["kspacing"] = kspacing
    if kpoints is not None:
        labeling_cfg["kpoints"] = kpoints

    target_cfg: dict[str, Any] = {"executor": "process"}
    if target_overrides:
        target_cfg.update(target_overrides)

    proj_yaml = seed_dir / "project.yaml"
    save_project_config(
        {
            "schema_version": 9,
            "training": training_cfg,
            "md": {"backend": "toy", "spin": False},
            "sampling": {
                "routes": [
                    {
                        "id": "r1",
                        "structures": ["./structures/al.xyz"],
                        "template_path": "./md.in",
                        "conditions": {"temperature_path": [300.0], "pressure_gpa": 0.5},
                        "progression": {
                            "steps": {"production_ready": 80},
                            "replicas": {"production_ready": 1},
                        },
                    }
                ],
                "selection": {"max_selected": 4, "novelty": novelty},
            },
            "labeling": labeling_cfg,
            "workflow": {"id": "r3-test", "max_model_generations": max_gens, "seed": 7},
            "execution": {"default_target": "local", "targets": {"local": target_cfg}},
        },
        proj_yaml,
    )
    return proj_yaml


# ---------------------------------------------------------------------------
# 1. [P1] Contradictory labels rejected on dataset merge; consistent duplicates + Weight preserved
# ---------------------------------------------------------------------------


def test_r3_1_contradictory_labels_rejected_and_consistent_duplicates_preserved(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    base_frames = _labeled_al_frames(2)
    train_in = ws.stage_dir(1, StageName.TRAIN) / "train.xyz"
    write_extxyz(train_in, base_frames)
    model_path = ws.stage_dir(1, StageName.TRAIN) / "active_nep.txt"
    model_path.write_text('{"noise_scale": 0.01}\n', encoding="utf-8")

    # Case A: Same physical structure with +20 eV conflicting energy MUST be rejected!
    conflict = base_frames[0].copy()
    e0 = float(base_frames[0].get_potential_energy())
    f0 = np.asarray(base_frames[0].get_forces(), dtype=float)
    conflict.calc = SinglePointCalculator(conflict, energy=e0 + 20.0, forces=f0)
    conflict.info["virial"] = np.asarray(base_frames[0].info["virial"], dtype=float)
    labeled_bad = ws.stage_dir(1, StageName.LABEL) / "labeled.xyz"
    write_extxyz(labeled_bad, [conflict])

    ctx = StageContext(
        workspace=ws,
        config=cfg,
        runtime=ToyRuntime(),
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={
            "train_xyz": train_in,
            "labeled": labeled_bad,
            "active_model": model_path,
        },
    )
    with pytest.raises(ScientificDataError, match="conflicting"):
        run_dataset_stage(ctx)
    assert not (wf_dir / "latest" / "train.xyz").exists()

    # Case B: Consistent duplicate with distinct Weight MUST be preserved!
    dup = base_frames[0].copy()
    dup.calc = SinglePointCalculator(dup, energy=e0, forces=f0)
    dup.info["virial"] = np.asarray(base_frames[0].info["virial"], dtype=float)
    dup.info["Weight"] = 5.0
    labeled_ok = ws.stage_dir(1, StageName.LABEL) / "labeled_ok.xyz"
    write_extxyz(labeled_ok, [dup])
    eval_rep = atomic_write_json(
        ws.stage_dir(1, StageName.EVALUATE) / "report.json",
        {"converged": False, "acquisition": {"accepted": False}},
    )
    train_eval = atomic_write_json(
        ws.stage_dir(1, StageName.TRAIN) / "evaluation.json",
        {"candidate_activated": True, "mode": "balanced"},
    )
    ctx_ok = replace(
        ctx,
        current_artifacts={
            "train_xyz": train_in,
            "labeled": labeled_ok,
            "active_model": model_path,
            "eval_report": eval_rep,
            "train_evaluation": train_eval,
        },
    )
    outcome = run_dataset_stage(ctx_ok)
    merged = read_structures(outcome.artifacts["dataset_train"])
    assert len(merged) == 3
    assert any(float(f.info.get("Weight", 1.0)) == pytest.approx(5.0) for f in merged)


# ---------------------------------------------------------------------------
# 2. [P1] Workspace snapshot preserves same-basename files under distinct role dirs
# ---------------------------------------------------------------------------


def test_r3_2_workspace_snapshot_no_same_basename_overwrite(tmp_path: Path):
    seed = tmp_path / "seed"
    test_dir = seed / "testing"
    resp_dir = seed / "response"
    test_dir.mkdir(parents=True)
    resp_dir.mkdir(parents=True)
    test_src = test_dir / "data.xyz"
    resp_src = resp_dir / "data.xyz"
    write_extxyz(test_src, _labeled_al_frames(1, seed=101))
    write_extxyz(resp_src, _labeled_al_frames(2, seed=202))
    test_sha = file_sha256(test_src)
    resp_sha = file_sha256(resp_src)

    proj_yaml = _build_vasp_project(
        seed,
        extra_training={
            "test_path": "./testing/data.xyz",
            "response_path": "./response/data.xyz",
        },
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    assert cfg.training.test_path != cfg.training.response_path
    assert Path(cfg.training.test_path).parent.name == "test"
    assert Path(cfg.training.response_path).parent.name == "response"
    assert file_sha256(cfg.training.test_path) == test_sha
    assert file_sha256(cfg.training.response_path) == resp_sha
    assert len(read_structures(cfg.training.test_path)) == 1
    assert len(read_structures(cfg.training.response_path)) == 2


# ---------------------------------------------------------------------------
# 3. [P1] In-place INCAR edit caught by protocol audit (and extend cannot bypass it)
# ---------------------------------------------------------------------------


def test_r3_3_inplace_incar_edit_detected_and_not_bypassed_by_extend(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)

    # Record committed labels under ENCUT = 400 (mark g001 complete so resume starts clean g002)
    ledger = ws.state_store.load_ledger()
    rec1 = ledger.ensure_generation(1)
    rec1.complete = True
    rec1.accepted = True
    rec1.stages[StageName.LABEL.value] = CommittedStage(
        stage="label", metrics={"labeled_count": 2}
    )
    ws.state_store.save_ledger(ledger)
    st = ws.state_store.load_state()
    st.current_generation = 2
    st.run_state = WorkflowRunState.PAUSED.value
    ws.state_store.save_state(st)

    # Edit INCAR in place: ENCUT 400 -> 700
    cfg = load_project_config(ws.project_file)
    incar = Path(cfg.labeling.input_path)
    incar.write_text("ENCUT = 700\nKSPACING = 0.2\n", encoding="utf-8")

    # Direct resume MUST fail
    with pytest.raises(ConfigError, match="DFT labeling protocol"):
        resume_workflow(wf_dir, foreground=True, runtime=ToyRuntime())

    # extend MUST NOT approve the pending in-place INCAR edit
    extend_workflow(wf_dir, 4)
    with pytest.raises(ConfigError, match="DFT labeling protocol"):
        resume_workflow(wf_dir, foreground=True, runtime=ToyRuntime())

    # Explicitly allowing protocol change increments config_revision
    res_state = resume_workflow(
        wf_dir,
        allow_protocol_change=True,
        foreground=True,
        runtime=ToyRuntime(),
    )
    assert ws.state_store.load_state().config_revision >= 2


# ---------------------------------------------------------------------------
# 4. [P1] VASP explicit kpoints mode strips template KSPACING & matches selection protocol
# ---------------------------------------------------------------------------


def test_r3_4_vasp_explicit_kpoints_roundtrip_and_selection_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_yaml = _build_vasp_project(
        tmp_path / "seed",
        kpoint_mode="explicit",
        kspacing=None,
        kpoints=[4, 4, 4],
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    # 4a. Native VASP input setup strips template KSPACING and generates explicit kpts mesh
    al = bulk("Al", "fcc", a=4.05)
    case_work = tmp_path / "vasp_work"
    captured_settings: dict[str, Any] = {}

    def _capture_write_input(self, atoms, properties=None, system_changes=None):
        captured_settings["kspacing"] = self.float_params.get("kspacing")
        captured_settings["kpts"] = self.input_params.get("kpts")
        raise RuntimeError("stop-after-write-input")

    monkeypatch.setattr(
        "NepTrain.backends.labeling.vasp.io.VaspInput.write_input",
        _capture_write_input,
    )
    with pytest.raises(Exception, match="stop-after-write-input"):
        run_native_vasp(
            al,
            NativeVaspRequest(
                work_dir=case_work,
                resource_dir=Path(cfg.labeling.resource_path),
                resource_manifest=Path(cfg.labeling.potcar_manifest_path),
                command="echo vasp",
                input_file=Path(cfg.labeling.input_path),
                use_gamma=True,
                kpoint_mode="explicit",
                kspacing=None,
                ka=(4, 4, 4),
            ),
            case_index=0,
        )
    assert captured_settings["kspacing"] is None
    assert captured_settings["kpts"] is not None

    # 4b. Real dispatch_label -> backend_label provenance roundtrip MUST pass selection compatibility!
    in_xyz = tmp_path / "in_explicit.xyz"
    out_xyz = tmp_path / "out_explicit.xyz"
    base_al = _labeled_al_frames(1)[0]
    write_extxyz(in_xyz, [base_al])

    def _fake_vasp_run(ns):
        labeled = read_structures(ns.model_path)
        write_extxyz(ns.out_file_path, labeled)
        return labeled

    monkeypatch.setattr("NepTrain.backends.labeling.vasp.run.run_vasp", _fake_vasp_run)
    dispatch_label(
        backend="vasp",
        structures_file=in_xyz,
        work_dir=tmp_path / "lbl_work",
        output_file=out_xyz,
        input_file=Path(cfg.labeling.input_path),
        resource_dir=Path(cfg.labeling.resource_path),
        manifest_file=Path(cfg.labeling.potcar_manifest_path),
        kpoint_mode=cfg.labeling.kpoint_mode,
        kpoints=cfg.labeling.kpoints,
        kspacing=cfg.labeling.kspacing,
        gamma_centered=cfg.labeling.gamma_centered,
        constrained_elements=cfg.labeling.constrained_elements,
        hubbard=cfg.labeling.hubbard,
    )
    persisted = read_structures(out_xyz)[0]
    sel_ctx = StageContext(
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
    sel_backend, sel_protocols = _dft_protocol_context(sel_ctx)
    assert sel_backend == "vasp"
    assert compatible_dft_reference(persisted, sel_backend, sel_protocols) is True


# ---------------------------------------------------------------------------
# 5. [P1] Local vs distributed DFT selection parity & novelty=0.0 coverage archive
# ---------------------------------------------------------------------------


def test_r3_5_local_and_worker_select_parity_and_zero_novelty_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_yaml = _build_vasp_project(tmp_path / "seed", novelty="auto")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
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

    incar = ws.root / cfg.labeling.input_path
    old_incar = tmp_path / "INCAR-old"
    old_incar.write_text(incar.read_text() + "NELM = 120\n")
    old_cfg = replace(cfg, labeling=replace(cfg.labeling, input_path=str(old_incar)))
    _, old_protocols = _dft_protocol_context(replace(base_ctx, config=old_cfg))
    assert old_protocols[0] not in dft_protocols
    refs = _labeled_al_frames(2, seed=31)
    for frame, protocol in zip(refs, [dft_protocols[0], old_protocols[0]], strict=True):
        frame.info.update(
            neptrain_label_origin="dft",
            neptrain_label_backend=dft_backend,
            neptrain_dft_protocol_sha256=protocol,
            phase="fcc",
        )
    cand = _labeled_al_frames(1, seed=32)[0]
    cand.info["phase"] = "fcc"
    cand.info["attempt_id"] = "att_001"
    cand.info["scenario_id"] = "sc_001"
    cand.info["route_id"] = "r1"

    train_path = ws.stage_dir(1, StageName.TRAIN) / "train.xyz"
    cand_path = ws.stage_dir(1, StageName.EXPLORE) / "candidates.xyz"
    model_path = ws.stage_dir(1, StageName.TRAIN) / "active_nep.txt"
    write_extxyz(train_path, refs)
    write_extxyz(cand_path, [cand])
    model_path.write_text('{"noise_scale": 0.01}\n', encoding="utf-8")

    # Deterministic descriptors: ref0=[0,0], ref1=[10,0] (incompatible), cand=[9.5,0]
    ref_ids = [structure_id(r) for r in refs]
    cand_id = structure_id(cand)
    desc_map = {
        ref_ids[0]: np.array([0.0, 0.0]),
        ref_ids[1]: np.array([10.0, 0.0]),
        cand_id: np.array([9.5, 0.0]),
    }

    def _fake_desc(frames, **kwargs):
        return np.vstack([desc_map[structure_id(f)] for f in frames])

    monkeypatch.setattr("NepTrain.workflow.stage_worker.compute_structure_descriptors", _fake_desc)

    class _DetRuntime(ToyRuntime):
        def descriptors(self, model_file, frames, **kwargs):
            return _fake_desc(frames)

    # Local select
    ctx = StageContext(
        workspace=ws,
        config=cfg,
        runtime=_DetRuntime(),
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={
            "candidates": cand_path,
            "train_xyz": train_path,
            "active_model": model_path,
        },
    )
    local_out = run_select_stage(ctx)

    # Distributed worker select with exact same inputs/payload
    bundle = build_task_bundle(
        tmp_path / "bundles",
        kind="stage_select",
        payload={
            "max_selected": cfg.sampling.selection.max_selected,
            "max_extra_selected": cfg.sampling.selection.max_extra_selected,
            "novelty": cfg.sampling.selection.novelty,
            "descriptor_reduction": cfg.sampling.selection.descriptor_reduction,
            "inference_backend": cfg.md.inference_backend,
            "compatible_dft_backend": dft_backend,
            "compatible_dft_protocols": list(dft_protocols),
            "labeling_backend": cfg.labeling.backend,
            "seed": cfg.workflow.seed + 1,
        },
        input_files={
            "candidates.xyz": cand_path,
            "train.xyz": train_path,
            "nep.txt": model_path,
        },
    )
    assert run_stage_worker(bundle.bundle_dir) == 0
    worker_data, worker_artifacts = load_task_result(bundle.bundle_dir)
    worker_metrics = worker_data["metrics"]

    assert local_out.metrics["novelty_threshold"] == pytest.approx(
        worker_metrics["novelty_threshold"]
    )
    assert local_out.metrics["selected_count"] == worker_metrics["selected_count"]
    # Full-set scale is 5: the old label is 0.1 away, the reusable label is 1.9 away.
    assert local_out.metrics["novelty_threshold"] == pytest.approx(2.0)
    assert local_out.metrics["selected_count"] == 0
    assert local_out.metrics["remaining_novelty"] == pytest.approx(0.1)
    assert worker_metrics["remaining_novelty"] == pytest.approx(0.1)
    for artifacts in (local_out.artifacts, worker_artifacts):
        with np.load(artifacts["coverage"]) as coverage:
            assert coverage["witness"].tolist() == [ref_ids[0]]
            assert coverage["distance"].tolist() == pytest.approx([1.9])

    # Explicit novelty=0.0 on DFT MUST still emit coverage.npz on BOTH local and worker!
    cfg_zero = ProjectConfig.from_mapping(
        {
            **cfg.to_dict(),
            "sampling": {
                **cfg.to_dict()["sampling"],
                "selection": {**cfg.to_dict()["sampling"]["selection"], "novelty": 0.0},
            },
        }
    )
    local_zero = run_select_stage(replace(ctx, config=cfg_zero, generation=2))
    assert "coverage" in local_zero.artifacts
    assert local_zero.artifacts["coverage"].is_file()

    bundle_zero = build_task_bundle(
        tmp_path / "bundles_zero",
        kind="stage_select",
        payload={
            "max_selected": 4,
            "max_extra_selected": 0,
            "novelty": 0.0,
            "descriptor_reduction": "global_mean",
            "inference_backend": "auto",
            "compatible_dft_backend": dft_backend,
            "compatible_dft_protocols": list(dft_protocols),
            "labeling_backend": "vasp",
            "seed": 8,
        },
        input_files={
            "candidates.xyz": cand_path,
            "train.xyz": train_path,
            "nep.txt": model_path,
        },
    )
    assert run_stage_worker(bundle_zero.bundle_dir) == 0
    _worker_zero_data, worker_zero_arts = load_task_result(bundle_zero.bundle_dir)
    assert "coverage" in worker_zero_arts


# ---------------------------------------------------------------------------
# 6 & 22. [P1] certified_steps recorded & raising route budget invalidates old cert
# ---------------------------------------------------------------------------


def test_r3_6_and_22_certified_steps_recorded_and_route_change_invalidates_cert(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    route = cfg.sampling.routes[0]

    planned, progress = plan_generation_attempts(cfg, generation=1, history={})
    sid = planned[0].scenario_id
    # Put scenario at production_ready stage (level_index=3) and complete an 80-step run
    progress[sid].level_index = 3
    attempt = replace(planned[0], stage_level="production_ready", steps=80)
    updated, _diag = update_scenario_progress(
        progress,
        attempt_results=[
            {
                "scenario_id": sid,
                "attempt_id": attempt.attempt_id,
                "completed": True,
                "requested_steps": 80,
                "steps": 80,
            }
        ],
        active_model_sha256="model_sha_1",
        config=cfg,
        evidence_accepted=True,
        attempt_coverage={attempt.attempt_id: True},
    )
    assert updated[sid].is_production_ready is True
    assert updated[sid].certified_steps == 80
    assert updated[sid].certified_route_fingerprint == route_fingerprint(route)

    # Raising production_ready steps 80 -> 8000 MUST invalidate old cert & re-schedule!
    raw_raised = cfg.to_dict()
    raw_raised["sampling"]["routes"][0]["progression"]["steps"]["production_ready"] = 8000
    cfg_raised = ProjectConfig.from_mapping(raw_raised)
    planned2, prog2 = plan_generation_attempts(
        cfg_raised,
        generation=2,
        history={k: v.to_dict() for k, v in updated.items()},
    )
    assert prog2[sid].certified_model_sha256 is None
    assert prog2[sid].is_production_ready is False
    assert any(a.scenario_id == sid and a.steps == 8000 for a in planned2)

    # Adding a new temperature (600K) MUST keep already-certified 300K certified!
    raw_temp = cfg.to_dict()
    raw_temp["sampling"]["routes"][0]["conditions"]["temperature_path"] = [300.0, 600.0]
    raw_temp["sampling"]["routes"][0]["conditions"]["production_temperatures"] = [300.0, 600.0]
    cfg_temp = ProjectConfig.from_mapping(raw_temp)
    planned3, prog3 = plan_generation_attempts(
        cfg_temp,
        generation=2,
        history={k: v.to_dict() for k, v in updated.items()},
    )
    assert prog3[sid].is_production_ready is True
    assert all(a.temperature == 600.0 for a in planned3)
    assert len(planned3) >= 1


# ---------------------------------------------------------------------------
# 7. [P1] Explore stamps planned T/P & condition groups prevent high-T failure masking
# ---------------------------------------------------------------------------


def test_r3_7_explore_stamps_tp_and_condition_group_r2_rejects_high_t_failure(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    model_path = ws.stage_dir(1, StageName.TRAIN) / "active_nep.txt"
    model_path.write_text('{"noise_scale": 0.01}\n', encoding="utf-8")

    # Runtime returning raw frames WITHOUT temperature / pressure_gpa metadata
    class _BareTrajRuntime(ToyRuntime):
        def run_md_attempt(self, *, work_dir, atoms, steps, **kwargs):
            work_dir.mkdir(parents=True, exist_ok=True)
            traj = work_dir / "trajectory.xyz"
            bare = atoms.copy()
            bare.info.clear()
            write_extxyz(traj, [bare])
            return {"completed": True, "trajectory_file": str(traj), "requested_steps": steps}

    ctx = StageContext(
        workspace=ws,
        config=cfg,
        runtime=_BareTrajRuntime(),
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={"active_model": model_path},
    )
    out = run_explore_stage(ctx)
    cands = read_structures(out.artifacts["candidates"])
    assert len(cands) >= 1
    assert float(cands[0].info["temperature"]) == pytest.approx(300.0)
    assert float(cands[0].info["pressure_gpa"]) == pytest.approx(0.5)

    # 7b. High-T group failure masked by overall element R² ≈ 0.999996
    f_300 = _labeled_al_frames(1, seed=51)[0]
    f_900 = _labeled_al_frames(1, seed=52)[0]
    # Make 300K forces huge (variance ~10^4) and 900K forces small (variance ~1)
    n_at = len(f_300)
    rng = np.random.default_rng(77)
    ref_f_300 = rng.normal(0.0, 100.0, size=(n_at, 3))
    ref_f_900 = rng.normal(0.0, 0.5, size=(n_at, 3))
    f_300.calc = SinglePointCalculator(f_300, energy=-10.0, forces=ref_f_300)
    f_900.calc = SinglePointCalculator(f_900, energy=-10.0, forces=ref_f_900)
    f_300.info.update({"scenario_id": "sc1", "route_id": "r1", "temperature": 300.0, "pressure_gpa": 0.0})
    f_900.info.update({"scenario_id": "sc2", "route_id": "r1", "temperature": 900.0, "pressure_gpa": 0.0})

    # Predict 300K perfectly, predict 900K inverted (R² = -3.0!)
    pred_forces = [ref_f_300, -ref_f_900]
    pred_e = [-10.0, -10.0]
    pred_v = [np.asarray(f_300.info["virial"]), np.asarray(f_900.info["virial"])]

    conv = ConvergenceConfig(group_min_force_r2=0.95)
    report_with_tp = assess_new_labels(
        [f_300, f_900],
        model="m",
        predict_fn=lambda _m, _fs, _b: {"energy": pred_e, "forces": pred_forces, "virial": pred_v},
        convergence=conv,
    )
    assert report_with_tp.group_force_r2["element:Al"] > 0.999
    assert any(v < 0.0 for k, v in report_with_tp.group_force_r2.items() if "900" in k)
    assert report_with_tp.converged is False

    # 7c. Workflow frames missing T/P metadata MUST also fail group_min_force_r2!
    f_no_tp_1 = f_300.copy()
    f_no_tp_1.calc = SinglePointCalculator(f_no_tp_1, energy=-10.0, forces=ref_f_300)
    f_no_tp_1.info.pop("temperature", None)
    f_no_tp_1.info.pop("pressure_gpa", None)
    report_missing_tp = assess_new_labels(
        [f_no_tp_1],
        model="m",
        predict_fn=lambda _m, _fs, _b: {"energy": [-10.0], "forces": [ref_f_300], "virial": [pred_v[0]]},
        convergence=conv,
    )
    assert report_missing_tp.converged is False
    assert any("missing" in r and "temperature/pressure" in r for r in report_missing_tp.reasons)


# ---------------------------------------------------------------------------
# 8. [P1] Activation guard still enforces absolute limits when parent fails
# ---------------------------------------------------------------------------


def test_r3_8_activation_guard_rejects_bad_candidate_when_parent_fails():
    guard = ActivationGuardConfig(mode="balanced")
    anchors = _labeled_al_frames(2, seed=81)

    def _predict(model: Any, frames: Any, backend: str = "auto") -> dict[str, Any]:
        if model == "parent":
            raise RuntimeError("parent model corrupted")
        return {
            "energy": [float(f.get_potential_energy()) + 100.0 * len(f) for f in frames],
            "forces": [np.asarray(f.get_forces(), dtype=float) for f in frames],
            "virial": [np.asarray(f.info["virial"], dtype=float) / len(f) for f in frames],
        }

    decision = evaluate_activation_guard(
        guard=guard,
        parent_model="parent",
        candidate_model="candidate",
        anchor_frames=anchors,
        limits={"energy_rmse": 0.01},
        predict_fn=_predict,
    )
    assert decision.activated is False
    assert "energy_rmse" in decision.reason


# ---------------------------------------------------------------------------
# 9. [P1] TorchNEP cross-gen finetune rewrites epoch & lr cleanly
# ---------------------------------------------------------------------------


def test_r3_9_torchnep_finetune_rewrites_epoch_and_lr(tmp_path: Path):
    proj_yaml = _build_vasp_project(
        tmp_path / "seed",
        extra_training={
            "backend": "torchnep",
            "restart": True,
            "restart_steps": 12,
            "finetune_lr_scale": 0.3,
        },
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    # Case A: template has `epoch 500` and `lr 0.01` -> `epoch 12` and `lr 0.003`
    Path(cfg.training.config_path).write_text("type 1 Al\nepoch 500\nlr 0.01\n", encoding="utf-8")
    out_a = prepare_effective_train_config(cfg, tmp_path / "stage_a", has_parent_checkpoint=True)
    text_a = out_a.read_text(encoding="utf-8")
    assert "epoch 12" in text_a
    assert "lr 0.003" in text_a
    assert "generation 12" not in text_a

    # Case B: template omits `epoch` & `lr`, no finetune_lr/scale -> `epoch 12` & default `lr 0.001`
    raw_b = cfg.to_dict()
    raw_b["training"]["finetune_lr"] = None
    raw_b["training"]["finetune_lr_scale"] = None
    cfg_b = ProjectConfig.from_mapping(raw_b)
    Path(cfg_b.training.config_path).write_text("type 1 Al\nversion 4\n", encoding="utf-8")
    out_b = prepare_effective_train_config(cfg_b, tmp_path / "stage_b", has_parent_checkpoint=True)
    text_b = out_b.read_text(encoding="utf-8")
    assert "epoch 12" in text_b
    assert "lr 0.001" in text_b

    # Case C: explicit finetune_lr writes exact lr
    raw_c = cfg.to_dict()
    raw_c["training"]["finetune_lr_scale"] = None
    raw_c["training"]["finetune_lr"] = 0.0005
    cfg_c = ProjectConfig.from_mapping(raw_c)
    out_c = prepare_effective_train_config(cfg_c, tmp_path / "stage_c", has_parent_checkpoint=True)
    text_c = out_c.read_text(encoding="utf-8")
    assert "lr 0.0005" in text_c


# ---------------------------------------------------------------------------
# 10 & 11. [P1] Slurm restart with submitting task & stop -> resume no double-submit
# ---------------------------------------------------------------------------


def test_r3_10_and_11_slurm_submitting_reconcile_and_unconfirmed_stop_no_double_submit(
    tmp_path: Path,
):
    proj_yaml = _build_vasp_project(
        tmp_path / "seed",
        target_overrides={"executor": "slurm", "partition": "cpu"},
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)

    class _MockSlurmExec:
        def __init__(self) -> None:
            self.find_result: str | Exception | None = "900"
            self.job_state: dict[str, str] = {"900": "running"}
            self.launched: list[str] = []
            self.cancelled: list[str] = []

        def find_job_by_name(self, name: str, *, array_index: int | None = None):
            if isinstance(self.find_result, Exception):
                raise self.find_result
            return self.find_result

        def launch(self, bundle_dir, *, worker_command, memory_tier=0, job_name=None):
            jid = str(901 + len(self.launched))
            self.launched.append(jid)
            self.job_state[jid] = "running"
            return TaskHandle(
                task_id=Path(bundle_dir).name,
                executor="slurm",
                target_name="local",
                local_bundle=str(bundle_dir),
                job_id=jid,
            )

        def inspect_many(self, handles):
            return {
                h.task_id: TaskStatus(self.job_state.get(str(h.job_id), "unknown"))
                for h in handles
            }

        def cancel_many(self, handles):
            for h in handles:
                self.cancelled.append(str(h.job_id))
            return {h.task_id: TaskStatus("cancelling") for h in handles}

        def collect_many(self, handles):
            return {h.task_id: Path(h.local_bundle) for h in handles}

    # --- 10a: restart with `submitting` task when reconciliation fails MUST refuse! ---
    bdir = ws.tasks_dir / "stage_train-deadbeef"
    bdir.mkdir(parents=True, exist_ok=True)
    ledger = ws.state_store.load_ledger()
    ledger.ensure_generation(1)
    ws.state_store.save_ledger(ledger)
    st = ws.state_store.load_state()
    st.active_run = StageRun(
        generation=1,
        stage=StageName.TRAIN.value,
        tasks=[
            TaskItem(
                item_id="train",
                display_name="g001_train",
                target_name="local",
                bundle_dir=str(bdir),
                status="submitting",
                payload={"submission_tag": "nt-train-1"},
            )
        ],
    )
    ws.state_store.save_state(st)

    mock_exec = _MockSlurmExec()
    mock_exec.find_result = ExecutionError("Slurm controller unreachable")
    with pytest.raises(WorkflowError, match="unresolved|unconfirmed|active"):
        restart_workflow(
            wf_dir,
            from_stage="train",
            generation=1,
            foreground=True,
            executor_factory=lambda _t: mock_exec,
        )
    assert ws.state_store.load_state().active_run is not None

    # --- 10b: reconciliation finds 900, scancel accepted, STILL running -> refuse restart! ---
    mock_exec.find_result = "900"
    with pytest.raises(WorkflowError, match="unconfirmed"):
        restart_workflow(
            wf_dir,
            from_stage="train",
            generation=1,
            foreground=True,
            executor_factory=lambda _t: mock_exec,
        )
    assert "900" in mock_exec.cancelled
    st_after = ws.state_store.load_state()
    assert st_after.active_run is not None
    assert st_after.active_run.tasks[0].status == "cancelling"
    assert st_after.active_run.tasks[0].handle["job_id"] == "900"

    # --- 11: stop -> resume while 900 is still running MUST NOT submit 901! ---
    ctrl = WorkflowController(ws, executor_factory=lambda _t: mock_exec)
    st_after.run_state = WorkflowRunState.RUNNING.value
    ws.state_store.save_state(st_after)
    ctrl.step()
    assert mock_exec.launched == []  # NO duplicate job 901 while 900 is alive!

    # Once Slurm confirms 900 is cancelled:
    # - Tick 1 clears handle & transitions task `cancelling` -> `cancelled_by_user` (persisting cleared state first)
    # - Tick 2 submits replacement job `901` cleanly!
    mock_exec.job_state["900"] = "cancelled"
    ctrl.step()
    assert ws.state_store.load_state().active_run.tasks[0].status == "cancelled_by_user"
    assert ws.state_store.load_state().active_run.tasks[0].handle is None
    ctrl.step()
    assert mock_exec.launched == ["901"]


# ---------------------------------------------------------------------------
# 12. [P1] SSH reconciled handle preserves remote_bundle (not local path)
# ---------------------------------------------------------------------------


def test_r3_12_ssh_reconciled_handle_preserves_remote_bundle(tmp_path: Path):
    proj_yaml = _build_vasp_project(
        tmp_path / "seed",
        target_overrides={
            "executor": "slurm",
            "host": "hpc.example.edu",
            "work_root": "/remote/scratch/neptrain",
            "partition": "gpu",
        },
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)

    bdir = ws.tasks_dir / "stage_train-12345678"
    bdir.mkdir(parents=True, exist_ok=True)
    expected_remote = f"/remote/scratch/neptrain/tasks/{bdir.name}"

    class _ReconcileExec:
        def find_job_by_name(self, name: str, *, array_index: int | None = None):
            return "777"

    st = ws.state_store.load_state()
    st.active_run = StageRun(
        generation=1,
        stage=StageName.TRAIN.value,
        tasks=[
            TaskItem(
                item_id="train",
                display_name="g001_train",
                target_name="local",
                bundle_dir=str(bdir),
                status="submitting",
                payload={
                    "submission_tag": "nt-train-ssh",
                    "remote_bundle": expected_remote,
                },
            )
        ],
    )
    ws.state_store.save_state(st)

    ctrl = WorkflowController(ws, executor_factory=lambda _t: _ReconcileExec())
    ctrl.reconcile_submitting_tasks(st)
    h = st.active_run.tasks[0].task_handle()
    assert h is not None
    assert h.job_id == "777"
    assert h.remote_bundle == expected_remote
    assert h.remote_bundle != str(bdir)


# ---------------------------------------------------------------------------
# 13. [P1] Compressed Slurm array IDs in squeue (`123_[1-8%2]`) expanded cleanly
# ---------------------------------------------------------------------------


def test_r3_13_compressed_slurm_array_in_squeue_resolved():
    seen_scripts: list[str] = []

    class _FakeTransport:
        def run_script(self, script, *args, **kwargs):
            seen_scripts.append(script)
            payload = {
                "exec": {},
                "squeue": {
                    "123_[1-8%2]": {"state": "PENDING", "reason": "Resources"},
                },
                "sacct": {},
                "scheduler_error": None,
            }
            return subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")

    sched = SlurmScheduler(_FakeTransport())  # type: ignore[arg-type]
    statuses = sched.inspect_many(
        [("t1", "123_1", "/tmp/b1"), ("t8", "123_8", "/tmp/b8")]
    )
    assert any('"-r"' in s for s in seen_scripts)
    assert statuses["t1"].state == "running"
    assert statuses["t8"].state == "running"


# ---------------------------------------------------------------------------
# 14. [P1] Remote SSH setup_script uploaded & sourced from remote dir (not local path)
# ---------------------------------------------------------------------------


def test_r3_14_ssh_setup_script_staged_to_remote_bundle(tmp_path: Path):
    local_setup = tmp_path / "env.sh"
    local_setup.write_text("export MY_HPC_ENV=1\n", encoding="utf-8")
    bundle = build_task_bundle(
        tmp_path / "bundles",
        kind="stage_train",
        payload={"backend": "toy"},
        input_files={},
    )

    class _RecordingTransport:
        def __init__(self, work_root: str) -> None:
            self.work_root = work_root
            self.uploaded_files: dict[str, str] = {}

        def remote_bundle_path(self, local_bundle: Path, workflow_id: str) -> str:
            return f"{self.work_root}/{workflow_id}/tasks/{local_bundle.name}"

        def deploy_many(self, bundles, *, workflow_id: str = "default") -> dict[Path, str]:
            return {Path(b): self.remote_bundle_path(Path(b), workflow_id) for b in bundles}

        def sync_directory(self, local_dir: Path, remote_dir: str) -> None:
            pass

        def upload_text(self, remote_path: str, content: str, *, mode: str = "0644") -> None:
            self.uploaded_files[remote_path] = content

        def run(self, argv, *, check=False, **kwargs):
            return subprocess.CompletedProcess(argv, 0, stdout="4242\n", stderr="")

        def run_script(self, script: str, *args: str, check: bool = False, **kwargs):
            return subprocess.CompletedProcess([], 0, stdout="99999\n", stderr="")

    # 14a. Remote SlurmExecutor
    slurm_target = ExecutionTarget.from_mapping(
        "hpc_slurm",
        {
            "executor": "slurm",
            "host": "hpc.example.edu",
            "work_root": "/remote/work",
            "setup_script": str(local_setup),
        },
    )
    t_slurm = _RecordingTransport("/remote/work")
    ex_slurm = SlurmExecutor(slurm_target, workflow_id="wf1")
    ex_slurm.transport = t_slurm  # type: ignore[assignment]
    ex_slurm.scheduler = SlurmScheduler(t_slurm)  # type: ignore[arg-type]
    ex_slurm.launch(bundle.bundle_dir, worker_command="neptrain stage-worker .")
    remote_dir = f"/remote/work/wf1/tasks/{bundle.bundle_dir.name}"
    slurm_setup_keys = [k for k in t_slurm.uploaded_files if k.startswith(f"{remote_dir}/.neptrain-setup-") and k.endswith(".sh")]
    assert len(slurm_setup_keys) == 1
    assert "MY_HPC_ENV=1" in t_slurm.uploaded_files[slurm_setup_keys[0]]
    sbatch_text = t_slurm.uploaded_files[f"{remote_dir}/submit.sh"]
    assert slurm_setup_keys[0] in sbatch_text
    assert str(local_setup) not in sbatch_text

    # 14b. Remote ProcessExecutor
    proc_target = ExecutionTarget.from_mapping(
        "hpc_proc",
        {
            "executor": "process",
            "host": "hpc.example.edu",
            "work_root": "/remote/work",
            "setup_script": str(local_setup),
        },
    )
    t_proc = _RecordingTransport("/remote/work")
    ex_proc = ProcessExecutor(proc_target, workflow_id="wf1")
    ex_proc.transport = t_proc  # type: ignore[assignment]
    ex_proc.launch(bundle.bundle_dir, worker_command="neptrain stage-worker .")
    proc_setup_keys = [k for k in t_proc.uploaded_files if k.startswith(f"{remote_dir}/.neptrain-setup-") and k.endswith(".sh")]
    assert len(proc_setup_keys) == 1
    submit_text = t_proc.uploaded_files[f"{remote_dir}/submit.sh"]
    assert proc_setup_keys[0] in submit_text
    assert str(local_setup) not in submit_text


# ---------------------------------------------------------------------------
# 15. [P1] Atomic PID lock ownership rejects recycled PID mismatch
# ---------------------------------------------------------------------------


def test_r3_15_atomic_pid_lock_rejects_recycled_pid_mismatch(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)

    # Spawn a real child process that holds daemon_lock (writing its own PID inside)
    ready_file = tmp_path / "ready"
    holder_code = f"""
import sys, time
sys.path.insert(0, {str(Path('src').resolve())!r})
from pathlib import Path
from NepTrain.runtime.persistence import file_lock
with file_lock(Path({str(ws.daemon_lock)!r})):
    Path({str(ready_file)!r}).write_text("ok", encoding="utf-8")
    time.sleep(10)
"""
    proc = subprocess.Popen([sys.executable, "-c", holder_code])
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready_file.is_file()

        # Case A: controller.pid has a DIFFERENT live PID (current test PID) -> MUST return None!
        ws.controller_pid.write_text(f"{os.getpid()}\n", encoding="utf-8")
        assert read_controller_pid(ws) is None

        # Case B: controller.pid matches actual lock holder PID -> returns that PID!
        ws.controller_pid.write_text(f"{proc.pid}\n", encoding="utf-8")
        assert read_controller_pid(ws) == proc.pid
    finally:
        proc.terminate()
        proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# 16. [P1] Worker forwards n_cpu and respects NEPTRAIN_MPIEXEC / NEPTRAIN_LMP_COMMAND
# ---------------------------------------------------------------------------


def test_r3_16_worker_forwards_n_cpu_and_md_env_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 16a. Controller puts target.cpus_per_task=16 into stage_label bundle & worker forwards n_cpu=16
    proj_yaml = _build_vasp_project(
        tmp_path / "seed",
        target_overrides={"executor": "slurm", "cpus_per_task": 16},
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    sel_file = ws.stage_dir(1, StageName.SELECT) / "selected.xyz"
    write_extxyz(sel_file, _labeled_al_frames(1))

    ctrl = WorkflowController(ws)
    ctx = StageContext(
        workspace=ws,
        config=cfg,
        runtime=ToyRuntime(),
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={"selected": sel_file},
    )
    stage_run = ctrl._prepare_stage_run(ctx, StageName.LABEL)
    assert isinstance(stage_run, StageRun)
    label_bundle_dir = Path(stage_run.tasks[0].bundle_dir)

    seen_label_req: list[LabelRequest] = []

    def _fake_label(req: LabelRequest, backend: str) -> LabelResult:
        seen_label_req.append(req)
        out = req.output_file
        write_extxyz(out, _labeled_al_frames(1))
        return LabelResult(backend=backend, output_file=out, frames=_labeled_al_frames(1))

    monkeypatch.setattr("NepTrain.backends.dispatch.label", _fake_label)
    assert run_stage_worker(label_bundle_dir) == 0
    assert seen_label_req and seen_label_req[0].settings["n_cpu"] == 16

    # 16b. stage_explore worker honors NEPTRAIN_MPIEXEC & NEPTRAIN_LMP_COMMAND
    monkeypatch.setenv("NEPTRAIN_MPIEXEC", "srun --mpi=pmix")
    monkeypatch.setenv("NEPTRAIN_LMP_COMMAND", "/opt/lmp_kokkos")
    seen_md_req: list[MdRequest] = []

    def _fake_run_md(req: MdRequest, backend: str) -> MdResult:
        seen_md_req.append(req)
        write_extxyz(req.output_file, [req.atoms])
        return MdResult(backend=backend, trajectory=req.output_file, run_directory=req.output_dir, completed=True)

    monkeypatch.setattr("NepTrain.backends.dispatch.run_md", _fake_run_md)
    s_file = tmp_path / "struct.xyz"
    m_file = tmp_path / "nep.txt"
    write_extxyz(s_file, [bulk("Al", "fcc", a=4.05)])
    m_file.write_text("nep4 1 Al\n", encoding="utf-8")
    md_bundle = build_task_bundle(
        tmp_path / "md_bundles",
        kind="stage_explore",
        payload={
            "backend": "lammps",
            "temperature": 300.0,
            "pressure_gpa": 0.0,
            "steps": 100,
            "seed": 1,
            "replica": 1,
            "mpi_ranks": 4,
        },
        input_files={"structure.xyz": s_file, "nep.txt": m_file},
    )
    assert run_stage_worker(md_bundle.bundle_dir) == 0
    assert seen_md_req
    assert seen_md_req[0].mpiexec == "srun --mpi=pmix"
    assert seen_md_req[0].lmp_command == "/opt/lmp_kokkos"


# ---------------------------------------------------------------------------
# 17. [P1] Manual directory labeling with --force never re-reads old output inside same dir
# ---------------------------------------------------------------------------


def test_r3_17_manual_directory_label_force_excludes_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    in_dir = tmp_path / "structures"
    in_dir.mkdir()
    write_extxyz(in_dir / "a.xyz", _labeled_al_frames(1, seed=61))
    out_file = in_dir / "out.xyz"
    write_extxyz(out_file, _labeled_al_frames(3, seed=62))  # Stale output with 3 frames!

    seen_input_counts: list[int] = []

    def _fake_label(req: LabelRequest, backend: str) -> LabelResult:
        frames = read_structures(req.source)
        seen_input_counts.append(len(frames))
        write_extxyz(req.output_file, frames)
        return LabelResult(backend=backend, output_file=req.output_file, frames=frames)

    monkeypatch.setattr("NepTrain.backends.dispatch.label", _fake_label)
    res = run_manual_label(
        in_dir,
        output_path=out_file,
        backend="model",
        runner="echo ok",
        force=True,
    )
    assert seen_input_counts == [1]
    assert res.metrics["labeled_count"] == 1


# ---------------------------------------------------------------------------
# 18. [P1] CLI `neptrain label --backend model --runner ...` works cleanly
# ---------------------------------------------------------------------------


def test_r3_18_cli_label_accepts_and_forwards_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parser = build_parser()
    args = parser.parse_args(
        ["label", "in.xyz", "--backend", "model", "--runner", "my-teacher-cmd", "-o", "out.xyz"]
    )
    assert args.runner == "my-teacher-cmd"

    captured: dict[str, Any] = {}

    def _fake_run_manual_label(structures, **kwargs):
        captured["structures"] = structures
        captured.update(kwargs)
        from NepTrain.manual.runner import ManualTaskResult

        return ManualTaskResult(operation_id="op1", kind="label", state="completed", output_path=str(kwargs["output_path"]))

    monkeypatch.setattr("NepTrain.cli.cli.run_manual_label", _fake_run_manual_label)
    rc = cli_main(
        [
            "label",
            str(tmp_path / "in.xyz"),
            "--backend",
            "model",
            "--runner",
            "my-teacher-cmd",
            "-o",
            str(tmp_path / "out.xyz"),
            "--json",
        ]
    )
    assert rc == 0
    assert captured["backend"] == "model"
    assert captured["runner"] == "my-teacher-cmd"


# ---------------------------------------------------------------------------
# 19. [P1] EXTXYZ float roundtrip preserves exact structure_id
# ---------------------------------------------------------------------------


def test_r3_19_extxyz_float_roundtrip_structure_id_stable(tmp_path: Path):
    fe = Atoms("Fe", positions=[[3.123456785, 0.0, 0.0]], cell=[10.0, 10.0, 10.0], pbc=True)
    sid_before = structure_id(fe)
    xyz = tmp_path / "fe.xyz"
    write_extxyz(xyz, [fe])
    fe_after = read_structures(xyz)[0]
    sid_after = structure_id(fe_after)
    assert sid_before == sid_after


# ---------------------------------------------------------------------------
# 20. [P1] Missing optional training.test_path warns & skips; missing restart/response still fails
# ---------------------------------------------------------------------------


def test_r3_20_missing_optional_test_path_warns_and_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    train_xyz = tmp_path / "train.xyz"
    nep_in = tmp_path / "nep.in"
    write_extxyz(train_xyz, _labeled_al_frames(2))
    nep_in.write_text("type 1 Al\nversion 4\n", encoding="utf-8")

    seen_reqs: list[TrainingRequest] = []

    def _fake_train(req: TrainingRequest, backend: str) -> TrainingResult:
        seen_reqs.append(req)
        best = req.output_dir / "nep.txt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_text("nep4 1 Al\n", encoding="utf-8")
        return TrainingResult(backend=backend, best_model=best, final_model=best, checkpoint=None)

    monkeypatch.setattr("NepTrain.backends.dispatch.train", _fake_train)

    # Missing test_file -> warn & skip (test_file=None)
    with caplog.at_level(logging.WARNING):
        dispatch_train(
            backend="gpumd",
            train_file=train_xyz,
            config_file=nep_in,
            work_dir=tmp_path / "work",
            output_model=tmp_path / "out_nep.txt",
            test_file=tmp_path / "missing_test.xyz",
        )
    assert seen_reqs and seen_reqs[0].test_file is None
    assert any("training.test_path" in rec.message for rec in caplog.records)

    # Missing restart_file or response_file MUST still raise TrainingError!
    with pytest.raises(TrainingError, match="restart_file"):
        dispatch_train(
            backend="gpumd",
            train_file=train_xyz,
            config_file=nep_in,
            work_dir=tmp_path / "work2",
            output_model=tmp_path / "out_nep2.txt",
            restart_file=tmp_path / "missing_restart.pt",
        )
    with pytest.raises(TrainingError, match="response_file"):
        dispatch_train(
            backend="gpumd",
            train_file=train_xyz,
            config_file=nep_in,
            work_dir=tmp_path / "work3",
            output_model=tmp_path / "out_nep3.txt",
            response_file=tmp_path / "missing_response.xyz",
        )

    # Distributed controller _prepare_stage_run(TRAIN) skips missing test_path, fails missing response_path
    proj_yaml = _build_vasp_project(
        tmp_path / "seed_dist",
        target_overrides={"executor": "slurm"},
    )
    wf_dir = tmp_path / "wf_dist"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    raw = load_project_config(ws.project_file).to_dict()
    raw["training"]["test_path"] = str(tmp_path / "missing_test.xyz")
    cfg_missing_test = ProjectConfig.from_mapping(raw)
    ctrl = WorkflowController(ws)
    ctrl.config = cfg_missing_test
    ctx = StageContext(
        workspace=ws,
        config=cfg_missing_test,
        runtime=ToyRuntime(),
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        previous_artifacts={},
        previous_signals={},
        current_artifacts={},
    )
    run_ok = ctrl._prepare_stage_run(ctx, StageName.TRAIN)
    assert isinstance(run_ok, StageRun)
    desc = json.loads((Path(run_ok.tasks[0].bundle_dir) / "task.json").read_text(encoding="utf-8"))
    assert "test.xyz" not in desc["inputs"]

    raw_resp = cfg_missing_test.to_dict()
    raw_resp["training"]["response_path"] = str(tmp_path / "missing_resp.xyz")
    cfg_missing_resp = ProjectConfig.from_mapping(raw_resp)
    with pytest.raises(WorkflowError, match="response_path"):
        ctrl._prepare_stage_run(replace(ctx, config=cfg_missing_resp), StageName.TRAIN)


# ---------------------------------------------------------------------------
# 21. [P1] Finalization explore failure commits accepted=False & preserves latest_accepted_generation
# ---------------------------------------------------------------------------


def test_r3_21_finalization_failure_sets_accepted_false_and_preserves_latest_accepted(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    ctrl = WorkflowController(ws, runtime=ToyRuntime())

    # Generation 1 accepted cleanly
    ledger = ws.state_store.load_ledger()
    rec1 = ledger.ensure_generation(1, kind="acquisition")
    rec1.complete = True
    rec1.accepted = True
    ledger.latest_accepted_generation = 1
    ws.state_store.save_ledger(ledger)

    # Generation 2 is finalization: train activated, explore returns final_passed=False
    rec2 = ledger.ensure_generation(2, kind="finalization")
    ws.state_store.save_ledger(ledger)
    ctrl._commit_stage(
        ledger,
        rec2,
        StageName.TRAIN,
        StageOutcome(metrics={"candidate_activated": True}),
    )
    ctrl._commit_stage(
        ledger,
        rec2,
        StageName.EXPLORE,
        StageOutcome(metrics={"final_passed": False, "failed_attempts": 1}),
    )

    final_ledger = ws.state_store.load_ledger()
    g2 = final_ledger.get_generation(2)
    assert g2 is not None
    assert g2.complete is True
    assert g2.accepted is False
    assert final_ledger.latest_accepted_generation == 1


def test_resume_label_repairs_only_unsubmitted_bundles(tmp_path):
    import shutil
    from NepTrain.runtime.bundle import verify_task_bundle

    proj = _build_vasp_project(tmp_path / "seed", target_overrides={"executor": "slurm"})
    prepare_workflow(proj, output_dir=tmp_path / "wf")
    ws = WorkflowWorkspace(tmp_path / "wf")
    controller = WorkflowController(ws)
    selected = ws.stage_dir(1, StageName.SELECT) / "selected.xyz"
    write_extxyz(selected, _labeled_al_frames(2))
    ctx = StageContext(workspace=ws, config=controller.config, runtime=ToyRuntime(), generation=1,
                       generation_kind="acquisition", config_revision=1, previous_artifacts={},
                       previous_signals={}, current_artifacts={"selected": selected})
    run = controller._prepare_stage_run(ctx, StageName.LABEL)
    first, second = run.tasks
    first.status = "submitting"
    first.payload["submission_tag"] = "accepted"
    state = ws.state_store.load_state()
    state.active_run = run
    ws.state_store.save_state(state)

    class Scheduler:
        def find_job_by_name(self, name, *, array_index=None):
            assert name == "accepted"
            return "100"

        def launch(self, path, **kwargs):
            assert path == Path(second.bundle_dir)
            assert verify_task_bundle(path)["task_id"] == path.name
            return TaskHandle(path.name, "slurm", second.target_name, str(path), job_id="101")

        def inspect_many(self, handles):
            return {handle.task_id: TaskStatus("running") for handle in handles}

    for task in run.tasks:
        shutil.rmtree(task.bundle_dir)
    selected.unlink()
    resumed = WorkflowController(ws, executor_factory=lambda _: Scheduler())
    resumed._tick_active_run(ws.state_store.load_state(), ctx)
    first, second = ws.state_store.load_state().active_run.tasks
    assert [task.task_handle().job_id for task in (first, second)] == ["100", "101"]
    assert not Path(first.bundle_dir).exists()
    assert Path(second.bundle_dir).is_dir()
