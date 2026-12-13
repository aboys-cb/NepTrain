"""Boundary-penetrating regression tests for ALL round-2 expert review findings."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.backends.md.lammps import LammpsRunResult
from NepTrain.backends.md.run import MdRequest
from NepTrain.backends.training.runner import TrainingError, TrainingRequest, TrainingResult
from NepTrain.cli.resources import pin_vasp_resources
from NepTrain.config.loader import load_project_config, save_project_config
from NepTrain.config.schema import (
    ActivationGuardConfig,
    ConfigError,
    ConvergenceConfig,
    ExecutionTarget,
    HealthPolicyConfig,
    ProjectConfig,
)
from NepTrain.manual.runner import (
    ManualTaskError,
    run_manual_label,
    run_manual_md,
)
from NepTrain.runtime.bundle import (
    build_task_bundle,
    load_task_result,
    write_execution_state,
    write_task_result,
)
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.persistence import atomic_write_json, file_lock
from NepTrain.runtime.protocol import ExecutionError, TaskHandle, TaskStatus
from NepTrain.runtime.slurm import SlurmScheduler
from NepTrain.runtime.transport import Transport
from NepTrain.scientific.coverage import TrajectoryCoverage, build_coverage
from NepTrain.scientific.data import (
    INPUT_STRUCTURE_ID_KEY,
    compatible_dft_reference,
    structure_id,
)
from NepTrain.scientific.select import select_structures
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.acquisition import assess_new_labels
from NepTrain.workflow.activation import evaluate_activation_guard
from NepTrain.workflow.controller import WorkflowController, WorkflowError
from NepTrain.workflow.daemon import read_controller_pid
from NepTrain.workflow.lifecycle import (
    prepare_workflow,
    restart_workflow,
    resume_workflow,
    start_workflow,
)
from NepTrain.workflow.scenario import (
    ScenarioProgress,
    plan_generation_attempts,
    update_scenario_progress,
)
from NepTrain.workflow.stage_worker import run_stage_worker
from NepTrain.workflow.stages import StageContext
from NepTrain.workflow.stages.evaluate import _credit_post_label_coverage, run_evaluate_stage
from NepTrain.workflow.stages.explore import run_explore_stage
from NepTrain.workflow.stages.runtime_adapters import ProductionRuntime, ToyRuntime
from NepTrain.workflow.stages.select import _dft_protocol_context
from NepTrain.workflow.state import (
    CommittedStage,
    PauseReason,
    StageName,
    StageRun,
    TaskItem,
)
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


def _build_vasp_project(seed_dir: Path, *, kspacing: float = 0.2, max_gens: int = 3) -> Path:
    seed_dir.mkdir(parents=True, exist_ok=True)
    write_extxyz(seed_dir / "train.xyz", _labeled_al_frames(4))
    sdir = seed_dir / "structures"
    sdir.mkdir(exist_ok=True)
    write_extxyz(sdir / "al.xyz", [bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))])
    (seed_dir / "nep.in").write_text("type 1 Al\nversion 4\ngeneration 10\n", encoding="utf-8")
    (seed_dir / "md.in").write_text("# md\n", encoding="utf-8")
    (seed_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")
    pot_root = seed_dir / "potpaw"
    (pot_root / "Al").mkdir(parents=True, exist_ok=True)
    (pot_root / "Al" / "POTCAR").write_text(
        "PAW_PBE Al 04Jan2001\nTITEL = PAW_PBE Al 04Jan2001\nVRHFIN =Al: s2p1\n",
        encoding="utf-8",
    )
    pin_vasp_resources(pot_root, output_path=seed_dir / "vasp-resources.json", elements=["Al"])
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
                        "id": "al-route",
                        "structures": ["./structures/al.xyz"],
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
                "selection": {"max_selected": 2, "novelty": 0.0},
            },
            "labeling": {
                "backend": "vasp",
                "input_path": "./INCAR",
                "resource_path": str(pot_root),
                "potcar_manifest_path": "./vasp-resources.json",
                "kpoint_mode": "kspacing",
                "kspacing": kspacing,
            },
            "workflow": {
                "id": "r2-vasp-wf",
                "max_model_generations": max_gens,
                "seed": 20260727,
            },
        },
        proj_yaml,
    )
    return proj_yaml


# ---------------------------------------------------------------------------
# 1. [P1] SSH upload_text must write content as data, NEVER execute on login node
# ---------------------------------------------------------------------------


def test_r2_p1_ssh_upload_text_writes_file_without_executing_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = ExecutionTarget(name="hpc", executor="slurm", host="user@cluster")
    transport = Transport(target)
    dest = tmp_path / "remote_dir" / "submit.sh"
    side_effect_marker = tmp_path / "MUST_NOT_BE_EXECUTED"
    payload = f"#!/bin/bash\n# comment\ntouch {side_effect_marker}\necho hi\n"

    real_run = subprocess.run

    def fake_ssh_run(argv, *, input=None, capture_output=True, text=True, timeout=60):
        # Simulate ssh executing remote_cmd via remote login shell `/bin/sh -c <remote_cmd>`
        remote_cmd = argv[-1]
        return real_run(
            ["/bin/sh", "-c", remote_cmd],
            input=input,
            capture_output=capture_output,
            text=text,
            timeout=timeout,
        )

    monkeypatch.setattr("NepTrain.runtime.transport.subprocess.run", fake_ssh_run)
    transport.upload_text(str(dest), payload, mode="0755")

    assert dest.is_file()
    assert dest.read_text(encoding="utf-8") == payload
    assert not side_effect_marker.exists(), "uploaded script content was executed on login node!"
    assert (dest.stat().st_mode & 0o777) == 0o755


# ---------------------------------------------------------------------------
# 2. [P1] Distributed stage_select worker runs cleanly (extra_missing kwarg)
# ---------------------------------------------------------------------------


def test_r2_p1_stage_select_worker_executes_without_kwarg_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    frames = _labeled_al_frames(4)
    refs_xyz = write_extxyz(tmp_path / "train.xyz", frames[:2])
    cands = [frames[2].copy(), frames[3].copy()]
    cands[0].info["attempt_id"] = "att-1"
    cands[1].info["attempt_id"] = "att-2"
    cands_xyz = write_extxyz(tmp_path / "candidates.xyz", cands)
    model_file = tmp_path / "nep.txt"
    model_file.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")

    rt = ToyRuntime()
    monkeypatch.setattr(
        "NepTrain.workflow.stage_worker.compute_structure_descriptors",
        lambda fs, **kw: rt.descriptors(
            model_file, fs, reduction=kw.get("reduction", "global_mean"), elements=kw.get("elements", ["Al"])
        ),
    )

    for max_extra in (0, 1):
        bundle = build_task_bundle(
            tmp_path / f"bundles_{max_extra}",
            kind="stage_select",
            payload={
                "max_selected": 1,
                "max_extra_selected": max_extra,
                "novelty": 0.0,
                "descriptor_reduction": "global_mean",
                "seed": 1,
            },
            input_files={"candidates.xyz": cands_xyz, "train.xyz": refs_xyz, "nep.txt": model_file},
        )
        rc = run_stage_worker(bundle.bundle_dir)
        assert rc == 0
        meta, arts = load_task_result(bundle.bundle_dir)
        assert arts["selected"].is_file()
        assert meta["metrics"]["selected_count"] >= 1


# ---------------------------------------------------------------------------
# 3. [P1] DFT labeling and selection produce IDENTICAL protocol IDs (None vs [])
# ---------------------------------------------------------------------------


def test_r2_p1_dft_label_and_select_protocol_roundtrip_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_yaml = _build_vasp_project(tmp_path / "seed_proto", kspacing=0.2)
    wf_dir = tmp_path / "wf_proto"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    al_frame = _labeled_al_frames(1)[0]
    in_xyz = write_extxyz(tmp_path / "in.xyz", [al_frame])

    def fake_run_vasp(ns: Any) -> list[Atoms]:
        out = al_frame.copy()
        out.calc = SinglePointCalculator(
            out, energy=al_frame.get_potential_energy(), forces=al_frame.get_forces()
        )
        out.info["virial"] = al_frame.info["virial"]
        write_extxyz(Path(ns.out_file_path), [out])
        return [out]

    monkeypatch.setattr("NepTrain.backends.labeling.vasp.run.run_vasp", fake_run_vasp)
    lb = cfg.labeling
    lbl_res = dispatch_label(
        backend="vasp",
        structures_file=in_xyz,
        work_dir=tmp_path / "vasp_work",
        output_file=tmp_path / "labeled.xyz",
        input_file=Path(lb.input_path),
        resource_dir=Path(lb.resource_path),
        manifest_file=Path(lb.potcar_manifest_path),
        kpoint_mode=lb.kpoint_mode,
        kspacing=lb.kspacing,
        gamma_centered=lb.gamma_centered,
        constrained_elements=lb.constrained_elements,  # empty tuple ()
        hubbard=lb.hubbard,
    )
    persisted = read_structures(lbl_res.output_file)
    assert len(persisted) == 1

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
    dft_backend, dft_protocols = _dft_protocol_context(ctx)
    assert dft_backend == "vasp"
    assert compatible_dft_reference(persisted[0], dft_backend, dft_protocols) is True

    # Verify next-generation selection deduplicates this freshly labeled structure!
    rt = ToyRuntime()
    model = tmp_path / "m.txt"
    model.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")
    d_one = rt.descriptors(model, [al_frame], reduction="global_mean", elements=["Al"])
    sel = select_structures(
        [al_frame],
        references=persisted,
        candidate_descriptors=d_one,
        reference_descriptors=d_one,
        max_selected=1,
        novelty=0.0,
        compatible_dft_backend=dft_backend,
        compatible_dft_protocols=dft_protocols,
    )
    assert len(sel.selected_frames) == 0


# ---------------------------------------------------------------------------
# 4. [P1] DFT production certification requires coverage + DeltaSpin input ID crediting
# ---------------------------------------------------------------------------


def test_r2_p1_dft_production_cert_requires_coverage_and_deltaspin_input_id(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed_cert")
    cfg = load_project_config(proj_yaml)
    plan, prog0 = plan_generation_attempts(cfg, generation=1, history={})
    sid = plan[0].scenario_id
    prog_long = dict(prog0)
    prog_long[sid] = replace(prog_long[sid], level_index=3)
    plan_prod, prog_prod = plan_generation_attempts(
        cfg, generation=4, history={k: v.to_dict() for k, v in prog_long.items()}
    )

    # Part A: DFT scenario with attempt_coverage=None MUST NOT certify production_ready!
    updated_no_cov, _ = update_scenario_progress(
        prog_prod,
        [{**a.to_dict(), "completed": True} for a in plan_prod],
        active_model_sha256="sha-dft",
        config=cfg,
        attempt_coverage=None,
        evidence_accepted=True,
    )
    assert updated_no_cov[sid].level_index == 3
    assert updated_no_cov[sid].certified_model_sha256 is None

    # Part B: DeltaSpin Fe frame whose output spin relaxes 2.00 -> 1.99 uB credits via input_structure_id!
    fe_in = bulk("Fe", "bcc", a=2.87)
    fe_in.arrays["spin"] = np.array([[0.0, 0.0, 2.00]], dtype=float)
    fe_in.info["attempt_id"] = "att-spin-1"
    fe_in.info["scenario_attempt_id"] = "att-spin-1"
    in_sid = structure_id(fe_in)

    fe_ref = bulk("Fe", "bcc", a=2.87)
    fe_ref.positions = fe_ref.positions + 0.1
    fe_ref.arrays["spin"] = np.array([[0.0, 0.0, 2.50]], dtype=float)
    fe_ref.arrays["mforce"] = np.zeros((1, 3), dtype=float)
    fe_ref.calc = SinglePointCalculator(fe_ref, energy=-8.0, forces=np.zeros((1, 3)))
    fe_ref.info["virial"] = np.eye(3) * (-0.2)
    fe_ref.info["neptrain_label_origin"] = "dft"
    fe_ref.info["neptrain_label_backend"] = "vasp"
    model_file = tmp_path / "spin_model.txt"
    model_file.write_text("spin-model\n", encoding="utf-8")
    cov_path = tmp_path / "coverage.npz"
    wf_dir = tmp_path / "wf_spin_cov"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    ctx = StageContext(
        workspace=ws,
        config=cfg,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        runtime=ToyRuntime(),
        previous_artifacts={},
        current_artifacts={"coverage": cov_path, "active_model": model_file},
        previous_signals={},
    )
    _, protocols = _dft_protocol_context(ctx)
    fe_ref.info["neptrain_dft_protocol_sha256"] = protocols[0]

    build_coverage(
        cov_path,
        [fe_in],
        [in_sid],
        {in_sid: np.array([1.0, 0.0, 0.0])},
        [fe_ref],
        np.array([[10.0, 0.0, 0.0]]),
        seeds={},
        model=file_sha256(model_file),
        threshold=0.05,
        backend="vasp",
        protocol=protocols[0],
        reference_protocols=protocols,
    )

    # Relaxed output frame has different final spin (1.99 vs 2.00), so structure_id(fe_out) != in_sid!
    fe_out = fe_in.copy()
    fe_out.arrays["spin"] = np.array([[0.0, 0.0, 1.99]], dtype=float)
    fe_out.info[INPUT_STRUCTURE_ID_KEY] = in_sid
    assert structure_id(fe_out) != in_sid

    assert _credit_post_label_coverage(ctx, [fe_out]) == {"att-spin-1": False}
    fe_out.info.update(neptrain_label_origin="dft", neptrain_label_backend="vasp",
                       neptrain_dft_protocol_sha256="unrelated")
    assert _credit_post_label_coverage(ctx, [fe_out]) == {"att-spin-1": False}
    fe_out.info["neptrain_dft_protocol_sha256"] = protocols[-1]
    att_cov = _credit_post_label_coverage(ctx, [fe_out])
    assert att_cov == {"att-spin-1": True}
    fe_out.arrays["spin"][:] = fe_in.arrays["spin"]
    fe_out.info[INPUT_STRUCTURE_ID_KEY] = "a" * 64
    assert _credit_post_label_coverage(ctx, [fe_out]) == {"att-spin-1": False}
    del fe_out.info[INPUT_STRUCTURE_ID_KEY]
    assert _credit_post_label_coverage(ctx, [fe_out]) == {"att-spin-1": True}


# ---------------------------------------------------------------------------
# 5. [P1] Unusable MD frames (bad_tail) filtered in local & distributed + strict health schema
# ---------------------------------------------------------------------------


def test_r2_p1_bad_tail_unusable_frames_filtered_and_health_validated(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed_tail")
    wf_dir = tmp_path / "wf_tail"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)
    model = tmp_path / "m.txt"
    model.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")

    good_frame, bad_frame = _labeled_al_frames(2)
    good_frame.info["md_window"] = "healthy"
    good_frame.info["md_frame_usable"] = True
    bad_frame.info["md_window"] = "bad_tail"
    bad_frame.info["md_frame_usable"] = False

    class BadTailRuntime(ToyRuntime):
        def run_md_attempt(self, **kwargs: Any) -> dict[str, Any]:
            work_dir = Path(kwargs["work_dir"])
            work_dir.mkdir(parents=True, exist_ok=True)
            traj = write_extxyz(work_dir / "trajectory.xyz", [good_frame, bad_frame])
            return {
                "completed": False,
                "trajectory_file": str(traj),
                "failure_reason": "trajectory_health",
                "requested_steps": kwargs["steps"],
            }

    ctx = StageContext(
        workspace=ws,
        config=cfg,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        runtime=BadTailRuntime(),
        previous_artifacts={},
        current_artifacts={"active_model": model, "active_model_sha256": "sha1"},
        previous_signals={},
    )
    out = run_explore_stage(ctx)
    kept = read_structures(out.artifacts["candidates"])
    assert len(kept) == 1
    assert kept[0].info.get("md_window") == "healthy"

    # Also test distributed explore finalization filters bad_tail
    ctrl = WorkflowController(ws, runtime=BadTailRuntime())
    bundle = build_task_bundle(
        ws.tasks_dir,
        kind="stage_explore",
        payload={"backend": "toy"},
        input_files={"nep.txt": model},
    )
    b_traj = bundle.bundle_dir / "output" / "trajectory.xyz"
    b_traj.parent.mkdir(parents=True, exist_ok=True)
    write_extxyz(b_traj, [good_frame, bad_frame])
    write_task_result(
        bundle.bundle_dir,
        task_id=bundle.task_id,
        artifacts={"trajectory": b_traj},
        metrics={"completed": False, "failure_reason": "trajectory_health"},
    )
    plan, _ = plan_generation_attempts(cfg, generation=2, history={})
    run = StageRun(
        generation=2,
        stage=StageName.EXPLORE.value,
        tasks=[
            TaskItem(
                item_id=plan[0].attempt_id,
                display_name=plan[0].display_name,
                target_name="local",
                bundle_dir=str(bundle.bundle_dir),
                status="completed",
                collected=True,
                payload={"attempt": plan[0].to_dict()},
            )
        ],
    )
    ctx2 = replace(ctx, generation=2)
    dist_out = ctrl._finalize_stage_run(ctx2, run)
    dist_kept = read_structures(dist_out.artifacts["candidates"])
    assert len(dist_kept) == 1
    assert dist_kept[0].info.get("md_window") == "healthy"

    # Neither a scheduler success nor a completed flag alone proves an MD run.
    write_task_result(bundle.bundle_dir, task_id=bundle.task_id, artifacts={}, metrics={"completed": True})
    missing = ctrl._finalize_stage_run(ctx2, run)
    assert missing.metrics["completed_attempts"] == 0
    assert "missing" in json.loads(missing.artifacts["attempts"].read_text())["attempts"][0]["failure_reason"]

    # HealthPolicyConfig must reject unsupported keys instead of silently dropping them!
    with pytest.raises(ConfigError):
        HealthPolicyConfig.from_mapping({"min_spin_norm": 0.5})
    with pytest.raises(ConfigError):
        HealthPolicyConfig.from_mapping({"max_temperature_ratio": 2.0})
    valid_h = HealthPolicyConfig.from_mapping(
        {"max_mforce": 50.0, "spin_magnitude_by_element": {"Fe": {"min": 1.0, "max": 4.0}}}
    )
    assert valid_h.max_mforce == 50.0
    assert valid_h.spin_magnitude_by_element["Fe"] == {"min": 1.0, "max": 4.0}


# ---------------------------------------------------------------------------
# 6. [P1] TorchNEP cross-gen uses finetune_from; GPUMD preserves restart_steps=321
# ---------------------------------------------------------------------------


def test_r2_p1_torchnep_cross_generation_uses_finetune_from_not_resume_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    frames = _labeled_al_frames(3)
    train_xyz = write_extxyz(tmp_path / "train.xyz", frames)
    nep_in = tmp_path / "nep.in"
    nep_in.write_text("type 1 Al\nversion 4\ngeneration 5\n", encoding="utf-8")
    parent_ckpt = tmp_path / "parent_checkpoint.pt"
    parent_ckpt.write_text("weights", encoding="utf-8")

    captured: list[tuple[str, TrainingRequest]] = []

    def fake_train(req: TrainingRequest, backend: str) -> TrainingResult:
        captured.append((backend, req))
        req.output_dir.mkdir(parents=True, exist_ok=True)
        model = req.output_dir / "nep.txt"
        model.write_text("nep4 1 Al\n", encoding="utf-8")
        ckpt = req.output_dir / "checkpoint.pt"
        ckpt.write_text("new-ckpt", encoding="utf-8")
        return TrainingResult(backend=backend, best_model=model, final_model=model, checkpoint=ckpt, outputs={})

    monkeypatch.setattr("NepTrain.backends.dispatch.train", fake_train)

    # Local ProductionRuntime with torchnep
    proj_yaml = _build_vasp_project(tmp_path / "seed_tn")
    cfg = load_project_config(proj_yaml)
    cfg_tn = replace(
        cfg,
        training=replace(cfg.training, backend="torchnep", restart=True, restart_steps=321),
    )
    rt = ProductionRuntime()
    rt.train(
        config=cfg_tn,
        train_file=train_xyz,
        work_dir=tmp_path / "prod_tn",
        output_model=tmp_path / "prod_tn" / "nep.txt",
        parent_checkpoint=parent_ckpt,
        generation=2,
    )
    assert captured[-1][0] == "torchnep"
    assert captured[-1][1].finetune_file == parent_ckpt.resolve()
    assert captured[-1][1].restart_file is None

    # Distributed stage_worker with torchnep
    b_tn = build_task_bundle(
        tmp_path / "bundles_tn",
        kind="stage_train",
        payload={"backend": "torchnep", "restart": True, "continue_steps": 321, "device": "cpu"},
        input_files={"train.xyz": train_xyz, "nep.in": nep_in, "checkpoint.pt": parent_ckpt},
    )
    assert run_stage_worker(b_tn.bundle_dir) == 0
    assert captured[-1][0] == "torchnep"
    assert captured[-1][1].finetune_file is not None
    assert captured[-1][1].restart_file is None

    # Distributed stage_worker with GPUMD + restart_steps=321
    b_gp = build_task_bundle(
        tmp_path / "bundles_gp",
        kind="stage_train",
        payload={"backend": "gpumd", "restart": True, "continue_steps": 321, "device": "cpu"},
        input_files={"train.xyz": train_xyz, "nep.in": nep_in, "checkpoint.pt": parent_ckpt},
    )
    assert run_stage_worker(b_gp.bundle_dir) == 0
    assert captured[-1][0] == "gpumd"
    assert captured[-1][1].restart_file is not None
    assert captured[-1][1].finetune_file is None
    assert captured[-1][1].continue_steps == 321


# ---------------------------------------------------------------------------
# 7. [P1] Activation guard enforces virial_rmse (both regression and missing virial)
# ---------------------------------------------------------------------------


def test_r2_p1_activation_guard_enforces_virial_rmse(tmp_path: Path):
    anchors = _labeled_al_frames(4)
    for f in anchors:
        f.info["scenario_id"] = "s1"

    def predict_fn(model_tag: str, frames: Any, _backend: str) -> dict[str, Any]:
        if model_tag == "parent":
            return {
                "energy": np.array([f.get_potential_energy() for f in frames]),
                "forces": [f.get_forces() for f in frames],
                "virial": [np.asarray(f.info["virial"]) / len(f) for f in frames],
            }
        if model_tag == "bad_virial":
            return {
                "energy": np.array([f.get_potential_energy() for f in frames]),
                "forces": [f.get_forces() for f in frames],
                "virial": [np.asarray(f.info["virial"]) / len(f) + 80.0 for f in frames],
            }
        return {
            "energy": np.array([f.get_potential_energy() for f in frames]),
            "forces": [f.get_forces() for f in frames],
        }

    limits = {"energy_rmse": 0.05, "force_rmse": 0.1, "virial_rmse": 0.1}
    for mode in ("balanced", "strict"):
        dec = evaluate_activation_guard(
            guard=ActivationGuardConfig(mode=mode),
            parent_model="parent",
            candidate_model="bad_virial",
            anchor_frames=anchors,
            limits=limits,
            predict_fn=predict_fn,
        )
        assert dec.activated is False
        assert any("virial_rmse" in r for r in dec.hard_regressions)

    dec_missing = evaluate_activation_guard(
        guard=ActivationGuardConfig(mode="strict"),
        parent_model="parent",
        candidate_model="no_virial",
        anchor_frames=anchors,
        limits=limits,
        predict_fn=predict_fn,
    )
    assert dec_missing.activated is False
    assert any("virial_rmse" in r for r in dec_missing.hard_regressions)


# ---------------------------------------------------------------------------
# 8. [P2] Extra selection budget specifically targets uncovered trajectory
# ---------------------------------------------------------------------------


def test_r2_p2_extra_selection_targets_exact_uncovered_trajectory():
    # 4 candidates on 4 trajectories; candidate 0 is farthest (picked by regular budget=1).
    # Cycling which of trajectories 1, 2, 3 is the ONLY uncovered trajectory MUST pick that trajectory!
    cands = _labeled_al_frames(4, seed=7)
    for idx, f in enumerate(cands):
        f.info["scenario_id"] = "s1"
        f.info["attempt_id"] = f"att-{idx}"
        f.info["scenario_attempt_id"] = f"att-{idx}"
    # Descriptor geometry: ref at origin; cand 0 at 10.0; cand 1,2,3 at 2.0, 2.1, 2.2
    ref_desc = np.array([[0.0, 0.0]])
    cand_desc = np.array([[10.0, 0.0], [2.0, 0.0], [2.1, 0.0], [2.2, 0.0]])
    ref = _labeled_al_frames(1, seed=99)[0]

    picks_by_missing = {}
    for target_idx in (1, 2, 3):
        mask = [i == target_idx for i in range(4)]
        res = select_structures(
            cands,
            references=[ref],
            candidate_descriptors=cand_desc,
            reference_descriptors=ref_desc,
            max_selected=1,
            max_extra_selected=1,
            novelty=0.1,
            extra_missing=mask,
        )
        picks_by_missing[target_idx] = res.selected_indices
    assert picks_by_missing[1] == (0, 1)
    assert picks_by_missing[2] == (0, 2)
    assert picks_by_missing[3] == (0, 3)


# ---------------------------------------------------------------------------
# 9. [P2] Convergence with acquisition_min_r2 + max_outlier_fraction (no RMSE limits)
# ---------------------------------------------------------------------------


def test_r2_p2_convergence_r2_plus_max_outlier_fraction_without_rmse_limits(tmp_path: Path):
    frames = _labeled_al_frames(4)
    model = tmp_path / "m.txt"
    model.write_text("dummy", encoding="utf-8")

    def exact_predict(_m, fs, _b):
        return {
            "energy": np.array([f.get_potential_energy() for f in fs], dtype=float),
            "forces": [f.get_forces() for f in fs],
            "virial": [np.asarray(f.info["virial"], dtype=float) / len(f) for f in fs],
        }

    conv = ConvergenceConfig(
        acquisition_max_rmse={},
        acquisition_min_r2={"energy_r2": 0.99, "force_r2": 0.99},
        max_outlier_fraction=0.05,
        min_selected=1,
        consecutive_generations=1,
    )
    assessment = assess_new_labels(
        frames,
        model=model,
        predict_fn=exact_predict,
        convergence=conv,
        production_ready=True,
        all_md_completed=True,
    )
    assert assessment.outlier_fraction == pytest.approx(0.0)
    assert assessment.acquisition_accepted is True
    assert assessment.converged is True


# ---------------------------------------------------------------------------
# 10. [P1] Slurm array reconciliation, scheduler errors, OOM stale exec, scancel non-zero
# ---------------------------------------------------------------------------


def test_r2_p1_slurm_array_reconcile_errors_oom_stale_exec_and_scancel_nonzero(tmp_path: Path):
    # 10a. Array 123_1 and 123_2 reconcile to their exact indices (NOT both 123_2)
    class FakeTransport:
        def __init__(self, mode: str = "array") -> None:
            self.mode = mode

        def run(self, argv, *, check=True, timeout=60):
            cmd = argv[0]
            if self.mode == "array":
                if cmd == "squeue":
                    return SimpleNamespace(returncode=0, stdout="123_1\n123_2\n", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if self.mode == "both_fail":
                return SimpleNamespace(returncode=1, stdout="", stderr="slurmctld unreachable")
            if self.mode == "scancel_fail":
                return SimpleNamespace(returncode=1, stdout="", stderr="Socket timed out on send/recv operation")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def run_script(self, script, *args, timeout=120, check=True):
            # Simulate squeue reporting PENDING while stale execution.json says FAILED
            payload = {
                "exec": {"t1": {"state": "FAILED", "error": "Out of memory"}},
                "squeue": {"9001": {"state": "PENDING", "reason": "Resources"}},
                "sacct": {},
                "scheduler_error": "",
            }
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    sched_arr = SlurmScheduler(FakeTransport("array"))  # type: ignore[arg-type]
    assert sched_arr.find_job_by_name("arr-job", array_index=1) == "123_1"
    assert sched_arr.find_job_by_name("arr-job", array_index=2) == "123_2"

    # 10b. Both squeue and sacct failing MUST raise ExecutionError (not None!)
    sched_err = SlurmScheduler(FakeTransport("both_fail"))  # type: ignore[arg-type]
    with pytest.raises(ExecutionError):
        sched_err.find_job_by_name("arr-job", array_index=1)

    # 10c. Non-zero scancel MUST raise ExecutionError!
    sched_cancel = SlurmScheduler(FakeTransport("scancel_fail"))  # type: ignore[arg-type]
    with pytest.raises(ExecutionError):
        sched_cancel.cancel_many(["9001"])

    # 10d. PENDING in squeue MUST NOT be overridden by stale execution.json FAILED!
    statuses = sched_arr.inspect_many([("t1", "9001", "/tmp/bundle")])
    assert statuses["t1"].state == "running"
    assert statuses["t1"].detail == "Resources"

    # 10e. restart_workflow MUST refuse to clear active_run if cancel_active_jobs leaves cancelling!
    proj_yaml = _build_vasp_project(tmp_path / "seed_rst")
    wf_dir = tmp_path / "wf_rst"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    ledger = ws.state_store.load_ledger()
    ledger.ensure_generation(1)
    ws.state_store.save_ledger(ledger)
    state = ws.state_store.load_state()
    state.active_run = StageRun(
        generation=1,
        stage=StageName.LABEL.value,
        tasks=[
            TaskItem(
                item_id="b1",
                display_name="b1",
                target_name="local",
                bundle_dir=str(tmp_path),
                status="cancelling",
                handle=TaskHandle("b1", "slurm", "local", str(tmp_path), job_id="9001").to_dict(),
            )
        ],
    )
    ws.state_store.save_state(state)
    with pytest.raises(WorkflowError, match="unconfirmed"):
        restart_workflow(wf_dir, from_stage="train", generation=1, foreground=True, runtime=ToyRuntime())
    assert ws.state_store.load_state().active_run is not None


# ---------------------------------------------------------------------------
# 11. [P1] Foreground workflow run audits DFT protocol & detects foreground PID
# ---------------------------------------------------------------------------


def test_r2_p1_foreground_run_audits_dft_protocol_and_detects_running_pid(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed_fg", kspacing=0.2)
    wf_dir = tmp_path / "wf_fg"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)

    # Record committed labels under kspacing=0.2
    ledger = ws.state_store.load_ledger()
    rec1 = ledger.ensure_generation(1)
    rec1.stages[StageName.LABEL.value] = CommittedStage(
        stage=StageName.LABEL.value, metrics={"labeled_count": 3}
    )
    ws.state_store.save_ledger(ledger)

    # Edit kspacing 0.2 -> 0.4
    ws.project_file.write_text(
        ws.project_file.read_text(encoding="utf-8").replace("0.2", "0.4"), encoding="utf-8"
    )
    # `workflow run DIR --foreground` (start_workflow on existing workspace) MUST reject!
    with pytest.raises(ConfigError):
        start_workflow(wf_dir, foreground=True, runtime=ToyRuntime())

    # Foreground controller holding daemon_lock MUST be detected as running by read_controller_pid!
    ws.controller_pid.write_text(f"{os.getpid()}\n", encoding="utf-8")
    assert read_controller_pid(ws) is None  # not holding lock -> stale PID rejected
    with file_lock(ws.daemon_lock):
        assert read_controller_pid(ws) == os.getpid()  # lock held -> foreground controller detected!
    assert read_controller_pid(ws) is None


# ---------------------------------------------------------------------------
# 12. [P1] coverage_exhausted recovery & no double-counting MD failures
# ---------------------------------------------------------------------------


def test_r2_p1_coverage_exhausted_resume_and_no_double_count_md_failures(tmp_path: Path):
    proj_yaml = _build_vasp_project(tmp_path / "seed_cov_exh", max_gens=3)
    wf_dir = tmp_path / "wf_cov_exh"
    prepare_workflow(proj_yaml, output_dir=wf_dir)
    ws = WorkflowWorkspace(wf_dir)
    cfg = load_project_config(ws.project_file)

    # Simulate g001 already certified production_ready, so g002 explore has 0 planned attempts -> COVERAGE_EXHAUSTED
    from NepTrain.workflow.scenario import route_fingerprint

    g1_mat = ws.stage_dir(1, StageName.EVALUATE) / "maturity.json"
    plan1, prog1 = plan_generation_attempts(cfg, generation=1, history={})
    sid = plan1[0].scenario_id
    route = cfg.sampling.routes[0]
    prog1[sid] = replace(
        prog1[sid],
        level_index=4,
        certified_model_sha256="sha1",
        certified_steps=int(route.progression["steps"]["production_ready"]),
        certified_replicas=int(route.progression["replicas"]["production_ready"]),
        certified_route_fingerprint=route_fingerprint(route),
    )
    atomic_write_json(g1_mat, {"generation": 1, "production_ready": True, "scenarios": {k: v.to_dict() for k, v in prog1.items()}})

    m1 = ws.stage_dir(1, StageName.TRAIN) / "active_nep.txt"
    m1.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")
    t1 = ws.stage_dir(1, StageName.DATASET) / "train.xyz"
    write_extxyz(t1, _labeled_al_frames(4))
    ledger = ws.state_store.load_ledger()
    rec1 = ledger.ensure_generation(1)
    rec1.complete = True
    rec1.stages[StageName.EVALUATE.value] = CommittedStage(
        stage="evaluate", artifacts={"maturity": str(g1_mat)}
    )
    rec1.stages[StageName.DATASET.value] = CommittedStage(
        stage="dataset", artifacts={"dataset_train": str(t1)}
    )
    te2 = atomic_write_json(
        ws.stage_dir(2, StageName.TRAIN) / "evaluation.json",
        {"activated": True, "mode": "balanced"},
    )
    rec2 = ledger.ensure_generation(2)
    rec2.stages[StageName.TRAIN.value] = CommittedStage(
        stage="train",
        artifacts={
            "active_model": str(m1),
            "train_xyz": str(t1),
            "train_evaluation": str(te2),
        },
        metrics={"active_model_sha256": "sha1"},
    )
    ws.state_store.save_ledger(ledger)
    state = ws.state_store.load_state()
    state.current_generation = 2
    state.run_state = "running"
    ws.state_store.save_state(state)

    ctrl = WorkflowController(ws, runtime=ToyRuntime())
    st_paused = ctrl.step()
    assert st_paused.run_state == "paused"
    assert st_paused.pause_reason == PauseReason.COVERAGE_EXHAUSTED.value
    # explore MUST NOT be committed so resuming after adding a new temperature re-runs explore (no KeyError: 'candidates')!
    assert StageName.EXPLORE.value not in ws.state_store.load_ledger().get_generation(2).stages

    # User adds 600K to temperature_path and resumes -> explore runs cleanly!
    raw_yaml = load_project_config(ws.project_file).to_dict()
    raw_yaml["sampling"]["routes"][0]["conditions"]["temperature_path"] = [300.0, 600.0]
    raw_yaml["sampling"]["routes"][0]["conditions"]["production_temperatures"] = [300.0, 600.0]
    save_project_config(raw_yaml, ws.project_file)
    res_after = resume_workflow(wf_dir, foreground=True, runtime=ToyRuntime())
    assert "candidates" not in (res_after.detail or "")
    assert StageName.EXPLORE.value in ws.state_store.load_ledger().get_generation(2).stages

    # Part B: Single failed MD generation must increment consecutive_failures by 1 (NOT 2!)
    class AlwaysCrashMD(ToyRuntime):
        def run_md_attempt(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "completed": False,
                "trajectory_file": None,
                "failure_reason": "md_boom",
                "requested_steps": kwargs["steps"],
            }

    wf_fail = tmp_path / "wf_fail_count"
    prepare_workflow(proj_yaml, output_dir=wf_fail)
    ws_f = WorkflowWorkspace(wf_fail)
    cfg_f = load_project_config(ws_f.project_file)
    m_f = tmp_path / "mf.txt"
    m_f.write_text('{"noise_scale": 0.001}\n', encoding="utf-8")
    empty_lbl = write_extxyz(tmp_path / "empty_lbl.xyz", [])

    ctx_f = StageContext(
        workspace=ws_f,
        config=cfg_f,
        generation=1,
        generation_kind="acquisition",
        config_revision=1,
        runtime=AlwaysCrashMD(),
        previous_artifacts={},
        current_artifacts={
            "active_model": m_f,
            "active_model_sha256": "shaf",
            "labeled": empty_lbl,
        },
        previous_signals={},
    )
    exp_f = run_explore_stage(ctx_f)
    ctx_f.current_artifacts.update(exp_f.artifacts)
    eval_f = run_evaluate_stage(ctx_f)
    mat_after = json.loads(eval_f.artifacts["maturity"].read_text(encoding="utf-8"))["scenarios"]
    only_rec = next(iter(mat_after.values()))
    assert only_rec["consecutive_failures"] == 1


# ---------------------------------------------------------------------------
# 13. [P1/P2] Manual async workdir collision, manual MD failure, missing train files, mpi_ranks
# ---------------------------------------------------------------------------


def test_r2_p1_manual_workdir_collision_md_failure_and_explicit_missing_files_plus_mpi_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    frames = _labeled_al_frames(2)
    struct_xyz = write_extxyz(tmp_path / "s.xyz", [frames[0]])
    train_xyz = write_extxyz(tmp_path / "train.xyz", frames)
    nep_in = tmp_path / "nep.in"
    nep_in.write_text("type 1 Al\n", encoding="utf-8")
    model_file = tmp_path / "nep.txt"
    model_file.write_text("nep4 1 Al\n", encoding="utf-8")

    # 13a. Reusing same --workdir for two async manual ops MUST raise ManualTaskError without clobbering!
    shared_wd = tmp_path / "shared_manual_wd"
    launched_ids: list[str] = []

    class DummyAsyncExecutor:
        def __init__(self, target: Any, workflow_id: str = "") -> None:
            self.transport = SimpleNamespace(remote_bundle_path=lambda b, wf: str(b))

        def launch(self, bundle_dir: Path, **kwargs: Any) -> TaskHandle:
            jid = f"job-{len(launched_ids) + 1}"
            launched_ids.append(jid)
            return TaskHandle(bundle_dir.name, "slurm", "hpc", str(bundle_dir), job_id=jid)

    monkeypatch.setattr("NepTrain.manual.runner.build_executor", DummyAsyncExecutor)
    slurm_target = ExecutionTarget(name="hpc", executor="slurm")
    first = run_manual_label(
        struct_xyz,
        output_path=tmp_path / "out1.xyz",
        backend="toy",
        target=slurm_target,
        workdir=shared_wd,
    )
    assert first.state == "running"
    with pytest.raises(ManualTaskError, match="already contains operation"):
        run_manual_label(
            struct_xyz,
            output_path=tmp_path / "out2.xyz",
            backend="toy",
            target=slurm_target,
            workdir=shared_wd,
        )
    # First operation's handle is still intact!
    op_saved = json.loads((shared_wd / "operation.json").read_text(encoding="utf-8"))
    assert op_saved["output_path"] == str((tmp_path / "out1.xyz").resolve())
    assert op_saved["handle"]["job_id"] == "job-1"

    # 13b. Manual MD with backend completed=False MUST report state="failed" and detail!
    def fake_failed_lammps(**kwargs: Any) -> LammpsRunResult:
        out_f = Path(kwargs["output_file"])
        out_d = Path(kwargs["output_dir"])
        out_f.parent.mkdir(parents=True, exist_ok=True)
        out_d.mkdir(parents=True, exist_ok=True)
        write_extxyz(out_f, [kwargs["atoms"]])
        return LammpsRunResult(
            trajectory=out_f,
            input_file=out_d / "lammps.in",
            log_file=out_d / "log.lammps",
            backend="nep_cpu",
            pair_style="nep",
            completed=False,
            last_step=1,
            failure_code="trajectory_health",
            failure_reason="step 1 max_force_above_limit",
        )

    monkeypatch.setattr("NepTrain.backends.md.run.run_lammps", fake_failed_lammps)
    lmp_in = tmp_path / "lammps.in"
    lmp_in.write_text("units metal\nrun {{ steps }}\n", encoding="utf-8")
    md_res = run_manual_md(
        struct_xyz,
        model_file=model_file,
        output_path=tmp_path / "manual_fail_md.xyz",
        backend="lammps",
        temperatures=(300.0,),
        steps=100,
        template_path=lmp_in,
    )
    assert md_res.state == "failed"
    assert "max_force_above_limit" in md_res.detail

    # 13c. Explicit missing restart_file or response_file MUST raise TrainingError (NOT silently None)!
    with pytest.raises(TrainingError, match="restart_file"):
        dispatch_train(
            backend="gpumd",
            train_file=train_xyz,
            config_file=nep_in,
            work_dir=tmp_path / "t_miss_r",
            output_model=tmp_path / "t_miss_r" / "nep.txt",
            restart_file=tmp_path / "does_not_exist.pt",
        )
    with pytest.raises(TrainingError, match="response_file"):
        dispatch_train(
            backend="torchnep",
            train_file=train_xyz,
            config_file=nep_in,
            work_dir=tmp_path / "t_miss_resp",
            output_model=tmp_path / "t_miss_resp" / "nep.txt",
            response_file=tmp_path / "missing_response.xyz",
        )

    # 13d. mpi_ranks=4 from ExecutionTarget reaches run_md through stage_explore worker!
    seen_md_reqs: list[MdRequest] = []

    def capture_run_md(req: MdRequest, backend: str) -> Any:
        seen_md_reqs.append(req)
        req.output_file.parent.mkdir(parents=True, exist_ok=True)
        write_extxyz(req.output_file, [req.atoms])
        return SimpleNamespace(trajectory=req.output_file, completed=True, failure_reason="")

    monkeypatch.setattr("NepTrain.backends.dispatch.run_md", capture_run_md)
    b_md = build_task_bundle(
        tmp_path / "bundles_mpi",
        kind="stage_explore",
        payload={
            "backend": "lammps",
            "temperature": 300.0,
            "pressure_gpa": 0.0,
            "steps": 10,
            "seed": 1,
            "mpi_ranks": 4,
        },
        input_files={"structure.xyz": struct_xyz, "nep.txt": model_file, "template.in": lmp_in},
    )
    assert run_stage_worker(b_md.bundle_dir) == 0
    assert seen_md_reqs and seen_md_reqs[-1].mpi_ranks == 4
