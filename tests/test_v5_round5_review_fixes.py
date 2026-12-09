"""Regression tests for Round 5 code review fixes (all 11 addressed issues)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np
import pytest

from NepTrain.backends.md.run import MdError
from NepTrain.backends.training.runner import TrainingError, _validate_training_data
from NepTrain.cli.cli import _build_parser, main as cli_main
from NepTrain.config.loader import load_project_config, save_project_config
from NepTrain.config.schema import ConfigError, ExecutionTarget
from NepTrain.runtime.bundle import build_task_bundle, write_execution_state, write_task_result
from NepTrain.runtime.executors.process import ProcessExecutor
from NepTrain.runtime.executors.slurm import SlurmExecutor
from NepTrain.runtime.protocol import ExecutionError, TaskHandle, TaskStatus
from NepTrain.scientific.data import (
    ScientificDataError,
    deduplicate_labeled_frames,
    validate_consistent_labeled_frames,
)
from NepTrain.scientific.prediction import compare_predictions
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.controller import WorkflowController
from NepTrain.workflow.lifecycle import (
    accept_workflow_candidate,
    prepare_workflow,
    start_workflow,
)
from NepTrain.workflow.stage_worker import run_stage_worker
from NepTrain.workflow.stages.evaluate import load_predictions_npz, save_predictions_npz
from NepTrain.workflow.stages.runtime_adapters import ToyRuntime
from NepTrain.workflow.state import (
    CommittedStage,
    PauseReason,
    StageName,
    StageRun,
    TaskItem,
    WorkflowRunState,
)
from NepTrain.workflow.workspace import WorkflowWorkspace


def _make_ef_frames(count: int = 3, *, with_virial: bool = True) -> list:
    base = bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))
    rng = np.random.default_rng(123)
    frames = []
    for _ in range(count):
        f = base.copy()
        f.positions = f.positions + rng.normal(0.0, 0.02, size=f.positions.shape)
        e, forces, vir = ToyRuntime._true_energy_and_forces(f)
        f.calc = SinglePointCalculator(f, energy=e, forces=forces)
        if with_virial:
            f.info["virial"] = vir
        frames.append(f)
    return frames


def _make_minimal_project(
    root: Path,
    *,
    wf_id: str = "r5-wf",
    target_cfg: dict | None = None,
    stage_targets: dict | None = None,
    routes: list[dict] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    frames = _make_ef_frames(4, with_virial=True)
    write_extxyz(root / "train.xyz", frames)
    write_extxyz(root / "al.xyz", [bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))])
    (root / "nep.in").write_text("type 1 Al\nversion 4\n", encoding="utf-8")
    (root / "md.in").write_text("# template\n", encoding="utf-8")
    proj = root / "project.yaml"
    execution: dict = {
        "poll_interval": 0.2,
        "targets": target_cfg or {"local": {"executor": "process"}},
    }
    if stage_targets:
        execution["stage_targets"] = stage_targets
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
                "routes": routes
                or [
                    {
                        "id": "r1",
                        "structures": ["./al.xyz"],
                        "template_path": "./md.in",
                        "conditions": {"temperature_path": [300.0]},
                        "progression": {
                            "steps": {
                                "smoke_passed": 4,
                                "short_stable": 8,
                                "long_stable": 12,
                                "production_ready": 16,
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
            "labeling": {"backend": "toy", "structures_per_job": 1, "max_concurrent": 2},
            "workflow": {
                "id": wf_id,
                "max_model_generations": 2,
                "seed": 42,
                "convergence": {
                    "acquisition_max_rmse": {"energy_rmse": 0.2, "force_rmse": 0.5},
                    "min_selected": 1,
                    "consecutive_generations": 1,
                },
            },
            "execution": execution,
        },
        proj,
    )
    return proj


# ---------------------------------------------------------------------------
# 1. [P1] `label --project` inherits full labeling protocol, CLI flags override
# ---------------------------------------------------------------------------


def test_r5_1_label_project_inherits_protocol_and_allows_cli_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seed = tmp_path / "deltaspin"
    seed.mkdir()
    write_extxyz(seed / "train.xyz", _make_ef_frames(2))
    write_extxyz(seed / "canted.xyz", [bulk("Fe", "bcc", a=2.87)])
    (seed / "nep.in").write_text("type 1 Fe\n", encoding="utf-8")
    (seed / "md.in").write_text("# md\n", encoding="utf-8")
    incar = seed / "INCAR"
    incar.write_text("ENCUT = 520\nI_CONSTRAINED_M = 4\n", encoding="utf-8")
    override_incar = seed / "INCAR.override"
    override_incar.write_text("ENCUT = 600\n", encoding="utf-8")
    manifest = seed / "vasp-resources.json"
    manifest.write_text('{"schema_version": 1, "backend": "vasp", "elements": {}}\n', encoding="utf-8")
    pot_dir = seed / "potpaw_PBE"
    pot_dir.mkdir()

    proj = seed / "project.yaml"
    save_project_config(
        {
            "schema_version": 9,
            "training": {
                "backend": "toy",
                "initial_path": "./train.xyz",
                "config_path": "./nep.in",
            },
            "md": {"backend": "toy", "spin": False},
            "sampling": {
                "routes": [
                    {
                        "id": "fm",
                        "structures": ["./canted.xyz"],
                        "template_path": "./md.in",
                        "conditions": {"temperature_path": [300.0]},
                    }
                ],
                "selection": {"max_selected": 2, "novelty": 0.0},
            },
            "labeling": {
                "backend": "vasp",
                "input_path": "./INCAR",
                "resource_path": str(pot_dir),
                "structures_per_job": 3,
                "max_concurrent": 5,
                "potcar_manifest_path": "./vasp-resources.json",
                "constrained_elements": ["Fe"],
                "kpoint_mode": "explicit",
                "kpoints": [3, 3, 3],
                "gamma_centered": False,
                "hubbard": {"Fe": {"L": 2, "U": 4.0, "J": 0.5}},
            },
            "workflow": {"id": "fe-ds", "max_model_generations": 1},
            "execution": {"targets": {"local": {"executor": "process"}}},
        },
        proj,
    )

    captured: list[dict] = []

    class _DummyRes:
        state = "completed"

        def to_dict(self):
            return {"state": "completed"}

    def _fake_run_manual_label(*args, **kwargs):
        captured.append(kwargs)
        return _DummyRes()

    monkeypatch.setattr("NepTrain.cli.cli.run_manual_label", _fake_run_manual_label)

    # Case A: inherit everything from --project
    rc = cli_main(
        [
            "label",
            str(seed / "canted.xyz"),
            "--project",
            str(proj),
            "-o",
            str(tmp_path / "out1.xyz"),
            "--json",
        ]
    )
    assert rc == 0
    call = captured[-1]
    assert call["structures_per_job"] == 3
    assert call["max_concurrent"] == 5
    assert call["backend"] == "vasp"
    assert Path(call["input_file"]).resolve() == incar.resolve()
    assert Path(call["resource_dir"]).resolve() == pot_dir.resolve()
    assert Path(call["manifest_file"]).resolve() == manifest.resolve()
    assert call["constrained_elements"] == ("Fe",)
    assert call["kpoint_mode"] == "explicit"
    assert call["kpoints"] == (3, 3, 3)
    assert call["gamma_centered"] is False
    assert call["hubbard"] == {"Fe": {"L": 2, "U": 4.0, "J": 0.5}}

    # Case B: explicit CLI flags override project values while retaining the rest
    rc2 = cli_main(
        [
            "label",
            str(seed / "canted.xyz"),
            "--backend",
            "vasp",
            "--project",
            str(proj),
            "--input-file",
            str(override_incar),
            "--structures-per-job", "2",
            "--max-concurrent", "4",
            "--constrained-elements",
            "Fe",
            "Co",
            "-o",
            str(tmp_path / "out2.xyz"),
            "--json",
        ]
    )
    assert rc2 == 0
    call2 = captured[-1]
    assert Path(call2["input_file"]).resolve() == override_incar.resolve()
    assert call2["structures_per_job"] == 2
    assert call2["max_concurrent"] == 4
    assert call2["constrained_elements"] == ("Fe", "Co")
    assert call2["hubbard"] == {"Fe": {"L": 2, "U": 4.0, "J": 0.5}}


# ---------------------------------------------------------------------------
# 2. [P1] `--pressure` alias removed (no silent 10,000x bar inflation)
# ---------------------------------------------------------------------------


def test_md_rejects_mixing_backend_native_pressure_and_pressure_gpa():
    parser = _build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(
            ["md", "in.xyz", "--model", "nep.txt", "--pressure", "1", "--pressure-gpa", "2", "--ensemble", "npt", "-o", "out.xyz"]
        )
    assert exc.value.code == 2

    args = parser.parse_args(
        ["md", "in.xyz", "--model", "nep.txt", "--pressure-gpa", "1.5", "--ensemble", "npt", "-o", "out.xyz"]
    )
    assert args.pressure_gpa == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# 3. [P1] Distributed stage crash window between collect and ledger commit
# ---------------------------------------------------------------------------


def test_r5_3_distributed_crash_before_or_after_ledger_commit_never_resubmits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj = _make_minimal_project(
        tmp_path / "seed",
        target_cfg={"cluster": {"executor": "slurm", "partition": "gpu"}},
        stage_targets={
            "training": "cluster",
            "sampling": "cluster",
            "labeling": "cluster",
            "analysis": "cluster",
        },
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj, wf_dir)
    ws = WorkflowWorkspace.locate(wf_dir)
    toy = ToyRuntime()

    launch_calls: list[str] = []

    class _FakeExec:
        def __init__(self, target):
            self.target = target
            self._bundles: dict[str, Path] = {}

        def launch(self, bundle_dir: Path, *, worker_command: str, memory_tier: int = 0, job_name=None):
            launch_calls.append(bundle_dir.name)
            self._bundles[bundle_dir.name] = bundle_dir
            out_dir = bundle_dir / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            desc = json.loads((bundle_dir / "task.json").read_text(encoding="utf-8"))
            inputs = {k: bundle_dir / v["path"] for k, v in desc["inputs"].items()}
            m, ck, met = toy.train(
                config=load_project_config(ws.project_file),
                train_file=inputs["train.xyz"],
                work_dir=out_dir / "work",
                output_model=out_dir / "nep.txt",
                parent_checkpoint=None,
                generation=1,
            )
            arts = {"model": m}
            if ck:
                arts["checkpoint"] = ck
            write_task_result(bundle_dir, task_id=desc["task_id"], artifacts=arts, metrics=met)
            write_execution_state(bundle_dir, "COMPLETED")
            return TaskHandle(
                task_id=bundle_dir.name,
                executor="slurm",
                target_name=self.target.name,
                local_bundle=str(bundle_dir),
                job_id="5001",
                memory_tier=memory_tier,
            )

        def inspect_many(self, handles):
            return {h.task_id: TaskStatus("completed") for h in handles}

        def collect_many(self, handles):
            return {h.task_id: Path(h.local_bundle) for h in handles}

    fake_exec = _FakeExec(load_project_config(ws.project_file).execution.targets["cluster"])
    ctrl = WorkflowController(ws, executor_factory=lambda _t: fake_exec)
    ctrl.runtime = toy

    # Case A: Inject a crash right inside _commit_stage AFTER collection & finalization!
    orig_commit = ctrl._commit_stage

    def _crash_before_commit(*args, **kwargs):
        raise RuntimeError("simulated SIGKILL before ledger commit")

    monkeypatch.setattr(ctrl, "_commit_stage", _crash_before_commit)
    with pytest.raises(RuntimeError, match="simulated SIGKILL"):
        ctrl.step()

    assert len(launch_calls) == 1
    # Crucial invariant: active_run MUST still be on disk with collected=True!
    state_after_crash = ws.state_store.load_state()
    assert state_after_crash.active_run is not None
    assert state_after_crash.active_run.stage == StageName.TRAIN.value
    assert state_after_crash.active_run.tasks[0].collected is True
    assert StageName.TRAIN.value not in ws.state_store.load_ledger().ensure_generation(1).stages

    # Restart controller: must finalize & commit WITHOUT re-launching!
    monkeypatch.setattr(ctrl, "_commit_stage", orig_commit)
    state_recovered = ctrl.step()
    assert len(launch_calls) == 1  # ZERO duplicate submissions!
    assert state_recovered.active_run is None
    assert StageName.TRAIN.value in ws.state_store.load_ledger().get_generation(1).stages

    # Case B: Simulate crash AFTER ledger commit and BEFORE active_run was cleared!
    stale_state = ws.state_store.load_state()
    stale_state.active_run = state_after_crash.active_run
    ws.state_store.save_state(stale_state)

    # Next controller recovery clears already-committed active_run without resubmitting train.
    ctrl2 = WorkflowController(ws, executor_factory=lambda _t: fake_exec)
    ctrl2.runtime = toy
    # Patch _prepare_stage_run for EXPLORE so we stop right after stale-active_run cleanup
    seen_stages: list[StageName] = []

    def _stop_on_explore(ctx, stage):
        seen_stages.append(stage)
        raise StopIteration("reached next stage cleanly")

    monkeypatch.setattr(ctrl2, "_prepare_stage_run", _stop_on_explore)
    with pytest.raises(StopIteration):
        ctrl2.step()
    assert seen_stages == [StageName.EXPLORE]
    assert len(launch_calls) == 1  # Still ZERO duplicate train submissions!


# ---------------------------------------------------------------------------
# 4. [P1] SSH/local ProcessExecutor reconciles `submitting` tasks before retry
# ---------------------------------------------------------------------------


def test_r5_4_process_executor_reconciles_interrupted_ssh_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj = _make_minimal_project(
        tmp_path / "seed",
        target_cfg={
            "sshnode": {
                "executor": "process",
                "host": "compute-01",
                "work_root": "/remote/work",
            }
        },
        stage_targets={
            "training": "sshnode",
            "sampling": "sshnode",
            "labeling": "sshnode",
            "analysis": "sshnode",
        },
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj, wf_dir)
    ws = WorkflowWorkspace.locate(wf_dir)

    bdir = ws.tasks_dir / "stage_train-deadbeef"
    bdir.mkdir(parents=True, exist_ok=True)

    target = load_project_config(ws.project_file).execution.targets["sshnode"]
    proc_exec = ProcessExecutor(target, workflow_id="r5-wf")
    ctrl = WorkflowController(ws, executor_factory=lambda _t: proc_exec)

    def _set_submitting():
        st = ws.state_store.load_state()
        st.active_run = StageRun(
            generation=1,
            stage=StageName.TRAIN.value,
            tasks=[
                TaskItem(
                    item_id="train",
                    display_name="g001_train",
                    target_name="sshnode",
                    bundle_dir=str(bdir),
                    status="submitting",
                    payload={
                        "submission_tag": "nep-tag",
                        "remote_bundle": "/remote/work/r5-wf/tasks/stage_train-deadbeef",
                    },
                )
            ],
        )
        ws.state_store.save_state(st)
        return st

    # Subcase A: Remote worker IS alive -> adopted into `running` with PID (NEVER reverted to pending!)
    st = _set_submitting()
    monkeypatch.setattr(
        proc_exec.transport,
        "run_script",
        lambda script, *args, **kwargs: subprocess.CompletedProcess(
            ["ssh"], 0, stdout='{"found": true, "pid": 4242, "reason": "live_pid"}\n', stderr=""
        ),
    )
    assert ctrl.reconcile_submitting_tasks(st) is True
    item = ws.state_store.load_state().active_run.tasks[0]
    assert item.status == "running"
    assert item.handle is not None
    assert item.handle["pid"] == 4242

    # Subcase B: Transient SSH failure -> stays `submitting`, returns False (never double-launches!)
    st = _set_submitting()

    def _ssh_down(*args, **kwargs):
        raise ExecutionError("ssh connection timed out")

    monkeypatch.setattr(proc_exec.transport, "run_script", _ssh_down)
    assert ctrl.reconcile_submitting_tasks(st) is False
    assert ws.state_store.load_state().active_run.tasks[0].status == "submitting"

    # Subcase C: Remote confirmed absent -> safely reverted to `pending`
    st = _set_submitting()
    monkeypatch.setattr(
        proc_exec.transport,
        "run_script",
        lambda script, *args, **kwargs: subprocess.CompletedProcess(
            ["ssh"], 0, stdout='{"found": false, "pid": null, "reason": "absent"}\n', stderr=""
        ),
    )
    assert ctrl.reconcile_submitting_tasks(st) is True
    assert ws.state_store.load_state().active_run.tasks[0].status == "pending"

    # Subcase D: Local ProcessExecutor reconcile detects completed execution.json
    local_target = ExecutionTarget(name="local", executor="process")
    local_exec = ProcessExecutor(local_target)
    local_b = tmp_path / "local_bundle"
    local_b.mkdir()
    assert local_exec.reconcile_bundle(local_b) is None
    write_execution_state(local_b, "COMPLETED", pid=os.getpid())
    adopted = local_exec.reconcile_bundle(local_b)
    assert adopted is not None
    assert adopted.pid == os.getpid()


# ---------------------------------------------------------------------------
# 5. [P1] `evaluate` honors configured `analysis` target + stage_evaluate worker
# ---------------------------------------------------------------------------


def test_r5_5_evaluate_dispatches_to_analysis_target_and_roundtrips_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj = _make_minimal_project(
        tmp_path / "seed",
        target_cfg={
            "local": {"executor": "process"},
            "gpu_analysis": {"executor": "slurm", "partition": "gpu"},
        },
        stage_targets={
            "training": "local",
            "sampling": "local",
            "labeling": "local",
            "analysis": "gpu_analysis",
        },
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj, wf_dir)
    ws = WorkflowWorkspace.locate(wf_dir)
    ctrl = WorkflowController(ws)

    assert ctrl._should_dispatch(StageName.SELECT) is True
    assert ctrl._should_dispatch(StageName.EVALUATE) is True
    assert ctrl._should_dispatch(StageName.TRAIN) is False

    # Verify save_predictions_npz / load_predictions_npz handles ragged forces, virial, and spin mforces
    pred_in = {
        "energy": np.array([-10.5, -21.0]),
        "forces": [np.ones((2, 3)) * 0.1, np.ones((4, 3)) * -0.2],
        "virial": np.array([np.eye(3) * 0.5, np.eye(3) * -0.5]),
        "mforces": [np.ones((2, 3)) * 0.01, np.ones((4, 3)) * 0.02],
    }
    npz_path = save_predictions_npz(tmp_path / "preds.npz", pred_in)
    pred_out = load_predictions_npz(npz_path)
    assert np.allclose(pred_out["energy"], pred_in["energy"])
    assert len(pred_out["forces"]) == 2
    assert pred_out["forces"][0].shape == (2, 3)
    assert pred_out["forces"][1].shape == (4, 3)
    assert np.allclose(pred_out["virial"], pred_in["virial"])
    assert np.allclose(pred_out["mforces"][1], pred_in["mforces"][1])

    # Run real `run_stage_worker` on a `stage_evaluate` bundle
    frames = _make_ef_frames(2)
    labeled_xyz = write_extxyz(tmp_path / "labeled.xyz", frames)
    model_file = tmp_path / "nep.txt"
    model_file.write_text("nep4 1 Al\n", encoding="utf-8")
    bundle = build_task_bundle(
        tmp_path / "tasks",
        kind="stage_evaluate",
        payload={"inference_backend": "cpu"},
        input_files={"labeled.xyz": labeled_xyz, "nep.txt": model_file},
    )
    monkeypatch.setattr(
        "NepTrain.workflow.stages.runtime_adapters.ProductionRuntime.predict",
        lambda self, mf, fs, backend="auto": {
            "energy": np.array([f.get_potential_energy() for f in fs]),
            "forces": [f.get_forces() for f in fs],
            "virial": [f.info["virial"] / len(f) for f in fs],
        },
    )
    assert run_stage_worker(bundle.bundle_dir) == 0
    loaded = load_predictions_npz(bundle.bundle_dir / "output" / "predictions.npz")
    assert len(loaded["energy"]) == 2
    assert len(loaded["forces"]) == 2


# ---------------------------------------------------------------------------
# 6. [P1] Local `explore` catches per-trajectory scientific MdError
# ---------------------------------------------------------------------------


def test_r5_6_local_explore_survives_single_trajectory_md_error_and_counts_failure(
    tmp_path: Path,
):
    proj = _make_minimal_project(
        tmp_path / "seed",
        routes=[
            {
                "id": "r1",
                "structures": ["./al.xyz"],
                "template_path": "./md.in",
                "conditions": {"temperature_path": [300.0]},
                "progression": {
                    "steps": {
                        "smoke_passed": 4,
                        "short_stable": 8,
                        "long_stable": 12,
                        "production_ready": 16,
                    },
                    "replicas": {
                        "smoke_passed": 2,
                        "short_stable": 2,
                        "long_stable": 2,
                        "production_ready": 2,
                    },
                },
            }
        ],
    )
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj, wf_dir)
    ws = WorkflowWorkspace.locate(wf_dir)

    class _FlakyMdRuntime(ToyRuntime):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def run_md_attempt(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise MdError("GPUMD produced no readable frames in dump.xyz")
            return super().run_md_attempt(**kwargs)

    runtime = _FlakyMdRuntime()
    ctrl = WorkflowController(ws, runtime=runtime)
    ctrl.step()  # train
    state = ctrl.step()  # explore (must NOT fail the workflow!)

    assert state.run_state == WorkflowRunState.RUNNING.value
    assert runtime.calls == 2
    attempts = json.loads(
        (wf_dir / "generations" / "g001" / "02_explore" / "attempts.json").read_text(encoding="utf-8")
    )["attempts"]
    assert len(attempts) == 2
    assert attempts[0]["completed"] is False
    assert "no readable frames" in attempts[0]["failure_reason"]
    assert attempts[1]["completed"] is True
    cands = read_structures(wf_dir / "generations" / "g001" / "02_explore" / "candidates.xyz")
    assert len(cands) > 0
    maturity = json.loads(
        (wf_dir / "generations" / "g001" / "02_explore" / "maturity_baseline.json").read_text(
            encoding="utf-8"
        )
    )
    only_scenario = next(iter(maturity["scenarios"].values()))
    assert only_scenario["consecutive_failures"] == 1


# ---------------------------------------------------------------------------
# 7. [P1] Finalization train rollback -> `workflow accept` runs canary & finishes
# ---------------------------------------------------------------------------


def test_r5_7_finalization_rollback_then_workflow_accept_completes_canary(tmp_path: Path):
    proj = _make_minimal_project(tmp_path / "seed")
    wf_dir = tmp_path / "wf"
    prepare_workflow(proj, wf_dir)
    ws = WorkflowWorkspace.locate(wf_dir)

    # Pre-seed g001 as a converged acquisition generation with disposition="finalize"
    # and a certified production_ready scenario, then run g002 (finalization) with
    # forced regression on g002 training!
    toy = ToyRuntime(force_regression_generation=2)
    ctrl = WorkflowController(ws, runtime=toy)

    # Step through g001 (train, explore, select, label, evaluate, dataset)
    for _ in range(6):
        ctrl.step()
    # Promote g001 scenario to certified production_ready + finalize disposition so g002 is finalization
    ledger = ws.state_store.load_ledger()
    g1 = ledger.get_generation(1)
    assert g1 is not None
    g1.disposition = "finalize"
    mat_path = Path(g1.stages[StageName.EVALUATE.value].artifacts["maturity"])
    mat_data = json.loads(mat_path.read_text(encoding="utf-8"))
    model_sha = g1.stages[StageName.TRAIN.value].metrics["active_model_sha256"]
    for sc in mat_data["scenarios"].values():
        sc["level_index"] = 4
        sc["certified_model_sha256"] = model_sha
        sc["certified_replicas"] = 1
        sc["certified_steps"] = 16
    mat_data["production_ready"] = True
    mat_path.write_text(json.dumps(mat_data, indent=2), encoding="utf-8")
    # Refresh artifact hash in ledger after updating maturity fixture
    from NepTrain.runtime.content_addressing import file_sha256

    g1.stages[StageName.EVALUATE.value].artifact_hashes["maturity"] = file_sha256(mat_path)
    ws.state_store.save_ledger(ledger)

    # Run g002 (finalization): train regresses -> explore skips canary & pauses ACTIVATION_REGRESSION
    state = ctrl.run_until_stop()
    assert state.run_state == WorkflowRunState.PAUSED.value
    assert state.pause_reason == PauseReason.ACTIVATION_REGRESSION.value
    assert state.current_generation == 2

    # Crucial fix: skipped canary explore MUST NOT be committed in g002 ledger!
    g2 = ws.state_store.load_ledger().get_generation(2)
    assert g2 is not None
    assert g2.kind == "finalization"
    assert StageName.EXPLORE.value not in g2.stages

    # Now user accepts g002 candidate -> canary runs and workflow completes!
    res = accept_workflow_candidate(wf_dir, note="acceptable regression", resume=True, foreground=True, runtime=toy)
    assert res.run_state == WorkflowRunState.COMPLETED.value
    assert (wf_dir / "latest" / "nep.txt").is_file()


# ---------------------------------------------------------------------------
# 8. [P2] Virial is optional in training data validation & prediction comparison
# ---------------------------------------------------------------------------


def test_r5_8_virial_is_optional_for_training_and_evaluation(tmp_path: Path):
    ef_frames = _make_ef_frames(3, with_virial=False)
    xyz = write_extxyz(tmp_path / "ef_only.xyz", ef_frames)

    # Standalone training data validation must succeed without virial
    expects_spin, elements = _validate_training_data(xyz)
    assert expects_spin is False
    assert elements == ("Al",)

    # Consistency & deduplication work without virial
    dup_ok = ef_frames[0].copy()
    dup_ok.calc = SinglePointCalculator(
        dup_ok,
        energy=ef_frames[0].get_potential_energy(),
        forces=ef_frames[0].get_forces(),
    )
    validate_consistent_labeled_frames([ef_frames[0], dup_ok])
    kept, dups = deduplicate_labeled_frames([ef_frames[0], dup_ok])
    assert len(kept) == 1
    assert dups == 1

    # Conflicting energy on duplicate structure is STILL rejected
    conflict = ef_frames[0].copy()
    conflict.calc = SinglePointCalculator(conflict, energy=999.0, forces=ef_frames[0].get_forces())
    with pytest.raises(ScientificDataError, match="conflicting"):
        validate_consistent_labeled_frames([ef_frames[0], conflict])

    # Malformed virial when present is STILL rejected
    bad_v = ef_frames[0].copy()
    bad_v.info["virial"] = np.full((3, 3), np.nan)
    bad_xyz = write_extxyz(tmp_path / "bad_v.xyz", [bad_v])
    with pytest.raises(TrainingError, match="virial"):
        _validate_training_data(bad_xyz)

    # compare_predictions works cleanly without virial (computes energy_rmse & force_rmse)
    ev = compare_predictions(
        ef_frames,
        energy=[f.get_potential_energy() for f in ef_frames],
        forces=[f.get_forces() for f in ef_frames],
        virial_per_atom=[np.zeros((3, 3)) for _ in ef_frames],
    )
    assert ev.metrics["energy_rmse"] == pytest.approx(0.0)
    assert ev.metrics["force_rmse"] == pytest.approx(0.0)
    assert "virial_rmse" not in ev.metrics


# ---------------------------------------------------------------------------
# 9. [P2] Slurm `tasks_per_job` packs trajectories (3 tasks / width 2 -> 2 groups)
# ---------------------------------------------------------------------------


def test_r5_9_slurm_tasks_per_job_packs_3_trajectories_into_2_groups_and_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = ExecutionTarget(
        name="cpu_md",
        executor="slurm",
        partition="cpu",
        tasks_per_job=2,
        mpi_ranks=2,
    )
    executor = SlurmExecutor(target, workflow_id="pack-test")

    submitted_scripts: list[Path] = []
    monkeypatch.setattr(
        executor.scheduler,
        "submit",
        lambda script_path: (submitted_scripts.append(Path(script_path)), "9001")[1],
    )

    bundles = []
    cmds = []
    for idx in range(3):
        b = tmp_path / "tasks" / f"traj_{idx}"
        b.mkdir(parents=True)
        bundles.append(b)
        cmds.append(f"echo ran-{idx} > done.txt")

    handles = executor.launch_array(
        bundles,
        worker_commands=cmds,
        job_name="pack-3-by-2",
    )
    assert len(handles) == 3
    assert [h.job_id for h in handles] == ["9001_1", "9001_1", "9001_2"]

    script_text = submitted_scripts[0].read_text(encoding="utf-8")
    assert "#SBATCH --array=1-2" in script_text
    assert "#SBATCH --ntasks=" not in script_text

    # Actually execute the rendered Slurm script for group 1 (2 tasks) and group 2 (1 partial task)!
    env1 = os.environ.copy()
    env1.pop("SLURM_CPUS_ON_NODE", None)
    env1["SLURM_ARRAY_TASK_ID"] = "1"
    r1 = subprocess.run(["bash", str(submitted_scripts[0])], env=env1, capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert (bundles[0] / "done.txt").read_text(encoding="utf-8").strip() == "ran-0"
    assert (bundles[1] / "done.txt").read_text(encoding="utf-8").strip() == "ran-1"
    assert not (bundles[2] / "done.txt").exists()

    env2 = os.environ.copy()
    env2.pop("SLURM_CPUS_ON_NODE", None)
    env2["SLURM_ARRAY_TASK_ID"] = "2"
    r2 = subprocess.run(["bash", str(submitted_scripts[0])], env=env2, capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    assert (bundles[2] / "done.txt").read_text(encoding="utf-8").strip() == "ran-2"

    # Cancel deduplicates shared job IDs
    cancelled_args: list[list[str]] = []
    monkeypatch.setattr(executor.scheduler, "cancel_many", lambda ids: cancelled_args.append(list(ids)))
    executor.cancel_many(handles)
    assert cancelled_args == [["9001_1", "9001_2"]]

    # 2 trajectories with tasks_per_job=2 -> single non-array job (no --array=)
    submitted_scripts.clear()
    handles2 = executor.launch_array(bundles[:2], worker_commands=cmds[:2], job_name="pack-2-by-2")
    assert [h.job_id for h in handles2] == ["9001", "9001"]
    assert "#SBATCH --array=" not in submitted_scripts[0].read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 10. [P2] `model-worker tace --fidelity-index 0` CLI arg + forwarding
# ---------------------------------------------------------------------------


def test_r5_10_model_worker_tace_accepts_and_forwards_fidelity_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: list[dict] = []

    def _fake_tace_label(model, source, output, *, device, precision, fidelity_index=None):
        captured.append(
            {
                "model": model,
                "source": source,
                "output": output,
                "device": device,
                "precision": precision,
                "fidelity_index": fidelity_index,
            }
        )
        return []

    monkeypatch.setattr("NepTrain.backends.runners.tace.label_frames", _fake_tace_label)
    rc = cli_main(
        [
            "model-worker",
            "tace",
            "--model",
            str(tmp_path / "tace.pt"),
            "--input",
            str(tmp_path / "in.xyz"),
            "--output",
            str(tmp_path / "out.xyz"),
            "--device",
            "cpu",
            "--precision",
            "float32",
            "--fidelity-index",
            "0",
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    assert captured[0]["fidelity_index"] == 0


# ---------------------------------------------------------------------------
# 11 & 12. [P2] Default workflow dir uses `workflow.id` + production_temperatures subset check
# ---------------------------------------------------------------------------


def test_r5_11_and_12_default_workflow_dir_uses_id_and_rejects_unreachable_prod_temps(
    tmp_path: Path,
):
    proj = _make_minimal_project(tmp_path / "proj_root", wf_id="custom-wf-id")
    res = start_workflow(proj, prepare_only=True)
    expected_dir = (tmp_path / "proj_root" / "custom-wf-id").resolve()
    assert Path(res.root).resolve() == expected_dir
    assert (expected_dir / ".neptrain" / "layout.json").is_file()
    assert not (tmp_path / "proj_root" / "workflow").exists()

    # Explicit output_dir still overrides
    override_dir = tmp_path / "explicit-out"
    res2 = start_workflow(proj, output_dir=override_dir, prepare_only=True)
    assert Path(res2.root).resolve() == override_dir.resolve()

    # Unreachable production_temperatures must be rejected at schema parse time
    bad_proj = tmp_path / "bad_temps" / "project.yaml"
    bad_proj.parent.mkdir(parents=True)
    write_extxyz(bad_proj.parent / "train.xyz", _make_ef_frames(2))
    write_extxyz(bad_proj.parent / "al.xyz", [bulk("Al", "fcc", a=4.05)])
    (bad_proj.parent / "nep.in").write_text("type 1 Al\n", encoding="utf-8")
    (bad_proj.parent / "md.in").write_text("# md\n", encoding="utf-8")
    save_project_config(
        {
            "schema_version": 9,
            "training": {
                "backend": "toy",
                "initial_path": "./train.xyz",
                "config_path": "./nep.in",
            },
            "md": {"backend": "toy"},
            "sampling": {
                "routes": [
                    {
                        "id": "r1",
                        "structures": ["./al.xyz"],
                        "template_path": "./md.in",
                        "conditions": {
                            "temperature_path": [300.0],
                            "production_temperatures": [600.0],
                        },
                    }
                ]
            },
            "labeling": {"backend": "toy"},
            "workflow": {"id": "bad-temps"},
        },
        bad_proj,
    )
    with pytest.raises(ConfigError, match="production_temperatures.*temperature_path"):
        load_project_config(bad_proj)


def test_workflow_packs_equal_md_steps_before_mixing_remainders(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    project = _make_minimal_project(
        tmp_path / "seed",
        target_cfg={"local": {"executor": "process"}, "md": {"executor": "slurm", "tasks_per_job": 2}},
        stage_targets={"sampling": "md"},
    )
    root = tmp_path / "wf"
    prepare_workflow(project, root)
    workspace = WorkflowWorkspace.locate(root)
    target = load_project_config(workspace.project_file).execution.target_for_stage("sampling")
    executor = SlurmExecutor(target)
    controller = WorkflowController(workspace, executor_factory=lambda target: executor)
    monkeypatch.setattr(executor.scheduler, "submit", lambda path: "902")
    monkeypatch.setattr(executor, "inspect_many", lambda handles: {
        handle.task_id: TaskStatus("running") for handle in handles
    })
    state = workspace.state_store.load_state()
    steps = [100, 1000, 400, 1000, 410, 50, 1000]
    items = []
    for i, count in enumerate(steps):
        bundle = workspace.tasks_dir / f"md-{i}"
        bundle.mkdir(parents=True)
        items.append(TaskItem(bundle.name, bundle.name, "md", str(bundle),
                              payload={"attempt": {"steps": count, "seed": i}}))
    state.active_run = StageRun(generation=1, stage=StageName.EXPLORE.value, tasks=items)
    controller._tick_active_run(state, None)

    saved = workspace.state_store.load_state().active_run.tasks
    assert [task.payload["attempt"]["seed"] for task in saved] == list(range(len(steps)))
    groups = {}
    for task in saved:
        index = task.payload["array_index"]
        assert task.handle["job_id"] == f"902_{index}"
        assert task.handle["local_bundle"] == task.bundle_dir
        groups.setdefault(index, []).append(task.payload["attempt"]["steps"])
    assert groups == {1: [1000, 1000], 2: [400, 410], 3: [100, 50], 4: [1000]}
