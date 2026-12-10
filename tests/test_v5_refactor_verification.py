"""Comprehensive verification suite for the NepTrain v5 clean refactor and all bug fixes."""

from __future__ import annotations

import json
from pathlib import Path

from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np
import pytest

from NepTrain.backends.labeling.abacus.native import NativeAbacusError, _last_vector_table
from NepTrain.backends.md.health import TrajectoryHealthPolicy, classify_trajectory
from NepTrain.backends.registry import registry
from NepTrain.cli.cli import main as cli_main
from NepTrain.cli.doctor import extract_command_executables, run_doctor
from NepTrain.cli.resources import pin_abacus_resources, pin_vasp_resources
from NepTrain.config import (
    ActivationGuardConfig,
    ConfigError,
    ConvergenceConfig,
    FeishuConfig,
    ProjectConfig,
    load_project_config,
    resolve_project_paths,
)
from NepTrain.runtime.slurm import expand_slurm_job_ids, normalized_time_limit
from NepTrain.scientific.coverage import _time_blocks
from NepTrain.scientific.data import structure_id
from NepTrain.scientific.descriptors import ELEMENTWISE_MEAN_STD, reduce_atomic_descriptors
from NepTrain.scientific.fps import hierarchical_farthest_point_sampling
from NepTrain.scientific.prediction import ParitySeries, compare_predictions
from NepTrain.scientific.reporting import build_parity_report
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.acquisition import assess_new_labels
from NepTrain.workflow.activation import evaluate_activation_guard
from NepTrain.workflow.lifecycle import (
    accept_workflow_candidate,
    extend_workflow,
    restart_workflow,
    start_workflow,
)
from NepTrain.workflow.notifications import redact_webhook_text
from NepTrain.workflow.smoke import run_workflow_smoke
from NepTrain.workflow.stages.runtime_adapters import ToyRuntime
from NepTrain.workflow.status import inspect_workflow_status
from NepTrain.workflow.template import init_project


def test_config_strict_validation_and_ergonomic_defaults(tmp_path: Path):
    base = {
        "training": {"initial_path": "./train.xyz", "config_path": "./nep.in"},
        "sampling": {
            "routes": [
                {
                    "id": "r1",
                    "structures": ["./s.xyz"],
                    "template_path": "./md.in",
                    "conditions": {"temperature_path": [300]},
                    # Partial progression override!
                    "progression": {"steps": {"production_ready": 50000}},
                }
            ]
        },
        "labeling": {"backend": "mace", "model_path": "./mace.pt"},
    }
    cfg = ProjectConfig.from_mapping(base)
    assert cfg.execution.default_target == "local"
    assert cfg.sampling.routes[0].progression["steps"]["production_ready"] == 50000
    assert cfg.sampling.routes[0].progression["steps"]["smoke_passed"] == 10000
    assert cfg.labeling.runner == "neptrain model-worker mace"

    # Reject string "false" for md.spin
    bad_spin = {**base, "md": {"spin": "false"}}
    with pytest.raises(ConfigError):
        ProjectConfig.from_mapping(bad_spin)

    # Reject NaN finetune_lr
    bad_nan = {**base, "training": {**base["training"], "finetune_lr": float("nan")}}
    with pytest.raises(ConfigError):
        ProjectConfig.from_mapping(bad_nan)

    # Reject bool for max_selected
    bad_bool = {
        **base,
        "sampling": {**base["sampling"], "selection": {"max_selected": True}},
    }
    with pytest.raises(ConfigError):
        ProjectConfig.from_mapping(bad_bool)

    # Reject non-positive temperature
    bad_temp = {
        **base,
        "sampling": {
            "routes": [
                {
                    **base["sampling"]["routes"][0],
                    "conditions": {"temperature_path": [-10]},
                }
            ]
        },
    }
    with pytest.raises(ConfigError):
        ProjectConfig.from_mapping(bad_temp)

    # Preserve "auto" setup_script during path resolution
    with_auto = {
        **base,
        "execution": {
            "targets": {"local": {"executor": "process", "setup_script": "auto"}}
        },
    }
    resolved = resolve_project_paths(ProjectConfig.from_mapping(with_auto), tmp_path)
    assert resolved.execution.targets["local"].setup_script == "auto"


def test_activation_guard_2dbf368c_315_single_frame_anchors():
    """312/315 pass with 3 noisy single-frame anchors -> balanced activates with warnings!"""
    base = bulk("Fe", "bcc", a=2.87)
    anchors = []
    for i in range(315):
        f = base.copy()
        f.info["scenario_id"] = f"sc_{i:03d}"
        f.calc = SinglePointCalculator(f, energy=-8.0, forces=np.zeros((len(f), 3)))
        anchors.append(f)

    def predict(model, frames, backend):
        n = len(frames)
        if model == "parent":
            e = np.full(n, -8.005)
            forces = [np.zeros((len(f), 3)) for f in frames]
            return {"energy": e, "forces": forces}
        # Candidate matches closely except 3 isolated single-frame anchors slightly above 0.03!
        e = np.full(n, -8.005)
        e[10] = -8.0374
        e[100] = -8.0536
        e[200] = -8.0320
        forces = [np.zeros((len(f), 3)) for f in frames]
        return {"energy": e, "forces": forces}

    decision = evaluate_activation_guard(
        guard=ActivationGuardConfig(mode="balanced"),
        parent_model="parent",
        candidate_model="candidate",
        anchor_frames=anchors,
        limits={"energy_rmse": 0.03, "force_rmse": 0.10},
        predict_fn=predict,
    )
    assert decision.activated is True
    assert len(decision.soft_warnings) == 3

    # Strict mode still rejects if explicitly requested.
    strict_decision = evaluate_activation_guard(
        guard=ActivationGuardConfig(mode="strict"),
        parent_model="parent",
        candidate_model="candidate",
        anchor_frames=anchors,
        limits={"energy_rmse": 0.03, "force_rmse": 0.10},
        predict_fn=predict,
    )
    assert strict_decision.activated is False


def test_workflow_smoke_layout_v5_pause_accept_extend_restart(tmp_path: Path):
    # 1. Full happy-path Layout v5 convergence via smoke
    smoke = run_workflow_smoke(tmp_path / "smoke")
    assert smoke["ok"] is True
    wf_dir = Path(smoke["workflow_dir"])
    assert (wf_dir / "latest" / "nep.txt").is_file()
    assert (wf_dir / "latest" / "train.xyz").is_file()
    assert (wf_dir / "latest" / "summary.md").is_file()
    assert (wf_dir / "generations" / "g001" / "01_train" / "train.xyz").is_file()
    assert (wf_dir / "generations" / "g001" / "06_dataset" / "train.xyz").is_file()
    # Hardlink dedup in .neptrain/store/
    assert (wf_dir / "generations" / "g001" / "01_train" / "train.xyz").stat().st_nlink >= 2

    # 2. Paused on activation regression -> in-place `accept` -> converges without new directory!
    seed_proj = tmp_path / "smoke" / "seed" / "project.yaml"
    # Add a comment to verify workflow extend preserves comments!
    seed_proj.write_text("# Important user comment\n" + seed_proj.read_text(encoding="utf-8"), encoding="utf-8")
    reg_wf = tmp_path / "wf_accept"
    # Inject regression at G2 with max_consecutive_rollbacks=1 so G2 pauses immediately.
    raw_text = seed_proj.read_text(encoding="utf-8").replace(
        "activation_guard: balanced",
        "activation_guard:\n    mode: balanced\n    max_consecutive_rollbacks: 1",
    )
    seed_proj.write_text(raw_text, encoding="utf-8")
    res = start_workflow(
        seed_proj,
        output_dir=reg_wf,
        foreground=True,
        runtime=ToyRuntime(force_regression_generation=2),
    )
    assert res.run_state == "paused"
    status = inspect_workflow_status(reg_wf)
    assert status.pause_reason == "activation_regression"

    # In-place accept + continue with healthy runtime -> reaches completed!
    res2 = accept_workflow_candidate(reg_wf, foreground=True, runtime=ToyRuntime())
    assert res2.run_state == "completed"

    # 3. Extend preserves YAML comments!
    proj_in_wf = reg_wf / "project.yaml"
    proj_in_wf.write_text("# Keep this comment!\n" + proj_in_wf.read_text(encoding="utf-8"), encoding="utf-8")
    extend_workflow(reg_wf, 10)
    updated_text = proj_in_wf.read_text(encoding="utf-8")
    assert "# Keep this comment!" in updated_text
    assert load_project_config(proj_in_wf).workflow.max_model_generations == 10

    # 4. Free in-place edit (restart: true) + restart --from train
    restart_res = restart_workflow(
        reg_wf, from_stage="train", generation=2, foreground=True, runtime=ToyRuntime()
    )
    assert restart_res.run_state == "completed"


def test_zero_new_label_convergence_carry_forward():
    conv = ConvergenceConfig(
        acquisition_max_rmse={"energy_rmse": 0.05},
        min_selected=1,
        consecutive_generations=1,
    )
    # Gen 2 (not production_ready) selects 0 frames after Gen 1 passed -> keeps streak=1!
    g2 = assess_new_labels(
        [],
        model=None,
        predict_fn=lambda *_: {},
        convergence=conv,
        previous_signals={"acquisition_accepted": True, "streak": 1, "config_revision": 1},
        novelty_converged=True,
        production_ready=False,
        all_md_completed=True,
        config_revision=1,
    )
    assert g2.streak == 1
    assert g2.acquisition_accepted is True
    assert g2.converged is False

    # Gen 3 reaches production_ready with 0 frames -> cleanly converges!
    g3 = assess_new_labels(
        [],
        model=None,
        predict_fn=lambda *_: {},
        convergence=conv,
        previous_signals={"acquisition_accepted": g2.acquisition_accepted, "streak": g2.streak, "config_revision": 1},
        novelty_converged=True,
        production_ready=True,
        all_md_completed=True,
        config_revision=1,
    )
    assert g3.converged is True


def test_scientific_bug_fixes(tmp_path: Path):
    # 1. ABACUS NaN / **** force fabrication blocked
    lines = ["TOTAL-FORCE (eV/Angstrom)", "Fe1 0.1 0.2 0.3", "Fe2 NaN 0.0 0.0"]
    with pytest.raises(NativeAbacusError):
        _last_vector_table(lines, "TOTAL-FORCE (eV/Angstrom)", 2)

    # 2. GPUMD singular `force` recognized AND min_distance_ratio not skipped on volume failure
    a1 = bulk("Al", "fcc", a=4.05)
    bad = a1.copy()
    bad.set_cell(a1.cell * 0.5, scale_atoms=True)  # triggers volume_ratio_below_min AND min_distance_ratio_below_min
    bad.set_array("force", np.array([[100.0, 0.0, 0.0]]))
    health = classify_trajectory(
        [a1, bad],
        a1,
        process_completed=True,
        policy=TrajectoryHealthPolicy(max_force=50.0, min_volume_ratio=0.5, min_distance_ratio=0.8),
    )
    assert "max_force_above_limit" in health.reason_codes
    assert "volume_ratio_below_min" in health.reason_codes
    assert "min_distance_ratio_below_min" in health.reason_codes

    # 3. LAMMPS spin templates dump c_spin[8..10]
    for name in ("spin-npt.in", "spin-nvt.in"):
        txt = (Path("src/NepTrain/backends/md/templates") / name).read_text(encoding="utf-8")
        assert "c_spin[8] c_spin[9] c_spin[10]" in txt

    # 4. Pressure conversion 1.5 GPa -> 15000 bar for LAMMPS
    assert registry.md("lammps").convert_pressure_from_gpa(1.5) == pytest.approx(15000.0)
    assert registry.md("gpumd").convert_pressure_from_gpa(1.5) == pytest.approx(1.5)

    # 5. Signed zero -0.0 / -1e-12 identical structure_id
    s_pos = Atoms("Al", positions=[[0.0, 0.0, 0.0]], cell=np.diag([4.0, 4.0, 4.0]), pbc=True)
    s_neg = Atoms("Al", positions=[[-1e-12, -0.0, 0.0]], cell=np.diag([4.0, 4.0, 4.0]), pbc=True)
    s_neg.cell[0, 1] = -0.0
    assert structure_id(s_pos) == structure_id(s_neg)

    # 6. compare_predictions works with frame.info["energy"] (calc=None)
    fr = bulk("Al", "fcc", a=4.05)
    fr.info["energy"] = -3.7
    fr.info["virial"] = np.zeros((3, 3))
    fr.set_array("forces", np.zeros((len(fr), 3)))
    comp = compare_predictions([fr], energy=[-3.7], forces=[np.zeros((len(fr), 3))], virial_per_atom=[np.zeros((3, 3))])
    assert comp.metrics["energy_rmse"] == pytest.approx(0.0)

    # 7. FPS handles budget == 0 and budget < len(element_sets)
    cands = [bulk("Al", "fcc", a=4.0), bulk("Fe", "bcc", a=2.8), bulk("Cu", "fcc", a=3.6)]
    desc = np.eye(3)
    res0 = hierarchical_farthest_point_sampling(cands, desc, ["a", "b", "c"], ["s", "s", "s"], budget=0)
    assert res0.selected_indices == ()
    res1 = hierarchical_farthest_point_sampling(cands, desc, ["a", "b", "c"], ["s", "s", "s"], budget=1)
    assert len(res1.selected_indices) == 1

    # 8. Empty reduce_atomic_descriptors width under elementwise_mean_std
    empty_feat = reduce_atomic_descriptors([], np.empty((0, 5)), reduction=ELEMENTWISE_MEAN_STD, elements=("Al", "Fe"))
    assert empty_feat.shape == (0, 20)

    # 9. _time_blocks never emits empty blocks on gapped steps
    steps = np.array([0, 1, 2, 1000, 1001, 1002])
    blocks = _time_blocks(steps, np.arange(len(steps)), 8)
    assert all(len(b) > 0 for b in blocks)

    # 10. Reporting 2D total_pairs == finite_pairs (not N vs 3N)
    rep = build_parity_report(
        tmp_path / "parity",
        series={"force": ParitySeries(np.zeros((10, 3)), np.ones((10, 3)), "eV/Å")},
        source={"test": True},
    )
    payload = json.loads(rep.report.read_text(encoding="utf-8"))
    assert payload["panels"]["force"]["total_pairs"] == 30
    assert payload["panels"]["force"]["finite_pairs"] == 30


def test_doctor_slurm_notifications_and_resources_pin(tmp_path: Path):
    # Doctor launcher parser
    assert extract_command_executables("lmp -k on g 1 -sf kk") == ["lmp"]
    assert extract_command_executables("python -m NepTrain.cli.cli") == ["python"]
    assert extract_command_executables("mpirun -np 16 vasp_std -i input.txt") == ["mpirun", "vasp_std"]

    # Slurm array range expansion & time limit normalization
    assert expand_slurm_job_ids("123_[2-4,7]") == ["123_2", "123_3", "123_4", "123_7"]
    assert normalized_time_limit("60") == "60"
    assert normalized_time_limit(60) == "00:01:00"

    # Webhook path & token redaction
    fcfg = FeishuConfig(webhook="https://open.feishu.cn/open-apis/bot/v2/hook/SECRETTOKEN12345", secret="MYSEC")
    err_msg = "MaxRetryError: HTTPSConnectionPool: Max retries exceeded with url: /open-apis/bot/v2/hook/SECRETTOKEN12345"
    redacted = redact_webhook_text(err_msg, fcfg)
    assert "SECRETTOKEN12345" not in redacted

    # resources pin (VASP + ABACUS)
    vasp_root = tmp_path / "potpaw_PBE"
    (vasp_root / "Fe").mkdir(parents=True)
    (vasp_root / "Fe" / "POTCAR").write_text("TITEL = PAW_PBE Fe 06Sep2000\n", encoding="utf-8")
    v_out = tmp_path / "vasp-resources.json"
    vres = pin_vasp_resources(vasp_root, output_path=v_out, elements=["Fe"])
    assert vres["elements"] == ["Fe"]
    assert vres["manifest"]["elements"]["Fe"]["titel"] == "PAW_PBE Fe 06Sep2000"

    ab_root = tmp_path / "abacus_res"
    ab_root.mkdir()
    (ab_root / "Fe_ONCV_PBE.upf").write_text("<UPF/>\n", encoding="utf-8")
    (ab_root / "Fe_gga_8au.orb").write_text("<ORB/>\n", encoding="utf-8")
    a_out = tmp_path / "abacus-resources.json"
    ares = pin_abacus_resources(ab_root, output_path=a_out, elements=["Fe"])
    assert "orbital" in ares["manifest"]["elements"]["Fe"]

    # workflow init + doctor CLI
    proj_dir = tmp_path / "init_proj"
    init_project("local", proj_dir, md_backend="gpumd", labeling_backend="mace")
    assert (proj_dir / "project.yaml").is_file()
    assert (proj_dir / "gpumd.in").is_file()
    assert cli_main(["doctor", "--json"]) == 0
    assert run_doctor().ok is True


def test_backfilled_production_stage_features(tmp_path: Path):
    from NepTrain.backends.labeling.abacus.native import _write_stru
    from NepTrain.backends.md.lammps import compute_property_columns
    from NepTrain.backends.training.runner import TrainingError, _validate_training_data
    from NepTrain.workflow.stages.train import rewrite_torchnep_finetune_config

    # 1. TorchNEP finetune config rewriting
    src_in = tmp_path / "nep.in"
    src_in.write_text("type 1 Fe\nlr 1e-3\ngeneration 1000\n", encoding="utf-8")
    out_in = rewrite_torchnep_finetune_config(
        src_in, tmp_path / "nep_ft.in", finetune_lr_scale=0.25, restart_steps=200
    )
    text = out_in.read_text(encoding="utf-8")
    assert "lr 0.00025" in text
    assert "generation 200" in text

    # 2. Non-spin _validate_training_data rejects unlabeled frames
    unlabeled = tmp_path / "unlabeled.xyz"
    write_extxyz(unlabeled, [bulk("Al", "fcc", a=4.05)])
    with pytest.raises(TrainingError):
        _validate_training_data(unlabeled)

    # 3. LAMMPS compute_property_columns strips '#' inline comments & supports single property
    lmp_in = (
        "compute spin all property/atom sp fx fy # spin + force\n"
        "compute one all property/atom fmx # single prop\n"
    )
    cols = compute_property_columns(lmp_in)
    assert cols["c_spin[1]"] == "sp"
    assert cols["c_spin[3]"] == "fy"
    assert "c_spin[4]" not in cols
    assert cols["c_one"] == "fmx"
    assert cols["c_one[1]"] == "fmx"

    # 4. ABACUS _write_stru writes collinear initial_magmoms
    fe = bulk("Fe", "bcc", a=2.87).repeat((2, 1, 1))
    fe.set_initial_magnetic_moments([2.2, -2.2])
    stru = tmp_path / "STRU"
    _write_stru(stru, fe, {"Fe": "Fe.upf"}, {})
    stru_text = stru.read_text(encoding="utf-8")
    assert "mag 2.2" in stru_text
    assert "mag -2.2" in stru_text


@pytest.mark.parametrize("limit", [None, 2])
def test_distributed_slurm_array_oom_escalation_ssh_outage_and_partial_stop_resume(tmp_path: Path, limit):
    """End-to-end distributed controller test proving:
    - OOM memory_ladder escalation on `train` (not hardcoded to `select`)
    - Transient SSH ExecutionError never kills running jobs
    - `status --jobs` exposes live Slurm job metadata
    - Stopping a partially completed `label` Slurm array preserves collected batches
      and resubmits ONLY cancelled batches on resume (ZERO dropped DFT frames!)
    """
    from NepTrain.config.loader import save_project_config
    from NepTrain.runtime.bundle import write_execution_state, write_task_result
    from NepTrain.runtime.protocol import ExecutionError, TaskHandle, TaskStatus
    from NepTrain.workflow.controller import WorkflowController
    from NepTrain.workflow.lifecycle import prepare_workflow, stop_workflow
    from NepTrain.workflow.state import StageName, WorkflowRunState
    from NepTrain.workflow.workspace import WorkflowWorkspace

    # Prepare seed files
    seed = tmp_path / "seed"
    seed.mkdir()
    base = bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))
    rng = np.random.default_rng(7)
    train_frames = []
    for _ in range(4):
        f = base.copy()
        f.positions = f.positions + rng.normal(0.0, 0.02, size=f.positions.shape)
        e, forces, vir = ToyRuntime._true_energy_and_forces(f)
        f.calc = SinglePointCalculator(f, energy=e, forces=forces)
        f.info["virial"] = vir
        train_frames.append(f)
    write_extxyz(seed / "train.xyz", train_frames)
    write_extxyz(seed / "val.xyz", train_frames[:2])
    write_extxyz(seed / "al.xyz", [base])
    (seed / "nep.in").write_text("type 1 Al\nversion 4\n", encoding="utf-8")
    (seed / "md.in").write_text("# template\n", encoding="utf-8")
    proj = seed / "project.yaml"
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
                        "id": "r1",
                        "structures": ["./al.xyz"],
                        "template_path": "./md.in",
                        "conditions": {"temperature_path": [300.0]},
                        "progression": {"steps": {"production_ready": 20}, "replicas": {"production_ready": 1}},
                    }
                ],
                "selection": {"max_selected": 3, "novelty": 0.0},
            },
            "labeling": {"backend": "toy", "structures_per_job": 1, **({"max_concurrent": limit} if limit else {})},
            "evaluation": {"validation_path": "./val.xyz"},
            "workflow": {"id": "dist-test", "max_model_generations": 1, "seed": 42},
            "execution": {
                "poll_interval": 0.2,
                "default_target": "cluster",
                "targets": {
                    "cluster": {
                        "executor": "slurm",
                        "partition": "gpu",
                        "memory_ladder": ["4G", "16G"],
                    }
                },
            },
        },
        proj,
    )

    wf_dir = tmp_path / "wf"
    prepare_workflow(proj, wf_dir)
    ws = WorkflowWorkspace.locate(wf_dir)

    toy = ToyRuntime()

    class FakeSlurmExecutor:
        def __init__(self, target):
            self.target = target
            self.counter = 0
            self.launch_history: list[tuple[str, int]] = []
            self.array_submissions: list[int] = []
            self.cancelled_ids: list[str] = []
            self.inject_ssh_outage_once = True
            self.inject_train_oom_once = True
            self.hold_label_batches = True
            self._bundles: dict[str, Path] = {}

        def _execute_bundle_locally(self, bundle_dir: Path) -> None:
            desc = json.loads((bundle_dir / "task.json").read_text(encoding="utf-8"))
            kind = desc["kind"]
            out_dir = bundle_dir / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            inputs = {k: bundle_dir / v["path"] for k, v in desc["inputs"].items()}
            if kind == "stage_train":
                m, ckpt, met = toy.train(
                    config=load_project_config(ws.project_file),
                    train_file=inputs["train.xyz"],
                    work_dir=out_dir / "work",
                    output_model=out_dir / "nep.txt",
                    parent_checkpoint=None,
                    generation=1,
                )
                loss = out_dir / "loss.out"
                loss.write_text("100 1.0\n200 0.5\n")
                arts = {"model": m, "loss": loss}
                if ckpt:
                    arts["checkpoint"] = ckpt
                write_task_result(bundle_dir, task_id=desc["task_id"], artifacts=arts, metrics=met)
            elif kind == "stage_explore":
                atoms = read_structures(inputs["structure.xyz"])[0]
                res = toy.run_md_attempt(
                    config=load_project_config(ws.project_file),
                    atoms=atoms,
                    model_file=inputs["nep.txt"],
                    work_dir=out_dir / "md",
                    temperature=desc["payload"]["temperature"],
                    pressure_gpa=0.0,
                    steps=desc["payload"]["steps"],
                    seed=desc["payload"]["seed"],
                    template_path=inputs["template.in"],
                )
                write_task_result(
                    bundle_dir,
                    task_id=desc["task_id"],
                    artifacts={"trajectory": Path(res["trajectory_file"])},
                    metrics={"completed": True, "requested_steps": desc["payload"]["steps"]},
                )
            elif kind == "stage_select":
                cands = read_structures(inputs["candidates.xyz"])
                refs = read_structures(inputs["train.xyz"])
                cdesc = toy.descriptors(inputs["nep.txt"], cands, reduction="global_mean", elements=("Al",))
                rdesc = toy.descriptors(inputs["nep.txt"], refs, reduction="global_mean", elements=("Al",))
                from NepTrain.scientific.select import select_structures

                sres = select_structures(
                    cands,
                    references=refs,
                    candidate_descriptors=cdesc,
                    reference_descriptors=rdesc,
                    max_selected=3,
                    novelty=0.0,
                    output_path=out_dir / "selected.xyz",
                    report_path=out_dir / "report.json",
                )
                write_task_result(
                    bundle_dir,
                    task_id=desc["task_id"],
                    artifacts={"selected": out_dir / "selected.xyz", "report": out_dir / "report.json"},
                    metrics=sres.report,
                )
            elif kind == "stage_label":
                out_lbl, cnt = toy.label_batch(
                    config=load_project_config(ws.project_file),
                    structures_file=inputs["structures.xyz"],
                    work_dir=out_dir / "work",
                    output_file=out_dir / "labeled.xyz",
                )
                write_task_result(
                    bundle_dir,
                    task_id=desc["task_id"],
                    artifacts={"labeled": out_lbl},
                    metrics={"labeled_count": cnt},
                )
            elif kind == "stage_evaluate":
                from NepTrain.workflow.stages.evaluate import save_predictions_npz

                frames = read_structures(inputs["labeled.xyz"], allow_empty=True)
                pred = toy.predict(inputs["nep.txt"], frames, "auto")
                pred_path = save_predictions_npz(out_dir / "predictions.npz", pred)
                write_task_result(
                    bundle_dir,
                    task_id=desc["task_id"],
                    artifacts={"predictions": pred_path},
                    metrics={"evaluated_count": len(frames)},
                )
            write_execution_state(bundle_dir, "COMPLETED")

        def launch(self, bundle_dir: Path, *, worker_command: str, memory_tier: int = 0, job_name=None):
            self.counter += 1
            self.launch_history.append((bundle_dir.name, memory_tier))
            self._bundles[bundle_dir.name] = bundle_dir
            return TaskHandle(
                task_id=bundle_dir.name,
                executor="slurm",
                target_name=self.target.name,
                local_bundle=str(bundle_dir),
                job_id=str(1000 + self.counter),
                memory_tier=memory_tier,
            )

        def launch_array(self, bundle_dirs, *, worker_commands, max_concurrent=None, memory_tier=0, job_name="arr"):
            self.counter += 1
            base_id = 2000 + self.counter
            if bundle_dirs[0].name.startswith("stage_label"):
                assert max_concurrent == limit
            self.array_submissions.append(len(bundle_dirs))
            handles = []
            for idx, b in enumerate(bundle_dirs, start=1):
                self.launch_history.append((b.name, memory_tier))
                self._bundles[b.name] = b
                handles.append(
                    TaskHandle(
                        task_id=b.name,
                        executor="slurm",
                        target_name=self.target.name,
                        local_bundle=str(b),
                        job_id=f"{base_id}_{idx}",
                        memory_tier=memory_tier,
                    )
                )
            return handles

        def inspect_many(self, handles):
            if self.inject_ssh_outage_once:
                self.inject_ssh_outage_once = False
                raise ExecutionError("SSH transport failure (simulated outage)")
            out = {}
            for idx, h in enumerate(handles):
                if str(h.job_id) in self.cancelled_ids:
                    out[h.task_id] = TaskStatus("cancelled", "CANCELLED")
                    continue
                b = self._bundles[h.task_id]
                if h.task_id.startswith("stage_train") and self.inject_train_oom_once and h.memory_tier == 0:
                    self.inject_train_oom_once = False
                    out[h.task_id] = TaskStatus("failed", "Slurm job out of memory", "out_of_memory")
                    continue
                if h.task_id.startswith("stage_label") and self.hold_label_batches and idx > 0:
                    # Batch 1 finishes; batches 2 & 3 stay RUNNING so we can stop mid-stage!
                    out[h.task_id] = TaskStatus("running", "RUNNING")
                    continue
                self._execute_bundle_locally(b)
                out[h.task_id] = TaskStatus("completed")
            return out

        def collect(self, handle):
            return Path(handle.local_bundle)

        def collect_many(self, handles):
            return {h.task_id: Path(h.local_bundle) for h in handles}

        def cancel_many(self, handles):
            for h in handles:
                self.cancelled_ids.append(str(h.job_id))
            return {h.task_id: TaskStatus("cancelling") for h in handles}

    fake = FakeSlurmExecutor(load_project_config(ws.project_file).execution.targets["cluster"])
    ctrl = WorkflowController(ws, executor_factory=lambda _t: fake)
    # Override runtime only for controller-side predict (activation guard + evaluate).
    ctrl.runtime = toy

    # Tick 1: train launches on tier 0 -> simulated SSH outage keeps job RUNNING!
    s = ctrl.step()
    assert s.active_run is not None
    assert s.active_run.tasks[0].status == "running"
    assert s.active_run.tasks[0].memory_tier == 0

    # Verify status --jobs reports the live Slurm job!
    st_jobs = inspect_workflow_status(wf_dir, include_jobs=True)
    assert len(st_jobs.active_jobs) == 1
    assert st_jobs.active_jobs[0]["job_id"] == "1001"

    # Tick 2: train OOMs on tier 0 -> escalates automatically to memory_tier=1 (pending)!
    s = ctrl.step()
    assert s.active_run is not None
    assert s.active_run.tasks[0].memory_tier == 1
    assert s.active_run.tasks[0].status == "pending"

    # Tick 3: train resubmits on tier 1 -> succeeds and commits 01_train (with validation parity chart)!
    s = ctrl.step()
    assert s.active_run is None
    assert (wf_dir / "generations" / "g001" / "01_train" / "plots" / "evaluation-parity.png").is_file()

    plots = wf_dir / "generations" / "g001" / "01_train" / "plots"
    assert json.loads((plots / "training-report.json").read_text())["last_step"] == 200
    assert (plots / "training-convergence.png").is_file()

    # Tick 4 (explore) and Tick 5 (select): complete cleanly
    ctrl.step()
    ctrl.step()

    # Tick 6 (label): submits 3 batches as ONE Slurm array! Batch 1 collects; batches 2 & 3 stay running!
    s = ctrl.step()
    assert 3 in fake.array_submissions
    assert s.active_run is not None
    assert s.active_run.stage == StageName.LABEL.value
    assert sum(1 for t in s.active_run.tasks if t.collected) == 1
    assert sum(1 for t in s.active_run.tasks if t.status == "running") == 2

    # STOP workflow mid-label! Cancels batches 2 & 3, marks cancelled_by_user, preserves batch 1!
    stop_res = stop_workflow(wf_dir, cancel_jobs=True, executor_factory=lambda _t: fake)
    assert stop_res.run_state == WorkflowRunState.STOPPED.value
    assert len(fake.cancelled_ids) == 2

    # RESUME: allow remaining batches to finish -> ONLY batches 2 & 3 are resubmitted, ALL 3 merged!
    fake.hold_label_batches = False
    state_before = ws.state_store.load_state()
    state_before.run_state = WorkflowRunState.RUNNING.value
    ws.state_store.save_state(state_before)
    launches_before_resume = len(fake.launch_history)
    ctrl.step()  # resubmits ONLY 2 cancelled batches + collects + merges all 3!
    assert len(fake.launch_history) - launches_before_resume == 2
    labeled_frames = read_structures(wf_dir / "generations" / "g001" / "04_label" / "labeled.xyz")
    assert len(labeled_frames) == 3  # ZERO dropped DFT frames!

    # Evaluate + Dataset finish cleanly (with parity plot!)
    ctrl.step()
    ctrl.step()
    assert (wf_dir / "generations" / "g001" / "05_evaluate" / "plots" / "evaluation-parity.png").is_file()
    assert (wf_dir / "latest" / "nep.txt").is_file()
