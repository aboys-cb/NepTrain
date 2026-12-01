from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write as ase_write

from NepTrain.cli.cli import (
    run_project_command,
    run_restart_command,
    run_resume_command,
    run_status_command,
)
from NepTrain.cli.output import _print_job_batches, _print_precision
from NepTrain.core.workflow import (
    WorkflowError,
    WorkflowRestart,
    WorkflowResume,
    _generation_science,
    workflow_status,
    extend_workflow,
    prepare_workflow,
    restart_workflow,
    resume_workflow,
    start_workflow,
)
from NepTrain.core.workflow_workspace import WorkflowWorkspace
from NepTrain.core.iteration import (
    GenerationController,
    GenerationPlan,
    StageOutcome,
)
from NepTrain.core.generation_policy import (
    ACTIVE_LEARNING_GENERATION_PROTOCOL,
    ACTIVE_LEARNING_V3_PROTOCOL,
    ADAPTIVE_GENERATION_PROTOCOL,
)


def _write(path: Path, text: str = "fixture\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_labeled(path: Path) -> Path:
    atoms = Atoms(
        "Fe",
        positions=[[0.0, 0.0, 0.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=-1.0,
        forces=np.zeros((1, 3)),
    )
    atoms.info["virial"] = np.zeros((3, 3))
    ase_write(path, atoms, format="extxyz")
    return path


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    initial = _write_labeled(tmp_path / "initial.xyz")
    _write(tmp_path / "nep.in")
    ase_write(
        tmp_path / "structure.xyz",
        Atoms("Fe", positions=[[0.0, 0.0, 0.0]]),
        format="extxyz",
    )
    _write(
        tmp_path / "lammps.in",
        "units metal\ntimestep 0.001\nrun {{ steps }}\n",
    )
    _write_labeled(tmp_path / "validation.xyz")
    _write(tmp_path / "gpu-env.sh", "module load cuda\n")
    _write(tmp_path / "cpu-env.sh", "module load lammps\n")
    _write(tmp_path / "label-env.sh", "module load vasp\n")
    config = _write(
        tmp_path / "job.yaml",
        """
schema_version: 8
training:
  backend: torchnep
  initial_path: ./initial.xyz
  config_path: ./nep.in
  device: cuda
md:
  backend: lammps
  inference_backend: cpu
  spin: false
sampling:
  routes:
    - id: default
      structures: [./structure.xyz]
      template_path: ./lammps.in
      conditions:
        temperature_path: [300, 500]
        production_temperatures: [300, 500]
        pressure: 0
      progression:
        steps:
          smoke_passed: 10
          short_stable: 40
          long_stable: 160
          production_ready: 640
        replicas:
          smoke_passed: 1
          short_stable: 1
          long_stable: 2
          production_ready: 3
  candidate_pool:
    pre_failure_frames: 2
    bad_tail_frames: 1
    health: {}
  selection:
    max_selected: 100
    novelty: auto
labeling:
  backend: toy
evaluation:
  validation_path: ./validation.xyz
  max_rmse:
    energy_rmse: 1.0
    force_rmse: 1.0
workflow:
  id: controller-smoke
  max_model_generations: 3
  seed: 17
execution:
  poll_interval: 0.2
  stage_targets:
    training: training
    sampling: cpu
    labeling: label
    analysis: cpu
  sampling_route_targets: {}
  targets:
    training:
      executor: slurm
      partition: 16V100
      qos: flood-1o2gpu
      gpus_per_node: 1
      setup_script: ./gpu-env.sh
    cpu:
      executor: slurm
      partition: DSPRHBM
      qos: rush-cpu
      cpus_per_task: 4
      setup_script: ./cpu-env.sh
    label:
      executor: slurm
      partition: 16V100
      qos: flood-1o2gpu
      gpus_per_node: 1
      setup_script: ./label-env.sh
""",
    )
    return config, initial


def _hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def test_workflow_prepares_controller_plans_and_readable_workspace(tmp_path: Path):
    config, initial = _inputs(tmp_path)
    result = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(result.output_dir)

    assert result.workflow_id == "controller-smoke"
    assert len(result.plans) == 3
    assert all(path.parent == workspace.plans_dir for path in result.plans)
    assert workspace.tasks_dir.is_dir()
    manifest = json.loads(result.manifest.read_text())
    assert manifest["version"] == 7
    assert manifest["generation_protocol"] == ACTIVE_LEARNING_GENERATION_PROTOCOL
    assert manifest["structure_id_version"] == "neptrain.structure-id.v3"
    assert len(manifest["instance_id"]) == 32
    assert manifest["orchestration"] == "controller"
    assert "scripts" not in manifest

    project_text = result.config_file.read_text()
    assert "schema_version: 8" in project_text
    assert "workflow.slurm" not in project_text
    assert "execution:" in project_text
    assert "inputs/training/nep.in" in project_text
    assert "inputs/sampling/routes/default/structures/0.xyz" in project_text
    assert "inputs/validation/validation.xyz" in project_text
    plans = [json.loads(path.read_text()) for path in result.plans]
    assert [plan["max_selected"] for plan in plans] == [100, 100, 100]
    assert all("temperatures" not in plan and "steps" not in plan for plan in plans)


def test_convergence_workflow_reserves_one_train_only_finalization_plan(tmp_path):
    config, initial = _inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "  seed: 17\n",
            (
                "  seed: 17\n"
                "  convergence:\n"
                "    acquisition_min_r2:\n"
                "      energy_r2: 0.95\n"
                "      force_r2: 0.95\n"
                "    group_min_force_r2: 0.90\n"
                "    max_outlier_fraction: 0.05\n"
                "    min_selected: 50\n"
                "    consecutive_generations: 1\n"
            ),
        ),
        encoding="utf-8",
    )

    result = prepare_workflow(config, initial, tmp_path / "adaptive")
    manifest = json.loads(result.manifest.read_text(encoding="utf-8"))

    assert manifest["generation_protocol"] == ACTIVE_LEARNING_GENERATION_PROTOCOL
    assert manifest["sampling_generation_budget"] == 3
    assert len(result.plans) == 4


@pytest.mark.parametrize("saved_protocol", [ADAPTIVE_GENERATION_PROTOCOL, ACTIVE_LEARNING_V3_PROTOCOL])
def test_existing_preparation_keeps_saved_protocol(
    tmp_path, monkeypatch, saved_protocol
):
    config, initial = _inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "  seed: 17\n",
            (
                "  seed: 17\n"
                "  convergence:\n"
                "    acquisition_min_r2:\n"
                "      energy_r2: 0.95\n"
                "      force_r2: 0.95\n"
                "    group_min_force_r2: 0.90\n"
                "    max_outlier_fraction: 0.05\n"
                "    min_selected: 50\n"
                "    consecutive_generations: 1\n"
            ),
        ),
        encoding="utf-8",
    )
    import NepTrain.core.workflow as workflow_module

    monkeypatch.setattr(
        workflow_module,
        "ACTIVE_LEARNING_GENERATION_PROTOCOL",
        saved_protocol,
    )
    output = tmp_path / saved_protocol
    first = prepare_workflow(config, initial, output)
    first_manifest = json.loads(first.manifest.read_text(encoding="utf-8"))
    assert first_manifest["generation_protocol"] == saved_protocol

    monkeypatch.setattr(
        workflow_module,
        "ACTIVE_LEARNING_GENERATION_PROTOCOL",
        ACTIVE_LEARNING_GENERATION_PROTOCOL,
    )
    second = prepare_workflow(config, initial, output)

    assert second == first
    assert json.loads(second.manifest.read_text(encoding="utf-8")) == first_manifest


def test_status_accepts_finalization_before_unused_sampling_plans(tmp_path):
    config, initial = _inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "  seed: 17\n",
            (
                "  seed: 17\n"
                "  convergence:\n"
                "    acquisition_min_r2: {energy_r2: 0.95, force_r2: 0.95}\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "adaptive-status")

    class Adapter:
        def run_stage(self, stage, context):
            path = context.work_dir / f"{stage}.txt"
            path.write_text(stage + "\n", encoding="utf-8")
            artifacts = {f"g{context.generation}_{stage}": path}
            metrics = {}
            if stage == "train":
                data = context.work_dir / "model-train.xyz"
                data.write_text(f"train-{context.generation}\n", encoding="utf-8")
                artifacts["model_training_set"] = data
            elif stage == "evaluate":
                artifacts["activated_model"] = path
                if context.generation_kind == "finalization":
                    artifacts["training_set"] = context.artifacts[
                        "model_training_set"
                    ]
                    signals = context.work_dir / "signals.json"
                    signals.write_text("{}\n", encoding="utf-8")
                    artifacts["signals"] = signals
                    metrics = {"accepted": True, "workflow_converged": True}
            elif stage == "merge":
                data = context.work_dir / "merged.xyz"
                data.write_text("merged\n", encoding="utf-8")
                signals = context.work_dir / "signals.json"
                signals.write_text("{}\n", encoding="utf-8")
                artifacts.update(training_set=data, signals=signals)
                metrics = {
                    "accepted": True,
                    "workflow_converged": False,
                    "generation_disposition": "finalize",
                }
            return StageOutcome(artifacts, metrics)

    plans = [
        GenerationPlan(**json.loads(path.read_text(encoding="utf-8")))
        for path in preparation.plans
    ]
    controller = GenerationController(
        preparation.output_dir,
        preparation.workflow_id,
        generation_protocol=ADAPTIVE_GENERATION_PROTOCOL,
    )
    controller.run_generation(plans[0], Adapter())
    controller.run_generation(plans[1], Adapter())

    status = workflow_status(preparation.output_dir)

    assert status.state == "complete"
    assert status.completed_generations == 2
    assert status.total_generations == 4
    assert status.generations[1]["kind"] == "finalization"
    assert status.generations[2]["state"] == "not_started"


def test_extending_adaptive_budget_preserves_the_reserved_plan(tmp_path):
    config, initial = _inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "  seed: 17\n",
            (
                "  seed: 17\n"
                "  convergence:\n"
                "    acquisition_min_r2: {energy_r2: 0.95, force_r2: 0.95}\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "adaptive-extend")
    original = [path.read_bytes() for path in preparation.plans]

    extended = extend_workflow(preparation, 5)
    manifest = json.loads(extended.manifest.read_text(encoding="utf-8"))

    assert len(extended.plans) == 6
    assert [path.read_bytes() for path in extended.plans[:4]] == original
    assert manifest["sampling_generation_budget"] == 5


def test_prepare_only_cli_does_not_start_controller(tmp_path: Path, capsys):
    config, _ = _inputs(tmp_path)
    output = tmp_path / "project"
    run_project_command(
        SimpleNamespace(json=True,
            project=str(config),
            initial_training=str(tmp_path / "initial.xyz"),
            output=str(output),
            workflow_id=None,
            prepare_only=True,
            foreground=False,
            poll_interval=None,
        )
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"] == "neptrain.workflow-control.v1"
    assert payload["project"] == str(output)
    assert payload["action"] == "prepare"
    assert "started" not in payload
    assert payload["initial_sampling"] == {
        "routes": [{"route": "default", "temperature": 300, "steps": 10, "structures": 1,
                    "replicas": 1, "trajectories": 1, "target": "cpu"}],
        "max_selected": 100, "max_extra_selected": 0, "convergence_enabled": False,
    }
    assert payload["next_action"] == f"neptrain workflow run {output}"
    assert not (output / ".neptrain/controller.pid").exists()


def test_project_run_uses_the_same_control_schema_as_directory_run(
    tmp_path: Path, monkeypatch, capsys
):
    config, _ = _inputs(tmp_path)
    output = tmp_path / "project"

    def fake_start(path, *, foreground=False, poll_interval=None):
        assert Path(path) == output
        assert foreground is False
        assert poll_interval is None
        return 123

    monkeypatch.setattr("NepTrain.core.controller.start_controller", fake_start)
    run_project_command(
        SimpleNamespace(json=True,
            project=str(config),
            initial_training=str(tmp_path / "initial.xyz"),
            output=str(output),
            workflow_id=None,
            prepare_only=False,
            foreground=False,
            poll_interval=None,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "action": "start",
        "config_changes": [],
        "controller_pid": 123,
        "manifest": str(output / ".neptrain/manifest.json"),
        "project": str(output),
        "protocol": "neptrain.workflow-control.v1",
        "workflow_id": "controller-smoke",
    }


def test_original_project_cannot_start_a_paused_workflow(tmp_path, capsys, monkeypatch):
    from NepTrain.core.controller import PersistentController

    config, initial = _inputs(tmp_path)
    output = tmp_path / "paused workflow"
    prepare_workflow(config, initial, output)
    controller = PersistentController(output)
    controller.state["state"] = "stopped"
    controller._save()
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *a, **k: pytest.fail("launched"))
    args = SimpleNamespace(
        project=str(config), initial_training=str(initial), output=str(output),
        workflow_id=None, prepare_only=False, foreground=False, poll_interval=None, json=True,
    )
    with pytest.raises(WorkflowError, match="paused.*resume"):
        run_project_command(args)
    args.prepare_only = True
    run_project_command(args)
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "noop" and payload["state"] == "paused"
    assert "resume" in payload["next_action"] and "initial_sampling" not in payload


def test_status_reports_prepared_controller_without_mutation(tmp_path: Path):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    before = preparation.manifest.read_bytes()

    status = workflow_status(preparation.output_dir)

    assert status.state == "prepared"
    assert status.completed_generations == 0
    assert status.generation == 1
    assert status.stage == "train"
    assert status.jobs == ()
    assert status.next_action.startswith("neptrain workflow run ")
    assert [item["state"] for item in status.generations] == [
        "not_started",
        "not_started",
        "not_started",
    ]
    assert preparation.manifest.read_bytes() == before


def test_status_reports_notification_health_without_affecting_workflow(
    tmp_path: Path,
):
    config, initial = _inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8")
        + """
notifications:
  feishu:
    webhook: https://open.feishu.cn/open-apis/bot/v2/hook/test-token
    secret: test-secret
""",
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    workspace.notification_state.write_text(
        json.dumps(
            {
                "version": 1,
                "provider": "feishu",
                "events": {
                    "generation:1:accepted": {
                        "state": "failed",
                        "attempts": 1,
                        "last_error": "connection timeout",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    status = workflow_status(preparation.output_dir)

    assert status.state == "prepared"
    assert status.notifications is not None
    assert status.notifications["state"] == "degraded"
    assert status.notifications["failed"] == 1
    assert status.notifications["last_error"] == "connection timeout"


def test_status_uses_controller_task_instead_of_scheduler_chain(tmp_path: Path):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    workspace.controller_file.write_text(
        json.dumps(
            {
                "protocol": "neptrain.controller.v1",
                "workflow_id": preparation.workflow_id,
                "state": "launching",
                "current": {
                    "task_id": "abc",
                    "generation": 1,
                    "stage": "train",
                    "target": "training",
                    "attempt": 1,
                    "handle": {
                        "execution_id": "991",
                    },
                    "observed_state": "running",
                },
                "history": [],
            }
        ),
        encoding="utf-8",
    )

    status = workflow_status(preparation.output_dir)

    assert status.state == "paused"
    assert "not running" in status.reason
    assert status.jobs[0]["script"] == "training/train"
    assert status.jobs[0]["job_id"] == "991"
    assert status.jobs[0]["state"] == "RUNNING"


def test_status_cli_is_scientific_and_controller_focused(tmp_path: Path, capsys):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    run_status_command(
        SimpleNamespace(project=str(preparation.output_dir), json=False, jobs=False)
    )
    output = capsys.readouterr().out
    assert "NepTrain · controller-smoke" in output
    assert f"Path: {preparation.output_dir}" in output
    assert "Status: Ready to start | Generation 1/3 | Training" in output
    assert "300 K ○ Not started" in output and "500 K ○ Not started" in output
    assert "No predictions available yet" in output
    assert "G1" in output
    assert "G2" not in output
    assert "Not started" in output
    assert "Job batches:" not in output


def test_status_reports_live_md_temperature_and_real_ps(tmp_path: Path, capsys):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    bundle = workspace.tasks_dir / "live-md"
    output = bundle / ".output-building-123"
    _write(
        output / "log.lammps",
        """
Step Temp PotEng
0 300 -1
3200 500 -1
""",
    )
    workspace.controller_file.write_text(
        json.dumps(
            {
                "protocol": "neptrain.controller.v1",
                "workflow_id": preparation.workflow_id,
                "state": "running",
                "heartbeat_at": "2026-07-30T06:00:00+00:00",
                "history": [],
                "current": {
                    "kind": "task_group",
                    "generation": 1,
                    "stage": "explore",
                    "attempt": 1,
                    "tasks": [
                        {
                            "route_id": "default",
                            "temperature": 500,
                            "steps": 10_000,
                            "bundle": str(bundle),
                            "target": "cpu",
                            "handle": {"execution_id": "42"},
                            "observed_state": "running",
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    status = workflow_status(preparation.output_dir)

    cells = status.sampling_routes[0]["temperatures"]
    assert cells[0]["state"] == "pending"
    assert cells[1]["state"] == "active"
    assert cells[1]["current_ps"] == pytest.approx(3.2)
    assert cells[1]["target_ps"] == pytest.approx(10.0)
    run_status_command(
        SimpleNamespace(project=str(preparation.output_dir), json=False, jobs=False)
    )
    output_text = capsys.readouterr().out
    assert "300 K ○ Not started" in output_text
    assert "3.2/10 ps" in output_text
    run_status_command(
        SimpleNamespace(project=str(preparation.output_dir), json=True, jobs=False)
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"] == "neptrain.workflow-status.v1"
    assert payload["sampling_routes"][0]["temperatures"][1][
        "current_ps"
    ] == pytest.approx(3.2)


def test_status_precision_table_shows_generation_deltas(capsys):
    generations = []
    for generation, force in ((1, 0.2), (2, 0.16)):
        generations.append(
            {
                "generation": generation,
                "state": "accepted",
                "quality": {
                    "accepted": True,
                    "validation_rmse": {
                        "energy_rmse": 0.02,
                        "force_rmse": force,
                        "virial_rmse": 0.04,
                        "mforce_rmse": 0.15,
                    },
                },
            }
        )
    status = SimpleNamespace(
        precision_basis="validation",
        generations=tuple(generations),
        generation=2,
        stage=None,
    )

    _print_precision(status)

    output = capsys.readouterr().out
    assert "Optional test RMSE (diagnostic only):" in output
    assert "Force" in output and "meV/Å" in output
    assert "Magnetic force" in output and "meV/μB" in output
    assert "160 ↓20%" in output


def test_status_shows_pretraining_acquisition_error_for_convergence(capsys):
    status = SimpleNamespace(
        precision_basis="acquisition",
        generations=(
            {
                "generation": 3,
                "state": "accepted",
                "quality": {
                    "acquisition_accepted": True,
                    "acquisition_rmse": {
                        "energy_rmse": 0.0025,
                        "force_rmse": 0.08,
                        "virial_rmse": 0.025,
                        "mforce_rmse": None,
                    },
                },
            },
        ),
        generation=3,
        stage=None,
    )

    _print_precision(status)

    output = capsys.readouterr().out
    assert "Prediction RMSE on new structures (before training on them):" in output
    assert "2.5" in output
    assert "80" in output
    assert "25" in output
    assert "Met" in output


def test_status_does_not_present_training_error_as_validation(capsys):
    status = SimpleNamespace(
        precision_basis=None,
        generations=(),
        generation=1,
        stage="train",
    )

    _print_precision(status)

    assert (
        "New structure evaluation: No predictions available yet"
        in capsys.readouterr().out
    )


def test_jobs_are_compacted_by_generation_stage_and_attempt(capsys):
    jobs = [
        {
            "generation": 3,
            "stage": "explore",
            "attempt": "attempt-1",
            "job_id": str(1000 + index),
            "state": "COMPLETED" if index < 12 else "RUNNING",
            "script": "cpu/explore",
        }
        for index in range(20)
    ]
    jobs.extend(
        {
            "generation": 3,
            "stage": "label",
            "attempt": "attempt-1",
            "job_id": str(2000 + index),
            "state": "COMPLETED" if index < 80 else "PENDING",
            "script": "dft/label",
        }
        for index in range(100)
    )

    _print_job_batches(jobs)

    output = capsys.readouterr().out
    assert "G3 Sampling attempt-1: Jobs: 20 | Complete 12 | Running 8" in output
    assert "Job IDs: 1000–1019" in output
    assert "G3 Labeling attempt-1: Jobs: 100 | Complete 80 | Waiting 20" in output
    assert len(output.splitlines()) == 4


def test_generation_status_reports_activation_result_not_retrain_candidate():
    summary = _generation_science(
        {
            "generation": 1,
            "max_selected": 1,
            "selection_novelty_threshold": 0.0,
            "completion_coverage_threshold": 0.0,
        },
        {
            "complete": True,
            "accepted": True,
            "stages": {
                "retrain": {
                    "metrics": {
                        "training_count": 97,
                        "model_updated": True,
                    }
                },
                "evaluate": {
                    "metrics": {
                        "accepted": True,
                        "active_model_sha256": "parent-model",
                        "model_updated": False,
                    }
                },
            },
        },
    )

    assert summary["training"]["after_count"] == 97
    assert summary["training"]["active_model_sha256"] == "parent-model"
    assert summary["training"]["model_updated"] is False


def test_generation_status_does_not_relabel_legacy_metrics_as_per_atom():
    plan = {
        "generation": 1,
        "max_selected": 1,
        "selection_novelty_threshold": 0.0,
        "completion_coverage_threshold": 0.0,
    }
    legacy = _generation_science(
        plan,
        {
            "stages": {
                "diagnose": {
                    "metrics": {
                        "current_model_energy_rmse": 0.1,
                        "current_model_force_rmse": 0.2,
                        "current_model_virial_rmse": 3.0,
                    }
                }
            }
        },
    )
    current = _generation_science(
        plan,
        {
            "stages": {
                "diagnose": {
                    "metrics": {
                        "prediction_metric_basis": "per_atom_v1",
                        "current_model_energy_rmse": 0.004,
                        "current_model_force_rmse": 0.08,
                        "current_model_virial_rmse": 0.02,
                    }
                }
            }
        },
    )

    assert legacy["quality"]["acquisition_rmse"] == {
        "energy_rmse": None,
        "force_rmse": None,
        "virial_rmse": None,
        "mforce_rmse": None,
    }
    assert current["quality"]["acquisition_rmse"]["energy_rmse"] == 0.004


def test_generation_status_normalizes_v2_and_v3_stage_names_identically():
    plan = {
        "generation": 1,
        "max_selected": 10,
        "selection_novelty_threshold": 0.0,
        "completion_coverage_threshold": 0.0,
    }
    role_metrics = {
        "validation": {
            "prediction_metric_basis": "per_atom_v1",
            "force_rmse": 0.08,
            "accepted": True,
            "active_model_sha256": "model",
        },
        "evaluation": {
            "prediction_metric_basis": "per_atom_v1",
            "current_model_force_rmse": 0.12,
            "current_model_force_r2": 0.97,
        },
        "update": {
            "training_count": 120,
            "added_count": 20,
            "generation_disposition": "continue",
        },
    }

    def record(sequence, validation, evaluation, update):
        return {
            "kind": "acquisition",
            "stage_sequence": list(sequence),
            "stages": {
                validation: {"metrics": role_metrics["validation"]},
                evaluation: {"metrics": role_metrics["evaluation"]},
                update: {"metrics": role_metrics["update"]},
            },
        }

    v2 = _generation_science(
        plan,
        record(
            (
                "train",
                "evaluate",
                "explore",
                "select",
                "label",
                "diagnose",
                "merge",
            ),
            "evaluate",
            "diagnose",
            "merge",
        ),
    )
    v3 = _generation_science(
        plan,
        record(
            (
                "train",
                "validate",
                "explore",
                "select",
                "label",
                "evaluate",
                "update",
            ),
            "validate",
            "evaluate",
            "update",
        ),
    )

    assert v3["quality"] == v2["quality"]
    assert v3["training"] == v2["training"]


def test_completed_workflow_extends_plans(tmp_path: Path):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    original = [path.read_bytes() for path in preparation.plans]
    generations = {}
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    for path in preparation.plans:
        plan = json.loads(path.read_text())
        generation = int(plan["generation"])
        artifacts = {}
        for name in ("activated_model", "training_set", "signals"):
            artifact = (
                workspace.generation_dir(generation) / "fixture" / f"{name}.dat"
            )
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text(
                f"generation {generation} {name}\n",
                encoding="utf-8",
            )
            artifacts[name] = {
                "path": str(artifact),
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        record = {
            "plan_sha256": _hash(plan),
            "stages": {
                "train": {},
                "explore": {},
                "select": {},
                "label": {},
                "diagnose": {},
                "merge": {"artifacts": {"training_set": artifacts["training_set"]}},
                "retrain": {},
                "evaluate": {
                    "artifacts": {
                        "signals": artifacts["signals"],
                        "activated_model": artifacts["activated_model"],
                    },
                    "metrics": {"accepted": True},
                },
            },
            "complete": True,
            "accepted": True,
        }
        record["publication"] = workspace.prepare_generation_publication(
            generation,
            record,
        )
        workspace.activate_generation(generation, record)
        generations[str(generation)] = record
    workspace.ledger.write_text(
        json.dumps({"version": 1, "workflow_id": preparation.workflow_id, "generations": generations}),
        encoding="utf-8",
    )

    extended = extend_workflow(preparation.output_dir, 5)

    assert len(extended.plans) == 5
    assert [path.read_bytes() for path in extended.plans[:3]] == original
    manifest = json.loads(extended.manifest.read_text())
    assert manifest["extensions"][-1]["to_generations"] == 5
    assert "script_start_index" not in manifest["extensions"][-1]


def test_extension_accepts_an_incomplete_valid_prefix(tmp_path: Path):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    original = [path.read_bytes() for path in preparation.plans]

    extended = extend_workflow(preparation, 4)

    assert len(extended.plans) == 4
    assert [path.read_bytes() for path in extended.plans[:3]] == original


def test_workflow_rejects_prepared_input_drift(tmp_path: Path):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    preparation.config_file.write_text("changed: true\n", encoding="utf-8")
    with pytest.raises(WorkflowError, match="Invalid edited project configuration"):
        workflow_status(preparation.output_dir)


def test_prepare_rejects_invalid_training_labels_before_any_task_exists(tmp_path):
    config, initial = _inputs(tmp_path)
    initial.write_text("not extxyz\n", encoding="utf-8")

    with pytest.raises(WorkflowError, match="initial training dataset is invalid"):
        prepare_workflow(config, initial, tmp_path / "workflow")
    assert not (tmp_path / "workflow").exists()


def test_prepare_rejects_sampling_spin_mode_mismatch(tmp_path):
    config, initial = _inputs(tmp_path)
    spin_frame = Atoms(
        "Fe",
        positions=[[0.0, 0.0, 0.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    spin_frame.set_array("spin", np.asarray([[1.0, 0.0, 0.0]]))
    ase_write(tmp_path / "structure.xyz", spin_frame, format="extxyz")

    with pytest.raises(WorkflowError, match="must all be ordinary.*md.spin"):
        prepare_workflow(config, initial, tmp_path / "workflow")


def test_status_reports_corrupt_controller_metadata_without_traceback(
    tmp_path: Path,
):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    workspace.controller_file.write_text(
        '{"state": "idle", "history": "not-a-list"}',
        encoding="utf-8",
    )

    with pytest.raises(WorkflowError, match="controller state is malformed"):
        workflow_status(preparation.output_dir)

    workspace.controller_file.write_text("{", encoding="utf-8")
    with pytest.raises(WorkflowError, match="cannot read controller state JSON"):
        workflow_status(preparation.output_dir)


def test_run_starts_existing_prepared_workflow_directory(
    tmp_path: Path, monkeypatch, capsys
):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    expected = WorkflowResume(
        preparation.workflow_id,
        "start",
        preparation.manifest,
        controller_pid=123,
    )

    def fake_start(path, *, foreground=False, poll_interval=None):
        assert Path(path) == preparation.output_dir
        assert foreground is False
        assert poll_interval is None
        return expected

    monkeypatch.setattr("NepTrain.core.workflow.start_workflow", fake_start)
    run_project_command(
        SimpleNamespace(json=True,
            project=str(preparation.output_dir),
            initial_training=None,
            output=None,
            workflow_id=None,
            prepare_only=False,
            foreground=False,
            poll_interval=None,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"] == "neptrain.workflow-control.v1"
    assert payload["action"] == "start"
    assert payload["project"] == str(preparation.output_dir)
    assert payload["controller_pid"] == 123
    assert payload["manifest"] == str(preparation.manifest)


def test_run_directory_rejects_project_creation_options(tmp_path: Path):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")

    with pytest.raises(WorkflowError, match="--prepare-only"):
        run_project_command(
            SimpleNamespace(
                project=str(preparation.output_dir),
                initial_training=None,
                output=None,
                workflow_id=None,
                prepare_only=True,
                foreground=False,
                poll_interval=None,
            )
        )


@pytest.mark.parametrize("foreground", [False, True])
def test_resume_command_uses_existing_workflow_interface(tmp_path: Path, monkeypatch, capsys, foreground):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    expected = WorkflowResume(
        preparation.workflow_id,
        "resume",
        preparation.manifest,
        controller_pid=None if foreground else 123,
        controller_exit_code=2 if foreground else None,
    )

    def fake_resume(path, *, release_scenarios, foreground, poll_interval):
        assert Path(path) == preparation.output_dir
        assert release_scenarios == ("hot",)
        assert foreground == (expected.controller_exit_code is not None) and poll_interval == 0.5
        return expected

    monkeypatch.setattr("NepTrain.core.workflow.resume_workflow", fake_resume)
    code = run_resume_command(SimpleNamespace(json=True, project=str(preparation.output_dir),
                              foreground=foreground, poll_interval=0.5, release_scenario=["hot"]))

    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"] == "neptrain.workflow-control.v1"
    assert payload["action"] == "resume"
    assert payload["project"] == str(preparation.output_dir)
    assert code == (2 if foreground else 0)
    assert payload.get("controller_pid") == expected.controller_pid
    assert payload.get("controller_exit_code") == expected.controller_exit_code
    assert "job_ids" not in payload


@pytest.mark.parametrize("foreground,exit_code", [(False, None), (True, 2)])
def test_restart_command_exposes_explicit_stage_and_task_scope(
    tmp_path: Path, monkeypatch, capsys, foreground, exit_code
):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    expected = WorkflowRestart(
        workflow_id=preparation.workflow_id,
        action="restart" if foreground else "restart_preview",
        manifest=preparation.manifest,
        generation=3,
        from_stage="label",
        task_scope="failed",
        reused_stages=("train", "evaluate", "explore", "select"),
        restarted_stages=("label", "diagnose", "merge"),
        preserved_tasks=70,
        retried_tasks=30,
        controller_exit_code=exit_code,
    )

    def fake_restart(path, **options):
        assert Path(path) == preparation.output_dir
        assert options == {
            "generation": 3,
            "from_stage": "label",
            "task_scope": "failed",
            "dry_run": not foreground,
            "force": True,
            "foreground": foreground,
            "poll_interval": None,
        }
        return expected

    monkeypatch.setattr("NepTrain.core.workflow.restart_workflow", fake_restart)
    code = run_restart_command(
        SimpleNamespace(json=True,
            project=str(preparation.output_dir),
            generation=3,
            from_stage="label",
            tasks="failed",
            dry_run=not foreground,
            force=True,
            foreground=foreground,
            poll_interval=None,
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"] == "neptrain.workflow-restart.v1"
    assert code == (exit_code or 0)
    assert payload.get("controller_exit_code") == exit_code
    assert payload["action"] == expected.action
    assert payload["project"] == str(preparation.output_dir)
    assert payload["reused_stages"] == [
        "train",
        "evaluate",
        "explore",
        "select",
    ]
    assert payload["preserved_tasks"] == 70
    assert payload["retried_tasks"] == 30
    assert "controller_pid" not in payload


@pytest.mark.parametrize("force", [False, True])
def test_restart_dry_run_does_not_change_ledger_or_controller_state(tmp_path: Path, force):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    plan = GenerationPlan(**json.loads(preparation.plans[0].read_text()))
    sequence = [
        "train",
        "evaluate",
        "explore",
        "select",
        "label",
        "diagnose",
        "merge",
    ]
    ledger = {
        "version": 1,
        "workflow_id": preparation.workflow_id,
        "generations": {
            "1": {
                "plan_sha256": plan.sha256,
                "kind": "acquisition",
                "stage_sequence": sequence,
                "stages": {
                    stage: {"artifacts": {}, "metrics": {}}
                    for stage in sequence[:4]
                },
            }
        },
    }
    workspace.ledger.write_text(json.dumps(ledger), encoding="utf-8")
    workspace.controller_file.write_text(
        json.dumps(
            {
                "protocol": "neptrain.controller.v1",
                "workflow_id": preparation.workflow_id,
                "state": "stalled",
                "history": [],
                "current": None,
            }
        ),
        encoding="utf-8",
    )
    ledger_before = workspace.ledger.read_bytes()
    controller_before = workspace.controller_file.read_bytes()

    result = restart_workflow(
        preparation.output_dir,
        generation=1,
        from_stage="label",
        dry_run=True,
        force=force,
    )

    assert result.action == "restart_preview"
    assert result.reused_stages == tuple(sequence[:4])
    assert result.restarted_stages == tuple(sequence[4:])
    assert workspace.ledger.read_bytes() == ledger_before
    assert workspace.controller_file.read_bytes() == controller_before


def test_resume_completed_workflow_is_an_idempotent_noop(
    tmp_path: Path, monkeypatch
):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    monkeypatch.setattr(
        "NepTrain.core.workflow.workflow_status",
        lambda _path, **_: SimpleNamespace(state="complete"),
    )

    result = resume_workflow(preparation.output_dir)

    assert result.action == "complete"
    assert result.controller_pid is None


def test_resume_prepared_workflow_requires_run(
    tmp_path: Path, monkeypatch
):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    with pytest.raises(WorkflowError, match="has not been started.*workflow run"):
        resume_workflow(preparation.output_dir)


def test_run_rejects_a_recovery_state_and_points_to_resume(
    tmp_path: Path, monkeypatch
):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    monkeypatch.setattr(
        "NepTrain.core.workflow.workflow_status",
        lambda _path, **_: SimpleNamespace(state="failed"),
    )

    with pytest.raises(
        WorkflowError,
        match=r"run only starts a prepared workflow.*workflow resume",
    ):
        start_workflow(preparation.output_dir)


def test_coverage_exhausted_status_is_not_reported_as_prepared(tmp_path):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    workspace.controller_file.write_text(
        json.dumps(
            {
                "protocol": "neptrain.controller.v1",
                "workflow_id": preparation.workflow_id,
                "state": "coverage_exhausted",
                "reason": "no sampling tasks remain; convergence is not established",
                "current": None,
                "history": [],
            }
        )
    )
    status = workflow_status(preparation.output_dir)
    assert status.state == "coverage_exhausted"
    assert "convergence is not established" in status.reason
    assert "workflow.convergence" in status.next_action


def test_status_explains_sampling_decision_and_optional_test(tmp_path, capsys):
    from dataclasses import replace
    from NepTrain.cli.output import print_workflow_status

    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    status = workflow_status(preparation.output_dir)
    science = _generation_science(
        {"generation": 1, "max_selected": 10},
        {
            "kind": "acquisition",
            "stage_sequence": [
                "train",
                "validate",
                "explore",
                "select",
                "label",
                "evaluate",
                "update",
            ],
            "complete": True,
            "accepted": True,
            "stages": {
                "evaluate": {
                    "metrics": {
                        "prediction_metric_basis": "per_atom_v1",
                        "current_model_force_rmse": 0.08,
                    }
                },
                "validate": {
                    "metrics": {
                        "prediction_metric_basis": "per_atom_v1",
                        "force_rmse": 0.5,
                        "validation_warnings": [
                            "Optional test: 231 overlapping structures"
                        ],
                    }
                },
                "update": {
                    "metrics": {
                        "generation_disposition": "continue",
                        "convergence_reasons": [
                            "Consecutive passing generations: 1/2. More sampling is needed."
                        ],
                    }
                },
            },
        },
    )
    print_workflow_status(replace(status, generations=(science,)), show_jobs=False)
    output = capsys.readouterr().out
    assert "Prediction RMSE on new structures (before training on them)" in output
    assert "Optional test (diagnostic only" not in output
    assert "231 overlapping structures" in output
    assert "Not yet established" in output
    assert "Consecutive passing generations: 1/2" in output


@pytest.mark.parametrize(
    "state,expected",
    [
        ("accepted", "Complete"),
        ("in_progress", "Training: Running"),
        ("rejected", "Not met"),
    ],
)
def test_finalization_precision_has_no_waiting_acquisition_row(capsys, state, expected):
    generation = {
        "generation": 5,
        "kind": "finalization",
        "state": state,
        "quality": {
            "acquisition_rmse": dict.fromkeys(
                ("energy_rmse", "force_rmse", "virial_rmse", "mforce_rmse")
            )
        },
    }
    _print_precision(
        SimpleNamespace(
            precision_basis="acquisition",
            generations=(generation,),
            generation=5,
            stage="train",
        )
    )
    text = capsys.readouterr().out
    assert f"G5 Final training: {expected} (no sampling)" in text
    assert "Waiting" not in text
    assert "acceptance" not in text


@pytest.mark.parametrize(
    "contents", [None, "", " \n\t", "not extxyz\n", "1\n\nFe 0\n", "1\n\nFe 0 0 0\n"]
)
def test_preparation_skips_unavailable_optional_datasets(tmp_path, caplog, contents):
    from NepTrain.core.config import load_config, save_config

    source, initial = _inputs(tmp_path)
    config, _ = load_config(source)
    optional = tmp_path / "optional.xyz"
    if contents is not None:
        optional.write_text(contents)
    config["training"]["test_path"] = str(optional)
    config["evaluation"]["validation_path"] = str(optional)
    save_config(config, source)
    from NepTrain.core.project_checks import check_project_inputs

    checks = check_project_inputs(config, source.parent)
    optional_checks = [
        (level, detail)
        for level, detail in checks
        if "training.test_path" in detail or "evaluation.validation_path" in detail
    ]
    assert len(optional_checks) == 2
    assert all(
        level == "WARN" and "skipped" in detail for level, detail in optional_checks
    )
    assert not any(level == "FAIL" for level, _ in checks)
    prepared = prepare_workflow(source, initial, tmp_path / "workflow")
    portable, _ = load_config(prepared.config_file)
    assert "test_path" not in portable["training"]
    assert "validation_path" not in portable["evaluation"]
    manifest = json.loads(prepared.manifest.read_text())
    assert not {"training_test", "evaluation_validation"} & {
        record["role"] for record in manifest["dependencies"]
    }
    assert "Training test dataset skipped" in caplog.text
    assert "Optional evaluation dataset skipped" in caplog.text


def test_prepare_and_extend_print_human_actions_and_total_budget(tmp_path, capsys):
    from NepTrain.cli.cli import run_extend_command
    source, initial = _inputs(tmp_path)
    output = tmp_path / "new user workflow"
    run_project_command(SimpleNamespace(
        project=str(source), initial_training=str(initial), output=str(output),
        workflow_id=None, prepare_only=True, foreground=False, poll_interval=None,
        json=False,
    ))
    text = capsys.readouterr().out
    assert "Prepared; not started" in text and "Next: neptrain workflow run" in text
    assert not text.startswith("{")
    run_extend_command(SimpleNamespace(project=str(output), generations=5, json=False))
    text = capsys.readouterr().out
    assert "3 → 5 (+2)" in text
    assert "Next: neptrain workflow run" in text
    assert workflow_status(output).convergence_configured is False


def test_prepare_without_workflow_settings_and_report_authoritative_extension(tmp_path, monkeypatch, capsys):
    from NepTrain.cli.cli import main
    from NepTrain.core.config import load_config, save_config

    source, _ = _inputs(tmp_path)
    config, _ = load_config(source)
    del config["workflow"]
    save_config(config, source)
    output = tmp_path / "run"

    def run(*args):
        monkeypatch.setattr("sys.argv", ["neptrain", "workflow", *map(str, args), "--json"])
        assert main() in (None, 0)
        return json.loads(capsys.readouterr().out)

    result = run("run", source, "--output", output, "--prepare-only")
    assert not result["initial_sampling"]["convergence_enabled"]
    result = run("extend", output, 3)
    assert (result["previous_model_generations"], result["added_generations"]) == (1, 2)
    config, _ = load_config(output / "project.yaml")
    config["workflow"]["max_model_generations"] = 5
    config["execution"]["poll_interval"] = 10
    save_config(config, output / "project.yaml")
    result = run("extend", output, 5)
    assert (result["previous_model_generations"], result["total_model_generations"], result["added_generations"]) == (3, 5, 2)
    changes = {c["field"]: (c["before"], c["after"]) for c in result["config_changes"]}
    assert changes == {"execution.poll_interval": (0.2, 10), "workflow.max_model_generations": (3, 5)}


@pytest.mark.parametrize("configured_file_exists", [True, False])
@pytest.mark.parametrize("explicit_output", [True, False])
def test_explicit_initial_training_takes_priority(
    tmp_path, capsys, configured_file_exists, explicit_output
):
    from ase.io import read

    source, initial = _inputs(tmp_path)
    alternative = tmp_path / "chosen training.xyz"
    alternative.write_bytes(initial.read_bytes() * 2)
    if not configured_file_exists:
        initial.unlink()
    output = tmp_path / ("chosen output" if explicit_output else "controller-smoke")
    run_project_command(
        SimpleNamespace(
            project=str(source),
            initial_training=str(alternative),
            output=str(output) if explicit_output else None,
            workflow_id=None,
            prepare_only=True,
            foreground=False,
            poll_interval=None,
            json=False,
        )
    )
    prepared = output / "inputs" / "initial-train.xyz"
    assert prepared.read_bytes() == alternative.read_bytes()
    assert len(read(prepared, index=":")) == 2
    assert "Prepared; not started" in capsys.readouterr().out


@pytest.mark.parametrize("state", ["failed", "rejected", "stalled", "damaged"])
def test_problem_status_shows_current_generation_and_recovery(tmp_path, capsys, state):
    from dataclasses import replace
    from NepTrain.cli.output import print_workflow_status

    source, initial = _inputs(tmp_path)
    prepared = prepare_workflow(source, initial, tmp_path / "workflow")
    status = workflow_status(prepared.output_dir)
    assert len(status.generations) == 3
    print_workflow_status(
        replace(
            status,
            state=state,
            generation=1,
            stage="train",
            reason="training command exited 1",
            next_action="neptrain workflow resume workflow",
        )
    )
    text = capsys.readouterr().out
    assert "training command exited 1" in text
    assert f"Generation files: {prepared.output_dir / 'generations/0001'}" in text
    assert (
        "Generation files: " + str(prepared.output_dir / "generations/0003") not in text
    )
    assert "Next: neptrain workflow resume workflow" in text


def test_sampling_view_does_not_infer_success_from_attempt_or_scheduler(tmp_path):
    from NepTrain.core.workflow import _sampling_progress
    from NepTrain.cli.output import _sampling_cell

    config = {
        "sampling": {
            "routes": [{"id": "r", "conditions": {"temperature_path": [300, 600]}}]
        }
    }
    historical = (
        {
            "scenarios": {
                "attempted_temperatures_by_route": {"r": [300]},
                "routes": [
                    {
                        "route_id": "r",
                        "attempts": [
                            {"attempt_id": "a", "temperature": 300, "steps": 10000}
                        ],
                        "completed": {"a": False},
                    }
                ],
            }
        },
    )
    result = _sampling_progress(config, {}, historical, base_dir=tmp_path)
    assert result[0]["temperatures"][0]["state"] == "failed"
    assert result[0]["temperatures"][1]["state"] == "pending"
    legacy = ({"scenarios": {"attempted_temperatures_by_route": {"r": [300]}}},)
    assert (
        _sampling_progress(config, {}, legacy, base_dir=tmp_path)[0]["temperatures"][0][
            "state"
        ]
        == "attempted"
    )
    task = {
        "route_id": "r",
        "temperature": 300,
        "steps": 10000,
        "collected_bundle": "bundle",
    }
    live = _sampling_progress(
        config,
        {"current": {"stage": "explore", "tasks": [task]}},
        (),
        base_dir=tmp_path,
    )[0]["temperatures"][0]
    assert live["state"] == "collected" and live["current_ps"] is None
    assert "trajectory checks pending" in _sampling_cell(live)


def test_sampling_view_shows_range_and_partial_readability(tmp_path):
    from NepTrain.core.workflow import _sampling_progress
    from NepTrain.cli.output import _sampling_cell

    tasks = []
    for index, step in enumerate((1000, 9000, None)):
        bundle = tmp_path / str(index)
        if step is not None:
            _write(bundle / "output/log.lammps", f"Step Temp\n{step} 300\n")
        tasks.append(
            {
                "route_id": "r",
                "temperature": 300,
                "steps": 10000,
                "bundle": str(bundle),
                "handle": {"execution_id": str(index)},
                "observed_state": "RUNNING" if step else "PENDING",
            }
        )
    config = {
        "sampling": {"routes": [{"id": "r", "conditions": {"temperature_path": [300]}}]}
    }
    result = _sampling_progress(
        config, {"current": {"stage": "explore", "tasks": tasks}}, (), base_dir=tmp_path
    )
    cell = result[0]["temperatures"][0]
    assert cell["current_ps"] == 1 and cell["current_ps_max"] == 9
    assert cell["waiting"] == 1 and cell["readable"] == 2
    assert "1–9/10 ps (2/3 readable)" in _sampling_cell(cell)


@pytest.mark.parametrize(
    "state,label", [("failed", "Evaluation: Failed"), ("paused", "Evaluation: Paused")]
)
def test_precision_respects_workflow_state_and_has_no_cross_dataset_deltas(
    capsys, state, label
):
    from copy import deepcopy

    generation = {
        "generation": 1,
        "state": "accepted",
        "quality": {
            "acquisition_rmse": {"force_rmse": 0.2, "mforce_rmse": None},
            "acquisition_count": 20,
        },
    }
    generations = []
    for index in range(1, 6):
        item = deepcopy(generation)
        item["generation"] = index
        item["quality"]["acquisition_rmse"]["force_rmse"] /= index
        generations.append(item)
    generations[-1]["state"] = "in_progress"
    _print_precision(
        SimpleNamespace(
            precision_basis="acquisition",
            generations=generations,
            generation=5,
            stage="evaluate",
            state=state,
        )
    )
    text = capsys.readouterr().out
    assert label in text
    assert "G1" not in text and "G2" not in text and "G3" in text
    assert "↓" not in text and "Magnetic force" not in text


@pytest.mark.parametrize("test_mforce", [None, 0.0, 0.15])
def test_status_details_and_convergence_show_thresholds_and_worst_group(
    tmp_path, capsys, test_mforce
):
    from dataclasses import replace
    from NepTrain.cli.output import print_workflow_status

    config, initial = _inputs(tmp_path)
    status = workflow_status(
        prepare_workflow(config, initial, tmp_path / "workflow").output_dir
    )
    record = {
        "kind": "acquisition",
        "stage_sequence": ["train", "explore", "select", "label", "evaluate", "update"],
        "complete": True,
        "accepted": True,
        "stages": {
            "train": {
                "metrics": {
                    "training_count": 100,
                    "prediction_metric_basis": "per_atom_v1",
                    "force_rmse": 0.15,
                    "mforce_rmse": test_mforce,
                }
            },
            "evaluate": {
                "metrics": {
                    "prediction_metric_basis": "per_atom_v1",
                    "evaluated_count": 20,
                    "current_model_force_rmse": 0.08,
                    "current_model_force_r2": 0.96,
                    "element_force_r2": {"Ta": 0.87, "C": 0.97},
                    "condition_force_r2": {"R=r|T=1500|P=0": 0.88},
                }
            },
            "update": {
                "metrics": {
                    "training_count": 120,
                    "added_count": 20,
                    "generation_disposition": "continue",
                    "acquisition_convergence_streak": 0,
                    "acquisition_convergence_required": 2,
                }
            },
        },
    }
    science = _generation_science({"generation": 1, "max_selected": 20}, record)
    status = replace(
        status,
        generations=(science,),
        convergence_policy={
            "acquisition_max_rmse": {"force_rmse": 0.1},
            "acquisition_min_r2": {"force_r2": 0.95},
            "group_min_force_r2": 0.9,
            "min_selected": 10,
            "consecutive_generations": 2,
        },
    )
    print_workflow_status(status, show_jobs=False)
    normal = capsys.readouterr().out
    assert "≤100 meV/Å" in normal and "Worst element Ta" in normal and "0.87" in normal
    assert "R=r|T=1500|P=0" in normal and "Consecutive passing generations" in normal
    assert "Training set: 100 → 120 (+20)" in normal
    assert "Optional test (diagnostic only" not in normal
    print_workflow_status(status, show_jobs=False, details=True)
    detail = capsys.readouterr().out
    assert "Optional test (diagnostic only" in detail
    assert "Force RMSE=150 meV/Å" in detail
    assert "Magnetic force" not in normal and "μB" not in normal
    if test_mforce is None:
        assert "Magnetic force" not in detail and "μB" not in detail
    else:
        assert f"Magnetic force RMSE={test_mforce * 1000:g} meV/μB" in detail


def test_status_publishes_only_committed_report_and_sampling_evidence(tmp_path):
    from NepTrain.core.workflow import _scientific_progress

    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    manifest = json.loads(preparation.manifest.read_text())
    root = preparation.output_dir / "generations/0001/select"
    chart = _write(root / "selection-pca.png")
    report = _write(
        root / "selection-pca-report.json",
        json.dumps({"status": "ready", "chart": chart.name}),
    )
    plan = _write(
        root / "scenario-plan.json",
        json.dumps({"routes": [{"route_id": "r", "attempts": [], "completed": {}}]}),
    )
    production = {
        "minimum_coverage": 1.0,
        "minimum_successful_replicas": 3,
        "by_temperature": {"300": {"verified": 0, "total": 1, "coverage": 0.0}},
    }
    maturity = _write(
        root / "scenario-maturity.json",
        json.dumps({"routes": {"r": {"production_status": production}}}),
    )

    def artifact(path):
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    record = {
        "stages": {
            "select": {
                "artifacts": {
                    "selection_pca_report": artifact(report),
                    "scenario_plan": artifact(plan),
                    "scenario_maturity": artifact(maturity),
                }
            }
        }
    }
    summary = _scientific_progress(
        preparation, manifest, ledger={"generations": {"1": record}}
    )[0]
    assert summary["reports"][0]["chart"] == str(chart)
    assert summary["scenarios"]["routes"][0]["route_id"] == "r"
    assert summary["quality"]["production_status_by_route"] == {"r": production}
    maturity.write_text('{"routes": {}}')
    assert not _scientific_progress(
        preparation, manifest, ledger={"generations": {"1": record}}
    )[0]["quality"]["production_status_by_route"]
    report.write_text('{"status":"ready","chart":"fake.png"}')
    assert (
        _scientific_progress(
            preparation, manifest, ledger={"generations": {"1": record}}
        )[0]["reports"]
        == []
    )


@pytest.mark.parametrize("minimum,complete", [(1.0, 1), (0.5, 2)])
def test_convergence_summary_counts_route_temperature_requirements(minimum, complete):
    from NepTrain.core.workflow import _convergence_summary_lines

    # Same temperature in different routes is a different requirement. A partially
    # covered temperature counts only when its own coverage threshold is reached.
    routes = {
        "a": {"minimum_coverage": minimum, "by_temperature": {
            "100": {"verified": 1, "total": 2, "coverage": 0.5},
            "900": {"verified": 0, "total": 2, "coverage": 0.0},
        }},
        "b": {"minimum_coverage": 1.0, "by_temperature": {
            "100": {"verified": 1, "total": 1, "coverage": 1.0},
        }},
    }
    lines = _convergence_summary_lines({"production_status_by_route": routes})
    assert lines == [f"Production validation (historical): {complete}/3 route-temperature points complete"]
    assert _convergence_summary_lines({}) == []


def test_convergence_summary_keeps_failures_visible_and_reports_passing_streak():
    from NepTrain.core.workflow import _convergence_summary_lines

    reasons = [
        "New-label RMSE exceeds a configured limit or is unavailable.",
        "New-label R² is below a configured minimum or is unavailable.",
        "The outlier fraction exceeds the configured limit or is unavailable.",
    ]
    lines = _convergence_summary_lines({"convergence_reasons": reasons})
    assert "RMSE" in lines[0] and "R²" in lines[1]
    assert lines[2] == "Convergence: Additional checks needing attention: 1"
    lines = _convergence_summary_lines({
        "acquisition_evidence_count": 12, "acquisition_min_selected": 10,
        "acquisition_accepted": True,
        "acquisition_convergence_streak": 1, "acquisition_convergence_required": 2,
        "convergence_reasons": [
            "Accuracy criteria met this round; consecutive passing generations: 1/2. More sampling is needed."
        ],
    })
    assert lines == [
        "Accuracy evidence: 12/10 required new labels",
        "Accuracy: Passed this round; consecutive passing generations 1/2",
    ]


def test_convergence_summary_explains_zero_label_saturation():
    from NepTrain.core.workflow import _convergence_summary_lines

    lines = _convergence_summary_lines({
        "acquisition_evidence_count": 0,
        "acquisition_min_selected": 10,
        "acquisition_accepted": None,
        "acquisition_convergence_streak": 1,
        "acquisition_convergence_required": 2,
        "acquisition_convergence_basis": "no_new_labels_after_passing_accuracy",
        "convergence_reasons": [
            "No new labels after stable sampling and full production coverage; "
            "the previous generation passed the configured accuracy checks. "
            "No current-generation accuracy measurement was made."
        ],
    })
    assert lines == [
        "Accuracy evidence: 0 new labels this round; no new accuracy measurement",
        "Accuracy: No new labels this round; previous passing evidence and "
        "stable production coverage closed sampling",
    ]


def test_status_does_not_show_unmeasured_zero_label_checks_as_failures(capsys):
    from NepTrain.cli.output import _print_acceptance

    status = SimpleNamespace(
        convergence_policy={"min_selected": 10, "consecutive_generations": 2},
        generations=[{"generation": 2, "quality": {
            "acquisition_count": 0,
            "acquisition_convergence_basis": "no_new_labels_after_passing_accuracy",
        }}],
    )
    _print_acceptance(status)
    output = capsys.readouterr().out
    assert "No new accuracy measurement" in output
    assert "Not met" not in output


def test_status_does_not_compare_old_accuracy_to_revised_criteria(capsys):
    from NepTrain.cli.output import _print_acceptance

    status = SimpleNamespace(
        convergence_policy={"acquisition_max_rmse": {"force_rmse": 0.2}},
        convergence_revision=1,
        pending_config_changes=(),
        generations=[{"generation": 18, "quality": {
            "acquisition_count": 12,
            "acquisition_policy_revision": 0,
        }}],
    )
    _print_acceptance(status)
    output = capsys.readouterr().out
    assert "earlier criteria" in output
    assert "200 meV/Å" not in output


def test_status_keeps_per_temperature_convergence_in_details(tmp_path, capsys):
    from dataclasses import replace
    from NepTrain.cli.output import print_workflow_status

    config, initial = _inputs(tmp_path)
    status = workflow_status(prepare_workflow(config, initial, tmp_path / "workflow").output_dir)
    reason = (
        "npt / 900 K: production coverage for the current model is 0%; required ≥100%. "
        "Successful replicas required per scenario: 3."
    )
    other_reasons = [
        "New-label RMSE exceeds a configured limit or is unavailable.",
        "New-label R² is below a configured minimum or is unavailable.",
        "The outlier fraction exceeds the configured limit or is unavailable.",
    ]
    science = _generation_science({"generation": 1, "max_selected": 10}, {
        "kind": "acquisition",
        "stage_sequence": ["train", "explore", "select", "label", "evaluate", "update"],
        "stages": {"update": {"metrics": {
            "acquisition_evidence_count": 3, "acquisition_min_selected": 10,
            "convergence_reasons": [reason, *other_reasons],
            "production_status_by_route": {"npt": {
                "minimum_coverage": 1.0, "minimum_successful_replicas": 3,
                "by_temperature": {
                    "100": {"verified": 1, "total": 1, "coverage": 1.0},
                    "900": {"verified": 0, "total": 1, "coverage": 0.0},
                },
            }},
        }}},
    })
    status = replace(status, generations=(science,))
    print_workflow_status(status, show_jobs=False)
    compact = capsys.readouterr().out
    assert "Accuracy evidence: 3/10 required new labels" in compact
    assert "1/2 temperature points complete" in compact
    assert reason not in compact and "--details" in compact
    assert other_reasons[-1] not in compact
    assert "Additional checks needing attention: 1" in compact
    print_workflow_status(status, show_jobs=False, details=True)
    detail = capsys.readouterr().out
    assert reason in detail
    assert all(detail.count(reason) == 1 for reason in other_reasons)
    assert "npt / 100 K: 1/1 scenarios verified" in detail
    assert "3 successful production replicas required per scenario" in detail


def test_training_status_reads_latest_complete_finite_loss_row(tmp_path):
    from NepTrain.core.workflow import _training_progress

    bundle = tmp_path / "task"
    _write(
        bundle / ".output-building-1/loss.out",
        "# header\n10 0.2 0.1\n20 0.1 0.05\n30 nan\n40\n",
    )
    progress = _training_progress(
        {"current": {"stage": "train", "bundle": str(bundle)}},
        {"training": {"backend": "torchnep"}},
    )
    assert progress["step"] == 20 and progress["loss"] == 0.1
    assert progress["updated_at"]


def test_live_gpumd_progress_uses_current_attempt_only(tmp_path):
    from NepTrain.core.workflow import _training_progress

    bundle = tmp_path / "task"
    output = bundle / ".output-building-1"
    _write(output / "loss.out", "100 0.01\n")
    previous = output / "gpumd-attempt-0002"
    _write(previous / "loss.out", "80 0.1\n")
    active = output / "gpumd-attempt-0003"
    active.mkdir()
    previous.touch()
    state = {"current": {"stage": "train", "bundle": str(bundle)}}
    config = {"training": {"backend": "gpumd"}}
    assert _training_progress(state, config) is None
    _write(active / "loss.out", "20 0.2\n")
    assert _training_progress(state, config)["step"] == 20


def test_status_shows_plot_paths_and_explains_missing_plot_without_json(
    capsys, tmp_path
):
    from NepTrain.cli.output import _print_reports

    root = tmp_path / "generations/0003"
    status = SimpleNamespace(
        generations=(
            {
                "generation": 3,
                "reports": [
                    {
                        "report": str(root / "select/selection-pca-report.json"),
                        "chart": str(root / "select/selection-pca.png"),
                        "status": "ready",
                    },
                    {
                        "report": str(root / "evaluate/acquisition-parity-report.json"),
                        "chart": None,
                        "status": "unavailable",
                        "reason": "no parity series contains finite pairs",
                    },
                    {
                        "report": str(root / "train/evaluation-parity-report.json"),
                        "chart": str(root / "train/evaluation-parity.png"),
                        "status": "ready",
                    },
                ],
            },
        )
    )
    _print_reports(status)
    text = capsys.readouterr().out
    assert str(root / "select/selection-pca.png") in text
    assert "No valid predictions for new labels" in text
    assert ".json" not in text and "evaluation-parity.png" not in text
    _print_reports(status, details=True)
    assert "evaluation-parity.png" in capsys.readouterr().out


def _edit_runtime_project(preparation, edits):
    from NepTrain.core.config import load_config, save_config

    config, _ = load_config(preparation.config_file)
    for path, value in edits.items():
        parts = path.split('.')
        parent = config
        for part in parts[:-1]:
            parent = parent.setdefault(part, {})
        parent[parts[-1]] = value
    save_config(config, preparation.config_file)


@pytest.mark.parametrize('field,value', [
    ('execution.targets.label.qos', 'rush-1o2gpu'),
    ('execution.targets.label.partition', '4V100'),
    ('execution.targets.label.time', '04:00:00'),
    ('execution.targets.label.gpus_per_node', 2),
    ('execution.targets.label.cpus_per_task', 8),
    ('execution.targets.label.memory_ladder', ['8G', '16G']),
    ('execution.targets.label.directives', ['--nodes=1', '--ntasks=2', '--mem=8G']),
    ('execution.targets.label.command', 'other-neptrain'),
    ('execution.targets.label.environment.TEST_SETTING', 'new'),
    ('execution.poll_interval', 5),
    ('labeling.max_concurrent', 100),
    ('labeling.structures_per_job', 2),
])
def test_operational_edits_are_previewed_and_applied_on_start(tmp_path, monkeypatch, field, value):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    before = prep.manifest.read_bytes()
    old_plans = [p.read_bytes() for p in prep.plans]
    _edit_runtime_project(prep, {field: value})
    status = workflow_status(prep.output_dir)
    assert status.state == 'prepared'
    assert [item['field'] for item in status.pending_config_changes] == [field]
    assert prep.manifest.read_bytes() == before  # status is read-only
    monkeypatch.setattr('NepTrain.core.controller.start_controller', lambda *_a, **_k: 123)
    result = start_workflow(prep.output_dir)
    assert result.config_changes[0]['field'] == field
    manifest = json.loads(prep.manifest.read_text())
    assert manifest['config']['sha256'] == hashlib.sha256(prep.config_file.read_bytes()).hexdigest()
    update = manifest['config_updates'][0]
    old = prep.output_dir / update['before']['snapshot']
    assert old.is_file()
    assert hashlib.sha256(old.read_bytes()).hexdigest() == update['before']['sha256']
    assert [p.read_bytes() for p in prep.plans] == old_plans
    assert not workflow_status(prep.output_dir).pending_config_changes


@pytest.mark.parametrize('field,value', [
    ('workflow.seed', 999),
    ('workflow.max_model_generations', 10),
    ('sampling.selection.max_selected', 50),
    ('execution.targets.extra', {'partition': '4V100', 'qos': 'rush-1o2gpu'}),
    ('execution.targets.label.directives', ['--export=ALL,TEST_SETTING=new']),
    ('execution.targets.label.directives', ['--nodes=1 --export=ALL,TEST_SETTING=new']),
])
def test_scientific_and_execution_identity_edits_are_rejected_by_field(tmp_path, field, value):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    before = prep.manifest.read_bytes()
    _edit_runtime_project(prep, {'execution.targets.label.qos': 'rush-1o2gpu', field: value})
    with pytest.raises(WorkflowError, match='cannot be applied') as error:
        start_workflow(prep.output_dir)
    assert field in str(error.value)
    assert prep.manifest.read_bytes() == before  # no partial acceptance of the QoS


def test_convergence_criteria_edit_is_audited_without_changing_existing_plans(tmp_path):
    from NepTrain.core.workflow_config import accept_config_changes
    from NepTrain.core.controller import PersistentController

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    old_plans = [plan.read_bytes() for plan in prep.plans]
    policy = {'acquisition_max_rmse': {'energy_rmse': 0.01, 'force_rmse': 0.1},
              'min_selected': 10, 'consecutive_generations': 2}
    _edit_runtime_project(prep, {'workflow.convergence': policy})
    pending = workflow_status(prep.output_dir).pending_config_changes
    assert {change['field'] for change in pending} == {
        'workflow.convergence.acquisition_max_rmse.energy_rmse',
        'workflow.convergence.acquisition_max_rmse.force_rmse',
        'workflow.convergence.min_selected',
        'workflow.convergence.consecutive_generations',
    }
    assert accept_config_changes(prep.output_dir) == pending
    manifest = json.loads(prep.manifest.read_text())
    assert manifest['convergence_revision'] == 1
    assert manifest['convergence_evidence_revision'] == 1
    assert [plan.read_bytes() for plan in prep.plans] == old_plans
    assert PersistentController(prep.output_dir).config['_convergence_revision'] == 1
    assert PersistentController(prep.output_dir).config['_convergence_policy_revision'] == 1


@pytest.mark.parametrize('stage,allowed', [('label', True), ('evaluate', False)])
def test_stopped_workflow_can_change_accuracy_before_evaluation(tmp_path, stage, allowed):
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    workspace = WorkflowWorkspace.locate(prep.output_dir)
    workspace.ledger.write_text(json.dumps({
        'version': 1, 'workflow_id': prep.workflow_id,
        'generations': {'1': {'kind': 'acquisition',
            'stage_sequence': ['train','explore','select','label','evaluate','update'],
            'stages': {'train': {}, 'explore': {}, 'select': {}}}},
    }))
    workspace.controller_file.write_text(json.dumps({
        'protocol': 'neptrain.controller.v1', 'workflow_id': prep.workflow_id,
        'state': 'stopped', 'current': {'generation': 1, 'stage': stage},
        'history': [],
    }))
    _edit_runtime_project(prep, {'workflow.convergence': {
        'acquisition_max_rmse': {'energy_rmse': 0.01, 'force_rmse': 0.1},
    }})
    if allowed:
        assert accept_config_changes(prep.output_dir)
        assert json.loads(workspace.controller_file.read_text())['current']['stage'] == 'label'
    else:
        before = prep.manifest.read_bytes()
        with pytest.raises(WorkflowError, match='workflow.convergence'):
            workflow_status(prep.output_dir)
        assert prep.manifest.read_bytes() == before


def test_prepared_evaluation_bundle_blocks_convergence_edit(tmp_path):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    workspace = WorkflowWorkspace.locate(prep.output_dir)
    workspace.ledger.write_text(json.dumps({
        'version': 1, 'workflow_id': prep.workflow_id,
        'generations': {'1': {'kind': 'acquisition',
            'stage_sequence': ['train', 'explore', 'select', 'label', 'evaluate', 'update'],
            'stages': {'train': {}, 'explore': {}, 'select': {}}}},
    }))
    workspace.controller_file.write_text(json.dumps({
        'protocol': 'neptrain.controller.v1', 'workflow_id': prep.workflow_id,
        'state': 'stopped', 'current': {'generation': 1, 'stage': 'label'},
        'history': [],
    }))
    bundle = prep.output_dir / '.neptrain/jobs/prepared-evaluation'
    bundle.mkdir(parents=True)
    (bundle / 'task.json').write_text(json.dumps({
        'identity': {'generation': 1, 'stage': 'evaluate'},
    }))
    _edit_runtime_project(prep, {'workflow.convergence': {
        'acquisition_max_rmse': {'energy_rmse': 0.01, 'force_rmse': 0.2},
    }})
    with pytest.raises(WorkflowError, match='workflow.convergence'):
        workflow_status(prep.output_dir)


def test_extend_with_convergence_edit_increments_policy_revision(tmp_path):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    _edit_runtime_project(prep, {'workflow.convergence': {
        'acquisition_max_rmse': {'energy_rmse': 0.01, 'force_rmse': 0.1},
    }})
    extend_workflow(prep.output_dir, 4)
    manifest = json.loads(prep.manifest.read_text())
    assert manifest['convergence_revision'] == 1
    assert manifest['convergence_evidence_revision'] == 1
    assert manifest['sampling_generation_budget'] == 4


def test_relaxed_convergence_criteria_preserve_prior_accuracy_streak(tmp_path):
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.workflow_config import accept_config_changes
    from NepTrain.core.controller import PersistentController

    config, initial = _inputs(tmp_path)
    values, _ = load_config(config)
    values['workflow']['convergence'] = {
        'acquisition_max_rmse': {'energy_rmse': 0.01, 'force_rmse': 0.1},
        'min_selected': 10, 'consecutive_generations': 2,
    }
    save_config(values, config)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    _edit_runtime_project(prep, {
        'workflow.convergence.acquisition_max_rmse.force_rmse': 0.2,
        'workflow.convergence.min_selected': 5,
        'workflow.convergence.consecutive_generations': 1,
        'workflow.convergence.production_min_coverage': 0.8,
    })
    assert len(accept_config_changes(prep.output_dir)) == 4
    manifest = json.loads(prep.manifest.read_text())
    assert manifest['convergence_revision'] == 1
    assert manifest.get('convergence_evidence_revision', 0) == 0
    controller = PersistentController(prep.output_dir)
    assert controller.config['_convergence_revision'] == 0
    assert controller.config['_convergence_policy_revision'] == 1


@pytest.mark.parametrize('field,before,after,invalidates', [
    ('acquisition_max_rmse.force_rmse', 0.1, 0.2, False),
    ('acquisition_max_rmse.force_rmse', 0.1, 0.05, True),
    ('acquisition_min_r2.force_r2', 0.95, 0.9, False),
    ('acquisition_min_r2.force_r2', 0.95, 0.98, True),
    ('min_selected', 10, 5, False),
    ('min_selected', 10, 20, True),
    ('consecutive_generations', 2, 3, False),
    ('production_min_coverage', 0.8, 1.0, False),
])
def test_only_stricter_accuracy_tests_invalidate_prior_passes(
    field, before, after, invalidates
):
    from NepTrain.core.workflow_config import _invalidates_prior_accuracy

    assert _invalidates_prior_accuracy({
        'field': 'workflow.convergence.' + field,
        'before': before, 'after': after,
    }) is invalidates


def test_notification_edits_are_redacted_in_output_and_audit(tmp_path, monkeypatch, capsys):
    from NepTrain.cli.cli import _print_workflow_control, _workflow_resume_payload

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    secret = 'private-signing-secret'
    _edit_runtime_project(prep, {
        'notifications.feishu.webhook': 'https://open.feishu.cn/open-apis/bot/v2/hook/private-hook',
        'notifications.feishu.secret': secret,
    })
    monkeypatch.setattr('NepTrain.core.controller.start_controller', lambda *_a, **_k: 123)
    result = start_workflow(prep.output_dir)
    _print_workflow_control(_workflow_resume_payload(result))
    output = capsys.readouterr().out
    assert 'Configuration changes applied:' in output
    assert '[redacted]' in output
    assert secret not in output + prep.manifest.read_text()
    assert 'private-hook' not in output + prep.manifest.read_text()


def test_legacy_workflow_stop_saves_baseline_before_edit(tmp_path, monkeypatch):
    from NepTrain.core.controller import stop_workflow
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    manifest = json.loads(prep.manifest.read_text())
    manifest['config'].pop('snapshot')
    prep.manifest.write_text(json.dumps(manifest))
    stop_workflow(prep.output_dir, cancel_jobs=False)
    assert json.loads(prep.manifest.read_text())['config']['snapshot']
    _edit_runtime_project(prep, {'execution.targets.label.qos': 'rush-1o2gpu'})
    assert accept_config_changes(prep.output_dir)[0]['field'] == 'execution.targets.label.qos'


def test_legacy_edit_without_baseline_is_not_silently_accepted(tmp_path):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    manifest = json.loads(prep.manifest.read_text())
    manifest['config'].pop('snapshot')
    prep.manifest.write_text(json.dumps(manifest))
    _edit_runtime_project(prep, {'execution.targets.label.qos': 'rush-1o2gpu'})
    with pytest.raises(WorkflowError, match='no saved configuration baseline'):
        start_workflow(prep.output_dir)


def test_resource_edits_do_not_hide_damaged_scientific_inputs(tmp_path):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    _edit_runtime_project(prep, {'execution.targets.label.qos': 'rush-1o2gpu'})
    prep.initial_training.write_text('broken\n')
    before = prep.manifest.read_bytes()
    with pytest.raises(WorkflowError, match='artifact drifted'):
        start_workflow(prep.output_dir)
    assert prep.manifest.read_bytes() == before


def test_config_updates_refuse_a_live_controller_and_preserve_snapshots(tmp_path):
    import fcntl
    from NepTrain.core.workflow_config import WorkflowConfigError, accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    workspace = WorkflowWorkspace.locate(prep.output_dir)
    _edit_runtime_project(prep, {'execution.targets.label.qos': 'rush-1o2gpu'})
    before = prep.manifest.read_bytes()
    with workspace.controller_lock.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(WorkflowConfigError, match='running or busy'):
            accept_config_changes(prep.output_dir)
    assert prep.manifest.read_bytes() == before


def test_format_only_edits_and_budget_extension_refresh_baselines(tmp_path, monkeypatch):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    with prep.config_file.open('a') as stream:
        stream.write('\n# User comment\n')
    monkeypatch.setattr('NepTrain.core.controller.start_controller', lambda *_a, **_k: 123)
    assert not start_workflow(prep.output_dir).config_changes
    assert json.loads(prep.manifest.read_text())['config_updates'][0]['format_only']
    extend_workflow(prep.output_dir, 4)
    assert workflow_status(prep.output_dir).state == 'prepared'


def test_damaged_baseline_is_rejected_even_when_project_hash_matches(tmp_path):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    record = json.loads(prep.manifest.read_text())['config']
    (prep.output_dir / record['snapshot']).write_text('damaged\n')
    with pytest.raises(WorkflowError, match='baseline is missing or damaged'):
        workflow_status(prep.output_dir)


def test_temperature_edit_identifies_the_nested_field(tmp_path):
    from NepTrain.core.config import load_config, save_config

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    edited, _ = load_config(prep.config_file)
    edited['sampling']['routes'][0]['conditions']['pressure'] = 1.0
    save_config(edited, prep.config_file)
    with pytest.raises(WorkflowError, match=r'sampling.routes.0.conditions.pressure'):
        start_workflow(prep.output_dir)


@pytest.mark.parametrize('legacy', [False, True])
def test_launch_script_edits_are_adopted_without_manual_hash_updates(tmp_path, legacy):
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    manifest = json.loads(prep.manifest.read_text())
    old = next(r for r in manifest['dependencies'] if r['role'] == 'execution_setup_label')
    original = Path(old['path']).read_bytes()
    if legacy:
        old.pop('snapshot')
        prep.manifest.write_text(json.dumps(manifest))
    changed = 'export NEPTRAIN_ABACUS_COMMAND="mpirun -np ${SLURM_NTASKS:-1} abacus"\n'
    Path(old['path']).write_text(changed)
    before = prep.manifest.read_bytes()
    preview = workflow_status(prep.output_dir).pending_config_changes
    assert len(preview) == 1 and preview[0]['warning']
    assert prep.manifest.read_bytes() == before
    assert accept_config_changes(prep.output_dir) == preview
    updated = json.loads(prep.manifest.read_text())
    assert updated['config']['sha256'] == manifest['config']['sha256']
    audit = updated['config_updates'][-1]
    assert old in audit['launch_inputs_before']
    new = next(r for r in audit['launch_inputs_after'] if r['role'] == old['role'])
    assert (prep.output_dir / new['snapshot']).read_text() == changed
    if not legacy:
        assert (prep.output_dir / old['snapshot']).read_bytes() == original
    assert not workflow_status(prep.output_dir).pending_config_changes


@pytest.mark.parametrize('replacement', ['new', None, 'missing'])
def test_launch_script_path_changes(tmp_path, replacement):
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    path = prep.output_dir / 'inputs/replacement.sh'
    if replacement == 'new':
        path.write_text('export OMP_NUM_THREADS=2\n')
    _edit_runtime_project(prep, {'execution.targets.label.setup_script': str(path) if replacement else None})
    before = prep.manifest.read_bytes()
    if replacement == 'missing':
        with pytest.raises(WorkflowError, match='Cannot read launch script'):
            accept_config_changes(prep.output_dir)
        assert prep.manifest.read_bytes() == before
    else:
        changes = accept_config_changes(prep.output_dir)
        assert any(c['field'].endswith('setup_script') for c in changes)
        assert not workflow_status(prep.output_dir).pending_config_changes


def test_launch_environment_values_are_redacted_and_warned(tmp_path, capsys):
    from NepTrain.cli.output import _print_config_changes
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    _edit_runtime_project(prep, {'execution.targets.label.environment.ACCESS_TOKEN': 'secret-value'})
    changes = accept_config_changes(prep.output_dir)
    _print_config_changes(changes)
    output = capsys.readouterr().out
    assert 'Note:' in output and '[redacted]' in output
    assert 'secret-value' not in output + prep.manifest.read_text()


def test_launch_script_edits_do_not_hide_scientific_input_damage(tmp_path):
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    manifest = json.loads(prep.manifest.read_text())
    script = next(r for r in manifest['dependencies'] if r['role'] == 'execution_setup_label')
    Path(script['path']).write_text('export OMP_NUM_THREADS=2\n')
    prep.initial_training.write_text('damaged\n')
    before = prep.manifest.read_bytes()
    with pytest.raises(WorkflowError, match='artifact drifted'):
        accept_config_changes(prep.output_dir)
    assert prep.manifest.read_bytes() == before


def test_legacy_submitted_script_reference_is_reported(tmp_path):
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    manifest = json.loads(prep.manifest.read_text())
    old = next(r for r in manifest['dependencies'] if r['role'] == 'execution_setup_label')
    bundle = prep.output_dir / 'old-task'
    bundle.mkdir()
    (bundle / 'submit.sh').write_text(f"source {old['path']}\n")
    state = {'current': {'tasks': [{'target': 'label', 'bundle': str(bundle), 'handle': {'execution_id': '123'}}]}}
    state_file = prep.output_dir / '.neptrain/controller.json'
    state_file.write_text(json.dumps(state))
    Path(old['path']).write_text('export OMP_NUM_THREADS=2\n')
    changes = accept_config_changes(prep.output_dir)
    assert 'previously submitted job' in changes[0]['warning']
    assert json.loads(state_file.read_text()) == state


def test_extend_accepts_launch_script_edits(tmp_path):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    manifest = json.loads(prep.manifest.read_text())
    script = next(r for r in manifest['dependencies'] if r['role'] == 'execution_setup_label')
    Path(script['path']).write_text('export OMP_NUM_THREADS=2\n')
    extend_workflow(prep.output_dir, 4)
    assert not workflow_status(prep.output_dir).pending_config_changes
    updated = json.loads(prep.manifest.read_text())
    assert updated['config_updates'][-1]['launch_inputs_before']


def test_force_restart_still_requires_a_stopped_controller(tmp_path, monkeypatch):
    config, initial = _inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    monkeypatch.setattr("NepTrain.core.controller.controller_running", lambda _: True)
    with pytest.raises(WorkflowError, match="workflow is running"):
        restart_workflow(preparation.output_dir, generation=1, from_stage="train", force=True)


def test_status_separates_process_completion_stability_and_frame_filtering(capsys):
    from types import SimpleNamespace
    from NepTrain.cli.output import _print_current_progress

    health = {
        'process_completed': 16, 'process_failed': 0, 'process_unknown': 0,
        'stable_trajectories': 1, 'unstable_trajectories': 15,
        'usable_frames': 4733, 'spin_filtered_frames': 4983, 'bad_tail_frames': 0,
    }
    record = {'complete': True, 'accepted': True, 'stages': {
        'explore': {'metrics': {'trajectory_health': health, 'candidate_count': 4733}},
    }}
    science = _generation_science({'generation': 1, 'max_selected': 100}, record)
    _print_current_progress(SimpleNamespace(generations=(science,), generation=1, stage=None, jobs=()), 1)
    output = capsys.readouterr().out
    assert 'MD runs: 16 completed, 0 interrupted' in output
    assert 'Trajectory stability: 1 passed, 15 not established' in output
    assert '4733 usable, 4983 spin outliers excluded, 0 in quarantined tails' in output


def _sampling_restart_fixture(tmp_path):
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    ws = WorkflowWorkspace.locate(prep.output_dir)
    plan = GenerationPlan(**json.loads(prep.plans[0].read_text()))
    sequence = ['train', 'evaluate', 'explore', 'select', 'label', 'diagnose', 'merge']
    ws.ledger.write_text(json.dumps({'version': 1, 'workflow_id': prep.workflow_id,
        'generations': {'1': {'plan_sha256': plan.sha256, 'kind': 'acquisition',
        'stage_sequence': sequence, 'stages': {s: {'artifacts': {}, 'metrics': {}}
        for s in sequence[:4]}}}}))
    ws.controller_file.write_text(json.dumps({'protocol': 'neptrain.controller.v1',
        'workflow_id': prep.workflow_id, 'state': 'stopped', 'history': [], 'current': None}))
    _edit_runtime_project(prep, {
        'sampling.candidate_pool.health.spin_magnitude_by_element.Fe.min': 0.0,
        'sampling.candidate_pool.health.spin_magnitude_by_element.Fe.max': 6.0,
    })
    return prep, ws


def test_health_restart_preview_preserves_all_evidence(tmp_path):
    prep, ws = _sampling_restart_fixture(tmp_path)
    paths = [prep.manifest, ws.controller_file, ws.ledger]
    before = [p.read_bytes() for p in paths]
    result = restart_workflow(prep.output_dir, generation=1, from_stage='explore',
                              task_scope='all', dry_run=True)
    assert result.reused_stages == ('train', 'evaluate')
    assert [p.read_bytes() for p in paths] == before


@pytest.mark.parametrize('stage,scope', [('select','all'), ('label','all'), ('explore','failed')])
def test_health_restart_rejects_reusing_old_sampling(tmp_path, stage, scope):
    prep, ws = _sampling_restart_fixture(tmp_path)
    before = ws.ledger.read_bytes()
    with pytest.raises(WorkflowError, match='configuration changes cannot'):
        restart_workflow(prep.output_dir, generation=1, from_stage=stage, task_scope=scope)
    assert ws.ledger.read_bytes() == before


def test_health_restart_archives_pool_retains_training_and_adopts_launch(tmp_path, monkeypatch):
    from NepTrain.core.controller import PersistentController
    prep, ws = _sampling_restart_fixture(tmp_path)
    manifest = json.loads(prep.manifest.read_text())
    launch = next(r for r in manifest['dependencies'] if r['role']=='execution_setup_label')
    Path(launch['path']).write_text('export CUDA_SCF_MAX_LANES=1\n')
    old = json.loads(ws.ledger.read_text())['generations']['1']['stages']
    seen = []
    def start(path, **_):
        controller = PersistentController(path)
        record = controller._ledger()['generations']['1']
        assert record['stages'] == {s: old[s] for s in ['train','evaluate']}
        assert record['recovery_attempts'][-1]['stages'] == {s: old[s] for s in ['explore','select']}
        assert controller.config['sampling']['candidate_pool']['health']['spin_magnitude_by_element']['Fe']=={'min':0., 'max':6.}
        assert 'CUDA_SCF_MAX_LANES=1' in Path(controller.targets['label'].setup_script).read_text()
        seen.append(True)
        return 123
    monkeypatch.setattr('NepTrain.core.controller.start_controller', start)
    result=restart_workflow(prep.output_dir,generation=1,from_stage='explore',task_scope='all')
    assert seen and result.controller_pid==123
    updated=json.loads(prep.manifest.read_text())
    assert updated['config_updates'][-1]['before']==manifest['config']
    assert updated['initial_training']==manifest['initial_training']


def test_health_restart_does_not_adopt_other_scientific_edits(tmp_path):
    prep, ws = _sampling_restart_fixture(tmp_path)
    from NepTrain.core.config import load_config, save_config
    config, _ = load_config(prep.config_file)
    config['sampling']['routes'][0]['conditions']['pressure'] = 1.0
    save_config(config, prep.config_file)
    before=ws.ledger.read_bytes()
    with pytest.raises(WorkflowError,match='sampling.routes'):
        restart_workflow(prep.output_dir,generation=1,from_stage='explore',task_scope='all')
    assert ws.ledger.read_bytes()==before


def test_health_resume_after_interrupted_reopen_keeps_old_results_archived(tmp_path, monkeypatch):
    from NepTrain.core.workflow_config import accept_config_changes
    from NepTrain.core.controller import PersistentController
    prep,ws=_sampling_restart_fixture(tmp_path)
    controller=PersistentController(prep.output_dir,_sampling_restart=True)
    controller.restart_from(generation=1,from_stage='explore',task_scope='all')
    # Simulate interruption before accepting the changed project.
    assert accept_config_changes(prep.output_dir)
    recovered=PersistentController(prep.output_dir)
    assert set(recovered._ledger()['generations']['1']['stages'])=={'train','evaluate'}


@pytest.mark.parametrize('current_stage', [None, 'train', 'explore', 'label'])
def test_sampling_schedule_edit_boundary_retains_existing_training(tmp_path, current_stage):
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.workflow_config import accept_config_changes
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    state = prep.output_dir / '.neptrain'
    current = None if current_stage is None else {'generation': 1, 'stage': current_stage,
                                                  'handle': {'execution_id': 'existing-job'}}
    original = {'state': 'stopped', 'current': current}
    (state / 'controller.json').write_text(json.dumps(original))
    (state / 'ledger.json').write_text(json.dumps({'generations': {'1': {'stages': {}}}}))
    before = json.loads(prep.manifest.read_text())
    edited, _ = load_config(prep.config_file)
    old = next(r for r in before['dependencies'] if r['role'].endswith('_template'))
    new = prep.output_dir / 'sampling-v2.in'
    new.write_text(Path(old['path']).read_text()+'# new sampling output cadence\n')
    edited['sampling']['routes'][0]['template_path'] = str(new)
    edited['sampling']['routes'][0]['progression']['steps']['smoke_passed'] = 5
    save_config(edited, prep.config_file)
    if current_stage in {'explore', 'label'}:
        with pytest.raises(WorkflowError, match='cannot be applied'):
            accept_config_changes(prep.output_dir)
        assert json.loads(prep.manifest.read_text()) == before
        return
    accepted = accept_config_changes(prep.output_dir)
    after = json.loads(prep.manifest.read_text())
    assert len(accepted) == 2
    assert json.loads((state/'controller.json').read_text()) == original
    assert after['initial_training'] == before['initial_training']
    assert after['plans'] == before['plans']
    assert after['sampling_routes'][0]['route_fingerprint'] != before['sampling_routes'][0]['route_fingerprint']
    assert old in after['config_updates'][-1]['sampling_inputs_before']
    assert Path(old['path']).exists()
    assert not accept_config_changes(prep.output_dir)


@pytest.mark.parametrize("nested_identity", [False, True])
def test_sampling_schedule_refuses_untracked_bundle_and_old_pool(tmp_path, nested_identity):
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.workflow_config import accept_config_changes
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path/'workflow')
    state = prep.output_dir/'.neptrain'
    (state/'controller.json').write_text(json.dumps({'state':'stopped','current':None}))
    (state/'ledger.json').write_text(json.dumps({'generations':{'1':{'stages':{}}}}))
    b=state/'jobs'/'orphan-md';b.mkdir(parents=True)
    identity = {'generation': 1, 'stage': 'explore'}
    (b/'task.json').write_text(json.dumps({'identity': identity} if nested_identity else identity))
    edited,_=load_config(prep.config_file)
    edited['sampling']['routes'][0]['progression']['steps']['smoke_passed']=5
    save_config(edited,prep.config_file)
    with pytest.raises(WorkflowError,match='cannot be applied'):
        accept_config_changes(prep.output_dir)
    (b/'task.json').unlink()
    (state/'ledger.json').write_text(json.dumps({'generations':{'1':{'stages':{'train':{},'explore':{}}}}}))
    with pytest.raises(WorkflowError,match='cannot be applied'):
        accept_config_changes(prep.output_dir)


def test_sampling_schedule_completed_generation_boundary(tmp_path):
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.workflow_config import accept_config_changes
    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path/'workflow')
    state = prep.output_dir/'.neptrain'
    (state/'controller.json').write_text(json.dumps({'state':'stopped','current':None}))
    ledger={'generations':{'1':{'complete':True,'stages':{'train':{},'explore':{},'update':{}}}}}
    (state/'ledger.json').write_text(json.dumps(ledger))
    edited,_=load_config(prep.config_file)
    edited['sampling']['routes'][0]['progression']['steps']['smoke_passed']=5
    save_config(edited,prep.config_file)
    assert accept_config_changes(prep.output_dir)
    assert json.loads((state/'ledger.json').read_text())==ledger


@pytest.mark.parametrize("interrupted", [False, True])
def test_template_restart_adopts_only_after_archiving_sampling(tmp_path, monkeypatch, interrupted):
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.controller import PersistentController
    from NepTrain.core.workflow_config import accept_config_changes
    prep, ws = _sampling_restart_fixture(tmp_path)
    config, _ = load_config(prep.config_file)
    original_template = Path(config["sampling"]["routes"][0]["template_path"])
    if not original_template.is_absolute():
        original_template = prep.output_dir / original_template
    replacement = prep.output_dir / "dump1000.in"
    replacement.write_text(original_template.read_text() + "\n# dump interval 1000\n")
    config["sampling"]["routes"][0]["template_path"] = str(replacement)
    save_config(config, prep.config_file)
    before_ledger = ws.ledger.read_bytes()
    with pytest.raises(WorkflowError, match="configuration changes cannot"):
        accept_config_changes(prep.output_dir)
    assert ws.ledger.read_bytes() == before_ledger
    old = json.loads(before_ledger)["generations"]["1"]["stages"]
    if interrupted:
        controller = PersistentController(prep.output_dir, _sampling_restart=True)
        controller.restart_from(generation=1, from_stage="explore", task_scope="all")
        assert accept_config_changes(prep.output_dir)
    else:
        monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *a, **k: 123)
        result = restart_workflow(prep.output_dir, generation=1, from_stage="explore", task_scope="all")
        assert result.controller_pid == 123
    controller = PersistentController(prep.output_dir)
    record = controller._ledger()["generations"]["1"]
    assert record["stages"] == {k: old[k] for k in ("train", "evaluate")}
    assert record["recovery_attempts"][-1]["stages"] == {k: old[k] for k in ("explore", "select")}
    accepted = Path(controller.config["sampling"]["routes"][0]["template_path"])
    assert accepted.is_relative_to(ws.internal_dir / "accepted-inputs")
    assert accepted.read_bytes() == replacement.read_bytes()
    manifest = json.loads(prep.manifest.read_text())
    assert any(r["path"] == str(replacement) for r in manifest["dependencies"])


def test_config_revision_tracks_response_and_supplement(tmp_path):
    from ase.io import read as ase_read

    from NepTrain.core.config import load_config
    from NepTrain.core.workflow_config import accept_config_changes
    from NepTrain.core.workflow_iteration import WorkflowIterationAdapter

    config, initial = _inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / "workflow")
    response = tmp_path / "reference-contrasts.xyz"
    response.write_text("response")
    updated_config = tmp_path / "response.in"
    updated_config.write_bytes((tmp_path / "nep.in").read_bytes())
    supplement = tmp_path / "new-labels.xyz"
    supplement.write_text(initial.read_text().replace("0.00000000", "0.10000000", 1))
    _edit_runtime_project(prep, {
        "training.config_path": str(updated_config),
        "training.response_path": str(response),
        "training.supplement_path": str(supplement),
    })
    changes = accept_config_changes(prep.output_dir)
    assert {c["field"] for c in changes} == {
        "training.config_path", "training.response_path", "training.supplement_path"
    }
    manifest = json.loads(prep.manifest.read_text())
    assert {"training_config", "training_response", "training_supplement"} <= {
        d["role"] for d in manifest["dependencies"]
    }
    settings, _ = load_config(prep.config_file)
    adapter = WorkflowIterationAdapter(settings, base_dir=prep.output_dir, initial_training=prep.initial_training)
    before = adapter.training_settings_hash()
    response.write_text("new response")
    assert adapter.training_settings_hash() != before
    merged = adapter._with_training_supplement(initial, tmp_path)
    assert merged != initial
    assert len(ase_read(merged, index=":")) == 2
    assert adapter._with_training_supplement(merged, tmp_path) == merged
