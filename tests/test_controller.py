from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as ase_read
from ase.io import write as ase_write

from NepTrain.core.workflow import (
    WorkflowError,
    extend_workflow,
    prepare_workflow,
    resume_workflow,
    workflow_status,
)
from NepTrain.core.controller import (
    ControllerTick,
    ControllerError,
    PersistentController,
    controller_running,
    run_controller,
    start_controller,
    stop_controller,
    stop_workflow,
)
from NepTrain.core.execution import (
    ExecutionError,
    ExecutionHandle,
    ExecutionStatus,
    ExecutionTarget,
    ExecutionTransport,
    PermanentExecutionError,
    ProcessExecutor,
    SlurmExecutor,
    StageTask,
    SubmissionDeferred,
    build_stage_task,
    load_stage_result,
    run_stage_worker,
)
from NepTrain.core.iteration import GenerationPlan, StageContext, StageOutcome
from NepTrain.core.generation_policy import (
    ACTIVE_LEARNING_ACQUISITION_STAGES,
    ACTIVE_LEARNING_GENERATION_PROTOCOL,
    ACTIVE_LEARNING_V3_PROTOCOL,
    ACTIVE_LEARNING_V3_ACQUISITION_STAGES,
)
from NepTrain.core.scientific_data import (
    INPUT_STRUCTURE_ID_KEY,
    structure_id,
)
from NepTrain.core.workflow_workspace import WorkflowWorkspace
import NepTrain.core.controller as controller_module
import NepTrain.core.execution as execution_module
import NepTrain.core.workflow_iteration as workflow_iteration_module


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
    atoms.info["virial"] = np.zeros((3, 3))
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=-1.0,
        forces=np.zeros((1, 3)),
    )
    ase_write(path, atoms, format="extxyz")
    return path


def _write_vasp_resources(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "potpaw"
    potcar = _write(
        root / "Fe" / "POTCAR",
        "TITEL = PAW_PBE Fe 06Sep2000\nVRHFIN =Fe: s2d6\n",
    )
    manifest = tmp_path / "vasp-resources.json"
    manifest.write_text(
        json.dumps(
            {
                "protocol": "neptrain.vasp-resources.v1",
                "family": "PAW_PBE",
                "release": "test",
                "elements": {
                    "Fe": {
                        "path": "Fe/POTCAR",
                        "sha256": hashlib.sha256(
                            potcar.read_bytes()
                        ).hexdigest(),
                        "titel": "PAW_PBE Fe 06Sep2000",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return root, manifest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plan() -> GenerationPlan:
    return GenerationPlan(
        generation=1,
        seed=7,
        max_selected=2,
    )


def test_empty_label_task_omits_dft_resources(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    selected = tmp_path / "selected-input.xyz"
    selected.touch()
    missing_incar = tmp_path / "missing-INCAR"
    missing_resources = tmp_path / "missing-potcar"
    plan = _plan()
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="empty-label",
        generation=1,
        stage="label",
        attempt=1,
        target=ExecutionTarget("analysis", "process"),
        plan=plan,
        config={
            "training": {},
            "sampling": {},
            "md": {},
            "labeling": {
                "backend": "vasp",
                "input_path": str(missing_incar),
                "resource_path": str(missing_resources),
            },
            "workflow": {},
            "execution": {},
            "notifications": {
                "feishu": {
                    "webhook": "https://open.feishu.cn/open-apis/bot/v2/hook/test",
                    "secret": "must-not-leave-controller",
                }
            },
        },
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation",
            plan=plan,
            artifacts={"selected_input": selected},
            previous_artifacts={},
        ),
        stage_input={"empty_selection": True},
    )

    descriptor = json.loads(task.descriptor.read_text())
    assert descriptor["identity"]["target"] == "analysis"
    assert descriptor["stage_input"] == {"empty_selection": True}
    assert "input_path" not in descriptor["config"]["labeling"]
    assert "resource_path" not in descriptor["config"]["labeling"]
    assert "notifications" not in descriptor["config"]
    assert "must-not-leave-controller" not in task.descriptor.read_text()


def test_portable_stage_worker_verifies_and_collects_results(tmp_path, monkeypatch):
    initial = _write(tmp_path / "initial.xyz")
    training_config = _write(tmp_path / "nep.in")
    validation = _write(tmp_path / "validation.xyz")
    model = _write(tmp_path / "model.txt")
    plan = _plan()
    target = ExecutionTarget("local", "process")
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="demo",
        generation=1,
        stage="explore",
        attempt=1,
        target=target,
        plan=plan,
        config={
            "training": {"config_path": str(training_config), "initial_path": str(initial)},
            "evaluation": {"validation_path": str(validation), "max_rmse": {"energy_rmse": 1, "force_rmse": 1}},
            "md": {"backend": "lammps", "spin": False},
            "labeling": {"software": "toy"},
            "workflow": {},
            "execution": {},
        },
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation",
            plan=plan,
            artifacts={"model": model},
            previous_artifacts={},
        ),
    )
    descriptor = json.loads(task.descriptor.read_text())
    assert descriptor["protocol"] == "neptrain.stage-task.v3"
    assert descriptor["task_id"] == descriptor["spec_sha256"][:24]
    assert task.bundle.name.startswith("g0001-md-a1-")
    assert task.bundle.stat().st_mode & 0o070 == 0o070
    assert (task.bundle / "input").is_dir()
    assert not (task.bundle / "inputs").exists()
    assert not (task.bundle / "manifest.json").exists()

    class FakeWorkflow:
        def __init__(self, *_args, **_kwargs):
            pass

        def run_stage(self, stage, context):
            assert stage == "explore"
            assert context.flat_output is True
            assert context.artifacts["model"].read_text() == "fixture\n"
            output = _write(context.work_dir / "candidates.xyz", "candidate\n")
            return StageOutcome({"candidates": output}, {"candidate_count": 1})

    monkeypatch.setattr(
        "NepTrain.core.workflow_iteration.WorkflowIterationAdapter", FakeWorkflow
    )

    assert run_stage_worker(task.bundle) == 0
    value, outcome = load_stage_result(task.bundle)
    assert value["task_id"] == task.task_id
    assert value["protocol"] == "neptrain.stage-result.v3"
    assert outcome.metrics == {"candidate_count": 1}
    assert outcome.artifacts["candidates"].read_text() == "candidate\n"
    assert outcome.artifacts["candidates"] == task.bundle / "output" / "candidates.xyz"
    assert not (task.bundle / "work").exists()
    assert not (task.bundle / "result").exists()

    execution = task.bundle / "execution.json"
    completed = execution.read_bytes()
    read = Path.read_text

    def unavailable(path, *args, **kwargs):
        if path == task.descriptor:
            raise OSError("temporarily unavailable task descriptor")
        return read(path, *args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(Path, "read_text", unavailable)
        with pytest.raises(OSError, match="temporarily unavailable task descriptor"):
            run_stage_worker(task.bundle)
    assert execution.read_bytes() == completed
    assert run_stage_worker(task.bundle) == 0
    assert json.loads(execution.read_text())["recovered"]


def test_merge_stage_bundle_retains_sampling_route_identity(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    structure = _write(tmp_path / "structure.xyz")
    template = _write(tmp_path / "lammps.in", "run {{ steps }}\n")
    artifacts = {
        name: _write(tmp_path / "artifacts" / f"{name}.json")
        for name in (
            "model_evaluation",
            "acquisition_signals",
            "selection_result",
            "scenario_plan",
            "md_attempts",
        )
    }
    artifacts.update(
        {
            "training_input": _write(tmp_path / "base-train.xyz"),
            "labeled": _write(tmp_path / "labels.xyz"),
            "model": _write(tmp_path / "nep.txt"),
        }
    )
    previous = {
        "signals": _write(
            tmp_path / "previous" / "signals.json",
            '{"acquisition_convergence_streak": 1}\n',
        ),
        "md_attempts": _write(tmp_path / "previous" / "md-attempts.json", '{"attempts": []}'),
        "scenario_maturity": _write(
            tmp_path / "previous" / "scenario-maturity.json",
            '{"version": 3, "routes": {}}\n',
        ),
    }
    config = {
        "training": {},
        "sampling": {
            "routes": [
                {
                    "id": "default",
                    "structures": [str(structure)],
                    "template_path": str(template),
                    "conditions": {
                        "temperature_path": [1000, 1600],
                        "production_temperatures": [1600],
                        "pressure": 0.0,
                    },
                    "progression": {
                        "steps": {
                            "smoke_passed": 5,
                            "short_stable": 10,
                            "long_stable": 20,
                            "production_ready": 40,
                        },
                        "replicas": {
                            "smoke_passed": 1,
                            "short_stable": 1,
                            "long_stable": 1,
                            "production_ready": 1,
                        },
                    },
                }
            ]
        },
        "md": {"spin": False},
        "labeling": {},
        "workflow": {},
        "execution": {},
    }
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="adaptive-merge",
        generation=1,
        stage="merge",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation",
            plan=_plan(),
            artifacts=artifacts,
            previous_artifacts=previous,
            generation_kind="acquisition",
        ),
        stage_input={
            "generation_kind": "acquisition",
            "generation_protocol": "adaptive_v2",
        },
    )

    descriptor = json.loads(task.descriptor.read_text())
    assert set(descriptor["previous_artifacts"]) == {
        "md_attempts",
        "signals",
        "scenario_maturity",
    }
    assert descriptor["previous_artifacts"]["md_attempts"] != descriptor["artifacts"]["md_attempts"]
    assert json.loads(
        (task.bundle / descriptor["previous_artifacts"]["signals"]).read_text()
    ) == {"acquisition_convergence_streak": 1}
    assert json.loads(
        (
            task.bundle
            / descriptor["previous_artifacts"]["scenario_maturity"]
        ).read_text()
    ) == {"version": 3, "routes": {}}
    expected = descriptor["identity"]["sampling_routes"]
    assert [item["route_id"] for item in expected] == ["default"]
    adapter = workflow_iteration_module.WorkflowIterationAdapter(
        descriptor["config"],
        initial_training=None,
        base_dir=task.bundle,
        active_stage="merge",
        active_generation_kind="acquisition",
    )
    assert [
        {
            "route_id": route.route_id,
            "route_fingerprint": route.fingerprint,
        }
        for route in adapter.routes
    ] == expected


@pytest.mark.parametrize(
    ("stage", "expected"),
    (
        (
            "train",
            {
                "training_set",
                "activated_model",
                "activated_checkpoint",
                "active_model_lineage",
            },
        ),
        ("explore", {"scenario_maturity", "md_attempts"}),
        ("merge", {"signals", "scenario_maturity", "md_attempts"}),
        ("retrain", {"signals", "scenario_maturity"}),
        ("evaluate", {"signals", "scenario_maturity", "md_attempts"}),
    ),
)
def test_portable_stage_previous_artifact_contract(tmp_path, stage, expected):
    initial = _write(tmp_path / "initial.xyz")
    previous = {
        name: _write(tmp_path / "previous" / f"{name}.dat")
        for name in {
            "training_set",
            "activated_model",
            "activated_checkpoint",
            "active_model_lineage",
            "signals",
            "scenario_maturity",
            "md_attempts",
        }
    }
    plan = GenerationPlan(2, 8, 2)

    task = build_stage_task(
        tmp_path / f"{stage}-tasks",
        workflow_root=tmp_path,
        workflow_id="portable-history-contract",
        generation=2,
        stage=stage,
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=plan,
        config={
            "training": {},
            "sampling": {},
            "md": {"spin": False},
            "labeling": {},
            "workflow": {},
            "execution": {},
        },
        initial_training=initial,
        context=StageContext(
            generation=2,
            generation_dir=tmp_path / "generation-2",
            plan=plan,
            artifacts={},
            previous_artifacts=previous,
            generation_kind="acquisition",
            stage_input={
                "generation_kind": "acquisition",
                "generation_protocol": "adaptive_v2",
            },
        ),
    )

    descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))
    assert set(descriptor["previous_artifacts"]) == expected


def test_stage_task_identity_covers_bundle_content_and_workflow_instance(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    model = _write(tmp_path / "model.txt", "model-one\n")
    config = {
        "training": {},
        "evaluation": {},
        "md": {"spin": False},
        "labeling": {},
        "workflow": {},
        "execution": {},
    }
    context = StageContext(
        generation=1,
        generation_dir=tmp_path / "generation",
        plan=_plan(),
        artifacts={"model": model},
        previous_artifacts={},
    )

    first = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="content-addressed",
        workflow_instance_id="instance-one",
        generation=1,
        stage="explore",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=context,
    )
    model.write_text("model-two\n", encoding="utf-8")
    second = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="content-addressed",
        workflow_instance_id="instance-one",
        generation=1,
        stage="explore",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=context,
    )
    third = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="content-addressed",
        workflow_instance_id="instance-two",
        generation=1,
        stage="explore",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=context,
    )

    assert len({first.task_id, second.task_id, third.task_id}) == 3
    first_descriptor = json.loads(first.descriptor.read_text())
    assert first_descriptor["artifacts"]["model"] == "input/nep.txt"
    assert (
        first.bundle / first_descriptor["artifacts"]["model"]
    ).read_text(encoding="utf-8") == "model-one\n"


def test_label_task_identity_includes_the_resource_manifest_content(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    selected = _write(tmp_path / "selected.xyz")
    manifest = _write(tmp_path / "vasp-resources.json", '{"release":"one"}\n')
    context = StageContext(
        generation=1,
        generation_dir=tmp_path / "generation",
        plan=_plan(),
        artifacts={"selected_input": selected},
        previous_artifacts={},
    )
    config = {
        "training": {},
        "evaluation": {},
        "md": {"spin": False},
        "labeling": {
            "backend": "vasp",
            "resource_path": "/remote/potpaw",
            "potcar_manifest_path": str(manifest),
        },
        "workflow": {},
        "execution": {},
    }
    target = ExecutionTarget(
        "label",
        "slurm",
        host="fixture",
        work_root="/remote/work",
        partition="cpu",
        labeling_resource_path="/remote/potpaw",
    )
    first = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="resource-identity",
        workflow_instance_id="instance",
        generation=1,
        stage="label",
        attempt=1,
        target=target,
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=context,
    )
    manifest.write_text('{"release":"two"}\n', encoding="utf-8")
    second = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="resource-identity",
        workflow_instance_id="instance",
        generation=1,
        stage="label",
        attempt=1,
        target=target,
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=context,
    )

    assert first.task_id != second.task_id
    first_descriptor = json.loads(first.descriptor.read_text())
    bundled_manifest = (
        first.bundle
        / first_descriptor["config"]["labeling"]["potcar_manifest_path"]
    )
    assert bundled_manifest.read_text(encoding="utf-8") == '{"release":"one"}\n'


def test_remote_deploy_atomically_replaces_only_an_incomplete_exact_task(
    tmp_path,
):
    initial = _write(tmp_path / "initial.xyz")
    model = _write(tmp_path / "model.txt")
    remote_root = tmp_path / "remote"
    target = ExecutionTarget(
        "remote",
        "slurm",
        host="fixture",
        work_root="~/remote",
        partition="cpu",
        command=(
            f"env PYTHONPATH={Path(__file__).resolve().parents[1] / 'src'} "
            f"{sys.executable} -m NepTrain.cli.cli"
        ),
    )
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="atomic-deploy",
        workflow_instance_id="instance",
        generation=1,
        stage="explore",
        attempt=1,
        target=target,
        plan=_plan(),
        config={
            "training": {},
            "evaluation": {},
            "md": {"spin": False},
            "labeling": {},
            "workflow": {},
            "execution": {},
        },
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation",
            plan=_plan(),
            artifacts={"model": model},
            previous_artifacts={},
        ),
    )

    class LocalRemoteTransport(ExecutionTransport):
        def run_script(self, script, *arguments, check=False, timeout=60):
            completed = subprocess.run(
                ["bash", "-s", "--", *(str(value) for value in arguments)],
                input=script,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
                env={**os.environ, "HOME": str(tmp_path)},
            )
            if check and completed.returncode:
                raise ExecutionError(completed.stderr)
            return completed

        def copy(self, source, destination, **_kwargs):
            remote_path = Path(str(destination).split(":", 1)[1])
            remote_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, remote_path)
            return subprocess.CompletedProcess([], 0, "", "")

    destination = (
        remote_root / task.workflow_id / "jobs" / task.bundle.name
    )
    destination.mkdir(parents=True)
    (destination / "partial-upload").write_text("incomplete\n")
    transport = LocalRemoteTransport(target)

    assert transport.deploy(task) == str(destination)
    assert (destination / "task.json").read_bytes() == task.descriptor.read_bytes()
    quarantined = list(destination.parent.glob(destination.name + ".incomplete.*"))
    assert len(quarantined) == 1
    assert (quarantined[0] / "partial-upload").is_file()

    # A complete identical bundle is reused without another upload.
    assert transport.deploy(task) == str(destination)

    descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))
    missing = descriptor["files"][0]
    (destination / missing["path"]).unlink()
    assert transport.deploy(task) == str(destination)
    assert _sha256(destination / missing["path"]) == missing["sha256"]
    quarantined = list(destination.parent.glob(destination.name + ".incomplete.*"))
    assert len(quarantined) == 2

    (destination / "task.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ExecutionError, match="conflicts with local"):
        transport.deploy(task)


def test_remote_batch_deploy_uses_one_archive_transfer(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    model = _write(tmp_path / "model.txt")
    remote_root = tmp_path / "remote"
    target = ExecutionTarget(
        "remote",
        "slurm",
        host="fixture",
        work_root="~/remote",
        partition="cpu",
        command=(
            f"env PYTHONPATH={Path(__file__).resolve().parents[1] / 'src'} "
            f"{sys.executable} -m NepTrain.cli.cli"
        ),
    )
    context = StageContext(
        generation=1,
        generation_dir=tmp_path / "generation",
        plan=_plan(),
        artifacts={"model": model},
        previous_artifacts={},
    )
    config = {
        "training": {},
        "evaluation": {},
        "md": {"spin": False},
        "labeling": {},
        "workflow": {},
        "execution": {},
    }
    tasks = [
        build_stage_task(
            tmp_path / "tasks",
            workflow_root=tmp_path,
            workflow_id="batch-deploy",
            workflow_instance_id="instance",
            generation=1,
            stage="explore",
            attempt=attempt,
            target=target,
            plan=_plan(),
            config=config,
            initial_training=initial,
            context=context,
        )
        for attempt in (1, 2)
    ]
    copies = []

    class LocalRemoteTransport(ExecutionTransport):
        def run_script(self, script, *arguments, check=False, timeout=60):
            completed = subprocess.run(
                ["bash", "-s", "--", *(str(value) for value in arguments)],
                input=script,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
                env={**os.environ, "HOME": str(tmp_path)},
            )
            if check and completed.returncode:
                raise ExecutionError(completed.stderr)
            return completed

        def copy(self, source, destination, **_kwargs):
            copies.append((source, destination))
            remote_path = Path(str(destination).split(":", 1)[1])
            remote_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, remote_path)
            return subprocess.CompletedProcess([], 0, "", "")

    transport = LocalRemoteTransport(target)
    deployed = transport.deploy_many(tasks)

    assert len(copies) == 1
    assert deployed == tuple(
        str(remote_root / "batch-deploy" / "jobs" / task.bundle.name)
        for task in tasks
    )
    for task, destination in zip(tasks, deployed, strict=True):
        assert (
            Path(destination) / "task.json"
        ).read_bytes() == task.descriptor.read_bytes()


def test_process_identity_checks_request_untruncated_commands(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append((list(args), kwargs))
        return subprocess.CompletedProcess(args, 0, "controller /long/task/path\n", "")

    monkeypatch.setattr(execution_module.subprocess, "run", fake_run)
    assert execution_module._pid_matches_bundle(123, "/long/task/path")
    assert calls[-1][0] == ["ps", "-ww", "-p", "123", "-o", "command="]
    assert calls[-1][1]["env"]["COLUMNS"] == "10000"

    monkeypatch.setattr(controller_module.subprocess, "run", fake_run)
    assert controller_module._process_matches(456, Path("/long/task/path"))
    assert calls[-1][0] == ["ps", "-ww", "-p", "456", "-o", "command="]
    assert calls[-1][1]["env"]["COLUMNS"] == "10000"


def test_stage_bundle_only_copies_inputs_consumed_by_that_stage(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    validation = _write(tmp_path / "validation.xyz")
    dft_resource = tmp_path / "large-dft-resource"
    _write(dft_resource / "POTCAR", "large resource placeholder\n")
    artifacts = {
        name: _write(tmp_path / "artifacts" / f"{name}.dat")
        for name in (
            "model",
            "training_input",
            "candidates",
            "labeled",
            "training_set",
        )
    }
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="filtered",
        generation=1,
        stage="explore",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config={
            "training": {"initial_path": str(initial)},
            "md": {"structures": str(initial), "spin": False},
            "labeling": {"resource_path": str(dft_resource)},
            "evaluation": {
                "validation_path": str(validation),
                "max_rmse": {"energy_rmse": 1, "force_rmse": 1},
            },
        },
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation",
            plan=_plan(),
            artifacts=artifacts,
            previous_artifacts={},
        ),
    )

    descriptor = json.loads(task.descriptor.read_text())
    assert set(descriptor["artifacts"]) == {"model"}
    assert "resource_path" not in descriptor["config"]["labeling"]
    assert descriptor["initial_training"] is None
    assert "routes" not in descriptor["config"].get("sampling", {})
    assert "validation_path" not in descriptor["config"]["evaluation"]
    assert "initial_path" not in descriptor["config"]["training"]
    assert not (task.bundle / "input" / "initial").exists()
    assert not (task.bundle / "input" / "sampling").exists()
    assert not (task.bundle / "input" / "config" / "evaluation").exists()
    assert not any(path.name == "POTCAR" for path in task.bundle.rglob("*"))


def test_train_stage_bundle_skips_sampling_route_inputs(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    training_config = _write(tmp_path / "nep.in")
    template = _write(tmp_path / "lammps.in", "run {{ steps }}\n")
    structure = _write(tmp_path / "structure.xyz")
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="portable-routes",
        generation=1,
        stage="train",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config={
            "training": {
                "initial_path": str(initial),
                "config_path": str(training_config),
            },
            "sampling": {
                "routes": [
                    {
                        "id": "default",
                        "structures": [str(structure)],
                        "template_path": str(template),
                        "conditions": {
                            "temperature_path": [50],
                            "pressure": 0,
                        },
                        "progression": {
                            "steps": {"smoke_passed": 20},
                            "replicas": {"smoke_passed": 1},
                        },
                    }
                ]
            },
            "md": {"spin": False},
        },
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation",
            plan=_plan(),
            artifacts={},
            previous_artifacts={},
        ),
    )

    descriptor = json.loads(task.descriptor.read_text())
    assert "routes" not in descriptor["config"]["sampling"]
    assert (task.bundle / descriptor["initial_training"]).read_text() == "fixture\n"
    assert not (task.bundle / "input" / "sampling").exists()


def test_remote_stage_bundle_carries_only_activated_model_across_generations(
    tmp_path,
):
    initial = _write(tmp_path / "initial.xyz")
    validation = _write(tmp_path / "validation.xyz")
    training_config = _write(tmp_path / "nep.in")
    current = {
        name: _write(tmp_path / "current" / f"{name}.dat")
        for name in (
            "training_input",
            "training_set",
            "model",
            "checkpoint",
            "labeled",
            "retrained_model",
            "retrained_checkpoint",
            "retraining_decision",
            "model_lineage",
            "scenario_plan",
            "acquisition_signals",
            "selection_result",
            "md_attempts",
        )
    }
    config = {
        "training": {
            "initial_path": str(initial),
            "config_path": str(training_config),
        },
        "md": {"spin": False},
        "evaluation": {
            "validation_path": str(validation),
            "max_rmse": {"energy_rmse": 1, "force_rmse": 1},
        },
    }
    evaluate_task = build_stage_task(
        tmp_path / "evaluate-tasks",
        workflow_root=tmp_path,
        workflow_id="activation",
        generation=1,
        stage="evaluate",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation-1",
            plan=_plan(),
            artifacts=current,
            previous_artifacts={},
        ),
    )
    evaluate_descriptor = json.loads(
        evaluate_task.descriptor.read_text()
    )
    assert set(evaluate_descriptor["artifacts"]) == set(current)
    assert evaluate_descriptor["artifacts"]["model"] == "input/nep.dat"
    assert (
        evaluate_descriptor["artifacts"]["retrained_model"]
        == "input/candidate-nep.dat"
    )
    assert (
        evaluate_descriptor["artifacts"]["training_input"]
        == "input/base-train.dat"
    )
    assert (
        evaluate_descriptor["artifacts"]["training_set"]
        == "input/train.dat"
    )

    v3_context = StageContext(
        generation=1,
        generation_dir=tmp_path / "generation-v3",
        plan=_plan(),
        artifacts=current,
        previous_artifacts={},
        generation_kind="acquisition",
        stage_sequence=ACTIVE_LEARNING_V3_ACQUISITION_STAGES,
        stage_input={
            "generation_kind": "acquisition",
            "generation_protocol": ACTIVE_LEARNING_V3_PROTOCOL,
            "stage_sequence": list(ACTIVE_LEARNING_V3_ACQUISITION_STAGES),
        },
    )
    v3_descriptors = {}
    for stage in ("validate", "evaluate", "update"):
        task = build_stage_task(
            tmp_path / f"{stage}-tasks-v3",
            workflow_root=tmp_path,
            workflow_id="activation-v3",
            generation=1,
            stage=stage,
            attempt=1,
            target=ExecutionTarget("local", "process"),
            plan=_plan(),
            config=config,
            initial_training=initial,
            context=v3_context,
        )
        v3_descriptors[stage] = json.loads(task.descriptor.read_text())

    assert set(v3_descriptors["validate"]["artifacts"]) == set(current)
    assert tuple(
        v3_descriptors["validate"]["stage_input"]["stage_sequence"]
    ) == ACTIVE_LEARNING_V3_ACQUISITION_STAGES
    assert set(v3_descriptors["evaluate"]["artifacts"]) == {
        "labeled",
        "model",
    }
    assert {
        "training_input",
        "labeled",
        "model",
        "acquisition_signals",
    }.issubset(v3_descriptors["update"]["artifacts"])
    assert (
        v3_descriptors["validate"]["config"]["evaluation"]["validation_path"]
        == "input/config/evaluation/validation_path.xyz"
    )
    assert "validation_path" not in v3_descriptors["evaluate"]["config"].get(
        "evaluation", {}
    )

    previous = {
        "training_set": current["training_set"],
        "activated_model": _write(
            tmp_path / "previous" / "activated-model.dat"
        ),
        "activated_checkpoint": _write(
            tmp_path / "previous" / "activated-checkpoint.dat"
        ),
        "active_model_lineage": _write(
            tmp_path / "previous" / "active-model-lineage.json",
            "{}\n",
        ),
        "retrained_model": current["retrained_model"],
        "model_lineage": current["model_lineage"],
    }
    train_task = build_stage_task(
        tmp_path / "train-tasks",
        workflow_root=tmp_path,
        workflow_id="activation",
        generation=2,
        stage="train",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=GenerationPlan(
            generation=2,
            seed=8,
            max_selected=2,
        ),
        config=config,
        initial_training=initial,
        context=StageContext(
            generation=2,
            generation_dir=tmp_path / "generation-2",
            plan=GenerationPlan(
                generation=2,
                seed=8,
                max_selected=2,
            ),
            artifacts={},
            previous_artifacts=previous,
        ),
    )
    train_descriptor = json.loads(train_task.descriptor.read_text())
    assert train_descriptor["initial_training"] is None
    assert "config_path" not in train_descriptor["config"]["training"]
    assert not (train_task.bundle / "input" / "initial").exists()
    assert set(train_descriptor["previous_artifacts"]) == {
        "training_set",
        "activated_model",
        "activated_checkpoint",
        "active_model_lineage",
    }

    # New training bundles own activation and therefore carry diagnostic inputs.
    train_task = build_stage_task(
        tmp_path / "v4-train-tasks",
        workflow_root=tmp_path,
        workflow_id="activation-v4",
        generation=1,
        stage="train",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config=config,
        initial_training=initial,
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation-v4",
            plan=_plan(),
            artifacts={},
            previous_artifacts={},
            generation_kind="acquisition",
            stage_sequence=ACTIVE_LEARNING_ACQUISITION_STAGES,
            stage_input={"generation_kind": "acquisition"},
        ),
    )
    descriptor = json.loads(train_task.descriptor.read_text())
    diagnostic_path = descriptor["config"]["evaluation"]["validation_path"]
    assert (train_task.bundle / diagnostic_path).read_bytes() == validation.read_bytes()


def test_adaptive_followup_train_bundle_keeps_training_config(tmp_path):
    initial = _write(tmp_path / "initial.xyz")
    training_config = _write(tmp_path / "nep.in")
    previous_training = _write(tmp_path / "previous-train.xyz")
    response = _write(tmp_path / "references.xyz")
    supplement = _write(tmp_path / "extra.xyz")
    previous_model = _write(tmp_path / "previous-nep.txt")
    plan = GenerationPlan(2, 8, 2)
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="adaptive-train",
        generation=2,
        stage="train",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=plan,
        config={
            "training": {"config_path": str(training_config),
                         "response_path": str(response), "supplement_path": str(supplement)},
            "sampling": {},
            "md": {"spin": False},
            "labeling": {},
            "workflow": {},
            "execution": {},
        },
        initial_training=initial,
        context=StageContext(
            generation=2,
            generation_dir=tmp_path / "generation-2",
            plan=plan,
            artifacts={},
            previous_artifacts={
                "training_set": previous_training,
                "activated_model": previous_model,
            },
            generation_kind="finalization",
            stage_sequence=("train", "evaluate"),
            stage_input={
                "generation_kind": "finalization",
                "generation_protocol": "adaptive_v2",
            },
        ),
    )

    descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))

    assert descriptor["stage_input"]["generation_kind"] == "finalization"
    assert descriptor["config"]["training"]["config_path"].startswith(
        "input/config/training/config_path"
    )
    for key, source in (("response_path", response), ("supplement_path", supplement)):
        bundled = task.bundle / descriptor["config"]["training"][key]
        assert bundled != source
        assert bundled.read_bytes() == source.read_bytes()
    assert set(descriptor["previous_artifacts"]) == {
        "training_set",
        "activated_model",
    }


def test_stage_result_rejects_paths_outside_the_bundle(tmp_path):
    outside = _write(tmp_path / "outside.dat")
    model = _write(tmp_path / "model.dat")
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="path-safety",
        generation=1,
        stage="explore",
        attempt=1,
        target=ExecutionTarget("local", "process"),
        plan=_plan(),
        config={
            "training": {},
            "evaluation": {},
            "md": {"spin": False},
            "labeling": {},
            "workflow": {},
            "execution": {},
        },
        initial_training=_write(tmp_path / "initial.xyz"),
        context=StageContext(
            generation=1,
            generation_dir=tmp_path / "generation",
            plan=_plan(),
            artifacts={"model": model},
            previous_artifacts={},
        ),
    )
    descriptor = json.loads(task.descriptor.read_text())
    (task.bundle / "result.json").write_text(
        json.dumps(
            {
                "protocol": "neptrain.stage-result.v3",
                "task_id": task.task_id,
                "task_spec_sha256": descriptor["spec_sha256"],
                "workflow_id": task.workflow_id,
                "workflow_instance_id": descriptor["identity"][
                    "workflow_instance_id"
                ],
                "generation": task.generation,
                "stage": task.stage,
                "plan_sha256": descriptor["identity"]["plan_sha256"],
                "artifacts": {
                    "model": {
                        "path": "../outside.dat",
                        "sha256": _sha256(outside),
                        "size": outside.stat().st_size,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ExecutionError, match="inside the task bundle"):
        load_stage_result(task.bundle)


_STAGE_ARTIFACTS = {
    "train": ("training_input", "model"),
    "explore": ("candidates",),
    "select": ("selected_input", "selection_result"),
    "label": ("labeled", "label_provenance"),
    "diagnose": ("acquisition_signals",),
    "merge": ("training_set",),
    "retrain": ("retrained_model",),
    "evaluate": ("signals", "activated_model"),
}


class ImmediateExecutor:
    def __init__(self, target, launches):
        self.target = target
        self.launches = launches

    def launch(self, task):
        self.launches.append((task.stage, task.target))
        result_root = task.bundle / "output" / "artifacts"
        artifacts = {}
        descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))
        names = _STAGE_ARTIFACTS[task.stage]
        if task.stage == "explore":
            names = ("candidates", "md_attempts", "scenario_plan")
        for name in names:
            filename = (
                f"{name}.xyz"
                if name in {"candidates", "selected_input", "labeled"}
                else f"{name}.json"
            )
            path = result_root / name / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == "candidates":
                route = descriptor["identity"]["sampling_routes"][0]
                frame = Atoms("Fe", positions=[[0.01, 0.0, 0.0]])
                frame.info.update(
                    route_id=route["route_id"],
                    route_fingerprint=route["route_fingerprint"],
                )
                ase_write(path, frame, format="extxyz")
            elif name == "selected_input":
                ase_write(
                    path,
                    [
                        Atoms("Fe", positions=[[0.01 * index, 0.0, 0.0]])
                        for index in range(1, 4)
                    ],
                    format="extxyz",
                )
            elif name == "labeled":
                source = task.bundle / descriptor["artifacts"]["selected_input"]
                frames = ase_read(source, index=":")
                for frame in frames:
                    frame.info[INPUT_STRUCTURE_ID_KEY] = structure_id(frame)
                    frame.info["virial"] = np.zeros((3, 3))
                    frame.calc = SinglePointCalculator(
                        frame,
                        energy=-1.0,
                        forces=[[0.0, 0.0, 0.0]],
                    )
                ase_write(
                    path,
                    frames,
                    format="extxyz",
                )
            elif name == "label_provenance":
                path.write_text(
                    json.dumps(
                        {
                            "version": 1,
                            "backend": descriptor["config"]["labeling"][
                                "backend"
                            ],
                            "origin": "development",
                        }
                    ),
                    encoding="utf-8",
                )
            elif name == "md_attempts":
                model_path = task.bundle / descriptor["artifacts"]["model"]
                path.write_text(
                    json.dumps(
                        {
                            "version": 2,
                            "model_sha256": _sha256(model_path),
                            "routes": [],
                            "attempts": [{"completed": True}],
                        }
                    ),
                    encoding="utf-8",
                )
            elif name == "scenario_plan":
                model_path = task.bundle / descriptor["artifacts"]["model"]
                path.write_text(
                    json.dumps(
                        {
                            "version": 3,
                            "model_id": _sha256(model_path),
                            "routes": [],
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                _write(path, name + "\n")
            artifacts[name] = {
                "path": str(path.relative_to(task.bundle)),
                "sha256": _sha256(path),
                "size": path.stat().st_size,
            }
        if task.stage == "evaluate":
            metrics = {"accepted": True, "workflow_converged": True}
        elif task.stage == "label":
            metrics = {
                "backend": descriptor["config"]["labeling"]["backend"],
                "labeled_count": len(
                    ase_read(
                        task.bundle / descriptor["artifacts"]["selected_input"],
                        index=":",
                    )
                ),
            }
        else:
            metrics = {}
        (task.bundle / "result.json").write_text(
            json.dumps(
                {
                    "protocol": "neptrain.stage-result.v3",
                    "task_id": task.task_id,
                    "task_spec_sha256": descriptor["spec_sha256"],
                    "workflow_id": task.workflow_id,
                    "workflow_instance_id": descriptor["identity"][
                        "workflow_instance_id"
                    ],
                    "generation": task.generation,
                    "stage": task.stage,
                    "plan_sha256": descriptor["identity"]["plan_sha256"],
                    "artifacts": artifacts,
                    "metrics": metrics,
                }
            ),
            encoding="utf-8",
        )
        return ExecutionHandle(
            task.task_id,
            task.target,
            "process",
            f"fake-{len(self.launches)}",
            str(task.bundle),
        )

    def inspect(self, _handle):
        return ExecutionStatus("completed")

    def collect(self, handle):
        return Path(handle.local_bundle)


def _controller_inputs(tmp_path: Path):
    initial = _write_labeled(tmp_path / "initial.xyz")
    _write(tmp_path / "nep.in")
    ase_write(
        tmp_path / "structures.xyz",
        Atoms("Fe", positions=[[0.0, 0.0, 0.0]]),
        format="extxyz",
    )
    _write(tmp_path / "lammps.in", "run {{ steps }}\n")
    _write_labeled(tmp_path / "validation.xyz")
    config = _write(
        tmp_path / "project.yaml",
        """
schema_version: 8
training:
  backend: gpumd
  initial_path: ./initial.xyz
  config_path: ./nep.in
md:
  backend: lammps
  spin: false
sampling:
  routes:
    - id: default
      structures: [./structures.xyz]
      template_path: ./lammps.in
      conditions:
        temperature_path: [300]
        production_temperatures: [300]
        pressure: 0
      progression:
        steps:
          smoke_passed: 2
          short_stable: 8
          long_stable: 32
          production_ready: 128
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
    max_selected: 2
    novelty: auto
labeling:
  backend: toy
evaluation:
  validation_path: ./validation.xyz
  max_rmse:
    energy_rmse: 1
    force_rmse: 1
workflow:
  id: controller-test
  max_model_generations: 1
execution:
  poll_interval: 0.2
  stage_targets:
    training: gpu
    sampling: md
    labeling: label
    analysis: cpu
  sampling_route_targets: {}
  targets:
    gpu: {executor: process}
    md: {executor: process}
    label: {executor: process}
    cpu: {executor: process}
""",
    )
    return config, initial


def test_controller_uses_reserved_plan_only_after_acquisition_requests_finalization(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "  max_model_generations: 1\n",
            (
                "  max_model_generations: 1\n"
                "  convergence:\n"
                "    acquisition_min_r2:\n"
                "      energy_r2: 0.95\n"
                "      force_r2: 0.95\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    plan = GenerationPlan(**json.loads(preparation.plans[0].read_text()))
    record = {
        "plan_sha256": plan.sha256,
        "kind": "acquisition",
        "stage_sequence": list(ACTIVE_LEARNING_ACQUISITION_STAGES),
        "stages": {
            "update": {
                "artifacts": {},
                "metrics": {
                    "accepted": True,
                    "generation_disposition": "continue",
                    "workflow_converged": False,
                },
            }
        },
        "accepted": True,
        "complete": True,
    }
    workspace.ledger.write_text(
        json.dumps(
            {
                "version": 1,
                "workflow_id": preparation.workflow_id,
                "generations": {"1": record},
            }
        ),
        encoding="utf-8",
    )
    controller = PersistentController(preparation.output_dir)

    assert controller._next() is None
    assert controller.state["state"] == "budget_exhausted"

    record["stages"]["update"]["metrics"][
        "generation_disposition"
    ] = "finalize"
    workspace.ledger.write_text(
        json.dumps(
            {
                "version": 1,
                "workflow_id": preparation.workflow_id,
                "generations": {"1": record},
            }
        ),
        encoding="utf-8",
    )
    controller.state["state"] = "idle"
    controller.generation_controller.stage_context = (
        lambda _plan: ("train", "finalization-context")
    )

    next_work = controller._next()

    assert next_work is not None
    assert next_work[0].generation == 2
    assert next_work[1:] == ("train", "finalization-context")


@pytest.mark.parametrize("activation_stage", ["train", "validate"])
def test_controller_completes_from_saved_finalization_metrics(tmp_path, activation_stage):
    config, initial = _controller_inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "  max_model_generations: 1\n",
            (
                "  max_model_generations: 1\n"
                "  convergence:\n"
                "    acquisition_min_r2:\n"
                "      energy_r2: 0.95\n"
                "      force_r2: 0.95\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    plans = [
        GenerationPlan(**json.loads(path.read_text()))
        for path in preparation.plans
    ]
    workspace.ledger.write_text(
        json.dumps(
            {
                "version": 1,
                "workflow_id": preparation.workflow_id,
                "generations": {
                    "1": {
                        "plan_sha256": plans[0].sha256,
                        "kind": "acquisition",
                        "stage_sequence": list(
                            ACTIVE_LEARNING_ACQUISITION_STAGES
                        ),
                        "stages": {
                            "update": {
                                "artifacts": {},
                                "metrics": {
                                    "accepted": True,
                                    "generation_disposition": "finalize",
                                },
                            }
                        },
                        "accepted": True,
                        "complete": True,
                    },
                    "2": {
                        "plan_sha256": plans[1].sha256,
                        "kind": "finalization",
                        "stage_sequence": ["train"] if activation_stage == "train" else ["train", "validate"],
                        "stages": {
                            activation_stage: {
                                "artifacts": {},
                                "metrics": {
                                    "accepted": True,
                                    "workflow_converged": True,
                                },
                            }
                        },
                        "accepted": True,
                        "complete": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    controller = PersistentController(preparation.output_dir)

    assert controller._next() is None
    assert controller.state["state"] == "complete"
    assert controller.state["completed_generation"] == 2
    assert "generation 2" in controller.state["reason"]


def test_run_controller_scopes_stop_event_and_restores_signal_handlers(
    tmp_path: Path, monkeypatch
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    previous_handlers = {
        signal.SIGTERM: object(),
        signal.SIGINT: object(),
    }
    installed_handlers = {}
    signal_calls = []

    monkeypatch.setattr(
        controller_module.signal,
        "getsignal",
        lambda signum: previous_handlers[signum],
    )

    def record_signal(signum, handler):
        signal_calls.append((signum, handler))
        if callable(handler):
            installed_handlers[signum] = handler
        return previous_handlers[signum]

    monkeypatch.setattr(controller_module.signal, "signal", record_signal)

    def request_stop_on_first_tick(_controller, *, should_stop=None):
        assert should_stop is not None
        # An intentional stop is announced by the marker written by
        # stop_controller(); the signal alone means an external termination.
        workspace = WorkflowWorkspace.locate(preparation.output_dir)
        (workspace.internal_dir / controller_module.STOP_REQUEST_NAME).write_text(
            "requested\n", encoding="utf-8"
        )
        installed_handlers[signal.SIGTERM](signal.SIGTERM, None)
        return ControllerTick("running")

    monkeypatch.setattr(
        PersistentController,
        "tick",
        request_stop_on_first_tick,
    )

    assert run_controller(preparation.output_dir, poll_interval=0.2) == 0

    state = json.loads(
        WorkflowWorkspace.locate(
            preparation.output_dir
        ).controller_file.read_text(encoding="utf-8")
    )
    assert state["state"] == "stopped"
    assert state["reason"] == "controller stopped by user"
    assert signal_calls[-2:] == [
        (signal.SIGTERM, previous_handlers[signal.SIGTERM]),
        (signal.SIGINT, previous_handlers[signal.SIGINT]),
    ]
    assert not WorkflowWorkspace.locate(
        preparation.output_dir
    ).controller_pid.exists()


def test_stop_controller_records_an_intentional_stop_request(tmp_path, monkeypatch):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    workspace.controller_pid.write_text("4242\n", encoding="utf-8")
    signals: list[tuple[int, int]] = []

    monkeypatch.setattr(
        controller_module, "controller_running", lambda _root: not signals
    )
    monkeypatch.setattr(
        controller_module, "_process_matches", lambda _pid, _root: True
    )
    monkeypatch.setattr(
        controller_module.os,
        "kill",
        lambda pid, signum: signals.append((pid, signum)),
    )

    stop_controller(preparation.output_dir)

    marker = workspace.internal_dir / controller_module.STOP_REQUEST_NAME
    assert marker.is_file()
    assert signals == [(4242, signal.SIGTERM)]


def test_external_signal_stop_is_reported(tmp_path, monkeypatch):
    """A SIGTERM without a stop request comes from outside the workflow."""

    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    previous_handlers = {signal.SIGTERM: object(), signal.SIGINT: object()}
    installed_handlers = {}

    monkeypatch.setattr(
        controller_module.signal, "getsignal", lambda signum: previous_handlers[signum]
    )

    def record_signal(signum, handler):
        if callable(handler):
            installed_handlers[signum] = handler
        return previous_handlers[signum]

    monkeypatch.setattr(controller_module.signal, "signal", record_signal)

    events: list[tuple[str, str]] = []

    class RecordingNotifier:
        def observe(self, **_kwargs):
            return None

        def enqueue(self, event):
            events.append((event.event_id, event.text))

        def close(self):
            return None

    monkeypatch.setattr(
        "NepTrain.core.notifications.build_workflow_notifier",
        lambda *_args, **_kwargs: RecordingNotifier(),
    )

    def request_stop_on_first_tick(_controller, *, should_stop=None):
        installed_handlers[signal.SIGTERM](signal.SIGTERM, None)
        return ControllerTick("running")

    monkeypatch.setattr(PersistentController, "tick", request_stop_on_first_tick)

    assert run_controller(preparation.output_dir, poll_interval=0.2) == 1

    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    state = json.loads(workspace.controller_file.read_text(encoding="utf-8"))
    assert state["state"] == "stopped"
    assert "external signal" in state["reason"]
    assert "SIGTERM" in state["reason"]
    assert any("external signal" in text for _, text in events)


def test_transient_controller_fault_is_retried_in_place(tmp_path, monkeypatch):
    """A non-transport fault must not end a multi-day run."""

    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    attempts = {"count": 0}

    def flaky_tick(_controller, *, should_stop=None):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("transient storage hiccup")
        return ControllerTick("complete")

    monkeypatch.setattr(PersistentController, "tick", flaky_tick)

    assert run_controller(preparation.output_dir, poll_interval=0.2) == 0
    assert attempts["count"] == 3

    state = json.loads(
        WorkflowWorkspace.locate(
            preparation.output_dir
        ).controller_file.read_text(encoding="utf-8")
    )
    # The stubbed tick never writes a workflow state, so only the retry
    # bookkeeping is asserted here: the controller survived and reset it.
    assert not state.get("internal_failures")
    assert not state.get("last_internal_error")


def test_internal_faults_beyond_the_limit_fail_loudly(tmp_path, monkeypatch):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")

    def always_broken(_controller, *, should_stop=None):
        raise RuntimeError("permanent controller fault")

    monkeypatch.setattr(PersistentController, "tick", always_broken)

    with pytest.raises(RuntimeError, match="permanent controller fault"):
        run_controller(preparation.output_dir, poll_interval=0.2)

    state = json.loads(
        WorkflowWorkspace.locate(
            preparation.output_dir
        ).controller_file.read_text(encoding="utf-8")
    )
    assert state["state"] == "failed"
    assert "permanent controller fault" in state["reason"]


def test_notification_failure_never_changes_controller_result(
    tmp_path: Path,
    monkeypatch,
    capsys,
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")

    class BrokenNotifier:
        def observe(self, **_kwargs):
            raise RuntimeError("intentional notification failure")

        def close(self):
            raise RuntimeError("intentional close failure")

    monkeypatch.setattr(
        "NepTrain.core.notifications.build_workflow_notifier",
        lambda *_args, **_kwargs: BrokenNotifier(),
    )
    monkeypatch.setattr(
        PersistentController,
        "tick",
        lambda *_args, **_kwargs: ControllerTick("complete"),
    )

    assert run_controller(preparation.output_dir, poll_interval=0.2) == 0
    assert "intentional notification failure" in capsys.readouterr().err


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_group_submission_checks_stop_between_parallel_launch_batches(
    tmp_path: Path,
):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "labeling:\n  backend: toy\n",
            (
                "labeling:\n"
                "  backend: vasp\n"
                "  input_path: ./INCAR\n"
                "  resource_path: ./potpaw\n"
                "  potcar_manifest_path: ./vasp-resources.json\n"
                "  structures_per_job: 1\n"
                "  max_concurrent: 20\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class ManySelectedExecutor(ImmediateExecutor):
        def launch(self, task):
            handle = super().launch(task)
            if task.stage != "select":
                return handle
            result_path = task.bundle / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            record = result["artifacts"]["selected_input"]
            selected = task.bundle / record["path"]
            ase_write(
                selected,
                [
                    Atoms("Fe", positions=[[0.01 * index, 0.0, 0.0]])
                    for index in range(1, 11)
                ],
                format="extxyz",
            )
            record["sha256"] = _sha256(selected)
            record["size"] = selected.stat().st_size
            result_path.write_text(json.dumps(result), encoding="utf-8")
            return handle

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ManySelectedExecutor(target, launches),
    )

    for _ in range(20):
        controller.tick(
            should_stop=lambda: sum(
                stage == "label" for stage, _ in launches
            )
            >= 4
        )
        current = controller.state.get("current") or {}
        if current.get("stage") == "label":
            break
    else:
        raise AssertionError("controller did not reach label submission")

    label_launches = [item for item in launches if item[0] == "label"]
    assert len(current["tasks"]) == 10
    assert len(label_launches) == 4
    assert sum(bool(item.get("handle")) for item in current["tasks"]) == 4
    controller.tick(should_stop=lambda: True)
    assert len([item for item in launches if item[0] == "label"]) == 4


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_grouped_stages_use_bulk_launch_and_collection_when_supported(
    tmp_path: Path,
):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "labeling:\n  backend: toy\n",
            (
                "labeling:\n"
                "  backend: vasp\n"
                "  input_path: ./INCAR\n"
                "  resource_path: ./potpaw\n"
                "  potcar_manifest_path: ./vasp-resources.json\n"
                "  structures_per_job: 1\n"
                "  max_concurrent: 20\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    bulk_launches = []
    bulk_inspections = []
    bulk_collections = []

    class BulkImmediateExecutor(ImmediateExecutor):
        def launch_many(self, tasks):
            bulk_launches.append(
                [(task.stage, task.task_id) for task in tasks]
            )
            return tuple(self.launch(task) for task in tasks)

        def collect_many(self, handles):
            bulk_collections.append(
                [Path(handle.local_bundle).name for handle in handles]
            )
            return tuple(self.collect(handle) for handle in handles)

        def inspect_many(self, handles):
            bulk_inspections.append(
                [Path(handle.local_bundle).name for handle in handles]
            )
            return tuple(self.inspect(handle) for handle in handles)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: BulkImmediateExecutor(
            target,
            launches,
        ),
    )
    for _ in range(40):
        tick = controller.tick()
        if tick.state in {"complete", "converged"}:
            break
    else:
        raise AssertionError("controller did not complete the bulk fixture")

    label_launch = next(
        batch
        for batch in bulk_launches
        if batch and batch[0][0] == "label"
    )
    assert len(label_launch) == 3
    assert any(
        len(batch) == 3
        and all(name.startswith("g0001-label-") for name in batch)
        for batch in bulk_inspections
    ), bulk_inspections
    assert any(
        len(batch) == 3
        and all(name.startswith("g0001-label-") for name in batch)
        for batch in bulk_collections
    ), bulk_collections


@pytest.fixture
def slurm_workflow(tmp_path, monkeypatch, legacy_workflow_protocol, request):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    resources, _ = _write_vasp_resources(tmp_path)
    remote = tmp_path / "remote"
    text = config.read_text().replace(
        "labeling:\n  backend: toy\n",
        "labeling:\n  backend: vasp\n  input_path: ./INCAR\n"
        "  resource_path: ./potpaw\n  potcar_manifest_path: ./vasp-resources.json\n"
        "  max_concurrent: 2\n",
    ).replace(
        "    label: {executor: process}",
        f"    label: {{executor: slurm, host: login, work_root: {remote}, "
        f"partition: cpu, labeling_resource_path: {resources}, cpus_per_task: 4}}",
    )
    mode = getattr(request, "param", "label")
    if mode in {"explore", "packed"}:
        cells = (4.0, 4.2, 4.4) if mode == "packed" else (4.0, 4.2)
        ase_write(
            tmp_path / "structures.xyz",
            [Atoms("Fe", cell=[a] * 3, pbc=True) for a in cells],
            format="extxyz",
        )
        start = text.index("    - id: default\n")
        stop = text.index("  candidate_pool:")
        route = text[start:stop].replace("id: default", "id: a-local").replace(
            "./structures.xyz", "./local.xyz",
        )
        ase_write(tmp_path / "local.xyz", Atoms("Fe"), format="extxyz")
        text = (text[:stop] + route + text[stop:]).replace(
            "  sampling_route_targets: {}",
            "  sampling_route_targets: {a-local: md-local}",
        ).replace(
            "    md: {executor: process}",
            f"    md: {{executor: slurm, host: login, work_root: {remote}, "
            "partition: DSPRHBM, qos: huge-cpu, cpus_per_task: 1, "
            "directives: [--ntasks=4]}\n    md-local: {executor: process}",
        )
    if mode == "packed":
        text = text.replace("cpus_per_task: 1, directives: [--ntasks=4]",
                            "gpus_per_node: 1, tasks_per_job: 2, mpi_ranks: 4")
    config.write_text(text)
    prep = prepare_workflow(config, initial, tmp_path / "workflow")
    scheduler = tmp_path / "scheduler"
    bin_dir = tmp_path / "bin"
    scheduler.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SCHEDULER", str(scheduler))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    for filename in ("queue", "account", "queue_names", "account_names", "submissions", "cancelled"):
        _write(scheduler / filename, "")
    commands = {
        "sbatch": r"""
printf '%s\n' "$PWD" >> "$FAKE_SCHEDULER/submissions"
if [ -f "$FAKE_SCHEDULER/throttle" ]; then
  cat "$FAKE_SCHEDULER/throttle" >&2
  exit 1
fi
count=$(wc -l < "$FAKE_SCHEDULER/submissions")
printf '%s;testcluster\n' "$((100 + count))"
""",
        "squeue": r"""
case "$*" in
  *--name*) cat "$FAKE_SCHEDULER/queue_names" ;;
  *'%i|%T|%N'*|*'%A|%T|%N'*) cat "$FAKE_SCHEDULER/queue" ;;
esac
""",
        "sacct": r"""
case "$*" in
  *'JobID%64,JobName%64'*) cat "$FAKE_SCHEDULER/account_names" ;;
  *'JobID%64,State,ExitCode'*|*'JobIDRaw,State,ExitCode'*) cat "$FAKE_SCHEDULER/account" ;;
esac
""",
        "scancel": r"""
printf '%s\n' "$@" >> "$FAKE_SCHEDULER/cancelled"
for job in "$@"; do
  printf '%s|CANCELLED|0:0\n' "$job" >> "$FAKE_SCHEDULER/account"
done
: > "$FAKE_SCHEDULER/queue"
""",
        "neptrain": r"""
[ "$1" = stage-worker ]
[ "$PWD" = "$2" ]
echo "worker: $OMP_NUM_THREADS"
""",
    }
    for name, body in commands.items():
        _write(bin_dir / name, "#!/bin/bash\nset -e\n" + body).chmod(0o755)

    network = {"lose_reply": False, "lose_receipt": False, "fail_before_claim": False}
    immediate = ImmediateExecutor(None, [])

    def ssh(args, **kwargs):
        assert args[0] == "ssh"
        command = args[args.index("bash"):]
        if network["fail_before_claim"] and command[-1] == "submit":
            network["fail_before_claim"] = False
            return subprocess.CompletedProcess(args, 255, "", "connection lost")
        completed = subprocess.run(command, **kwargs)
        if network["lose_reply"] and command[-1] == "submit":
            assert completed.returncode == 0 and completed.stdout == "JOB 101\n"
            if network["lose_receipt"]:
                (Path(command[-3]) / "receipt").unlink()
            network["lose_reply"] = False
            return subprocess.CompletedProcess(args, 255, "", "connection lost")
        return completed

    def factory(target):
        if target.executor != "slurm":
            return immediate
        executor = SlurmExecutor(target, runner=ssh)

        def deploy(tasks, *, resolved_root=None):
            bundles = []
            for task in tasks:
                bundle = Path(resolved_root) / task.workflow_id / "jobs" / task.bundle.name
                bundle.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(task.bundle, bundle, dirs_exist_ok=True)
                bundles.append(str(bundle))
            return tuple(bundles)

        executor.transport.deploy_many = deploy
        executor.collect_many = lambda handles: tuple(immediate.collect(handle) for handle in handles)
        executor.collect = immediate.collect
        executor.collect_failure = immediate.collect
        return executor

    def open_controller():
        return PersistentController(prep.output_dir, executor_factory=factory)

    return prep, scheduler, network, factory, open_controller


def _advance_to_label(controller):
    for _ in range(20):
        controller.tick()
        current = controller.state.get("current") or {}
        if current.get("stage") == "label":
            return current
    pytest.fail("controller did not reach DFT submission")


def _lower_label_limit(controller):
    project = controller.workspace.project_file
    project.write_text(project.read_text().replace("max_concurrent: 2", "max_concurrent: 1"))


@pytest.mark.parametrize("slurm_workflow", ["explore"], indirect=True)
def test_resume_md_array_reuses_receipt_and_retries_only_failed_trajectory(
    slurm_workflow, monkeypatch,
):
    prep, scheduler, network, _, open_controller = slurm_workflow
    network["lose_reply"] = True
    controller = open_controller()
    controller.tick()
    with pytest.raises(ExecutionError, match="returned no receipt: connection lost"):
        controller.tick()

    current = controller.state["current"]
    local, first, second = current["tasks"]
    assert local["target"] == "md-local"
    assert current["pending_explore_submission"]["task_ids"] == [first["task_id"], second["task_id"]]
    assert not any(item["handle"] for item in current["tasks"])
    assert first["scenario_attempt_id"] != second["scenario_attempt_id"]
    journal = Path((scheduler / "submissions").read_text().strip())
    script = (journal / "submit.sh").read_text()
    for header in ("--array=0-1", "--partition=DSPRHBM", "--qos=huge-cpu", "--ntasks=4", "--cpus-per-task=1"):
        assert f"#SBATCH {header}\n" in script
    assert "--gpus" not in script

    def start(*_args, **_kwargs):
        open_controller().tick()
        return 0

    monkeypatch.setattr(controller_module, "start_controller", start)
    assert resume_workflow(prep.output_dir, foreground=True).action == "resume"
    controller = open_controller()
    local, first, second = controller.state["current"]["tasks"]
    assert [task["handle"]["execution_id"] for task in (first, second)] == ["101_0", "101_1"]
    assert (scheduler / "submissions").read_text().splitlines() == [str(journal)]

    _write(scheduler / "queue", "101_0|PENDING|\n101_1|PENDING|\n")
    controller.tick()
    local, first, second = controller.state["current"]["tasks"]
    assert local["handle"]["executor"] == "process"
    old_task_id = second["task_id"]
    ImmediateExecutor(None, []).launch(
        StageTask(first["task_id"], controller.workflow_id, 1, "explore",
                  first["target"], Path(first["bundle"]))
    )
    _write(scheduler / "queue", "")
    _write(scheduler / "account", "101_0|COMPLETED|0:0\n101_1|NODE_FAIL|1:0\n")
    assert controller.tick().state == "failed"
    local, first, second = controller.state["current"]["tasks"]
    assert all(item["collected_bundle"] for item in (local, first))
    assert second["failure_kind"] == "node_failure"
    controller.retry()
    controller.tick()
    local, first, second = controller.state["current"]["tasks"]
    assert all(item["collected_bundle"] for item in (local, first))
    assert first["handle"]["execution_id"] == "101_0"
    assert second["task_id"] != old_task_id
    assert second["handle"]["execution_id"] == "102"
    assert second["retry_history"][-1]["handle"]["execution_id"] == "101_1"


@pytest.mark.parametrize("slurm_workflow", ["packed"], indirect=True)
def test_packed_md_dispatch_and_partial_failure_recovery(slurm_workflow):
    _, scheduler, network, _, open_controller = slurm_workflow
    controller = open_controller()
    controller.tick()
    network["lose_reply"] = True
    with pytest.raises(ExecutionError, match="returned no receipt"):
        controller.tick()
    controller = open_controller()
    controller.tick()
    _, *tasks = controller.state["current"]["tasks"]
    assert [item["handle"]["execution_id"] for item in tasks] == ["101_0", "101_0", "101_1"]
    journal, = (scheduler / "submissions").read_text().splitlines()
    script = Path(journal) / "submit.sh"
    assert "#SBATCH --array=0-1" in script.read_text()
    bundles = [Path(item["handle"]["remote_bundle"]) for item in tasks]
    for bundle in bundles:
        spec = json.loads((bundle / "task.json").read_text())
        assert spec["stage_input"]["mpi_ranks"] == 4
        assert spec["config"]["md"]["inference_backend"] == "cpu"

    bin_dir = scheduler.parent / "bin"
    _write(bin_dir / "python3", "#!/bin/sh\necho 2,3,4,5,10,11,12,13\n").chmod(0o755)
    _write(bin_dir / "taskset", '#!/bin/sh\nset -e\ntest "$1" = -c\n'
           'export TEST_CPUS="$2"\nshift 2\nexec "$@"\n').chmod(0o755)
    _write(bin_dir / "neptrain", '#!/bin/sh\nset -e\ntest "$1" = stage-worker\n'
           'test "$2" = "$PWD"\ntest "$TEST_CPUS" = "$I_MPI_PIN_PROCESSOR_LIST"\n'
           'echo "$TEST_CPUS $OMP_NUM_THREADS" > dispatch\ntest ! -e fail\n').chmod(0o755)
    (bundles[1] / "fail").touch()
    env = dict(os.environ, SLURM_JOB_ID="104", SLURM_ARRAY_JOB_ID="101",
               SLURM_ARRAY_TASK_ID="0", SLURM_CPUS_ON_NODE="4")
    assert subprocess.run(["bash", script], env=env).returncode == 2
    assert not any((bundle / "dispatch").exists() for bundle in bundles)
    env["SLURM_CPUS_ON_NODE"] = "8"
    assert subprocess.run(["bash", script], env=env).returncode == 1
    assert (bundles[1] / "stdout-101_0.log").exists()
    assert not (bundles[2] / "dispatch").exists()
    env["SLURM_ARRAY_TASK_ID"] = "1"
    subprocess.run(["bash", script], env=env, check=True)
    assert [(bundle / "dispatch").read_text().strip() for bundle in bundles] == [
        "2,3,4,5 1", "10,11,12,13 1", "2,3,4,5 1",
    ]

    _write(scheduler / "queue", "101_0|PENDING|\n101_1|PENDING|\n")
    controller.tick()
    for index, (item, bundle) in enumerate(zip(tasks, bundles)):
        state = "FAILED" if index == 1 else "COMPLETED"
        if state == "COMPLETED":
            ImmediateExecutor(None, []).launch(StageTask(
                item["task_id"], controller.workflow_id, 1, "explore", item["target"], Path(item["bundle"]),
            ))
        _write(bundle / "execution.json", json.dumps({"state": state}))
    _write(scheduler / "queue", "")
    _write(scheduler / "account", "101_0|FAILED|1:0\n101_1|COMPLETED|0:0\n")
    assert controller.tick().state == "failed"
    controller.retry()
    controller.tick()
    local, first, failed, last = controller.state["current"]["tasks"]
    assert all(item["collected_bundle"] for item in (local, first, last))
    assert [first["task_id"], last["task_id"]] == [tasks[0]["task_id"], tasks[2]["task_id"]]
    assert failed["task_id"] != tasks[1]["task_id"]
    assert failed["handle"]["execution_id"] == "102"
    assert failed["retry_history"][-1]["handle"]["execution_id"] == "101_0"


@pytest.mark.parametrize("recovery_source", ["receipt", "squeue", "sacct"])
def test_workflow_resume_recovers_dft_array_after_lost_ssh_reply(
    slurm_workflow, monkeypatch, recovery_source,
):
    prep, scheduler, network, _, open_controller = slurm_workflow
    network.update(lose_reply=True, lose_receipt=recovery_source != "receipt")
    controller = open_controller()
    with pytest.raises(ExecutionError, match="returned no receipt: connection lost"):
        _advance_to_label(controller)

    current = controller.state["current"]
    pending = current["pending_label_submission"]
    journal = Path((scheduler / "submissions").read_text().strip())
    submission_name = journal.name.removeprefix(".")
    assert pending["task_ids"] == [item["task_id"] for item in current["tasks"][:2]]
    assert not any(item.get("handle") for item in current["tasks"])
    assert "#SBATCH --array=0-1" in (journal / "submit.sh").read_text()
    with pytest.raises(ControllerError, match="waiting for"):
        open_controller().plan_restart(generation=1, from_stage="label")

    if recovery_source != "receipt":
        # In the gap before accounting appears, a new controller must wait.
        with pytest.raises(ExecutionError, match="remains unconfirmed"):
            open_controller().tick()
        assert (scheduler / "submissions").read_text().splitlines() == [str(journal)]
        if recovery_source == "squeue":
            _write(scheduler / "queue_names", f"101|{submission_name}\n")
        else:
            _write(scheduler / "account_names", f"909|unrelated-job\n101_[0-1]|{submission_name}\n")

    if recovery_source == "receipt":
        # The already submitted cohort survives a lower limit when resuming.
        _lower_label_limit(controller)

    def start(*_args, **_kwargs):
        open_controller().tick()
        return 0

    monkeypatch.setattr(controller_module, "start_controller", start)
    assert resume_workflow(prep.output_dir, foreground=True).action == "resume"
    controller = open_controller()
    current = controller.state["current"]
    assert "pending_label_submission" not in current
    assert current["max_concurrent"] == (1 if recovery_source == "receipt" else 2)
    assert [item["handle"]["execution_id"] for item in current["tasks"][:2]] == ["101_0", "101_1"]
    assert current["tasks"][2]["handle"] is None
    assert (scheduler / "submissions").read_text().splitlines() == [str(journal)]
    assert (journal / "receipt").read_text() == "JOB 101\n"
    for index, item in enumerate(current["tasks"][:2]):
        subprocess.run(
            ["bash", str(journal / "submit.sh")],
            env={
                **os.environ, "SLURM_ARRAY_JOB_ID": "101",
                "SLURM_ARRAY_TASK_ID": str(index), "SLURM_CPUS_PER_TASK": "4",
            },
            check=True,
        )
        remote_bundle = Path(item["handle"]["remote_bundle"])
        assert (remote_bundle / f"stdout-101_{index}.log").read_text() == "worker: 4\n"


def test_resume_applies_lower_limit_to_unsubmitted_dft_array(slurm_workflow, monkeypatch):
    prep, scheduler, network, _, open_controller = slurm_workflow
    network["fail_before_claim"] = True
    controller = open_controller()
    with pytest.raises(ExecutionError, match="returned no receipt: connection lost"):
        _advance_to_label(controller)
    _lower_label_limit(controller)

    def start(*_args, **_kwargs):
        resumed = open_controller()
        resumed.tick()
        assert not (scheduler / "submissions").read_text()
        resumed.tick()
        return 0

    monkeypatch.setattr(controller_module, "start_controller", start)
    resume_workflow(prep.output_dir, foreground=True)
    current = open_controller().state["current"]
    assert current["max_concurrent"] == 1
    assert current["tasks"][0]["handle"]["execution_id"] == "101"
    assert all(item["handle"] is None for item in current["tasks"][1:])


@pytest.mark.parametrize("timed_out", [False, True])
def test_dft_array_rolls_forward_and_retries_only_unsuccessful_element(
    slurm_workflow, timed_out,
):
    prep, scheduler, _, factory, open_controller = slurm_workflow
    controller = open_controller()
    _advance_to_label(controller)

    _write(scheduler / "queue", "101_0|PENDING|\n101_1|PENDING|\n")
    controller.tick()
    assert len((scheduler / "submissions").read_text().splitlines()) == 1
    first, second, third = controller.state["current"]["tasks"]
    assert third["handle"] is None

    def finish(item):
        ImmediateExecutor(None, []).launch(
            StageTask(
                item["task_id"], controller.workflow_id, 1, "label",
                item["target"], Path(item["bundle"]),
            )
        )

    finish(first)
    _write(scheduler / "account", "101_0|COMPLETED|0:0\n")
    _write(scheduler / "queue", "101_1|PENDING|\n")
    controller.tick()
    first, second, third = controller.state["current"]["tasks"]
    assert first["collected_bundle"]
    assert third["handle"]["execution_id"] == "102"
    assert len((scheduler / "submissions").read_text().splitlines()) == 2

    # Complete the singleton while the other array element is still pending.
    finish(third)
    with (scheduler / "account").open("a") as account:
        account.write("102|COMPLETED|0:0\n")
        if timed_out:
            account.write("101_1|TIMEOUT|0:9\n")
    if timed_out:
        _write(scheduler / "queue", "")
    stop_workflow(prep.output_dir, cancel_jobs=True, executor_factory=factory)
    assert (scheduler / "cancelled").read_text().splitlines() == ([] if timed_out else ["101_1"])

    controller = open_controller()
    controller.resume_stopped()
    first, second, third = controller.state["current"]["tasks"]
    old_task_id = second["task_id"]
    preserved = [item["task_id"] for item in (first, third)]
    assert all(item["collected_bundle"] for item in (first, third))
    restart = controller.restart_from(generation=1, from_stage="label", task_scope="failed")
    assert (restart.preserved_tasks, restart.retried_tasks) == (2, 1)
    controller.tick()
    first, second, third = controller.state["current"]["tasks"]
    assert [item["task_id"] for item in (first, third)] == preserved
    assert second["task_id"] != old_task_id
    assert second["handle"]["execution_id"] == "103"
    assert second["retry_history"][-1]["handle"]["execution_id"] == "101_1"
    finish(second)
    with (scheduler / "account").open("a") as account:
        account.write("103|COMPLETED|0:0\n")
    controller.tick()
    merged = prep.output_dir / "generations/0001/label/selected-labels.xyz"
    assert [frame.positions[0, 0] for frame in ase_read(merged, index=":")] == [0.01, 0.02, 0.03]


def test_stop_recovers_unacknowledged_dft_array_before_cancelling(slurm_workflow):
    prep, scheduler, network, factory, open_controller = slurm_workflow
    network["lose_reply"] = True
    with pytest.raises(ExecutionError, match="returned no receipt: connection lost"):
        _advance_to_label(open_controller())
    _write(scheduler / "queue", "101_0|PENDING|\n101_1|PENDING|\n")

    stop_workflow(prep.output_dir, cancel_jobs=True, executor_factory=factory)

    current = open_controller().state["current"]
    assert "pending_label_submission" not in current
    assert [item["cancellation"]["action"] for item in current["tasks"]] == [
        "cancelled", "cancelled", "cancelled_before_launch",
    ]
    assert (scheduler / "cancelled").read_text().splitlines() == ["101_0", "101_1"]
    assert len((scheduler / "submissions").read_text().splitlines()) == 1


@pytest.mark.parametrize(
    "reason", ["QOSMaxSubmitJobPerUserLimit", "Invalid job array specification"],
)
def test_dft_array_uses_smaller_submissions_after_limit_refusal(slurm_workflow, reason):
    _, scheduler, _, _, open_controller = slurm_workflow
    throttle = _write(scheduler / "throttle", f"sbatch: error: {reason}\n")
    controller = open_controller()
    current = _advance_to_label(controller)
    assert controller.state["state"] == "waiting"
    assert "pending_label_submission" not in current
    assert not any(item["handle"] for item in current["tasks"])
    throttle.unlink()
    controller.tick()
    _write(scheduler / "queue", "102|PENDING|\n")
    controller.tick()
    current = controller.state["current"]
    assert [item["handle"]["execution_id"] for item in current["tasks"][:2]] == ["102", "103"]
    assert current["tasks"][2]["handle"] is None
    scripts = [Path(path) / "submit.sh" for path in (scheduler / "submissions").read_text().splitlines()]
    assert ["#SBATCH --array" in script.read_text() for script in scripts] == [True, False, False]


def test_existing_dft_group_keeps_the_single_job_recovery_path(slurm_workflow, monkeypatch):
    _, scheduler, _, _, open_controller = slurm_workflow
    controller = open_controller()
    for _ in range(20):
        controller.tick(
            should_stop=lambda: (controller.state.get("current") or {}).get("stage") == "label",
        )
        current = controller.state.get("current") or {}
        if current.get("stage") == "label":
            break
    else:
        pytest.fail("controller did not reach DFT submission")
    current.pop("slurm_label_arrays")
    controller._save()

    def recover_single_jobs(_executor, tasks):
        return tuple(
            ExecutionHandle(task.task_id, task.target, "slurm", str(91 + index), str(task.bundle))
            for index, task in enumerate(tasks)
        )

    monkeypatch.setattr(SlurmExecutor, "launch_many", recover_single_jobs)
    controller = open_controller()
    controller.tick()
    current = controller.state["current"]
    assert "pending_label_submission" not in current
    assert [item["handle"]["execution_id"] for item in current["tasks"][:2]] == ["91", "92"]
    assert not (scheduler / "submissions").read_text()


def test_remote_fetch_archives_aliased_artifact_path_once(tmp_path):
    remote = tmp_path / "remote"
    destination = tmp_path / "local"
    _write(remote / "output/nep.txt", "model")
    transport = ExecutionTransport(
        ExecutionTarget("remote", "slurm", host="fixture", work_root=str(remote), partition="cpu")
    )

    def run_script(script, *arguments, **_kwargs):
        if "tar -czf" in script:
            assert arguments[2:] == ("output/nep.txt",)
        return subprocess.run(
            ["bash", "-s", "--", *arguments], input=script,
            capture_output=True, text=True, check=False,
            env={**os.environ, "COPYFILE_DISABLE": "1"},
        )

    transport.run_script = run_script
    transport.copy = lambda source, target, **_kwargs: shutil.copyfile(
        str(source).split(":", 1)[1], target
    )
    fetched = transport.fetch_paths(
        remote, ("output/nep.txt", "output/nep.txt"), destination,
    )
    assert fetched == ("output/nep.txt",)
    assert (destination / "output/nep.txt").read_text() == "model"


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_remote_batch_collection_uses_one_compact_archive(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "labeling:\n  backend: toy\n",
            (
                "labeling:\n"
                "  backend: vasp\n"
                "  input_path: ./INCAR\n"
                "  resource_path: ./potpaw\n"
                "  potcar_manifest_path: ./vasp-resources.json\n"
                "  structures_per_job: 1\n"
                "  max_concurrent: 20\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(target, launches),
    )
    for _ in range(30):
        controller.tick()
        label = next(
            (
                item
                for item in controller.state.get("history", [])
                if item.get("kind") == "task_group"
                and item.get("stage") == "label"
            ),
            None,
        )
        if label is not None:
            break
    else:
        raise AssertionError("controller did not complete the label fixture")

    remote_root = tmp_path / "remote" / "workflow"
    handles = []
    for item in label["tasks"][:2]:
        local = Path(item["bundle"])
        remote = remote_root / "jobs" / local.name
        shutil.copytree(local, remote)
        descriptor = json.loads(
            (local / "task.json").read_text(encoding="utf-8")
        )
        (remote / "execution.json").write_text(
            json.dumps(
                {
                    "state": "COMPLETED",
                    "task_id": descriptor["task_id"],
                    "task_spec_sha256": descriptor["spec_sha256"],
                }
            ),
            encoding="utf-8",
        )
        shutil.rmtree(local / "output")
        (local / "result.json").unlink()
        (local / "execution.json").unlink(missing_ok=True)
        handles.append(
            ExecutionHandle(
                descriptor["task_id"],
                "remote",
                "slurm",
                f"job-{len(handles)}",
                str(local),
                remote_bundle=str(remote),
            )
        )

    target = ExecutionTarget(
        "remote",
        "slurm",
        host="fixture",
        work_root=str(tmp_path / "remote"),
        partition="cpu",
    )
    copies = []

    class LocalRemoteTransport(ExecutionTransport):
        def run_script(self, script, *arguments, check=False, timeout=60):
            completed = subprocess.run(
                ["bash", "-s", "--", *(str(value) for value in arguments)],
                input=script,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
            if check and completed.returncode:
                raise ExecutionError(completed.stderr)
            return completed

        def copy(self, source, destination, **_kwargs):
            copies.append((source, destination))
            source_path = Path(str(source).split(":", 1)[1])
            shutil.copy2(source_path, destination)
            return subprocess.CompletedProcess([], 0, "", "")

    transport = LocalRemoteTransport(target)
    collected = transport.collect_many(handles)

    assert len(copies) == 1
    assert all(isinstance(path, Path) for path in collected)
    for handle in handles:
        _, outcome = load_stage_result(handle.local_bundle)
        assert outcome.metrics["labeled_count"] == 1


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_routes_every_stage_without_scheduler_dependencies(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    def factory(target):
        return ImmediateExecutor(target, launches)

    controller = PersistentController(preparation.output_dir, executor_factory=factory)
    for _ in range(20):
        tick = controller.tick()
        if tick.state == "complete":
            break
    else:
        raise AssertionError("controller did not complete")

    assert launches == [
        ("train", "gpu"),
        ("explore", "md"),
        ("select", "cpu"),
        ("label", "label"),
        ("diagnose", "cpu"),
        ("merge", "cpu"),
        ("retrain", "gpu"),
        ("evaluate", "cpu"),
    ]
    ledger = json.loads((preparation.output_dir / ".neptrain/ledger.json").read_text())
    assert ledger["generations"]["1"]["accepted"] is True
    manifest = json.loads(preparation.manifest.read_text())
    assert manifest["orchestration"] == "controller"
    assert "scripts" not in manifest


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_status_audits_and_resume_repairs_committed_result_projection(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(target, []),
    )
    for _ in range(20):
        if controller.tick().state == "complete":
            break
    else:
        raise AssertionError("controller did not complete")

    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    visible_model = workspace.results_dir / "nep.txt"
    visible_model.unlink()
    status = workflow_status(preparation.output_dir)
    assert status.state == "damaged"
    assert "results/nep.txt" in status.reason

    assert controller.generation_controller.next_stage(controller.plans[0]) is None
    assert visible_model.is_symlink()
    assert workflow_status(preparation.output_dir).state == "complete"

    publication_model = visible_model.resolve()
    publication_model.unlink()
    status = workflow_status(preparation.output_dir)
    assert status.state == "damaged"
    assert "accepted result drifted" in status.reason

    # Repair uses the still hash-checked stage artifact, never an unverified
    # visible result.
    assert controller.generation_controller.next_stage(controller.plans[0]) is None
    assert publication_model.is_file()
    assert workflow_status(preparation.output_dir).state == "complete"

    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    committed_model = Path(
        ledger["generations"]["1"]["stages"]["evaluate"]["artifacts"][
            "activated_model"
        ]["path"]
    )
    committed_model.unlink()
    status = workflow_status(preparation.output_dir)
    assert status.state == "damaged"
    assert "committed artifact drifted or is missing" in status.reason

    repaired = resume_workflow(preparation.output_dir)
    assert repaired.action == "repair"
    assert committed_model.is_file()
    assert workflow_status(preparation.output_dir).state == "complete"


def test_controller_restart_archives_downstream_state_without_deleting_history(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    plan = controller.plans[0]
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    sequence = [
        "train",
        "evaluate",
        "explore",
        "select",
        "label",
        "diagnose",
        "merge",
    ]
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    ledger["generations"]["1"] = {
        "plan_sha256": plan.sha256,
        "kind": "acquisition",
        "stage_sequence": sequence,
        "stages": {
            stage: {"artifacts": {}, "metrics": {}}
            for stage in sequence[:4]
        },
    }
    workspace.ledger.write_text(json.dumps(ledger), encoding="utf-8")
    assert controller._stage_dir(1, "explore").name == "md"
    controller.state.update(
        {
            "state": "stalled",
            "current": {
                "kind": "task_group",
                "generation": 1,
                "stage": "label",
                "attempt": 1,
                "tasks": [
                    {"task_id": "ok", "collected_bundle": "ok-result"},
                    {
                        "task_id": "failed",
                        "terminal_failure": True,
                        "observed_state": "failed",
                    },
                ],
            },
        }
    )
    controller._save()

    preview = controller.plan_restart(
        generation=1,
        from_stage="label",
        task_scope="failed",
    )
    assert preview.reused_stages == tuple(sequence[:4])
    assert preview.preserved_tasks == 1
    assert preview.retried_tasks == 1

    applied = controller.restart_from(
        generation=1,
        from_stage="select",
        task_scope="all",
    )
    assert applied.restarted_stages == tuple(sequence[3:])
    assert controller.state["state"] == "idle"
    assert controller.state["current"] is None
    assert controller.state["history"][-1]["superseded_by"] == {
        "generation": 1,
        "from_stage": "select",
        "task_scope": "all",
    }
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    generation = ledger["generations"]["1"]
    assert set(generation["stages"]) == set(sequence[:3])
    assert set(generation["recovery_attempts"][0]["stages"]) == {"select"}


@pytest.mark.parametrize("force", [False, True])
def test_controller_restart_label_retries_failed_tasks_and_preserves_successes(
    tmp_path, monkeypatch, force
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    plan = controller.plans[0]
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    sequence = [
        "train",
        "evaluate",
        "explore",
        "select",
        "label",
        "diagnose",
        "merge",
    ]
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    ledger["generations"]["1"] = {
        "plan_sha256": plan.sha256,
        "kind": "acquisition",
        "stage_sequence": sequence,
        "stages": {
            stage: {"artifacts": {}, "metrics": {}}
            for stage in sequence[:4]
        },
    }
    workspace.ledger.write_text(json.dumps(ledger), encoding="utf-8")
    assert controller._stage_dir(1, "explore").name == "md"
    controller.state.update(
        {
            "state": "stalled",
            "current": {
                "kind": "task_group",
                "generation": 1,
                "stage": "label",
                "attempt": 1,
                "tasks": [
                    {
                        "task_id": "ok",
                        "target": "label",
                        "bundle": "ok-bundle",
                        "batch_index": 0,
                        "frame_indices": [0],
                        "collected_bundle": "ok-result",
                    },
                    {
                        "task_id": "failed",
                        "target": "label",
                        "bundle": "failed-bundle",
                        "batch_index": 1,
                        "frame_indices": [1],
                        "terminal_failure": True,
                        "observed_state": "failed",
                        "retryable": False,
                    },
                ],
            },
        }
    )
    if force:
        item = controller.state["current"]["tasks"][1]
        item.pop("terminal_failure")
        item["observed_state"] = "running"
        item["handle"] = {"task_id": "failed", "target": "label", "executor": "slurm",
                          "execution_id": "123", "local_bundle": "failed-bundle"}
        controller.executor_factory = lambda _: SimpleNamespace(
            inspect=lambda _: ExecutionStatus("running", "COMPLETING on node test-node")
        )
    controller._save()

    rebuilt = []

    def fake_build(*args, **kwargs):
        rebuilt.append(kwargs)
        return SimpleNamespace(
            task_id="failed-attempt-2",
            bundle=workspace.tasks_dir / "failed-attempt-2",
        )

    monkeypatch.setattr(controller_module, "build_stage_task", fake_build)
    result = controller.restart_from(
        generation=1,
        from_stage="label",
        task_scope="failed",
        force=force,
    )

    assert result.preserved_tasks == 1
    assert result.retried_tasks == 1
    assert len(rebuilt) == 1
    assert rebuilt[0]["attempt"] == 2
    assert rebuilt[0]["stage_input"] == {
        "batch_index": 1,
        "frame_indices": [1],
    }
    current = controller.state["current"]
    assert current["attempt"] == 2
    assert current["tasks"][0]["task_id"] == "ok"
    assert current["tasks"][0]["collected_bundle"] == "ok-result"
    assert current["tasks"][1]["task_id"] == "failed-attempt-2"
    assert controller.state["state"] == "launching"

    if force:
        archived = controller.state["history"][-1]
        assert archived["abandoned_jobs"][0]["execution_id"] == "123"
        assert archived["tasks"][1]["task_id"] == "failed"
        assert archived["tasks"][1]["handle"]["execution_id"] == "123"
        assert current["tasks"][1]["handle"] is None


def test_controller_restart_can_reopen_latest_rejected_generation(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    plan = controller.plans[0]
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    sequence = [
        "train",
        "evaluate",
        "explore",
        "select",
        "label",
        "diagnose",
        "merge",
    ]
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    ledger["generations"]["1"] = {
        "plan_sha256": plan.sha256,
        "kind": "acquisition",
        "stage_sequence": sequence,
        "stages": {
            stage: {
                "artifacts": {},
                "metrics": {"accepted": False} if stage == "merge" else {},
            }
            for stage in sequence
        },
        "complete": True,
        "accepted": False,
    }
    workspace.ledger.write_text(json.dumps(ledger), encoding="utf-8")
    controller.state.update(
        {"state": "rejected", "current": None, "reason": "evaluation failed"}
    )
    controller._save()

    result = controller.restart_from(
        generation=1,
        from_stage="select",
        task_scope="all",
    )

    assert result.reused_stages == ("train", "evaluate", "explore")
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    generation = ledger["generations"]["1"]
    assert "complete" not in generation
    assert "accepted" not in generation
    assert set(generation["stages"]) == {"train", "evaluate", "explore"}
    assert set(generation["recovery_attempts"][0]["stages"]) == set(
        sequence[3:]
    )


def test_controller_restart_v4_evaluate_does_not_rewind_training(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    plan = controller.plans[0]
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    completed = ACTIVE_LEARNING_ACQUISITION_STAGES[:4]
    ledger["generations"]["1"] = {
        "plan_sha256": plan.sha256,
        "kind": "acquisition",
        "stage_sequence": list(ACTIVE_LEARNING_ACQUISITION_STAGES),
        "stages": {
            stage: {"artifacts": {}, "metrics": {}} for stage in completed
        },
    }
    workspace.ledger.write_text(json.dumps(ledger), encoding="utf-8")
    assert controller._stage_dir(1, "explore").name == "explore"
    controller.state.update(
        {
            "state": "failed",
            "current": {
                "generation": 1,
                "stage": "evaluate",
                "attempt": 1,
                "handle": None,
            },
        }
    )
    controller._save()

    result = controller.restart_from(
        generation=1,
        from_stage="evaluate",
        task_scope="all",
    )

    assert result.reused_stages == completed
    assert result.restarted_stages == ("evaluate", "update")
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    assert set(ledger["generations"]["1"]["stages"]) == set(completed)


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_resume_refuses_irrecoverable_committed_artifact_damage(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(target, []),
    )
    for _ in range(20):
        if controller.tick().state == "complete":
            break
    else:
        raise AssertionError("controller did not complete")

    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    ledger = json.loads(workspace.ledger.read_text(encoding="utf-8"))
    label_record = ledger["generations"]["1"]["stages"]["label"]["artifacts"][
        "labeled"
    ]
    expected = label_record["sha256"]
    committed = Path(label_record["path"])
    committed.unlink()
    for result_path in workspace.tasks_dir.glob("*/result.json"):
        value = json.loads(result_path.read_text(encoding="utf-8"))
        for artifact in value.get("artifacts", {}).values():
            candidate = result_path.parent / artifact["path"]
            if artifact.get("sha256") == expected and candidate.is_file():
                candidate.unlink()

    with pytest.raises(
        WorkflowError,
        match="authoritative damage.*resume was refused",
    ):
        resume_workflow(preparation.output_dir)
    assert workflow_status(preparation.output_dir).state == "damaged"


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_missing_scientific_ledger_is_not_treated_as_a_fresh_workflow(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(target, []),
    )
    for _ in range(20):
        if controller.tick().state == "complete":
            break
    else:
        raise AssertionError("controller did not complete")

    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    workspace.ledger.unlink()

    status = workflow_status(preparation.output_dir)
    assert status.state == "damaged"
    assert "scientific ledger is missing" in status.reason
    with pytest.raises(WorkflowError, match="authoritative damage"):
        resume_workflow(preparation.output_dir)


def test_controller_publishes_flat_outputs_and_real_calculation_link(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    plan = controller.plans[0]
    bundle = preparation.output_dir / ".neptrain" / "jobs" / "training-task"
    calculation = bundle / "output"
    model = _write(calculation / "nep.txt", "model\n")
    loss = _write(calculation / "loss.out", "loss\n")

    link = controller._publish_calculation_link(
        generation=1,
        stage="train",
        bundle=bundle,
    )
    summary = controller._install_outcome(
        plan=plan,
        stage="train",
        attempt=1,
        outcome=StageOutcome(
            artifacts={"model": model, "training_output_loss_out": loss}
        ),
    )

    training = preparation.output_dir / "generations" / "0001" / "train"
    assert link == training / "calculation"
    assert link.is_symlink()
    assert (link / "loss.out").read_text(encoding="utf-8") == "loss\n"
    assert (training / "nep.txt").read_text() == "model\n"
    assert (training / "loss.out").read_text() == "loss\n"
    assert summary.artifacts["model"] == training / "nep.txt"


def test_controller_publishes_flat_md_calculation_link(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    bundle = (
        preparation.output_dir
        / ".neptrain"
        / "jobs"
        / "g0001-md-default-a1-demo"
    )
    output = bundle / "output"
    _write(output / "log.lammps", "done\n")
    _write(
        output / "md-attempts.json",
        json.dumps(
            {
                "attempts": [
                    {
                        "source_id": "g1-default-sdemo-T50-P0-r1-attempt",
                    }
                ]
            }
        ),
    )

    link = controller._publish_calculation_link(
        generation=1,
        stage="explore",
        bundle=bundle,
        grouped=True,
    )

    expected = (
        preparation.output_dir
        / "generations"
        / "0001"
        / "md"
        / "calculations"
        / "g1-default-sdemo-T50-P0-r1-attempt"
    )
    assert link == expected
    assert link.is_symlink()
    assert (link / "log.lammps").read_text(encoding="utf-8") == "done\n"
    assert not (output / "md").exists()


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_submits_every_unlocked_route_attempt_as_one_md_wave(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    text = config.read_text(encoding="utf-8")
    second_route = """
    - id: second
      structures: [./structures.xyz]
      template_path: ./lammps.in
      conditions:
        temperature_path: [500]
        production_temperatures: [500]
        pressure: 0
      progression:
        steps:
          smoke_passed: 2
          short_stable: 8
          long_stable: 32
          production_ready: 128
        replicas:
          smoke_passed: 1
          short_stable: 1
          long_stable: 2
          production_ready: 3
"""
    text = text.replace(
        "  candidate_pool:\n", second_route + "  candidate_pool:\n"
    )
    text = text.replace(
        "  sampling_route_targets: {}\n",
        "  sampling_route_targets:\n    second: md2\n",
    )
    text = text.replace(
        "    label: {executor: process}\n",
        "    label: {executor: process}\n    md2: {executor: process}\n",
    )
    config.write_text(text, encoding="utf-8")
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    tracker = {"active": 0, "maximum": 0}
    tracker_lock = threading.Lock()

    class TrackingImmediateExecutor(ImmediateExecutor):
        def inspect(self, handle):
            with tracker_lock:
                tracker["active"] += 1
                tracker["maximum"] = max(
                    tracker["maximum"],
                    tracker["active"],
                )
            try:
                time.sleep(0.03)
                return super().inspect(handle)
            finally:
                with tracker_lock:
                    tracker["active"] -= 1

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: TrackingImmediateExecutor(
            target,
            launches,
        ),
    )

    controller.tick()
    controller.tick()

    current = controller.state["current"]
    assert current["kind"] == "task_group"
    assert len(current["tasks"]) == 2
    assert {item["target"] for item in current["tasks"]} == {"md", "md2"}
    assert {item["route_id"] for item in current["tasks"]} == {
        "default",
        "second",
    }
    assert {
        item["route_id"]: (item["temperature"], item["steps"])
        for item in current["tasks"]
    } == {"default": (300.0, 2), "second": (500.0, 2)}
    assert all(item["target_level"] == "smoke_passed" for item in current["tasks"])
    assert all(item["handle"] is not None for item in current["tasks"])
    assert [stage for stage, _ in launches].count("explore") == 2
    controller.tick()
    assert tracker["maximum"] == 2


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_splits_dft_labels_and_limits_concurrency(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    text = config.read_text(encoding="utf-8").replace(
        "labeling:\n  backend: toy\n",
        (
            "labeling:\n"
            "  backend: vasp\n"
            "  input_path: ./INCAR\n"
            "  resource_path: ./potpaw\n"
            "  potcar_manifest_path: ./vasp-resources.json\n"
            "  structures_per_job: 1\n"
            "  max_concurrent: 2\n"
        ),
    )
    config.write_text(text, encoding="utf-8")
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(target, launches),
    )

    for _ in range(20):
        controller.tick()
        current = controller.state.get("current") or {}
        if current.get("stage") == "label":
            break
    else:
        raise AssertionError("controller did not reach grouped DFT labeling")

    assert current["kind"] == "task_group"
    assert current["max_concurrent"] == 2
    assert len(current["tasks"]) == 3
    assert sum(item["handle"] is not None for item in current["tasks"]) == 2
    assert [stage for stage, _ in launches].count("label") == 2
    for item in current["tasks"]:
        descriptor = json.loads(
            (Path(item["bundle"]) / "task.json").read_text(encoding="utf-8")
        )
        selected = (
            Path(item["bundle"])
            / descriptor["artifacts"]["selected_input"]
        )
        assert len(ase_read(selected, index=":")) == 1

    controller.tick()
    assert [stage for stage, _ in launches].count("label") == 2
    controller.tick()
    assert [stage for stage, _ in launches].count("label") == 3
    controller.tick()
    controller.tick()

    ledger = json.loads(
        (preparation.output_dir / ".neptrain/ledger.json").read_text()
    )
    label = ledger["generations"]["1"]["stages"]["label"]
    assert label["metrics"]["labeled_count"] == 3
    assert label["metrics"]["batch_count"] == 3
    dft_root = preparation.output_dir / "generations" / "0001" / "label"
    assert len(list(dft_root.glob("00000*-Fe"))) == 3
    assert not (dft_root / "calculations").exists()


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_reports_exhausted_sampling_coverage(
    tmp_path, monkeypatch
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(target, launches),
    )
    monkeypatch.setattr(
        workflow_iteration_module.WorkflowIterationAdapter,
        "plan_explore_attempts",
        lambda _self, _context: (),
    )

    for _ in range(6):
        tick = controller.tick()
        if tick.state == "coverage_exhausted":
            break
    else:
        raise AssertionError("controller did not stop at exhausted coverage")

    assert controller.state["current"] is None
    assert "acquisition evidence" in controller.state["reason"]
    assert [stage for stage, _ in launches] == ["train"]


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_label_oom_is_not_retried_and_does_not_stop_sibling_tasks(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    text = config.read_text(encoding="utf-8").replace(
        "labeling:\n  backend: toy\n",
        (
            "labeling:\n"
            "  backend: vasp\n"
            "  input_path: ./INCAR\n"
            "  resource_path: ./potpaw\n"
            "  potcar_manifest_path: ./vasp-resources.json\n"
            "  structures_per_job: 1\n"
            "  max_concurrent: 2\n"
        ),
    )
    config.write_text(text, encoding="utf-8")
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class OneOomExecutor(ImmediateExecutor):
        def launch(self, task):
            descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))
            if (
                task.stage == "label"
                and descriptor["stage_input"]["batch_index"] == 1
            ):
                self.launches.append((task.stage, task.target))
                return ExecutionHandle(
                    task.task_id,
                    task.target,
                    "slurm",
                    "oom-label",
                    str(task.bundle),
                )
            return super().launch(task)

        def inspect(self, handle):
            if handle.execution_id == "oom-label":
                return ExecutionStatus(
                    "failed",
                    "Slurm OUT_OF_MEMORY exit=0:125",
                    "out_of_memory",
                )
            return super().inspect(handle)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: OneOomExecutor(target, launches),
    )

    for _ in range(40):
        tick = controller.tick()
        if tick.state == "complete":
            break
    else:
        raise AssertionError("controller did not finish after partial DFT OOM")

    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    label = next(item for item in state["history"] if item["stage"] == "label")
    assert [item.get("retryable", True) for item in label["tasks"]] == [
        False,
        True,
        True,
    ]
    assert [item["failure_kind"] for item in label["tasks"][:1]] == [
        "out_of_memory"
    ]
    assert [stage for stage, _ in launches].count("label") == 3
    assert label["metrics"]["requested_count"] == 3
    assert label["metrics"]["labeled_count"] == 2
    assert label["metrics"]["failed_frame_indices"] == [0]
    failure_file = (
        preparation.output_dir
        / "generations/0001/label/label-failures.json"
    )
    failures = json.loads(failure_file.read_text(encoding="utf-8"))
    assert failures["failures"][0]["failure_kind"] == "out_of_memory"
    status = workflow_status(preparation.output_dir)
    assert any(job["state"] == "SKIPPED" for job in status.jobs)


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_failed_labels_are_skipped_without_blocking_successful_siblings(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    text = config.read_text(encoding="utf-8").replace(
        "labeling:\n  backend: toy\n",
        (
            "labeling:\n"
            "  backend: vasp\n"
            "  input_path: ./INCAR\n"
            "  resource_path: ./potpaw\n"
            "  potcar_manifest_path: ./vasp-resources.json\n"
            "  structures_per_job: 1\n"
            "  max_concurrent: 2\n"
        ),
    )
    config.write_text(text, encoding="utf-8")
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class PartiallyFailingExecutor(ImmediateExecutor):
        def launch(self, task):
            descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))
            batch_index = descriptor.get("stage_input", {}).get("batch_index")
            if task.stage == "label" and batch_index in {1, 2}:
                self.launches.append((task.stage, task.target))
                return ExecutionHandle(
                    task.task_id,
                    task.target,
                    "slurm",
                    f"failed-label-{batch_index}",
                    str(task.bundle),
                )
            return super().launch(task)

        def inspect(self, handle):
            if handle.execution_id == "failed-label-1":
                return ExecutionStatus(
                    "failed",
                    "VASP electronic SCF did not converge",
                    "non_convergence",
                )
            if handle.execution_id == "failed-label-2":
                return ExecutionStatus(
                    "failed",
                    "MPI process exited after segmentation fault",
                )
            return super().inspect(handle)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: PartiallyFailingExecutor(
            target, launches
        ),
    )

    for _ in range(40):
        tick = controller.tick()
        if tick.state == "complete":
            break
    else:
        raise AssertionError(
            "controller did not finish after partial label failures"
        )

    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    label = next(item for item in state["history"] if item["stage"] == "label")
    assert [item.get("retryable", True) for item in label["tasks"]] == [
        False,
        False,
        True,
    ]
    assert [item["failure_kind"] for item in label["tasks"][:2]] == [
        "non_convergence",
        "execution_failure",
    ]
    assert [stage for stage, _ in launches].count("label") == 3
    assert label["metrics"]["requested_count"] == 3
    assert label["metrics"]["labeled_count"] == 1
    assert label["metrics"]["failed_batch_count"] == 2
    assert label["metrics"]["failed_frame_indices"] == [0, 1]
    failure_file = (
        preparation.output_dir
        / "generations/0001/label/label-failures.json"
    )
    failures = json.loads(failure_file.read_text(encoding="utf-8"))
    assert [
        item["failure_kind"] for item in failures["failures"]
    ] == ["non_convergence", "execution_failure"]
    status = workflow_status(preparation.output_dir)
    assert [job["state"] for job in status.jobs].count("SKIPPED") == 2


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_stalls_when_every_label_fails(tmp_path, monkeypatch):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    text = config.read_text(encoding="utf-8").replace(
        "labeling:\n  backend: toy\n",
        (
            "labeling:\n"
            "  backend: vasp\n"
            "  input_path: ./INCAR\n"
            "  resource_path: ./potpaw\n"
            "  potcar_manifest_path: ./vasp-resources.json\n"
            "  structures_per_job: 1\n"
            "  max_concurrent: 2\n"
        ),
    )
    config.write_text(text, encoding="utf-8")
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class AllLabelsFailExecutor(ImmediateExecutor):
        def launch(self, task):
            if task.stage == "label":
                descriptor = json.loads(
                    task.descriptor.read_text(encoding="utf-8")
                )
                batch_index = descriptor["stage_input"]["batch_index"]
                self.launches.append((task.stage, task.target))
                return ExecutionHandle(
                    task.task_id,
                    task.target,
                    "slurm",
                    f"failed-label-{batch_index}",
                    str(task.bundle),
                )
            return super().launch(task)

        def inspect(self, handle):
            if handle.execution_id.startswith("failed-label-"):
                return ExecutionStatus("cancelled", "scheduler cancelled job")
            return super().inspect(handle)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: AllLabelsFailExecutor(
            target, launches
        ),
    )

    for _ in range(40):
        tick = controller.tick()
        if tick.state == "stalled":
            break
    else:
        raise AssertionError("controller did not stall after all labels failed")

    assert tick.detail == (
        "all 3 label tasks failed, were cancelled, or returned invalid "
        "labels; failure evidence was preserved"
    )
    assert [stage for stage, _ in launches].count("label") == 3
    current = controller.state["current"]
    assert current["stage"] == "label"
    assert all(item["terminal_failure"] for item in current["tasks"])
    assert all(not item["retryable"] for item in current["tasks"])
    assert all(
        item["failure_kind"] == "cancelled" for item in current["tasks"]
    )
    assert not (
        preparation.output_dir
        / "generations/0001/label/selected-labels.xyz"
    ).exists()
    with pytest.raises(
        ControllerError, match="has no failed or unfinished tasks to retry"
    ):
        controller.retry()
    status = workflow_status(preparation.output_dir)
    assert status.state == "stalled"
    assert [job["state"] for job in status.jobs].count("SKIPPED") == 3


    # Repair the launcher in place and rebuild only failed label shards.
    from NepTrain.core.workflow import restart_workflow
    from test_workflow import _edit_runtime_project

    _edit_runtime_project(preparation, {"execution.targets.label.command": "corrected-neptrain"})
    before = [path.read_bytes() for path in (preparation.manifest, controller.workspace.ledger,
                                               controller.workspace.controller_file)]
    preview = restart_workflow(preparation.output_dir, from_stage="label", dry_run=True)
    assert (preview.generation, preview.retried_tasks) == (1, 3)
    assert [change["field"] for change in preview.config_changes] == ["execution.targets.label.command"]
    assert before == [path.read_bytes() for path in (preparation.manifest, controller.workspace.ledger,
                                                      controller.workspace.controller_file)]
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *args, **kwargs: 123)
    result = restart_workflow(preparation.output_dir, from_stage="label")
    assert result.config_changes == preview.config_changes
    assert result.retried_tasks == preview.retried_tasks
    pending = json.loads(controller.workspace.controller_file.read_text())["current"]
    assert len(pending["tasks"]) == 3 and pending["attempt"] == 2
    for task in pending["tasks"]:
        assert task["handle"] is None
        descriptor = json.loads((Path(task["bundle"]) / "task.json").read_text())
        assert descriptor["target"]["command"] == "corrected-neptrain"


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_invalid_collected_label_is_skipped_without_blocking_siblings(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "labeling:\n  backend: toy\n",
            (
                "labeling:\n"
                "  backend: vasp\n"
                "  input_path: ./INCAR\n"
                "  resource_path: ./potpaw\n"
                "  potcar_manifest_path: ./vasp-resources.json\n"
                "  structures_per_job: 1\n"
                "  max_concurrent: 2\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class OneInvalidCollection(ImmediateExecutor):
        def launch(self, task):
            handle = super().launch(task)
            descriptor = json.loads(
                task.descriptor.read_text(encoding="utf-8")
            )
            if (
                task.stage == "label"
                and descriptor["stage_input"]["batch_index"] == 1
            ):
                return ExecutionHandle(
                    handle.task_id,
                    handle.target,
                    handle.executor,
                    "invalid-label-result",
                    handle.local_bundle,
                )
            return handle

        def collect(self, handle):
            if handle.execution_id == "invalid-label-result":
                raise PermanentExecutionError(
                    "remote label result failed hash validation"
                )
            return super().collect(handle)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: OneInvalidCollection(
            target, launches
        ),
    )

    for _ in range(40):
        tick = controller.tick()
        if tick.state == "complete":
            break
    else:
        raise AssertionError(
            "controller did not finish after one invalid label result"
        )

    label = next(
        item
        for item in controller.state["history"]
        if item["stage"] == "label"
    )
    assert label["metrics"]["labeled_count"] == 2
    assert label["metrics"]["failed_frame_indices"] == [0]
    assert label["tasks"][0]["failure_kind"] == "result_validation_failure"
    assert label["tasks"][0]["retryable"] is False


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_label_submission_rejection_fails_before_submitting_siblings(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "labeling:\n  backend: toy\n",
            (
                "labeling:\n"
                "  backend: vasp\n"
                "  input_path: ./INCAR\n"
                "  resource_path: ./potpaw\n"
                "  potcar_manifest_path: ./vasp-resources.json\n"
                "  structures_per_job: 1\n"
                "  max_concurrent: 2\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class RejectedLabelSubmission(ImmediateExecutor):
        def launch(self, task):
            if task.stage == "label":
                raise PermanentExecutionError(
                    "Slurm rejected the labeling target"
                )
            return super().launch(task)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: RejectedLabelSubmission(
            target, launches
        ),
    )

    for _ in range(20):
        tick = controller.tick()
        if tick.state == "failed":
            break
    else:
        raise AssertionError("label submission rejection was not terminal")

    tasks = controller.state["current"]["tasks"]
    assert tasks[0]["failure_kind"] == "submission_failure"
    assert tasks[0]["retryable"] is True
    assert all(item["handle"] is None for item in tasks[1:])


def test_permanent_single_stage_collection_error_is_terminal(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class InvalidTrainingCollection(ImmediateExecutor):
        def collect(self, _handle):
            raise PermanentExecutionError(
                "remote training result failed validation"
            )

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: InvalidTrainingCollection(
            target, launches
        ),
    )

    assert controller.tick().state == "running"
    failed = controller.tick()

    assert failed.state == "failed"
    assert failed.stage == "train"
    assert controller.state["current"]["terminal_failure"] is True
    assert (
        controller.state["current"]["failure_kind"]
        == "result_validation_failure"
    )


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_stalls_when_md_wave_has_no_safe_candidate_frames(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class EmptyExploreExecutor(ImmediateExecutor):
        def launch(self, task):
            handle = super().launch(task)
            if task.stage == "explore":
                result_path = task.bundle / "result.json"
                result = json.loads(result_path.read_text(encoding="utf-8"))
                result["artifacts"].pop("candidates")
                result["metrics"]["candidate_count"] = 0
                result_path.write_text(
                    json.dumps(result), encoding="utf-8"
                )
            return handle

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: EmptyExploreExecutor(
            target, launches
        ),
    )

    for _ in range(10):
        tick = controller.tick()
        if tick.state == "stalled":
            break
    else:
        raise AssertionError("empty MD wave did not enter stalled")

    assert tick.detail.startswith(
        "MD exploration produced no safe candidate frames"
    )
    assert controller.state["current"]["stage"] == "explore"
    assert all(
        item.get("collected_bundle")
        for item in controller.state["current"]["tasks"]
    )


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_group_merge_failure_can_retry_collected_results(
    tmp_path,
    monkeypatch,
):
    from NepTrain.core.workflow_iteration import (
        WorkflowIterationAdapter,
        WorkflowIterationError,
    )

    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    original_merge = WorkflowIterationAdapter.merge_explore_outcomes
    failures = {"remaining": 1}

    def fail_once(self, context, outcomes):
        if failures["remaining"]:
            failures["remaining"] -= 1
            raise WorkflowIterationError("temporary merge failure")
        return original_merge(self, context, outcomes)

    monkeypatch.setattr(
        WorkflowIterationAdapter,
        "merge_explore_outcomes",
        fail_once,
    )
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(
            target, launches
        ),
    )

    for _ in range(10):
        tick = controller.tick()
        if tick.state == "failed":
            break
    else:
        raise AssertionError("injected group merge failure was not observed")

    assert all(
        item.get("collected_bundle")
        for item in controller.state["current"]["tasks"]
    )
    controller.retry()
    assert controller.state["state"] == "launching"
    assert controller.state["current"]["merge_retry_count"] == 1

    controller.tick()
    assert any(
        item["stage"] == "explore"
        for item in controller.state["history"]
    )


def test_controller_waits_and_reuses_task_after_submission_throttle(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    deferred = {"remaining": 1}

    class DeferredOnceExecutor(ImmediateExecutor):
        def launch(self, task):
            if deferred["remaining"]:
                deferred["remaining"] -= 1
                raise SubmissionDeferred(
                    "Job violates accounting/QOS policy "
                    "(job submit limit, user's size and/or time limits)"
                )
            return super().launch(task)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: DeferredOnceExecutor(target, launches),
    )

    first = controller.tick()
    first_task_id = controller.state["current"]["task_id"]
    second = controller.tick()

    assert first.state == "waiting"
    assert second.state == "running"
    assert controller.state["current"]["task_id"] == first_task_id
    assert controller.state["current"]["attempt"] == 1
    assert "terminal_failure" not in controller.state["current"]
    assert launches == [("train", "gpu")]


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_md_wave_retry_preserves_completed_attempts(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    text = config.read_text(encoding="utf-8")
    second_route = """
    - id: second
      structures: [./structures.xyz]
      template_path: ./lammps.in
      conditions:
        temperature_path: [500]
        production_temperatures: [500]
        pressure: 0
      progression:
        steps:
          smoke_passed: 2
          short_stable: 8
          long_stable: 32
          production_ready: 128
        replicas:
          smoke_passed: 1
          short_stable: 1
          long_stable: 2
          production_ready: 3
"""
    text = text.replace(
        "  candidate_pool:\n", second_route + "  candidate_pool:\n"
    )
    text = text.replace(
        "    label: {executor: process}\n",
        "    label: {executor: process}\n    md2: {executor: process}\n",
    )
    text = text.replace(
        "  sampling_route_targets: {}\n",
        "  sampling_route_targets:\n    second: md2\n",
    )
    config.write_text(text, encoding="utf-8")
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    failed_once = {"md2": False}

    class FailOnceExecutor(ImmediateExecutor):
        def inspect(self, handle):
            if self.target.name == "md2" and not failed_once["md2"]:
                failed_once["md2"] = True
                return ExecutionStatus("failed", "node failure")
            return ExecutionStatus("completed")

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: FailOnceExecutor(target, launches),
    )
    controller.tick()
    controller.tick()
    assert controller.tick().state == "failed"
    current = controller.state["current"]
    failed_task = next(
        item for item in current["tasks"] if item["target"] == "md2"
    )
    completed_task = next(
        item for item in current["tasks"] if item["target"] == "md"
    )
    assert failed_task["terminal_failure"] is True
    assert completed_task["collected_bundle"]
    # The initial MD wave submits in parallel; either launch order is valid.
    assert sorted(
        target for stage, target in launches if stage == "explore"
    ) == ["md", "md2"]
    launches_before_retry = len(launches)
    completed_task_id = completed_task["task_id"]
    completed_bundle = completed_task["collected_bundle"]
    failed_task_id = failed_task["task_id"]

    controller.retry()
    assert completed_task["task_id"] == completed_task_id
    assert completed_task["collected_bundle"] == completed_bundle
    assert failed_task["task_id"] != failed_task_id
    controller.tick()
    controller.tick()

    assert [
        target
        for stage, target in launches[launches_before_retry:]
        if stage == "explore"
    ] == ["md2"]
    ledger = json.loads(
        (preparation.output_dir / ".neptrain/ledger.json").read_text()
    )
    assert "explore" in ledger["generations"]["1"]["stages"]


class EvaluationStateExecutor(ImmediateExecutor):
    def __init__(self, target, launches, evaluation_metrics):
        super().__init__(target, launches)
        self.evaluation_metrics = evaluation_metrics

    def launch(self, task):
        handle = super().launch(task)
        if task.stage == "evaluate":
            result_path = task.bundle / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            result["metrics"] = dict(self.evaluation_metrics)
            result_path.write_text(json.dumps(result), encoding="utf-8")
        return handle


@pytest.mark.parametrize(
    ("metrics", "expected_state"),
    [
        (
            {
                "accepted": True,
                "workflow_converged": False,
                "workflow_stalled": False,
            },
            "budget_exhausted",
        ),
        (
            {
                "accepted": True,
                "workflow_converged": False,
                "workflow_stalled": True,
            },
            "stalled",
        ),
    ],
)
@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_does_not_report_unconverged_work_as_complete(
    tmp_path, metrics, expected_state
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    def factory(target):
        return EvaluationStateExecutor(target, launches, metrics)

    controller = PersistentController(
        preparation.output_dir, executor_factory=factory
    )
    for _ in range(20):
        tick = controller.tick()
        if tick.state == expected_state:
            break
    else:
        raise AssertionError(f"controller did not reach {expected_state}")

    status = workflow_status(preparation.output_dir)
    assert status.state == expected_state
    assert status.state != "complete"
    if expected_state == "budget_exhausted":
        extend_workflow(preparation.output_dir, 2)
        resumed = workflow_status(preparation.output_dir)
        assert resumed.state == "paused"
        assert "workflow resume" in resumed.next_action


class SameSchedulerIdExecutor(ImmediateExecutor):
    """Model independent Slurm namespaces that reuse one numeric job id."""

    def launch(self, task):
        handle = super().launch(task)
        return ExecutionHandle(
            handle.task_id,
            handle.target,
            "slurm",
            "12345",
            handle.local_bundle,
        )


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_controller_namespaces_equal_slurm_job_ids_by_target(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: SameSchedulerIdExecutor(target, launches),
    )

    for _ in range(20):
        if controller.tick().state == "complete":
            break
    else:
        raise AssertionError("controller did not complete")

    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert len(state["history"]) == 8
    execution_ids = {
        task["handle"]["execution_id"]
        for item in state["history"]
        for task in (
            item["tasks"]
            if item.get("kind") == "task_group"
            else [item]
        )
    }
    assert execution_ids == {"12345"}
    assert [
        (
            item["tasks"][0]["target"]
            if item.get("kind") == "task_group"
            else item["target"]
        )
        for item in state["history"]
    ] == [
        "gpu",
        "md",
        "cpu",
        "label",
        "cpu",
        "cpu",
        "gpu",
        "cpu",
    ]

    status = workflow_status(preparation.output_dir)
    assert len(status.jobs) == 8
    assert {job["job_id"] for job in status.jobs} == {"12345"}
    assert [job["script"] for job in status.jobs] == [
        "gpu/train",
        "md/explore",
        "cpu/select",
        "label/label",
        "cpu/diagnose",
        "cpu/merge",
        "gpu/retrain",
        "cpu/evaluate",
    ]


def test_controller_refuses_drifted_workflow_inputs(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    (
        preparation.output_dir
        / "inputs/sampling/routes/default/structures/0.xyz"
    ).write_text(
        "changed\n", encoding="utf-8"
    )

    with pytest.raises(ControllerError, match="artifact drifted"):
        PersistentController(preparation.output_dir)


def test_process_executor_detaches_and_reports_completion(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    (bundle / "execution.json").write_text("{", encoding="utf-8")
    script = _write(
        tmp_path / "dummy_worker.py",
        """
import json
import os
import pathlib
import sys
assert os.environ['LAUNCH_VERSION'] == 'prepared'
bundle = pathlib.Path(sys.argv[-1])
(bundle / 'result').mkdir(exist_ok=True)
(bundle / 'result.json').write_text('{}')
(bundle / 'execution.json').write_text(json.dumps({'state': 'COMPLETED'}))
""",
    )
    task = StageTask("abc", "demo", 1, "train", "local", bundle)
    setup = _write(tmp_path / "setup.sh", "export LAUNCH_VERSION=prepared\n")
    (bundle / "target-setup.sh").write_text(setup.read_text())
    setup.write_text("exit 99\n")
    executor = ProcessExecutor(
        ExecutionTarget(
            "local",
            "process",
            command=f"{sys.executable} {script}",
            setup_script=str(setup),
        )
    )

    handle = executor.launch(task)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        status = executor.inspect(handle)
        if status.terminal:
            break
        time.sleep(0.01)

    assert status.state == "completed"
    assert executor.collect(handle) == bundle


def test_process_executor_reports_corrupt_execution_metadata_as_failed(
    tmp_path, monkeypatch
):
    bundle = tmp_path / "task"
    bundle.mkdir()
    (bundle / "execution.json").write_text("{", encoding="utf-8")
    local = ProcessExecutor(ExecutionTarget("local", "process"))
    handle = ExecutionHandle("abc", "local", "process", "999999", str(bundle))

    local_status = local.inspect(handle)

    assert local_status.state == "failed"
    assert "execution descriptor is unreadable" in local_status.detail

    remote = ProcessExecutor(
        ExecutionTarget(
            "remote",
            "process",
            host="fixture",
            work_root="/remote/work",
        )
    )
    monkeypatch.setattr(
        remote.transport,
        "run_script",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            [], 0, "{", ""
        ),
    )
    remote_handle = ExecutionHandle(
        "abc",
        "remote",
        "process",
        "123",
        str(bundle),
        remote_bundle="/remote/work/task",
    )

    remote_status = remote.inspect(remote_handle)

    assert remote_status.state == "failed"
    assert "remote execution descriptor is unreadable" in remote_status.detail


def test_process_executor_cancels_its_own_process_group(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    script = _write(
        tmp_path / "slow_worker.py",
        """
import time
time.sleep(30)
""",
    )
    task = StageTask("abc", "demo", 1, "train", "local", bundle)
    executor = ProcessExecutor(
        ExecutionTarget(
            "local",
            "process",
            command=f"{sys.executable} {script}",
        )
    )
    handle = executor.launch(task)

    status = executor.cancel(handle)

    assert status.state == "cancelled"
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        completed = subprocess.run(
            ["ps", "-p", handle.execution_id, "-o", "stat="],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            break
        if completed.stdout.strip().startswith("Z"):
            break
        time.sleep(0.02)
    else:
        raise AssertionError("cancelled process group is still running")


class SlurmRunner:
    def __init__(self):
        self.submissions = 0
        self.known = False
        self.state = "RUNNING"
        self.cancelled = []

    def __call__(self, args, **_kwargs):
        args = list(args)
        if args[0] == "bash":
            journal = Path(args[-3])
            receipt = journal / "receipt"
            if not receipt.exists() and args[-1] == "recover":
                return subprocess.CompletedProcess(args, 0, "UNSTARTED", "")
            if not receipt.exists():
                journal.mkdir(parents=True)
                completed = self(["sbatch", "--parsable", "submit.sh"])
                kind, value = ("ERROR", completed.stderr) if completed.returncode else ("JOB", completed.stdout)
                receipt.write_text(f"{kind} {value.strip()}")
            return subprocess.CompletedProcess(args, 0, receipt.read_text(), "")
        if args[0] == "sbatch":
            self.submissions += 1
            self.known = True
            return subprocess.CompletedProcess(args, 0, "123\n", "")
        if args[0] == "squeue" and "--name" in args:
            output = "123|nt-abc\n" if self.known else ""
            return subprocess.CompletedProcess(args, 0, output, "")
        if args[0] == "sacct" and "--name" in args:
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "squeue" and "--jobs" in args:
            output = f"{self.state}\n" if self.state == "RUNNING" else ""
            return subprocess.CompletedProcess(args, 0, output, "")
        if args[0] == "sacct" and "--jobs" in args:
            return subprocess.CompletedProcess(
                args, 0, f"{self.state}|0:0|\n", ""
            )
        if args[0] == "scancel":
            self.cancelled.append(args[1])
            self.state = "CANCELLED"
            return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(args)


def test_slurm_executor_is_idempotent_without_afterok(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    task = StageTask("abc", "demo", 1, "train", "slurm", bundle)
    runner = SlurmRunner()
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="cpu", cpus_per_task=4),
        runner=runner,
    )

    first = executor.launch(task)
    second = executor.launch(task)

    assert first.execution_id == second.execution_id == "123"
    assert runner.submissions == 1
    script = (bundle / "submit.sh").read_text()
    assert "#SBATCH --partition=cpu" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert f"#SBATCH --output={bundle}/stdout-%j.log" in script
    assert "--dependency" not in script
    assert executor.inspect(first).state == "running"
    runner.state = "COMPLETED"
    assert executor.inspect(first).state == "completed"


def test_slurm_executor_selects_memory_tier_from_task_attempt(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    (bundle / "task.json").write_text(
        json.dumps(
            {
                "identity": {"attempt": 7},
                "stage_input": {"memory_tier": 1},
            }
        ),
        encoding="utf-8",
    )
    task = StageTask("abc", "demo", 1, "select", "analysis", bundle)
    executor = SlurmExecutor(
        ExecutionTarget(
            "analysis",
            "slurm",
            partition="cpu",
            memory_ladder=("4G", "8G", "16G"),
        )
    )

    script = executor._write_submission_script(task, str(bundle)).read_text()

    assert "#SBATCH --mem=8G" in script


def test_remote_slurm_executor_submits_a_group_through_one_remote_script(
    tmp_path, monkeypatch,
):
    target = ExecutionTarget(
        "slurm",
        "slurm",
        host="remote",
        work_root="/remote/work",
        partition="cpu",
    )
    tasks = []
    for index in range(2):
        bundle = tmp_path / f"task-{index}"
        bundle.mkdir()
        tasks.append(
            StageTask(
                f"task-{index}",
                "demo",
                1,
                "label",
                "slurm",
                bundle,
            )
        )
    executor = SlurmExecutor(target)
    calls = []

    remote = tmp_path / "remote"
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    counter = tmp_path / "calls"
    _write(tmp_path / "sbatch", f'#!/bin/sh\necho yes >> "{counter}"\necho $((100 + $(wc -l < "{counter}")))\n').chmod(0o755)
    executor.transport.resolve_remote_path = lambda _path: str(remote)

    def fake_deploy_many(received, *, resolved_root=None):
        assert list(received) == tasks
        bundles = [remote / "demo" / "jobs" / task.bundle.name for task in tasks]
        for task, destination in zip(tasks, bundles):
            assert (task.bundle / "submit.sh").is_file()
            shutil.copytree(task.bundle, destination, dirs_exist_ok=True)
        return tuple(map(str, bundles))

    def fake_run_script(script, *arguments, **_kwargs):
        calls.append(arguments)
        return subprocess.run(["bash", "-s", "--", *arguments], input=script, text=True, capture_output=True)

    executor.transport.deploy_many = fake_deploy_many
    executor.transport.run_script = fake_run_script

    handles = executor.launch_many(tasks)

    assert len(calls) == 1
    assert executor.launch_many(tasks) == handles
    assert counter.read_text().splitlines() == ["yes", "yes"]
    assert [handle.execution_id for handle in handles] == ["101", "102"]
    assert all(
        isinstance(handle, ExecutionHandle)
        for handle in handles
    )


def test_remote_slurm_executor_inspects_a_group_through_one_remote_script(
    tmp_path,
):
    executor = SlurmExecutor(
        ExecutionTarget(
            "slurm",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
        )
    )
    handles = tuple(
        ExecutionHandle(
            f"task-{index}",
            "slurm",
            "slurm",
            str(101 + index),
            str(tmp_path / f"task-{index}"),
            remote_bundle=f"/remote/work/demo/jobs/task-{index}",
        )
        for index in range(3)
    )
    calls = []

    def fake_run_script(script, *arguments, **_kwargs):
        calls.append((script, arguments))
        return subprocess.CompletedProcess(
            ["ssh"],
            0,
            (
                "W\t0\tNONE\n"
                "W\t1\tCOMPLETED\n"
                "W\t2\tFAILED\n"
                "Q\t101\tPENDING\n"
                "A\t103\tOUT_OF_MEMORY\t0:9\n"
            ),
            "",
        )

    executor.transport.run_script = fake_run_script

    statuses = executor.inspect_many(handles)

    assert len(calls) == 1
    assert calls[0][1] == (
        "/remote/work/demo/jobs/task-0",
        "101",
        "/remote/work/demo/jobs/task-1",
        "102",
        "/remote/work/demo/jobs/task-2",
        "103",
    )
    assert [status.state for status in statuses] == [
        "running",
        "completed",
        "failed",
    ]
    assert statuses[2].failure_kind == "out_of_memory"


def test_remote_slurm_executor_cancels_a_group_with_batched_scheduler_calls(
    tmp_path,
):
    executor = SlurmExecutor(
        ExecutionTarget(
            "slurm",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
        )
    )
    handles = tuple(
        ExecutionHandle(
            f"task-{index}",
            "slurm",
            "slurm",
            str(101 + index),
            str(tmp_path / f"task-{index}"),
            remote_bundle=f"/remote/work/demo/jobs/task-{index}",
        )
        for index in range(3)
    )
    calls = []

    def fake_run_script(script, *arguments, **_kwargs):
        calls.append((script, arguments))
        if "scancel" in script:
            assert arguments == ("101", "103")
            return subprocess.CompletedProcess(["ssh"], 0, "", "")
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                ["ssh"],
                0,
                (
                    "W\t0\tNONE\n"
                    "W\t1\tCOMPLETED\n"
                    "W\t2\tNONE\n"
                    "Q\t101\tRUNNING\n"
                    "Q\t103\tPENDING\n"
                ),
                "",
            )
        return subprocess.CompletedProcess(
            ["ssh"],
            0,
            (
                "W\t0\tNONE\n"
                "W\t1\tNONE\n"
                "A\t101\tCANCELLED\t0:0\n"
                "A\t103\tCANCELLED\t0:0\n"
            ),
            "",
        )

    executor.transport.run_script = fake_run_script

    statuses = executor.cancel_many(handles)

    assert len(calls) == 3
    assert sum("scancel" in script for script, _ in calls) == 1
    assert [status.state for status in statuses] == [
        "cancelled",
        "completed",
        "cancelled",
    ]


def test_slurm_executor_does_not_claim_historical_same_name_job(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    task = StageTask("abc", "demo", 1, "train", "slurm", bundle)

    class HistoricalRunner(SlurmRunner):
        def __call__(self, args, **kwargs):
            args = list(args)
            if args[0] == "squeue" and "--name" in args:
                return subprocess.CompletedProcess(args, 0, "", "")
            if args[0] == "sacct" and "--name" in args:
                return subprocess.CompletedProcess(
                    args, 0, "111|nt-abc\n", ""
                )
            return super().__call__(args, **kwargs)

    runner = HistoricalRunner()
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="cpu"),
        runner=runner,
    )

    handle = executor.launch(task)

    assert handle.execution_id == "123"
    assert runner.submissions == 1


def test_slurm_executor_recognizes_site_annotated_cancelled_state(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    task = StageTask("abc", "demo", 1, "label", "slurm", bundle)
    runner = SlurmRunner()
    runner.known = True
    runner.state = "CANCELLED by 1478400058"
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="gpu"), runner=runner
    )
    handle = ExecutionHandle("abc", "slurm", "slurm", "123", str(bundle))

    status = executor.inspect(handle)

    assert status.state == "failed"
    assert status.detail == "Slurm CANCELLED exit=0:0"


def test_slurm_executor_classifies_out_of_memory_as_non_retryable_kind(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    runner = SlurmRunner()
    runner.state = "OUT_OF_MEMORY"
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="gpu"), runner=runner
    )
    handle = ExecutionHandle("abc", "slurm", "slurm", "123", str(bundle))

    status = executor.inspect(handle)

    assert status.state == "failed"
    assert status.failure_kind == "out_of_memory"
    assert status.detail == "Slurm OUT_OF_MEMORY exit=0:0"


def test_execution_failure_kind_classifies_scf_nonconvergence():
    assert (
        execution_module._failure_kind(
            "VASP electronic SCF did not converge in /tmp/calculation"
        )
        == "non_convergence"
    )


@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        ("DeviceShortfall; owner=All fixed solver storage", "device_shortfall"),
        (
            "AllocationFailed; VMM orbital promotion; CUDA_ERROR_OUT_OF_MEMORY",
            "device_allocation_failure",
        ),
        ("AllocationFailed; trial onsite density; out of memory", "device_allocation_failure"),
        ("out of memory", "out_of_memory"),
    ],
)
def test_execution_failure_kind_distinguishes_cuda_capacity_from_oom(reason, kind):
    assert execution_module._failure_kind(f"Reason: {reason}") == kind


@pytest.mark.parametrize(
    "state,kind",
    [("NODE_FAIL", "node_failure"), ("TIMEOUT", "timeout"), ("OUT_OF_MEMORY", "out_of_memory")],
)
@pytest.mark.parametrize(
    "worker", [None, ExecutionStatus("failed", "worker error", "device_allocation_failure")]
)
def test_slurm_terminal_state_classifies_infrastructure_failure(state, kind, worker):
    status = SlurmExecutor._execution_status(worker, execution_module.SlurmQuery(state, "1:0"))
    assert status.state == "failed"
    assert status.failure_kind == kind
    assert f"Slurm {state} exit=1:0" in status.detail


def test_remote_slurm_failure_collection_is_compact(tmp_path):
    executor = SlurmExecutor(
        ExecutionTarget(
            "dft",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
        )
    )
    fetched = []

    def fake_run_script(script, *arguments, **kwargs):
        assert arguments == ("/remote/work/task",)
        assert 'find "$path" -type f -print' in script
        return subprocess.CompletedProcess(
            ["ssh"],
            0,
            stdout=(
                ".output-building-123/retry-0002/OUTCAR\n"
                ".output-building-123/retry-0002/vasp.out\n"
                ".output-building-123/retry-0002/PROCAR\n"
                "../outside/OUTCAR\n"
            ),
            stderr="",
        )

    def fake_fetch(remote_root, members, destination_root):
        fetched.append(
            (str(remote_root), tuple(members), Path(destination_root))
        )
        return tuple(str(member) for member in members)

    executor.transport.run_script = fake_run_script
    executor.transport.fetch_paths = fake_fetch
    handle = ExecutionHandle(
        task_id="abc",
        target="dft",
        executor="slurm",
        execution_id="701234",
        local_bundle=str(tmp_path / "task"),
        remote_bundle="/remote/work/task",
    )

    evidence = executor.collect_failure(handle)

    assert evidence == (
        tmp_path / "task" / "failure-evidence" / "slurm-701234"
    )
    assert fetched == [
        (
            "/remote/work/task",
            (
                "execution.json",
                "submit.sh",
                "stdout-701234.log",
                ".output-building-123/retry-0002/OUTCAR",
                ".output-building-123/retry-0002/vasp.out",
            ),
            evidence,
        )
    ]


def test_slurm_executor_preserves_worker_failure_detail(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    (bundle / "execution.json").write_text(
        json.dumps(
            {
                "state": "FAILED",
                "error": (
                    "VASP electronic SCF did not converge in calculation"
                ),
            }
        ),
        encoding="utf-8",
    )
    runner = SlurmRunner()
    runner.state = "FAILED"
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="gpu"),
        runner=runner,
    )
    handle = ExecutionHandle("abc", "slurm", "slurm", "123", str(bundle))

    status = executor.inspect(handle)

    assert status.state == "failed"
    assert status.failure_kind == "non_convergence"
    assert status.detail == (
        "VASP electronic SCF did not converge in calculation; "
        "Slurm FAILED exit=0:0"
    )


def test_slurm_submission_limit_is_deferred_instead_of_failed(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    task = StageTask("abc", "demo", 1, "train", "slurm", bundle)

    class ThrottledRunner(SlurmRunner):
        def __call__(self, args, **kwargs):
            args = list(args)
            if args[0] == "sbatch":
                self.submissions += 1
                return subprocess.CompletedProcess(
                    args,
                    1,
                    "",
                    "sbatch: error: QOSMaxSubmitJobPerUserLimit",
                )
            return super().__call__(args, **kwargs)

    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="cpu"),
        runner=ThrottledRunner(),
    )

    with pytest.raises(SubmissionDeferred, match="QOSMaxSubmitJobPerUserLimit"):
        executor.launch(task)


def test_slurm_permanent_submission_rejection_is_terminal(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    task = StageTask("abc", "demo", 1, "train", "slurm", bundle)

    class RejectedRunner(SlurmRunner):
        def __call__(self, args, **kwargs):
            args = list(args)
            if args[0] == "sbatch":
                return subprocess.CompletedProcess(
                    args,
                    1,
                    "",
                    "sbatch: error: invalid partition specified",
                )
            return super().__call__(args, **kwargs)

    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="missing"),
        runner=RejectedRunner(),
    )

    with pytest.raises(
        PermanentExecutionError,
        match="invalid partition specified",
    ):
        executor.launch(task)


def test_slurm_wall_time_policy_rejection_is_terminal(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    task = StageTask("abc", "demo", 1, "explore", "slurm", bundle)

    class RejectedRunner(SlurmRunner):
        def __call__(self, args, **kwargs):
            args = list(args)
            if args[0] == "sbatch":
                return subprocess.CompletedProcess(
                    args,
                    1,
                    "",
                    "sbatch: error: QOSMaxWallDurationPerJobLimit\n"
                    "sbatch: error: Batch job submission failed: Job violates "
                    "accounting/QOS policy (job submit limit, user's size "
                    "and/or time limits)",
                )
            return super().__call__(args, **kwargs)

    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="cpu", time="86400"),
        runner=RejectedRunner(),
    )

    with pytest.raises(
        PermanentExecutionError,
        match="QOSMaxWallDurationPerJobLimit",
    ):
        executor.launch(task)


def test_slurm_terminal_state_overrides_stale_running_worker_file(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    (bundle / "execution.json").write_text(
        json.dumps({"state": "RUNNING"}), encoding="utf-8"
    )
    runner = SlurmRunner()
    runner.state = "CANCELLED by 1478400058"
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="gpu"), runner=runner
    )
    handle = ExecutionHandle("abc", "slurm", "slurm", "123", str(bundle))

    assert executor.inspect(handle).state == "failed"


def test_slurm_executor_recovers_completed_worker_before_resubmitting(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    (bundle / "execution.json").write_text(
        json.dumps({"state": "COMPLETED"}), encoding="utf-8"
    )
    task = StageTask("abc", "demo", 1, "train", "slurm", bundle)
    runner = SlurmRunner()
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="cpu"), runner=runner
    )

    handle = executor.launch(task)

    assert handle.execution_id == "recovered-completed"
    assert runner.submissions == 0
    assert executor.inspect(handle).state == "completed"


def test_slurm_executor_cancels_the_exact_current_job(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    runner = SlurmRunner()
    executor = SlurmExecutor(
        ExecutionTarget("slurm", "slurm", partition="cpu"), runner=runner
    )
    handle = ExecutionHandle("abc", "slurm", "slurm", "123", str(bundle))

    status = executor.cancel(handle)

    assert status.state == "cancelled"
    assert runner.cancelled == ["123"]


def test_remote_slurm_cancel_runs_on_the_target_host(tmp_path):
    bundle = tmp_path / "task"
    bundle.mkdir()
    calls = []
    state = {"cancelled": False}

    def runner(args, **_kwargs):
        args = list(args)
        calls.append(args)
        if args[9:14] == [
            "remote",
            "bash",
            "-s",
            "--",
            "/remote/task",
        ]:
            command = args[14:]
            if not command:
                return subprocess.CompletedProcess(args, 3, "", "")
            if command[0] == "squeue":
                output = "" if state["cancelled"] else "RUNNING\n"
                return subprocess.CompletedProcess(args, 0, output, "")
            if command[0] == "sacct":
                output = (
                    "CANCELLED|0:0|\n"
                    if state["cancelled"]
                    else "RUNNING|0:0|\n"
                )
                return subprocess.CompletedProcess(args, 0, output, "")
            if command[0] == "scancel":
                state["cancelled"] = True
                return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(args)

    executor = SlurmExecutor(
        ExecutionTarget(
            "remote",
            "slurm",
            host="remote",
            work_root="/remote/root",
            partition="cpu",
        ),
        runner=runner,
    )
    handle = ExecutionHandle(
        "abc",
        "remote",
        "slurm",
        "321",
        str(bundle),
        remote_bundle="/remote/task",
    )

    status = executor.cancel(handle)

    assert status.state == "cancelled"
    assert any(call[-2:] == ["scancel", "321"] for call in calls)


class CancellableExecutor:
    def __init__(self, target, cancellations):
        self.target = target
        self.cancellations = cancellations

    def cancel(self, handle):
        self.cancellations.append((handle.target, handle.execution_id))
        return ExecutionStatus("cancelled", "test cancellation accepted")


def test_group_stop_uses_one_batch_cancellation_per_target(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    tasks = []
    for index in range(3):
        task_id = f"task-{index}"
        target_name = "cpu" if index == 1 else "label"
        bundle = preparation.output_dir / ".neptrain/jobs" / task_id
        tasks.append(
            {
                "task_id": task_id,
                "target": target_name,
                "bundle": str(bundle),
                "handle": {
                    "task_id": task_id,
                    "target": target_name,
                    "executor": "slurm",
                    "execution_id": str(101 + index),
                    "local_bundle": str(bundle),
                },
            }
        )
    controller.state["state"] = "stopped"
    controller.state["current"] = {
        "kind": "task_group",
        "generation": 1,
        "stage": "label",
        "resource": "labeling",
        "attempt": 1,
        "tasks": tasks,
    }
    controller._save()
    batches = []

    class BatchCancellableExecutor:
        def __init__(self, target_name):
            self.target_name = target_name

        def cancel_many(self, handles):
            batches.append(
                (
                    self.target_name,
                    [handle.execution_id for handle in handles],
                )
            )
            return tuple(
                ExecutionStatus("cancelled", "batch cancellation accepted")
                for _ in handles
            )

        def cancel(self, _handle):
            raise AssertionError("single-task cancellation should not run")

    result = stop_workflow(
        preparation.output_dir,
        executor_factory=lambda target: BatchCancellableExecutor(target.name),
    )

    assert batches == [
        ("label", ["101", "103"]),
        ("cpu", ["102"]),
    ]
    assert [
        item["action"]
        for item in result["current_execution"]["tasks"]
    ] == ["cancelled", "cancelled", "cancelled"]
    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert [
        item["observed_state"] for item in state["current"]["tasks"]
    ] == ["cancelled", "cancelled", "cancelled"]


def test_stop_prepared_workflow_is_an_idempotent_no_op(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)

    result = stop_workflow(preparation.output_dir)

    assert result["controller"] == "already_stopped"
    assert result["current_execution"]["action"] == "none"
    assert not workspace.controller_file.exists()
    assert not workspace.ledger.exists()
    status = workflow_status(preparation.output_dir)
    assert status.state == "prepared"
    assert "workflow run" in status.next_action


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_stop_complete_workflow_does_not_rewrite_it_as_paused(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: ImmediateExecutor(target, []),
    )
    for _ in range(20):
        if controller.tick().state == "complete":
            break
    else:
        raise AssertionError("controller did not complete")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    ledger_before = workspace.ledger.read_bytes()

    result = stop_workflow(preparation.output_dir)

    assert result["current_execution"]["action"] == "none"
    assert workspace.ledger.read_bytes() == ledger_before
    assert workflow_status(preparation.output_dir).state == "complete"


def test_stop_workflow_cancels_and_archives_current_execution_by_default(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    controller.state["state"] = "stopped"
    controller.state["current"] = {
        "task_id": "task-1",
        "generation": 1,
        "stage": "train",
        "resource": "training",
        "target": "gpu",
        "attempt": 1,
        "bundle": str(preparation.output_dir / ".neptrain/jobs/task-1"),
        "handle": {
            "task_id": "task-1",
            "target": "gpu",
            "executor": "slurm",
            "execution_id": "123",
            "local_bundle": str(
                preparation.output_dir / ".neptrain/jobs/task-1"
            ),
        },
    }
    controller._save()
    cancellations = []

    result = stop_workflow(
        preparation.output_dir,
        executor_factory=lambda target: CancellableExecutor(
            target, cancellations
        ),
    )

    assert result["controller"] == "already_stopped"
    assert result["current_execution"]["action"] == "cancelled"
    assert cancellations == [("gpu", "123")]
    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert state["current"] is None
    assert state["history"][-1]["cancellation"]["execution_id"] == "123"
    assert state["state"] == "stopped"
    status = workflow_status(preparation.output_dir)
    assert status.state == "paused"
    assert status.jobs[-1]["state"] == "CANCELLED"


def test_stop_workflow_preserves_current_until_cancellation_is_terminal(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(preparation.output_dir)
    controller.state["state"] = "stopped"
    controller.state["current"] = {
        "task_id": "task-1",
        "generation": 1,
        "stage": "train",
        "resource": "training",
        "target": "gpu",
        "attempt": 1,
        "bundle": str(preparation.output_dir / ".neptrain/jobs/task-1"),
        "handle": {
            "task_id": "task-1",
            "target": "gpu",
            "executor": "slurm",
            "execution_id": "123",
            "local_bundle": str(
                preparation.output_dir / ".neptrain/jobs/task-1"
            ),
        },
    }
    controller._save()

    class PendingCancellation:
        def cancel(self, _handle):
            return ExecutionStatus(
                "cancelling", "scheduler accepted cancellation"
            )

    result = stop_workflow(
        preparation.output_dir,
        cancel_jobs=True,
        executor_factory=lambda _target: PendingCancellation(),
    )

    assert result["current_execution"]["action"] == "cancelling"
    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert state["current"]["handle"]["execution_id"] == "123"
    assert state["current"]["cancellation_requested_at"]
    assert state["history"] == []
    ledger = json.loads(
        (preparation.output_dir / ".neptrain/ledger.json").read_text()
    )
    stop_event = ledger["execution_events"][-1]
    assert stop_event["event"] == "workflow_stop"
    assert stop_event["cancel_jobs"] is True
    assert stop_event["current_execution"]["action"] == "cancelling"


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_group_stop_preserves_completed_labels_and_skips_cancelled_shard(
    tmp_path,
):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "labeling:\n  backend: toy\n",
            (
                "labeling:\n"
                "  backend: vasp\n"
                "  input_path: ./INCAR\n"
                "  resource_path: ./potpaw\n"
                "  potcar_manifest_path: ./vasp-resources.json\n"
                "  structures_per_job: 1\n"
                "  max_concurrent: 2\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    cancelled_ids = set()
    inspected_ids = []

    class StopAwareExecutor(ImmediateExecutor):
        def inspect(self, handle):
            inspected_ids.append(handle.execution_id)
            if handle.execution_id in cancelled_ids:
                return ExecutionStatus("cancelled", "fixture cancellation")
            return ExecutionStatus("completed")

        def cancel(self, handle):
            cancelled_ids.add(handle.execution_id)
            return ExecutionStatus("cancelled", "fixture cancellation")

    factory = lambda target: StopAwareExecutor(target, launches)
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=factory,
    )
    for _ in range(30):
        controller.tick()
        current = controller.state.get("current") or {}
        if (
            current.get("stage") == "label"
            and sum(
                bool(item.get("collected_bundle"))
                for item in current.get("tasks", [])
            )
            == 2
            and sum(
                bool(item.get("handle"))
                and not item.get("collected_bundle")
                for item in current.get("tasks", [])
            )
            == 1
        ):
            break
    else:
        raise AssertionError("controller did not reach a partially collected label group")

    original_ids = [item["task_id"] for item in current["tasks"]]
    result = stop_workflow(
        preparation.output_dir,
        executor_factory=factory,
    )

    assert result["current_execution"]["action"] == "group_cancellation_requested"
    stopped = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert stopped["current"] is not None
    assert sum(
        bool(item.get("collected_bundle"))
        for item in stopped["current"]["tasks"]
    ) == 2
    status = workflow_status(preparation.output_dir)
    assert status.state == "paused"
    assert [job["state"] for job in status.jobs[-3:]] == [
        "COMPLETED",
        "COMPLETED",
        "CANCELLED",
    ]
    inspected_before_resume = list(inspected_ids)

    resumed = PersistentController(
        preparation.output_dir,
        executor_factory=factory,
    )
    resumed.resume_stopped()
    current = resumed.state["current"]
    assert inspected_ids == inspected_before_resume
    assert current["attempt"] == 1
    assert [item["task_id"] for item in current["tasks"]] == original_ids
    assert all(
        item.get("collected_bundle") for item in current["tasks"][:2]
    )
    assert current["tasks"][2]["terminal_failure"] is True
    assert current["tasks"][2]["retryable"] is False
    assert current["tasks"][2]["failure_kind"] == "cancelled"

    resumed.tick()
    label = next(
        item
        for item in resumed.state["history"]
        if item["stage"] == "label"
    )
    assert label["metrics"]["labeled_count"] == 2
    assert label["metrics"]["failed_frame_indices"] == [2]


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_group_stop_retries_all_labels_when_none_were_collected(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "labeling:\n  backend: toy\n",
            (
                "labeling:\n"
                "  backend: vasp\n"
                "  input_path: ./INCAR\n"
                "  resource_path: ./potpaw\n"
                "  potcar_manifest_path: ./vasp-resources.json\n"
                "  structures_per_job: 1\n"
                "  max_concurrent: 2\n"
            ),
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []
    cancelled_ids = set()
    inspected_ids = []

    class StopAwareExecutor(ImmediateExecutor):
        def inspect(self, handle):
            inspected_ids.append(handle.execution_id)
            if handle.execution_id in cancelled_ids:
                return ExecutionStatus("cancelled", "fixture cancellation")
            return ExecutionStatus("completed")

        def cancel(self, handle):
            cancelled_ids.add(handle.execution_id)
            return ExecutionStatus("cancelled", "fixture cancellation")

    factory = lambda target: StopAwareExecutor(target, launches)
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=factory,
    )
    for _ in range(30):
        controller.tick()
        current = controller.state.get("current") or {}
        if (
            current.get("stage") == "label"
            and sum(
                bool(item.get("handle"))
                for item in current.get("tasks", [])
            )
            == 2
            and not any(
                item.get("collected_bundle")
                for item in current.get("tasks", [])
            )
        ):
            break
    else:
        raise AssertionError("controller did not reach an active label group")

    original_ids = [item["task_id"] for item in current["tasks"]]
    stop_workflow(
        preparation.output_dir,
        executor_factory=factory,
    )
    inspected_before_resume = list(inspected_ids)

    resumed = PersistentController(
        preparation.output_dir,
        executor_factory=factory,
    )
    resumed.resume_stopped()
    current = resumed.state["current"]

    assert inspected_ids == inspected_before_resume
    assert resumed.state["state"] == "launching"
    assert current["attempt"] == 2
    assert [item["task_id"] for item in current["tasks"]] != original_ids
    assert all(item.get("handle") is None for item in current["tasks"])
    assert all(not item.get("terminal_failure") for item in current["tasks"])
    assert all(len(item["retry_history"]) == 1 for item in current["tasks"])


class FailingExecutor:
    def __init__(self, target, task_ids):
        self.target = target
        self.task_ids = task_ids

    def launch(self, task):
        self.task_ids.append(task.task_id)
        return ExecutionHandle(
            task.task_id,
            task.target,
            "process",
            f"failed-{len(self.task_ids)}",
            str(task.bundle),
        )

    def inspect(self, _handle):
        return ExecutionStatus("failed", "intentional failure")

    def collect(self, _handle):
        raise AssertionError("failed executions cannot be collected")


def test_controller_retry_creates_a_new_traceable_attempt(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    task_ids = []
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: FailingExecutor(target, task_ids),
    )

    assert controller.tick().state == "running"
    assert controller.tick().state == "failed"
    controller.retry()
    assert controller.tick().state == "running"

    assert len(task_ids) == 2
    assert task_ids[0] != task_ids[1]
    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert state["current"]["attempt"] == 2
    assert state["history"][0]["failure"] == "intentional failure"


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_selection_oom_automatically_advances_memory_ladder(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    text = config.read_text(encoding="utf-8").replace(
        "    cpu: {executor: process}\n",
        (
            "    cpu:\n"
            "      executor: slurm\n"
            "      partition: cpu\n"
            "      memory_ladder: [4G, 8G, 16G]\n"
        ),
    )
    config.write_text(text, encoding="utf-8")
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    launches = []

    class SelectOomOnceExecutor(ImmediateExecutor):
        def launch(self, task):
            handle = super().launch(task)
            descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))
            if task.stage == "select" and descriptor["identity"]["attempt"] == 1:
                return ExecutionHandle(
                    task.task_id,
                    task.target,
                    "slurm",
                    "oom-select",
                    str(task.bundle),
                )
            return handle

        def inspect(self, handle):
            if handle.execution_id == "oom-select":
                return ExecutionStatus(
                    "failed",
                    "Slurm OUT_OF_MEMORY exit=0:125",
                    "out_of_memory",
                )
            return super().inspect(handle)

    controller = PersistentController(
        preparation.output_dir,
        executor_factory=lambda target: SelectOomOnceExecutor(target, launches),
    )

    for _ in range(50):
        tick = controller.tick()
        if tick.state == "complete":
            break
    else:
        raise AssertionError("controller did not recover from selection OOM")

    select_history = [
        item for item in controller.state["history"] if item["stage"] == "select"
    ]
    assert [item["attempt"] for item in select_history] == [1, 2]
    assert select_history[0]["failure_kind"] == "out_of_memory"
    assert select_history[0]["automatic_retry"] == "oom_memory_ladder"
    assert select_history[0]["memory_tier"] == 0
    assert select_history[1]["memory_tier"] == 1


def test_controller_turns_persistently_unknown_execution_into_retryable_failure(
    tmp_path,
    monkeypatch,
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")

    class UnknownExecutor:
        def __init__(self, target):
            self.target = target

        def launch(self, task):
            return ExecutionHandle(
                task.task_id,
                task.target,
                "slurm",
                "701234",
                str(task.bundle),
            )

        def inspect(self, _handle):
            return ExecutionStatus(
                "unknown",
                "Slurm has no accounting record yet",
            )

    monkeypatch.setattr(
        controller_module,
        "_EXECUTION_UNKNOWN_GRACE_SECONDS",
        0.0,
    )
    controller = PersistentController(
        preparation.output_dir,
        executor_factory=UnknownExecutor,
    )

    assert controller.tick().state == "running"
    failed = controller.tick()

    assert failed.state == "failed"
    assert "recovery grace period" in failed.detail
    controller.retry()
    assert controller.state["current"] is None


def test_controller_recovers_after_repeated_transport_errors(tmp_path, monkeypatch):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    task_id = "preserved-task"

    transport_calls = []

    def intermittent_transport(controller, *, should_stop=None):
        assert should_stop is not None
        if controller.state.get("current") is None:
            controller.state["current"] = {
                "task_id": task_id,
                "generation": 1,
                "stage": "train",
                "resource": "training",
                "target": "gpu",
                "attempt": 1,
                "bundle": str(
                    preparation.output_dir / ".neptrain/jobs/preserved-task"
                ),
                "handle": {
                    "task_id": task_id,
                    "target": "gpu",
                    "executor": "slurm",
                    "execution_id": "701234",
                    "local_bundle": str(
                        preparation.output_dir
                        / ".neptrain/jobs/preserved-task"
                    ),
                },
            }
            controller._save()
            return ControllerTick("running")
        transport_calls.append(controller.state.get("state"))
        if len(transport_calls) <= 3:
            raise ExecutionError("SSH transport is unavailable")
        controller.state["state"] = "complete"
        controller._save()
        return ControllerTick("complete")

    monkeypatch.setattr(PersistentController, "tick", intermittent_transport)

    assert (
        run_controller(preparation.output_dir, poll_interval=0.2)
        == 0
    )
    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert state["state"] == "complete"
    assert state["transport_failures"] == 0
    assert "last_transport_error" not in state
    assert state["current"]["task_id"] == task_id
    assert transport_calls == ["running", "degraded", "degraded", "degraded"]
    assert state["current"]["handle"]["execution_id"] == "701234"


def test_internal_controller_failure_preserves_live_handle_for_resume(
    tmp_path, monkeypatch,
):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    bundle = preparation.output_dir / ".neptrain/jobs/live-task"

    def fail_after_submission(controller, *, should_stop=None):
        controller.state["current"] = {
            "task_id": "live-task",
            "generation": 1,
            "stage": "train",
            "resource": "training",
            "target": "gpu",
            "attempt": 1,
            "bundle": str(bundle),
            "handle": {
                "task_id": "live-task",
                "target": "gpu",
                "executor": "slurm",
                "execution_id": "701999",
                "local_bundle": str(bundle),
            },
        }
        raise RuntimeError("controller persistence failed")

    monkeypatch.setattr(PersistentController, "tick", fail_after_submission)

    with pytest.raises(RuntimeError, match="persistence failed"):
        run_controller(preparation.output_dir, poll_interval=0.2)

    failed = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert failed["state"] == "failed"
    assert failed["preserve_current_on_retry"] is True
    assert failed["current"]["handle"]["execution_id"] == "701999"

    controller = PersistentController(preparation.output_dir)
    controller.retry()

    assert controller.state["state"] == "launching"
    assert "preserve_current_on_retry" not in controller.state
    assert controller.state["current"]["attempt"] == 1
    assert controller.state["current"]["handle"]["execution_id"] == "701999"


@pytest.mark.parametrize("slow_cleanup", [False, True])
@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_detached_controller_completes_a_real_multi_process_workflow(
    tmp_path, monkeypatch, slow_cleanup
):
    if slow_cleanup:
        # Keep the actual child controller in its finalizer after it publishes
        # completion, so the terminal-state/lock-release race is deterministic.
        bootstrap = _write(
            tmp_path / "slow_cleanup_controller.py",
            """
import time
from NepTrain.core import notifications
from NepTrain.cli.cli import main

class SlowCleanupNotifier:
    def observe(self, **kwargs):
        pass

    def close(self):
        time.sleep(0.5)

notifications.build_workflow_notifier = lambda *args: SlowCleanupNotifier()
main()
""",
        )
        monkeypatch.setattr(
            "NepTrain.core.controller._controller_command",
            lambda: [sys.executable, str(bootstrap)],
        )
    config, initial = _controller_inputs(tmp_path)
    worker = _write(
        tmp_path / "portable_dummy_worker.py",
        """
import hashlib
import json
import os
import pathlib
import sys

bundle = pathlib.Path(sys.argv[-1])
task = json.loads((bundle / 'task.json').read_text())
stage = task['identity']['stage']
names = {
    'train': ('training_input', 'model'),
    'explore': ('candidates', 'md_attempts', 'scenario_plan'),
    'select': ('selected_input', 'selection_result'),
    'label': ('labeled',),
    'diagnose': ('acquisition_signals',),
    'merge': ('training_set',),
    'retrain': ('retrained_model',),
    'evaluate': ('signals', 'activated_model'),
}[stage]
artifacts = {}
for name in names:
    suffix = '.xyz' if name == 'candidates' else '.dat'
    path = bundle / 'output' / 'artifacts' / name / f'{name}{suffix}'
    path.parent.mkdir(parents=True, exist_ok=True)
    if stage == 'explore' and name == 'candidates':
        route = task['identity']['sampling_routes'][0]
        path.write_text(
            '1\\n'
            f"route_id={route['route_id']} "
            f"route_fingerprint={route['route_fingerprint']}\\n"
            'Fe 0.0 0.0 0.0\\n'
        )
    elif stage == 'explore' and name in {'md_attempts', 'scenario_plan'}:
        model_path = bundle / task['artifacts']['model']
        model_id = hashlib.sha256(model_path.read_bytes()).hexdigest()
        value = (
            {'version': 2, 'model_sha256': model_id, 'routes': [],
             'attempts': [{'completed': True}]}
            if name == 'md_attempts'
            else {'version': 3, 'model_id': model_id, 'routes': []}
        )
        path.write_text(json.dumps(value))
    else:
        path.write_text(name + '\\n')
    artifacts[name] = {
        'path': str(path.relative_to(bundle)),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'size': path.stat().st_size,
    }
result = {
    'protocol': 'neptrain.stage-result.v3',
    'task_id': task['task_id'],
    'task_spec_sha256': task['spec_sha256'],
    'workflow_id': task['identity']['workflow_id'],
    'workflow_instance_id': task['identity']['workflow_instance_id'],
    'generation': task['identity']['generation'],
    'stage': stage,
    'plan_sha256': task['identity']['plan_sha256'],
    'artifacts': artifacts,
    'metrics': {
        'accepted': True, 'workflow_converged': True
    } if stage == 'evaluate' else {},
}
(bundle / 'result.json').write_text(json.dumps(result))
(bundle / 'execution.json').write_text(json.dumps({
    'task_id': task['task_id'], 'task_spec_sha256': task['spec_sha256'],
    'state': 'COMPLETED', 'pid': os.getpid()
}))
""",
    )
    command = f"{sys.executable} {worker}"
    config.write_text(
        config.read_text().replace(
            "{executor: process}",
            "{executor: process, command: '" + command + "'}",
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")

    pid = start_controller(preparation.output_dir, poll_interval=0.2)
    assert pid > 0
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        status = workflow_status(preparation.output_dir)
        # Completion is persisted before notifier cleanup and lock release.
        if status.state == "complete" and not controller_running(preparation.output_dir):
            break
        if status.state in {"failed", "rejected"}:
            raise AssertionError(status.reason)
        time.sleep(0.1)
    else:
        raise AssertionError(
            f"detached controller did not finish and release its lock: "
            f"state={status.state}, running={controller_running(preparation.output_dir)}"
        )

    assert not controller_running(preparation.output_dir)
    assert (preparation.output_dir / "results/nep.txt").is_file()
    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert len(state["history"]) == 8


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_stopped_controller_resumes_an_inflight_process(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    worker = _write(
        tmp_path / "slow_dummy_worker.py",
        """
import hashlib
import json
import os
import pathlib
import sys
import time

bundle = pathlib.Path(sys.argv[-1])
task = json.loads((bundle / 'task.json').read_text())
stage = task['identity']['stage']
time.sleep(0.35)
names = {
    'train': ('training_input', 'model'),
    'explore': ('candidates', 'md_attempts', 'scenario_plan'),
    'select': ('selected_input', 'selection_result'),
    'label': ('labeled',),
    'diagnose': ('acquisition_signals',),
    'merge': ('training_set',),
    'retrain': ('retrained_model',),
    'evaluate': ('signals', 'activated_model'),
}[stage]
artifacts = {}
for name in names:
    suffix = '.xyz' if name == 'candidates' else '.dat'
    path = bundle / 'output' / 'artifacts' / name / f'{name}{suffix}'
    path.parent.mkdir(parents=True, exist_ok=True)
    if stage == 'explore' and name == 'candidates':
        route = task['identity']['sampling_routes'][0]
        path.write_text(
            '1\\n'
            f"route_id={route['route_id']} "
            f"route_fingerprint={route['route_fingerprint']}\\n"
            'Fe 0.0 0.0 0.0\\n'
        )
    elif stage == 'explore' and name in {'md_attempts', 'scenario_plan'}:
        model_path = bundle / task['artifacts']['model']
        model_id = hashlib.sha256(model_path.read_bytes()).hexdigest()
        value = (
            {'version': 2, 'model_sha256': model_id, 'routes': [],
             'attempts': [{'completed': True}]}
            if name == 'md_attempts'
            else {'version': 3, 'model_id': model_id, 'routes': []}
        )
        path.write_text(json.dumps(value))
    else:
        path.write_text(name + '\\n')
    artifacts[name] = {
        'path': str(path.relative_to(bundle)),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'size': path.stat().st_size,
    }
(bundle / 'result.json').write_text(json.dumps({
    'protocol': 'neptrain.stage-result.v3',
    'task_id': task['task_id'],
    'task_spec_sha256': task['spec_sha256'],
    'workflow_id': task['identity']['workflow_id'],
    'workflow_instance_id': task['identity']['workflow_instance_id'],
    'generation': task['identity']['generation'],
    'stage': stage,
    'plan_sha256': task['identity']['plan_sha256'],
    'artifacts': artifacts,
    'metrics': {
        'accepted': True, 'workflow_converged': True
    } if stage == 'evaluate' else {},
}))
(bundle / 'execution.json').write_text(json.dumps({
    'task_id': task['task_id'], 'task_spec_sha256': task['spec_sha256'],
    'state': 'COMPLETED', 'pid': os.getpid()
}))
""",
    )
    command = f"{sys.executable} {worker}"
    config.write_text(
        config.read_text().replace(
            "{executor: process}",
            "{executor: process, command: '" + command + "'}",
        ),
        encoding="utf-8",
    )
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")

    # A long scheduler poll must not make an explicit stop wait for that poll.
    start_controller(preparation.output_dir, poll_interval=30)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        state_path = preparation.output_dir / ".neptrain/controller.json"
        if not state_path.is_file():
            time.sleep(0.02)
            continue
        state = json.loads(state_path.read_text())
        if (state.get("current") or {}).get("handle"):
            break
        time.sleep(0.02)
    else:
        raise AssertionError("controller did not launch a stage")
    stop_controller(preparation.output_dir)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and controller_running(preparation.output_dir):
        time.sleep(0.02)
    assert not controller_running(preparation.output_dir)

    start_controller(preparation.output_dir, poll_interval=0.2)
    restarted = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    assert "reason" not in restarted
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = workflow_status(preparation.output_dir)
        if status.state == "complete":
            break
        if status.state in {"failed", "rejected"}:
            raise AssertionError(status.reason)
        time.sleep(0.1)
    else:
        raise AssertionError("resumed controller did not complete")

    state = json.loads(
        (preparation.output_dir / ".neptrain/controller.json").read_text()
    )
    train_history = [item for item in state["history"] if item["stage"] == "train"]
    assert len(train_history) == 1
    assert train_history[0]["attempt"] == 1


def test_start_controller_accepts_first_tick_state(tmp_path, monkeypatch):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    workspace = WorkflowWorkspace.locate(preparation.output_dir)
    calls = 0

    def fake_running(_project):
        nonlocal calls
        calls += 1
        return calls > 1

    class FakeProcess:
        pid = 4321

        def poll(self):
            return None

        def terminate(self):
            raise AssertionError("a ready controller must not be terminated")

    def fake_popen(*_args, **_kwargs):
        workspace.controller_pid.write_text("4321\n", encoding="utf-8")
        workspace.controller_file.write_text(
            json.dumps({"pid": 4321, "state": "launching"}), encoding="utf-8"
        )
        return FakeProcess()

    monkeypatch.setattr(controller_module, "controller_running", fake_running)
    monkeypatch.setattr(controller_module.subprocess, "Popen", fake_popen)

    assert start_controller(preparation.output_dir) == 4321


@pytest.mark.parametrize("stage,section,key", [
    ("train", "training", "test_path"),
    ("evaluate", "evaluation", "validation_path"),
])
@pytest.mark.parametrize("contents", [None, "", " \n\t"])
def test_stage_bundle_skips_unavailable_optional_dataset(
    tmp_path, caplog, stage, section, key, contents
):
    initial = _write_labeled(tmp_path / "initial.xyz")
    optional = tmp_path / "optional.xyz"
    if contents is not None:
        optional.write_text(contents)
    config = {section: {key: str(optional)}}
    task = build_stage_task(
        tmp_path / "tasks", workflow_root=tmp_path, workflow_id="optional",
        generation=1, stage=stage, attempt=1,
        target=ExecutionTarget("local", "process"), plan=_plan(),
        config=config, initial_training=initial,
        context=StageContext(
            generation=1, generation_dir=tmp_path / "generation", plan=_plan(),
            artifacts={}, previous_artifacts={},
        ),
    )
    descriptor = json.loads(task.descriptor.read_text())
    assert key not in descriptor["config"][section]
    assert "skipped" in caplog.text


@pytest.mark.parametrize("role", ["training_test", "evaluation_validation"])
@pytest.mark.parametrize("contents", [None, "", " \n\t"])
def test_controller_and_status_allow_optional_snapshot_to_disappear(
    tmp_path, role, contents, caplog
):
    from NepTrain.core.config import load_config, save_config

    source, initial = _controller_inputs(tmp_path)
    config, _ = load_config(source)
    config["training"]["test_path"] = str(tmp_path / "validation.xyz")
    save_config(config, source)
    prepared = prepare_workflow(source, initial, tmp_path / "workflow")
    manifest = json.loads(prepared.manifest.read_text())
    record = next(row for row in manifest["dependencies"] if row["role"] == role)
    optional = Path(record["path"])
    if contents is None:
        optional.unlink()
    else:
        optional.write_text(contents)
    controller = PersistentController(prepared.output_dir)
    assert controller.workflow_id == prepared.workflow_id
    assert workflow_status(prepared.output_dir).workflow_id == prepared.workflow_id
    assert "skipped" in caplog.text


@pytest.mark.parametrize('new_limit,expected_handles', [(1, 2), (3, 3)])
def test_resume_resource_edits_preserve_live_jobs_and_update_label_capacity(
    tmp_path, new_limit, expected_handles,
):
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    launched = []

    class RunningExecutor:
        def __init__(self, target):
            self.target = target

        def inspect(self, handle):
            return ExecutionStatus('running', 'RUNNING')

        def launch(self, task):
            launched.append((task.task_id, self.target.qos))
            return ExecutionHandle(
                task.task_id, self.target.name, 'slurm', 'new-job', str(task.bundle),
            )

    controller = PersistentController(prep.output_dir, executor_factory=RunningExecutor)
    tasks = []
    for index in range(3):
        task_id = f'label-{index}'
        bundle = prep.output_dir / '.neptrain/jobs' / task_id
        bundle.mkdir()
        (bundle / 'task.json').write_text('{"original": true}')
        tasks.append({
            'task_id': task_id, 'target': 'label', 'bundle': str(bundle),
            'handle': {
                'task_id': task_id, 'target': 'label', 'executor': 'slurm',
                'execution_id': str(100 + index), 'local_bundle': str(bundle),
            } if index < 2 else None,
        })
    controller.state.update(state='stopped', current={
        'kind': 'task_group', 'generation': 1, 'stage': 'label',
        'resource': 'labeling', 'attempt': 1, 'max_concurrent': 2, 'tasks': tasks,
    })
    controller._save()
    old_handles = [dict(t['handle']) for t in tasks[:2]]
    config, _ = load_config(prep.config_file)
    config['labeling']['max_concurrent'] = new_limit
    config['execution']['targets']['label']['qos'] = 'new-qos'
    save_config(config, prep.config_file)
    accept_config_changes(prep.output_dir)
    resumed = PersistentController(prep.output_dir, executor_factory=RunningExecutor)
    resumed.tick()
    current = resumed.state['current']
    assert current['max_concurrent'] == new_limit
    assert [t['handle'] for t in current['tasks'][:2]] == old_handles
    assert sum(t['handle'] is not None for t in current['tasks']) == expected_handles
    assert launched == ([('label-2', 'new-qos')] if new_limit == 3 else [])
    assert all((Path(t['bundle']) / 'task.json').read_text() == '{"original": true}' for t in tasks)


@pytest.mark.usefixtures('legacy_workflow_protocol')
def test_stop_edit_resume_keeps_current_handle_and_reports_applied_settings(tmp_path, monkeypatch):
    from NepTrain.core.config import load_config, save_config

    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    controller = PersistentController(
        prep.output_dir, executor_factory=lambda target: ImmediateExecutor(target, []),
    )
    controller.tick()
    current = controller.state['current']
    assert current['stage'] == 'train'
    original_handle = dict(current['handle'])
    original_task = (Path(current['bundle']) / 'task.json').read_bytes()
    stop_workflow(prep.output_dir, cancel_jobs=False)
    edited, _ = load_config(prep.config_file)
    edited['labeling']['max_concurrent'] = 100
    save_config(edited, prep.config_file)
    monkeypatch.setattr(controller_module, 'start_controller', lambda *_a, **_kw: 123)
    result = resume_workflow(prep.output_dir)
    assert result.config_changes[0]['field'] == 'labeling.max_concurrent'
    state = json.loads((prep.output_dir / '.neptrain/controller.json').read_text())
    assert state['current']['handle'] == original_handle
    assert (Path(current['bundle']) / 'task.json').read_bytes() == original_task


@pytest.mark.usefixtures('legacy_workflow_protocol')
def test_resume_keeps_prepared_launcher_and_pins_new_launch_settings(tmp_path):
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.workflow_config import accept_config_changes

    config, initial = _controller_inputs(tmp_path)
    editable, _ = load_config(config)
    target_name = editable['execution']['stage_targets']['training']
    source = _write(tmp_path / 'setup.sh', 'export LAUNCH_VERSION=old\n')
    editable['execution']['targets'][target_name].update(
        setup_script=str(source), command='old-neptrain', environment={'VERSION': 'old'},
    )
    save_config(editable, config)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    controller = PersistentController(prep.output_dir, executor_factory=lambda target: ImmediateExecutor(target, []))
    controller.tick()
    current = controller.state['current']
    descriptor = Path(current['bundle']) / 'task.json'
    original = descriptor.read_bytes()
    old_target = controller._task_target(current)
    script_record = next(r for r in controller.manifest['dependencies'] if r['role'] == f'execution_setup_{target_name}')
    Path(script_record['path']).write_text('export LAUNCH_VERSION=new\n')
    editable, _ = load_config(prep.config_file)
    editable['execution']['targets'][target_name].update(
        command='new-neptrain', environment={'VERSION': 'new'}, qos='new-qos',
    )
    save_config(editable, prep.config_file)
    accept_config_changes(prep.output_dir)
    resumed = PersistentController(prep.output_dir)
    target = resumed._task_target(current)
    assert target.command == old_target.command == 'old-neptrain'
    assert target.environment == {'VERSION': 'old'}
    assert target.qos == 'new-qos'
    assert Path(target.setup_script).read_text() == 'export LAUNCH_VERSION=old\n'
    assert resumed.targets[target_name].command == 'new-neptrain'
    assert resumed.targets[target_name].environment == {'VERSION': 'new'}
    Path(script_record['path']).write_text('export LAUNCH_VERSION=unaccepted\n')
    assert Path(resumed.targets[target_name].setup_script).read_text() == 'export LAUNCH_VERSION=new\n'
    assert descriptor.read_bytes() == original
    assert resumed.state['current']['handle'] == current['handle']
    # Identical per-task copies can still share one batched scheduler query.
    second = tmp_path / 'second-bundle'
    shutil.copytree(current['bundle'], second)
    assert resumed._task_target_key(current) == resumed._task_target_key({**current, 'bundle': str(second)})


@pytest.mark.parametrize('removed', [False, True])
def test_local_slurm_sources_packaged_setup_after_original_changes(tmp_path, removed):
    source = _write(tmp_path / 'setup.sh', 'export VERSION=old\n')
    bundle = tmp_path / 'task'
    bundle.mkdir()
    (bundle / 'target-setup.sh').write_text(source.read_text())
    if removed:
        source.unlink()
    else:
        source.write_text('exit 99\n')
    task = StageTask('abc', 'demo', 1, 'train', 'slurm', bundle)
    executor = SlurmExecutor(ExecutionTarget('slurm', 'slurm', partition='cpu', setup_script=str(source)))
    script = executor._write_submission_script(task, str(bundle)).read_text()
    assert f'source {bundle}/target-setup.sh' in script
    assert f'source {source}\n' not in script


@pytest.mark.parametrize('previous,context,expected', [
    ('idle', None, 'Workflow started'),
    ('running', {'kind': 'resumed'}, 'Workflow resumed'),
    ('launching', None, 'Workflow recovered'),
    ('running', None, 'Workflow recovered'),
    ('idle', {'kind': 'restarted', 'generation': 1, 'stage': 'label'}, 'Stage restart started'),
])
def test_controller_lifecycle_uses_explicit_start_reason(tmp_path, monkeypatch, previous, context, expected):
    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    controller = PersistentController(prep.output_dir)
    controller.state['state'] = previous
    if context:
        controller.state['notification_start'] = context
    controller._save()
    events = []
    class Notifier:
        def enqueue(self, event): events.append(event)
        def observe(self, **kwargs): pass
        def close(self): pass
    monkeypatch.setattr('NepTrain.core.notifications.build_workflow_notifier', lambda *a: Notifier())
    ticks = iter([ControllerTick('running'), ControllerTick('complete')])
    monkeypatch.setattr(PersistentController, 'tick', lambda *a, **k: next(ticks))
    assert run_controller(prep.output_dir, poll_interval=0.2) == 0
    assert len(events) == 1 and expected in events[0].text
    assert 'stalled' not in events[0].text
    state = json.loads((prep.output_dir / '.neptrain/controller.json').read_text())
    assert state['notification_session']
    assert 'notification_start' not in state


@pytest.mark.usefixtures('legacy_workflow_protocol')
@pytest.mark.parametrize('controller_failed', [False, True])
def test_normal_resume_notification_preserves_job_without_interruption_warning(tmp_path, monkeypatch, controller_failed):
    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    controller = PersistentController(prep.output_dir, executor_factory=lambda t: ImmediateExecutor(t, []))
    controller.tick()
    handle = controller.state['current']['handle']
    controller.state.update(state='stopped', reason='controller stopped by user')
    if controller_failed:
        controller.state.update(state='failed', reason='controller error', preserve_current_on_retry=True)
    controller._save()
    events = []
    class Notifier:
        def enqueue(self, event): events.append(event)
        def observe(self, **kwargs): pass
        def close(self): pass
    monkeypatch.setattr('NepTrain.core.notifications.build_workflow_notifier', lambda *a: Notifier())
    ticks = iter([ControllerTick('running'), ControllerTick('complete')])
    monkeypatch.setattr(PersistentController, 'tick', lambda *a, **k: next(ticks))
    monkeypatch.setattr(controller_module, 'start_controller', lambda root, **kw: run_controller(root, poll_interval=0.2))
    resume_workflow(prep.output_dir)
    assert len(events) == 1 and 'Workflow resumed' in events[0].text
    assert 'Retained job handles: 1' in events[0].text
    assert 'stalled' not in events[0].text and 'unexpected' not in events[0].text
    if controller_failed:
        assert 'recheck retained jobs' in events[0].text
        assert 'Failed tasks will be retried' not in events[0].text
    state = json.loads((prep.output_dir / '.neptrain/controller.json').read_text())
    assert state['current']['handle'] == handle


@pytest.mark.parametrize('cancel_jobs,status', [(False, 'running'), (True, 'cancelling'), (True, 'cancelled')])
@pytest.mark.usefixtures('legacy_workflow_protocol')
def test_user_stop_notification_reports_actual_job_policy(tmp_path, monkeypatch, cancel_jobs, status):
    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    controller = PersistentController(prep.output_dir, executor_factory=lambda t: ImmediateExecutor(t, []))
    controller.tick()
    events = []
    class Notifier:
        def enqueue(self, event): events.append(event)
        def close(self): pass
    class Canceller(ImmediateExecutor):
        def cancel(self, handle): return ExecutionStatus(status)
    def stop(root):
        controller.state.update(state='stopped', reason='controller stopped by user')
        controller._save()
    monkeypatch.setattr('NepTrain.core.notifications.build_workflow_notifier', lambda *a: Notifier())
    monkeypatch.setattr(controller_module, 'controller_running', lambda *a: True)
    monkeypatch.setattr(controller_module, 'stop_controller', stop)
    stop_workflow(prep.output_dir, cancel_jobs=cancel_jobs, executor_factory=lambda t: Canceller(t, []))
    assert len(events) == 1
    text = events[0].text
    assert ('Workflow stopped' if cancel_jobs else 'Workflow paused') in text
    if cancel_jobs:
        assert f'Cancellation result: {status}' in text
    else:
        assert 'Existing compute jobs are retained.' in text
    assert 'stalled' not in text
    monkeypatch.setattr(controller_module, 'controller_running', lambda *a: False)
    stop_workflow(prep.output_dir, cancel_jobs=False)
    assert len(events) == 1  # An already-stopped controller is a no-op.


def test_failed_first_tick_does_not_send_started_notification(tmp_path, monkeypatch):
    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / 'workflow')
    events, progress = [], []
    class Notifier:
        def enqueue(self, event): events.append(event)
        def observe(self, **kw): progress.append(kw['tick'].state)
        def close(self): pass
    monkeypatch.setattr('NepTrain.core.notifications.build_workflow_notifier', lambda *a: Notifier())
    monkeypatch.setattr(PersistentController, 'tick', lambda *a, **k: ControllerTick('failed'))
    assert run_controller(prep.output_dir, poll_interval=0.2) == 2
    assert not events and progress == ['failed']


class RestartProbeExecutor(ImmediateExecutor):
    """No real jobs: release results explicitly to simulate a late worker."""
    def __init__(self, target):
        super().__init__(target, [])
        self.tasks = []
        self.inspected = []
        self.collected = []
        self.status = ExecutionStatus("running", "COMPLETING on node test-node")

    def launch(self, task):
        self.tasks.append(task)
        return ExecutionHandle(task.task_id, task.target, "slurm", str(700 + len(self.tasks)), str(task.bundle))

    def inspect(self, handle):
        self.inspected.append(handle.task_id)
        if isinstance(self.status, Exception):
            raise self.status
        return self.status

    def collect(self, handle):
        self.collected.append(handle.task_id)
        return Path(handle.local_bundle)


def _restart_probe(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    preparation = prepare_workflow(config, initial, tmp_path / "workflow")
    executor = RestartProbeExecutor(None)
    controller = PersistentController(preparation.output_dir, executor_factory=lambda _: executor)
    controller.tick()
    controller.state["state"] = "stopped"
    controller.state["current"]["observed_state"] = "running"
    controller._save()
    return controller, executor


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled"])
def test_restart_refreshes_stale_running_record(tmp_path, state):
    controller, executor = _restart_probe(tmp_path)
    executor.status = ExecutionStatus(state, "scheduler confirmed terminal")
    original = controller.workspace.controller_file.read_bytes()
    preview = controller.plan_restart(generation=1, from_stage="train")
    assert not preview.unconfirmed_jobs
    assert controller.workspace.controller_file.read_bytes() == original
    assert controller.state["current"]["observed_state"] == "running"
    controller.restart_from(generation=1, from_stage="train")
    assert controller.state["current"] is None
    assert controller.state["history"][-1]["observed_state"] == state
    assert len(executor.tasks) == 1  # Planning/applying does not launch work.


@pytest.mark.parametrize("status", [
    ExecutionStatus("running", "COMPLETING on node test-node"),
    ExecutionStatus("unknown", "squeue and sacct unavailable"),
    ExecutionError("scheduler connection lost"),
])
def test_restart_unconfirmed_requires_force_and_preview_is_read_only(tmp_path, status):
    controller, executor = _restart_probe(tmp_path)
    executor.status = status
    before = {p: p.read_bytes() for p in (controller.workspace.controller_file, controller.workspace.ledger)}
    with pytest.raises(ControllerError, match=r"job 701.*--force"):
        controller.restart_from(generation=1, from_stage="train")
    preview = controller.plan_restart(generation=1, from_stage="train", force=True)
    assert preview.unconfirmed_jobs[0]["execution_id"] == "701"
    assert {p: p.read_bytes() for p in before} == before
    assert not executor.collected
    controller.restart_from(generation=1, from_stage="train", force=True)
    archived = controller.state["history"][-1]
    assert archived["abandoned_jobs"][0]["execution_id"] == "701"
    assert archived["abandoned_at"]
    assert controller.state["current"] is None


def test_force_restart_ignores_late_old_result_and_uses_distinct_bundle(tmp_path):
    controller, executor = _restart_probe(tmp_path)
    old_task = executor.tasks[0]
    # Prior grouped retries can leave a high attempt number with few history rows.
    controller.state["current"]["attempt"] = 7
    controller.restart_from(generation=1, from_stage="train", force=True)
    controller.tick()
    new_task = executor.tasks[-1]
    assert new_task.bundle != old_task.bundle
    assert new_task.task_id != old_task.task_id
    assert controller.state["current"]["attempt"] == 8
    ImmediateExecutor.launch(executor, old_task)  # Old worker returns after detachment.
    ImmediateExecutor.launch(executor, new_task)
    executor.status = ExecutionStatus("completed", "worker result complete")
    executor.inspected.clear()
    controller.tick()
    assert executor.inspected == [new_task.task_id]
    assert executor.collected == [new_task.task_id]
    assert (old_task.bundle / "result.json").is_file()  # Diagnostic evidence retained.
    ledger = json.loads(controller.workspace.ledger.read_text())
    assert "train" in ledger["generations"]["1"]["stages"]


def test_force_does_not_bypass_generation_or_stage_rules(tmp_path):
    controller, _ = _restart_probe(tmp_path)
    with pytest.raises(ControllerError, match="has not started"):
        controller.restart_from(generation=9, from_stage="train", force=True)
    with pytest.raises(ControllerError, match="has not reached"):
        controller.restart_from(generation=1, from_stage="label", force=True)


def test_diagnosis_terminal_and_targeted_resume_persist_across_controller_restart(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from NepTrain.core import workflow
    from NepTrain.core.scenario_diagnosis import health_policy_hash
    from NepTrain.core.sampling_route import load_sampling_routes

    config, initial = _controller_inputs(tmp_path)
    prepared = prepare_workflow(config, initial, tmp_path / "workflow")
    controller = PersistentController(prepared.output_dir)
    route = load_sampling_routes(controller.config["sampling"], base_dir=prepared.output_dir)[0]
    paused = {sid: {"route": route.route_id, "maturity_fingerprint": route.maturity_fingerprint,
                    "baseline": {"health_hash": health_policy_hash(controller.config)},
                    "paused_generation": 1} for sid in ("a", "b")}
    ledger = {"generations": {"1": {
        "accepted": True, "complete": True, "kind": "acquisition",
        "stage_sequence": ["train", "explore", "select", "label", "evaluate", "update"],
        "stages": {"update": {"metrics": {"paused_scenarios": paused, "diagnosis_required": True}}}
    }}}
    monkeypatch.setattr(PersistentController, "_ledger", lambda self: ledger)
    assert controller._next() is None and controller.state["state"] == "diagnosis_required"
    monkeypatch.setattr(workflow, "workflow_status", lambda path, **kwargs: SimpleNamespace(state="diagnosis_required"))
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *args, **kwargs: 1)
    assert workflow.resume_workflow(prepared.output_dir).action == "diagnosis_required"
    with pytest.raises(workflow.WorkflowError, match="Unknown paused scenario"):
        workflow.resume_workflow(prepared.output_dir, release_scenarios=("missing",))
    workflow.resume_workflow(prepared.output_dir, release_scenarios=("a",))
    resumed = PersistentController(prepared.output_dir)
    assert resumed.config["_diagnosis_releases"] == {"a": 1}
    # A supported health change at a diagnostic boundary releases both affected conditions.
    controller.workspace.ledger.write_text(json.dumps({**ledger, "workflow_id": prepared.workflow_id, "version": 1}))
    from NepTrain.core.config import load_config, save_config
    edited, _ = load_config(prepared.config_file)
    edited["sampling"]["candidate_pool"]["health"]["min_volume_ratio"] = .4
    edited["training"]["restart_steps"] = 24000
    save_config(edited, prepared.config_file)
    result = workflow.resume_workflow(prepared.output_dir)
    assert {change["field"] for change in result.config_changes} >= {
        "sampling.candidate_pool.health.min_volume_ratio", "training.restart_steps"}
    assert PersistentController(prepared.output_dir).config["_diagnosis_releases"] == {"a": 1, "b": 1}


@pytest.mark.parametrize("interruption", ["checkpoint", "older_controller"])
def test_repeated_activation_rollback_stops_before_md_and_reopens_train_only_after_edit(tmp_path, monkeypatch, interruption):
    from NepTrain.core import workflow
    from NepTrain.core.config import load_config, save_config
    from NepTrain.core.workflow_iteration import WorkflowIterationAdapter

    config, initial = _controller_inputs(tmp_path)
    prepared = prepare_workflow(config, initial, tmp_path / "workflow")
    ctrl = PersistentController(prepared.output_dir)
    plan, stage, ctx = ctrl._next()
    assert stage == "train"
    adapter = WorkflowIterationAdapter(ctrl.config, base_dir=prepared.output_dir, initial_training=None,
                                       active_stage="train", active_generation_kind="acquisition")
    reason = "Two consecutive candidates failed activation on paired labels."
    status = {"activation_diagnosis": reason, "consecutive_rollbacks": 2,
              "attempted_training_settings_sha256": adapter.training_settings_hash()}
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    artifact = ctx.work_dir / "lineage.json"
    artifact.write_text(json.dumps(status))
    ctrl.generation_controller.commit_stage(plan, "train", StageOutcome({"active_model_lineage": artifact}, status))
    assert ctrl._next() is None and ctrl.state["state"] == "diagnosis_required"
    assert ctrl.state["current"] is None
    assert "training settings" in workflow.workflow_status(prepared.output_dir).next_action
    starts = []
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *a, **k: starts.append(a) or 7)
    assert workflow.resume_workflow(prepared.output_dir).action == "diagnosis_required"
    assert not starts
    edited, _ = load_config(prepared.config_file)
    edited["training"]["restart_steps"] = 7100
    save_config(edited, prepared.config_file)
    if interruption == "checkpoint":
        save = PersistentController._save

        def fail_between_ledger_and_controller(controller):
            if controller.workspace.restart_checkpoint.exists() and controller.state["state"] == "idle":
                assert "train" not in controller._ledger()["generations"]["1"]["stages"]
                raise OSError("interrupted after reopening train")
            return save(controller)

        with monkeypatch.context() as interrupted:
            interrupted.setattr(PersistentController, "_save", fail_between_ledger_and_controller)
            with pytest.raises(OSError, match="interrupted after reopening train"):
                workflow.resume_workflow(prepared.output_dir)
        assert "train" in ctrl._ledger()["generations"]["1"]["stages"]
    else:
        ctrl.generation_controller.reopen_from(plan, from_stage="train")
    assert workflow.resume_workflow(prepared.output_dir).action == "resume"
    reopened = PersistentController(prepared.output_dir)
    assert len(starts) == 1 and reopened._next()[1] == "train"
    assert not reopened.state.get("activation_diagnosis_generation")
    assert len(reopened._ledger()["generations"]["1"]["recovery_attempts"]) == 1


@pytest.mark.usefixtures("legacy_workflow_protocol")
def test_preselected_dft_group_resumes_without_replacement(tmp_path, monkeypatch):
    from NepTrain.core.trajectory_coverage import build_coverage

    protocol = "f" * 64
    config, initial = _controller_inputs(tmp_path)
    _write(tmp_path / "INCAR", "IBRION = -1\nNSW = 0\nISPIN = 1\n")
    _write_vasp_resources(tmp_path)
    config.write_text(
        config.read_text()
        .replace("max_selected: 2", "max_selected: 1\n    max_extra_selected: 2")
        .replace(
            "labeling:\n  backend: toy",
            "labeling:\n  backend: vasp\n  input_path: ./INCAR"
            "\n  resource_path: ./potpaw\n  potcar_manifest_path: ./vasp-resources.json"
            "\n  structures_per_job: 1",
        )
    )
    root = prepare_workflow(config, initial, tmp_path / "workflow").output_dir
    launches = []

    class FixtureExecutor(ImmediateExecutor):
        def launch(self, task):
            handle = super().launch(task)
            descriptor = json.loads(task.descriptor.read_text())
            result_path = task.bundle / "result.json"
            result = json.loads(result_path.read_text())
            artifacts = result["artifacts"]

            def output(name):
                return task.bundle / artifacts[name]["path"]

            if task.stage == "explore":
                original = ase_read(output("candidates"))
                frames = []
                for index in range(4):
                    a = original.copy()
                    a.positions[0, 0] = index * 3.0
                    a.info.update(
                        phase="bcc", scenario_attempt_id="a", frame_step=index
                    )
                    frames.append(a)
                ase_write(output("candidates"), frames)
            elif task.stage == "select":
                frames = ase_read(
                    task.bundle / descriptor["artifacts"]["candidates"], index=":"
                )
                ids = [structure_id(a) for a in frames]
                # The published request contains one regular frame and two extras.
                ase_write(output("selected_input"), frames[:3])
                outdir = task.bundle / "output"
                cache = outdir / "features.npz"
                build_coverage(
                    cache,
                    frames,
                    ids,
                    dict(zip(ids, np.arange(4.0)[:, None])),
                    [],
                    np.empty((0, 1)),
                    {},
                    model="fixture",
                    threshold=0.1,
                    backend="vasp",
                    protocol=protocol,
                )
                artifacts["coverage_features"] = {
                    "path": str(cache.relative_to(task.bundle))
                }
                selection = outdir / "selection.json"
                selection.write_text(
                    json.dumps(
                        {"sampling_model_sha256": "fixture", "selected_ids": ids[:3],
                         "base_count": 1, "dft_protocol_sha256": protocol}
                    )
                )
                artifacts["selection_result"] = {
                    "path": str(selection.relative_to(task.bundle))
                }
            elif task.stage == "label":
                path = output("labeled")
                ids = [
                    a.info[INPUT_STRUCTURE_ID_KEY] for a in ase_read(path, index=":")
                ]
                output("label_provenance").write_text(
                    json.dumps(
                        dict(
                            origin="dft",
                            backend="vasp",
                            dft_protocol_sha256=protocol,
                            labels_sha256=_sha256(path),
                            input_structure_ids=ids,
                        )
                    )
                )
            for record in artifacts.values():
                path = task.bundle / record["path"]
                record.update(size=path.stat().st_size, sha256=_sha256(path))
            result_path.write_text(json.dumps(result))
            return handle

        def inspect(self, handle):
            task = json.loads((Path(handle.local_bundle) / "task.json").read_text())
            if task["identity"]["stage"] == "label" and task["stage_input"][
                "frame_indices"
            ] == [0]:
                return ExecutionStatus("failed", "injected DFT failure")
            return super().inspect(handle)

    def controller():
        return PersistentController(
            root, executor_factory=lambda target: FixtureExecutor(target, launches)
        )

    ctrl = controller()
    restarted = False
    for _ in range(80):
        ctrl.tick()
        current = ctrl.state.get("current") or {}
        if current.get("stage") == "label" and not restarted:
            assert (current["base_count"], current["extra_count"]) == (1, 2)
            assert len(current["tasks"]) == 3
            assert all(t["handle"] and not t.get("collected_bundle") for t in current["tasks"])
            restarted = True
            ctrl = controller()

            def unreadable(*args, **kwargs):
                raise OSError("temporarily unavailable label receipt")

            with monkeypatch.context() as failure:
                failure.setattr(
                    workflow_iteration_module.WorkflowIterationAdapter, "dft_receipt", staticmethod(unreadable),
                )
                with pytest.raises(ExecutionError, match="temporarily unavailable label receipt"):
                    ctrl.tick()
            saved = controller().state["current"]["tasks"]
            assert sum(bool(item.get("collected_bundle")) for item in saved) == 2
            assert not any(item.get("invalid_bundle") for item in saved)
        ledger = json.loads((root / ".neptrain/ledger.json").read_text())
        label = (
            ledger.get("generations", {}).get("1", {}).get("stages", {}).get("label")
        )
        if label:
            break
    assert restarted and label["metrics"]["extra_requested"] == 2
    assert (
        label["metrics"]["failed_frame_indices"] == [0]
        and label["metrics"]["labeled_count"] == 2
    )
    assert sum(stage == "label" for stage, _ in launches) == 3


def test_active_controller_packages_only_accepted_inputs(tmp_path, monkeypatch):
    project, initial = _controller_inputs(tmp_path)
    prepared = prepare_workflow(project, initial, tmp_path / "workflow")
    launches = []
    controller = PersistentController(prepared.output_dir, executor_factory=lambda t: ImmediateExecutor(t, launches))
    manifest = json.loads(prepared.manifest.read_text())
    template = next(row for row in manifest["dependencies"] if row["role"] == "training_config")
    Path(template["path"]).write_text("edited during active run\n")
    controller.tick()
    bundle = Path(controller.state["current"]["bundle"])
    descriptor = json.loads((bundle / "task.json").read_text())
    assert _sha256(bundle / descriptor["config"]["training"]["config_path"]) == template["sha256"]
    assert len(launches) == 1

    frozen = Path(controller.config["training"]["config_path"])
    copy_input = execution_module._copy_input

    def damaged_copy(source, target):
        copy_input(source, target)
        if source == frozen:
            target.write_text("bad bytes in packaged task\n")

    monkeypatch.setattr(execution_module, "_copy_input", damaged_copy)
    tasks = tmp_path / "copy-test"
    with pytest.raises(ExecutionError, match="differs from accepted"):
        build_stage_task(tasks, workflow_root=prepared.output_dir, workflow_id=prepared.workflow_id,
                         generation=1, stage="train", attempt=2, target=controller.targets["gpu"],
                         plan=controller.plans[0], config=controller.config,
                         initial_training=controller.initial_training, context=StageContext(
                             generation=1, generation_dir=tasks, plan=controller.plans[0], artifacts={}, previous_artifacts={},
                         ), accepted_input_hashes=controller.accepted_input_hashes)
    assert not list(tasks.iterdir())


@pytest.fixture
def completed_explore_group(tmp_path):
    project, initial = _controller_inputs(tmp_path)
    project.write_text(project.read_text().replace("smoke_passed: 1\n", "smoke_passed: 2\n"))
    prepared = prepare_workflow(project, initial, tmp_path / "workflow")
    executor = ImmediateExecutor(None, [])
    controller = PersistentController(prepared.output_dir, executor_factory=lambda _: executor)
    for _ in range(6):
        controller.tick()
        if (controller.state.get("current") or {}).get("stage") == "explore":
            break
    current = controller.state["current"]
    assert current["stage"] == "explore" and len(current["tasks"]) == 2
    return controller, executor


def test_incomplete_inspection_preserves_every_group_handle(completed_explore_group, monkeypatch):
    controller, executor = completed_explore_group
    monkeypatch.setattr(executor, "inspect_many", lambda handles: [ExecutionStatus("completed")], raising=False)
    current = controller.state["current"]
    handles = [item["handle"]["execution_id"] for item in current["tasks"]]
    before = controller.workspace.controller_file.read_bytes()
    with pytest.raises(ControllerError, match="wrong number of inspection results"):
        controller.tick()
    preview = controller.plan_restart(from_stage="explore", force=True)
    assert [job["execution_id"] for job in preview.unconfirmed_jobs] == handles
    assert all(job["state"] == "unknown" for job in preview.unconfirmed_jobs)
    assert controller.workspace.controller_file.read_bytes() == before


@pytest.mark.parametrize("outcome", ["valid", "invalid", "disconnected"])
def test_group_restart_collects_finished_results_before_retry(completed_explore_group, monkeypatch, outcome):
    controller, executor = completed_explore_group
    current = controller.state["current"]
    original = [item["task_id"] for item in current["tasks"]]
    assert all(load_stage_result(item["bundle"])[0]["task_id"] == item["task_id"]
               and not item.get("collected_bundle") for item in current["tasks"])
    files = [controller.workspace.ledger, controller.workspace.controller_file]
    before = [p.read_bytes() for p in files]
    preview = controller.plan_restart(from_stage="explore")
    assert (preview.generation, preview.collectable_tasks, preview.retried_tasks) == (1, 2, 0)
    assert [p.read_bytes() for p in files] == before
    if outcome == "disconnected":
        def disconnected(handle):
            raise ExecutionError("connection lost")
        monkeypatch.setattr(executor, "collect", disconnected)
        with pytest.raises(ControllerError, match="connection lost"):
            controller.restart_from(from_stage="explore")
        assert [p.read_bytes() for p in files] == before
        return
    if outcome == "invalid":
        (Path(current["tasks"][1]["bundle"]) / "result.json").write_text("{}")
    plan = controller.restart_from(from_stage="explore")
    current = controller.state["current"]
    valid_count = 1 if outcome == "invalid" else 2
    assert (plan.collectable_tasks, plan.retried_tasks) == (valid_count, 2 - valid_count)
    assert [item["task_id"] for item in current["tasks"][:valid_count]] == original[:valid_count]
    previous_launches = executor.launches.count(("explore", "md"))
    controller.tick()
    assert executor.launches.count(("explore", "md")) == previous_launches + 2 - valid_count


@pytest.mark.parametrize("exit_code,permanent", [(44, True), (255, False)])
def test_remote_collect_distinguishes_missing_result_from_lost_connection(tmp_path, exit_code, permanent):
    controller, executor = _restart_probe(tmp_path)
    task = executor.tasks[0]
    handle = ExecutionHandle(task.task_id, task.target, "slurm", "701", str(task.bundle), "/work/task")
    def ssh(command, **kwargs):
        return subprocess.CompletedProcess(command, exit_code, "", "remote read failed")
    transport = ExecutionTransport(ExecutionTarget("md", "slurm", host="fixture"), runner=ssh)
    with pytest.raises(ExecutionError) as captured:
        transport.collect(handle)
    assert isinstance(captured.value, PermanentExecutionError) == permanent
    assert not list(controller.workspace.tasks_dir.glob(".*.collecting-*"))


def test_single_slurm_ambiguous_submission_survives_resume_and_blocks_restart(tmp_path, monkeypatch):
    config, initial = _controller_inputs(tmp_path)
    config.write_text(config.read_text().replace("gpu: {executor: process}", "gpu: {executor: slurm, partition: gpu}"))
    root = prepare_workflow(config, initial, tmp_path / "workflow").output_dir
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    _write(bin_dir / "sbatch", f'#!/bin/bash\necho "${{2#--job-name=}}" >> "{tmp_path}/accepted"\necho lost\n').chmod(0o755)
    _write(bin_dir / "squeue", "#!/bin/sh\nexit 124\n").chmod(0o755)
    _write(bin_dir / "sacct", "#!/bin/sh\nexit 124\n").chmod(0o755)
    with pytest.raises(ExecutionError, match="unconfirmed"):
        PersistentController(root).tick()
    controller = PersistentController(root)
    with pytest.raises(ControllerError, match="--force"):
        controller.plan_restart(from_stage="train")
    with pytest.raises(ExecutionError, match="unconfirmed"):
        controller.tick()
    [name] = (tmp_path / "accepted").read_text().splitlines()
    _write(bin_dir / "sacct", f'#!/bin/sh\necho "900|{name}"\n')
    tick = PersistentController(root).tick()
    assert tick.execution_id == "900"
    assert (tmp_path / "accepted").read_text().splitlines() == [name]


def test_legacy_single_slurm_accepts_only_active_matching_workdir(tmp_path, monkeypatch):
    bundle = tmp_path / "task"
    bundle.mkdir()
    (bundle / "submit.sh").touch()
    task = StageTask("old", "demo", 1, "train", "gpu", bundle)
    executor = SlurmExecutor(ExecutionTarget("gpu", "slurm", partition="gpu"))
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    _write(bin_dir / "sbatch", f'#!/bin/sh\ntouch "{tmp_path}/duplicate"\n').chmod(0o755)
    _write(bin_dir / "sacct", '#!/bin/sh\necho "700|nt-old"\n').chmod(0o755)
    _write(bin_dir / "squeue", '#!/bin/sh\necho "701|nt-old|/other"\n').chmod(0o755)
    with pytest.raises(ExecutionError, match="unconfirmed"):
        executor.launch(task)
    _write(bin_dir / "squeue", f'#!/bin/sh\necho "702|nt-old|{bundle}"\n')
    assert executor.launch(task).execution_id == "702"
    assert not (tmp_path / "duplicate").exists()


def test_single_submission_stat_eio_preserves_accepted_identity(tmp_path, monkeypatch):
    import errno

    bundle = tmp_path / "task"
    bundle.mkdir()
    task = StageTask("abc", "demo", 1, "train", "gpu", bundle)
    runner = SlurmRunner()
    executor = SlurmExecutor(ExecutionTarget("gpu", "slurm", partition="gpu"), runner=runner)
    handle = executor.launch(task)
    intent = bundle / ".slurm-submission.json"
    original = intent.read_bytes()
    stat = Path.stat

    def fail_intent(path, *args, **kwargs):
        if path == intent:
            raise OSError(errno.EIO, "temporary storage error", str(intent))
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", fail_intent)
        with pytest.raises(OSError, match="temporary storage error"):
            executor.launch(task)
    assert intent.read_bytes() == original
    assert executor.launch(task) == handle
    assert runner.submissions == 1
