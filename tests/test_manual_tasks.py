from __future__ import annotations

import errno
import json
import os
import hashlib
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tarfile
import numpy as np
import pytest

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from NepTrain.core.execution import (
    ExecutionError,
    ExecutionHandle,
    ExecutionTarget,
    ExecutionTransport,
    build_stage_task,
)
from NepTrain.core.content_addressing import canonical_sha256
from NepTrain.core.manual_bundle import _manual_spec
from NepTrain.core.iteration import GenerationPlan, StageContext
from NepTrain.core.scientific_data import (
    labeled_input_structure_ids,
    structure_id,
)
from NepTrain.core.manual import (
    ManualTaskError,
    cancel_operation,
    load_operation,
    prepare_labeling,
    prepare_md,
    operation_logs,
    refresh_operation,
    retry_failed,
    run_manual_worker,
    submit_operation,
    wait_operation,
)
from NepTrain.core.xyz import read_atoms
import NepTrain.core.manual as manual_module
import NepTrain.core.execution as execution_module


def _structures(path: Path, count: int = 3) -> Path:
    frames = [
        Atoms(
            "Fe2",
            positions=[[0, 0, 0], [2.2 + index * 0.05, 0, 0]],
            cell=[6, 6, 6],
            pbc=True,
        )
        for index in range(count)
    ]
    write(path, frames, format="extxyz")
    return path


def test_local_manual_dft_splits_and_publishes_in_input_order(tmp_path):
    source = _structures(tmp_path / "input.xyz")
    output = tmp_path / "labeled.xyz"
    operation = prepare_labeling(
        source,
        backend="toy",
        output=output,
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
        structures_per_job=2,
        max_concurrent=2,
    )

    status = submit_operation(operation)

    assert status["state"] == "complete"
    assert status["total"] == 2
    frames = read(output, index=":")
    assert len(frames) == 3
    assert [round(frame.positions[1, 0], 2) for frame in frames] == [
        2.2,
        2.25,
        2.3,
    ]
    assert all(frame.calc and "energy" in frame.calc.results for frame in frames)
    assert (operation.root / "labeled.xyz").is_symlink()
    assert (operation.root / "labeled.xyz").resolve() == output
    assert (operation.root / "jobs" / "000000" / "labeled.xyz").is_file()
    assert not (operation.root / "jobs" / "000000" / "result").exists()
    assert not (operation.root / "shards").exists()


def test_local_manual_model_labeling_runs_all_shards_and_keeps_provenance(
    tmp_path,
):
    source = _structures(tmp_path / "input.xyz")
    output = tmp_path / "labeled.xyz"
    model = tmp_path / "teacher.model"
    model.write_bytes(b"teacher-checkpoint")
    runner = tmp_path / "runner.py"
    runner.write_text(
        """
import argparse
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from NepTrain.core.xyz import read_atoms, write_extxyz

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--device", required=True)
parser.add_argument("--precision", required=True)
args = parser.parse_args()
frames = read_atoms(args.input, index=":")
for index, frame in enumerate(frames):
    frame.info["virial"] = np.arange(1, 10).reshape(3, 3) * (index + 1)
    frame.calc = SinglePointCalculator(
        frame,
        energy=-float(index + 1),
        forces=np.zeros((len(frame), 3)),
    )
write_extxyz(args.output, frames)
""".lstrip(),
        encoding="utf-8",
    )
    operation = prepare_labeling(
        source,
        backend="model",
        output=output,
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
        structures_per_job=2,
        max_concurrent=2,
        model_file=model,
        model_name="test-teacher",
        runner=shlex.join([sys.executable, str(runner)]),
        device="cpu",
        precision="float64",
    )

    status = submit_operation(operation)

    assert status["state"] == "complete"
    frames = read_atoms(output, index=":")
    assert len(frames) == 3
    np.testing.assert_array_equal(frames[0].info["virial"], np.arange(1, 10).reshape(3, 3))
    header = output.read_text().splitlines()[1]
    values = header.split('virial="', 1)[1].split('"')[0]
    np.testing.assert_array_equal(np.fromstring(values, sep=" "), np.arange(1, 10))
    assert [frame.info["neptrain_label_origin"] for frame in frames] == [
        "teacher_model"
    ] * 3
    assert [frame.info["neptrain_label_engine"] for frame in frames] == [
        "test-teacher"
    ] * 3
    expected_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    assert {
        frame.info["neptrain_teacher_model_sha256"] for frame in frames
    } == {expected_hash}
    assert labeled_input_structure_ids(frames) == [
        structure_id(frame)
        for frame in read(source, index=":")
    ]


def test_manual_spin_dft_uses_input_ownership_when_final_spin_relaxes(
    tmp_path, monkeypatch
):
    source_frame = Atoms(
        "Fe",
        positions=[[0.0, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    source_frame.set_array("spin", np.asarray([[1.0, 0.0, 0.0]]))
    source = tmp_path / "spin-input.xyz"
    output = tmp_path / "spin-labeled.xyz"
    write(source, source_frame, format="extxyz")

    def relaxed_spin_teacher(request):
        frame = read(request.source)
        frame.set_array("spin", np.asarray([[0.0, 0.8, 0.0]]))
        frame.set_array("mforce", np.asarray([[0.1, 0.2, 0.3]]))
        frame.info["virial"] = np.zeros((3, 3))
        frame.calc = SinglePointCalculator(
            frame,
            energy=-1.0,
            forces=np.zeros((1, 3)),
        )
        write(request.output_file, frame, format="extxyz")
        return [frame]

    monkeypatch.setattr(
        "NepTrain.core.dft.toy.run_toy_teacher",
        relaxed_spin_teacher,
    )
    operation = prepare_labeling(
        source,
        backend="toy",
        output=output,
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
        teacher_profile="spin",
    )

    assert run_manual_worker(operation.root, 0) == 0
    status = refresh_operation(operation)

    assert status["state"] == "complete"
    restored = read(output)
    assert labeled_input_structure_ids([restored]) == [structure_id(source_frame)]
    assert structure_id(restored) != structure_id(source_frame)


def test_manual_dft_defaults_to_input_authoritative_kpoints(tmp_path):
    source = _structures(tmp_path / "input.xyz", count=1)
    dft_input = tmp_path / "INPUT"
    dft_input.write_text("INPUT_PARAMETERS\nkspacing 0.25\n", encoding="utf-8")
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
        input_file=dft_input,
    )

    request = json.loads(
        (
            operation.root / "jobs" / "000000" / "request.json"
        ).read_text(encoding="utf-8")
    )
    assert request["kpoint_mode"] == "auto"
    assert request["kspacing"] is None


def test_manual_dft_rejects_mixed_ordinary_and_spin_inputs(tmp_path):
    ordinary = Atoms(
        "Fe",
        positions=[[0, 0, 0]],
        cell=[4, 4, 4],
        pbc=True,
    )
    spin = ordinary.copy()
    spin.set_array("spin", np.asarray([[1.0, 0.0, 0.0]]))
    source = tmp_path / "mixed.xyz"
    write(source, [ordinary, spin], format="extxyz")

    with pytest.raises(ManualTaskError, match="ordinary and spin frames cannot be mixed"):
        prepare_labeling(
            source,
            backend="toy",
            output=tmp_path / "labeled.xyz",
            workdir=tmp_path / "run",
            target=ExecutionTarget("local", "process"),
        )


def test_manual_step_refuses_to_overwrite_an_existing_result(tmp_path):
    source = _structures(tmp_path / "input.xyz")
    output = tmp_path / "labeled.xyz"
    output.write_text("keep me\n", encoding="utf-8")

    with pytest.raises(ManualTaskError, match="--force"):
        prepare_labeling(
            source,
            backend="toy",
            output=output,
            workdir=tmp_path / "run",
            target=ExecutionTarget("local", "process"),
        )

    assert output.read_text(encoding="utf-8") == "keep me\n"
    assert not (tmp_path / "run").exists()


def test_slurm_manual_dft_uses_one_throttled_job_array(tmp_path, monkeypatch):
    source = _structures(tmp_path / "input.xyz", count=5)
    target = ExecutionTarget(
        "dft",
        "slurm",
        partition="cpu",
        cpus_per_task=4,
        command="neptrain",
    )
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=target,
        structures_per_job=2,
        max_concurrent=2,
    )
    calls = []

    def fake_run(args, **kwargs):
        calls.append((list(args), kwargs))
        return subprocess.CompletedProcess(args, 0, stdout="701234\n", stderr="")

    monkeypatch.setattr("NepTrain.core.manual.subprocess.run", fake_run)
    monkeypatch.setattr(ExecutionTransport, "slurm_submission_receipt", lambda *args: "JOB 701234")
    status = submit_operation(operation)

    assert status["state"] == "submitted"
    assert status["job_id"] == "701234"
    script = (operation.root / "job.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --array=0,1,2%2" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert f"#SBATCH --output={operation.root}/logs/scheduler-%A_%a.out" in script
    assert "manual-worker" in script
    assert "${SLURM_ARRAY_TASK_ID}" in script


def test_slurm_manual_dft_materializes_one_hundred_ordered_shards_with_limit(
    tmp_path, monkeypatch
):
    source = _structures(tmp_path / "input.xyz", count=100)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "dft",
            "slurm",
            partition="cpu",
            command="neptrain",
        ),
        structures_per_job=1,
        max_concurrent=20,
    )

    def fake_run(args, **kwargs):
        if args[0] == "sbatch":
            return subprocess.CompletedProcess(
                args, 0, stdout="701234\n", stderr=""
            )
        if args[0] == "squeue":
            return subprocess.CompletedProcess(
                args, 0, stdout="PENDING\n", stderr=""
            )
        raise AssertionError(args)

    monkeypatch.setattr("NepTrain.core.manual.subprocess.run", fake_run)
    monkeypatch.setattr(ExecutionTransport, "slurm_submission_receipt", lambda *args: "JOB 701234")
    status = submit_operation(operation)

    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    assert operation.shard_count == status["total"] == 100
    assert len(descriptor["jobs"]) == 100
    assert len({job["frame_ids"][0] for job in descriptor["jobs"]}) == 100
    assert (operation.jobs_root / "000000" / "input.xyz").is_file()
    assert (operation.jobs_root / "000099" / "input.xyz").is_file()
    script = (operation.root / "job.sbatch").read_text(encoding="utf-8")
    expected_indices = ",".join(str(index) for index in range(100))
    assert f"#SBATCH --array={expected_indices}%20" in script


def test_execution_transport_sends_remote_scripts_via_stdin():
    calls = []

    def fake_run(args, **kwargs):
        calls.append((list(args), kwargs))
        return subprocess.CompletedProcess(args, 0, stdout="ok\n", stderr="")

    transport = ExecutionTransport(
        ExecutionTarget(
            "remote",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
        ),
        runner=fake_run,
    )

    completed = transport.run_script(
        'cd "$1"\nprintf "%s\\n" "$2"',
        "/remote/work/run with spaces",
        "value; still one argument",
        check=True,
    )
    transport.copy("source.tar.gz", "remote:/remote/work/source.tar.gz")

    assert completed.stdout == "ok\n"
    assert calls[0][0][:8] == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=60",
        "-o",
    ]
    assert calls[0][0][8].startswith("ControlPath=/tmp/neptrain-ssh-")
    assert calls[0][0][9:] == [
        "remote",
        "bash",
        "-s",
        "--",
        "/remote/work/run with spaces",
        "value; still one argument",
    ]
    assert "-lc" not in calls[0][0]
    assert calls[0][1]["input"].endswith("\n")
    assert calls[1][0][:8] == [
        "scp",
        "-o",
        "BatchMode=yes",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=60",
        "-o",
    ]
    assert calls[1][0][8] == calls[0][0][8]
    assert calls[1][0][9:] == [
        "source.tar.gz",
        "remote:/remote/work/source.tar.gz",
    ]


def test_ssh_control_directory_is_recreated_after_external_cleanup(monkeypatch):
    monkeypatch.setattr(execution_module, "_SSH_CONTROL_DIRECTORY", None)

    first = Path(execution_module._ssh_control_path("remote"))
    shutil.rmtree(first.parent)
    second = Path(execution_module._ssh_control_path("remote"))

    assert second.parent.is_dir()
    assert second.parent != first.parent


def test_execution_transport_retries_a_missing_control_directory(monkeypatch):
    monkeypatch.setattr(execution_module, "_SSH_CONTROL_DIRECTORY", None)
    calls = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                args,
                255,
                stdout="",
                stderr=(
                    "unix_listener: cannot bind to path "
                    "/tmp/neptrain-ssh-missing/socket.random: "
                    "No such file or directory"
                ),
            )
        return subprocess.CompletedProcess(args, 0, stdout="ok\n", stderr="")

    transport = ExecutionTransport(
        ExecutionTarget(
            "remote",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
        ),
        runner=fake_run,
    )

    completed = transport.run_script("true", check=True)

    first_path = next(value for value in calls[0] if value.startswith("ControlPath="))
    second_path = next(value for value in calls[1] if value.startswith("ControlPath="))
    assert completed.stdout == "ok\n"
    assert len(calls) == 2
    assert first_path != second_path


def test_execution_transport_times_out_remote_scheduler_commands():
    def timed_out(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    transport = ExecutionTransport(
        ExecutionTarget(
            "remote",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
        ),
        runner=timed_out,
    )

    with pytest.raises(ExecutionError, match="timed out after 7s"):
        transport.run(
            ["/remote/work/run", "squeue", "-h"],
            timeout=7,
        )


def test_execution_transport_fetches_many_paths_with_one_copy(
    tmp_path, monkeypatch
):
    remote = tmp_path / "remote"
    (remote / "000000" / "result").mkdir(parents=True)
    (remote / "000000" / "execution.json").write_text(
        '{"state":"COMPLETED"}\n', encoding="utf-8"
    )
    (remote / "000000" / "result" / "labeled.xyz").write_text(
        "fixture\n", encoding="utf-8"
    )
    target = ExecutionTarget(
        "remote",
        "slurm",
        host="remote",
        work_root="/remote/work",
        partition="cpu",
    )
    transport = ExecutionTransport(target)
    remote_archives = []
    copies = []

    def fake_run_script(script, *arguments, **kwargs):
        if "existing=()" in script:
            root = Path(arguments[0])
            archive = root / str(arguments[1])
            remote_archives.append(archive)
            with tarfile.open(archive, "w:gz") as handle:
                for value in arguments[2:]:
                    path = root / str(value)
                    if path.exists():
                        handle.add(path, arcname=str(value))
        else:
            Path(arguments[0]).unlink(missing_ok=True)
        return subprocess.CompletedProcess(["ssh"], 0, stdout="", stderr="")

    def fake_copy(source, destination, **kwargs):
        copies.append((str(source), str(destination)))
        remote_path = Path(str(source).split(":", 1)[1])
        shutil.copy2(remote_path, destination)
        return subprocess.CompletedProcess(["scp"], 0, stdout="", stderr="")

    monkeypatch.setattr(transport, "run_script", fake_run_script)
    monkeypatch.setattr(transport, "copy", fake_copy)

    fetched = transport.fetch_paths(
        remote,
        (
            "000000/execution.json",
            "000000/result",
            "000001/execution.json",
        ),
        tmp_path / "local",
    )

    assert len(copies) == 1
    assert "000000/execution.json" in fetched
    assert (
        tmp_path / "local" / "000000" / "result" / "labeled.xyz"
    ).read_text(encoding="utf-8") == "fixture\n"
    assert all(not path.exists() for path in remote_archives)


def test_execution_transport_collects_stage_artifacts_in_one_fetch(
    tmp_path, monkeypatch
):
    remote = tmp_path / "remote"
    target = ExecutionTarget(
        "remote",
        "slurm",
        host="remote",
        work_root="/remote/work",
        partition="cpu",
    )
    initial = _structures(tmp_path / "initial.xyz", count=1)
    model_input = tmp_path / "model.input"
    model_input.write_text("input model\n", encoding="utf-8")
    plan = GenerationPlan(generation=1, seed=7, max_selected=2)
    task = build_stage_task(
        tmp_path / "tasks",
        workflow_root=tmp_path,
        workflow_id="collect",
        workflow_instance_id="instance",
        generation=1,
        stage="explore",
        attempt=1,
        target=target,
        plan=plan,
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
            plan=plan,
            artifacts={"model": model_input},
            previous_artifacts={},
        ),
    )
    descriptor = json.loads(task.descriptor.read_text(encoding="utf-8"))
    local = task.bundle
    artifacts = remote / "output" / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "model.nep").write_text("model\n", encoding="utf-8")
    (artifacts / "loss.out").write_text("loss\n", encoding="utf-8")
    records = {
        name: {
            "path": f"output/artifacts/{path.name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
        }
        for name, path in {
            "model": artifacts / "model.nep",
            "loss": artifacts / "loss.out",
        }.items()
    }
    (remote / "result.json").write_text(
        json.dumps(
            {
                "protocol": "neptrain.stage-result.v3",
                "task_id": task.task_id,
                "task_spec_sha256": descriptor["spec_sha256"],
                "workflow_id": task.workflow_id,
                "workflow_instance_id": "instance",
                "generation": 1,
                "stage": "explore",
                "plan_sha256": plan.sha256,
                "artifacts": records,
                "metrics": {},
            }
        ),
        encoding="utf-8",
    )
    (remote / "execution.json").write_text(
        json.dumps(
            {
                "state": "COMPLETED",
                "task_id": task.task_id,
                "task_spec_sha256": descriptor["spec_sha256"],
            }
        ),
        encoding="utf-8",
    )
    transport = ExecutionTransport(target)
    fetches = []

    def fake_run_script(script, *arguments, **kwargs):
        assert arguments == ("/remote/work/task",)
        assert "result.json" in script
        return subprocess.CompletedProcess(
            ["ssh"],
            0,
            stdout=(remote / "result.json").read_text(encoding="utf-8"),
            stderr="",
        )

    def fake_fetch(remote_root, members, destination_root):
        fetches.append((str(remote_root), tuple(members)))
        copied = []
        for member in members:
            source = remote / member
            if not source.exists():
                continue
            destination = Path(destination_root) / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
            copied.append(str(member))
        return tuple(copied)

    monkeypatch.setattr(transport, "run_script", fake_run_script)
    monkeypatch.setattr(transport, "fetch_paths", fake_fetch)
    handle = ExecutionHandle(
        task_id=task.task_id,
        target="remote",
        executor="slurm",
        execution_id="701234",
        local_bundle=str(local),
        remote_bundle="/remote/work/task",
    )

    collected = transport.collect(handle)

    assert collected == local
    assert fetches == [
        (
            "/remote/work/task",
            (
                "result.json",
                "execution.json",
                "output/artifacts/model.nep",
                "output/artifacts/loss.out",
            ),
        ),
    ]
    assert (local / "output" / "artifacts" / "model.nep").is_file()
    assert (local / "output" / "artifacts" / "loss.out").is_file()


def test_remote_manual_dft_uses_shared_execution_transport(
    tmp_path, monkeypatch, capsys
):
    source = _structures(tmp_path / "input.xyz", count=1)
    target = ExecutionTarget(
        "dft",
        "slurm",
        host="remote",
        work_root="/remote/work",
        partition="cpu",
        command="neptrain",
    )
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=target,
        structures_per_job=1,
        max_concurrent=1,
    )
    scripts = []
    copies = []

    class FakeTransport:
        slurm_submission_receipt = ExecutionTransport.slurm_submission_receipt

        def __init__(self, selected_target):
            assert selected_target == target
            self.target = selected_target

        def run_script(self, script, *arguments, **kwargs):
            scripts.append((script, arguments, kwargs))
            if "sbatch --parsable" in script:
                stdout = "JOB 701234\n"
            elif arguments and arguments[0] == "squeue":
                stdout = "PENDING\n"
            else:
                stdout = ""
            return subprocess.CompletedProcess(
                ["ssh"], 0, stdout=stdout, stderr=""
            )

        def copy(self, source_path, destination_path, **kwargs):
            copies.append((str(source_path), str(destination_path), kwargs))
            return subprocess.CompletedProcess(
                ["scp"], 0, stdout="", stderr=""
            )

        def fetch_paths(self, remote_root, members, destination_root):
            return ()

    monkeypatch.setattr("NepTrain.core.manual.ExecutionTransport", FakeTransport)

    status = submit_operation(operation)

    assert status["state"] == "submitted"
    assert status["job_id"] == "701234"
    assert any("tar -xzf" in script for script, _, _ in scripts)
    assert any("sbatch --parsable" in script for script, _, _ in scripts)
    assert all("-lc" not in script for script, _, _ in scripts)
    assert any(
        ":/remote/work/manual/.incoming/" in destination
        for _, destination, _ in copies
    )
    assert any("manual-worker" in script and "sbatch --parsable" in script for script, _, _ in scripts)
    progress = capsys.readouterr().err
    assert "uploading" in progress
    assert "submitted Slurm job 701234" in progress


def test_remote_status_bulk_sync_resumes_partial_job_results(
    tmp_path, monkeypatch
):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "dft",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
            command="neptrain",
        ),
        structures_per_job=1,
    )
    remote = tmp_path / "remote"
    for index in range(2):
        assert run_manual_worker(operation.root, index) == 0
    shutil.copytree(operation.root / "jobs", remote / "jobs")
    # Keep one valid local result and remove the other to exercise resumable
    # bulk collection without re-fetching completed work.
    for name in ("execution.json", "result.json", "labeled.xyz", "calculation"):
        path = operation.root / "jobs" / "000001" / name
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor.update(
        {
            "state": "submitted",
            "job_id": "701234",
            "remote_root": str(remote),
        }
    )
    operation.descriptor.write_text(
        json.dumps(descriptor), encoding="utf-8"
    )
    fetches = []

    class FakeTransport:
        def __init__(self, selected_target):
            assert selected_target == operation.target

        def run_script(self, script, *arguments, **kwargs):
            return subprocess.CompletedProcess(
                ["ssh"], 0, stdout="COMPLETED\n", stderr=""
            )

        def fetch_paths(self, remote_root, members, destination_root):
            fetches.append(tuple(str(value) for value in members))
            source_root = Path(remote_root)
            destination = Path(destination_root)
            fetched = []
            for value in members:
                source_path = source_root / str(value)
                if not source_path.exists():
                    continue
                destination_path = destination / str(value)
                if source_path.is_dir():
                    shutil.copytree(
                        source_path, destination_path, dirs_exist_ok=True
                    )
                else:
                    destination_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_path, destination_path)
                fetched.append(str(value))
            return tuple(fetched)

    monkeypatch.setattr("NepTrain.core.manual.ExecutionTransport", FakeTransport)

    status = refresh_operation(operation)

    assert len(fetches) == 1
    assert "000001/labeled.xyz" in fetches[0]
    assert "000000/labeled.xyz" not in fetches[0]
    assert status["state"] == "complete"
    assert status["completed"] == 2
    assert len(read(tmp_path / "labeled.xyz", index=":")) == 2


def test_remote_status_uses_one_result_transfer_for_fifty_jobs(
    tmp_path, monkeypatch
):
    source = _structures(tmp_path / "input.xyz", count=50)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "dft",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
            command="neptrain",
        ),
        structures_per_job=1,
    )
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor.update(
        {
            "state": "submitted",
            "job_id": "701234",
            "remote_root": "/remote/manual",
        }
    )
    operation.descriptor.write_text(
        json.dumps(descriptor), encoding="utf-8"
    )
    fetches = []

    class FakeTransport:
        def __init__(self, selected_target):
            assert selected_target == operation.target

        def run_script(self, script, *arguments, **kwargs):
            return subprocess.CompletedProcess(
                ["ssh"], 0, stdout="PENDING\n", stderr=""
            )

        def fetch_paths(self, remote_root, members, destination_root):
            fetches.append(tuple(str(value) for value in members))
            return ()

    monkeypatch.setattr("NepTrain.core.manual.ExecutionTransport", FakeTransport)

    status = refresh_operation(operation)

    assert status["state"] == "submitted"
    assert len(fetches) == 1
    assert len(fetches[0]) == 150
    assert fetches[0][:3] == (
        "000000/execution.json",
        "000000/result.json",
        "000000/labeled.xyz",
    )
    assert fetches[0][-3:] == (
        "000049/execution.json",
        "000049/result.json",
        "000049/labeled.xyz",
    )


def test_remote_logs_are_fetched_in_one_archive(tmp_path, monkeypatch):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "dft",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
            command="neptrain",
        ),
    )
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor.update(
        {
            "state": "complete",
            "remote_root": "/remote/manual",
            "attempts": [
                {
                    "job_id": "1",
                    "indices": [0, 1],
                }
            ],
        }
    )
    operation.descriptor.write_text(
        json.dumps(descriptor), encoding="utf-8"
    )
    fetches = []
    listings = []

    class FakeTransport:
        def __init__(self, selected_target):
            assert selected_target == operation.target

        def run_script(self, script, *arguments, **kwargs):
            listings.append((script, arguments))
            return subprocess.CompletedProcess(
                ["ssh"],
                0,
                stdout=(
                    "/remote/manual/scheduler-1_0.out\n"
                    "/remote/manual/scheduler-1_1.out\n"
                ),
                stderr="",
            )

        def fetch_paths(self, remote_root, members, destination_root):
            fetches.append((str(remote_root), tuple(members)))
            for name in members:
                (Path(destination_root) / name).write_text(
                    name + "\n", encoding="utf-8"
                )
            return tuple(str(value) for value in members)

    monkeypatch.setattr("NepTrain.core.manual.ExecutionTransport", FakeTransport)

    logs = operation_logs(operation)
    cached_logs = operation_logs(operation)

    assert len(fetches) == 1
    assert len(listings) == 1
    assert fetches[0][1] == (
        "scheduler-1_0.out",
        "scheduler-1_1.out",
    )
    assert len(logs) == 2
    assert cached_logs == logs


def test_slurm_manual_md_expands_structure_temperature_matrix(
    tmp_path, monkeypatch
):
    source = _structures(tmp_path / "input.xyz", count=2)
    model = tmp_path / "nep.txt"
    model.write_text("fixture\n", encoding="utf-8")
    operation = prepare_md(
        source,
        backend="lammps",
        model_file=model,
        temperatures=[300, 600, 900],
        output=tmp_path / "trajectory.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "md",
            "slurm",
            partition="cpu",
            cpus_per_task=4,
            command="neptrain",
        ),
        steps=100,
        max_concurrent=3,
    )

    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="701234\n", stderr="")

    monkeypatch.setattr("NepTrain.core.manual.subprocess.run", fake_run)

    monkeypatch.setattr(ExecutionTransport, "slurm_submission_receipt", lambda *args: "JOB 701234")
    status = submit_operation(operation)

    assert status["total"] == 6
    script = (operation.root / "job.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --array=0,1,2,3,4,5%3" in script


def test_manual_md_runtime_options_are_explicit_request_inputs(tmp_path):
    source = _structures(tmp_path / "input.xyz", count=1)
    model = tmp_path / "nep.txt"
    model.write_text("fixture\n", encoding="utf-8")
    operation = prepare_md(
        source,
        backend="lammps",
        model_file=model,
        temperatures=[300],
        output=tmp_path / "trajectory.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "md",
            "slurm",
            partition="cpu",
            cpus_per_task=4,
        ),
        steps=10,
        seed=700,
        lmp="/opt/lammps/lmp",
        mpi_ranks=4,
        inference_backend="cpu",
    )

    request = json.loads(
        (
            operation.root / "jobs" / "000000" / "request.json"
        ).read_text(encoding="utf-8")
    )

    assert request["lmp"] == "/opt/lammps/lmp"
    assert request["seed"] == 700
    assert request["mpi_ranks"] == 4
    assert request["inference_backend"] == "cpu"


def test_array_results_can_be_collected_after_workers_finish(tmp_path):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
        structures_per_job=1,
    )
    for index in range(operation.shard_count):
        assert run_manual_worker(operation.root, index) == 0

    status = refresh_operation(operation)

    assert status["state"] == "complete"
    assert len(read(tmp_path / "labeled.xyz", index=":")) == 2
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    assert descriptor["state"] == "complete"


def test_corrupt_job_execution_is_reported_as_invalid_and_retryable(tmp_path):
    source = _structures(tmp_path / "input.xyz", count=1)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
    )
    assert run_manual_worker(operation.root, 0) == 0
    execution = operation.jobs_root / "000000" / "execution.json"
    execution.write_text("{", encoding="utf-8")

    status = refresh_operation(operation)

    assert status["state"] == "failed"
    assert status["jobs"] == [{"index": 0, "state": "INVALID"}]
    assert status["errors"][0]["index"] == 0
    assert str(execution) in status["errors"][0]["error"]
    assert status["next_action"].startswith("neptrain task retry ")


def test_wait_reports_state_changes_to_stderr(tmp_path, capsys):
    source = _structures(tmp_path / "input.xyz", count=1)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
        structures_per_job=1,
    )
    assert run_manual_worker(operation.root, 0) == 0
    capsys.readouterr()

    status = wait_operation(operation, poll_interval=0.01)

    assert status["state"] == "complete"
    progress = capsys.readouterr().err
    assert "[NepTrain] label: state=complete" in progress
    assert "completed=1/1" in progress


def test_scheduler_failure_marks_every_missing_shard_retryable(
    tmp_path, monkeypatch
):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "dft", "slurm", partition="cpu", command="neptrain"
        ),
        structures_per_job=1,
    )
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor.update({"state": "submitted", "job_id": "701234"})
    operation.descriptor.write_text(
        json.dumps(descriptor), encoding="utf-8"
    )

    def fake_run(args, **kwargs):
        if args[0] == "squeue":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="FAILED|\n", stderr="")

    monkeypatch.setattr("NepTrain.core.manual.subprocess.run", fake_run)

    status = refresh_operation(operation)

    assert status["state"] == "failed"
    assert status["scheduler_state"] == "FAILED"
    assert [item["index"] for item in status["errors"]] == [0, 1]


def test_retry_archives_failed_metadata_and_submits_only_failed_indices(
    tmp_path, monkeypatch
):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "dft", "slurm", partition="cpu", command="neptrain"
        ),
        structures_per_job=1,
    )
    assert run_manual_worker(operation.root, 0) == 0
    failed_execution = operation.root / "jobs" / "000001" / "execution.json"
    failed_execution.write_text(
        json.dumps({"state": "FAILED", "error": "fixture failure"}),
        encoding="utf-8",
    )
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor.update({"state": "submitted", "job_id": "701234"})
    operation.descriptor.write_text(
        json.dumps(descriptor), encoding="utf-8"
    )
    calls = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        if args[0] == "squeue":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "sacct":
            return subprocess.CompletedProcess(args, 0, stdout="FAILED|\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="701235\n", stderr="")

    monkeypatch.setattr("NepTrain.core.manual.subprocess.run", fake_run)

    receipts = []
    def submit(transport, journal, name, mode, script):
        receipts.append((mode, script))
        return "JOB 701235"
    monkeypatch.setattr(manual_module.ExecutionTransport, "slurm_submission_receipt", submit)
    status = retry_failed(operation)

    assert status["job_id"] == "701235"
    assert "#SBATCH --array=1" in (
        operation.root / "retry.sbatch"
    ).read_text(encoding="utf-8")
    assert list(
        (operation.root / "jobs" / "000001" / "attempts").glob(
            "*/execution.json"
        )
    )
    assert receipts == [("submit", (operation.root / "retry.sbatch").read_text())]


def test_manual_dft_rejects_a_hash_consistent_but_duplicated_result(
    tmp_path,
):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "remote",
            "slurm",
            host="remote",
            work_root="/remote/work",
            partition="cpu",
        ),
        structures_per_job=2,
    )
    assert run_manual_worker(operation.root, 0) == 0
    job = operation.root / "jobs" / "000000"
    labeled = job / "labeled.xyz"
    frames = read(labeled, index=":")
    write(labeled, [frames[0], frames[0], frames[1]], format="extxyz")
    result = json.loads((job / "result.json").read_text(encoding="utf-8"))
    result["artifact"]["sha256"] = hashlib.sha256(labeled.read_bytes()).hexdigest()
    result["artifact"]["size"] = labeled.stat().st_size
    (job / "result.json").write_text(json.dumps(result), encoding="utf-8")

    status = refresh_operation(operation)

    assert status["state"] == "failed"
    assert status["errors"][0]["index"] == 0
    assert "missing, duplicate, or reordered" in status["errors"][0]["error"]
    assert not (tmp_path / "labeled.xyz").exists()


@pytest.mark.parametrize("action", ["retry", "worker", "status"])
@pytest.mark.parametrize("unavailable", ["execution.json", "labeled.xyz"])
def test_unreadable_completed_shard_is_preserved(tmp_path, monkeypatch, action, unavailable):
    operation = prepare_labeling(
        _structures(tmp_path / "input.xyz", count=2), backend="toy",
        output=tmp_path / "out.xyz", workdir=tmp_path / "run",
        target=ExecutionTarget("dft", "slurm", partition="cpu"), structures_per_job=1,
    )
    assert run_manual_worker(operation.root, 0) == 0
    job = operation.jobs_root / "000000"
    original = (job / "execution.json").read_bytes()
    descriptor = json.loads(operation.descriptor.read_text())
    descriptor.update(state="submitted", job_id="101")
    operation.descriptor.write_text(json.dumps(descriptor))
    monkeypatch.setattr(manual_module, "_slurm_job_state", lambda *_: ("FAILED", None))
    target = job / unavailable
    read = Path.open
    fail_reads = action != "retry"

    def unavailable_file(path, *args, **kwargs):
        if path == target and fail_reads:
            raise OSError(errno.EIO, "fixture I/O failure")
        return read(path, *args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(Path, "open", unavailable_file)
        if action == "retry":
            refresh = manual_module._refresh_operation

            def refresh_before_fault(operation):
                nonlocal fail_reads
                status = refresh(operation)
                fail_reads = True
                return status

            failure.setattr(manual_module, "_refresh_operation", refresh_before_fault)
        with pytest.raises(OSError, match="fixture I/O failure"):
            if action == "worker":
                run_manual_worker(operation.root, 0)
            elif action == "retry":
                retry_failed(operation)
            else:
                refresh_operation(operation)
    assert (job / "execution.json").read_bytes() == original
    assert (job / "labeled.xyz").is_file()
    assert not list(operation.jobs_root.glob("*/attempts"))
    assert not (operation.root / "retry.sbatch").exists()
    assert refresh_operation(operation)["completed"] == 1


@pytest.mark.parametrize("parent", ["calculation", "logs"])
def test_parent_directory_name_cannot_hide_manual_inputs(tmp_path, parent):
    operation = prepare_labeling(
        _structures(tmp_path / "input.xyz"), backend="toy", output=tmp_path / "out.xyz",
        workdir=tmp_path / parent / "run", target=ExecutionTarget("local", "process"),
    )
    descriptor = json.loads(operation.descriptor.read_text())
    covered = {file["path"] for file in descriptor["files"]}
    for job in descriptor["jobs"]:
        assert job["request"] in covered
        request = json.loads((operation.root / job["request"]).read_text())
        assert request["source"] in covered
    assert load_operation(operation.root) == operation
    (operation.root / request["source"]).write_text("changed")
    with pytest.raises(ManualTaskError, match="input drifted"):
        load_operation(operation.root)


@pytest.mark.parametrize("omit", ["all", "input.xyz", "checksum_only"])
def test_old_incomplete_manual_manifest_cannot_verify_itself(tmp_path, omit):
    operation = prepare_labeling(
        _structures(tmp_path / "input.xyz"), backend="toy", output=tmp_path / "out.xyz",
        workdir=tmp_path / "run", target=ExecutionTarget("local", "process"),
    )
    descriptor = json.loads(operation.descriptor.read_text())
    remaining = [row for row in descriptor["files"] if omit != "all" and not row["path"].endswith("input.xyz")]
    if omit != "checksum_only":
        descriptor["files"] = remaining
    manifest = operation.root / descriptor["input_manifest"]["path"]
    manifest.write_text("".join(f"{row['sha256']}  {row['path']}\n" for row in remaining))
    descriptor["input_manifest"]["sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    descriptor["spec_sha256"] = canonical_sha256(_manual_spec(descriptor))
    operation.descriptor.write_text(json.dumps(descriptor))
    with pytest.raises(ManualTaskError, match="manifest omits|checksum manifest drifted"):
        load_operation(operation.root)


def test_manual_complete_result_is_audited_and_rebuilt_from_valid_jobs(
    tmp_path,
):
    source = _structures(tmp_path / "input.xyz", count=2)
    output = tmp_path / "labeled.xyz"
    operation = prepare_labeling(
        source,
        backend="toy",
        output=output,
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
        structures_per_job=1,
    )
    assert submit_operation(operation)["state"] == "complete"
    expected_hash = hashlib.sha256(output.read_bytes()).hexdigest()

    output.unlink()
    status = refresh_operation(operation)

    assert status["state"] == "complete"
    assert hashlib.sha256(output.read_bytes()).hexdigest() == expected_hash
    assert len(read(output, index=":")) == 2

    output.unlink()
    (operation.root / "jobs" / "000001" / "labeled.xyz").unlink()
    status = refresh_operation(operation)
    assert status["state"] == "damaged"
    assert status["errors"]


def test_cancel_preserves_completed_jobs_and_retry_selects_only_unfinished(
    tmp_path,
    monkeypatch,
):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget(
            "dft",
            "slurm",
            partition="cpu",
            command="neptrain",
        ),
        structures_per_job=1,
    )
    assert run_manual_worker(operation.root, 0) == 0
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor.update({"state": "submitted", "job_id": "701234"})
    operation.descriptor.write_text(json.dumps(descriptor), encoding="utf-8")
    cancelled = False
    calls = []

    def fake_run(args, **kwargs):
        nonlocal cancelled
        calls.append(list(args))
        if args[0] == "squeue":
            return subprocess.CompletedProcess(
                args,
                0,
                stdout="" if cancelled else "RUNNING\n",
                stderr="",
            )
        if args[0] == "sacct":
            return subprocess.CompletedProcess(
                args,
                0,
                stdout="CANCELLED|\n" if cancelled else "RUNNING|\n",
                stderr="",
            )
        if args[0] == "scancel":
            cancelled = True
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "sbatch":
            return subprocess.CompletedProcess(
                args, 0, stdout="701235\n", stderr=""
            )
        raise AssertionError(args)

    monkeypatch.setattr("NepTrain.core.manual.subprocess.run", fake_run)

    cancelled_status = cancel_operation(operation)
    assert cancelled_status["state"] == "cancelled"
    assert cancelled_status["completed"] == 1
    assert [item["index"] for item in cancelled_status["errors"]] == [1]
    completed_hash = hashlib.sha256(
        (operation.root / "jobs" / "000000" / "labeled.xyz").read_bytes()
    ).hexdigest()

    cancelled = False
    monkeypatch.setattr(manual_module.ExecutionTransport, "slurm_submission_receipt", lambda *args: "JOB 701235")
    retried = retry_failed(operation)
    assert retried["job_id"] == "701235"
    assert "#SBATCH --array=1" in (
        operation.root / "retry.sbatch"
    ).read_text(encoding="utf-8")
    assert not (operation.root / "jobs" / "000000" / "attempts").exists()
    assert hashlib.sha256(
        (operation.root / "jobs" / "000000" / "labeled.xyz").read_bytes()
    ).hexdigest() == completed_hash
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    assert descriptor["cancellations"][0]["job_id"] == "701234"


def test_missing_slurm_job_becomes_retryable_after_bounded_grace(
    tmp_path,
    monkeypatch,
):
    source = _structures(tmp_path / "input.xyz", count=2)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget("dft", "slurm", partition="cpu"),
        structures_per_job=1,
    )
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor.update({"state": "submitted", "job_id": "701234"})
    operation.descriptor.write_text(json.dumps(descriptor), encoding="utf-8")

    monkeypatch.setattr(
        manual_module,
        "_SCHEDULER_MISSING_GRACE_SECONDS",
        0.0,
    )
    monkeypatch.setattr(
        "NepTrain.core.manual.subprocess.run",
        lambda args, **kwargs: subprocess.CompletedProcess(
            args, 0, stdout="", stderr=""
        ),
    )

    status = refresh_operation(operation)

    assert status["state"] == "failed"
    assert status["scheduler_state"] == "LOST"
    assert [item["index"] for item in status["errors"]] == [0, 1]


def test_legacy_manual_operation_is_refused_without_unsafe_collection(tmp_path):
    source = _structures(tmp_path / "input.xyz", count=1)
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
    )
    descriptor = json.loads(operation.descriptor.read_text(encoding="utf-8"))
    descriptor["protocol"] = "neptrain.manual-operation.v2"
    operation.descriptor.write_text(json.dumps(descriptor), encoding="utf-8")

    with pytest.raises(ManualTaskError, match="unsafe legacy protocol"):
        load_operation(operation.root)


def test_remote_manual_bundle_is_published_atomically(tmp_path, monkeypatch):
    source = _structures(tmp_path / "input.xyz", count=1)
    remote_root = tmp_path / "remote"
    target = ExecutionTarget(
        "dft",
        "slurm",
        host="fixture",
        work_root=str(remote_root),
        partition="cpu",
    )
    operation = prepare_labeling(
        source,
        backend="toy",
        output=tmp_path / "labeled.xyz",
        workdir=tmp_path / "run",
        target=target,
    )

    class LocalRemoteTransport:
        def __init__(self, selected_target):
            assert selected_target == target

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
                raise ManualTaskError(completed.stderr)
            return completed

        def copy(self, source_path, destination_path, **_kwargs):
            destination = Path(str(destination_path).split(":", 1)[1])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(
        manual_module,
        "ExecutionTransport",
        LocalRemoteTransport,
    )
    destination = (
        remote_root / "manual" / operation.operation_id
    )
    destination.mkdir(parents=True)
    (destination / "partial").write_text("partial\n", encoding="utf-8")

    remote = manual_module._deploy_remote(operation)

    assert remote == str(destination)
    assert (destination / "operation.json").is_file()
    assert subprocess.run(
        ["sha256sum", "-c", "input-manifest.sha256"],
        cwd=destination,
        capture_output=True,
        check=False,
    ).returncode == 0
    quarantined = list(destination.parent.glob(destination.name + ".incomplete.*"))
    assert len(quarantined) == 1
    assert (quarantined[0] / "partial").is_file()


def test_local_manual_operation_keeps_a_verified_setup_copy(tmp_path):
    source = _structures(tmp_path / 'input.xyz')
    setup = tmp_path / 'setup.sh'
    setup.write_text('export OMP_NUM_THREADS=2\n')
    operation = prepare_labeling(
        source, backend='toy', output=tmp_path / 'labeled.xyz',
        workdir=tmp_path / 'run', target=ExecutionTarget('local', 'process', setup_script=str(setup)),
    )
    setup.write_text('exit 99\n')
    saved = load_operation(operation.root)
    descriptor = json.loads((operation.root / 'operation.json').read_text())
    packaged = Path(descriptor['target']['setup_script'])
    assert packaged.read_text() == 'export OMP_NUM_THREADS=2\n'
    packaged.write_text('damaged\n')
    with pytest.raises(ManualTaskError, match='drift|hash|changed|checksum'):
        load_operation(saved.root)


def test_local_target_runs_configured_command_with_frozen_setup_and_environment(tmp_path, monkeypatch):
    setup = tmp_path / "setup file.sh"
    setup.write_text("export NEPTRAIN_TEST_SETUP=ready NEPTRAIN_TEST_TARGET=from_setup\n")
    wrapper = tmp_path / "check worker.sh"
    value = "value with a quote ' and $dollar"
    wrapper.write_text(
        "set -eu\n"
        'test "$NEPTRAIN_TEST_SETUP" = ready\n'
        f'test "$NEPTRAIN_TEST_TARGET" = {shlex.quote(value)}\n'
        'test "$1" = manual-worker\n'
        f'exec {shlex.quote(sys.executable)} -m NepTrain.cli.cli "$@"\n'
    )
    monkeypatch.delenv("NEPTRAIN_TEST_SETUP", raising=False)
    monkeypatch.delenv("NEPTRAIN_TEST_TARGET", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    operation = prepare_labeling(
        _structures(tmp_path / "input.xyz", count=1), backend="toy",
        output=tmp_path / "labeled.xyz", workdir=tmp_path / "run space",
        target=ExecutionTarget(
            "local", "process", setup_script=str(setup),
            command=shlex.join(["bash", str(wrapper)]), environment={"NEPTRAIN_TEST_TARGET": value},
        ),
    )
    setup.write_text("exit 99\n")
    assert submit_operation(operation)["state"] == "complete"
    assert "NEPTRAIN_TEST_SETUP" not in os.environ and "NEPTRAIN_TEST_TARGET" not in os.environ


def test_local_target_reports_setup_failure_before_worker_starts(tmp_path):
    setup = tmp_path / "setup.sh"
    setup.write_text("exit 39\n")
    operation = prepare_labeling(
        _structures(tmp_path / "input.xyz", count=1), backend="toy",
        output=tmp_path / "labels.xyz", workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process", setup_script=str(setup)),
    )
    with pytest.raises(ManualTaskError, match="local worker 0 exited with code 39"):
        submit_operation(operation)
    status = refresh_operation(operation)
    assert status["state"] == "failed"
    assert "code 39" in status["errors"][0]["error"]


def test_default_local_command_uses_neptrain_on_target_path(tmp_path, monkeypatch):
    executable = tmp_path / "neptrain"
    executable.write_text("#!/bin/sh\nexit 43\n")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    operation = prepare_labeling(
        _structures(tmp_path / "input.xyz", count=1), backend="toy",
        output=tmp_path / "labels.xyz", workdir=tmp_path / "run",
        target=ExecutionTarget("local", "process"),
    )
    with pytest.raises(ManualTaskError, match="local worker 0 exited with code 43"):
        submit_operation(operation)


@pytest.mark.parametrize("replacement_size", [1, 2])
def test_old_status_preserves_replacement_and_only_latest_run_repairs(tmp_path, replacement_size):
    output = tmp_path / "labels.xyz"
    operations = []
    for index, count in enumerate((1, replacement_size)):
        operation = prepare_labeling(
            _structures(tmp_path / f"input-{index}.xyz", count=count),
            backend="toy", output=output, workdir=tmp_path / f"run-{index}",
            target=ExecutionTarget("local", "process"), force=index == 1,
        )
        assert submit_operation(operation)["state"] == "complete"
        operations.append(operation)
    expected = output.read_bytes()
    for exists in (True, False):
        if not exists:
            output.unlink()
        status = refresh_operation(operations[0])
        assert status["state"] == "damaged"
        assert status["result"] is None and status["next_action"] is None
        assert "owned by" in status["reason"]
        assert output.exists() == exists
        if exists:
            assert output.read_bytes() == expected
    assert refresh_operation(operations[1])["state"] == "complete"
    assert output.read_bytes() == expected


def test_simultaneous_preparations_cannot_publish_over_each_other(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    output = tmp_path / "labels.xyz"
    operations = [
        prepare_labeling(
            _structures(tmp_path / f"input-{n}.xyz", count=n),
            backend="toy", output=output, workdir=tmp_path / f"run-{n}", structures_per_job=2,
            target=ExecutionTarget("local", "process"),
        )
        for n in (1, 2)
    ]
    with ThreadPoolExecutor(2) as pool:
        workers = [pool.submit(run_manual_worker, op.root, 0) for op in operations]
        assert all(worker.result() == 0 for worker in workers)
    statuses = [refresh_operation(op) for op in operations]
    assert sorted(status["state"] for status in statuses) == ["complete", "failed"]
    winner = next(i for i, status in enumerate(statuses) if status["state"] == "complete")
    assert len(read(output, index=":")) == winner + 1


def test_legacy_v4_missing_result_repaired_but_unknown_replacement_preserved(tmp_path):
    output = tmp_path / "out.xyz"
    operation = prepare_labeling(
        _structures(tmp_path / "input.xyz", count=1), backend="toy",
        output=output, workdir=tmp_path / "run", target=ExecutionTarget("local", "process"),
    )
    old = json.loads(operation.descriptor.read_text())
    old.pop("replace_output")
    old["spec_sha256"] = canonical_sha256(_manual_spec(old))
    operation.descriptor.write_text(json.dumps(old))
    assert submit_operation(operation)["state"] == "complete"
    owner = tmp_path / ".out.xyz.neptrain-owner"
    owner.unlink()
    expected = output.read_bytes()
    output.write_bytes(b"external replacement")
    assert refresh_operation(operation)["state"] == "damaged"
    assert output.read_bytes() == b"external replacement"
    output.unlink()
    assert refresh_operation(operation)["state"] == "complete"
    assert output.read_bytes() == expected


@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "COMPLETING", None, "UNKNOWN"])
def test_manual_retry_leaves_live_or_unknown_shards_intact(tmp_path, monkeypatch, state):
    op = prepare_labeling(
        _structures(tmp_path / "input.xyz", count=2), backend="toy",
        output=tmp_path / "out.xyz", workdir=tmp_path / "run",
        target=ExecutionTarget("dft", "slurm", partition="cpu"), structures_per_job=1,
    )
    descriptor = json.loads(op.descriptor.read_text())
    descriptor.update(state="failed", job_id="101")  # older versions set failed after one shard
    op.descriptor.write_text(json.dumps(descriptor))
    (op.jobs_root / "000000" / "execution.json").write_text('{"state":"FAILED"}')
    calculation = op.jobs_root / "000001" / "calculation"
    calculation.mkdir()
    monkeypatch.setattr(manual_module, "_slurm_job_state", lambda *args: (state, None))
    monkeypatch.setattr(ExecutionTransport, "slurm_submission_receipt", lambda *args: pytest.fail("resubmission"))
    with pytest.raises(ManualTaskError, match="confirmed terminal"):
        retry_failed(op)
    assert calculation.is_dir()
    assert not list(op.jobs_root.glob("*/attempts"))
    assert json.loads(op.descriptor.read_text())["job_id"] == "101"


def test_unreachable_scheduler_is_not_a_lost_job(tmp_path, monkeypatch):
    op = prepare_labeling(
        _structures(tmp_path / "in.xyz"), backend="toy", output=tmp_path / "out.xyz",
        workdir=tmp_path / "run", target=ExecutionTarget("dft", "slurm", partition="cpu"),
    )
    descriptor = json.loads(op.descriptor.read_text())
    descriptor.update(state="submitted", job_id="101", scheduler_missing_since=0)
    op.descriptor.write_text(json.dumps(descriptor))
    monkeypatch.setattr(
        manual_module, "_run_on_target",
        lambda op, args: subprocess.CompletedProcess(args, 124, "", "request timed out"),
    )
    assert "timed out" in refresh_operation(op)["scheduler_error"]
    with pytest.raises(ManualTaskError, match="confirmed terminal"):
        retry_failed(op)
    assert "scheduler_missing_since" not in json.loads(op.descriptor.read_text())


def test_simultaneous_manual_retries_only_submit_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    op = prepare_labeling(
        _structures(tmp_path / "in.xyz"), backend="toy", output=tmp_path / "out.xyz",
        workdir=tmp_path / "run", target=ExecutionTarget("dft", "slurm", partition="cpu"),
    )
    descriptor = json.loads(op.descriptor.read_text())
    descriptor.update(state="failed", job_id="101")
    op.descriptor.write_text(json.dumps(descriptor))
    monkeypatch.setattr(
        manual_module, "_slurm_job_state",
        lambda op, job: ("FAILED" if job == "101" else "PENDING", None),
    )
    submissions = []
    def submit(*args):
        submissions.append(args)
        return "JOB 102"

    monkeypatch.setattr(manual_module.ExecutionTransport, "slurm_submission_receipt", submit)
    with ThreadPoolExecutor(2) as pool:
        attempts = [pool.submit(retry_failed, op) for _ in range(2)]
        assert sum(a.exception() is None for a in attempts) == 1
    assert len(submissions) == 1
    assert json.loads(op.descriptor.read_text())["job_id"] == "102"


def test_manual_retry_recovers_lost_reply_without_resubmitting(tmp_path, monkeypatch):
    op = prepare_labeling(
        _structures(tmp_path / "input.xyz"), backend="toy", output=tmp_path / "out.xyz",
        workdir=tmp_path / "run", target=ExecutionTarget("dft", "slurm", partition="cpu"),
    )
    descriptor = json.loads(op.descriptor.read_text())
    descriptor.update(state="failed", job_id="401", terminal_scheduler_state="FAILED")
    op.descriptor.write_text(json.dumps(descriptor))
    monkeypatch.setattr(manual_module, "_slurm_job_state", lambda *args: ("RUNNING", None))
    sbatch = tmp_path / "sbatch"
    calls = tmp_path / "submission-count"
    sbatch.write_text(f'#!/bin/sh\necho submit >> "{calls}"\necho 402\n')
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    transact = manual_module.ExecutionTransport.slurm_submission_receipt
    def lose_first_reply(transport, journal, name, mode, script):
        receipt = transact(transport, journal, name, mode, script)
        if mode == "submit":
            raise manual_module.ExecutionError("lost submit reply")
        return receipt
    monkeypatch.setattr(manual_module.ExecutionTransport, "slurm_submission_receipt", lose_first_reply)
    with pytest.raises(manual_module.ExecutionError, match="lost submit reply"):
        retry_failed(op)
    status = refresh_operation(op)
    assert status["job_id"] == "402" and status["state"] == "running"
    assert "pending_retry" not in json.loads(op.descriptor.read_text())
    with pytest.raises(ManualTaskError, match="confirmed terminal"):
        retry_failed(op)
    assert calls.read_text().splitlines() == ["submit"]


@pytest.mark.parametrize("interruption", ["lost_reply", "before_submission", "rejected"])
def test_manual_first_submission_recovers_its_receipt(tmp_path, monkeypatch, interruption):
    op = prepare_labeling(
        _structures(tmp_path / "input.xyz"), backend="toy", output=tmp_path / "out.xyz",
        workdir=tmp_path / "run", target=ExecutionTarget("dft", "slurm", partition="cpu"),
    )
    calls = tmp_path / "sbatch-calls"
    sbatch = tmp_path / "sbatch"
    shell = f'#!/bin/sh\necho submit >> "{calls}"\n'
    sbatch.write_text(shell + ('echo "invalid partition" >&2; exit 1\n' if interruption == "rejected" else "echo 900\n"))
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(manual_module, "_slurm_job_state", lambda *args: ("PENDING", None))
    transact = ExecutionTransport.slurm_submission_receipt
    def interrupt(transport, journal, name, mode, script):
        if mode == "submit" and interruption == "before_submission":
            raise ExecutionError("lost connection")
        receipt = transact(transport, journal, name, mode, script)
        if mode == "submit" and interruption == "lost_reply":
            raise ExecutionError("lost reply")
        return receipt
    from NepTrain.core.execution import ExecutionError
    monkeypatch.setattr(ExecutionTransport, "slurm_submission_receipt", interrupt)
    with pytest.raises((ExecutionError, ManualTaskError)):
        submit_operation(op)
    monkeypatch.setattr(ExecutionTransport, "slurm_submission_receipt", transact)
    status = refresh_operation(op)
    if interruption == "before_submission":
        assert status["state"] == "submitting"
        assert cancel_operation(op)["state"] == "cancelled"
        assert not calls.exists()
        status = retry_failed(op)
    elif interruption == "rejected":
        assert status["state"] == "failed" and "invalid partition" in status["reason"]
        sbatch.write_text(shell + "echo 900\n")
        status = retry_failed(op)
    assert status["job_id"] == submit_operation(op)["job_id"] == "900"
    assert calls.read_text().splitlines() == ["submit"] * (2 if interruption == "rejected" else 1)


def test_cancel_pending_retry_does_not_cancel_the_previous_job(tmp_path, monkeypatch):
    op = prepare_labeling(
        _structures(tmp_path / "input.xyz"), backend="toy", output=tmp_path / "out.xyz",
        workdir=tmp_path / "run", target=ExecutionTarget("dft", "slurm", partition="cpu"),
    )
    old = json.loads(op.descriptor.read_text())
    old.update(state="failed", job_id="701", terminal_scheduler_state="FAILED",
               pending_retry={"name": "nt-pending", "indices": [0], "script_sha256": "unused"})
    op.descriptor.write_text(json.dumps(old))
    modes = []
    def receipt(transport, journal, name, mode, script):
        modes.append(mode)
        return "CLOSED" if mode == "close" else "UNSTARTED"
    monkeypatch.setattr(ExecutionTransport, "slurm_submission_receipt", receipt)
    monkeypatch.setattr(manual_module, "_run_on_target", lambda *_: pytest.fail("called previous job"))
    assert refresh_operation(op)["job_id"] is None
    assert cancel_operation(op)["state"] == "cancelled"
    assert modes == ["recover", "recover", "close"]
