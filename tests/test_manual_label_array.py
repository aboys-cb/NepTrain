"""Standalone labeling through the workflow Slurm array executor."""

import json
from pathlib import Path

import pytest
from ase.build import bulk

from NepTrain.config.schema import ExecutionTarget
from NepTrain.manual.runner import (
    ManualTaskError,
    cancel_manual_operation,
    inspect_manual_operation,
    run_manual_label,
    run_manual_worker,
    wait_manual_operation,
)
from NepTrain.runtime.protocol import ExecutionError, TaskStatus
from NepTrain.runtime.slurm import SlurmScheduler
from NepTrain.scientific.data import labeled_input_structure_ids, structure_id
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz


@pytest.fixture
def label_inputs(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    frames = [bulk("Al", "fcc", a=4 + i / 10) for i in range(5)]
    return {
        "structures_source": write_extxyz(tmp_path / "input.xyz", frames),
        "output_path": tmp_path / "out.xyz",
        "workdir": tmp_path / "operation",
        "backend": "toy",
        "target": ExecutionTarget(name="cpu", executor="slurm"),
        "structures_per_job": 2,
        "max_concurrent": 2,
    }


@pytest.mark.parametrize("fail", [False, True])
def test_label_array_publication(label_inputs, monkeypatch, fail):
    scripts = []

    def submit(self, script):
        scripts.append(Path(script).read_text())
        return "701"

    def inspect(self, entries):
        states = {}
        for task_id, _, bundle in entries:
            path = Path(bundle) / "execution.json"
            record = json.loads(path.read_text()) if path.exists() else {"state": "RUNNING"}
            states[task_id] = TaskStatus(record["state"].lower(), record.get("error", ""))
        return states

    monkeypatch.setattr(SlurmScheduler, "submit", submit)
    monkeypatch.setattr(SlurmScheduler, "inspect_many", inspect)
    op = label_inputs["workdir"]
    out = label_inputs["output_path"]
    if not fail:
        label_inputs.pop("max_concurrent")
    assert run_manual_label(**label_inputs).state == "running"
    expected = "#SBATCH --array=1-3%2" if fail else "#SBATCH --array=1-3"
    assert len(scripts) == 1 and expected in scripts[0].splitlines()
    handles = json.loads((op / "operation.json").read_text())["handles"]
    assert [h["job_id"] for h in handles] == ["701_1", "701_2", "701_3"]
    bundles = [Path(h["local_bundle"]) for h in handles]
    assert [len(read_structures(b / "inputs/structures.xyz")) for b in bundles] == [2, 2, 1]
    for bundle in reversed(bundles[1:]):
        assert run_manual_worker(bundle) == 0
    assert inspect_manual_operation(op).state == "running"
    assert not out.exists()
    if fail:
        (bundles[0] / "inputs/structures.xyz").write_text("damaged")
        assert run_manual_worker(bundles[0]) == 1
        with pytest.raises(ManualTaskError, match="failed"):
            wait_manual_operation(op)
        assert not out.exists()
    else:
        assert run_manual_worker(bundles[0]) == 0
        out.write_text("created after submission")
        with pytest.raises(ManualTaskError, match="already exists"):
            inspect_manual_operation(op)
        assert out.read_text() == "created after submission"
        out.unlink()
        assert wait_manual_operation(op).metrics == {"labeled_count": 5}
        assert labeled_input_structure_ids(read_structures(out)) == [
            structure_id(frame) for frame in read_structures(label_inputs["structures_source"])
        ]


@pytest.mark.parametrize(("width", "expected"), [(2, ["810_1", "810_2"]), (3, ["810"])])
def test_label_array_lost_receipt_and_cancel(label_inputs, monkeypatch, width, expected):
    label_inputs["target"] = ExecutionTarget(name="cpu", executor="slurm", tasks_per_job=width)
    op = label_inputs["workdir"]
    cancelled = []

    def lose_receipt(self, script):
        raise ExecutionError("lost receipt")

    def find_job(self, name, *, array_index=None):
        assert name == json.loads((op / "operation.json").read_text())["submission_tag"]
        assert array_index == (1 if width == 2 else None)
        return expected[0]

    monkeypatch.setattr(SlurmScheduler, "submit", lose_receipt)
    monkeypatch.setattr(SlurmScheduler, "find_job_by_name", find_job)
    monkeypatch.setattr(SlurmScheduler, "cancel_many", lambda self, ids: cancelled.extend(ids))
    with pytest.raises(ExecutionError, match="lost receipt"):
        run_manual_label(**label_inputs)
    with pytest.raises(ManualTaskError, match="already contains"):
        run_manual_label(**label_inputs)
    assert cancel_manual_operation(op).state == "cancelled"
    assert cancelled == expected
    assert not label_inputs["output_path"].exists()


@pytest.mark.parametrize("option", ["structures_per_job", "max_concurrent"])
def test_label_array_validates_before_submission(label_inputs, option):
    with pytest.raises(ManualTaskError, match="positive"):
        run_manual_label(**{**label_inputs, option: 0})
    source = label_inputs["structures_source"]
    frames = read_structures(source)
    write_extxyz(source, [*frames, frames[0]])
    with pytest.raises(ManualTaskError, match="duplicate physical structures"):
        run_manual_label(**label_inputs)
    assert not label_inputs["workdir"].exists()


def test_retry_preserves_successful_array_elements_and_output_order(label_inputs, monkeypatch):
    from NepTrain.manual.runner import retry_manual_operation
    from NepTrain.runtime.bundle import write_execution_state

    ids = iter(["101", "202"])
    monkeypatch.setattr(SlurmScheduler, "submit", lambda self, script: next(ids))
    def inspect(self, entries):
        result = {}
        for tid, job_id, bundle in entries:
            state = Path(bundle) / "execution.json"
            result[tid] = TaskStatus(json.loads(state.read_text())["state"].lower() if state.exists() else "running")
        return result
    monkeypatch.setattr(SlurmScheduler, "inspect_many", inspect)
    run_manual_label(**label_inputs)
    op, out = label_inputs["workdir"], label_inputs["output_path"]
    handles = json.loads((op / "operation.json").read_text())["handles"]
    bundles = [Path(h["local_bundle"]) for h in handles]
    for i in [0, 2]:
        assert run_manual_worker(bundles[i]) == 0
    write_execution_state(bundles[1], "FAILED", error="temporary failure")
    assert inspect_manual_operation(op).state == "failed"
    assert retry_manual_operation(op).state == "running"
    assert run_manual_worker(bundles[1]) == 0
    assert out.is_file()
    status = inspect_manual_operation(op)
    assert [j["job_id"] for j in status.jobs] == ["101_1", "202", "101_3"]
    assert labeled_input_structure_ids(read_structures(out)) == [
        structure_id(frame) for frame in read_structures(label_inputs["structures_source"])
    ]
    saved = out.read_bytes()
    out.unlink()
    inspect_manual_operation(op)
    assert out.read_bytes() == saved


def test_retry_when_scheduler_finishes_without_one_result(label_inputs, monkeypatch):
    from NepTrain.manual.runner import retry_manual_operation

    monkeypatch.setattr(SlurmScheduler, "submit", lambda self, script: "301")
    monkeypatch.setattr(SlurmScheduler, "inspect_many",
                        lambda self, entries: {tid: TaskStatus("completed") for tid, _, _ in entries})
    run_manual_label(**label_inputs)
    op = label_inputs["workdir"]
    data = json.loads((op / "operation.json").read_text())
    for h in data["handles"][1:]:
        assert run_manual_worker(h["local_bundle"]) == 0
    result = inspect_manual_operation(op)
    assert result.state == "failed"
    assert result.to_dict()["failed"] == 1
    assert retry_manual_operation(op).state == "running"
    retry = json.loads((op / "operation.json").read_text())
    assert retry["handle"]["task_id"] == data["handles"][0]["task_id"]
    assert [h["task_id"] for h in retry["retained"]] == [h["task_id"] for h in data["handles"][1:]]


def test_wait_prints_slurm_receipt_before_polling(label_inputs, monkeypatch, capsys):
    monkeypatch.setattr(SlurmScheduler, "submit", lambda self, script: "901")
    def wait(workdir, *, poll_interval):
        feedback = capsys.readouterr().err
        assert "Submitting 5 structures in 3 labeling batches" in feedback
        assert "Slurm job 901 (3 scheduler task(s))" in feedback
        assert f"neptrain task status {workdir}" in feedback
        assert json.loads((workdir / "operation.json").read_text())["state"] == "running"
        return "waiting"
    monkeypatch.setattr("NepTrain.manual.runner.wait_manual_operation", wait)
    assert run_manual_label(**label_inputs, wait=True) == "waiting"
