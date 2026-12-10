"""Standalone Slurm MD must reproduce the serial structure × temperature sweep."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ase.build import bulk

from NepTrain.cli.cli import main
from NepTrain.config.schema import ExecutionTarget
from NepTrain.manual.runner import ManualTaskError, run_manual_md, run_manual_worker, wait_manual_operation
from NepTrain.runtime.protocol import TaskStatus
from NepTrain.runtime.slurm import SlurmScheduler
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz


@pytest.mark.parametrize("fail", [False, True])
def test_md_array_matches_serial_and_publishes_only_complete_output(tmp_path, monkeypatch, fail):
    frames = [bulk("Al", "fcc", a=a) for a in (4, 5)]
    source = write_extxyz(tmp_path / "structures.xyz", frames)
    model = tmp_path / "model.txt"
    model.write_text("model")
    template = tmp_path / "md.in"
    template.write_text("run {{ steps }}")
    temps = [300, 600, 300]
    op = tmp_path / "parallel"
    out = tmp_path / "trajectory.xyz"
    serial = tmp_path / "serial.xyz"

    def simulate(*, atoms, temperature, seed, output_file, steps, model_file, template_path, **kwargs):
        assert steps == 120 and model_file.read_text() == "model"
        assert template_path.read_text() == "run {{ steps }}"
        trajectory = []
        for step in (60, 120):
            frame = atoms.copy()
            frame.info.update(temperature=temperature, seed=seed, step=step)
            trajectory.append(frame)
        write_extxyz(output_file, trajectory)
        failed = fail and seed == 20260724
        return SimpleNamespace(trajectory=output_file, completed=not failed, failure_reason="MD failed")

    monkeypatch.setattr("NepTrain.manual.runner.dispatch_md", simulate)
    reference = run_manual_md(source, model_file=model, output_path=serial, temperatures=temps,
                              template_path=template, steps=120)
    target = ExecutionTarget(name="md", executor="slurm", tasks_per_job=2)
    monkeypatch.setattr("NepTrain.cli.cli._resolve_target", lambda *args: target)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    scripts = []

    def submit(self, path):
        scripts.append(Path(path).read_text())
        return "302"

    def inspect(self, entries):
        return {
            task_id: TaskStatus(json.loads((Path(bundle) / "execution.json").read_text())["state"].lower())
            for task_id, _, bundle in entries
        }

    monkeypatch.setattr(SlurmScheduler, "submit", submit)
    monkeypatch.setattr(SlurmScheduler, "inspect_many", inspect)
    assert main(["md", str(source), "--model", str(model), "--template", str(template),
                 "--temperature", *map(str, temps), "--steps", "120",
                 *(["--max-concurrent", "2"] if fail else []),
                 "--workdir", str(op), "-o", str(out)]) == 0
    expected = "#SBATCH --array=1-3%2" if fail else "#SBATCH --array=1-3"
    assert len(scripts) == 1 and expected in scripts[0].splitlines()
    handles = json.loads((op / "operation.json").read_text())["handles"]
    assert [h["job_id"] for h in handles] == ["302_1"] * 2 + ["302_2"] * 2 + ["302_3"] * 2
    for h in reversed(handles):
        run_manual_worker(h["local_bundle"])
    if fail:
        with pytest.raises(ManualTaskError, match="failed"):
            wait_manual_operation(op)
        assert not out.exists()
    else:
        assert wait_manual_operation(op).metrics == reference.metrics
        assert out.read_bytes() == serial.read_bytes()
        assert len(read_structures(out)) == 12
