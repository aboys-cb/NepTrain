import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from NepTrain.cli.cli import run_status_command
from NepTrain.core import workflow
from NepTrain.core.iteration import GenerationController, GenerationPlan, StageOutcome
from NepTrain.core.workflow_workspace import WorkflowWorkspace
from test_workflow import _edit_runtime_project, _inputs


def _prepared(tmp_path):
    config, initial = _inputs(tmp_path)
    return workflow.prepare_workflow(config, initial, tmp_path / "workflow")


def _status_args(run, *, verify=False, json_output=True):
    return SimpleNamespace(project=run.output_dir, json=json_output, verify=verify, jobs=True)


@pytest.mark.parametrize("verify", [False, True])
def test_invalid_edit_keeps_accepted_settings_and_jobs_visible(tmp_path, capsys, verify):
    run = _prepared(tmp_path)
    ws = WorkflowWorkspace.locate(run.output_dir)
    ws.controller_file.write_text(json.dumps({
        "state": "stopped", "history": [], "current": {
            "stage": "train", "generation": 1, "handle": {"execution_id": "731"}, "observed_state": "RUNNING",
        },
    }))
    run.config_file.write_text("invalid: [\n")
    before = run.manifest.read_bytes()
    run_status_command(_status_args(run, verify=verify))
    report = json.loads(capsys.readouterr().out)
    assert report["state"] == "paused" and report["jobs"][0]["job_id"] == "731"
    assert "invalid YAML" in report["config_error"]
    assert report["sampling_routes"][0]["route_id"] == "default"
    assert report["integrity_check"] == ("sha256" if verify else "metadata")
    assert "project.yaml" in report["next_action"] and "resume" not in report["next_action"]
    assert run.manifest.read_bytes() == before
    with pytest.raises(workflow.WorkflowError, match="Invalid edited project"):
        workflow.workflow_status(run.output_dir)


def test_pending_policy_is_distinct_from_accepted_policy_and_visible_up_front(tmp_path, capsys):
    run = _prepared(tmp_path)
    _edit_runtime_project(run, {
        "workflow.convergence": {"acquisition_max_rmse": {"force_rmse": 0.1, "energy_rmse": 0.01}}
    })
    run_status_command(_status_args(run))
    result = json.loads(capsys.readouterr().out)
    assert result["convergence_configured"] is False
    assert not result["convergence_policy"] and result["config_error"] is None
    assert any(item["field"].endswith("force_rmse") for item in result["pending_config_changes"])
    run_status_command(_status_args(run, json_output=False))
    output = capsys.readouterr().out
    assert output.index("Next:") < output.index("Sampling progress")
    assert output.index("Pending configuration changes") < output.index("Sampling progress")
    assert str(run.config_file) in output
    assert "Stop the controller" not in output


def test_fast_status_skips_data_hashes_and_verify_detects_same_size_drift(tmp_path, capsys, monkeypatch):
    run = _prepared(tmp_path)
    ws = WorkflowWorkspace.locate(run.output_dir)
    path = ws.generation_dir(1) / "train" / "model.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"original")
    plan = GenerationPlan(**json.loads(run.plans[0].read_text()))
    manifest = json.loads(run.manifest.read_text())
    assert manifest["initial_training"]["size"] == run.initial_training.stat().st_size
    controller = GenerationController(ws.root, run.workflow_id, generation_protocol=manifest["generation_protocol"])
    chart = path.with_name("selection-pca.png")
    report = path.with_name("selection-pca-report.json")
    chart.write_bytes(b"plot")
    report.write_text(json.dumps({"status": "ready", "chart": chart.name, "coordinates": [[1, 2]]}))
    controller.commit_stage(plan, "train", StageOutcome({
        "model": path, "selection_pca": chart, "selection_pca_report": report,
    }, {}))
    ledger = json.loads(ws.ledger.read_text())
    model = ledger["generations"]["1"]["stages"]["train"]["artifacts"]["model"]
    assert model.pop("size") == path.stat().st_size
    ws.ledger.write_text(json.dumps(ledger))  # Historical ledgers only recorded path and hash.
    path.write_bytes(b"modified")
    real_hash = workflow.file_sha256
    read_json = workflow._read_json
    json_reads = []

    def track_json(file, *, role):
        json_reads.append(file)
        return read_json(file, role=role)

    monkeypatch.setattr(workflow, "_read_json", track_json)
    hashed = []
    def track(file):
        hashed.append(Path(file))
        return real_hash(file)

    monkeypatch.setattr(workflow, "file_sha256", track)
    run_status_command(_status_args(run))
    assert json.loads(capsys.readouterr().out)["state"] != "damaged"
    assert run.initial_training not in hashed and path not in hashed and report not in json_reads
    run_status_command(_status_args(run, verify=True))
    report = json.loads(capsys.readouterr().out)
    assert report["state"] == "damaged" and str(path) in report["reason"]
    assert path in hashed and run.initial_training in hashed
    path.unlink()
    run_status_command(_status_args(run))
    assert json.loads(capsys.readouterr().out)["state"] == "damaged"
