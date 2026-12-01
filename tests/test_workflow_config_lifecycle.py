import fcntl
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from NepTrain.core.config import load_config, save_config
from NepTrain.core.controller import ControllerError, PersistentController
from NepTrain.core.generation_policy import ACTIVE_LEARNING_ACQUISITION_STAGES
from NepTrain.core.iteration import StageOutcome
from NepTrain.core.workflow import WorkflowError, extend_workflow, prepare_workflow, resume_workflow, workflow_status
from NepTrain.core.workflow_config import accept_config_changes
from NepTrain.core.workflow_workspace import WorkflowWorkspace
from test_workflow import _edit_runtime_project, _inputs


POLICY = {
    "acquisition_max_rmse": {"energy_rmse": 0.1, "force_rmse": 0.2},
    "production_min_coverage": 0.5,
    "production_min_successful_replicas": 1,
}


@pytest.mark.parametrize("kind", ["config", "setup"])
def test_interrupted_snapshot_can_retry_without_publishing_partial_content(tmp_path, monkeypatch, kind):
    from NepTrain.core.workflow_config import WorkflowConfigError, snapshot_config, snapshot_setup_records

    data = b"private launch configuration\n"
    source = tmp_path / ("project.yaml" if kind == "config" else "setup.sh")
    source.write_bytes(data)
    record = {"path": str(source), "sha256": hashlib.sha256(data).hexdigest(), "role": "execution_setup_label"}

    def snapshot(preview=False):
        if kind == "config":
            return snapshot_config(record, preview=preview)
        return snapshot_setup_records(tmp_path, [record], preview=preview)[0]

    destination = tmp_path / snapshot(preview=True)["snapshot"]
    write = Path.write_bytes

    def interrupt(path, content):
        write(path, content[:3])
        raise OSError("interrupted snapshot")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(Path, "write_bytes", interrupt)
        with pytest.raises(OSError, match="interrupted snapshot"):
            snapshot()
    assert not destination.exists()
    snapshot()
    assert destination.read_bytes() == data
    assert destination.stat().st_mode & 0o777 == 0o600
    destination.write_bytes(b"corrupt")
    with pytest.raises(WorkflowConfigError, match="damaged"):
        snapshot()


def prepared(tmp_path, *, convergence=False):
    project, initial = _inputs(tmp_path)
    config, _ = load_config(project)
    config["workflow"]["max_model_generations"] = 1
    if convergence:
        config["workflow"]["convergence"] = POLICY
    save_config(config, project)
    return prepare_workflow(project, initial, tmp_path / "workflow")


def finalize_decision(prep):
    workspace = WorkflowWorkspace.locate(prep.output_dir)
    record = {
        "kind": "acquisition", "stage_sequence": list(ACTIVE_LEARNING_ACQUISITION_STAGES),
        "complete": True, "accepted": True,
        "stages": {"update": {"metrics": {"generation_disposition": "finalize"}}},
    }
    workspace.ledger.write_text(json.dumps({"workflow_id": prep.workflow_id, "generations": {"1": record}}))
    workspace.controller_file.write_text(json.dumps({
        "state": "stopped", "workflow_id": prep.workflow_id, "history": [], "current": None,
    }))


def test_enabling_convergence_reserves_final_training_at_last_sampling_generation(tmp_path):
    prep = prepared(tmp_path)
    original = prep.plans[0].read_bytes()
    _edit_runtime_project(prep, {"workflow.convergence": POLICY})
    accept_config_changes(prep.output_dir)
    controller = PersistentController(prep.output_dir)
    assert len(controller.plans) == 2
    assert controller.manifest["sampling_generation_budget"] == 1
    assert prep.plans[0].read_bytes() == original
    finalize_decision(prep)
    with patch.object(controller.generation_controller, "stage_context", return_value=("train", None)):
        plan, stage, _ = controller._next()
    assert (plan.generation, stage) == (2, "train")


@pytest.mark.parametrize("field,value", [
    ("workflow.convergence.acquisition_max_rmse.force_rmse", 0.1),
    ("workflow.convergence.consecutive_generations", 2),
    ("workflow.convergence.production_min_coverage", 0.9),
    ("workflow.convergence.production_min_successful_replicas", 2),
    ("workflow.convergence.production_min_successful_replicas", None),
    ("workflow.convergence", {}),
])
def test_committed_finalization_refuses_incompatible_policy(tmp_path, field, value):
    prep = prepared(tmp_path, convergence=True)
    finalize_decision(prep)
    original_manifest = prep.manifest.read_bytes()
    _edit_runtime_project(prep, {field: value})
    with pytest.raises(WorkflowError, match="Final training has already been selected"):
        accept_config_changes(prep.output_dir)
    assert prep.manifest.read_bytes() == original_manifest


def test_committed_finalization_accepts_looser_threshold(tmp_path):
    prep = prepared(tmp_path, convergence=True)
    finalize_decision(prep)
    _edit_runtime_project(prep, {"workflow.convergence.acquisition_max_rmse.force_rmse": 0.4})
    assert accept_config_changes(prep.output_dir)
    assert json.loads(prep.manifest.read_bytes()).get("convergence_evidence_revision", 0) == 0


def test_extend_validates_and_hashes_pending_training_inputs(tmp_path):
    prep = prepared(tmp_path)
    _edit_runtime_project(prep, {"training.supplement_path": "extra.xyz"})
    before = prep.manifest.read_bytes()
    with pytest.raises(WorkflowError, match="supplement_path does not exist"):
        extend_workflow(prep, 4)
    assert prep.manifest.read_bytes() == before
    assert load_config(prep.config_file)[0]["workflow"]["max_model_generations"] == 1
    supplement = prep.output_dir / "extra.xyz"
    supplement.write_bytes(prep.initial_training.read_bytes())
    extend_workflow(prep, 4)
    manifest = json.loads(prep.manifest.read_bytes())
    inputs = [r for r in manifest["dependencies"] if r["role"] == "training_supplement"]
    assert [r["sha256"] for r in inputs] == [hashlib.sha256(supplement.read_bytes()).hexdigest()]
    assert len(manifest["config_updates"]) == 1
    assert not workflow_status(prep.output_dir).pending_config_changes
    supplement.write_bytes(b"changed")
    with pytest.raises(WorkflowError, match="artifact drifted"):
        workflow_status(prep.output_dir)


def test_extend_refuses_active_controller_without_pending_edits(tmp_path):
    prep = prepared(tmp_path)
    workspace = WorkflowWorkspace.locate(prep.output_dir)
    before = prep.manifest.read_bytes()
    with workspace.controller_lock.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(WorkflowError, match="running or busy"):
            extend_workflow(prep, 3)
    assert prep.manifest.read_bytes() == before


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("failed_write", ["plan", "manifest"])
def test_extension_retries_if_interrupted_before_committing_manifest(tmp_path, monkeypatch, legacy, failed_write):
    from NepTrain.core import workflow_config
    prep = prepared(tmp_path)
    if legacy:
        manifest = json.loads(prep.manifest.read_bytes())
        snapshot = manifest["config"].pop("snapshot")
        (prep.output_dir / snapshot).unlink()
        prep.manifest.write_text(json.dumps(manifest))
    original = workflow_config.atomic_write_json
    old_manifest = prep.manifest.read_bytes()
    old_project = prep.config_file.read_bytes()
    failed_path = prep.manifest if failed_write == "manifest" else prep.plans[-1].with_name("generation-4.json")

    def interrupt_write(path, value):
        if path == failed_path:
            raise OSError("interrupted before manifest commit")
        return original(path, value)

    with monkeypatch.context() as patched:
        patched.setattr(workflow_config, "atomic_write_json", interrupt_write)
        with pytest.raises(OSError, match="interrupted"):
            extend_workflow(prep, 4)
    assert prep.manifest.read_bytes() == old_manifest
    if failed_write == "plan":
        assert prep.config_file.read_bytes() == old_project
    result = extend_workflow(prep, 4)
    assert len(result.plans) == 4
    manifest = json.loads(prep.manifest.read_bytes())
    assert len(manifest["extensions"]) == len(manifest["config_updates"]) == 1
    assert workflow_status(prep.output_dir).state == "prepared"


def test_extension_does_not_adopt_concurrent_project_edits(tmp_path, monkeypatch):
    from pathlib import Path
    prep = prepared(tmp_path)
    before = prep.manifest.read_bytes()
    replace = Path.replace

    def edit_after_replace(path, destination):
        result = replace(path, destination)
        if destination == prep.config_file:
            _edit_runtime_project(prep, {"workflow.seed": 999})
        return result

    monkeypatch.setattr(Path, "replace", edit_after_replace)
    with pytest.raises(WorkflowError, match="Project changed"):
        extend_workflow(prep, 4)
    assert prep.manifest.read_bytes() == before
    assert load_config(prep.config_file)[0]["workflow"]["seed"] == 999
    with pytest.raises(WorkflowError, match="workflow.seed"):
        extend_workflow(prep, 4)


class DecisionAdapter:
    def __init__(self, disposition):
        self.disposition = disposition

    def run_stage(self, stage, context):
        artifact = context.work_dir / "evidence"
        artifact.write_text(stage)
        if stage == "train":
            dataset = "training_set" if context.generation_kind == "finalization" else "model_training_set"
            return StageOutcome({dataset: artifact, "activated_model": artifact}, {})
        if stage == "update":
            return StageOutcome({"signals": artifact}, {
                "accepted": True, "generation_disposition": self.disposition, "acquisition_policy_revision": 0,
            })
        if stage == "explore" and context.generation_kind == "finalization":
            return StageOutcome({"signals": artifact}, {"accepted": True, "workflow_converged": True})
        return StageOutcome({}, {})


@pytest.mark.parametrize("finished", [False, True])
def test_historical_finalization_rejects_previously_adopted_incompatible_policy(tmp_path, finished):
    prep = prepared(tmp_path, convergence=True)
    controller = PersistentController(prep.output_dir)

    # Reconstruct the on-disk state of an old controller whose accepted policy
    # was revised after it made its finalization decision at revision zero.
    _edit_runtime_project(prep, {"workflow.convergence.consecutive_generations": 2})
    accept_config_changes(prep.output_dir)
    controller.generation_controller.run_generation(controller.plans[0], DecisionAdapter("finalize"))
    if finished:
        controller.generation_controller.run_generation(controller.plans[1], DecisionAdapter("finalize"))
    with pytest.raises(WorkflowError, match="requires|need new acquisition evidence"):
        workflow_status(prep.output_dir)
    with pytest.raises(ControllerError, match="under convergence policy revision 0"):
        PersistentController(prep.output_dir)


def test_retightening_within_the_certified_threshold_remains_valid(tmp_path):
    prep = prepared(tmp_path, convergence=True)
    finalize_decision(prep)
    workspace = WorkflowWorkspace.locate(prep.output_dir)
    ledger = json.loads(workspace.ledger.read_bytes())
    ledger["generations"]["1"]["stages"]["update"]["metrics"]["acquisition_policy_revision"] = 0
    workspace.ledger.write_text(json.dumps(ledger))
    _edit_runtime_project(prep, {"workflow.convergence.acquisition_max_rmse.force_rmse": 0.4})
    accept_config_changes(prep.output_dir)
    _edit_runtime_project(prep, {"workflow.convergence.acquisition_max_rmse.force_rmse": 0.3})
    assert accept_config_changes(prep.output_dir)
    assert PersistentController(prep.output_dir).config["workflow"]["convergence"]["acquisition_max_rmse"]["force_rmse"] == 0.3

def test_exhausted_run_accepts_new_convergence_policy_with_extension(tmp_path):
    prep = prepared(tmp_path)
    controller = PersistentController(prep.output_dir)
    controller.generation_controller.run_generation(controller.plans[0], DecisionAdapter("continue"))
    assert controller._next() is None
    assert controller.state["state"] == "budget_exhausted"
    _edit_runtime_project(prep, {"workflow.convergence": POLICY})
    result = extend_workflow(prep, 2)
    assert len(result.plans) == 3
    assert PersistentController(result.output_dir).state["state"] == "idle"


def test_resume_repairs_missing_final_reserve_without_increasing_sampling_budget(tmp_path, monkeypatch):
    prep = prepared(tmp_path, convergence=True)
    manifest = json.loads(prep.manifest.read_bytes())
    manifest["plans"].pop()
    prep.plans[-1].unlink()
    prep.manifest.write_text(json.dumps(manifest))
    controller = PersistentController(prep.output_dir)
    controller.generation_controller.run_generation(controller.plans[0], DecisionAdapter("finalize"))
    assert controller._next() is None
    assert controller.state["state"] == "budget_exhausted"
    assert workflow_status(prep.output_dir).state == "paused"
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_k: 123)
    assert resume_workflow(prep.output_dir).action == "resume"
    recovered = PersistentController(prep.output_dir)
    assert len(recovered.plans) == 2
    assert recovered.manifest["sampling_generation_budget"] == 1
    assert recovered._next()[2].generation_kind == "finalization"
