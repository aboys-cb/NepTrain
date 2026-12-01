import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from NepTrain.core.controller import PersistentController
from NepTrain.core.execution import ExecutionHandle
from NepTrain.core.workflow import WorkflowError, prepare_workflow, restart_workflow, resume_workflow, start_workflow
from test_workflow import _edit_runtime_project, _inputs, _sampling_restart_fixture


def saved_files(workspace):
    return {p.relative_to(workspace.root): p.read_bytes() for p in workspace.root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("dry_run", [True, False])
def test_sampling_restart_validates_attachments_before_discarding_the_pool(tmp_path, monkeypatch, dry_run):
    prep, workspace = _sampling_restart_fixture(tmp_path)
    _edit_runtime_project(prep, {"training.supplement_path": "missing.xyz"})
    before = saved_files(workspace)
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_kw: pytest.fail("launched"))
    with pytest.raises(WorkflowError, match="supplement_path does not exist"):
        restart_workflow(workspace.root, from_stage="explore", task_scope="all", dry_run=dry_run)
    after = saved_files(workspace)
    if dry_run:
        assert after == before
    else:
        for path in (workspace.ledger, workspace.controller_file, workspace.manifest):
            assert after[path.relative_to(workspace.root)] == before[path.relative_to(workspace.root)]


@pytest.mark.parametrize("value", [0.1, float("nan"), float("inf")])
@pytest.mark.parametrize("action", [start_workflow, resume_workflow, restart_workflow])
def test_controller_action_rejects_invalid_interval_before_state_changes(tmp_path, value, action):
    prep, workspace = _sampling_restart_fixture(tmp_path)
    before = saved_files(workspace)
    options = {"from_stage": "explore", "task_scope": "all"} if action == restart_workflow else {}
    with pytest.raises(WorkflowError, match="poll_interval"):
        action(prep.output_dir, poll_interval=value, **options)
    assert saved_files(workspace) == before


def test_concurrent_resume_is_refused_before_it_can_replace_the_live_handle(tmp_path, monkeypatch):
    project, initial = _inputs(tmp_path)
    prep = prepare_workflow(project, initial, tmp_path / "workflow")
    controller = PersistentController(prep.output_dir)
    workspace = controller.workspace
    controller.state["state"] = "stopped"
    controller._save()
    captured, allow_save = Event(), Event()
    launched, release = Event(), Event()
    reconcile = PersistentController.resume_stopped

    def pause_after_read(worker):
        if not captured.is_set():
            captured.set()
            assert allow_save.wait(5)
        reconcile(worker)

    monkeypatch.setattr(PersistentController, "resume_stopped", pause_after_read)

    class Executor:
        def launch(self, task):
            return ExecutionHandle(task.task_id, task.target, "slurm", "live-1", str(task.bundle))

    def start(root, **_kwargs):
        with workspace.controller_lock.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker = PersistentController(root, executor_factory=lambda _: Executor())
            assert worker.tick().state == "running"
            launched.set()
            assert release.wait(5)
            return 123

    monkeypatch.setattr("NepTrain.core.controller.start_controller", start)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(resume_workflow, workspace.root)
        try:
            assert captured.wait(5)
            stopped = workspace.controller_file.read_bytes()
            with pytest.raises(WorkflowError, match="already running|in progress"):
                resume_workflow(workspace.root)
            assert workspace.controller_file.read_bytes() == stopped
            allow_save.set()
            assert launched.wait(5)
            before = workspace.controller_file.read_bytes()
            with pytest.raises(WorkflowError, match="already running|in progress"):
                resume_workflow(workspace.root)
            assert workspace.controller_file.read_bytes() == before
            assert json.loads(before)["current"]["handle"]["execution_id"] == "live-1"
        finally:
            allow_save.set()
            release.set()
        assert first.result().controller_pid == 123


def test_failed_collection_leaves_the_pending_revision_and_label_attempt_intact(tmp_path, monkeypatch):
    from NepTrain.core.execution import ExecutionError, SlurmExecutor

    prep, workspace = _sampling_restart_fixture(tmp_path)
    accepted = json.loads(prep.manifest.read_bytes())["config"]["snapshot"]
    prep.config_file.write_bytes((workspace.root / accepted).read_bytes())
    _edit_runtime_project(prep, {"execution.targets.label.qos": "repaired-qos"})
    task = {
        "task_id": "pending-label", "target": "label", "bundle": str(workspace.tasks_dir / "pending-label"),
        "observed_state": "completed",
        "handle": {"task_id": "pending-label", "target": "label", "executor": "slurm",
                   "execution_id": "mock-1", "local_bundle": str(workspace.tasks_dir / "pending-label")},
    }
    state = json.loads(workspace.controller_file.read_bytes())
    state.update(state="stalled", current={"kind": "task_group", "generation": 1, "stage": "label",
                                           "resource": "labeling", "attempt": 1, "tasks": [task]})
    workspace.controller_file.write_text(json.dumps(state))
    before = {p: p.read_bytes() for p in (workspace.manifest, workspace.ledger, workspace.controller_file)}

    def unavailable(_self, _handle):
        raise ExecutionError("transport temporarily unavailable")

    monkeypatch.setattr(SlurmExecutor, "collect", unavailable)
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_kw: pytest.fail("launched"))
    preview = restart_workflow(workspace.root, from_stage="label", dry_run=True)
    assert (preview.collectable_tasks, preview.retried_tasks) == (1, 0)
    with pytest.raises(WorkflowError, match="transport temporarily unavailable"):
        restart_workflow(workspace.root, from_stage="label")
    assert {p: p.read_bytes() for p in before} == before


def test_restart_restores_active_stage_records_if_revision_publication_fails(tmp_path, monkeypatch):
    from NepTrain.core import workflow_config

    _prep, workspace = _sampling_restart_fixture(tmp_path)
    paths = (workspace.manifest, workspace.ledger, workspace.controller_file)
    before = {path: path.read_bytes() for path in paths}
    save = workflow_config.atomic_write_json

    def interrupted(path, value):
        if path == workspace.manifest:
            record = json.loads(workspace.ledger.read_bytes())["generations"]["1"]
            assert "explore" not in record["stages"]
            raise OSError("failed to commit new manifest")
        return save(path, value)

    monkeypatch.setattr(workflow_config, "atomic_write_json", interrupted)
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_kw: pytest.fail("launched"))
    with pytest.raises(OSError, match="failed to commit new manifest"):
        restart_workflow(workspace.root, from_stage="explore", task_scope="all")
    assert {path: path.read_bytes() for path in paths} == before


@pytest.mark.parametrize("changed_input", ["project", "launch_script"])
def test_restart_rejects_input_changed_after_reopening_stages(tmp_path, monkeypatch, changed_input):
    prep, workspace = _sampling_restart_fixture(tmp_path)
    metadata = (workspace.manifest, workspace.ledger, workspace.controller_file)
    before = {path: path.read_bytes() for path in metadata}
    if changed_input == "project":
        editable = prep.config_file
    else:
        manifest = json.loads(before[workspace.manifest])
        script = next(record for record in manifest["dependencies"] if record["role"] == "execution_setup_label")
        editable = workspace.root / script["path"]
    edited = editable.read_bytes() + b"\n# concurrent change\n"
    apply = PersistentController._apply_restart

    def edit_during_restart(controller, plan, current):
        result = apply(controller, plan, current)
        editable.write_bytes(edited)
        return result

    monkeypatch.setattr(PersistentController, "_apply_restart", edit_during_restart)
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_kw: pytest.fail("launched"))
    with pytest.raises(WorkflowError, match="changed during configuration review"):
        restart_workflow(workspace.root, from_stage="explore", task_scope="all")
    assert {path: path.read_bytes() for path in metadata} == before
    assert editable.read_bytes() == edited
    assert not workspace.restart_checkpoint.exists()


def interrupted_restart(workspace, interrupt_at):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = """
import os, sys
from pathlib import Path
from unittest.mock import patch
from NepTrain.core import workflow_config
from NepTrain.core.workflow import restart_workflow
root, phase = Path(sys.argv[1]), sys.argv[2]
write = workflow_config.atomic_write_json
def interrupt_write(path, value):
    result = write(path, value)
    if phase == 'manifest' and path == root / '.neptrain/manifest.json':
        os._exit(73)
    return result
def start(*args, **kwargs):
    assert phase == 'launch'
    assert not (root / '.neptrain/.restart-pending').exists()
    os._exit(73)
with patch.object(workflow_config, 'atomic_write_json', interrupt_write), patch('NepTrain.core.controller.start_controller', start):
    restart_workflow(root, from_stage='explore', task_scope='all')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(workspace.root), interrupt_at],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 73, result.stderr


@pytest.mark.parametrize("action", [start_workflow, resume_workflow, restart_workflow])
def test_abrupt_exit_recovers_the_previous_revision_before_reading_live_state(tmp_path, monkeypatch, capsys, action):
    from types import SimpleNamespace

    from NepTrain.cli.cli import run_status_command
    from NepTrain.core.controller import ControllerError, run_controller

    _prep, workspace = _sampling_restart_fixture(tmp_path)
    paths = (workspace.manifest, workspace.ledger, workspace.controller_file)
    before = {path: path.read_bytes() for path in paths}
    interrupted_restart(workspace, "manifest")
    assert workspace.restart_checkpoint.is_dir()
    # Recovery and status must even work when the interrupted live manifest cannot be loaded.
    workspace.manifest.write_text("{broken")
    broken = {path: path.read_bytes() for path in paths}
    run_status_command(SimpleNamespace(project=str(workspace.root), json=True, verify=True))
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "restart_interrupted" and result["integrity_check"] == "restart_checkpoint"
    assert result["next_action"].endswith(f"{workspace.root} --generation 1 --from explore --tasks all")
    with pytest.raises(WorkflowError, match="interrupted restart"):
        restart_workflow(workspace.root, from_stage="explore", task_scope="all", dry_run=True)
    with pytest.raises(ControllerError, match="interrupted restart"):
        run_controller(workspace.root, poll_interval=0.2)
    assert {path: path.read_bytes() for path in paths} == broken
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_kw: pytest.fail("launched"))
    options = {"from_stage": "label"} if action == restart_workflow else {}
    with pytest.raises(WorkflowError, match="cannot be applied"):
        action(workspace.root, **options)
    assert not workspace.restart_checkpoint.exists()
    assert {path: path.read_bytes() for path in paths} == before


def test_abrupt_exit_after_commit_leaves_the_new_revision_authoritative(tmp_path):
    _prep, workspace = _sampling_restart_fixture(tmp_path)
    interrupted_restart(workspace, "launch")
    assert not workspace.restart_checkpoint.exists()
    committed = {path: path.read_bytes() for path in (workspace.manifest, workspace.ledger, workspace.controller_file)}
    assert json.loads(committed[workspace.manifest])["config_updates"]
    stages = json.loads(committed[workspace.ledger])["generations"]["1"]["stages"]
    assert set(stages) == {"train", "evaluate"}
    with pytest.raises(WorkflowError, match="only starts a prepared workflow"):
        start_workflow(workspace.root)
    assert {path: path.read_bytes() for path in committed} == committed


def test_recovery_can_itself_be_retried_without_losing_original_files(tmp_path, monkeypatch):
    from NepTrain.core import workflow_transaction

    _prep, workspace = _sampling_restart_fixture(tmp_path)
    paths = (workspace.manifest, workspace.ledger, workspace.controller_file)
    before = {path: path.read_bytes() for path in paths}
    interrupted_restart(workspace, "manifest")
    copy = workflow_transaction._copy_restart_metadata

    def fail_after_manifest(source, target):
        if source.name == workspace.ledger.name and target.name == "restore.tmp":
            raise OSError("interrupted metadata restore")
        copy(source, target)

    with monkeypatch.context() as patcher:
        patcher.setattr(workflow_transaction, "_copy_restart_metadata", fail_after_manifest)
        with pytest.raises(OSError, match="interrupted metadata restore"):
            resume_workflow(workspace.root)
    assert workspace.restart_checkpoint.is_dir()
    assert workspace.manifest.read_bytes() == before[workspace.manifest]
    assert workspace.ledger.read_bytes() != before[workspace.ledger]
    with pytest.raises(WorkflowError, match="cannot be applied"):
        resume_workflow(workspace.root)
    assert {path: path.read_bytes() for path in paths} == before
    assert not workspace.restart_checkpoint.exists()


def test_run_from_original_yaml_recovers_before_it_compares_the_existing_manifest(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from NepTrain.cli.cli import run_project_command

    _prep, workspace = _sampling_restart_fixture(tmp_path)
    original = workspace.manifest.read_bytes()
    interrupted_restart(workspace, "manifest")
    workspace.manifest.write_text("{broken")
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_kw: pytest.fail("launched"))
    args = SimpleNamespace(project=str(tmp_path / "job.yaml"), output=str(workspace.root),
                           initial_training=str(tmp_path / "initial.xyz"), workflow_id=None,
                           prepare_only=False, foreground=False, poll_interval=None)
    with pytest.raises(WorkflowError, match="cannot be applied"):
        run_project_command(args)
    assert workspace.manifest.read_bytes() == original
    assert not workspace.restart_checkpoint.exists()


def test_run_from_original_yaml_accepts_pending_launcher_edit_on_prepared_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from NepTrain.cli.cli import run_project_command

    project, initial = _inputs(tmp_path)
    prep = prepare_workflow(project, initial, tmp_path / "workflow")
    _edit_runtime_project(prep, {"execution.targets.label.qos": "fixed-qos"})
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_a, **_kw: 123)
    args = SimpleNamespace(project=str(project), output=str(prep.output_dir), initial_training=str(initial),
                           workflow_id=None, prepare_only=False, foreground=False, poll_interval=None)
    assert run_project_command(args) == 0
    revisions = json.loads(prep.manifest.read_bytes())["config_updates"]
    assert revisions[-1]["changes"][0]["field"] == "execution.targets.label.qos"
