import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from NepTrain.core.controller import ControllerError, PersistentController, controller_running, stop_workflow
from NepTrain.core.iteration import IterationError, StageOutcome
from NepTrain.core.workflow import WorkflowError, prepare_workflow, resume_workflow, workflow_status
from test_controller import CancellableExecutor, ImmediateExecutor, _controller_inputs, slurm_workflow


@pytest.fixture
def prepared(tmp_path):
    config, initial = _controller_inputs(tmp_path)
    return prepare_workflow(config, initial, tmp_path / "run")


@pytest.mark.parametrize("scenario", ["intact", "older_ledger", "wrong_task", "damaged_artifact"])
def test_resume_after_scientific_commit(prepared, monkeypatch, scenario):
    launches = []

    def reopen():
        return PersistentController(
            prepared.output_dir, executor_factory=lambda target: ImmediateExecutor(target, launches)
        )

    controller = reopen()
    assert controller.tick().stage == "train"
    original = controller.generation_controller.commit_stage

    def interrupt_after_commit(*args, **kwargs):
        original(*args, **kwargs)
        raise SystemExit

    monkeypatch.setattr(controller.generation_controller, "commit_stage", interrupt_after_commit)
    with pytest.raises(SystemExit):
        controller.tick()
    ledger_path = controller.workspace.ledger
    if scenario == "older_ledger":
        ledger = json.loads(ledger_path.read_text())
        del ledger["generations"]["1"]["stages"]["train"]["task_ids_sha256"]
        ledger_path.write_text(json.dumps(ledger))
    if scenario == "wrong_task":
        controller.state["current"]["task_id"] = "unrelated-attempt"
        controller._save()
        with pytest.raises(ControllerError, match="different tasks"):
            reopen().tick()
        return
    if scenario == "damaged_artifact":
        train = json.loads(ledger_path.read_text())["generations"]["1"]["stages"]["train"]
        Path(train["artifacts"]["model"]["path"]).write_text("corrupt")
        with pytest.raises(IterationError, match="artifact drifted"):
            reopen().tick()
        return
    ledger_before = ledger_path.read_bytes()
    resumed = reopen()
    assert resumed.state["current"]["stage"] == "train"
    monkeypatch.setattr("NepTrain.core.workflow_iteration.WorkflowIterationAdapter.plan_explore_attempts",
                        lambda *_args: [])
    assert resumed.tick().stage == "explore"
    assert ledger_path.read_bytes() == ledger_before
    assert [r["stage"] for r in resumed.state["history"]] == ["train"]
    assert launches == [("train", "gpu")]


@pytest.mark.parametrize("interrupted_state", ["running", "failed", "stopped", "older_ledger"])
def test_resume_after_group_commit(tmp_path, monkeypatch, legacy_workflow_protocol, interrupted_state):
    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / "run")
    launches = []

    def reopen():
        return PersistentController(
            prep.output_dir, executor_factory=lambda target: ImmediateExecutor(target, launches)
        )

    controller = reopen()
    commit_stage = controller.generation_controller.commit_stage

    def interrupt_group(plan, stage, outcome, **kwargs):
        summary = commit_stage(plan, stage, outcome, **kwargs)
        if stage == "explore":
            raise SystemExit
        return summary

    monkeypatch.setattr(controller.generation_controller, "commit_stage", interrupt_group)
    with pytest.raises(SystemExit):
        for _ in range(12):
            controller.tick()
    reopened = reopen()
    assert reopened.state["current"]["kind"] == "task_group"
    if interrupted_state == "older_ledger":
        ledger = reopened._ledger()
        del ledger["generations"]["1"]["stages"]["explore"]["task_ids_sha256"]
        reopened.workspace.ledger.write_text(json.dumps(ledger))
        interrupted_state = "failed"
    reopened.state["state"] = interrupted_state
    reopened._save()
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_args, **_kwargs: 123)
    assert resume_workflow(prep.output_dir).controller_pid == 123
    reopened = reopen()
    md_count = launches.count(("explore", "md"))
    assert md_count > 0
    assert reopened.tick().stage == "select"
    assert launches.count(("explore", "md")) == md_count
    assert [r["stage"] for r in reopened.state["history"]] == ["train", "explore"]


def test_last_accepted_generation_without_convergence_is_exhausted(prepared):
    controller = PersistentController(prepared.output_dir)
    plan = controller.plans[0]
    for stage in ("train", "explore", "select", "label", "evaluate", "update"):
        _, context = controller.generation_controller.stage_context(plan, stage)
        artifacts = {}
        metrics = {}
        if stage == "train":
            for name in ("activated_model", "model_training_set"):
                path = context.work_dir / name
                path.write_text("fixture")
                artifacts[name] = path
        elif stage == "update":
            path = context.work_dir / "signals.json"
            path.write_text("{}")
            artifacts["signals"] = path
            metrics = {"accepted": True, "workflow_converged": False}
        controller.generation_controller.commit_stage(plan, stage, StageOutcome(artifacts, metrics))
    controller.state.update(state="idle", current=None)
    controller._save()
    with controller.workspace.controller_lock.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert workflow_status(prepared.output_dir).state == "running"
    status = workflow_status(prepared.output_dir)
    assert status.state == "budget_exhausted"
    assert status.completed_generations == 1
    assert "workflow extend" in status.next_action
    with pytest.raises(WorkflowError, match="exhausted"):
        resume_workflow(prepared.output_dir)


def test_stop_uses_accepted_target_if_project_is_invalid(prepared):
    controller = PersistentController(prepared.output_dir, executor_factory=lambda t: ImmediateExecutor(t, []))
    submitted = controller.tick()
    prepared.config_file.write_text("not: [valid yaml")
    cancellations = []
    result = stop_workflow(prepared.output_dir, executor_factory=lambda t: CancellableExecutor(t, cancellations))
    assert result["current_execution"]["action"] == "cancelled"
    assert cancellations == [("gpu", submitted.execution_id)]
    assert json.loads(controller.workspace.controller_file.read_text())["current"] is None


def test_stop_foreground_with_relative_project(prepared):
    cli = [sys.executable, "-m", "NepTrain.cli.cli", "workflow"]
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=source)
    env["PATH"] = os.defpath  # The test never launches an installed scientific backend.
    process = subprocess.Popen(
        [*cli, "run", ".", "--foreground", "--poll-interval", "30"],
        cwd=prepared.output_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        state_path = prepared.output_dir / ".neptrain/controller.json"
        deadline = time.monotonic() + 15
        while not state_path.is_file() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert controller_running(prepared.output_dir)
        result = subprocess.run([*cli, "stop", ".", "--keep-jobs"], cwd=prepared.output_dir,
                                env=env, capture_output=True, text=True, timeout=15)
        assert result.returncode == 0, result.stderr
        assert process.wait(10) == 0
        assert json.loads(state_path.read_text())["state"] == "stopped"
    finally:
        if process.poll() is None:
            process.terminate()
        process.communicate(timeout=10)


def test_idle_after_middle_stage_resumes_at_next_stage(prepared, monkeypatch):
    controller = PersistentController(prepared.output_dir)
    controller.generation_controller.commit_stage(controller.plans[0], "train", StageOutcome({}, {}))
    controller.state.update(state="idle", current=None)
    controller._save()
    status = workflow_status(prepared.output_dir)
    assert (status.state, status.stage) == ("paused", "explore")
    assert "workflow resume" in status.next_action
    monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_args, **_kwargs: 123)
    assert resume_workflow(prepared.output_dir).controller_pid == 123


@pytest.mark.parametrize("terminal", ["complete", "rejected", "stalled", "budget_exhausted"])
def test_legacy_terminal_state_after_commit_before_archival(tmp_path, monkeypatch, legacy_workflow_protocol, terminal):
    from test_controller import EvaluationStateExecutor

    config, initial = _controller_inputs(tmp_path)
    prep = prepare_workflow(config, initial, tmp_path / "run")
    metrics = {"accepted": terminal != "rejected", "workflow_converged": terminal == "complete",
               "workflow_stalled": terminal == "stalled"}
    launches = []
    controller = PersistentController(prep.output_dir, executor_factory=lambda t: EvaluationStateExecutor(t, launches, metrics))
    original_archive = controller._archive_completed

    def interrupt(current, accepted_metrics):
        if current["stage"] == "evaluate" and terminal == "rejected":
            raise SystemExit
        original_archive(current, accepted_metrics)
        if current["stage"] == "evaluate":
            raise SystemExit

    monkeypatch.setattr(controller, "_archive_completed", interrupt)
    with pytest.raises(SystemExit):
        for _ in range(24):
            controller.tick()
    assert workflow_status(prep.output_dir).state == terminal
    if terminal == "rejected":
        monkeypatch.setattr("NepTrain.core.controller.start_controller", lambda *_args, **_kwargs: 123)
        assert resume_workflow(prep.output_dir).action == "recover_rejected"
        stages = controller._ledger()["generations"]["1"]["stages"]
        assert "retrain" not in stages and "evaluate" not in stages
    else:
        reopened = PersistentController(prep.output_dir)
        assert reopened.tick().state == terminal


def _drop_accepted_config(prep):
    manifest = json.loads(prep.manifest.read_text())
    (prep.output_dir / manifest["config"].pop("snapshot")).unlink()
    prep.manifest.write_text(json.dumps(manifest))
    prep.config_file.write_text("invalid: [yaml")


@pytest.mark.parametrize("damage", [None, "descriptor", "handle"])
def test_legacy_stop_recovers_verified_target_only(tmp_path, damage):
    config, initial = _controller_inputs(tmp_path)
    config.write_text(config.read_text().replace("gpu: {executor: process}",
                      "gpu: {executor: process, host: old-login, work_root: /saved/work}"))
    prep = prepare_workflow(config, initial, tmp_path / "run")
    controller = PersistentController(prep.output_dir, executor_factory=lambda t: ImmediateExecutor(t, []))
    execution = controller.tick()
    current = controller.state["current"]
    _drop_accepted_config(prep)
    if damage == "descriptor":
        task = Path(current["bundle"]) / "task.json"
        descriptor = json.loads(task.read_text())
        descriptor["target"]["host"] = "different-login"
        task.write_text(json.dumps(descriptor))
    elif damage == "handle":
        current["handle"]["target"] = "unrelated"
        controller._save()
    else:
        # An unrelated missing input cannot change the saved cancellation target.
        (Path(current["bundle"]) / "input" / "initial").rename(Path(current["bundle"]) / "unavailable")
    destinations, cancellations = [], []

    def factory(target):
        destinations.append((target.host, target.work_root))
        return CancellableExecutor(target, cancellations)

    if damage:
        state_before = controller.workspace.controller_file.read_bytes()
        with pytest.raises(ControllerError, match=r"Restore its task.json.*SHA-256.*handles were retained"):
            stop_workflow(prep.output_dir, executor_factory=factory)
        assert not cancellations and not destinations
        assert controller.workspace.controller_file.read_bytes() == state_before
    else:
        result = stop_workflow(prep.output_dir, executor_factory=factory)
        assert result["current_execution"]["action"] == "cancelled"
        assert destinations == [("old-login", "/saved/work")]
        assert cancellations == [("gpu", execution.execution_id)]


def test_legacy_stop_reconciles_pending_array_without_project(slurm_workflow):
    from NepTrain.core.execution import ExecutionError
    from test_controller import _advance_to_label

    prep, scheduler, network, factory, open_controller = slurm_workflow
    network["lose_reply"] = True
    with pytest.raises(ExecutionError, match="no receipt"):
        _advance_to_label(open_controller())
    (scheduler / "queue").write_text("101_0|PENDING|\n101_1|PENDING|\n")
    _drop_accepted_config(prep)

    stop_workflow(prep.output_dir, executor_factory=factory)
    assert (scheduler / "cancelled").read_text().splitlines() == ["101_0", "101_1"]
    assert len((scheduler / "submissions").read_text().splitlines()) == 1


def test_legacy_stop_can_use_original_content_addressed_yaml(prepared):
    controller = PersistentController(prepared.output_dir, executor_factory=lambda t: ImmediateExecutor(t, []))
    handle = controller.tick()
    manifest = json.loads(prepared.manifest.read_text())
    manifest["config"].pop("snapshot")
    prepared.manifest.write_text(json.dumps(manifest))
    prepared.config_file.write_text("invalid: [yaml")
    (Path(controller.state["current"]["bundle"]) / "task.json").unlink()
    cancellations = []
    stop_workflow(prepared.output_dir, executor_factory=lambda t: CancellableExecutor(t, cancellations))
    assert cancellations == [("gpu", handle.execution_id)]
