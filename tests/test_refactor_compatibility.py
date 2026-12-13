"""User entry points covered by the pre-refactor compatibility contract."""

import json
from types import SimpleNamespace

import pytest
from ase.build import bulk

from NepTrain.cli import cli
from NepTrain.config.loader import (
    load_project_config,
    load_yaml_mapping,
    save_project_config,
)
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow import lifecycle
from NepTrain.workflow.controller import WorkflowController
from NepTrain.workflow.scenario import (
    plan_generation_attempts,
    all_active_scenarios_production_ready,
)
from NepTrain.workflow.stages import StageContext
from NepTrain.workflow.stages.label import run_label_stage
from NepTrain.workflow.stages.runtime_adapters import ToyRuntime
from NepTrain.workflow.state import StageName, CommittedStage
from NepTrain.workflow.workspace import WorkflowWorkspace
from test_v5_round5_review_fixes import _make_minimal_project


def test_manual_inherits_science_and_explicit_zero_false_wins(tmp_path, monkeypatch):
    project = _make_minimal_project(tmp_path / "p")
    raw = load_yaml_mapping(project)
    raw["training"].update(
        backend="gpumd", test_path="al.xyz", torch_backend="auto", use_compile=True, seed=73
    )
    raw["md"].update(backend="gpumd", spin=True, inference_backend="cpu")
    raw["sampling"]["routes"][0]["conditions"]["pressure_gpa"] = 1.25
    raw["execution"].update(
        targets={"local": {"executor": "process"}, "md": {"executor": "slurm"}},
        sampling_route_targets={"r1": "md"},
    )
    save_project_config(raw, project)
    captured = {}

    def record(source, **kw):
        captured.update(kw)
        return SimpleNamespace(state="completed", to_dict=lambda: {})

    monkeypatch.setattr(cli, "run_manual_md", record)
    monkeypatch.setattr(cli, "run_manual_train", record)
    assert (
        cli.main(
            ["md", "s.xyz", "--project", str(project), "--maturity", "long_stable"]
        )
        == 0
    )
    assert (
        captured["backend"],
        captured["steps"],
        captured["spin"],
        captured["pressure_gpa"],
    ) == ("gpumd", 12, True, 1.25)
    assert captured["target"].name == "md" and captured["template_path"] == str(
        project.parent / "md.in"
    )
    assert (
        cli.main(
            [
                "md",
                "s.xyz",
                "--project",
                str(project),
                "--target",
                "local",
                "--pressure",
                "0",
                "--no-spin",
                "--steps",
                "2",
                "--seed",
                "0",
            ]
        )
        == 0
    )
    assert (
        captured["target"].name,
        captured["pressure_gpa"],
        captured["spin"],
        captured["seed"],
    ) == ("local", 0, False, 0)
    assert cli.main(["md", "s.xyz", "--backend", "lammps", "--pressure", "10000"]) == 0
    assert captured["pressure_gpa"] == 1
    assert cli.main(["train", "train.xyz", "--project", str(project)]) == 0
    assert captured["config_file"] == str(project.parent / "nep.in")
    assert captured["seed"] == 73
    assert captured["test_file"] == str(project.parent / "al.xyz")
    assert (captured["backend"], captured["device"], captured["use_compile"]) == (
        "gpumd",
        "cpu",
        True,
    )
    assert (
        cli.main(["train", "train.xyz", "--project", str(project), "--no-compile"]) == 0
    )
    assert not captured["use_compile"]


@pytest.mark.parametrize("tasks,expected", [("failed", [2]), ("all", [1, 2, 3])])
def test_restart_archives_and_retries_requested_local_batches(
    tmp_path, monkeypatch, tasks, expected
):
    p = _make_minimal_project(tmp_path / "p")
    wsdir = tmp_path / "wf"
    lifecycle.prepare_workflow(p, wsdir)
    ws = WorkflowWorkspace.locate(wsdir)
    cfg = load_project_config(ws.project_file)
    runtime = ToyRuntime()
    selected = write_extxyz(
        ws.stage_dir(1, "select") / "selected.xyz", [bulk("Al", a=a) for a in (4, 5, 6)]
    )
    ctx = StageContext(
        ws, cfg, runtime, 1, "acquisition", 1, {}, {}, {"selected": selected}
    )
    calls = []
    inject_failure = True

    def label(*, config, structures_file, output_file, work_dir):
        batch = int(work_dir.name.split("_")[1])
        calls.append(batch)
        if batch == 2 and inject_failure:
            raise ValueError("one failed DFT job")
        frames = read_structures(structures_file)
        return write_extxyz(output_file, frames), len(frames)

    monkeypatch.setattr(runtime, "label_batch", label)
    previous = run_label_stage(ctx)
    assert previous.metrics["failed_batches"] == 1
    ledger = ws.state_store.load_ledger()
    rec = ledger.ensure_generation(1)
    for st in rec.stage_sequence[:3]:
        rec.stages[st.value] = CommittedStage(st.value)
    WorkflowController(ws, runtime=runtime)._commit_stage(
        ledger, rec, StageName.LABEL, previous
    )
    newer = ws.generation_dir(2)
    newer.mkdir()
    (newer / "proof.txt").write_text("generation two")
    ledger.ensure_generation(2)
    ws.state_store.save_ledger(ledger)
    monkeypatch.setattr(
        lifecycle,
        "resume_workflow",
        lambda *a, **kw: lifecycle.LifecycleResult(
            "wf", "resume", str(wsdir), "stopped", 1
        ),
    )
    lifecycle.restart_workflow(
        wsdir, generation=1, from_stage="label", tasks=tasks, dry_run=True
    )
    assert not (ws.internal_dir / "history").exists()
    lifecycle.restart_workflow(wsdir, generation=1, from_stage="label", tasks=tasks)
    archive = wsdir / ws.state_store.load_ledger().audit_log[-1]["archive"]
    assert (archive / "generations/g002/proof.txt").read_text() == "generation two"
    assert (
        json.loads((archive / "generations/g001/04_label/report.json").read_text())[
            "failed_batches"
        ]
        == 1
    )
    calls.clear()
    inject_failure = False
    outcome = run_label_stage(ctx)
    assert calls == expected
    assert len(read_structures(outcome.artifacts["labeled"])) == 3


def test_existing_v4_marker_routes_only_supported_protocols(tmp_path):
    marker = tmp_path / ".neptrain/layout.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"layout": "neptrain.workflow", "version": 4}))
    assert cli._v4_command(["workflow", "status", str(tmp_path)])
    marker.write_text(json.dumps({"layout": "neptrain.workflow", "version": 5}))
    assert not cli._v4_command(["workflow", "status", str(tmp_path)])


def test_prepare_missing_input_is_rejected_before_workspace_creation(tmp_path):
    project = _make_minimal_project(tmp_path / "p")
    (project.parent / "train.xyz").unlink()
    with pytest.raises(Exception, match="does not exist|missing"):
        lifecycle.prepare_workflow(project, tmp_path / "wf")
    assert not (tmp_path / "wf").exists()


@pytest.mark.parametrize("forced", [False, True])
def test_distributed_restart_recovers_archived_results_after_interruption(
    tmp_path, monkeypatch, forced
):
    from NepTrain.workflow import restart
    from NepTrain.workflow.stage_worker import run_stage_worker

    p = _make_minimal_project(
        tmp_path / "p",
        target_cfg={"cpu": {"executor": "slurm"}},
        stage_targets={"labeling": "cpu"},
    )
    wsdir = tmp_path / "wf"
    lifecycle.prepare_workflow(p, wsdir)
    ws = WorkflowWorkspace.locate(wsdir)
    cfg = load_project_config(ws.project_file)
    frames = [bulk("Al", a=a) for a in (4, 5, 6)]
    selected = write_extxyz(ws.stage_dir(1, "select") / "selected.xyz", frames)
    ctx = StageContext(
        ws, cfg, ToyRuntime(), 1, "acquisition", 1, {}, {}, {"selected": selected}
    )
    ctrl = WorkflowController(ws, runtime=ctx.runtime)
    run = ctrl._prepare_stage_run(ctx, StageName.LABEL)
    for i, item in enumerate(run.tasks):
        if i != 1:
            assert run_stage_worker(item.bundle_dir) == 0
            item.collected, item.status = True, "completed"
        else:
            item.status = "failed"
    ledger = ws.state_store.load_ledger()
    rec = ledger.ensure_generation(1)
    for st in rec.stage_sequence[:3]:
        rec.stages[st.value] = CommittedStage(st.value)
    ws.state_store.save_ledger(ledger)
    state = ws.state_store.load_state()
    state.active_run, state.current_stage = run, "label"
    ws.state_store.save_state(state)
    write = restart.atomic_write_json

    def crash(path, data):
        if path == ws.state_store.state_file:
            raise RuntimeError("interrupted after writing ledger")
        return write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(restart, "atomic_write_json", crash)
        with pytest.raises(RuntimeError, match="interrupted"):
            lifecycle.restart_workflow(ws.root, from_stage="label", force=forced)
    ws = WorkflowWorkspace.locate(ws.root)
    assert not (ws.internal_dir / "restart.json").exists()
    assert ws.state_store.load_state().active_run is None
    assert len(list((ws.internal_dir / "history").iterdir())) == 1
    new_run = ctrl._prepare_stage_run(ctx, StageName.LABEL)
    assert [t.collected for t in new_run.tasks] == [True, False, True]
    assert (new_run.tasks[0].bundle_dir != run.tasks[0].bundle_dir) == forced
    assert run_stage_worker(new_run.tasks[1].bundle_dir) == 0
    new_run.tasks[1].collected = True
    outcome = ctrl._finalize_stage_run(ctx, new_run)
    assert len(read_structures(outcome.artifacts["labeled"])) == 3


def test_fractional_coverage_and_distinct_replica_minimum(tmp_path):
    from NepTrain.workflow.scenario import update_scenario_progress

    p = _make_minimal_project(tmp_path / "p")
    raw = load_yaml_mapping(p)
    route = raw["sampling"]["routes"][0]
    route["conditions"]["temperature_path"] = [300, 500]
    route["progression"]["replicas"]["production_ready"] = 3
    raw["workflow"]["convergence"].update(
        production_min_coverage=0.5, production_min_successful_replicas=2
    )
    save_project_config(raw, p)
    write_extxyz(p.parent / "al.xyz", [bulk("Al", a=a) for a in [4, 5, 4]])
    cfg = load_project_config(p)
    _, progress = plan_generation_attempts(cfg, generation=1)
    assert len(progress) == 4
    for rec in progress.values():
        rec.level_index = 3
    attempts, _ = plan_generation_attempts(
        cfg, generation=1, history={k: v.to_dict() for k, v in progress.items()}
    )
    rows = [
        dict(**a.to_dict(), completed=a.structure_index == 0 and a.replica != 2)
        for a in attempts
    ]
    missing, _ = update_scenario_progress(
        progress, rows, active_model_sha256="model", config=cfg, attempt_coverage={},
    )
    # A tolerated failed replica and insufficient label coverage are independent.
    for attempt in attempts:
        rec = missing[attempt.scenario_id]
        assert not rec.is_done
        assert rec.consecutive_failures == int(attempt.structure_index != 0)

    progress, _ = update_scenario_progress(
        progress,
        rows,
        active_model_sha256="model",
        config=cfg,
        attempt_coverage={a.attempt_id: True for a in attempts},
    )
    assert all_active_scenarios_production_ready(progress, cfg)
    assert {r.certified_replicas for r in progress.values() if r.is_done} == {2}
    checks, _ = plan_generation_attempts(
        cfg,
        generation=2,
        history={k: v.to_dict() for k, v in progress.items()},
        finalization=True,
    )
    assert [(a.structure_index, a.temperature) for a in checks] == [(0, 300), (0, 500)]


def test_same_failure_on_distinct_models_and_releasing_the_scenario(tmp_path):
    from NepTrain.workflow.stages.diagnosis import apply_diagnosis

    p = _make_minimal_project(tmp_path / "p")
    cfg = load_project_config(p)
    attempts, progress = plan_generation_attempts(cfg, generation=1)
    attempt = attempts[0]
    for generation in range(1, 4):
        ctx = StageContext(
            None, cfg, ToyRuntime(), generation, "acquisition", 1, {}, {}, {}
        )
        row = dict(
            **attempt.to_dict(),
            completed=False,
            diagnostic=dict(
                signature="min_volume", bad_step=2, timestep_ps=0.001, dump_interval=1
            ),
        )
        paused = apply_diagnosis(
            ctx, progress, [row], [], {}, str(generation), False, {}
        )
    assert paused == [attempt.scenario_id]
    assert (
        progress[attempt.scenario_id].diagnosis["reason"]
        == "repeated_failure_signature"
    )
    _, released = plan_generation_attempts(
        cfg,
        generation=4,
        history={k: v.to_dict() for k, v in progress.items()},
        released_scenarios=paused,
    )
    assert not released[attempt.scenario_id].diagnosis


def test_legacy_signed_zero_matches_v5_identity():
    from NepTrain.core.scientific_data import structure_id as historical_id
    from NepTrain.scientific.data import known_labeled_structure_ids, structure_id

    atoms = bulk("Al")
    atoms.positions[0, 0] = -0.0
    assert structure_id(atoms) != historical_id(atoms)
    assert known_labeled_structure_ids([atoms]) == {
        structure_id(atoms),
        historical_id(atoms),
    }


def test_real_v4_workspace_status_via_public_entry(tmp_path, capsys):
    from NepTrain.core.workflow import prepare_workflow

    p = _make_minimal_project(tmp_path / "p")
    raw = load_yaml_mapping(p)
    raw["sampling"]["selection"]["novelty"] = "auto"
    raw["schema_version"] = 8
    raw["training"]["backend"] = "torchnep"
    raw["md"]["backend"] = "lammps"
    raw["sampling"]["routes"][0]["conditions"] = {
        "temperature_path": [300],
        "production_temperatures": [300],
        "pressure": 0,
    }
    raw["execution"]["stage_targets"] = dict.fromkeys(
        ["training", "sampling", "labeling", "analysis"], "local"
    )
    raw["execution"]["sampling_route_targets"] = {}
    save_project_config(raw, p)
    legacy = tmp_path / "wf-v4"
    prepare_workflow(p, p.parent / "train.xyz", legacy)
    capsys.readouterr()
    assert cli.main(["workflow", "status", "--json", str(legacy)]) == 0
    assert (
        json.loads(capsys.readouterr().out)["protocol"] == "neptrain.workflow-status.v1"
    )


def test_setup_failure_prevents_local_publication(tmp_path):
    p = _make_minimal_project(tmp_path / "p")
    raw = load_yaml_mapping(p)
    (p.parent / "env.sh").write_text("exit 17\n")
    raw["execution"]["targets"]["local"]["setup_script"] = "./env.sh"
    save_project_config(raw, p)
    out = tmp_path / "labels.xyz"
    assert (
        cli.main(
            [
                "label",
                str(p.parent / "al.xyz"),
                "--project",
                str(p),
                "--workdir",
                str(tmp_path / "calculation"),
                "--poll-interval",
                "0.2",
                "-o",
                str(out),
            ]
        )
        != 0
    )
    assert not out.exists()


def test_status_verifies_frozen_inputs_even_with_invalid_draft(tmp_path, capsys):
    p = _make_minimal_project(tmp_path / "p")
    wsdir = tmp_path / "wf"
    lifecycle.prepare_workflow(p, wsdir)
    ws = WorkflowWorkspace.locate(wsdir)
    initial = load_project_config(ws.project_file).training.initial_path
    from pathlib import Path

    Path(initial).write_text("damaged snapshot\n")
    ws.project_file.write_text("workflow: [\n")
    assert (
        cli.main(["workflow", "status", str(wsdir), "--details", "--verify", "--json"])
        == 1
    )
    status = json.loads(capsys.readouterr().out)
    assert status["config_error"] and status["verification_errors"]


def test_restart_only_reuses_complete_trajectories_and_preserves_seed_metadata(tmp_path):
    from pathlib import Path
    from NepTrain.scientific.data import structure_id
    from NepTrain.workflow.stages.explore import run_explore_stage

    project = _make_minimal_project(tmp_path / "p")
    raw = load_yaml_mapping(project)
    paths = []
    for i in range(2):
        path = project.parent / str(i) / "seed.xyz"
        path.parent.mkdir()
        seed = bulk("Al", a=4 + i)
        seed.info.update(phase="fcc", loading_branch="seed-leg")
        write_extxyz(path, [seed])
        paths.append(str(path))
    raw["sampling"]["routes"][0]["structures"] = paths
    save_project_config(raw, project)
    cfg = load_project_config(project)
    ws = WorkflowWorkspace(tmp_path / "wf")
    model = tmp_path / "nep.txt"
    model.write_text("frozen")
    calls = []

    class BareRuntime(ToyRuntime):
        def run_md_attempt(self, *, work_dir, atoms, **kwargs):
            calls.append(structure_id(atoms))
            work_dir.mkdir(parents=True)
            frame = atoms.copy()
            frame.info = {"scenario_structure_id": "stale", "route_fingerprint": "stale"}
            if len(calls) == 2:
                frame.info["loading_branch"] = "return-leg"
            path = write_extxyz(work_dir / "trajectory.xyz", [frame])
            return {"completed": True, "trajectory_file": str(path)}

    ctx = StageContext(ws, cfg, BareRuntime(), 1, "acquisition", 1, {}, {}, {"active_model": model})
    out = run_explore_stage(ctx)
    frames = read_structures(out.artifacts["candidates"])
    assert [structure_id(f) for f in frames] == calls
    assert [f.info["scenario_structure_id"] for f in frames] == calls
    assert all(f.info["phase"] == "fcc" and f.info["route_fingerprint"] != "stale" for f in frames)
    assert [f.info["loading_branch"] for f in frames] == ["seed-leg", "return-leg"]
    stage = out.artifacts["attempts"].parent
    archive = ws.internal_dir / "history" / "old"
    saved = archive / stage.relative_to(ws.root)
    saved.parent.mkdir(parents=True)
    stage.rename(saved)
    stage.mkdir()
    (stage / "restart-source.json").write_text(json.dumps({
        "archive": str(archive.relative_to(ws.root)), "bundles": {},
    }))
    rows = json.loads((saved / "attempts.json").read_text())["attempts"]
    first = saved / "runs" / rows[0]["display_name"] / "completed.json"
    receipt = json.loads(first.read_text())
    receipt.pop("seed_metadata")  # Pre-upgrade receipts are still reusable.
    first.write_text(json.dumps(receipt))
    second = saved / Path(rows[1]["trajectory_file"]).relative_to(stage)
    second.write_bytes(b"")
    run_explore_stage(ctx)
    assert calls == [rows[0]["scenario_structure_id"], rows[1]["scenario_structure_id"], rows[1]["scenario_structure_id"]]
