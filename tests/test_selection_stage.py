import json

from ase import Atoms

from NepTrain.core.candidate_pool import write_candidate_pool
from NepTrain.core.iteration import GenerationPlan, StageContext
from NepTrain.core.selection_stage import prepare_candidates
from NepTrain.core.workflow_iteration import WorkflowIterationAdapter, WorkflowRuntime
from NepTrain.core.xyz import write_extxyz
from test_trajectory_coverage import features, frame, labeled


def test_replacing_provenance_preserves_physical_fps_row_order():
    first = Atoms("Fe", info={"route_id": "npt", "route_fingerprint": "stable",
                              "temperature": 300.0, "pressure": 0.0})
    second = first.copy()
    failed = first.copy()
    failed.info.update(route_fingerprint="failed", md_window="pre_failure")
    candidates = prepare_candidates(
        [first, Atoms("Fe"), second, failed, Atoms("Fe")],
        ["b", "known", "a", "b", "known"],
        {"known"},
    )

    assert candidates.structure_ids == ["b", "a"]
    assert candidates.frames[0] is failed and candidates.frames[1] is second
    assert candidates.fps_ids == ["failed:b", "stable:a"]
    assert candidates.strata == ["W=pre_failure|R=npt|T=300|P=0", "R=npt|T=300|P=0"]
    assert candidates.duplicates == 1


def test_empty_reselection_replaces_the_previous_label_request(tmp_path):
    model = tmp_path / "model"
    model.write_text("fixture")
    candidate = frame(3.0, "current")
    training = tmp_path / "training.xyz"
    write_extxyz(training, [labeled(frame(0.0, "old"))])
    pool = tmp_path / "candidates.xyz"
    manifest = tmp_path / "pool.json"
    write_candidate_pool(
        pool, manifest, [candidate], generation=1, model_path=model,
        requested_md_runs=1, available_md_runs=1, scheduled_md_runs=1, failed_md_runs=0,
    )
    context = StageContext(
        1, tmp_path, GenerationPlan(1, 1, 1), {
            "candidates": pool, "model": model, "training_input": training,
            "candidate_pool_manifest": manifest,
        }, {},
    )
    adapter = WorkflowIterationAdapter(
        {"sampling": {"selection": {"novelty": {"selection_threshold": 0., "completion_threshold": 0.}}},
         "labeling": {"backend": "vasp"}},
        active_stage="select", initial_training=training,
        runtime=WorkflowRuntime(descriptors=lambda _, frames: features(frames)),
    )
    first = adapter.run_stage("select", context)
    assert first.metrics["selected_count"] == 1
    assert first.artifacts["selected_input"].stat().st_size > 0
    accepted = tmp_path / "accepted.xyz"
    accepted.hardlink_to(first.artifacts["selected_input"])
    original = accepted.read_bytes()
    assert first.artifacts["selection_pca"].is_file()

    write_extxyz(training, [labeled(candidate)])
    second = adapter.run_stage("select", context)
    assert second.metrics["selected_count"] == 0
    assert second.artifacts["selected_input"].read_bytes() == b""
    assert accepted.read_bytes() == original
    assert "selection_pca" not in second.artifacts
    assert json.loads(second.artifacts["selection_pca_report"].read_text())["chart"] is None
