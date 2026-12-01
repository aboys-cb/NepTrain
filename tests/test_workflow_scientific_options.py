import json

import numpy as np
import pytest

from NepTrain.core.candidate_pool import write_candidate_pool
from NepTrain.core.config import validate_config
from NepTrain.core.iteration import GenerationPlan, StageContext
from NepTrain.core.reporting import ParitySeries
from NepTrain.core.scientific_data import dft_protocol_id
from NepTrain.core.workflow_iteration import (
    PredictionEvaluation,
    WorkflowIterationAdapter,
    WorkflowRuntime,
    _acquisition_convergence_status,
)
from NepTrain.core.xyz import write_extxyz
from test_config import _project
from test_trajectory_coverage import features, frame, labeled


@pytest.mark.parametrize("criterion,limit", [("group_min_force_r2", 0.9), ("max_outlier_fraction", 0.0)])
def test_rmse_with_independent_quality_criterion(tmp_path, criterion, limit):
    policy = {"acquisition_max_rmse": {"energy_rmse": 0.05, "force_rmse": 0.1}, criterion: limit}
    config = _project(workflow={"convergence": policy})
    validate_config(config)
    model = tmp_path / "nep.txt"
    model.write_text("fixture")
    labels = tmp_path / "labels.xyz"
    write_extxyz(labels, [labeled(frame(x, "attempt")) for x in (0, 1, 2)])

    def perfect_prediction(model, frames, backend):
        energy = np.zeros(len(frames))
        forces = np.concatenate([f.get_forces().ravel() for f in frames])
        return PredictionEvaluation(
            {"energy_rmse": 0.0, "force_rmse": 0.0},
            {"energy": ParitySeries(energy, energy, "eV"), "force": ParitySeries(forces, forces, "eV/A")},
        )

    adapter = WorkflowIterationAdapter(
        config, initial_training=None, active_stage="diagnose", runtime=WorkflowRuntime(predict=perfect_prediction)
    )
    context = StageContext(1, tmp_path, GenerationPlan(1, 7, 10), {"labeled": labels, "model": model}, {})
    signals = adapter.run_stage("diagnose", context).metrics
    assert _acquisition_convergence_status(signals, policy, {})["acquisition_converged"]
    if criterion == "group_min_force_r2":
        assert signals["element_force_r2"] == {"Fe": 1.0}
        assert signals["condition_force_r2"] == {"R=npt|T=50|P=0": 1.0}
    else:
        assert signals["outlier_fraction"] == {"energy": 0.0, "force": 0.0}


@pytest.mark.parametrize("case,gaps", [
    ("exact", 0), ("wrong_protocol", 1), ("missing_protocol", 1), ("legacy_implicit_input", 1),
    ("legacy_explicit_input", 0), ("missing_trajectory", 1), ("unknown_identity", None),
])
def test_empty_selection_reports_actual_dft_coverage(tmp_path, case, gaps):
    model = tmp_path / "model"
    model.write_text("fixture")
    training = tmp_path / "prior.xyz"
    labeling = {"backend": "vasp"}
    reference = [labeled(frame(x, "history")) for x in (0, 2, 4)]
    if case == "wrong_protocol":
        for f in reference:
            f.info["neptrain_dft_protocol_sha256"] = "other"
    elif case == "missing_protocol":
        for f in reference:
            del f.info["neptrain_dft_protocol_sha256"]
    elif case.startswith("legacy_"):
        if case == "legacy_explicit_input":
            template = tmp_path / "INCAR"
            template.write_text("EDIFF = 1e-7\n")
            labeling["input_path"] = str(template)
        for f in reference:
            f.info["neptrain_dft_protocol_sha256"] = dft_protocol_id(labeling, tmp_path)
    write_extxyz(training, reference)
    x = 0.01 if case == "wrong_protocol" else 0.0
    candidates, manifest = tmp_path / "candidates.xyz", tmp_path / "pool.json"
    attempts = [{"scenario_attempt_id": "current", "completed": True, "usable_frames": 1}]
    frames = [frame(x, "current")]
    if case == "missing_trajectory":
        attempts.append({"scenario_attempt_id": "empty", "completed": False, "usable_frames": 0})
    elif case == "unknown_identity":
        frames[0].info.pop("scenario_attempt_id")
        attempts[0].pop("scenario_attempt_id")
    write_candidate_pool(candidates, manifest, frames, generation=1, model_path=model,
                         requested_md_runs=len(attempts), available_md_runs=len(attempts),
                         scheduled_md_runs=len(attempts), failed_md_runs=int(case == "missing_trajectory"))
    attempts_file = tmp_path / "attempts.json"
    attempts_file.write_text(json.dumps({"attempts": attempts}))
    adapter = WorkflowIterationAdapter(
        {"labeling": labeling, "sampling": {"selection": {"novelty": "auto"}}},
        initial_training=training, active_stage="label", runtime=WorkflowRuntime(descriptors=lambda _, atoms: features(atoms))
    )
    context = StageContext(1, tmp_path, GenerationPlan(1, 7, 5, max_extra_selected=2), {
        "training_input": training, "model": model, "candidates": candidates,
        "candidate_pool_manifest": manifest, "md_attempts": attempts_file,
    }, {})
    outcome = adapter.run_stage("select", context)
    assert outcome.metrics["selected_count"] == 0
    for record in (outcome.metrics, json.loads(outcome.artifacts["selection_result"].read_text())):
        assert record["batch_kind"] == ("coverage_complete" if gaps == 0 else "no_novel_candidates")
        assert record["uncovered_trajectory_count"] == gaps
        assert ("could not be verified" if gaps is None else "DFT label coverage") in record["selection_reason"]


@pytest.mark.parametrize("options,expected", [
    ({}, 0.001), ({"finetune_lr": 0.0002, "finetune_lr_scale": 0.02}, 0.0002),
    ({"finetune_lr_scale": 0.25}, 0.0025),
])
def test_finetune_rate_without_initial_lr(tmp_path, options, expected):
    source = tmp_path / "nep.in"
    source.write_text("type 1 Fe\nepoch 10")
    config = WorkflowIterationAdapter._torchnep_finetune_config(source, tmp_path / "train", options)
    assert config.read_text().splitlines() == ["type 1 Fe", "epoch 10", f"lr {expected}"]
