"""Stage 05_evaluate: single-pass new-label evaluation, post-label coverage crediting, and parity plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.scientific.coverage import TrajectoryCoverage
from NepTrain.scientific.data import INPUT_STRUCTURE_ID_KEY, compatible_dft_reference, known_labeled_structure_ids
from NepTrain.scientific.prediction import compare_predictions
from NepTrain.scientific.reporting import build_evaluation_report, build_parity_report
from NepTrain.scientific.structures import read_structures
from NepTrain.workflow.acquisition import assess_new_labels
from NepTrain.workflow.scenario import (
    ScenarioProgress,
    all_active_scenarios_production_ready,
    update_scenario_progress,
    plan_generation_attempts,
)
from NepTrain.workflow.state import PauseReason, StageName
from . import StageContext, StageOutcome
from .select import _dft_protocol_context


def _credit_post_label_coverage(
    ctx: StageContext, labeled_frames
) -> dict[str, bool] | None:
    """Credit newly acquired labels into 03_select/coverage.npz and return per-attempt coverage."""
    cov_path = ctx.current_artifacts.get("coverage")
    if not cov_path or not cov_path.is_file():
        return None
    model_sig = file_sha256(ctx.current_artifacts["active_model"])
    cov = TrajectoryCoverage(cov_path, model=model_sig)
    backend, protocols = _dft_protocol_context(ctx)
    if backend and (cov.backend != backend or cov.protocol not in protocols):
        raise ValueError("coverage belongs to a different DFT protocol")
    successes: dict[str, str] = {}
    for frame in labeled_frames:
        if backend and not compatible_dft_reference(frame, backend, protocols):
            continue
        owner = str(frame.info.get("scenario_attempt_id") or frame.info.get("attempt_id") or "")
        if not owner:
            continue
        # An explicit DFT target is authoritative. A different final spin
        # must not give credit to another candidate when that target is absent.
        input_sid = frame.info.get(INPUT_STRUCTURE_ID_KEY)
        candidate_keys = [str(input_sid)] if input_sid else sorted(known_labeled_structure_ids([frame]))
        for key in candidate_keys:
            if cov.contains_id(key):
                successes[key] = owner
                break
    if successes:
        cov.credit(successes)
    return {
        aid: bool(cov.summary(rows).get("covered", False))
        for aid, rows in cov.attempts.items()
    }


def save_predictions_npz(path: Path, predictions: Mapping[str, Any]) -> Path:
    """Serialize variable-size frame predictions safely without pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    energy = np.asarray(predictions["energy"], dtype=np.float64).reshape(-1)
    forces_list = [
        np.asarray(f, dtype=np.float64).reshape(-1, 3) for f in predictions["forces"]
    ]
    natoms = np.asarray([f.shape[0] for f in forces_list], dtype=np.int64)
    forces_flat = (
        np.vstack(forces_list)
        if forces_list and int(np.sum(natoms)) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    arrays: dict[str, np.ndarray] = {
        "energy": energy,
        "natoms": natoms,
        "forces": forces_flat,
    }
    if predictions.get("virial") is not None:
        arrays["virial"] = np.asarray(
            [np.asarray(v, dtype=np.float64) for v in predictions["virial"]],
            dtype=np.float64,
        )
    if predictions.get("mforces") is not None:
        mf_list = [
            np.asarray(m, dtype=np.float64).reshape(-1, 3)
            for m in predictions["mforces"]
        ]
        arrays["mforces"] = (
            np.vstack(mf_list)
            if mf_list and int(np.sum(natoms)) > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
    np.savez(path, **arrays)
    return path


def load_predictions_npz(path: Path) -> dict[str, Any]:
    """Deserialize predictions saved by ``save_predictions_npz``."""
    with np.load(path, allow_pickle=False) as data:
        energy = np.asarray(data["energy"], dtype=np.float64)
        natoms = np.asarray(data["natoms"], dtype=np.int64)
        offsets = np.cumsum(natoms)[:-1]
        forces_all = np.asarray(data["forces"], dtype=np.float64)
        forces = (
            [np.asarray(chunk, dtype=np.float64) for chunk in np.split(forces_all, offsets)]
            if len(natoms)
            else []
        )
        result: dict[str, Any] = {"energy": energy, "forces": forces}
        if "virial" in data.files:
            result["virial"] = np.asarray(data["virial"], dtype=np.float64)
        if "mforces" in data.files:
            mf_all = np.asarray(data["mforces"], dtype=np.float64)
            result["mforces"] = (
                [np.asarray(chunk, dtype=np.float64) for chunk in np.split(mf_all, offsets)]
                if len(natoms)
                else []
            )
        return result


def run_evaluate_stage(
    ctx: StageContext,
    *,
    precomputed_predictions: Mapping[str, Any] | None = None,
) -> StageOutcome:
    stage_dir = ctx.workspace.stage_dir(ctx.generation, StageName.EVALUATE)
    labeled_frames = read_structures(ctx.current_artifacts["labeled"], allow_empty=True)
    active_model = ctx.current_artifacts["active_model"]
    active_model_sha = str(ctx.current_artifacts.get("active_model_sha256") or "")
    if not active_model_sha and active_model.is_file():
        active_model_sha = file_sha256(active_model)

    baseline_path = ctx.current_artifacts.get("maturity_baseline") or ctx.current_artifacts.get("maturity")
    baseline_scenarios = (
        json.loads(baseline_path.read_text(encoding="utf-8")).get("scenarios", {})
        if baseline_path and baseline_path.is_file()
        else {}
    )
    select_report_path = ctx.current_artifacts.get("select_report")
    select_report = (
        json.loads(select_report_path.read_text(encoding="utf-8"))
        if select_report_path and select_report_path.is_file()
        else {}
    )
    attempts_path = ctx.current_artifacts.get("attempts")
    attempts_list = (
        json.loads(attempts_path.read_text(encoding="utf-8")).get("attempts", [])
        if attempts_path and attempts_path.is_file()
        else []
    )
    all_md_ok = all(bool(a.get("completed")) for a in attempts_list)
    if not all_md_ok and ctx.config.workflow.convergence:
        minimum = ctx.config.workflow.convergence.production_min_successful_replicas
        if minimum:
            by_scenario = {}
            for attempt in attempts_list:
                by_scenario.setdefault(attempt["scenario_id"], []).append(attempt)
            all_md_ok = all(all(a.get("completed") for a in rows) or
                            (all(a.get("stage_level") == "production_ready" for a in rows) and
                             len({a["replica"] for a in rows if a.get("completed")}) >= minimum)
                            for rows in by_scenario.values())

    # Single-pass prediction reused for BOTH convergence assessment AND parity scatter plots!
    cached_pred: dict[str, Any] = dict(precomputed_predictions) if precomputed_predictions is not None else {}

    def _cached_predict(model, frames, backend):
        if not cached_pred and frames:
            cached_pred.update(ctx.runtime.predict(model, frames, backend))
        return cached_pred

    # Step 1: Credit newly acquired DFT labels into TrajectoryCoverage (if present).
    attempt_coverage = _credit_post_label_coverage(ctx, labeled_frames)

    # Step 2: Preliminary accuracy check (to know if new-label evidence passed).
    prelim = assess_new_labels(
        labeled_frames,
        model=active_model,
        predict_fn=_cached_predict,
        inference_backend=ctx.config.evaluation.inference_backend,
        convergence=ctx.config.workflow.convergence,
        previous_signals=ctx.previous_signals,
        novelty_converged=bool(select_report.get("novelty_converged", False)),
        production_ready=False,
        all_md_completed=all_md_ok,
        config_revision=ctx.config_revision,
        model_sha256=active_model_sha or None,
    )

    # Step 3: Post-evidence scenario progression & production certification!
    # Start from THIS generation's planned/invalidated scenario state (baseline_scenarios)
    # so any revoked certificate (e.g. raised production_ready steps) stays revoked, while
    # restoring ONLY pre-explore failure counts from previous maturity to avoid double-counting.
    pre_explore_path = ctx.previous_artifacts.get("maturity")
    pre_explore_scenarios = (
        json.loads(pre_explore_path.read_text(encoding="utf-8")).get("scenarios", {})
        if pre_explore_path and pre_explore_path.is_file()
        else {}
    )
    source_scenarios = baseline_scenarios if baseline_scenarios else pre_explore_scenarios
    progress_map: dict[str, ScenarioProgress] = {}
    for sid, rec in source_scenarios.items():
        cur = ScenarioProgress.from_dict(rec)
        if sid in pre_explore_scenarios:
            prev_rec = ScenarioProgress.from_dict(pre_explore_scenarios[sid])
            cur.consecutive_failures = prev_rec.consecutive_failures
            cur.last_failure_reason = prev_rec.last_failure_reason
        elif baseline_scenarios:
            cur.consecutive_failures = 0
            cur.last_failure_reason = ""
        if sid in ctx.released_scenarios:
            cur.diagnosis = {}
            cur.consecutive_failures = 0
            cur.last_failure_reason = ""
        progress_map[sid] = cur
    evidence_ok = (
        prelim.acquisition_accepted is True
        if ctx.config.workflow.convergence is not None
        else (prelim.acquisition_accepted is not False)
    )
    updated_progress, _ = update_scenario_progress(
        progress_map,
        attempts_list,
        active_model_sha256=active_model_sha,
        config=ctx.config,
        attempt_coverage=attempt_coverage,
        evidence_accepted=evidence_ok,
    )
    from .diagnosis import apply_diagnosis
    paused = apply_diagnosis(ctx, updated_progress, attempts_list, labeled_frames, cached_pred,
                             active_model_sha, evidence_ok, select_report)
    prod_ready = all_active_scenarios_production_ready(
        updated_progress, ctx.config, muted_scenarios=ctx.muted_scenarios
    )

    if paused and not prod_ready:
        remaining, _ = plan_generation_attempts(ctx.config, generation=ctx.generation + 1,
                history={sid: rec.to_dict() for sid, rec in updated_progress.items()}, muted_scenarios=ctx.muted_scenarios)
        if remaining:
            paused = []
    elif prod_ready:
        paused = []

    # Step 4: Final convergence assessment with post-evidence production_ready!
    assessment = assess_new_labels(
        labeled_frames,
        model=active_model,
        predict_fn=_cached_predict,
        inference_backend=ctx.config.evaluation.inference_backend,
        convergence=ctx.config.workflow.convergence,
        previous_signals=ctx.previous_signals,
        novelty_converged=bool(select_report.get("novelty_converged", False)),
        production_ready=prod_ready,
        all_md_completed=all_md_ok,
        config_revision=ctx.config_revision,
        model_sha256=active_model_sha or None,
    )

    maturity_file = atomic_write_json(
        stage_dir / "maturity.json",
        {
            "generation": ctx.generation,
            "production_ready": prod_ready,
            "attempt_coverage": attempt_coverage,
            "scenarios": {k: v.to_dict() for k, v in updated_progress.items()},
        },
    )

    report_payload: dict[str, Any] = {
        "generation": ctx.generation,
        "config_revision": ctx.config_revision,
        "production_ready": prod_ready,
        "novelty_converged": bool(select_report.get("novelty_converged", False)),
        "attempt_coverage": attempt_coverage,
        **assessment.to_dict(),
    }
    report_file = atomic_write_json(stage_dir / "report.json", report_payload)

    artifacts: dict[str, Path] = {
        "eval_report": report_file,
        "maturity": maturity_file,
    }
    plots_dir = stage_dir / "plots"
    if assessment.metrics:
        try:
            thresholds = (
                ctx.config.workflow.convergence.acquisition_max_rmse
                if ctx.config.workflow.convergence
                else {}
            )
            rep = build_evaluation_report(
                plots_dir,
                metrics=assessment.metrics,
                thresholds=thresholds,
            )
            if rep.chart and rep.chart.is_file():
                artifacts["eval_chart"] = rep.chart
        except Exception:
            pass
    if labeled_frames and cached_pred:
        try:
            comp = compare_predictions(
                labeled_frames,
                energy=cached_pred["energy"],
                forces=cached_pred["forces"],
                virial_per_atom=cached_pred.get("virial")
                if cached_pred.get("virial") is not None
                else [np.zeros((3, 3)) for _ in labeled_frames],
                magnetic_forces=cached_pred.get("mforces"),
            )
            if comp.comparisons:
                parity = build_parity_report(
                    plots_dir,
                    series=comp.comparisons,
                    title="New labels · reference versus sampling-model prediction",
                    source={
                        "role": "new_labels_evaluation",
                        "generation": ctx.generation,
                        "evaluated_count": len(labeled_frames),
                    },
                )
                if parity.chart and parity.chart.is_file():
                    artifacts["eval_parity_chart"] = parity.chart
        except Exception:
            pass

    return StageOutcome(
        artifacts=artifacts,
        metrics=report_payload,
        pause_reason=PauseReason.MD_REPEATED_FAILURE.value if paused else None,
        pause_detail="Inspect MD diagnosis in maturity.json: " + ", ".join(paused) if paused else "",
    )
