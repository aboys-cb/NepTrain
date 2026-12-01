"""Accuracy evidence and convergence criteria for active-learning acquisition."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
from ase import Atoms

from .prediction import (
    PREDICTION_METRIC_BASIS,
    ParitySeries,
    PredictionEvaluation,
    evaluation_quality,
    metrics_with_pressure_bias,
    r2_score,
)
from .scenario_diagnosis import grouped_frames
from .scientific_data import structure_id
from .spin import validate_spin_dataset


def within_thresholds(
    metrics: Mapping[str, float], thresholds: Mapping[str, Any]
) -> bool:
    """Return whether all required metrics are finite and within their limits."""
    return bool(metrics) and all(
        name in metrics
        and np.isfinite(float(metrics[name]))
        and float(metrics[name]) <= float(limit)
        for name, limit in thresholds.items()
    )


def acquisition_convergence_status(
    diagnostic: Mapping[str, Any],
    policy: Mapping[str, Any],
    previous_signals: Mapping[str, Any],
    *,
    revision: int = 0,
    policy_revision: int = 0,
) -> dict[str, Any]:
    """Judge convergence from errors measured before training on new labels.

    Parameters
    ----------
    diagnostic : mapping
        Current-model metrics on newly acquired labels, including group
        scores and the number of evaluated frames.
    policy : mapping
        Error limits, minimum evidence, and required consecutive passes.
    previous_signals : mapping
        Last generation's decision, revision and passing streak.
    revision, policy_revision : int, optional
        Saved convergence and workflow policy revisions. A change in
        convergence revision invalidates an earlier passing streak.

    Returns
    -------
    dict
        Acceptance, evidence, passing streak, reasons and convergence state.
    """

    if not policy:
        return {
            "acquisition_convergence_configured": False,
            "acquisition_converged": False,
            "acquisition_convergence_streak": 0,
            "acquisition_convergence_revision": revision,
            "acquisition_policy_revision": policy_revision,
            "convergence_reasons": [
                "Convergence checks are disabled: workflow.convergence is not configured. Sampling coverage alone does not establish accuracy."
            ],
        }
    thresholds = dict(policy.get("acquisition_max_rmse", {}))
    r2_thresholds = dict(policy.get("acquisition_min_r2", {}))
    metrics = {name: diagnostic.get(f"current_model_{name}") for name in thresholds}
    r2_metrics = {name: diagnostic.get(f"current_model_{name}") for name in r2_thresholds}

    def metrics_accepted(values: Mapping[str, Any]) -> bool:
        return all(values.get(name) is not None for name in thresholds) and (
            within_thresholds(values, thresholds)
        )

    aggregate_rmse_accepted = metrics_accepted(metrics) if thresholds else True
    aggregate_r2_accepted = all(
        r2_metrics.get(name) is not None
        and np.isfinite(float(r2_metrics[name]))
        and float(r2_metrics[name]) >= float(limit)
        for name, limit in r2_thresholds.items()
    )
    attempt_metrics = diagnostic.get("attempt_metrics", {})
    attempts_accepted = all(
        metrics_accepted(values)
        for values in attempt_metrics.values()
    ) if thresholds else True
    group_min = policy.get("group_min_force_r2")
    element_r2 = dict(diagnostic.get("element_force_r2", {}))
    condition_r2 = dict(diagnostic.get("condition_force_r2", {}))
    groups_accepted = bool(
        group_min is None
        or (
            element_r2
            and condition_r2
            and all(float(value) >= float(group_min) for value in element_r2.values())
            and all(float(value) >= float(group_min) for value in condition_r2.values())
        )
    )
    max_outliers = policy.get("max_outlier_fraction")
    outliers = dict(diagnostic.get("outlier_fraction", {}))
    outliers_accepted = bool(
        max_outliers is None
        or (
            outliers
            and all(float(value) <= float(max_outliers) for value in outliers.values())
        )
    )
    min_selected = max(1, int(policy.get("min_selected", 1)))
    enough_evidence = int(diagnostic.get("evaluated_count", 0)) >= min_selected
    acquisition_accepted = bool(
        aggregate_rmse_accepted
        and aggregate_r2_accepted
        and attempts_accepted
        and groups_accepted
        and outliers_accepted
        and enough_evidence
    )
    policy_changed = (
        int(previous_signals.get("acquisition_convergence_revision", 0))
        != revision
    )
    previous_streak = (
        int(previous_signals.get("acquisition_convergence_streak", 0))
        if not policy_changed
        else 0
    )
    streak = previous_streak + 1 if acquisition_accepted else 0
    required = int(policy.get("consecutive_generations", 1))
    reasons = []
    if policy_changed and int(previous_signals.get("acquisition_convergence_streak", 0)):
        reasons.append("Convergence criteria changed; the previous passing streak was reset.")
    if not enough_evidence:
        reasons.append(
            f"Insufficient evidence: evaluated {int(diagnostic.get('evaluated_count', 0))}/{min_selected} required new labels."
        )
    if not aggregate_rmse_accepted:
        reasons.append("New-label RMSE exceeds a configured limit or is unavailable.")
    if not aggregate_r2_accepted:
        reasons.append("New-label R² is below a configured minimum or is unavailable.")
    if not attempts_accepted:
        reasons.append(
            "At least one trajectory has new-label RMSE above a configured limit or missing metrics."
        )
    if not groups_accepted:
        reasons.append(
            "Force R² by element or temperature-pressure condition is below the required minimum or lacks evidence."
        )
    if not outliers_accepted:
        reasons.append(
            "The outlier fraction exceeds the configured limit or is unavailable."
        )
    if acquisition_accepted and streak < required:
        reasons.append(
            f"Accuracy criteria met this round; consecutive passing generations: {streak}/{required}. More sampling is needed."
        )
    return {
        "acquisition_convergence_configured": True,
        "acquisition_metrics": metrics,
        "acquisition_r2": r2_metrics,
        "acquisition_max_rmse": thresholds,
        "acquisition_min_r2": r2_thresholds,
        "acquisition_groups_accepted": groups_accepted,
        "acquisition_outliers_accepted": outliers_accepted,
        "acquisition_evidence_count": int(diagnostic.get("evaluated_count", 0)),
        "acquisition_min_selected": min_selected,
        "acquisition_accepted": acquisition_accepted,
        "acquisition_convergence_streak": streak,
        "acquisition_convergence_revision": revision,
        "acquisition_policy_revision": policy_revision,
        "acquisition_policy_changed": policy_changed,
        "acquisition_convergence_required": required,
        "acquisition_converged": streak >= required,
        "convergence_reasons": reasons,
    }


def saturated_acquisition_convergence(
    convergence: dict[str, Any],
    *,
    diagnostic: Mapping[str, Any],
    previous_signals: Mapping[str, Any],
    selection: Mapping[str, Any],
    scenario_plan: Mapping[str, Any],
    selected_count: int,
    novelty_converged: bool,
    production_ready: bool,
) -> dict[str, Any]:
    """Close a covered route with no new labels after real accuracy evidence."""

    if not (
        convergence["acquisition_convergence_configured"]
        and previous_signals.get("acquisition_accepted") is True
        and int(previous_signals.get("acquisition_convergence_revision", 0))
        == int(convergence["acquisition_convergence_revision"])
        and int(previous_signals.get("acquisition_convergence_streak", 0)) > 0
        and int(diagnostic.get("evaluated_count", 0)) == 0
        and diagnostic.get("skipped") is True
        and selected_count == 0
        and not selection.get("selected_ids")
        and novelty_converged
        and production_ready
        and all(
            route.get("completed", {}).get(attempt["attempt_id"]) is True
            for route in scenario_plan.get("routes", ())
            for attempt in route.get("attempts", ())
        )
    ):
        return convergence
    return {
        **convergence,
        "acquisition_accepted": None,
        "acquisition_convergence_streak": int(
            previous_signals["acquisition_convergence_streak"]
        ),
        "acquisition_converged": True,
        "acquisition_convergence_basis": "no_new_labels_after_passing_accuracy",
        "convergence_reasons": [
            "No new labels after stable sampling and full production coverage; "
            "the previous generation passed the configured accuracy checks. "
            "No current-generation accuracy measurement was made."
        ],
    }


def progression_confidence(
    diagnostic: Mapping[str, Any], policy: Mapping[str, Any]
) -> dict[str, bool]:
    """Allow bounded shortcuts only with ample, comfortably passing DFT evidence."""
    thresholds = dict(policy.get("acquisition_max_rmse", {}))
    checks = acquisition_convergence_status(diagnostic, policy, {})
    eligible = bool(thresholds and checks.get("acquisition_accepted"))
    minimum = max(10, int(policy.get("min_selected", 1)))
    counts = diagnostic.get("attempt_evaluated_counts", {})
    return {
        str(attempt): bool(
            eligible
            and int(counts.get(attempt, 0)) >= minimum
            and all(
                name in metrics
                and np.isfinite(float(metrics[name]))
                and 0 <= float(metrics[name]) <= 0.8 * float(limit)
                for name, limit in thresholds.items()
            )
        )
        for attempt, metrics in diagnostic.get("attempt_metrics", {}).items()
    }


def assess_acquisition(
    frames: Sequence[Atoms],
    *,
    predict: Callable[[Sequence[Atoms]], PredictionEvaluation],
    policy: Mapping[str, Any],
) -> tuple[dict[str, Any], Mapping[str, ParitySeries], list[Atoms]]:
    """Measure errors on newly labeled frames before training uses them.

    Parameters
    ----------
    frames : sequence of ase.Atoms
        Newly acquired labels with optional route and trajectory metadata.
    predict : callable
        Predict metrics and parity series for a batch with the sampling model.
    policy : mapping
        Configured acquisition thresholds and group-quality criteria.

    Returns
    -------
    signals : dict
        Accuracy evidence and pass/fail decisions for this generation.
    comparisons : mapping of str to ParitySeries
        All-frame pairs used for parity reporting.
    failure_frames : list of ase.Atoms
        Selected pre-failure evidence in the original frame order.
    """
    thresholds = dict(policy.get("acquisition_max_rmse", {}))
    quality_gate_configured = bool(thresholds)
    if not frames:
        signals = {
            "diagnostic_only": True,
            "quality_gate_configured": quality_gate_configured,
            "diagnostic_accepted": None,
            "attempt_accepted": {},
            "attempt_metrics": {},
            "evaluated_count": 0,
            "spin_frame_count": 0,
            "skipped": True,
            "reason": "no novel structures required labeling",
        }
        return signals, {}, []

    _, spin_count = validate_spin_dataset(frames, require_mforce=True)
    evaluation = predict(frames)
    raw_metrics = evaluation.metrics
    metrics = {
        f"current_model_{name}": float(value)
        for name, value in raw_metrics.items()
    }
    r2_policy = bool(policy.get("acquisition_min_r2"))
    group_policy = policy.get("group_min_force_r2") is not None
    outlier_policy = policy.get("max_outlier_fraction") is not None
    quality = (
        evaluation_quality(evaluation, frames)
        if r2_policy or group_policy or outlier_policy
        else {"r2": {}, "outlier_fraction": {}, "element_force_r2": {}}
    )
    metrics.update(
        {
            f"current_model_{name}": float(value)
            for name, value in quality["r2"].items()
        }
    )
    grouped: dict[str, list[Atoms]] = {}
    for frame in frames:
        attempt_id = frame.info.get("scenario_attempt_id")
        if attempt_id is not None:
            grouped.setdefault(str(attempt_id), []).append(frame)
    attempt_metrics = {}
    attempt_accepted = {}
    for attempt_id, attempt_frames in sorted(grouped.items()):
        values = {
            name: float(value)
            for name, value in predict(attempt_frames).metrics.items()
        }
        attempt_metrics[attempt_id] = values
        attempt_accepted[attempt_id] = (
            within_thresholds(values, thresholds)
            if quality_gate_configured
            else None
        )
    condition_force_r2: dict[str, float] = {}
    if r2_policy or group_policy:
        condition_groups: dict[str, list[Atoms]] = {}
        for frame in frames:
            condition = (
                f"R={frame.info.get('route_id', 'unknown')}|"
                f"T={float(frame.info.get('temperature', 0.0)):g}|"
                f"P={float(frame.info.get('pressure', 0.0)):g}"
            )
            condition_groups.setdefault(condition, []).append(frame)
        for condition, condition_frames in sorted(condition_groups.items()):
            condition_evaluation = predict(condition_frames)
            force = condition_evaluation.comparisons.get("force")
            if force is not None:
                condition_force_r2[condition] = r2_score(
                    force.reference, force.predicted
                )
    diagnostic_accepted = (
        within_thresholds(raw_metrics, thresholds)
        if quality_gate_configured
        else None
    )
    signals = {
        **metrics,
        "prediction_metric_basis": PREDICTION_METRIC_BASIS,
        "diagnostic_only": True,
        "quality_gate_configured": quality_gate_configured,
        "diagnostic_accepted": diagnostic_accepted,
        "attempt_accepted": attempt_accepted,
        "attempt_metrics": attempt_metrics,
        "attempt_evaluated_counts": {
            attempt_id: len(attempt_frames)
            for attempt_id, attempt_frames in grouped.items()
        },
        "element_force_r2": quality["element_force_r2"],
        "condition_force_r2": condition_force_r2,
        "outlier_fraction": quality["outlier_fraction"],
        "evaluated_count": len(frames),
        "spin_frame_count": spin_count,
    }
    failure_frames = [f for f in frames if f.info.get("md_window") == "pre_failure"]
    signals["pre_failure"] = {
        group: {
            "metrics": metrics_with_pressure_bias(predict(batch), batch),
            "count": len(batch),
            "frame_ids": [structure_id(frame) for frame in batch],
        }
        for group, batch in grouped_frames(failure_frames, "scenario_attempt_id").items()
    }
    signals["attempt_progression_confident"] = progression_confidence(
        signals, policy
    )
    return signals, evaluation.comparisons, failure_frames
