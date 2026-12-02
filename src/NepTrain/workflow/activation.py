"""Two-tier model activation guard replacing single-frame anchor vetoes.

Solves the real production failure seen in 2dbf368c (315 single-frame anchors
triggering a 95%+ false-positive rollback rate):
- ``balanced`` (default): blocks only genuine model catastrophes (NaN/missing,
  aggregate anchor-pool RMSE regression, or widespread multi-frame scenario
  regression). Isolated single-frame noise produces warnings & higher sampling
  priority WITHOUT rejecting a healthy model.
- ``strict``: legacy per-scenario gate.
- ``off``: diagnostic-only, always activates the newly trained candidate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress
import numpy as np

from NepTrain.config.schema import ActivationGuardConfig
from NepTrain.scientific.data import reference_energy, reference_forces, structure_id


def _virial_flat(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    if arr.shape == (6,):
        arr = voigt_6_to_full_3x3_stress(arr)
    if arr.size != 9 or not np.isfinite(arr).all():
        return None
    return arr.reshape(9)


PredictFn = Callable[[Any, Sequence[Atoms], str], Mapping[str, Any]]


@dataclass(frozen=True)
class ActivationDecision:
    activated: bool
    mode: str
    reason: str
    aggregate_before: dict[str, float] = field(default_factory=dict)
    aggregate_after: dict[str, float] = field(default_factory=dict)
    hard_regressions: list[str] = field(default_factory=list)
    soft_warnings: list[dict[str, Any]] = field(default_factory=list)
    scenario_count: int = 0
    eligible_scenario_count: int = 0
    evaluated_frame_count: int = 0
    parent_usable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rmse_metrics_from_predictions(
    frames: Sequence[Atoms], prediction: Mapping[str, Any]
) -> dict[str, float] | None:
    """Compute per-atom energy/force/mforce RMSE; return None on any NaN/Inf."""
    if not frames:
        return {}
    atom_counts = np.asarray([len(f) for f in frames], dtype=float)
    pred_e = np.asarray(prediction["energy"], dtype=float).reshape(-1)
    if len(pred_e) != len(frames) or not np.isfinite(pred_e).all():
        return None
    ref_e = np.asarray([reference_energy(f) for f in frames], dtype=float)
    e_rmse = float(np.sqrt(np.mean(np.square((pred_e - ref_e) / atom_counts))))

    pred_f_blocks = prediction["forces"]
    ref_f = np.concatenate([reference_forces(f) for f in frames], axis=0)
    pred_f = np.concatenate([np.asarray(b, dtype=float) for b in pred_f_blocks], axis=0)
    if pred_f.shape != ref_f.shape or not np.isfinite(pred_f).all():
        return None
    f_rmse = float(np.sqrt(np.mean(np.square(pred_f - ref_f))))

    metrics: dict[str, float] = {"energy_rmse": e_rmse, "force_rmse": f_rmse}

    if prediction.get("virial") is not None and all("virial" in f.info for f in frames):
        ref_v_rows = []
        pred_v_rows = []
        valid_v = True
        for idx, frame in enumerate(frames):
            rv = _virial_flat(frame.info.get("virial"))
            pv = _virial_flat(prediction["virial"][idx])
            if rv is None or pv is None:
                valid_v = False
                break
            ref_v_rows.append(rv / len(frame))
            pred_v_rows.append(pv)
        if not valid_v:
            return None
        if ref_v_rows:
            ref_v = np.concatenate(ref_v_rows)
            pred_v = np.concatenate(pred_v_rows)
            metrics["virial_rmse"] = float(np.sqrt(np.mean(np.square(pred_v - ref_v))))

    if "mforce" in frames[0].arrays and prediction.get("mforces") is not None:
        ref_m = np.concatenate([np.asarray(f.arrays["mforce"], dtype=float) for f in frames], axis=0)
        pred_m = np.concatenate(
            [np.asarray(b, dtype=float) for b in prediction["mforces"]], axis=0
        )
        if pred_m.shape != ref_m.shape or not np.isfinite(pred_m).all():
            return None
        metrics["mforce_rmse"] = float(np.sqrt(np.mean(np.square(pred_m - ref_m))))
    return metrics


def _slice_prediction(prediction: Mapping[str, Any], indices: Sequence[int]) -> dict[str, Any]:
    return {
        "energy": [prediction["energy"][i] for i in indices],
        "forces": [prediction["forces"][i] for i in indices],
        **(
            {"virial": [prediction["virial"][i] for i in indices]}
            if prediction.get("virial") is not None
            else {}
        ),
        **(
            {"mforces": [prediction["mforces"][i] for i in indices]}
            if prediction.get("mforces") is not None
            else {}
        ),
    }


def evaluate_activation_guard(
    *,
    guard: ActivationGuardConfig,
    parent_model: Any | None,
    candidate_model: Any,
    anchor_frames: Sequence[Atoms],
    limits: Mapping[str, float],
    predict_fn: PredictFn,
    inference_backend: str = "auto",
) -> ActivationDecision:
    """Evaluate whether a newly trained candidate model should be activated.

    Runs prediction ONCE on parent and ONCE on candidate across all anchor frames,
    then slices per-scenario results (zero redundant model inference).
    """
    if guard.mode == "off" or parent_model is None or not anchor_frames:
        return ActivationDecision(
            activated=True,
            mode=guard.mode,
            reason="activation guard bypassed or no prior anchors",
            evaluated_frame_count=len(anchor_frames),
        )

    # Single-pass prediction for candidate and parent.
    try:
        cand_pred = predict_fn(candidate_model, anchor_frames, inference_backend)
        agg_after = _rmse_metrics_from_predictions(anchor_frames, cand_pred)
    except Exception as error:
        return ActivationDecision(
            activated=False,
            mode=guard.mode,
            reason=f"candidate model prediction failed: {error}",
            hard_regressions=["candidate_prediction_error"],
            evaluated_frame_count=len(anchor_frames),
        )

    if agg_after is None:
        return ActivationDecision(
            activated=False,
            mode=guard.mode,
            reason="candidate model produced non-finite (NaN/Inf) predictions on anchors",
            hard_regressions=["non_finite_prediction"],
            evaluated_frame_count=len(anchor_frames),
        )

    try:
        parent_pred = predict_fn(parent_model, anchor_frames, inference_backend)
        agg_before = _rmse_metrics_from_predictions(anchor_frames, parent_pred)
    except Exception:
        agg_before = None

    effective_limits = dict(limits) or {"energy_rmse": 0.05, "force_rmse": 0.30}
    explicit_limit_keys = set(limits.keys())
    if agg_before is None:
        # Parent model is invalid/uncomparable on anchors -> STILL enforce candidate's
        # own configured absolute RMSE limits and explicit required metrics!
        abs_failures: list[str] = []
        for key, limit in effective_limits.items():
            if key not in agg_after:
                if key in explicit_limit_keys:
                    abs_failures.append(
                        f"configured activation metric {key} unavailable for candidate model"
                    )
                continue
            curr = agg_after[key]
            if not math.isfinite(curr) or curr > limit:
                abs_failures.append(
                    f"candidate {key}={curr:.4f} exceeds absolute limit {limit:.4f} (parent unavailable)"
                )
        if abs_failures:
            return ActivationDecision(
                activated=False,
                mode=guard.mode,
                reason="; ".join(abs_failures),
                aggregate_after=agg_after,
                hard_regressions=abs_failures,
                evaluated_frame_count=len(anchor_frames),
                parent_usable=False,
            )
        return ActivationDecision(
            activated=True,
            mode=guard.mode,
            reason="parent model invalid on anchors; candidate passed absolute limits",
            aggregate_after=agg_after,
            evaluated_frame_count=len(anchor_frames),
            parent_usable=False,
        )

    # Hard Gate 2: Aggregate anchor-pool regression (statistically robust).
    hard_reasons: list[str] = []
    for key, limit in effective_limits.items():
        if key not in agg_after:
            if key in explicit_limit_keys:
                hard_reasons.append(
                    f"configured activation metric {key} unavailable for candidate model"
                )
            continue
        curr = agg_after[key]
        if key not in agg_before:
            if curr > limit:
                hard_reasons.append(
                    f"aggregate {key}={curr:.4f} exceeds limit {limit:.4f} (parent unavailable)"
                )
            continue
        prev = agg_before[key]
        threshold = max(limit, guard.aggregate_max_ratio * prev)
        if curr > threshold:
            hard_reasons.append(
                f"aggregate {key} regressed: {prev:.4f} -> {curr:.4f} (limit {threshold:.4f})"
            )

    # Group anchors by scenario_id using cached single-pass predictions.
    groups: dict[str, list[int]] = {}
    for idx, frame in enumerate(anchor_frames):
        sid = str(frame.info.get("scenario_id") or frame.info.get("route_id") or structure_id(frame))
        groups.setdefault(sid, []).append(idx)

    soft_warnings: list[dict[str, Any]] = []
    regressed_eligible: list[str] = []
    eligible_count = 0

    for sid, indices in sorted(groups.items()):
        sub_frames = [anchor_frames[i] for i in indices]
        b_met = _rmse_metrics_from_predictions(sub_frames, _slice_prediction(parent_pred, indices)) or {}
        a_met = _rmse_metrics_from_predictions(sub_frames, _slice_prediction(cand_pred, indices)) or {}
        is_eligible = len(indices) >= guard.min_frames_per_scenario or guard.mode == "strict"
        if is_eligible:
            eligible_count += 1
        violated: list[str] = []
        ratio = 1.15 if guard.mode == "strict" else guard.scenario_max_ratio
        for key, limit in effective_limits.items():
            if key not in a_met or key not in b_met:
                continue
            prev, curr = b_met[key], a_met[key]
            boundary = max(limit, ratio * prev) if prev <= limit else max(limit, 1.35 * prev)
            if curr > boundary:
                violated.append(f"{key}: {prev:.4f}->{curr:.4f} (>{boundary:.4f})")
        if violated:
            warning = {
                "scenario_id": sid,
                "frame_count": len(indices),
                "eligible": is_eligible,
                "violations": violated,
            }
            soft_warnings.append(warning)
            if is_eligible:
                regressed_eligible.append(sid)

    # Hard Gate 3: Widespread scenario regression.
    if guard.mode == "strict":
        if regressed_eligible:
            hard_reasons.append(
                f"strict mode: {len(regressed_eligible)}/{len(groups)} scenario(s) regressed"
            )
    else:
        required_bad = max(
            guard.min_regressed_scenarios,
            int(math.ceil(guard.max_regressed_fraction * max(1, eligible_count))),
        )
        if len(regressed_eligible) >= required_bad:
            hard_reasons.append(
                f"widespread scenario regression: {len(regressed_eligible)}/{eligible_count} "
                f"multi-frame scenarios regressed (threshold: {required_bad})"
            )

    if hard_reasons:
        return ActivationDecision(
            activated=False,
            mode=guard.mode,
            reason="; ".join(hard_reasons),
            aggregate_before=agg_before,
            aggregate_after=agg_after,
            hard_regressions=hard_reasons,
            soft_warnings=soft_warnings,
            scenario_count=len(groups),
            eligible_scenario_count=eligible_count,
            evaluated_frame_count=len(anchor_frames),
        )

    note = (
        f"activated with {len(soft_warnings)} isolated anchor warning(s)"
        if soft_warnings
        else "candidate passed all activation checks"
    )
    return ActivationDecision(
        activated=True,
        mode=guard.mode,
        reason=note,
        aggregate_before=agg_before,
        aggregate_after=agg_after,
        soft_warnings=soft_warnings,
        scenario_count=len(groups),
        eligible_scenario_count=eligible_count,
        evaluated_frame_count=len(anchor_frames),
    )
