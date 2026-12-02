"""Single-pass acquisition evaluation enforcing ALL configured scientific convergence gates.

Computes from ONE prediction pass:
- Aggregate RMSE & R² for energy, force, virial (per atom), and magnetic force.
- Group force R² by chemical element and by (temperature, pressure_gpa) condition
  (enforces ``group_min_force_r2``).
- Frame-level outlier fraction (enforces ``max_outlier_fraction``).
- Deadlock-free zero-new-label streak carry-forward across intermediate rounds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ase import Atoms
import numpy as np

from NepTrain.config.schema import ConvergenceConfig
from NepTrain.scientific.data import reference_energy, reference_forces


PredictFn = Callable[[Any, Sequence[Atoms], str], Mapping[str, Any]]


@dataclass(frozen=True)
class AcquisitionAssessment:
    evaluated_count: int
    skipped: bool
    metrics: dict[str, float] = field(default_factory=dict)
    r2_metrics: dict[str, float] = field(default_factory=dict)
    group_force_r2: dict[str, float] = field(default_factory=dict)
    outlier_fraction: float | None = None
    observable_outlier_fractions: dict[str, float] = field(default_factory=dict)
    evaluated_model_sha256: str | None = None
    acquisition_accepted: bool | None = None
    streak: int = 0
    required_streak: int = 1
    converged: bool = False
    basis: str = "measured"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _r2(ref: np.ndarray, pred: np.ndarray) -> float:
    ref_1d = np.asarray(ref, dtype=float).ravel()
    pred_1d = np.asarray(pred, dtype=float).ravel()
    if len(ref_1d) < 2:
        return 1.0 if float(np.sum(np.square(ref_1d - pred_1d))) <= 1e-18 else 0.0
    ss_res = float(np.sum(np.square(ref_1d - pred_1d)))
    ss_tot = float(np.sum(np.square(ref_1d - np.mean(ref_1d))))
    if ss_tot <= 1e-18:
        return 1.0 if ss_res <= 1e-18 else -1.0
    return float(1.0 - ss_res / ss_tot)


def _extract_virial_flat(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).ravel()
    if arr.size == 9 and np.isfinite(arr).all():
        return arr
    if arr.size == 6 and np.isfinite(arr).all():
        xx, yy, zz, yz, xz, xy = arr
        return np.array([xx, xy, xz, xy, yy, yz, xz, yz, zz], dtype=float)
    return None


def assess_new_labels(
    frames: Sequence[Atoms],
    *,
    model: Any,
    predict_fn: PredictFn,
    inference_backend: str = "auto",
    convergence: ConvergenceConfig | None = None,
    previous_signals: Mapping[str, Any] | None = None,
    novelty_converged: bool = False,
    production_ready: bool = False,
    all_md_completed: bool = True,
    config_revision: int = 1,
    model_sha256: str | None = None,
) -> AcquisitionAssessment:
    """Evaluate active model on newly labeled frames in ONE prediction pass."""
    prev = dict(previous_signals or {})
    prev_rev = int(prev.get("config_revision", config_revision))
    prev_streak = int(prev.get("streak", 0)) if prev_rev == config_revision else 0
    prev_accepted = prev.get("acquisition_accepted") if prev_rev == config_revision else None
    prev_model_sha = prev.get("evaluated_model_sha256") if prev_rev == config_revision else None

    if not frames:
        if convergence is None:
            return AcquisitionAssessment(
                evaluated_count=0,
                skipped=True,
                evaluated_model_sha256=prev_model_sha,
                basis="no_new_labels",
                reasons=["No new labels selected this generation."],
            )
        # Never carry forward another model's accuracy evidence onto an untested model!
        if model_sha256 is not None or prev_model_sha is not None:
            model_matches = bool(
                model_sha256 and prev_model_sha and str(model_sha256) == str(prev_model_sha)
            )
        else:
            model_matches = True

        carried_streak = (
            prev_streak
            if (novelty_converged and all_md_completed and prev_accepted is True and model_matches)
            else 0
        )
        carried_accepted = True if carried_streak > 0 else False
        converged = bool(
            carried_streak > 0 and novelty_converged and production_ready and all_md_completed
        )
        if not model_matches:
            reasons = [
                "Active model SHA changed since last accuracy evaluation; cannot carry forward "
                "prior model accuracy without evaluating new labels."
            ]
        elif converged:
            reasons = [
                "No new labels needed after stable production coverage; prior passing accuracy carried forward."
            ]
        elif carried_streak > 0:
            reasons = [
                "Zero novel frames during intermediate progression; carrying forward prior passing streak."
            ]
        else:
            reasons = ["No new labels available and no prior passing accuracy evidence."]
        return AcquisitionAssessment(
            evaluated_count=0,
            skipped=True,
            evaluated_model_sha256=prev_model_sha if model_matches else None,
            acquisition_accepted=carried_accepted,
            streak=carried_streak,
            required_streak=convergence.consecutive_generations,
            converged=converged,
            basis="carried_forward_no_new_labels",
            reasons=reasons,
        )

    # Single-pass NEP inference for ALL metrics.
    pred = predict_fn(model, frames, inference_backend)
    atom_counts = np.asarray([len(f) for f in frames], dtype=float)
    ref_e = np.asarray([reference_energy(f) for f in frames], dtype=float) / atom_counts
    pred_e = np.asarray(pred["energy"], dtype=float).reshape(-1) / atom_counts

    ref_f_list = [reference_forces(f) for f in frames]
    pred_f_list = [np.asarray(b, dtype=float) for b in pred["forces"]]
    ref_f = np.concatenate(ref_f_list, axis=0).ravel()
    pred_f = np.concatenate(pred_f_list, axis=0).ravel()

    metrics: dict[str, float] = {
        "energy_rmse": float(np.sqrt(np.mean(np.square(pred_e - ref_e)))),
        "force_rmse": float(np.sqrt(np.mean(np.square(pred_f - ref_f)))),
    }
    r2_metrics: dict[str, float] = {
        "energy_r2": _r2(ref_e, pred_e),
        "force_r2": _r2(ref_f, pred_f),
    }

    # Virial RMSE & R² (per atom, eV/atom) when both reference & prediction provide virials.
    ref_v_rows: list[np.ndarray] = []
    pred_v_rows: list[np.ndarray] = []
    has_virial = False
    if pred.get("virial") is not None and all("virial" in f.info for f in frames):
        valid_v = True
        for idx, frame in enumerate(frames):
            rv = _extract_virial_flat(frame.info.get("virial"))
            pv = _extract_virial_flat(pred["virial"][idx])
            if rv is None or pv is None:
                valid_v = False
                break
            ref_v_rows.append(rv / len(frame))
            # NEPAdapters virial_blocks(mean=True) is already per-atom; check if raw matches total vs per-atom.
            pred_v_rows.append(pv)
        if valid_v and ref_v_rows:
            has_virial = True
            ref_v = np.concatenate(ref_v_rows)
            pred_v = np.concatenate(pred_v_rows)
            metrics["virial_rmse"] = float(np.sqrt(np.mean(np.square(pred_v - ref_v))))
            r2_metrics["virial_r2"] = _r2(ref_v, pred_v)

    # Magnetic-force RMSE & R²
    ref_m_list: list[np.ndarray] = []
    pred_m_list: list[np.ndarray] = []
    has_mforce = False
    if "mforce" in frames[0].arrays and pred.get("mforces") is not None:
        has_mforce = True
        ref_m_list = [np.asarray(f.arrays["mforce"], dtype=float) for f in frames]
        pred_m_list = [np.asarray(b, dtype=float) for b in pred["mforces"]]
        ref_m = np.concatenate(ref_m_list, axis=0).ravel()
        pred_m = np.concatenate(pred_m_list, axis=0).ravel()
        metrics["mforce_rmse"] = float(np.sqrt(np.mean(np.square(pred_m - ref_m))))
        r2_metrics["mforce_r2"] = _r2(ref_m, pred_m)

    # Group force R² by chemical element and by (temperature, pressure_gpa) condition
    elem_ref: dict[str, list[np.ndarray]] = {}
    elem_pred: dict[str, list[np.ndarray]] = {}
    cond_ref: dict[str, list[np.ndarray]] = {}
    cond_pred: dict[str, list[np.ndarray]] = {}
    for idx, frame in enumerate(frames):
        symbols = frame.get_chemical_symbols()
        rf = ref_f_list[idx]
        pf = pred_f_list[idx]
        for a_idx, sym in enumerate(symbols):
            elem_ref.setdefault(sym, []).append(rf[a_idx])
            elem_pred.setdefault(sym, []).append(pf[a_idx])
        temp = frame.info.get("temperature")
        pres = frame.info.get("pressure_gpa", frame.info.get("pressure"))
        if temp is not None:
            ckey = f"T{float(temp):g}_P{float(pres or 0.0):g}"
            cond_ref.setdefault(ckey, []).append(rf.ravel())
            cond_pred.setdefault(ckey, []).append(pf.ravel())

    group_force_r2: dict[str, float] = {}
    for sym in sorted(elem_ref):
        group_force_r2[f"element:{sym}"] = _r2(
            np.concatenate(elem_ref[sym]), np.concatenate(elem_pred[sym])
        )
    for ckey in sorted(cond_ref):
        group_force_r2[f"condition:{ckey}"] = _r2(
            np.concatenate(cond_ref[ckey]), np.concatenate(cond_pred[ckey])
        )

    # Outlier fraction across ALL enabled observables (energy, force, virial, mforce),
    # matching scientific.prediction._comparison_quality (3x RMSE limit when configured,
    # else 3x reference std). Never silently ignore virial or magnetic-force outliers!
    max_rmse_cfg = (
        dict(convergence.acquisition_max_rmse)
        if convergence is not None and convergence.acquisition_max_rmse
        else {}
    )
    min_r2_cfg = (
        dict(convergence.acquisition_min_r2)
        if convergence is not None and convergence.acquisition_min_r2
        else {}
    )
    e_lim = max_rmse_cfg.get("energy_rmse")
    f_lim = max_rmse_cfg.get("force_rmse")
    v_lim = max_rmse_cfg.get("virial_rmse")
    m_lim = max_rmse_cfg.get("mforce_rmse")
    eps = float(np.finfo(np.float64).eps)

    e_tol = 3.0 * float(e_lim) if e_lim is not None else max(3.0 * float(np.std(ref_e)), eps)
    f_tol = 3.0 * float(f_lim) if f_lim is not None else max(3.0 * float(np.std(ref_f)), eps)
    v_tol = (
        (3.0 * float(v_lim) if v_lim is not None else max(3.0 * float(np.std(ref_v)), eps))
        if has_virial
        else None
    )
    m_tol = (
        (3.0 * float(m_lim) if m_lim is not None else max(3.0 * float(np.std(ref_m)), eps))
        if has_mforce
        else None
    )

    observable_outlier_fractions: dict[str, float] = {
        "energy": float(np.mean(np.abs(pred_e - ref_e) > e_tol)),
        "force": float(np.mean(np.abs(pred_f - ref_f) > f_tol)),
    }
    if has_virial and v_tol is not None:
        observable_outlier_fractions["virial"] = float(np.mean(np.abs(pred_v - ref_v) > v_tol))
    if has_mforce and m_tol is not None:
        observable_outlier_fractions["mforce"] = float(np.mean(np.abs(pred_m - ref_m) > m_tol))

    check_all_obs = not max_rmse_cfg
    check_e = check_all_obs or ("energy_rmse" in max_rmse_cfg) or ("energy_r2" in min_r2_cfg)
    check_f = check_all_obs or ("force_rmse" in max_rmse_cfg) or ("force_r2" in min_r2_cfg)
    check_v = has_virial and (
        check_all_obs
        or ("virial_rmse" in max_rmse_cfg)
        or ("virial_r2" in min_r2_cfg)
    )
    check_m = has_mforce and (
        check_all_obs
        or ("mforce_rmse" in max_rmse_cfg)
        or ("mforce_r2" in min_r2_cfg)
    )

    outliers = 0
    for idx in range(len(frames)):
        is_out = False
        if check_e and abs(float(pred_e[idx] - ref_e[idx])) > e_tol:
            is_out = True
        if check_f:
            f_err = float(np.sqrt(np.mean(np.square(pred_f_list[idx] - ref_f_list[idx]))))
            if f_err > f_tol or bool(np.any(np.abs(pred_f_list[idx] - ref_f_list[idx]) > f_tol)):
                is_out = True
        if check_v and v_tol is not None:
            if bool(np.any(np.abs(pred_v_rows[idx] - ref_v_rows[idx]) > v_tol)):
                is_out = True
        if check_m and m_tol is not None:
            if bool(np.any(np.abs(pred_m_list[idx] - ref_m_list[idx]) > m_tol)):
                is_out = True
        if is_out:
            outliers += 1
    enabled_obs_fracs = [
        frac
        for name, frac, enabled in (
            ("energy", observable_outlier_fractions.get("energy", 0.0), check_e),
            ("force", observable_outlier_fractions.get("force", 0.0), check_f),
            ("virial", observable_outlier_fractions.get("virial", 0.0), check_v),
            ("mforce", observable_outlier_fractions.get("mforce", 0.0), check_m),
        )
        if enabled
    ]
    outlier_fraction: float | None = max(
        float(outliers / len(frames)),
        *(enabled_obs_fracs or [0.0]),
    )

    if convergence is None:
        return AcquisitionAssessment(
            evaluated_count=len(frames),
            skipped=False,
            metrics=metrics,
            r2_metrics=r2_metrics,
            group_force_r2=group_force_r2,
            outlier_fraction=outlier_fraction,
            observable_outlier_fractions=observable_outlier_fractions,
            evaluated_model_sha256=model_sha256,
            reasons=["Automatic convergence thresholds are not configured."],
        )

    reasons: list[str] = []
    rmse_ok = True
    for key, limit in convergence.acquisition_max_rmse.items():
        val = metrics.get(key)
        if val is None or not np.isfinite(val) or val > limit:
            rmse_ok = False
            reasons.append(f"{key}={val} exceeds limit {limit}")

    r2_ok = True
    for key, floor in convergence.acquisition_min_r2.items():
        val = r2_metrics.get(key)
        if val is None or not np.isfinite(val) or val < floor:
            r2_ok = False
            reasons.append(f"{key}={val} below minimum {floor}")

    groups_ok = True
    if convergence.group_min_force_r2 is not None:
        floor = float(convergence.group_min_force_r2)
        expects_condition_groups = any(
            ("scenario_id" in f.info or "route_id" in f.info) for f in frames
        )
        if not group_force_r2:
            groups_ok = False
            reasons.append("group_min_force_r2 configured but no group force R² evidence available")
        elif expects_condition_groups and not cond_ref:
            groups_ok = False
            reasons.append(
                "group_min_force_r2 configured but workflow candidate frames are missing "
                "temperature/pressure condition metadata"
            )
        else:
            for gname, gval in sorted(group_force_r2.items()):
                if not np.isfinite(gval) or gval < floor:
                    groups_ok = False
                    reasons.append(f"group force R² {gname}={gval:.4f} below minimum {floor}")

    outliers_ok = True
    if convergence.max_outlier_fraction is not None:
        if outlier_fraction is None or outlier_fraction > float(convergence.max_outlier_fraction):
            outliers_ok = False
            reasons.append(
                f"outlier_fraction={outlier_fraction} exceeds limit {convergence.max_outlier_fraction}"
            )

    enough = len(frames) >= convergence.min_selected
    if not enough:
        reasons.append(f"Evaluated {len(frames)}/{convergence.min_selected} required new labels.")

    accepted = bool(rmse_ok and r2_ok and groups_ok and outliers_ok and enough)
    streak = (prev_streak + 1) if accepted else 0
    converged = bool(accepted and streak >= convergence.consecutive_generations and production_ready)
    if accepted and not converged:
        if not production_ready:
            reasons.append("Accuracy criteria met; waiting for full production MD coverage.")
        elif streak < convergence.consecutive_generations:
            reasons.append(
                f"Accuracy criteria met ({streak}/{convergence.consecutive_generations} consecutive generations)."
            )

    return AcquisitionAssessment(
        evaluated_count=len(frames),
        skipped=False,
        metrics=metrics,
        r2_metrics=r2_metrics,
        group_force_r2=group_force_r2,
        outlier_fraction=outlier_fraction,
        observable_outlier_fractions=observable_outlier_fractions,
        evaluated_model_sha256=model_sha256,
        acquisition_accepted=accepted,
        streak=streak,
        required_streak=convergence.consecutive_generations,
        converged=converged,
        basis="measured",
        reasons=reasons,
    )
