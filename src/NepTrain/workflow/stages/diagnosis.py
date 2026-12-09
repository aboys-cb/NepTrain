"""Accumulate comparable MD failures and paired errors on the same labeled structures."""

from collections import defaultdict

from NepTrain.backends.registry import registry
from NepTrain.core.scenario_diagnosis import observe, record_paired_fit
from NepTrain.runtime.content_addressing import canonical_sha256
from NepTrain.scientific.data import structure_id
from NepTrain.scientific.prediction import (
    NonfinitePrediction,
    compare_predictions,
    metrics_with_pressure_bias,
)
from NepTrain.scientific.structures import read_structures


def _attempt(frame):
    return frame.info.get("scenario_attempt_id") or frame.info.get("attempt_id")


def _sample(frames, predictions, indices):
    if not indices:
        return {}
    batch = [frames[i] for i in indices]

    def take(key):
        values = predictions.get(key)
        return [values[i] for i in indices] if values is not None else None

    comparison = compare_predictions(
        batch,
        energy=take("energy"),
        forces=take("forces"),
        virial_per_atom=take("virial"),
        magnetic_forces=take("mforces"),
    )
    try:
        metrics = metrics_with_pressure_bias(comparison, batch)
    except NonfinitePrediction:
        metrics = {}
    return {
        "count": len(batch),
        "frame_ids": [structure_id(f) for f in batch],
        "metrics": metrics,
    }


def apply_diagnosis(
    ctx, progress, attempts, frames, predictions, model_sha, accepted, selection
):
    policy = ctx.config.workflow.convergence
    limits = policy.acquisition_max_rmse if policy else {}
    dft = registry.labeling(ctx.config.labeling.backend).kind == "dft"
    health_sha = canonical_sha256(vars(ctx.config.sampling.candidate_pool.health))
    groups = defaultdict(list)
    for i, f in enumerate(frames):
        groups[_attempt(f)].append(i)
    by_scenario = defaultdict(list)
    confident = set()
    parent_sha = ctx.previous_signals.get("evaluated_model_sha256")
    for attempt in attempts:
        sid, aid = attempt["scenario_id"], attempt["attempt_id"]
        timing = attempt.get("diagnostic") or {}
        indices = groups[aid]
        pre = [i for i in indices if frames[i].info.get("md_window") == "pre_failure"]
        sample = _sample(frames, predictions, pre) if predictions else {}
        if dft and accepted and limits and len(indices) >= max(10, policy.min_selected):
            metrics = _sample(frames, predictions, indices)["metrics"]
            if all(
                k in metrics and 0 <= metrics[k] <= 0.8 * limit
                for k, limit in limits.items()
            ):
                confident.add(aid)
        by_scenario[sid].append(
            dict(
                generation=ctx.generation,
                attempt_id=aid,
                replica=attempt.get("replica", 1),
                model_sha256=model_sha,
                model_updated=bool(model_sha and model_sha != parent_sha),
                steps=attempt.get("steps", attempt.get("requested_steps")),
                completed=bool(attempt.get("completed")),
                health_hash=health_sha,
                before=sample,
                selected_pre_failure=len(pre),
                novel=bool(
                    sample and aid in selection.get("novel_pre_failure_attempts", [])
                ),
                **{
                    k: timing.get(k)
                    for k in ("signature", "bad_step", "dump_interval", "timestep_ps")
                },
            )
        )

    # The old observation already contains the parent's prediction on these exact frames.
    previous = ctx.previous_artifacts.get("labeled")
    paired = {}
    pending = {
        a["attempt_id"]: (a["before"], obs["model_sha256"])
        for rec in progress.values()
        for obs in rec.diagnosis.get("observations", [])[-1:]
        if obs["generation"] == ctx.generation - 1 and obs["model_sha256"] != model_sha
        for a in obs["batch"]
        if not a["completed"] and a.get("before")
    }
    if pending and previous and previous.is_file():
        same_frames = [
            f
            for f in read_structures(previous, allow_empty=True)
            if _attempt(f) in pending and f.info.get("md_window") == "pre_failure"
        ]
        if same_frames:
            pred = ctx.runtime.predict(
                ctx.current_artifacts["active_model"],
                same_frames,
                ctx.config.evaluation.inference_backend,
            )
            by_attempt = defaultdict(list)
            for index, frame in enumerate(same_frames):
                by_attempt[_attempt(frame)].append(index)
            for aid, indices in by_attempt.items():
                after = _sample(same_frames, pred, indices)
                before, old_sha = pending[aid]
                if before["frame_ids"] == after["frame_ids"]:
                    paired[aid] = dict(
                        before=before["metrics"],
                        after=after["metrics"],
                        count=after["count"],
                        frame_ids=after["frame_ids"],
                        parent_model_sha256=old_sha,
                        child_model_sha256=model_sha,
                    )
    from NepTrain.workflow.scenario import route_fingerprint
    fingerprints = {r.id: route_fingerprint(r, maturity=True) for r in ctx.config.sampling.routes}
    paused = []
    for sid, rec in progress.items():
        rows = by_scenario[sid]
        record = {"diagnosis": rec.diagnosis} if rec.diagnosis else {}
        if rows:
            observe(record, rows, paired, limits)
            rec.confident = all(r["completed"] for r in rows) and any(
                r["attempt_id"] in confident for r in rows
            )
            if rec.level_index == 1 and rec.confident and rec.is_production_temperature:
                rec.level_index = 2
        else:
            record_paired_fit(record, paired, model_sha)
        rec.diagnosis = record.get("diagnosis", {})
        if rec.diagnosis and rec.route_id in fingerprints:
            rec.diagnosis["route_fingerprint"] = fingerprints[rec.route_id]
        if (
            rec.diagnosis.get("status") == "paused_for_diagnosis"
            and sid not in ctx.muted_scenarios
        ):
            paused.append(sid)
    return paused
