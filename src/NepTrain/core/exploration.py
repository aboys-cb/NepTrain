"""Candidate provenance and acquisition evidence from direct or grouped MD attempts."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from ase import Atoms

from .candidate_pool import regular_batch_minimum, write_candidate_pool
from .iteration import StageContext, StageOutcome, WorkflowIterationError
from .md import MdResult
from .persistence import atomic_write_json
from .scenario import ScenarioAttempt
from .scientific_data import structure_id


def _md_health_summary(attempts: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Keep process completion, stability and frame eligibility separate."""
    health = [item.get("health") or {} for item in attempts]
    counts = [item.get("window_counts") or {} for item in attempts]
    return {
        "process_completed": sum(h.get("process_completed") is True for h in health),
        "process_failed": sum(h.get("process_completed") is False for h in health),
        "process_unknown": sum(h.get("process_completed") is None for h in health),
        "stable_trajectories": sum(bool(item.get("completed")) for item in attempts),
        "unstable_trajectories": sum(not bool(item.get("completed")) for item in attempts),
        "spin_filtered_frames": sum(c.get("spin_filtered", 0) for c in counts),
        "bad_tail_frames": sum(c.get("bad_tail", 0) for c in counts),
        "recovered_frames": sum(c.get("recovered", 0) for c in counts),
        "usable_frames": sum(int(item.get("usable_frames", 0)) for item in attempts),
    }


def trajectory_candidates(
    frames: Sequence[Atoms], attempt: ScenarioAttempt, result: MdResult, *, generation: int, source: str,
    final_check: bool,
) -> tuple[dict[str, int], int, list[Atoms]]:
    """Classify an MD trajectory and attach its provenance to eligible candidates.

    Parameters
    ----------
    frames : sequence of Atoms
        Frames in dump order with optional health windows and MD step numbers.
    attempt : ScenarioAttempt
        Scheduled route, model, physical condition and replica identity.
    result : MdResult
        Completed or interrupted MD run, including any failure code.
    generation : int
        Generation that requested the trajectory.
    source : str
        Calculation identifier written to each candidate.
    final_check : bool
        A final canary records eligible frame counts without building a label pool.

    Returns
    -------
    counts : dict
        Counts for the five recognized trajectory windows.
    usable : int
        Number of frames outside bad tails and spin-filtered windows.
    candidates : list of Atoms
        Eligible copies ordered by pre-failure priority and simulation step.
    """
    windows = Counter(str(frame.info.get("md_window", "stable_prefix")) for frame in frames)
    counts = {
        window: windows[window]
        for window in ("stable_prefix", "pre_failure", "recovered", "spin_filtered", "bad_tail")
        if windows[window]
    }
    usable = [frame for frame in frames if frame.info.get("md_window") not in {"bad_tail", "spin_filtered"}]
    if final_check:
        return counts, len(usable), []
    usable.sort(key=lambda frame: (
        frame.info.get("md_window") != "pre_failure",
        int(frame.info.get("md_step", frame.info.get("lammps_step", 0))),
    ))
    candidates = []
    for index, frame in enumerate(usable):
        candidate = frame.copy()
        candidate.info.update(
            generation=generation, source_id=source,
            temperature=attempt.temperature, pressure=attempt.pressure,
            frame_step=int(frame.info.get("md_step", frame.info.get("lammps_step", index))),
            scenario_structure_id=attempt.structure_id, structure_hash=attempt.structure_hash,
            md_steps=attempt.steps, md_seed=attempt.seed, md_completed=bool(result.completed),
            route_id=attempt.route_id, route_fingerprint=attempt.route_fingerprint,
            template_sha256=attempt.template_sha256, sampling_model_sha256=attempt.model_id,
        )
        if result.failure_code is not None:
            candidate.info["md_failure_code"] = result.failure_code
        if attempt.scenario_id is not None:
            candidate.info.update(
                scenario_id=attempt.scenario_id, scenario_needs_label=attempt.needs_label,
                scenario_attempt_id=attempt.attempt_id, maturity_target=attempt.target_level,
                scenario_replica=attempt.replica,
            )
        candidates.append(candidate)
    return counts, len(usable), candidates


def publish_exploration(
    context: StageContext, *, frames: Sequence[Atoms], attempts: list[dict[str, Any]],
    route_metrics: list[dict[str, Any]], route_plans: list[dict[str, Any]], model_id: str,
    backend: str, requested_runs: int, extra_metrics: Mapping[str, Any], allow_empty: bool = False,
) -> StageOutcome:
    """Write the acquisition pool and its shared scientific evidence.

    Parameters
    ----------
    context : StageContext
        Generation, output directory, model and selection budget.
    frames : sequence of Atoms
        Eligible candidates with per-attempt provenance.
    attempts, route_metrics, route_plans : list of dict
        Trajectory results, per-route counts and scheduled physical conditions.
    model_id, backend : str
        Sampling model digest and MD backend name.
    requested_runs : int
        Number of MD runs or worker tasks requested on this execution path.
    extra_metrics : mapping
        Run-specific telemetry such as inference backends or worker count.
    allow_empty : bool, optional
        Record a partial worker's attempt even when all its frames are rejected.

    Returns
    -------
    StageOutcome
        Published provenance, pool artifacts and stage metrics.
    """
    failed = sum(not bool(item.get("completed")) for item in attempts)
    if not frames and not allow_empty:
        raise WorkflowIterationError(
            f"MD exploration produced no safe candidate frames across {len(attempts)} attempts ({failed} failed)"
        )

    artifacts = {}
    metrics = {
        "candidate_count": len(frames), "scheduled_source_count": len(attempts),
        "trajectory_health": _md_health_summary(attempts),
        "completed_source_count": len(attempts) - failed if frames else 0,
        "failed_source_count": failed, "routes": route_metrics,
    }
    if frames:
        output = context.work_dir / "candidates.xyz"
        manifest = context.work_dir / "candidate-pool.json"
        pool = write_candidate_pool(
            output, manifest, frames, generation=context.generation, model_path=context.artifacts["model"],
            requested_md_runs=requested_runs, available_md_runs=requested_runs,
            scheduled_md_runs=len(attempts), failed_md_runs=failed,
        )
        artifacts.update(candidates=output, candidate_pool_manifest=manifest)
        scenarios = [attempt for route in route_plans for attempt in route["attempts"]]
        metrics.update(
            backend=backend,
            unique_candidate_count=len({(str(frame.info.get("route_fingerprint", "")), structure_id(frame)) for frame in frames}),
            regular_batch_minimum=regular_batch_minimum(context.plan.max_selected),
            sampling_model_sha256=pool.model_sha256, route_fingerprints=dict(pool.route_fingerprints),
            scenario_steps=sorted({int(item["steps"]) for item in scenarios}),
            scenario_temperatures=sorted({float(item["temperature"]) for item in scenarios}),
            scenario_temperatures_by_route={
                str(route["route_id"]): sorted({float(item["temperature"]) for item in route["attempts"]})
                for route in route_plans
            },
            scenario_targets=sorted({str(item["target_level"]) for item in scenarios}),
        )
        metrics.update(extra_metrics)
    artifacts["md_attempts"] = atomic_write_json(
        context.work_dir / "md-attempts.json",
        {"version": 2, "model_sha256": model_id, "routes": route_metrics, "attempts": attempts},
    )
    artifacts["scenario_plan"] = atomic_write_json(
        context.work_dir / "scenario-plan.json", {"version": 3, "model_id": model_id, "routes": route_plans},
    )
    return StageOutcome(artifacts=artifacts, metrics=metrics)
