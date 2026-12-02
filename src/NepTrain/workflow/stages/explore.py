"""Stage 02_explore: MD sampling wave, candidate collection, maturity & finalization checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ase import Atoms

from NepTrain.backends.md.run import MdError
from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.scientific.candidate_pool import is_candidate_frame_usable
from NepTrain.scientific.composition import reduced_composition
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.scenario import (
    all_active_scenarios_production_ready,
    load_route_structures,
    plan_generation_attempts,
    update_scenario_progress,
)
from NepTrain.workflow.state import PauseReason, StageName
from . import StageContext, StageOutcome


def run_explore_stage(ctx: StageContext) -> StageOutcome:
    stage_dir = ctx.workspace.stage_dir(ctx.generation, StageName.EXPLORE)
    active_model = ctx.current_artifacts["active_model"]
    active_model_sha = ctx.current_artifacts.get("active_model_sha256")
    prev_maturity_path = ctx.previous_artifacts.get("maturity")
    prev_history: dict[str, Any] = {}
    if prev_maturity_path and prev_maturity_path.is_file():
        prev_history = json.loads(prev_maturity_path.read_text(encoding="utf-8")).get(
            "scenarios", {}
        )

    is_final = ctx.generation_kind == "finalization"

    # Fix wasted canary wave after finalization train rollback!
    if is_final and not ctx.current_artifacts.get("candidate_activated_flag", True):
        return StageOutcome(
            artifacts={},
            metrics={"final_passed": False, "workflow_converged": False},
            pause_reason=PauseReason.ACTIVATION_REGRESSION.value,
            pause_detail="Finalization training candidate failed activation guard; skipped canary MD.",
        )

    planned, progress = plan_generation_attempts(
        ctx.config,
        generation=ctx.generation,
        history=prev_history,
        muted_scenarios=ctx.muted_scenarios,
        finalization=is_final,
    )
    plan_file = atomic_write_json(
        stage_dir / "plan.json",
        {
            "generation": ctx.generation,
            "kind": ctx.generation_kind,
            "attempts": [a.to_dict() for a in planned],
        },
    )

    if not planned and not is_final:
        maturity_file = atomic_write_json(
            stage_dir / "maturity.json",
            {
                "generation": ctx.generation,
                "production_ready": all_active_scenarios_production_ready(
                    progress, muted_scenarios=ctx.muted_scenarios
                ),
                "scenarios": {k: v.to_dict() for k, v in progress.items()},
            },
        )
        return StageOutcome(
            artifacts={"plan": plan_file, "maturity": maturity_file},
            metrics={"attempt_count": 0, "candidate_count": 0, "production_ready": True},
            pause_reason=PauseReason.COVERAGE_EXHAUSTED.value,
            pause_detail=(
                "All active scenarios have already reached production_ready. "
                "Edit workflow.convergence or add routes in project.yaml, then resume."
            ),
        )

    # Index structures per route for lookup.
    route_structs: dict[str, list[tuple[str, Atoms]]] = {
        route.id: load_route_structures(route) for route in ctx.config.sampling.routes
    }

    attempts_report: list[dict[str, Any]] = []
    candidate_frames: list[Atoms] = []
    runs_root = stage_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    excluded_comp = {
        reduced_composition(c) for c in ctx.config.sampling.excluded_compositions
    }
    for attempt in planned:
        _, seed_atoms = route_structs[attempt.route_id][attempt.structure_index]
        run_dir = runs_root / attempt.display_name
        try:
            res = ctx.runtime.run_md_attempt(
                config=ctx.config,
                atoms=seed_atoms,
                model_file=active_model,
                work_dir=run_dir,
                temperature=attempt.temperature,
                pressure_gpa=attempt.pressure_gpa,
                steps=attempt.steps,
                seed=attempt.seed,
                template_path=Path(attempt.template_path),
                route_id=attempt.route_id,
                replica=attempt.replica,
            )
        except MdError as error:
            if isinstance(error.__cause__, (FileNotFoundError, PermissionError)):
                raise
            # Keep configuration / missing-binary errors loud while recording
            # scientific / trajectory failures per attempt so remaining replicas run.
            msg = str(error)
            if any(
                marker in msg
                for marker in (
                    "must be one of:",
                    "must be positive",
                    "must be at least",
                    "mpiexec is required",
                    "requires a custom run.in template",
                    "MD backend must be",
                    "spin MD requires",
                )
            ):
                raise
            attempts_report.append(
                {
                    **attempt.to_dict(),
                    "run_dir": str(run_dir.relative_to(ctx.workspace.root)),
                    "completed": False,
                    "failure_reason": msg,
                    "trajectory_file": None,
                }
            )
            continue
        row = {
            **attempt.to_dict(),
            "run_dir": str(run_dir.relative_to(ctx.workspace.root)),
            "completed": bool(res.get("completed")),
            "failure_reason": str(res.get("failure_reason", "")),
            "trajectory_file": res.get("trajectory_file"),
        }
        attempts_report.append(row)
        traj_path = res.get("trajectory_file")
        if traj_path and Path(traj_path).is_file():
            frames = read_structures(traj_path, allow_empty=True)
            for frame in frames:
                if not is_candidate_frame_usable(frame):
                    continue
                if excluded_comp and reduced_composition(frame.get_chemical_symbols()) in excluded_comp:
                    continue
                for drop_key in ("nep_force", "nep_mforce", "force", "forces"):
                    frame.arrays.pop(drop_key, None)
                frame.calc = None
                frame.info["route_id"] = attempt.route_id
                if attempt.route_fingerprint and not frame.info.get("route_fingerprint"):
                    frame.info["route_fingerprint"] = attempt.route_fingerprint
                if attempt.scenario_structure_id and not frame.info.get("scenario_structure_id"):
                    frame.info["scenario_structure_id"] = attempt.scenario_structure_id
                frame.info["scenario_id"] = attempt.scenario_id
                frame.info["attempt_id"] = attempt.attempt_id
                frame.info["scenario_attempt_id"] = attempt.attempt_id
                frame.info["temperature"] = float(attempt.temperature)
                frame.info["pressure_gpa"] = float(attempt.pressure_gpa)
                candidate_frames.append(frame)

    attempts_file = atomic_write_json(
        stage_dir / "attempts.json",
        {"generation": ctx.generation, "attempts": attempts_report},
    )

    if is_final:
        # Strict finalization verification: require BOTH completed AND prior production certificate!
        checks = []
        all_certified_and_passed = bool(attempts_report)
        for row in attempts_report:
            rec = progress.get(row["scenario_id"])
            certified = bool(rec and rec.certified_model_sha256)
            ok = bool(row["completed"]) and certified
            if not ok:
                all_certified_and_passed = False
            checks.append(
                {
                    "scenario_id": row["scenario_id"],
                    "completed": bool(row["completed"]),
                    "certified": certified,
                    "certified_model_sha256": rec.certified_model_sha256 if rec else None,
                    "passed": ok,
                }
            )
        final_file = atomic_write_json(
            stage_dir / "final_checks.json",
            {"passed": all_certified_and_passed, "checks": checks},
        )
        return StageOutcome(
            artifacts={
                "plan": plan_file,
                "attempts": attempts_file,
                "final_checks": final_file,
            },
            metrics={
                "attempt_count": len(attempts_report),
                "final_passed": all_certified_and_passed,
                "workflow_converged": all_certified_and_passed,
            },
            disposition="finalize",
        )

    candidates_file = write_extxyz(stage_dir / "candidates.xyz", candidate_frames)
    # Record failure counters for immediate repeated-MD-crash diagnosis,
    # WITHOUT prematurely advancing scenario progression or awarding production_ready
    # certification before selection, labeling, coverage, and evaluation complete!
    failure_checked, diagnosis_needed = update_scenario_progress(
        progress,
        [r for r in attempts_report if not r["completed"]],
        active_model_sha256=str(active_model_sha or ""),
        config=ctx.config,
        evidence_accepted=False,
    )
    baseline_maturity_file = atomic_write_json(
        stage_dir / "maturity_baseline.json",
        {
            "generation": ctx.generation,
            "diagnosis_needed": diagnosis_needed,
            "scenarios": {k: v.to_dict() for k, v in failure_checked.items()},
        },
    )

    pause_reason = PauseReason.MD_REPEATED_FAILURE.value if diagnosis_needed else None
    pause_detail = (
        f"Scenario(s) repeatedly failed MD: {', '.join(diagnosis_needed)}. "
        "Inspect 02_explore/runs/, adjust project.yaml or run `neptrain workflow mute-scenario`, then resume."
        if diagnosis_needed
        else ""
    )

    return StageOutcome(
        artifacts={
            "plan": plan_file,
            "attempts": attempts_file,
            "candidates": candidates_file,
            "maturity_baseline": baseline_maturity_file,
        },
        metrics={
            "attempt_count": len(attempts_report),
            "completed_attempts": sum(1 for r in attempts_report if r["completed"]),
            "all_md_completed": all(r["completed"] for r in attempts_report),
            "candidate_count": len(candidate_frames),
            "diagnosis_needed": diagnosis_needed,
        },
        pause_reason=pause_reason,
        pause_detail=pause_detail,
    )
