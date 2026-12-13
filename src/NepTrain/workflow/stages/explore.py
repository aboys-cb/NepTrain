"""Stage 02_explore: MD sampling wave, candidate collection, maturity & finalization checks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ase import Atoms

from NepTrain.backends.md.run import MdError
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.persistence import atomic_write_json, staged_output
from NepTrain.scientific.candidate_pool import is_candidate_frame_usable
from NepTrain.scientific.composition import reduced_composition
from NepTrain.scientific.structures import iter_structure_file
from NepTrain.scientific.spin import format_extxyz_frame
from NepTrain.workflow.scenario import (
    all_active_scenarios_production_ready,
    load_route_structures,
    plan_generation_attempts,
    update_scenario_progress,
)
from NepTrain.workflow.restart import restart_source
from NepTrain.workflow.state import PauseReason, StageName
from . import StageContext, StageOutcome


def has_trajectory(path: str | Path | None) -> bool:
    return bool(path and Path(path).is_file() and Path(path).stat().st_size)


def write_candidates(path: Path, attempts: list[dict[str, Any]], excluded_compositions: tuple[str, ...]) -> int:
    """Publish filtered trajectories in attempt order, one frame at a time."""
    excluded_comp = {
        reduced_composition(c) for c in excluded_compositions
    }
    count = 0
    with staged_output(path, create_mode=0o666) as tmp, tmp.open("w", encoding="utf-8") as out:
        for attempt in attempts:
            trajectory = attempt.get("trajectory_file")
            if not trajectory or not Path(trajectory).is_file():
                continue
            for frame in iter_structure_file(Path(trajectory), allow_empty=True):
                if not is_candidate_frame_usable(frame):
                    continue
                if excluded_comp and reduced_composition(frame.get_chemical_symbols()) in excluded_comp:
                    continue
                for key in ("nep_force", "nep_mforce", "force", "forces"):
                    frame.arrays.pop(key, None)
                frame.calc = None
                for key in ("route_fingerprint", "scenario_structure_id"):
                    if attempt.get(key):
                        frame.info[key] = attempt[key]
                for key, value in attempt.get("seed_metadata", {}).items():
                    if not frame.info.get(key):
                        frame.info[key] = value
                for key in ("route_id", "scenario_id", "attempt_id"):
                    frame.info[key] = attempt[key]
                frame.info["scenario_attempt_id"] = attempt["attempt_id"]
                frame.info["temperature"] = float(attempt["temperature"])
                frame.info["pressure_gpa"] = float(attempt["pressure_gpa"])
                out.write(format_extxyz_frame(frame))
                count += 1
        tmp.chmod(tmp.stat().st_mode & 0o555)
    return count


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
        history=prev_history, released_scenarios=ctx.released_scenarios,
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
        ready = all_active_scenarios_production_ready(
            progress, ctx.config, muted_scenarios=ctx.muted_scenarios
        )
        maturity_file = atomic_write_json(
            stage_dir / "maturity.json",
            {
                "generation": ctx.generation,
                "production_ready": ready,
                "scenarios": {k: v.to_dict() for k, v in progress.items()},
            },
        )
        paused = [sid for sid, r in progress.items() if r.diagnosis.get("status") == "paused_for_diagnosis"
                  and sid not in ctx.muted_scenarios]
        return StageOutcome(
            artifacts={"plan": plan_file, "maturity": maturity_file},
            metrics={"attempt_count": 0, "candidate_count": 0, "production_ready": ready},
            pause_reason=PauseReason.MD_REPEATED_FAILURE.value if paused else PauseReason.COVERAGE_EXHAUSTED.value,
            pause_detail=(
                "Release diagnosed scenarios with --release-scenario: " + ", ".join(paused) if paused
                else "All active scenarios reached production_ready." if ready
                else "No active sampling attempts remain in the current configuration."
            ),
        )

    # Index structures per route for lookup.
    route_structs: dict[str, list[tuple[str, Atoms]]] = {
        route.id: load_route_structures(route) for route in ctx.config.sampling.routes
    }

    attempts_report: list[dict[str, Any]] = []
    runs_root = stage_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    previous, _ = restart_source(stage_dir, ctx.workspace.root)
    completed = {}
    if previous and (previous / "attempts.json").is_file():
        completed = {r["attempt_id"]: r for r in json.loads((previous / "attempts.json").read_text())["attempts"]
                     if r.get("completed") and r.get("trajectory_file")}
    for attempt in planned:
        _, seed_atoms = route_structs[attempt.route_id][attempt.structure_index]
        run_dir = runs_root / attempt.display_name
        old = completed.get(attempt.attempt_id)
        saved_dir = previous / "runs" / attempt.display_name if previous else None
        receipt = saved_dir / "completed.json" if saved_dir else None
        if receipt and receipt.is_file():
            old = json.loads(receipt.read_text())
        # Pre-upgrade receipts lack seed_metadata. It is restored from the
        # current plan after checking the original seed ID and MD inputs.
        if (
            old and old.get("completed") and old.get("trajectory_file")
            and all(old.get(k) == v for k, v in attempt.to_dict().items() if k != "seed_metadata")
        ):
            original = Path(old["trajectory_file"])
            if original.is_relative_to(run_dir):
                rel = original.relative_to(run_dir)
                saved = previous / "runs" / attempt.display_name
                if (has_trajectory(saved / rel) and (not old.get("trajectory_sha256")
                        or file_sha256(saved / rel) == old["trajectory_sha256"])):
                    shutil.copytree(saved, run_dir, dirs_exist_ok=True, copy_function=shutil.copyfile)
                    attempts_report.append({**old, "seed_metadata": attempt.seed_metadata})
                    continue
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
            "diagnostic": res.get("diagnostic", {}),
            "failure_reason": str(res.get("failure_reason", "")),
            "trajectory_file": res.get("trajectory_file"),
        }
        if row["completed"] and not has_trajectory(row["trajectory_file"]):
            row.update(completed=False, failure_reason="missing or empty MD trajectory")
        if row["completed"]:
            row["trajectory_sha256"] = file_sha256(row["trajectory_file"])
            atomic_write_json(run_dir / "completed.json", row)
        attempts_report.append(row)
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

    candidates_file = stage_dir / "candidates.xyz"
    candidate_count = write_candidates(candidates_file, attempts_report, ctx.config.sampling.excluded_compositions)
    # Record failure counters for immediate repeated-MD-crash diagnosis,
    # WITHOUT prematurely advancing scenario progression or awarding production_ready
    # certification before selection, labeling, coverage, and evaluation complete!
    failure_checked, diagnosis_needed = update_scenario_progress(
        progress,
        attempts_report,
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
            "candidate_count": candidate_count,
            "diagnosis_needed": diagnosis_needed,
        },
        pause_reason=pause_reason,
        pause_detail=pause_detail,
    )
