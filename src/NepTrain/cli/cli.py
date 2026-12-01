#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/10/24 14:33
# @Author  : 兵
# @email    : 1747193328@qq.com
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import unicodedata
from NepTrain import __version__
from NepTrain.core.config import (
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_STRUCTURES_PER_LABEL_JOB,
    DEFAULT_STRUCTURES_PER_MODEL_JOB,
)


def _print_json(value):
    try:
        payload = json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise SystemExit(
            f"NepTrain: error: cannot serialize stable JSON output: {error}"
        ) from error
    print(payload)


def init_template(args):
    from NepTrain.core.template import init_template as implementation
    return implementation(args)


def run_perturb(args):
    from NepTrain.core.perturb import run_perturb as implementation
    return implementation(args)


def run_select(args):
    from NepTrain.core.select import run_select as implementation
    return implementation(args)


def run_smoke_command(args):
    from dataclasses import asdict

    from NepTrain.core.smoke import run_smoke

    report = run_smoke(
        args.output,
        profile=args.profile,
        seed=args.seed,
        max_selected=args.max_selected,
        force=args.force,
    )
    result = {"protocol": "neptrain.smoke.v1", "smoke": asdict(report)}
    if args.iterations:
        from NepTrain.core.toy_iteration import run_toy_iteration_smoke

        iteration = run_toy_iteration_smoke(
            Path(args.output) / "iteration",
            profile="spin" if args.profile == "recovery" else args.profile,
            generations=args.iterations,
            seed=args.seed,
            max_selected=args.max_selected,
            force=args.force,
        )
        result["iteration"] = asdict(iteration)
    if args.workflow:
        from NepTrain.core.workflow_smoke import run_workflow_smoke

        result["workflow"] = run_workflow_smoke(
            Path(args.output) / "workflow",
            profile="spin" if args.profile == "recovery" else args.profile,
            seed=args.seed,
        )
    _print_json(result)


_STATE_LABELS = {
    "prepared": "Ready to start",
    "running": "Running",
    "waiting": "Waiting",
    "degraded": "Connection issue",
    "paused": "Paused",
    "complete": "Complete",
    "failed": "Failed",
    "rejected": "Acceptance criteria not met",
    "stalled": "Stalled",
    "restarting": "Stage restart in progress",
    "restart_interrupted": "Stage restart interrupted",
    "budget_exhausted": "Sampling budget exhausted",
    "diagnosis_required": "Scenario diagnosis required",
    "coverage_exhausted": "Sampling coverage exhausted",
    "damaged": "Invalid workflow state",
}
_STAGE_LABELS = {
    "train": "Training",
    "validate": "Model check",
    "explore": "Sampling",
    "select": "Selection",
    "label": "Labeling",
    "diagnose": "Diagnostics",
    "merge": "Merge dataset",
    "retrain": "Retraining",
    "evaluate": "Evaluation",
    "update": "Update dataset",
}


def _updated_text(value):
    if not value:
        return "No timestamp"
    try:
        observed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if observed.tzinfo is None:
            observed = observed.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        seconds = max(0, int((now - observed.astimezone(timezone.utc)).total_seconds()))
        if seconds < 5:
            age = "just now"
        elif seconds < 60:
            age = f"{seconds}s ago"
        elif seconds < 3600:
            age = f"{seconds // 60}m ago"
        else:
            age = f"{seconds // 3600}h ago"
        return f"{observed.astimezone().strftime('%H:%M:%S')} ({age})"
    except (TypeError, ValueError):
        return str(value)


def _ps(value):
    return f"{float(value):.4g}"


_MATURITY_LABELS = {
    "untested": "Untested",
    "smoke_passed": "Smoke",
    "short_stable": "Short",
    "long_stable": "Long",
    "production_ready": "Production",
}


def _sampling_cell(cell):
    temperature = f"{float(cell['temperature']):g} K"
    state = cell["state"]
    if state == "pending":
        return f"{temperature} ○ Not started"
    if state == "attempted":
        return f"{temperature} Attempted (completion unverified)"
    labels = {
        "complete": "Trajectories complete",
        "failed": "Failures reported",
        "active": "In progress",
        "collected": "Jobs finished; trajectory checks pending",
    }
    parts = [f"{temperature} {labels.get(state, state)}"]
    if cell.get("total"):
        prefix = "Finished" if cell.get("live") else "Healthy trajectories"
        parts.append(f"{prefix} {cell['completed']}/{cell['total']}")
        for key, label in (
            ("running", "Running"),
            ("waiting", "Queued"),
            ("failed", "Failed"),
            ("unknown", "Unknown state"),
        ):
            if cell.get(key):
                parts.append(f"{label} {cell[key]}")
    if cell.get("live"):
        current, upper = cell.get("current_ps"), cell.get("current_ps_max")
        target, lower = cell.get("target_ps"), cell.get("target_ps_min")
        if current is not None and target is not None:
            progress = (
                _ps(current)
                if upper is None or upper == current
                else f"{_ps(current)}–{_ps(upper)}"
            )
            goal = (
                _ps(target)
                if lower is None or lower == target
                else f"{_ps(lower)}–{_ps(target)}"
            )
            parts.append(
                f"Trajectory progress {progress}/{goal} ps ({cell.get('readable', 1)}/{cell['total']} readable)"
            )
        else:
            parts.append("Trajectory time unavailable")
    levels = [
        _MATURITY_LABELS.get(level, level)
        for level in cell.get("target_levels", [])
        if level != "unknown"
    ]
    if levels:
        parts.append("Target: " + "/".join(levels))
    maturity = cell.get("maturities", {})
    if maturity:
        parts.append(
            "Sampling levels: "
            + ", ".join(
                f"{_MATURITY_LABELS.get(k, k)} {v}" for k, v in maturity.items()
            )
        )
    coverage = cell.get("production_coverage")
    if coverage:
        model = str(cell.get("production_model_sha256") or "Unknown")[:8]
        parts.append(
            f"Production coverage {coverage['verified']}/{coverage['total']} (model {model})"
        )
    return " | ".join(parts)


def _metric_cell(value, previous, *, scale):
    if value is None:
        return "-"
    number = float(value) * scale
    text = f"{number:.4g}"
    if previous is None or float(previous) == 0:
        return text
    change = (float(value) - float(previous)) / abs(float(previous)) * 100
    if abs(change) < 0.5:
        return text
    arrow = "↓" if change < 0 else "↑"
    return f"{text} {arrow}{abs(change):.0f}%"


def _display_width(value):
    return sum(
        2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1
        for character in str(value)
    )


def _table(rows):
    widths = [
        max(_display_width(row[index]) for row in rows)
        for index in range(len(rows[0]))
    ]
    for row in rows:
        print(
            "  ".join(
                str(value) + " " * (widths[index] - _display_width(value))
                for index, value in enumerate(row)
            ).rstrip()
        )


def _generation_state(generation, status):
    state = generation["state"]
    if state == "accepted":
        return "Complete"
    if state == "rejected":
        return "Not met"
    if state == "not_started":
        return "Not started"
    if generation["generation"] == status.generation and status.stage:
        stage = _STAGE_LABELS.get(status.stage, status.stage)
        state = getattr(status, "state", "running")
        suffix = {
            "failed": "Failed",
            "paused": "Paused",
            "degraded": "Connection issue",
            "waiting": "Waiting",
            "stalled": "Stalled",
            "damaged": "Invalid workflow state",
            "prepared": "Pending",
        }.get(state, "Running")
        return f"{stage}: {suffix}"
    return "In progress"


def _print_precision(status, *, details=False):
    acquisition = status.precision_basis != "validation"
    metric_key = "acquisition_rmse" if acquisition else "validation_rmse"
    accepted_key = (
        "acquisition_accepted" if acquisition else "validation_thresholds_met"
    )
    print()
    observed = [
        g
        for g in status.generations
        if any(v is not None for v in g["quality"].get(metric_key, {}).values())
        and g.get("kind") != "finalization"
    ]
    for generation in status.generations:
        if (
            acquisition
            and generation.get("kind") == "finalization"
            and generation["state"] != "not_started"
        ):
            checks = "short MD checks" if "explore" in generation.get("stage_sequence", ()) else "no sampling"
            print(f"G{generation['generation']} Final training: {_generation_state(generation, status)} ({checks})")
    if not observed:
        print(
            "New structure evaluation: No predictions available yet"
            if acquisition
            else "Optional test: No results available yet"
        )
        return
    visible = observed if details else observed[-3:]
    print(
        "Prediction RMSE on new structures (before training on them):"
        if acquisition
        else "Optional test RMSE (diagnostic only):"
    )
    names = [
        (key, title, unit)
        for key, title, unit in (
            ("energy_rmse", "Energy", "meV/atom"),
            ("force_rmse", "Force", "meV/Å"),
            ("virial_rmse", "Virial", "meV/atom"),
            ("mforce_rmse", "Magnetic force", "meV/μB"),
        )
        if any(g["quality"][metric_key].get(key) is not None for g in visible)
    ]
    rows = [
        (
            "Generation",
            "State",
            "New labels",
            *[title for _, title, _ in names],
            "Criteria",
        ),
        ("", "", "", *[unit for _, _, unit in names], ""),
    ]
    previous = {}
    for generation in visible:
        quality = generation["quality"]
        accepted = quality.get(accepted_key)
        rows.append(
            (
                f"G{generation['generation']}",
                _generation_state(generation, status),
                (
                    quality.get("acquisition_count")
                    if quality.get("acquisition_count") is not None
                    else "Unknown"
                ),
                *[
                    _metric_cell(
                        quality[metric_key].get(key),
                        None if acquisition else previous.get(key),
                        scale=1000,
                    )
                    for key, _, _ in names
                ],
                (
                    "Met"
                    if accepted is True
                    else "Not met" if accepted is False else "Not assessed"
                ),
            )
        )
        previous.update(
            {
                key: value
                for key, value in quality[metric_key].items()
                if value is not None
            }
        )
    _table(rows)
    if acquisition:
        print(
            "Each generation evaluates different structures; changes in RMSE alone do not measure model improvement."
        )
    if len(visible) < len(observed):
        print(
            "Showing the latest 3 evaluations. Use --details for the full history and optional test results."
        )


def _print_acceptance(status):
    policy = getattr(status, "convergence_policy", None) or {}
    evaluated = [
        g
        for g in status.generations
        if g["quality"].get("acquisition_count") is not None
    ]
    if not policy or not evaluated:
        return
    latest = evaluated[-1]
    quality = latest["quality"]
    if any(
        str(change.get("field", "")).startswith("workflow.convergence.")
        for change in getattr(status, "pending_config_changes", ())
    ):
        print("\nLatest convergence checks: Edited criteria are pending; stop the controller and resume to apply them.")
        return
    if int(quality.get("acquisition_policy_revision") or 0) != int(
        getattr(status, "convergence_revision", 0)
    ):
        print(
            f"\nLatest convergence checks · G{latest['generation']}: "
            "These results used earlier criteria; the revised criteria "
            "will apply at the next accuracy evaluation."
        )
        return
    if quality.get("acquisition_convergence_basis") == "no_new_labels_after_passing_accuracy":
        print(
            f"\nLatest convergence checks · G{latest['generation']}: "
            "No new accuracy measurement; previous passing evidence and "
            "stable production coverage closed sampling."
        )
        return
    rows = [("Criterion", "Observed", "Required", "Result")]

    def add(label, value, threshold, *, minimum=False, scale=1, unit=""):
        if threshold is None:
            return
        passed = value is not None and (
            value >= threshold if minimum else value <= threshold
        )
        rows.append(
            (
                label,
                "No data" if value is None else f"{value * scale:.4g}{unit}",
                f"{'≥' if minimum else '≤'}{threshold * scale:.4g}{unit}",
                "Not assessed" if value is None else "Met" if passed else "Not met",
            )
        )

    names = {
        "energy": ("Energy", " meV/atom"),
        "force": ("Force", " meV/Å"),
        "virial": ("Virial", " meV/atom"),
        "mforce": ("Magnetic force", " meV/μB"),
    }
    for metric, limit in policy.get("acquisition_max_rmse", {}).items():
        label, unit = names[metric.removesuffix("_rmse")]
        add(
            label + " RMSE",
            quality["acquisition_rmse"].get(metric),
            limit,
            scale=1000,
            unit=unit,
        )
        attempts = quality.get("attempt_metrics", {})
        if attempts:
            worst_id = max(
                attempts,
                key=lambda key: (
                    attempts[key].get(metric)
                    if attempts[key].get(metric) is not None
                    else float("inf")
                ),
            )
            worst = attempts[worst_id].get(metric)
            if worst is None or worst > limit:
                add(
                    f"Worst trajectory {worst_id[:8]} {label} RMSE",
                    worst,
                    limit,
                    scale=1000,
                    unit=unit,
                )
    for metric, limit in policy.get("acquisition_min_r2", {}).items():
        add(
            names[metric.removesuffix("_r2")][0] + " R²",
            quality["acquisition_r2"].get(metric),
            limit,
            minimum=True,
        )
    for key, label in (
        ("element_force_r2", "Worst element"),
        ("condition_force_r2", "Worst condition"),
    ):
        values = quality.get(key, {})
        worst = min(values, key=values.get) if values else None
        add(
            f"{label} {worst or 'Unknown'} force R²",
            values.get(worst),
            policy.get("group_min_force_r2"),
            minimum=True,
        )
    outliers = quality.get("outlier_fraction", {})
    worst = max(outliers, key=outliers.get) if outliers else None
    add(
        f"Outlier fraction {worst or ''}",
        outliers.get(worst),
        policy.get("max_outlier_fraction"),
        scale=100,
        unit="%",
    )
    add(
        "Evaluated new labels",
        quality.get("acquisition_count"),
        policy.get("min_selected", 1),
        minimum=True,
    )
    if quality.get("acquisition_convergence_streak") is not None:
        add(
            "Consecutive passing generations",
            quality["acquisition_convergence_streak"],
            quality.get(
                "acquisition_convergence_required",
                policy.get("consecutive_generations", 1),
            ),
            minimum=True,
        )
    print(f"\nLatest convergence checks · G{latest['generation']}:")
    _table(rows)


def _print_current_progress(status, generation):
    record = next(
        (g for g in status.generations if g["generation"] == generation), None
    )
    if not record:
        return
    print(f"\nGeneration progress · G{generation}:")
    if record.get("kind") == "finalization":
        print("Final training and MD checks" if "explore" in record.get("stage_sequence", ()) else "Final training")
    else:
        completed = record.get("completed_stages", ())
        stages = ("train", "explore", "select", "label", "evaluate", "update")
        if "diagnose" in completed or "merge" in completed or "retrain" in completed:
            stages = (
                "train",
                "explore",
                "select",
                "label",
                "diagnose",
                "merge",
                "retrain",
                "evaluate",
            )
        stages = record.get("stage_sequence", stages)
        cells = []
        for stage in stages:
            label = _STAGE_LABELS[stage]
            if stage in completed:
                label += " ✓"
            elif stage == status.stage and generation == status.generation:
                label = (
                    _generation_state(record, status)
                    if record["state"] != "not_started"
                    else label + ": Pending"
                )
            else:
                label += ": Pending"
            cells.append(label)
        line = ""
        for cell in cells:
            candidate = f"{line} → {cell}" if line else cell
            if _display_width(candidate) > 88 and line:
                print(line + " →")
                line = cell
            else:
                line = candidate
        if line:
            print(line)
    sampling = record.get("sampling", {})
    from NepTrain.core.workflow import _sampling_health_lines
    for line in _sampling_health_lines(sampling):
        print(line)
    parts = []
    for key, label in (
        ("candidate_count", "Candidates"),
        ("candidate_count_after_deduplication", "After deduplication"),
        ("selected_count", "Selected"),
        ("labeled_count", "Labeled"),
    ):
        if sampling.get(key) is not None:
            parts.append(f"{label} {sampling[key]}")
    if parts:
        print(" → ".join(parts))
    if sampling.get("selection_reason"):
        print(f"Selection: {sampling['selection_reason']}")
    training = record.get("training", {})
    before, after = training.get("before_count"), training.get("merged_count")
    if before is not None:
        print(
            f"Training set: {before} → {after} (+{training.get('added_count', 0)})"
            if after is not None
            else f"Training set: {before} structures (new labels not merged yet)"
        )
    progress = getattr(status, "training_progress", None)
    if progress:
        label = "epoch" if progress.get("backend") == "torchnep" else "step"
        print(
            f"Latest training log: {label} {progress['step']:g} | loss {progress['loss']:.4g} | updated {_updated_text(progress['updated_at'])}"
        )
    current_jobs = [job for job in status.jobs if job.get("current")]
    if current_jobs:
        counts = {}
        for job in current_jobs:
            state = str(job["state"]).upper()
            label = {
                "COMPLETED": "Finished",
                "RUNNING": "Running",
                "PENDING": "Queued",
                "QUEUED": "Queued",
                "SUBMITTED": "Queued",
                "FAILED": "Failed",
                "SKIPPED": "Skipped",
                "UNKNOWN": "Unknown",
            }.get(state, state)
            counts[label] = counts.get(label, 0) + 1
        print(
            "Current jobs: "
            + " | ".join(f"{label} {count}" for label, count in counts.items())
            + " (job status only; model accuracy and trajectory checks are separate)"
        )


def _print_reports(status, *, details=False):
    available = [g for g in status.generations if g.get("reports")]
    if not available:
        return
    generation = available[-1]
    reports = generation["reports"]
    labels = {
        "training-parity-train": "Training parity",
        "training-parity-test": "Trainer test parity",
        "acquisition-parity": "New-label parity",
        "selection-pca": "Selection PCA",
        "training": "Training loss",
        "evaluation-parity": "Optional test parity",
    }
    shown = False
    for report in reports:
        name = Path(report["report"]).name.removesuffix("-report.json")
        if not details and name in {"training-parity-test", "evaluation-parity"}:
            continue
        if not shown:
            print(f"\nPlots · G{generation['generation']}:")
            shown = True
        label = labels.get(name, name)
        if report.get("chart"):
            print(f"  {label}: {report['chart']}")
        else:
            reason = report.get("reason") or "No valid data to plot"
            if reason in {
                "no parity series contains finite pairs",
                "no eligible candidate structures",
            }:
                reason = (
                    "No valid predictions for new labels"
                    if name == "acquisition-parity"
                    else (
                        "No eligible candidates"
                        if name == "selection-pca"
                        else "No valid prediction output from the trainer"
                    )
                )
            print(f"  {label}: Not generated ({reason})")


def _compact_job_ids(jobs):
    values = [str(job["job_id"]) for job in jobs if job.get("job_id")]
    if not values:
        return "-"
    unique = list(dict.fromkeys(values))
    if len(unique) == 1:
        return unique[0]
    if all(value.isdigit() for value in unique):
        numbers = sorted(int(value) for value in unique)
        if numbers == list(range(numbers[0], numbers[-1] + 1)):
            return f"{numbers[0]}–{numbers[-1]}"
    preview = ", ".join(unique[:3])
    return preview + (f", … ({len(unique)} total)" if len(unique) > 3 else "")


def _print_job_batches(jobs):
    groups = {}
    for job in jobs:
        key = (
            job.get("generation"),
            job.get("stage") or Path(job["script"]).name,
            job.get("attempt"),
            job.get("target"),
        )
        groups.setdefault(key, []).append(job)
    print()
    print("Job batches:")
    if not groups:
        print("  No jobs recorded")
        return
    state_labels = {
        "COMPLETED": "Complete",
        "RUNNING": "Running",
        "PENDING": "Waiting",
        "SUBMITTED": "Waiting",
        "SUBMITTING": "Waiting",
        "LAUNCHING": "Waiting",
        "QUEUED": "Waiting",
        "NOT_SUBMITTED": "Waiting",
        "FAILED": "Failed",
        "CANCELLED": "Cancelled",
        "CANCELLING": "Cancelling",
        "SKIPPED": "Skipped",
        "UNKNOWN": "Unknown",
    }
    for (generation, stage, attempt, target), batch in groups.items():
        counts = {}
        for job in batch:
            label = state_labels.get(str(job["state"]).upper(), str(job["state"]))
            counts[label] = counts.get(label, 0) + 1
        parts = [f"Jobs: {len(batch)}"]
        ordered_labels = (
            "Complete",
            "Running",
            "Waiting",
            "Failed",
            "Cancelled",
            "Cancelling",
            "Skipped",
            "Unknown",
        )
        for label in ordered_labels:
            if counts.get(label):
                parts.append(f"{label} {counts[label]}")
        known = {
            "Complete",
            "Running",
            "Waiting",
            "Failed",
            "Cancelled",
            "Cancelling",
            "Skipped",
            "Unknown",
        }
        parts.extend(
            f"{label} {count}"
            for label, count in sorted(counts.items())
            if label not in known
        )
        prefix = f"G{generation} " if generation is not None else ""
        if target:
            prefix += f"[{target}] "
        attempt_label = f" {attempt}" if attempt else ""
        print(
            f"  {prefix}{_STAGE_LABELS.get(str(stage), stage)}{attempt_label}: "
            f"{' | '.join(parts)} | Job IDs: {_compact_job_ids(batch)}"
        )


def _print_workflow_status(status, *, show_jobs: bool = True, details: bool = False):
    from NepTrain.core.workflow import _convergence_summary_lines

    state = _STATE_LABELS.get(status.state, status.state)
    generation = status.generation or status.completed_generations
    stage = _STAGE_LABELS.get(status.stage, status.stage) if status.stage else None
    location = (
        f"Generation {generation}/{status.total_generations}"
        if generation
        else f"Generation 0/{status.total_generations}"
    )
    if stage:
        location += f" | {stage}"
    print(f"NepTrain · {status.workflow_id}")
    print(f"Path: {status.project_path}")
    print(f"Status: {state} | {location}")
    if status.state in {
        "degraded",
        "paused",
        "failed",
        "rejected",
        "stalled",
        "restarting",
        "restart_interrupted",
        "budget_exhausted",
        "coverage_exhausted", "diagnosis_required",
        "damaged",
    }:
        print(f"Reason: {status.reason}")

    if getattr(status, "config_error", None):
        print(f"Configuration error: {status.config_error}")
    if status.next_action:
        print(f"Next: {status.next_action}")
    if getattr(status, "integrity_check", None) == "restart_checkpoint":
        return
    pending = getattr(status, "pending_config_changes", ())
    if pending:
        print(f"Pending edits in {Path(status.project_path) / 'project.yaml'}; current settings use the accepted configuration.")
        _print_config_changes(pending, pending=True)
    if getattr(status, "integrity_check", None) == "metadata":
        print("Integrity: metadata checked (use --verify for content hashes).")
    print(
        f"Controller heartbeat: {_updated_text(status.updated_at)} (not a job progress timestamp)"
    )
    observations = [job.get("observed_at") for job in status.jobs if job.get("current")]
    known = [value for value in observations if value]
    if observations:
        print(
            f"Job status: last recorded by controller | oldest check {_updated_text(min(known)) if known else 'unknown'} ({len(known)}/{len(observations)} timestamped)"
        )
    if getattr(status, "convergence_configured", None) is False:
        print(
            "Convergence checks are disabled. Coverage or budget exhaustion does not establish accuracy."
        )
    _print_current_progress(status, generation)
    if status.sampling_routes:
        print()
        print("Sampling progress: ")
        total_failed = 0
        for route in status.sampling_routes:
            print(
                f"  {route['route_id']} | P={route.get('pressure', 0):g} (template pressure units)"
            )
            for cell in route["temperatures"]:
                print("    " + _sampling_cell(cell))
            total_failed += int(route.get("failed", 0))
        if total_failed:
            print(
                f"Trajectories without stable completion: {total_failed}; usable frames and diagnostics retained"
            )

    _print_precision(status, details=details)
    _print_acceptance(status)
    visible_generations = [g for g in status.generations if g["state"] != "not_started"]
    for generation_record in (
        visible_generations if details else visible_generations[-1:]
    ):
        quality = generation_record["quality"]
        checks = quality.get("final_model_checks", ())
        if checks:
            from NepTrain.core.workflow_workspace import final_check_lines
            for line in final_check_lines([c for c in checks if details or not c.get("completed")]):
                print(line)
        test_metrics = quality.get("validation_rmse", {})
        if (
            details
            and status.precision_basis != "validation"
            and any(value is not None for value in test_metrics.values())
        ):
            values = ", ".join(
                f"{label} RMSE={float(test_metrics[key]) * 1000:.4g} {unit}"
                for key, label, unit in (
                    ("energy_rmse", "Energy", "meV/atom"),
                    ("force_rmse", "Force", "meV/Å"),
                    ("virial_rmse", "Virial", "meV/atom"),
                    ("mforce_rmse", "Magnetic force", "meV/μB"),
                )
                if test_metrics.get(key) is not None
            )
            print(
                f"G{generation_record['generation']} Optional test (diagnostic only): {values}"
            )
        for warning in quality.get("validation_warnings", []):
            print(f"Note G{generation_record['generation']}: {warning}")
    decisions = [
        generation
        for generation in status.generations
        if generation["quality"].get("convergence_reasons")
        or generation["quality"].get("generation_disposition")
    ]
    if decisions:
        latest = decisions[-1]
        quality = latest["quality"]
        print()
        if quality.get("workflow_converged"):
            print("Convergence: Sampling criteria met and final training complete.")
        elif quality.get("finalization_pending"):
            print(
                "Convergence: Accuracy and production coverage requirements met; final training is next."
            )
        else:
            print(f"Convergence (G{latest['generation']}): Not yet established")
        if details:
            for route_id, production in quality.get("production_status_by_route", {}).items():
                required = production["minimum_successful_replicas"]
                for temperature, cell in production.get("by_temperature", {}).items():
                    print(
                        f"  · {route_id} / {temperature} K: "
                        f"{cell['verified']}/{cell['total']} scenarios verified "
                        f"({cell['coverage']:.0%}; required ≥{production['minimum_coverage']:.0%}); "
                        f"{required} successful production replicas required per scenario."
                    )
            for reason in quality.get("convergence_reasons", []):
                print(f"  · {reason}")
        else:
            for line in _convergence_summary_lines(quality):
                print(f"  {line}")
            print(
                "  Full convergence details: neptrain workflow status "
                f"{shlex.quote(str(status.project_path))} --details"
            )
    _print_reports(status, details=details)
    if show_jobs:
        print(
            "\nJob states are cached by the controller. Later retries may have resolved earlier failures."
        )
        _print_job_batches(status.jobs)
    if status.notifications:
        notification = status.notifications
        notification_state = {
            "configured": "Configured",
            "ok": "Healthy",
            "degraded": "Delivery issue",
            "disabled": "Disabled",
            "pending": "Pending delivery",
            "retrying": "Retrying delivery",
        }.get(notification["state"], notification["state"])
        print()
        print(
            "Notifications: Feishu | "
            f"{notification_state} | Delivered {notification['delivered']} | "
            f"Pending {notification.get('pending', 0)} | Retrying {notification.get('retrying', 0)} | "
            f"Failed deliveries {notification['failed']}"
        )
        if notification.get("last_success_at"):
            print(f"Last notification delivered: {notification['last_success_at']}")
        if notification.get("last_error"):
            print(f"Last notification delivery error: {notification['last_error']}")
    if status.state in {"failed", "rejected", "stalled", "damaged"}:
        root = Path(status.project_path)
        print(f"Logs: {root / 'logs'}")
        if generation:
            print(f"Generation files: {root / 'generations' / f'{generation:04d}'}")
        failed_jobs = [job for job in status.jobs if str(job["state"]).upper() in {"FAILED", "SKIPPED"}]
        for job in failed_jobs[-3:]:
            if job.get("detail"):
                print(f"  {job.get('stage', '')} / Job {job.get('job_id')}: {job['detail']}")
            if job.get("bundle"):
                print(f"  Job directory (stdout.log / output): {job['bundle']}")
        if status.state in {"failed", "rejected"} and not getattr(status, "config_error", None):
            print(
                "Resolve the error shown in the logs, then resume to retry unfinished stages."
            )
            print(
                "To change structures, templates, or policies, edit the source project and start with a new --output directory."
            )
    result_root = Path(status.project_path) / "results"
    available_results = [result_root / name for name in ("nep.txt", "train.xyz")
                         if (result_root / name).is_file()]
    if available_results:
        print(
            "Results (workflow complete):"
            if status.state == "complete"
            else "Current results (convergence not yet established):"
        )
        for path in available_results:
            print(f"  {path}")
        print(f"Generation reports: {Path(status.project_path) / 'generations'}")


def _print_config_changes(changes, *, pending=False, preview=False):
    if not changes:
        return
    print("Pending configuration changes:" if pending or preview else "Configuration changes applied:")
    for change in changes:
        old = json.dumps(change["before"], ensure_ascii=False)
        new = json.dumps(change["after"], ensure_ascii=False)
        print(f"  {change['field']}: {old} -> {new}")
        if change.get("path"):
            print(f"    File: {change['path']}")
        print(f"    Applies to: {change['applies_to']}")
        if change.get("warning"):
            print(f"    Note: {change['warning']}")


def _print_workflow_control(payload, *, json_output=False):
    if json_output:
        _print_json(payload)
        return
    action = payload.get("action", "")
    labels = {
        "prepare": "Prepared; not started",
        "start": "Started",
        "resume": "Resumed",
        "restart": "Restarted",
        "restart_preview": "Restart preview (no changes made)",
        "repair": "Repaired",
        "noop": "No action needed",
        "stop": "Stopped",
    }
    name = payload.get("workflow_id") or Path(payload.get("project", "workflow")).name
    print(f"NepTrain · {name}")
    if action:
        print(f"Action: {labels.get(action, action)}")
    root = payload.get("project")
    if root:
        print(f"Path: {root}")
    _print_config_changes(payload.get("config_changes", ()), preview=action == "restart_preview")
    if payload.get("config_warning"):
        print(f"Note: {payload['config_warning']}")
    if "total_model_generations" in payload:
        print(
            f"Sampling generation budget: {payload['previous_model_generations']} → "
            f"{payload['total_model_generations']} (+{payload['added_generations']})"
        )
    for key, label in (
        ("reused_stages", "Preserved stages"),
        ("restarted_stages", "Restarted stages"),
    ):
        if key in payload:
            print(f"{label}: {', '.join(payload[key]) or 'none'}")
    if "state" in payload:
        print(f"Workflow state: {payload['state']}")
    if preview := payload.get("initial_sampling"):
        print("First MD wave:")
        for route in preview["routes"]:
            print(
                f"  {route['route']} @ {route['temperature']:g} K: "
                f"{route['structures']} structures × {route['replicas']} replicas = "
                f"{route['trajectories']} trajectories, {route['steps']:,} steps each on {route['target']}"
            )
        print(f"Label limit per generation: {preview['max_selected']} regular + {preview['max_extra_selected']} extra")
        print("Accuracy-based stopping: " + ("enabled" if preview["convergence_enabled"] else "disabled"))
    if payload.get("unconfirmed_jobs"):
        print("Warning: old job exits are unconfirmed. Their results will not be used; old jobs may still consume resources.")
        for job in payload["unconfirmed_jobs"]:
            print(f"  Job {job['execution_id']} / {job['target']}: {job['detail']}")
    if "retried_tasks" in payload:
        collection = "to collect" if action == "restart_preview" else "collected"
        print(
            f"Tasks: {payload.get('preserved_tasks', 0)} preserved, "
            f"{payload.get('collectable_tasks', 0)} {collection}, {payload['retried_tasks']} to resubmit"
        )
    if isinstance(payload.get("current_execution"), dict):
        execution = payload["current_execution"]
        print(
            f"Current jobs: {execution.get('action', '-')}; {execution.get('detail', '')}"
        )
    if "controller_exit_code" in payload:
        print(f"Controller exit code: {payload['controller_exit_code']}")
    if root:
        print(f"Status: neptrain workflow status {shlex.quote(root)} --jobs")
        print(f"Logs: {Path(root) / 'logs'}")
    if payload.get("next_action"):
        print(f"Next: {payload['next_action']}")


def run_project_command(args):
    """Start from either a project YAML file or a prepared workflow."""

    from NepTrain.core.workflow import (
        WorkflowError,
        initial_sampling_summary,
        prepare_workflow,
        start_workflow,
        workflow_status,
    )

    project = Path(args.project).expanduser()
    if args.prepare_only and (getattr(args, "foreground", False) or getattr(args, "poll_interval", None) is not None):
        raise WorkflowError("--prepare-only cannot be combined with --foreground or --poll-interval")
    if project.is_dir():
        invalid = [
            option
            for option, value in (
                ("--initial-training", args.initial_training),
                ("--output", args.output),
                ("--workflow-id", args.workflow_id),
                ("--prepare-only", args.prepare_only),
            )
            if value
        ]
        if invalid:
            raise WorkflowError(
                f"{', '.join(invalid)} can only be used with a project "
                "YAML file"
            )
    else:
        initial_training = args.initial_training
        output = args.output
        if not initial_training or not output:
            from NepTrain.core.config import ConfigError, load_config

            try:
                config, _ = load_config(project)
            except ConfigError as error:
                raise WorkflowError(
                    f"invalid project configuration: {error}"
                ) from error
            value = config.get("training", {}).get("initial_path")
            if value and not initial_training:
                path = Path(value).expanduser()
                initial_training = str(
                    (project.parent / path).resolve()
                    if not path.is_absolute()
                    else path.resolve()
                )
            if not output:
                workflow_id = str(config.get("workflow", {}).get("id") or args.workflow_id or "").strip()
                if workflow_id:
                    output = str((project.parent / workflow_id).resolve())
        if not initial_training or not output:
            raise WorkflowError(
                "starting from a project file requires "
                "training.initial_path (or --initial-training) and "
                "workflow.id (or --output)"
            )
        preparation = prepare_workflow(
            project,
            initial_training,
            output,
            workflow_id=args.workflow_id,
        )
        project = preparation.output_dir
        if args.prepare_only:
            status = workflow_status(project)
            payload = {
                "protocol": "neptrain.workflow-control.v1",
                "workflow_id": preparation.workflow_id,
                "project": str(project),
                "manifest": str(preparation.manifest),
                "action": "prepare" if status.state == "prepared" else "noop",
                "state": status.state,
                "next_action": status.next_action,
            }
            if status.state == "prepared":
                payload["initial_sampling"] = initial_sampling_summary(preparation)
            _print_workflow_control(payload, json_output=getattr(args, "json", False))
            return 0
    result = start_workflow(
        project, foreground=getattr(args, "foreground", False),
        poll_interval=getattr(args, "poll_interval", None),
    )
    payload = _workflow_resume_payload(result)
    _print_workflow_control(payload, json_output=getattr(args, "json", False))
    return payload.get("controller_exit_code", 0)


def run_status_command(args):
    from dataclasses import asdict
    from NepTrain.core.workflow import workflow_status

    status = workflow_status(
        args.project, verify=getattr(args, "verify", False), report_config_errors=True
    )
    if args.json:
        _print_json(
            {
                "protocol": "neptrain.workflow-status.v1",
                **asdict(status),
            }
        )
    else:
        _print_workflow_status(
            status, show_jobs=args.jobs, details=getattr(args, "details", False)
        )


def run_resume_command(args):
    from NepTrain.core.workflow import resume_workflow

    result = resume_workflow(
        args.project, release_scenarios=tuple(args.release_scenario),
        foreground=args.foreground, poll_interval=args.poll_interval,
    )
    payload = _workflow_resume_payload(result)
    _print_workflow_control(payload, json_output=getattr(args, "json", False))
    return result.controller_exit_code or 0


def run_restart_command(args):
    from dataclasses import asdict

    from NepTrain.core.workflow import restart_workflow
    from NepTrain.core.workflow_workspace import WorkflowWorkspace

    result = restart_workflow(
        args.project,
        generation=args.generation,
        from_stage=args.from_stage,
        task_scope=args.tasks,
        dry_run=args.dry_run,
        force=args.force,
        foreground=args.foreground,
        poll_interval=args.poll_interval,
    )
    payload = asdict(result)
    payload["protocol"] = "neptrain.workflow-restart.v1"
    payload["manifest"] = str(result.manifest)
    payload["project"] = str(WorkflowWorkspace.locate(result.manifest).root)
    if result.controller_pid is None:
        payload.pop("controller_pid")
    if result.controller_exit_code is None:
        payload.pop("controller_exit_code")
    _print_workflow_control(payload, json_output=getattr(args, "json", False))
    return result.controller_exit_code or 0


def _workflow_resume_payload(result):
    from dataclasses import asdict
    from NepTrain.core.workflow_workspace import WorkflowWorkspace

    payload = asdict(result)
    payload["protocol"] = "neptrain.workflow-control.v1"
    payload["manifest"] = str(result.manifest)
    payload["project"] = str(WorkflowWorkspace.locate(result.manifest).root)
    if result.controller_pid is not None:
        payload.pop("controller_exit_code", None)
    elif result.controller_exit_code is not None:
        payload.pop("controller_pid", None)
    else:
        payload.pop("controller_pid", None)
        payload.pop("controller_exit_code", None)
    return payload


def run_extend_command(args):
    from NepTrain.core.workflow import extend_workflow, workflow_status

    preparation = extend_workflow(args.project, args.generations)
    budget_change = next(change for change in preparation.config_changes
                         if change["field"] == "workflow.max_model_generations")
    previous_total, total = budget_change["before"], budget_change["after"]
    _print_workflow_control(
        {
            "protocol": "neptrain.workflow-extend.v1",
            "workflow_id": preparation.workflow_id,
            "total_model_generations": total,
            "previous_model_generations": previous_total,
            "added_generations": total - previous_total,
            "config_changes": preparation.config_changes,
            "project": str(preparation.output_dir),
            "next_action": workflow_status(preparation.output_dir).next_action,
        },
        json_output=getattr(args, "json", False),
    )


def run_stop_command(args):
    from NepTrain.core.controller import stop_workflow

    result = stop_workflow(args.project, cancel_jobs=bool(args.cancel_jobs))
    _print_workflow_control(
        {
            "protocol": "neptrain.workflow-stop.v1",
            **result,
            "action": "stop",
        },
        json_output=getattr(args, "json", False),
    )


def run_controller_command(args):
    from NepTrain.core.controller import run_controller

    return run_controller(args.project, poll_interval=args.poll_interval)


def run_stage_worker_command(args):
    from NepTrain.core.execution import run_stage_worker

    return run_stage_worker(args.bundle)


def run_stage_verify_command(args):
    from NepTrain.core.execution import verify_stage_task

    verify_stage_task(args.bundle)
    return 0


def run_stage_verify_many_command(args):
    from NepTrain.core.execution import verify_stage_tasks

    verify_stage_tasks(args.bundles)
    return 0


def _doctor_resource_contract(config, project):
    """Resolve the authoritative resource contract for a labeling Adapter."""

    backend = str(config.get("labeling", {}).get("backend", "vasp"))
    if backend in {"model", "toy"}:
        return None
    labeling = config["labeling"]
    execution = config["execution"]
    target_name = str(execution["stage_targets"]["labeling"])
    target = execution["targets"][target_name]
    resource_root = (
        target.get("labeling_resource_path")
        or labeling.get("resource_path")
    )
    if not resource_root:
        raise ValueError("labeling Adapter has no configured resource root")
    if not target.get("labeling_resource_path"):
        candidate = Path(str(resource_root)).expanduser()
        if not candidate.is_absolute():
            resource_root = str((project.parent / candidate).resolve())
    if backend == "vasp":
        from NepTrain.core.dft.vasp.resources import vasp_resource_files

        manifest = Path(
            str(labeling["potcar_manifest_path"])
        ).expanduser()
        label = "VASP POTCAR"
        records = vasp_resource_files(
            manifest if manifest.is_absolute() else project.parent / manifest
        )
    elif backend == "abacus":
        from NepTrain.core.dft.abacus.resources import abacus_resource_files

        manifest = Path(
            str(labeling["resource_manifest_path"])
        ).expanduser()
        label = "ABACUS pseudopotential/orbital"
        records = abacus_resource_files(
            manifest if manifest.is_absolute() else project.parent / manifest
        )
    else:  # validated schema owns this invariant
        raise ValueError(f"unsupported labeling backend: {backend}")
    return target_name, str(resource_root), label, records


def _doctor_resource_probe(resource_root, records):
    lines = [
        "set -eo pipefail",
        f"resource_root={shlex.quote(str(resource_root))}",
        'case "$resource_root" in "~/"*) '
        'resource_root="$HOME/${resource_root#~/}";; esac',
        'test -d "$resource_root" || { '
        'echo "resource root is missing: $resource_root" >&2; exit 3; }',
        "if command -v sha256sum >/dev/null; then",
        "  file_sha256() { sha256sum \"$1\" | awk '{print $1}'; }",
        "elif command -v shasum >/dev/null; then",
        "  file_sha256() { shasum -a 256 \"$1\" | awk '{print $1}'; }",
        "else",
        '  echo "sha256sum or shasum is required" >&2',
        "  exit 4",
        "fi",
    ]
    for record in records:
        relative = str(record["path"])
        expected = str(record["sha256"])
        lines.extend(
            [
                f"resource_path=\"$resource_root\"/{shlex.quote(relative)}",
                'test -f "$resource_path" || { '
                'echo "resource file is missing: $resource_path" >&2; exit 5; }',
                'actual=$(file_sha256 "$resource_path")',
                f'test "$actual" = {shlex.quote(expected)} || {{ '
                'echo "resource hash mismatch: $resource_path" >&2; exit 6; }',
            ]
        )
    return "\n".join(lines) + "\n"


def _doctor_command_tools(command: str) -> list[str]:
    """Return the launcher and payload executables from a configured command."""

    import shlex

    tokens = shlex.split(command)
    if not tokens:
        return []
    tools = [tokens[0]]
    for token in reversed(tokens[1:]):
        if (
            token.startswith("-")
            or token.replace(".", "", 1).isdigit()
            or ("=" in token and "/" not in token)
        ):
            continue
        if token not in tools:
            tools.append(token)
        break
    return tools


def _doctor_target_requirements(config, target_name, target, *, base_dir=None):
    """Resolve the commands and Python packages used on one project target."""

    execution = config["execution"]
    stage_targets = execution["stage_targets"]
    roles = {
        role
        for role, name in stage_targets.items()
        if str(name) == target_name
    }
    if target_name in {
        str(name)
        for name in execution.get("sampling_route_targets", {}).values()
    }:
        roles.add("sampling")

    tools = []
    packages = []

    def add_command(command):
        tools.extend(_doctor_command_tools(command))

    if target.executor == "slurm":
        tools.extend(["sbatch", "squeue", "sacct"])
    add_command(target.command)
    environment = target.environment
    if "training" in roles:
        backend = str(config["training"]["backend"])
        if backend == "gpumd":
            add_command(environment.get("NEPTRAIN_NEP_COMMAND", "nep"))
        else:
            packages.append("torchnep")
    if "sampling" in roles:
        backend = str(config["md"]["backend"])
        if backend == "gpumd":
            add_command(environment.get("NEPTRAIN_GPUMD_COMMAND", "gpumd"))
        else:
            add_command(environment.get("NEPTRAIN_LMP_COMMAND", "lmp"))
            if (target.cpus_per_task or 1) > 1:
                add_command(environment.get("NEPTRAIN_MPIEXEC", "mpirun"))
    if "labeling" in roles:
        labeling = config["labeling"]
        backend = str(labeling.get("backend", "vasp"))
        if backend == "vasp":
            from NepTrain.core.dft.vasp.io import default_vasp_command

            command = environment.get("NEPTRAIN_VASP_COMMAND")
            if command is None:
                input_file = labeling.get("input_path")
                if input_file is not None:
                    input_file = Path(input_file).expanduser()
                    if not input_file.is_absolute() and base_dir is not None:
                        input_file = Path(base_dir) / input_file
                command = default_vasp_command(input_file)
            add_command(command)
        elif backend == "abacus":
            add_command(
                environment.get(
                    "NEPTRAIN_ABACUS_COMMAND",
                    "mpirun -n 1 abacus",
                )
            )
        elif backend == "model":
            runner = shlex.split(str(labeling["runner"]))
            if runner:
                tools.append(runner[0])
            if len(runner) >= 3 and runner[:2] == [
                "neptrain",
                "model-worker",
            ]:
                if runner[2] == "mace":
                    packages.append("mace.calculators")
                elif runner[2] == "deepmd":
                    packages.append("deepmd.calculator")
                elif runner[2] == "tace":
                    tools.append("tace-eval")
    return (
        sorted(set(tools)),
        sorted(set(packages)),
        sorted(roles),
    )


def _doctor_target_probe(target, tools, packages, setup_path):
    import shlex

    lines = ["set -eo pipefail"]
    if setup_path is not None:
        if setup_path.is_file():
            lines.append(setup_path.read_text(encoding="utf-8"))
        else:
            setup_text = str(setup_path)
            setup_source = (
                f'"$HOME"/{shlex.quote(setup_text[2:])}'
                if setup_text.startswith("~/")
                else shlex.quote(setup_text)
            )
            lines.extend(
                [
                    f"test -r {setup_source} || {{ "
                    f"echo {shlex.quote(f'missing setup script: {setup_path}')} "
                    ">&2; exit 2; }",
                    f"source {setup_source}",
                ]
            )
    for key, value in target.environment.items():
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.extend(["set +e", "status=0"])
    required_tools = [*tools]
    if packages and "python" not in required_tools:
        required_tools.append("python")
    for tool in required_tools:
        lines.append(
            f"command -v {shlex.quote(tool)} >/dev/null || {{ "
            f"echo {shlex.quote(f'missing command: {tool}')} >&2; status=1; }}"
        )
    for package in packages:
        lines.append(
            "python -c "
            + shlex.quote(
                "import importlib, sys; importlib.import_module(sys.argv[1])"
            )
            + " "
            + shlex.quote(package)
            + " >/dev/null 2>&1 || { "
            + f"echo {shlex.quote(f'missing Python package: {package}')} >&2; "
            + "status=1; }"
        )
    lines.append('exit "$status"')
    return "\n".join(lines) + "\n"


def _doctor_run_probe(target, script, *, timeout_message):
    import subprocess

    command = (
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            target.host,
            "bash",
            "-s",
        ]
        if target.host
        else ["bash", "-s"]
    )
    try:
        return subprocess.run(
            command,
            input=script,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            command,
            124,
            stdout="",
            stderr=timeout_message,
        )


def run_doctor(args):
    import importlib.util
    import os
    import shlex
    import shutil
    import subprocess
    import tempfile

    failures = []
    package_status = {}
    config = None
    project = None
    if args.project:
        from NepTrain.core.config import ConfigError, load_config

        project = Path(args.project).expanduser().resolve()
        try:
            config, _ = load_config(project)
        except ConfigError as error:
            raise SystemExit(
                f"NepTrain: error: invalid project configuration: {error}"
            ) from error

    training_backend = (
        args.training_backend
        or (str(config["training"]["backend"]) if config else "gpumd")
    )
    md_backend = (
        args.md_backend
        or (str(config["md"]["backend"]) if config else "gpumd")
    )
    selected_inference = (
        args.inference_backend
        or (
            str(config["md"].get("inference_backend", "auto"))
            if config
            else "cpu"
        )
    )
    print(
        "CHECK "
        f"training={training_backend} md={md_backend} "
        f"inference={selected_inference}"
    )

    for package in ("nep_adapters", "ase"):
        available = importlib.util.find_spec(package) is not None
        package_status[package] = available
        print(f"{'OK' if available else 'FAIL'} package {package}")
        if not available:
            failures.append(package)

    model_info = None
    if config is not None:
        from NepTrain.core.project_checks import check_project_inputs

        print("Project checks (FAIL requires a fix; WARN is advisory):")
        for level, detail in check_project_inputs(config, project.parent):
            print(f"{level} {detail}")
            if level == "FAIL":
                failures.append(detail)
        from NepTrain.core.execution import ExecutionTarget

        checked_config = {
            **config,
            "training": {
                **config["training"],
                "backend": training_backend,
            },
            "md": {
                **config["md"],
                "backend": md_backend,
                "inference_backend": selected_inference,
            },
        }
        try:
            resource_contract = _doctor_resource_contract(config, project)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            resource_contract = None
            failures.append("labeling resource contract")
            print(f"FAIL Labeling resource manifest: {error}")
            print(
                "  Fill in the required elements, file paths, and actual SHA256 hashes in the manifest; see the example for your backend."
            )
        labeling = config.get("labeling", {})
        labeling_backend = str(labeling.get("backend", "vasp"))
        if labeling_backend == "model":
            teacher = Path(str(labeling["model_path"])).expanduser()
            if not teacher.is_absolute():
                teacher = (project.parent / teacher).resolve()
            available = teacher.is_file()
            print(f"{'OK' if available else 'FAIL'} teacher model {teacher}")
            if not available:
                failures.append(f"teacher model {teacher}")
        resolved_targets = {}
        for name, raw_target in config["execution"]["targets"].items():
            value = dict(raw_target)
            raw_setup = value.get("setup_script")
            setup_path = None
            if raw_setup:
                setup_text = str(raw_setup)
                candidate = Path(setup_text).expanduser()
                local_candidate = (
                    (project.parent / candidate).resolve()
                    if not candidate.is_absolute()
                    else candidate
                )
                if local_candidate.is_file():
                    value["setup_script"] = str(local_candidate)
                    setup_path = local_candidate
                else:
                    setup_path = Path(setup_text)
            target = ExecutionTarget.from_mapping(str(name), value)
            resolved_targets[str(name)] = target
            try:
                tools, packages, roles = _doctor_target_requirements(
                    checked_config,
                    str(name),
                    target,
                    base_dir=project.parent,
                )
                probe = _doctor_target_probe(
                    target,
                    tools,
                    packages,
                    setup_path,
                )
                completed = _doctor_run_probe(
                    target,
                    probe,
                    timeout_message="probe timed out after 30s",
                )
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                failures.append(f"execution target {name}")
                print(f"FAIL execution target {name}: {error}")
                print(
                    "  Check this target's setup_script, command, host, and labeling inputs, then rerun doctor."
                )
                continue
            available = completed.returncode == 0
            location = target.host or "local"
            role_text = ",".join(roles) if roles else "unused"
            print(
                f"{'OK' if available else 'FAIL'} execution target {name} "
                f"({target.executor} on {location}; roles={role_text})"
            )
            if not available:
                failures.append(f"execution target {name}")
                detail = (completed.stderr or completed.stdout).strip()
                if detail:
                    print(f"  {detail}")
        if resource_contract is not None:
            target_name, resource_root, label, records = resource_contract
            target = resolved_targets[target_name]
            completed = _doctor_run_probe(
                target,
                _doctor_resource_probe(resource_root, records),
                timeout_message="resource probe timed out after 30s",
            )
            available = completed.returncode == 0
            location = target.host or "local"
            print(
                f"{'OK' if available else 'FAIL'} {label} resources "
                f"on {target_name} ({location})"
            )
            if not available:
                failures.append(f"{label} resources on {target_name}")
                detail = (completed.stderr or completed.stdout).strip()
                if detail:
                    print(f"  {detail}")
    else:
        if training_backend == "torchnep":
            available = importlib.util.find_spec("torchnep") is not None
            print(f"{'OK' if available else 'FAIL'} package torchnep")
            if not available:
                failures.append("torchnep")
        else:
            for tool in _doctor_command_tools(
                os.environ.get("NEPTRAIN_NEP_COMMAND", "nep")
            ):
                available = shutil.which(tool) is not None
                print(f"{'OK' if available else 'FAIL'} GPUMD trainer {tool}")
                if not available:
                    failures.append(tool)
        if md_backend == "gpumd":
            for tool in _doctor_command_tools(
                os.environ.get("NEPTRAIN_GPUMD_COMMAND", "gpumd")
            ):
                available = shutil.which(tool) is not None
                print(f"{'OK' if available else 'FAIL'} GPUMD MD {tool}")
                if not available:
                    failures.append(tool)

    if args.model and package_status["nep_adapters"]:
        from nep_adapters import inspect_model
        from NepTrain.core.nep.calculator import resolve_backend

        model_info = inspect_model(args.model)
        selected_inference = resolve_backend(args.model, selected_inference)
        print(
            f"OK model type={model_info.model_type} elements={','.join(model_info.elements)} "
            f"backend={selected_inference}"
        )
    if config is None and md_backend == "lammps":
        lmp_tokens = shlex.split(args.lmp)
        executable = shutil.which(lmp_tokens[0]) if lmp_tokens else None
        print(f"{'OK' if executable else 'FAIL'} LAMMPS executable {args.lmp}")
        if not executable:
            failures.append("lammps")
        else:
            probe_command = [*lmp_tokens, "-h"]
            try:
                completed = subprocess.run(
                    probe_command,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except subprocess.TimeoutExpired:
                completed = subprocess.CompletedProcess(
                    probe_command,
                    124,
                    stdout="",
                    stderr="LAMMPS help probe timed out after 30s",
                )
            help_text = completed.stdout + completed.stderr
            pair = "nep/gpu/kk" if selected_inference == "cuda" else "nep/cpu"
            pair_available = pair in help_text
            print(f"{'OK' if pair_available else 'FAIL'} LAMMPS pair style {pair}")
            if not pair_available:
                failures.append(pair)
    if (
        config is None
        and args.structure
        and args.model
        and md_backend == "lammps"
        and not failures
    ):
        from NepTrain.core.xyz import read_atoms
        from NepTrain.core.md import MdRequest, run_md

        atoms = read_atoms(args.structure, index=0)
        spin = bool(model_info and model_info.supports("spin"))
        with tempfile.TemporaryDirectory(prefix="neptrain-doctor-") as directory:
            root = Path(directory)
            run_md(
                MdRequest(
                    atoms=atoms,
                    model_file=Path(args.model),
                    output_dir=root / "run",
                    output_file=root / "trajectory.xyz",
                    temperature=300,
                    spin_temperature=300 if spin else None,
                    steps=1,
                    timestep=0.0001,
                    spin=spin,
                    inference_backend=selected_inference,
                    lmp_command=args.lmp,
                    mpiexec=args.mpiexec,
                    mpi_ranks=args.mpi_ranks,
                ),
                "lammps",
            )
        print(f"OK real LAMMPS smoke at mpi_ranks={args.mpi_ranks}")
    if config is not None:
        feishu = config.get("notifications", {}).get("feishu", {})
        if feishu:
            from NepTrain.core.notifications import doctor_probe

            workflow_id = str(
                config.get("workflow", {}).get("id") or project.stem
            )
            result = doctor_probe(
                feishu,
                workflow_id=workflow_id,
                project_path=project,
            )
            print(
                f"{'OK' if result.ok else 'FAIL'} Feishu webhook "
                "signature and delivery"
            )
            if not result.ok:
                failures.append("Feishu webhook")
                print(f"  {result.detail}")
    if failures:
        print(
            f"Project check failed: {len(failures)} issues require a fix. Follow the guidance above, then rerun doctor."
        )
        raise SystemExit("Doctor failed: " + ", ".join(failures))
    print("Doctor completed successfully.")

def build_perturb(subparsers):
    parser = subparsers.add_parser(
        "perturb",
        help="Generate perturbed structures.",
    )
    parser.set_defaults(func=run_perturb)
    parser.add_argument(
        "model_path",
        help="Structure file or directory containing XYZ/VASP structures.",
    )
    parser.add_argument(
        "--num",
        "-n",
        type=int,
        default=20,
        help="Number of perturbations generated per input structure.",
    )
    parser.add_argument(
        "--cell-perturbation",
        "--cell",
        "-c",
        dest="cell_pert_fraction",
        type=float,
        default=0.03,
        help="Maximum cell deformation fraction, default 0.03.",
    )
    parser.add_argument(
        "--max-displacement",
        "--distance",
        "-d",
        type=float,
        dest="max_displacement",
        default=0.1,
        help="Maximum Cartesian displacement amplitude in Å, default 0.1.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible perturbations, default 42.",
    )
    parser.add_argument(
        "--out",
        "-o",
        dest="out_file_path",
        default="./perturb.xyz",
        help="Output extxyz path, default ./perturb.xyz.",
    )
    parser.add_argument(
        "--append",
        "-a",
        action="store_true",
        help="Append to an existing output file.",
    )

def build_doctor(subparsers):
    parser = subparsers.add_parser("doctor", help="Check selected runtime capabilities.")
    parser.set_defaults(func=run_doctor)
    parser.add_argument(
        "--training-backend",
        choices=["gpumd", "torchnep"],
        help="Override project training.backend; default gpumd without --project.",
    )
    parser.add_argument(
        "--md-backend",
        choices=["gpumd", "lammps"],
        help="Override project md.backend; default gpumd without --project.",
    )
    parser.add_argument(
        "--inference-backend",
        choices=["auto", "cpu", "cuda"],
        help=(
            "Override project md.inference_backend; default cpu without "
            "--project."
        ),
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--structure", default=None)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--mpi-ranks", type=int, default=1)
    parser.add_argument(
        "--project",
        default=None,
        help="Check every execution target in a project YAML.",
    )

def build_smoke(subparsers):
    parser = subparsers.add_parser(
        "smoke",
        help="Run the deterministic Toy Teacher workflow-development smoke.",
    )
    parser.set_defaults(func=run_smoke_command)
    parser.add_argument(
        "--profile", choices=["ordinary", "spin", "recovery"], default="ordinary"
    )
    parser.add_argument("--output", default="./outputs/smoke")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--max-selected", type=int, default=8)
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="Also run a resumable progressive Toy workflow for this many generations.",
    )
    parser.add_argument(
        "--workflow",
        action="store_true",
        help="Also run the fixed active-learning decision/recovery suite with deterministic backend doubles (no real MD or DFT).",
    )
    parser.add_argument("--force", action="store_true")


def build_select(subparsers):
    parser_select = subparsers.add_parser(
        "select",
        help="Select structures manually with the production FPS policy.",
    )
    parser_select.set_defaults(func=run_select)

    parser_select.add_argument(
        "trajectory_paths",
        nargs="+",
        help="Candidate extxyz trajectory files.",
    )
    parser_select.add_argument(
        "--base",
        "-base",
        help="Optional reference extxyz dataset used to warm-start FPS.",
    )
    parser_select.add_argument(
        "--nep",
        "-nep",
        help="NEP model used for descriptors; without it SOAP is used.",
    )
    parser_select.add_argument(
        "--backend",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="NEPAdapters descriptor backend, default auto.",
    )
    parser_select.add_argument(
        "--descriptor-reduction",
        choices=("global_mean", "elementwise_mean_std"),
        default="global_mean",
        help=(
            "Structure descriptor reduction: historical global_mean or "
            "element-preserving elementwise_mean_std."
        ),
    )
    parser_select.add_argument(
        "--max-selected",
        "-max",
        type=int,
        default=20,
        help="Maximum number of selected structures, default 20.",
    )
    parser_select.add_argument(
        "--min-novelty",
        "--min-distance",
        "--min_distance",
        "-d",
        type=float,
        dest="min_novelty",
        default=0.01,
        help="Strict normalized descriptor novelty threshold, default 0.01.",
    )
    parser_select.add_argument(
        "--filter",
        "-f",
        type=float,
        const=0.6,
        nargs="?",
        default=False,
        help="Reject short bonds using this covalent-radius coefficient.",
    )
    parser_select.add_argument(
        "--rejected-out",
        help="Optional extxyz output for structures rejected by --filter.",
    )
    parser_select.add_argument(
        "--out",
        "-o",
        dest="out_file_path",
        default="./selected.xyz",
        help="Selected extxyz output, default ./selected.xyz.",
    )
    parser_select.add_argument(
        "--report",
        help="Selection JSON report; defaults beside --out.",
    )

    group = parser_select.add_argument_group("SOAP parameters")
    group.add_argument("--r-cut", "--r_cut", "-r", type=float, default=6.0)
    group.add_argument("--n-max", "--n_max", "-n", type=int, default=8)
    group.add_argument("--l-max", "--l_max", "-l", type=int, default=6)

def _print_manual_status(value, *, json_output=False):
    if json_output:
        _print_json(value)
        return
    kind = value.get("kind")
    operation_id = value.get("operation_id")
    if kind or operation_id:
        task = str(kind or "task")
        if operation_id:
            task += f" ({operation_id})"
        print(f"Task: {task}")
    labels = (
        ("state", "State"),
        ("scheduler_state", "Scheduler"),
        ("job_id", "Job"),
        ("run_directory", "Run directory"),
        ("remote_directory", "Remote directory"),
        ("result", "Result"),
        ("reason", "Reason"),
    )
    for key, label in labels:
        item = value.get(key)
        if item not in (None, "", [], {}):
            print(f"{label}: {item}")
    completed = value.get("completed")
    total = value.get("total")
    if completed is not None and total is not None:
        print(f"Progress: {completed}/{total}")
    errors = value.get("errors")
    if errors:
        print("Errors:")
        for error in errors:
            if isinstance(error, dict):
                index = error.get("index")
                prefix = "collection" if index is None else f"job {index}"
                print(f"- {prefix}: {error.get('error', '')}")
            else:
                print(f"- {error}")
    logs = value.get("logs")
    if logs:
        print("Logs:")
        for log in logs:
            print(f"- {log}")
    run_directory = value.get("run_directory")
    state = str(value.get("state", "")).lower()
    next_action = value.get("next_action")
    if next_action:
        print(f"Next: {next_action}")
    elif run_directory and state in {"prepared", "submitted", "running", "unknown"}:
        print(f"Next: neptrain task wait {shlex.quote(str(run_directory))}")


def _manual_project(project):
    if not project:
        return {}, Path.cwd()
    from NepTrain.core.config import load_config

    path = Path(project).expanduser().resolve()
    config, _ = load_config(path)
    return config, path.parent


def _project_path(base, value):
    if value is None:
        return None
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def _manual_sampling_route(project, base, route_id):
    from NepTrain.core.manual import ManualTaskError

    if not project:
        if route_id:
            raise ManualTaskError("--route requires --project")
        return None
    routes = list(project.get("sampling", {}).get("routes") or [])
    if route_id:
        matches = [route for route in routes if route.get("id") == route_id]
        if not matches:
            available = ", ".join(str(route.get("id")) for route in routes)
            raise ManualTaskError(
                f"unknown sampling route {route_id!r}; available routes: {available}"
            )
        selected = dict(matches[0])
    elif len(routes) == 1:
        selected = dict(routes[0])
    else:
        raise ManualTaskError(
            "project defines multiple sampling routes; select one with --route"
        )
    selected["template_path"] = _project_path(base, selected["template_path"])
    return selected


def run_manual_train_command(args):
    from NepTrain.core.manual import (
        prepare_training,
        submit_operation,
        target_from_project,
    )

    project, base = _manual_project(args.project)
    settings = project.get("training", {})
    target = target_from_project(args.project, args.target, route="training")
    operation = prepare_training(
        args.input,
        backend=args.backend or settings.get("backend", "torchnep"),
        config_file=args.config
        or _project_path(base, settings.get("config_path"))
        or "./nep.in",
        output=args.output,
        workdir=args.workdir,
        target=target,
        test_file=args.test or _project_path(base, settings.get("test_path")),
        restart_file=args.restart,
        device=args.device or settings.get("device", "cuda"),
        torch_backend=args.torch_backend
        or settings.get("torch_backend", "auto"),
        precision=args.precision or settings.get("precision", "float32"),
        use_compile=(
            args.use_compile
            if args.use_compile is not None
            else bool(settings.get("use_compile", False))
        ),
        seed=args.seed if args.seed is not None else int(settings.get("seed", 20260723)),
        force=args.force,
    )
    _print_manual_status(
        submit_operation(
            operation, wait=args.wait, poll_interval=args.poll_interval
        ),
        json_output=args.json,
    )


def run_manual_md_command(args):
    from NepTrain.core.manual import (
        prepare_md,
        submit_operation,
        target_from_project,
    )

    project, base = _manual_project(args.project)
    settings = project.get("md", {})
    sampling = project.get("sampling", {})
    candidate_pool = sampling.get("candidate_pool", {})
    route = _manual_sampling_route(project, base, args.route)
    route_id = None if route is None else str(route["id"])
    target = target_from_project(
        args.project,
        args.target,
        route="sampling",
        sampling_route_id=route_id,
    )
    conditions = dict((route or {}).get("conditions") or {})
    from NepTrain.core.sampling_route import normalized_progression

    progression = normalized_progression((route or {}).get("progression"))
    operation = prepare_md(
        args.input,
        backend=args.backend or settings.get("backend", "lammps"),
        model_file=args.model,
        temperatures=(
            args.temperature
            if args.temperature is not None
            else conditions.get("temperature_path", [300.0])
        ),
        output=args.output,
        workdir=args.workdir,
        target=target,
        steps=(
            args.steps
            if args.steps is not None
            else progression["steps"][args.maturity]
        ),
        seed=(
            getattr(args, "seed", None)
            if getattr(args, "seed", None) is not None
            else int(project.get("workflow", {}).get("seed", 12345))
        ),
        pressure=(
            args.pressure
            if args.pressure is not None
            else float(conditions.get("pressure", 0.0))
        ),
        ensemble=args.ensemble or "nvt",
        template_path=args.template or (route or {}).get("template_path"),
        spin=args.spin
        if args.spin is not None
        else bool(settings.get("spin", False)),
        spin_temperature=args.spin_temperature
        if args.spin_temperature is not None
        else None,
        inference_backend=args.inference_backend
        or settings.get("inference_backend", "auto"),
        lmp=args.lmp or "lmp",
        mpiexec=args.mpiexec or "mpirun",
        mpi_ranks=args.mpi_ranks
        if args.mpi_ranks is not None
        else 1,
        pre_failure_frames=(
            args.pre_failure_frames
            if args.pre_failure_frames is not None
            else int(candidate_pool.get("pre_failure_frames", 2))
        ),
        bad_tail_frames=(
            args.bad_tail_frames
            if args.bad_tail_frames is not None
            else int(candidate_pool.get("bad_tail_frames", 1))
        ),
        health=dict(candidate_pool.get("health") or {}),
        max_concurrent=(
            args.max_concurrent
            if args.max_concurrent is not None
            else DEFAULT_MAX_CONCURRENT
        ),
        force=args.force,
    )
    _print_manual_status(
        submit_operation(
            operation, wait=args.wait, poll_interval=args.poll_interval
        ),
        json_output=args.json,
    )


def run_manual_label_command(args):
    from NepTrain.core.manual import (
        prepare_labeling,
        submit_operation,
        target_from_project,
    )

    project, base = _manual_project(args.project)
    settings = project.get("labeling", {})
    target = target_from_project(args.project, args.target, route="labeling")
    if args.resources is not None:
        resource_dir = args.resources
    elif target.labeling_resource_path:
        resource_dir = None
    else:
        resource_dir = _project_path(base, settings.get("resource_path"))
    if args.kspacing is not None:
        kpoint_mode = "kspacing"
        kspacing = args.kspacing
    elif args.ka is not None:
        kpoint_mode = "kpoints"
        kspacing = None
    else:
        kpoint_mode = settings.get("kpoint_mode", "auto")
        kspacing = (
            settings.get("kspacing")
            if kpoint_mode == "kspacing"
            else None
        )
    raw_ka = args.ka if args.ka is not None else settings.get("kpoints", [1, 1, 1])
    if isinstance(raw_ka, int):
        ka = [raw_ka, raw_ka, raw_ka]
    else:
        ka = list(raw_ka)
        if len(ka) == 1:
            ka *= 3
    backend = args.backend or settings.get("backend", "vasp")
    operation = prepare_labeling(
        args.input,
        backend=backend,
        output=args.output,
        workdir=args.workdir,
        target=target,
        input_file=args.dft_input
        or _project_path(base, settings.get("input_path")),
        resource_dir=resource_dir,
        resource_manifest=(
            (
                args.potcar_manifest
                or _project_path(base, settings.get("potcar_manifest_path"))
            )
            if backend == "vasp"
            else (
                args.resource_manifest
                or _project_path(base, settings.get("resource_manifest_path"))
            )
        ),
        n_cpu=args.cpus,
        use_gamma=(
            args.gamma
            if args.gamma is not None
            else bool(settings.get("gamma_centered", False))
        ),
        kpoint_mode=kpoint_mode,
        constrained_elements=settings.get("constrained_elements"),
        hubbard=settings.get("hubbard"),
        kspacing=kspacing,
        ka=ka,
        structures_per_job=(
            args.structures_per_job
            if args.structures_per_job is not None
            else int(
                settings.get(
                    "structures_per_job",
                    DEFAULT_STRUCTURES_PER_MODEL_JOB
                    if backend == "model"
                    else DEFAULT_STRUCTURES_PER_LABEL_JOB,
                )
            )
        ),
        max_concurrent=(
            args.max_concurrent
            if args.max_concurrent is not None
            else int(
                settings.get("max_concurrent", DEFAULT_MAX_CONCURRENT)
            )
        ),
        teacher_profile=args.teacher_profile or "ordinary",
        model_file=args.model
        or _project_path(base, settings.get("model_path")),
        model_name=args.model_name or settings.get("model_name"),
        runner=args.runner or settings.get("runner"),
        device=args.device or settings.get("device", "cuda"),
        precision=args.precision
        or settings.get("precision", "float32"),
        force=args.force,
    )
    _print_manual_status(
        submit_operation(
            operation, wait=args.wait, poll_interval=args.poll_interval
        ),
        json_output=args.json,
    )


def run_task_command(args):
    from NepTrain.core.manual import (
        cancel_operation,
        load_operation,
        operation_logs,
        refresh_operation,
        retry_failed,
        wait_operation,
    )

    operation = load_operation(args.run)
    if args.task_action == "status":
        value = refresh_operation(operation)
    elif args.task_action == "wait":
        value = wait_operation(operation, poll_interval=args.poll_interval)
    elif args.task_action == "retry":
        value = retry_failed(operation)
    elif args.task_action == "cancel":
        value = cancel_operation(operation)
    elif args.task_action == "logs":
        value = {
            "protocol": "neptrain.manual-logs.v1",
            "operation_id": operation.operation_id,
            "kind": operation.kind,
            "run_directory": str(operation.root),
            "logs": operation_logs(operation),
        }
    else:  # pragma: no cover - argparse owns this invariant
        raise ValueError(args.task_action)
    _print_manual_status(value, json_output=args.json)


def run_manual_worker_command(args):
    from NepTrain.core.manual import run_manual_worker

    return run_manual_worker(args.run, args.index)


def run_model_worker_command(args):
    from NepTrain.core.labeling.interface import LabelingError

    try:
        if args.adapter == "mace":
            from NepTrain.runners.mace import label_frames

            label_frames(
                args.model,
                args.input,
                args.output,
                device=args.device,
                precision=args.precision,
            )
        elif args.adapter == "deepmd":
            from NepTrain.runners.deepmd import label_frames

            label_frames(
                args.model,
                args.input,
                args.output,
                device=args.device,
                precision=args.precision,
                head=args.head,
            )
        else:
            from NepTrain.runners.tace import label_frames

            label_frames(
                args.model,
                args.input,
                args.output,
                device=args.device,
                precision=args.precision,
                fidelity_index=args.fidelity_index,
            )
    except (OSError, RuntimeError, ValueError) as error:
        raise LabelingError(str(error)) from error
    return 0


def run_spin_migration_command(args):
    from NepTrain.core.spin import migrate_spin_dataset

    result = migrate_spin_dataset(
        args.input,
        args.output,
        force=args.force,
    )
    if args.json:
        _print_json(result)
    else:
        print(
            f"Migrated {result['spin_frames']}/{result['frames']} spin frames "
            f"to {result['output']}"
        )
        print(f"Removed legacy fields: {result['legacy_fields_removed']}")


def _add_execution_options(parser):
    parser.add_argument(
        "--project",
        help="Schema-v8 project providing reusable execution targets.",
    )
    parser.add_argument("--target", help="Execution target name from project.yaml.")
    parser.add_argument("--workdir", help="Durable run directory.")
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for submitted Slurm work and publish the final result.",
    )
    parser.add_argument("--poll-interval", type=float, default=10.0)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the machine-readable task record.",
    )


def _parse_ka(value):
    values = [item.strip() for item in str(value).split(",")]
    if len(values) == 1:
        values *= 3
    if len(values) != 3 or any(not item.isdigit() for item in values):
        raise argparse.ArgumentTypeError("--ka must be one integer or x,y,z")
    return [int(item) for item in values]


def build_manual_train(subparsers):
    parser = subparsers.add_parser(
        "train", help="Train one NEP model locally or on a configured target."
    )
    parser.set_defaults(func=run_manual_train_command)
    parser.add_argument("input", help="Labeled training extxyz.")
    parser.add_argument("--backend", choices=["gpumd", "torchnep"])
    parser.add_argument("--config")
    parser.add_argument("--test")
    parser.add_argument("--restart")
    parser.add_argument("--device")
    parser.add_argument("--torch-backend", choices=["auto", "loop", "bmm"])
    parser.add_argument("--precision", choices=["float32", "float64"])
    parser.add_argument(
        "--compile",
        dest="use_compile",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", "-o", default="./nep.txt")
    parser.add_argument("--force", action="store_true")
    _add_execution_options(parser)


def build_manual_md(subparsers):
    parser = subparsers.add_parser(
        "md", help="Run GPUMD or LAMMPS over structures and temperatures."
    )
    parser.set_defaults(func=run_manual_md_command)
    parser.add_argument("input", help="Structure file, extxyz, or directory.")
    parser.add_argument("--backend", choices=["gpumd", "lammps"])
    parser.add_argument("--model", default="./nep.txt")
    parser.add_argument("--temperature", type=float, nargs="+")
    parser.add_argument("--pressure", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ensemble", choices=["nve", "nvt", "npt"])
    parser.add_argument("--template", help="MD input template, required for GPUMD spin MD.")
    parser.add_argument(
        "--route",
        help=(
            "Sampling route whose template, conditions, progression, and "
            "route-specific target provide defaults."
        ),
    )
    parser.add_argument(
        "--maturity",
        choices=[
            "smoke_passed",
            "short_stable",
            "long_stable",
            "production_ready",
        ],
        default="smoke_passed",
        help="Route progression level used when --steps is omitted.",
    )
    parser.add_argument(
        "--spin", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--spin-temperature", type=float)
    parser.add_argument("--inference-backend", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lmp")
    parser.add_argument("--mpiexec")
    parser.add_argument("--mpi-ranks", type=int)
    parser.add_argument("--pre-failure-frames", type=int)
    parser.add_argument("--bad-tail-frames", type=int)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--output", "-o", default="./trajectory.xyz")
    parser.add_argument("--force", action="store_true")
    _add_execution_options(parser)


def build_manual_label(subparsers):
    parser = subparsers.add_parser(
        "label",
        aliases=["dft"],
        help=(
            "Label structures with VASP, ABACUS, a teacher model, or the "
            "development Adapter."
        ),
    )
    parser.set_defaults(func=run_manual_label_command)
    parser.add_argument("input", help="Structure file, extxyz, or directory.")
    parser.add_argument(
        "--backend",
        choices=["vasp", "abacus", "model", "toy"],
    )
    parser.add_argument("--teacher-profile", choices=["ordinary", "spin"])
    parser.add_argument("--input-file", dest="dft_input")
    parser.add_argument("--resources")
    parser.add_argument(
        "--potcar-manifest",
        help=(
            "Local JSON manifest pinning each VASP POTCAR path, SHA256, "
            "TITEL, family, and release."
        ),
    )
    parser.add_argument(
        "--resource-manifest",
        help=(
            "Local JSON manifest pinning ABACUS pseudopotential and orbital "
            "paths and SHA256 values."
        ),
    )
    parser.add_argument("--cpus", type=int)
    parser.add_argument(
        "--gamma", action=argparse.BooleanOptionalAction, default=None
    )
    kpoints = parser.add_mutually_exclusive_group()
    kpoints.add_argument("--kspacing", type=float)
    kpoints.add_argument("--ka", type=_parse_ka)
    parser.add_argument("--structures-per-job", type=int)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--model", help="Fine-tuned teacher model file.")
    parser.add_argument(
        "--model-name",
        help="Stable teacher family/name recorded in label provenance.",
    )
    parser.add_argument(
        "--runner",
        help=(
            "Installed runner command implementing the NepTrain model-label "
            "protocol."
        ),
    )
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--precision", choices=["float32", "float64"])
    parser.add_argument("--output", "-o", default="./labeled.xyz")
    parser.add_argument("--force", action="store_true")
    _add_execution_options(parser)


def build_task_commands(subparsers):
    parser = subparsers.add_parser(
        "task", help="Inspect and control a detached manual step."
    )
    actions = parser.add_subparsers(dest="task_action", required=True)
    action_help = {
        "status": "Refresh scheduler state and collect completed results.",
        "logs": "List scheduler log files for the run.",
        "retry": "Resubmit only failed Slurm array elements.",
        "cancel": "Cancel the active Slurm job for the run.",
    }
    for name, help_text in action_help.items():
        command = actions.add_parser(name, help=help_text)
        command.set_defaults(func=run_task_command)
        command.add_argument("run", help="Manual run directory.")
        command.add_argument("--json", action="store_true")
    wait = actions.add_parser(
        "wait", help="Wait until the run completes, fails, or is cancelled."
    )
    wait.set_defaults(func=run_task_command)
    wait.add_argument("run", help="Manual run directory.")
    wait.add_argument("--poll-interval", type=float, default=10.0)
    wait.add_argument("--json", action="store_true")


def build_data_commands(subparsers):
    parser = subparsers.add_parser(
        "data",
        help="Validate or explicitly migrate scientific dataset contracts.",
    )
    actions = parser.add_subparsers(dest="data_action", required=True)
    migrate = actions.add_parser(
        "migrate-spin",
        help="Rewrite legacy spins/mforces aliases to spin/mforce atomically.",
    )
    migrate.set_defaults(func=run_spin_migration_command)
    migrate.add_argument("input")
    migrate.add_argument("output")
    migrate.add_argument("--force", action="store_true")
    migrate.add_argument("--json", action="store_true")


def build_workflow_commands(subparsers):
    parser = subparsers.add_parser(
        "workflow", help="Prepare and control an automated active-learning workflow."
    )
    actions = parser.add_subparsers(dest="workflow_action", required=True)
    init = actions.add_parser("init", help="Create a strict schema-v8 project.")
    init.set_defaults(func=init_template)
    init.add_argument("--profile", choices=["local", "slurm"], default="slurm")
    init.add_argument("--ensemble", choices=["npt", "nvt"], default="npt")
    init.add_argument("--spin", action="store_true")
    init.add_argument(
        "--dft-backend",
        choices=["vasp", "abacus"],
        default="vasp",
    )
    init.add_argument("--directory", default=".")
    init.add_argument("--force", action="store_true")

    run = actions.add_parser(
        "run",
        help=(
            "Create a workflow from project YAML, or start an existing "
            "prepared workflow directory."
        ),
    )
    run.set_defaults(func=run_project_command)
    run.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    run.add_argument("project", help="Project YAML or prepared workflow directory.")
    run.add_argument("--initial-training")
    run.add_argument("--output")
    run.add_argument("--workflow-id")
    run.add_argument("--prepare-only", action="store_true")

    status = actions.add_parser(
        "status", help="Show scientific progress and current execution state."
    )
    status.set_defaults(func=run_status_command)
    status.add_argument("project")
    status.add_argument("--json", action="store_true")
    status.add_argument("--verify", action="store_true",
                        help="Verify workflow input and artifact integrity when reporting status.")
    status.add_argument(
        "--details",
        action="store_true",
        help="Show all evaluated generations and optional test diagnostics.",
    )
    status.add_argument(
        "--jobs",
        action="store_true",
        help="Show execution tasks grouped by generation, stage, and attempt.",
    )

    resume = actions.add_parser(
        "resume", help="Continue a previously started workflow."
    )
    resume.set_defaults(func=run_resume_command)
    resume.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    resume.add_argument("--release-scenario", action="append", default=[], metavar="ID",
                        help="Release this paused scenario after diagnosis (repeatable).")
    resume.add_argument("project")

    restart = actions.add_parser(
        "restart",
        help="Restart the latest unfinished generation from an explicit stage.",
    )
    restart.set_defaults(func=run_restart_command)
    restart.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    restart.add_argument("project")
    restart.add_argument("--generation", type=int,
                         help="Check that the latest unfinished generation has this number (default: use the latest).")
    restart.add_argument(
        "--from",
        dest="from_stage",
        required=True,
        help="First stage to execute again.",
    )
    restart.add_argument(
        "--tasks",
        choices=["failed", "all"],
        default="failed",
        help=(
            "For a retained task group, retry only failed tasks (default) "
            "or rebuild every task."
        ),
    )
    restart.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the restart plan without changing workflow state.",
    )
    restart.add_argument(
        "--force", action="store_true",
        help="Abandon attempts whose exit is unconfirmed and use new task directories. Does not cancel old jobs; they may still consume resources.",
    )
    for command in (run, resume, restart):
        command.add_argument("--foreground", action="store_true",
                             help="Wait for the controller and return its exit code.")
        command.add_argument("--poll-interval", type=float, metavar="SECONDS",
                             help="Override the controller poll interval (finite, at least 0.2 seconds).")

    extend = actions.add_parser(
        "extend", help="Increase the maximum model-generation budget."
    )
    extend.set_defaults(func=run_extend_command)
    extend.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    extend.add_argument("project")
    extend.add_argument("generations", type=int, metavar="TOTAL_GENERATIONS",
                        help="New total sampling-generation budget, not the number to add (e.g. 10 -> 15 adds 5).")

    stop = actions.add_parser(
        "stop", help="Stop the controller and cancel its current compute jobs."
    )
    stop.set_defaults(func=run_stop_command)
    stop.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    stop.add_argument("project")
    cancellation = stop.add_mutually_exclusive_group()
    cancellation.set_defaults(cancel_jobs=True)
    cancellation.add_argument(
        "--keep-jobs",
        dest="cancel_jobs",
        action="store_false",
        help="Stop only the controller and keep current compute jobs running.",
    )


def build_internal_commands(subparsers):
    controller = subparsers.add_parser("controller", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    controller.set_defaults(func=run_controller_command)
    controller.add_argument("project")
    controller.add_argument("--poll-interval", type=float)

    worker = subparsers.add_parser("stage-worker", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    worker.set_defaults(func=run_stage_worker_command)
    worker.add_argument("bundle")

    verifier = subparsers.add_parser("stage-verify", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    verifier.set_defaults(func=run_stage_verify_command)
    verifier.add_argument("bundle")

    verifier_many = subparsers.add_parser(
        "stage-verify-many",
        help=argparse.SUPPRESS,
    )
    subparsers._choices_actions.pop()
    verifier_many.set_defaults(func=run_stage_verify_many_command)
    verifier_many.add_argument("bundles", nargs="+")

    manual = subparsers.add_parser("manual-worker", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    manual.set_defaults(func=run_manual_worker_command)
    manual.add_argument("run")
    manual.add_argument("index", type=int)

    model = subparsers.add_parser("model-worker", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    model.set_defaults(func=run_model_worker_command)
    model.add_argument("adapter", choices=["mace", "deepmd", "tace"])
    model.add_argument("--head")
    model.add_argument("--fidelity-index", type=int)
    model.add_argument("--model", required=True)
    model.add_argument("--input", required=True)
    model.add_argument("--output", required=True)
    model.add_argument("--device", choices=["cpu", "cuda"], required=True)
    model.add_argument(
        "--precision",
        choices=["float32", "float64"],
        required=True,
    )


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        argv = sys.argv[1:]
        options = argv[:argv.index("--")] if "--" in argv else argv
        if options[:1] == ["workflow"] and "--json" in options:
            command = options[1] if len(options) >= 2 and not options[1].startswith("-") else "workflow"
            _workflow_json_error(command, message)
            self.exit(2)
        super().error(message)


def _workflow_json_error(command, message):
    _print_json({"protocol": "neptrain.workflow-error.v1", "command": command, "error": message})
    return 2


def main():
    parser = _ArgumentParser(
        prog="neptrain",
        description=(
            "Run individual NEP training, MD, labeling and sampling steps, "
            "or compose the same steps into an automated workflow."
        ),
    )
    parser.add_argument("-v", "--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar=(
            "{train,md,label,select,perturb,workflow,task,data,doctor,smoke}"
        ),
    )
    build_manual_train(subparsers)
    build_manual_md(subparsers)
    build_manual_label(subparsers)
    build_select(subparsers)
    build_perturb(subparsers)
    build_workflow_commands(subparsers)
    build_task_commands(subparsers)
    build_data_commands(subparsers)
    build_doctor(subparsers)
    build_smoke(subparsers)
    build_internal_commands(subparsers)
    try:
        import argcomplete

        argcomplete.autocomplete(parser)
    except ImportError:
        pass
    args = parser.parse_args()
    try:
        if args.command == "workflow" and getattr(args, "poll_interval", None) is not None:
            from NepTrain.core.config import validated_poll_interval
            args.poll_interval = validated_poll_interval(args.poll_interval)
        result = args.func(args)
        return result if type(result) is int else None
    except SystemExit as error:
        if args.command == "workflow" and getattr(args, "json", False) and isinstance(error.code, str):
            return _workflow_json_error(args.workflow_action, error.code.removeprefix("NepTrain: error: "))
        raise
    except Exception as error:
        from NepTrain.core.workflow import WorkflowError
        from NepTrain.core.workflow_workspace import WorkflowLayoutError
        from NepTrain.core.config import ConfigError
        from NepTrain.core.controller import ControllerError
        from NepTrain.core.execution import ExecutionError
        from NepTrain.core.iteration import IterationError
        from NepTrain.core.manual import ManualTaskError

        lightweight_errors = (
            WorkflowError,
            WorkflowLayoutError,
            ConfigError,
            ControllerError,
            ExecutionError,
            IterationError,
            ManualTaskError,
            OSError,
        )
        scientific_error_names = {
            "LabelingError",
            "MdError",
            "SmokeError",
            "SpinDataError",
            "SelectionError",
            "TrainingError",
            "WorkflowIterationError",
        }
        is_scientific_error = (
            type(error).__module__.startswith("NepTrain.core.")
            and type(error).__name__ in scientific_error_names
        )
        if isinstance(error, lightweight_errors) or is_scientific_error:
            if args.command == "workflow" and getattr(args, "json", False):
                return _workflow_json_error(args.workflow_action, str(error))
            parser.exit(2, f"NepTrain: error: {error}\n")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
