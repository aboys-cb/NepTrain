"""Render workflow and task records for terminals and machine consumers."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import unicodedata


def print_json(value):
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


def print_workflow_status(status, *, show_jobs: bool = True, details: bool = False):
    """Render a workflow status snapshot without refreshing the workflow.

    Parameters
    ----------
    status : WorkflowStatus
        Snapshot returned by the workflow status operation.
    show_jobs : bool, optional
        Include the individual job records.
    details : bool, optional
        Include the detailed generation and report sections.
    """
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


def print_workflow_control(payload, *, json_output=False):
    if json_output:
        print_json(payload)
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


def print_manual_status(value, *, json_output=False):
    if json_output:
        print_json(value)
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
