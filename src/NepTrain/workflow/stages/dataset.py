"""Stage 06_dataset: merge new labels, update anchors, publish latest/, decide next step."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.scientific.data import (
    reference_energy,
    reference_forces,
    structure_id,
    validate_consistent_labeled_frames,
)
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.state import StageName
from . import StageContext, StageOutcome


def _render_summary_markdown(
    *,
    generation: int,
    dataset_count: int,
    added_count: int,
    eval_data: dict[str, Any],
    train_eval: dict[str, Any],
    disposition: str,
) -> str:
    metrics = eval_data.get("metrics") or {}
    lines = [
        "# NepTrain Workflow Summary",
        "",
        f"- Latest generation: `g{generation:03d}`",
        f"- Training dataset size: **{dataset_count}** frames (+{added_count} new this generation)",
        f"- Production coverage ready: **{eval_data.get('production_ready', False)}**",
        f"- Accuracy streak: **{eval_data.get('streak', 0)} / {eval_data.get('required_streak', 1)}**",
        f"- Next disposition: `{disposition}`",
        "",
        "## New-label Evaluation Metrics",
        "",
    ]
    if metrics:
        for k, v in sorted(metrics.items()):
            lines.append(f"- `{k}`: `{v:.6g}`")
    else:
        lines.append("- No new labels evaluated this generation.")
    for reason in eval_data.get("reasons") or ():
        lines.append(f"- Note: {reason}")

    guard = train_eval.get("activation_guard") or {}
    warnings = guard.get("soft_warnings") or []
    if warnings:
        lines.extend(["", "## Activation Guard Soft Warnings", ""])
        for w in warnings[:10]:
            lines.append(
                f"- `{w['scenario_id']}` ({w['frame_count']} frame(s)): {', '.join(w['violations'])}"
            )
    lines.append("")
    return "\n".join(lines)


def run_dataset_stage(ctx: StageContext) -> StageOutcome:
    stage_dir = ctx.workspace.stage_dir(ctx.generation, StageName.DATASET)
    incoming_frames = read_structures(ctx.current_artifacts["train_xyz"], allow_empty=True)
    new_frames = read_structures(ctx.current_artifacts["labeled"], allow_empty=True)

    # Preserve consistent duplicates (and their Weight) while rejecting conflicting labels!
    merged_frames = [*incoming_frames, *new_frames]
    if merged_frames:
        validate_consistent_labeled_frames(merged_frames)
    merged_tmp = stage_dir / ".merged.tmp.xyz"
    write_extxyz(merged_tmp, merged_frames)
    merged_path = stage_dir / "train.xyz"
    merged_sha, _ = ctx.workspace.publish_artifact(merged_tmp, merged_path, hardlink=True)
    merged_tmp.unlink(missing_ok=True)

    # Update anchors pool cleanly (tag anchor_generation, deduplicate by structure_id).
    prev_anchors_path = ctx.previous_artifacts.get("anchors")
    anchors = (
        read_structures(prev_anchors_path, allow_empty=True)
        if prev_anchors_path and prev_anchors_path.is_file()
        else []
    )
    existing_anchor_ids = {structure_id(f) for f in anchors}
    for frame in new_frames:
        sid = structure_id(frame)
        if sid not in existing_anchor_ids:
            copy = frame.copy()
            copy.calc = SinglePointCalculator(
                copy,
                energy=reference_energy(frame),
                forces=reference_forces(frame),
            )
            copy.info["anchor_generation"] = ctx.generation
            anchors.append(copy)
            existing_anchor_ids.add(sid)
    anchors_tmp = stage_dir / ".anchors.tmp.xyz"
    write_extxyz(anchors_tmp, anchors)
    anchors_path = stage_dir / "anchors.xyz"
    ctx.workspace.publish_artifact(anchors_tmp, anchors_path, hardlink=True)
    anchors_tmp.unlink(missing_ok=True)

    eval_data = json.loads(
        ctx.current_artifacts["eval_report"].read_text(encoding="utf-8")
    )
    train_eval = json.loads(
        ctx.current_artifacts["train_evaluation"].read_text(encoding="utf-8")
    )

    converged = bool(eval_data.get("converged", False))
    disposition = "finalize" if converged else "continue"

    signals: dict[str, Any] = {
        "generation": ctx.generation,
        "config_revision": ctx.config_revision,
        "dataset_count": len(merged_frames),
        "added_count": len(new_frames),
        "anchor_count": len(anchors),
        "dataset_sha256": merged_sha,
        "evaluated_model_sha256": eval_data.get("evaluated_model_sha256"),
        "acquisition_accepted": eval_data.get("acquisition_accepted"),
        "streak": int(eval_data.get("streak", 0)),
        "required_streak": int(eval_data.get("required_streak", 1)),
        "production_ready": bool(eval_data.get("production_ready", False)),
        "converged": converged,
        "disposition": disposition,
        "metrics": eval_data.get("metrics") or {},
        "reasons": eval_data.get("reasons") or [],
    }
    signals_file = atomic_write_json(stage_dir / "signals.json", signals)

    summary_md = _render_summary_markdown(
        generation=ctx.generation,
        dataset_count=len(merged_frames),
        added_count=len(new_frames),
        eval_data=eval_data,
        train_eval=train_eval,
        disposition=disposition,
    )
    ctx.workspace.update_latest(
        generation=ctx.generation,
        model_path=ctx.current_artifacts["active_model"],
        train_path=merged_path,
        metrics=signals,
        summary_markdown=summary_md,
    )

    return StageOutcome(
        artifacts={
            "dataset_train": merged_path,
            "anchors": anchors_path,
            "signals": signals_file,
        },
        metrics=signals,
        disposition=disposition,
    )
