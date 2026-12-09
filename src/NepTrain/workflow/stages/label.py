"""Stage 04_label: batched DFT / teacher-model labeling with clean runs/batch_XXX layout."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.restart import restart_source
from NepTrain.workflow.state import StageName
from . import StageContext, StageOutcome


def run_label_stage(ctx: StageContext) -> StageOutcome:
    stage_dir = ctx.workspace.stage_dir(ctx.generation, StageName.LABEL)
    selected_path = ctx.current_artifacts["selected"]
    selected_frames = read_structures(selected_path, allow_empty=True)
    labeled_path = stage_dir / "labeled.xyz"

    if not selected_frames:
        write_extxyz(labeled_path, [])
        report_file = atomic_write_json(
            stage_dir / "report.json",
            {
                "generation": ctx.generation,
                "requested_count": 0,
                "labeled_count": 0,
                "batches": [],
            },
        )
        return StageOutcome(
            artifacts={"labeled": labeled_path, "label_report": report_file},
            metrics={"requested_count": 0, "labeled_count": 0, "failed_batches": 0},
        )

    batch_size = max(1, int(ctx.config.labeling.structures_per_job))
    runs_root = stage_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    all_labeled = []
    batches_report: list[dict[str, Any]] = []
    failed_batches = 0

    previous, _ = restart_source(stage_dir, ctx.workspace.root)
    completed = set()
    if previous and (previous / "report.json").is_file():
        completed = {r["batch"] for r in json.loads((previous / "report.json").read_text())["batches"]
                     if r.get("status") == "completed" and r["requested"] == r["labeled"]}

    for b_idx, start in enumerate(range(0, len(selected_frames), batch_size), start=1):
        chunk = selected_frames[start : start + batch_size]
        batch_dir = runs_root / f"batch_{b_idx:03d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        in_xyz = batch_dir / "input.xyz"
        out_xyz = batch_dir / "labeled.xyz"
        write_extxyz(in_xyz, chunk)
        try:
            old = previous / "runs" / batch_dir.name if previous else None
            receipt = old / "completed.json" if old else None
            saved = json.loads(receipt.read_text()) if receipt and receipt.is_file() else {}
            verified = (file_sha256(old / "labeled.xyz") == saved.get("output_sha256")
                        if saved and (old / "labeled.xyz").is_file() else b_idx in completed and not saved)
            if (verified and old and (old / "labeled.xyz").is_file()
                    and (old / "input.xyz").is_file()
                    and (old / "input.xyz").read_bytes() == in_xyz.read_bytes()):
                shutil.copytree(old, batch_dir, dirs_exist_ok=True, copy_function=shutil.copyfile)
                produced, count = out_xyz, len(chunk)
            else:
                produced, count = ctx.runtime.label_batch(
                    config=ctx.config,
                    structures_file=in_xyz,
                    work_dir=batch_dir,
                    output_file=out_xyz,
                )
            frames = read_structures(produced, allow_empty=True)
            if len(frames) != len(chunk) or count != len(chunk):
                raise ValueError(f"incomplete batch: expected {len(chunk)}, got {len(frames)}")
            # Preserve scenario/route provenance from selected frames.
            for src_f, lbl_f in zip(chunk, frames):
                for key in ("route_id", "scenario_id", "attempt_id", "scenario_attempt_id"):
                    if key in src_f.info and key not in lbl_f.info:
                        lbl_f.info[key] = src_f.info[key]
            atomic_write_json(batch_dir / "completed.json", {"output_sha256": file_sha256(produced)})
            all_labeled.extend(frames)
            batches_report.append(
                {
                    "batch": b_idx,
                    "requested": len(chunk),
                    "labeled": count,
                    "status": "completed",
                    "run_dir": str(batch_dir.relative_to(ctx.workspace.root)),
                }
            )
        except Exception as error:
            failed_batches += 1
            batches_report.append(
                {
                    "batch": b_idx,
                    "requested": len(chunk),
                    "labeled": 0,
                    "status": "failed_scientific",
                    "error": str(error),
                    "run_dir": str(batch_dir.relative_to(ctx.workspace.root)),
                }
            )

    write_extxyz(labeled_path, all_labeled)
    report_file = atomic_write_json(
        stage_dir / "report.json",
        {
            "generation": ctx.generation,
            "requested_count": len(selected_frames),
            "labeled_count": len(all_labeled),
            "failed_batches": failed_batches,
            "batches": batches_report,
        },
    )
    return StageOutcome(
        artifacts={"labeled": labeled_path, "label_report": report_file},
        metrics={
            "requested_count": len(selected_frames),
            "labeled_count": len(all_labeled),
            "failed_batches": failed_batches,
        },
    )
