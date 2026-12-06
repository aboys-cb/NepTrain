"""Stage 01_train: training, TorchNEP finetune config rewriting, supplement merge, activation guard, and optional diagnostic test."""

from __future__ import annotations

from pathlib import Path
import logging
import re
from typing import Any, Mapping, Sequence

import numpy as np

from NepTrain.config.schema import ProjectConfig
from NepTrain.runtime.content_addressing import canonical_sha256, file_sha256
from NepTrain.runtime.persistence import atomic_copy_file, atomic_write_json, atomic_write_text
from NepTrain.scientific.data import (
    known_labeled_structure_ids,
    optional_dataset_issue,
    structure_id,
    validate_consistent_labeled_frames,
)
from NepTrain.scientific.prediction import compare_predictions
from NepTrain.scientific.reporting import build_parity_report, build_training_report
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.workflow.activation import evaluate_activation_guard
from NepTrain.workflow.state import PauseReason, StageName
from . import StageContext, StageOutcome


_LR_KEYS = ("lr", "learning_rate", "stage2_lr", "stage1_lr", "adam_lr")
_STEP_KEYS = ("epoch", "epochs", "max_epochs", "generation", "steps")
DEFAULT_TORCHNEP_FINETUNE_LR = 1e-3


def rewrite_torchnep_finetune_config(
    source_config: Path,
    destination: Path,
    *,
    finetune_lr: float | None = None,
    finetune_lr_scale: float | None = None,
    restart_steps: int | None = None,
) -> Path:
    """Rewrite TorchNEP config for cross-generation finetuning without mutating source.

    - Rewrites ``epoch`` (TorchNEP's actual training budget keyword) when ``restart_steps`` is set.
    - Rewrites/injects ``lr`` using explicit ``finetune_lr`` > ``base_lr * finetune_lr_scale`` >
      TorchNEP Stage 2 baseline ``1e-3`` (per ``docs/source/command/workflow.md``).
    """
    lines = source_config.read_text(encoding="utf-8").splitlines()
    # First pass: inspect existing template LR so finetune_lr_scale scales from template LR
    # when present or from DEFAULT_TORCHNEP_FINETUNE_LR (1e-3) otherwise.
    template_lr: float | None = None
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if parts[0].lower() in _LR_KEYS and len(parts) >= 2:
            try:
                template_lr = float(parts[1])
                break
            except ValueError:
                pass
    if finetune_lr is not None:
        target_lr = float(finetune_lr)
    elif finetune_lr_scale is not None:
        base_lr = template_lr if template_lr is not None else DEFAULT_TORCHNEP_FINETUNE_LR
        target_lr = base_lr * float(finetune_lr_scale)
    else:
        target_lr = DEFAULT_TORCHNEP_FINETUNE_LR

    out: list[str] = []
    lr_written = False
    step_written = False
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            out.append(raw)
            continue
        parts = stripped.split()
        key = parts[0].lower()
        if key in _LR_KEYS and len(parts) >= 2:
            rest = " ".join(parts[2:])
            out.append(f"{parts[0]} {target_lr:.6g}" + (f" {rest}" if rest else ""))
            lr_written = True
            continue
        if key in _STEP_KEYS and len(parts) >= 2 and restart_steps is not None:
            rest = " ".join(parts[2:])
            out.append(f"{parts[0]} {int(restart_steps)}" + (f" {rest}" if rest else ""))
            step_written = True
            continue
        out.append(raw)
    if not lr_written:
        out.append(f"lr {target_lr:.6g}")
    if restart_steps is not None and not step_written:
        out.append(f"epoch {int(restart_steps)}")
    return atomic_write_text(destination, "\n".join(out) + "\n")


def training_input_fingerprint(
    config: ProjectConfig,
    *,
    train_sha: str,
) -> str:
    """Deterministic fingerprint of all training inputs & hyperparameters for reuse decisions."""
    t = config.training
    cfg_path = Path(t.config_path)
    cfg_sha = file_sha256(cfg_path) if cfg_path.is_file() else str(t.config_path)
    resp_sha = (
        file_sha256(t.response_path)
        if t.response_path and Path(t.response_path).is_file()
        else None
    )
    return canonical_sha256(
        {
            "train_sha": train_sha,
            "config_sha": cfg_sha,
            "response_sha": resp_sha,
            "backend": t.backend,
            "device": t.device,
            "torch_backend": t.torch_backend,
            "precision": t.precision,
            "use_compile": bool(t.use_compile),
            "restart": bool(t.restart),
            "restart_steps": t.restart_steps,
            "finetune_lr": t.finetune_lr,
            "finetune_lr_scale": t.finetune_lr_scale,
            "seed": int(config.workflow.seed),
        }
    )


def maybe_reuse_previous_model(
    ctx: StageContext,
    *,
    stage_dir: Path,
    train_xyz: Path,
    train_sha: str,
    input_fingerprint: str,
) -> StageOutcome | None:
    """Reuse the previous active model directly when training data & settings are unchanged."""
    parent_model = ctx.previous_artifacts.get("active_model")
    if parent_model is None or not parent_model.is_file():
        return None
    prev_fp = ctx.previous_signals.get("previous_training_fingerprint")
    prev_activated = ctx.previous_signals.get("previous_candidate_activated", True)
    if not prev_activated or not prev_fp or prev_fp != input_fingerprint:
        return None

    stage_dir.mkdir(parents=True, exist_ok=True)
    candidate_model_path = stage_dir / "nep.txt"
    active_model_path = stage_dir / "active_nep.txt"
    atomic_copy_file(parent_model, candidate_model_path)
    atomic_copy_file(parent_model, active_model_path)
    active_sha = file_sha256(active_model_path)

    artifacts: dict[str, Path] = {
        "train_xyz": train_xyz,
        "candidate_model": candidate_model_path,
        "active_model": active_model_path,
    }
    parent_ckpt = ctx.previous_artifacts.get("active_checkpoint")
    if parent_ckpt and parent_ckpt.is_file():
        active_ckpt_path = stage_dir / "checkpoint.pt"
        candidate_ckpt_path = stage_dir / "candidate_checkpoint.pt"
        atomic_copy_file(parent_ckpt, active_ckpt_path)
        atomic_copy_file(parent_ckpt, candidate_ckpt_path)
        artifacts["active_checkpoint"] = active_ckpt_path
        artifacts["candidate_checkpoint"] = candidate_ckpt_path

    eval_payload: dict[str, Any] = {
        "generation": ctx.generation,
        "generation_kind": ctx.generation_kind,
        "training_dataset_sha256": train_sha,
        "training_input_fingerprint": input_fingerprint,
        "candidate_model_sha256": active_sha,
        "active_model_sha256": active_sha,
        "candidate_activated": True,
        "reused_active_model": True,
        "consecutive_rollbacks": 0,
        "activation_guard": {
            "activated": True,
            "mode": ctx.config.workflow.activation_guard.mode,
            "reason": "training inputs unchanged; reused previous verified active model",
            "parent_usable": True,
        },
        "train_metrics": {"reused_active_model": True},
    }
    eval_file = atomic_write_json(stage_dir / "evaluation.json", eval_payload)
    artifacts["train_evaluation"] = eval_file
    return StageOutcome(
        artifacts=artifacts,
        metrics={
            "train_dataset_sha256": train_sha,
            "training_input_fingerprint": input_fingerprint,
            "candidate_model_sha256": active_sha,
            "active_model_sha256": active_sha,
            "candidate_activated": True,
            "reused_active_model": True,
            "consecutive_rollbacks": 0,
            "soft_warning_count": 0,
            "activation_reason": "reused_active_model",
        },
    )


def _prepare_training_dataset(
    ctx: StageContext, stage_dir: Path
) -> tuple[Path, str, int]:
    """Assemble training dataset (merging optional training.supplement_path) and verify label consistency."""
    incoming = ctx.previous_artifacts.get("dataset_train") or Path(ctx.config.training.initial_path)
    supp_raw = ctx.config.training.supplement_path
    train_xyz = stage_dir / "train.xyz"

    base_frames = read_structures(incoming)
    if supp_raw and Path(supp_raw).is_file():
        supp_frames = read_structures(supp_raw, allow_empty=True)
        # Validate consistency across BOTH base and supplement before assembling!
        validate_consistent_labeled_frames([*base_frames, *supp_frames])
        seen = {structure_id(f) for f in base_frames}
        added = [f for f in supp_frames if structure_id(f) not in seen]
        if added:
            tmp = stage_dir / ".train-with-supplement.tmp.xyz"
            write_extxyz(tmp, [*base_frames, *added])
            sha, _ = ctx.workspace.publish_artifact(tmp, train_xyz, hardlink=True)
            tmp.unlink(missing_ok=True)
            return train_xyz, sha, len(base_frames) + len(added)
        sha, _ = ctx.workspace.publish_artifact(incoming, train_xyz, hardlink=True)
        return train_xyz, sha, len(base_frames)

    validate_consistent_labeled_frames(base_frames)
    sha, _ = ctx.workspace.publish_artifact(incoming, train_xyz, hardlink=True)
    return train_xyz, sha, len(base_frames)


def _run_optional_validation(
    ctx: StageContext,
    *,
    active_model: Path,
    train_xyz: Path,
    plots_dir: Path,
) -> tuple[dict[str, Any], Path | None]:
    val_raw = ctx.config.evaluation.validation_path
    if not val_raw:
        return {}, None
    val_path = Path(val_raw)
    issue = optional_dataset_issue(val_path, role="evaluation.validation_path")
    if issue:
        return {"validation_skipped": True, "validation_warning": issue}, None
    try:
        val_frames = read_structures(val_path)
        train_frames = read_structures(train_xyz, allow_empty=True)
        train_ids = known_labeled_structure_ids(train_frames)
        overlap = sum(
            not train_ids.isdisjoint(known_labeled_structure_ids([f])) for f in val_frames
        )
        pred = ctx.runtime.predict(
            active_model, val_frames, ctx.config.evaluation.inference_backend
        )
        comp = compare_predictions(
            val_frames,
            energy=pred["energy"],
            forces=pred["forces"],
            virial_per_atom=pred.get("virial")
            if pred.get("virial") is not None
            else [np.zeros((3, 3)) for _ in val_frames],
            magnetic_forces=pred.get("mforces"),
        )
        chart_path: Path | None = None
        if comp.comparisons:
            rep = build_parity_report(
                plots_dir,
                series=comp.comparisons,
                source={
                    "role": "optional_validation_diagnostic",
                    "validation_path": str(val_path),
                    "evaluated_count": len(val_frames),
                    "overlap_count": overlap,
                },
            )
            chart_path = rep.chart
        return (
            {
                "validation_evaluated": True,
                "validation_count": len(val_frames),
                "validation_overlap_count": overlap,
                "validation_independent": overlap == 0,
                "validation_metrics": dict(comp.metrics),
            },
            chart_path,
        )
    except Exception as error:
        return {
            "validation_skipped": True,
            "validation_warning": f"optional validation failed: {error}",
        }, None


TRAINING_PLOT_FILES = (
    "training-report.json", "training-convergence.png",
    "training-parity-train-report.json", "training-parity-train.png",
    "training-parity-test-report.json", "training-parity-test.png",
)


def publish_training_plots(plots_dir: Path, outputs: Mapping[str, Path]) -> None:
    for name in TRAINING_PLOT_FILES:
        destination = plots_dir / name
        if name in outputs:
            atomic_copy_file(outputs[name], destination)
        else:
            # An interrupted attempt may have left a chart for a now-absent split.
            destination.unlink(missing_ok=True)


def finalize_train_stage(
    ctx: StageContext,
    *,
    stage_dir: Path,
    train_xyz: Path,
    train_sha: str,
    candidate_model_path: Path,
    trained_ckpt: Path | None,
    train_metrics: Mapping[str, Any],
    loss_file: Path | None = None,
) -> StageOutcome:
    """Run activation guard, optional validation diagnostics, and plots on a trained model."""
    candidate_sha, _ = ctx.workspace.publish_artifact(candidate_model_path, stage_dir / "nep.txt")
    parent_model = ctx.previous_artifacts.get("active_model")
    parent_ckpt = ctx.previous_artifacts.get("active_checkpoint")

    anchors_path = ctx.previous_artifacts.get("anchors")
    anchor_frames = (
        read_structures(anchors_path, allow_empty=True)
        if anchors_path and anchors_path.is_file()
        else []
    )
    conv_limits = (
        ctx.config.workflow.convergence.acquisition_max_rmse
        if ctx.config.workflow.convergence is not None
        else {}
    )
    decision = evaluate_activation_guard(
        guard=ctx.config.workflow.activation_guard,
        parent_model=parent_model if parent_model and parent_model.is_file() else None,
        candidate_model=stage_dir / "nep.txt",
        anchor_frames=anchor_frames,
        limits=conv_limits,
        predict_fn=ctx.runtime.predict,
        inference_backend=ctx.config.evaluation.inference_backend,
    )

    active_model_path = stage_dir / "active_nep.txt"
    active_ckpt_path = stage_dir / "checkpoint.pt"
    candidate_ckpt_path = stage_dir / "candidate_checkpoint.pt"
    if trained_ckpt and trained_ckpt.is_file():
        atomic_copy_file(trained_ckpt, candidate_ckpt_path)

    if decision.activated or parent_model is None:
        atomic_copy_file(stage_dir / "nep.txt", active_model_path)
        active_sha = candidate_sha
        rollback_count = 0
        if candidate_ckpt_path.is_file():
            atomic_copy_file(candidate_ckpt_path, active_ckpt_path)
    else:
        atomic_copy_file(parent_model, active_model_path)
        active_sha = file_sha256(active_model_path)
        rollback_count = ctx.consecutive_rollbacks + 1
        if parent_ckpt and parent_ckpt.is_file():
            atomic_copy_file(parent_ckpt, active_ckpt_path)

    plots_dir = stage_dir / "plots"
    val_diag, val_chart = _run_optional_validation(
        ctx, active_model=active_model_path, train_xyz=train_xyz, plots_dir=plots_dir
    )

    loss_chart = plots_dir / "training-convergence.png"
    # Older worker bundles return only the raw loss, without the trainer's reports.
    if not (plots_dir / "training-report.json").is_file() and loss_file and loss_file.is_file():
        try:
            build_training_report(plots_dir, loss_path=loss_file, backend=ctx.config.training.backend)
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).warning("Cannot render training loss from %s: %s", loss_file, error)

    eval_payload: dict[str, Any] = {
        "generation": ctx.generation,
        "generation_kind": ctx.generation_kind,
        "training_dataset_sha256": train_sha,
        "training_input_fingerprint": training_input_fingerprint(ctx.config, train_sha=train_sha),
        "candidate_model_sha256": candidate_sha,
        "active_model_sha256": active_sha,
        "candidate_activated": decision.activated,
        "consecutive_rollbacks": rollback_count,
        "activation_guard": decision.to_dict(),
        "train_metrics": dict(train_metrics),
        **val_diag,
    }
    eval_file = atomic_write_json(stage_dir / "evaluation.json", eval_payload)

    artifacts: dict[str, Path] = {
        "train_xyz": train_xyz,
        "candidate_model": stage_dir / "nep.txt",
        "active_model": active_model_path,
        "train_evaluation": eval_file,
    }
    if active_ckpt_path.is_file():
        artifacts["active_checkpoint"] = active_ckpt_path
    if candidate_ckpt_path.is_file():
        artifacts["candidate_checkpoint"] = candidate_ckpt_path
    if val_chart and val_chart.is_file():
        artifacts["validation_parity_chart"] = val_chart
    if loss_chart.is_file():
        artifacts["training_loss_chart"] = loss_chart

    pause_reason: str | None = None
    pause_detail = ""
    if not decision.activated and not decision.parent_usable:
        # Both parent (failed/invalid on anchors) and candidate (exceeded limits) are unusable:
        # NEVER hand a broken parent model to MD — pause immediately for diagnosis!
        pause_reason = PauseReason.ACTIVATION_REGRESSION.value
        pause_detail = (
            f"G{ctx.generation}: parent model failed on anchors AND candidate exceeded activation limits "
            f"({decision.reason}). Neither model is safe for MD; inspect {eval_file.relative_to(ctx.workspace.root)}."
        )
    elif (
        not decision.activated
        and rollback_count >= ctx.config.workflow.activation_guard.max_consecutive_rollbacks
    ):
        pause_reason = PauseReason.ACTIVATION_REGRESSION.value
        pause_detail = (
            f"G{ctx.generation}: {rollback_count} consecutive candidate(s) failed activation guard "
            f"({decision.reason}). Inspect {eval_file.relative_to(ctx.workspace.root)}; run "
            f"`neptrain workflow accept` to activate G{ctx.generation} anyway, or edit project.yaml "
            f"and run `neptrain workflow restart --from train`."
        )

    return StageOutcome(
        artifacts=artifacts,
        metrics={
            "train_dataset_sha256": train_sha,
            "training_input_fingerprint": eval_payload["training_input_fingerprint"],
            "candidate_model_sha256": candidate_sha,
            "active_model_sha256": active_sha,
            "candidate_activated": decision.activated,
            "consecutive_rollbacks": rollback_count,
            "soft_warning_count": len(decision.soft_warnings),
            "activation_reason": decision.reason,
            **({"validation_metrics": val_diag["validation_metrics"]} if "validation_metrics" in val_diag else {}),
        },
        pause_reason=pause_reason,
        pause_detail=pause_detail,
    )


def prepare_effective_train_config(
    config: ProjectConfig,
    stage_dir: Path,
    *,
    has_parent_checkpoint: bool,
) -> Path:
    """Return effective nep.in path (rewritten for TorchNEP checkpoint finetuning when configured)."""
    src_cfg = Path(config.training.config_path)
    dst_cfg = stage_dir / "nep.in"
    t = config.training
    if t.backend == "torchnep" and t.restart and has_parent_checkpoint:
        return rewrite_torchnep_finetune_config(
            src_cfg,
            dst_cfg,
            finetune_lr=t.finetune_lr,
            finetune_lr_scale=t.finetune_lr_scale,
            restart_steps=t.restart_steps,
        )
    if src_cfg.is_file():
        atomic_copy_file(src_cfg, dst_cfg)
        return dst_cfg
    return src_cfg


def run_train_stage(ctx: StageContext) -> StageOutcome:
    stage_dir = ctx.workspace.stage_dir(ctx.generation, StageName.TRAIN)
    run_dir = stage_dir / "work"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_xyz, train_sha, _ = _prepare_training_dataset(ctx, stage_dir)
    input_fp = training_input_fingerprint(ctx.config, train_sha=train_sha)
    reused = maybe_reuse_previous_model(
        ctx,
        stage_dir=stage_dir,
        train_xyz=train_xyz,
        train_sha=train_sha,
        input_fingerprint=input_fp,
    )
    if reused is not None:
        return reused

    parent_ckpt = ctx.previous_artifacts.get("active_checkpoint")
    has_ckpt = bool(parent_ckpt and parent_ckpt.is_file())
    effective_cfg_path = prepare_effective_train_config(
        ctx.config, stage_dir, has_parent_checkpoint=has_ckpt
    )

    # Pass effective nep.in into runtime via shallow copy of TrainingConfig.
    cfg_raw = ctx.config.to_dict()
    cfg_raw["training"]["config_path"] = str(effective_cfg_path)
    effective_project = ProjectConfig.from_mapping(cfg_raw)

    candidate_model_path = stage_dir / "nep.txt"
    trained_model, trained_ckpt, train_metrics = ctx.runtime.train(
        config=effective_project,
        train_file=train_xyz,
        work_dir=run_dir,
        output_model=candidate_model_path,
        parent_checkpoint=parent_ckpt,
        generation=ctx.generation,
    )
    loss_file = run_dir / "loss.out"
    return finalize_train_stage(
        ctx,
        stage_dir=stage_dir,
        train_xyz=train_xyz,
        train_sha=train_sha,
        candidate_model_path=trained_model,
        trained_ckpt=trained_ckpt,
        train_metrics=train_metrics,
        loss_file=loss_file if loss_file.is_file() else None,
    )
