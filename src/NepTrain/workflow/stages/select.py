"""Stage 03_select: element-set hierarchical FPS, real TrajectoryCoverage gaps, and protocol-aware DFT dedup."""

from __future__ import annotations

from itertools import chain
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from NepTrain.backends.registry import registry
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.scientific.coverage import CoverageSummary, build_coverage
from NepTrain.scientific.data import dft_protocol_ids, structure_id
from NepTrain.scientific.descriptors import descriptor_elements
from NepTrain.scientific.select import resolve_selection_threshold, select_structures
from NepTrain.scientific.structures import read_structures
from NepTrain.workflow.state import StageName
from . import StageContext, StageOutcome


def _dft_protocol_context(ctx: StageContext) -> tuple[str | None, tuple[str, ...]]:
    lb = ctx.config.labeling
    spec = registry.labeling(lb.backend)
    if spec.kind != "dft":
        return None, ()
    opts = {
        "backend": lb.backend,
        "input_path": lb.input_path,
        "resource_path": lb.resource_path,
        "potcar_manifest_path": lb.potcar_manifest_path,
        "resource_manifest_path": lb.resource_manifest_path,
        "kpoint_mode": lb.kpoint_mode,
        "kpoints": list(lb.kpoints) if lb.kpoints else None,
        "kspacing": lb.kspacing,
        "gamma_centered": lb.gamma_centered,
        "hubbard": lb.hubbard,
        "constrained_elements": list(lb.constrained_elements),
    }
    pids = dft_protocol_ids(opts, ctx.workspace.root)
    return lb.backend, tuple(pids)


def build_route_seeds(
    ctx: StageContext,
    candidates: Sequence[Any] = (),
    references: Sequence[Any] = (),
) -> dict[tuple[str, str], Any]:
    """Map (route_fingerprint, scenario_structure_id) -> seed Atoms for strain/branch coverage."""
    from NepTrain.workflow.scenario import load_route_structures, route_fingerprint

    seeds: dict[tuple[str, str], Any] = {}
    route_ids: dict[str, str] = {}
    for route in ctx.config.sampling.routes:
        rfp = route_fingerprint(route)
        route_ids[rfp] = route.id
        for _name, seed_atoms in load_route_structures(route):
            ssid = structure_id(seed_atoms)
            seeds[(rfp, ssid)] = seed_atoms
    match_route_seeds(seeds, route_ids, candidates, references)
    return seeds


def match_route_seeds(
    seeds: dict[tuple[str, str], Any], route_ids: dict[str, str],
    candidates: Sequence[Any], references: Sequence[Any],
) -> None:
    """Resolve historical route fingerprints against the original route or structure."""
    by_route_and_sid = {(route_ids[rfp], sid): a for (rfp, sid), a in seeds.items() if rfp in route_ids}
    by_sid = {}
    for (_, sid), atoms in seeds.items():
        by_sid.setdefault(sid, atoms)
    for frame in chain(candidates, references):
        info = getattr(frame, "info", {}) or {}
        rfp = str(info.get("route_fingerprint") or "")
        ssid = str(info.get("scenario_structure_id") or "")
        if not ssid or (rfp, ssid) in seeds:
            continue
        rid = str(info.get("route_id") or "")
        seed_atoms = by_route_and_sid.get((rid, ssid)) or by_sid.get(ssid)
        if seed_atoms is not None:
            seeds[(rfp, ssid)] = seed_atoms


def _compute_real_coverage_gaps(
    ctx: StageContext,
    stage_dir: Path,
    candidates,
    ids,
    references,
    cand_desc: np.ndarray,
    ref_desc: np.ndarray,
    *,
    threshold: float,
    dft_backend: str | None,
    dft_protocols: tuple[str, ...],
) -> tuple[list[bool] | None, dict[str, Any], Path | None]:
    """Build real TrajectoryCoverage archive and return uncovered-attempt mask."""
    if not candidates or not references or len(cand_desc) != len(candidates):
        return None, {}, None
    if dft_backend is None and threshold <= 0.0:
        return None, {}, None
    cov_path = stage_dir / "coverage.npz"
    features_by_id = {sid: cand_desc[i] for i, sid in enumerate(ids)}
    model_sig = file_sha256(ctx.current_artifacts["active_model"])
    seeds = build_route_seeds(ctx, candidates=candidates, references=references)
    build_coverage(
        cov_path,
        candidates,
        ids,
        features_by_id,
        references,
        ref_desc,
        seeds=seeds,
        model=model_sig,
        threshold=threshold,
        backend=dft_backend or ctx.config.labeling.backend,
        protocol=dft_protocols[0] if dft_protocols else "default",
        reference_protocols=dft_protocols,
        require_dft_protocol=(dft_backend is not None),
    )
    cov = CoverageSummary(cov_path, model=model_sig)
    attempt_summaries = {
        aid: cov.summary(rows) for aid, rows in cov.attempts.items()
    }
    uncovered = {
        aid for aid, info in attempt_summaries.items() if not info.get("covered", False)
    }
    missing_mask = [
        str(f.info.get("attempt_id") or "") in uncovered for f in candidates
    ]
    return (
        missing_mask,
        {
            "covered_trajectories": sum(1 for info in attempt_summaries.values() if info.get("covered")),
            "total_trajectories": len(attempt_summaries),
            "uncovered_attempts": sorted(uncovered),
            "attempt_coverage": {aid: bool(info.get("covered")) for aid, info in attempt_summaries.items()},
        },
        cov_path,
    )


def run_select_stage(ctx: StageContext) -> StageOutcome:
    stage_dir = ctx.workspace.stage_dir(ctx.generation, StageName.SELECT)
    sel_cfg = ctx.config.sampling.selection
    candidates = read_structures(ctx.current_artifacts["candidates"], allow_empty=True)
    references = read_structures(ctx.current_artifacts["train_xyz"], allow_empty=True)
    active_model = ctx.current_artifacts["active_model"]
    elements = descriptor_elements([*references, *candidates])

    cand_desc = ctx.runtime.descriptors(
        active_model,
        candidates,
        reduction=sel_cfg.descriptor_reduction,
        elements=elements,
        inference_backend=ctx.config.evaluation.inference_backend,
    )
    ref_desc = ctx.runtime.descriptors(
        active_model,
        references,
        reduction=sel_cfg.descriptor_reduction,
        elements=elements,
        inference_backend=ctx.config.evaluation.inference_backend,
    )

    dft_backend, dft_protocols = _dft_protocol_context(ctx)
    ids = [structure_id(f) for f in candidates]
    threshold = resolve_selection_threshold(
        candidates,
        cand_desc,
        references,
        ref_desc,
        novelty=sel_cfg.novelty,
        compatible_dft_backend=dft_backend,
        compatible_dft_protocols=dft_protocols,
        _candidate_ids=ids,
    )

    extra_missing: list[bool] | None = None
    coverage_metrics: dict[str, Any] = {}
    cov_path: Path | None = None
    if dft_backend is not None or (threshold > 0.0 and sel_cfg.max_extra_selected > 0):
        extra_missing, coverage_metrics, cov_path = _compute_real_coverage_gaps(
            ctx,
            stage_dir,
            candidates,
            ids,
            references,
            cand_desc,
            ref_desc,
            threshold=threshold,
            dft_backend=dft_backend,
            dft_protocols=dft_protocols,
        )

    selected_path = stage_dir / "selected.xyz"
    report_path = stage_dir / "report.json"
    plots_dir = stage_dir / "plots"

    result = select_structures(
        candidates,
        references=references,
        candidate_descriptors=cand_desc,
        reference_descriptors=ref_desc,
        max_selected=sel_cfg.max_selected,
        max_extra_selected=sel_cfg.max_extra_selected,
        novelty=threshold,
        reduction=sel_cfg.descriptor_reduction,
        element_count_quotas=sel_cfg.element_count_quotas,
        seed=int(ctx.config.workflow.seed) + ctx.generation,
        output_path=selected_path,
        report_path=report_path,
        plots_dir=plots_dir,
        extra_missing=extra_missing if sel_cfg.max_extra_selected > 0 else None,
        compatible_dft_backend=dft_backend,
        compatible_dft_protocols=dft_protocols,
        _candidate_ids=ids,
    )

    artifacts: dict[str, Path] = {
        "selected": selected_path,
        "select_report": report_path,
    }
    if result.pca_chart_path and result.pca_chart_path.is_file():
        artifacts["pca_chart"] = result.pca_chart_path
    if cov_path and cov_path.is_file():
        artifacts["coverage"] = cov_path

    return StageOutcome(
        artifacts=artifacts,
        metrics={
            "candidate_count": len(candidates),
            "selected_count": len(result.selected_frames),
            "novelty_threshold": result.novelty_threshold,
            "max_novelty": float(result.report["max_novelty"]),
            "remaining_novelty": float(result.fps_result.remaining_novelty),
            "novelty_converged": bool(len(result.selected_frames) == 0),
            **coverage_metrics,
        },
    )
