"""Prepare the workflow FPS population and publish its label request."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from ase import Atoms

from .candidate_pool import CandidatePoolManifest, regular_batch_minimum
from .descriptor_features import descriptor_elements
from .fps import (
    HierarchicalFPSResult,
    adaptive_novelty_threshold,
    element_set,
    hierarchical_farthest_point_sampling,
    regular_pool_budgets,
)
from .iteration import GenerationPlan, StageContext, StageOutcome, WorkflowIterationError
from .persistence import atomic_write_json, staged_output
from .reporting import build_selection_pca_report
from .scenario_diagnosis import grouped_frames
from .trajectory_coverage import TrajectoryCoverage
from .xyz import write_extxyz


@dataclass(frozen=True)
class SelectionCandidates:
    """Aligned eligible frames, physical identities, FPS keys and sampling strata."""

    frames: list[Atoms]
    structure_ids: list[str]
    fps_ids: list[str]
    strata: list[str]
    duplicates: int


def prepare_candidates(
    frames: Sequence[Atoms], structure_ids: Sequence[str], known_ids: set[str],
) -> SelectionCandidates:
    """Filter labeled inputs and keep one provenance representative per physical state.

    Parameters
    ----------
    frames : sequence of Atoms
        Validated candidate pool in trajectory occurrence order.
    structure_ids : sequence of str
        Physical structure identity for every row in ``frames``.
    known_ids : set of str
        Already labeled input identities compatible with the current label protocol.

    Returns
    -------
    SelectionCandidates
        Rows retain first occurrence order. A pre-failure observation takes
        precedence when several routes sampled the same physical input.
    """
    def preference(frame):
        info = frame.info
        return (
            "0" if info.get("md_window") == "pre_failure" else "1",
            str(info.get("route_fingerprint", "")),
            str(info.get("route_id", "")),
            str(info.get("temperature", "")),
            str(info.get("pressure", "")),
            str(info.get("source_id", "")),
            str(info.get("scenario_attempt_id", "")),
        )

    unique: dict[str, Atoms] = {}
    duplicates = 0
    for identifier, frame in zip(structure_ids, frames, strict=True):
        if identifier in known_ids:
            continue
        if not str(frame.info.get("route_fingerprint", "")):
            raise WorkflowIterationError("candidate is missing its sampling route fingerprint")
        current = unique.get(identifier)
        if current is not None:
            duplicates += 1
            if preference(frame) >= preference(current):
                continue
        unique[identifier] = frame

    fps_ids = []
    strata = []
    for identifier, frame in unique.items():
        info = frame.info
        fps_ids.append(f"{info['route_fingerprint']}:{identifier}")
        condition = f"R={info['route_id']}|T={float(info['temperature']):g}|P={float(info['pressure']):g}"
        strata.append(f"W={info['md_window']}|{condition}" if "md_window" in info else condition)
    return SelectionCandidates(list(unique.values()), list(unique), fps_ids, strata, duplicates)


@dataclass(frozen=True)
class SelectionMetric:
    """Candidate and reference descriptor rows with their fixed thresholds."""

    candidates: np.ndarray
    references: np.ndarray | None
    elements: tuple[str, ...]
    reduction: str
    adaptive: bool
    selection_threshold: float
    completion_threshold: float


def resolve_metric(
    candidates: Sequence[Atoms],
    training: Sequence[Atoms],
    compatible: Sequence[int],
    *,
    plan: GenerationPlan,
    reduction: str,
    adaptive: bool,
    describe: Callable[[Sequence[Atoms], Sequence[str]], np.ndarray],
) -> SelectionMetric:
    """Resolve FPS and completion criteria in the same descriptor basis.

    The two descriptor arrays have shape ``(n_structures, n_features)`` and
    share an element order. Selection uses all training references. Adaptive
    DFT completion uses only protocol-compatible references.
    """
    elements = descriptor_elements([*candidates, *training])
    if not candidates:
        # Every occurrence already has a reference; exact coverage needs no descriptors.
        return SelectionMetric(np.empty((0, 0)), None, elements, reduction, adaptive, 0.0, 0.0)
    points = describe(candidates, elements)
    references = describe(training, elements)
    selection, completion = plan.selection_novelty_threshold, plan.completion_coverage_threshold
    if adaptive:
        selection = adaptive_novelty_threshold(candidates, points, training, references)
        completion = selection
        if len(compatible) != len(training):
            completion = adaptive_novelty_threshold(
                candidates, points, [training[i] for i in compatible],
                references[np.asarray(compatible, dtype=int)],
            )
    return SelectionMetric(points, references, elements, reduction, adaptive, selection, completion)


def trajectory_gaps(
    cache: Path, manifest: CandidatePoolManifest, attempts: Sequence[Mapping[str, Any]],
) -> tuple[set[str], bool]:
    """Return uncovered attempt IDs and whether every scheduled trajectory was identified."""
    state = TrajectoryCoverage(cache, model=manifest.model_sha256)
    missing = {aid for aid, rows in state.attempts.items() if not state.summary(rows)["covered"]}
    identified = set(state.attempts)
    for attempt in attempts:
        aid = attempt.get("scenario_attempt_id")
        if aid:
            identified.add(aid)
            rows = state.attempts.get(aid, ())
            if not len(rows) or attempt.get("usable_frames", len(rows)) != len(rows):
                missing.add(aid)
    return missing, len(identified) == manifest.scheduled_md_runs and all(state.attempt)


def _condition(stratum: str) -> str:
    return "|".join(part for part in stratum.split("|") if not part.startswith("W="))


def rank_candidates(
    candidates: SelectionCandidates, metric: SelectionMetric, training: Sequence[Atoms],
    *, budget: int, element_quotas: Mapping | None, extra_budget: int, missing: set[str],
) -> HierarchicalFPSResult:
    """Rank eligible frames using the shared FPS policy and uncovered trajectory evidence."""
    extra_evidence = []
    if extra_budget:
        for frame, stratum in zip(candidates.frames, candidates.strata, strict=True):
            attempt = str(frame.info.get("scenario_attempt_id", ""))
            extra_evidence.append((_condition(stratum), attempt if attempt in missing else ""))
    return hierarchical_farthest_point_sampling(
        candidates.frames, metric.candidates, candidates.fps_ids, candidates.strata,
        budget=budget, element_count_quotas=element_quotas, extra_budget=extra_budget,
        extra_evidence=extra_evidence, min_novelty=metric.selection_threshold,
        reference_structures=training if candidates.frames else (),
        reference_descriptors=metric.references,
        evidence_groups=[
            str(frame.info["scenario_attempt_id"]) if frame.info.get("scenario_needs_label") else ""
            for frame in candidates.frames
        ],
    )


def _pool_counts(frames, quotas, budget):
    budgets = regular_pool_budgets(quotas, budget)
    if not budgets:
        return {}
    pools = {k: {"regular_quota": q, "regular_selected": 0, "extra_selected": 0} for k, q in budgets.items()}
    for i, frame in enumerate(frames):
        pool = pools.get(str(len(element_set(frame))), pools["other"])
        pool["regular_selected" if i < budget else "extra_selected"] += 1
    for pool in pools.values():
        delta = pool["regular_selected"] - pool["regular_quota"]
        pool.update(released=max(0, -delta), received=max(0, delta))
    return {"element_count_pools": pools}


def _batch_status(count, budget, failed_count, remaining, completion_threshold, gaps):
    if count >= regular_batch_minimum(budget):
        return {"batch_kind": "regular"}
    if count:
        emergency = failed_count > 0 and count >= min(8, budget)
        return {"batch_kind": "emergency" if emergency else "novelty_flush"}
    if gaps is None:
        return {"batch_kind": "coverage_complete" if remaining <= completion_threshold else "no_novel_candidates"}
    missing, all_identified = gaps
    if not all_identified:
        reason = "No novel candidates. Trajectory identities are incomplete; DFT coverage could not be verified."
    elif missing:
        reason = (
            "No candidate exceeded the selection threshold. "
            f"Trajectories with insufficient compatible DFT label coverage: {len(missing)}."
        )
    else:
        reason = "No novel candidates. All sampled trajectories have compatible DFT label coverage."
    return {
        "batch_kind": "coverage_complete" if all_identified and not missing else "no_novel_candidates",
        "uncovered_trajectory_count": len(missing) if all_identified else None,
        "selection_reason": reason,
    }


def publish_selection(
    context: StageContext, manifest: CandidatePoolManifest, candidates: SelectionCandidates,
    metric: SelectionMetric, result: HierarchicalFPSResult, *,
    element_quotas: Mapping | None, extra_budget: int, failed_count: int,
    coverage: Mapping[str, Path], gaps: tuple[set[str], bool] | None, protocol: str | None,
) -> StageOutcome:
    """Write the selected frames, FPS evidence and PCA report from one ordered selection."""
    budget = context.plan.max_selected
    selected = [candidates.frames[i] for i in result.selected_indices]
    count = len(selected)
    selected_path = context.work_dir / "selected-input.xyz"
    with staged_output(selected_path) as pending:
        if selected:
            write_extxyz(pending, selected)
        else:
            pending.touch()

    remaining = {}
    for stratum, value in result.remaining_novelty_by_stratum.items():
        condition = _condition(stratum)
        remaining[condition] = max(remaining.get(condition, 0.0), float(value))
    remaining = dict(sorted(remaining.items()))
    groups = [
        {**asdict(group), "element_set": list(group.element_set)}
        for _, group in sorted(result.groups.items())
    ]
    common = {
        "sampling_model_sha256": manifest.model_sha256,
        "route_fingerprints": dict(manifest.route_fingerprints),
        "descriptor_reduction": metric.reduction,
        "descriptor_elements": list(metric.elements),
        "counts_by_stratum": dict(result.counts_by_stratum),
        "remaining_novelty": result.remaining_novelty,
        "batch_ready": bool(selected),
        **_batch_status(count, budget, failed_count, result.remaining_novelty, metric.completion_threshold, gaps),
    }
    if extra_budget:
        base_count = min(budget, count)
        common.update(base_count=base_count, extra_count=count - base_count)

    mode = "auto" if metric.adaptive else "explicit"
    selection = {
        **common, **_pool_counts(selected, element_quotas, budget),
        "generation": context.generation,
        "selected_indices": list(result.selected_indices),
        "selected_ids": list(result.selected_ids),
        "selected_novelty": list(result.selected_novelty),
        "dft_protocol_sha256": protocol,
        "remaining_novelty_by_stratum": dict(result.remaining_novelty_by_stratum),
        "remaining_novelty_by_condition": remaining,
        "regular_minimum": regular_batch_minimum(budget),
        "novelty_mode": mode,
        "resolved_selection_novelty_threshold": metric.selection_threshold,
        "resolved_completion_coverage_threshold": metric.completion_threshold,
        "groups": groups,
    }
    metrics = {
        **common,
        "candidate_count_before_deduplication": manifest.frame_count,
        "candidate_count_after_deduplication": len(candidates.frames),
        "duplicate_candidate_count": candidates.duplicates,
        "selected_count": count,
        "configured_max_selected": budget,
        "regular_batch_minimum": selection["regular_minimum"],
        "failed_md_attempt_count": failed_count,
        "selection_novelty_threshold": metric.selection_threshold,
        "completion_coverage_threshold": metric.completion_threshold,
        "novel_selected_count": sum(value > metric.selection_threshold for value in result.selected_novelty),
        "fps_groups": [
            {key: group[key] for key in (
                "element_set", "candidate_count", "reference_count", "initial_quota",
                "selected_count", "remaining_novelty", "remaining_novelty_by_stratum",
            )}
            for group in groups
        ],
    }
    source = {"generation": context.generation, "model_sha256": manifest.model_sha256}
    if candidates.frames:
        pre_failure = [frame for frame in selected if frame.info.get("md_window") == "pre_failure"]
        selection.update(
            selected_pre_failure_counts={
                key: len(batch) for key, batch in grouped_frames(pre_failure, "scenario_attempt_id").items()
            },
            novel_pre_failure_attempts=sorted({
                str(frame.info["scenario_attempt_id"])
                for frame, distance in zip(selected, result.selected_novelty)
                if frame.info.get("md_window") == "pre_failure" and frame.info.get("scenario_attempt_id")
                and distance > max(metric.selection_threshold, metric.completion_threshold)
            }),
            selected_attempt_ids=sorted({
                str(frame.info["scenario_attempt_id"]) for frame in selected if frame.info.get("scenario_attempt_id")
            }),
        )
        metrics.update(novelty_mode=mode, remaining_novelty_by_condition=remaining)
        source.update(descriptor_reduction=metric.reduction, descriptor_elements=list(metric.elements),
                      candidate_count_before_filtering=manifest.frame_count)

    result_path = atomic_write_json(context.work_dir / "selection-result.json", selection)
    pca = build_selection_pca_report(
        context.work_dir, descriptors=metric.candidates, selected_indices=result.selected_indices,
        candidate_ids=candidates.fps_ids, source=source,
    )
    artifacts = {**coverage, "selected_input": selected_path, "selection_result": result_path,
                 "selection_pca_report": pca.report}
    if pca.chart is not None:
        artifacts["selection_pca"] = pca.chart
    return StageOutcome(artifacts=artifacts, metrics=metrics)
