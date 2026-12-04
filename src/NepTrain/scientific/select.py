"""Unified structure selection engine shared by standalone CLI and active-learning workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list
import numpy as np

from NepTrain import NepTrainError
from NepTrain.runtime.persistence import atomic_write_json
from .data import compatible_dft_reference, known_labeled_structure_ids, structure_id
from .descriptors import (
    ELEMENTWISE_MEAN_STD,
    GLOBAL_MEAN,
    DescriptorCalculator,
    descriptor_elements,
    reduce_atomic_descriptors,
)
from .fps import (
    HierarchicalFPSResult,
    adaptive_novelty_threshold,
    hierarchical_farthest_point_sampling,
)
from .row_store import DiskRows
from .reporting import build_selection_pca_report
from .structures import read_structures
from .xyz import write_extxyz


class SelectionError(ValueError, NepTrainError):
    """Raised when structure selection inputs or options are invalid."""


@dataclass(frozen=True)
class SelectionResult:
    selected_frames: tuple[Atoms, ...]
    selected_indices: tuple[int, ...]
    selected_ids: tuple[str, ...]
    novelty_threshold: float
    fps_result: HierarchicalFPSResult
    candidate_descriptors: np.ndarray
    candidate_ids: tuple[str, ...]
    report: dict[str, Any]
    output_path: Path | None = None
    report_path: Path | None = None
    pca_chart_path: Path | None = None


def is_structure_reasonable(atoms: Atoms, min_distance_factor: float = 0.6) -> bool:
    """Reject structures with overlapping atoms closer than min_distance_factor * (r_i + r_j)."""
    if len(atoms) < 2:
        return True
    numbers = atoms.numbers
    radii = covalent_radii[numbers]
    cutoff = float(2.0 * radii.max() * min_distance_factor)
    if cutoff <= 0.0:
        return True
    try:
        i_idx, j_idx, distances = neighbor_list("ijd", atoms, cutoff)
    except Exception:
        return True
    if len(distances) == 0:
        return True
    limits = min_distance_factor * (radii[i_idx] + radii[j_idx])
    return bool(np.all(distances >= limits))


def compute_structure_descriptors(
    frames: Sequence[Atoms],
    *,
    nep_model: str | Path | None = None,
    inference_backend: str = "auto",
    reduction: str = GLOBAL_MEAN,
    elements: Sequence[str] | None = None,
    soap_kwargs: Mapping[str, Any] | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute structure-level descriptors in bounded memory with guaranteed cleanup."""
    if nep_model is not None:
        calc_ctx = DescriptorCalculator(
            "nep", model_file=str(nep_model), backend=inference_backend
        )
    else:
        kwargs = dict(soap_kwargs or {})
        if "species" not in kwargs:
            kwargs["species"] = list(elements or descriptor_elements(frames))
        kwargs.setdefault("r_cut", 5.0)
        kwargs.setdefault("n_max", 8)
        kwargs.setdefault("l_max", 6)
        kwargs.setdefault("periodic", True)
        calc_ctx = DescriptorCalculator("soap", **kwargs)

    with calc_ctx as calc:
        elem_order = tuple(elements or descriptor_elements(frames))
        width = calc.feature_dim
        if reduction != GLOBAL_MEAN:
            width *= 2 * max(1, len(elem_order))
        result = np.empty((len(frames), width), dtype=np.float32)
        batch_size = max(1, batch_size)
        for start in range(0, len(frames), batch_size):
            batch = frames[start : start + batch_size]
            if reduction == GLOBAL_MEAN:
                rows = calc.get_structures_descriptors(batch)
            else:
                atomic = calc.get_structures_atomic_descriptors(batch)
                rows = reduce_atomic_descriptors(
                    batch, atomic, reduction=ELEMENTWISE_MEAN_STD, elements=elem_order
                )
            if rows.shape != (len(batch), width):
                raise ValueError("descriptor batch dimensions do not match the input structures")
            result[start : start + len(batch)] = rows
        return result


def _filtered_rows(descriptors: np.ndarray, indices: list[int]) -> np.ndarray:
    # All callers collect unique indices in original order.
    if isinstance(descriptors, DiskRows):
        return descriptors.subset(indices)
    rows = np.asarray(descriptors)
    if len(indices) == len(rows) and (not indices or indices[-1] == len(rows) - 1):
        return rows
    return rows[indices]


def resolve_selection_threshold(
    candidates: Sequence[Atoms],
    candidate_descriptors: np.ndarray,
    references: Sequence[Atoms],
    reference_descriptors: np.ndarray,
    *,
    novelty: float | str = "auto",
    compatible_dft_backend: str | None = None,
    compatible_dft_protocols: Sequence[str] = (),
    _candidate_ids: Sequence[str] | None = None,
) -> float:
    """Resolve one canonical numeric novelty threshold using protocol-compatible references.

    Shared by BOTH local ``stages/select.py`` and distributed ``stage_worker.py`` so
    both paths feed the exact same threshold to ``build_coverage`` and ``select_structures``.
    """
    if novelty != "auto":
        return float(novelty)
    if compatible_dft_backend and compatible_dft_protocols:
        trusted_idx = [
            i
            for i, f in enumerate(references)
            if compatible_dft_reference(f, compatible_dft_backend, compatible_dft_protocols)
        ]
        trusted_refs = [references[i] for i in trusted_idx]
        trusted_desc = _filtered_rows(reference_descriptors, trusted_idx)
    else:
        trusted_refs = list(references)
        trusted_desc = np.asarray(reference_descriptors, dtype=np.float64)

    known_ids = known_labeled_structure_ids(trusted_refs) if trusted_refs else set()
    kept_idx: list[int] = []
    filtered_cands: list[Atoms] = []
    seen: set[str] = set()
    ids = map(structure_id, candidates) if _candidate_ids is None else _candidate_ids
    for i, (f, sid) in enumerate(zip(candidates, ids, strict=True)):
        if sid in known_ids or sid in seen:
            continue
        seen.add(sid)
        kept_idx.append(i)
        filtered_cands.append(f)

    if len(trusted_refs) < 2 or not filtered_cands:
        return 0.0
    cand_arr = _filtered_rows(candidate_descriptors, kept_idx)
    return float(
        adaptive_novelty_threshold(
            filtered_cands,
            cand_arr,
            trusted_refs,
            trusted_desc,
        )
    )


def select_structures(
    candidates: Sequence[Atoms],
    *,
    references: Sequence[Atoms] = (),
    candidate_descriptors: np.ndarray | None = None,
    reference_descriptors: np.ndarray | None = None,
    nep_model: str | Path | None = None,
    inference_backend: str = "auto",
    max_selected: int = 32,
    max_extra_selected: int = 0,
    novelty: float | str = "auto",
    reduction: str = GLOBAL_MEAN,
    element_count_quotas: Mapping[str, int] | None = None,
    filter_unreasonable: bool = False,
    min_distance_factor: float = 0.6,
    seed: int = 0,
    soap_kwargs: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
    plots_dir: str | Path | None = None,
    extra_priorities: Sequence[float] | None = None,
    extra_missing: Sequence[bool] | None = None,
    compatible_dft_backend: str | None = None,
    compatible_dft_protocols: Sequence[str] = (),
    _candidate_ids: Sequence[str] | None = None,
    _read_selected=None,
) -> SelectionResult:
    """Select diverse, novel candidate structures via element-set hierarchical FPS."""
    if compatible_dft_backend and compatible_dft_protocols:
        trusted_ref_indices = [
            idx
            for idx, f in enumerate(references)
            if compatible_dft_reference(f, compatible_dft_backend, compatible_dft_protocols)
        ]
        trusted_refs = [references[idx] for idx in trusted_ref_indices]
    else:
        trusted_ref_indices = list(range(len(references)))
        trusted_refs = list(references)
    known_ids = known_labeled_structure_ids(trusted_refs) if trusted_refs else set()
    kept_indices: list[int] = []
    filtered_candidates: list[Atoms] = []
    seen_ids: set[str] = set()
    ids = map(structure_id, candidates) if _candidate_ids is None else _candidate_ids
    filtered_ids: list[str] = []
    for idx, (frame, sid) in enumerate(zip(candidates, ids, strict=True)):
        if sid in known_ids or sid in seen_ids:
            continue
        if filter_unreasonable and not is_structure_reasonable(frame, min_distance_factor):
            continue
        seen_ids.add(sid)
        kept_indices.append(idx)
        filtered_candidates.append(frame)
        filtered_ids.append(sid)

    cand_ids = tuple(filtered_ids)
    if candidate_descriptors is None or reference_descriptors is None:
        all_elements = descriptor_elements([*trusted_refs, *filtered_candidates])

    if candidate_descriptors is None:
        cand_desc = compute_structure_descriptors(
            filtered_candidates,
            nep_model=nep_model,
            inference_backend=inference_backend,
            reduction=reduction,
            elements=all_elements,
            soap_kwargs=soap_kwargs,
        )
    else:
        cand_desc = _filtered_rows(candidate_descriptors, kept_indices)

    if reference_descriptors is None:
        ref_desc = compute_structure_descriptors(
            trusted_refs,
            nep_model=nep_model,
            inference_backend=inference_backend,
            reduction=reduction,
            elements=all_elements,
            soap_kwargs=soap_kwargs,
        )
    else:
        ref_desc = _filtered_rows(reference_descriptors, trusted_ref_indices)

    if novelty == "auto":
        threshold = (
            float(
                adaptive_novelty_threshold(
                    filtered_candidates,
                    cand_desc,
                    trusted_refs,
                    ref_desc,
                )
            )
            if len(trusted_refs) >= 2 and len(filtered_candidates) >= 1
            else 0.0
        )
    else:
        threshold = float(novelty)

    strata = tuple(
        str(f.info.get("scenario_id") or f.info.get("route_id") or "default")
        for f in filtered_candidates
    )
    filtered_missing: list[bool] | None = (
        [bool(extra_missing[orig_idx]) for orig_idx in kept_indices]
        if extra_missing is not None
        else None
    )
    extra_ev = tuple(
        (
            strata[i],
            (
                str(
                    filtered_candidates[i].info.get("scenario_attempt_id")
                    or filtered_candidates[i].info.get("attempt_id")
                    or f"missing-{i}"
                )
                if (filtered_missing is None or filtered_missing[i])
                else ""
            ),
        )
        for i in range(len(filtered_candidates))
    )
    has_missing_gaps = bool(filtered_missing is not None and any(filtered_missing))
    effective_extra = max_extra_selected if (filtered_missing is None or has_missing_gaps) else 0

    fps_res = hierarchical_farthest_point_sampling(
        filtered_candidates,
        cand_desc,
        cand_ids,
        strata,
        budget=max_selected,
        reference_structures=trusted_refs if len(trusted_refs) else (),
        reference_descriptors=ref_desc if len(trusted_refs) else None,
        min_novelty=threshold,
        element_count_quotas=element_count_quotas or None,
        extra_budget=effective_extra,
        extra_evidence=extra_ev if effective_extra else (),
        cuda_initialization=inference_backend in ("cuda", "gpu"),
    )

    orig_indices = tuple(kept_indices[i] for i in fps_res.selected_indices)
    selected_frames = (
        tuple(_read_selected(orig_indices))
        if _read_selected is not None
        else tuple(filtered_candidates[i] for i in fps_res.selected_indices)
    )
    selected_ids = tuple(cand_ids[i] for i in fps_res.selected_indices)

    out_file: Path | None = None
    if output_path is not None:
        out_file = write_extxyz(output_path, selected_frames)

    pca_chart: Path | None = None
    if plots_dir is not None and len(filtered_candidates) >= 2 and cand_desc.shape[1] >= 2:
        try:
            pca_artifacts = build_selection_pca_report(
                Path(plots_dir),
                descriptors=cand_desc,
                selected_indices=fps_res.selected_indices,
                candidate_ids=cand_ids,
            )
            pca_chart = pca_artifacts.chart
        except Exception:
            pca_chart = None

    max_nov = float(max(fps_res.selected_novelty)) if fps_res.selected_novelty else float(fps_res.remaining_novelty)
    report_payload: dict[str, Any] = {
        "candidate_count": len(candidates),
        "eligible_count": len(filtered_candidates),
        "reference_count": len(references),
        "selected_count": len(selected_frames),
        "selected_ids": list(selected_ids),
        "selected_indices": list(orig_indices),
        "novelty_threshold": threshold,
        "max_novelty": max_nov,
        "remaining_novelty": float(fps_res.remaining_novelty),
        "novelty_converged": bool(len(selected_frames) == 0),
        "reduction": reduction,
        "group_counts": {",".join(k): g.candidate_count for k, g in fps_res.groups.items()},
        "group_quotas": {",".join(k): g.initial_quota for k, g in fps_res.groups.items()},
        "group_selected": {",".join(k): g.selected_count for k, g in fps_res.groups.items()},
    }
    rep_file: Path | None = None
    if report_path is not None:
        rep_file = atomic_write_json(report_path, report_payload)

    return SelectionResult(
        selected_frames=selected_frames,
        selected_indices=orig_indices,
        selected_ids=selected_ids,
        novelty_threshold=threshold,
        fps_result=fps_res,
        candidate_descriptors=cand_desc,
        candidate_ids=cand_ids,
        report=report_payload,
        output_path=out_file,
        report_path=rep_file,
        pca_chart_path=pca_chart,
    )


def select_from_files(
    candidates_path: str | Path,
    *,
    base_path: str | Path | None = None,
    output_path: str | Path,
    force: bool = False,
    **kwargs: Any,
) -> SelectionResult:
    """File-level entry point for standalone CLI `neptrain select`."""
    out = Path(output_path).expanduser()
    if out.exists() and not force:
        raise SelectionError(f"output already exists: {out} (pass --force to overwrite)")
    cand_frames = read_structures(candidates_path, exclude_output=out)
    ref_frames = read_structures(base_path, allow_empty=True) if base_path else []
    return select_structures(
        cand_frames,
        references=ref_frames,
        output_path=out,
        **kwargs,
    )
