"""Deterministic element-set hierarchical farthest-point sampling.

This module owns only selection policy.  Descriptor construction and workflow
state remain outside it so the same algorithm can serve automatic and manual
sampling paths.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import floor, sqrt
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.distance import cdist


from .row_store import CandidateRecord, DiskRows


ElementSet = tuple[str, ...]


@dataclass(frozen=True)
class FPSGroupReport:
    """Selection diagnostics for one exact element-set group."""

    element_set: ElementSet
    candidate_count: int
    reference_count: int
    initial_quota: int
    selected_count: int
    selected_ids: tuple[str, ...]
    counts_by_stratum: Mapping[str, int]
    remaining_novelty_by_stratum: Mapping[str, float]
    remaining_novelty: float


@dataclass(frozen=True)
class HierarchicalFPSResult:
    """Result of an element-set hierarchical FPS selection."""

    selected_indices: tuple[int, ...]
    selected_ids: tuple[str, ...]
    selected_novelty: tuple[float, ...]
    groups: Mapping[ElementSet, FPSGroupReport]
    counts_by_stratum: Mapping[str, int]
    remaining_novelty_by_stratum: Mapping[str, float]
    remaining_novelty: float


@dataclass(frozen=True)
class FarthestPointResult:
    """Result from the shared single-group FPS interface."""

    selected_indices: tuple[int, ...]
    selected_ids: tuple[str, ...]
    selected_novelty: tuple[float, ...]
    counts_by_stratum: Mapping[str, int]
    remaining_novelty: float


@dataclass
class _GroupState:
    key: ElementSet
    original_indices: np.ndarray
    ids: tuple[str, ...]
    strata: tuple[str, ...]
    points: np.ndarray
    distances: np.ndarray
    reference_count: int
    quota: int
    available: np.ndarray
    selected_local: list[int]
    selected_novelty: list[float]
    counts_by_stratum: Counter[str]

    def eligible(self, min_novelty: float) -> np.ndarray:
        indices = np.flatnonzero(self.available)
        if not len(indices):
            return indices
        # A group without a warm-start reference needs one deterministic seed,
        # even when its only candidate lies exactly at the group centroid.
        if not self.reference_count and not self.selected_local:
            return indices[self.distances[indices] >= min_novelty]
        return indices[self.distances[indices] > min_novelty]

    def next_candidate(self, min_novelty: float) -> int | None:
        eligible = self.eligible(min_novelty)
        if not len(eligible):
            return None
        # Novelty is primary. An uncovered stratum only breaks equal-distance
        # ties; coverage must not promote a near-reference frame over new data.
        distances = self.distances[eligible]
        tied = eligible[distances == distances.max()]
        if len(tied) == 1:
            return int(tied[0])
        return int(min(tied, key=lambda i: (bool(self.counts_by_stratum[self.strata[i]]), self.ids[i])))

    def select(self, index: int) -> None:
        first_without_reference = (
            not self.reference_count and not self.selected_local
        )
        self.selected_local.append(index)
        self.selected_novelty.append(float(self.distances[index]))
        self.counts_by_stratum[self.strata[index]] += 1
        self.available[index] = False
        new_distances = _nearest_distances(self.points, self.points[index : index + 1])
        self.distances = (
            new_distances
            if first_without_reference
            else np.minimum(self.distances, new_distances)
        )

    def remaining_novelty(self) -> float:
        return float(self.distances[self.available].max(initial=0.0))

    def remaining_novelty_by_stratum(self) -> dict[str, float]:
        maxima = dict.fromkeys(self.strata, 0.0)
        for i in np.flatnonzero(self.available):
            stratum = self.strata[i]
            if self.distances[i] > maxima[stratum]:
                maxima[stratum] = float(self.distances[i])
        return dict(sorted(maxima.items()))


def element_set(structure: Any) -> ElementSet:
    """Return the sorted unique chemical symbols of an ASE-like structure."""

    if isinstance(structure, CandidateRecord):
        return structure.elements
    try:
        symbols = structure.get_chemical_symbols()
    except AttributeError as error:
        raise TypeError(
            "structures must provide get_chemical_symbols()"
        ) from error
    key = tuple(sorted(set(str(symbol) for symbol in symbols)))
    if not key:
        raise ValueError("structures must contain at least one atom")
    return key


def _validate_descriptors(
    values: np.ndarray,
    *,
    expected_rows: int,
    name: str,
    feature_count: int | None = None,
) -> np.ndarray:
    array = values if isinstance(values, DiskRows) else np.asarray(values)
    if not isinstance(array, DiskRows) and array.dtype != np.float32:
        array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if len(array) != expected_rows:
        raise ValueError(f"{name} rows must match its structures")
    if feature_count is not None and array.shape[1] != feature_count:
        raise ValueError("candidate and reference feature dimensions must match")
    if not isinstance(array, DiskRows) and not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def regular_pool_budgets(quotas: Mapping[int | str, int] | None, budget: int) -> dict[str, int]:
    """Reserve regular seats by element count; all unlisted counts share the remainder."""
    if quotas is None:
        return {}
    if not isinstance(quotas, Mapping):
        raise ValueError("element_count_quotas must map element counts to regular seat counts")
    pools = {}
    for count, seats in quotas.items():
        key = str(count)
        if not key.isascii() or not key.isdecimal() or key.startswith("0") or key in pools:
            raise ValueError("element_count_quotas keys must be distinct positive element counts")
        if type(seats) is not int or seats < 0:
            raise ValueError("element_count_quotas values must be non-negative integers")
        pools[key] = seats
    if pools:
        remaining = budget - sum(pools.values())
        if remaining < 0:
            raise ValueError("element_count_quotas exceed the regular selection budget")
        pools["other"] = remaining
    return pools


def _sqrt_quotas(
    group_sizes: Mapping[ElementSet, int],
    budget: int,
) -> dict[ElementSet, int]:
    """Apportion ``budget`` by sqrt(group size), with one seat per group."""

    keys = sorted(group_sizes)
    if budget < len(keys):
        raise ValueError(
            "selection budget is smaller than the number of non-empty "
            "element-set groups"
        )
    quotas = {key: 1 for key in keys}
    remaining = budget - len(keys)
    while remaining:
        active = [
            key for key in keys if quotas[key] < int(group_sizes[key])
        ]
        if not active:
            break
        total_weight = sum(sqrt(group_sizes[key]) for key in active)
        shares = {
            key: remaining * sqrt(group_sizes[key]) / total_weight
            for key in active
        }
        allocated = 0
        for key in active:
            extra = min(
                int(group_sizes[key]) - quotas[key],
                floor(shares[key]),
            )
            quotas[key] += extra
            allocated += extra
        remaining -= allocated
        if not remaining:
            break
        active = [
            key for key in keys if quotas[key] < int(group_sizes[key])
        ]
        if not active:
            break
        winner = min(
            active,
            key=lambda key: (
                -(shares.get(key, 0.0) - floor(shares.get(key, 0.0))),
                key,
            ),
        )
        quotas[winner] += 1
        remaining -= 1
    return quotas


def _normalized_group(
    points: np.ndarray,
    references: np.ndarray,
    *,
    fallback_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    center, scale = _group_scale(
        references if len(references) else points, fallback_scale
    )
    normalized_points = (points - center) / scale
    normalized_references = (references - center) / scale
    return normalized_points, normalized_references


_FLOAT32_EPS = float(np.finfo(np.float32).eps)
# Descriptors are computed or stored in float32 before scaling, even when cast
# to float64 here. Treat spreads within a small float32 rounding band—both in
# absolute terms and relative to |center| and fallback_scale—as degenerate so
# single-precision ULP jitter cannot act as a tiny denominator.
_MIN_SCALE_ABS = _FLOAT32_EPS
_MIN_SCALE_REL = 64.0 * _FLOAT32_EPS


def _scale_floor(
    center: np.ndarray,
    fallback_scale: np.ndarray | None = None,
) -> np.ndarray:
    floor = np.maximum(_MIN_SCALE_ABS, _MIN_SCALE_REL * np.abs(center))
    if fallback_scale is not None and len(fallback_scale) == len(floor):
        fallback = np.asarray(fallback_scale, dtype=np.float64)
        valid_fallback = np.where(
            np.isfinite(fallback) & (fallback > 0.0), fallback, 0.0
        )
        floor = np.maximum(floor, _MIN_SCALE_REL * valid_fallback)
    return floor


def _pooled_scale(references):
    if len(references) < 2:
        return None
    _, scale = _group_scale(references)
    return scale


def _group_scale(fit, fallback_scale=None):
    # A warm-started FPS group measures novelty relative to the training set,
    # so candidates must not influence the coordinate system that defines
    # training-set resolution. When a group feature has zero or float32-noise
    # spread, fall back to the pooled reference standard deviation (or 1.0 if
    # the fallback itself is degenerate) so cross-group novelty scales match.
    fit = np.asarray(fit, dtype=np.float64)
    center = np.median(fit, axis=0)
    scale = np.std(fit, axis=0)
    base_floor = _scale_floor(center)
    floor = _scale_floor(center, fallback_scale)
    degenerate = (~np.isfinite(scale)) | (scale < floor)
    if degenerate.any():
        if fallback_scale is not None and len(fallback_scale) == len(scale):
            scale = np.where(
                degenerate, np.asarray(fallback_scale, dtype=np.float64), scale
            )
        scale[(~np.isfinite(scale)) | (scale < base_floor)] = 1.0
    return center, scale


def _disk_group(points, indices, references, pooled_scale, dtype):
    group = points.subset(indices)
    if len(references):
        center, scale = _group_scale(references, pooled_scale)
    else:
        # Exact medians for unseen compositions, including a single dominant group.
        # Gather columns in tiles so even this cold start fits the working budget.
        width = group.shape[1]
        tile = max(1, min(width, (64 << 20) // (8 * len(group))))
        center, scale = np.empty(width), np.empty(width)
        for col in range(0, width, tile):
            cols = slice(col, min(width, col + tile))
            values = np.empty((len(group), cols.stop - col))
            for i in range(0, len(group), 2048):
                values[i : i + 2048] = group[i : i + 2048][:, cols]
            fallback = pooled_scale[cols] if pooled_scale is not None else None
            center[cols], scale[cols] = _group_scale(values, fallback)

    def blocks():
        for start in range(0, len(group), 2048):
            yield ((group[start : start + 2048] - center) / scale).astype(dtype)

    normalized = DiskRows.write(points.path.parent, blocks())
    return normalized, ((references - center) / scale).astype(dtype)


def _nearest_distances(
    points: np.ndarray,
    references: np.ndarray,
    *,
    point_batch_size: int = 4096,
    reference_batch_size: int = 512,
) -> np.ndarray:
    """Return exact nearest-reference distances with bounded peak memory."""

    result = np.full(len(points), np.inf, dtype=np.float64)
    for point_start in range(0, len(points), point_batch_size):
        point_stop = min(point_start + point_batch_size, len(points))
        point_chunk = points[point_start:point_stop]
        chunk_min = np.full(len(point_chunk), np.inf, dtype=np.float64)
        for reference_start in range(0, len(references), reference_batch_size):
            reference_stop = min(
                reference_start + reference_batch_size, len(references)
            )
            reference_chunk = references[reference_start:reference_stop]
            # Subtract coordinates before squaring. ||x||²+||y||²-2x.y
            # creates spurious novelty (or zeros real differences) near x == y.
            squared = cdist(point_chunk, reference_chunk, metric="sqeuclidean")
            chunk_min = np.minimum(
                chunk_min,
                np.maximum(squared, 0.0).min(axis=1),
            )
        result[point_start:point_stop] = np.sqrt(chunk_min)
    return result


@lru_cache(maxsize=1)
def _cuda_distance_kernel():
    import cupy as cp

    # Direct differences retain novelty for nearly identical descriptors.
    return cp.ReductionKernel(
        "T x, T y", "float64 squared",
        "((double)x - (double)y) * ((double)x - (double)y)",
        "a + b", "squared = a", "0", "fps_squared_distance",
    )


def _initial_distances_cuda(points, references):
    try:
        import cupy as cp
    except ImportError:
        # GPU descriptor backends can be installed independently of CuPy.
        return _nearest_distances(points, references)

    kernel = _cuda_distance_kernel()
    result = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 4096):
        block = cp.asarray(points[start : start + 4096])
        nearest = cp.full(len(block), cp.inf, dtype=cp.float64)
        for j in range(0, len(references), 512):
            refs = cp.asarray(references[j : j + 512])
            squared = kernel(block[:, None, :], refs[None, :, :], axis=2)
            cp.minimum(nearest, squared.min(axis=1), out=nearest)
        result[start : start + len(block)] = cp.sqrt(nearest).get()
    return result


def _leave_one_out_nearest_distances(
    points: np.ndarray,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    """Return each point's nearest distinct neighbour with bounded memory."""

    result = np.full(len(points), np.inf, dtype=np.float64)
    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        squared = cdist(points[start:stop], points, metric="sqeuclidean")
        rows = np.arange(stop - start)
        squared[rows, np.arange(start, stop)] = np.inf
        result[start:stop] = np.sqrt(
            np.maximum(squared, 0.0).min(axis=1)
        )
    return result


def adaptive_novelty_threshold(
    candidate_structures: Sequence[Any],
    candidate_descriptors: np.ndarray,
    reference_structures: Sequence[Any],
    reference_descriptors: np.ndarray,
    *,
    quantile: float = 0.1,
    max_references_per_group: int = 2048,
) -> float:
    """Estimate a conservative resolved-distance threshold from known data.

    The threshold is the lower decile of non-zero leave-one-out nearest
    neighbour distances in the normalized training descriptors.  Candidates
    closer than that are already inside the resolution represented by the
    training set.  Exact element sets are calibrated independently before the
    distances are pooled.
    """

    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    if max_references_per_group < 2:
        raise ValueError("max_references_per_group must be at least two")
    points = _validate_descriptors(
        candidate_descriptors,
        expected_rows=len(candidate_structures),
        name="candidate_descriptors",
    )
    references = _validate_descriptors(
        reference_descriptors,
        expected_rows=len(reference_structures),
        name="reference_descriptors",
        feature_count=points.shape[1],
    )
    candidate_keys = tuple(element_set(value) for value in candidate_structures)
    reference_keys = tuple(element_set(value) for value in reference_structures)
    pooled_scale = _pooled_scale(references)
    distances: list[float] = []
    for key in sorted(set(candidate_keys)):
        group_references = references[
            [index for index, value in enumerate(reference_keys) if value == key]
        ]
        if len(group_references) < 2:
            continue
        _, normalized_references = _normalized_group(
            points[:0], group_references, fallback_scale=pooled_scale
        )
        if len(normalized_references) > max_references_per_group:
            indices = np.linspace(
                0,
                len(normalized_references) - 1,
                max_references_per_group,
                dtype=int,
            )
            normalized_references = normalized_references[indices]
        nearest = _leave_one_out_nearest_distances(normalized_references)
        distances.extend(
            float(value)
            for value in nearest
            if np.isfinite(value) and value > 1.0e-12
        )
    if not distances:
        return 0.0
    return float(np.quantile(np.asarray(distances), quantile))


def farthest_point_sampling(
    candidate_descriptors: np.ndarray,
    *,
    budget: int,
    min_novelty: float = 0.0,
    reference_descriptors: np.ndarray | None = None,
    candidate_ids: Sequence[str] | None = None,
    strata: Sequence[str] | None = None,
) -> FarthestPointResult:
    """Select one deterministic FPS group; strata break equal-novelty ties.

    ``min_novelty`` is a strict gate after the deterministic no-reference seed.
    Exact duplicates of a reference or selected candidate are therefore never
    selected, including when the threshold is zero.
    """

    if budget < 0:
        raise ValueError("budget must be non-negative")
    if min_novelty < 0:
        raise ValueError("min_novelty must be non-negative")
    points = np.asarray(candidate_descriptors, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError("candidate_descriptors must be a two-dimensional array")
    if not np.isfinite(points).all():
        raise ValueError("candidate_descriptors must contain only finite values")
    if reference_descriptors is None:
        references = np.empty((0, points.shape[1]), dtype=np.float64)
    else:
        references = np.asarray(reference_descriptors, dtype=np.float64)
        if references.ndim != 2 or references.shape[1] != points.shape[1]:
            raise ValueError(
                "candidate and reference descriptors must have matching features"
            )
        if not np.isfinite(references).all():
            raise ValueError(
                "reference_descriptors must contain only finite values"
            )
    ids = tuple(
        str(value)
        for value in (
            candidate_ids
            if candidate_ids is not None
            else (f"{index:012d}" for index in range(len(points)))
        )
    )
    if len(ids) != len(points):
        raise ValueError("candidate_ids must match candidate descriptors")
    if len(set(ids)) != len(ids):
        raise ValueError("candidate_ids must be unique")
    group_names = tuple(
        str(value)
        for value in (
            strata if strata is not None else ("all" for _ in range(len(points)))
        )
    )
    if len(group_names) != len(points):
        raise ValueError("strata must match candidate descriptors")
    if not len(points) or budget == 0:
        return FarthestPointResult((), (), (), {}, 0.0)

    original_indices = np.arange(len(points))
    order = np.asarray(sorted(range(len(points)), key=lambda index: ids[index]))
    points = points[order]
    original_indices = original_indices[order]
    ids = tuple(ids[index] for index in order)
    group_names = tuple(group_names[index] for index in order)
    normalized_points, normalized_references = _normalized_group(
        points, references
    )
    if len(normalized_references):
        distances = _nearest_distances(
            normalized_points, normalized_references
        )
    else:
        distances = np.linalg.norm(
            normalized_points - normalized_points.mean(axis=0),
            axis=1,
        )
    state = _GroupState(
        key=(),
        original_indices=original_indices,
        ids=ids,
        strata=group_names,
        points=normalized_points,
        distances=distances,
        reference_count=len(normalized_references),
        quota=min(int(budget), len(points)),
        available=np.ones(len(points), dtype=bool),
        selected_local=[],
        selected_novelty=[],
        counts_by_stratum=Counter(),
    )
    while len(state.selected_local) < state.quota:
        candidate = state.next_candidate(min_novelty)
        if candidate is None:
            break
        state.select(candidate)
    return FarthestPointResult(
        selected_indices=tuple(
            int(state.original_indices[index]) for index in state.selected_local
        ),
        selected_ids=tuple(state.ids[index] for index in state.selected_local),
        selected_novelty=tuple(state.selected_novelty),
        counts_by_stratum=dict(sorted(state.counts_by_stratum.items())),
        remaining_novelty=state.remaining_novelty(),
    )


def _unseen_evidence(values, seen):
    """Index repeated evidence labels once for all extra-seat rounds."""
    labels = {}
    codes = np.fromiter((labels.setdefault(value, len(labels)) for value in values), dtype=np.intp)
    return codes, np.array([label not in seen for label in labels], dtype=bool)


def hierarchical_farthest_point_sampling(
    candidate_structures: Sequence[Any],
    candidate_descriptors: np.ndarray,
    candidate_ids: Sequence[str],
    strata: Sequence[str],
    *,
    budget: int,
    min_novelty: float = 0.0,
    reference_structures: Sequence[Any] = (),
    reference_descriptors: np.ndarray | None = None,
    evidence_groups: Sequence[str] | None = None,
    element_count_quotas: Mapping[int | str, int] | None = None,
    extra_budget: int = 0,
    extra_evidence: Sequence[tuple[str, str]] = (),
    cuda_initialization: bool = False,
) -> HierarchicalFPSResult:
    """Select candidates using element groups, stratum anchors, and conditional FPS.

    Exact element sets define the outer groups.  Initial group quotas are
    proportional to the square root of candidate group size and guarantee one
    slot per non-empty group.  FPS inside a group is warm-started only by
    reference structures with that same element set.  Unused quota is
    redistributed to other groups that still have candidates above
    ``min_novelty``. Optional extra seats use (condition, missing attempt) metadata
    after the regular selection. An empty attempt has no evidence priority.
    Optional element-count pools exhaust eligible candidates within their
    regular budgets before releasing unused seats to global FPS.
    """

    if budget < 0:
        raise ValueError("budget must be non-negative")
    if min_novelty < 0:
        raise ValueError("min_novelty must be non-negative")
    if len(candidate_structures) != len(candidate_ids) or len(
        candidate_structures
    ) != len(strata):
        raise ValueError("candidate metadata must match candidate structures")
    if evidence_groups is not None and len(evidence_groups) != len(candidate_ids):
        raise ValueError("evidence groups must match candidates")
    if type(extra_budget) is not int or extra_budget < 0:
        raise ValueError("extra_budget must be a non-negative integer")
    if extra_budget and len(extra_evidence) != len(candidate_ids):
        raise ValueError("extra evidence metadata must match candidate structures")
    ids = tuple(str(value) for value in candidate_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("candidate_ids must be unique")

    points = _validate_descriptors(
        candidate_descriptors,
        expected_rows=len(candidate_structures),
        name="candidate_descriptors",
    )
    if reference_descriptors is None:
        references = np.empty((0, points.shape[1]), dtype=np.float64)
    else:
        references = _validate_descriptors(
            reference_descriptors,
            expected_rows=len(reference_structures),
            name="reference_descriptors",
            feature_count=points.shape[1],
        )
    if reference_descriptors is None and reference_structures:
        raise ValueError(
            "reference_descriptors are required when reference_structures "
            "are provided"
        )
    if reference_descriptors is not None and len(reference_structures) != len(
        references
    ):
        raise ValueError(
            "reference structures and descriptors must have the same length"
        )
    requested = regular_pool_budgets(element_count_quotas, budget)
    if not len(candidate_structures):
        return HierarchicalFPSResult((), (), (), {}, {}, {}, 0.0)

    candidate_keys = tuple(element_set(value) for value in candidate_structures)
    reference_keys = tuple(element_set(value) for value in reference_structures)
    group_sizes = Counter(candidate_keys)
    effective_budget = min(int(budget), len(candidate_structures))
    pools = {}
    if requested:
        for key in group_sizes:
            count = str(len(key))
            pool = count if count in requested else "other"
            pools.setdefault(pool, {})[key] = group_sizes[key]
        quotas = {}
        for pool, sizes in pools.items():
            slots = min(requested[pool], sum(sizes.values()))
            # With fewer seats than element sets, let their eligible novelty compete.
            quotas.update(_sqrt_quotas(sizes, slots) if slots >= len(sizes) else dict.fromkeys(sizes, 0))
    else:
        quotas = (
            _sqrt_quotas(group_sizes, effective_budget)
            if effective_budget >= len(group_sizes)
            else dict.fromkeys(group_sizes, 0)
        )

    pooled_scale = _pooled_scale(references)

    states: dict[ElementSet, _GroupState] = {}
    for key in sorted(group_sizes):
        group_indices = [
            index for index, value in enumerate(candidate_keys) if value == key
        ]
        reference_indices = [
            index for index, value in enumerate(reference_keys) if value == key
        ]
        # For a cold start preserve the legacy reduction order for its fitted metric.
        if not isinstance(points, DiskRows) or not reference_indices:
            group_indices.sort(key=ids.__getitem__)
        group_references = references[reference_indices]
        single = points.dtype == np.float32 and (
            not len(references) or references.dtype == np.float32
        )
        if isinstance(points, DiskRows):
            normalized_points, normalized_references = _disk_group(
                points,
                group_indices,
                group_references,
                pooled_scale,
                np.float32 if single else np.float64,
            )
        else:
            normalized_points, normalized_references = _normalized_group(
                points[group_indices], group_references, fallback_scale=pooled_scale
            )
            if single:
                normalized_points = normalized_points.astype(np.float32)
                normalized_references = normalized_references.astype(np.float32)
        if len(normalized_references):
            initial = _initial_distances_cuda if cuda_initialization else _nearest_distances
            distances = initial(normalized_points, normalized_references)
        else:
            if isinstance(normalized_points, DiskRows):
                center = np.zeros((1, points.shape[1]), dtype=np.float64)
                for i in range(0, len(normalized_points), 2048):
                    center += normalized_points[i : i + 2048].sum(
                        axis=0, dtype=np.float64
                    )
                center /= len(normalized_points)
            else:
                center = normalized_points.mean(axis=0, dtype=np.float64, keepdims=True)
            distances = _nearest_distances(normalized_points, center)
        states[key] = _GroupState(
            key=key,
            original_indices=np.asarray(group_indices, dtype=int),
            ids=tuple(ids[index] for index in group_indices),
            strata=tuple(str(strata[index]) for index in group_indices),
            points=normalized_points,
            distances=distances,
            reference_count=len(reference_indices),
            quota=quotas[key],
            available=np.ones(len(group_indices), dtype=bool),
            selected_local=[],
            selected_novelty=[],
            counts_by_stratum=Counter(),
        )

    # First honor each group's sqrt-size quota.
    for key in sorted(states):
        state = states[key]
        if evidence_groups is not None:
            pending = {evidence_groups[index] for index in state.original_indices} - {""}
            # Leave at least half of a multi-seat quota for ordinary novelty sampling.
            evidence_quota = min(state.quota, max(1, state.quota // 2))
            while pending and len(state.selected_local) < evidence_quota:
                eligible = (
                    i for i in state.eligible(min_novelty)
                    if evidence_groups[state.original_indices[i]] in pending
                )
                candidate = min(eligible, key=lambda i: (-state.distances[i], state.ids[i]), default=None)
                if candidate is None:
                    break
                state.select(candidate)
                pending.remove(evidence_groups[state.original_indices[candidate]])
        while len(state.selected_local) < state.quota:
            candidate = state.next_candidate(min_novelty)
            if candidate is None:
                break
            state.select(candidate)

    # Then redistribute unused seats by the best still-eligible novelty.  This
    # never fills a budget with structures below the novelty threshold.
    def redistribute(group_states, limit):
        selected_count = sum(len(state.selected_local) for state in group_states)
        while selected_count < limit:
            choices = [
                (state.next_candidate(min_novelty), state)
                for state in group_states
            ]
            choices = [
                (index, state)
                for index, state in choices
                if index is not None
            ]
            if not choices:
                break
            index, state = min(
                choices,
                key=lambda item: (
                    -float(item[1].distances[item[0]]),
                    item[1].key,
                    item[1].ids[item[0]],
                ),
            )
            state.select(index)
            selected_count += 1

    for pool, sizes in pools.items():
        redistribute([states[key] for key in sizes], requested[pool])
    redistribute(states.values(), effective_budget)

    # Preserve the regular prefix, including its historical element-group order.
    selections = [
        (int(state.original_indices[i]), novelty)
        for state in states.values()
        for i, novelty in zip(state.selected_local, state.selected_novelty, strict=True)
    ]
    if extra_budget:
        conditions, unseen_condition = _unseen_evidence(
            (condition for condition, _ in extra_evidence),
            {extra_evidence[i][0] for i, _ in selections},
        )
        attempts, unseen_attempt = _unseen_evidence(
            (attempt for _, attempt in extra_evidence),
            {""} | {extra_evidence[i][1] for i, _ in selections},
        )
        for _ in range(extra_budget):
            best = None
            for key, state in states.items():
                eligible = state.eligible(min_novelty)
                if not len(eligible):
                    continue
                rows = state.original_indices[eligible]
                missing = unseen_attempt[attempts[rows]]
                new_condition = missing & unseen_condition[conditions[rows]]
                if new_condition.any():
                    tier = 0
                    eligible = eligible[new_condition]
                elif missing.any():
                    tier = 1
                    eligible = eligible[missing]
                else:
                    tier = 2
                distances = state.distances[eligible]
                tied = eligible[distances == distances.max()]
                i = int(tied[0] if len(tied) == 1 else min(tied, key=state.ids.__getitem__))
                priority = (tier, -state.distances[i], key, i)
                if best is None or priority < best:
                    best = priority
            if best is None:
                break
            _, _, key, i = best
            state = states[key]
            state.select(i)
            index = int(state.original_indices[i])
            selections.append((index, state.selected_novelty[-1]))
            unseen_condition[conditions[index]] = False
            unseen_attempt[attempts[index]] = False

    reports: dict[ElementSet, FPSGroupReport] = {}
    total_counts: Counter[str] = Counter()
    for key, state in states.items():
        selected_ids = tuple(state.ids[index] for index in state.selected_local)
        total_counts.update(state.counts_by_stratum)
        reports[key] = FPSGroupReport(
            element_set=key,
            candidate_count=len(state.ids),
            reference_count=state.reference_count,
            initial_quota=state.quota,
            selected_count=len(state.selected_local),
            selected_ids=selected_ids,
            counts_by_stratum=dict(sorted(state.counts_by_stratum.items())),
            remaining_novelty_by_stratum=(
                state.remaining_novelty_by_stratum()
            ),
            remaining_novelty=state.remaining_novelty(),
        )

    # The selection sequence is deterministic by policy.  It is intentionally
    # not sorted after the fact because novelty values describe that sequence.
    return HierarchicalFPSResult(
        selected_indices=tuple(i for i, _ in selections),
        selected_ids=tuple(ids[i] for i, _ in selections),
        selected_novelty=tuple(novelty for _, novelty in selections),
        groups=reports,
        counts_by_stratum=dict(sorted(total_counts.items())),
        remaining_novelty_by_stratum={
            stratum: max(
                (
                    report.remaining_novelty_by_stratum.get(stratum, 0.0)
                    for report in reports.values()
                ),
                default=0.0,
            )
            for stratum in sorted(
                {
                    stratum
                    for report in reports.values()
                    for stratum in report.remaining_novelty_by_stratum
                }
            )
        },
        remaining_novelty=max(
            (report.remaining_novelty for report in reports.values()),
            default=0.0,
        ),
    )


__all__ = [
    "ElementSet",
    "FarthestPointResult",
    "FPSGroupReport",
    "HierarchicalFPSResult",
    "adaptive_novelty_threshold",
    "element_set",
    "farthest_point_sampling",
    "hierarchical_farthest_point_sampling",
]
