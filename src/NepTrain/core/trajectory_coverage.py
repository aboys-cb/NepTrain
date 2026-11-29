"""Per-occurrence coverage by bound DFT inputs in the frozen selection metric."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from itertools import groupby
import json

import numpy as np
from scipy.spatial import cKDTree

from .fps import _normalized_group, element_set
from .scientific_data import (
    compatible_dft_reference,
    known_labeled_structure_ids,
    structure_id,
    validate_labeled_frame,
)


def _groups(keys):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    return {key: np.asarray(rows, dtype=int) for key, rows in groups.items()}


def _time_blocks(steps, rows, count):
    count = min(count, len(rows))
    t = steps[rows]
    if len(t) < 3 or np.all(np.diff(t) == t[1] - t[0]):
        return np.array_split(rows, count)
    boundaries = np.linspace(t[0], t[-1], count + 1)[1:-1]
    return np.split(rows, np.searchsorted(t, boundaries))


def _branch(frame, seeds):
    info = frame.info
    seed = seeds.get(
        (
            str(info.get("route_fingerprint", "")),
            str(info.get("scenario_structure_id", "")),
        )
    )
    phase = info.get("phase") or (seed.info.get("phase") if seed is not None else "")
    spin = frame.arrays.get("spin")
    order = info.get("magnetic_branch") or (
        seed.info.get("magnetic_branch") if seed is not None else ""
    )
    route = str(info.get("route_id", "")).lower()
    strain = (
        any(word in route for word in ("strain", "tension", "compression", "tensile"))
        or "loading_branch" in info
    )
    if not phase or (spin is not None and not order):
        return "", False, strain
    alignment = None
    if spin is not None:
        ratio = np.linalg.norm(spin.sum(axis=0)) / max(
            np.linalg.norm(spin, axis=1).sum(), 1e-12
        )
        alignment = int(np.digitize(ratio, [0.25, 0.75]))

    loading = None
    if strain:
        if seed is None or ("mc" not in route and not info.get("loading_branch")):
            return "", True, True
        deformation = np.linalg.solve(np.asarray(seed.cell), np.asarray(frame.cell))
        # Keep shear and loading axis in the seed basis as well as signed strain.
        tensor = (deformation @ deformation.T - np.eye(3)) / 2
        components = tensor[np.triu_indices(3)]
        coordinate = (
            np.round(components, 8)
            if info.get("loading_branch")
            else np.floor(components / 0.025)
        )
        loading = [
            str(info.get("loading_branch", info.get("route_id", ""))),
            coordinate.tolist(),
        ]
    rare = (
        strain
        or str(phase).lower() in {"c15", "l12"}
        or str(order).lower().startswith("afm")
    )
    key = [
        frame.get_chemical_formula(empirical=True),
        str(phase),
        str(order),
        alignment,
        loading,
    ]
    return json.dumps(key, separators=(",", ":")), rare, strain


def build_coverage(
    path,
    frames,
    ids,
    features,
    training,
    references,
    seeds,
    *,
    model,
    threshold,
    backend,
    protocol,
    offsets=(),
):
    """Store the baseline once, including duplicate occurrences and their owners."""
    trusted = []
    exact = {}
    for i, frame in enumerate(training):
        if not compatible_dft_reference(frame, backend, protocol):
            continue
        validate_labeled_frame(frame)
        trusted.append(i)
        for key in known_labeled_structure_ids([frame]):
            exact[key] = i

    unique, first, occurrence = np.unique(ids, return_index=True, return_inverse=True)
    if features is None and any(key not in exact for key in unique):
        raise ValueError(
            "exact-only coverage requires a valid DFT reference for every input"
        )
    points = (
        np.asarray([features[key] for key in unique], dtype=np.float64)
        if features is not None
        else np.empty((len(unique), 0))
    )
    reference_points = (
        np.empty_like(references, dtype=np.float64) if references is not None else None
    )
    trusted = np.asarray(trusted, dtype=int)
    ref_groups = _groups([element_set(training[i]) for i in trusted])
    for group, rows in (
        _groups([element_set(frames[i]) for i in first]).items()
        if features is not None
        else ()
    ):
        if group not in ref_groups:
            continue
        ref = trusted[ref_groups[group]]
        points[rows], reference_points[ref] = _normalized_group(
            points[rows], references[ref]
        )

    branch, rare, strain = zip(
        *(_branch(frame, seeds) for frame in frames), strict=True
    )
    # An uncalibrated element set can share exact inputs only.
    branch = [
        key if element_set(f) in ref_groups else "" for f, key in zip(frames, branch)
    ]
    groups = _groups(branch)
    trusted_groups = _groups([_branch(training[i], seeds)[0] for i in trusted])
    distance = np.full(len(frames), np.inf)
    witness = np.full(len(frames), "", dtype="U64")
    source_names = [str(f.info.get("scenario_attempt_id", "")) for f in training]
    attempts = [str(f.info.get("scenario_attempt_id", "")) for f in frames]
    source = np.full(
        len(frames), "", dtype=f"U{max(map(len, source_names + attempts + [' ']))}"
    )
    witness_ids = [
        str(f.info.get("neptrain_input_structure_id") or structure_id(f))
        for f in training
    ]
    for key, rows in groups.items():
        if features is not None and key and key in trusted_groups:
            ref = trusted[trusted_groups[key]]
            dist, nearest = cKDTree(reference_points[ref]).query(
                points[occurrence[rows]]
            )
            owners = ref[nearest]
            distance[rows] = dist
            witness[rows] = [witness_ids[i] for i in owners]
            source[rows] = [source_names[i] for i in owners]
    for i, key in enumerate(ids):
        if key in exact:
            distance[i], witness[i], source[i] = (
                0.0,
                witness_ids[exact[key]],
                source_names[exact[key]],
            )
    branch_names, branches = np.unique(branch, return_inverse=True)
    if len(offsets) not in (0, len(frames)):
        raise ValueError("candidate EXTXYZ offsets do not match coverage occurrences")
    np.savez_compressed(
        path,
        offsets=np.asarray(offsets, dtype=int),
        model=model,
        protocol=protocol,
        backend=backend,
        threshold=threshold,
        ids=unique,
        points=points,
        window=[str(f.info.get("md_window", "")) for f in frames],
        occurrence=occurrence,
        attempt=attempts,
        branch=branches,
        branch_names=branch_names,
        rare=rare,
        strain=strain,
        loading=[str(f.info.get("loading_branch", "")) for f in frames],
        distance=distance,
        witness=witness,
        source=source,
        exact=[key in exact for key in ids],
        step=[int(f.info.get("frame_step", f.info.get("md_step", 0))) for f in frames],
    )
    return path


class TrajectoryCoverage:
    def __init__(self, path, *, model):
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["model"]) != model:
                raise ValueError(
                    "coverage features belong to a different sampling model"
                )
            for name in (
                "points",
                "ids",
                "occurrence",
                "branch",
                "branch_names",
                "distance",
                "witness",
                "source",
                "exact",
                "step",
                "rare",
                "strain",
                "attempt",
            ):
                setattr(self, name, archive[name])
            self.loading = (
                archive["loading"]
                if "loading" in archive
                else np.full(len(self.step), "")
            )
            self.window = (
                archive["window"]
                if "window" in archive
                else np.full(len(self.step), "")
            )
            self.offsets = (
                archive["offsets"] if "offsets" in archive else np.empty(0, dtype=int)
            )
            self.threshold = float(archive["threshold"])
            self.backend = str(archive["backend"])
            self.protocol = str(archive["protocol"])
        self.groups = _groups(self.branch)
        self.owners = _groups(self.occurrence)
        self.by_id = {key: i for i, key in enumerate(self.ids)}
        self.attempts = {
            k: rows[np.argsort(self.step[rows], kind="stable")]
            for k, rows in _groups(self.attempt).items()
            if k
        }
        self.weights = np.zeros(len(self.step))
        self.endpoints = np.zeros(len(self.step), dtype=bool)
        for rows in self.attempts.values():
            for name, run in groupby(rows, key=self.loading.__getitem__):
                if name:
                    ix = list(run)
                    self.endpoints[[ix[0], ix[-1]]] = True
            delta = np.diff(self.step[rows])
            if len(delta) and np.all(delta > 0):
                widths = (np.r_[delta[0], delta] + np.r_[delta, delta[-1]]) / 2
                self.weights[rows] = widths / widths.sum()
            else:
                self.weights[rows] = 1 / len(rows)

    def credit(self, successes):
        """Credit exact physical aliases everywhere, and only compatible neighbours."""
        grouped = defaultdict(list)
        for key, owner in successes.items():
            for row in self.owners[self.by_id[key]]:
                if self.attempt[row] == owner:
                    grouped[self.branch[row]].append((self.by_id[key], owner))
        for branch, anchors in grouped.items():
            if not self.branch_names[branch] or not self.points.shape[1]:
                continue
            rows = self.groups[branch]
            indices, owners = zip(*anchors)
            distances, near = cKDTree(self.points[list(indices)]).query(
                self.points[self.occurrence[rows]]
            )
            change = distances < self.distance[rows]
            ix = rows[change]
            self.distance[ix] = distances[change]
            self.witness[ix] = self.ids[np.asarray(indices)[near[change]]]
            self.source[ix] = np.asarray(owners)[near[change]]
        for key, owner in successes.items():
            ix = self.owners[self.by_id[key]]
            self.distance[ix], self.witness[ix], self.source[ix], self.exact[ix] = (
                0.0,
                key,
                owner,
                True,
            )

    def summary(self, rows):
        d = self.distance[rows]
        hit = d <= self.threshold
        weights = self.weights[rows]
        tail = float(weights[~hit].sum())
        order = np.argsort(d)
        q95 = d[
            order[min(np.searchsorted(np.cumsum(weights[order]), 0.95), len(rows) - 1)]
        ]
        worst = rows[np.argmax(d)]
        blocks = _time_blocks(self.step, rows, 8)
        segments = [
            list(group) for _, group in groupby(rows, key=self.branch.__getitem__)
        ]
        screened = (
            tail <= 0.05 + 1e-12
            and d.max() <= 2 * self.threshold
            and all(len(b) and self.distance[b].min() <= self.threshold for b in blocks)
            and all(
                self.distance[b].min() <= self.threshold
                for b in segments
                if len(b) >= 3
                or self.rare[b[0]]
                and self.branch_names[self.branch[b[0]]]
            )
            and hit[self.endpoints[rows]].all()
            and (not self.strain[rows].any() or hit[0] and hit[-1])
        )
        quarters = _time_blocks(self.step, rows, 4)
        early, late = (
            set(self.source[q][self.distance[q] <= self.threshold]) - {""}
            for q in (quarters[0], quarters[-1])
        )
        independent = bool(early and late and len(early | late) >= 2)
        return dict(
            covered=bool(screened and (self.exact[rows].all() or independent)),
            screened=bool(screened),
            independent_support=independent,
            frame_count=len(rows),
            fraction_over=tail,
            q95=float(q95) if np.isfinite(q95) else None,
            maximum=float(d.max()) if np.isfinite(d.max()) else None,
            worst_input=str(self.ids[self.occurrence[worst]]),
            worst_step=int(self.step[worst]),
            worst_window=str(self.window[worst]),
            nearest_to_worst=str(self.witness[worst]) or None,
            supporting_labels=sorted(set(self.witness[rows][hit]) - {""}),
        )

    def extra_indices(self, requested, limit):
        """Plan a small wave against real receipts, using provisional credit only inside this call."""
        planned = copy(self)
        planned.distance = self.distance.copy()
        planned.witness = self.witness.copy()
        planned.source = self.source.copy()
        planned.exact = self.exact.copy()
        return planned._plan_wave(requested, limit)

    def _plan_wave(self, requested, limit):
        excluded = set(requested)
        selected = []
        for _ in range(limit):
            gap = self.distance > self.threshold
            active = np.zeros(len(gap), dtype=bool)
            centres = set()
            rare_support = defaultdict(set)
            audit = None
            for attempt, rows in self.attempts.items():
                status = self.summary(rows)
                if status["screened"]:
                    # An independent endpoint label can resolve a single-source interpolation.
                    if not status["covered"]:
                        blocks = _time_blocks(self.step, rows, 4)
                        for end, opposite in (
                            (blocks[0], blocks[-1]),
                            (blocks[-1], blocks[0]),
                        ):
                            owners = set(self.source[opposite][~gap[opposite]]) - {
                                "",
                                attempt,
                            }
                            if owners:
                                for row in end[~self.exact[end]]:
                                    key = str(self.ids[self.occurrence[row]])
                                    choice = (-0.05, key, int(row))
                                    if key not in excluded and (
                                        audit is None or choice < audit
                                    ):
                                        audit = choice
                    continue
                if not gap[rows].any():
                    continue
                active[rows] = gap[rows]
                centres.update(rows[self.endpoints[rows] & gap[rows]])
                for b, run in groupby(rows, key=self.branch.__getitem__):
                    if self.rare[self.groups[b][0]]:
                        if sum(1 for _ in run) >= 3:
                            rare_support[b].add(attempt)
                for block in _time_blocks(self.step, rows, 8):
                    for b, local in _groups(self.branch[block[gap[block]]]).items():
                        ix = block[gap[block]][local]
                        data = self.points[self.occurrence[ix]]
                        mid = np.median(data, axis=0)
                        centres.update(
                            (
                                ix[np.argmin(np.linalg.norm(data - mid, axis=1))],
                                ix[np.argmax(self.distance[ix])],
                            )
                        )
            best = audit
            centres = np.asarray(sorted(centres), dtype=int)
            for b, local in _groups(self.branch[centres]).items():
                ix = self.groups[b]
                ix = ix[active[ix]]
                tree = (
                    cKDTree(self.points[self.occurrence[ix]])
                    if self.branch_names[b]
                    else None
                )
                bonus = (
                    0.5
                    if len(rare_support[b]) >= 2
                    and self.distance[self.groups[b]].min() > self.threshold
                    else 0.0
                )
                for row in centres[local]:
                    index = self.occurrence[row]
                    key = str(self.ids[index])
                    if key in excluded:
                        continue
                    neighbors = (
                        ix[tree.query_ball_point(self.points[index], self.threshold)]
                        if tree is not None
                        else self.owners[index]
                    )
                    score = (
                        float(self.weights[neighbors][active[neighbors]].sum()) + bonus
                    )
                    if self.endpoints[row]:
                        score = max(0.05, score)
                    choice = (-score, key, int(row))
                    if score >= 0.05 and (best is None or choice < best):
                        best = choice
            if best is None:
                break
            _, key, row = best
            selected.append(row)
            excluded.add(key)
            self.credit({key: self.attempt[row]})
        return selected
