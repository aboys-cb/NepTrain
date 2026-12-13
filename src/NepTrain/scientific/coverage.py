"""Per-occurrence coverage by bound DFT inputs in the frozen selection metric."""

from __future__ import annotations

from collections import defaultdict
from functools import cached_property, lru_cache
from itertools import groupby
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile
from numpy.lib import format as npformat

from NepTrain.runtime.persistence import staged_output
from .row_store import CandidateRecord, DiskRows

import numpy as np
from scipy.spatial import cKDTree

from .fps import _group_scale, _pooled_scale, element_set
from .data import (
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
    blocks = np.split(rows, np.searchsorted(t, boundaries))
    # Guard against empty time buckets on sparse/filtered trajectories so
    # 100%-covered frames are never falsely rejected by an empty interval.
    non_empty = [block for block in blocks if len(block)]
    return non_empty if len(non_empty) >= 2 else np.array_split(rows, count)


@lru_cache(maxsize=256)
def _loading_route(route):
    # Historical trajectories only carry the route name and seed identity.
    name = route.lower()
    return any(
        word in name
        for word in (
            "strain",
            "tension",
            "compression",
            "tensile",
            "shear",
            "deform",
            "stretch",
        )
    ) or bool(re.search(r"(?:^|[^a-z])bain(?:$|[^a-z])", name))


def _branch(frame, seeds):
    if isinstance(frame, CandidateRecord):
        return frame.branch
    info = frame.info
    route = str(info.get("route_id") or "")
    fingerprint = str(info.get("route_fingerprint") or "")
    sid = str(info.get("scenario_structure_id") or "")
    seed = seeds.get((fingerprint or route, sid))
    if seed is None and not fingerprint:
        seed = seeds.get(("", sid))
    seed_info = seed.info if seed is not None else {}
    phase = info.get("phase") or seed_info.get("phase")
    spin = frame.arrays.get("spin")
    order = info.get("magnetic_branch") or seed_info.get("magnetic_branch") or ""
    explicit = info.get("loading_branch") or seed_info.get("loading_branch")
    strain = bool(
        explicit
        or _loading_route(route)
        or seed_info.get("_neptrain_deformation_route") == route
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
        if seed is None:
            return "", True, True
        # ASE stores cell vectors as rows: H = H0 F.T. Remove rigid rotations
        # but keep the six signed Green-Lagrange components in the seed frame.
        try:
            ft = np.linalg.solve(np.asarray(seed.cell), np.asarray(frame.cell))
        except np.linalg.LinAlgError:
            return "", True, True
        if not np.isfinite(ft).all() or np.linalg.det(ft) <= 0:
            return "", True, True
        tensor = (ft @ ft.T - np.eye(3)) / 2
        components = np.round(tensor[np.triu_indices(3)], 8)
        components[components == 0] = 0  # Canonicalize signed zero for JSON.
        if explicit:
            loading = [route, str(explicit), components.tolist()]
        else:
            # 40 bins per unit strain (width 0.025), plus a distinct zero.
            # Otherwise small positive strains on different axes would merge.
            bins = np.sign(components) * (1 + np.floor(np.abs(components) * 40))
            loading = [route, None, bins.astype(int).tolist()]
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
    reference_protocols=(),
    offsets=(),
    require_dft_protocol: bool = True,
    _scales=None,
):
    """Store the baseline once, including duplicate occurrences and their owners."""
    trusted = []
    exact = {}
    for i, frame in enumerate(training):
        if require_dft_protocol and not compatible_dft_reference(
            frame, backend, reference_protocols or protocol
        ):
            continue
        validate_labeled_frame(frame)
        trusted.append(i)
        for key in known_labeled_structure_ids([frame]):
            exact[key] = i

    # Keep descriptor reads in trajectory order. Only the small ID index is sorted.
    disk = isinstance(features, DiskRows)
    unique = list(dict.fromkeys(ids)) if disk else sorted(set(ids))
    id_sorter = (
        np.asarray(sorted(range(len(unique)), key=unique.__getitem__), dtype=np.intp)
        if disk
        else None
    )
    lookup = {key: i for i, key in enumerate(unique)}
    occurrence = np.fromiter(
        (lookup[key] for key in ids), dtype=np.intp, count=len(ids)
    )
    del lookup
    first = np.full(len(unique), len(ids), dtype=np.intp)
    np.minimum.at(first, occurrence, np.arange(len(ids)))
    if features is None and any(key not in exact for key in unique):
        raise ValueError(
            "exact-only coverage requires a valid DFT reference for every input"
        )
    trusted = np.asarray(trusted, dtype=int)
    ref_groups = _groups(element_set(frame) for frame in training)
    last = np.full(len(unique), -1, dtype=np.intp)
    np.maximum.at(last, occurrence, np.arange(len(ids)))
    if features is None:
        width, dtype = 0, np.dtype(float)
    else:
        sample = features[0:1] if disk else np.asarray([features[unique[0]]])
        width = sample.shape[1]
        dtype = np.dtype(np.float32 if sample.dtype == np.float32 else np.float64)
    scales = {} if _scales is None else _scales
    reference_points = None
    if features is not None:
        reference_points = np.empty_like(references, dtype=dtype)
        # FPS uses the full training set's descriptor scale.
        # Only protocol-compatible rows enter the witness trees below.
        pooled = _pooled_scale(references)
        for key, ix in ref_groups.items():
            center, scale = scales[key] = _group_scale(references[ix], pooled)
            reference_points[ix] = (references[ix] - center) / scale

    branch = []
    rare = np.empty(len(frames), dtype=bool)
    strain = np.empty_like(rare)
    for i, frame in enumerate(frames):
        key, rare[i], strain[i] = _branch(frame, seeds)
        branch.append(key if element_set(frame) in ref_groups else "")
    trusted_groups = _groups([_branch(training[i], seeds)[0] for i in trusted])
    distance = np.full(len(frames), np.inf)
    witness = np.full(len(frames), "", dtype="U64")
    source_names = [
        str(f.info.get("scenario_attempt_id") or f.info.get("attempt_id", ""))
        for f in training
    ]
    attempts = [
        str(f.info.get("scenario_attempt_id") or f.info.get("attempt_id", ""))
        for f in frames
    ]
    source = np.full(
        len(frames), "", dtype=f"U{max(map(len, source_names + attempts + [' ']))}"
    )
    witness_ids = [
        str(f.info.get("neptrain_input_structure_id") or structure_id(f))
        for f in training
    ]
    for i, key in enumerate(ids):
        if key in exact:
            distance[i], witness[i], source[i] = (
                0.0,
                witness_ids[exact[key]],
                source_names[exact[key]],
            )
    branch_names = sorted(set(branch))
    branch_codes = {key: i for i, key in enumerate(branch_names)}
    branches = np.fromiter(
        (branch_codes[b] for b in branch), dtype=int, count=len(branch)
    )
    trees = {}
    if features is not None:
        for key, code in branch_codes.items():
            if key and key in trusted_groups:
                ref = trusted[trusted_groups[key]]
                trees[code] = (ref, cKDTree(reference_points[ref]))
    owners = np.argsort(occurrence, kind="stable")
    ordered = occurrence[owners]

    def point_blocks():
        for start in range(0, len(unique), 2048):
            stop = min(start + 2048, len(unique))
            if features is None:
                yield np.empty((stop - start, 0), dtype=dtype)
                continue
            block = (
                features[last[start:stop]]
                if disk
                else np.asarray(
                    [features[key] for key in unique[start:stop]], dtype=dtype
                )
            )
            for key, ix in _groups(
                element_set(frames[i]) for i in first[start:stop]
            ).items():
                if key in scales:
                    center, scale = scales[key]
                    block[ix] = (block[ix] - center) / scale
            # Score every occurrence while its physical input is already in this block.
            rows = owners[ordered.searchsorted(start) : ordered.searchsorted(stop)]
            codes = branches[rows]
            for code in np.unique(codes):
                if code not in trees:
                    continue
                ref, tree = trees[code]
                matching = rows[(codes == code) & (distance[rows] != 0)]
                for j in range(0, len(matching), 2048):
                    ix = matching[j : j + 2048]
                    dist, near = tree.query(block[occurrence[ix] - start])
                    refs = ref[near]
                    distance[ix] = dist
                    witness[ix] = [witness_ids[i] for i in refs]
                    source[ix] = [source_names[i] for i in refs]
            yield block

    if len(offsets) not in (0, len(frames)):
        raise ValueError("candidate EXTXYZ offsets do not match coverage occurrences")
    _save_coverage(
        path,
        offsets=np.asarray(offsets, dtype=int),
        model=model,
        protocol=protocol,
        backend=backend,
        threshold=threshold,
        ids=unique,
        **({"id_sorter": id_sorter} if disk else {}),
        point_shape=(len(unique), width),
        dtype=dtype,
        blocks=point_blocks(),
        window=[str(f.info.get("md_window", "")) for f in frames],
        occurrence=occurrence,
        attempt=attempts,
        branch=branches,
        branch_names=branch_names,
        rare=rare,
        strain=strain,
        loading=[
            str(f.info.get("loading_branch") or f.info.get("route_id") or "")
            if loaded
            else ""
            for f, loaded in zip(frames, strain)
        ],
        distance=distance,
        witness=witness,
        source=source,
        exact=[key in exact for key in ids],
        step=[
            f.step
            if isinstance(f, CandidateRecord)
            else int(f.info.get("frame_step", f.info.get("md_step", 0)))
            for f in frames
        ],
    )
    return path


def _save_coverage(path, *, point_shape, dtype, blocks, **metadata):
    with (
        staged_output(path, create_mode=0o666) as tmp,
        ZipFile(tmp, "w", ZIP_DEFLATED, allowZip64=True) as archive,
    ):
        # Consuming blocks also fills the baseline distance/witness metadata.
        with archive.open("points.npy", "w", force_zip64=True) as stream:
            npformat.write_array_header_1_0(
                stream,
                {"descr": dtype.str, "fortran_order": False, "shape": point_shape},
            )
            for block in blocks:
                stream.write(block.tobytes())
        for name, values in metadata.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                npformat.write_array(stream, np.asarray(values), allow_pickle=False)


def save_selected_anchors(path, selected, ids, frames, features, scales):
    """Store the frozen coordinates needed to credit normal DFT results in one pass."""
    wanted = set(selected)
    last = {sid: i for i, sid in enumerate(ids) if sid in wanted}
    rows = [last[sid] for sid in selected]
    points = features[np.asarray(rows, dtype=np.intp)]
    for j, i in enumerate(rows):
        key = element_set(frames[i])
        if key in scales:
            center, scale = scales[key]
            points[j] = (points[j] - center) / scale
    with np.load(path, allow_pickle=False) as archive:
        anchor_rows = archive["occurrence"][rows]
    with ZipFile(path, "a", ZIP_DEFLATED) as archive:
        for key, value in (("anchor_rows", anchor_rows), ("anchor_points", points)):
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                npformat.write_array(stream, value, allow_pickle=False)


class CoverageSummary:
    _extra_arrays = ()

    def __init__(self, path, *, model):
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["model"]) != model:
                raise ValueError(
                    "coverage features belong to a different sampling model"
                )
            for name in (
                *self._extra_arrays,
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


class TrajectoryCoverage(CoverageSummary):
    def __init__(self, path, *, model):
        super().__init__(path, model=model)
        self.path = path
        self.credited_attempts = set()

    # Analysis clients may explicitly request these full archive views.
    @cached_property
    def points(self):
        with np.load(self.path, allow_pickle=False) as archive:
            return archive["points"]

    @cached_property
    def by_id(self):
        return {key: i for i, key in enumerate(self.ids)}

    @cached_property
    def owners(self):
        return _groups(self.occurrence)

    @cached_property
    def groups(self):
        return _groups(self.branch)

    @cached_property
    def _id_sorter(self):
        with np.load(self.path, allow_pickle=False) as archive:
            return archive["id_sorter"] if "id_sorter" in archive else None

    def _id_index(self, key):
        rank = self.ids.searchsorted(key, sorter=self._id_sorter)
        if rank < len(self.ids):
            index = self._id_sorter[rank] if self._id_sorter is not None else rank
            if self.ids[index] == key:
                return index
        return None

    def contains_id(self, key):
        return self._id_index(key) is not None

    def _point_blocks(self):
        with ZipFile(self.path) as archive, archive.open("points.npy") as stream:
            version = npformat.read_magic(stream)
            read_header = {
                (1, 0): npformat.read_array_header_1_0,
                (2, 0): npformat.read_array_header_2_0,
            }[version]
            shape, fortran, dtype = read_header(stream)
            if (
                fortran
                or len(shape) != 2
                or shape[0] != len(self.ids)
                or dtype.kind != "f"
            ):
                raise ValueError("invalid coverage descriptor matrix")
            for start in range(0, shape[0], 2048):
                count = min(2048, shape[0] - start)
                data = stream.read(count * shape[1] * dtype.itemsize)
                yield start, np.frombuffer(data, dtype).reshape(count, shape[1])

    def credit(self, successes):
        """Apply global branch anchors to bounded blocks, preserving exact aliases."""
        if not successes:
            return
        order = np.argsort(self.occurrence, kind="stable")
        ordered = self.occurrence[order]
        anchors = defaultdict(list)
        exact = []
        for key, owner in successes.items():
            index = self._id_index(key)
            if index is None:
                raise KeyError(key)
            rows = order[
                ordered.searchsorted(index) : ordered.searchsorted(index, "right")
            ]
            owned = rows[self.attempt[rows] == owner]
            if not owner or not len(owned):
                continue
            exact.append((rows, key, owner))
            self.credited_attempts.add(owner)
            # The same input can recur on both legs of a loading cycle.
            # Without a unique branch only its physical aliases are proven.
            branch = self.branch[owned[0]]
            if self.branch_names[branch] and np.all(self.branch[owned] == branch):
                anchors[branch].append((index, owner))
        if anchors:
            needed = np.unique([i for pairs in anchors.values() for i, _ in pairs])
            vectors = {}
            with np.load(self.path, allow_pickle=False) as archive:
                if "anchor_rows" in archive:
                    vectors.update(
                        zip(
                            archive["anchor_rows"],
                            archive["anchor_points"],
                            strict=True,
                        )
                    )
            missing = np.asarray([i for i in needed if i not in vectors], dtype=np.intp)
            if len(missing):
                for start, block in self._point_blocks():
                    for i in missing[
                        missing.searchsorted(start) : missing.searchsorted(
                            start + len(block)
                        )
                    ]:
                        vectors[i] = block[i - start].copy()
            trees = {}
            for branch, pairs in anchors.items():
                indices, owners = zip(*pairs)
                if vectors[indices[0]].size:
                    trees[branch] = (
                        cKDTree([vectors[i] for i in indices]),
                        self.ids[list(indices)],
                        np.asarray(owners),
                    )
            if trees:
                for start, block in self._point_blocks():
                    rows = order[
                        ordered.searchsorted(start) : ordered.searchsorted(
                            start + len(block)
                        )
                    ]
                    branches = self.branch[rows]
                    for branch in np.unique(branches):
                        if branch not in trees:
                            continue
                        tree, ids, owners = trees[branch]
                        matching = rows[branches == branch]
                        # One physical input can have arbitrarily many occurrences.
                        for j in range(0, len(matching), 2048):
                            ix = matching[j : j + 2048]
                            d, near = tree.query(block[self.occurrence[ix] - start])
                            change = d < self.distance[ix]
                            ix = ix[change]
                            self.distance[ix] = d[change]
                            self.witness[ix] = ids[near[change]]
                            self.source[ix] = owners[near[change]]
        for rows, key, owner in exact:
            (
                self.distance[rows],
                self.witness[rows],
                self.source[rows],
                self.exact[rows],
            ) = 0.0, key, owner, True
