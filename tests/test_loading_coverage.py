"""Loading coverage through streamed selection, label binding and certification."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.scientific.coverage import TrajectoryCoverage, _branch
from NepTrain.scientific.data import bind_labeled_frames_to_inputs, structure_id
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.workflow.stages.select import select_files


def _seed():
    seed = Atoms("Fe2", positions=[[0, 0, 0], [2, 2, 2]], cell=[4, 4, 4], pbc=True)
    seed.set_array("spin", np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]))
    seed.info.update(phase="bcc", magnetic_branch="FM")
    return seed


def _frame(seed, stretch, *, route="ordered-z-tension", attempt="run", step=1):
    frame = seed.copy()
    frame.set_cell(seed.cell @ np.diag([1.0, 1.0, stretch]), scale_atoms=True)
    frame.info = dict(
        route_id=route,
        scenario_structure_id=structure_id(seed),
        route_fingerprint="old",
        scenario_attempt_id=attempt,
        md_step=step,
    )
    return frame


def _label(frame, protocol="adapter"):
    result = frame.copy()
    result.info = {}
    result.arrays["spin"][0, 2] += 1e-6
    result.set_array("mforce", np.zeros((len(frame), 3)))
    result.calc = SinglePointCalculator(
        result, energy=-10.0, forces=np.zeros((len(frame), 3))
    )
    result.info.update(
        virial=np.eye(3),
        neptrain_label_origin="dft",
        neptrain_label_backend="vasp",
        neptrain_dft_protocol_sha256=protocol,
    )
    bind_labeled_frames_to_inputs([frame], [result])
    return result


def test_seed_relative_signed_strain_bins():
    seed = _seed()
    seeds = {("old", structure_id(seed)): seed}

    def branch(frame):
        return _branch(frame, seeds)[0]

    f = _frame(seed, 1.01)
    assert branch(f) and branch(f) == branch(_frame(seed, 1.02))
    assert branch(f) != branch(_frame(seed, 1.03))
    assert branch(f) != branch(_frame(seed, 1.01, route="z-tension"))
    assert branch(f) != branch(_frame(seed, 1.01, route="ordered-z-compression"))
    states = [_frame(seed, s) for s in (1.0, 1.01, 0.99)]
    for i, j, delta in [(0, 0, 0.01), (1, 1, 0.01), (0, 1, 0.01), (0, 1, -0.01)]:
        sample = _frame(seed, 1.0)
        sample.cell[i, j] += 4 * delta
        states.append(sample)
    assert len({branch(x) for x in states}) == len(states)
    rotated = f.copy()
    rotated.rotate(35, "x", rotate_cell=True)
    assert branch(rotated) == branch(f)
    assert _branch(f, {}) == ("", False, True)
    collapsed = f.copy()
    collapsed.cell[2] = 0
    assert not branch(collapsed)
    assert not _branch(f, {("old", structure_id(seed)): collapsed})[0]
    assert _branch(_frame(seed, 1.01, route="bain-bcc-fcc"), seeds)[2]
    assert not _branch(_frame(seed, 1.01, route="tri-npt"), seeds)[2]
    for field in ["magnetic_branch", "phase"]:
        incomplete = seed.copy()
        del incomplete.info[field]
        assert not _branch(f, {("old", structure_id(seed)): incomplete})[0]
    f.info["loading_branch"] = "up"
    other = _frame(seed, 1.02)
    other.info["loading_branch"] = "up"
    assert branch(f) != branch(other)  # Explicit coordinates remain exact.
    other.set_cell(f.cell)
    other.info["loading_branch"] = "down"
    assert branch(f) != branch(other)
    other.info.pop("loading_branch")
    assert branch(f) != branch(other)
    seed.info["loading_branch"] = "up"
    assert branch(f) == branch(other)


def test_legacy_labels_and_new_anchors_share_only_compatible_loading_bins(tmp_path):
    seed = _seed()
    frames = [_frame(seed, s, step=i) for i, s in enumerate((1.01, 1.015, 1.03, 1.035))]
    opposite = _frame(seed, 0.99, route="ordered-z-compression", attempt="opposite")
    refs = [
        _label(_frame(seed, 1.012, attempt="past")),
        _label(_frame(seed, 1.032, attempt="wrong"), "incompatible"),
    ]
    model = tmp_path / "nep.txt"
    model.write_text("frozen")
    inputs = {
        "nep.txt": model,
        "train.xyz": write_extxyz(tmp_path / "train.xyz", refs),
        "candidates.xyz": write_extxyz(
            tmp_path / "candidates.xyz", [*frames, opposite]
        ),
    }
    values = {
        structure_id(f): x
        for f, x in zip([*refs, *frames, opposite], [0.0, 2.0, 0.1, 0.2, 2.5, 2.6, 2.5])
    }

    def describe(batch, **kwargs):
        return np.array([[values[structure_id(f)]] for f in batch])

    artifacts, metrics = select_files(
        tmp_path / "select",
        dict(
            max_selected=1,
            novelty=0.3,
            compatible_dft_backend="vasp",
            compatible_dft_protocols=["project", "adapter"],
            seed_route_ids={
                "current": "ordered-z-tension",
                "other": "ordered-z-compression",
            },
        ),
        inputs,
        describe,
        {("current", structure_id(seed)): seed, ("other", structure_id(seed)): seed},
    )
    cov = TrajectoryCoverage(artifacts["coverage"], model=file_sha256(model))
    np.testing.assert_allclose(cov.distance, [0.1, 0.2, np.inf, np.inf, np.inf])
    assert metrics["coverage"]["attempt_coverage"] == {"run": False, "opposite": False}
    selected = read_structures(artifacts["selected"])
    assert len(selected) == 1 and structure_id(selected[0]) == structure_id(frames[-1])
    label = _label(selected[0])
    cov.credit({label.info["neptrain_input_structure_id"]: "run"})
    np.testing.assert_allclose(cov.distance, [0.1, 0.2, 0.1, 0.0, np.inf])
    assert cov.exact.tolist() == [False, False, False, True, False]
    assert cov.summary(cov.attempts["run"])["covered"]
    assert not cov.summary(cov.attempts["opposite"])["covered"]


def test_ambiguous_loading_cycle_only_credits_exact_aliases(tmp_path):
    from NepTrain.scientific.coverage import build_coverage

    seed = _seed()
    seeds = {("old", structure_id(seed)): seed}
    frames = [_frame(seed, 1.01, step=i) for i in range(4)]
    for i, frame in enumerate(frames):
        frame.info["loading_branch"] = "up" if i < 2 else "down"
    frames[0].positions[0, 0] += 0.1
    frames[3].positions[0, 0] += 0.2
    ids = [structure_id(f) for f in frames]
    ref = _label(_frame(seed, 1.0, attempt="past"))
    path = tmp_path / "cov.npz"
    build_coverage(
        path,
        frames,
        ids,
        {key: np.zeros(1) for key in ids},
        [ref],
        np.zeros((1, 1)),
        seeds,
        model="m",
        threshold=0.1,
        backend="vasp",
        protocol="adapter",
    )
    cov = TrajectoryCoverage(path, model="m")
    cov.credit({ids[1]: "wrong-owner"})
    assert not cov.exact.any()
    cov.credit({ids[1]: "run"})
    assert cov.exact.tolist() == [False, True, True, False]
    assert np.isinf(cov.distance[[0, 3]]).all()
    assert cov.endpoints.all()


def test_frozen_coverage_uses_same_degenerate_feature_scale_as_fps(tmp_path):
    from NepTrain.scientific.coverage import build_coverage
    from NepTrain.scientific.fps import hierarchical_farthest_point_sampling

    seed = _seed()
    other = seed.copy()
    other.symbols = "Co2"
    refs = [_label(seed), _label(other)]
    candidate = seed.copy()
    candidate.positions[0, 0] += 0.01
    candidate.info["attempt_id"] = "run"
    key = structure_id(candidate)
    points = np.array([[1.0]])
    reference_points = np.array([[0.0], [10.0]])
    result = hierarchical_farthest_point_sampling(
        [candidate],
        points,
        [key],
        ["run"],
        budget=1,
        reference_structures=refs,
        reference_descriptors=reference_points,
    )
    path = tmp_path / "cov.npz"
    build_coverage(
        path,
        [candidate],
        [key],
        {key: points[0]},
        refs,
        reference_points,
        {},
        model="m",
        threshold=0.3,
        backend="vasp",
        protocol="adapter",
    )
    cov = TrajectoryCoverage(path, model="m")
    assert cov.distance[0] == pytest.approx(0.2)
    assert cov.distance[0] == pytest.approx(result.selected_novelty[0])
    assert not cov.summary(cov.attempts["run"])["covered"]  # Only one source.


def test_seed_alias_without_fingerprint_is_scoped_to_the_route():
    from NepTrain.workflow.stages.select import match_route_seeds

    seed = _seed()
    sid = structure_id(seed)
    other = seed.copy()
    other.info["magnetic_branch"] = "AFM"
    seeds = {("fp1", sid): seed, ("fp2", sid): other}
    frames = [
        _frame(seed, 1.01, route=r) for r in ("a-tension", "b-tension", "old-tension")
    ]
    for frame in frames:
        del frame.info["route_fingerprint"]
    match_route_seeds(seeds, {"fp1": "a-tension", "fp2": "b-tension"}, frames, ())
    assert seeds[("a-tension", sid)] is seed
    assert seeds[("b-tension", sid)] is other
    assert not _branch(frames[-1], seeds)[0]


def test_extra_selection_recognizes_legacy_scenario_attempt_id(tmp_path):
    seed = _seed()
    frames = [_frame(seed, s, attempt=owner) for s, owner in [(1.01, "a"), (1.03, "b")]]
    model = tmp_path / "nep.txt"
    model.write_text("frozen")
    ref = _label(_frame(seed, 1.0, attempt="past"))
    inputs = {
        "nep.txt": model,
        "train.xyz": write_extxyz(tmp_path / "train.xyz", [ref]),
        "candidates.xyz": write_extxyz(tmp_path / "candidates.xyz", frames),
    }

    def describe(batch, **kwargs):
        return np.array([[f.cell[2, 2]] for f in batch])

    artifacts, metrics = select_files(
        tmp_path / "select",
        dict(
            max_selected=1,
            max_extra_selected=1,
            novelty=0.01,
            compatible_dft_backend="vasp",
            compatible_dft_protocols=["adapter"],
        ),
        inputs,
        describe,
        {("old", structure_id(seed)): seed},
    )
    assert metrics["coverage"]["uncovered_attempts"] == ["a", "b"]
    assert {
        f.info["scenario_attempt_id"] for f in read_structures(artifacts["selected"])
    } == {"a", "b"}
