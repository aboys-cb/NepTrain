"""Unit tests for scientific core modules: FPS, coverage, prediction diagnostics, spin, perturb, composition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.scientific.composition import reduced_composition
from NepTrain.scientific.coverage import CoverageSummary, TrajectoryCoverage, build_coverage
from NepTrain.scientific.data import structure_id
from NepTrain.scientific.fps import adaptive_novelty_threshold, element_set, hierarchical_farthest_point_sampling
from NepTrain.scientific.select import compute_structure_descriptors, select_structures
from NepTrain.scientific.perturb import PerturbError, perturb
from NepTrain.scientific.prediction import (
    NonfinitePrediction,
    compare_predictions,
    evaluation_quality,
    metrics_with_pressure_bias,
)
from NepTrain.scientific.spin import (
    SpinDataError,
    canonicalize_spin_arrays,
    migrate_spin_dataset,
    validate_spin_dataset,
    validate_spin_structure,
    write_spin_extxyz,
)
from NepTrain.scientific.structures import StructureReadError, read_structures
from NepTrain.scientific.xyz import write_extxyz


def _labeled_frame(atoms: Atoms, *, energy: float = -10.0, force_scale: float = 0.1) -> Atoms:
    f = atoms.copy()
    forces = np.arange(len(f) * 3, dtype=float).reshape(len(f), 3) * force_scale
    f.calc = SinglePointCalculator(f, energy=energy, forces=forces)
    f.info["virial"] = np.eye(3, dtype=float) * (-0.5 * len(f))
    return f


def test_cuda_fps_initial_distances_match_scipy():
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA device unavailable")
    if not devices:
        pytest.skip("CUDA device unavailable")
    from NepTrain.scientific.fps import _initial_distances_cuda, _nearest_distances

    rng = np.random.default_rng(5)
    points = rng.normal(size=(4097, 7)).astype(np.float32)
    refs = rng.normal(size=(513, 7)).astype(np.float32)
    refs[-1] = points[-1]
    refs[0] = points[0]
    refs[0, 0] = np.nextafter(refs[0, 0], np.float32(np.inf))
    expected = _nearest_distances(points, refs)
    assert expected[-1] == 0 and expected[0] > 0
    np.testing.assert_allclose(_initial_distances_cuda(points, refs), expected, rtol=1e-12, atol=0)


def test_fps_adaptive_threshold_element_groups_and_extra_missing():
    al = bulk("Al", "fcc", a=4.05)
    cu = bulk("Cu", "fcc", a=3.61)
    assert element_set(al) == ("Al",)
    assert reduced_composition(["Al", "Al", "O", "O", "O"]) == "Al2O3"
    assert reduced_composition("Fe4O6") == "Fe2O3"

    refs = [al.copy(), al.copy()]
    ref_desc = np.array([[0.0, 0.0], [1.0, 0.0]])
    cands = [al.copy(), al.copy(), cu.copy(), cu.copy()]
    cands[1].positions[0, 0] += 0.2
    cands[3].positions[0, 0] += 0.2
    cand_desc = np.array([[0.05, 0.0], [5.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
    thresh = adaptive_novelty_threshold(cands, cand_desc, refs, ref_desc)
    assert thresh > 0.0
    res = select_structures(
        cands,
        references=refs,
        candidate_descriptors=cand_desc,
        reference_descriptors=ref_desc,
        max_selected=2,
        novelty=0.5,
    )
    # One far Al (idx 1) and one Cu from the unseen element group (idx 2 or 3); near Al (0) skipped
    assert 0 not in res.selected_indices
    assert 1 in res.selected_indices
    assert any(i in res.selected_indices for i in (2, 3))

    # Even a single-candidate unseen element group at its centroid is seeded when novelty=0.0
    res_zero = select_structures(
        cands[:3],
        references=refs,
        candidate_descriptors=cand_desc[:3],
        reference_descriptors=ref_desc,
        max_selected=2,
        novelty=0.0,
    )
    assert 2 in res_zero.selected_indices


@pytest.mark.parametrize("reduction", ["global_mean", "elementwise_mean_std"])
def test_descriptor_batches_keep_order_and_float32_storage(monkeypatch, reduction):
    class Calculator:
        feature_dim = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_structures_atomic_descriptors(self, batch):
            return np.vstack([f.positions[:, :1] for f in batch])

        def get_structures_descriptors(self, batch):
            return np.array([[f.positions[:, 0].mean()] for f in batch])

    monkeypatch.setattr("NepTrain.scientific.select.DescriptorCalculator", lambda *a, **kw: Calculator())
    frames = [Atoms("Al2", positions=[[i, 0, 0], [i + 1, 0, 0]]) for i in range(5)]
    options = dict(nep_model="model", elements=["Al"], reduction=reduction, batch_size=2)
    rows = compute_structure_descriptors(frames, **options)
    expected = np.arange(5)[:, None] + 0.5
    if reduction == "elementwise_mean_std":
        expected = np.column_stack((expected, np.full(5, 0.5)))
    assert rows.dtype == np.float32
    np.testing.assert_array_equal(rows, expected)
    assert compute_structure_descriptors([], **options).shape == (0, expected.shape[1])


def test_spin_structure_id_matches_persisted_eight_decimal_encoding():
    frame = Atoms("FeCo", positions=[[-0.0, 3.123456785, -4.9e-9], [1.0, -5.1e-9, 0.2]],
                  cell=[5, 6, 7], pbc=[True, True, False])
    frame.new_array("spin", np.array([[1.0, -0.0, 3.555555555], [0.0, -2.0, 1e-15]]))
    assert structure_id(frame) == "9a819f9ca1b5fd62aa1e651acff5390ae2e10f20317f2ea111a4574dd7c67bdb"


def test_extra_fps_seats_resolve_repeated_evidence_and_equal_distances():
    frames = [Atoms(symbol) for symbol in ["Fe"] * 4 + ["Cu"] * 4]
    conditions = list("ABACABCB")
    result = hierarchical_farthest_point_sampling(
        frames, np.array([[-2], [2], [1], [-1]] * 2), list("hgfedcba"), conditions,
        budget=2, extra_budget=4,
        extra_evidence=list(zip(conditions, ["", "x", "y", "x", "z", "x", "", "q"])),
    )
    assert result.selected_ids == ("c", "g", "d", "a", "f", "h")
    assert result.remaining_novelty_by_stratum == pytest.approx({"A": 0, "B": 0, "C": 2 / np.sqrt(10)})


def test_coverage_credit_and_summary(tmp_path: Path):
    base = bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))
    ref = _labeled_frame(base)
    ref.info.update(
        {
            "neptrain_label_origin": "dft",
            "neptrain_label_backend": "vasp",
            "neptrain_dft_protocol_sha256": "proto1",
            "phase": "fcc",
            "scenario_attempt_id": "seed_src",
        }
    )
    cand = base.copy()
    cand.positions[0, 0] += 0.1
    cand.info.update(
        {
            "attempt_id": "att_1",
            "scenario_attempt_id": "att_1",
            "phase": "fcc",
            "md_step": 100,
            "frame_step": 100,
        }
    )
    cid = structure_id(cand)
    cov_path = tmp_path / "cov.npz"
    build_coverage(
        cov_path,
        [cand],
        [cid],
        {cid: np.array([10.0, 0.0])},
        [ref],
        np.array([[0.0, 0.0]]),
        seeds={},
        model="m1",
        threshold=0.5,
        backend="vasp",
        protocol="proto1",
        reference_protocols=("proto1",),
    )
    baseline = CoverageSummary(cov_path, model="m1")
    assert not hasattr(baseline, "points")
    cov = TrajectoryCoverage(cov_path, model="m1")
    assert baseline.summary(baseline.attempts["att_1"]) == cov.summary(cov.attempts["att_1"])
    assert cov.summary(cov.attempts["att_1"])["covered"] is False

    # Crediting the newly labeled candidate marks the attempt covered!
    cov.credit({cid: "att_1"})
    assert cov.summary(cov.attempts["att_1"])["covered"] is True

    # Loading with mismatched model signature raises ValueError
    with pytest.raises(ValueError, match="different sampling model"):
        TrajectoryCoverage(cov_path, model="wrong_model")


def test_prediction_diagnostics_pressure_bias_and_nonfinite():
    f1 = _labeled_frame(bulk("Al", "fcc", a=4.05).repeat((2, 2, 2)), energy=-20.0)
    f2 = _labeled_frame(bulk("Al", "fcc", a=4.10).repeat((2, 2, 2)), energy=-19.0)
    frames = [f1, f2]
    pred_e = [float(f.get_potential_energy()) + 0.01 * len(f) for f in frames]
    pred_f = [np.asarray(f.get_forces(), dtype=float) for f in frames]
    pred_v = [np.asarray(f.info["virial"], dtype=float) / len(f) for f in frames]

    ev = compare_predictions(frames, energy=pred_e, forces=pred_f, virial_per_atom=pred_v)
    qual = evaluation_quality(ev, frames)
    assert qual["r2"]["force_r2"] == pytest.approx(1.0)
    assert qual["element_force_r2"]["Al"] == pytest.approx(1.0)
    assert qual["outlier_fraction"]["force"] == pytest.approx(0.0)

    pb = metrics_with_pressure_bias(ev, frames)
    assert "pressure_bias_GPa" in pb
    assert pb["pressure_bias_GPa"] == pytest.approx(0.0, abs=1e-9)

    bad_ev = compare_predictions(
        frames, energy=[float("nan"), -19.0], forces=pred_f, virial_per_atom=pred_v
    )
    with pytest.raises(NonfinitePrediction):
        metrics_with_pressure_bias(bad_ev, frames)


def test_spin_validation_full_precision_roundtrip_and_migration(tmp_path: Path):
    fe = Atoms("Fe2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8, 2.8, 2.8], pbc=True)
    spin_val = np.array([[0.123456789012345, 0.0, 2.2], [0.0, -2.2, 0.0]], dtype=float)
    mforce_val = np.array([[0.01, -0.02, 0.03], [-0.01, 0.02, -0.03]], dtype=float)
    fe.arrays["spin"] = spin_val
    fe.arrays["mforce"] = mforce_val
    fe = _labeled_frame(fe)
    fe.arrays["spin"] = spin_val
    fe.arrays["mforce"] = mforce_val

    validate_spin_structure(fe, require_mforce=True)
    validate_spin_dataset([fe], require_mforce=True)

    # Full %.17g precision preserved across write_spin_extxyz -> read_structures
    spin_xyz = tmp_path / "spin.xyz"
    write_spin_extxyz(spin_xyz, [fe])
    reread = read_structures(spin_xyz)[0]
    assert reread.arrays["spin"][0, 0] == pytest.approx(0.123456789012345, rel=1e-13, abs=1e-13)

    # Legacy alias migration (`spins` / `magnetic_forces` -> `spin` / `mforce`)
    legacy = _labeled_frame(Atoms("Fe", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True))
    legacy.arrays["spins"] = np.array([[0.0, 0.0, 2.5]], dtype=float)
    legacy.arrays["magnetic_forces"] = np.array([[0.0, 0.0, 0.05]], dtype=float)
    with pytest.raises(SpinDataError):
        validate_spin_structure(legacy, require_mforce=True)

    legacy_in = tmp_path / "legacy.xyz"
    write_extxyz(legacy_in, [legacy])
    migrated_out = tmp_path / "migrated.xyz"
    summary = migrate_spin_dataset(legacy_in, migrated_out)
    assert isinstance(summary, dict)
    migrated_frames = read_structures(migrated_out)
    assert len(migrated_frames) == 1
    migrated_frame = migrated_frames[0]
    assert "spin" in migrated_frame.arrays and "mforce" in migrated_frame.arrays
    assert "spins" not in migrated_frame.arrays

    # In-memory canonicalization works identically
    canonicalize_spin_arrays(legacy)
    validate_spin_structure(legacy, require_mforce=True)


def test_perturb_determinism_exclude_output_and_structure_errors(tmp_path: Path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    write_extxyz(in_dir / "al.xyz", [bulk("Al", "fcc", a=4.05)])
    out_file = in_dir / "perturbed.xyz"
    write_extxyz(out_file, [bulk("Cu", "fcc", a=3.61)])  # existing output in same dir

    p1 = perturb(in_dir, count=4, seed=123, exclude_output=out_file)
    p2 = perturb(in_dir, count=4, seed=123, exclude_output=out_file)
    assert len(p1) == 4
    assert all(f.get_chemical_symbols() == ["Al"] for f in p1)
    assert np.allclose(p1[0].positions, p2[0].positions)
    assert np.allclose(p1[0].cell, p2[0].cell)

    with pytest.raises(PerturbError):
        perturb(in_dir, count=0)

    empty_xyz = tmp_path / "empty.xyz"
    empty_xyz.write_text("", encoding="utf-8")
    with pytest.raises(StructureReadError):
        read_structures(empty_xyz, allow_empty=False)


def test_disk_fps_matches_memory_with_cold_group_and_evidence(tmp_path):
    from NepTrain.scientific.fps import hierarchical_farthest_point_sampling
    from NepTrain.scientific.row_store import DiskRows

    rng = np.random.default_rng(19)
    count = 2061
    points = rng.normal(size=(count, 4)).astype(np.float32)
    frames = [Atoms("Cr")] * 2050 + [Atoms("Fe")] * 11
    ids = [f"id-{i:05}" for i in rng.permutation(count)]
    strata = [str(i % 7) for i in range(count)]
    options = dict(
        budget=5,
        extra_budget=3,
        extra_evidence=list(zip(strata, ids)),
        reference_structures=[Atoms("Fe")],
        reference_descriptors=points[-1:],
    )
    disk = DiskRows.write(tmp_path, (points[i : i + 256] for i in range(0, count, 256)))
    expected = hierarchical_farthest_point_sampling(
        frames, points, ids, strata, **options
    )
    actual = hierarchical_farthest_point_sampling(frames, disk, ids, strata, **options)
    assert actual.selected_ids == expected.selected_ids
    np.testing.assert_allclose(
        actual.selected_novelty, expected.selected_novelty, rtol=1e-12
    )


def test_credit_uses_anchors_across_blocks_and_all_physical_aliases(tmp_path):
    # First and last descriptor blocks carry anchors. The last occurrence aliases the first input.
    count = 2052
    ids = np.array([f"id-{i:04}" for i in range(count)])
    occurrence = np.r_[np.arange(count), 0]
    owner = np.where(occurrence % 2 == 0, "run-a", "run-b")
    owner[-1] = "run-b"
    path = tmp_path / "legacy.npz"
    np.savez_compressed(
        path,
        model="m",
        backend="vasp",
        protocol="p",
        threshold=1.0,
        ids=ids,
        occurrence=occurrence,
        branch=np.zeros(count + 1, dtype=int),
        branch_names=["Cr"],
        distance=np.full(count + 1, np.inf),
        witness=np.full(count + 1, "", dtype="U64"),
        source=np.full(count + 1, "", dtype="U5"),
        exact=np.zeros(count + 1, dtype=bool),
        step=np.arange(count + 1),
        rare=np.zeros(count + 1, dtype=bool),
        strain=np.zeros(count + 1, dtype=bool),
        attempt=owner,
        points=np.arange(count, dtype=np.float32)[:, None],
    )
    cov = TrajectoryCoverage(path, model="m")
    cov.credit({ids[0]: "run-a", ids[-1]: "run-b"})
    np.testing.assert_array_equal(
        cov.distance, np.minimum(occurrence, count - 1 - occurrence)
    )
    np.testing.assert_array_equal(
        cov.witness, np.where(occurrence < count / 2, ids[0], ids[-1])
    )
    np.testing.assert_array_equal(
        cov.exact, (occurrence == 0) | (occurrence == count - 1)
    )
    assert cov.credited_attempts == {"run-a", "run-b"}
    assert {"points", "owners", "groups", "by_id"}.isdisjoint(vars(cov))
    np.testing.assert_array_equal(cov.owners[cov.by_id[ids[0]]], [0, count])
    np.testing.assert_array_equal(cov.points[:, 0], np.arange(count))


def test_streaming_select_extends_basis_for_late_species(tmp_path):
    from NepTrain.workflow.stages.select import select_files

    candidates = tmp_path / "candidates.xyz"
    candidates.write_text(
        "".join(f"1\n\nFe {i} 0 0\n" for i in range(1024)) + "1\n\nCo 0 1 0\n"
    )
    train = tmp_path / "train.xyz"
    train.touch()
    calls = []

    def describe(frames, *, elements, **options):
        calls.append((len(frames), tuple(elements)))
        return np.array(
            [[f.positions.sum()] * len(elements) for f in frames], dtype=np.float32
        ).reshape(len(frames), len(elements))

    _, metrics = select_files(
        tmp_path / "output",
        {"max_selected": 2, "novelty": 0.0},
        {
            "candidates.xyz": candidates,
            "train.xyz": train,
            "nep.txt": tmp_path / "model",
        },
        describe,
        {},
    )
    assert (1024, ("Co", "Fe")) in calls and (1, ("Co", "Fe")) in calls
    assert metrics["candidate_count"] == metrics["eligible_count"] == 1025
    assert metrics["group_selected"] == {"Co": 1, "Fe": 1}


def test_credit_reads_points_once_with_cached_anchors(tmp_path, monkeypatch):
    from NepTrain.scientific.coverage import save_selected_anchors
    from NepTrain.scientific.row_store import DiskRows

    first = _labeled_frame(bulk("Al", "fcc", a=4.0), energy=-1)
    first.info.update(phase="fcc", attempt_id="run")
    second = first.copy()
    second.positions += 0.01
    ids = [structure_id(f) for f in (first, second)]
    frames = [first, second]
    raw = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    features = DiskRows.write(tmp_path, [raw])
    path = tmp_path / "coverage.npz"
    scales = {}
    build_coverage(
        path,
        frames,
        ids,
        features,
        [first],
        raw[:1],
        seeds={},
        model="m",
        backend="default",
        protocol="default",
        threshold=0.5,
        require_dft_protocol=False,
        _scales=scales,
    )
    save_selected_anchors(path, ids[1:], ids, frames, features, scales)
    cov = TrajectoryCoverage(path, model="m")
    assert all(cov.contains_id(k) for k in ids)
    calls = []
    read = cov._point_blocks

    def counted():
        calls.append(True)
        yield from read()

    monkeypatch.setattr(cov, "_point_blocks", counted)
    cov.credit({ids[1]: "run"})
    assert len(calls) == 1
    assert cov.exact.all()


def test_selection_gpu_is_independent_of_evaluation_target():
    from NepTrain.config.schema import ExecutionConfig, SelectionConfig

    execution = {"targets": {"cpu": {"executor": "process"}, "gpu": {"executor": "slurm"}},
                 "default_target": "cpu", "stage_targets": {"analysis": "cpu"}}
    assert ExecutionConfig.from_mapping(execution).target_for_stage("selection").name == "cpu"
    assert SelectionConfig.from_mapping({}).inference_backend is None
    execution["stage_targets"]["selection"] = "gpu"
    config = ExecutionConfig.from_mapping(execution)
    assert config.target_for_stage("analysis").name == "cpu"
    assert config.target_for_stage("selection").name == "gpu"
    assert SelectionConfig.from_mapping({"inference_backend": "cuda"}).inference_backend == "cuda"
