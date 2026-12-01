import json
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrain.core.candidate_pool import write_candidate_pool
from NepTrain.core.content_addressing import canonical_sha256
from NepTrain.core.iteration import GenerationPlan, StageContext
from NepTrain.core.labeling import LabelResult
from NepTrain.core.scientific_data import dft_protocol_ids, structure_id
from NepTrain.core.trajectory_coverage import TrajectoryCoverage, build_coverage
from NepTrain.core.workflow_iteration import WorkflowIterationAdapter, WorkflowRuntime
from NepTrain.core.xyz import read_atoms, write_extxyz

VASP_PROTOCOL = dft_protocol_ids({"backend": "vasp"}, ".")[1]


def frame(x, owner, step=0, phase="bcc"):
    a = Atoms("Fe", positions=[[x, 0.0, 0.0]], cell=[30] * 3, pbc=True)
    a.info.update(
        scenario_attempt_id=owner,
        phase=phase,
        frame_step=step,
        route_id="npt",
        route_fingerprint="route",
        temperature=50,
        pressure=0,
    )
    return a


def labeled(a):
    a = a.copy()
    a.calc = SinglePointCalculator(a, energy=0.0, forces=np.zeros((len(a), 3)))
    a.info.update(
        virial=np.zeros((3, 3)),
        neptrain_label_origin="dft",
        neptrain_label_backend="vasp",
        neptrain_dft_protocol_sha256=VASP_PROTOCOL,
        neptrain_input_structure_id=structure_id(a),
    )
    return a


def features(atoms):
    return np.array([[a.positions[0, 0]] for a in atoms])


def baseline(path, atoms, references):
    keys = [structure_id(a) for a in atoms]
    build_coverage(
        path,
        atoms,
        keys,
        dict(zip(keys, features(atoms))),
        references,
        features(references),
        {},
        model="m",
        threshold=1.0,
        backend="vasp",
        protocol=VASP_PROTOCOL,
    )
    return TrajectoryCoverage(path, model="m")


def test_condition_max_failure_partial_and_aliases(tmp_path):
    a, b, c = frame(0, "A"), frame(5, "B"), frame(10, "B", 1)
    near, alias = frame(9.9, "C"), frame(10, "D")
    state = baseline(tmp_path / "features.npz", [a, b, c, near, alias], [labeled(a)])

    def summary(k):
        return state.summary(state.attempts[k])

    assert summary("A")["covered"] and summary("B")["maximum"] == 10
    assert summary("C")["maximum"] == 9.9 and not summary("D")["covered"]
    state.credit({structure_id(c): "B"})
    assert summary("B")["maximum"] == 5 and not summary("B")["covered"]
    assert summary("C")["maximum"] == pytest.approx(0.1) and summary("D")["covered"]
    assert not summary("C")["covered"]  # One nearby witness cannot certify this trajectory.
    state.credit({structure_id(near): "C"})
    assert summary("C")["covered"]


def test_teacher_wrong_protocol_and_physical_branches(tmp_path):
    a = frame(0, "A")
    teacher, old, unknown, unconverged = labeled(a), labeled(a), labeled(a), labeled(a)
    unconverged.info.update(deltaspin_tolerance=1e-6, deltaspin_max_error=1e-3)
    teacher.info["neptrain_label_origin"] = "model"
    old.info["neptrain_dft_protocol_sha256"] = "other"
    del unknown.info["neptrain_dft_protocol_sha256"]
    state = baseline(
        tmp_path / "features.npz", [a, frame(0.1, "B", phase="fcc")], [teacher, old, unknown, unconverged]
    )
    assert np.isinf(state.distance).all()
    state.credit({structure_id(a): "A"})
    assert np.isinf(state.distance[1])
    with pytest.raises(ValueError, match="different sampling model"):
        TrajectoryCoverage(tmp_path / "features.npz", model="other")


def test_time_weights_and_single_owner_cannot_multiply_support(tmp_path):
    atoms = [
        frame(x, "A", step) for step, x in [(0, 0.0), (1, 0.4), (2, 0.3), (100, 3.0)]
    ]
    state = baseline(tmp_path / "data.npz", atoms, [labeled(frame(0.0, "history"))])
    result = state.summary(state.attempts["A"])
    assert result["fraction_over"] > 0.5 and not result["covered"]
    near = baseline(tmp_path / "near.npz", atoms[:3], [labeled(frame(0.0, "history"))])
    result = near.summary(near.attempts["A"])
    assert result["screened"] and not result["independent_support"]


def test_plan_hash_and_budget():
    old = dict(
        generation=1,
        seed=1,
        max_selected=150,
        selection_novelty_threshold=0.0,
        completion_coverage_threshold=0.0,
    )
    assert GenerationPlan(**old).sha256 == canonical_sha256(old)
    assert GenerationPlan(**old, max_extra_selected=50).sha256 != canonical_sha256(old)
    for value in (-1, True, 0.5):
        with pytest.raises(ValueError):
            GenerationPlan(**old, max_extra_selected=value)


@pytest.mark.parametrize("regular_fails", [False, True])
def test_direct_selection_plans_extras_before_dft(tmp_path, regular_fails):
    ref = labeled(frame(0, "history"))
    seed = tmp_path / "seed.xyz"
    write_extxyz(seed, [ref])
    model = tmp_path / "model"
    model.write_text("fixture")
    candidates = tmp_path / "candidates.xyz"
    manifest = tmp_path / "manifest.json"
    atoms = [
        frame(x, owner)
        for owner, x in [
            ("A", 0),
            ("B", 5),
            ("C", 5.1),
            ("D", 10),
            ("E", 15),
            ("F", 20),
        ]
    ]
    write_candidate_pool(
        candidates,
        manifest,
        atoms,
        generation=1,
        model_path=model,
        requested_md_runs=6,
        available_md_runs=6,
        scheduled_md_runs=6,
        failed_md_runs=0,
    )

    def fake_label(request, backend):
        frames = tuple(labeled(a) for a in read_atoms(request.source, index=":"))
        for f in frames:
            f.info["neptrain_dft_protocol_sha256"] = request.settings["dft_protocol_sha256"]
        if regular_fails and structure_id(frames[0]) == regular_id:
            raise RuntimeError("DFT electronic convergence failed")
        write_extxyz(request.output_file, frames)
        return LabelResult(
            backend, request.output_file, frames, {"origin": "dft", "backend": backend}
        )

    config = {
        "labeling": {"backend": "vasp"},
        "sampling": {
            "selection": {
                "novelty": {"selection_threshold": 1.0, "completion_threshold": 1.0}
            }
        },
    }
    if not regular_fails:
        config["sampling"]["selection"]["element_count_quotas"] = {"2": 1}
    adapter = WorkflowIterationAdapter(
        config,
        initial_training=seed,
        active_stage="label",
        runtime=WorkflowRuntime(
            descriptors=lambda model, atoms: features(atoms), label=fake_label
        ),
    )
    ctx = StageContext(
        1,
        tmp_path,
        GenerationPlan(1, 1, 1, 1.0, 1.0, 2),
        {
            "training_input": seed,
            "model": model,
            "candidates": candidates,
            "candidate_pool_manifest": manifest,
        },
        {},
    )
    legacy_dir = tmp_path / "legacy-select"
    legacy_dir.mkdir()
    legacy = adapter.run_stage("select", replace(
        ctx, stage_dir=legacy_dir, stage_input={"select_extra_upfront": False},
    ))
    assert legacy.metrics["selected_count"] == 1
    with np.load(legacy.artifacts["coverage_features"]) as cache:
        assert len(cache["offsets"]) == len(atoms)
    sel = adapter.run_stage("select", ctx)
    assert sel.metrics["selected_count"] == 3
    selection = json.loads(sel.artifacts["selection_result"].read_text())
    if regular_fails:
        assert "element_count_pools" not in selection
    else:
        pools = selection["element_count_pools"]
        assert pools["2"]["released"] == pools["other"]["received"] == 1
        assert pools["other"]["regular_selected"] == 1
        assert pools["other"]["extra_selected"] == 2
    assert selection["base_count"] == 1
    regular_id = structure_id(read_atoms(sel.artifacts["selected_input"], index=0))
    ctx = replace(ctx, artifacts={**ctx.artifacts, **sel.artifacts})
    result = adapter.run_stage("label", ctx)
    assert (
        result.metrics["regular_requested"] == 1
        and result.metrics["extra_requested"] == 2
    )
    requests = json.loads(result.artifacts["label_requests"].read_text())
    receipts = json.loads(result.artifacts["label_provenance"].read_text())
    assert requests["input_ids"] == [key.split(":")[-1] for key in selection["selected_ids"]]
    assert len(set(requests["input_ids"])) == 3
    expected_successes = requests["input_ids"][1:] if regular_fails else requests["input_ids"]
    assert receipts["input_structure_ids"] == expected_successes
    assert result.metrics["failed_frame_indices"] == ([0] if regular_fails else [])
    state = adapter._credited_coverage(ctx, [result.artifacts])
    assert state.summary(state.attempts["A"])["covered"]
    expected = [a for a in atoms if structure_id(a) in {structure_id(ref), *expected_successes}]
    np.testing.assert_allclose(state.distance, abs(features(atoms) - features(expected).T).min(axis=1))
    assert state.exact[state.owners[state.by_id[regular_id]]].all() == (not regular_fails)


def test_directed_strain_and_reversals_do_not_share_nearby_labels(tmp_path):
    seed = frame(0, "seed")

    def loaded(coord, owner, branch):
        a = frame(0.1, owner)
        a.set_cell(np.diag([30.0 + coord, 30.0, 30.0]))
        a.info.update(
            route_id="tension",
            scenario_structure_id=structure_id(seed),
            loading_branch=branch,
        )
        return a

    a, b, c = loaded(0.1, "A", "up"), loaded(0.1, "B", "down"), loaded(0.11, "C", "up")
    keys = [structure_id(f) for f in (a, b, c)]
    build_coverage(
        tmp_path / "path.npz",
        [a, b, c],
        keys,
        dict(zip(keys, [[0.0], [0.0], [0.0]])),
        [labeled(a)],
        np.array([[0.0]]),
        {("route", structure_id(seed)): seed},
        model="m",
        threshold=1.0,
        backend="vasp",
        protocol=VASP_PROTOCOL,
    )
    state = TrajectoryCoverage(tmp_path / "path.npz", model="m")
    assert state.exact.tolist() == [
        True,
        True,
        False,
    ]  # same physical input across directions
    assert np.isinf(state.distance[2]) and state.endpoints.all()


def test_exact_only_cache_needs_no_descriptor_and_spends_nothing(tmp_path):
    a = frame(0.0, "A")
    ref = labeled(a)
    path = tmp_path / "cache.npz"
    build_coverage(
        path,
        [a],
        [structure_id(a)],
        None,
        [ref],
        None,
        {},
        model="m",
        threshold=0.0,
        backend="vasp",
        protocol=VASP_PROTOCOL,
    )
    state = TrajectoryCoverage(path, model="m")
    assert state.summary(state.attempts["A"])["covered"]
