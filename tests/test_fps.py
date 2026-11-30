from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from NepTrain.core.fps import (
    adaptive_novelty_threshold,
    farthest_point_sampling,
    hierarchical_farthest_point_sampling,
)


def _atoms(symbols: str) -> Atoms:
    return Atoms(symbols, positions=np.zeros((len(Atoms(symbols)), 3)))


def test_shared_fps_rejects_exact_duplicates_at_zero_threshold():
    result = farthest_point_sampling(
        np.asarray([[1.0, 1.0], [2.0, 2.0], [2.0, 2.0]]),
        budget=3,
        min_novelty=0.0,
        reference_descriptors=np.asarray([[1.0, 1.0]]),
        candidate_ids=["reference-copy", "novel-a", "novel-b"],
    )

    assert result.selected_ids == ("novel-a",)


def test_shared_fps_anchors_strata_and_is_input_order_independent():
    points = np.asarray(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [0.0, 1.0],
            [0.0, 2.0],
            [0.0, 3.0],
        ]
    )
    ids = ["a1", "a2", "a3", "b1", "b2", "b3"]
    strata = ["A", "A", "A", "B", "B", "B"]
    first = farthest_point_sampling(
        points,
        budget=4,
        reference_descriptors=np.asarray([[0.0, 0.0]]),
        candidate_ids=ids,
        strata=strata,
    )
    order = [5, 2, 4, 1, 3, 0]
    second = farthest_point_sampling(
        points[order],
        budget=4,
        reference_descriptors=np.asarray([[0.0, 0.0]]),
        candidate_ids=[ids[index] for index in order],
        strata=[strata[index] for index in order],
    )

    assert first.selected_ids == second.selected_ids
    assert first.counts_by_stratum == {"A": 3, "B": 1}


def test_shared_fps_uses_global_novelty_before_stratum_coverage():
    points = np.asarray([[10.0], [9.0], [8.0], [1.0], [0.5], [0.25]])
    ids = ["a10", "a9", "a8", "b1", "b05", "b025"]
    strata = ["A", "A", "A", "B", "B", "B"]

    result = farthest_point_sampling(
        points,
        budget=4,
        reference_descriptors=np.asarray([[0.0]]),
        candidate_ids=ids,
        strata=strata,
    )

    assert result.selected_ids == ("a10", "a8", "b1", "a9")
    assert result.counts_by_stratum == {"A": 3, "B": 1}


def test_upfront_extras_preserve_prefix_prioritize_gaps_and_return_to_fps():
    structures = [_atoms("Fe")] * 6 + [_atoms("O")]
    points = np.array([[20], [19.9], [8], [6], [3], [5.9], [12]])
    ids = ["base", "near-base", "global", "new-condition", "new-owner", "near-extra", "oxygen"]
    conditions = ["hot", "rare", "hot", "rare", "hot", "rare", "hot"]
    groups = ["A", "E", "A", "B", "C", "B", "O"]
    kwargs = dict(budget=2, min_novelty=1, reference_structures=[_atoms("Fe"), _atoms("O")],
                  reference_descriptors=np.zeros((2, 1)))
    base = hierarchical_farthest_point_sampling(structures, points, ids, conditions, **kwargs)
    result = hierarchical_farthest_point_sampling(
        structures, points, ids, conditions, **kwargs, extra_budget=50,
        extra_evidence=list(zip(conditions, groups)),
    )
    assert result.selected_ids == (*base.selected_ids, "new-condition", "new-owner", "global")
    assert result.selected_novelty[:2] == base.selected_novelty
    assert all(d > 1 for d in result.selected_novelty)
    assert sum(r.selected_count for r in result.groups.values()) == len(result.selected_ids)


def test_sqrt_quotas_and_stratum_anchors():
    structures = [_atoms("Fe")] * 9 + [_atoms("FeO")] * 4
    descriptors = np.asarray(
        [[float(value), 0.0] for value in range(1, 10)]
        + [[0.0, float(value)] for value in range(1, 5)]
    )
    ids = [f"fe-{value}" for value in range(9)] + [
        f"feo-{value}" for value in range(4)
    ]
    strata = ["cold", "hot"] * 4 + ["cold"] + ["cold", "hot"] * 2

    result = hierarchical_farthest_point_sampling(
        structures,
        descriptors,
        ids,
        strata,
        budget=5,
    )

    assert result.groups[("Fe",)].initial_quota == 3
    assert result.groups[("Fe", "O")].initial_quota == 2
    assert result.groups[("Fe",)].selected_count == 3
    assert result.groups[("Fe", "O")].selected_count == 2
    assert sum(result.counts_by_stratum.values()) == 5
    # Composition quotas remain; condition counts need not be balanced when
    # one condition contains the more novel states.
    assert result.counts_by_stratum == {"cold": 4, "hot": 1}


def test_budget_smaller_than_element_group_count_is_rejected():
    with pytest.raises(ValueError, match="smaller than the number"):
        hierarchical_farthest_point_sampling(
            [_atoms("Fe"), _atoms("O")],
            np.asarray([[0.0], [1.0]]),
            ["fe", "o"],
            ["a", "b"],
            budget=1,
        )


def test_references_warm_start_only_the_same_element_set():
    result = hierarchical_farthest_point_sampling(
        [_atoms("Fe"), _atoms("Fe"), _atoms("FeO")],
        np.asarray([[0.0], [10.0], [100.0]]),
        ["fe-near", "fe-far", "feo"],
        ["s", "s", "s"],
        budget=2,
        min_novelty=0.1,
        reference_structures=[_atoms("Fe"), _atoms("FeO")],
        reference_descriptors=np.asarray([[0.0], [1000.0]]),
    )

    assert result.groups[("Fe",)].reference_count == 1
    assert result.groups[("Fe", "O")].reference_count == 1
    assert "fe-far" in result.selected_ids
    assert "fe-near" not in result.selected_ids
    assert "feo" in result.selected_ids


def test_unused_quota_is_redistributed_without_crossing_novelty_gate():
    result = hierarchical_farthest_point_sampling(
        [_atoms("Fe")] * 3 + [_atoms("O")] * 3,
        np.asarray([[0.0], [0.0], [0.0], [2.0], [4.0], [8.0]]),
        ["fe-0", "fe-1", "fe-2", "o-2", "o-4", "o-8"],
        ["a", "a", "a", "a", "b", "c"],
        budget=4,
        min_novelty=0.01,
        reference_structures=[_atoms("Fe"), _atoms("O")],
        reference_descriptors=np.asarray([[0.0], [0.0]]),
    )

    assert result.groups[("Fe",)].initial_quota == 2
    assert result.groups[("Fe",)].selected_count == 0
    assert result.groups[("O",)].selected_count == 3
    assert len(result.selected_ids) == 3
    assert all(value.startswith("o-") for value in result.selected_ids)


def test_selection_is_stable_under_candidate_reordering():
    structures = [
        _atoms("Fe"),
        _atoms("Fe"),
        _atoms("Fe"),
        _atoms("FeO"),
        _atoms("FeO"),
    ]
    descriptors = np.asarray([[1.0], [3.0], [9.0], [2.0], [8.0]])
    ids = ["fe-b", "fe-a", "fe-c", "feo-b", "feo-a"]
    strata = ["cold", "hot", "cold", "hot", "cold"]
    first = hierarchical_farthest_point_sampling(
        structures,
        descriptors,
        ids,
        strata,
        budget=4,
    )
    order = [4, 2, 0, 3, 1]
    second = hierarchical_farthest_point_sampling(
        [structures[index] for index in order],
        descriptors[order],
        [ids[index] for index in order],
        [strata[index] for index in order],
        budget=4,
    )

    assert first.selected_ids == second.selected_ids
    assert first.selected_novelty == pytest.approx(second.selected_novelty)
    assert {
        ids[index] for index in first.selected_indices
    } == set(first.selected_ids)
    reordered_ids = [ids[index] for index in order]
    assert {
        reordered_ids[index] for index in second.selected_indices
    } == set(second.selected_ids)
    assert first.groups == second.groups


def test_remaining_novelty_and_group_report_include_unselected_candidates():
    result = hierarchical_farthest_point_sampling(
        [_atoms("Fe")] * 3,
        np.asarray([[0.0], [2.0], [10.0]]),
        ["a", "b", "c"],
        ["cold", "hot", "hot"],
        budget=1,
        reference_structures=[_atoms("Fe")],
        reference_descriptors=np.asarray([[0.0]]),
    )

    report = result.groups[("Fe",)]
    assert report.selected_ids == ("c",)
    assert report.counts_by_stratum == {"hot": 1}
    assert report.remaining_novelty > 0.0
    assert result.remaining_novelty == report.remaining_novelty
    assert set(result.remaining_novelty_by_stratum) == {"cold", "hot"}
    assert result.remaining_novelty_by_stratum["cold"] == 0.0
    assert result.remaining_novelty_by_stratum["hot"] > 0.0


def test_adaptive_threshold_uses_training_resolution_not_candidate_scale():
    references = np.asarray([[0.0], [1.0], [2.0], [3.0], [4.0]])
    candidates = np.asarray([[4.01], [8.0]])
    structures = [_atoms("Fe")] * len(candidates)
    reference_structures = [_atoms("Fe")] * len(references)

    threshold = adaptive_novelty_threshold(
        structures,
        candidates,
        reference_structures,
        references,
    )
    threshold_with_extreme_candidate = adaptive_novelty_threshold(
        structures,
        np.asarray([[4.01], [8000.0]]),
        reference_structures,
        references,
    )
    result = hierarchical_farthest_point_sampling(
        structures,
        candidates,
        ["inside-resolution", "novel"],
        ["cold", "hot"],
        budget=2,
        min_novelty=threshold,
        reference_structures=reference_structures,
        reference_descriptors=references,
    )

    assert threshold > 0.0
    assert threshold_with_extreme_candidate == pytest.approx(threshold)
    assert result.selected_ids == ("novel",)

def test_deferred_attempts_get_eligible_evidence_within_quota():
    ids = ["copy", "a1", "a2", "b", "c", "hot1", "hot2"]
    result = hierarchical_farthest_point_sampling(
        [_atoms("Fe")] * len(ids), np.array([[0], [1], [2], [3], [4], [12], [25]]),
        ids, ["all"] * len(ids), budget=4, min_novelty=0,
        reference_structures=[_atoms("Fe")], reference_descriptors=np.array([[0]]),
        evidence_groups=["empty", "a", "a", "b", "c", "", ""],
    )
    assert set(result.selected_ids) == {"c", "a2", "hot1", "hot2"}


@pytest.mark.parametrize(("single", "binary", "ternary", "expected"), [
    ([6, 4], [14, 12], [30, 25], [2, 1, 1]),
    ([0, 0], [14, 12], [30, 25, 20], [0, 1, 3]),
    ([8, 6, 4, 2], [0], [0], [4, 0, 0]),
    ([0], [0], [2], [0, 0, 1]),
])
def test_regular_element_count_pools_release_unused_seats(single, binary, ternary, expected):
    formulas = ["Al", "NaCl", "LiFeO2"]
    points = [single, binary, ternary]
    structures = [_atoms(formula) for formula, values in zip(formulas, points) for _ in values]
    ids = [str(i) for i in range(len(structures))]
    result = hierarchical_farthest_point_sampling(
        structures, np.array(single + binary + ternary)[:, None], ids, ["same"] * len(ids),
        budget=4, element_count_quotas={1: 2, "2": 1}, min_novelty=1,
        reference_structures=[_atoms(f) for f in formulas], reference_descriptors=np.zeros((3, 1)),
    )
    assert [sum(len(set(structures[i].get_chemical_symbols())) == count for i in result.selected_indices)
            for count in (1, 2, 3)] == expected


def test_pool_reclaims_within_element_count_before_competing_against_other_counts():
    structures = [_atoms(s) for s in ("Al", "Li", "Li", "Li", "CuO", "CuO", "CuO")]
    kwargs = dict(budget=4, min_novelty=1, reference_structures=[_atoms(s) for s in ("Al", "Li", "CuO")],
                  reference_descriptors=np.zeros((3, 1)), extra_budget=1,
                  extra_evidence=[("route", "needs-evidence")] * len(structures))
    args = (structures, np.array([[0], [2], [4], [6], [20], [40], [60]]),
            list("abcdefg"), ["one"] * len(structures))
    r = hierarchical_farthest_point_sampling(*args, element_count_quotas={"1": 3}, **kwargs)
    assert set(r.selected_ids[:4]) == set("bcdg")
    assert r.selected_ids[4:] == ("e",)
    assert hierarchical_farthest_point_sampling(*args, **kwargs) == hierarchical_farthest_point_sampling(
        *args, element_count_quotas={}, **kwargs)
