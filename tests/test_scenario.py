import pytest

from NepTrain.core.scenario import ScenarioLadder, ScenarioMaturityError


def _ladder(
    *,
    path=(300.0, 500.0, 700.0),
    production=(300.0, 700.0),
    replicas=None,
) -> ScenarioLadder:
    return ScenarioLadder(
        {
            "smoke_passed": 10,
            "short_stable": 40,
            "long_stable": 160,
            "production_ready": 640,
        },
        temperature_path=path,
        production_temperatures=production,
        replicas=replicas
        or {
            "smoke_passed": 1,
            "short_stable": 1,
            "long_stable": 1,
            "production_ready": 1,
        },
    )


def _record(
    ladder,
    attempts,
    *,
    history=None,
    accepted=True,
    completed=True,
    validation_accepted=False,
    model_improved=False,
    final_model_id="model-1",
    confident=False,
):
    return ladder.record(
        attempts,
        completed={
            attempt.attempt_id: bool(completed) for attempt in attempts
        },
        diagnostic_accepted={
            attempt.attempt_id: bool(accepted) for attempt in attempts
        },
        diagnostic={
            "attempt_progression_confident": {
                attempt.attempt_id: confident for attempt in attempts
            }
        },
        history=history,
        validation_accepted=validation_accepted,
        model_improved=model_improved,
        novelty_converged=True,
        final_model_id=final_model_id,
    )


def test_temperature_path_unlocks_in_order_and_duration_runs_in_parallel():
    ladder = _ladder()
    first = ladder.schedule(
        ["structure-a", "structure-b"],
        pressure=0.0,
        generation=1,
        seed=1,
        limit=4,
        model_id="model-1",
    )

    assert len(first) == 2
    assert {attempt.temperature for attempt in first} == {300.0}
    assert {attempt.target_level for attempt in first} == {"smoke_passed"}

    history = _record(ladder, first)
    second = ladder.schedule(
        ["structure-a", "structure-b"],
        pressure=0.0,
        generation=2,
        seed=2,
        limit=4,
        model_id="model-1",
        history=history,
    )

    assert {(attempt.temperature, attempt.target_level) for attempt in second} == {
        (500.0, "smoke_passed"),
        (300.0, "short_stable"),
    }


def test_spot_checked_smoke_unlocks_duration_and_temperature_with_open_coverage():
    ladder = _ladder()
    seeds = ["passed", "unchecked", "failed-md", "failed-dft"]
    options = dict(pressure=0, seed=1, limit=20, model_id="m")
    attempts = ladder.schedule(seeds, generation=1, **options)

    def record(attempts, history=None):
        return ladder.record(
            attempts, history=history,
            completed={a.attempt_id: a.structure_id != "failed-md" for a in attempts},
            diagnostic_accepted={
                a.attempt_id: {"unchecked": None, "failed-dft": False}.get(a.structure_id, True)
                for a in attempts
            },
            coverage_by_attempt={a.attempt_id: {"covered": False} for a in attempts},
            novelty_converged_by_attempt={a.attempt_id: False for a in attempts},
            validation_accepted=None, model_improved=False, novelty_converged=False,
            final_model_id="m",
        )

    history = record(attempts)
    for a in attempts:
        evidence = history["scenarios"][a.scenario_id]["evidence"][-1]
        assert evidence["accepted"] is {"passed": True, "unchecked": None}.get(a.structure_id, False)
        assert evidence["label_coverage"]["covered"] is False
        assert evidence["novelty_converged"] is False
    following = ladder.schedule(seeds, generation=2, history=history, **options)
    assert {(a.structure_id, a.temperature) for a in following if a.temperature > 300} == {("passed", 500)}
    longer, = [a for a in following if a.structure_id == "passed" and a.temperature == 300]
    assert longer.target_level == "short_stable"
    still_open = record([longer], history)["scenarios"][longer.scenario_id]
    assert still_open["maturity"] == "smoke_passed"
    assert still_open["evidence"][-1]["deferred_reason"] == "insufficient_evidence"


def test_intermediate_temperature_stops_after_smoke():
    ladder = _ladder()
    first = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=1,
        seed=1,
        limit=1,
        model_id="model-1",
    )
    history = _record(ladder, first)
    second = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=2,
        seed=2,
        limit=2,
        model_id="model-1",
        history=history,
    )
    temperature_probe = tuple(
        attempt for attempt in second if attempt.temperature == 500.0
    )
    history = _record(ladder, temperature_probe, history=history)
    third = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=3,
        seed=3,
        limit=3,
        model_id="model-1",
        history=history,
    )

    assert any(
        attempt.temperature == 700.0
        and attempt.target_level == "smoke_passed"
        for attempt in third
    )
    assert not any(
        attempt.temperature == 500.0
        and attempt.target_level != "smoke_passed"
        for attempt in third
    )


def test_long_and_production_levels_require_multiple_replicas():
    ladder = _ladder(
        path=(300.0,),
        production=(300.0,),
        replicas={
            "smoke_passed": 1,
            "short_stable": 1,
            "long_stable": 2,
            "production_ready": 3,
        },
    )
    history = None
    for generation, expected_target, expected_count in (
        (1, "smoke_passed", 1),
        (2, "short_stable", 1),
        (3, "long_stable", 2),
        (4, "production_ready", 3),
    ):
        attempts = ladder.schedule(
            ["structure-a"],
            pressure=0.0,
            generation=generation,
            seed=generation,
            limit=3,
            model_id="model-1",
            history=history,
        )
        assert len(attempts) == expected_count
        assert {attempt.target_level for attempt in attempts} == {
            expected_target
        }
        assert len({attempt.seed for attempt in attempts}) == expected_count
        history = _record(
            ladder,
            attempts,
            history=history,
            validation_accepted=generation == 4,
        )

    record = next(iter(history["scenarios"].values()))
    assert record["maturity"] == "production_ready"
    assert record["verified_model_id"] == "model-1"
    assert not ladder.schedule(
        ["structure-a"], pressure=0.0, generation=5, seed=5,
        limit=3, model_id="model-2", history=history,
    )


def test_failed_attempt_does_not_promote_and_is_retried_at_same_frontier():
    ladder = _ladder(path=(300.0, 500.0), production=(500.0,))
    first = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=1,
        seed=1,
        limit=1,
        model_id="model-1",
    )
    history = _record(
        ladder, first, accepted=False, completed=False, model_improved=True
    )
    retry = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=2,
        seed=2,
        limit=1,
        model_id="model-2",
        history=history,
    )

    record = next(iter(history["scenarios"].values()))
    assert record["maturity"] == "untested"
    assert retry[0].temperature == 300.0
    assert retry[0].target_level == "smoke_passed"


def test_history_records_each_attempts_own_diagnostic_metrics():
    ladder = _ladder(path=(300.0,), production=(300.0,))
    attempts = ladder.schedule(
        ["structure-a", "structure-b"],
        pressure=0.0,
        generation=1,
        seed=1,
        limit=2,
        model_id="model-1",
    )
    force_rmse = {
        attempts[0].attempt_id: 0.2,
        attempts[1].attempt_id: 0.8,
    }

    history = ladder.record(
        attempts,
        completed={attempt.attempt_id: True for attempt in attempts},
        diagnostic_accepted={
            attempt.attempt_id: True for attempt in attempts
        },
        diagnostic={
            "current_model_force_rmse": 99.0,
            "attempt_metrics": {
                attempt_id: {"force_rmse": value}
                for attempt_id, value in force_rmse.items()
            },
        },
        validation_accepted=True,
        model_improved=False,
        novelty_converged=True,
        final_model_id="model-1",
    )

    for attempt in attempts:
        evidence = history["scenarios"][attempt.scenario_id]["evidence"][0]
        assert evidence["diagnostic"]["force_rmse"] == force_rmse[
            attempt.attempt_id
        ]


def test_completed_production_temperature_retires_across_model_changes():
    ladder = _ladder(path=(300.0,), production=(300.0,))
    history = None
    for generation in range(1, 5):
        attempts = ladder.schedule(
            ["structure-a"],
            pressure=0.0,
            generation=generation,
            seed=generation,
            limit=1,
            model_id="model-1",
            history=history,
        )
        history = _record(ladder, attempts, history=history)

    assert ladder.production_ready(
        ["structure-a"],
        pressure=0.0,
        model_id="model-1",
        history=history,
    )
    assert ladder.production_ready(
        ["structure-a"],
        pressure=0.0,
        model_id="model-2",
        history=history,
    )
    recheck = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=5,
        seed=5,
        limit=1,
        model_id="model-2",
        history=history,
    )
    assert recheck == ()
    assert history["counts_by_maturity"] == {"production_ready": 1}
    assert next(iter(history["scenarios"].values()))["maturity"] == (
        "production_ready"
    )


@pytest.mark.parametrize("novelty_converged,expected", [(True, True), (False, None)])
def test_unlabeled_stable_probe_needs_condition_novelty_to_be_exhausted(
    novelty_converged, expected,
):
    ladder = _ladder(path=(300.0,), production=(300.0,))
    probe = ladder.schedule(
        ["a"], pressure=0, generation=1, seed=1, limit=1, model_id="m1",
    )
    history = ladder.record(
        probe,
        completed={probe[0].attempt_id: True},
        diagnostic_accepted={probe[0].attempt_id: None},
        novelty_converged_by_attempt={probe[0].attempt_id: novelty_converged},
        validation_accepted=None,
        model_improved=False,
        novelty_converged=False,
        final_model_id="m1",
    )
    record = next(iter(history["scenarios"].values()))
    assert record["evidence"][-1]["accepted"] is expected
    assert record["maturity"] == ("smoke_passed" if expected else "untested")


def test_completed_low_temperature_does_not_block_higher_after_legacy_failure():
    ladder = _ladder(path=(300.0, 500.0), production=(300.0, 500.0))
    history = None
    for generation in range(1, 5):
        attempts = ladder.schedule(
            ["a"], pressure=0, generation=generation, seed=1,
            limit=10, model_id=f"m{generation}", history=history,
        )
        history = _record(
            ladder, attempts, history=history, final_model_id=f"m{generation}",
        )
    low = next(
        record for record in history["scenarios"].values()
        if record["temperature"] == 300.0
    )
    assert low["maturity"] == "production_ready"
    low["evidence"].append({
        **low["evidence"][-1], "attempt_id": "legacy-failure",
        "generation": 5, "accepted": False,
    })
    next_round = ladder.schedule(
        ["a"], pressure=0, generation=6, seed=1, limit=10,
        model_id="m6", history=history,
    )
    assert next_round
    assert {attempt.temperature for attempt in next_round} == {500.0}


def test_failed_temperature_without_step_retries_full_duration_alongside_visited_high():
    ladder = _ladder(path=(300.0, 500.0, 700.0), production=(300.0, 500.0, 700.0))
    history = None
    for generation in range(1, 5):
        attempts = ladder.schedule(
            ["a"], pressure=0, generation=generation, seed=1,
            limit=10, model_id=f"m{generation}", history=history,
        )
        accepted = {
            attempt.attempt_id: not (
                generation == 4 and attempt.temperature == 500.0
            )
            for attempt in attempts
        }
        history = ladder.record(
            attempts, completed=accepted, diagnostic_accepted=accepted,
            history=history, validation_accepted=None, model_improved=True,
            novelty_converged=True, final_model_id=f"m{generation}",
        )
    retry = ladder.schedule(
        ["a"], pressure=0, generation=5, seed=1,
        limit=10, model_id="m5", history=history,
    )
    assert {(attempt.temperature, attempt.target_level) for attempt in retry} == {
        (500.0, "long_stable"), (700.0, "long_stable"),
    }
    history = _record(ladder, retry, history=history, final_model_id="m5")
    resumed = ladder.schedule(
        ["a"], pressure=0, generation=6, seed=1,
        limit=10, model_id="m6", history=history,
    )
    assert 300.0 not in {attempt.temperature for attempt in resumed}
    assert {(attempt.temperature, attempt.target_level) for attempt in resumed} == {
        (500.0, "production_ready"), (700.0, "production_ready"),
    }


def test_production_coverage_tolerates_isolated_failures_per_temperature():
    ladder = _ladder(
        path=(300.0,),
        production=(300.0,),
        replicas={
            "smoke_passed": 1,
            "short_stable": 1,
            "long_stable": 1,
            "production_ready": 3,
        },
    )
    structures = [f"structure-{index}" for index in range(10)]
    history = None
    for generation in range(1, 5):
        attempts = ladder.schedule(
            structures,
            pressure=0.0,
            generation=generation,
            seed=generation,
            limit=len(structures) * 3,
            model_id="model-1",
            history=history,
        )
        accepted = {
            attempt.attempt_id: not (
                generation == 4
                and (
                    attempt.structure_id == structures[-1]
                    or attempt.replica == 3
                )
            )
            for attempt in attempts
        }
        history = ladder.record(
            attempts,
            completed=dict(accepted),
            diagnostic_accepted=dict(accepted),
            history=history,
            validation_accepted=None,
            model_improved=False,
            novelty_converged=True,
            final_model_id="model-1",
        )

    strict = ladder.production_status(
        structures,
        pressure=0.0,
        model_id="model-1",
        history=history,
    )
    tolerant = ladder.production_status(
        structures,
        pressure=0.0,
        model_id="model-1",
        history=history,
        min_coverage=0.9,
        min_successful_replicas=2,
    )

    assert strict["ready"] is False
    assert tolerant["ready"] is True
    assert tolerant["verified"] == 9
    assert tolerant["total"] == 10
    assert tolerant["by_temperature"]["300"]["coverage"] == pytest.approx(0.9)
    assert tolerant["minimum_successful_replicas"] == 2


def test_production_coverage_cannot_hide_a_weak_temperature():
    ladder = _ladder(
        path=(300.0, 700.0),
        production=(300.0, 700.0),
    )
    structures = [f"structure-{index}" for index in range(10)]
    history = None
    for generation in range(1, 6):
        attempts = ladder.schedule(
            structures,
            pressure=0.0,
            generation=generation,
            seed=generation,
            limit=100,
            model_id="model-1",
            history=history,
        )
        accepted = {
            attempt.attempt_id: not (
                attempt.target_level == "production_ready"
                and attempt.temperature == 700.0
                and attempt.structure_id in structures[-4:]
            )
            for attempt in attempts
        }
        history = ladder.record(
            attempts,
            completed=dict(accepted),
            diagnostic_accepted=dict(accepted),
            history=history,
            validation_accepted=None,
            model_improved=False,
            novelty_converged=True,
            final_model_id="model-1",
        )

    status = ladder.production_status(
        structures,
        pressure=0.0,
        model_id="model-1",
        history=history,
        min_coverage=0.8,
    )

    assert status["coverage"] == pytest.approx(0.8)
    assert status["by_temperature"]["300"]["coverage"] == pytest.approx(1.0)
    assert status["by_temperature"]["700"]["coverage"] == pytest.approx(0.6)
    assert status["ready"] is False


def test_novel_structures_do_not_block_duration_progression():
    ladder = _ladder(path=(300.0,), production=(300.0,))
    first = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=1,
        seed=1,
        limit=1,
        model_id="model-1",
    )
    history = ladder.record(
        first,
        completed={first[0].attempt_id: True},
        diagnostic_accepted={first[0].attempt_id: True},
        validation_accepted=False,
        model_improved=True,
        novelty_converged=False,
        final_model_id="model-2",
        novelty_converged_by_attempt={first[0].attempt_id: False},
    )

    progressed = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=2,
        seed=2,
        limit=1,
        model_id="model-2",
        history=history,
    )

    assert history["counts_by_maturity"] == {"smoke_passed": 1}
    assert progressed[0].target_level == "short_stable"
    assert progressed[0].previous_level == "smoke_passed"


def test_condition_coverage_is_recorded_without_controlling_maturity():
    ladder = _ladder()
    first = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=1,
        seed=1,
        limit=3,
        model_id="model-1",
    )
    history = _record(ladder, first)
    second = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=2,
        seed=2,
        limit=3,
        model_id="model-2",
        history=history,
    )
    by_temperature = {attempt.temperature: attempt for attempt in second}
    history = ladder.record(
        second,
        completed={attempt.attempt_id: True for attempt in second},
        diagnostic_accepted={
            attempt.attempt_id: True for attempt in second
        },
        history=history,
        validation_accepted=False,
        model_improved=True,
        novelty_converged=False,
        final_model_id="model-3",
        novelty_converged_by_attempt={
            by_temperature[300.0].attempt_id: True,
            by_temperature[500.0].attempt_id: False,
        },
    )

    third = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=3,
        seed=3,
        limit=3,
        model_id="model-3",
        history=history,
    )

    assert {(item.temperature, item.target_level) for item in third} == {
        (300.0, "long_stable"),
        (700.0, "smoke_passed"),
    }


def test_stuck_legacy_history_is_reconciled_before_scheduling():
    ladder = _ladder(path=(600.0, 800.0), production=(600.0, 800.0))
    smoke = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=1,
        seed=1,
        limit=1,
        model_id="model-1",
    )
    history = ladder.record(
        smoke,
        completed={smoke[0].attempt_id: True},
        diagnostic_accepted={smoke[0].attempt_id: True},
        validation_accepted=False,
        model_improved=True,
        novelty_converged=False,
        final_model_id="model-2",
        novelty_converged_by_attempt={smoke[0].attempt_id: False},
    )
    record = next(iter(history["scenarios"].values()))
    record["maturity"] = "untested"
    history["counts_by_maturity"] = {"untested": 1}

    resumed = ladder.schedule(
        ["structure-a"],
        pressure=0.0,
        generation=2,
        seed=2,
        limit=2,
        model_id="model-2",
        history=history,
    )

    assert {(item.temperature, item.target_level) for item in resumed} == {
        (600.0, "short_stable"),
        (800.0, "smoke_passed"),
    }


def test_maturity_config_rejects_typos_instead_of_silently_using_defaults():
    with pytest.raises(ScenarioMaturityError, match="short_stabel"):
        ScenarioLadder.from_sampling(
            {
                "conditions": {"temperature_path": [300]},
                "progression": {
                    "steps": {
                        "smoke_passed": 10,
                        "short_stabel": 40,
                        "long_stable": 160,
                        "production_ready": 640,
                    }
                },
            }
        )


def test_temperature_path_must_be_monotonic_and_targets_must_be_on_path():
    with pytest.raises(ScenarioMaturityError, match="strictly"):
        _ladder(path=(300.0, 700.0, 500.0))
    with pytest.raises(ScenarioMaturityError, match="subset"):
        _ladder(path=(300.0, 500.0), production=(700.0,))


@pytest.mark.parametrize("validation_accepted", [True, False, None])
def test_acquisition_pending_does_not_resample_completed_temperature(
    validation_accepted,
):
    ladder = _ladder(path=(300.0,), production=(300.0,))
    history = None
    for generation in range(1, 5):
        attempts = ladder.schedule(
            ["structure-a"],
            pressure=0.0,
            generation=generation,
            seed=1,
            limit=10,
            model_id="model-1",
            history=history,
        )
        history = _record(
            ladder, attempts, history=history, validation_accepted=validation_accepted
        )
    kwargs = dict(pressure=0.0, generation=5, seed=1, limit=10, model_id="model-1")
    assert not ladder.schedule(["structure-a"], history=history, **kwargs)
    history["acquisition_pending"] = True
    assert not ladder.schedule(["structure-a"], history=history, **kwargs)
    history["acquisition_pending"] = False
    assert not ladder.schedule(["structure-a"], history=history, **kwargs)


def test_strong_local_evidence_accelerates_without_skipping_smoke_or_production():
    ladder = _ladder(
        path=(1000, 1200, 1400, 1600, 1800),
        production=(1000, 1200, 1400, 1600, 1800),
        replicas={
            "smoke_passed": 1, "short_stable": 1,
            "long_stable": 2, "production_ready": 3,
        },
    )

    def schedule(generation, history=None):
        return ladder.schedule(
            ["mature", "cold"], pressure=0, generation=generation,
            seed=42, limit=100, model_id=f"model-{generation}", history=history,
        )

    first = schedule(1)
    assert {(a.temperature, a.steps) for a in first} == {(1000, 10)}
    history = ladder.record(
        first, completed={a.attempt_id: True for a in first},
        diagnostic_accepted={a.attempt_id: True for a in first},
        diagnostic={
            "attempt_progression_confident": {
                a.attempt_id: a.structure_id == "mature" for a in first
            }
        },
        validation_accepted=None, model_improved=False, novelty_converged=True,
        final_model_id="model-1",
    )
    second = schedule(2, history)
    mature_long = [
        a for a in second if a.structure_id == "mature" and a.temperature == 1000
    ]
    assert len(mature_long) == 2
    assert all(a.target_level == "long_stable" for a in mature_long)
    assert any(a.structure_id == "cold" and a.target_level == "short_stable" for a in second)
    assert {a.temperature for a in second} == {1000, 1200}
    history = ladder.record(
        second, completed={a.attempt_id: True for a in second},
        diagnostic_accepted={a.attempt_id: True for a in second}, history=history,
        diagnostic={
            "attempt_progression_confident": {
                a.attempt_id: a.structure_id == "mature" for a in second
            }
        },
        validation_accepted=None, model_improved=True, novelty_converged=True,
        final_model_id="model-2",
    )
    third = schedule(3, history)
    assert {a.temperature for a in third if a.structure_id == "mature"} == {1000, 1200, 1400, 1600}
    assert {a.temperature for a in third if a.structure_id == "cold"} == {1000, 1200, 1400}
    assert all(a.target_level == "smoke_passed" for a in third if a.temperature >= 1400)
    production = [a for a in third if a.target_level == "production_ready"]
    assert len(production) == 3
    assert all(a.steps == 640 for a in production)
    assert not ladder.production_ready(["mature"], pressure=0, model_id="model-3", history=history)
    # Restarting planning cannot change seeds or task identities.
    assert third == schedule(3, history)


def test_retry_covers_observed_fault_and_counts_only_completed_rung():
    ladder = _ladder(path=(300,), production=(300,))
    first = ladder.schedule(
        ["a"], pressure=0, generation=1, seed=1, limit=10, model_id="m1",
    )
    history = _record(ladder, first, confident=True, final_model_id="m1")
    second = ladder.schedule(
        ["a"], pressure=0, generation=2, seed=2, limit=10, model_id="m2", history=history,
    )
    assert second[0].target_level == "long_stable"
    failed = second[0].attempt_id
    history = ladder.record(
        second, history=history, completed={failed: False}, diagnostic_accepted={failed: True},
        failure_steps={failed: 71}, validation_accepted=None, model_improved=False,
        novelty_converged=True, final_model_id="m2",
    )
    third = ladder.schedule(
        ["a"], pressure=0, generation=3, seed=3, limit=10, model_id="m3", history=history,
    )
    assert [(a.target_level, a.steps) for a in third] == [("short_stable", 89)]
    history = _record(ladder, third, history=history, final_model_id="m3")
    fourth = ladder.schedule(
        ["a"], pressure=0, generation=4, seed=4, limit=10,
        model_id="m4", history=history,
    )
    assert fourth[0].target_level == "long_stable"


def test_failed_temperature_allows_visited_lookahead_but_blocks_new_temperature():
    ladder = _ladder(path=(300, 500, 700, 900, 1100), production=(300, 500, 700, 900, 1100))
    history = None
    for generation in (1, 2):
        attempts = ladder.schedule(
            ["a"], pressure=0, generation=generation, seed=1,
            limit=50, model_id="m", history=history,
        )
        history = _record(
            ladder, attempts, history=history, confident=True, final_model_id="m",
        )
    probes = ladder.schedule(
        ["a"], pressure=0, generation=3, seed=1, limit=50, model_id="m", history=history,
    )
    accepted = {a.attempt_id: a.temperature != 700 for a in probes}
    history = ladder.record(
        probes, completed=accepted, diagnostic_accepted=accepted,
        history=history, validation_accepted=None, model_improved=False,
        novelty_converged=True, final_model_id="m",
    )
    retried = ladder.schedule(
        ["a"], pressure=0, generation=4, seed=1, limit=50, model_id="new", history=history,
    )
    assert any(a.temperature == 700 for a in retried)
    assert any(a.temperature == 900 for a in retried)
    assert all(a.temperature < 1100 for a in retried)
    # Keep evidence, block further expansion.
    assert any(
        r["temperature"] == 900 and r["maturity"] == "smoke_passed"
        for r in history["scenarios"].values()
    )


def test_legacy_later_production_failure_does_not_erase_completed_temperature():
    ladder = _ladder(path=(300,), production=(300,))
    history = None
    for generation in range(1, 5):
        attempts = ladder.schedule(
            ["a"], pressure=0, generation=generation, seed=1,
            limit=10, model_id="m", history=history,
        )
        history = _record(ladder, attempts, history=history, final_model_id="m")
    assert ladder.production_ready(["a"], pressure=0, model_id="m", history=history)
    record = next(iter(history["scenarios"].values()))
    record["evidence"].append({
        **record["evidence"][-1], "attempt_id": "legacy-extra-probe",
        "generation": 5, "accepted": False,
    })
    assert ladder.production_ready(["a"], pressure=0, model_id="new", history=history)
    assert not ladder.schedule(
        ["a"], pressure=0, generation=6, seed=1, limit=10,
        model_id="new", history=history,
    )

def test_legacy_deferred_replica_preserves_other_successes_on_same_model():
    ladder = _ladder(path=(300,), production=(300,), replicas={
        "smoke_passed": 1, "short_stable": 1, "long_stable": 1, "production_ready": 3,
    })
    kwargs = dict(pressure=0, seed=0, limit=10, model_id="m1")
    history = None
    for gen in range(1, 4):
        attempts = ladder.schedule(["a"], generation=gen, history=history, **kwargs)
        history = _record(ladder, attempts, history=history, final_model_id="m1")
    production = ladder.schedule(["a"], generation=4, history=history, **kwargs)
    assert len(production) == 3
    ok, pending, other = (a.attempt_id for a in production)
    history = ladder.record(
        production, history=history, completed={a.attempt_id: True for a in production},
        diagnostic_accepted={ok: True, pending: None, other: True},
        novelty_converged_by_attempt={a.attempt_id: False for a in production},
        validation_accepted=None, model_improved=False, novelty_converged=False, final_model_id="m1",
    )
    evidence = history["scenarios"][production[0].scenario_id]["evidence"]
    missing = next(item for item in evidence if item["attempt_id"] == pending)
    assert missing.pop("deferred_reason") == "insufficient_evidence"
    missing["accepted"] = False  # Pre-change history on disk.
    resumed = ladder.schedule(["a"], generation=5, history=history, **kwargs)
    assert [(a.target_level, a.needs_label) for a in resumed] == [("production_ready", True)]
    assert missing["accepted"] is False
    assert not ladder.production_ready(["a"], pressure=0, model_id="m1", history=history)
