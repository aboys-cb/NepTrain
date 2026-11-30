"""Deterministic temperature-path and duration-frontier scheduling."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from .scenario_diagnosis import crossing_step


MATURITY_LEVELS = (
    "untested",
    "smoke_passed",
    "short_stable",
    "long_stable",
    "production_ready",
)
_TARGET_LEVELS = MATURITY_LEVELS[1:]


class ScenarioMaturityError(ValueError):
    """Raised when scenario policy or history is inconsistent."""


@dataclass(frozen=True)
class ScenarioAttempt:
    attempt_id: str
    scenario_id: str
    route_id: str
    route_fingerprint: str
    template_sha256: str
    structure_id: str
    structure_hash: str
    temperature: float
    pressure: float
    previous_level: str
    target_level: str
    steps: int
    replica: int
    generation: int
    model_id: str
    seed: int
    needs_label: bool = False


def _scenario_id(
    route_id: str,
    route_fingerprint: str,
    structure_id: str,
    temperature: float,
    pressure: float,
) -> str:
    payload = json.dumps(
        {
            "route_id": route_id,
            "route_fingerprint": route_fingerprint,
            "structure_id": structure_id,
            "temperature": float(temperature),
            "pressure": float(pressure),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _attempt_id(
    scenario_id: str,
    generation: int,
    target_level: str,
    replica: int,
    model_id: str,
    *,
    steps: int | None = None,
) -> str:
    payload = json.dumps(
        {
            "scenario_id": scenario_id,
            "generation": int(generation),
            "target_level": target_level,
            "replica": int(replica),
            "model_id": model_id,
            **({"steps": steps} if steps is not None else {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def _replica_seed(attempt_id: str) -> int:
    return (
        int(hashlib.sha256(attempt_id.encode()).hexdigest()[:12], 16)
        % 900_000_000
    ) + 1


def _compact_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in metrics.items()
        if isinstance(value, (bool, int, float, str)) or value is None
    }


class ScenarioLadder:
    """Own the sparse temperature/duration trust frontier.

    Every temperature starts with smoke. Strong, local DFT evidence permits
    one duration shortcut and one extra adjacent temperature probe. A completed
    production level retires that temperature from later acquisition rounds.
    """

    def __init__(
        self,
        steps: Mapping[str, int],
        *,
        temperature_path: Sequence[float],
        production_temperatures: Sequence[float] | None = None,
        replicas: Mapping[str, int] | None = None,
    ):
        observed = set(steps)
        expected = set(_TARGET_LEVELS)
        if observed != expected:
            raise ScenarioMaturityError(
                "maturity levels must define smoke_passed, short_stable, "
                "long_stable, and production_ready"
            )
        ordered_steps = tuple(int(steps[name]) for name in _TARGET_LEVELS)
        if any(value < 1 for value in ordered_steps):
            raise ScenarioMaturityError("maturity steps must be positive")
        if any(
            later <= earlier
            for earlier, later in zip(ordered_steps, ordered_steps[1:])
        ):
            raise ScenarioMaturityError("maturity steps must increase at every level")

        path = tuple(float(value) for value in temperature_path)
        if not path or len(set(path)) != len(path) or not all(np.isfinite(path)):
            raise ScenarioMaturityError(
                "temperature_path must contain unique finite temperatures"
            )
        if len(path) > 2:
            differences = np.diff(path)
            if not (np.all(differences > 0) or np.all(differences < 0)):
                raise ScenarioMaturityError(
                    "temperature_path must be strictly increasing or decreasing"
                )
        elif len(path) == 2 and path[0] == path[1]:
            raise ScenarioMaturityError("temperature_path temperatures must be unique")

        production = (
            path
            if production_temperatures is None
            else tuple(float(value) for value in production_temperatures)
        )
        if not production or len(set(production)) != len(production):
            raise ScenarioMaturityError(
                "production_temperatures must contain unique temperatures"
            )
        unknown_production = [value for value in production if value not in path]
        if unknown_production:
            raise ScenarioMaturityError(
                "production_temperatures must be a subset of temperature_path"
            )

        configured_replicas = {
            "smoke_passed": 1,
            "short_stable": 1,
            "long_stable": 2,
            "production_ready": 3,
            **dict(replicas or {}),
        }
        if set(configured_replicas) != expected or any(
            int(configured_replicas[name]) < 1 for name in _TARGET_LEVELS
        ):
            raise ScenarioMaturityError(
                "replicas must define positive counts for every maturity level"
            )

        self.steps = {
            name: value for name, value in zip(_TARGET_LEVELS, ordered_steps)
        }
        self.temperature_path = path
        self.production_temperatures = tuple(
            value for value in path if value in set(production)
        )
        self.replicas = {
            name: int(configured_replicas[name]) for name in _TARGET_LEVELS
        }

    @classmethod
    def from_sampling(cls, sampling: Mapping[str, Any]) -> ScenarioLadder:
        """Build the explicit trust frontier from sampling settings."""

        if not isinstance(sampling, Mapping):
            raise ScenarioMaturityError("sampling must be a mapping")
        conditions = sampling.get("conditions", {})
        progression = sampling.get("progression", {})
        if not isinstance(conditions, Mapping):
            raise ScenarioMaturityError("sampling.conditions must be a mapping")
        if not isinstance(progression, Mapping):
            raise ScenarioMaturityError("sampling.progression must be a mapping")
        steps = progression.get("steps", {})
        if not isinstance(steps, Mapping):
            raise ScenarioMaturityError(
                "sampling.progression.steps must be a mapping"
            )
        expected = set(_TARGET_LEVELS)
        unknown = sorted(set(steps) - expected)
        missing = sorted(expected - set(steps))
        if unknown or missing:
            details = []
            if unknown:
                details.append("unknown: " + ", ".join(unknown))
            if missing:
                details.append("missing: " + ", ".join(missing))
            raise ScenarioMaturityError(
                "invalid sampling.progression.steps (" + "; ".join(details) + ")"
            )
        return cls(
            {name: int(value) for name, value in steps.items()},
            temperature_path=conditions.get("temperature_path", ()),
            production_temperatures=conditions.get("production_temperatures"),
            replicas=progression.get("replicas"),
        )

    def empty_history(self) -> dict[str, Any]:
        return {
            "version": 2,
            "levels": dict(self.steps),
            "replicas": dict(self.replicas),
            "temperature_path": list(self.temperature_path),
            "production_temperatures": list(self.production_temperatures),
            "scenarios": {},
            "counts_by_maturity": {},
            "no_progress_rounds": 0,
        }

    def _validated_history(
        self, history: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        if history is None:
            return self.empty_history()
        copied = json.loads(json.dumps(history))
        expected_policy = self.empty_history()
        if copied.get("version") != 2:
            raise ScenarioMaturityError(
                "unsupported scenario maturity history version"
            )
        for key in (
            "levels",
            "replicas",
            "temperature_path",
            "production_temperatures",
        ):
            if copied.get(key) != expected_policy[key]:
                raise ScenarioMaturityError(
                    "scenario progression changed after workflow start"
                )
        scenarios = copied.get("scenarios")
        if not isinstance(scenarios, dict):
            raise ScenarioMaturityError("scenario maturity history is malformed")
        for scenario_id, record in scenarios.items():
            if record.get("scenario_id") != scenario_id:
                raise ScenarioMaturityError("scenario maturity id is inconsistent")
            if record.get("maturity") not in MATURITY_LEVELS:
                raise ScenarioMaturityError("scenario maturity level is invalid")
            if not isinstance(record.setdefault("evidence", []), list):
                raise ScenarioMaturityError("scenario evidence must be a list")
        self._reconcile_maturity(copied)
        return copied

    def rebind_output_history(
        self, history: Mapping[str, Any], *, route_id: str,
        old_fingerprint: str, old_template_sha256: str,
        new_fingerprint: str, new_template_sha256: str,
    ) -> dict[str, Any]:
        """Copy proven-equivalent history into the new execution namespace.

        The caller must first verify the route's maturity fingerprint. Original
        attempt IDs and source hashes stay attached to every inherited record.
        """
        state = self._validated_history(history)
        rebound = {}
        for old_id, record in state["scenarios"].items():
            if (
                record["route_id"] != route_id
                or record["route_fingerprint"] != old_fingerprint
                or record["template_sha256"] != old_template_sha256
                or old_id != _scenario_id(
                    route_id, old_fingerprint, record["structure_id"],
                    record["temperature"], record["pressure"],
                )
            ):
                raise ScenarioMaturityError("inherited scenario identity changed")
            for evidence in record["evidence"]:
                evidence.setdefault("scenario_id", old_id)
                evidence.setdefault("route_fingerprint", old_fingerprint)
                evidence.setdefault("template_sha256", old_template_sha256)
            new_id = _scenario_id(
                route_id, new_fingerprint, record["structure_id"],
                record["temperature"], record["pressure"],
            )
            record.update(
                scenario_id=new_id, route_fingerprint=new_fingerprint,
                template_sha256=new_template_sha256,
            )
            rebound[new_id] = record
        state["scenarios"] = rebound
        return state

    def _reconcile_maturity(self, state: dict[str, Any]) -> None:
        """Recognise trusted MD evidence written by older workflow versions.

        Descriptor coverage determines which structures need labels; it does
        not invalidate a healthy trajectory.  Older histories coupled those
        decisions and can therefore contain trusted evidence while leaving a
        scenario at a lower maturity.  Reconcile that derived state on read so
        interrupted workflows resume from their actual duration frontier.
        """

        for record in state["scenarios"].values():
            for item in record["evidence"]:
                if (
                    item.get("accepted") is False
                    and item.get("md_completed") is True
                    and "diagnostic_accepted" in item
                    and item["diagnostic_accepted"] is None
                    and item.get("novelty_converged") is False
                ):
                    item.update(accepted=None, deferred_reason="insufficient_evidence")
            levels = (
                _TARGET_LEVELS
                if float(record["temperature"])
                in self.production_temperatures
                else ("smoke_passed",)
            )
            for target in levels:
                if target == "production_ready":
                    verified_model_id = None
                    models = dict.fromkeys(
                        str(item["model_id"])
                        for item in record.get("evidence", [])
                        if item.get("target_level") == target and item.get("model_id")
                    )
                    for model_id in models:
                        if self._best_accepted_replicas(record, target, model_id) >= self.replicas[target]:
                            verified_model_id = model_id
                    accepted = verified_model_id is not None
                else:
                    accepted = self._accepted_replicas(
                        record,
                        target,
                        model_id="",
                    ) >= self.replicas[target]
                if not accepted:
                    continue
                if (
                    MATURITY_LEVELS.index(target)
                    > MATURITY_LEVELS.index(str(record["maturity"]))
                ):
                    record["maturity"] = target
                    if target == "production_ready":
                        record["verified_model_id"] = verified_model_id
                        record["canary_model_id"] = verified_model_id
        counts = Counter(
            record["maturity"] for record in state["scenarios"].values()
        )
        state["counts_by_maturity"] = {
            level: counts[level] for level in MATURITY_LEVELS if counts[level]
        }

    def _record(
        self,
        scenarios: Mapping[str, Any],
        route_id: str,
        route_fingerprint: str,
        structure_id: str,
        temperature: float,
        pressure: float,
    ) -> Mapping[str, Any]:
        return scenarios.get(
            _scenario_id(
                route_id,
                route_fingerprint,
                structure_id,
                temperature,
                pressure,
            ),
            {"maturity": "untested", "evidence": []},
        )

    def _temperature_unlocked(
        self,
        scenarios: Mapping[str, Any],
        route_id: str,
        route_fingerprint: str,
        structure_id: str,
        temperature_index: int,
        pressure: float,
    ) -> bool:
        if temperature_index == 0:
            return True
        preceding = [
            self._record(
                scenarios,
                route_id,
                route_fingerprint,
                structure_id,
                temperature,
                pressure,
            )
            for temperature in self.temperature_path[:temperature_index]
        ]
        for index, record in enumerate(preceding):
            if record.get("diagnosis", {}).get("status") == "paused_for_diagnosis":
                return False
            if record["maturity"] == "production_ready":
                continue
            if self._latest_failures(record):
                return False
            if record["maturity"] != "untested":
                continue
            # At most one untested temperature may lie between the trusted
            # frontier and a new smoke probe. Never bridge a failed probe.
            return bool(
                index == temperature_index - 1
                and index >= 2
                and all(self._confident(item) for item in preceding[index - 2 : index])
            )
        return True

    def _target(
        self, record: Mapping[str, Any], temperature: float
    ) -> str | None:
        current = str(record["maturity"])
        if current == "untested":
            return "smoke_passed"
        if temperature not in self.production_temperatures:
            return None
        if current == "production_ready":
            return None
        if current == "smoke_passed" and self._confident(record):
            return "long_stable"
        return MATURITY_LEVELS[MATURITY_LEVELS.index(current) + 1]

    @staticmethod
    def _latest_failures(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        decided = [
            item for item in record.get("evidence", []) if item.get("accepted") is not None
        ]
        latest = max((int(item["generation"]) for item in decided), default=-1)
        return [
            item for item in decided
            if int(item["generation"]) == latest and item["accepted"] is False
        ]

    def _retry(
        self, failures: Sequence[Mapping[str, Any]], baseline: Mapping[str, Any] | None = None,
    ) -> tuple[str, int]:
        smoke = self.steps["smoke_passed"]
        # Leave one smoke interval beyond the latest fault, bounded by the original run.
        steps = smoke
        for item in failures:
            duration = int(item["steps"])
            failure_step = int(item.get("failure_step", duration))
            desired = max(failure_step + smoke, crossing_step(failure_step, item.get("dump_interval", 0)))
            steps = max(steps, min(duration, desired))
        if baseline:
            required = crossing_step(baseline["bad_step"], baseline.get("comparison_dump_interval", baseline["dump_interval"]))
            steps = max(steps, min(baseline["original_target"], required))
        target = next(level for level in reversed(_TARGET_LEVELS) if self.steps[level] <= steps)
        return target, steps

    @staticmethod
    def _confident(record: Mapping[str, Any]) -> bool:
        evidence = record.get("evidence", [])
        if not evidence:
            return False
        latest = max(int(item["generation"]) for item in evidence)
        batch = [item for item in evidence if int(item["generation"]) == latest]
        return bool(
            all(item.get("accepted") is True for item in batch)
            and any(item.get("progression_confident") is True for item in batch)
        )

    def _accepted_replicas(
        self, record: Mapping[str, Any], target: str, model_id: str
    ) -> int:
        relevant = [
            item
            for item in record.get("evidence", [])
            if item.get("target_level") == target
            and (
                target != "production_ready" or item.get("model_id") == model_id
            )
        ]
        # A later failure invalidates older successes, but successes within
        # the same batch still count toward an explicit replica tolerance.
        last_failure = max(
            (
                int(item["generation"])
                for item in relevant
                if item.get("accepted") is False
            ),
            default=-1,
        )
        return sum(
            item.get("accepted") is True and int(item["generation"]) >= last_failure
            for item in relevant
        )

    @staticmethod
    def _best_accepted_replicas(
        record: Mapping[str, Any], target: str, model_id: str
    ) -> int:
        """Retain a completed validation even if a later probe failed."""

        relevant = [
            item for item in record.get("evidence", [])
            if item.get("target_level") == target
            and item.get("model_id") == model_id
        ]
        generations = sorted({int(item["generation"]) for item in relevant})
        successes = best = 0
        for generation in generations:
            batch = [
                item for item in relevant
                if int(item["generation"]) == generation
            ]
            if any(item.get("accepted") is False for item in batch):
                successes = 0
            successes += sum(item.get("accepted") is True for item in batch)
            best = max(best, successes)
        return best

    def full_duration_md_replicas(self, record, model_id):
        """Healthy independent runs on this model, regardless of label funding."""
        return len({e["seed"] for e in record.get("evidence", ())
                    if e.get("model_id") == model_id and e.get("md_completed") is True
                    and e.get("steps", 0) >= self.steps["production_ready"] and "seed" in e})

    def production_proof(self, record):
        """Best uninterrupted production replica count from a single model."""
        models = {e["model_id"] for e in record.get("evidence", ())
                  if e.get("target_level") == "production_ready" and e.get("model_id")}
        best = max(((self._best_accepted_replicas(record, "production_ready", m),
                     m == record.get("verified_model_id"), m) for m in models), default=(0, False, None))
        return best[2], best[0]

    def schedule(
        self,
        structure_ids: Sequence[str],
        *,
        route_id: str = "default",
        route_fingerprint: str = "default",
        template_sha256: str = "default",
        pressure: float,
        generation: int,
        seed: int,
        limit: int,
        model_id: str,
        final_check: bool = False,
        history: Mapping[str, Any] | None = None,
    ) -> tuple[ScenarioAttempt, ...]:
        """Return deterministic recovery-first attempts on the unlocked frontier."""

        if generation < 1 or limit < 1:
            raise ScenarioMaturityError(
                "generation and scenario limit must be positive"
            )
        if (
            not model_id
            or not route_id
            or not route_fingerprint
            or not template_sha256
        ):
            raise ScenarioMaturityError(
                "scenario scheduling requires route identity and model_id"
            )
        structures = sorted(set(str(value) for value in structure_ids))
        if not structures or any(not value for value in structures):
            raise ScenarioMaturityError(
                "scenario scheduling requires non-empty structure ids"
            )
        if not np.isfinite(float(pressure)):
            raise ScenarioMaturityError("scenario pressure must be finite")

        state = self._validated_history(history)
        scenarios = state["scenarios"]
        tie_order = np.random.default_rng(seed).permutation(
            len(structures) * len(self.temperature_path)
        )
        tie_rank = {
            int(candidate): rank for rank, candidate in enumerate(tie_order)
        }
        candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for structure_index, structure in enumerate(structures):
            for temperature_index, temperature in enumerate(self.temperature_path):
                identifier = _scenario_id(
                    route_id,
                    route_fingerprint,
                    structure,
                    temperature,
                    pressure,
                )
                record = self._record(
                    scenarios,
                    route_id,
                    route_fingerprint,
                    structure,
                    temperature,
                    pressure,
                )
                if final_check:
                    if temperature in self.production_temperatures:
                        target = "short_stable"
                        candidates.append(((temperature_index, structure_index), {
                            "scenario_id": identifier, "structure_id": structure,
                            "temperature": temperature, "previous_level": record["maturity"],
                            "target_level": target, "replica": 1, "steps": self.steps[target],
                            "needs_label": False,
                        }))
                    continue
                if record.get("diagnosis", {}).get("status") == "paused_for_diagnosis":
                    continue
                if not record["evidence"] and not self._temperature_unlocked(
                    scenarios,
                    route_id,
                    route_fingerprint,
                    structure,
                    temperature_index,
                    pressure,
                ):
                    continue
                target = self._target(record, temperature)
                if target is None:
                    continue
                failures = self._latest_failures(record)
                steps = self.steps[target]
                baseline = record.get("diagnosis", {}).get("baseline")
                if failures or baseline:
                    target, steps = self._retry(failures, baseline)
                    needed = 1
                else:
                    needed = self.replicas[target] - self._accepted_replicas(
                        record, target, model_id
                    )
                if needed <= 0:
                    continue
                evidence_count = sum(
                    item.get("target_level") == target
                    for item in record.get("evidence", [])
                )
                retry_priority = 0 if failures else 1
                base_tie = tie_rank[
                    structure_index * len(self.temperature_path)
                    + temperature_index
                ]
                last_generation = max((item["generation"] for item in record["evidence"]), default=0)
                needs_label = any(
                    item["generation"] == last_generation and item.get("accepted") is None
                    for item in record["evidence"]
                )
                for offset in range(needed):
                    replica = evidence_count + offset + 1
                    candidates.append(
                        (
                            (
                                retry_priority,
                                MATURITY_LEVELS.index(target),
                                offset,
                                temperature_index,
                                base_tie,
                                identifier,
                            ),
                            {
                                "scenario_id": identifier,
                                "structure_id": structure,
                                "temperature": temperature,
                                "previous_level": str(record["maturity"]),
                                "target_level": target,
                                "replica": replica,
                                "steps": steps,
                                "needs_label": needs_label,
                            },
                        )
                    )

        attempts = []
        for _, value in sorted(candidates, key=lambda item: item[0])[:limit]:
            attempt_id = _attempt_id(
                value["scenario_id"],
                generation,
                value["target_level"],
                value["replica"],
                model_id,
                steps=value["steps"] if value["steps"] != self.steps[value["target_level"]] else None,
            )
            attempts.append(
                ScenarioAttempt(
                    attempt_id=attempt_id,
                    scenario_id=value["scenario_id"],
                    route_id=route_id,
                    route_fingerprint=route_fingerprint,
                    template_sha256=template_sha256,
                    structure_id=value["structure_id"],
                    structure_hash=value["structure_id"],
                    temperature=float(value["temperature"]),
                    pressure=float(pressure),
                    previous_level=value["previous_level"],
                    target_level=value["target_level"],
                    steps=value["steps"],
                    replica=int(value["replica"]),
                    generation=generation,
                    model_id=model_id,
                    seed=_replica_seed(attempt_id),
                    needs_label=value["needs_label"],
                )
            )
        return tuple(attempts)

    def record(
        self,
        attempts: Sequence[ScenarioAttempt | Mapping[str, Any]],
        *,
        completed: Mapping[str, bool],
        diagnostic_accepted: Mapping[str, bool | None],
        history: Mapping[str, Any] | None = None,
        diagnostic: Mapping[str, Any] | None = None,
        validation: Mapping[str, Any] | None = None,
        evidence_validation: Mapping[str, Any] | None = None,
        validation_accepted: bool | None,
        model_improved: bool,
        novelty_converged: bool,
        final_model_id: str,
        novelty_converged_by_attempt: Mapping[str, bool] | None = None,
        missing_labels: Collection[str] = (),
        coverage_by_attempt: Mapping[str, Mapping[str, Any]] | None = None,
        failure_steps: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Append attempt evidence and promote only trusted completed replicas."""

        state = self._validated_history(history)
        scenarios = state["scenarios"]
        normalized = [
            raw if isinstance(raw, ScenarioAttempt) else ScenarioAttempt(**raw)
            for raw in attempts
        ]
        attempt_ids = {attempt.attempt_id for attempt in normalized}
        for name, values in (
            ("completion", completed),
            ("diagnostic", diagnostic_accepted),
        ):
            valid_values = (
                (bool,)
                if name == "completion"
                else (bool, type(None))
            )
            if set(values) != attempt_ids or not all(
                isinstance(value, valid_values) for value in values.values()
            ):
                raise ScenarioMaturityError(
                    f"scenario {name} results must match every planned attempt"
                )
        if novelty_converged_by_attempt is not None and (
            set(novelty_converged_by_attempt) != attempt_ids
            or not all(
                isinstance(value, bool)
                for value in novelty_converged_by_attempt.values()
            )
        ):
            raise ScenarioMaturityError(
                "scenario novelty results must match every planned attempt"
            )

        starting_maturity = {
            attempt.scenario_id: scenarios.get(
                attempt.scenario_id, {}
            ).get("maturity", "untested")
            for attempt in normalized
        }
        attempt_diagnostics = (
            diagnostic.get("attempt_metrics", {})
            if isinstance(diagnostic, Mapping)
            else {}
        )
        for attempt in normalized:
            if starting_maturity[attempt.scenario_id] != attempt.previous_level:
                raise ScenarioMaturityError(
                    "scenario attempt was planned from stale history"
                )
            if attempt.steps != self.steps[attempt.target_level]:
                prior = scenarios.get(attempt.scenario_id, {})
                failures = self._latest_failures(prior)
                baseline = prior.get("diagnosis", {}).get("baseline")
                if (attempt.target_level, attempt.steps) != self._retry(failures, baseline):
                    raise ScenarioMaturityError("scenario retry steps do not match its history")
            record = scenarios.setdefault(
                attempt.scenario_id,
                {
                    "scenario_id": attempt.scenario_id,
                    "route_id": attempt.route_id,
                    "route_fingerprint": attempt.route_fingerprint,
                    "template_sha256": attempt.template_sha256,
                    "structure_id": attempt.structure_id,
                    "structure_hash": attempt.structure_hash,
                    "temperature": attempt.temperature,
                    "pressure": attempt.pressure,
                    "maturity": "untested",
                    "evidence": [],
                },
            )
            if (
                record["route_id"] != attempt.route_id
                or record["route_fingerprint"] != attempt.route_fingerprint
                or record["template_sha256"] != attempt.template_sha256
                or record["structure_id"] != attempt.structure_id
                or record["structure_hash"] != attempt.structure_hash
                or float(record["temperature"]) != attempt.temperature
                or float(record["pressure"]) != attempt.pressure
            ):
                raise ScenarioMaturityError("scenario identity metadata changed")
            has_no_new_sample = (
                True
                if novelty_converged_by_attempt is None
                else novelty_converged_by_attempt[attempt.attempt_id]
            )
            diagnostic_passed = diagnostic_accepted[attempt.attempt_id]
            deferred_reason = None
            if not completed[attempt.attempt_id]:
                trusted = False
            elif coverage_by_attempt is not None and diagnostic_passed is False:
                trusted = False
            elif attempt.attempt_id in missing_labels and not (coverage_by_attempt is not None and has_no_new_sample):
                trusted = None
                deferred_reason = "missing_labels"
            elif coverage_by_attempt is not None and attempt.target_level == "smoke_passed" and diagnostic_passed is True:
                # A direct DFT check can qualify a smoke run while its coverage gap stays open.
                trusted = True
            elif not has_no_new_sample and (coverage_by_attempt is not None or diagnostic_passed is None):
                trusted = None
                deferred_reason = "insufficient_evidence"
            else:
                trusted = diagnostic_passed is not False
            record["evidence"].append(
                {
                    "attempt_id": attempt.attempt_id,
                    "scenario_id": attempt.scenario_id,
                    "route_fingerprint": attempt.route_fingerprint,
                    "template_sha256": attempt.template_sha256,
                    "generation": attempt.generation,
                    "model_id": attempt.model_id,
                    "replica": attempt.replica,
                    "previous_level": attempt.previous_level,
                    "target_level": attempt.target_level,
                    "steps": attempt.steps,
                    "accepted": trusted,
                    **({"deferred_reason": deferred_reason} if deferred_reason else {}),
                    **({"failure_step": failure_steps[attempt.attempt_id]}
                       if failure_steps and attempt.attempt_id in failure_steps else {}),
                    "seed": attempt.seed,
                    "md_completed": completed[attempt.attempt_id],
                    **({"label_coverage": dict(coverage_by_attempt.get(attempt.attempt_id, {"covered": False,
                                                                                           "reason": "unknown"}))}
                       if coverage_by_attempt is not None else {}),
                    "diagnostic_accepted": diagnostic_passed,
                    "progression_confident": bool(
                        trusted
                        and diagnostic is not None
                        and diagnostic.get("attempt_progression_confident", {}).get(
                            attempt.attempt_id
                        ) is True
                    ),
                    "novelty_converged": has_no_new_sample,
                    "diagnostic": _compact_metrics(
                        attempt_diagnostics.get(attempt.attempt_id, {})
                    ),
                    "validation": _compact_metrics(
                        evidence_validation
                        if evidence_validation is not None
                        else (validation or {})
                    ),
                }
            )

        promoted_count = 0
        for scenario_id in {attempt.scenario_id for attempt in normalized}:
            record = scenarios[scenario_id]
            targets = {
                attempt.target_level
                for attempt in normalized
                if attempt.scenario_id == scenario_id
            }
            if len(targets) != 1:
                raise ScenarioMaturityError(
                    "one scenario cannot target multiple maturity levels at once"
                )
            target = targets.pop()
            model_id = next(
                attempt.model_id
                for attempt in normalized
                if attempt.scenario_id == scenario_id
            )
            accepted = self._accepted_replicas(record, target, model_id)
            batch_passed = any(
                item["accepted"] is True and item["attempt_id"] in attempt_ids
                for item in record["evidence"]
            )
            if not batch_passed or accepted < self.replicas[target]:
                continue
            if target != "production_ready":
                canary_changed = record.get("canary_model_id") != model_id
                record["canary_model_id"] = model_id
                if (
                    MATURITY_LEVELS.index(target)
                    > MATURITY_LEVELS.index(record["maturity"])
                ):
                    record["maturity"] = target
                    promoted_count += 1
                elif canary_changed and model_id == final_model_id:
                    promoted_count += 1
            else:
                changed = (
                    record["maturity"] != "production_ready"
                    or record.get("verified_model_id") != model_id
                )
                record["maturity"] = "production_ready"
                record["canary_model_id"] = model_id
                record["verified_model_id"] = model_id
                promoted_count += int(changed and model_id == final_model_id)

        counts = Counter(record["maturity"] for record in scenarios.values())
        state["counts_by_maturity"] = {
            level: counts[level] for level in MATURITY_LEVELS if counts[level]
        }
        state["last_generation"] = max(
            (attempt.generation for attempt in normalized),
            default=state.get("last_generation", 0),
        )
        state["validation_accepted"] = validation_accepted
        state["last_model_id"] = final_model_id
        state["last_promoted_count"] = promoted_count
        progress_made = bool(promoted_count or model_improved)
        state["no_progress_rounds"] = (
            0
            if progress_made
            or not novelty_converged
            else int(state.get("no_progress_rounds", 0)) + 1
        )
        return state

    def production_status(
        self,
        structure_ids: Sequence[str],
        *,
        route_id: str = "default",
        route_fingerprint: str = "default",
        pressure: float,
        model_id: str,
        history: Mapping[str, Any],
        min_coverage: float = 1.0,
        min_successful_replicas: int | None = None,
    ) -> dict[str, Any]:
        """Summarise historical production evidence for one route.

        Coverage is required both across the route as a whole and within every
        production temperature.  This permits a small number of isolated
        failures without allowing an entire difficult temperature to vanish
        behind a good aggregate fraction. A later model does not erase a
        temperature that already completed its configured long run.
        """

        if (
            not np.isfinite(float(min_coverage))
            or not 0.0 < float(min_coverage) <= 1.0
        ):
            raise ScenarioMaturityError(
                "production minimum coverage must be greater than 0 and at most 1"
            )
        required_successes = (
            self.replicas["production_ready"]
            if min_successful_replicas is None
            else min_successful_replicas
        )
        if (
            isinstance(required_successes, bool)
            or not isinstance(required_successes, int)
            or not 1
            <= required_successes
            <= self.replicas["production_ready"]
        ):
            raise ScenarioMaturityError(
                "production minimum successful replicas must be a positive "
                "integer no greater than the production replica count"
            )

        state = self._validated_history(history)
        scenarios = state["scenarios"]
        structures = sorted(set(str(value) for value in structure_ids))
        by_temperature: dict[str, dict[str, Any]] = {}
        verified_total = 0
        current_md_total = 0
        for temperature in self.production_temperatures:
            verified = 0
            for structure in structures:
                record = self._record(
                    scenarios,
                    route_id,
                    route_fingerprint,
                    structure,
                    temperature,
                    pressure,
                )
                current_md_total += int(self.full_duration_md_replicas(record, model_id) >= required_successes)
                _, successes = self.production_proof(record)
                verified += int(successes >= required_successes)
            total = len(structures)
            fraction = float(verified / total) if total else 0.0
            verified_total += int(verified)
            by_temperature[f"{temperature:g}"] = {
                "verified": int(verified),
                "total": total,
                "coverage": fraction,
            }
        total = len(structures) * len(self.production_temperatures)
        coverage = float(verified_total / total) if total else 0.0
        paused = [sid for sid, r in scenarios.items()
                  if r.get("diagnosis", {}).get("status") == "paused_for_diagnosis"]
        ready = bool(
            not paused and total
            and coverage >= float(min_coverage)
            and all(
                item["coverage"] >= float(min_coverage)
                for item in by_temperature.values()
            )
        )
        return {
            "ready": ready,
            "paused_scenarios": paused,
            "minimum_coverage": float(min_coverage),
            "minimum_successful_replicas": required_successes,
            "verified": verified_total,
            "current_model_sha256": model_id,
            "current_full_duration_md_verified": current_md_total,
            "total": total,
            "coverage": coverage,
            "by_temperature": by_temperature,
        }

    def production_ready(
        self,
        structure_ids: Sequence[str],
        *,
        route_id: str = "default",
        route_fingerprint: str = "default",
        pressure: float,
        model_id: str,
        history: Mapping[str, Any],
        min_coverage: float = 1.0,
        min_successful_replicas: int | None = None,
    ) -> bool:
        """Return whether historical production coverage meets policy."""

        return bool(
            self.production_status(
                structure_ids,
                route_id=route_id,
                route_fingerprint=route_fingerprint,
                pressure=pressure,
                model_id=model_id,
                history=history,
                min_coverage=min_coverage,
                min_successful_replicas=min_successful_replicas,
            )["ready"]
        )

    @staticmethod
    def serialize(attempts: Sequence[ScenarioAttempt]) -> list[dict[str, Any]]:
        return [asdict(attempt) for attempt in attempts]


__all__ = [
    "MATURITY_LEVELS",
    "ScenarioAttempt",
    "ScenarioLadder",
    "ScenarioMaturityError",
]
