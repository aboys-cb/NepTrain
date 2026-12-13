"""Route maturity ladder with progressive temperature unlocking and post-evidence certification.

Fixes:
1. Progressive temperature-path unlocking: T_k unlocks only after T_{k-1} passes
   at least ``smoke_passed`` (level_index >= 1).
2. Pathfinder vs production temperatures: bridge temperatures in ``temperature_path``
   that are NOT in ``production_temperatures`` stop after passing ``smoke_passed``
   instead of running to full production length.
3. Post-evidence certification: progression & ``production_ready`` certification
   are awarded in ``06_dataset`` AFTER selection/labeling/evaluation/coverage
   evidence arrives, and verify BOTH compatible coverage AND configured
   ``production_min_successful_replicas``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from NepTrain.config.schema import MATURITY_STAGES, ProjectConfig, RouteConfig
from NepTrain.runtime.content_addressing import canonical_sha256, file_sha256
from NepTrain.scientific.data import structure_id
from NepTrain.scientific.structures import read_structures


@dataclass(frozen=True)
class PlannedAttempt:
    attempt_id: str
    scenario_id: str
    route_id: str
    structure_name: str
    structure_index: int
    structure_hash: str
    temperature: float
    pressure_gpa: float
    stage_level: str
    steps: int
    replica: int
    seed: int
    template_path: str
    display_name: str
    is_production_temperature: bool = True
    route_fingerprint: str = ""
    scenario_structure_id: str = ""
    seed_metadata: dict[str, str] = field(default_factory=dict, hash=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioProgress:
    scenario_id: str
    route_id: str
    structure_hash: str
    temperature: float
    pressure_gpa: float
    is_production_temperature: bool = True
    level_index: int = 0
    consecutive_failures: int = 0
    last_failure_reason: str = ""
    certified_model_sha256: str | None = None
    diagnosis: dict[str, Any] = field(default_factory=dict)
    confident: bool = False
    certified_replicas: int = 0
    certified_steps: int = 0
    certified_route_fingerprint: str | None = None

    @property
    def is_done(self) -> bool:
        """True if this scenario has completed its required progression target."""
        if not self.is_production_temperature:
            return self.level_index >= 1  # Pathfinder temperature only unlocks the next T!
        return self.level_index >= len(MATURITY_STAGES) and bool(self.certified_model_sha256)

    @property
    def is_production_ready(self) -> bool:
        return self.is_done

    def current_stage_name(self) -> str:
        idx = min(self.level_index, len(MATURITY_STAGES) - 1)
        return MATURITY_STAGES[idx]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScenarioProgress":
        return cls(
            scenario_id=str(data["scenario_id"]),
            route_id=str(data["route_id"]),
            structure_hash=str(data["structure_hash"]),
            temperature=float(data["temperature"]),
            pressure_gpa=float(data.get("pressure_gpa", 0.0)),
            is_production_temperature=bool(data.get("is_production_temperature", True)),
            level_index=int(data.get("level_index", 0)),
            consecutive_failures=int(data.get("consecutive_failures", 0)),
            last_failure_reason=str(data.get("last_failure_reason", "")),
            certified_model_sha256=data.get("certified_model_sha256"),
            diagnosis=dict(data.get("diagnosis") or {}),
            confident=bool(data.get("confident", False)),
            certified_replicas=int(data.get("certified_replicas", 0)),
            certified_steps=int(data.get("certified_steps", 0)),
            certified_route_fingerprint=data.get("certified_route_fingerprint"),
        )


def route_fingerprint(route: RouteConfig, *, maturity: bool = False) -> str:
    tmpl = Path(route.template_path)
    tmpl_sha = file_sha256(tmpl) if tmpl.is_file() else route.template_path
    if maturity and tmpl.is_file():
        from NepTrain.core.sampling_route import _maturity_template
        import hashlib
        text = _maturity_template(tmpl.read_text())
        tmpl_sha = hashlib.sha256(text.encode()).hexdigest()
    return canonical_sha256(
        {
            "id": route.id,
            "template_sha256": tmpl_sha,
            "pressure_gpa": float(route.conditions.pressure_gpa),
            "production_steps": int(route.progression["steps"]["production_ready"]),
            "production_replicas": int(route.progression["replicas"]["production_ready"]),
        }
    )


def load_route_structures(route: RouteConfig) -> list[tuple[str, Any]]:
    seen = set()
    names = set()
    items: list[tuple[str, Any]] = []
    for raw in route.structures:
        path = Path(raw)
        frames = read_structures(path)
        for idx, frame in enumerate(frames):
            sid = structure_id(frame)
            if sid in seen:
                continue
            seen.add(sid)
            stem = path.stem if path.is_file() else f"{path.name}_{idx}"
            label = stem if len(frames) == 1 else f"{stem}_{idx}"
            # Different input directories may each contain a seeds.xyz.
            # A shared run directory would overwrite the first trajectory.
            while label in names:
                label = f"{label}_{sid[:12]}"
            names.add(label)
            items.append((label, frame))
    return items


def _scenario_id(route: RouteConfig, structure_hash: str, temperature: float) -> str:
    return f"{route.id}:{structure_hash}:T{temperature:g}:P{route.conditions.pressure_gpa:g}"


def _required_production_replicas(config: ProjectConfig, route: RouteConfig) -> int:
    base = int(route.progression["replicas"]["production_ready"])
    if (
        config.workflow.convergence is not None
        and config.workflow.convergence.production_min_successful_replicas is not None
    ):
        return int(config.workflow.convergence.production_min_successful_replicas)
    return base


def plan_generation_attempts(
    config: ProjectConfig,
    *,
    generation: int,
    history: Mapping[str, Mapping[str, Any]] | None = None,
    muted_scenarios: Sequence[str] = (),
    finalization: bool = False,
    released_scenarios: Sequence[str] = (),
) -> tuple[list[PlannedAttempt], dict[str, ScenarioProgress]]:
    """Schedule MD attempts with sequential temperature-path unlocking."""
    muted = set(muted_scenarios)
    progress: dict[str, ScenarioProgress] = {}
    if history:
        for sid, raw in history.items():
            progress[str(sid)] = ScenarioProgress.from_dict(raw)

    for sid in released_scenarios:
        if sid in progress:
            progress[sid].diagnosis = {}
            progress[sid].consecutive_failures = 0
            progress[sid].last_failure_reason = ""
    planned: list[PlannedAttempt] = []
    health_hash = canonical_sha256(vars(config.sampling.candidate_pool.health))
    counter = 0
    for route in config.sampling.routes:
        structs = load_route_structures(route)
        prod_temp_set = {float(t) for t in route.conditions.production_temperatures}
        cur_route_fp = route_fingerprint(route)
        maturity_fp = route_fingerprint(route, maturity=True)
        req_prod_steps = int(route.progression["steps"]["production_ready"])
        req_prod_reps = _required_production_replicas(config, route)
        for s_idx, (s_name, frame) in enumerate(structs):
            full_shash = structure_id(frame)
            shash = full_shash[:12]
            seed_metadata = {
                k: str(frame.info[k]) for k in ("phase", "magnetic_branch", "loading_branch")
                if frame.info.get(k)
            }
            if finalization:
                temps_to_check = route.conditions.production_temperatures
            else:
                temps_to_check = route.conditions.temperature_path

            prev_unlocked = True
            confident_streak = 0
            for temp in temps_to_check:
                t_float = float(temp)
                t_token = f"{t_float:g}"
                is_prod_t = t_float in prod_temp_set
                sid = _scenario_id(route, shash, t_float)
                rec = progress.get(sid)
                if rec is None:
                    rec = ScenarioProgress(
                        scenario_id=sid,
                        route_id=route.id,
                        structure_hash=shash,
                        temperature=t_float,
                        pressure_gpa=float(route.conditions.pressure_gpa),
                        is_production_temperature=is_prod_t,
                    )
                    progress[sid] = rec
                else:
                    rec.is_production_temperature = is_prod_t
                    # Invalidate stale production_ready certificate if route requirements
                    # (steps, replicas, or template/route fingerprint) were strengthened/changed!
                    if rec.certified_model_sha256:
                        steps_stale = rec.certified_steps < req_prod_steps
                        reps_stale = rec.certified_replicas < req_prod_reps
                        fp_stale = (
                            rec.certified_route_fingerprint is not None
                            and rec.certified_route_fingerprint not in (cur_route_fp, maturity_fp)
                        )
                        if steps_stale or reps_stale or fp_stale:
                            rec.certified_model_sha256 = None
                            rec.certified_route_fingerprint = None
                            rec.level_index = min(rec.level_index, len(MATURITY_STAGES) - 1)

                if sid in muted:
                    confident_streak = 0
                    prev_unlocked = True
                    continue

                if rec.diagnosis and (rec.diagnosis.get("route_fingerprint", maturity_fp) != maturity_fp or
                        (rec.diagnosis.get("baseline") or {}).get("health_hash", health_hash) != health_hash):
                    rec.diagnosis = {}
                    rec.consecutive_failures = 0
                if rec.diagnosis.get("status") == "paused_for_diagnosis" and not finalization:
                    prev_unlocked = False
                    confident_streak = 0
                    continue
                if finalization:
                    stage_level = "short_stable"
                    steps = int(route.progression["steps"]["short_stable"])
                    replicas = 1
                else:
                    if not prev_unlocked and rec.level_index == 0 and not rec.consecutive_failures:
                        continue
                    prev_unlocked = (prev_unlocked and not rec.consecutive_failures and
                                     (rec.level_index >= 1 or confident_streak >= 2))
                    confident_streak = confident_streak + 1 if rec.confident and rec.level_index >= 1 else 0
                    if rec.is_done:
                        continue
                    stage_level = rec.current_stage_name()
                    steps = int(route.progression["steps"][stage_level])
                    baseline = rec.diagnosis.get("baseline")
                    if baseline:
                        from NepTrain.core.scenario_diagnosis import crossing_step
                        margin = crossing_step(baseline["bad_step"], baseline.get("comparison_dump_interval", baseline["dump_interval"]))
                        steps = min(steps, max(margin, baseline["bad_step"] + route.progression["steps"]["smoke_passed"]))
                    replicas = (
                        max(req_prod_reps, int(route.progression["replicas"]["production_ready"]))
                        if stage_level == "production_ready"
                        else int(route.progression["replicas"][stage_level])
                    )

                for rep in range(1, replicas + 1):
                    counter += 1
                    seed = int(config.workflow.seed) + generation * 10000 + counter
                    display = f"{route.id}__{s_name}__T{t_token}__r{rep}"
                    planned.append(
                        PlannedAttempt(
                            attempt_id=f"g{generation:03d}-{counter:04d}",
                            scenario_id=sid,
                            route_id=route.id,
                            structure_name=s_name,
                            structure_index=s_idx,
                            structure_hash=shash,
                            temperature=t_float,
                            pressure_gpa=float(route.conditions.pressure_gpa),
                            stage_level=stage_level,
                            steps=steps,
                            replica=rep,
                            seed=seed,
                            template_path=route.template_path,
                            display_name=display,
                            is_production_temperature=is_prod_t,
                            route_fingerprint=cur_route_fp,
                            scenario_structure_id=full_shash,
                            seed_metadata=seed_metadata,
                        )
                    )
    if finalization and all_active_scenarios_production_ready(progress, config, muted_scenarios=muted_scenarios):
        planned = [a for a in planned if progress[a.scenario_id].is_done]
    return planned, progress


def update_scenario_progress(
    progress: Mapping[str, ScenarioProgress],
    attempt_results: Sequence[Mapping[str, Any]],
    *,
    active_model_sha256: str,
    config: ProjectConfig | None = None,
    attempt_coverage: Mapping[str, bool] | None = None,
    evidence_accepted: bool = True,
    max_consecutive_failures: int = 3,
) -> tuple[dict[str, ScenarioProgress], list[str]]:
    """Advance scenarios ONLY after MD completion + coverage/label evidence are verified.

    - Checks configured ``production_min_successful_replicas`` before awarding
      ``production_ready`` certification.
    - When ``attempt_coverage`` is provided (from ``TrajectoryCoverage`` after
      crediting newly acquired DFT labels), only completed, covered replicas
      can contribute to ``production_ready`` certification.
    - Instant MD crashes (even 0-frame ``MdError``) increment ``consecutive_failures``.
    """
    updated = {k: ScenarioProgress.from_dict(v.to_dict()) for k, v in progress.items()}
    routes_by_id = (
        {r.id: r for r in config.sampling.routes} if config is not None else {}
    )
    by_scenario: dict[str, list[Mapping[str, Any]]] = {}
    for row in attempt_results:
        by_scenario.setdefault(str(row["scenario_id"]), []).append(row)

    diagnosis_needed: list[str] = []
    for sid, rows in by_scenario.items():
        rec = updated.get(sid)
        if rec is None:
            continue
        completed_rows = [r for r in rows if bool(r.get("completed"))]
        all_ok = bool(rows) and len(completed_rows) == len(rows)
        route = routes_by_id.get(rec.route_id)
        min_reps = _required_production_replicas(config, route) if config and route else 1
        if rec.current_stage_name() == "production_ready" and route:
            # A missing witness blocks certification, not MD completion.
            replicas = {r.get("replica", r["attempt_id"]) for r in completed_rows}
            all_ok = len(replicas) >= min_reps
            eligible = [r for r in completed_rows if attempt_coverage is None or
                        attempt_coverage.get(str(r["attempt_id"]), False)]
            completed_rows = list({r.get("replica", r["attempt_id"]): r for r in eligible}.values())
        if not all_ok:
            rec.consecutive_failures += 1
            reasons = [str(r.get("failure_reason") or "md_failed") for r in rows if not r.get("completed")]
            rec.last_failure_reason = reasons[0] if reasons else "md_failed"
            measured = any((r.get("diagnostic") or {}).get("bad_step") is not None
                           and (r.get("diagnostic") or {}).get("timestep_ps")
                           and (r.get("diagnostic") or {}).get("dump_interval") for r in rows)
            if not measured and rec.consecutive_failures >= max_consecutive_failures:
                diagnosis_needed.append(sid)
            continue

        rec.consecutive_failures = 0
        rec.last_failure_reason = ""
        if rec.is_done:
            continue
        if route and any(int(r.get("steps", r.get("requested_steps", route.progression["steps"][rec.current_stage_name()])))
                         < route.progression["steps"][rec.current_stage_name()] for r in completed_rows):
            continue

        stage_name = rec.current_stage_name()
        if stage_name == "production_ready":
            route = routes_by_id.get(rec.route_id)
            min_reps = (
                _required_production_replicas(config, route)
                if (config is not None and route is not None)
                else 1
            )
            enough_replicas = len(completed_rows) >= min_reps
            is_dft = False
            if config is not None:
                from NepTrain.backends.registry import registry

                is_dft = registry.labeling(config.labeling.backend).kind == "dft"
            coverage_ok = evidence_accepted
            if is_dft:
                # DFT scenarios MUST have explicit per-attempt coverage evidence to certify.
                coverage_ok = coverage_ok and (attempt_coverage is not None) and all(
                    bool(attempt_coverage.get(str(r["attempt_id"]), False))
                    for r in completed_rows
                )
            elif attempt_coverage is not None:
                coverage_ok = coverage_ok and all(
                    bool(attempt_coverage.get(str(r["attempt_id"]), False))
                    for r in completed_rows
                )
            if enough_replicas and coverage_ok:
                rec.level_index = len(MATURITY_STAGES)
                rec.certified_model_sha256 = active_model_sha256
                rec.certified_replicas = len(completed_rows)
                rec.certified_steps = int(
                    completed_rows[0].get("requested_steps")
                    or completed_rows[0].get("steps")
                    or 0
                )
                if route is not None:
                    rec.certified_route_fingerprint = route_fingerprint(route, maturity=True)
        else:
            # Intermediate stages advance only when evidence is not rejected.
            if evidence_accepted:
                rec.level_index += 1

    return updated, sorted(diagnosis_needed)


def all_active_scenarios_production_ready(
    progress: Mapping[str, ScenarioProgress],
    config: ProjectConfig,
    *,
    muted_scenarios: Sequence[str] = (),
) -> bool:
    # History also contains retired seeds. Locked temperatures of current seeds
    # still require certification even if they have no attempts this generation.
    muted = set(muted_scenarios)
    threshold = (config.workflow.convergence.production_min_coverage
                 if config.workflow.convergence else 1.0) or 1.0
    evaluated = False
    for route in config.sampling.routes:
        starts = [structure_id(f)[:12] for _, f in load_route_structures(route)]
        for temperature in route.conditions.production_temperatures:
            required = {_scenario_id(route, h, temperature) for h in starts} - muted
            if not required:
                continue
            evaluated = True
            ready = sum(sid in progress and progress[sid].is_production_temperature
                        and progress[sid].is_done for sid in required)
            if ready < threshold * len(required):
                return False
    return evaluated
