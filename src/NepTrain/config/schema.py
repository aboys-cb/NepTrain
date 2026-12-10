"""Strict, typed project configuration schema with ergonomic defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from NepTrain import NepTrainError


CURRENT_SCHEMA_VERSION = 9
SUPPORTED_SCHEMA_VERSIONS = frozenset({8, 9})
DEFAULT_MAX_CONCURRENT = None
DEFAULT_PROCESS_LABEL_CONCURRENCY = 20
DEFAULT_STRUCTURES_PER_LABEL_JOB = 1
DEFAULT_STRUCTURES_PER_MODEL_JOB = 64

MATURITY_STAGES: tuple[str, ...] = (
    "smoke_passed",
    "short_stable",
    "long_stable",
    "production_ready",
)
DEFAULT_PROGRESSION: dict[str, dict[str, int]] = {
    "steps": {
        "smoke_passed": 10000,
        "short_stable": 40000,
        "long_stable": 160000,
        "production_ready": 640000,
    },
    "replicas": {
        "smoke_passed": 1,
        "short_stable": 1,
        "long_stable": 2,
        "production_ready": 3,
    },
}

RMSE_FIELDS = frozenset({"energy_rmse", "force_rmse", "virial_rmse", "mforce_rmse"})
R2_FIELDS = frozenset({"energy_r2", "force_r2", "virial_r2", "mforce_r2"})
TRAINING_BACKENDS = frozenset({"gpumd", "torchnep", "toy"})
MD_BACKENDS = frozenset({"gpumd", "lammps", "toy"})
LABELING_BACKENDS = frozenset({"vasp", "abacus", "mace", "deepmd", "tace", "model", "toy"})
TEACHER_BACKENDS = frozenset({"mace", "deepmd", "tace"})
INFERENCE_BACKENDS = frozenset({"auto", "cpu", "gpu", "cuda", "torch", "nep3"})
TORCH_BACKENDS = frozenset({"bmm", "loop", "auto"})
PRECISIONS = frozenset({"float32", "float64"})
KPOINT_MODES = frozenset({"auto", "gamma", "explicit", "kspacing"})
DESCRIPTOR_REDUCTIONS = frozenset({"global_mean", "mean", "elementwise_mean_std"})
ACTIVATION_GUARD_MODES = frozenset({"balanced", "strict", "off"})
EXECUTORS = frozenset({"process", "slurm"})
STAGE_TARGET_KEYS = ("training", "sampling", "labeling", "analysis")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class ConfigError(ValueError, NepTrainError):
    """Raised when a project configuration is incomplete, invalid, or inconsistent."""


# ---------------------------------------------------------------------------
# Strict primitive validators (never silently coerce bool/NaN/Inf/string)
# ---------------------------------------------------------------------------


def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: set[str] | frozenset[str], context: str
) -> None:
    unknown = sorted(set(mapping.keys()) - set(allowed))
    if unknown:
        raise ConfigError(f"{context}: unknown field(s): {', '.join(unknown)}")


def _as_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{context} must be a mapping")
    return value


def _req_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{context} must be a boolean (true/false), got {value!r}")
    return bool(value)


def _req_int(value: Any, context: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{context} must be an integer, got {value!r}")
    iv = int(value)
    if minimum is not None and iv < minimum:
        raise ConfigError(f"{context} must be >= {minimum}, got {iv}")
    return iv


def _req_float(
    value: Any,
    context: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{context} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{context} must be finite, got {value!r}")
    if strictly_positive and number <= 0.0:
        raise ConfigError(f"{context} must be > 0, got {number}")
    if minimum is not None and number < minimum:
        raise ConfigError(f"{context} must be >= {minimum}, got {number}")
    return number


def _req_str(value: Any, context: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{context} must be a string, got {value!r}")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{context} must not be empty")
    return value


def _opt_str(value: Any, context: str) -> str | None:
    if value is None:
        return None
    return _req_str(value, context)


def _req_enum(value: Any, allowed: frozenset[str], context: str) -> str:
    text = _req_str(value, context)
    if text not in allowed:
        opts = ", ".join(sorted(allowed))
        raise ConfigError(f"{context} must be one of {{{opts}}}, got {text!r}")
    return text


def validated_poll_interval(value: Any) -> float:
    """Validate polling interval uniformly across config and CLI."""
    number = _req_float(value, "poll_interval", minimum=0.2)
    return number


def normalized_progression(value: Mapping[str, Any] | None) -> dict[str, dict[str, int]]:
    """Merge partial progression overrides onto DEFAULT_PROGRESSION cleanly.

    If a user overrides only ``production_ready`` (e.g. ``50000``), omitted earlier
    stages automatically cap down to stay monotonic instead of failing against the
    160000 default; explicitly out-of-order user values still raise ConfigError.
    """
    source = _as_mapping(value, "progression")
    _reject_unknown_keys(source, {"steps", "replicas"}, "progression")
    raw_steps = _as_mapping(source.get("steps"), "progression.steps")
    raw_replicas = _as_mapping(source.get("replicas"), "progression.replicas")
    _reject_unknown_keys(raw_steps, set(MATURITY_STAGES), "progression.steps")
    _reject_unknown_keys(raw_replicas, set(MATURITY_STAGES), "progression.replicas")

    explicit_steps: dict[str, int] = {
        stage: _req_int(raw_steps[stage], f"progression.steps.{stage}", minimum=1)
        for stage in MATURITY_STAGES
        if stage in raw_steps
    }
    # Validate user-specified stages are mutually non-decreasing.
    prev_explicit = 0
    for stage in MATURITY_STAGES:
        if stage in explicit_steps:
            if explicit_steps[stage] < prev_explicit:
                raise ConfigError(
                    f"progression.steps.{stage} ({explicit_steps[stage]}) must be >= previous stage ({prev_explicit})"
                )
            prev_explicit = explicit_steps[stage]

    # Fill omitted stages from defaults, clamping smoothly between neighboring explicit bounds.
    steps: dict[str, int] = {}
    for idx, stage in enumerate(MATURITY_STAGES):
        if stage in explicit_steps:
            steps[stage] = explicit_steps[stage]
            continue
        val = DEFAULT_PROGRESSION["steps"][stage]
        # Respect upper bound of any later explicit stage
        later = [explicit_steps[s] for s in MATURITY_STAGES[idx + 1 :] if s in explicit_steps]
        if later:
            val = min(val, min(later))
        # Respect lower bound of previous resolved stage
        if idx > 0:
            val = max(val, steps[MATURITY_STAGES[idx - 1]])
        steps[stage] = max(1, val)

    replicas: dict[str, int] = {
        stage: (
            _req_int(raw_replicas[stage], f"progression.replicas.{stage}", minimum=1)
            if stage in raw_replicas
            else DEFAULT_PROGRESSION["replicas"][stage]
        )
        for stage in MATURITY_STAGES
    }
    return {"steps": steps, "replicas": replicas}


# ---------------------------------------------------------------------------
# Typed configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingConfig:
    backend: str = "torchnep"
    initial_path: str = "./train.xyz"
    config_path: str = "./nep.in"
    test_path: str | None = None
    response_path: str | None = None
    supplement_path: str | None = None
    device: str = "cuda"
    torch_backend: str = "bmm"
    precision: str = "float32"
    use_compile: bool = False
    restart: bool = False
    seed: int | None = None
    restart_steps: int | None = None
    finetune_lr: float | None = None
    finetune_lr_scale: float | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "TrainingConfig":
        data = _as_mapping(raw, "training")
        _reject_unknown_keys(
            data,
            {
                "backend",
                "initial_path",
                "config_path",
                "test_path",
                "response_path",
                "supplement_path",
                "device",
                "torch_backend",
                "precision",
                "use_compile",
                "restart",
                "seed",
                "restart_steps",
                "finetune_lr",
                "finetune_lr_scale",
            },
            "training",
        )
        backend = _req_enum(data.get("backend", "torchnep"), TRAINING_BACKENDS, "training.backend")
        device = _req_str(data.get("device", "cuda"), "training.device")
        if device not in {"cuda", "cpu", "mps", "auto"} and not device.startswith("cuda:"):
            raise ConfigError(f"training.device is invalid: {device!r}")
        finetune_lr = (
            _req_float(data["finetune_lr"], "training.finetune_lr", strictly_positive=True)
            if data.get("finetune_lr") is not None
            else None
        )
        finetune_lr_scale = (
            _req_float(
                data["finetune_lr_scale"], "training.finetune_lr_scale", strictly_positive=True
            )
            if data.get("finetune_lr_scale") is not None
            else None
        )
        if finetune_lr is not None and finetune_lr_scale is not None:
            raise ConfigError("training.finetune_lr and training.finetune_lr_scale are mutually exclusive")
        restart_steps = (
            _req_int(data["restart_steps"], "training.restart_steps", minimum=1)
            if data.get("restart_steps") is not None
            else None
        )
        return cls(
            backend=backend,
            seed=_req_int(data["seed"], "training.seed", minimum=0) if data.get("seed") is not None else None,
            initial_path=_req_str(data.get("initial_path", "./train.xyz"), "training.initial_path"),
            config_path=_req_str(data.get("config_path", "./nep.in"), "training.config_path"),
            test_path=_opt_str(data.get("test_path"), "training.test_path"),
            response_path=_opt_str(data.get("response_path"), "training.response_path"),
            supplement_path=_opt_str(data.get("supplement_path"), "training.supplement_path"),
            device=device,
            torch_backend=_req_enum(
                data.get("torch_backend", "bmm"), TORCH_BACKENDS, "training.torch_backend"
            ),
            precision=_req_enum(
                data.get("precision", "float32"), PRECISIONS, "training.precision"
            ),
            use_compile=_req_bool(data.get("use_compile", False), "training.use_compile"),
            restart=_req_bool(data.get("restart", False), "training.restart"),
            restart_steps=restart_steps,
            finetune_lr=finetune_lr,
            finetune_lr_scale=finetune_lr_scale,
        )


@dataclass(frozen=True)
class MdConfig:
    backend: str = "lammps"
    inference_backend: str = "auto"
    spin: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "MdConfig":
        data = _as_mapping(raw, "md")
        _reject_unknown_keys(data, {"backend", "inference_backend", "spin"}, "md")
        return cls(
            backend=_req_enum(data.get("backend", "lammps"), MD_BACKENDS, "md.backend"),
            inference_backend=_req_enum(
                data.get("inference_backend", "auto"),
                INFERENCE_BACKENDS,
                "md.inference_backend",
            ),
            spin=_req_bool(data.get("spin", False), "md.spin"),
        )


@dataclass(frozen=True)
class HealthPolicyConfig:
    max_force: float | None = 50.0
    min_distance_ratio: float | None = 0.65
    min_volume_ratio: float | None = 0.5
    max_volume_ratio: float | None = 2.0
    max_mforce: float | None = 100.0
    max_spin_magnitude: float | None = 20.0
    spin_magnitude_by_element: dict[str, dict[str, float | None]] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "HealthPolicyConfig":
        from NepTrain.backends.md.policy import TrajectoryHealthError, TrajectoryHealthPolicy

        data = dict(_as_mapping(raw, "sampling.candidate_pool.health"))
        merged: dict[str, Any] = {
            "max_force": 50.0,
            "min_distance_ratio": 0.65,
            "min_volume_ratio": 0.5,
            "max_volume_ratio": 2.0,
            "max_mforce": 100.0,
            "max_spin_magnitude": 20.0,
            "spin_magnitude_by_element": {},
        }
        merged.update(data)
        try:
            policy = TrajectoryHealthPolicy.from_mapping(merged)
        except TrajectoryHealthError as error:
            raise ConfigError(f"sampling.candidate_pool.health: {error}") from error
        return cls(
            max_force=policy.max_force,
            min_distance_ratio=policy.min_distance_ratio,
            min_volume_ratio=policy.min_volume_ratio,
            max_volume_ratio=policy.max_volume_ratio,
            max_mforce=policy.max_mforce,
            max_spin_magnitude=policy.max_spin_magnitude,
            spin_magnitude_by_element={
                elem: dict(bounds) for elem, bounds in policy.spin_magnitude_by_element.items()
            },
        )


@dataclass(frozen=True)
class CandidatePoolConfig:
    pre_failure_frames: int = 8
    bad_tail_frames: int = 2
    health: HealthPolicyConfig = field(default_factory=HealthPolicyConfig)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "CandidatePoolConfig":
        data = _as_mapping(raw, "sampling.candidate_pool")
        _reject_unknown_keys(
            data, {"pre_failure_frames", "bad_tail_frames", "health"}, "sampling.candidate_pool"
        )
        return cls(
            pre_failure_frames=_req_int(
                data.get("pre_failure_frames", 8),
                "sampling.candidate_pool.pre_failure_frames",
                minimum=0,
            ),
            bad_tail_frames=_req_int(
                data.get("bad_tail_frames", 2),
                "sampling.candidate_pool.bad_tail_frames",
                minimum=0,
            ),
            health=HealthPolicyConfig.from_mapping(data.get("health")),
        )


@dataclass(frozen=True)
class SelectionConfig:
    max_selected: int = 32
    max_extra_selected: int = 0
    novelty: float | str = "auto"
    descriptor_reduction: str = "global_mean"
    element_count_quotas: dict[str, int] = field(default_factory=dict)

    inference_backend: str | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "SelectionConfig":
        data = _as_mapping(raw, "sampling.selection")
        _reject_unknown_keys(
            data,
            {
                "max_selected",
                "inference_backend",
                "max_extra_selected",
                "novelty",
                "descriptor_reduction",
                "element_count_quotas",
            },
            "sampling.selection",
        )
        raw_novelty = data.get("novelty", "auto")
        if raw_novelty == "auto":
            novelty: float | str = "auto"
        else:
            novelty = _req_float(raw_novelty, "sampling.selection.novelty", minimum=0.0)
        quotas: dict[str, int] = {}
        raw_quotas = data.get("element_count_quotas")
        if raw_quotas is not None:
            qmap = _as_mapping(raw_quotas, "sampling.selection.element_count_quotas")
            for k, v in qmap.items():
                quotas[str(k)] = _req_int(
                    v, f"sampling.selection.element_count_quotas.{k}", minimum=0
                )
        return cls(
            max_selected=_req_int(
                data.get("max_selected", 32), "sampling.selection.max_selected", minimum=1
            ),
            max_extra_selected=_req_int(
                data.get("max_extra_selected", 0),
                "sampling.selection.max_extra_selected",
                minimum=0,
            ),
            novelty=novelty,
            descriptor_reduction=(
                "global_mean"
                if _req_enum(
                    data.get("descriptor_reduction", "global_mean"),
                    DESCRIPTOR_REDUCTIONS,
                    "sampling.selection.descriptor_reduction",
                )
                == "mean"
                else str(data.get("descriptor_reduction", "global_mean"))
            ),
            element_count_quotas=quotas,
            inference_backend=(
                _req_enum(data["inference_backend"], {"auto", "cpu", "cuda", "gpu"}, "sampling.selection.inference_backend")
                if data.get("inference_backend") is not None else None
            ),
        )


@dataclass(frozen=True)
class RouteConditionsConfig:
    temperature_path: tuple[float, ...]
    production_temperatures: tuple[float, ...]
    pressure_gpa: float = 0.0

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        route_id: str,
        *,
        schema_version: int = CURRENT_SCHEMA_VERSION,
        md_backend: str = "lammps",
    ) -> "RouteConditionsConfig":
        data = _as_mapping(raw, f"sampling.routes[{route_id}].conditions")
        _reject_unknown_keys(
            data,
            {"temperature_path", "production_temperatures", "pressure", "pressure_gpa"},
            f"sampling.routes[{route_id}].conditions",
        )
        raw_temps = data.get("temperature_path")
        if not isinstance(raw_temps, list) or not raw_temps:
            raise ConfigError(
                f"sampling.routes[{route_id}].conditions.temperature_path must be a non-empty list"
            )
        temps = tuple(
            _req_float(
                t,
                f"sampling.routes[{route_id}].conditions.temperature_path[{i}]",
                strictly_positive=True,
            )
            for i, t in enumerate(raw_temps)
        )
        if len(set(temps)) != len(temps) or (len(temps) > 1 and
                not (all(a < b for a, b in zip(temps, temps[1:])) or
                     all(a > b for a, b in zip(temps, temps[1:])))):
            raise ConfigError(f"sampling.routes[{route_id}].temperature_path must be strictly monotonic")
        raw_prod = data.get("production_temperatures")
        if raw_prod is None:
            prod_temps = temps
        else:
            if not isinstance(raw_prod, list) or not raw_prod:
                raise ConfigError(
                    f"sampling.routes[{route_id}].conditions.production_temperatures must be a non-empty list"
                )
            prod_temps = tuple(
                _req_float(
                    t,
                    f"sampling.routes[{route_id}].conditions.production_temperatures[{i}]",
                    strictly_positive=True,
                )
                for i, t in enumerate(raw_prod)
            )
            missing_prod = [
                t
                for t in prod_temps
                if not any(math.isclose(t, pt, rel_tol=1e-9, abs_tol=1e-9) for pt in temps)
            ]
            if missing_prod:
                raise ConfigError(
                    f"sampling.routes[{route_id}].conditions.production_temperatures "
                    f"contains temperature(s) not present in temperature_path: {missing_prod}"
                )
        if "pressure_gpa" in data and "pressure" in data:
            raise ConfigError(
                f"sampling.routes[{route_id}].conditions: specify pressure_gpa or pressure, not both"
            )
        if "pressure_gpa" in data:
            pressure_gpa = _req_float(
                data["pressure_gpa"], f"sampling.routes[{route_id}].conditions.pressure_gpa"
            )
        elif "pressure" in data:
            raw_p = _req_float(
                data["pressure"], f"sampling.routes[{route_id}].conditions.pressure"
            )
            # Schema v8 LAMMPS configs specify `pressure` in bar (units metal);
            # normalize cleanly into canonical GPa so 1 bar never becomes 10,000 bar!
            if schema_version == 8 and md_backend == "lammps":
                pressure_gpa = raw_p / 10000.0
            else:
                pressure_gpa = raw_p
        else:
            pressure_gpa = 0.0
        return cls(
            temperature_path=temps,
            production_temperatures=prod_temps,
            pressure_gpa=pressure_gpa,
        )


@dataclass(frozen=True)
class RouteConfig:
    id: str
    structures: tuple[str, ...]
    template_path: str
    conditions: RouteConditionsConfig
    progression: dict[str, dict[str, int]]

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        index: int,
        *,
        schema_version: int = CURRENT_SCHEMA_VERSION,
        md_backend: str = "lammps",
    ) -> "RouteConfig":
        data = _as_mapping(raw, f"sampling.routes[{index}]")
        _reject_unknown_keys(
            data, {"id", "structures", "template_path", "conditions", "progression"}, f"sampling.routes[{index}]"
        )
        route_id = _req_str(data.get("id", ""), f"sampling.routes[{index}].id").strip()
        if not _ID_RE.match(route_id):
            raise ConfigError(
                f"sampling.routes[{index}].id {route_id!r} must match [A-Za-z0-9][A-Za-z0-9_.-]*"
            )
        raw_structs = data.get("structures")
        if not isinstance(raw_structs, list) or not raw_structs:
            raise ConfigError(f"sampling.routes[{route_id}].structures must be a non-empty list")
        structures = tuple(
            _req_str(s, f"sampling.routes[{route_id}].structures[{i}]")
            for i, s in enumerate(raw_structs)
        )
        template_path = _req_str(
            data.get("template_path"), f"sampling.routes[{route_id}].template_path"
        )
        conditions = RouteConditionsConfig.from_mapping(
            data.get("conditions") or {},
            route_id,
            schema_version=schema_version,
            md_backend=md_backend,
        )
        progression = normalized_progression(data.get("progression"))
        if schema_version == 8:
            steps = list(progression["steps"].values())
            if any(b <= a for a, b in zip(steps, steps[1:])):
                raise ConfigError(f"route {route_id}: schema 8 progression steps must strictly increase")
        return cls(
            id=route_id,
            structures=structures,
            template_path=template_path,
            conditions=conditions,
            progression=progression,
        )


@dataclass(frozen=True)
class SamplingConfig:
    routes: tuple[RouteConfig, ...]
    candidate_pool: CandidatePoolConfig = field(default_factory=CandidatePoolConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    excluded_compositions: tuple[str, ...] = ()

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        schema_version: int = CURRENT_SCHEMA_VERSION,
        md_backend: str = "lammps",
    ) -> "SamplingConfig":
        data = _as_mapping(raw, "sampling")
        _reject_unknown_keys(
            data,
            {"routes", "candidate_pool", "excluded_compositions", "selection"},
            "sampling",
        )
        raw_routes = data.get("routes")
        if not isinstance(raw_routes, list) or not raw_routes:
            raise ConfigError("sampling.routes must be a non-empty list")
        routes = tuple(
            RouteConfig.from_mapping(
                item, i, schema_version=schema_version, md_backend=md_backend
            )
            for i, item in enumerate(raw_routes)
        )
        ids = [r.id for r in routes]
        if len(set(ids)) != len(ids):
            raise ConfigError("sampling.routes ids must be unique")
        raw_excl = data.get("excluded_compositions") or []
        if not isinstance(raw_excl, list):
            raise ConfigError("sampling.excluded_compositions must be a list")
        excluded = tuple(_req_str(x, "sampling.excluded_compositions") for x in raw_excl)
        return cls(
            routes=routes,
            candidate_pool=CandidatePoolConfig.from_mapping(data.get("candidate_pool")),
            selection=SelectionConfig.from_mapping(data.get("selection")),
            excluded_compositions=excluded,
        )


@dataclass(frozen=True)
class LabelingConfig:
    backend: str = "vasp"
    input_path: str | None = None
    resource_path: str | None = None
    resources: dict[str, str | dict[str, str]] | None = None
    potcar_manifest_path: str | None = None
    resource_manifest_path: str | None = None
    kpoint_mode: str = "auto"
    kpoints: tuple[int, int, int] | None = None
    kspacing: float | None = None
    gamma_centered: bool = True
    constrained_elements: tuple[str, ...] = ()
    hubbard: dict[str, dict[str, float]] | None = None
    structures_per_job: int = DEFAULT_STRUCTURES_PER_LABEL_JOB
    max_concurrent: int | None = DEFAULT_MAX_CONCURRENT
    model_path: str | None = None
    model_name: str | None = None
    runner: str | None = None
    device: str = "auto"
    precision: str = "float32"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "LabelingConfig":
        data = _as_mapping(raw, "labeling")
        _reject_unknown_keys(
            data,
            {
                "backend",
                "input_path",
                "resource_path",
                "resources",
                "potcar_manifest_path",
                "resource_manifest_path",
                "kpoint_mode",
                "kpoints",
                "kspacing",
                "gamma_centered",
                "constrained_elements",
                "hubbard",
                "structures_per_job",
                "max_concurrent",
                "model_path",
                "model_name",
                "runner",
                "device",
                "precision",
            },
            "labeling",
        )
        backend = _req_enum(data.get("backend", "vasp"), LABELING_BACKENDS, "labeling.backend")
        resources = dict(_as_mapping(data.get("resources"), "labeling.resources"))
        for element, choice in resources.items():
            valid = isinstance(choice, str) and bool(choice.strip()) if backend == "vasp" else (
                backend == "abacus" and isinstance(choice, Mapping) and bool(choice)
                and set(choice) <= {"pseudopotential", "orbital"}
                and all(isinstance(v, str) and v.strip() for v in choice.values())
            )
            if not re.fullmatch(r"[A-Z][a-z]?", str(element)) or not valid:
                raise ConfigError(f"invalid labeling.resources.{element} selection for {backend}")
        default_spj = (
            DEFAULT_STRUCTURES_PER_MODEL_JOB
            if backend in TEACHER_BACKENDS or backend == "model"
            else DEFAULT_STRUCTURES_PER_LABEL_JOB
        )
        kpoint_mode = _req_enum(
            data.get("kpoint_mode", "auto"), KPOINT_MODES, "labeling.kpoint_mode"
        )
        kpoints: tuple[int, int, int] | None = None
        if data.get("kpoints") is not None:
            raw_kp = data["kpoints"]
            if not isinstance(raw_kp, list) or len(raw_kp) != 3:
                raise ConfigError("labeling.kpoints must be a list of 3 positive integers")
            kpoints = (
                _req_int(raw_kp[0], "labeling.kpoints[0]", minimum=1),
                _req_int(raw_kp[1], "labeling.kpoints[1]", minimum=1),
                _req_int(raw_kp[2], "labeling.kpoints[2]", minimum=1),
            )
        kspacing = (
            _req_float(data["kspacing"], "labeling.kspacing", strictly_positive=True)
            if data.get("kspacing") is not None
            else None
        )
        raw_constrained = data.get("constrained_elements") or []
        if not isinstance(raw_constrained, list):
            raise ConfigError("labeling.constrained_elements must be a list")
        constrained = tuple(_req_str(e, "labeling.constrained_elements") for e in raw_constrained)
        hubbard = None
        if data.get("hubbard") is not None:
            from NepTrain.backends.labeling.vasp.hubbard import validate_hubbard

            try:
                hubbard = validate_hubbard(data["hubbard"])
            except ValueError as error:
                raise ConfigError(str(error)) from error
        runner = _opt_str(data.get("runner"), "labeling.runner")
        if backend in TEACHER_BACKENDS and runner is None:
            runner = f"neptrain model-worker {backend}"
        return cls(
            backend=backend,
            input_path=_opt_str(data.get("input_path"), "labeling.input_path"),
            resource_path=_opt_str(data.get("resource_path"), "labeling.resource_path"),
            resources=resources or None,
            potcar_manifest_path=_opt_str(
                data.get("potcar_manifest_path"), "labeling.potcar_manifest_path"
            ),
            resource_manifest_path=_opt_str(
                data.get("resource_manifest_path"), "labeling.resource_manifest_path"
            ),
            kpoint_mode=kpoint_mode,
            kpoints=kpoints,
            kspacing=kspacing,
            gamma_centered=_req_bool(data.get("gamma_centered", True), "labeling.gamma_centered"),
            constrained_elements=constrained,
            hubbard=hubbard,
            structures_per_job=_req_int(
                data.get("structures_per_job", default_spj),
                "labeling.structures_per_job",
                minimum=1,
            ),
            max_concurrent=_req_int(
                data["max_concurrent"], "labeling.max_concurrent", minimum=1
            ) if data.get("max_concurrent") is not None else None,
            model_path=_opt_str(data.get("model_path"), "labeling.model_path"),
            model_name=_opt_str(data.get("model_name"), "labeling.model_name"),
            runner=runner,
            device=_req_str(data.get("device", "auto"), "labeling.device"),
            precision=_req_enum(
                data.get("precision", "float32"), PRECISIONS, "labeling.precision"
            ),
        )


@dataclass(frozen=True)
class EvaluationConfig:
    validation_path: str | None = None
    inference_backend: str = "auto"
    max_rmse: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "EvaluationConfig":
        data = _as_mapping(raw, "evaluation")
        _reject_unknown_keys(
            data, {"validation_path", "inference_backend", "max_rmse"}, "evaluation"
        )
        max_rmse: dict[str, float] = {}
        if data.get("max_rmse") is not None:
            rmap = _as_mapping(data["max_rmse"], "evaluation.max_rmse")
            _reject_unknown_keys(rmap, RMSE_FIELDS, "evaluation.max_rmse")
            for k, v in rmap.items():
                max_rmse[str(k)] = _req_float(
                    v, f"evaluation.max_rmse.{k}", strictly_positive=True
                )
        return cls(
            validation_path=_opt_str(data.get("validation_path"), "evaluation.validation_path"),
            inference_backend=_req_enum(
                data.get("inference_backend", "auto"),
                INFERENCE_BACKENDS,
                "evaluation.inference_backend",
            ),
            max_rmse=max_rmse,
        )


@dataclass(frozen=True)
class ActivationGuardConfig:
    """Two-tier activation protection replacing brittle single-frame vetoes."""

    mode: str = "balanced"  # balanced | strict | off
    aggregate_max_ratio: float = 1.25
    scenario_max_ratio: float = 1.50
    max_regressed_fraction: float = 0.05
    min_regressed_scenarios: int = 3
    min_frames_per_scenario: int = 3
    max_consecutive_rollbacks: int = 2

    @classmethod
    def from_raw(cls, raw: Any) -> "ActivationGuardConfig":
        if raw is None:
            return cls()
        if isinstance(raw, str):
            return cls(mode=_req_enum(raw, ACTIVATION_GUARD_MODES, "workflow.activation_guard"))
        data = _as_mapping(raw, "workflow.activation_guard")
        _reject_unknown_keys(
            data,
            {
                "mode",
                "aggregate_max_ratio",
                "scenario_max_ratio",
                "max_regressed_fraction",
                "min_regressed_scenarios",
                "min_frames_per_scenario",
                "max_consecutive_rollbacks",
            },
            "workflow.activation_guard",
        )
        return cls(
            mode=_req_enum(
                data.get("mode", "balanced"),
                ACTIVATION_GUARD_MODES,
                "workflow.activation_guard.mode",
            ),
            aggregate_max_ratio=_req_float(
                data.get("aggregate_max_ratio", 1.25),
                "workflow.activation_guard.aggregate_max_ratio",
                minimum=1.0,
            ),
            scenario_max_ratio=_req_float(
                data.get("scenario_max_ratio", 1.50),
                "workflow.activation_guard.scenario_max_ratio",
                minimum=1.0,
            ),
            max_regressed_fraction=_req_float(
                data.get("max_regressed_fraction", 0.05),
                "workflow.activation_guard.max_regressed_fraction",
                minimum=0.0,
            ),
            min_regressed_scenarios=_req_int(
                data.get("min_regressed_scenarios", 3),
                "workflow.activation_guard.min_regressed_scenarios",
                minimum=1,
            ),
            min_frames_per_scenario=_req_int(
                data.get("min_frames_per_scenario", 3),
                "workflow.activation_guard.min_frames_per_scenario",
                minimum=1,
            ),
            max_consecutive_rollbacks=_req_int(
                data.get("max_consecutive_rollbacks", 2),
                "workflow.activation_guard.max_consecutive_rollbacks",
                minimum=1,
            ),
        )


@dataclass(frozen=True)
class ConvergenceConfig:
    acquisition_max_rmse: dict[str, float] = field(default_factory=dict)
    acquisition_min_r2: dict[str, float] = field(default_factory=dict)
    group_min_force_r2: float | None = None
    max_outlier_fraction: float | None = None
    min_selected: int = 1
    consecutive_generations: int = 1
    production_min_coverage: float = 1.0
    production_min_successful_replicas: int | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "ConvergenceConfig | None":
        if raw is None:
            return None
        data = _as_mapping(raw, "workflow.convergence")
        if not data:
            return None
        _reject_unknown_keys(
            data,
            {
                "acquisition_max_rmse",
                "acquisition_min_r2",
                "group_min_force_r2",
                "max_outlier_fraction",
                "min_selected",
                "consecutive_generations",
                "production_min_coverage",
                "production_min_successful_replicas",
            },
            "workflow.convergence",
        )
        max_rmse: dict[str, float] = {}
        if data.get("acquisition_max_rmse") is not None:
            rmap = _as_mapping(data["acquisition_max_rmse"], "workflow.convergence.acquisition_max_rmse")
            _reject_unknown_keys(rmap, RMSE_FIELDS, "workflow.convergence.acquisition_max_rmse")
            for k, v in rmap.items():
                max_rmse[str(k)] = _req_float(
                    v, f"workflow.convergence.acquisition_max_rmse.{k}", strictly_positive=True
                )
        min_r2: dict[str, float] = {}
        if data.get("acquisition_min_r2") is not None:
            r2map = _as_mapping(data["acquisition_min_r2"], "workflow.convergence.acquisition_min_r2")
            _reject_unknown_keys(r2map, R2_FIELDS, "workflow.convergence.acquisition_min_r2")
            for k, v in r2map.items():
                val = _req_float(v, f"workflow.convergence.acquisition_min_r2.{k}")
                if val > 1.0:
                    raise ConfigError(f"workflow.convergence.acquisition_min_r2.{k} must be <= 1.0")
                min_r2[str(k)] = val
        if not max_rmse and not min_r2:
            raise ConfigError(
                "workflow.convergence requires at least one acquisition_max_rmse or acquisition_min_r2 threshold"
            )
        group_r2 = (
            _req_float(data["group_min_force_r2"], "workflow.convergence.group_min_force_r2")
            if data.get("group_min_force_r2") is not None
            else None
        )
        max_outlier = (
            _req_float(
                data["max_outlier_fraction"],
                "workflow.convergence.max_outlier_fraction",
                minimum=0.0,
            )
            if data.get("max_outlier_fraction") is not None
            else None
        )
        prod_cov = _req_float(
            data.get("production_min_coverage", 1.0),
            "workflow.convergence.production_min_coverage",
            minimum=0.0,
        )
        prod_rep = (
            _req_int(
                data["production_min_successful_replicas"],
                "workflow.convergence.production_min_successful_replicas",
                minimum=1,
            )
            if data.get("production_min_successful_replicas") is not None
            else None
        )
        return cls(
            acquisition_max_rmse=max_rmse,
            acquisition_min_r2=min_r2,
            group_min_force_r2=group_r2,
            max_outlier_fraction=max_outlier,
            min_selected=_req_int(
                data.get("min_selected", 1), "workflow.convergence.min_selected", minimum=1
            ),
            consecutive_generations=_req_int(
                data.get("consecutive_generations", 1),
                "workflow.convergence.consecutive_generations",
                minimum=1,
            ),
            production_min_coverage=prod_cov,
            production_min_successful_replicas=prod_rep,
        )


@dataclass(frozen=True)
class WorkflowConfig:
    id: str = "workflow"
    max_model_generations: int = 12
    seed: int = 20260721
    convergence: ConvergenceConfig | None = None
    activation_guard: ActivationGuardConfig = field(default_factory=ActivationGuardConfig)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "WorkflowConfig":
        data = _as_mapping(raw, "workflow")
        _reject_unknown_keys(
            data,
            {"id", "max_model_generations", "seed", "convergence", "activation_guard"},
            "workflow",
        )
        wf_id = _req_str(data.get("id", "workflow"), "workflow.id").strip()
        if not _ID_RE.match(wf_id):
            raise ConfigError(f"workflow.id {wf_id!r} must match [A-Za-z0-9][A-Za-z0-9_.-]*")
        return cls(
            id=wf_id,
            max_model_generations=_req_int(
                data.get("max_model_generations", 12),
                "workflow.max_model_generations",
                minimum=1,
            ),
            seed=_req_int(data.get("seed", 20260721), "workflow.seed", minimum=0),
            convergence=ConvergenceConfig.from_mapping(data.get("convergence")),
            activation_guard=ActivationGuardConfig.from_raw(data.get("activation_guard")),
        )


@dataclass(frozen=True)
class ExecutionTarget:
    name: str
    executor: str = "process"
    host: str | None = None
    work_root: str | None = None
    command: str | None = None
    setup_script: str | None = None
    partition: str | None = None
    qos: str | None = None
    time: str | None = None
    cpus_per_task: int | None = None
    gpus_per_node: int | None = None
    tasks_per_job: int | None = None
    mpi_ranks: int | None = None
    directives: tuple[str, ...] = ()
    memory_ladder: tuple[str, ...] = ()
    labeling_resource_path: str | None = None
    environment: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, name: str, raw: Mapping[str, Any]) -> "ExecutionTarget":
        data = _as_mapping(raw, f"execution.targets.{name}")
        _reject_unknown_keys(
            data,
            {
                "executor",
                "host",
                "work_root",
                "command",
                "setup_script",
                "partition",
                "qos",
                "time",
                "cpus_per_task",
                "gpus_per_node",
                "tasks_per_job",
                "mpi_ranks",
                "directives",
                "memory_ladder",
                "labeling_resource_path",
                "environment",
            },
            f"execution.targets.{name}",
        )
        executor = _req_enum(
            data.get("executor", "process"), EXECUTORS, f"execution.targets.{name}.executor"
        )
        raw_time = data.get("time")
        time_str = str(raw_time) if raw_time is not None else None
        raw_dir = data.get("directives") or []
        if not isinstance(raw_dir, (list, tuple)):
            raise ConfigError(f"execution.targets.{name}.directives must be a list")
        directives = tuple(_req_str(d, f"execution.targets.{name}.directives") for d in raw_dir)
        raw_mem = data.get("memory_ladder") or []
        if not isinstance(raw_mem, (list, tuple)):
            raise ConfigError(f"execution.targets.{name}.memory_ladder must be a list")
        memory_ladder = tuple(
            _req_str(m, f"execution.targets.{name}.memory_ladder") for m in raw_mem
        )
        env_raw = _as_mapping(data.get("environment"), f"execution.targets.{name}.environment")
        environment = {str(k): str(v) for k, v in env_raw.items()}
        return cls(
            name=name,
            executor=executor,
            host=_opt_str(data.get("host"), f"execution.targets.{name}.host"),
            work_root=_opt_str(data.get("work_root"), f"execution.targets.{name}.work_root"),
            command=_opt_str(data.get("command"), f"execution.targets.{name}.command"),
            setup_script=_opt_str(
                data.get("setup_script"), f"execution.targets.{name}.setup_script"
            ),
            partition=_opt_str(data.get("partition"), f"execution.targets.{name}.partition"),
            qos=_opt_str(data.get("qos"), f"execution.targets.{name}.qos"),
            time=time_str,
            cpus_per_task=(
                _req_int(
                    data["cpus_per_task"], f"execution.targets.{name}.cpus_per_task", minimum=1
                )
                if data.get("cpus_per_task") is not None
                else None
            ),
            gpus_per_node=(
                _req_int(
                    data["gpus_per_node"], f"execution.targets.{name}.gpus_per_node", minimum=0
                )
                if data.get("gpus_per_node") is not None
                else None
            ),
            tasks_per_job=(
                _req_int(
                    data["tasks_per_job"], f"execution.targets.{name}.tasks_per_job", minimum=1
                )
                if data.get("tasks_per_job") is not None
                else None
            ),
            mpi_ranks=(
                _req_int(data["mpi_ranks"], f"execution.targets.{name}.mpi_ranks", minimum=1)
                if data.get("mpi_ranks") is not None
                else None
            ),
            directives=directives,
            memory_ladder=memory_ladder,
            labeling_resource_path=_opt_str(
                data.get("labeling_resource_path"),
                f"execution.targets.{name}.labeling_resource_path",
            ),
            environment=environment,
        )

    @property
    def is_remote(self) -> bool:
        return bool(self.host)

    def to_dict(self) -> dict[str, Any]:
        return {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(self).items()
            if k != "name" and v not in (None, (), {})
        }


@dataclass(frozen=True)
class ExecutionConfig:
    poll_interval: float = 5.0
    default_target: str = "local"
    stage_targets: dict[str, str] = field(
        default_factory=lambda: {k: "local" for k in STAGE_TARGET_KEYS}
    )
    sampling_route_targets: dict[str, str] = field(default_factory=dict)
    targets: dict[str, ExecutionTarget] = field(
        default_factory=lambda: {"local": ExecutionTarget(name="local", executor="process")}
    )

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any] | None, *, route_ids: Sequence[str] = ()
    ) -> "ExecutionConfig":
        if raw is None:
            return cls()
        data = _as_mapping(raw, "execution")
        _reject_unknown_keys(
            data,
            {
                "poll_interval",
                "default_target",
                "stage_targets",
                "sampling_route_targets",
                "targets",
            },
            "execution",
        )
        poll_interval = validated_poll_interval(data.get("poll_interval", 5.0))
        raw_targets = _as_mapping(data.get("targets"), "execution.targets")
        if raw_targets:
            targets = {
                str(name): ExecutionTarget.from_mapping(str(name), cfg)
                for name, cfg in raw_targets.items()
            }
        else:
            targets = {"local": ExecutionTarget(name="local", executor="process")}
        default_target = _opt_str(data.get("default_target"), "execution.default_target")
        if default_target is None:
            default_target = "local" if "local" in targets else next(iter(targets))
        if default_target not in targets:
            raise ConfigError(f"execution.default_target {default_target!r} is not in targets")
        raw_stage = _as_mapping(data.get("stage_targets"), "execution.stage_targets")
        _reject_unknown_keys(raw_stage, {*STAGE_TARGET_KEYS, "selection"}, "execution.stage_targets")
        stage_targets: dict[str, str] = {}
        for key in dict.fromkeys((*STAGE_TARGET_KEYS, *raw_stage)):
            chosen = str(raw_stage.get(key, default_target))
            if chosen not in targets:
                raise ConfigError(f"execution.stage_targets.{key} references unknown target {chosen!r}")
            stage_targets[key] = chosen
        raw_route_targets = _as_mapping(
            data.get("sampling_route_targets"), "execution.sampling_route_targets"
        )
        route_targets: dict[str, str] = {}
        known_routes = set(route_ids)
        for rid, tname in raw_route_targets.items():
            if known_routes and str(rid) not in known_routes:
                raise ConfigError(f"execution.sampling_route_targets references unknown route {rid!r}")
            chosen = _req_str(tname, f"execution.sampling_route_targets.{rid}")
            if chosen not in targets:
                raise ConfigError(
                    f"execution.sampling_route_targets.{rid} references unknown target {chosen!r}"
                )
            route_targets[str(rid)] = chosen
        return cls(
            poll_interval=poll_interval,
            default_target=default_target,
            stage_targets=stage_targets,
            sampling_route_targets=route_targets,
            targets=targets,
        )

    def target_for_stage(self, stage_role: str, *, route_id: str | None = None) -> ExecutionTarget:
        if stage_role == "sampling" and route_id and route_id in self.sampling_route_targets:
            return self.targets[self.sampling_route_targets[route_id]]
        if stage_role == "selection" and stage_role not in self.stage_targets:
            stage_role = "analysis"
        name = self.stage_targets.get(stage_role, self.default_target)
        return self.targets[name]


@dataclass(frozen=True)
class FeishuConfig:
    webhook: str
    secret: str = ""
    timeout_seconds: float = 5.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "FeishuConfig | None":
        if raw is None:
            return None
        data = _as_mapping(raw, "notifications.feishu")
        _reject_unknown_keys(
            data, {"webhook", "secret", "timeout_seconds"}, "notifications.feishu"
        )
        return cls(
            webhook=_req_str(data.get("webhook"), "notifications.feishu.webhook"),
            secret=str(data.get("secret") or ""),
            timeout_seconds=_req_float(
                data.get("timeout_seconds", 5.0),
                "notifications.feishu.timeout_seconds",
                strictly_positive=True,
            ),
        )


@dataclass(frozen=True)
class NotificationsConfig:
    feishu: FeishuConfig | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "NotificationsConfig":
        if raw is None:
            return cls()
        data = _as_mapping(raw, "notifications")
        _reject_unknown_keys(data, {"feishu"}, "notifications")
        return cls(feishu=FeishuConfig.from_mapping(data.get("feishu")))


@dataclass(frozen=True)
class ProjectConfig:
    schema_version: int
    training: TrainingConfig
    md: MdConfig
    sampling: SamplingConfig
    labeling: LabelingConfig
    evaluation: EvaluationConfig
    workflow: WorkflowConfig
    execution: ExecutionConfig
    notifications: NotificationsConfig = field(default_factory=NotificationsConfig)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ProjectConfig":
        data = _as_mapping(raw, "project")
        _reject_unknown_keys(
            data,
            {
                "schema_version",
                "training",
                "md",
                "sampling",
                "labeling",
                "evaluation",
                "workflow",
                "execution",
                "notifications",
            },
            "project",
        )
        version = _req_int(
            data.get("schema_version", CURRENT_SCHEMA_VERSION), "schema_version", minimum=1
        )
        if version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ConfigError(
                f"unsupported schema_version {version}; supported versions: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        training = TrainingConfig.from_mapping(data.get("training") or {})
        md = MdConfig.from_mapping(data.get("md") or {})
        sampling = SamplingConfig.from_mapping(
            data.get("sampling") or {},
            schema_version=version,
            md_backend=md.backend,
        )
        labeling = LabelingConfig.from_mapping(data.get("labeling") or {})
        evaluation = EvaluationConfig.from_mapping(data.get("evaluation"))
        workflow = WorkflowConfig.from_mapping(data.get("workflow"))
        execution = ExecutionConfig.from_mapping(
            data.get("execution"),
            route_ids=[r.id for r in sampling.routes],
        )
        notifications = NotificationsConfig.from_mapping(data.get("notifications"))
        if (
            workflow.convergence is not None
            and workflow.convergence.min_selected > sampling.selection.max_selected
        ):
            raise ConfigError(
                "workflow.convergence.min_selected must not exceed sampling.selection.max_selected"
            )
        return cls(
            schema_version=version,
            training=training,
            md=md,
            sampling=sampling,
            labeling=labeling,
            evaluation=evaluation,
            workflow=workflow,
            execution=execution,
            notifications=notifications,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean plain-Python dict suitable for YAML/JSON."""
        result: dict[str, Any] = {
            "schema_version": self.schema_version,
            "training": {k: v for k, v in asdict(self.training).items() if v is not None},
            "md": asdict(self.md),
            "sampling": {
                "routes": [
                    {
                        "id": r.id,
                        "structures": list(r.structures),
                        "template_path": r.template_path,
                        "conditions": {
                            "temperature_path": list(r.conditions.temperature_path),
                            "production_temperatures": list(r.conditions.production_temperatures),
                            "pressure_gpa": r.conditions.pressure_gpa,
                        },
                        "progression": {k: dict(v) for k, v in r.progression.items()},
                    }
                    for r in self.sampling.routes
                ],
                "candidate_pool": asdict(self.sampling.candidate_pool),
                "selection": {
                    **{k: v for k, v in asdict(self.sampling.selection).items() if v is not None},
                    "element_count_quotas": dict(self.sampling.selection.element_count_quotas),
                },
                **(
                    {"excluded_compositions": list(self.sampling.excluded_compositions)}
                    if self.sampling.excluded_compositions
                    else {}
                ),
            },
            "labeling": {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in asdict(self.labeling).items()
                if v is not None and v != ()
            },
            "workflow": {
                "id": self.workflow.id,
                "max_model_generations": self.workflow.max_model_generations,
                "seed": self.workflow.seed,
                "activation_guard": asdict(self.workflow.activation_guard),
                **(
                    {"convergence": asdict(self.workflow.convergence)}
                    if self.workflow.convergence is not None
                    else {}
                ),
            },
            "execution": {
                "poll_interval": self.execution.poll_interval,
                "default_target": self.execution.default_target,
                "stage_targets": dict(self.execution.stage_targets),
                **(
                    {"sampling_route_targets": dict(self.execution.sampling_route_targets)}
                    if self.execution.sampling_route_targets
                    else {}
                ),
                "targets": {name: t.to_dict() for name, t in self.execution.targets.items()},
            },
        }
        eval_dict = {
            k: v for k, v in asdict(self.evaluation).items() if v is not None and v != {}
        }
        if eval_dict:
            result["evaluation"] = eval_dict
        if self.notifications.feishu is not None:
            result["notifications"] = {"feishu": asdict(self.notifications.feishu)}
        return result


# ---------------------------------------------------------------------------
# Safe path resolution (preserves "auto" sentinel and remote SSH paths)
# ---------------------------------------------------------------------------


def _resolve_local_path(value: str | None, base_dir: Path) -> str | None:
    if value is None or value == "" or value == "auto":
        return value
    path = Path(value).expanduser()
    return str((base_dir / path).resolve() if not path.is_absolute() else path.resolve())


def resolve_project_paths(config: ProjectConfig, base_dir: Path) -> ProjectConfig:
    """Resolve all local filesystem paths relative to base_dir.

    Preserves the ``"auto"`` sentinel unconditionally and leaves remote SSH target
    paths (``work_root``, ``labeling_resource_path``) untouched so local ``$HOME``
    never corrupts remote cluster paths.
    """
    base = base_dir.expanduser().resolve()
    t = config.training
    resolved_training = TrainingConfig(
        backend=t.backend,
        initial_path=_resolve_local_path(t.initial_path, base) or t.initial_path,
        config_path=_resolve_local_path(t.config_path, base) or t.config_path,
        test_path=_resolve_local_path(t.test_path, base),
        response_path=_resolve_local_path(t.response_path, base),
        supplement_path=_resolve_local_path(t.supplement_path, base),
        device=t.device,
        torch_backend=t.torch_backend,
        precision=t.precision,
        use_compile=t.use_compile,
        seed=t.seed,
        restart=t.restart,
        restart_steps=t.restart_steps,
        finetune_lr=t.finetune_lr,
        finetune_lr_scale=t.finetune_lr_scale,
    )
    resolved_routes = tuple(
        RouteConfig(
            id=r.id,
            structures=tuple(_resolve_local_path(s, base) or s for s in r.structures),
            template_path=_resolve_local_path(r.template_path, base) or r.template_path,
            conditions=r.conditions,
            progression=r.progression,
        )
        for r in config.sampling.routes
    )
    resolved_sampling = SamplingConfig(
        routes=resolved_routes,
        candidate_pool=config.sampling.candidate_pool,
        selection=config.sampling.selection,
        excluded_compositions=config.sampling.excluded_compositions,
    )
    lb = config.labeling
    label_target = config.execution.target_for_stage("labeling")
    resolved_labeling = LabelingConfig(
        backend=lb.backend,
        input_path=_resolve_local_path(lb.input_path, base),
        resource_path=(
            lb.resource_path
            if label_target.is_remote
            else _resolve_local_path(lb.resource_path, base)
        ),
        resources=lb.resources,
        potcar_manifest_path=_resolve_local_path(lb.potcar_manifest_path, base),
        resource_manifest_path=_resolve_local_path(lb.resource_manifest_path, base),
        kpoint_mode=lb.kpoint_mode,
        kpoints=lb.kpoints,
        kspacing=lb.kspacing,
        gamma_centered=lb.gamma_centered,
        constrained_elements=lb.constrained_elements,
        hubbard=lb.hubbard,
        structures_per_job=lb.structures_per_job,
        max_concurrent=lb.max_concurrent,
        model_path=_resolve_local_path(lb.model_path, base),
        model_name=lb.model_name,
        runner=lb.runner,
        device=lb.device,
        precision=lb.precision,
    )
    ev = config.evaluation
    resolved_evaluation = EvaluationConfig(
        validation_path=_resolve_local_path(ev.validation_path, base),
        inference_backend=ev.inference_backend,
        max_rmse=ev.max_rmse,
    )
    resolved_targets: dict[str, ExecutionTarget] = {}
    for name, target in config.execution.targets.items():
        # Local setup_script is resolved if it exists locally; remote setup_script is kept verbatim if missing locally.
        setup = target.setup_script
        if setup and setup != "auto":
            candidate = _resolve_local_path(setup, base)
            if not target.is_remote or (candidate and Path(candidate).is_file()):
                setup = candidate
        res_path = target.labeling_resource_path
        if res_path and not target.is_remote:
            res_path = _resolve_local_path(res_path, base)
        resolved_targets[name] = ExecutionTarget(
            name=target.name,
            executor=target.executor,
            host=target.host,
            work_root=(
                target.work_root
                if target.is_remote
                else _resolve_local_path(target.work_root, base)
            ),
            command=target.command,
            setup_script=setup,
            partition=target.partition,
            qos=target.qos,
            time=target.time,
            cpus_per_task=target.cpus_per_task,
            gpus_per_node=target.gpus_per_node,
            tasks_per_job=target.tasks_per_job,
            mpi_ranks=target.mpi_ranks,
            directives=target.directives,
            memory_ladder=target.memory_ladder,
            labeling_resource_path=res_path,
            environment=dict(target.environment),
        )
    resolved_execution = ExecutionConfig(
        poll_interval=config.execution.poll_interval,
        default_target=config.execution.default_target,
        stage_targets=dict(config.execution.stage_targets),
        sampling_route_targets=dict(config.execution.sampling_route_targets),
        targets=resolved_targets,
    )
    return ProjectConfig(
        schema_version=config.schema_version,
        training=resolved_training,
        md=config.md,
        sampling=resolved_sampling,
        labeling=resolved_labeling,
        evaluation=resolved_evaluation,
        workflow=config.workflow,
        execution=resolved_execution,
        notifications=config.notifications,
    )
