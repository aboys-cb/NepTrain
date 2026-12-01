"""Production workflow Adapter for the deterministic generation controller."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from ase import Atoms

from .structures import StructureReadError, read_structures
from .xyz import extxyz_offsets, write_extxyz
from .trajectory_coverage import TrajectoryCoverage, build_coverage

from .candidate_pool import (
    CandidatePoolError,
    regular_batch_minimum,
    validate_candidate_pool,
    write_candidate_pool,
)
from .content_addressing import canonical_sha256, file_sha256
from .composition import reduced_composition
from .descriptor_features import (
    ELEMENTWISE_MEAN_STD,
    GLOBAL_MEAN,
    descriptor_elements,
    reduce_atomic_descriptors,
)
from .fps import (
    adaptive_novelty_threshold,
    hierarchical_farthest_point_sampling,
    element_set,
    regular_pool_budgets,
)
from .generation_policy import (
    ACTIVE_LEARNING_ACQUISITION_STAGES,
    ACTIVE_LEARNING_FINALIZATION_STAGES,
    TRAIN_ONLY_FINALIZATION_STAGES,
    stage_implementation,
)
from .labeling import LabelRequest, LabelResult, label
from .config import DEFAULT_STRUCTURES_PER_LABEL_JOB
from .iteration import (
    GenerationPlan,
    StageContext,
    StageOutcome,
)
from .md import MdError, MdRequest, MdResult, run_md
from .nep.calculator import DescriptorCalculator, Nep3Calculator
from .reporting import (
    ParitySeries,
    build_evaluation_report,
    build_parity_report,
    build_selection_pca_report,
)
from .persistence import atomic_write_json
from .workflow_workspace import final_check_lines
from .scenario_diagnosis import NonfinitePrediction, grouped_frames, health_policy_hash, observe, paired_metrics, record_paired_fit
from .scenario import ScenarioLadder
from .sampling_route import (
    SamplingRoute,
    SamplingRouteError,
    load_sampling_routes,
)
from .scientific_data import (
    optional_dataset_issue,
    ScientificDataError,
    compatible_dft_reference,
    deduplicate_labeled_frames,
    dft_protocol_id,
    known_labeled_structure_ids,
    labeled_input_structure_ids,
    reference_forces,
    structure_id,
    validate_labeled_frames,
)
from .spin import validate_spin_dataset, write_spin_extxyz
from .training import TrainingRequest, TrainingResult, train


def _md_health_summary(attempts: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Keep process completion, stability and frame eligibility separate."""
    health = [item.get("health") or {} for item in attempts]
    counts = [item.get("window_counts") or {} for item in attempts]
    return {
        "process_completed": sum(h.get("process_completed") is True for h in health),
        "process_failed": sum(h.get("process_completed") is False for h in health),
        "process_unknown": sum(h.get("process_completed") is None for h in health),
        "stable_trajectories": sum(bool(item.get("completed")) for item in attempts),
        "unstable_trajectories": sum(not bool(item.get("completed")) for item in attempts),
        "spin_filtered_frames": sum(c.get("spin_filtered", 0) for c in counts),
        "bad_tail_frames": sum(c.get("bad_tail", 0) for c in counts),
        "recovered_frames": sum(c.get("recovered", 0) for c in counts),
        "usable_frames": sum(int(item.get("usable_frames", 0)) for item in attempts),
    }


class WorkflowIterationError(RuntimeError):
    """Raised when a real workflow stage cannot satisfy the iteration contract."""


TrainRunner = Callable[[TrainingRequest, str], TrainingResult]
MdRunner = Callable[[MdRequest, str], MdResult]
LabelRunner = Callable[[LabelRequest, str], LabelResult]
DescriptorRunner = Callable[[Path, Sequence[Atoms]], np.ndarray]
AtomicDescriptorRunner = Callable[[Path, Sequence[Atoms]], np.ndarray]


@dataclass(frozen=True)
class PredictionEvaluation:
    """Metrics and paired values from one model inference pass."""

    metrics: Mapping[str, float]
    comparisons: Mapping[str, ParitySeries] = field(default_factory=dict)


PredictionRunner = Callable[
    [Path, Sequence[Atoms], str],
    PredictionEvaluation,
]
_DESCRIPTOR_BATCH_SIZE = 4096
_PREDICTION_METRIC_BASIS = "per_atom_v1"


def _declares_spin_model(text: str) -> bool:
    """Recognize current and legacy spin declarations, leaving version checks to the trainer."""
    for line in text.splitlines():
        tokens = line.partition("#")[0].split()
        if len(tokens) != 2:
            continue
        key, value = tokens
        if key == "spin_descriptor" and value == "spin_nep_lite":
            return True
        if key in {"spin_version", "spin_mode"}:
            try:
                if int(value) >= 1:
                    return True
            except ValueError:
                continue
    return False


def _nep_descriptors(model: Path, frames: Sequence[Atoms]) -> np.ndarray:
    calculator = DescriptorCalculator("nep", model_file=model)
    try:
        return np.asarray(calculator.get_structures_descriptors(frames), dtype=np.float64)
    finally:
        calculator.calculator.close()


def _nep_atomic_descriptors(
    model: Path, frames: Sequence[Atoms]
) -> np.ndarray:
    calculator = DescriptorCalculator("nep", model_file=model)
    try:
        return np.asarray(
            calculator.get_structures_atomic_descriptors(frames),
            dtype=np.float64,
        )
    finally:
        calculator.calculator.close()


def _batched_descriptors(
    runner: DescriptorRunner,
    model: Path,
    frames: Sequence[Atoms],
) -> np.ndarray:
    """Describe every frame while bounding one backend call's working set."""

    chunks = []
    width = None
    for start in range(0, len(frames), _DESCRIPTOR_BATCH_SIZE):
        stop = min(start + _DESCRIPTOR_BATCH_SIZE, len(frames))
        values = np.asarray(runner(model, frames[start:stop]), dtype=np.float64)
        if values.ndim != 2 or len(values) != stop - start:
            raise WorkflowIterationError(
                "descriptor backend must return one feature row per frame"
            )
        if width is None:
            width = values.shape[1]
        elif values.shape[1] != width:
            raise WorkflowIterationError(
                "descriptor feature width changed between batches"
            )
        chunks.append(values)
    if not chunks:
        raise WorkflowIterationError("descriptor input cannot be empty")
    return np.vstack(chunks)


def _batched_elementwise_descriptors(
    runner: AtomicDescriptorRunner,
    model: Path,
    frames: Sequence[Atoms],
    *,
    elements: Sequence[str],
) -> np.ndarray:
    """Describe and reduce each frame batch without retaining all atomic rows."""

    chunks = []
    width = None
    for start in range(0, len(frames), _DESCRIPTOR_BATCH_SIZE):
        stop = min(start + _DESCRIPTOR_BATCH_SIZE, len(frames))
        batch = frames[start:stop]
        values = np.asarray(runner(model, batch), dtype=np.float64)
        expected_atoms = sum(len(frame) for frame in batch)
        if values.ndim != 2 or len(values) != expected_atoms:
            raise WorkflowIterationError(
                "atomic descriptor backend must return one feature row per atom"
            )
        if width is None:
            width = values.shape[1]
        elif values.shape[1] != width:
            raise WorkflowIterationError(
                "atomic descriptor feature width changed between batches"
            )
        chunks.append(
            reduce_atomic_descriptors(
                batch,
                values,
                reduction=ELEMENTWISE_MEAN_STD,
                elements=elements,
            )
        )
    if not chunks:
        raise WorkflowIterationError("descriptor input cannot be empty")
    return np.vstack(chunks)


def _structure_descriptors(
    runtime: "WorkflowRuntime",
    model: Path,
    frames: Sequence[Atoms],
    *,
    reduction: str,
    elements: Sequence[str],
) -> np.ndarray:
    if reduction == GLOBAL_MEAN:
        return _batched_descriptors(runtime.descriptors, model, frames)
    if reduction == ELEMENTWISE_MEAN_STD:
        return _batched_elementwise_descriptors(
            runtime.atomic_descriptors,
            model,
            frames,
            elements=elements,
        )
    raise WorkflowIterationError(
        f"unsupported sampling descriptor reduction: {reduction}"
    )


def _rmse(reference: np.ndarray, prediction: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if reference.shape != prediction.shape:
        raise WorkflowIterationError(
            f"prediction shape {prediction.shape} does not match labels {reference.shape}"
        )
    return float(np.sqrt(np.mean(np.square(prediction - reference))))


def _r2(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Return a deterministic R2, including constant-reference slices."""

    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if reference.shape != prediction.shape or not len(reference):
        raise WorkflowIterationError("R2 requires non-empty paired values")
    residual = float(np.sum(np.square(prediction - reference)))
    total = float(np.sum(np.square(reference - np.mean(reference))))
    if total <= np.finfo(np.float64).eps * max(1, len(reference)):
        return 1.0 if residual <= np.finfo(np.float64).eps else 0.0
    return float(1.0 - residual / total)


def _comparison_quality(series: ParitySeries) -> dict[str, float]:
    reference = np.asarray(series.reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(series.predicted, dtype=np.float64).reshape(-1)
    scale = float(np.std(reference))
    tolerance = max(3.0 * scale, np.finfo(np.float64).eps)
    return {
        "r2": _r2(reference, prediction),
        "outlier_fraction": float(
            np.mean(np.abs(prediction - reference) > tolerance)
        ),
    }


def _evaluation_quality(
    evaluation: PredictionEvaluation,
    frames: Sequence[Atoms],
) -> dict[str, Any]:
    quality: dict[str, Any] = {
        "r2": {},
        "outlier_fraction": {},
        "element_force_r2": {},
    }
    for name, series in evaluation.comparisons.items():
        values = _comparison_quality(series)
        quality["r2"][f"{name}_r2"] = values["r2"]
        quality["outlier_fraction"][name] = values["outlier_fraction"]
    force = evaluation.comparisons.get("force")
    if force is not None:
        symbols = np.asarray(
            [symbol for frame in frames for symbol in frame.get_chemical_symbols()]
        )
        component_symbols = np.repeat(symbols, 3)
        if len(component_symbols) != len(force.reference):
            raise WorkflowIterationError(
                "force parity values do not match the labeled atom count"
            )
        for symbol in sorted(set(symbols)):
            mask = component_symbols == symbol
            quality["element_force_r2"][symbol] = _r2(
                force.reference[mask], force.predicted[mask]
            )
    return quality


def _within_thresholds(
    metrics: Mapping[str, float], thresholds: Mapping[str, Any]
) -> bool:
    return bool(metrics) and all(
        name in metrics
        and np.isfinite(float(metrics[name]))
        and float(metrics[name]) <= float(limit)
        for name, limit in thresholds.items()
    )


def _acquisition_convergence_status(
    diagnostic: Mapping[str, Any],
    policy: Mapping[str, Any],
    previous_signals: Mapping[str, Any],
    *,
    revision: int = 0,
    policy_revision: int = 0,
) -> dict[str, Any]:
    """Judge convergence from errors made before the new labels are trained."""

    if not policy:
        return {
            "acquisition_convergence_configured": False,
            "acquisition_converged": False,
            "acquisition_convergence_streak": 0,
            "acquisition_convergence_revision": revision,
            "acquisition_policy_revision": policy_revision,
            "convergence_reasons": [
                "Convergence checks are disabled: workflow.convergence is not configured. Sampling coverage alone does not establish accuracy."
            ],
        }
    thresholds = dict(policy.get("acquisition_max_rmse", {}))
    r2_thresholds = dict(policy.get("acquisition_min_r2", {}))
    metrics = {name: diagnostic.get(f"current_model_{name}") for name in thresholds}
    r2_metrics = {name: diagnostic.get(f"current_model_{name}") for name in r2_thresholds}

    def metrics_accepted(values: Mapping[str, Any]) -> bool:
        return all(values.get(name) is not None for name in thresholds) and (
            _within_thresholds(values, thresholds)
        )

    aggregate_rmse_accepted = metrics_accepted(metrics) if thresholds else True
    aggregate_r2_accepted = all(
        r2_metrics.get(name) is not None
        and np.isfinite(float(r2_metrics[name]))
        and float(r2_metrics[name]) >= float(limit)
        for name, limit in r2_thresholds.items()
    )
    attempt_metrics = diagnostic.get("attempt_metrics", {})
    attempts_accepted = all(
        metrics_accepted(values)
        for values in attempt_metrics.values()
    ) if thresholds else True
    group_min = policy.get("group_min_force_r2")
    element_r2 = dict(diagnostic.get("element_force_r2", {}))
    condition_r2 = dict(diagnostic.get("condition_force_r2", {}))
    groups_accepted = bool(
        group_min is None
        or (
            element_r2
            and condition_r2
            and all(float(value) >= float(group_min) for value in element_r2.values())
            and all(float(value) >= float(group_min) for value in condition_r2.values())
        )
    )
    max_outliers = policy.get("max_outlier_fraction")
    outliers = dict(diagnostic.get("outlier_fraction", {}))
    outliers_accepted = bool(
        max_outliers is None
        or (
            outliers
            and all(float(value) <= float(max_outliers) for value in outliers.values())
        )
    )
    min_selected = max(1, int(policy.get("min_selected", 1)))
    enough_evidence = int(diagnostic.get("evaluated_count", 0)) >= min_selected
    acquisition_accepted = bool(
        aggregate_rmse_accepted
        and aggregate_r2_accepted
        and attempts_accepted
        and groups_accepted
        and outliers_accepted
        and enough_evidence
    )
    policy_changed = (
        int(previous_signals.get("acquisition_convergence_revision", 0))
        != revision
    )
    previous_streak = (
        int(previous_signals.get("acquisition_convergence_streak", 0))
        if not policy_changed
        else 0
    )
    streak = previous_streak + 1 if acquisition_accepted else 0
    required = int(policy.get("consecutive_generations", 1))
    reasons = []
    if policy_changed and int(previous_signals.get("acquisition_convergence_streak", 0)):
        reasons.append("Convergence criteria changed; the previous passing streak was reset.")
    if not enough_evidence:
        reasons.append(
            f"Insufficient evidence: evaluated {int(diagnostic.get('evaluated_count', 0))}/{min_selected} required new labels."
        )
    if not aggregate_rmse_accepted:
        reasons.append("New-label RMSE exceeds a configured limit or is unavailable.")
    if not aggregate_r2_accepted:
        reasons.append("New-label R² is below a configured minimum or is unavailable.")
    if not attempts_accepted:
        reasons.append(
            "At least one trajectory has new-label RMSE above a configured limit or missing metrics."
        )
    if not groups_accepted:
        reasons.append(
            "Force R² by element or temperature-pressure condition is below the required minimum or lacks evidence."
        )
    if not outliers_accepted:
        reasons.append(
            "The outlier fraction exceeds the configured limit or is unavailable."
        )
    if acquisition_accepted and streak < required:
        reasons.append(
            f"Accuracy criteria met this round; consecutive passing generations: {streak}/{required}. More sampling is needed."
        )
    return {
        "acquisition_convergence_configured": True,
        "acquisition_metrics": metrics,
        "acquisition_r2": r2_metrics,
        "acquisition_max_rmse": thresholds,
        "acquisition_min_r2": r2_thresholds,
        "acquisition_groups_accepted": groups_accepted,
        "acquisition_outliers_accepted": outliers_accepted,
        "acquisition_evidence_count": int(diagnostic.get("evaluated_count", 0)),
        "acquisition_min_selected": min_selected,
        "acquisition_accepted": acquisition_accepted,
        "acquisition_convergence_streak": streak,
        "acquisition_convergence_revision": revision,
        "acquisition_policy_revision": policy_revision,
        "acquisition_policy_changed": policy_changed,
        "acquisition_convergence_required": required,
        "acquisition_converged": streak >= required,
        "convergence_reasons": reasons,
    }


def _saturated_acquisition_convergence(
    convergence: dict[str, Any],
    *,
    diagnostic: Mapping[str, Any],
    previous_signals: Mapping[str, Any],
    selection: Mapping[str, Any],
    scenario_plan: Mapping[str, Any],
    selected_count: int,
    novelty_converged: bool,
    production_ready: bool,
) -> dict[str, Any]:
    """Close a covered route with no new labels after real accuracy evidence."""

    if not (
        convergence["acquisition_convergence_configured"]
        and previous_signals.get("acquisition_accepted") is True
        and int(previous_signals.get("acquisition_convergence_revision", 0))
        == int(convergence["acquisition_convergence_revision"])
        and int(previous_signals.get("acquisition_convergence_streak", 0)) > 0
        and int(diagnostic.get("evaluated_count", 0)) == 0
        and diagnostic.get("skipped") is True
        and selected_count == 0
        and not selection.get("selected_ids")
        and novelty_converged
        and production_ready
        and all(
            route.get("completed", {}).get(attempt["attempt_id"]) is True
            for route in scenario_plan.get("routes", ())
            for attempt in route.get("attempts", ())
        )
    ):
        return convergence
    return {
        **convergence,
        "acquisition_accepted": None,
        "acquisition_convergence_streak": int(
            previous_signals["acquisition_convergence_streak"]
        ),
        "acquisition_converged": True,
        "acquisition_convergence_basis": "no_new_labels_after_passing_accuracy",
        "convergence_reasons": [
            "No new labels after stable sampling and full production coverage; "
            "the previous generation passed the configured accuracy checks. "
            "No current-generation accuracy measurement was made."
        ],
    }


def _progression_confidence(
    diagnostic: Mapping[str, Any], policy: Mapping[str, Any]
) -> dict[str, bool]:
    """Allow bounded shortcuts only with ample, comfortably passing DFT evidence."""
    thresholds = dict(policy.get("acquisition_max_rmse", {}))
    checks = _acquisition_convergence_status(diagnostic, policy, {})
    eligible = bool(thresholds and checks.get("acquisition_accepted"))
    minimum = max(10, int(policy.get("min_selected", 1)))
    counts = diagnostic.get("attempt_evaluated_counts", {})
    return {
        str(attempt): bool(
            eligible
            and int(counts.get(attempt, 0)) >= minimum
            and all(
                name in metrics
                and np.isfinite(float(metrics[name]))
                and 0 <= float(metrics[name]) <= 0.8 * float(limit)
                for name, limit in thresholds.items()
            )
        )
        for attempt, metrics in diagnostic.get("attempt_metrics", {}).items()
    }


def _nep_prediction_evaluation(
    model: Path, frames: Sequence[Atoms], backend: str
) -> PredictionEvaluation:
    if not frames:
        raise WorkflowIterationError("evaluation requires at least one labeled frame")
    spin = "spin" in frames[0].arrays
    with Nep3Calculator(model, backend=backend) as calculator:
        if spin:
            energy, forces, virials, mforces = calculator.calculate_spin(
                frames, mean_virial=True
            )
        else:
            energy, forces, virials = calculator.calculate(
                frames, mean_virial=True
            )
            mforces = None
    atom_counts = np.asarray([len(frame) for frame in frames], dtype=float)
    reference_energy = np.asarray(
        [frame.get_potential_energy() for frame in frames]
    ) / atom_counts
    predicted_energy = np.asarray(energy).reshape(-1) / atom_counts
    reference_force = np.concatenate(
        [reference_forces(frame) for frame in frames]
    )
    predicted_force = np.concatenate(forces)
    reference_virial = np.asarray(
        [frame.info["virial"] for frame in frames]
    )
    reference_virial = reference_virial / atom_counts.reshape(
        (-1,) + (1,) * (reference_virial.ndim - 1)
    )
    predicted_virial = np.asarray(virials)
    metrics = {
        "energy_rmse": _rmse(reference_energy, predicted_energy),
        "force_rmse": _rmse(reference_force, predicted_force),
        "virial_rmse": _rmse(reference_virial, predicted_virial),
    }
    comparisons = {
        "energy": ParitySeries(
            reference_energy,
            predicted_energy,
            "eV/atom",
        ),
        "force": ParitySeries(
            reference_force,
            predicted_force,
            "eV/Å",
        ),
        "virial": ParitySeries(
            reference_virial,
            predicted_virial,
            "eV/atom",
        ),
    }
    if spin:
        reference_mforce = np.concatenate(
            [frame.arrays["mforce"] for frame in frames]
        )
        predicted_mforce = np.concatenate(mforces)
        metrics["mforce_rmse"] = _rmse(
            reference_mforce,
            predicted_mforce,
        )
        comparisons["mforce"] = ParitySeries(
            reference_mforce,
            predicted_mforce,
            "eV/μB",
        )
    return PredictionEvaluation(metrics, comparisons)


@dataclass(frozen=True)
class WorkflowRuntime:
    """Narrow dependency seam used by tests; defaults are the real backends."""

    train: TrainRunner = train
    md: MdRunner = run_md
    label: LabelRunner = label
    descriptors: DescriptorRunner = _nep_descriptors
    atomic_descriptors: AtomicDescriptorRunner = _nep_atomic_descriptors
    predict: PredictionRunner = _nep_prediction_evaluation


def _read_frames(path: Path, *, allow_empty: bool = False) -> list[Atoms]:
    try:
        return read_structures(path, allow_empty=allow_empty)
    except StructureReadError as error:
        raise WorkflowIterationError(str(error)) from error


def _condition_stratum(stratum: str) -> str:
    """Drop transient trajectory-window identity from a physical condition."""

    return "|".join(
        part for part in str(stratum).split("|") if not part.startswith("W=")
    )


def _md_failure_steps(artifacts: Mapping[str, Path]) -> dict[str, int]:
    path = artifacts.get("md_attempts")
    if path is None:
        return {}
    steps = {}
    for item in json.loads(path.read_text(encoding="utf-8"))["attempts"]:
        if item["completed"]:
            continue
        health = item.get("health") or {}
        step = (health.get("halt") or {}).get("step")
        if step is None:
            step = health.get("first_hard_bad_step")
        if step is not None:
            steps[item["scenario_attempt_id"]] = int(step)
    return steps


def _previous_routes(artifacts: Mapping[str, Path]) -> dict[str, Any]:
    path = artifacts.get("scenario_maturity")
    if path is None:
        return {}
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous.get("version") != 3 or not isinstance(previous.get("routes"), dict):
        raise WorkflowIterationError("unsupported multi-route scenario maturity history")
    # Old histories kept the halt step only in the separate MD attempt report.
    failure_steps = _md_failure_steps(artifacts)
    if failure_steps:
        for route in previous["routes"].values():
            for record in route["history"]["scenarios"].values():
                for item in record["evidence"]:
                    if item["attempt_id"] in failure_steps:
                        item.setdefault("failure_step", failure_steps[item["attempt_id"]])
    return previous["routes"]


class WorkflowIterationAdapter:
    """Connect real training, MD, NEP descriptor, and labeling Interfaces.

    The controller owns stage ordering and resumability. This class only maps
    one stage to the existing production Interfaces, so the caller can run
    ``train`` on a GPU job and ``explore`` on a separate CPU job.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        initial_training: str | Path | None,
        base_dir: str | Path = ".",
        runtime: WorkflowRuntime | None = None,
        active_stage: str | None = None,
        active_generation_kind: str = "legacy",
        active_stage_sequence: tuple[str, ...] | None = None,
    ):
        self.config = dict(config)
        self.base_dir = Path(base_dir).expanduser().resolve()
        self.runtime = runtime or WorkflowRuntime()
        implementation_stage = (
            stage_implementation(active_stage, active_stage_sequence)
            if active_stage is not None and active_stage_sequence is not None
            else active_stage
        )
        raw_exclusions = self.config.get("sampling", {}).get(
            "excluded_compositions", []
        )
        if not isinstance(raw_exclusions, list):
            raise WorkflowIterationError(
                "sampling.excluded_compositions must be a list of chemical formulas"
            )
        try:
            self.excluded_compositions = {
                reduced_composition(value) for value in raw_exclusions
            }
        except (KeyError, ValueError) as error:
            raise WorkflowIterationError(
                f"invalid sampling.excluded_compositions: {error}"
            ) from error
        requires_routes = (
            implementation_stage is None
            or implementation_stage in {"explore", "merge"}
            or (implementation_stage == "select" and self.config.get("sampling", {}).get("routes"))
            or (
                implementation_stage == "evaluate"
                and active_generation_kind == "legacy"
            )
        )
        if requires_routes:
            try:
                self.routes = load_sampling_routes(
                    self.config.get("sampling", {}),
                    base_dir=self.base_dir,
                )
            except SamplingRouteError as error:
                raise WorkflowIterationError(str(error)) from error
        else:
            self.routes = ()
        self.scenario_ladders = {
            route.route_id: ScenarioLadder.from_sampling(
                {
                    "conditions": route.conditions,
                    "progression": route.progression,
                }
            )
            for route in self.routes
        }
        requires_initial = implementation_stage is None or (
            implementation_stage == "train" and initial_training is not None
        )
        self.initial_training = (
            self._path(initial_training) if requires_initial else None
        )
        if requires_initial and not self.initial_training.is_file():
            raise WorkflowIterationError(
                f"initial training set does not exist: {self.initial_training}"
            )
        self.evaluation_configured = "evaluation" in self.config
        evaluation = self.config.get("evaluation", {})
        validation_value = (
            evaluation.get("validation_path")
            if self.evaluation_configured
            else None
        )
        requires_validation = (
            implementation_stage is None
            or implementation_stage in {"train", "evaluate"}
        )
        self.validation = (
            self._path(validation_value)
            if requires_validation and validation_value
            else None
        )
        requires_training_config = (
            implementation_stage is None
            or implementation_stage == "retrain"
            or (
                implementation_stage == "train"
                and (
                    initial_training is not None
                    or active_generation_kind in {"acquisition", "finalization"}
                )
            )
        )
        if (
            requires_training_config
            and self.config.get("md", {}).get("spin", False)
        ):
            config_path = self._path(self.config.get("training", {}).get("config_path"))
            text = config_path.read_text(encoding="utf-8")
            if not _declares_spin_model(text):
                raise WorkflowIterationError(
                    "spin workflow training config must declare a spin model: "
                    "spin_version >= 1, spin_mode >= 1, or "
                    "spin_descriptor spin_nep_lite"
                )

    def _path(self, value: str | Path | None) -> Path:
        if value is None:
            raise WorkflowIterationError("required workflow path is missing")
        path = Path(value).expanduser()
        return (self.base_dir / path).resolve() if not path.is_absolute() else path.resolve()

    def _optional_path(self, value: str | Path | None) -> Path | None:
        if value in {None, "", "auto"}:
            return None
        return self._path(value)

    def _sampling_structure_allowed(self, frame: Atoms) -> bool:
        return reduced_composition(frame) not in self.excluded_compositions

    @staticmethod
    def _labeling_kpoints(
        options: Mapping[str, Any],
    ) -> tuple[int, int, int]:
        if options.get("kpoint_mode", "auto") != "kpoints":
            return (1, 1, 1)
        raw = options.get("kpoints", (1, 1, 1))
        values = [int(raw)] if isinstance(raw, int | float | str) else [int(value) for value in raw]
        if len(values) == 1:
            values *= 3
        if len(values) != 3 or any(value < 1 for value in values):
            raise WorkflowIterationError(
                "labeling.kpoints must contain one or three positive integers"
            )
        return tuple(values)

    def run_stage(self, stage: str, context: StageContext) -> StageOutcome:
        implementation_stage = stage_implementation(stage, context.stage_sequence)
        if context.generation_kind in {"acquisition", "finalization"}:
            method = getattr(
                self,
                f"_{context.generation_kind}_{implementation_stage}",
                None,
            )
            if method is None:
                raise WorkflowIterationError(
                    f"stage {stage} is not valid for a {context.generation_kind} generation"
                )
            return method(context)
        method = getattr(self, f"_{implementation_stage}", None)
        if method is None:
            raise WorkflowIterationError(f"unsupported workflow stage: {stage}")
        outcome = method(context)
        if (
            stage == "evaluate"
            and context.stage_input.get("generation_protocol") == "adaptive_v2"
        ):
            return self._defer_legacy_convergence(context, outcome)
        return outcome

    def _execute_training(
        self,
        context: StageContext,
        *,
        training_input: Path,
        role: str,
        warm_start: Path | None,
    ) -> tuple[TrainingResult, int, Path]:
        options = self.config.get("training", {})
        backend = str(options.get("backend", "gpumd"))
        config_file = self._path(options.get("config_path"))
        warm_start_enabled = bool(options.get("restart", True))
        output_dir = (
            context.work_dir
            if context.flat_output
            else context.work_dir / role
        )
        if (
            backend == "torchnep"
            and warm_start is not None
            and warm_start_enabled
        ):
            config_file = self._torchnep_finetune_config(
                config_file, output_dir, options
            )
        request = TrainingRequest(
            config_file=config_file,
            train_file=training_input,
            response_file=self._optional_path(options.get("response_path")),
            output_dir=output_dir,
            test_file=self._path(options["test_path"])
            if backend != "torchnep" and options.get("test_path")
            else None,
            restart_file=warm_start
            if backend == "gpumd" and warm_start_enabled
            else None,
            finetune_file=warm_start
            if backend == "torchnep" and warm_start_enabled
            else None,
            continue_steps=int(options.get("restart_steps", 10_000)),
            device=str(options.get("device", "cuda")),
            torch_backend=str(options.get("torch_backend", "auto")),
            precision=str(options.get("precision", "float32")),
            use_compile=bool(options.get("use_compile", False)),
            seed=int(
                self.config.get("workflow", {}).get("seed", 20260723)
            ),
        )
        result = self.runtime.train(request, backend)
        return result, len(_read_frames(training_input)), config_file

    @staticmethod
    def _torchnep_finetune_config(
        source: Path,
        generation_dir: Path,
        options: Mapping[str, Any],
    ) -> Path:
        """Apply the configured rate or the official Stage 2 rate as a baseline."""

        explicit = options.get("finetune_lr")
        scale = options.get("finetune_lr_scale")

        def finetune_rate(current: float) -> float:
            if explicit is not None:
                return float(explicit)
            return current * float(scale) if scale is not None else 1e-3

        text = source.read_text(encoding="utf-8")
        output = []
        replaced = False
        for line in text.splitlines(keepends=True):
            newline = "\n" if line.endswith("\n") else ""
            body = line[:-1] if newline else line
            match = re.match(r"^(\s*lr\s+)([^\s#]+)(.*)$", body, re.IGNORECASE)
            if match is None:
                output.append(line)
                continue
            value = finetune_rate(float(match.group(2)))
            output.append(
                f"{match.group(1)}{value:.12g}{match.group(3)}{newline}"
            )
            replaced = True
        if not replaced:
            if text and not text.endswith("\n"):
                output.append("\n")
            # TorchNEP defaults to lr=0.01 when the training template omits it.
            output.append(f"lr {finetune_rate(0.01):.12g}\n")
        path = generation_dir / "torchnep-finetune.in"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(output), encoding="utf-8")
        return path

    def _with_training_supplement(self, training_input: Path, work_dir: Path) -> Path:
        path = self._optional_path(self.config["training"].get("supplement_path"))
        if path is None:
            return training_input
        original = _read_frames(training_input)
        supplement = _read_frames(path)
        validate_labeled_frames(supplement)
        known = {structure_id(frame) for frame in original}
        # Check repeated labels without changing multiplicity in the active dataset.
        unique, _ = deduplicate_labeled_frames([*original, *supplement])
        added = [frame for frame in unique if structure_id(frame) not in known]
        if not added:
            return training_input
        output = work_dir / "supplemented-train.xyz"
        write_spin_extxyz(output, [*original, *added])
        return output

    def training_settings_hash(self) -> str:
        options = dict(self.config.get("training", {}))
        options.pop("initial_path", None)  # The actual generation dataset has its own hash.
        options["config_path"] = file_sha256(self._path(options["config_path"]))
        for key in ("response_path", "supplement_path"):
            path = self._optional_path(options.pop(key, None))
            if path is not None:
                options[key] = file_sha256(path)
        test_path = self._optional_path(options.pop("test_path", None))
        if options.get("backend", "gpumd") != "torchnep" and test_path and not optional_dataset_issue(test_path, role="training.test_path"):
            options["test_path"] = file_sha256(test_path)
        return canonical_sha256({
            "training": options,
            "seed": int(self.config.get("workflow", {}).get("seed", 20260723)),
        })

    def _adaptive_train(self, context: StageContext) -> StageOutcome:
        """Select the model for the dataset entering this generation."""

        v4 = context.stage_sequence in {
            ACTIVE_LEARNING_ACQUISITION_STAGES, TRAIN_ONLY_FINALIZATION_STAGES, ACTIVE_LEARNING_FINALIZATION_STAGES,
        }
        parent_model = None

        if context.generation == 1:
            if self.initial_training is None:
                raise WorkflowIterationError(
                    "the first adaptive generation requires an initial training set"
                )
            training_input = self.initial_training
            warm_start = None
            parent_model_sha256 = None
        else:
            training_input = context.previous_artifacts.get("training_set")
            if training_input is None:
                raise WorkflowIterationError(
                    "the previous generation did not publish a merged training set"
                )
            parent_model = context.previous_artifacts.get("activated_model")
            parent_model_sha256 = (
                file_sha256(parent_model) if parent_model is not None else None
            )
            warm_start = context.previous_artifacts.get("activated_checkpoint")
        training_input = self._with_training_supplement(training_input, context.work_dir)
        dataset_hash = file_sha256(training_input)
        lineage_path = context.previous_artifacts.get("active_model_lineage")
        settings_hash = self.training_settings_hash() if v4 else None
        previous = {}
        if v4 and parent_model is not None and lineage_path is not None:
            previous = json.loads(lineage_path.read_text(encoding="utf-8"))
            if (
                previous.get("generation") != context.generation - 1
                or previous.get("active_model_sha256") != parent_model_sha256
            ):
                raise WorkflowIterationError("previous active model has inconsistent lineage")
            if "checkpoint_sha256" in previous:
                checkpoint_hash = file_sha256(warm_start) if warm_start is not None else None
                if checkpoint_hash != previous["checkpoint_sha256"]:
                    raise WorkflowIterationError("previous checkpoint has inconsistent lineage")
        reuse = bool(
            v4 and parent_model is not None
            and previous.get("training_settings_sha256") == settings_hash
            and previous.get("training_dataset_sha256") == dataset_hash
        )
        if reuse:
            checkpoint_hash = previous["checkpoint_sha256"]
            result = TrainingResult(
                str(self.config["training"].get("backend", "gpumd")), parent_model, None, warm_start
            )
            frame_count = previous["training_count"]
        else:
            result, frame_count, _ = self._execute_training(
                context, training_input=training_input, role="training", warm_start=warm_start,
            )
            checkpoint_hash = file_sha256(result.checkpoint) if v4 and result.checkpoint else None
        if not result.best_model.is_file() or result.best_model.stat().st_size == 0:
            raise WorkflowIterationError("trained candidate model is missing or empty")
        candidate_sha256 = file_sha256(result.best_model)
        lineage = {
            "version": 2,
            "generation": context.generation,
            "generation_kind": context.generation_kind,
            "parent_model_sha256": parent_model_sha256,
            "candidate_model_sha256": candidate_sha256,
            "training_dataset_sha256": dataset_hash,
            "training_count": frame_count,
            "trained_on_generation_input": True,
        }
        if v4:
            lineage.update(
                training_settings_sha256=settings_hash, model_reused=reuse,
                training_generation=previous["training_generation"] if reuse else context.generation,
                checkpoint_sha256=checkpoint_hash,
            )
        artifacts: dict[str, Path] = {
            "training_input": training_input,
            "model_training_set": training_input,
            "candidate_model": result.best_model,
            "model_lineage": atomic_write_json(
                context.work_dir / "model-lineage.json", lineage
            ),
        }
        if context.generation > 1 and parent_model is not None:
            artifacts["parent_model"] = parent_model
        if result.final_model is not None:
            artifacts["candidate_final_model"] = result.final_model
        if result.checkpoint is not None:
            artifacts["candidate_checkpoint"] = result.checkpoint
        artifacts.update(
            {
                f"training_output_{name.replace('.', '_')}": path
                for name, path in result.outputs.items()
            }
        )
        outcome = StageOutcome(
            artifacts=artifacts,
            metrics={
                "backend": result.backend,
                **({"model_reused": reuse} if v4 else {}),
                "training_count": frame_count,
                "training_dataset_sha256": dataset_hash,
                "parent_model_sha256": parent_model_sha256,
                "candidate_model_sha256": candidate_sha256,
                "generation_kind": context.generation_kind,
            },
        )

        if v4:
            activation = self._activate_trained_model(
                replace(context, artifacts={**context.artifacts, **outcome.artifacts})
            )
            return StageOutcome(
                artifacts={**outcome.artifacts, **activation.artifacts},
                metrics={**outcome.metrics, **activation.metrics},
            )
        return outcome

    def _validation_diagnostic(
        self, model: Path, training: Path
    ) -> tuple[PredictionEvaluation | None, dict[str, Any]]:
        """Report optional test data; never use it as an acquisition gate."""
        payload: dict[str, Any] = {
            "evaluation_configured": self.evaluation_configured,
            "evaluation_role": "diagnostic",
            "validation_accepted": None,
            "validation_independent": None,
            "validation_overlap_count": 0,
            "validation_warnings": [],
            "evaluated_count": 0,
            "spin_frame_count": 0,
        }
        if not self.evaluation_configured:
            return None, payload
        warnings = payload["validation_warnings"]
        issue = optional_dataset_issue(
            self.validation, role="Optional evaluation dataset"
        )
        if issue:
            warnings.append(issue)
            return None, payload
        training_ids = {structure_id(frame) for frame in _read_frames(training)}
        try:
            frames = _read_frames(self.validation)
            _, spin_count = validate_spin_dataset(frames, require_mforce=True)
            overlap = sum(structure_id(frame) in training_ids for frame in frames)
            payload.update(
                validation_overlap_count=overlap,
                validation_independent=not bool(overlap),
                evaluated_count=len(frames),
                spin_frame_count=spin_count,
            )
            if overlap:
                warnings.append(
                    f"Optional test overlap: {overlap}/{len(frames)} structures are also in the training set. These errors are diagnostic only and do not affect sampling or convergence."
                )
            options = self.config.get("evaluation", {})
            evaluation = self.runtime.predict(
                model, frames, str(options.get("inference_backend", "auto"))
            )
            metrics = {name: float(value) for name, value in evaluation.metrics.items()}
            if not metrics or not all(np.isfinite(value) for value in metrics.values()):
                warnings.append(
                    "Optional test metrics are empty or non-finite; no test result is available. Sampling evidence still determines workflow decisions."
                )
                return None, payload
            payload.update(metrics)
            thresholds = dict(options.get("max_rmse", {}))
            if thresholds:
                passed = _within_thresholds(metrics, thresholds)
                payload["validation_thresholds_met"] = passed
                payload["validation_accepted"] = passed if not overlap else None
                if not passed:
                    warnings.append(
                        "Optional test errors exceed the reference limits. This does not block model activation, sampling, or convergence."
                    )
            return evaluation, payload
        except Exception as error:
            warnings.append(
                f"Optional test could not finish: {type(error).__name__}: {error}. Sampling criteria are unaffected."
            )
            return None, payload

    def _model_pairs(self, context, parent, candidate, parent_generation):
        backend = str(self.config.get("evaluation", {}).get("inference_backend", "auto"))
        limits = self.config.get("workflow", {}).get("convergence", {}).get("acquisition_max_rmse", {})
        pairs, anchors, regressions = {}, {}, []
        if parent is None:
            return pairs, anchors, regressions
        parent_hash, child_hash = file_sha256(parent), file_sha256(candidate)
        for artifact, group_key in (("failure_frames", "scenario_attempt_id"),
                                    ("regression_anchors", "scenario_id")):
            path = context.previous_artifacts.get(artifact)
            if path is None:
                continue
            frames = _read_frames(path, allow_empty=True)
            if artifact == "regression_anchors":
                frames = [f for f in frames if f.info["anchor_generation"] < parent_generation]
            for group, batch in grouped_frames(frames, group_key).items():
                try:
                    before = paired_metrics(self.runtime.predict, parent, batch, backend)
                except NonfinitePrediction:
                    before = {}
                try:
                    after = before if child_hash == parent_hash else paired_metrics(
                        self.runtime.predict, candidate, batch, backend)
                except NonfinitePrediction:
                    after = {}
                item = {"before": before, "after": after, "count": len(batch),
                        "frame_ids": [structure_id(f) for f in batch],
                        "parent_model_sha256": parent_hash,
                        "child_model_sha256": child_hash}
                if artifact == "failure_frames":
                    pairs[group] = item
                    if not after:
                        regressions.append(str(batch[0].info["scenario_id"]))
                else:
                    anchors[group] = item
                    regressed_metrics = []
                    for key, limit in limits.items():
                        if key not in after:
                            regressed_metrics.append(key)
                        elif not before and after[key] > limit:
                            regressed_metrics.append(key)
                        elif key in before:
                            previous = before[key]
                            boundary = max(limit, 1.15 * previous) if previous <= limit else 1.35 * previous
                            if after[key] > boundary:
                                regressed_metrics.append(key)
                    item["regressed_metrics"] = regressed_metrics
                    if not after or regressed_metrics:
                        regressions.append(group)
        return pairs, anchors, sorted(set(regressions))

    def _activate_trained_model(self, context: StageContext) -> StageOutcome:
        """Check and publish a trained model, with optional test diagnostics."""

        candidate = context.artifacts["candidate_model"]
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise WorkflowIterationError("trained candidate model is missing or empty")
        candidate_sha256 = file_sha256(candidate)
        training_input = context.artifacts["model_training_set"]
        lineage = json.loads(
            context.artifacts["model_lineage"].read_text(encoding="utf-8")
        )
        if (
            lineage.get("candidate_model_sha256") != candidate_sha256
            or lineage.get("training_dataset_sha256")
            != file_sha256(training_input)
        ):
            raise WorkflowIterationError(
                "trained model has inconsistent lineage"
            )

        parent = context.artifacts.get("parent_model")
        prior_path = context.previous_artifacts.get("active_model_lineage")
        prior = json.loads(prior_path.read_text()) if prior_path else {}
        pairs, anchors, regressions = self._model_pairs(
            context, parent, candidate, prior.get("training_generation", 0))
        previous_rollbacks = prior.get("consecutive_rollbacks", int(prior.get("candidate_activation_accepted") is False))
        rollback_count = previous_rollbacks + 1 if regressions else 0
        activation_diagnosis = None
        if regressions and any(not item["before"] for item in (*anchors.values(), *pairs.values())):
            activation_diagnosis = "Candidate failed activation and the fallback model has invalid paired predictions."
        elif rollback_count >= 2:
            activation_diagnosis = "Two consecutive candidates failed activation on paired labels."
        activation_status = {
            "consecutive_rollbacks": rollback_count,
            "activation_diagnosis": activation_diagnosis,
            "attempted_training_settings_sha256": lineage.get("training_settings_sha256"),
        }
        active_checkpoint = context.artifacts.get("candidate_checkpoint")
        if regressions:
            candidate = parent
            candidate_sha256 = file_sha256(candidate)
            training_input = context.previous_artifacts["model_training_set"]
            active_checkpoint = context.previous_artifacts.get("activated_checkpoint")
            if file_sha256(training_input) != prior["training_dataset_sha256"]:
                raise WorkflowIterationError("anchor rollback dataset does not match the parent lineage")

        options = self.config.get("evaluation", {})
        thresholds = dict(options.get("max_rmse", {}))
        evaluation, validation = self._validation_diagnostic(candidate, training_input)
        metrics = dict(evaluation.metrics) if evaluation is not None else {}
        validation_accepted = validation["validation_accepted"]
        evaluated_count = validation["evaluated_count"]
        spin_count = validation["spin_frame_count"]
        accepted = not regressions or context.generation_kind != "finalization"
        active_lineage = {
            **lineage,
            **activation_status,
            "trained_on_generation_input": not regressions,
            **({key: prior[key] for key in ("training_generation", "training_dataset_sha256",
                "training_count", "training_settings_sha256", "checkpoint_sha256")} if regressions else {}),
            "active_model_sha256": candidate_sha256,
            "candidate_activation_accepted": not regressions,
            "activation_basis": (
                "paired prediction check failed; parent retained" if regressions else
                "verified reuse of the previous active model" if lineage.get("model_reused")
                else "successful training; optional test is diagnostic only"
            ),
            "validation_accepted": validation_accepted,
        }
        evaluation_record = {
            **validation,
            "version": 1,
            "generation": context.generation,
            "generation_kind": context.generation_kind,
            "model_sha256": candidate_sha256,
            "training_dataset_sha256": file_sha256(training_input),
            "metrics": metrics,
            **activation_status,
            "failure_pairs": pairs, "anchors": anchors, "regressed_scenarios": regressions,
            "model_improved": bool(
                lineage.get("parent_model_sha256") != candidate_sha256
            ),
            "validation_accepted": validation_accepted,
            "evaluated_count": evaluated_count,
        }
        artifacts: dict[str, Path] = {
            "model": candidate,
            "activated_model": candidate,
            "active_model_lineage": atomic_write_json(
                context.work_dir / "active-model-lineage.json", active_lineage
            ),
            "model_evaluation": atomic_write_json(
                context.work_dir / "model-evaluation.json", evaluation_record
            ),
        }
        if active_checkpoint is not None:
            artifacts["activated_checkpoint"] = active_checkpoint
        if regressions:
            artifacts["model_training_set"] = training_input
        signals = {
            **validation,
            **metrics,
            "prediction_metric_basis": _PREDICTION_METRIC_BASIS,
            "accepted": bool(accepted),
            "regressed_scenarios": regressions,
            **activation_status,
            "active_training_count": active_lineage.get("training_count"),
            "generation_kind": context.generation_kind,
            "evaluation_configured": self.evaluation_configured,
            "validation_accepted": validation_accepted,
            "evaluated_count": evaluated_count,
            "spin_frame_count": spin_count,
            "active_model_sha256": candidate_sha256,
            "model_training_set_sha256": file_sha256(training_input),
            "workflow_converged": context.generation_kind == "finalization"
            and accepted and context.stage_sequence != ACTIVE_LEARNING_FINALIZATION_STAGES,
            "generation_disposition": (
                "finalize" if context.generation_kind == "finalization" else None
            ),
            "finalization_pending": False,
        }
        if context.generation_kind == "finalization":
            artifacts["training_set"] = training_input
            if context.stage_sequence != ACTIVE_LEARNING_FINALIZATION_STAGES:
                artifacts["signals"] = atomic_write_json(context.work_dir / "signals.json", signals)
        report = build_evaluation_report(
            context.work_dir,
            metrics=metrics,
            thresholds=thresholds,
        )
        artifacts["evaluation_report"] = report.report
        if report.chart is not None:
            artifacts["evaluation_chart"] = report.chart
        if evaluation is not None and evaluation.comparisons:
            parity = build_parity_report(
                context.work_dir,
                series=evaluation.comparisons,
                source={
                    "validation_name": (
                        self.validation.name if self.validation else None
                    ),
                    "candidate_model_sha256": candidate_sha256,
                    "evaluated_count": evaluated_count,
                    "evaluation_role": "diagnostic",
                    "validation_independent": validation["validation_independent"],
                    "validation_overlap_count": validation["validation_overlap_count"],
                },
            )
            artifacts["evaluation_parity_report"] = parity.report
            if parity.chart is not None:
                artifacts["evaluation_parity"] = parity.chart
        return StageOutcome(artifacts=artifacts, metrics=signals)

    def _acquisition_train(self, context: StageContext) -> StageOutcome:
        return self._adaptive_train(context)

    def _finalization_train(self, context: StageContext) -> StageOutcome:
        return self._adaptive_train(context)

    def _acquisition_evaluate(self, context: StageContext) -> StageOutcome:
        return self._activate_trained_model(context)

    def _finalization_evaluate(self, context: StageContext) -> StageOutcome:
        return self._activate_trained_model(context)

    def _acquisition_explore(self, context: StageContext) -> StageOutcome:
        return self._explore(context)

    _finalization_explore = _acquisition_explore

    def _acquisition_select(self, context: StageContext) -> StageOutcome:
        return self._select(context)

    def _acquisition_label(self, context: StageContext) -> StageOutcome:
        return self._label(context)

    def _acquisition_diagnose(self, context: StageContext) -> StageOutcome:
        return self._diagnose(context)

    def _train(self, context: StageContext) -> StageOutcome:
        if context.generation > 1:
            lineage_path = context.previous_artifacts.get(
                "active_model_lineage"
            )
            if lineage_path is None:
                raise WorkflowIterationError(
                    "the previous generation has no activated model lineage"
                )
            lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
            previous_model = context.previous_artifacts["activated_model"]
            if (
                lineage.get("generation") != context.generation - 1
                or lineage.get("active_model_sha256")
                != file_sha256(previous_model)
            ):
                raise WorkflowIterationError(
                    "the previous round did not publish a valid active model lineage"
                )
            artifacts = {
                "training_input": self._with_training_supplement(
                    context.previous_artifacts["training_set"], context.work_dir
                ),
                "model": previous_model,
            }
            if "activated_checkpoint" in context.previous_artifacts:
                artifacts["checkpoint"] = context.previous_artifacts[
                    "activated_checkpoint"
                ]
            frame_count = len(_read_frames(artifacts["training_input"]))
            return StageOutcome(
                artifacts=artifacts,
                metrics={
                    "backend": "reuse",
                    "training_count": frame_count,
                    "reused_previous_model": True,
                },
            )

        if self.initial_training is None:
            raise WorkflowIterationError(
                "train stage requires an initial training set"
            )
        training_input = self._with_training_supplement(self.initial_training, context.work_dir)
        result, frame_count, _ = self._execute_training(
            context,
            training_input=training_input,
            role="training",
            warm_start=None,
        )
        artifacts: dict[str, Path] = {
            "training_input": training_input,
            "model": result.best_model,
        }
        if result.final_model is not None:
            artifacts["final_model"] = result.final_model
        if result.checkpoint is not None:
            artifacts["checkpoint"] = result.checkpoint
        artifacts.update(
            {
                f"training_output_{name.replace('.', '_')}": path
                for name, path in result.outputs.items()
            }
        )
        return StageOutcome(
            artifacts=artifacts,
            metrics={
                "backend": result.backend,
                "training_count": frame_count,
                "reused_previous_model": False,
            },
        )

    def _route_history(self, route, prior, ladder):
        history = route.maturity_history(prior, ladder)
        if not history:
            return history
        health_hash = health_policy_hash(self.config)
        releases = self.config.get("_diagnosis_releases", {})
        scenarios = dict(history["scenarios"])
        for sid, record in history["scenarios"].items():
            state = record.get("diagnosis", {})
            if not state:
                continue
            baseline = state.get("baseline", {})
            source_ids = {e.get("scenario_id") for e in record["evidence"]}
            released = max(releases.get(sid, -1) for sid in source_ids | {record["scenario_id"]})
            changed = baseline and baseline["health_hash"] != health_hash
            if changed or (state.get("status") == "paused_for_diagnosis" and
                           released >= state["paused_generation"]):
                cleared = {"status", "baseline", "paused_generation", "reason", "novelty_extension"}
                scenarios[sid] = {**record, "diagnosis": {k: v for k, v in state.items() if k not in cleared}}
        return {**history, "scenarios": scenarios}

    @staticmethod
    def _check_sampling_model(context):
        path = context.artifacts.get("active_model_lineage")
        if path and (reason := json.loads(path.read_text()).get("activation_diagnosis")):
            raise WorkflowIterationError(reason + " Inspect train/model-evaluation.json before resampling.")

    def plan_explore_attempts(
        self, context: StageContext
    ) -> tuple[dict[str, Any], ...]:
        """Enumerate the complete MD frontier for the active model.

        The persistent controller uses these immutable identities to create
        one scheduler task per attempt.  Route progression remains the sole
        source of scientific conditions; execution concurrency is not part of
        this plan.
        """

        self._check_sampling_model(context)
        return self.sampling_frontier(
            context.plan,
            model_id=file_sha256(context.artifacts["model"]),
            previous_routes=_previous_routes(context.previous_artifacts),
            final_check=context.stage_sequence == ACTIVE_LEARNING_FINALIZATION_STAGES,
        )

    def sampling_frontier(
        self, plan: GenerationPlan, *, model_id: str, previous_routes: Mapping[str, Any],
        final_check: bool = False,
    ) -> tuple[dict[str, Any], ...]:
        """Plan the same independent trajectories for preparation and execution."""
        planned: list[dict[str, Any]] = []
        for route_index, route in enumerate(self.routes):
            ladder = self.scenario_ladders[route.route_id]
            route_history_record = previous_routes.get(route.route_id)
            route_history = self._route_history(route, route_history_record, ladder)
            structure_ids = sorted(
                {
                    structure_id(frame)
                    for path in route.structure_paths
                    for frame in _read_frames(path)
                    if self._sampling_structure_allowed(frame)
                }
            )
            attempts = ladder.schedule(
                structure_ids,
                route_id=route.route_id,
                route_fingerprint=route.fingerprint,
                template_sha256=route.template_sha256,
                pressure=float(route.conditions["pressure"]),
                generation=plan.generation,
                seed=plan.seed + route_index,
                limit=(
                    len(structure_ids)
                    * len(ladder.temperature_path)
                    * max(ladder.replicas.values())
                ),
                model_id=model_id,
                history=route_history,
                final_check=final_check,
            )
            planned.extend(
                {
                    "route_id": route.route_id,
                    "route_fingerprint": route.fingerprint,
                    "attempt_id": attempt.attempt_id,
                    "structure_id": attempt.structure_id,
                    "temperature": attempt.temperature,
                    "steps": attempt.steps,
                    "target_level": attempt.target_level,
                    "replica": attempt.replica,
                }
                for attempt in attempts
            )
        return tuple(
            sorted(
                planned,
                key=lambda item: (
                    item["route_id"],
                    item["attempt_id"],
                ),
            )
        )

    def _explore(self, context: StageContext) -> StageOutcome:
        self._check_sampling_model(context)
        options = self.config.get("md", {})
        sampling = self.config.get("sampling", {})
        candidate_pool = sampling.get("candidate_pool", {})
        backend = str(options.get("backend", "lammps"))
        regular_minimum = regular_batch_minimum(context.plan.max_selected)
        previous_route_histories = _previous_routes(context.previous_artifacts)

        model_id = file_sha256(context.artifacts["model"])
        requested_md_runs = 0
        available_md_runs = 0
        route_plans: list[dict[str, Any]] = []
        groups: list[tuple[str, list[Atoms]]] = []
        backend_details: set[str] = set()
        source_metadata: dict[str, dict[str, Any]] = {}
        attempt_results: list[dict[str, Any]] = []
        unique_candidate_ids: set[str] = set()
        route_metrics: list[dict[str, Any]] = []
        requested_attempt_ids = {
            str(item)
            for item in context.stage_input.get("attempt_ids", [])
        }

        for route_index, route in enumerate(self.routes):
            ladder = self.scenario_ladders[route.route_id]
            route_history_record = previous_route_histories.get(route.route_id)
            route_history = self._route_history(route, route_history_record, ladder)

            route_structures = [
                frame
                for path in route.structure_paths
                for frame in _read_frames(path)
                if self._sampling_structure_allowed(frame)
            ]
            structure_by_id = {
                structure_id(atoms): atoms for atoms in route_structures
            }
            ordered_structure_ids = sorted(structure_by_id)
            pressure = float(route.conditions["pressure"])
            maximum_frontier = (
                len(ordered_structure_ids)
                * len(ladder.temperature_path)
                * max(ladder.replicas.values())
            )
            available_attempts = ladder.schedule(
                ordered_structure_ids,
                route_id=route.route_id,
                route_fingerprint=route.fingerprint,
                template_sha256=route.template_sha256,
                pressure=pressure,
                generation=context.generation,
                seed=context.plan.seed + route_index,
                limit=maximum_frontier,
                model_id=model_id,
                history=route_history, final_check=context.stage_sequence == ACTIVE_LEARNING_FINALIZATION_STAGES,
            )
            if requested_attempt_ids:
                available_attempts = [
                    attempt
                    for attempt in available_attempts
                    if attempt.attempt_id in requested_attempt_ids
                ]
            from .workflow import _md_timestep_ps
            timing = _md_timestep_ps({"template_path": route.template_path}, backend=backend,
                                     base_dir=self.base_dir)
            requested_md_runs += len(available_attempts)
            available_md_runs += len(available_attempts)
            executed_attempts = []
            for attempt in available_attempts:
                executed_attempts.append(attempt)
                atoms = structure_by_id[attempt.structure_id]
                source = (
                    f"g{context.generation}-{route.route_id}-"
                    f"s{attempt.structure_id[:8]}-T{attempt.temperature:g}-"
                    f"P{pressure:g}-r{attempt.replica}-"
                    f"{attempt.attempt_id[:8]}"
                )
                run_dir = (
                    context.work_dir
                    if context.flat_output and len(available_attempts) == 1
                    else context.work_dir / "calculations" / source
                )
                request = MdRequest(
                    atoms=atoms.copy(),
                    model_file=context.artifacts["model"],
                    output_dir=run_dir,
                    output_file=run_dir / "trajectory.xyz",
                    temperature=attempt.temperature,
                    steps=attempt.steps,
                    seed=attempt.seed,
                    pressure=pressure,
                    replica=attempt.replica,
                    route_id=route.route_id,
                    route_fingerprint=route.fingerprint,
                    spin=bool(options.get("spin", False)),
                    spin_temperature=float(attempt.temperature)
                    if options.get("spin", False)
                    else None,
                    template_path=route.template_path,
                    inference_backend=str(
                        options.get("inference_backend", "auto")
                    ),
                    lmp_command=os.environ.get(
                        "NEPTRAIN_LMP_COMMAND", "lmp"
                    ),
                    mpiexec=os.environ.get(
                        "NEPTRAIN_MPIEXEC", "mpirun"
                    ),
                    mpi_ranks=int(
                        context.stage_input.get(
                            "mpi_ranks", os.environ.get("SLURM_CPUS_PER_TASK", "1")
                        )
                    ),
                    pre_failure_frames=int(
                        candidate_pool.get("pre_failure_frames", 2)
                    ),
                    bad_tail_frames=int(
                        candidate_pool.get("bad_tail_frames", 1)
                    ),
                    health=dict(candidate_pool.get("health") or {}),
                )
                base_result = {
                    "source_id": source,
                    "calculation_dir": f"generations/{context.generation:04d}/explore/calculations/{source}",
                    "route_id": route.route_id,
                    "route_fingerprint": route.fingerprint,
                    "template_sha256": route.template_sha256,
                    "structure_hash": attempt.structure_hash,
                    "scenario_id": attempt.scenario_id,
                    "scenario_attempt_id": attempt.attempt_id,
                    "seed": attempt.seed,
                    "replica": attempt.replica,
                    "temperature": attempt.temperature,
                    "pressure": pressure,
                    "sampling_model_sha256": model_id,
                }
                try:
                    result = self.runtime.md(request, backend)
                except MdError as error:
                    attempt_results.append(
                        {
                            **base_result,
                            "completed": False,
                            "usable_frames": 0,
                            "window_counts": {},
                            "last_step": None,
                            "trajectory_available": request.output_file.is_file(),
                            "failure_code": "md_error",
                            "failure_reason": str(error),
                        }
                    )
                    continue
                run_frames = _read_frames(result.trajectory)
                window_counts = {
                    window: sum(
                        str(frame.info.get("md_window", "stable_prefix"))
                        == window
                        for frame in run_frames
                    )
                    for window in (
                        "stable_prefix",
                        "pre_failure",
                        "recovered",
                        "spin_filtered",
                        "bad_tail",
                    )
                }
                window_counts = {
                    key: count
                    for key, count in window_counts.items()
                    if count
                }
                usable_frames = [
                    frame
                    for frame in run_frames
                    if frame.info.get("md_window", "stable_prefix")
                    not in {"bad_tail", "spin_filtered"}
                ]
                usable_frames.sort(
                    key=lambda frame: (
                        0
                        if frame.info.get("md_window") == "pre_failure"
                        else 1,
                        int(
                            frame.info.get(
                                "md_step",
                                frame.info.get("lammps_step", 0),
                            )
                        ),
                    )
                )
                if usable_frames:
                    groups.append((source, usable_frames))
                    unique_candidate_ids.update(
                        f"{route.fingerprint}:{structure_id(frame)}"
                        for frame in usable_frames
                    )
                source_metadata[source] = {
                    **base_result,
                    "structure_id": attempt.structure_id,
                    "maturity_target": attempt.target_level,
                    "needs_label": attempt.needs_label,
                    "md_steps": attempt.steps,
                    "completed": bool(result.completed),
                    "failure_code": result.failure_code,
                }
                backend_details.add(
                    result.inference_backend or result.backend
                )
                health_summary = (
                    json.loads(
                        result.health_report.read_text(encoding="utf-8")
                    )
                    if result.health_report is not None
                    else None
                )
                sample_steps = [int(f.info.get("md_step", f.info.get("lammps_step", 0))) for f in run_frames]
                intervals = np.diff(sample_steps)
                attempt_results.append(
                    {
                        **base_result,
                        "dump_interval": int(np.median(intervals[intervals > 0])) if (intervals > 0).any() else None,
                        "timestep_ps": timing,
                        "completed": bool(result.completed),
                        "usable_frames": len(usable_frames),
                        "window_counts": window_counts,
                        "trajectory_available": request.output_file.is_file(),
                        "last_step": result.last_step,
                        "failure_code": result.failure_code,
                        "failure_reason": result.failure_reason,
                        "health_report": str(result.health_report)
                        if result.health_report is not None
                        else None,
                        "health": health_summary,
                    }
                )
            route_plans.append(
                {
                    "route_id": route.route_id,
                    "route_fingerprint": route.fingerprint,
                    "template_sha256": route.template_sha256,
                    "structure_ids": ordered_structure_ids,
                    "pressure": pressure,
                    "attempts": ladder.serialize(executed_attempts),
                    "completed": {
                        item["scenario_attempt_id"]: bool(item["completed"])
                        for item in attempt_results
                        if item["route_id"] == route.route_id
                    },
                }
            )
            route_metrics.append(
                {
                    "route_id": route.route_id,
                    "route_fingerprint": route.fingerprint,
                    "template_sha256": route.template_sha256,
                    "structure_count": len(ordered_structure_ids),
                    "available_attempts": len(available_attempts),
                    "scheduled_attempts": len(executed_attempts),
                    "temperatures": list(ladder.temperature_path),
                    "pressure": pressure,
                }
            )

        if context.stage_sequence == ACTIVE_LEARNING_FINALIZATION_STAGES:
            return self._final_checks(context, attempt_results, route_plans, model_id)

        candidates = [
            (source, frame_index, frame)
            for source, frames in groups
            for frame_index, frame in enumerate(frames)
        ]
        if not candidates:
            failed = sum(not item["completed"] for item in attempt_results)
            if context.stage_input.get("allow_empty", False):
                return StageOutcome(
                    artifacts={
                        "md_attempts": atomic_write_json(
                            context.work_dir / "md-attempts.json",
                            {
                                "version": 2,
                                "model_sha256": model_id,
                                "routes": route_metrics,
                                "attempts": attempt_results,
                            },
                        ),
                        "scenario_plan": atomic_write_json(
                            context.work_dir / "scenario-plan.json",
                            {
                                "version": 3,
                                "model_id": model_id,
                                "routes": route_plans,
                            },
                        ),
                    },
                    metrics={
                        "candidate_count": 0,
                        "scheduled_source_count": len(attempt_results),
                        "trajectory_health": _md_health_summary(attempt_results),
                        "completed_source_count": 0,
                        "failed_source_count": failed,
                        "routes": route_metrics,
                    },
                )
            raise WorkflowIterationError(
                "MD exploration produced no safe candidate frames "
                f"across {len(attempt_results)} attempts ({failed} failed)"
            )
        output_frames = []
        for source, frame_index, frame in candidates:
            copied = frame.copy()
            metadata = source_metadata[source]
            copied.info.update(
                generation=context.generation,
                source_id=source,
                temperature=metadata["temperature"],
                pressure=metadata["pressure"],
                frame_step=int(
                    frame.info.get(
                        "md_step",
                        frame.info.get("lammps_step", frame_index),
                    )
                ),
                scenario_structure_id=metadata["structure_id"],
                structure_hash=metadata["structure_hash"],
                md_steps=metadata["md_steps"],
                md_seed=metadata["seed"],
                md_completed=metadata["completed"],
                route_id=metadata["route_id"],
                route_fingerprint=metadata["route_fingerprint"],
                template_sha256=metadata["template_sha256"],
                sampling_model_sha256=model_id,
            )
            if metadata["failure_code"] is not None:
                copied.info["md_failure_code"] = metadata["failure_code"]
            if metadata["scenario_id"] is not None:
                copied.info.update(
                    scenario_id=metadata["scenario_id"],
                    scenario_needs_label=metadata["needs_label"],
                    scenario_attempt_id=metadata["scenario_attempt_id"],
                    maturity_target=metadata["maturity_target"],
                    scenario_replica=metadata["replica"],
                )
            output_frames.append(copied)
        output = context.work_dir / "candidates.xyz"
        pool_manifest_path = context.work_dir / "candidate-pool.json"
        failed_md_runs = sum(
            not bool(item["completed"]) for item in attempt_results
        )
        try:
            pool_manifest = write_candidate_pool(
                output,
                pool_manifest_path,
                output_frames,
                generation=context.generation,
                model_path=context.artifacts["model"],
                requested_md_runs=requested_md_runs,
                available_md_runs=available_md_runs,
                scheduled_md_runs=len(attempt_results),
                failed_md_runs=failed_md_runs,
            )
        except CandidatePoolError as error:
            raise WorkflowIterationError(str(error)) from error
        artifacts = {
            "candidates": output,
            "candidate_pool_manifest": pool_manifest_path,
            "md_attempts": atomic_write_json(
                context.work_dir / "md-attempts.json",
                {
                    "version": 2,
                    "model_sha256": model_id,
                    "routes": route_metrics,
                    "attempts": attempt_results,
                },
            ),
        }
        scenario_plan = atomic_write_json(
            context.work_dir / "scenario-plan.json",
            {
                "version": 3,
                "model_id": model_id,
                "routes": route_plans,
            },
        )
        artifacts["scenario_plan"] = scenario_plan
        return StageOutcome(
            artifacts=artifacts,
            metrics={
                "backend": backend,
                "inference_backends": sorted(backend_details),
                "candidate_count": len(output_frames),
                "unique_candidate_count": len(unique_candidate_ids),
                "regular_batch_minimum": regular_minimum,
                "sampling_model_sha256": pool_manifest.model_sha256,
                "route_fingerprints": dict(
                    pool_manifest.route_fingerprints
                ),
                "source_count": len(groups),
                "scheduled_source_count": len(attempt_results),
                "trajectory_health": _md_health_summary(attempt_results),
                "completed_source_count": sum(
                    bool(item["completed"]) for item in attempt_results
                ),
                "failed_source_count": sum(
                    not bool(item["completed"]) for item in attempt_results
                ),
                "routes": route_metrics,
                "candidate_counts_by_window": {
                    window: sum(
                        frame.info.get("md_window", "stable_prefix") == window
                        for frame in output_frames
                    )
                    for window in ("stable_prefix", "pre_failure", "recovered")
                    if any(
                        frame.info.get("md_window", "stable_prefix") == window
                        for frame in output_frames
                    )
                },
                "scenario_steps": sorted(
                    {
                        int(attempt["steps"])
                        for route_plan in route_plans
                        for attempt in route_plan["attempts"]
                    }
                ),
                "scenario_temperatures": sorted(
                    {
                        float(attempt["temperature"])
                        for route_plan in route_plans
                        for attempt in route_plan["attempts"]
                    }
                ),
                "scenario_temperatures_by_route": {
                    str(route_plan["route_id"]): sorted(
                        {
                            float(attempt["temperature"])
                            for attempt in route_plan["attempts"]
                        }
                    )
                    for route_plan in route_plans
                },
                "scenario_targets": sorted(
                    {
                        str(attempt["target_level"])
                        for route_plan in route_plans
                        for attempt in route_plan["attempts"]
                    }
                ),
            },
        )

    def _final_checks(self, context, attempts, plans, model_id):
        steps = {a["attempt_id"]: a["steps"] for route in plans for a in route["attempts"]}
        previous = _previous_routes(context.previous_artifacts)
        histories = {}
        for route in self.routes:
            history = self._route_history(route, previous.get(route.route_id), self.scenario_ladders[route.route_id])
            histories[route.route_id] = (history or {}).get("scenarios", {})
        checks = []
        for attempt in attempts:
            route_id = attempt["route_id"]
            ladder = self.scenario_ladders[route_id]
            record = histories[route_id].get(attempt["scenario_id"], {})
            historical_model, replicas = ladder.production_proof(record)
            policy = previous.get(route_id, {}).get("production_status", {})
            required = policy.get("minimum_successful_replicas", ladder.replicas["production_ready"])
            certified = replicas >= required
            directory = attempt.get("calculation_dir")
            checks.append({
                **{k: attempt.get(k) for k in ("scenario_id", "scenario_attempt_id", "route_id",
                   "structure_hash", "temperature", "pressure", "seed", "completed", "last_step", "failure_reason")},
                "requested_steps": steps[attempt["scenario_attempt_id"]],
                "historical_model_sha256": historical_model if certified else None,
                "historical_steps": ladder.steps["production_ready"] if certified else None,
                "current_model_sha256": model_id, "current_check_kind": "short_canary",
                "current_full_duration_md_replicas": ladder.full_duration_md_replicas(record, model_id),
                "current_full_duration_md_required": required,
                "historical_replicas": replicas,
                "historical_required_replicas": required,
                "calculation_dir": directory,
                "trajectory": f"{directory}/trajectory.xyz" if directory and attempt.get("trajectory_available") else None,
            })
        passed = bool(checks) and all(a["completed"] for a in checks)
        lineage = context.artifacts.get("active_model_lineage")
        if lineage and not json.loads(lineage.read_text())["candidate_activation_accepted"]:
            passed = False
        metrics = {"accepted": passed, "workflow_converged": passed, "active_model_sha256": model_id,
                   "generation_kind": "finalization", "generation_disposition": "finalize", "final_model_checks": checks}
        report = context.work_dir / "final-model-checks.md"
        report.write_text("\n".join(["# Final model MD checks", "", f"Model: {model_id}",
                                     f"Accepted: {passed}", "", *final_check_lines(checks)]) + "\n",
                          encoding="utf-8")
        return StageOutcome({
            "final_check_report": report,
            "signals": atomic_write_json(context.work_dir / "final-model-checks.json", metrics),
            "md_attempts": atomic_write_json(context.work_dir / "md-attempts.json",
                                            {"attempts": attempts, "model_sha256": model_id, "routes": []}),
            "scenario_plan": atomic_write_json(context.work_dir / "scenario-plan.json",
                                              {"version": 3, "routes": plans, "model_id": model_id}),
        }, metrics)

    def merge_explore_outcomes(
        self,
        context: StageContext,
        outcomes: Sequence[StageOutcome],
    ) -> StageOutcome:
        """Merge independently scheduled MD attempts into one explore stage."""

        frames: list[Atoms] = []
        attempts: list[dict[str, Any]] = []
        route_metric_parts: dict[str, list[dict[str, Any]]] = {}
        route_plan_parts: dict[str, list[dict[str, Any]]] = {}
        model_id = file_sha256(context.artifacts["model"])
        for outcome in outcomes:
            candidate_path = outcome.artifacts.get("candidates")
            if candidate_path is not None:
                frames.extend(_read_frames(candidate_path))
            attempts_path = outcome.artifacts.get("md_attempts")
            if attempts_path is None:
                raise WorkflowIterationError(
                    "MD attempt result is missing md_attempts provenance"
                )
            attempt_value = json.loads(
                attempts_path.read_text(encoding="utf-8")
            )
            if attempt_value.get("model_sha256") != model_id:
                raise WorkflowIterationError(
                    "MD wave mixed results from different sampling models"
                )
            attempts.extend(attempt_value.get("attempts", []))
            for item in attempt_value.get("routes", []):
                route_metric_parts.setdefault(
                    str(item["route_id"]), []
                ).append(item)
            scenario_path = outcome.artifacts.get("scenario_plan")
            if scenario_path is None:
                raise WorkflowIterationError(
                    "MD attempt result is missing scenario provenance"
                )
            scenario_value = json.loads(
                scenario_path.read_text(encoding="utf-8")
            )
            if scenario_value.get("model_id") != model_id:
                raise WorkflowIterationError(
                    "MD wave scenario plan belongs to another model"
                )
            for item in scenario_value.get("routes", []):
                route_plan_parts.setdefault(
                    str(item["route_id"]), []
                ).append(item)
        if context.stage_sequence == ACTIVE_LEARNING_FINALIZATION_STAGES:
            expected = {a["attempt_id"] for a in self.plan_explore_attempts(context)}
            observed = [a["scenario_attempt_id"] for a in attempts]
            if set(observed) != expected or len(observed) != len(expected):
                raise WorkflowIterationError("incomplete final-model canary wave")
            return self._final_checks(context, attempts,
                                      [p for parts in route_plan_parts.values() for p in parts], model_id)
        if not frames:
            failed = sum(not bool(item.get("completed")) for item in attempts)
            raise WorkflowIterationError(
                "MD exploration produced no safe candidate frames "
                f"across {len(attempts)} attempts ({failed} failed)"
            )

        output = context.work_dir / "candidates.xyz"
        pool_manifest_path = context.work_dir / "candidate-pool.json"
        failed_md_runs = sum(
            not bool(item.get("completed")) for item in attempts
        )
        pool_manifest = write_candidate_pool(
            output,
            pool_manifest_path,
            frames,
            generation=context.generation,
            model_path=context.artifacts["model"],
            requested_md_runs=len(outcomes),
            available_md_runs=len(outcomes),
            scheduled_md_runs=len(attempts),
            failed_md_runs=failed_md_runs,
        )

        route_metrics: list[dict[str, Any]] = []
        for route_id, parts in sorted(route_metric_parts.items()):
            first = parts[0]
            route_metrics.append(
                {
                    **first,
                    "available_attempts": sum(
                        int(item.get("available_attempts", 0))
                        for item in parts
                    ),
                    "scheduled_attempts": sum(
                        int(item.get("scheduled_attempts", 0))
                        for item in parts
                    ),
                }
            )
        route_plans: list[dict[str, Any]] = []
        for route_id, parts in sorted(route_plan_parts.items()):
            first = parts[0]
            route_plans.append(
                {
                    **first,
                    "structure_ids": sorted(
                        {
                            value
                            for item in parts
                            for value in item.get("structure_ids", [])
                        }
                    ),
                    "attempts": [
                        value
                        for item in parts
                        for value in item.get("attempts", [])
                    ],
                    "completed": {
                        key: value
                        for item in parts
                        for key, value in item.get("completed", {}).items()
                    },
                }
            )
        artifacts = {
            "candidates": output,
            "candidate_pool_manifest": pool_manifest_path,
            "md_attempts": atomic_write_json(
                context.work_dir / "md-attempts.json",
                {
                    "version": 2,
                    "model_sha256": model_id,
                    "routes": route_metrics,
                    "attempts": attempts,
                },
            ),
            "scenario_plan": atomic_write_json(
                context.work_dir / "scenario-plan.json",
                {
                    "version": 3,
                    "model_id": model_id,
                    "routes": route_plans,
                },
            ),
        }
        return StageOutcome(
            artifacts=artifacts,
            metrics={
                "backend": str(self.config.get("md", {}).get("backend", "lammps")),
                "candidate_count": len(frames),
                "unique_candidate_count": len(
                    {
                        (
                            str(frame.info.get("route_fingerprint", "")),
                            structure_id(frame),
                        )
                        for frame in frames
                    }
                ),
                "regular_batch_minimum": regular_batch_minimum(
                    context.plan.max_selected
                ),
                "sampling_model_sha256": pool_manifest.model_sha256,
                "route_fingerprints": dict(
                    pool_manifest.route_fingerprints
                ),
                "scheduled_source_count": len(attempts),
                "trajectory_health": _md_health_summary(attempts),
                "completed_source_count": sum(
                    bool(item.get("completed")) for item in attempts
                ),
                "failed_source_count": failed_md_runs,
                "routes": route_metrics,
                "md_wave_task_count": len(outcomes),
                "scenario_steps": sorted(
                    {
                        int(attempt["steps"])
                        for route_plan in route_plans
                        for attempt in route_plan["attempts"]
                    }
                ),
                "scenario_temperatures": sorted(
                    {
                        float(attempt["temperature"])
                        for route_plan in route_plans
                        for attempt in route_plan["attempts"]
                    }
                ),
                "scenario_temperatures_by_route": {
                    str(route_plan["route_id"]): sorted(
                        {
                            float(attempt["temperature"])
                            for attempt in route_plan["attempts"]
                        }
                    )
                    for route_plan in route_plans
                },
                "scenario_targets": sorted(
                    {
                        str(attempt["target_level"])
                        for route_plan in route_plans
                        for attempt in route_plan["attempts"]
                    }
                ),
            },
        )

    def _select(self, context: StageContext) -> StageOutcome:
        all_candidates = _read_frames(context.artifacts["candidates"])
        try:
            pool_manifest = validate_candidate_pool(
                all_candidates,
                context.artifacts["candidate_pool_manifest"],
                generation=context.generation,
                model_path=context.artifacts["model"],
            )
        except CandidatePoolError as error:
            raise WorkflowIterationError(str(error)) from error
        attempts = []
        if "md_attempts" in context.artifacts:
            attempts = json.loads(
                context.artifacts["md_attempts"].read_text(encoding="utf-8")
            )["attempts"]
            failed_count = sum(
                not bool(item["completed"]) for item in attempts
            )
        else:
            failed_count = int(
                any(not bool(frame.info.get("md_completed", True)) for frame in all_candidates)
            )
        candidates = list(all_candidates)
        training = _read_frames(context.artifacts["training_input"])
        descriptor_reduction = self.config["sampling"]["selection"].get(
            "descriptor_reduction", GLOBAL_MEAN
        )
        training_elements = descriptor_elements(training)
        labeling = self.config.get("labeling", {})
        dft_backend = labeling.get("backend") in {"vasp", "abacus"}
        protocol = dft_protocol_id(labeling, self.base_dir) if dft_backend else None
        compatible = [i for i, frame in enumerate(training)
                      if not dft_backend or compatible_dft_reference(frame, labeling["backend"], protocol)]
        known_ids = known_labeled_structure_ids(training[i] for i in compatible)
        all_ids = [structure_id(f) for f in all_candidates]
        candidates = [f for key, f in zip(all_ids, all_candidates) if key not in known_ids]

        upfront = context.stage_input.get("select_extra_upfront", True)
        extra_budget = context.plan.max_extra_selected if dft_backend and upfront else 0
        element_quotas = self.config["sampling"]["selection"].get("element_count_quotas")

        def pool_counts(frames):
            budgets = regular_pool_budgets(element_quotas, context.plan.max_selected)
            if not budgets:
                return {}
            pools = {k: {"regular_quota": q, "regular_selected": 0, "extra_selected": 0}
                     for k, q in budgets.items()}
            for i, frame in enumerate(frames):
                key = str(len(element_set(frame)))
                pool = pools[key if key in pools else "other"]
                pool["regular_selected" if i < context.plan.max_selected else "extra_selected"] += 1
            for pool in pools.values():
                delta = pool["regular_selected"] - pool["regular_quota"]
                pool["released"] = max(0, -delta)
                pool["received"] = max(0, delta)
            return {"element_count_pools": pools}

        def coverage_artifacts(basis, references, threshold, elements):
            if not dft_backend:
                return {}
            if basis is not None:
                missing = {k: f for k, f in zip(all_ids, all_candidates) if k not in basis}
                if missing:
                    extra = _structure_descriptors(self.runtime, context.artifacts["model"], list(missing.values()),
                                                   reduction=descriptor_reduction, elements=elements)
                    basis.update(zip(missing, extra, strict=True))
            seeds = {(route.fingerprint, structure_id(f)): f for route in self.routes
                     for p in route.structure_paths for f in _read_frames(p)}
            cache = build_coverage(context.work_dir / "trajectory-coverage.npz", all_candidates, all_ids, basis,
                                   training, references, seeds, model=pool_manifest.model_sha256,
                                   threshold=threshold, backend=labeling["backend"], protocol=protocol,
                                   offsets=extxyz_offsets(context.artifacts["candidates"])
                                   if context.plan.max_extra_selected and not upfront else ())
            return {"coverage_features": cache}

        def trajectory_gaps(coverage):
            state = TrajectoryCoverage(coverage["coverage_features"], model=pool_manifest.model_sha256)
            missing = {aid for aid, rows in state.attempts.items() if not state.summary(rows)["covered"]}
            identified = set(state.attempts)
            for attempt in attempts:
                aid = attempt.get("scenario_attempt_id")
                if aid:
                    identified.add(aid)
                    rows = state.attempts.get(aid, ())
                    if not len(rows) or attempt.get("usable_frames", len(rows)) != len(rows):
                        missing.add(aid)
            all_identified = len(identified) == pool_manifest.scheduled_md_runs and all(state.attempt)
            return missing, all_identified

        def empty_selection(coverage, remaining, completion_threshold, gaps=None):
            if not dft_backend:
                return {"batch_kind": "coverage_complete" if remaining <= completion_threshold else "no_novel_candidates"}
            missing, all_identified = trajectory_gaps(coverage) if gaps is None else gaps
            complete = all_identified and not missing
            if not all_identified:
                reason = "No novel candidates. Trajectory identities are incomplete; DFT coverage could not be verified."
            elif missing:
                reason = (
                    "No candidate exceeded the selection threshold. "
                    f"Trajectories with insufficient compatible DFT label coverage: {len(missing)}."
                )
            else:
                reason = "No novel candidates. All sampled trajectories have compatible DFT label coverage."
            return {
                "batch_kind": "coverage_complete" if complete else "no_novel_candidates",
                "uncovered_trajectory_count": len(missing) if all_identified else None,
                "selection_reason": reason,
            }

        if not candidates:
            coverage = coverage_artifacts(None, None, 0., training_elements)
            batch = empty_selection(coverage, 0., 0.)
            selected_path = context.work_dir / "selected-input.xyz"
            selected_path.touch()
            result_path = atomic_write_json(
                context.work_dir / "selection-result.json",
                {
                    "selected_indices": [],
                    **pool_counts([]),
                    **({"base_count": 0, "extra_count": 0} if extra_budget else {}),
                    "selected_ids": [],
                    "selected_novelty": [],
                    "counts_by_stratum": {},
                    "remaining_novelty_by_stratum": {},
                    "remaining_novelty_by_condition": {},
                    "dft_protocol_sha256": protocol,
                    "remaining_novelty": 0.0,
                    "groups": [],
                    "generation": context.generation,
                    "sampling_model_sha256": pool_manifest.model_sha256,
                    "route_fingerprints": dict(
                        pool_manifest.route_fingerprints
                    ),
                    "batch_ready": False,
                    **batch,
                    "regular_minimum": regular_batch_minimum(
                        context.plan.max_selected
                    ),
                    "novelty_mode": "auto"
                    if self.config["sampling"]["selection"].get(
                        "novelty", "auto"
                    )
                    == "auto"
                    else "explicit",
                    "descriptor_reduction": descriptor_reduction,
                    "descriptor_elements": list(training_elements),
                    "resolved_selection_novelty_threshold": 0.0,
                    "resolved_completion_coverage_threshold": 0.0,
                },
            )
            pca = build_selection_pca_report(
                context.work_dir,
                descriptors=np.empty((0, 0)),
                selected_indices=[],
                candidate_ids=[],
                source={
                    "generation": context.generation,
                    "model_sha256": pool_manifest.model_sha256,
                },
            )
            return StageOutcome(
                artifacts={
                    **coverage,
                    "selection_pca_report": pca.report,
                    "selected_input": selected_path,
                    "selection_result": result_path,
                },
                metrics={
                    "candidate_count_before_deduplication": len(all_candidates),
                    "candidate_count_after_deduplication": 0,
                    "duplicate_candidate_count": 0,
                    "selected_count": 0,
                    "remaining_novelty": 0.0,
                    **({"base_count": 0, "extra_count": 0} if extra_budget else {}),
                    "configured_max_selected": context.plan.max_selected,
                    "regular_batch_minimum": regular_batch_minimum(
                        context.plan.max_selected
                    ),
                    "batch_ready": False,
                    **batch,
                    "sampling_model_sha256": pool_manifest.model_sha256,
                    "route_fingerprints": dict(pool_manifest.route_fingerprints),
                    "failed_md_attempt_count": failed_count,
                    "selection_novelty_threshold": 0.0,
                    "completion_coverage_threshold": 0.0,
                    "descriptor_reduction": descriptor_reduction,
                    "descriptor_elements": list(training_elements),
                    "novel_selected_count": 0,
                    "counts_by_stratum": {},
                    "fps_groups": [],
                },
            )
        def preference(frame: Atoms) -> tuple[str, ...]:
            return (
                "0" if frame.info.get("md_window") == "pre_failure" else "1",
                str(frame.info.get("route_fingerprint", "")),
                str(frame.info.get("route_id", "")),
                str(frame.info.get("temperature", "")),
                str(frame.info.get("pressure", "")),
                str(frame.info.get("source_id", "")),
                str(frame.info.get("scenario_attempt_id", "")),
            )

        unique_candidates: dict[str, Atoms] = {}
        for identifier, frame in zip(all_ids, all_candidates):
            if identifier in known_ids:
                continue
            route_fingerprint = str(frame.info.get("route_fingerprint", ""))
            if not route_fingerprint:
                raise WorkflowIterationError(
                    "candidate is missing its sampling route fingerprint"
                )
            current = unique_candidates.get(identifier)
            if current is None or preference(frame) < preference(current):
                # Labels depend on the physical input state, not on which
                # sampling route happened to encounter it.  Keep one stable
                # provenance representative so the label stage never receives
                # duplicate structures.
                unique_candidates[identifier] = frame
        duplicate_candidate_count = len(candidates) - len(unique_candidates)
        candidates = list(unique_candidates.values())
        candidate_ids = [
            f"{frame.info['route_fingerprint']}:{identifier}"
            for identifier, frame in unique_candidates.items()
        ]
        strata = []
        for frame in candidates:
            base = (
                f"R={frame.info['route_id']}|"
                f"T={float(frame.info['temperature']):g}|"
                f"P={float(frame.info['pressure']):g}"
            )
            if "md_window" in frame.info:
                base = f"W={frame.info['md_window']}|{base}"
            strata.append(base)
        elements = descriptor_elements([*candidates, *training])
        candidate_descriptors = _structure_descriptors(
            self.runtime,
            context.artifacts["model"],
            candidates,
            reduction=descriptor_reduction,
            elements=elements,
        )
        reference_descriptors = _structure_descriptors(
            self.runtime,
            context.artifacts["model"],
            training,
            reduction=descriptor_reduction,
            elements=elements,
        )
        novelty = self.config["sampling"]["selection"].get(
            "novelty", "auto"
        )
        adaptive = novelty == "auto"
        selection_threshold = (
            adaptive_novelty_threshold(
                candidates,
                candidate_descriptors,
                training,
                reference_descriptors,
            )
            if adaptive
            else context.plan.selection_novelty_threshold
        )
        completion_threshold = (
            selection_threshold
            if adaptive
            else context.plan.completion_coverage_threshold
        )
        if dft_backend and adaptive and len(compatible) != len(training):
            completion_threshold = adaptive_novelty_threshold(
                candidates, candidate_descriptors, [training[i] for i in compatible],
                reference_descriptors[np.asarray(compatible, dtype=int)],
            )
        coverage = coverage_artifacts(
            dict(zip(unique_candidates, candidate_descriptors, strict=True)),
            reference_descriptors, completion_threshold, elements,
        ) if dft_backend else {}
        extra_evidence = []
        gaps = trajectory_gaps(coverage) if extra_budget else None
        if gaps is not None:
            missing, _ = gaps
            for frame, stratum in zip(candidates, strata, strict=True):
                attempt = str(frame.info.get("scenario_attempt_id", ""))
                extra_evidence.append((_condition_stratum(stratum), attempt if attempt in missing else ""))
        result = hierarchical_farthest_point_sampling(
            candidates,
            candidate_descriptors,
            candidate_ids,
            strata,
            budget=context.plan.max_selected,
            element_count_quotas=element_quotas,
            extra_budget=extra_budget,
            extra_evidence=extra_evidence,
            min_novelty=selection_threshold,
            reference_structures=training,
            reference_descriptors=reference_descriptors,
            evidence_groups=[
                str(frame.info["scenario_attempt_id"]) if frame.info.get("scenario_needs_label") else ""
                for frame in candidates
            ],
        )
        selected = [candidates[index] for index in result.selected_indices]
        base_count = min(context.plan.max_selected, len(selected))
        counts = {"base_count": base_count, "extra_count": len(selected) - base_count} if extra_budget else {}
        selected_path = context.work_dir / "selected-input.xyz"
        if selected:
            write_extxyz(selected_path, selected)
        else:
            selected_path.touch()
        regular_minimum = regular_batch_minimum(context.plan.max_selected)
        emergency_minimum = min(8, context.plan.max_selected)
        emergency = failed_count > 0
        if not selected:
            batch = empty_selection(coverage, result.remaining_novelty, completion_threshold, gaps)
        elif len(selected) >= regular_minimum:
            batch = {"batch_kind": "regular"}
        elif emergency and len(selected) >= emergency_minimum:
            batch = {"batch_kind": "emergency"}
        else:
            batch = {"batch_kind": "novelty_flush"}
        remaining_by_condition: dict[str, float] = {}
        for stratum, value in result.remaining_novelty_by_stratum.items():
            condition = _condition_stratum(stratum)
            remaining_by_condition[condition] = max(
                remaining_by_condition.get(condition, 0.0),
                float(value),
            )
        result_path = atomic_write_json(
            context.work_dir / "selection-result.json",
            {
                "selected_indices": list(result.selected_indices),
                **pool_counts(selected),
                **counts,
                "dft_protocol_sha256": protocol,
                "selected_pre_failure_counts": {
                    key: len(batch) for key, batch in grouped_frames(
                        [f for f in selected if f.info.get("md_window") == "pre_failure"],
                        "scenario_attempt_id").items()
                },
                "novel_pre_failure_attempts": sorted({
                    str(f.info["scenario_attempt_id"]) for f, distance in zip(selected, result.selected_novelty)
                    if f.info.get("md_window") == "pre_failure" and f.info.get("scenario_attempt_id")
                    and distance > max(selection_threshold, completion_threshold)
                }),
                "selected_attempt_ids": sorted({
                    str(frame.info["scenario_attempt_id"])
                    for frame in selected if frame.info.get("scenario_attempt_id")
                }),
                "selected_ids": list(result.selected_ids),
                "selected_novelty": list(result.selected_novelty),
                "counts_by_stratum": dict(result.counts_by_stratum),
                "remaining_novelty_by_stratum": dict(
                    result.remaining_novelty_by_stratum
                ),
                "remaining_novelty_by_condition": dict(
                    sorted(remaining_by_condition.items())
                ),
                "remaining_novelty": result.remaining_novelty,
                "groups": [
                    {
                        **asdict(report),
                        "element_set": list(report.element_set),
                    }
                    for _, report in sorted(result.groups.items())
                ],
                "generation": context.generation,
                "sampling_model_sha256": pool_manifest.model_sha256,
                "route_fingerprints": dict(
                    pool_manifest.route_fingerprints
                ),
                "batch_ready": bool(selected),
                **batch,
                "regular_minimum": regular_minimum,
                "novelty_mode": "auto" if adaptive else "explicit",
                "descriptor_reduction": descriptor_reduction,
                "descriptor_elements": list(elements),
                "resolved_selection_novelty_threshold": (
                    selection_threshold
                ),
                "resolved_completion_coverage_threshold": (
                    completion_threshold
                ),
            },
        )
        pca = build_selection_pca_report(
            context.work_dir,
            descriptors=candidate_descriptors,
            selected_indices=result.selected_indices,
            candidate_ids=candidate_ids,
            source={
                "generation": context.generation,
                "model_sha256": pool_manifest.model_sha256,
                "descriptor_reduction": descriptor_reduction,
                "descriptor_elements": list(elements),
                "candidate_count_before_filtering": len(all_candidates),
            },
        )
        artifacts = {
            **coverage,
            "selected_input": selected_path,
            "selection_result": result_path,
            "selection_pca_report": pca.report,
        }
        if pca.chart is not None:
            artifacts["selection_pca"] = pca.chart
        return StageOutcome(
            artifacts=artifacts,
            metrics={
                "candidate_count_before_deduplication": len(all_candidates),
                "candidate_count_after_deduplication": len(candidates),
                "duplicate_candidate_count": duplicate_candidate_count,
                "selected_count": len(selected),
                **counts,
                "remaining_novelty": result.remaining_novelty,
                "configured_max_selected": context.plan.max_selected,
                "regular_batch_minimum": regular_minimum,
                "batch_ready": bool(selected),
                **batch,
                "sampling_model_sha256": pool_manifest.model_sha256,
                "route_fingerprints": dict(pool_manifest.route_fingerprints),
                "failed_md_attempt_count": failed_count,
                "selection_novelty_threshold": selection_threshold,
                "completion_coverage_threshold": completion_threshold,
                "novelty_mode": "auto" if adaptive else "explicit",
                "descriptor_reduction": descriptor_reduction,
                "descriptor_elements": list(elements),
                "novel_selected_count": sum(
                    value > selection_threshold for value in result.selected_novelty
                ),
                "counts_by_stratum": dict(result.counts_by_stratum),
                "remaining_novelty_by_condition": dict(
                    sorted(remaining_by_condition.items())
                ),
                "fps_groups": [
                    {
                        "element_set": list(report.element_set),
                        "candidate_count": report.candidate_count,
                        "reference_count": report.reference_count,
                        "initial_quota": report.initial_quota,
                        "selected_count": report.selected_count,
                        "remaining_novelty": report.remaining_novelty,
                        "remaining_novelty_by_stratum": dict(
                            report.remaining_novelty_by_stratum
                        ),
                    }
                    for _, report in sorted(result.groups.items())
                ],
            },
        )

    @staticmethod
    def dft_receipt(artifacts, *, backend, protocol=None):
        receipt = json.loads(artifacts["label_provenance"].read_text())
        path = artifacts["labeled"]
        if receipt.get("origin") == "no_novel_structures" and not path.stat().st_size:
            return {}
        if (
            receipt.get("origin") != "dft"
            or receipt.get("backend") != backend
            or (protocol and receipt.get("dft_protocol_sha256", protocol) != protocol)
            or file_sha256(path) != receipt.get("labels_sha256")
        ):
            raise WorkflowIterationError(
                "DFT coverage receipt does not match successful labels"
            )
        frames = _read_frames(path)
        validate_labeled_frames(frames)
        if any(
            not compatible_dft_reference(
                f,
                backend,
                protocol or receipt.get("dft_protocol_sha256"),
                receipt=receipt,
            )
            for f in frames
        ):
            raise WorkflowIterationError(
                "DFT label failed protocol or magnetic convergence checks"
            )
        ids = labeled_input_structure_ids(frames)
        if len(set(ids)) != len(ids) or ids != receipt.get("input_structure_ids"):
            raise WorkflowIterationError(
                "DFT coverage input IDs disagree with the label receipt"
            )
        return {
            key: str(f.info.get("scenario_attempt_id", ""))
            for key, f in zip(ids, frames)
        }

    @classmethod
    def _credited_coverage(cls, context, outcomes):
        selection = json.loads(context.artifacts["selection_result"].read_text())
        state = TrajectoryCoverage(
            context.artifacts["coverage_features"],
            model=selection["sampling_model_sha256"],
        )
        successes = {}
        for artifacts in outcomes:
            successes.update(
                cls.dft_receipt(
                    artifacts, backend=state.backend, protocol=state.protocol
                )
            )
        state.credit(successes)
        return state

    @staticmethod
    def next_label_wave(context, outcomes, *, extra_count):
        # A controller started before an in-place upgrade can still call this hook.
        return None

    def _label(self, context: StageContext) -> StageOutcome:
        if (
            not context.plan.max_extra_selected
            or "coverage_features" not in context.artifacts
        ):
            return self._label_batch(context)
        # Portable DFT array workers receive only their immutable input slice.
        requested = _read_frames(context.artifacts["selected_input"], allow_empty=True)
        selection = json.loads(context.artifacts["selection_result"].read_text())
        base_count = selection.get("base_count", len(requested))
        outcomes, successes, failures = [], [], []
        options = self.config["labeling"]
        size = options.get("structures_per_job", DEFAULT_STRUCTURES_PER_LABEL_JOB)
        protocol = dft_protocol_id(options, self.base_dir)
        for offset in range(0, len(requested), size):
            indices = list(range(offset, min(offset + size, len(requested))))
            frames = [requested[i] for i in indices]
            ids = [structure_id(f) for f in frames]
            key = canonical_sha256([protocol, ids])
            directory = context.work_dir / f"batch-{offset:06d}-{key[:12]}"
            directory.mkdir(exist_ok=True)
            artifacts = {
                "labeled": directory / "selected-labels.xyz",
                "label_provenance": directory / "label-provenance.json",
            }
            try:
                if artifacts["label_provenance"].exists():
                    if (
                        list(
                            self.dft_receipt(
                                artifacts,
                                backend=options["backend"],
                                protocol=protocol,
                            )
                        )
                        != ids
                    ):
                        raise WorkflowIterationError(
                            "previous label batch has different requested inputs"
                        )
                    outcome = StageOutcome(
                        artifacts, {"backend": options["backend"]}
                    )
                else:
                    source = directory / "selected-input.xyz"
                    write_extxyz(source, frames)
                    batch = replace(
                        context,
                        stage_dir=directory,
                        artifacts={**context.artifacts, "selected_input": source},
                    )
                    outcome = self._label_batch(batch)
                    self.dft_receipt(
                        outcome.artifacts,
                        backend=options["backend"],
                        protocol=protocol,
                    )
            except (RuntimeError, ScientificDataError) as error:
                failures.append({"frame_indices": indices, "detail": str(error)})
                continue
            outcomes.append(outcome)
            successes.extend(indices)
        if not requested:
            return self._label_batch(context)
        if not outcomes:
            atomic_write_json(
                context.work_dir / "label-failures.json", {"failures": failures}
            )
            raise WorkflowIterationError("all DFT label requests failed")
        return self.merge_label_outcomes(
            context,
            outcomes,
            base_count=base_count,
            successful_frame_indices=successes,
            failures=failures,
        )

    def _label_batch(self, context: StageContext) -> StageOutcome:
        options = self.config.get("labeling", {})
        backend = str(options.get("backend", "toy"))
        kpoint_mode = str(options.get("kpoint_mode", "auto"))
        selected = _read_frames(
            context.artifacts["selected_input"], allow_empty=True
        )
        if not selected:
            output = context.work_dir / "selected-labels.xyz"
            output.touch()
            provenance_path = atomic_write_json(
                context.work_dir / "label-provenance.json",
                {
                    "backend": backend,
                    "origin": "no_novel_structures",
                    "input_structure_ids": [],
                    "labeled_count": 0,
                    "labels_sha256": file_sha256(output),
                },
            )
            return StageOutcome(
                artifacts={
                    "labeled": output,
                    "label_provenance": provenance_path,
                },
                metrics={
                    "backend": backend,
                    "origin": "no_novel_structures",
                    "labeled_count": 0,
                    "skipped": True,
                },
            )
        frame_indices = context.stage_input.get("frame_indices", ())
        flat_single_case = (
            context.flat_output
            and isinstance(frame_indices, Sequence)
            and not isinstance(frame_indices, str)
            and len(frame_indices) == 1
        )
        output = context.work_dir / "selected-labels.xyz"
        result = self.runtime.label(
            LabelRequest(
                source=context.artifacts["selected_input"],
                output_file=output,
                work_dir=(
                    context.work_dir
                    if flat_single_case
                    else context.work_dir / "calculation"
                ),
                settings={
                    "input_file": self._optional_path(
                        options.get("input_path")
                    ),
                    "resource_dir": self._optional_path(
                        options.get("resource_path")
                    ),
                    "resource_manifest": self._optional_path(
                        options.get("potcar_manifest_path")
                        or options.get("resource_manifest_path")
                    ),
                    "n_cpu": int(
                        os.environ.get("SLURM_CPUS_PER_TASK", "1")
                    ),
                    "use_gamma": bool(
                        options.get("gamma_centered", False)
                    ),
                    "kpoint_mode": kpoint_mode,
                    "kspacing": (
                        float(options["kspacing"])
                        if kpoint_mode == "kspacing"
                        else None
                    ),
                    "ka": self._labeling_kpoints(options),
                    "constrained_elements": options.get("constrained_elements"),
                    "hubbard": options.get("hubbard"),
                    "model_file": self._optional_path(
                        options.get("model_path")
                    ),
                    "model_name": options.get("model_name"),
                    "runner": options.get("runner"),
                    "device": options.get("device", "cuda"),
                    "precision": options.get("precision", "float32"),
                    "profile": (
                        "spin"
                        if self.config.get("md", {}).get("spin", False)
                        else "ordinary"
                    ),
                    "flat_single_case": flat_single_case,
                    **({"dft_protocol_sha256": dft_protocol_id(options, self.base_dir)}
                       if backend in {"vasp", "abacus"} else {}),
                },
            ),
            backend,
        )
        expected_ids = [structure_id(frame) for frame in selected]
        try:
            validate_labeled_frames(result.frames)
            actual_ids = labeled_input_structure_ids(result.frames)
        except ScientificDataError as error:
            raise WorkflowIterationError(
                f"labeling backend produced invalid scientific labels: {error}"
            ) from error
        if actual_ids != expected_ids:
            raise WorkflowIterationError(
                "labeling backend changed or reordered selected structures"
            )
        provenance_path = context.work_dir / "label-provenance.json"
        atomic_write_json(
            provenance_path,
            {
                **dict(result.provenance),
                "input_structure_ids": expected_ids,
                "labeled_count": len(result.frames),
                "labels_sha256": file_sha256(result.output_file),
            },
        )
        return StageOutcome(
            artifacts={
                "labeled": result.output_file,
                "label_provenance": provenance_path,
            },
            metrics={
                "backend": result.backend,
                "origin": result.provenance.get("origin"),
                "labeled_count": len(result.frames),
            },
        )

    def merge_label_outcomes(
        self,
        context: StageContext,
        outcomes: Sequence[StageOutcome],
        *,
        base_count: int | None = None,
        successful_frame_indices: Sequence[int] | None = None,
        failures: Sequence[Mapping[str, Any]] = (),
    ) -> StageOutcome:
        """Merge independently labeled batches in their original frame order."""

        if not outcomes:
            raise WorkflowIterationError("label stage produced no batch results")
        requested = _read_frames(context.artifacts["selected_input"])
        if successful_frame_indices is None:
            successful_frame_indices = tuple(range(len(requested)))
        indices = [int(index) for index in successful_frame_indices]
        if (
            indices != sorted(set(indices))
            or any(index < 0 or index >= len(requested) for index in indices)
        ):
            raise WorkflowIterationError(
                "successful label frame indices must be unique, ordered, and in range"
            )
        expected = [requested[index] for index in indices]
        frames: list[Atoms] = []
        backends = set()
        provenances = []
        for outcome in outcomes:
            path = outcome.artifacts.get("labeled")
            if path is None:
                raise WorkflowIterationError(
                    "label batch result is missing the labeled artifact"
                )
            frames.extend(_read_frames(path))
            backend = outcome.metrics.get("backend")
            if backend:
                backends.add(str(backend))
            provenance_path = outcome.artifacts.get("label_provenance")
            if provenance_path is None:
                raise WorkflowIterationError(
                    "label batch result is missing label provenance"
                )
            provenances.append(
                json.loads(provenance_path.read_text(encoding="utf-8"))
            )
        if len(frames) != len(expected):
            raise WorkflowIterationError(
                f"label batches returned {len(frames)} structures for "
                f"{len(expected)} selected structures"
            )
        expected_ids = [structure_id(frame) for frame in expected]
        try:
            validate_labeled_frames(frames)
            actual_ids = labeled_input_structure_ids(frames)
        except ScientificDataError as error:
            raise WorkflowIterationError(
                f"label batch result violates the scientific data contract: {error}"
            ) from error
        if actual_ids != expected_ids:
            raise WorkflowIterationError(
                "label batch results do not match the selected structure order"
            )
        if len(backends) > 1:
            raise WorkflowIterationError(
                "label batches reported inconsistent labeling backends"
            )
        output = context.work_dir / "selected-labels.xyz"
        write_spin_extxyz(output, frames)
        backend = next(
            iter(backends),
            str(self.config.get("labeling", {}).get("backend", "toy")),
        )
        provenance_keys = {
            (
                value.get("backend"),
                value.get("origin"),
                value.get("engine"),
                value.get("model_sha256"),
                value.get("dft_protocol_sha256"),
            )
            for value in provenances
        }
        if len(provenance_keys) != 1:
            raise WorkflowIterationError(
                "label batches reported inconsistent provenance"
            )
        combined_provenance = {
            **{
                key: value
                for key, value in provenances[0].items()
                if key
                not in {
                    "input_structure_ids",
                    "labeled_count",
                    "labels_sha256",
                }
            },
            "input_structure_ids": actual_ids,
            "labeled_count": len(frames),
            "labels_sha256": file_sha256(output),
        }
        provenance_output = context.work_dir / "label-provenance.json"
        atomic_write_json(provenance_output, combined_provenance)
        artifacts = {
            "labeled": output,
            "label_provenance": provenance_output,
        }
        if base_count is not None:
            artifacts["label_requests"] = atomic_write_json(context.work_dir / "label-requests.json", {
                "base_count": base_count, "extra_count": len(requested) - base_count,
                "input_ids": [structure_id(f) for f in requested],
                "attempt_ids": [str(f.info.get("scenario_attempt_id", "")) for f in requested],
            })
        failed_frame_indices = sorted(
            {
                int(index)
                for failure in failures
                for index in failure.get("frame_indices", ())
            }
        )
        if failures:
            failure_output = context.work_dir / "label-failures.json"
            atomic_write_json(
                failure_output,
                {
                    "version": 1,
                    "requested_count": len(requested),
                    "labeled_count": len(frames),
                    "failures": list(failures),
                },
            )
            artifacts["label_failures"] = failure_output
        return StageOutcome(
            artifacts=artifacts,
            metrics={
                "backend": backend,
                "requested_count": len(requested),
                "labeled_count": len(frames),
                "batch_count": len(outcomes),
                **({"regular_requested": base_count, "extra_requested": len(requested) - base_count}
                   if base_count is not None else {}),
                "failed_batch_count": len(failures),
                "failed_frame_count": len(failed_frame_indices),
                "failed_frame_indices": failed_frame_indices,
                "partial": bool(failures),
            },
        )

    def _diagnose(self, context: StageContext) -> StageOutcome:
        options = self.config.get("evaluation", {})
        convergence_policy = self.config.get("workflow", {}).get(
            "convergence", {}
        )
        thresholds = dict(
            convergence_policy.get("acquisition_max_rmse", {})
        )
        quality_gate_configured = bool(thresholds)
        frames = _read_frames(context.artifacts["labeled"], allow_empty=True)
        if not frames:
            signals = {
                "diagnostic_only": True,
                "quality_gate_configured": quality_gate_configured,
                "diagnostic_accepted": None,
                "attempt_accepted": {},
                "attempt_metrics": {},
                "evaluated_count": 0,
                "spin_frame_count": 0,
                "skipped": True,
                "reason": "no novel structures required labeling",
            }
            output = atomic_write_json(
                context.work_dir / "acquisition-signals.json", signals
            )
            parity = build_parity_report(
                context.work_dir,
                series={},
                stem="acquisition-parity",
                title="New labels · before training",
                source={"dataset_role": "acquisition", "evaluated_count": 0},
            )
            return StageOutcome(
                artifacts={
                    "acquisition_signals": output,
                    "acquisition_parity_report": parity.report,
                },
                metrics=signals,
            )
        _, spin_count = validate_spin_dataset(frames, require_mforce=True)
        evaluation = self.runtime.predict(
            context.artifacts["model"],
            frames,
            str(options.get("inference_backend", "auto")),
        )
        raw_metrics = evaluation.metrics
        metrics = {
            f"current_model_{name}": float(value)
            for name, value in raw_metrics.items()
        }
        r2_policy = bool(convergence_policy.get("acquisition_min_r2"))
        group_policy = convergence_policy.get("group_min_force_r2") is not None
        outlier_policy = convergence_policy.get("max_outlier_fraction") is not None
        quality = (
            _evaluation_quality(evaluation, frames)
            if r2_policy or group_policy or outlier_policy
            else {"r2": {}, "outlier_fraction": {}, "element_force_r2": {}}
        )
        metrics.update(
            {
                f"current_model_{name}": float(value)
                for name, value in quality["r2"].items()
            }
        )
        grouped: dict[str, list[Atoms]] = {}
        for frame in frames:
            attempt_id = frame.info.get("scenario_attempt_id")
            if attempt_id is not None:
                grouped.setdefault(str(attempt_id), []).append(frame)
        attempt_metrics = {}
        attempt_accepted = {}
        for attempt_id, attempt_frames in sorted(grouped.items()):
            values = {
                name: float(value)
                for name, value in self.runtime.predict(
                    context.artifacts["model"],
                    attempt_frames,
                    str(options.get("inference_backend", "auto")),
                ).metrics.items()
            }
            attempt_metrics[attempt_id] = values
            attempt_accepted[attempt_id] = (
                _within_thresholds(values, thresholds)
                if quality_gate_configured
                else None
            )
        condition_force_r2: dict[str, float] = {}
        if r2_policy or group_policy:
            condition_groups: dict[str, list[Atoms]] = {}
            for frame in frames:
                condition = (
                    f"R={frame.info.get('route_id', 'unknown')}|"
                    f"T={float(frame.info.get('temperature', 0.0)):g}|"
                    f"P={float(frame.info.get('pressure', 0.0)):g}"
                )
                condition_groups.setdefault(condition, []).append(frame)
            for condition, condition_frames in sorted(condition_groups.items()):
                condition_evaluation = self.runtime.predict(
                    context.artifacts["model"],
                    condition_frames,
                    str(options.get("inference_backend", "auto")),
                )
                force = condition_evaluation.comparisons.get("force")
                if force is not None:
                    condition_force_r2[condition] = _r2(
                        force.reference, force.predicted
                    )
        diagnostic_accepted = (
            _within_thresholds(raw_metrics, thresholds)
            if quality_gate_configured
            else None
        )
        signals = {
            **metrics,
            "prediction_metric_basis": _PREDICTION_METRIC_BASIS,
            "diagnostic_only": True,
            "quality_gate_configured": quality_gate_configured,
            "diagnostic_accepted": diagnostic_accepted,
            "attempt_accepted": attempt_accepted,
            "attempt_metrics": attempt_metrics,
            "attempt_evaluated_counts": {
                attempt_id: len(attempt_frames)
                for attempt_id, attempt_frames in grouped.items()
            },
            "element_force_r2": quality["element_force_r2"],
            "condition_force_r2": condition_force_r2,
            "outlier_fraction": quality["outlier_fraction"],
            "evaluated_count": len(frames),
            "spin_frame_count": spin_count,
        }
        failure_frames = [f for f in frames if f.info.get("md_window") == "pre_failure"]
        signals["pre_failure"] = {
            group: {"metrics": paired_metrics(self.runtime.predict, context.artifacts["model"], batch,
                                              str(options.get("inference_backend", "auto"))),
                    "count": len(batch), "frame_ids": [structure_id(f) for f in batch]}
            for group, batch in grouped_frames(failure_frames, "scenario_attempt_id").items()
        }
        signals["attempt_progression_confident"] = _progression_confidence(
            signals, convergence_policy
        )
        output = atomic_write_json(
            context.work_dir / "acquisition-signals.json", signals
        )
        parity = build_parity_report(
            context.work_dir,
            series=evaluation.comparisons,
            stem="acquisition-parity",
            title="New labels · before training",
            source={
                "dataset_role": "acquisition",
                "generation": context.generation,
                "model_sha256": file_sha256(context.artifacts["model"]),
                "labels_sha256": file_sha256(context.artifacts["labeled"]),
                "evaluated_count": len(frames),
            },
        )
        artifacts = {
            "acquisition_signals": output,
            "acquisition_parity_report": parity.report,
        }
        if failure_frames:
            path = context.work_dir / "pre-failure-labels.xyz"
            write_extxyz(path, failure_frames)
            artifacts["failure_frames"] = path
        if parity.chart is not None:
            artifacts["acquisition_parity"] = parity.chart
        return StageOutcome(artifacts=artifacts, metrics=signals)

    def _merge(self, context: StageContext) -> StageOutcome:
        original = _read_frames(context.artifacts["training_input"])
        labeled = _read_frames(context.artifacts["labeled"], allow_empty=True)
        try:
            validate_labeled_frames(original)
            if labeled:
                validate_labeled_frames(labeled)
            # Check consistency without dropping multiplicity or per-frame Weight:
            # repeated samples may deliberately change the training distribution.
            _, duplicate_input_count = deduplicate_labeled_frames(original)
            _, duplicate_labeled_count = (
                deduplicate_labeled_frames(labeled) if labeled else ([], 0)
            )
            merged = [*original, *labeled]
            _, duplicate_total_count = deduplicate_labeled_frames(merged)
        except ScientificDataError as error:
            raise WorkflowIterationError(
                f"training merge input violates the scientific data contract: {error}"
            ) from error
        output = context.work_dir / "train.xyz"
        source = context.artifacts["training_input"]
        if not labeled and source.suffix.lower() in {".xyz", ".extxyz"}:
            if source.resolve() != output.resolve():
                shutil.copyfile(source, output)
        else:
            write_spin_extxyz(output, merged)
        return StageOutcome(
            artifacts={"training_set": output},
            metrics={
                "training_count": len(merged),
                "added_count": len(labeled),
                "duplicate_labeled_count": duplicate_labeled_count,
                "duplicate_input_count": duplicate_input_count,
                "duplicate_cross_count": (
                    duplicate_total_count - duplicate_input_count - duplicate_labeled_count
                ),
                "duplicate_policy": "preserve_consistent",
            },
        )

    def _acquisition_merge(self, context: StageContext) -> StageOutcome:
        """Commit labels and decide only what kind of generation comes next."""

        merged = self._merge(context)
        diagnostic = json.loads(
            context.artifacts["acquisition_signals"].read_text(encoding="utf-8")
        )
        evaluation = json.loads(
            context.artifacts["model_evaluation"].read_text(encoding="utf-8")
        )
        selection = json.loads(
            context.artifacts["selection_result"].read_text(encoding="utf-8")
        )
        novelty_threshold = float(
            selection.get(
                "resolved_completion_coverage_threshold",
                context.plan.completion_coverage_threshold,
            )
        )
        remaining_novelty = float(selection.get("remaining_novelty", 0.0))
        novelty_converged = bool(remaining_novelty <= novelty_threshold)
        previous_signals = (
            json.loads(
                context.previous_artifacts["signals"].read_text(encoding="utf-8")
            )
            if "signals" in context.previous_artifacts
            else {}
        )
        convergence = _acquisition_convergence_status(
            diagnostic,
            self.config.get("workflow", {}).get("convergence", {}),
            previous_signals,
            revision=int(self.config.get("_convergence_revision", 0)),
            policy_revision=int(self.config.get("_convergence_policy_revision", 0)),
        )
        validation_accepted = evaluation.get("validation_accepted")
        history, production_ready = self._record_route_histories(
            context,
            diagnostic=diagnostic,
            validation_metrics=evaluation.get("metrics") or None,
            evidence_validation=evaluation.get("metrics") or None,
            validation_accepted=validation_accepted,
            model_improved=bool(evaluation.get("model_improved", True)),
            novelty_converged=novelty_converged,
            final_model_id=file_sha256(context.artifacts["model"]),
        )
        if history.get("label_coverage_complete") is not None:
            novelty_converged = history["label_coverage_complete"]
        convergence = _saturated_acquisition_convergence(
            convergence,
            diagnostic=diagnostic,
            previous_signals=previous_signals,
            selection=selection,
            scenario_plan=json.loads(
                context.artifacts["scenario_plan"].read_text(encoding="utf-8")
            ),
            selected_count=(
                len(json.loads(context.artifacts["label_requests"].read_text())["input_ids"])
                if "label_requests" in context.artifacts else len(selection.get("selected_ids", ()))
                if "selected_ids" in selection else -1
            ),
            novelty_converged=novelty_converged,
            production_ready=production_ready,
        )
        convergence_evidence = convergence["acquisition_converged"]
        paused = {
            sid: {"route": route_id, "maturity_fingerprint": route["maturity_fingerprint"], "temperature": r["temperature"], "pressure": r["pressure"],
                  "structure": r["structure_id"], **r["diagnosis"]}
            for route_id, route in history["routes"].items()
            for sid, r in route["history"].get("scenarios", {}).items()
            if r.get("diagnosis", {}).get("status") == "paused_for_diagnosis"
        }
        diagnosis_required = bool(paused) and not any(
            route.get("has_available_attempts") for route in history["routes"].values())
        sampling_complete = bool(not paused and production_ready and convergence_evidence)
        disposition = "finalize" if sampling_complete else "continue"
        for route in history["routes"].values():
            route["history"]["acquisition_pending"] = bool(
                convergence["acquisition_convergence_configured"]
                and not convergence["acquisition_converged"]
            )
        if not production_ready:
            for route_id, route in history["routes"].items():
                status = route["production_status"]
                for temperature, coverage in status["by_temperature"].items():
                    if coverage["coverage"] < status["minimum_coverage"]:
                        convergence["convergence_reasons"].append(
                            f"{route_id} / {temperature} K: historical production coverage is "
                            f"{coverage['coverage']:.0%}; required ≥{status['minimum_coverage']:.0%}. "
                            f"Successful replicas required per scenario: {status['minimum_successful_replicas']}."
                        )
        history.update(convergence)
        history.update(
            {
                "workflow_converged": False,
                "finalization_pending": sampling_complete,
                "generation_disposition": disposition,
            }
        )
        signals = {
            **diagnostic,
            **convergence,
            "accepted": True,
            "generation_kind": "acquisition",
            "generation_disposition": disposition,
            "finalization_pending": sampling_complete,
            "workflow_converged": False,
            "workflow_stalled": False,
            "production_ready": production_ready,
            "paused_scenarios": paused,
            "diagnosis_required": diagnosis_required,
            "model_validation_accepted": validation_accepted,
            "remaining_novelty": remaining_novelty,
            "novelty_threshold": novelty_threshold,
            "label_coverage_complete": history.get("label_coverage_complete"),
            "novelty_converged": novelty_converged,
            "scenario_counts_by_maturity": history["counts_by_maturity"],
            "active_model_sha256": file_sha256(context.artifacts["model"]),
            "merged_training_set_sha256": file_sha256(
                merged.artifacts["training_set"]
            ),
        }
        artifacts = dict(merged.artifacts)
        prior_anchors = context.previous_artifacts.get("regression_anchors")
        anchors = _read_frames(prior_anchors) if prior_anchors else []
        frozen = set(grouped_frames(anchors, "scenario_id"))
        labels_path = context.artifacts.get("labeled")
        labels = _read_frames(labels_path, allow_empty=True) if labels_path else []
        for group, batch in grouped_frames(labels, "scenario_id").items():
            if group in frozen:
                continue
            batch.sort(key=lambda f: (f.get_potential_energy() / len(f), structure_id(f)))
            for index in np.linspace(0, len(batch) - 1, min(4, len(batch)), dtype=int):
                frame = batch[index].copy()
                frame.calc = batch[index].calc
                frame.info["anchor_generation"] = context.generation
                anchors.append(frame)
        if anchors:
            path = context.work_dir / "regression-anchors.xyz"
            write_extxyz(path, anchors)
            artifacts["regression_anchors"] = path
        artifacts["scenario_maturity"] = atomic_write_json(
            context.work_dir / "scenario-maturity.json", history
        )
        artifacts["signals"] = atomic_write_json(
            context.work_dir / "signals.json", signals
        )
        return StageOutcome(
            artifacts=artifacts,
            metrics={
                **merged.metrics,
                **convergence,
                "accepted": True,
                "generation_kind": "acquisition",
                "generation_disposition": disposition,
                "finalization_pending": sampling_complete,
                "workflow_converged": False,
                "production_ready": production_ready,
                "paused_scenarios": paused,
                "diagnosis_required": diagnosis_required,
                "scenario_counts_by_maturity": history["counts_by_maturity"],
                "production_status_by_route": {
                    route_id: route["production_status"]
                    for route_id, route in history["routes"].items()
                },
            },
        )

    @staticmethod
    def _defer_legacy_convergence(
        context: StageContext,
        outcome: StageOutcome,
    ) -> StageOutcome:
        """Turn a migrated legacy stop into an explicit finalization request."""

        metrics = dict(outcome.metrics)
        sampling_complete = metrics.get("workflow_converged") is True
        metrics.update(
            {
                "workflow_converged": False,
                "generation_disposition": (
                    "finalize" if sampling_complete else "continue"
                ),
                "finalization_pending": sampling_complete,
            }
        )
        for name in ("signals", "scenario_maturity"):
            path = outcome.artifacts.get(name)
            if path is None:
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            record.update(
                {
                    "workflow_converged": False,
                    "generation_disposition": metrics[
                        "generation_disposition"
                    ],
                    "finalization_pending": sampling_complete,
                }
            )
            atomic_write_json(path, record)
        return StageOutcome(artifacts=outcome.artifacts, metrics=metrics)

    def _retrain(self, context: StageContext) -> StageOutcome:
        training_input = context.artifacts["training_set"]
        parent_model_sha256 = file_sha256(context.artifacts["model"])
        training_count = len(_read_frames(training_input))
        previous_training_count = len(
            _read_frames(context.artifacts["training_input"])
        )
        added_count = training_count - previous_training_count
        retrain_required = added_count > 0
        if not retrain_required:
            decision = {
                "retrained": False,
                "reason": "no new labels; advance coverage without changing the model",
            }
            lineage = {
                "version": 1,
                "generation": context.generation,
                "parent_model_sha256": parent_model_sha256,
                "candidate_model_sha256": parent_model_sha256,
                "model_updated": False,
                "training_dataset_sha256": file_sha256(training_input),
                "training_count": training_count,
                "pending_label_count": added_count,
                "trained_on_current_labels": False,
                "label_provenance_sha256": file_sha256(
                    context.artifacts["label_provenance"]
                ),
            }
            artifacts = {
                "retrained_model": context.artifacts["model"],
                "retraining_decision": atomic_write_json(
                    context.work_dir / "retraining-decision.json", decision
                ),
                "model_lineage": atomic_write_json(
                    context.work_dir / "model-lineage.json", lineage
                ),
            }
            if "checkpoint" in context.artifacts:
                artifacts["retrained_checkpoint"] = context.artifacts[
                    "checkpoint"
                ]
            return StageOutcome(
                artifacts=artifacts,
                metrics={
                    "backend": "reuse",
                    "training_count": training_count,
                    "parent_model_sha256": parent_model_sha256,
                    "candidate_model_sha256": parent_model_sha256,
                    "model_updated": False,
                    **decision,
                },
            )

        result, frame_count, config_file = self._execute_training(
            context,
            training_input=training_input,
            role="retraining",
            warm_start=context.artifacts.get("checkpoint"),
        )
        artifacts: dict[str, Path] = {"retrained_model": result.best_model}
        if result.final_model is not None:
            artifacts["retrained_final_model"] = result.final_model
        if result.checkpoint is not None:
            artifacts["retrained_checkpoint"] = result.checkpoint
        artifacts.update(
            {
                f"retraining_output_{name.replace('.', '_')}": path
                for name, path in result.outputs.items()
            }
        )
        original_config = self._path(
            self.config.get("training", {}).get("config_path")
        )
        if config_file != original_config:
            artifacts["retraining_config"] = config_file
        decision = {
            "retrained": True,
            "reason": "new labels require a new model generation",
        }
        artifacts["retraining_decision"] = atomic_write_json(
            context.work_dir / "retraining-decision.json", decision
        )
        lineage = {
            "version": 1,
            "generation": context.generation,
            "parent_model_sha256": parent_model_sha256,
            "candidate_model_sha256": file_sha256(result.best_model),
            "model_updated": (
                file_sha256(result.best_model) != parent_model_sha256
            ),
            "training_dataset_sha256": file_sha256(training_input),
            "training_count": frame_count,
            "pending_label_count": 0,
            "trained_on_current_labels": True,
            "label_provenance_sha256": file_sha256(
                context.artifacts["label_provenance"]
            ),
        }
        artifacts["model_lineage"] = atomic_write_json(
            context.work_dir / "model-lineage.json", lineage
        )
        return StageOutcome(
            artifacts=artifacts,
            metrics={
                "backend": result.backend,
                "training_count": frame_count,
                "parent_model_sha256": lineage["parent_model_sha256"],
                "candidate_model_sha256": lineage["candidate_model_sha256"],
                "model_updated": lineage["model_updated"],
                **decision,
            },
        )

    def _record_route_histories(
        self,
        context: StageContext,
        *,
        diagnostic: Mapping[str, Any],
        validation_metrics: Mapping[str, Any] | None,
        evidence_validation: Mapping[str, Any] | None,
        validation_accepted: bool | None,
        model_improved: bool,
        novelty_converged: bool,
        final_model_id: str,
    ) -> tuple[dict[str, Any], bool]:
        scenario_plan = json.loads(
            context.artifacts["scenario_plan"].read_text(encoding="utf-8")
        )
        if scenario_plan.get("version") != 3:
            raise WorkflowIterationError(
                "unsupported multi-route scenario plan"
            )
        previous_routes = _previous_routes(context.previous_artifacts)
        route_by_id = {route.route_id: route for route in self.routes}
        selection = json.loads(
            context.artifacts["selection_result"].read_text(encoding="utf-8")
        )
        selected_input = context.artifacts.get("selected_input")
        selected_attempt_ids = set(selection.get("selected_attempt_ids", ()))
        if "selected_attempt_ids" not in selection and selected_input is not None:
            selected_attempt_ids.update(
                str(attempt_id)
                for frame in _read_frames(selected_input, allow_empty=True)
                if (attempt_id := frame.info.get("scenario_attempt_id")) is not None
            )
        evaluated_attempts = diagnostic.get("attempt_accepted", {})
        missing_labels = selected_attempt_ids.difference(evaluated_attempts)
        failure_steps = _md_failure_steps(context.artifacts)
        completion_threshold = float(
            selection.get(
                "resolved_completion_coverage_threshold",
                context.plan.completion_coverage_threshold,
            )
        )
        dft = self.config.get("labeling", {}).get("backend", "toy") in {"vasp", "abacus"}
        coverage = {}
        coverage_basis = None
        if dft and "coverage_features" in context.artifacts:
            receipts = [context.artifacts] if "label_provenance" in context.artifacts else []
            state = self._credited_coverage(context, receipts)
            evaluated_attempts = {
                aid: result for aid, result in evaluated_attempts.items()
                if result is not True or aid in state.credited_attempts
            }
            coverage = {key: state.summary(rows) for key, rows in state.attempts.items()}
            coverage_basis = {"model_sha256": selection["sampling_model_sha256"], "threshold": state.threshold,
                              "protocol_sha256": state.protocol, "descriptor_reduction": selection.get("descriptor_reduction"),
                              "features_sha256": file_sha256(context.artifacts["coverage_features"]),
                              "receipt_sha256": file_sha256(context.artifacts["label_provenance"]) if receipts else None}
            if "label_requests" in context.artifacts:
                requested = json.loads(context.artifacts["label_requests"].read_text())
                selected_attempt_ids.update(requested["attempt_ids"])
            missing_labels = selected_attempt_ids.difference(evaluated_attempts)
        remaining_by_condition = {
            str(key): float(value)
            for key, value in selection.get(
                "remaining_novelty_by_condition", {}
            ).items()
        }
        histories: dict[str, Any] = {}
        all_ready = True
        production_min_coverage = float(
            self.config.get("workflow", {})
            .get("convergence", {})
            .get("production_min_coverage", 1.0)
        )
        production_min_successful_replicas = (
            self.config.get("workflow", {})
            .get("convergence", {})
            .get("production_min_successful_replicas")
        )
        total_counts: dict[str, int] = {}
        no_progress = []
        md_file = context.artifacts.get("md_attempts")
        md_rows = {x["scenario_attempt_id"]: x for x in json.loads(md_file.read_text())["attempts"]} if md_file else {}
        for aid, evidence in coverage.items():
            usable = md_rows.get(aid, {}).get("usable_frames")
            if usable is not None and usable != evidence["frame_count"]:
                evidence.update(covered=False, screened=False, reason="incomplete_trajectory")
        eval_file = context.artifacts.get("model_evaluation")
        pairs = json.loads(eval_file.read_text()).get("failure_pairs", {}) if eval_file else {}
        health_hash = health_policy_hash(self.config)
        novel_attempts = set(selection.get("novel_pre_failure_attempts", ()))
        limits = self.config.get("workflow", {}).get("convergence", {}).get("acquisition_max_rmse", {})
        plans = {p["route_id"]: p for p in scenario_plan["routes"]}
        for route in self.routes:
            if route.route_id not in plans:
                plans[route.route_id] = {
                    "route_id": route.route_id, "route_fingerprint": route.fingerprint,
                    "structure_ids": sorted({structure_id(f) for path in route.structure_paths
                                            for f in _read_frames(path) if self._sampling_structure_allowed(f)}),
                    "pressure": route.conditions["pressure"], "attempts": [], "completed": {},
                }
        for route_plan in plans.values():
            route_id = str(route_plan["route_id"])
            route = route_by_id.get(route_id)
            if route is None or route.fingerprint != route_plan.get(
                "route_fingerprint"
            ):
                raise WorkflowIterationError(
                    f"scenario plan route identity changed for {route_id!r}"
                )
            previous_record = previous_routes.get(route_id)
            previous_history = self._route_history(
                route, previous_record, self.scenario_ladders[route_id]
            )
            attempt_accepted = {
                attempt["attempt_id"]: evaluated_attempts.get(attempt["attempt_id"])
                for attempt in route_plan["attempts"]
            }
            novelty_by_attempt = {}
            for attempt in route_plan["attempts"]:
                aid = attempt["attempt_id"]
                if dft:
                    novelty_by_attempt[aid] = bool(coverage.get(aid, {}).get("covered"))
                    continue
                condition = (
                    f"R={route_id}|"
                    f"T={float(attempt['temperature']):g}|"
                    f"P={float(attempt['pressure']):g}"
                )
                novelty_by_attempt[str(attempt["attempt_id"])] = (
                    bool(
                        remaining_by_condition[condition]
                        <= completion_threshold
                    )
                    if condition in remaining_by_condition
                    else novelty_converged
                )
            ladder = self.scenario_ladders[route_id]
            route_history = ladder.record(
                route_plan["attempts"],
                completed=route_plan["completed"],
                diagnostic_accepted=attempt_accepted,
                coverage_by_attempt=coverage if dft else None,
                missing_labels=missing_labels,
                failure_steps=failure_steps,
                history=previous_history,
                diagnostic=diagnostic,
                validation=validation_metrics,
                evidence_validation=evidence_validation,
                validation_accepted=validation_accepted,
                model_improved=model_improved,
                novelty_converged=novelty_converged,
                novelty_converged_by_attempt=novelty_by_attempt,
                final_model_id=final_model_id,
            )
            rows = {}
            for a in route_plan["attempts"]:
                aid = a["attempt_id"]
                md = md_rows.get(aid, {})
                health = md.get("health") or {}
                halt = health.get("halt") or {}
                codes = health.get("hard_reason_codes") or []
                if not codes and health.get("process_completed"):
                    codes = list(health.get("reason_codes", []))
                    if "max_spin_magnitude_above_limit" in codes:
                        codes.extend(sorted({f"spin:{v['element']}:{v['bound']}"
                                             for v in health.get("first_bad_spin_violations", [])}))
                signature = str(halt.get("reason_code") or ",".join(sorted(codes)))
                step = failure_steps.get(aid)
                if step is None and codes:
                    step = health.get("first_bad_step")
                row = {
                    "generation": context.generation, "replica": a["replica"], "attempt_id": aid,
                    "model_sha256": a["model_id"], "model_updated": model_improved, "steps": a["steps"],
                    "completed": route_plan["completed"][aid], "signature": signature,
                    "health_hash": health_hash,
                    "timestep_ps": md.get("timestep_ps"), "dump_interval": md.get("dump_interval"),
                    "bad_step": step, "before": diagnostic.get("pre_failure", {}).get(aid, {}),
                    "selected_pre_failure": selection.get("selected_pre_failure_counts", {}).get(aid, 0),
                    "novel": aid in novel_attempts and aid in diagnostic.get("pre_failure", {}),
                    "label_artifact": f"generations/{context.generation:04d}/label/selected-labels.xyz",
                    "trajectory": (f"generations/{context.generation:04d}/explore/calculations/"
                                   f"{md['source_id']}/trajectory.xyz" if md.get("source_id") else None),
                }
                rows.setdefault(a["scenario_id"], []).append(row)
                evidence = route_history["scenarios"][a["scenario_id"]]["evidence"]
                entry = next(item for item in reversed(evidence) if item["attempt_id"] == aid)
                if row["dump_interval"]:
                    entry["dump_interval"] = row["dump_interval"]
                if step is not None:
                    entry["failure_step"] = step
            for sid, record in route_history["scenarios"].items():
                if sid in rows:
                    observe(record, rows[sid], pairs, limits)
                elif pairs:
                    record_paired_fit(record, pairs, final_model_id)
            production_status = ladder.production_status(
                route_plan["structure_ids"],
                route_id=route_id,
                route_fingerprint=route.fingerprint,
                pressure=float(route_plan["pressure"]),
                model_id=final_model_id,
                history=route_history,
                min_coverage=production_min_coverage,
                min_successful_replicas=(
                    int(production_min_successful_replicas)
                    if production_min_successful_replicas is not None
                    else None
                ),
            )
            remaining = route_plan["structure_ids"] and ladder.schedule(
                route_plan["structure_ids"], route_id=route_id, route_fingerprint=route.fingerprint,
                template_sha256=route.template_sha256, pressure=route_plan["pressure"],
                generation=context.generation + 1, seed=context.plan.seed, limit=1,
                model_id="next-generation", history=route_history)
            ready = bool(production_status["ready"])
            all_ready = all_ready and ready
            for level, count in route_history["counts_by_maturity"].items():
                total_counts[level] = total_counts.get(level, 0) + int(count)
            no_progress.append(int(route_history.get("no_progress_rounds", 0)))
            histories[route_id] = {
                "route_id": route_id,
                "route_fingerprint": route.fingerprint,
                "template_sha256": route.template_sha256,
                "maturity_fingerprint": route.maturity_fingerprint,
                "production_ready": ready,
                "production_status": production_status,
                "has_available_attempts": bool(remaining),
                "history": route_history,
            }
        return (
            {
                "version": 3,
                "routes": histories,
                "label_coverage_basis": coverage_basis,
                "label_coverage_complete": (bool(coverage) and all(
                    coverage.get(a["attempt_id"], {}).get("covered", False)
                    for route in plans.values() for a in route["attempts"]
                )) if dft else None,
                "counts_by_maturity": total_counts,
                "no_progress_rounds": min(no_progress, default=0),
                "last_model_id": final_model_id,
                "validation_accepted": validation_accepted,
                "production_min_coverage": production_min_coverage,
                "production_min_successful_replicas": (
                    production_min_successful_replicas
                ),
            },
            all_ready,
        )

    def _evaluate_without_validation(
        self, context: StageContext
    ) -> StageOutcome:
        options = self.config.get("evaluation", {})
        parent_model = context.artifacts["model"]
        candidate_model = context.artifacts["retrained_model"]
        parent_model_sha256 = file_sha256(parent_model)
        candidate_model_sha256 = file_sha256(candidate_model)
        retraining = json.loads(
            context.artifacts["retraining_decision"].read_text(
                encoding="utf-8"
            )
        )
        lineage = json.loads(
            context.artifacts["model_lineage"].read_text(encoding="utf-8")
        )
        candidate_trained = retraining.get("retrained") is True
        labeled_frames = _read_frames(
            context.artifacts["labeled"], allow_empty=True
        )
        label_metrics = (
            {
                name: float(value)
                for name, value in self.runtime.predict(
                    candidate_model,
                    labeled_frames,
                    str(options.get("inference_backend", "auto")),
                ).metrics.items()
            }
            if candidate_trained
            else {}
        )
        candidate_finite = all(
            np.isfinite(float(value)) for value in label_metrics.values()
        )
        lineage_valid = bool(
            lineage.get("parent_model_sha256") == parent_model_sha256
            and lineage.get("candidate_model_sha256") == candidate_model_sha256
            and (
                (candidate_trained and lineage.get("trained_on_current_labels") is True)
                or (
                    retraining.get("retrained") is False
                    and lineage.get("model_updated") is False
                    and parent_model_sha256 == candidate_model_sha256
                )
            )
        )
        if not lineage_valid:
            raise WorkflowIterationError(
                "evaluate received an inconsistent candidate model lineage"
            )
        label_thresholds = (
            self.config.get("workflow", {})
            .get("convergence", {})
            .get("acquisition_max_rmse", {})
        )
        candidate_attempt_metrics = {}
        if candidate_trained and label_thresholds:
            grouped: dict[str, list[Atoms]] = {}
            for frame in labeled_frames:
                attempt_id = frame.info.get("scenario_attempt_id")
                if attempt_id is not None:
                    grouped.setdefault(str(attempt_id), []).append(frame)
            for attempt_id, frames in sorted(grouped.items()):
                candidate_attempt_metrics[attempt_id] = dict(
                    self.runtime.predict(
                        candidate_model,
                        frames,
                        str(options.get("inference_backend", "auto")),
                    ).metrics
                )
        candidate_activation_accepted = bool(
            not candidate_trained
            or (
                candidate_finite
                and bool(label_metrics)
                and (
                    not label_thresholds
                    or _within_thresholds(label_metrics, label_thresholds)
                )
                and all(
                    _within_thresholds(values, label_thresholds)
                    for values in candidate_attempt_metrics.values()
                )
            )
        )
        active_model = (
            candidate_model
            if candidate_activation_accepted
            else parent_model
        )
        active_model_sha256 = file_sha256(active_model)
        active_checkpoint = (
            context.artifacts.get("retrained_checkpoint")
            if candidate_activation_accepted and candidate_trained
            else context.artifacts.get("checkpoint")
        )
        diagnostic = json.loads(
            context.artifacts["acquisition_signals"].read_text(
                encoding="utf-8"
            )
        )
        selection = json.loads(
            context.artifacts["selection_result"].read_text(encoding="utf-8")
        )
        novelty_threshold = float(
            selection.get(
                "resolved_completion_coverage_threshold",
                context.plan.completion_coverage_threshold,
            )
        )
        remaining_novelty = float(selection.get("remaining_novelty", 0.0))
        novelty_converged = bool(remaining_novelty <= novelty_threshold)
        previous_signals = (
            json.loads(
                context.previous_artifacts["signals"].read_text(
                    encoding="utf-8"
                )
            )
            if "signals" in context.previous_artifacts
            else {}
        )
        convergence = _acquisition_convergence_status(
            diagnostic,
            self.config.get("workflow", {}).get("convergence", {}),
            previous_signals,
            revision=int(self.config.get("_convergence_revision", 0)),
            policy_revision=int(self.config.get("_convergence_policy_revision", 0)),
        )
        history, production_ready = self._record_route_histories(
            context,
            diagnostic=diagnostic,
            validation_metrics=None,
            evidence_validation=None,
            validation_accepted=None,
            model_improved=active_model_sha256 != parent_model_sha256,
            novelty_converged=novelty_converged,
            final_model_id=active_model_sha256,
        )
        if history.get("label_coverage_complete") is not None:
            novelty_converged = history["label_coverage_complete"]
        convergence = _saturated_acquisition_convergence(
            convergence,
            diagnostic=diagnostic,
            previous_signals=previous_signals,
            selection=selection,
            scenario_plan=json.loads(
                context.artifacts["scenario_plan"].read_text(encoding="utf-8")
            ),
            selected_count=(
                len(json.loads(context.artifacts["label_requests"].read_text())["input_ids"])
                if "label_requests" in context.artifacts else len(selection.get("selected_ids", ()))
                if "selected_ids" in selection else -1
            ),
            novelty_converged=novelty_converged,
            production_ready=production_ready,
        )
        workflow_converged = bool(
            production_ready and convergence["acquisition_converged"]
        )
        for route in history["routes"].values():
            route["history"]["acquisition_pending"] = bool(
                convergence["acquisition_convergence_configured"]
                and not convergence["acquisition_converged"]
            )
        if not production_ready:
            for route_id, route in history["routes"].items():
                status = route["production_status"]
                for temperature, coverage in status["by_temperature"].items():
                    if coverage["coverage"] < status["minimum_coverage"]:
                        convergence["convergence_reasons"].append(
                            f"{route_id} / {temperature} K: historical production coverage is "
                            f"{coverage['coverage']:.0%}; required ≥{status['minimum_coverage']:.0%}. "
                            f"Successful replicas required per scenario: {status['minimum_successful_replicas']}."
                        )
        history.update(convergence)
        history["workflow_converged"] = workflow_converged
        history["workflow_stalled"] = False
        maturity_path = atomic_write_json(
            context.work_dir / "scenario-maturity.json", history
        )
        active_lineage = {
            "version": 1,
            "generation": context.generation,
            "parent_model_sha256": parent_model_sha256,
            "candidate_model_sha256": candidate_model_sha256,
            "active_model_sha256": active_model_sha256,
            "candidate_activation_accepted": candidate_activation_accepted,
            "activation_basis": "new_label_metrics; optional test is diagnostic only",
            "model_updated": active_model_sha256 != parent_model_sha256,
            "trained_on_current_labels": bool(
                candidate_activation_accepted
                and lineage.get("trained_on_current_labels")
            ),
            "training_dataset_sha256": lineage.get("training_dataset_sha256"),
            "training_count": lineage.get("training_count"),
        }
        signals = {
            **convergence,
            "prediction_metric_basis": diagnostic.get("prediction_metric_basis"),
            "accepted": True,
            "evaluation_configured": False,
            "validation_accepted": None,
            "candidate_activation_accepted": (candidate_activation_accepted),
            "candidate_activation_reason": (
                "current model reused; no candidate model update"
                if not candidate_trained
                else (
                    "candidate has finite metrics on newly labeled structures"
                    if candidate_activation_accepted
                    else "candidate failed new-label metrics"
                )
            ),
            "candidate_label_metrics": label_metrics,
            "candidate_attempt_metrics": candidate_attempt_metrics,
            "added_training_count": len(_read_frames(context.artifacts["training_set"]))
            - len(_read_frames(context.artifacts["training_input"])),
            "model_trained_on_current_labels": active_lineage[
                "trained_on_current_labels"
            ],
            "candidate_validation_metrics": None,
            "active_model_sha256": active_model_sha256,
            "parent_model_sha256": parent_model_sha256,
            "candidate_model_sha256": candidate_model_sha256,
            "model_updated": active_model_sha256 != parent_model_sha256,
            "remaining_novelty": remaining_novelty,
            "novelty_threshold": novelty_threshold,
            "label_coverage_complete": history.get("label_coverage_complete"),
            "novelty_converged": novelty_converged,
            "scenario_counts_by_maturity": history["counts_by_maturity"],
            "sampling_routes": [
                {
                    "route_id": route.route_id,
                    "route_fingerprint": route.fingerprint,
                }
                for route in self.routes
            ],
            "production_status_by_route": {
                route_id: route["production_status"]
                for route_id, route in history["routes"].items()
            },
            "production_ready": production_ready,
            "workflow_converged": workflow_converged,
            "workflow_stalled": False,
            "no_progress_rounds": int(history.get("no_progress_rounds", 0)),
        }
        artifacts = {
            "activated_model": active_model,
            "active_model_lineage": atomic_write_json(
                context.work_dir / "active-model-lineage.json",
                active_lineage,
            ),
            "scenario_maturity": maturity_path,
            "signals": atomic_write_json(
                context.work_dir / "signals.json", signals
            ),
        }
        report = build_evaluation_report(
            context.work_dir,
            metrics=label_metrics,
            thresholds={},
        )
        artifacts["evaluation_report"] = report.report
        if active_checkpoint is not None:
            artifacts["activated_checkpoint"] = active_checkpoint
        return StageOutcome(artifacts=artifacts, metrics=signals)

    def _evaluate(self, context: StageContext) -> StageOutcome:
        outcome = self._evaluate_without_validation(context)
        evaluation, validation = self._validation_diagnostic(
            outcome.artifacts["activated_model"], context.artifacts["training_set"]
        )
        signals = {**outcome.metrics, **validation}
        artifacts = dict(outcome.artifacts)
        atomic_write_json(artifacts["signals"], signals)
        if evaluation is not None:
            report = build_evaluation_report(
                context.work_dir,
                metrics=evaluation.metrics,
                thresholds=self.config.get("evaluation", {}).get("max_rmse", {}),
            )
            artifacts["evaluation_report"] = report.report
            if report.chart is not None:
                artifacts["evaluation_chart"] = report.chart
            if evaluation.comparisons:
                parity = build_parity_report(
                    context.work_dir,
                    series=evaluation.comparisons,
                    source={
                        "validation_name": self.validation.name,
                        "active_model_sha256": signals["active_model_sha256"],
                        "evaluated_count": validation["evaluated_count"],
                        "evaluation_role": "diagnostic",
                        "validation_independent": validation["validation_independent"],
                    },
                )
                artifacts["evaluation_parity_report"] = parity.report
                if parity.chart is not None:
                    artifacts["evaluation_parity"] = parity.chart
        return StageOutcome(artifacts=artifacts, metrics=signals)


__all__ = [
    "PredictionEvaluation",
    "WorkflowIterationAdapter",
    "WorkflowIterationError",
    "WorkflowRuntime",
]
