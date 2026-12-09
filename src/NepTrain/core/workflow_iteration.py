"""Production workflow Adapter for the deterministic generation controller."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from ase import Atoms

from .workflow_inputs import read_workflow_frames as _read_frames, resolve_optional_input
from .xyz import extxyz_offsets, write_extxyz
from .trajectory_coverage import TrajectoryCoverage, build_coverage

from .exploration import publish_exploration, trajectory_candidates
from .candidate_pool import (
    CandidatePoolError,
    validate_candidate_pool,
)
from .content_addressing import canonical_sha256, file_sha256
from .composition import reduced_composition
from .descriptor_features import (
    ELEMENTWISE_MEAN_STD,
    GLOBAL_MEAN,
    reduce_atomic_descriptors,
)
from .selection_stage import (
    prepare_candidates,
    publish_selection,
    rank_candidates,
    resolve_metric,
    trajectory_gaps,
)
from .generation_policy import (
    ACTIVE_LEARNING_ACQUISITION_STAGES,
    ACTIVE_LEARNING_FINALIZATION_STAGES,
    TRAIN_ONLY_FINALIZATION_STAGES,
    stage_implementation,
)
from NepTrain.backends.labeling.interface import LabelRequest, LabelResult, label
from .label_stage import LabelStage, dft_receipt, merge_label_batches
from .iteration import (
    GenerationPlan,
    StageContext,
    StageOutcome,
    WorkflowIterationError,
)
from .md import MdError, MdRequest, MdResult, run_md
from NepTrain.backends.md.template import route_timestep_ps
from .nep.calculator import DescriptorCalculator, Nep3Calculator
from .reporting import (
    build_evaluation_report,
    build_parity_report,
)
from .acquisition import (
    acquisition_convergence_status as _acquisition_convergence_status,
    assess_acquisition,
    saturated_acquisition_convergence as _saturated_acquisition_convergence,
    within_thresholds as _within_thresholds,
)
from .prediction import (
    PREDICTION_METRIC_BASIS,
    NonfinitePrediction,
    PredictionEvaluation,
    PredictionRunner,
    compare_predictions,
)
from .persistence import atomic_write_json
from .workflow_workspace import final_check_lines
from .scenario_diagnosis import grouped_frames, health_policy_hash, observe, paired_metrics, record_paired_fit
from .scenario import ScenarioAttempt, ScenarioLadder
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
    dft_protocol_ids,
    known_labeled_structure_ids,
    structure_id,
    validate_labeled_frames,
)
from .spin import validate_spin_dataset, write_spin_extxyz
from .training import TrainingRequest, TrainingResult, train


TrainRunner = Callable[[TrainingRequest, str], TrainingResult]
MdRunner = Callable[[MdRequest, str], MdResult]
LabelRunner = Callable[[LabelRequest, str], LabelResult]
DescriptorRunner = Callable[[Path, Sequence[Atoms]], np.ndarray]
AtomicDescriptorRunner = Callable[[Path, Sequence[Atoms]], np.ndarray]


_DESCRIPTOR_BATCH_SIZE = 4096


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
    return compare_predictions(frames, energy, forces, virials, mforces)


@dataclass(frozen=True)
class WorkflowRuntime:
    """Narrow dependency seam used by tests; defaults are the real backends."""

    train: TrainRunner = train
    md: MdRunner = run_md
    label: LabelRunner = label
    descriptors: DescriptorRunner = _nep_descriptors
    atomic_descriptors: AtomicDescriptorRunner = _nep_atomic_descriptors
    predict: PredictionRunner = _nep_prediction_evaluation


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
        return resolve_optional_input(value, self.base_dir)

    def _sampling_structure_allowed(self, frame: Atoms) -> bool:
        return reduced_composition(frame) not in self.excluded_compositions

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
            "prediction_metric_basis": PREDICTION_METRIC_BASIS,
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
        for route, _structures, attempts in self._route_frontiers(
            generation=plan.generation, seed=plan.seed, model_id=model_id,
            previous_routes=previous_routes, final_check=final_check,
        ):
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

    def _route_frontiers(
        self, *, generation: int, seed: int, model_id: str, previous_routes: Mapping[str, Any],
        final_check: bool,
    ) -> Iterator[tuple[SamplingRoute, dict[str, Atoms], tuple[ScenarioAttempt, ...]]]:
        """Plan each route once using the same structure identities, history and replica seeds."""
        for route_index, route in enumerate(self.routes):
            ladder = self.scenario_ladders[route.route_id]
            history = self._route_history(route, previous_routes.get(route.route_id), ladder)
            structures = {
                structure_id(frame): frame
                for path in route.structure_paths
                for frame in _read_frames(path)
                if self._sampling_structure_allowed(frame)
            }
            attempts = ladder.schedule(
                sorted(structures), route_id=route.route_id, route_fingerprint=route.fingerprint,
                template_sha256=route.template_sha256, pressure=float(route.conditions["pressure"]),
                generation=generation, seed=seed + route_index,
                limit=len(structures) * len(ladder.temperature_path) * max(ladder.replicas.values()),
                model_id=model_id, history=history, final_check=final_check,
            )
            yield route, structures, attempts

    def _explore(self, context: StageContext) -> StageOutcome:
        self._check_sampling_model(context)
        options = self.config.get("md", {})
        sampling = self.config.get("sampling", {})
        candidate_pool = sampling.get("candidate_pool", {})
        backend = str(options.get("backend", "lammps"))
        final_check = context.stage_sequence == ACTIVE_LEARNING_FINALIZATION_STAGES
        previous_route_histories = _previous_routes(context.previous_artifacts)

        model_id = file_sha256(context.artifacts["model"])
        route_plans: list[dict[str, Any]] = []
        output_frames: list[Atoms] = []
        source_count = 0
        backend_details: set[str] = set()
        attempt_results: list[dict[str, Any]] = []
        route_metrics: list[dict[str, Any]] = []
        requested_attempt_ids = {
            str(item)
            for item in context.stage_input.get("attempt_ids", [])
        }

        for route, structure_by_id, available_attempts in self._route_frontiers(
            generation=context.generation, seed=context.plan.seed, model_id=model_id,
            previous_routes=previous_route_histories, final_check=final_check,
        ):
            ladder = self.scenario_ladders[route.route_id]
            pressure = float(route.conditions["pressure"])
            if requested_attempt_ids:
                available_attempts = [
                    attempt
                    for attempt in available_attempts
                    if attempt.attempt_id in requested_attempt_ids
                ]
            timing = route_timestep_ps({"template_path": route.template_path}, backend=backend,
                                     base_dir=self.base_dir)
            for attempt in available_attempts:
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
                window_counts, usable_count, candidates = trajectory_candidates(
                    run_frames, attempt, result, generation=context.generation, source=source, final_check=final_check,
                )
                if candidates:
                    output_frames.extend(candidates)
                    source_count += 1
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
                        "usable_frames": usable_count,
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
                    "structure_ids": sorted(structure_by_id),
                    "pressure": pressure,
                    "attempts": ladder.serialize(available_attempts),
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
                    "structure_count": len(structure_by_id),
                    "available_attempts": len(available_attempts),
                    "scheduled_attempts": len(available_attempts),
                    "temperatures": list(ladder.temperature_path),
                    "pressure": pressure,
                }
            )

        if final_check:
            return self._final_checks(context, attempt_results, route_plans, model_id)

        windows = Counter(frame.info.get("md_window", "stable_prefix") for frame in output_frames)
        try:
            return publish_exploration(
                context, frames=output_frames, attempts=attempt_results, model_id=model_id,
                route_metrics=route_metrics, route_plans=route_plans, backend=backend,
                requested_runs=len(attempt_results), allow_empty=bool(context.stage_input.get("allow_empty")),
                extra_metrics={
                    "inference_backends": sorted(backend_details), "source_count": source_count,
                    "candidate_counts_by_window": {
                        key: windows[key] for key in ("stable_prefix", "pre_failure", "recovered") if windows[key]
                    },
                },
            )
        except CandidatePoolError as error:
            raise WorkflowIterationError(str(error)) from error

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
        return publish_exploration(
            context, frames=frames, attempts=attempts, model_id=model_id,
            route_metrics=route_metrics, route_plans=route_plans,
            backend=str(self.config.get("md", {}).get("backend", "lammps")),
            requested_runs=len(outcomes), extra_metrics={"md_wave_task_count": len(outcomes)},
        )

    def _select(self, context: StageContext) -> StageOutcome:
        """Prepare the reference population, rank novel structures and publish a label request."""
        model = context.artifacts["model"]
        all_candidates = _read_frames(context.artifacts["candidates"])
        try:
            manifest = validate_candidate_pool(
                all_candidates, context.artifacts["candidate_pool_manifest"],
                generation=context.generation, model_path=model,
            )
        except CandidatePoolError as error:
            raise WorkflowIterationError(str(error)) from error
        attempts = []
        if "md_attempts" in context.artifacts:
            attempts = json.loads(context.artifacts["md_attempts"].read_text(encoding="utf-8"))["attempts"]
            failed_count = sum(not attempt["completed"] for attempt in attempts)
        else:
            failed_count = int(any(not frame.info.get("md_completed", True) for frame in all_candidates))

        training = _read_frames(context.artifacts["training_input"])
        labeling = self.config.get("labeling", {})
        backend = labeling.get("backend")
        dft = backend in {"vasp", "abacus"}
        project_protocol, protocol = dft_protocol_ids(labeling, self.base_dir) if dft else (None, None)
        # Legacy hashes only prove which template ran when its path was explicit.
        reference_protocols = (project_protocol, protocol) if labeling.get("input_path") else (protocol,)
        compatible = [
            i for i, frame in enumerate(training)
            if not dft or compatible_dft_reference(frame, backend, reference_protocols)
        ]
        known_ids = known_labeled_structure_ids(training[i] for i in compatible)
        all_ids = [structure_id(frame) for frame in all_candidates]
        candidates = prepare_candidates(all_candidates, all_ids, known_ids)
        options = self.config["sampling"]["selection"]
        reduction = options.get("descriptor_reduction", GLOBAL_MEAN)

        def describe(frames, elements):
            return _structure_descriptors(self.runtime, model, frames, reduction=reduction, elements=elements)

        metric = resolve_metric(
            candidates.frames, training, compatible, plan=context.plan, reduction=reduction,
            adaptive=options.get("novelty", "auto") == "auto", describe=describe,
        )
        upfront = context.stage_input.get("select_extra_upfront", True)
        extra_budget = context.plan.max_extra_selected if dft and upfront else 0
        element_quotas = options.get("element_count_quotas")
        coverage = {}
        if dft:
            basis = None
            if candidates.frames:
                basis = dict(zip(candidates.structure_ids, metric.candidates, strict=True))
                # Exact matches are excluded from FPS but retained for every coverage occurrence.
                missing = {key: frame for key, frame in zip(all_ids, all_candidates) if key not in basis}
                if missing:
                    rows = describe(list(missing.values()), metric.elements)
                    basis.update(zip(missing, rows, strict=True))
            seeds = {
                (route.fingerprint, structure_id(frame)): frame
                for route in self.routes for path in route.structure_paths for frame in _read_frames(path)
            }
            coverage["coverage_features"] = build_coverage(
                context.work_dir / "trajectory-coverage.npz", all_candidates, all_ids, basis,
                training, metric.references, seeds, model=manifest.model_sha256,
                threshold=metric.completion_threshold, backend=backend, protocol=protocol,
                reference_protocols=reference_protocols,
                offsets=extxyz_offsets(context.artifacts["candidates"])
                if context.plan.max_extra_selected and not upfront else (),
            )
        gaps = trajectory_gaps(coverage["coverage_features"], manifest, attempts) if extra_budget else None
        result = rank_candidates(
            candidates, metric, training, budget=context.plan.max_selected,
            element_quotas=element_quotas, extra_budget=extra_budget, missing=gaps[0] if gaps else set(),
        )
        if dft and not result.selected_indices and gaps is None:
            gaps = trajectory_gaps(coverage["coverage_features"], manifest, attempts)
        return publish_selection(
            context, manifest, candidates, metric, result, element_quotas=element_quotas,
            extra_budget=extra_budget, failed_count=failed_count, coverage=coverage,
            gaps=gaps, protocol=protocol,
        )

    dft_receipt = staticmethod(dft_receipt)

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
        return LabelStage(
            self.config.get("labeling", {}),
            self.base_dir,
            self.config.get("md", {}).get("spin", False),
            self.runtime.label,
        ).run(context)

    def merge_label_outcomes(
        self,
        context: StageContext,
        outcomes: Sequence[StageOutcome],
        *,
        base_count: int | None = None,
        successful_frame_indices: Sequence[int] | None = None,
        failures: Sequence[Mapping[str, Any]] = (),
    ) -> StageOutcome:
        return merge_label_batches(
            context,
            outcomes,
            default_backend=str(self.config.get("labeling", {}).get("backend", "toy")),
            base_count=base_count,
            successful_frame_indices=successful_frame_indices,
            failures=failures,
        )

    def _diagnose(self, context: StageContext) -> StageOutcome:
        frames = _read_frames(context.artifacts["labeled"], allow_empty=True)
        policy = self.config.get("workflow", {}).get("convergence", {})
        backend = str(self.config.get("evaluation", {}).get("inference_backend", "auto"))

        def predict(batch: Sequence[Atoms]) -> PredictionEvaluation:
            return self.runtime.predict(context.artifacts["model"], batch, backend)

        signals, comparisons, failure_frames = assess_acquisition(
            frames, predict=predict, policy=policy
        )
        output = atomic_write_json(context.work_dir / "acquisition-signals.json", signals)
        source = {"dataset_role": "acquisition", "evaluated_count": len(frames)}
        if frames:
            source.update(
                generation=context.generation,
                model_sha256=file_sha256(context.artifacts["model"]),
                labels_sha256=file_sha256(context.artifacts["labeled"]),
            )
        parity = build_parity_report(
            context.work_dir,
            series=comparisons,
            stem="acquisition-parity",
            title="New labels · before training",
            source=source,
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

    def _record_convergence(
        self,
        context: StageContext,
        diagnostic: Mapping[str, Any],
        selection: Mapping[str, Any],
        history: dict[str, Any],
        *,
        novelty_converged: bool,
        production_ready: bool,
    ) -> dict[str, Any]:
        """Record the same acquisition evidence for current and legacy generations."""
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
        if "label_requests" in context.artifacts:
            requests = json.loads(context.artifacts["label_requests"].read_text(encoding="utf-8"))
            selected_count = len(requests["input_ids"])
        elif "selected_ids" in selection:
            selected_count = len(selection["selected_ids"])
        else:
            # Older records without selection evidence cannot claim zero new labels.
            selected_count = -1
        convergence = _saturated_acquisition_convergence(
            convergence,
            diagnostic=diagnostic,
            previous_signals=previous_signals,
            selection=selection,
            scenario_plan=json.loads(
                context.artifacts["scenario_plan"].read_text(encoding="utf-8")
            ),
            selected_count=selected_count,
            novelty_converged=novelty_converged,
            production_ready=production_ready,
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
        return convergence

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
        convergence = self._record_convergence(
            context, diagnostic, selection, history,
            novelty_converged=novelty_converged, production_ready=production_ready,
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
        convergence = self._record_convergence(
            context, diagnostic, selection, history,
            novelty_converged=novelty_converged, production_ready=production_ready,
        )
        workflow_converged = bool(
            production_ready and convergence["acquisition_converged"]
        )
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
