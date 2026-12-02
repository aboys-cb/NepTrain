"""Numerical comparison of model predictions with atomistic reference labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress

from NepTrain import NepTrainError

class WorkflowIterationError(RuntimeError, NepTrainError):
    """Raised when a scientific prediction or workflow check fails."""
from .data import reference_energy, reference_forces


PREDICTION_METRIC_BASIS = "per_atom_v1"


@dataclass(frozen=True)
class ParitySeries:
    """Store paired components in a common physical unit.

    Parameters
    ----------
    reference, predicted : array_like
        Values in matching component order, flattened to float64 vectors.
    unit : str
        Unit of both vectors, for example eV/atom or eV/Å.
    """

    reference: np.ndarray
    predicted: np.ndarray
    unit: str

    def __post_init__(self) -> None:
        reference = np.asarray(self.reference, dtype=np.float64).reshape(-1)
        predicted = np.asarray(self.predicted, dtype=np.float64).reshape(-1)
        if reference.shape != predicted.shape:
            raise ValueError(
                "parity reference and prediction arrays must have equal shape"
            )
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "predicted", predicted)


@dataclass(frozen=True)
class PredictionEvaluation:
    """Store the metrics and optional parity data from one inference pass.

    Parameters
    ----------
    metrics : mapping of str to float
        Aggregate scores keyed by metric name, such as force_rmse.
    comparisons : mapping of str to ParitySeries, optional
        Component pairs keyed by observable, such as force or mforce.
    """

    metrics: Mapping[str, float]
    comparisons: Mapping[str, ParitySeries] = field(default_factory=dict)


PredictionRunner = Callable[
    [Path, Sequence[Atoms], str],
    PredictionEvaluation,
]


def _rmse(reference: np.ndarray, prediction: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if reference.shape != prediction.shape:
        raise WorkflowIterationError(
            f"prediction shape {prediction.shape} does not match labels {reference.shape}"
        )
    return float(np.sqrt(np.mean(np.square(prediction - reference))))


def r2_score(reference: np.ndarray, prediction: np.ndarray) -> float:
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
        "r2": r2_score(reference, prediction),
        "outlier_fraction": float(
            np.mean(np.abs(prediction - reference) > tolerance)
        ),
    }


def evaluation_quality(
    evaluation: PredictionEvaluation,
    frames: Sequence[Atoms],
) -> dict[str, Any]:
    """Measure outliers and R², retaining separate force scores per element.

    Parameters
    ----------
    evaluation : PredictionEvaluation
        Reference/prediction pairs from a single inference pass.
    frames : sequence of ase.Atoms
        Structures in prediction order. Each atom owns three consecutive
        Cartesian components in the flattened force series.

    Returns
    -------
    dict
        R² and outlier fraction per observable, and force R² per element.
    """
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
            quality["element_force_r2"][symbol] = r2_score(
                force.reference[mask], force.predicted[mask]
            )
    return quality


class NonfinitePrediction(ValueError):
    """Raised when the diagnostic contains a nonfinite model prediction."""


def metrics_with_pressure_bias(
    evaluation: PredictionEvaluation, frames: Sequence[Atoms]
) -> dict[str, float]:
    """Include the signed mean pressure error for frames with valid volumes.

    Parameters
    ----------
    evaluation : PredictionEvaluation
        Prediction errors and paired per-atom virials, with six or nine
        components in frame order. The virial unit is eV/atom.
    frames : sequence of ase.Atoms
        Structures in prediction order with cell volumes in cubic angstrom.

    Returns
    -------
    dict
        The original metrics and, when available, pressure_bias_GPa. Positive
        bias means that the predicted virial trace exceeds the reference.

    Raises
    ------
    ValueError
        If the virial does not have six or nine components.
    NonfinitePrediction
        If any reported metric is nonfinite.
    """
    metrics = dict(evaluation.metrics)
    virial = evaluation.comparisons.get("virial")
    if virial is not None:
        reference = np.asarray(virial.reference).reshape(len(frames), -1)
        predicted = np.asarray(virial.predicted).reshape(reference.shape)
        components = predicted - reference
        if components.shape[1] == 9:
            trace = components[:, [0, 4, 8]].sum(axis=1)
        elif components.shape[1] == 6:
            trace = components[:, :3].sum(axis=1)
        else:
            raise ValueError("per-frame virial must have six or nine components")
        volumes = np.array([abs(f.cell.volume) for f in frames])
        if np.all(np.isfinite(volumes) & (volumes > 0)):
            error = trace * [len(frame) for frame in frames] / (3 * volumes)
            metrics["pressure_bias_GPa"] = float(np.mean(error) * 160.2176634)
    if not all(isfinite(float(v)) for v in metrics.values()):
        raise NonfinitePrediction("model diagnostic contains nonfinite predictions")
    return metrics


def _force_components(
    frames: Sequence[Atoms], blocks: Sequence[np.ndarray], name: str
) -> np.ndarray:
    """Check atom ownership before joining frame-local Cartesian components."""
    if len(frames) == 1 and isinstance(blocks, np.ndarray):
        size = len(frames[0])
        if blocks.shape in ((size, 3), (3 * size,)):
            blocks = (blocks,)
    if len(blocks) != len(frames):
        raise WorkflowIterationError(
            f"{name} has {len(blocks)} frame blocks; expected {len(frames)}"
        )
    rows = []
    for index, (frame, block) in enumerate(zip(frames, blocks)):
        values = np.asarray(block)
        if values.shape not in ((len(frame), 3), (3 * len(frame),)):
            raise WorkflowIterationError(
                f"{name} frame {index} has shape {values.shape}; "
                f"expected three components for each of {len(frame)} atoms"
            )
        rows.append(values.reshape(-1, 3))
    return np.concatenate(rows)


def _virial_tensors(blocks, count: int, name: str) -> np.ndarray:
    """Return one row-major tensor per frame, expanding ASE Voigt vectors."""
    if count == 1 and np.shape(blocks) in ((6,), (9,), (3, 3)):
        blocks = (blocks,)
    if np.isscalar(blocks) or getattr(blocks, "ndim", None) == 0:
        raise WorkflowIterationError(f"{name} has shape (); expected a tensor per frame")
    if len(blocks) != count:
        raise WorkflowIterationError(f"{name} has shape with {len(blocks)} frames; expected {count}")
    rows = []
    for index, block in enumerate(blocks):
        values = np.asarray(block, dtype=float)
        if values.shape == (6,):
            values = voigt_6_to_full_3x3_stress(values)
        elif values.shape not in ((9,), (3, 3)):
            raise WorkflowIterationError(
                f"{name} has shape {values.shape} in frame {index}; expected six or nine components"
            )
        rows.append(values.reshape(9))
    return np.asarray(rows)


def compare_predictions(
    frames: Sequence[Atoms],
    energy: np.ndarray,
    forces: Sequence[np.ndarray],
    virial_per_atom: Sequence[np.ndarray] | np.ndarray,
    magnetic_forces: Sequence[np.ndarray] | None = None,
) -> PredictionEvaluation:
    """Compare one inference pass with the reference labels in frame order.

    Parameters
    ----------
    frames : sequence of ase.Atoms
        Labeled structures, each with total energy and cell virial in eV.
        Spin structures additionally carry magnetic force labels.
    energy : array_like
        One predicted total energy in eV per frame, as a vector or a column.
    forces : sequence of ndarray
        One (n_atoms, 3) force array in eV/Å per frame. A flat vector of
        three consecutive components per atom is also accepted per frame.
    virial_per_atom : array_like
        One mean virial per frame in eV/atom. Six components use ASE Voigt
        order (xx, yy, zz, yz, xz, xy). Nine use row-major order, flat or
        3 by 3. RMSE compares all nine tensor entries in either case.
    magnetic_forces : sequence of ndarray, optional
        One (n_atoms, 3) array in eV/μB per frame for a spin model.

    Returns
    -------
    PredictionEvaluation
        Per-component RMSE and paired values. Energy and virial use
        eV/atom. Forces retain the units supplied by the backend.

    Raises
    ------
    WorkflowIterationError
        If the input is empty, frame or component counts differ, or
        magnetic force predictions are missing for spin data.
    """
    if not frames:
        raise WorkflowIterationError("evaluation requires at least one labeled frame")
    atom_counts = np.asarray([len(frame) for frame in frames], dtype=float)
    reference_energy_values = np.asarray(
        [reference_energy(frame) for frame in frames], dtype=float
    ) / atom_counts
    predicted_energy = np.asarray(energy).reshape(-1)
    if len(predicted_energy) != len(frames):
        raise WorkflowIterationError(
            f"energy prediction count is {len(predicted_energy)}; expected {len(frames)}"
        )
    predicted_energy = predicted_energy / atom_counts
    reference_force = _force_components(
        frames, [reference_forces(frame) for frame in frames], "reference force"
    )
    predicted_force = _force_components(frames, forces, "predicted force")
    values = {
        "energy": (reference_energy_values, predicted_energy, "eV/atom"),
        "force": (reference_force, predicted_force, "eV/Å"),
    }
    virial_indices = [
        idx
        for idx, frame in enumerate(frames)
        if frame.info.get("virial") is not None
    ]
    if virial_indices and virial_per_atom is not None:
        predicted_virial = _virial_tensors(
            virial_per_atom, len(frames), "predicted virial"
        )
        reference_virial = _virial_tensors(
            [frames[idx].info["virial"] for idx in virial_indices],
            len(virial_indices),
            "reference virial",
        ) / atom_counts[virial_indices, None]
        values["virial"] = (
            reference_virial,
            predicted_virial[virial_indices],
            "eV/atom",
        )
    if "spin" in frames[0].arrays:
        if magnetic_forces is None:
            raise WorkflowIterationError("spin evaluation requires magnetic force predictions")
        values["mforce"] = (
            _force_components(
                frames, [frame.arrays["mforce"] for frame in frames], "reference mforce"
            ),
            _force_components(frames, magnetic_forces, "predicted mforce"),
            "eV/μB",
        )
    metrics = {
        f"{name}_rmse": _rmse(reference, predicted)
        for name, (reference, predicted, _) in values.items()
    }
    comparisons = {
        name: ParitySeries(reference, predicted, unit)
        for name, (reference, predicted, unit) in values.items()
    }
    return PredictionEvaluation(metrics, comparisons)
