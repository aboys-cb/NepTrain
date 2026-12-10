"""NEPAdapters/SOAP descriptor calculators and structure-level feature reduction."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from NepTrain import NepTrainError


class DescriptorDependencyError(RuntimeError, NepTrainError):
    """Descriptor backend dependency could not be loaded."""


GLOBAL_MEAN = "global_mean"
ELEMENTWISE_MEAN_STD = "elementwise_mean_std"
DESCRIPTOR_REDUCTIONS = frozenset({GLOBAL_MEAN, ELEMENTWISE_MEAN_STD})


def _nep_adapters():
    try:
        import nep_adapters
    except ImportError as error:
        raise DescriptorDependencyError(
            "NEP descriptors require NEPAdapters. Install a matching nep-adapters wheel in this Python environment."
        ) from error
    return nep_adapters


def _open_nep_calculator(model_file: str | Path, requested: str = "auto"):
    """Open NEPCalculator once with fail-closed explicit backend selection."""
    normalized = "cuda" if requested == "gpu" else requested
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError("backend must be auto, cpu, or cuda")
    nep_adapters = _nep_adapters()
    if normalized != "auto":
        status = nep_adapters.backend_status(normalized)
        if not status.available:
            raise RuntimeError(
                f"NEPAdapters {normalized} backend unavailable: {status.detail}"
            )
        return normalized, nep_adapters.NEPCalculator(model_file, backend=normalized)

    status = nep_adapters.backend_status("cuda")
    if status.available:
        try:
            return "cuda", nep_adapters.NEPCalculator(model_file, backend="cuda")
        except nep_adapters.NepAdaptersError:
            pass
    return "cpu", nep_adapters.NEPCalculator(model_file, backend="cpu")


def resolve_backend(model_file: str | Path, requested: str = "auto") -> str:
    """Resolve auto/cpu/cuda without silently changing explicit choices."""
    backend, calc = _open_nep_calculator(model_file, requested)
    calc.close()
    return backend


class Nep3Calculator:
    """Single-load NEPAdapters calculator facade (fixes double model loading)."""

    def __init__(self, model_file: str | Path = "nep.txt", backend: str = "auto"):
        self.backend, self._calculator = _open_nep_calculator(model_file, backend)
        self.model_info = self._calculator.model_info
        self.element_list = list(self.model_info.elements)
        self.type_dict = dict(self._calculator.type_dict)

    def close(self) -> None:
        self._calculator.close()

    def __enter__(self) -> "Nep3Calculator":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    @staticmethod
    def _structures(structures: Iterable[Atoms] | Atoms) -> list[Atoms]:
        if isinstance(structures, Atoms):
            return [structures]
        return list(structures)

    def get_descriptors(self, structure: Atoms) -> np.ndarray:
        if self.model_info.supports("spin"):
            return self._calculator.get_spin_descriptor(structure)
        return self._calculator.get_descriptor(structure)

    def get_structure_descriptors(self, structure: Atoms) -> np.ndarray:
        return self.get_descriptors(structure).mean(axis=0)

    def get_structures_descriptors(self, structures: Iterable[Atoms]) -> np.ndarray:
        frames = self._structures(structures)
        if not frames:
            return np.empty((0, self.model_info.descriptor_dim), dtype=np.float64)
        if self.model_info.supports("spin"):
            return self._calculator.get_spin_structures_descriptor(frames)
        return self._calculator.get_structures_descriptor(frames)

    def get_structures_atomic_descriptors(self, structures: Iterable[Atoms]) -> np.ndarray:
        frames = self._structures(structures)
        if not frames:
            return np.empty((0, self.model_info.descriptor_dim), dtype=np.float64)
        if self.model_info.supports("spin"):
            return self._calculator.predict_spin_descriptors(frames)
        return self._calculator.get_structures_descriptor(frames, mean_descriptor=False)

    def calculate(self, structures: Iterable[Atoms] | Atoms, mean_virial: bool = True):
        frames = self._structures(structures)
        if self.model_info.supports("spin"):
            prediction = self._calculator.predict_spin_structures(frames)
        else:
            prediction = self._calculator.predict_structures(frames)
        return (
            prediction.energy,
            prediction.force_blocks(),
            prediction.virial_blocks(mean=mean_virial),
        )

    def calculate_spin(self, structures: Iterable[Atoms] | Atoms, mean_virial: bool = True):
        prediction = self._calculator.predict_spin_structures(self._structures(structures))
        return (
            prediction.energy,
            prediction.force_blocks(),
            prediction.virial_blocks(mean=mean_virial),
            prediction.mforce_blocks(),
        )


class DescriptorCalculator:
    """Unified NEP or SOAP descriptor calculator with explicit resource cleanup."""

    def __init__(self, calculator_type: str = "nep", **calculator_kwargs):
        self.calculator_type = calculator_type
        if calculator_type == "nep":
            self.calculator = Nep3Calculator(**calculator_kwargs)
            self.feature_dim: int = int(self.calculator.model_info.descriptor_dim)
        elif calculator_type == "soap":
            try:
                from dscribe.descriptors import SOAP
            except ImportError as error:
                raise DescriptorDependencyError(
                    f"Cannot load SOAP ({error}). Install it with: python -m pip install 'NepTrain[soap]'; "
                    "or pass --nep PATH to a trained NEP model."
                ) from error

            self.calculator = SOAP(**calculator_kwargs, dtype="float32")
            self.feature_dim = int(self.calculator.get_number_of_features())
        else:
            raise ValueError("calculator_type must be nep or soap")

    def close(self) -> None:
        if hasattr(self.calculator, "close"):
            self.calculator.close()

    def __enter__(self) -> "DescriptorCalculator":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def get_structures_descriptors(self, structures: Iterable[Atoms]) -> np.ndarray:
        frames = list(structures)
        if not frames:
            return np.empty((0, self.feature_dim), dtype=np.float64)
        if self.calculator_type == "nep":
            return self.calculator.get_structures_descriptors(frames)
        return np.asarray(
            [self.calculator.create_single(frame).mean(0) for frame in frames],
            dtype=np.float64,
        )

    def get_structures_atomic_descriptors(self, structures: Iterable[Atoms]) -> np.ndarray:
        frames = list(structures)
        if not frames:
            return np.empty((0, self.feature_dim), dtype=np.float64)
        if self.calculator_type == "nep":
            return self.calculator.get_structures_atomic_descriptors(frames)
        return np.concatenate(
            [np.asarray(self.calculator.create_single(frame), dtype=np.float64) for frame in frames],
            axis=0,
        )


def descriptor_elements(structures: Sequence[Any]) -> tuple[str, ...]:
    """Return the stable sorted element order shared by a descriptor collection."""
    return tuple(
        sorted(
            {
                str(symbol)
                for structure in structures
                for symbol in structure.get_chemical_symbols()
            }
        )
    )


def reduce_atomic_descriptors(
    structures: Sequence[Any],
    atomic_descriptors: np.ndarray,
    *,
    reduction: str,
    elements: Sequence[str] | None = None,
) -> np.ndarray:
    """Reduce flat per-atom rows to one feature row per structure.

    Fixes empty-structure width under ``elementwise_mean_std`` so the returned
    empty array has shape ``(0, 2 * len(elements) * D)``.
    """
    if reduction not in DESCRIPTOR_REDUCTIONS:
        raise ValueError("descriptor reduction must be global_mean or elementwise_mean_std")
    values = np.asarray(atomic_descriptors, dtype=np.float64)
    expected_atoms = sum(len(structure) for structure in structures)
    if values.ndim != 2 or len(values) != expected_atoms:
        raise ValueError(
            "atomic descriptors must be a two-dimensional array with one row per atom"
        )
    if values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("atomic descriptors must contain finite feature rows")
    element_order = tuple(elements or descriptor_elements(structures))
    if not structures:
        width = (
            values.shape[1]
            if reduction == GLOBAL_MEAN
            else max(1, len(element_order)) * 2 * values.shape[1]
        )
        return np.empty((0, width), dtype=np.float64)
    if not element_order:
        raise ValueError("descriptor element order cannot be empty")
    channels = set(element_order)
    width = values.shape[1]
    result = np.zeros(
        (
            len(structures),
            width if reduction == GLOBAL_MEAN else 2 * len(element_order) * width,
        )
    )
    row, offset = 0, 0
    # Consecutive MD frames usually have identical atom ordering. Reduce the whole
    # run across its atom axis, still using two-pass float64 means and deviations.
    for symbols, frames in groupby(
        structures, key=lambda f: tuple(f.get_chemical_symbols())
    ):
        count = sum(1 for _ in frames)
        present = set(symbols)
        unknown = sorted(present.difference(channels))
        if unknown:
            raise ValueError(
                "descriptor element order is missing elements: " + ", ".join(unknown)
            )
        stop = offset + count * len(symbols)
        block = values[offset:stop].reshape(count, len(symbols), width)
        rows = result[row : row + count]
        if reduction == GLOBAL_MEAN:
            rows[:] = block.mean(axis=1)
        else:
            rows = rows.reshape(count, len(element_order), 2, width)
            names = np.asarray(symbols)
            for idx, element in enumerate(element_order):
                if element not in present:
                    continue
                selected = np.take(block, np.flatnonzero(names == element), axis=1)
                rows[:, idx, 0] = selected.mean(axis=1)
                rows[:, idx, 1] = selected.std(axis=1)
        row += count
        offset = stop
    return result


__all__ = [
    "DESCRIPTOR_REDUCTIONS",
    "DescriptorCalculator",
    "ELEMENTWISE_MEAN_STD",
    "GLOBAL_MEAN",
    "Nep3Calculator",
    "descriptor_elements",
    "reduce_atomic_descriptors",
    "resolve_backend",
]
