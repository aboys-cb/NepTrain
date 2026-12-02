"""NEPAdapters/SOAP descriptor calculators and structure-level feature reduction."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms


GLOBAL_MEAN = "global_mean"
ELEMENTWISE_MEAN_STD = "elementwise_mean_std"
DESCRIPTOR_REDUCTIONS = frozenset({GLOBAL_MEAN, ELEMENTWISE_MEAN_STD})


def _nep_adapters():
    try:
        import nep_adapters
    except ImportError as error:
        raise RuntimeError(
            "NEPAdapters is required. Install a matching nep-adapters wheel."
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
            from dscribe.descriptors import SOAP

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
    unknown = sorted(
        {
            str(symbol)
            for structure in structures
            for symbol in structure.get_chemical_symbols()
        }
        - set(element_order)
    )
    if unknown:
        raise ValueError(
            "descriptor element order is missing elements: " + ", ".join(unknown)
        )

    rows: list[np.ndarray] = []
    offset = 0
    for structure in structures:
        stop = offset + len(structure)
        block = values[offset:stop]
        offset = stop
        if reduction == GLOBAL_MEAN:
            rows.append(block.mean(axis=0))
            continue
        symbols = np.asarray(structure.get_chemical_symbols())
        channels: list[np.ndarray] = []
        for element in element_order:
            selected = block[symbols == element]
            if len(selected):
                channels.extend((selected.mean(axis=0), selected.std(axis=0)))
            else:
                zeros = np.zeros(values.shape[1], dtype=np.float64)
                channels.extend((zeros, zeros.copy()))
        rows.append(np.concatenate(channels))
    return np.vstack(rows)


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
