"""Run a local MACE checkpoint through NepTrain's model-label protocol."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ase import Atoms
from ase.calculators.calculator import Calculator

from ._labeling import label_with_calculator, validated_model_path


class MaceRunnerError(RuntimeError):
    """Raised when MACE cannot produce the required training labels."""


CalculatorFactory = Callable[[Path, str, str], Calculator]


def _mace_calculator(model: Path, device: str, precision: str) -> Calculator:
    try:
        from mace.calculators import MACECalculator
    except ImportError as error:
        raise MaceRunnerError(
            "MACE is not installed; install NepTrain with the 'mace' extra"
        ) from error
    return MACECalculator(
        model_paths=str(model),
        device=device,
        default_dtype=precision,
    )


def label_frames(
    model: str | Path,
    source: str | Path,
    output: str | Path,
    *,
    device: str,
    precision: str,
    calculator_factory: CalculatorFactory = _mace_calculator,
) -> list[Atoms]:
    """Label ordinary periodic structures and write canonical extxyz."""

    model_path = validated_model_path(
        model, device, precision, backend="MACE", error_type=MaceRunnerError
    )

    return label_with_calculator(
        source,
        output,
        lambda: calculator_factory(model_path, device, precision),
        backend="MACE",
        error_type=MaceRunnerError,
    )
