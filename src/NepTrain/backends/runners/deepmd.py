"""Run a local DeePMD model through NepTrain's model-label protocol."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path

from ase import Atoms
from ase.calculators.calculator import Calculator

from ._labeling import label_with_calculator, validated_model_path


class DeepmdRunnerError(RuntimeError):
    """Raised when DeePMD cannot produce the required training labels."""


CalculatorFactory = Callable[[Path, str, str, str | None], Calculator]


def _deepmd_calculator(
    model: Path,
    device: str,
    precision: str,
    head: str | None,
) -> Calculator:
    saved_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    saved_prec = os.environ.get("DP_INTERFACE_PREC")
    try:
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        else:
            try:
                import torch
            except ImportError as error:
                raise DeepmdRunnerError(
                    "CUDA inference for DPA models requires PyTorch"
                ) from error
            if not torch.cuda.is_available():
                raise DeepmdRunnerError(
                    "device is cuda but PyTorch cannot access a CUDA device"
                )
        os.environ["DP_INTERFACE_PREC"] = (
            "low" if precision == "float32" else "high"
        )
        try:
            from deepmd.calculator import DP
        except ImportError as error:
            raise DeepmdRunnerError(
                "DeePMD-kit is not installed; install NepTrain with the "
                "'deepmd' extra"
            ) from error
        return DP(model=str(model), head=head)
    finally:
        if saved_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved_cuda
        if saved_prec is None:
            os.environ.pop("DP_INTERFACE_PREC", None)
        else:
            os.environ["DP_INTERFACE_PREC"] = saved_prec


def label_frames(
    model: str | Path,
    source: str | Path,
    output: str | Path,
    *,
    device: str,
    precision: str,
    head: str | None = None,
    calculator_factory: CalculatorFactory = _deepmd_calculator,
) -> list[Atoms]:
    """Label structures with one local model supported by DeePMD-kit."""

    model_path = validated_model_path(
        model, device, precision, backend="DeePMD", error_type=DeepmdRunnerError
    )
    if head is not None and not head.strip():
        raise DeepmdRunnerError("head must not be empty")

    return label_with_calculator(
        source,
        output,
        lambda: calculator_factory(model_path, device, precision, head),
        backend="DeePMD",
        error_type=DeepmdRunnerError,
    )
