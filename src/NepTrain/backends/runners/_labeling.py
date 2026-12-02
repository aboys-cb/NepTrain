"""Common input checks and ASE calculator labeling for teacher models."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator
from ase.stress import voigt_6_to_full_3x3_stress

from NepTrain.scientific.xyz import read_atoms, write_extxyz


def validated_model_path(
    model: str | Path,
    device: str,
    precision: str,
    *,
    backend: str,
    error_type: type[RuntimeError],
) -> Path:
    """Check the checkpoint and common model-worker options before inference."""
    path = Path(model).expanduser().resolve()
    if not path.is_file():
        raise error_type(f"{backend} model does not exist: {path}")
    if device not in {"cpu", "cuda"}:
        raise error_type("device must be cpu or cuda")
    if precision not in {"float32", "float64"}:
        raise error_type("precision must be float32 or float64")
    return path


def label_with_calculator(
    source: str | Path,
    output: str | Path,
    make_calculator: Callable[[], Calculator],
    *,
    backend: str,
    error_type: type[RuntimeError],
) -> list[Atoms]:
    """Label ordinary structures with one ASE calculator and write extxyz.

    Parameters
    ----------
    source, output : str or Path
        Input structures and destination for all labeled frames.
    make_calculator : callable
        Construct the calculator once, after checking the input for spin.
    backend : str
        Backend name to use in diagnostics.
    error_type : type of RuntimeError
        Exception used for invalid labels and inference failures.

    Returns
    -------
    list of Atoms
        Labeled frames in input order. Energy is in eV, forces have shape
        (n_atoms, 3) in eV/Å, and the full-cell virial has shape (3, 3)
        in eV. The virial is minus the ASE stress times the cell volume.
    """
    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    loaded = read_atoms(source_path, index=":")
    frames = loaded if isinstance(loaded, list) else [loaded]
    if not frames:
        raise error_type(f"input contains no structures: {source_path}")
    if any("spin" in frame.arrays for frame in frames):
        raise error_type(
            f"the {backend} runner does not emit magnetic forces for spin inputs"
        )

    calculator = make_calculator()
    labeled = []
    for index, source_frame in enumerate(frames):
        frame = source_frame.copy()
        if not np.all(frame.pbc):
            raise error_type(f"frame {index}: periodic boundary conditions (pbc=[True, True, True]) are required for virial/stress")
        volume = float(frame.get_volume())
        if not np.isfinite(volume) or volume <= 0.0:
            raise error_type(f"frame {index}: a positive cell volume is required")
        frame.calc = calculator
        try:
            energy = float(frame.get_potential_energy())
            forces = np.asarray(frame.get_forces(), dtype=np.float64)
            stress = np.asarray(frame.get_stress(), dtype=np.float64)
            if stress.shape == (6,):
                stress = voigt_6_to_full_3x3_stress(stress)
            elif stress.shape != (3, 3):
                raise error_type(
                    f"{backend} stress must have shape (6,) or (3, 3), got {stress.shape}"
                )
        except Exception as error:
            raise error_type(f"frame {index}: {backend} inference failed: {error}") from error
        if forces.shape != (len(frame), 3):
            raise error_type(f"frame {index}: {backend} forces have shape {forces.shape}")
        if (
            not np.isfinite(energy)
            or not np.isfinite(forces).all()
            or not np.isfinite(stress).all()
        ):
            raise error_type(f"frame {index}: {backend} returned non-finite labels")
        frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
        frame.info["virial"] = -stress * volume
        labeled.append(frame)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_extxyz(output_path, labeled)
    return labeled
