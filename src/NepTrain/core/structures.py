"""Strict, deterministic structure-file loading shared by CLI adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from ase import Atoms
from ase.io.extxyz import XYZError

from NepTrain import NepTrainError
from .content_addressing import is_regular_file
from .xyz import read_atoms


class StructureReadError(RuntimeError, NepTrainError):
    """Raised when an input cannot be turned into one or more structures."""


def read_structures(
    source: str | Path,
    *,
    patterns: Sequence[str] = ("*.xyz", "*.extxyz", "*.vasp", "POSCAR*"),
    allow_empty: bool = False,
) -> list[Atoms]:
    """Read every matching structure and fail instead of returning partial data."""

    path = Path(source).expanduser()
    files: Iterable[Path]
    if path.is_dir():
        files = sorted(
            {
                candidate
                for pattern in patterns
                for candidate in path.glob(pattern)
                if is_regular_file(candidate)
            }
        )
    else:
        files = (path,)
    frames: list[Atoms] = []
    for file_path in files:
        if not is_regular_file(file_path):
            raise StructureReadError(
                f"structure input does not exist: {file_path}"
            )
        if allow_empty and file_path.stat().st_size == 0:
            continue
        try:
            loaded = read_atoms(file_path, index=":")
        except Exception as error:
            # ASE uses an OSError subclass for malformed EXTXYZ content.
            if isinstance(error, OSError) and not isinstance(error, (XYZError, FileNotFoundError)):
                raise
            raise StructureReadError(
                f"failed to read structure input {file_path}: {error}"
            ) from error
        frames.extend(loaded if isinstance(loaded, list) else [loaded])
    if not frames and not allow_empty:
        raise StructureReadError(f"no structures found in {path}")
    return frames


__all__ = ["StructureReadError", "read_structures"]
