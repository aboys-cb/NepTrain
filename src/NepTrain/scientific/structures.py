"""Deterministic structure-file reader with self-overwrite protection."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ase import Atoms
from ase.io.extxyz import XYZError

from NepTrain import NepTrainError
from NepTrain.runtime.content_addressing import is_regular_file, same_file
from .xyz import read_atoms


class StructureReadError(ValueError, NepTrainError):
    """Raised when a structure file or directory cannot be read cleanly."""


def read_structures(
    source: str | Path,
    *,
    patterns: Sequence[str] = ("*.xyz", "*.extxyz", "*.vasp", "POSCAR*"),
    allow_empty: bool = False,
    exclude_output: Path | None = None,
) -> list[Atoms]:
    """Read every matching structure in deterministic order and fail closed on errors."""
    path = Path(source).expanduser()
    if not path.exists():
        raise StructureReadError(f"structure input does not exist: {path}")
    if path.is_dir():
        matched: set[Path] = set()
        for pattern in patterns:
            matched.update(p for p in path.rglob(pattern) if p.is_file())
        files = tuple(sorted(matched))
    else:
        files = (path,)
    frames: list[Atoms] = []
    for file_path in files:
        if exclude_output is not None and same_file(file_path, exclude_output):
            if path.is_dir():
                continue
            raise StructureReadError(f"input and output refer to the same file: {path}")
        if not is_regular_file(file_path):
            raise StructureReadError(f"structure input does not exist: {file_path}")
        if file_path.stat().st_size == 0 or not file_path.read_text(encoding="utf-8", errors="ignore").strip():
            if allow_empty:
                continue
            raise StructureReadError(f"structure input is empty: {file_path}")
        try:
            loaded = read_atoms(file_path, index=":")
        except (OSError, ValueError, KeyError, IndexError, XYZError) as error:
            raise StructureReadError(
                f"cannot read structure input {file_path}: {error}"
            ) from error
        if isinstance(loaded, Atoms):
            loaded = [loaded]
        frames.extend(loaded)
    if not frames and not allow_empty:
        raise StructureReadError(f"no structures found in {path}")
    return frames


__all__ = ["StructureReadError", "read_structures"]
