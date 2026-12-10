"""Deterministic structure-file reader with self-overwrite protection."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

from ase import Atoms
from ase.io.extxyz import XYZError
from ase.io.formats import filetype

from NepTrain import NepTrainError
from NepTrain.runtime.content_addressing import is_regular_file, same_file
from ._fast_xyz import iter_frames
from .xyz import _read_header, read_atoms


class StructureReadError(ValueError, NepTrainError):
    """Raised when a structure file or directory cannot be read cleanly."""


def iter_structure_file(path: Path, *, allow_empty: bool = False) -> Iterator[Atoms]:
    """Iterate an EXTXYZ file without loading its whole text or all its Atoms at once."""
    if not is_regular_file(path):
        raise StructureReadError(f"structure input does not exist: {path}")
    with path.open(encoding="utf-8", errors="ignore") as stream:
        if not any(chunk.strip() for chunk in iter(lambda: stream.read(8192), "")):
            if allow_empty:
                return
            raise StructureReadError(f"structure input is empty: {path}")
    try:
        fmt = filetype(str(path))
        if fmt == "extxyz":
            yield from iter_frames(path, _read_header)
        else:
            yield from read_atoms(path, index=":", format=fmt)
    except (OSError, ValueError, KeyError, IndexError, XYZError) as error:
        raise StructureReadError(f"cannot read structure input {path}: {error}") from error


def read_structures(
    source: str | Path,
    *,
    patterns: Sequence[str] = ("*.xyz", "*.extxyz", "*.vasp", "POSCAR*"),
    allow_empty: bool = False,
    exclude_output: Path | None = None,
    require_spin: bool = False,
) -> list[Atoms]:
    """Read every matching structure in deterministic order and fail closed on errors."""
    if require_spin:
        from .spin import SpinDataError, validate_spin_structure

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
        for index, frame in enumerate(iter_structure_file(file_path, allow_empty=allow_empty), start=1):
            if require_spin:
                try:
                    if not validate_spin_structure(frame, require_mforce=False):
                        raise SpinDataError("missing per-atom spin:R:3")
                except SpinDataError as error:
                    raise StructureReadError(f"{file_path}, frame {index}: {error}") from error
            frames.append(frame)
    if not frames and not allow_empty:
        raise StructureReadError(f"no structures found in {path}")
    return frames


__all__ = ["StructureReadError", "iter_structure_file", "read_structures"]
