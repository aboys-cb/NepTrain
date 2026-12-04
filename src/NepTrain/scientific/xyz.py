"""Canonical ASE EXTXYZ I/O with GPUMD row-major virials and full-precision spin."""

from __future__ import annotations

from copy import copy
from io import StringIO
from pathlib import Path
import re
from typing import Iterable

import numpy as np
from ase import Atoms
from ase.io import iread, read, write
from ase.io.extxyz import key_val_str_to_dict
from ase.io.formats import filetype


_FIELD = re.compile(
    r"""([^\s=]+)\s*=\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|"""
    r"""\{(?:\\.|[^}\\])*\}|\[(?:\\.|[^\]\\])*\]|\S+)"""
)


def _read_header(header: str) -> dict:
    info = key_val_str_to_dict(header)
    keys = [key for key in info if key.lower() == "virial"]
    if keys:
        if header.lower().count("virial") > 1:
            count = sum(match[1].lower() == "virial" for match in _FIELD.finditer(header))
            if count != 1:
                raise ValueError("expected one virial per frame")
        key = keys[0]
        virial = np.asarray(info[key], dtype=float)
        if virial.size != 9 or not np.isfinite(virial).all():
            raise ValueError("virial must contain nine finite components")
        if key != "virial":
            del info[key]
        # ASE interprets lowercase virial as a column-major matrix.
        info["virial"] = virial.T.reshape(3, 3)
    return info


def read_atoms(path: str | Path, index=None, *, format: str | None = None):
    """Read structures, decoding row-major virials in EXTXYZ inputs."""
    fmt = format or filetype(str(path))
    if fmt == "extxyz":
        return read(path, index=index, format=fmt, properties_parser=_read_header)
    return read(path, index=index, format=fmt)


def iread_extxyz(path: str | Path, index: str = ":"):
    """Stream EXTXYZ structures with row-major virials."""
    return iread(path, index=index, format="extxyz", properties_parser=_read_header)


def extxyz_offsets(path: str | Path) -> np.ndarray:
    """Locate raw trajectory occurrences for O(1) random-access frame loading."""
    offsets: list[int] = []
    with open(path, "rb") as stream:
        while line := stream.readline():
            if not line.strip() or line.lstrip().startswith(b"VEC"):
                continue
            offsets.append(stream.tell() - len(line))
            for _ in range(1 + int(line)):
                if not stream.readline():
                    raise ValueError("incomplete EXTXYZ frame")
    return np.asarray(offsets, dtype=np.int64)


def read_extxyz_at(path: str | Path, offsets: Iterable[int]) -> list[Atoms]:
    frames: list[Atoms] = []
    with open(path, "rb") as stream:
        for offset in offsets:
            stream.seek(int(offset))
            first = stream.readline()
            block = first + b"".join(stream.readline() for _ in range(1 + int(first)))
            while (line := stream.readline()).lstrip().startswith(b"VEC"):
                block += line
            frames.append(read_atoms(StringIO(block.decode()), format="extxyz"))
    return frames


def _encode_frame(atoms: Atoms) -> Atoms:
    has_virial = "virial" in atoms.info
    active = atoms.arrays.get("spin_active")
    encode_active = active is not None and (
        active.dtype.kind == "b"
        or (active.dtype.kind == "f" and np.isin(active, (0, 1)).all())
    )
    if not has_virial and not encode_active:
        return atoms
    frame = copy(atoms)
    if has_virial:
        frame.info = {**atoms.info, "virial": np.asarray(atoms.info["virial"]).ravel()}
    if encode_active:
        frame.arrays = {**atoms.arrays, "spin_active": active.astype(np.int32)}
    return frame


def _has_spin_arrays(frames: list[Atoms]) -> bool:
    return any("spin" in f.arrays or "mforce" in f.arrays for f in frames)


def write_extxyz(
    path: str | Path,
    frames: Atoms | Iterable[Atoms],
    *,
    append: bool = False,
    full_precision: bool | None = None,
) -> Path:
    """Write canonical EXTXYZ with row-major virials and automatic full-precision spin.

    When ``spin`` or ``mforce`` arrays are present (or ``full_precision=True``),
    uses ``%.17g`` float formatting so spin vectors and magnetic forces are
    never silently truncated to 8 decimal places.
    """
    frame_list = [frames] if isinstance(frames, Atoms) else list(frames)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    use_high_prec = _has_spin_arrays(frame_list) if full_precision is None else full_precision
    encoded = [_encode_frame(frame) for frame in frame_list]
    if use_high_prec:
        from .spin import write_spin_extxyz

        write_spin_extxyz(target, encoded, append=append)
    else:
        write(target, encoded, format="extxyz", append=append)
    return target
