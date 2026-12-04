"""Canonical spin and magnetic-force data contract."""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import tempfile
from typing import Iterable

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io.extxyz import key_val_str_to_dict, parse_properties

from NepTrain import NepTrainError
from NepTrain.runtime.content_addressing import file_sha256
from .structures import StructureReadError, read_structures
from .xyz import read_atoms, write_extxyz


SPIN_KEY = "spin"
MFORCE_KEY = "mforce"
_SPIN_ALIASES = ("spins",)
_MFORCE_ALIASES = (
    "mforces",
    "force_mag",
    "forces_mag",
    "magnetic_force",
    "magnetic_forces",
)


class SpinDataError(ValueError, NepTrainError):
    """Raised when a structure violates the spin data contract."""


from ase.io import write as _ase_write
from NepTrain.runtime.persistence import staged_output
from .xyz import _encode_frame


def format_extxyz_frame(atoms: Atoms) -> str:
    """Serialize one frame via ASE extxyz and restore full %.17g precision for spin/mforce."""
    encoded = _encode_frame(atoms)
    fields = [
        key
        for key in (SPIN_KEY, MFORCE_KEY)
        if key in atoms.arrays and atoms.arrays[key].dtype.kind == "f"
    ]
    with StringIO() as buffer:
        _ase_write(buffer, encoded, format="extxyz")
        if not fields:
            return buffer.getvalue()
        buffer.seek(0)
        lines = [buffer.readline()]
        header = buffer.readline()
        lines.append(header)
        schema = key_val_str_to_dict(header)["Properties"]
        properties, order, _, _ = parse_properties(schema)
        offset = 0
        magnetic_columns: dict[str, slice] = {}
        for name in order:
            key, width = properties[name]
            if key in fields:
                magnetic_columns[key] = slice(offset, offset + width)
            offset += width
        for index, line in enumerate(buffer):
            row = line.split()
            if len(row) != offset:
                raise SpinDataError("extxyz atom row does not match its Properties schema")
            for key, columns in magnetic_columns.items():
                values = np.atleast_1d(atoms.arrays[key][index])
                row[columns] = [f"{value:.17g}" for value in values]
            lines.append(" ".join(row) + "\n")
        return "".join(lines)


def write_spin_extxyz(path: Path, frames: Iterable[Atoms], *, append: bool = False) -> None:
    """Write GPUMD-compatible extxyz with full precision atomically without truncating on error."""
    target = Path(path)
    if append and target.exists():
        payload = "".join(format_extxyz_frame(atoms) for atoms in frames)
        with target.open("a", encoding="utf-8") as output:
            output.write(payload)
        return
    with staged_output(target) as tmp, tmp.open("w", encoding="utf-8") as output:
        for atoms in frames:
            output.write(format_extxyz_frame(atoms))


def _vector_array(atoms: Atoms, key: str) -> np.ndarray | None:
    if key not in atoms.arrays:
        return None
    array = np.asarray(atoms.arrays[key], dtype=np.float64)
    if array.shape != (len(atoms), 3):
        raise SpinDataError(f"{key} must have shape (natoms, 3)")
    if not np.isfinite(array).all():
        raise SpinDataError(f"{key} contains non-finite values")
    return array


def canonicalize_spin_arrays(atoms: Atoms) -> Atoms:
    """Explicitly migrate legacy aliases to singular canonical array names.

    Normal validation deliberately does not call this function.  A migration
    must be written back to disk before a trainer or labeling task can consume it;
    otherwise the validated in-memory object and the file actually submitted
    can disagree.
    """

    for canonical, aliases in (
        (SPIN_KEY, _SPIN_ALIASES),
        (MFORCE_KEY, _MFORCE_ALIASES),
    ):
        names = [name for name in (canonical, *aliases) if name in atoms.arrays]
        if not names:
            continue
        source = names[0]
        reference = np.asarray(atoms.arrays[source])
        for name in names[1:]:
            if not np.array_equal(reference, atoms.arrays[name]):
                raise SpinDataError(
                    f"ambiguous {canonical}: {source} and {name} differ"
                )
        if canonical not in atoms.arrays:
            atoms.set_array(canonical, reference.copy())
        for alias in aliases:
            atoms.arrays.pop(alias, None)
    return atoms


def _reject_legacy_aliases(atoms: Atoms) -> None:
    aliases = [
        name
        for name in (*_SPIN_ALIASES, *_MFORCE_ALIASES)
        if name in atoms.arrays
    ]
    if aliases:
        names = ", ".join(sorted(aliases))
        raise SpinDataError(
            f"legacy spin field(s) {names} require explicit migration to "
            "the canonical spin/mforce fields"
        )


def validate_spin_structure(atoms: Atoms, *, require_mforce: bool) -> bool:
    """Validate one frame and return whether it is a spin frame."""

    _reject_legacy_aliases(atoms)
    spin = _vector_array(atoms, SPIN_KEY)
    mforce = _vector_array(atoms, MFORCE_KEY)
    if spin is None:
        if "spin_active" in atoms.arrays:
            raise SpinDataError("spin_active is present but spin is missing")
        if mforce is not None:
            raise SpinDataError("mforce is present but spin is missing")
        return False
    if require_mforce and mforce is None:
        raise SpinDataError("spin frame is missing mandatory mforce labels")
    if "spin_active" in atoms.arrays:
        active = np.asarray(atoms.arrays["spin_active"])
        if (
            active.shape != (len(atoms),)
            or not np.isin(active, [0, 1]).all()
            or not active.any()
        ):
            raise SpinDataError(
                "spin_active requires one binary value per atom and at least one active site"
            )
        inactive = active == 0
        if mforce is not None and np.any(mforce[inactive] != 0):
            raise SpinDataError(
                "unconstrained mforce entries must be zero constraint multipliers"
            )
    return True


def validate_constrained_elements(elements) -> None:
    """Validate the optional project default without inferring model semantics."""
    if elements is None:
        return
    if (
        not isinstance(elements, list)
        or not elements
        or any(
            not isinstance(symbol, str) or symbol not in atomic_numbers or symbol == "X"
            for symbol in elements
        )
        or len(set(elements)) != len(elements)
    ):
        raise SpinDataError(
            "labeling.constrained_elements must be a nonempty list of unique "
            "element symbols, for example [Fe, Co]"
        )


def apply_constraint_elements(atoms: Atoms, elements) -> Atoms:
    """Apply project defaults to a copy; an explicit site mask remains authoritative."""
    validate_constrained_elements(elements)
    if elements is None:
        return atoms
    if not validate_spin_structure(atoms, require_mforce=False):
        raise SpinDataError("labeling.constrained_elements requires spin:R:3 input")
    if "spin_active" in atoms.arrays:
        return atoms
    active = np.isin(atoms.get_chemical_symbols(), elements).astype(int)
    if not active.any():
        raise SpinDataError(
            "labeling.constrained_elements matches no atoms in this structure; "
            "choose elements present in the structure or supply spin_active"
        )
    frame = atoms.copy()
    # Labels from an earlier calculation do not describe the new constraints.
    frame.arrays.pop(MFORCE_KEY, None)
    frame.set_array("spin_active", active)
    return frame


def prepare_spin_for_dft(atoms: Atoms) -> bool:
    """Expose canonical vector spin through ASE's DFT input convention."""

    is_spin = validate_spin_structure(atoms, require_mforce=False)
    if is_spin:
        # A recalculation must not pass validation with a stale reference label.
        atoms.arrays.pop(MFORCE_KEY, None)
        atoms.arrays.pop("mforces", None)
        atoms.set_initial_magnetic_moments(np.asarray(atoms.arrays[SPIN_KEY]).copy())
    return is_spin


def spin_constraint_mask(atoms: Atoms) -> np.ndarray:
    """Use explicit site constraints, or constrain nonzero input moments.

    No magnitude threshold is applied. A zero target that must be constrained
    needs an explicit spin_active=1; an unconstrained induced moment needs 0.
    """
    spin = _vector_array(atoms, SPIN_KEY)
    if spin is None:
        raise SpinDataError("spin constraints require spin:R:3 input")
    active = np.asarray(atoms.arrays.get("spin_active", np.any(spin != 0, axis=1)))
    if active.shape != (len(atoms),) or not np.isin(active, [0, 1]).all():
        raise SpinDataError("spin_active must contain one binary value per atom")
    if not active.any():
        raise SpinDataError(
            "No active spin constraints: set spin_active=1 on sites that must "
            "be constrained to zero, or omit spin for unconstrained DFT"
        )
    return active.astype(bool)


def collect_mforce_from_results(atoms: Atoms, results: dict) -> None:
    """Copy a calculator magnetic-force result into canonical extxyz storage."""

    for key in (MFORCE_KEY, *_MFORCE_ALIASES):
        if key in results:
            atoms.set_array(MFORCE_KEY, np.asarray(results[key], dtype=np.float64))
            return


def validate_spin_dataset(
    frames: Iterable[Atoms], *, require_mforce: bool
) -> tuple[int, int]:
    total = 0
    spin_frames = 0
    mode: bool | None = None
    for index, atoms in enumerate(frames):
        total += 1
        try:
            is_spin = validate_spin_structure(atoms, require_mforce=require_mforce)
        except SpinDataError as error:
            raise SpinDataError(f"frame {index}: {error}") from error
        if mode is None:
            mode = is_spin
        elif mode != is_spin:
            raise SpinDataError("ordinary and spin frames cannot be mixed in one dataset")
        spin_frames += int(is_spin)
    return total, spin_frames


def migrate_spin_dataset(
    source: str | Path,
    output: str | Path,
    *,
    force: bool = False,
) -> dict:
    """Atomically rewrite legacy spin aliases to the canonical disk contract."""

    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if not source_path.is_file():
        raise SpinDataError(f"spin migration input does not exist: {source_path}")
    if output_path.exists() and not force:
        raise SpinDataError(
            f"spin migration output exists: {output_path}; use --force to replace it"
        )
    try:
        frames = read_structures(source_path)
    except StructureReadError as error:
        raise SpinDataError(str(error)) from error
    migrated_fields = 0
    for index, frame in enumerate(frames):
        before = set(frame.arrays)
        try:
            canonicalize_spin_arrays(frame)
        except SpinDataError as error:
            raise SpinDataError(f"frame {index}: {error}") from error
        after = set(frame.arrays)
        migrated_fields += len(before - after)
    total, spin_frames = validate_spin_dataset(frames, require_mforce=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        write_extxyz(temporary, frames)
        restored = read_atoms(temporary, index=":", format="extxyz")
        restored_frames = restored if isinstance(restored, list) else [restored]
        restored_total, restored_spin = validate_spin_dataset(
            restored_frames,
            require_mforce=False,
        )
        if (restored_total, restored_spin) != (total, spin_frames):
            raise SpinDataError(
                "spin migration roundtrip changed frame or spin-frame counts"
            )
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "protocol": "neptrain.spin-migration.v1",
        "input": str(source_path),
        "input_sha256": file_sha256(source_path),
        "output": str(output_path),
        "output_sha256": file_sha256(output_path),
        "frames": total,
        "spin_frames": spin_frames,
        "legacy_fields_removed": migrated_fields,
    }


@dataclass(frozen=True)
class LammpsSpin:
    direction: np.ndarray
    magnitude: np.ndarray


def spin_to_lammps(spin: np.ndarray) -> LammpsSpin:
    vector = np.asarray(spin, dtype=np.float64)
    if vector.ndim != 2 or vector.shape[1] != 3:
        raise SpinDataError("spin must have shape (natoms, 3)")
    if not np.isfinite(vector).all():
        raise SpinDataError("spin contains non-finite values")
    magnitude = np.hypot.reduce(vector, axis=1)
    if not np.isfinite(magnitude).all():
        raise SpinDataError("spin magnitude contains non-finite values")
    # LAMMPS normalizes the direction when reading atom_style spin, even for
    # nonmagnetic sites. Give zero moments a unit direction but keep their
    # magnitude exactly zero; no physical magnetic moment is introduced.
    direction = np.zeros_like(vector)
    direction[:, 2] = 1.0
    np.divide(
        vector,
        magnitude[:, None],
        out=direction,
        where=magnitude[:, None] > 0.0,
    )
    return LammpsSpin(direction=direction, magnitude=magnitude)


def spin_from_lammps(direction: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    direction_array = np.asarray(direction, dtype=np.float64)
    magnitude_array = np.asarray(magnitude, dtype=np.float64)
    if direction_array.ndim != 2 or direction_array.shape[1] != 3:
        raise SpinDataError("LAMMPS spin direction must have shape (natoms, 3)")
    if magnitude_array.shape != (len(direction_array),):
        raise SpinDataError("LAMMPS spin magnitude must have shape (natoms,)")
    return direction_array * magnitude_array[:, None]
