"""Versioned scientific-data identity and label validation.

This module is the authority for deciding whether two input structures are the
same and whether labels are safe to publish. Execution metadata must not invent
weaker, backend-specific versions of these checks.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from ase import Atoms

from NepTrain.runtime.content_addressing import canonical_sha256, file_sha256
from NepTrain.backends.labeling import DEFAULT_INPUTS
from .spin import MFORCE_KEY, SPIN_KEY, SpinDataError, validate_spin_structure


STRUCTURE_ID_VERSION = "neptrain.structure-id.v3"
GEOMETRY_ID_VERSION = "neptrain.geometry-id.v2"
INPUT_STRUCTURE_ID_KEY = "neptrain_input_structure_id"
# Labels are compared with a tolerance far below the accuracy of the labels
# themselves: merging frames that were written at different extxyz precisions
# can shift the last persisted digit without changing the reference state.
LABEL_MATCH_ATOL = 1e-6


class ScientificDataError(ValueError):
    """Raised when scientific input or output violates the data contract."""


def optional_dataset_issue(path: Path | None, *, role: str) -> str | None:
    """Explain why an optional dataset should be skipped, without reading all frames."""
    if path is None:
        reason = "no path configured"
    else:
        try:
            with path.open("rb") as handle:
                while chunk := handle.read(8192):
                    if chunk.strip():
                        return None
            reason = "file is empty"
        except OSError as error:
            reason = f"file is unavailable ({error})"
    location = f"; path: {path}" if path is not None else ""
    return f"{role} skipped: {reason}{location}. The workflow can continue."


def _canonical_float64(value: object) -> bytes:
    array = np.asarray(value, dtype="<f8").copy()
    array[array == 0.0] = 0.0  # Normalize -0.0 -> +0.0 for deterministic hashing.
    return array.tobytes(order="C")


def _canonical_extxyz_array(value: object) -> bytes:
    """Encode atom properties at ASE extxyz's exact single-pass 8-decimal precision."""

    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ScientificDataError(
            "structure identity requires finite atom properties"
        )
    header = np.asarray(array.shape, dtype="<i8").tobytes(order="C")
    # Keep the historical newline-separated, eight-decimal byte representation.
    values = tuple(array.ravel(order="C").tolist())
    payload = (b"%.8f\n" * len(values)) % values
    return header + payload[:-1].replace(b"-0.00000000", b"0.00000000")


def structure_id(atoms: Atoms) -> str:
    """Return a persistence-stable identity for a model input structure.

    Labels and incidental ``Atoms.info`` metadata are intentionally excluded.
    Boundary conditions are part of the physical structure and therefore part
    of the identity. Atom properties use ASE extxyz's eight-decimal persisted
    precision so a NepTrain write/read round trip does not change ownership.
    """

    digest = hashlib.sha256()
    digest.update(STRUCTURE_ID_VERSION.encode("ascii"))
    digest.update(np.asarray(atoms.numbers, dtype="<i8").tobytes(order="C"))
    digest.update(_canonical_float64(atoms.cell))
    digest.update(_canonical_extxyz_array(atoms.positions))
    digest.update(np.asarray(atoms.pbc, dtype=np.uint8).tobytes(order="C"))
    if "spin" in atoms.arrays:
        digest.update(b"spin")
        digest.update(_canonical_extxyz_array(atoms.arrays["spin"]))
        active = atoms.arrays.get("spin_active")
        persisted_spin = np.round(np.asarray(atoms.arrays["spin"]), decimals=8)
        default_active = np.any(persisted_spin != 0, axis=1)
        if active is not None and not np.array_equal(active, default_active):
            digest.update(b"spin-active")
            digest.update(_canonical_extxyz_array(active))
    else:
        digest.update(b"ordinary")
        initial_magmoms = atoms.arrays.get("initial_magmoms")
        if initial_magmoms is not None and np.any(
            np.asarray(initial_magmoms, dtype=np.float64) != 0.0
        ):
            digest.update(b"collinear-initial-magmoms")
            digest.update(_canonical_extxyz_array(initial_magmoms))
    return digest.hexdigest()


def dft_protocol_id(options, base_dir):
    """Return the historical project fingerprint used by existing selections."""
    return dft_protocol_ids(options, base_dir)[0]


def dft_protocol_ids(options, base_dir):
    """Return the persisted workflow identity and the equivalent adapter identity.

    Existing workflows bind receipts to the exact project settings. Independent
    label requests only see resolved defaults and the expanded k-point triplet.
    Both bind explicit input and manifest contents. The adapter fingerprint
    also binds the packaged template when the project omits an input path.

    Parameters
    ----------
    options : mapping
        Backend, k-point settings, constraints and input/manifest paths.
    base_dir : path-like
        Directory against which project input paths are resolved.

    Returns
    -------
    tuple of str
        Project and resolved adapter SHA-256 digests, respectively.
    """
    identity = {
        k: options.get(k)
        for k in (
            "backend",
            "kpoint_mode",
            "kpoints",
            "ka",
            "kspacing",
            "gamma_centered",
            "hubbard",
            "constrained_elements",
        )
    }
    for key in ("input_path", "resource_manifest_path", "potcar_manifest_path"):
        if value := options.get(key):
            path = Path(base_dir) / value
            identity[key] = file_sha256(path)
    project_id = canonical_sha256(identity)
    if "input_path" not in identity and options.get("backend") in DEFAULT_INPUTS:
        identity["input_path"] = file_sha256(DEFAULT_INPUTS[options["backend"]])
    mode = options.get("kpoint_mode", "auto")
    canonical_mode = "kpoints" if mode == "explicit" else mode
    grid = options.get("ka")
    if grid is None and canonical_mode == "kpoints":
        grid = options.get("kpoints")
    if grid is None:
        grid = (1, 1, 1)
    if isinstance(grid, (int, float, str)):
        grid = [grid]
    grid = [int(value) for value in grid]
    if len(grid) == 1:
        grid *= 3
    spacing = options.get("kspacing")
    raw_constrained = options.get("constrained_elements")
    norm_constrained = sorted(str(x) for x in raw_constrained) if raw_constrained else None
    raw_hubbard = options.get("hubbard")
    norm_hubbard = dict(raw_hubbard) if raw_hubbard else None
    identity.update(
        kpoint_mode=canonical_mode,
        kpoints=None,
        ka=grid,
        kspacing=float(spacing) if spacing is not None else None,
        gamma_centered=bool(options.get("gamma_centered", False)),
        constrained_elements=norm_constrained,
        hubbard=norm_hubbard,
    )
    return project_id, canonical_sha256(identity)


def compatible_dft_reference(frame, backend, protocol, *, receipt=None):
    """Check a frame against an expected protocol or equivalent fingerprints.

    A receipt bound to the same label bytes may supply missing provenance.
    Missing fingerprints alone do not establish compatibility.
    """
    info = frame.info
    receipt = receipt or {}
    receipt_protocol = receipt.get("dft_protocol_sha256")
    label_protocol = info.get("neptrain_dft_protocol_sha256", receipt_protocol)
    protocols = (protocol,) if isinstance(protocol, str) else (protocol or ())
    if (
        info.get("neptrain_label_origin", receipt.get("origin")) != "dft"
        or info.get("neptrain_label_backend", receipt.get("backend")) != backend
        or not label_protocol or label_protocol not in protocols
        or (receipt_protocol is not None and receipt_protocol != label_protocol)
    ):
        return False
    if "deltaspin_max_error" in info and "deltaspin_tolerance" in info:
        error, tolerance = (
            float(info["deltaspin_max_error"]),
            float(info["deltaspin_tolerance"]),
        )
        return bool(np.isfinite(tolerance) and 0 <= error <= tolerance)
    return True


def _signed_zero_id(frame: Atoms) -> str | None:
    arrays = [np.asarray(frame.positions), np.asarray(frame.cell)]
    arrays.extend(frame.arrays[k] for k in ("spin", "initial_magmoms") if k in frame.arrays)
    if any(np.any(np.signbit(a) & (np.abs(a) <= 0.5e-8)) for a in arrays):
        from NepTrain.core.scientific_data import structure_id as historical_id
        return historical_id(frame)
    return None


def matching_structure_id(frame: Atoms, known: set[str]) -> str:
    current = structure_id(frame)
    if known and current not in known:
        legacy = _signed_zero_id(frame)
        if legacy in known:
            return legacy
    return current


def known_labeled_structure_ids(frames: Iterable[Atoms]) -> set[str]:
    """Recognize both a label's final state and its persisted DFT input.

    Final spin can differ from a constrained target within tolerance and can
    include unconstrained induced moments. Neither makes that input new.
    Legacy training frames without input provenance retain final-state matching.
    """
    known: set[str] = set()
    for frame in frames:
        known.add(structure_id(frame))
        legacy = _signed_zero_id(frame)
        if legacy:
            known.add(legacy)
        if INPUT_STRUCTURE_ID_KEY in frame.info:
            known.update(labeled_input_structure_ids([frame]))
    return known


def geometry_id(atoms: Atoms) -> str:
    """Identify atom order and geometry while excluding electronic state."""

    digest = hashlib.sha256()
    digest.update(GEOMETRY_ID_VERSION.encode("ascii"))
    digest.update(np.asarray(atoms.numbers, dtype="<i8").tobytes(order="C"))
    digest.update(_canonical_float64(atoms.cell))
    digest.update(_canonical_extxyz_array(atoms.positions))
    digest.update(np.asarray(atoms.pbc, dtype=np.uint8).tobytes(order="C"))
    return digest.hexdigest()


def bind_labeled_frames_to_inputs(
    inputs: Iterable[Atoms],
    outputs: Iterable[Atoms],
) -> list[str]:
    """Bind output labels to exact input states without equating final spin."""

    input_frames = list(inputs)
    output_frames = list(outputs)
    if len(input_frames) != len(output_frames):
        raise ScientificDataError(
            f"labeling returned {len(output_frames)} frames for "
            f"{len(input_frames)} inputs"
        )
    identifiers = []
    for index, (source, result) in enumerate(zip(input_frames, output_frames)):
        if geometry_id(source) != geometry_id(result):
            raise ScientificDataError(
                f"frame {index}: labeling changed atom order, geometry, "
                "cell, or PBC"
            )
        identifier = structure_id(source)
        # DFT readers may return fresh Atoms objects without sampling provenance.
        for key in ("route_id", "route_fingerprint", "scenario_id", "attempt_id", "scenario_attempt_id",
                    "temperature", "pressure", "pressure_gpa", "md_window", "md_step", "lammps_step",
                    "sampling_model_sha256", "scenario_structure_id", "phase", "magnetic_branch",
                    "loading_branch", "frame_step"):
            if key in source.info:
                result.info[key] = source.info[key]
        result.info[INPUT_STRUCTURE_ID_KEY] = identifier
        identifiers.append(identifier)
    return identifiers


def labeled_input_structure_ids(frames: Iterable[Atoms]) -> list[str]:
    """Read and validate the persisted input-state ownership of labels."""

    identifiers = []
    for index, frame in enumerate(frames):
        value = frame.info.get(INPUT_STRUCTURE_ID_KEY)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ScientificDataError(
                f"frame {index}: labeled result is missing a valid "
                f"{INPUT_STRUCTURE_ID_KEY}"
            )
        identifiers.append(value)
    return identifiers


def reference_energy(atoms: Atoms) -> float:
    """Read one energy label from ASE or the extxyz info convention."""

    values = []
    if atoms.calc is not None and "energy" in atoms.calc.results:
        values.append(float(atoms.calc.results["energy"]))
    if "energy" in atoms.info:
        values.append(float(atoms.info["energy"]))
    if not values:
        raise ScientificDataError("energy is missing")
    if any(value != values[0] for value in values[1:]):
        raise ScientificDataError("conflicting energy labels are present")
    return values[0]


def reference_forces(atoms: Atoms) -> np.ndarray:
    """Read force labels without rewriting GPUMD's ``force:R:3`` schema."""

    values = []
    if atoms.calc is not None and "forces" in atoms.calc.results:
        values.append(("calculator forces", np.asarray(atoms.calc.results["forces"])))
    for key in ("force", "forces"):
        if key in atoms.arrays:
            values.append((key, np.asarray(atoms.arrays[key])))
    if not values:
        raise ScientificDataError("forces are missing")
    reference = np.asarray(values[0][1], dtype=np.float64)
    for name, value in values[1:]:
        candidate = np.asarray(value, dtype=np.float64)
        if reference.shape != candidate.shape or not np.array_equal(
            reference,
            candidate,
        ):
            raise ScientificDataError(
                f"conflicting force labels are present ({values[0][0]} and {name})"
            )
    return reference


def validate_labeled_frame(
    atoms: Atoms,
    *,
    index: int | None = None,
    require_virial: bool = False,
) -> None:
    """Validate labels required by training and deterministic merging."""

    prefix = f"frame {index}: " if index is not None else ""
    try:
        energy = reference_energy(atoms)
        forces = reference_forces(atoms)
    except ScientificDataError as error:
        raise ScientificDataError(f"{prefix}{error}") from error
    except (TypeError, ValueError) as error:
        raise ScientificDataError(f"{prefix}energy or forces are missing") from error
    if not np.isfinite(energy):
        raise ScientificDataError(f"{prefix}energy is not finite")
    if forces.shape != (len(atoms), 3):
        raise ScientificDataError(
            f"{prefix}forces must have shape (natoms, 3), got {forces.shape}"
        )
    if not np.isfinite(forces).all():
        raise ScientificDataError(f"{prefix}forces contain non-finite values")

    raw_virial = atoms.info.get("virial")
    if raw_virial is None:
        if require_virial:
            raise ScientificDataError(f"{prefix}virial is missing")
    else:
        virial = np.asarray(raw_virial, dtype=np.float64)
        if virial.shape != (3, 3):
            raise ScientificDataError(
                f"{prefix}virial must have shape (3, 3), got {virial.shape}"
            )
        if not np.isfinite(virial).all():
            raise ScientificDataError(f"{prefix}virial contains non-finite values")

    try:
        validate_spin_structure(atoms, require_mforce=True)
    except SpinDataError as error:
        raise ScientificDataError(f"{prefix}{error}") from error


def validate_labeled_frames(
    frames: Iterable[Atoms],
    *,
    require_virial: bool = False,
) -> list[str]:
    """Validate frames and return their structure identities in order."""

    identifiers: list[str] = []
    for index, atoms in enumerate(frames):
        validate_labeled_frame(atoms, index=index, require_virial=require_virial)
        identifiers.append(structure_id(atoms))
    if not identifiers:
        raise ScientificDataError("labeled result contains no frames")
    return identifiers


def _labeled_state_matches(left: Atoms, right: Atoms) -> bool:
    """Return whether two frames of one structure carry the same labels."""

    if abs(reference_energy(left) - reference_energy(right)) > LABEL_MATCH_ATOL:
        return False
    deltas = [
        np.max(np.abs(reference_forces(left) - reference_forces(right))),
    ]
    left_virial = left.info.get("virial")
    right_virial = right.info.get("virial")
    if (left_virial is None) != (right_virial is None):
        return False
    if left_virial is not None:
        deltas.append(
            np.max(
                np.abs(
                    np.asarray(left_virial, dtype=np.float64)
                    - np.asarray(right_virial, dtype=np.float64)
                )
            )
        )
    for key in (SPIN_KEY, MFORCE_KEY):
        first = left.arrays.get(key)
        second = right.arrays.get(key)
        if (first is None) != (second is None):
            return False
        if first is not None:
            deltas.append(
                np.max(
                    np.abs(
                        np.asarray(first, dtype=np.float64)
                        - np.asarray(second, dtype=np.float64)
                    )
                )
            )
    return all(float(delta) <= LABEL_MATCH_ATOL for delta in deltas)


def validate_consistent_labeled_frames(
    frames: Iterable[Atoms],
    *,
    require_virial: bool = False,
) -> None:
    """Verify no physical structure carries contradictory labels while allowing consistent duplicates."""
    seen: dict[str, Atoms] = {}
    for index, atoms in enumerate(frames):
        validate_labeled_frame(atoms, index=index, require_virial=require_virial)
        identifier = structure_id(atoms)
        previous = seen.get(identifier)
        if previous is None:
            seen[identifier] = atoms
        elif not _labeled_state_matches(previous, atoms):
            raise ScientificDataError(
                f"frame {index}: the same physical structure carries two "
                "conflicting label sets"
            )


def deduplicate_labeled_frames(frames: Iterable[Atoms]) -> tuple[list[Atoms], int]:
    """Drop repeated copies of one labeled state; refuse label conflicts.

    Atom properties are persisted at extxyz's eight-decimal precision, so a
    round-tripped copy of a frame is not byte-identical to its source while
    still being the same model input with the same reference state.  Keeping
    one copy of such a pair is lossless; keeping only one of two *conflicting*
    label sets would not be, so that case raises ``ScientificDataError``.
    """

    kept: list[Atoms] = []
    seen: dict[str, Atoms] = {}
    duplicates = 0
    for index, atoms in enumerate(frames):
        identifier = structure_id(atoms)
        previous = seen.get(identifier)
        if previous is None:
            seen[identifier] = atoms
            kept.append(atoms)
        elif _labeled_state_matches(previous, atoms):
            duplicates += 1
        else:
            raise ScientificDataError(
                f"frame {index}: the same physical structure carries two "
                "different label sets"
            )
    if not kept:
        raise ScientificDataError("labeled result contains no frames")
    return kept, duplicates


__all__ = [
    "GEOMETRY_ID_VERSION",
    "INPUT_STRUCTURE_ID_KEY",
    "LABEL_MATCH_ATOL",
    "STRUCTURE_ID_VERSION",
    "ScientificDataError",
    "bind_labeled_frames_to_inputs",
    "deduplicate_labeled_frames",
    "geometry_id",
    "known_labeled_structure_ids",
    "labeled_input_structure_ids",
    "reference_energy",
    "reference_forces",
    "structure_id",
    "validate_labeled_frame",
    "validate_labeled_frames",
]
