"""VASP ordinary and DeltaSpin single-point labeling."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import ase
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.calculators.vasp import Vasp

from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.backends.labeling.attempts import new_attempt_directory
from .io import VaspInput, is_noncollinear, prepare_vector_moments, read_vasp_input
from . import deltaspin
from NepTrain.scientific.spin import validate_spin_structure as validate_canonical_spin
from .resources import validate_vasp_resources


class NativeVaspError(RuntimeError):
    """Raised when VASP cannot produce a valid single-point label."""


@dataclass(frozen=True)
class NativeVaspRequest:
    work_dir: Path
    resource_dir: Path
    resource_manifest: Path
    command: str
    input_file: Path
    use_gamma: bool
    kpoint_mode: str
    kspacing: float | None
    ka: tuple[int, int, int]
    flat_single_case: bool = False
    hubbard: dict | None = None


def run_native_vasp(
    atoms: Atoms, request: NativeVaspRequest, *, case_index: int
) -> Atoms:
    """Run one fresh VASP single-point attempt and return a portable frame."""

    electronic_mode = None
    case_dir = new_attempt_directory(
        request.work_dir,
        case_index,
        atoms.get_chemical_formula(),
        flat_single_case=request.flat_single_case,
    )
    resource_provenance = None
    magnetic_result = None
    calculator = None
    try:
        resource_provenance = validate_vasp_resources(
            request.resource_dir,
            request.resource_manifest,
            atoms,
        )
        calculator = VaspInput(pp_path=request.resource_dir)
        read_vasp_input(calculator, request.input_file)
        from .hubbard import configure_hubbard
        hubbard = configure_hubbard(calculator, request.hubbard, atoms.get_chemical_symbols())
        electronic_mode = _validate_single_point_input(calculator)
        validate_vasp_structure(atoms, electronic_mode=electronic_mode)
        settings = {
            "directory": str(case_dir),
            "command": request.command,
            "pp": "",
            "setups": {
                "base": "minimal",
                **resource_provenance["ase_setups"],
            },
        }
        template_kspacing = calculator.float_params.get("kspacing")
        active_kspacing = (
            request.kspacing
            if request.kspacing is not None
            else template_kspacing
        )
        if request.kpoint_mode in {"kpoints", "explicit"}:
            active_kspacing = None
        elif request.kpoint_mode == "kspacing" and active_kspacing is None:
            raise NativeVaspError(
                "VASP kpoint_mode=kspacing requires KSPACING in the request or INCAR"
            )
        if request.kpoint_mode == "auto" and template_kspacing is not None:
            # read_incar() already loaded KSPACING and KGAMMA.  Do not rewrite
            # either value: in auto mode the user input remains authoritative.
            pass
        elif active_kspacing is not None:
            settings.update(kspacing=active_kspacing, kgamma=request.use_gamma)
        else:
            recip_lengths = np.linalg.norm(atoms.cell.reciprocal(), axis=1)
            if not np.all(np.isfinite(recip_lengths)) or np.any(recip_lengths <= 0.0):
                raise ValueError("k-point mesh requires a non-degenerate simulation cell")
            settings.update(
                kpts=(
                    max(1, int(np.ceil(request.ka[0] * recip_lengths[0]))),
                    max(1, int(np.ceil(request.ka[1] * recip_lengths[1]))),
                    max(1, int(np.ceil(request.ka[2] * recip_lengths[2]))),
                ),
                gamma=request.use_gamma,
                kspacing=None,
            )
        calculator.set(**settings)
        input_atoms = atoms
        resort = np.arange(len(atoms))
        if electronic_mode == "deltaspin":
            input_atoms, resort = deltaspin.prepare_input(calculator, atoms)
        elif electronic_mode == "noncollinear":
            initial = calculator.list_float_params.get("magmom")
            if initial is not None:
                values = np.asarray(initial, dtype=float)
                if values.shape != (3 * len(atoms),):
                    raise NativeVaspError("noncollinear MAGMOM requires three finite values per atom")
                initial = values.reshape(-1, 3)
            else:
                initial = atoms.arrays.get("initial_magmoms")
            if initial is not None:
                input_atoms, resort = prepare_vector_moments(calculator, atoms, initial)
            else:
                calculator.set(ispin=1)
        calculator.input_binding = dict(
            hubbard=hubbard, order=np.argsort(resort).tolist(),
            potcar_sha256=resource_provenance["combined_sha256"],
            deltaspin=electronic_mode == "deltaspin",
            active_mask=(deltaspin.numbers(deltaspin.custom_parameters(calculator)["deltaspin_atoms"]).tolist()
                         if electronic_mode == "deltaspin" else None),
        )
        calculator.calculate(input_atoms, ("energy", "forces", "stress"))
        if not calculator.converged:
            raise NativeVaspError(f"VASP electronic SCF did not converge in {case_dir}")
        if electronic_mode == "deltaspin":
            params = deltaspin.custom_parameters(calculator)
            magnetic_result = deltaspin.read_result(
                case_dir / "OUTCAR", input_atoms.get_chemical_symbols(),
                np.asarray(input_atoms.arrays["spin"]),
                active=deltaspin.numbers(params["deltaspin_atoms"]).astype(bool),
            )
            if magnetic_result.moment_def != int(params.get("deltaspin_moment_def", "0")):
                raise deltaspin.DeltaSpinError("DeltaSpin moment definition differs between input and output")
            if "deltaspin_tol" in params and not np.isclose(
                magnetic_result.tolerance, deltaspin.numbers(params["deltaspin_tol"])[0],
                rtol=1e-4, atol=0,
            ):
                raise deltaspin.DeltaSpinError("DeltaSpin tolerance differs between input and output")
        energy_sigma0, forces, virial = _validated_results(
            calculator.results, len(atoms), atoms.get_volume(),
            virial=magnetic_result.virial if magnetic_result is not None else None,
        )
        energy = magnetic_result.free_energy if magnetic_result is not None else None
        if energy is None:
            outcar_path = case_dir / "OUTCAR"
            if outcar_path.is_file():
                energy = deltaspin._read_free_energy(
                    outcar_path.read_text(encoding="utf-8", errors="ignore")
                )
        if energy is None:
            if calculator.results.get("free_energy") is None:
                raise NativeVaspError("VASP result is missing free_energy")
            energy = float(calculator.results["free_energy"])
        if not np.isfinite(energy):
            raise NativeVaspError("VASP free_energy is non-finite")
        forces = forces[resort]
    except Exception as error:
        _write_manifest(
            case_dir,
            command=request.command,
            status="failed",
            error=str(error),
            electronic_mode=electronic_mode,
            resources=resource_provenance,
            input_binding=getattr(calculator, "input_audit", None),
        )
        if isinstance(error, deltaspin.DeltaSpinError):
            raise NativeVaspError(str(error)) from error
        raise

    frame = atoms.copy()
    frame.info["virial"] = virial
    frame.info["dft_electronic_mode"] = electronic_mode
    frame.info["energy_sigma0"] = energy_sigma0
    if magnetic_result is not None:
        frame.set_array("spin", magnetic_result.projected[resort])
        frame.set_array("mforce", magnetic_result.mforce[resort])
        frame.set_array(
            "spin_active", deltaspin.numbers(params["deltaspin_atoms"]).astype(int)[resort]
        )
        for key in ("initial_magmoms", "spin_projected"):
            frame.arrays.pop(key, None)
        for key in ("spin_model", "inactive_spin_semantics", "inactive_mforce_semantics",
                    "induced_moment_print_precision_muB"):
            frame.info.pop(key, None)
        frame.info["deltaspin_moment_def"] = magnetic_result.moment_def
        frame.info["deltaspin_max_error"] = magnetic_result.max_error
        frame.info["deltaspin_tolerance"] = magnetic_result.tolerance
    frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
    frame.info.setdefault("Config_type", "NepTrain scf ")
    frame.info["Weight"] = 1.0
    _write_manifest(
        case_dir,
        command=request.command,
        status="completed",
        energy=energy,
        atom_count=len(frame),
        electronic_mode=electronic_mode,
        resources=resource_provenance,
        magnetic_result=magnetic_result,
        input_binding=getattr(calculator, "input_audit", None),
    )
    return frame


def _validate_single_point_input(calculator: VaspInput) -> str:
    ibrion = calculator.int_params.get("ibrion")
    nsw = calculator.int_params.get("nsw")
    ispin = calculator.int_params.get("ispin")
    if ibrion not in {None, -1} or nsw not in {None, 0}:
        raise NativeVaspError(
            "VASP labeling requires a fixed-geometry single point: IBRION=-1 and NSW=0"
        )
    if ispin not in {None, 1, 2}:
        raise NativeVaspError(
            "VASP labeling supports non-spin-polarized ISPIN=1 or collinear "
            "ISPIN=2 ordinary energy/force labels"
        )
    try:
        if deltaspin.enabled(calculator):
            deltaspin.validate_input(calculator)
            return "deltaspin"
    except ValueError as error:
        raise NativeVaspError(str(error)) from error
    if is_noncollinear(calculator):
        return "noncollinear"
    magmom = calculator.list_float_params.get("magmom")
    if (
        ispin != 2
        and magmom is not None
        and any(abs(float(value)) > 0.0 for value in magmom)
    ):
        raise NativeVaspError(
            "nonzero MAGMOM requires collinear ISPIN=2"
        )
    return "collinear_spin_polarized" if ispin == 2 else "non_spin_polarized"


def validate_vasp_input_file(input_file: str | Path, *, hubbard=None, symbols=None) -> str:
    """Validate the VASP physics contract without launching VASP."""

    calculator = Vasp()
    try:
        read_vasp_input(calculator, Path(input_file).expanduser().resolve())
        from .hubbard import configure_hubbard
        configure_hubbard(calculator, hubbard, symbols)
    except Exception as error:
        raise NativeVaspError(f"cannot parse VASP INCAR {input_file}: {error}") from error
    return _validate_single_point_input(calculator)


def validate_vasp_structure(
    atoms: Atoms,
    *,
    electronic_mode: str | None = None,
) -> None:
    """Reject magnetic structure inputs that VASP cannot label faithfully."""

    if electronic_mode == "deltaspin":
        try:
            if not validate_canonical_spin(atoms, require_mforce=False):
                raise NativeVaspError("VASP DeltaSpin requires canonical spin:R:3 input targets")
        except ValueError as error:
            raise NativeVaspError(str(error)) from error
        return
    if "spin" in atoms.arrays:
        raise NativeVaspError(
            "VASP spin/mforce labeling requires LDELTASPIN=.TRUE. "
            "and LNONCOLLINEAR=.TRUE. in INCAR"
        )
    initial = atoms.arrays.get("initial_magmoms")
    if initial is None:
        return
    values = np.asarray(initial, dtype=float)
    if electronic_mode == "noncollinear":
        if values.shape != (len(atoms), 3) or not np.isfinite(values).all():
            raise NativeVaspError("noncollinear initial magnetic moments require three finite values per atom")
        return
    if values.ndim != 1 and np.any(np.abs(values) > 0.0):
        raise NativeVaspError(
            "VASP labeling forbids noncollinear initial magnetic moments"
        )
    if (
        np.any(np.abs(values) > 0.0)
        and electronic_mode not in {None, "collinear_spin_polarized"}
    ):
        raise NativeVaspError(
            "nonzero initial magnetic moments require collinear ISPIN=2"
        )


def _validated_results(
    results: dict, expected_atoms: int, volume: float, *, virial: np.ndarray | None
) -> tuple[float, np.ndarray, np.ndarray]:
    required = ("energy", "forces", "stress") if virial is None else ("energy", "forces")
    missing = [key for key in required if key not in results]
    if missing:
        raise NativeVaspError("VASP result is missing: " + ", ".join(missing))
    energy = float(results["energy"])
    forces = np.asarray(results["forces"], dtype=float)
    if forces.shape != (expected_atoms, 3):
        raise NativeVaspError(
            f"VASP force shape must be ({expected_atoms}, 3), got {forces.shape}"
        )
    if virial is None:
        stress = np.asarray(results["stress"], dtype=float)
        if stress.shape not in {(6,), (3, 3)}:
            raise NativeVaspError(f"VASP stress shape must be (6,) or (3, 3), got {stress.shape}")
        virial = _stress_to_virial(stress, volume)
    if not np.isfinite(energy) or not np.all(np.isfinite(forces)) or not np.all(
        np.isfinite(virial)
    ):
        raise NativeVaspError("VASP result contains non-finite values")
    return energy, forces, virial


def _stress_to_virial(stress: np.ndarray, volume: float) -> np.ndarray:
    if stress.shape == (3, 3):
        return -stress * volume
    xx, yy, zz, yz, xz, xy = stress
    return -volume * np.asarray(
        [(xx, xy, xz), (xy, yy, yz), (xz, yz, zz)], dtype=float
    )


def _write_manifest(
    case_dir: Path,
    *,
    command: str,
    status: str,
    error: str | None = None,
    energy: float | None = None,
    atom_count: int | None = None,
    electronic_mode: str | None = None,
    resources: dict | None = None,
    magnetic_result: deltaspin.DeltaSpinResult | None = None,
    input_binding: dict | None = None,
) -> None:
    inputs = {}
    for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR"):
        path = case_dir / name
        if path.is_file():
            inputs[name] = file_sha256(path)
    payload = {
        "backend": "vasp",
        "command": command,
        "status": status,
        "parser": ("ase.calculators.vasp+vasp6_deltaspin"
                   if electronic_mode == "deltaspin" else "ase.calculators.vasp"),
        "ase_version": ase.__version__,
        "input_sha256": inputs,
        "electronic_mode": electronic_mode,
        "spin_force_labels": electronic_mode == "deltaspin",
    }
    if input_binding is not None:
        payload["input_binding"] = input_binding
    outputs = {}
    for name in ("vasprun.xml", "OUTCAR"):
        path = case_dir / name
        if path.is_file():
            outputs[name] = file_sha256(path)
    if outputs:
        payload["output_sha256"] = outputs
    if magnetic_result is not None:
        payload["deltaspin"] = {
            "active_atom_mask": magnetic_result.active.astype(int).tolist(),
            "projected_moments_muB": magnetic_result.projected.tolist(),
            "label_scope": "final moments on all atoms; mforce is the constraint multiplier (zero on unconstrained atoms)",
            "unconstrained_moment_print_precision_muB": magnetic_result.unconstrained_moment_print_precision,
            "moment_def": magnetic_result.moment_def,
            "max_moment_error_uB": magnetic_result.max_error,
            "tolerance_uB": magnetic_result.tolerance,
            "spin_unit": "uB",
            "mforce_unit": "eV/uB",
            "mforce_convention": "spin_lambda for L=E+lambda.(M-M_target)",
        }
    if resources is not None:
        payload["pseudopotentials"] = resources
    if error is not None:
        payload["error"] = error
    if energy is not None:
        payload["result"] = {"energy_eV": energy, "atom_count": atom_count}
    (case_dir / "vasp-result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


__all__: Sequence[str] = (
    "NativeVaspError",
    "NativeVaspRequest",
    "run_native_vasp",
    "validate_vasp_input_file",
    "validate_vasp_structure",
)
