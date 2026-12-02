"""VASP labeling entry point."""

from __future__ import annotations

import os
from pathlib import Path

from ase import Atoms
track = lambda seq, description=None: seq

from NepTrain.backends.labeling import DEFAULT_INPUTS
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.spin import apply_constraint_elements, write_spin_extxyz
from .native import NativeVaspRequest, run_native_vasp
from .io import default_vasp_command


def calculate_vasp(atoms: Atoms, args, *, case_index: int = 1):
    atoms = apply_constraint_elements(atoms, getattr(args, "constrained_elements", None))
    if not getattr(args, "resource_dir", None):
        raise FileNotFoundError(
            "VASP labeling requires labeling.resource_path or --resources"
        )
    resource_dir = Path(args.resource_dir).expanduser().resolve()
    raw_manifest = getattr(args, "resource_manifest", None)
    if not raw_manifest:
        raise FileNotFoundError(
            "VASP labeling requires a content-addressed POTCAR manifest"
        )
    resource_manifest = Path(raw_manifest).expanduser().resolve()
    input_file = (
        Path(args.incar)
        if args.incar is not None
        else DEFAULT_INPUTS["vasp"]
    )
    command = os.environ.get("NEPTRAIN_VASP_COMMAND")
    if command is None:
        command = default_vasp_command(input_file, n_cpu=args.n_cpu)
    result = run_native_vasp(
        atoms,
        NativeVaspRequest(
            work_dir=Path(args.directory).resolve(),
            resource_dir=resource_dir,
            resource_manifest=resource_manifest,
            command=command,
            input_file=input_file.resolve(),
            use_gamma=bool(args.use_gamma),
            hubbard=getattr(args, "hubbard", None),
            kpoint_mode=str(getattr(args, "kpoint_mode", "auto")),
            kspacing=args.kspacing,
            ka=tuple(int(value) for value in args.ka),
            flat_single_case=bool(
                getattr(args, "flat_single_case", False)
            ),
        ),
        case_index=case_index,
    )
    return result


def run_vasp(args):
    raw_resource = getattr(args, "resource_dir", None)
    if not raw_resource:
        raise FileNotFoundError(
            "VASP labeling requires labeling.resource_path or --resources"
        )
    resource = Path(raw_resource).expanduser()
    if not resource.is_dir():
        raise FileNotFoundError(
            f"VASP pseudopotential root does not exist: {resource}"
        )
    manifest = getattr(args, "resource_manifest", None)
    if not manifest or not Path(manifest).expanduser().is_file():
        raise FileNotFoundError(
            "VASP POTCAR manifest does not exist: "
            f"{manifest or '<not configured>'}"
        )
    result = [
        calculate_vasp(atoms, args, case_index=index)
        for index, atoms in enumerate(
            track(
                read_structures(args.model_path),
                description="VASP calculation progress",
            ),
            start=1,
        )
    ]
    output = Path(args.out_file_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(result) and isinstance(result[0], list):
        result = [atoms for group in result for atoms in group]
    if not result:
        raise RuntimeError("VASP produced no labeled structures")
    write_spin_extxyz(output, result, append=args.append)
    print("VASP calculation task completed!")
    return result


__all__ = ["calculate_vasp", "run_vasp"]
