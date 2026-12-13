"""Unit tests for VASP (DeltaSpin, Hubbard, resources) and ABACUS native labeling backends."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read

from NepTrain.backends.labeling.abacus.native import (
    NativeAbacusError,
    _render_case as render_abacus_case,
    validate_abacus_spin_contract,
)
from NepTrain.backends.labeling.vasp import deltaspin
from NepTrain.backends.labeling.vasp.hubbard import configure_hubbard, validate_hubbard
from NepTrain.backends.labeling.vasp.io import VaspInput, read_vasp_input
from NepTrain.backends.labeling.vasp.native import NativeVaspError, NativeVaspRequest, run_native_vasp
from NepTrain.backends.labeling.vasp.resources import VaspResourceError, validate_vasp_resources
from NepTrain.cli.resources import pin_vasp_resources
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.spin import write_spin_extxyz


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
VASP_DS_DIR = FIXTURES_DIR / "vasp_deltaspin"
ABACUS_SPIN_DIR = FIXTURES_DIR / "abacus_spin_fe2"


def test_vasp_deltaspin_parse_full_outcar_fixture():
    """Parse real converged Fe2 DeltaSpin OUTCAR fixture without sign distortion."""
    targets = np.array([[0.35, 0.0, 2.677], [-0.35, 0.0, 2.677]], dtype=float)
    res = deltaspin.read_result(
        VASP_DS_DIR / "OUTCAR.final.txt",
        ["Fe", "Fe"],
        targets,
    )
    assert res.moment_def == 0
    assert res.max_error == pytest.approx(8.0856e-8, rel=1e-4)
    assert res.tolerance == pytest.approx(1e-6)
    assert np.all(res.active)
    assert np.allclose(res.spin[0], [0.3500000809, -0.0000000002, 2.6769999639], atol=1e-9)
    assert np.allclose(res.mforce[0], [0.0072313466, 0.0000003270, 0.0494295373], atol=1e-9)
    assert np.allclose(res.mforce[1], [-0.0072396120, 0.0000004429, 0.0494380481], atol=1e-9)


def test_vasp_atomic_titles_preserve_only_constrained_labels(tmp_path):
    targets = np.array([[0.35, 0.0, 2.677], [-0.35, 0.0, 2.677]])
    fixture = VASP_DS_DIR / "OUTCAR.final.txt"
    original = deltaspin.read_result(fixture, ["Fe", "Fe"], targets)
    text = fixture.read_text().replace(" VASP PROCAR LORBIT=11 Projector Spin Moment (uB)\n", "")
    text = text.replace(" Moments below list constrained atoms; omitted atoms may have induced moments.",
                        " Moments below list all ions in POSCAR order.")
    text = text.replace("   ion elem", " Atomic Spin Moments (uB)\n   ion elem", 1)
    text = text.replace(" Magnetic force (eV/uB)\n", "")
    text = text.replace(" Unconstrained components have lambda = 0.\n",
                        " Unconstrained components have lambda = 0.\n Atomic Magnetic Forces (eV/uB)\n")
    assert "Atomic Spin Moments (uB)" in text and "Atomic Magnetic Forces (eV/uB)" in text
    path = tmp_path / "OUTCAR"
    path.write_text(text)
    result = deltaspin.read_result(path, ["Fe", "Fe"], targets)
    np.testing.assert_array_equal(result.spin, original.spin)
    np.testing.assert_array_equal(result.mforce, original.mforce)

    path.write_text(text.replace("DeltaSpin final constrained observables", "DeltaSpin-style unconstrained observables"))
    with pytest.raises(deltaspin.DeltaSpinError, match="observables block"):
        deltaspin.read_result(path, ["Fe", "Fe"], targets)


@pytest.mark.parametrize(("printed", "free_energy", "expected"), [
    ("-18.6513695053390620", -18.65136951, -18.6513695053390620),
    (None, -12.34567890, -12.34567890),
    ("********", -12.34567890, -12.34567890),
    ("NaN", -12.34567890, -12.34567890),
    (None, None, None),
    (None, float("nan"), None),
])
def test_vasp_deltaspin_energy_label(tmp_path, monkeypatch, printed, free_energy, expected):
    atoms = ase_read(VASP_DS_DIR / "POSCAR", format="vasp")
    atoms.set_array("spin", np.array([[0.35, 0, 2.677], [-0.35, 0, 2.677]]))
    sigma0 = -12.34

    def calculate(calc, atoms, properties):
        outcar = "  free energy    TOTEN  =       -18.65136951 eV\n"
        outcar += (VASP_DS_DIR / "OUTCAR.final.txt").read_text()
        outcar += "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n"
        outcar += "  ---------------------------------------------------\n"
        if printed is not None:
            outcar += f"  free  energy   TOTEN  =         {printed} eV\n"
        outcar += " DeltaSpin high precision TOTEN = -1.80000000000000000E+01 eV\n"
        (Path(calc.directory) / "OUTCAR").write_text(outcar)
        calc.results = dict(energy=sigma0, forces=np.zeros((len(atoms), 3)), stress=np.zeros(6))
        if free_energy is not None:
            calc.results["free_energy"] = free_energy
        calc.converged = True

    monkeypatch.setattr(VaspInput, "calculate", calculate)
    monkeypatch.setattr("NepTrain.backends.labeling.vasp.native.validate_vasp_resources",
                        lambda *_: {"ase_setups": {}, "combined_sha256": "test"})
    request = NativeVaspRequest(
        work_dir=tmp_path, resource_dir=tmp_path, resource_manifest=tmp_path / "resources.json",
        command="vasp_ncl", input_file=VASP_DS_DIR / "INCAR", use_gamma=True,
        kpoint_mode="explicit", kspacing=None, ka=(4, 4, 4),
    )
    if expected is None:
        with pytest.raises(NativeVaspError, match="free_energy"):
            run_native_vasp(atoms, request, case_index=0)
        return
    frame = run_native_vasp(atoms, request, case_index=0)
    output = tmp_path / "labeled.xyz"
    write_spin_extxyz(output, [frame])
    restored = ase_read(output)
    assert restored.get_potential_energy() == expected
    assert restored.info["energy_sigma0"] == sigma0
    manifest = json.loads(next(tmp_path.rglob("vasp-result.json")).read_text())
    assert manifest["result"]["energy_eV"] == expected


@pytest.mark.parametrize(("printed", "free_energy", "expected"), [
    ("-209.88737700581260", -209.88737701, -209.88737700581260),
    (None, -209.88737701, -209.88737701),
    ("********", -209.88737701, -209.88737701),
    (None, None, None),
    (None, float("nan"), None),
])
def test_vasp_non_deltaspin_energy_label(tmp_path, monkeypatch, printed, free_energy, expected):
    """Non-DeltaSpin VASP modes must also store TOTEN (free_energy) as energy and record energy_sigma0."""
    atoms = bulk("Si", "fcc", a=3.87, cubic=True)
    incar = tmp_path / "INCAR"
    incar.write_text(
        "ENCUT = 600\nLNONCOLLINEAR = .TRUE.\nLSORBIT = .TRUE.\nLDELTASPIN = .FALSE.\nIBRION = -1\nNSW = 0\n",
        encoding="utf-8",
    )
    sigma0 = -209.84077906

    def calculate(calc, atoms, properties):
        outcar = "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n"
        outcar += "  ---------------------------------------------------\n"
        if printed is not None:
            outcar += f"  free  energy   TOTEN  =         {printed} eV\n"
        (Path(calc.directory) / "OUTCAR").write_text(outcar, encoding="utf-8")
        calc.results = dict(energy=sigma0, forces=np.zeros((len(atoms), 3)), stress=np.zeros(6))
        if free_energy is not None:
            calc.results["free_energy"] = free_energy
        calc.converged = True

    monkeypatch.setattr(VaspInput, "calculate", calculate)
    monkeypatch.setattr("NepTrain.backends.labeling.vasp.native.validate_vasp_resources",
                        lambda *_: {"ase_setups": {}, "combined_sha256": "test"})
    request = NativeVaspRequest(
        work_dir=tmp_path, resource_dir=tmp_path, resource_manifest=tmp_path / "resources.json",
        command="vasp_ncl", input_file=incar, use_gamma=True,
        kpoint_mode="explicit", kspacing=None, ka=(4, 4, 4),
    )
    if expected is None:
        with pytest.raises(NativeVaspError, match="free_energy"):
            run_native_vasp(atoms, request, case_index=0)
        return
    frame = run_native_vasp(atoms, request, case_index=0)
    output = tmp_path / "labeled.xyz"
    write_spin_extxyz(output, [frame])
    restored = ase_read(output)
    assert restored.info["dft_electronic_mode"] == "noncollinear"
    assert restored.get_potential_energy() == expected
    assert restored.info["energy_sigma0"] == sigma0
    manifest = json.loads(next(tmp_path.rglob("vasp-result.json")).read_text())
    assert manifest["result"]["energy_eV"] == expected


def test_vasp_deltaspin_parse_partial_atom_outcar_fixture():
    """Parse real 10-atom Bi2Fe2O6 partial-mask OUTCAR with induced O moments."""
    symbols = ["Bi", "Bi", "Fe", "Fe", "O", "O", "O", "O", "O", "O"]
    active = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=int)
    targets = np.zeros((10, 3), dtype=float)
    targets[2] = [4.154, 0.0, 0.0]
    targets[3] = [-4.154, 0.0, 0.0]

    res = deltaspin.read_result(
        VASP_DS_DIR / "OUTCAR.partial.txt",
        symbols,
        targets,
        active=active,
    )
    assert res.moment_def == 0
    assert res.active.tolist() == [False, False, True, True, False, False, False, False, False, False]
    assert np.allclose(res.mforce[~res.active], 0.0)
    assert res.mforce[2, 0] == pytest.approx(-0.0067894945, abs=1e-9)
    assert res.projected[4, 0] == pytest.approx(-0.039, abs=1e-6)  # induced O moment
    assert res.unconstrained_moment_print_precision == pytest.approx(0.001)


def test_vasp_deltaspin_rejects_unconverged_and_invalid_inputs(tmp_path: Path):
    base_text = (VASP_DS_DIR / "OUTCAR.final.txt").read_text(encoding="utf-8")
    targets = np.array([[0.35, 0.0, 2.677], [-0.35, 0.0, 2.677]], dtype=float)

    # Unconverged SCF rejected
    bad_scf = tmp_path / "OUTCAR.bad_scf"
    bad_scf.write_text(base_text.replace("SCF convergence        : reached", "SCF convergence        : not reached"), encoding="utf-8")
    with pytest.raises(deltaspin.DeltaSpinError, match="SCF convergence"):
        deltaspin.read_result(bad_scf, ["Fe", "Fe"], targets)

    # Error exceeding tolerance rejected
    bad_err = tmp_path / "OUTCAR.bad_err"
    bad_err.write_text(base_text.replace("8.0856E-08", "2.0000E-05"), encoding="utf-8")
    with pytest.raises(deltaspin.DeltaSpinError, match="exceeds the requested tolerance"):
        deltaspin.read_result(bad_err, ["Fe", "Fe"], targets)

    # Valid DeltaSpin INCAR + prepare_input groups multi-element atoms deterministically
    atoms = Atoms(
        "FeOFe",
        positions=[[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0]],
        cell=[6, 6, 6],
        pbc=True,
    )
    atoms.arrays["spin"] = np.array([[0, 0, 2.5], [0, 0, 0.0], [0, 0, -2.5]], dtype=float)
    calc = VaspInput(pp_path=tmp_path)
    read_vasp_input(calc, VASP_DS_DIR / "INCAR")
    assert calc.string_params["system"] == "Fe2 canted noncollinear DeltaSpin example"
    # Remove 2-atom DELTASPIN_ATOMS from Fe2 fixture INCAR so prepare_input auto-generates 3-atom mask
    params = deltaspin.custom_parameters(calc)
    params.pop("deltaspin_atoms", None)
    calc.set(custom=params)
    ordered, resort = deltaspin.prepare_input(calc, atoms)
    assert len(ordered) == 3
    assert len(resort) == 3
    out_params = deltaspin.custom_parameters(calc)
    assert out_params["ldeltaspin"] == ".TRUE."
    assert out_params["deltaspin_components"] == "1 1 1"
    assert len(deltaspin.numbers(out_params["deltaspin_atoms"])) == 3


def test_vasp_hubbard_validation_and_incar_conflicts(tmp_path: Path):
    valid = validate_hubbard({"Fe": {"L": 2, "U": 4.0, "J": 0.0}, "O": {"L": -1, "U": 0.0, "J": 0.0}}, symbols=["Fe", "O"])
    assert valid == {"Fe": {"L": 2, "U": 4.0, "J": 0.0}, "O": {"L": -1, "U": 0.0, "J": 0.0}}

    with pytest.raises(ValueError, match="L must be"):
        validate_hubbard({"Fe": {"L": 2.0, "U": 4.0, "J": 0.0}})
    with pytest.raises(ValueError, match="three decimal places"):
        validate_hubbard({"Fe": {"L": 2, "U": 4.1234, "J": 0.0}})
    with pytest.raises(ValueError, match="disabled L=-1"):
        validate_hubbard({"O": {"L": -1, "U": 1.0, "J": 0.0}})
    with pytest.raises(ValueError, match="missing Hubbard elements"):
        validate_hubbard({"Fe": {"L": 2, "U": 4.0, "J": 0.0}}, symbols=["Fe", "O"])

    # INCAR without LDAU=.TRUE. rejected
    incar = tmp_path / "INCAR"
    incar.write_text("ENCUT = 400\n", encoding="utf-8")
    calc = VaspInput(pp_path=tmp_path)
    read_vasp_input(calc, incar)
    with pytest.raises(ValueError, match="LDAU=.TRUE."):
        configure_hubbard(calc, valid, ["Fe", "O"])

    # INCAR with conflicting positional LDAUL rejected
    incar.write_text("ENCUT = 400\nLDAU = .TRUE.\nLDAUTYPE = 2\nLDAUL = 2 -1\n", encoding="utf-8")
    calc2 = VaspInput(pp_path=tmp_path)
    read_vasp_input(calc2, incar)
    with pytest.raises(ValueError, match="conflicts with INCAR LDAUL"):
        configure_hubbard(calc2, valid, ["Fe", "O"])

    # Clean INCAR with LDAU=.TRUE. & LDAUTYPE=2 succeeds
    incar.write_text("ENCUT = 400\nLDAU = .TRUE.\nLDAUTYPE = 2\n", encoding="utf-8")
    calc3 = VaspInput(pp_path=tmp_path)
    read_vasp_input(calc3, incar)
    assert configure_hubbard(calc3, valid, ["Fe", "O"]) == valid


def test_vasp_resources_pin_and_tamper_detection(tmp_path: Path):
    pot_root = tmp_path / "potpaw"
    (pot_root / "Al").mkdir(parents=True)
    potcar = pot_root / "Al" / "POTCAR"
    potcar.write_text(
        "PAW_PBE Al 04Jan2001\nTITEL = PAW_PBE Al 04Jan2001\nVRHFIN =Al: s2p1\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "vasp-resources.json"
    pin_vasp_resources(pot_root, output_path=manifest, elements=["Al"])

    al = bulk("Al", "fcc", a=4.05)
    prov = validate_vasp_resources(pot_root, manifest, al)
    assert "Al" in prov["ase_setups"]

    # Tamper POTCAR -> SHA-256 mismatch caught!
    potcar.write_text(
        "PAW_PBE Al TAMPERED\nTITEL = PAW_PBE Al TAMPERED\nVRHFIN =Al: s2p1\n",
        encoding="utf-8",
    )
    with pytest.raises(VaspResourceError):
        validate_vasp_resources(pot_root, manifest, al)


def test_abacus_spin_contract_and_fixture_rendering(tmp_path: Path):
    assert validate_abacus_spin_contract({"nspin": "1"}, spin_frame=False) == "non_spin_polarized"
    assert validate_abacus_spin_contract({"nspin": "2"}, spin_frame=False) == "collinear_spin_polarized"
    assert validate_abacus_spin_contract({"nspin": "4", "noncolin": "1"}, spin_frame=False) == "noncollinear_spin_polarized"

    with pytest.raises(NativeAbacusError, match="sc_mag_switch requires canonical spin"):
        validate_abacus_spin_contract({"sc_mag_switch": "1"}, spin_frame=False)

    spin_params: dict[str, str] = {"calculation": "scf", "basis_type": "lcao"}
    assert validate_abacus_spin_contract(spin_params, spin_frame=True) == "constrained_vector_spin_force"
    assert spin_params["sc_mag_switch"] == "1"
    assert spin_params["nspin"] == "4"
    assert spin_params["symmetry"] == "0"

    # Render real Fe2 spin fixture into INPUT / STRU / KPT / manifest
    fe2 = read_structures(ABACUS_SPIN_DIR / "selected-spin.xyz")[0]
    case_dir = tmp_path / "abacus_spin_case"
    case_dir.mkdir()
    res_dir = tmp_path / "abacus_res"
    res_dir.mkdir()
    (res_dir / "Fe.upf").write_text("UPF", encoding="utf-8")
    (res_dir / "Fe.orb").write_text("ORB", encoding="utf-8")

    render_abacus_case(
        case_dir,
        fe2,
        dict(spin_params, kspacing="0.4"),
        resource_dir=res_dir,
        pp_files={"Fe": "Fe.upf"},
        orb_files={"Fe": "Fe.orb"},
        use_gamma=True,
        kpoint_mode="kspacing",
        kspacing=0.4,
        ka=(4, 4, 4),
        resource_provenance={"backend": "abacus"},
    )
    assert "kspacing 0.4" in (case_dir / "INPUT").read_text(encoding="utf-8")
    assert not (case_dir / "KPT").exists()
    assert "NUMERICAL_ORBITAL" in (case_dir / "STRU").read_text(encoding="utf-8")
    manifest_payload = json.loads((case_dir / "abacus-input.json").read_text(encoding="utf-8"))
    assert manifest_payload["backend"] == "abacus"
    assert "Fe" in manifest_payload["resources"]
