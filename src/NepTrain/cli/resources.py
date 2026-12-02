"""Automatic VASP/ABACUS resource manifest generator (``neptrain resources pin``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from NepTrain import NepTrainError
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.scientific.structures import read_structures


class ResourcePinError(ValueError, NepTrainError):
    """Raised when DFT pseudopotential or orbital files cannot be resolved."""


def _collect_elements(
    *,
    elements: Sequence[str] = (),
    structures: Sequence[str | Path] = (),
) -> list[str]:
    found: set[str] = {str(e).strip() for e in elements if str(e).strip()}
    for src in structures:
        for frame in read_structures(src):
            found.update(frame.get_chemical_symbols())
    if not found:
        raise ResourcePinError(
            "specify --elements and/or --structures so NepTrain knows which elements to pin"
        )
    return sorted(found)


def _vasp_titel(potcar: Path) -> str:
    with potcar.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "TITEL" in line:
                return line.split("=", 1)[-1].strip()
    return ""


def pin_vasp_resources(
    root_dir: str | Path,
    *,
    output_path: str | Path,
    elements: Sequence[str] = (),
    structures: Sequence[str | Path] = (),
    family: str = "PAW_PBE",
    release: str = "local",
    variants: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Scan a VASP POTCAR root directory and write a verified vasp-resources.json."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise ResourcePinError(f"VASP POTCAR root directory does not exist: {root}")
    elem_list = _collect_elements(elements=elements, structures=structures)
    variant_map = dict(variants or {})

    pinned: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for elem in elem_list:
        folder_name = variant_map.get(elem, elem)
        potcar = root / folder_name / "POTCAR"
        if not potcar.is_file():
            # Fallback to common variants like Fe_pv / Co / Ni if exact dir missing.
            candidates = sorted(
                p for p in root.glob(f"{elem}_*/POTCAR") if p.is_file()
            )
            if candidates:
                potcar = candidates[0]
                folder_name = potcar.parent.name
            else:
                missing.append(elem)
                continue
        pinned[elem] = {
            "path": potcar.relative_to(root).as_posix(),
            "titel": _vasp_titel(potcar),
            "sha256": file_sha256(potcar),
        }

    if missing:
        raise ResourcePinError(
            f"missing POTCAR files under {root} for element(s): {', '.join(missing)}"
        )

    manifest = {
        "protocol": "neptrain.vasp-resources.v1",
        "family": family,
        "release": release,
        "elements": pinned,
    }
    out = Path(output_path).expanduser().resolve()
    atomic_write_json(out, manifest)
    from NepTrain.backends.labeling.vasp.resources import validate_vasp_manifest_elements

    validate_vasp_manifest_elements(out, [sorted(pinned)])
    return {"output": str(out), "backend": "vasp", "elements": sorted(pinned), "manifest": manifest}


def pin_abacus_resources(
    root_dir: str | Path,
    *,
    output_path: str | Path,
    elements: Sequence[str] = (),
    structures: Sequence[str | Path] = (),
    release: str = "local",
) -> dict[str, Any]:
    """Scan an ABACUS resource directory for UPF pseudopotentials and LCAO orbitals."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise ResourcePinError(f"ABACUS resource root directory does not exist: {root}")
    elem_list = _collect_elements(elements=elements, structures=structures)

    all_upf = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".upf"
    )
    all_orb = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".orb"
    )

    pinned: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for elem in elem_list:
        prefix = f"{elem}_"
        pp_matches = [
            p for p in all_upf if p.name.startswith(prefix) or p.stem.lower() == elem.lower()
        ]
        if not pp_matches:
            missing.append(elem)
            continue
        pp = pp_matches[0]
        entry: dict[str, Any] = {
            "pseudopotential": {
                "path": pp.relative_to(root).as_posix(),
                "sha256": file_sha256(pp),
            }
        }
        orb_matches = [p for p in all_orb if p.name.startswith(prefix)]
        if orb_matches:
            orb = orb_matches[0]
            entry["orbital"] = {
                "path": orb.relative_to(root).as_posix(),
                "sha256": file_sha256(orb),
            }
        pinned[elem] = entry

    if missing:
        raise ResourcePinError(
            f"missing ABACUS .upf files under {root} for element(s): {', '.join(missing)}"
        )

    manifest = {
        "protocol": "neptrain.abacus-resources.v1",
        "release": release,
        "elements": pinned,
    }
    out = Path(output_path).expanduser().resolve()
    atomic_write_json(out, manifest)
    from NepTrain.backends.labeling.abacus.resources import validate_abacus_manifest_elements

    validate_abacus_manifest_elements(out, [sorted(pinned)])
    return {"output": str(out), "backend": "abacus", "elements": sorted(pinned), "manifest": manifest}
