"""Explicit manifest export for users sharing a pinned resource selection."""

from pathlib import Path

from NepTrain.backends.labeling.resource_scan import scan_resources
from NepTrain.backends.labeling.resource_selection import ResourcePinError, structure_elements
from NepTrain.runtime.persistence import atomic_write_json


def _pin(backend, root, output, elements, structures, choices, **kwargs):
    symbols = sorted(set(elements) | set(structure_elements(structures)))
    try:
        manifest = scan_resources(backend, root, symbols, choices, **kwargs)
    except (OSError, ValueError) as error:
        raise ResourcePinError(str(error)) from error
    path = Path(output).expanduser().resolve()
    atomic_write_json(path, manifest)
    return {"output": str(path), "backend": backend, "elements": symbols, "manifest": manifest}


def pin_vasp_resources(
    root_dir, *, output_path, elements=(), structures=(), family="PAW_PBE", release="local", variants=None
):
    choices = {e: f"{folder}/POTCAR" for e, folder in (variants or {}).items()}
    return _pin(
        "vasp", root_dir, output_path, elements, structures, choices, family=family, release=release
    )


def pin_abacus_resources(root_dir, *, output_path, elements=(), structures=(), release="local"):
    return _pin("abacus", root_dir, output_path, elements, structures, {}, orbitals=None, release=release)
