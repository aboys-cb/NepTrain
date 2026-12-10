"""Resolve human resource choices into the existing immutable worker input."""

from dataclasses import replace
import json
from pathlib import Path

from NepTrain import NepTrainError
from NepTrain.runtime.content_addressing import canonical_sha256
from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.runtime.transport import Transport
from NepTrain.scientific.structures import read_structures
from . import DEFAULT_INPUTS, resource_scan


class ResourcePinError(ValueError, NepTrainError):
    """A DFT resource is missing or ambiguous."""


def structure_elements(sources):
    return sorted(
        {
            symbol
            for src in sources
            for frame in read_structures(src)
            for symbol in frame.get_chemical_symbols()
        }
    )


def _needs_abacus_orbitals(input_file, spin):
    from .abacus.io import read_input_file
    from .abacus.native import _requires_orbitals

    return spin or _requires_orbitals(read_input_file(input_file or DEFAULT_INPUTS["abacus"]))


def resolve_manifest(backend, root, elements, choices, target, cache, input_file=None, *, spin=False):
    if not root:
        raise ResourcePinError("provide --resources or set labeling.resource_path in project.yaml")
    orbital = backend == "abacus" and _needs_abacus_orbitals(input_file, spin)
    params = dict(
        backend=backend, root=str(root), elements=elements, choices=choices or {}, orbitals=orbital
    )
    try:
        if target and target.is_remote:
            script = (
                "python3 - \"$1\" <<'PYTHON'\n" + Path(resource_scan.__file__).read_text() + "\nPYTHON\n"
            )
            result = Transport(target).run_script(script, json.dumps(params), check=True)
            manifest = json.loads(result.stdout)
        else:
            manifest = resource_scan.scan_resources(**params)
    except (ValueError, OSError) as error:
        raise ResourcePinError(str(error)) from error
    path = Path(cache) / f"{backend}-{canonical_sha256(manifest)}.json"
    atomic_write_json(path, manifest)
    return str(path)


def project_resources(cfg, project_path, elements=None, *, cache=None):
    lb = cfg.labeling
    if lb.backend not in {"vasp", "abacus"}:
        return cfg
    key = "potcar_manifest_path" if lb.backend == "vasp" else "resource_manifest_path"
    if elements is None:
        elements = structure_elements(s for r in cfg.sampling.routes for s in r.structures)
    pinned = getattr(lb, key)
    if pinned:
        from .vasp.resources import validate_vasp_manifest_elements
        from .abacus.resources import validate_abacus_manifest_elements

        if lb.backend == "abacus":
            validate_abacus_manifest_elements(pinned, [elements],
                                              require_orbitals=_needs_abacus_orbitals(lb.input_path, cfg.md.spin))
        else:
            validate_vasp_manifest_elements(pinned, [elements])
        records = json.loads(Path(pinned).read_text())["elements"]
        for symbol in set(elements).intersection(lb.resources or {}):
            choice = lb.resources[symbol]
            record = records[symbol]
            matches = (
                choice == record.get("path")
                if lb.backend == "vasp"
                else all(path == (record.get(kind) or {}).get("path") for kind, path in choice.items())
            )
            if not matches:
                raise ResourcePinError(
                    f"labeling.resources.{symbol} conflicts with {key}; choose one resource source"
                )
        return cfg
    target = cfg.execution.target_for_stage("labeling")
    path = resolve_manifest(
        lb.backend,
        target.labeling_resource_path or lb.resource_path,
        elements,
        lb.resources,
        target,
        cache or Path(project_path).resolve().parent / ".neptrain/resources",
        lb.input_path, spin=cfg.md.spin,
    )
    return replace(cfg, labeling=replace(lb, **{key: path}))
