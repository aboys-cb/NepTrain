"""Discover resources on the machine that owns them. Also runs with plain python3 over SSH."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path
import re
import sys


def _record(root, path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": path.relative_to(root).as_posix(), "sha256": digest.hexdigest()}


def _choose(root, element, candidates, override, kind):
    if override:
        relative = Path(override)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"labeling.resources.{element}: expected a relative {kind} path")
        chosen = root / relative
        if chosen.is_file():
            return chosen
        raise ValueError(f"missing configured {kind} for {element}: {chosen}")
    if len(candidates) == 1:
        return candidates[0]
    paths = ", ".join(str(p.relative_to(root)) for p in candidates)
    if not paths:
        raise ValueError(f"missing {kind} for {element} under {root}")
    example = candidates[0].relative_to(root).as_posix()
    cli_choice = shlex.quote(f"{element}={example}")
    if kind != "POTCAR":
        example = "{" + kind + ": " + json.dumps(example) + "}"
    raise ValueError(
        f"multiple {kind} files for {element}: {paths}. "
        f"For neptrain label use --resource {cli_choice}. In a project set labeling.resources, e.g. {element}: {example}"
    )


def _vasp_entry(root, element, override):
    candidates = sorted(
        p for p in (root / element / "POTCAR", *root.glob(f"{element}_*/POTCAR")) if p.is_file()
    )
    path = _choose(root, element, candidates, override, "POTCAR")
    if path not in candidates:
        raise ValueError(f"expected {element}/POTCAR or {element}_<variant>/POTCAR: {path}")
    with path.open(encoding="utf-8", errors="replace") as handle:
        titel = next((s.split("=", 1)[1].strip() for s in handle if "TITEL" in s and "=" in s), "")
    if not titel:
        raise ValueError(f"missing TITEL in {path}")
    return dict(_record(root, path), titel=titel)


def _abacus_entry(root, files, element, override, orbitals):
    entry = {}
    for kind, suffix in (("pseudopotential", ".upf"), ("orbital", ".orb")):
        selected = (override or {}).get(kind)
        if kind == "orbital" and orbitals is False and not selected:
            continue
        matches = [
            p
            for p in files
            if p.suffix.lower() == suffix
            and p.is_file()
            and re.match(re.escape(element) + r"(?:$|[^a-zA-Z])", p.stem, re.I)
        ]
        if kind == "orbital" and orbitals is None and not matches and not selected:
            continue
        path = _choose(root, element, matches, selected, kind)
        if path.suffix.lower() != suffix:
            raise ValueError(f"expected a {suffix} file for {element}: {path}")
        entry[kind] = _record(root, path)
    return entry


def scan_resources(backend, root, elements, choices, orbitals=False, family=None, release="local"):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(
            f"pass --resources or set labeling.resource_path to the {backend} resource directory (missing: {root})"
        )
    entries = {}
    files = sorted(root.rglob("*")) if backend == "abacus" else []
    problems = []
    for element in elements:
        try:
            if not re.fullmatch("[A-Z][a-z]?", element):
                raise ValueError(f"invalid element: {element!r}")
            override = choices.get(element)
            if backend == "vasp":
                entry = _vasp_entry(root, element, override)
                family = family or entry["titel"].split()[0]
                if family not in entry["titel"]:
                    raise ValueError(f"inconsistent POTCAR family {family}: {entry['titel']}")
            else:
                entry = _abacus_entry(root, files, element, override, orbitals)
            entries[element] = entry
        except (ValueError, OSError) as error:
            problems.append(str(error))
    if problems:
        raise ValueError("\n".join(problems))
    if not entries:
        raise ValueError("no elements found in the supplied structures")
    manifest = {"protocol": f"neptrain.{backend}-resources.v1", "release": release, "elements": entries}
    if backend == "vasp":
        manifest["family"] = family
    return manifest


if __name__ == "__main__":
    try:
        print(json.dumps(scan_resources(**json.loads(sys.argv[1]))))
    except (ValueError, OSError) as error:
        sys.exit(str(error))
