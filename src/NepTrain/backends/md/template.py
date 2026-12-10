"""Explicit variable substitution shared by MD input templates."""

from __future__ import annotations

from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Mapping

from NepTrain import NepTrainError


VARIABLE = re.compile(r"{{\s*([A-Za-z_][A-Za-z0-9_]*)\s*}}")


def render_template(
    template: str, variables: Mapping[str, object], *, backend: str
) -> str:
    missing = sorted(set(VARIABLE.findall(template)).difference(variables))
    if missing:
        raise ValueError(f"missing {backend} template variables: {', '.join(missing)}")

    def replace(match: re.Match[str]) -> str:
        value = variables[match.group(1)]
        return "" if value is None else str(value)

    rendered = VARIABLE.sub(replace, template)
    unresolved = VARIABLE.findall(rendered)
    if unresolved:
        raise ValueError(f"unresolved {backend} template variables: {unresolved}")
    return rendered


def route_timestep_ps(
    route: Mapping[str, object],
    *,
    backend: str,
    base_dir: Path,
) -> float | None:
    """Read the effective MD timestep from a route template.

    Parameters
    ----------
    route : mapping
        Sampling route with an optional template path.
    backend : str
        MD backend, used to interpret LAMMPS metal units or GPUMD femtoseconds.
    base_dir : Path
        Base directory for relative template paths.

    Returns
    -------
    float or None
        Timestep in picoseconds, or None if it cannot be inferred.
    """
    template_value = route.get("template_path")
    if not template_value:
        return 0.001
    template = Path(str(template_value))
    if not template.is_absolute():
        template = base_dir / template
    try:
        text = template.read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    # Workflow requests use MdRequest's default 0.001 ps unless the template
    # supplies a fixed value. Resolve only timing placeholders for this view.
    text = VARIABLE.sub(
        lambda match: {"timestep_ps": "0.001", "timestep_fs": "1.0"}.get(
            match.group(1), match.group(0)
        ),
        text,
    )
    lines = text.splitlines()
    command = "time_step" if backend == "gpumd" else "timestep"
    commands = [
        raw.split("#", 1)[0].strip().split()
        for raw in lines
    ]
    if backend == "lammps":
        units = [
            parts[1]
            for parts in commands
            if len(parts) >= 2 and parts[0] == "units"
        ]
        if not units or units[-1] != "metal":
            return None
    values = []
    for parts in commands:
        if len(parts) < 2 or parts[0] != command:
            continue
        try:
            value = float(parts[1])
        except ValueError:
            return None
        if value <= 0:
            return None
        values.append(value)
    if not values:
        return 0.001
    return values[-1] / 1000.0 if backend == "gpumd" else values[-1]


def starter_template(backend: str, spin: bool, ensemble: str) -> str:
    if backend == "lammps":
        name = f"{'spin-' if spin else ''}{ensemble}.in"
        return files("NepTrain.backends.md").joinpath("templates", name).read_text()
    if spin:
        from .gpumd_io import tspin_template
        return tspin_template(ensemble)
    integrator = (
        "npt_scr {{ temperature }} {{ temperature }} 100 {{ pressure }} 100 1000"
        if ensemble == "npt" else "nvt_nhc {{ temperature }} {{ temperature }} 100"
    )
    return (
        "potential {{ model_file }}\n"
        "velocity {{ temperature }} seed {{ seed }}\n"
        "time_step 1.0\n"
        f"ensemble {integrator}\n"
        "dump_xyz {{ dump_interval }} dump.xyz force\n"
        "run {{ steps }}\n"
    )


def is_starter_template(text: str, backend: str) -> bool:
    return any(text == starter_template(backend, spin, ensemble)
               for spin in (False, True) for ensemble in ("nvt", "npt"))


def check_custom_ensemble(path: Path, text: str, backend: str, requested: str) -> None:
    ensembles = set()
    for line in text.splitlines():
        words = line.partition("#")[0].lower().split()
        if backend == "gpumd" and words[:1] == ["ensemble"] and len(words) >= 2:
            style = words[1]
        elif backend == "lammps" and words[:1] == ["fix"] and len(words) >= 4:
            style = words[3]
        else:
            continue
        match = re.search(r"(?:^|/)(npt|nvt|nve)(?:$|[_/{])", style)
        if match:
            ensembles.add(match[1])
    if ensembles != {requested}:
        actual = ", ".join(sorted(ensembles)) or "an unrecognized ensemble"
        raise NepTrainError(f"{path} uses {actual}, but you requested {requested}. "
                            "Edit the template or omit --ensemble to use it as written.")


@contextmanager
def manual_template(explicit, inherited, backend, spin, ensemble):
    """Resolve an explicit ensemble without changing the project or custom templates."""
    path = explicit or inherited
    if not ensemble or not path or not Path(path).is_file():
        yield path
        return
    text = Path(path).read_text()
    if explicit or not is_starter_template(text, backend):
        check_custom_ensemble(Path(path), text, backend, ensemble)
    elif ensemble == "nve":
        if backend != "gpumd" or spin:
            raise NepTrainError("For this backend, supply an NVE template with --template.")
        yield None
        return
    else:
        desired = starter_template(backend, spin, ensemble)
        if desired != text:
            with TemporaryDirectory(prefix="neptrain-md-template-") as tmp:
                template = Path(tmp) / f"{backend}.in"
                template.write_text(desired)
                yield template
            return
    yield path
