"""Explicit variable substitution shared by MD input templates."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Mapping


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
