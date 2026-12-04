"""Fast atom-column decoding for the real-valued EXTXYZ layouts emitted by NepTrain."""

from copy import deepcopy
from functools import lru_cache
from itertools import islice
import re

import numpy as np

from ase import Atoms
from ase.io import iread

try:
    from ase.io.extxyz import set_calc_and_arrays
    from NepTrain._xyz import parse_rows
except ImportError:
    parse_rows = None


# The workflow writer emits plain key=value pairs with optional double quotes.
# Let ASE interpret each value, and use its full parser for other EXTXYZ syntax.
_FIELD = re.compile(r"""\s*([\w.-]+)=(?:"[^"\\]*"|[^\s"'{\[\\=]+)(?=\s|$)""")


@lru_cache(maxsize=8192)
def _field_value(parse_header, key, field):
    return parse_header(field)[key]


def _header(line, parse_header):
    info = {}
    end = 0
    for match in _FIELD.finditer(line):
        key = match[1]
        if match.start() != end or key in info or (key.lower() == "virial" and key != "virial"):
            return parse_header(line)
        end = match.end()
        field = match[0].lstrip()
        if len(field) <= 256:
            value = _field_value(parse_header, key, field)
        else:
            value = parse_header(field)[key]
        if isinstance(value, (np.ndarray, dict, list)):
            value = deepcopy(value)
        info[key] = value
    return info if end == len(line) else parse_header(line)


@lru_cache(maxsize=32)
def _columns(properties):
    fields = properties.split(":")
    if fields[:6] != ["species", "S", "1", "pos", "R", "3"] or len(fields) % 3:
        return None
    layout = []
    start = 0
    for name, dtype, size in zip(fields[3::3], fields[4::3], fields[5::3]):
        if dtype != "R" or name not in {"pos", "forces", "force", "spin", "mforce"} or size != "3":
            return None
        if any(key == name for key, _ in layout):
            return None
        layout.append((name, slice(start, start + 3)))
        start += 3
    return layout


def iter_frames(path, parse_header):
    count = 0
    if parse_rows is not None and path.suffix.lower() in {".xyz", ".extxyz"}:
        with path.open("rb") as stream:
            line = stream.readline()
            while line.strip():
                natoms = int(line)
                header = stream.readline().decode().strip()
                info = _header(header, parse_header)
                properties = info.get("Properties")
                columns = _columns(properties) if isinstance(properties, str) else None
                if not columns or natoms <= 0:
                    break
                block = b"".join(islice(stream, natoms))
                line = stream.readline()
                if line.lstrip().startswith(b"VEC"):
                    break
                parsed = parse_rows(block, natoms, 3 * len(columns))
                if parsed is None:
                    break
                symbols, values = parsed
                del info["Properties"]
                lattice = info.pop("Lattice", None)
                pbc = info.pop("pbc", lattice is not None)
                atoms = Atoms(
                    symbols=[s.capitalize() for s in symbols],
                    positions=values[:, :3],
                    cell=lattice.T if lattice is not None else None,
                    pbc=pbc,
                    info=info,
                )
                set_calc_and_arrays(atoms, {k: values[:, sl] for k, sl in columns[1:]})
                yield atoms
                count += 1
            else:
                return
    yield from iread(path, index=slice(count, None), format="extxyz", properties_parser=parse_header)
