"""Scientific equivalence and fallbacks for the bulk EXTXYZ reader."""
from pathlib import Path

import numpy as np
import pytest
from ase.io import iread

from NepTrain.scientific import _fast_xyz
from NepTrain.scientific.data import structure_id
from NepTrain.scientific.structures import StructureReadError, read_structures
from NepTrain.scientific.xyz import _read_header


def test_bulk_frames_match_ase_across_schema_change(tmp_path: Path):
    p = tmp_path / "data.xyz"
    header = (
        'Lattice="2.123456789012345 1 0 0 3 0 0 0 4" '
        'Properties=species:S:1:pos:R:3:spin:R:3:mforce:R:3:forces:R:3 '
        'virial="1 2 3 4 5 6 7 8 9" energy=-1.234567890123456 '
        'md_completed=T pbc="T T F" label="non collinear"'
    )
    first = '1\n' + header + '\nFe 0 0 0 1.123456789012345 -0.0 0 0 1 0 1 2 3\n'
    legacy = '1\nProperties=species:S:1:pos:R:3:spin_active:I:1\nCo 0 0 0 1\n'
    p.write_text(first + first + legacy + first)
    got = read_structures(p)
    expected = list(iread(p, index=":", format="extxyz", properties_parser=_read_header))
    assert len(got) == len(expected) == 4
    for a, b in zip(got, expected):
        assert structure_id(a) == structure_id(b)
        np.testing.assert_array_equal(a.cell, b.cell)
        np.testing.assert_array_equal(a.pbc, b.pbc)
        for actual, wanted in ((a.info, b.info), (a.arrays, b.arrays),
                               (a.calc.results if a.calc else {}, b.calc.results if b.calc else {})):
            assert actual.keys() == wanted.keys()
            for k in wanted:
                np.testing.assert_array_equal(actual[k], wanted[k])
    got[0].info["virial"][0, 0] = 100
    assert got[1].info["virial"][0, 0] == 1


def test_native_decode_or_ase_fallback(tmp_path: Path, monkeypatch):
    if _fast_xyz.parse_rows is None:
        pytest.skip("native EXTXYZ extension is not installed")
    calls = []
    native = _fast_xyz.parse_rows

    def trace(block, rows, columns):
        calls.append(rows)
        return native(block, rows, columns)

    monkeypatch.setattr(_fast_xyz, "parse_rows", trace)
    p = tmp_path / "data.xyz"
    p.write_text('1\nProperties=species:S:1:pos:R:3\nAl 0 0 0\n')
    assert len(read_structures(p)) == 1
    assert calls == [1]
    with p.open('a') as f:
        f.write('1\nProperties=species:S:1:pos:R:3\nAl 0 BAD 0\n')
    with pytest.raises(StructureReadError):
        read_structures(p)


def test_selected_offsets_include_legacy_vec_cell(tmp_path: Path):
    from NepTrain.scientific.xyz import extxyz_offsets, read_extxyz_at

    traj = tmp_path / "legacy.xyz"
    traj.write_text("1\n\nFe 0 0 0\nVEC1 4 0 0\n1\n\nCr 1 2 3\n")
    frames = read_structures(traj)
    offsets = extxyz_offsets(traj)
    assert [structure_id(f) for f in read_extxyz_at(traj, offsets[::-1])] == [
        structure_id(f) for f in reversed(frames)
    ]
