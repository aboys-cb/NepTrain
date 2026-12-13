"""Unit tests for LAMMPS data/dump/halt/spin IO, trajectory health policy, and GPUMD training helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.lammps.coordinatetransform import Prism

from NepTrain.backends.md.health import (
    TrajectoryHealthPolicy,
    classify_trajectory,
    is_structure_reasonable,
)
from NepTrain.backends.md.lammps import (
    LammpsError,
    _halt_commands,
    _parse_halt_event,
    _with_halt_placeholder,
    compute_property_columns,
    read_lammps_dump,
    write_lammps_data,
)
from NepTrain.backends.training.runner import TrainingError, _replace_gpumd_keyword
from NepTrain.scientific.spin import spin_from_lammps, spin_to_lammps


def _make_dump(path: Path, frames_spec: list[tuple[int, np.ndarray, np.ndarray, list[str], np.ndarray]]) -> Path:
    lines: list[str] = []
    for step, cell, pos, extra_cols, extra_vals in frames_spec:
        xhi, yhi, zhi = float(cell[0, 0]), float(cell[1, 1]), float(cell[2, 2])
        xy, xz, yz = float(cell[1, 0]), float(cell[2, 0]), float(cell[2, 1])
        triclinic = any(abs(v) > 1e-12 for v in (xy, xz, yz))
        lines.append("ITEM: TIMESTEP")
        lines.append(str(step))
        lines.append("ITEM: NUMBER OF ATOMS")
        lines.append(str(len(pos)))
        if triclinic:
            xlo_b = min(0.0, xy, xz, xy + xz)
            xhi_b = xhi + max(0.0, xy, xz, xy + xz)
            ylo_b = min(0.0, yz)
            yhi_b = yhi + max(0.0, yz)
            lines.append("ITEM: BOX BOUNDS xy xz yz pp pp pp")
            lines.append(f"{xlo_b:.12g} {xhi_b:.12g} {xy:.12g}")
            lines.append(f"{ylo_b:.12g} {yhi_b:.12g} {xz:.12g}")
            lines.append(f"0.0 {zhi:.12g} {yz:.12g}")
        else:
            lines.append("ITEM: BOX BOUNDS pp pp pp")
            lines.append(f"0.0 {xhi:.12g}")
            lines.append(f"0.0 {yhi:.12g}")
            lines.append(f"0.0 {zhi:.12g}")
        cols = ["id", "type", "x", "y", "z", *extra_cols]
        lines.append("ITEM: ATOMS " + " ".join(cols))
        for i in range(len(pos)):
            row = [str(i + 1), "1", f"{pos[i, 0]:.12g}", f"{pos[i, 1]:.12g}", f"{pos[i, 2]:.12g}"]
            if extra_cols:
                row.extend(f"{v:.12g}" for v in extra_vals[i])
            lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_lammps_write_data_and_read_dump_orthogonal_triclinic_and_incomplete_tail(tmp_path: Path):
    # Orthogonal cell roundtrip
    al = bulk("Al", "fcc", a=4.05)
    data_path = tmp_path / "al.data"
    prism = write_lammps_data(data_path, al, ("Al",), spin=False)
    assert "Atoms # atomic" in data_path.read_text(encoding="utf-8")

    # Non-periodic structure rejected
    non_pbc = al.copy()
    non_pbc.pbc = (True, True, False)
    with pytest.raises(LammpsError, match="fully periodic"):
        write_lammps_data(tmp_path / "bad.data", non_pbc, ("Al",), spin=False)

    # Triclinic dump roundtrip + truncated tail recovery
    cell = np.array([[4.0, 0.0, 0.0], [0.5, 4.0, 0.0], [0.2, 0.3, 4.0]])
    pos = np.array([[0.5, 0.5, 0.5], [2.5, 2.5, 2.5]])
    tri_atoms = Atoms("Al2", positions=pos, cell=cell, pbc=True)
    tri_prism = Prism(cell, pbc=True)
    dump_file = _make_dump(
        tmp_path / "tri.dump",
        [
            (10, cell, pos, ["fx", "fy", "fz"], np.zeros((2, 3))),
            (20, cell, pos + 0.1, ["fx", "fy", "fz"], np.ones((2, 3)) * 0.2),
        ],
    )
    frames = read_lammps_dump(dump_file, tri_prism, ("Al",), spin=False)
    assert len(frames) == 2
    assert frames[0].info["lammps_step"] == 10
    assert np.allclose(frames[0].cell, cell, atol=1e-6)

    # Append truncated 3rd frame -> strict fails, allow_incomplete_tail recovers 2 frames
    with dump_file.open("a", encoding="utf-8") as fh:
        fh.write("ITEM: TIMESTEP\n30\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n")
    with pytest.raises(LammpsError, match="incomplete"):
        read_lammps_dump(dump_file, tri_prism, ("Al",), spin=False, allow_incomplete_tail=False)
    recovered = read_lammps_dump(dump_file, tri_prism, ("Al",), spin=False, allow_incomplete_tail=True)
    assert len(recovered) == 2


def test_lammps_spin_roundtrip_and_compute_property_columns(tmp_path: Path):
    fe = Atoms("Fe2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8, 2.8, 2.8], pbc=True)
    raw_spin = np.array([[0.0, 0.0, 2.2], [1.5, -1.5, 0.0]], dtype=float)
    fe.arrays["spin"] = raw_spin

    lmp_spin = spin_to_lammps(raw_spin)
    restored = spin_from_lammps(lmp_spin.direction, lmp_spin.magnitude)
    assert np.allclose(restored, raw_spin, atol=1e-12)

    data_file = tmp_path / "spin.data"
    write_lammps_data(data_file, fe, ("Fe",), spin=True)
    assert "Atoms # spin" in data_file.read_text(encoding="utf-8")

    # compute property/atom parsing strips inline comments and supports single & multi properties
    script = """
    compute sp all property/atom spx spy spz sp # inline comment
    compute fm all property/atom fmx # single property
    """
    cols = compute_property_columns(script)
    assert cols["c_sp[1]"] == "spx"
    assert cols["c_sp[4]"] == "sp"
    assert cols["c_fm"] == "fmx"
    assert cols["c_fm[1]"] == "fmx"


def test_lammps_halt_commands_and_parser():
    policy = TrajectoryHealthPolicy(min_volume_ratio=0.5, max_volume_ratio=2.0, max_force=50.0)
    cmds = _halt_commands(policy, reference_volume=100.0, interval=10)
    assert "neptrain_halt_volume_low" in cmds
    assert "neptrain_halt_volume_high" in cmds
    assert "neptrain_halt_force" in cmds

    upgraded = _with_halt_placeholder("units metal\nrun {{ steps }}\n")
    assert "{{ halt_commands }}" in upgraded

    ev = _parse_halt_event(
        "Fix halt condition for fix-id neptrain_halt_force met on step 420 with value 83.2"
    )
    assert ev is not None
    assert ev.step == 420
    assert ev.reason_code == "max_force_above_limit"


def test_trajectory_health_policy_windows_and_failure_modes():
    ref = bulk("Al", "fcc", a=4.05).repeat((2, 2, 2))
    assert is_structure_reasonable(ref, min_distance_ratio=0.7) is True

    # Build 6 healthy frames + 2 exploded frames (overlapping atoms + huge force)
    frames = []
    for step in range(1, 9):
        f = ref.copy()
        f.info["md_step"] = step * 10
        f.arrays["forces"] = np.zeros((len(f), 3), dtype=float)
        if step >= 7:
            f.positions[1] = f.positions[0] + [0.1, 0.0, 0.0]  # overlap!
            f.arrays["forces"][0] = [200.0, 0.0, 0.0]
        frames.append(f)

    policy = TrajectoryHealthPolicy(min_distance_ratio=0.6, max_force=50.0)
    report = classify_trajectory(
        frames,
        ref,
        process_completed=True,
        policy=policy,
        pre_failure_frames=2,
        bad_tail_frames=2,
    )
    assert report.trajectory_completed is False
    assert report.first_bad_frame == 6
    assert report.first_bad_step == 70
    assert "min_distance_ratio_below_min" in report.reason_codes
    assert "max_force_above_limit" in report.reason_codes
    assert report.windows[6] == "bad_tail"
    assert report.windows[7] == "bad_tail"
    assert report.windows[4] == "pre_failure"
    assert report.windows[5] == "pre_failure"
    assert report.windows[0] == "stable_prefix"

    # Healthy trajectory passes completely
    ok_rep = classify_trajectory(frames[:5], ref, process_completed=True, policy=policy)
    assert ok_rep.trajectory_completed is True
    assert ok_rep.first_bad_frame is None
    assert all(w not in {"bad_tail", "spin_filtered"} for w in ok_rep.windows)


def test_gpumd_keyword_replacement_and_duplicate_rejection():
    lines = ["type 1 Al\n", "generation 1000 # comment\n"]
    _replace_gpumd_keyword(lines, "generation", "500")
    assert lines[1] == "generation 500 # comment\n"

    _replace_gpumd_keyword(lines, "batch", "64")
    assert lines[-1] == "batch 64\n"

    dup_lines = ["generation 100\n", "generation 200\n"]
    with pytest.raises(TrainingError, match="more than once"):
        _replace_gpumd_keyword(dup_lines, "generation", "50")


def test_run_lammps_strips_nep_forces_and_removes_raw_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import subprocess
    from NepTrain.backends.md.lammps import run_lammps
    from NepTrain.scientific.structures import read_structures

    fe = Atoms("Fe2", positions=[[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]], cell=[2.8, 2.8, 2.8], pbc=True)
    fe.arrays["spin"] = np.array([[0.0, 0.0, 2.2], [0.0, 0.0, 2.2]], dtype=float)
    model_file = tmp_path / "nep.txt"
    model_file.write_text("nep4 1 Fe\n", encoding="utf-8")

    class _FakeModelInfo:
        elements = ("Fe",)

        def supports(self, cap: str) -> bool:
            return cap == "spin"

    monkeypatch.setattr("nep_adapters.inspect_model", lambda *a, **k: _FakeModelInfo())
    monkeypatch.setattr("NepTrain.backends.md.lammps.resolve_backend", lambda *a, **k: "cpu")

    def _fake_run(cmd, cwd, **kwargs):
        out_dir = Path(cwd)
        _make_dump(
            out_dir / "dump.lammpstrj",
            [
                (
                    10,
                    np.diag([2.8, 2.8, 2.8]),
                    np.array([[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]]),
                    ["sp", "spx", "spy", "spz", "fmx", "fmy", "fmz", "fx", "fy", "fz"],
                    np.array(
                        [
                            [2.2, 0.0, 0.0, 1.0, 0.01, 0.02, 0.03, 0.1, 0.2, 0.3],
                            [2.2, 0.0, 0.0, 1.0, -0.01, -0.02, -0.03, -0.1, -0.2, -0.3],
                        ]
                    ),
                )
            ],
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("NepTrain.backends.md.lammps.subprocess.run", _fake_run)

    run_dir = tmp_path / "md_run"
    traj_out = tmp_path / "trajectory.xyz"
    res = run_lammps(
        atoms=fe,
        model_file=model_file,
        output_dir=run_dir,
        output_file=traj_out,
        template="units metal\nread_data {{ structure_file }}\ndump trajectory all custom {{ dump_interval }} {{ trajectory_file }} id type x y z sp spx spy spz fmx fmy fmz fx fy fz\nrun {{ steps }}\n",
        variables={"steps": 10, "dump_interval": 10},
        inference_backend="cpu",
        lmp_command="lmp",
        mpiexec="mpirun",
        mpi_ranks=1,
        spin=True,
    )
    assert res.completed is True
    assert traj_out.is_file()
    # Raw LAMMPS dump must be cleaned up once trajectory.xyz is persisted
    assert not (run_dir / "dump.lammpstrj").exists()
    # Model file symlinked instead of duplicated
    assert (run_dir / "nep.txt").is_symlink()
    # Persisted trajectory.xyz preserves spin/pos and strips nep_force / nep_mforce
    saved = read_structures(traj_out)
    assert len(saved) == 1
    assert "spin" in saved[0].arrays
    assert "nep_force" not in saved[0].arrays
    assert "nep_mforce" not in saved[0].arrays
    assert "force" not in saved[0].arrays
    assert "forces" not in saved[0].arrays
    assert saved[0].calc is None


@pytest.mark.parametrize("reason", ["zero_volume", "atom_count_changed"])
def test_invalid_geometry_quarantines_tail_even_without_volume_cutoff(reason):
    seed = bulk("Fe", "bcc", a=2.86, cubic=True)
    broken = seed.copy()
    if reason == "zero_volume":
        broken.cell[2] = 0
    else:
        del broken[0]
    report = classify_trajectory(
        [seed, broken, seed], seed, process_completed=True,
        policy=TrajectoryHealthPolicy(min_volume_ratio=None),
    )
    assert not report.trajectory_completed
    assert reason in report.hard_reason_codes
    assert report.windows == ("pre_failure", "bad_tail", "bad_tail")
