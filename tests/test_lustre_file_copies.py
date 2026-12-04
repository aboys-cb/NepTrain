import errno
import os
from pathlib import Path
import shutil
import stat
import sys
from types import SimpleNamespace

import pytest

from NepTrain.backends.training.runner import (
    TrainingRequest,
    _prepare_gpumd_inputs,
    _train_torchnep,
)
from NepTrain.backends.md.gpumd_io import RunInput
from NepTrain.runtime.persistence import atomic_copy_file
from ase import Atoms


@pytest.fixture
def deny_lustre_xattr_copy(monkeypatch):
    def copystat(*args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", "lustre.lov")

    monkeypatch.setattr(shutil, "copystat", copystat)


def test_atomic_copy_preserves_read_only_mode_and_timestamps(
    tmp_path, deny_lustre_xattr_copy
):
    source = tmp_path / "source"
    source.write_bytes(b"artifact")
    source.chmod(0o444)
    os.utime(source, ns=(1_700_000_000_123_456_789,) * 2)
    destination = tmp_path / "artifact"
    destination.write_bytes(b"previous artifact")

    assert atomic_copy_file(source, destination) == destination

    copied = destination.stat()
    original = source.stat()
    assert stat.S_IMODE(copied.st_mode) == 0o444
    assert copied.st_mtime_ns == original.st_mtime_ns
    assert copied.st_atime_ns == original.st_atime_ns
    assert destination.read_bytes() == b"artifact"


def test_gpumd_stages_read_only_inputs_and_restart(tmp_path, deny_lustre_xattr_copy):
    config = tmp_path / "nep.in"
    config.write_text("type 1 Fe\n", encoding="utf-8")
    train = tmp_path / "train.xyz"
    test = tmp_path / "test.xyz"
    restart = tmp_path / "nep.restart"
    for source in (train, test, restart):
        source.write_bytes(source.name.encode())
        source.chmod(0o444)
    output = tmp_path / "run"
    request = TrainingRequest(config, train, output, test_file=test, restart_file=restart)

    _prepare_gpumd_inputs(request, ("Fe",))

    for source in (train, test, restart):
        staged = output / source.name
        assert staged.read_bytes() == source.read_bytes()
        assert staged.stat().st_mode & stat.S_IWUSR


def test_torchnep_publishes_best_model_without_xattrs(
    tmp_path, monkeypatch, deny_lustre_xattr_copy
):
    def fake_train(*, output_dir, **kwargs):
        best = Path(output_dir) / "nep_best.txt"
        best.write_bytes(b"best model")
        best.chmod(0o444)

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setitem(sys.modules, "torchnep", SimpleNamespace(train_nep=fake_train))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            manual_seed=lambda seed: None,
            cuda=SimpleNamespace(manual_seed_all=lambda seed: None),
        ),
    )
    output = tmp_path / "run"
    request = TrainingRequest(
        tmp_path / "nep.in", tmp_path / "train.xyz", output, device="cpu"
    )

    result = _train_torchnep(request)

    assert result.best_model == output / "nep.txt"
    assert result.best_model.read_bytes() == b"best model"


def test_gpumd_md_stages_read_only_model(tmp_path, monkeypatch, deny_lustre_xattr_copy):
    model = tmp_path / "shared-nep.txt"
    model.write_bytes(b"model")
    model.chmod(0o444)
    output = tmp_path / "md"
    monkeypatch.setattr(
        "NepTrain.backends.md.gpumd_io.subprocess.run", lambda *a, **kw: SimpleNamespace(returncode=0)
    )

    assert RunInput(model).calculate(Atoms("Fe", cell=[3, 3, 3], pbc=True), output).returncode == 0
    assert (output / "nep.txt").read_bytes() == b"model"


@pytest.mark.parametrize("mask,group_read", [(0o077, 0), (0o027, 0o040)])
def test_recoverable_bundle_inherits_permissions_and_restores_inputs(tmp_path, mask, group_read):
    from zipfile import ZipFile
    from NepTrain.runtime.bundle import SharedBundleInput, build_task_bundle, verify_task_bundle
    from NepTrain.runtime.bundle_recovery import checkpoint_bundles, restore_pending_bundles
    from NepTrain.runtime.protocol import PermanentExecutionError

    src = tmp_path / "private-source"
    src.write_bytes(b"model")
    src.chmod(0o400)
    tasks = tmp_path / "tasks"
    archive = tmp_path / "task-inputs.zip"

    def mode(path):
        return stat.S_IMODE(path.stat().st_mode) & 0o777

    previous = os.umask(mask)
    try:
        shared = SharedBundleInput.snapshot(src, tmp_path / "snapshot")
        def pack(i):
            return build_task_bundle(tasks, kind="stage_label", payload={"i": i},
                                     input_files={"model": shared, "structure": src}, recoverable=True)
        first, second = pack(1), pack(2)
        directories = [first.bundle_dir, second.bundle_dir]
        digest = checkpoint_bundles(archive, directories)
        with ZipFile(archive) as checkpoint:
            assert len(checkpoint.namelist()) == 3  # two descriptors, one distinct input
        assert mode(src) == 0o400
        assert mode(archive) == 0o600 | group_read
        assert (directories[0] / "inputs/model").samefile(directories[1] / "inputs/model")
        original = (directories[1] / "task.json").read_bytes()
        shutil.rmtree(directories[0])
        model = directories[1] / "inputs/model"
        model.unlink()
        model.symlink_to(src)
        marker = directories[1] / "output/keep"
        marker.touch()
        (directories[1] / "task.json").write_bytes(b"{")
        restore_pending_bundles(archive, digest, directories)
        assert marker.is_file() and not model.is_symlink()
        assert (directories[1] / "task.json").read_bytes() == original
        for directory in directories:
            assert verify_task_bundle(directory)["task_id"] == directory.name
            assert mode(directory) == (0o755 & ~mask)
            assert mode(directory / "inputs") == (0o755 & ~mask)
            assert mode(directory / "inputs/model") == 0o400 | group_read
            assert mode(directory / "inputs/structure") == 0o400 | group_read
            assert mode(directory / "task.json") == 0o600 | group_read
        archive.write_bytes(b"bad checkpoint")
        with pytest.raises(PermanentExecutionError, match="checksum mismatch"):
            restore_pending_bundles(archive, digest, directories)
    finally:
        os.umask(previous)


def test_candidate_pool_streaming_failure_preserves_published_input(tmp_path):
    from NepTrain.scientific.structures import StructureReadError, read_structures
    from NepTrain.scientific.xyz import write_extxyz
    from NepTrain.workflow.stages.explore import write_candidates

    seed = Atoms("Fe", positions=[[0, 0, 0]])
    trajectory = write_extxyz(tmp_path / "trajectory.xyz", [seed, seed])
    attempt = dict(trajectory_file=trajectory, route_id="r", scenario_id="s", attempt_id="a",
                   temperature=300, pressure_gpa=0)
    published = tmp_path / "candidates.xyz"
    assert write_candidates(published, [attempt], ()) == 2
    assert [f.info["attempt_id"] for f in read_structures(published)] == ["a", "a"]
    original = published.read_bytes()
    invalid = tmp_path / "bad.xyz"
    invalid.write_text("2\nLattice=broken\n")
    with pytest.raises(StructureReadError):
        write_candidates(published, [attempt, {**attempt, "trajectory_file": invalid}], ())
    assert published.read_bytes() == original
