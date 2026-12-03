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
from NepTrain.runtime.persistence import atomic_copy_file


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
