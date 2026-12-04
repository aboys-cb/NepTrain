"""One durable copy of the inputs needed to repair a stage's unpublished work."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Iterable
from zipfile import ZipFile

from .content_addressing import file_sha256
from .persistence import open_new_file, staged_output
from .protocol import PermanentExecutionError


def checkpoint_bundles(path: Path, directories: Iterable[Path]) -> str:
    """Freeze each distinct input once, before the controller records the active run."""
    with staged_output(path, create_mode=0o644) as tmp, ZipFile(tmp, "w") as archive:
        objects = set()
        for directory in directories:
            raw = (directory / "task.json").read_bytes()
            descriptor = json.loads(raw)
            if descriptor["task_id"] != directory.name:
                raise PermanentExecutionError(f"unexpected task identity in {directory}")
            for name, meta in descriptor["inputs"].items():
                if Path(name).name != name or meta["path"] != f"inputs/{name}":
                    raise PermanentExecutionError(f"invalid stage input {name!r}")
                src = directory / meta["path"]
                digest = meta["sha256"]
                if digest in objects:
                    continue
                actual = hashlib.sha256()
                with src.open("rb") as reader, archive.open(digest, "w", force_zip64=True) as writer:
                    for chunk in iter(lambda: reader.read(1 << 20), b""):
                        actual.update(chunk)
                        writer.write(chunk)
                if actual.hexdigest() != digest:
                    raise PermanentExecutionError(f"input changed while preparing {src}")
                objects.add(digest)
            archive.writestr(directory.name + "/task.json", raw)
    return file_sha256(path)


def restore_pending_bundles(path: Path, checksum: str, directories: Iterable[Path]) -> None:
    """Check only launchable bundles. Replace damaged inputs without touching job output."""
    if file_sha256(path) != checksum:
        raise PermanentExecutionError(f"stage input checkpoint checksum mismatch: {path}")
    verified = {}
    with ZipFile(path) as archive:
        for directory in directories:
            if directory.is_symlink():
                raise PermanentExecutionError(f"unexpected task directory symlink: {directory}")
            if directory.exists():
                staging = nullcontext(None)
            else:
                directory.parent.mkdir(parents=True, exist_ok=True)
                staging = tempfile.TemporaryDirectory(prefix=".repair-", dir=directory.parent)
            with staging as work:
                root = directory
                if work is not None:
                    root = Path(work) / "bundle"
                    root.mkdir(mode=0o755)
                inputs = root / "inputs"
                if inputs.is_symlink():
                    raise PermanentExecutionError(f"unexpected inputs symlink: {inputs}")
                inputs.mkdir(mode=0o755, exist_ok=True)
                (root / "output").mkdir(exist_ok=True)
                raw = archive.read(directory.name + "/task.json")
                descriptor = json.loads(raw)
                for name, meta in descriptor["inputs"].items():
                    dest = inputs / name
                    digest = meta["sha256"]
                    if not dest.is_symlink() and dest.is_file() and os.access(dest, os.R_OK):
                        st = dest.stat()
                        key = (st.st_dev, st.st_ino, st.st_ctime_ns, st.st_size)
                        if key not in verified:
                            verified[key] = file_sha256(dest)
                        if verified[key] == digest:
                            continue
                    # Create a new inode so a damaged shared hard link is never overwritten.
                    with tempfile.TemporaryDirectory(dir=inputs) as scratch:
                        tmp = Path(scratch) / "input"
                        with archive.open(digest) as reader, open_new_file(tmp, 0o444) as writer:
                            shutil.copyfileobj(reader, writer, 1 << 20)
                        tmp.replace(dest)
                task_file = root / "task.json"
                if task_file.is_symlink() or not task_file.is_file() or task_file.read_bytes() != raw:
                    with staged_output(task_file, create_mode=0o644) as tmp:
                        tmp.write_bytes(raw)
                if root != directory:
                    root.rename(directory)
