"""Crash-safe atomic file writes, advisory locking, and hardlink content store."""

from __future__ import annotations

from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any, BinaryIO, Iterator
from uuid import uuid4

from .content_addressing import file_sha256, same_file


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write bytes via unique sibling temp file + fsync + atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        _fsync_dir(target.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write UTF-8 text atomically with fsync durability."""
    return atomic_write_bytes(path, text.encode("utf-8"))


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write_json(path: str | Path, value: Any) -> Path:
    """Serialize JSON deterministically and replace target atomically."""
    return atomic_write_bytes(path, json_bytes(value))


def atomic_copy_file(source: str | Path, destination: str | Path) -> Path:
    """Copy a file into place via a unique sibling temp file + fsync + replace."""
    src = Path(source)
    dst = Path(destination)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and same_file(src, dst):
        return dst
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent),
        prefix=f".{dst.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with src.open("rb") as reader, os.fdopen(fd, "wb") as writer:
            shutil.copyfileobj(reader, writer, length=1 << 20)
            writer.flush()
            os.fsync(writer.fileno())
        # Lustre can deny copying filesystem-managed xattrs such as lustre.lov.
        source_stat = src.stat()
        os.utime(tmp_path, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        tmp_path.chmod(stat.S_IMODE(source_stat.st_mode))
        os.replace(tmp_path, dst)
        _fsync_dir(dst.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst


def atomic_symlink(target: str | Path, link: str | Path) -> Path:
    """Atomically create or update a symbolic link."""
    link_path = Path(link)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(link_path.parent),
        prefix=f".{link_path.name}.link-",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.unlink(missing_ok=True)
        os.symlink(str(target), tmp_path)
        os.replace(tmp_path, link_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return link_path


def open_new_file(path: Path, mode: int) -> BinaryIO:
    """Apply default ACL and umask at creation, including on a read-only input."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "wb")


@contextmanager
def staged_output(path: str | Path, *, create_mode: int | None = None) -> Iterator[Path]:
    """Yield a unique sibling temp file and atomically publish it on clean exit."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if create_mode is None:
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        os.close(fd)
        tmp_path = Path(tmp_name)
    else:
        tmp_path = target.parent / f".{target.name}.{uuid4().hex}.tmp"
        open_new_file(tmp_path, create_mode).close()
    try:
        yield tmp_path
        if tmp_path.exists():
            with tmp_path.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
            _fsync_dir(target.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@contextmanager
def file_lock(lock_path: str | Path) -> Iterator[None]:
    """Exclusive POSIX advisory lock recording holder PID inside the locked file."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(f"{os.getpid()}\n")
            handle.flush()
            yield
        finally:
            try:
                handle.seek(0)
                handle.truncate()
                handle.flush()
            except OSError:
                pass
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ContentStore:
    """Content-addressed object pool (.neptrain/store) with hardlink materialization.

    Large immutable artifacts (e.g. train.xyz, nep.txt, anchors.xyz) are stored
    once by SHA-256 and hardlinked into generation directories, avoiding 4-5x
    disk duplication on HPC filesystems.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def object_path(self, sha256: str) -> Path:
        return self.root / sha256[:2] / sha256

    def put(self, source: str | Path, *, sha256: str | None = None) -> tuple[str, Path]:
        src = Path(source)
        digest = sha256 or file_sha256(src)
        obj = self.object_path(digest)
        if obj.is_file():
            return digest, obj
        obj.parent.mkdir(parents=True, exist_ok=True)
        atomic_copy_file(src, obj)
        try:
            os.chmod(obj, 0o444)
        except OSError:
            pass
        return digest, obj

    def materialize(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        sha256: str | None = None,
        hardlink: bool = True,
    ) -> tuple[str, Path]:
        """Store source in the pool and materialize it at destination via hardlink."""
        digest, obj = self.put(source, sha256=sha256)
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if same_file(obj, dst):
                return digest, dst
        if hardlink:
            fd, tmp_name = tempfile.mkstemp(
                dir=str(dst.parent),
                prefix=f".{dst.name}.hl-",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                tmp_path.unlink(missing_ok=True)
                os.link(obj, tmp_path)
                os.replace(tmp_path, dst)
                return digest, dst
            except OSError as error:
                tmp_path.unlink(missing_ok=True)
                if error.errno not in {errno.EXDEV, errno.EMLINK, errno.EPERM, errno.EACCES}:
                    raise
        atomic_copy_file(obj, dst)
        return digest, dst


__all__ = [
    "ContentStore",
    "atomic_copy_file",
    "atomic_symlink",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "file_lock",
    "staged_output",
]
