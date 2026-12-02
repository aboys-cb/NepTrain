"""Content-addressed SHA-256 helpers and regular-file predicates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
from typing import Any


def is_regular_file(path: Path) -> bool:
    """Return True if path resolves to an existing regular file."""
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except OSError:
        return False


def same_file(left: Path, right: Path) -> bool:
    """Match paths including hard links and destinations that do not yet exist."""
    try:
        return left.samefile(right)
    except (FileNotFoundError, NotADirectoryError):
        return left.resolve() == right.resolve()


def file_sha256(path: str | Path) -> str:
    """Stream-hash a file without loading the whole artifact into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    """Return a deterministic SHA-256 hex digest for JSON-serializable metadata."""
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = ["canonical_sha256", "file_sha256", "is_regular_file", "same_file"]
