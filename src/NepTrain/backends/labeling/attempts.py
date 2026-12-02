"""Shared attempt-directory policy for native DFT backends."""

from __future__ import annotations

from pathlib import Path


def _create_retry_dir(parent: Path) -> Path:
    attempt = 2
    while True:
        directory = parent / f"retry-{attempt:04d}"
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            attempt += 1


def new_attempt_directory(
    work_dir: Path,
    index: int,
    formula: str,
    *,
    flat_single_case: bool = False,
) -> Path:
    """Return a fresh directory atomically without TOCTOU races."""

    if flat_single_case:
        work_dir.mkdir(parents=True, exist_ok=True)
        visible_entries = (
            entry for entry in work_dir.iterdir() if not entry.name.startswith(".")
        )
        if next(visible_entries, None) is None:
            return work_dir
        return _create_retry_dir(work_dir)

    case_root = work_dir / f"{index:06d}-{formula}"
    try:
        case_root.mkdir(parents=True)
        return case_root
    except FileExistsError:
        pass
    return _create_retry_dir(case_root)


__all__ = ["new_attempt_directory"]
