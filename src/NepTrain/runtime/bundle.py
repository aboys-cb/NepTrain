"""Content-addressed task bundles, worker execution descriptors, and result verification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

from .content_addressing import canonical_sha256, file_sha256
from .persistence import _fsync_dir, atomic_copy_file, atomic_write_json, json_bytes, open_new_file
from .protocol import PermanentExecutionError


BUNDLE_PROTOCOL = "neptrain.task-bundle.v5"
RESULT_PROTOCOL = "neptrain.task-result.v5"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class TaskBundle:
    task_id: str
    bundle_dir: Path
    descriptor_sha256: str
    descriptor: dict[str, Any]


@dataclass(frozen=True)
class SharedBundleInput:
    """Read-only snapshot reused by multiple task bundles during one preparation pass."""

    path: Path
    filename: str
    sha256: str
    size: int

    @classmethod
    def from_published(cls, path: Path) -> SharedBundleInput | Path:
        """Share immutable published artifacts. Writable inputs keep normal copy semantics."""
        src = path.resolve()
        st = src.stat()
        if st.st_mode & 0o222:
            return src
        return cls(src, src.name, file_sha256(src), st.st_size)

    @classmethod
    def snapshot(cls, source: str | Path, destination: Path) -> SharedBundleInput:
        src = Path(source).expanduser().resolve()
        if not src.is_file():
            raise PermanentExecutionError(f"shared task input does not exist: {src}")
        with src.open("rb") as reader, open_new_file(destination, 0o444) as writer:
            shutil.copyfileobj(reader, writer, 1 << 20)
        return cls(destination, src.name, file_sha256(destination), destination.stat().st_size)


def build_task_bundle(
    tasks_root: str | Path,
    *,
    kind: str,
    payload: Mapping[str, Any],
    input_files: Mapping[str, str | Path | SharedBundleInput],
    extra_id_seed: Mapping[str, Any] | None = None,
    recoverable: bool = False,
) -> TaskBundle:
    """Create or reuse a verified content-addressed task bundle.

    Temp directories are always cleaned up on failure so no orphaned
    ``.building-*`` directories ever leak.
    """
    root = Path(tasks_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    staged_inputs: dict[str, dict[str, Any]] = {}
    resolved_sources: dict[str, Path | SharedBundleInput] = {}
    for logical_name, raw_source in sorted(input_files.items()):
        if isinstance(raw_source, SharedBundleInput):
            src = raw_source
            filename, digest, size = src.filename, src.sha256, src.size
        else:
            src = Path(raw_source).expanduser().resolve()
            if not src.is_file():
                raise PermanentExecutionError(
                    f"task input {logical_name!r} does not exist: {src}"
                )
            filename, digest, size = src.name, file_sha256(src), src.stat().st_size
        staged_inputs[logical_name] = {
            "path": f"inputs/{logical_name}",
            "filename": filename,
            "sha256": digest,
            "size": size,
        }
        resolved_sources[logical_name] = src

    identity_payload = {
        "protocol": BUNDLE_PROTOCOL,
        "kind": kind,
        "payload": payload,
        "inputs": staged_inputs,
        **({"extra": dict(extra_id_seed)} if extra_id_seed else {}),
    }
    task_id = f"{kind}-{canonical_sha256(identity_payload)[:16]}"
    descriptor = {
        "protocol": BUNDLE_PROTOCOL,
        "task_id": task_id,
        "kind": kind,
        "payload": dict(payload),
        "inputs": staged_inputs,
    }
    final_dir = root / task_id
    if final_dir.is_dir():
        try:
            existing = verify_task_bundle(final_dir)
            if canonical_sha256(existing) == canonical_sha256(descriptor):
                return TaskBundle(
                    task_id=task_id,
                    bundle_dir=final_dir,
                    descriptor_sha256=file_sha256(final_dir / "task.json"),
                    descriptor=existing,
                )
        except PermanentExecutionError:
            pass
        quarantine = root / f".damaged-{task_id}-{int(datetime.now().timestamp())}"
        shutil.move(str(final_dir), str(quarantine))

    staging = Path(tempfile.mkdtemp(prefix=f".building-{task_id}-", dir=root))
    tmp_dir = staging / "bundle" if recoverable else staging
    try:
        if recoverable:
            tmp_dir.mkdir(mode=0o755)
        (tmp_dir / "inputs").mkdir(mode=0o755 if recoverable else 0o777, parents=True, exist_ok=True)
        (tmp_dir / "output").mkdir(parents=True, exist_ok=True)
        for logical_name, src in resolved_sources.items():
            rel = staged_inputs[logical_name]["path"]
            dst = tmp_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(src, SharedBundleInput):
                try:
                    os.link(src.path, dst)
                except OSError as error:
                    if error.errno not in {
                        errno.EXDEV, errno.EMLINK, errno.EPERM, errno.EACCES, errno.ENOTSUP,
                    }:
                        raise
                else:
                    if not recoverable:
                        with dst.open("rb") as reader:
                            os.fsync(reader.fileno())
                        _fsync_dir(dst.parent)
                    continue
                src = src.path
            if recoverable:
                with src.open("rb") as reader, open_new_file(dst, 0o444) as writer:
                    shutil.copyfileobj(reader, writer, 1 << 20)
            else:
                atomic_copy_file(src, dst)
        if recoverable:
            # This directory is unpublished. The stage checkpoint covers storage loss.
            with open_new_file(tmp_dir / "task.json", 0o644) as writer:
                writer.write(json_bytes(descriptor))
        else:
            atomic_write_json(tmp_dir / "task.json", descriptor)
        try:
            tmp_dir.replace(final_dir)
        except OSError:
            # Another concurrent process may have raced to create the identical content-addressed dir.
            if final_dir.is_dir():
                verify_task_bundle(final_dir)
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    return TaskBundle(
        task_id=task_id,
        bundle_dir=final_dir,
        descriptor_sha256=file_sha256(final_dir / "task.json"),
        descriptor=descriptor,
    )


def verify_task_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify task.json and all declared input file hashes."""
    root = Path(bundle_dir)
    task_file = root / "task.json"
    if not task_file.is_file():
        raise PermanentExecutionError(f"task descriptor missing: {task_file}")
    try:
        descriptor = json.loads(task_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PermanentExecutionError(f"unreadable task descriptor {task_file}: {error}") from error
    if not isinstance(descriptor, dict) or descriptor.get("protocol") != BUNDLE_PROTOCOL:
        raise PermanentExecutionError(f"unsupported task descriptor protocol in {task_file}")
    for logical_name, meta in (descriptor.get("inputs") or {}).items():
        path = root / str(meta["path"])
        if not path.is_file():
            raise PermanentExecutionError(f"task input missing: {logical_name} ({path})")
        if file_sha256(path) != meta["sha256"]:
            raise PermanentExecutionError(f"task input checksum mismatch: {logical_name}")
    return descriptor


def write_execution_state(
    bundle_dir: str | Path,
    state: str,
    *,
    error: str | None = None,
    pid: int | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "state": state,
        "updated_at": _utc_now(),
    }
    if pid is not None:
        payload["pid"] = int(pid)
    if error:
        payload["error"] = str(error)
    return atomic_write_json(Path(bundle_dir) / "execution.json", payload)


def write_task_result(
    bundle_dir: str | Path,
    *,
    task_id: str,
    artifacts: Mapping[str, str | Path],
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Write result.json with relative output paths and SHA-256 digests."""
    root = Path(bundle_dir).resolve()
    records: dict[str, dict[str, Any]] = {}
    for logical_name, raw_path in sorted(artifacts.items()):
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise PermanentExecutionError(
                f"declared output artifact {logical_name!r} is missing: {path}"
            )
        try:
            rel = str(path.relative_to(root))
        except ValueError as error:
            raise PermanentExecutionError(
                f"artifact {logical_name!r} must reside inside bundle {root}: {path}"
            ) from error
        records[logical_name] = {
            "path": rel,
            "filename": path.name,
            "sha256": file_sha256(path),
            "size": path.stat().st_size,
        }
    result = {
        "protocol": RESULT_PROTOCOL,
        "task_id": task_id,
        "completed_at": _utc_now(),
        "artifacts": records,
        "metrics": dict(metrics or {}),
    }
    return atomic_write_json(root / "result.json", result)


def load_task_result(bundle_dir: str | Path) -> tuple[dict[str, Any], dict[str, Path]]:
    """Load and SHA-256 verify result.json and all declared output artifacts."""
    root = Path(bundle_dir).resolve()
    result_file = root / "result.json"
    if not result_file.is_file():
        raise PermanentExecutionError(f"task result missing: {result_file}")
    try:
        data = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PermanentExecutionError(f"unreadable task result {result_file}: {error}") from error
    if not isinstance(data, dict) or data.get("protocol") != RESULT_PROTOCOL:
        raise PermanentExecutionError(f"unsupported task result protocol in {result_file}")
    artifacts: dict[str, Path] = {}
    for name, meta in (data.get("artifacts") or {}).items():
        path = (root / str(meta["path"])).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise PermanentExecutionError(
                f"artifact {name!r} escapes bundle root: {path}"
            ) from error
        if not path.is_file():
            raise PermanentExecutionError(f"artifact {name!r} missing: {path}")
        if file_sha256(path) != meta["sha256"]:
            raise PermanentExecutionError(f"artifact {name!r} checksum mismatch: {path}")
        artifacts[name] = path
    return data, artifacts
