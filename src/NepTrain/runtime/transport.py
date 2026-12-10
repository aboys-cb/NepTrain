"""Unified local and SSH transport with ControlMaster recovery and manifest-only collection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
from typing import Mapping, Sequence

from NepTrain.config.schema import ExecutionTarget
from .bundle import load_task_result, verify_task_bundle
from .content_addressing import file_sha256
from .persistence import atomic_copy_file
from .protocol import ExecutionError, PermanentExecutionError


_SSH_CONTROL_LOCK = threading.Lock()
_SSH_CONTROL_DIR: Path | None = None


def _ssh_control_dir() -> Path:
    global _SSH_CONTROL_DIR
    with _SSH_CONTROL_LOCK:
        if _SSH_CONTROL_DIR is None or not _SSH_CONTROL_DIR.is_dir():
            _SSH_CONTROL_DIR = Path(tempfile.mkdtemp(prefix="neptrain-ssh-", dir="/tmp" if os.name == "posix" else None))
            os.chmod(_SSH_CONTROL_DIR, 0o700)
        return _SSH_CONTROL_DIR


def _reset_ssh_control_dir() -> Path:
    global _SSH_CONTROL_DIR
    with _SSH_CONTROL_LOCK:
        _SSH_CONTROL_DIR = Path(tempfile.mkdtemp(prefix="neptrain-ssh-", dir="/tmp" if os.name == "posix" else None))
        os.chmod(_SSH_CONTROL_DIR, 0o700)
        return _SSH_CONTROL_DIR


def _is_missing_control_dir_error(text: str) -> bool:
    lower = text.lower()
    return "controlpath" in lower and ("no such file" in lower or "could not create" in lower)


def _safe_extract_path(root: Path, member_name: str) -> Path:
    candidate = (root / member_name).resolve()
    root_resolved = root.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as error:
        raise ExecutionError(f"archive member escapes target directory: {member_name}") from error
    return candidate


class Transport:
    """Executes commands and transfers bundles for local or SSH execution targets."""

    def __init__(self, target: ExecutionTarget) -> None:
        self.target = target

    @property
    def is_remote(self) -> bool:
        return self.target.is_remote

    def _ssh_base_args(self) -> list[str]:
        control = _ssh_control_dir() / "cm-%C"
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=600",
            "-o",
            f"ControlPath={control}",
        ]

    def _scp_base_args(self) -> list[str]:
        control = _ssh_control_dir() / "cm-%C"
        return [
            "scp",
            "-q",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=600",
            "-o",
            f"ControlPath={control}",
        ]

    def run(
        self,
        command: Sequence[str] | str,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int = 120,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run a command locally or over SSH with unified ControlMaster recovery."""
        if not self.is_remote:
            full_env = {**os.environ, **(dict(env) if env else {})}
            shell = isinstance(command, str)
            completed = subprocess.run(
                command,
                shell=shell,
                cwd=str(cwd) if cwd else None,
                env=full_env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if check and completed.returncode != 0:
                raise ExecutionError(
                    (completed.stderr or completed.stdout or f"command exited {completed.returncode}").strip()
                )
            return completed

        remote_cmd = (
            command
            if isinstance(command, str)
            else " ".join(shlex.quote(str(arg)) for arg in command)
        )
        for attempt in range(2):
            argv = [*self._ssh_base_args(), str(self.target.host), remote_cmd]
            try:
                completed = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as error:
                raise ExecutionError(f"SSH command timed out after {timeout}s on {self.target.host}") from error
            if (
                completed.returncode == 255
                and attempt == 0
                and _is_missing_control_dir_error(completed.stderr)
            ):
                _reset_ssh_control_dir()
                continue
            if completed.returncode == 255:
                raise ExecutionError(
                    f"SSH transport failure on {self.target.host}: {(completed.stderr or completed.stdout).strip()}"
                )
            if check and completed.returncode != 0:
                raise ExecutionError(
                    (completed.stderr or completed.stdout or f"remote command exited {completed.returncode}").strip()
                )
            return completed
        raise ExecutionError(f"SSH command failed on {self.target.host}")

    def run_script(
        self,
        script: str,
        *args: str,
        timeout: int = 120,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Execute a bash script cleanly via stdin with positional arguments."""
        if not self.is_remote:
            try:
                completed = subprocess.run(
                    ["bash", "-s", "--", *args],
                    input=script,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                raise ExecutionError(f"Local script timed out after {timeout}s") from None
            if check and completed.returncode != 0:
                raise ExecutionError((completed.stderr or completed.stdout).strip())
            return completed

        remote_cmd = "bash -s -- " + " ".join(shlex.quote(str(a)) for a in args)
        for attempt in range(2):
            argv = [*self._ssh_base_args(), str(self.target.host), remote_cmd]
            try:
                completed = subprocess.run(
                    argv,
                    input=script,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as error:
                raise ExecutionError(f"SSH script timed out after {timeout}s on {self.target.host}") from error
            if (
                completed.returncode == 255
                and attempt == 0
                and _is_missing_control_dir_error(completed.stderr)
            ):
                _reset_ssh_control_dir()
                continue
            if completed.returncode == 255:
                raise ExecutionError(
                    f"SSH transport failure on {self.target.host}: {(completed.stderr or completed.stdout).strip()}"
                )
            if check and completed.returncode != 0:
                raise ExecutionError((completed.stderr or completed.stdout).strip())
            return completed
        raise ExecutionError(f"SSH script failed on {self.target.host}")

    def copy(self, source: str, destination: str, *, timeout: int = 600) -> None:
        """Copy a file via scp with ControlMaster recovery."""
        for attempt in range(2):
            argv = [*self._scp_base_args(), source, destination]
            try:
                completed = subprocess.run(
                    argv, capture_output=True, text=True, timeout=timeout
                )
            except subprocess.TimeoutExpired as error:
                raise ExecutionError(f"SCP timed out after {timeout}s") from error
            if (
                completed.returncode != 0
                and attempt == 0
                and _is_missing_control_dir_error(completed.stderr)
            ):
                _reset_ssh_control_dir()
                continue
            if completed.returncode != 0:
                raise ExecutionError(
                    f"SCP failed ({source} -> {destination}): {(completed.stderr or completed.stdout).strip()}"
                )
            return

    def remote_bundle_path(self, local_bundle: Path, workflow_id: str) -> str:
        if not self.is_remote:
            return str(local_bundle.resolve())
        base = self.target.work_root or "~/.neptrain-remote"
        return f"{base.rstrip('/')}/{workflow_id}/tasks/{local_bundle.name}"

    def deploy_many(
        self,
        bundles: Sequence[Path],
        *,
        workflow_id: str,
    ) -> dict[Path, str]:
        """Deploy one or more immutable task bundles cleanly.

        Fixes:
        - Per-bundle stale-aware locking (TTL 300s) so crashes never wedge deploy.
        - Only uploads and replaces bundles that are actually missing/corrupted on
          the remote host (never overwrites intact sibling bundles).
        - Immutable bundles do not carry mutable ``submit.sh``; launcher scripts
          are uploaded separately via ``upload_text``.
        """
        if not self.is_remote:
            return {b: str(b.resolve()) for b in bundles}

        mapping = {b: self.remote_bundle_path(b, workflow_id) for b in bundles}
        expected = {
            b.name: file_sha256(b / "task.json") for b in bundles
        }
        # Step 1: check which bundles are already intact on remote host.
        check_script = """set -euo pipefail
for spec in "$@"; do
  name=${spec%%=*}
  rest=${spec#*=}
  rpath=${rest%%|*}
  want=${rest#*|}
  rpath=${rpath/#\\~/$HOME}
  if [ -f "$rpath/task.json" ]; then
    got=$(sha256sum "$rpath/task.json" | awk '{print $1}')
    if [ "$got" = "$want" ]; then
      echo "OK $name $rpath"
      continue
    fi
  fi
  echo "MISSING $name $rpath"
done
"""
        specs = [f"{b.name}={mapping[b]}|{expected[b.name]}" for b in bundles]
        checked = self.run_script(check_script, *specs, check=True)
        resolved_remote: dict[str, str] = {}
        missing: list[Path] = []
        by_name = {b.name: b for b in bundles}
        for line in checked.stdout.splitlines():
            parts = line.split(maxsplit=2)
            if len(parts) != 3:
                continue
            status, name, rpath = parts
            resolved_remote[name] = rpath
            if status != "OK":
                missing.append(by_name[name])

        if not missing:
            return {b: resolved_remote.get(b.name, mapping[b]) for b in bundles}

        # Step 2: tar + upload ONLY missing bundles.
        with tempfile.TemporaryDirectory(prefix="neptrain-deploy-") as tmp:
            archive_path = Path(tmp) / "bundles.tar.gz"
            with tarfile.open(archive_path, "w:gz") as tar:
                for b in missing:
                    verify_task_bundle(b)
                    tar.add(b / "task.json", arcname=f"{b.name}/task.json")
                    if (b / "inputs").is_dir():
                        tar.add(b / "inputs", arcname=f"{b.name}/inputs")
            remote_tmp = f"/tmp/neptrain-deploy-{os.getpid()}-{int(os.times().elapsed * 1000)}.tar.gz"
            self.copy(str(archive_path), f"{self.target.host}:{remote_tmp}")

            install_script = """set -euo pipefail
archive=$1
shift
stage=$(mktemp -d)
cleanup() { rm -rf "$stage" "$archive"; }
trap cleanup EXIT
tar -xzf "$archive" -C "$stage"
now=$(date +%s)
for spec in "$@"; do
  name=${spec%%=*}
  rpath=${spec#*=}
  rpath=${rpath/#\\~/$HOME}
  parent=$(dirname "$rpath")
  mkdir -p "$parent"
  lock="$parent/.$name.deploy.lock"
  # Break stale lock older than 300s (fixes permanent wedge on remote SIGKILL).
  if [ -d "$lock" ]; then
    mtime=$(stat -c %Y "$lock" 2>/dev/null || stat -f %m "$lock" 2>/dev/null || echo "$now")
    if [ $((now - mtime)) -gt 300 ]; then
      rm -rf "$lock"
    fi
  fi
  if ! mkdir "$lock" 2>/dev/null; then
    echo "deploy lock busy for $rpath" >&2
    exit 75
  fi
  if [ -e "$rpath" ]; then
    mv -- "$rpath" "$rpath.incomplete.$$"
  fi
  mv -- "$stage/$name" "$rpath"
  mkdir -p "$rpath/output"
  rmdir "$lock" 2>/dev/null || true
  echo "INSTALLED $name $rpath"
done
"""
            install_specs = [f"{b.name}={mapping[b]}" for b in missing]
            installed = self.run_script(install_script, remote_tmp, *install_specs, timeout=600, check=True)
            for line in installed.stdout.splitlines():
                parts = line.split(maxsplit=2)
                if len(parts) == 3 and parts[0] == "INSTALLED":
                    resolved_remote[parts[1]] = parts[2]
        return {b: resolved_remote.get(b.name, mapping[b]) for b in bundles}

    def upload_text(self, remote_path: str, content: str, *, mode: str = "0644") -> None:
        """Atomically write a small text/script file (e.g. submit.sh) on the target."""
        if not self.is_remote:
            target = Path(remote_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            os.chmod(target, int(mode, 8))
            return
        script = f"""set -euo pipefail
dest=$1
dest=${{dest/#\\~/$HOME}}
mkdir -p "$(dirname "$dest")"
tmp="$dest.tmp.$$"
cat > "$tmp"
chmod {mode} "$tmp"
mv -f "$tmp" "$dest"
"""
        # Pass the fixed write script as an argument to `bash -c` so uploaded content
        # on stdin is ONLY read as raw data by `cat > "$tmp"` and NEVER executed.
        remote_cmd = f"bash -c {shlex.quote(script)} _ {shlex.quote(remote_path)}"
        for attempt in range(2):
            argv = [*self._ssh_base_args(), str(self.target.host), remote_cmd]
            completed = subprocess.run(
                argv, input=content, capture_output=True, text=True, timeout=60
            )
            if (
                completed.returncode == 255
                and attempt == 0
                and _is_missing_control_dir_error(completed.stderr)
            ):
                _reset_ssh_control_dir()
                continue
            if completed.returncode != 0:
                raise ExecutionError(
                    f"failed to upload {remote_path}: {(completed.stderr or completed.stdout).strip()}"
                )
            return

    def collect_many(
        self,
        pairs: Sequence[tuple[Path, str]],
    ) -> dict[Path, Path]:
        """Collect result.json, execution.json, and ONLY manifest-declared artifacts.

        Fixes:
        - Never copies entire scratch output/ directories (avoids WAVECAR/CHGCAR bloat
          and symlink errors).
        - Handles stages with zero file artifacts cleanly without crashing.
        """
        if not self.is_remote:
            out: dict[Path, Path] = {}
            for local_bundle, _ in pairs:
                load_task_result(local_bundle)
                out[local_bundle] = local_bundle
            return out

        with tempfile.TemporaryDirectory(prefix="neptrain-collect-") as tmp:
            remote_archive = f"/tmp/neptrain-collect-{os.getpid()}-{int(os.times().elapsed * 1000)}.tar.gz"
            local_archive = Path(tmp) / "results.tar.gz"

            # Package only execution.json, result.json, and artifacts listed in result.json.
            pack_script = """set -euo pipefail
archive=$1
shift
stage=$(mktemp -d)
cleanup() { rm -rf "$stage"; }
trap cleanup EXIT
python3 - "$stage" "$@" <<'PY'
import json, os, shutil, sys
from pathlib import Path

stage = Path(sys.argv[1])
for raw in sys.argv[2:]:
    bundle = Path(os.path.expanduser(raw)).resolve()
    dest = stage / bundle.name
    dest.mkdir(parents=True, exist_ok=True)
    for meta in ("execution.json", "result.json"):
        src = bundle / meta
        if src.is_file():
            shutil.copy2(src, dest / meta)
    res_path = bundle / "result.json"
    if not res_path.is_file():
        continue
    res = json.loads(res_path.read_text(encoding="utf-8"))
    for item in (res.get("artifacts") or {}).values():
        rel = Path(str(item["path"]))
        src = (bundle / rel).resolve()
        src.relative_to(bundle)
        if src.is_file():
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
PY
tar -czf "$archive" -C "$stage" .
"""
            remote_paths = [r for _, r in pairs]
            self.run_script(pack_script, remote_archive, *remote_paths, timeout=600, check=True)
            try:
                self.copy(f"{self.target.host}:{remote_archive}", str(local_archive))
            finally:
                self.run(["rm", "-f", remote_archive], check=False, timeout=30)

            extract_root = Path(tmp) / "extracted"
            extract_root.mkdir()
            with tarfile.open(local_archive, "r:gz") as tar:
                for member in tar.getmembers():
                    target = _safe_extract_path(extract_root, member.name)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        stream = tar.extractfile(member)
                        if stream is None:
                            raise ExecutionError(f"unreadable archive member: {member.name}")
                        with target.open("wb") as out_f:
                            shutil.copyfileobj(stream, out_f)
                    else:
                        raise ExecutionError(
                            f"unsupported archive member in collected results: {member.name}"
                        )

            results: dict[Path, Path] = {}
            for local_bundle, _ in pairs:
                src_dir = extract_root / local_bundle.name
                if not (src_dir / "result.json").is_file():
                    raise PermanentExecutionError(
                        f"remote result.json missing for {local_bundle.name}"
                    )
                for item in src_dir.rglob("*"):
                    if item.is_file():
                        rel = item.relative_to(src_dir)
                        atomic_copy_file(item, local_bundle / rel)
                load_task_result(local_bundle)
                results[local_bundle] = local_bundle
            return results
