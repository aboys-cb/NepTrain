"""Controller background daemon management with clean locking and graceful SIGTERM."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from NepTrain.runtime.persistence import atomic_write_text, file_lock
from .controller import WorkflowController
from .state import WorkflowError, WorkflowRunState, WorkflowState
from .workspace import WorkflowWorkspace


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _daemon_lock_owner_pid(workspace: WorkflowWorkspace) -> int | None:
    """Return the PID currently holding workspace.daemon_lock, or None if unlocked."""
    lock_path = workspace.daemon_lock
    if not lock_path.is_file():
        return None
    fd = os.open(str(lock_path), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.lseek(fd, 0, os.SEEK_SET)
            raw = os.read(fd, 64).decode("utf-8", errors="ignore").strip()
            return int(raw) if raw.isdigit() else None
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def _pid_owns_workspace(pid: int, workspace: WorkflowWorkspace) -> bool:
    """Verify PID is alive AND that THIS exact PID holds workspace.daemon_lock or cmdline."""
    if not _pid_alive(pid):
        return False
    # Authoritative kernel-lock check: verify BOTH that daemon_lock is held AND
    # that the PID stamped inside the locked file matches `pid` (zero race window!).
    owner_pid = _daemon_lock_owner_pid(workspace)
    if owner_pid is not None:
        return owner_pid == pid
    ps = subprocess.run(
        ["ps", "-ww", "-p", str(pid), "-o", "args="],
        capture_output=True,
        text=True,
    )
    if ps.returncode != 0:
        return False
    cmdline = ps.stdout.strip()
    return "workflow-controller" in cmdline and str(workspace.root) in cmdline


def read_controller_pid(workspace: WorkflowWorkspace) -> int | None:
    if not workspace.controller_pid.is_file():
        return None
    text = workspace.controller_pid.read_text(encoding="utf-8").strip()
    if not text.isdigit():
        return None
    pid = int(text)
    return pid if _pid_owns_workspace(pid, workspace) else None


def is_controller_running(workspace: WorkflowWorkspace) -> bool:
    return read_controller_pid(workspace) is not None


def run_controller_foreground(workspace: WorkflowWorkspace, start_event: str | None = None, *, poll_interval: float | None = None) -> WorkflowState:
    """Acquire daemon lock first, write PID, handle SIGTERM cleanly, and run controller."""
    stop_event = threading.Event()

    def _on_signal(_signum, _frame) -> None:
        stop_event.set()

    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)
    try:
        with file_lock(workspace.daemon_lock):
            atomic_write_text(workspace.controller_pid, f"{os.getpid()}\n")
            try:
                controller = WorkflowController(workspace)
                def requested_by_cli() -> bool:
                    try:
                        return workspace.stop_request.read_text().strip() == str(os.getpid())
                    except FileNotFoundError:
                        return False

                return controller.run_until_stop(should_stop=stop_event.is_set, stop_requested=requested_by_cli,
                                                 start_event=start_event, poll_interval=poll_interval)
            finally:
                workspace.controller_pid.unlink(missing_ok=True)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def spawn_controller_background(workspace: WorkflowWorkspace, start_event: str | None = None, *, poll_interval: float | None = None) -> int:
    """Spawn a detached background controller process and verify it started."""
    if is_controller_running(workspace):
        pid = read_controller_pid(workspace)
        raise WorkflowError(f"workflow controller is already running (pid {pid})")
    workspace.logs_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "NepTrain.cli.cli",
        "workflow-controller",
        str(workspace.root),
    ]
    if start_event is not None:
        cmd.extend(["--start-event", start_event])
    with workspace.controller_log.open("ab") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workspace.root),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    # Wait briefly for either PID file OR fast clean completion (fixes fast-completion false error!).
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            if rc == 0:
                return proc.pid
            raise WorkflowError(
                f"controller exited immediately with code {rc}; inspect {workspace.controller_log}"
            )
        if workspace.controller_pid.is_file():
            return proc.pid
        time.sleep(0.1)
    return proc.pid


def stop_controller_process(workspace: WorkflowWorkspace, *, grace_seconds: float = 30.0) -> bool:
    """Send SIGTERM and wait gracefully; only escalate to SIGKILL after grace_seconds."""
    pid = read_controller_pid(workspace)
    if pid is None:
        workspace.controller_pid.unlink(missing_ok=True)
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        workspace.controller_pid.unlink(missing_ok=True)
        return False
    deadline = time.monotonic() + max(1.0, float(grace_seconds))
    while time.monotonic() < deadline:
        if not _pid_owns_workspace(pid, workspace):
            workspace.controller_pid.unlink(missing_ok=True)
            return True
        time.sleep(0.2)
    if _pid_owns_workspace(pid, workspace):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    workspace.controller_pid.unlink(missing_ok=True)
    return True
