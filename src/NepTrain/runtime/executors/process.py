"""Local and SSH background-process executor with unified liveness semantics."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
from typing import Sequence

from NepTrain.config.schema import ExecutionTarget
from NepTrain.runtime.protocol import (
    ExecutionError,
    TaskHandle,
    TaskStatus,
    classify_failure_kind,
)
from NepTrain.runtime.transport import Transport


def _render_process_script(
    target: ExecutionTarget,
    worker_command: str,
    *,
    setup_script_override: str | None = None,
) -> str:
    lines = ["#!/bin/bash", "set -eo pipefail"]
    for key, val in sorted(target.environment.items()):
        lines.append(f"export {key}={shlex.quote(str(val))}")
    effective_setup = (
        setup_script_override
        if setup_script_override is not None
        else target.setup_script
    )
    if effective_setup and effective_setup != "auto":
        lines.append(f"source {shlex.quote(effective_setup)}")
    lines.append(f"exec {worker_command}")
    lines.append("")
    return "\n".join(lines)


def _pid_matches_bundle(pid: int, bundle_marker: str) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    ps = subprocess.run(
        ["ps", "-ww", "-p", str(pid), "-o", "args="],
        capture_output=True,
        text=True,
    )
    return ps.returncode == 0 and bundle_marker in ps.stdout


class ProcessExecutor:
    """Runs task bundles as detached local or remote SSH processes."""

    def __init__(self, target: ExecutionTarget, *, workflow_id: str = "default") -> None:
        self.target = target
        self.workflow_id = workflow_id
        self.transport = Transport(target)

    def launch(
        self,
        bundle_dir: Path,
        *,
        worker_command: str,
        memory_tier: int = 0,
        job_name: str | None = None,
    ) -> TaskHandle:
        local_bundle = bundle_dir.expanduser().resolve()
        deployed = self.transport.deploy_many([local_bundle], workflow_id=self.workflow_id)
        remote_bundle = deployed[local_bundle]
        setup_override: str | None = None
        if (
            self.target.is_remote
            and self.target.setup_script
            and self.target.setup_script != "auto"
            and Path(self.target.setup_script).expanduser().is_file()
        ):
            setup_content = Path(self.target.setup_script).expanduser().read_text(encoding="utf-8")
            digest = hashlib.sha256(setup_content.encode("utf-8")).hexdigest()[:12]
            setup_override = f"{remote_bundle}/.neptrain-setup-{digest}.sh"
            self.transport.upload_text(
                setup_override,
                setup_content,
                mode="0644",
            )
        script = _render_process_script(
            self.target, worker_command, setup_script_override=setup_override
        )
        submit_path = f"{remote_bundle}/submit.sh"
        self.transport.upload_text(submit_path, script, mode="0755")

        if not self.target.is_remote:
            # Archive any stale execution.json and clear stale result/pid before launch.
            exec_file = local_bundle / "execution.json"
            if exec_file.exists():
                exec_file.rename(local_bundle / f"execution.prev.{int(time.time())}.json")
            for stale_name in ("result.json", "worker.pid"):
                (local_bundle / stale_name).unlink(missing_ok=True)
            log_path = local_bundle / "worker.log"
            with log_path.open("ab") as log_f:
                proc = subprocess.Popen(
                    ["bash", str(local_bundle / "submit.sh")],
                    cwd=str(local_bundle),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            (local_bundle / "worker.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
            return TaskHandle(
                task_id=local_bundle.name,
                executor="process",
                target_name=self.target.name,
                local_bundle=str(local_bundle),
                remote_bundle=str(local_bundle),
                pid=proc.pid,
                memory_tier=memory_tier,
            )

        # Remote SSH launch: archive stale execution.json, clear stale state, invoke absolute $bundle/submit.sh.
        launch_script = """set -euo pipefail
bundle=$1
bundle=${bundle/#\\~/$HOME}
if [ -f "$bundle/execution.json" ]; then
  mv -f "$bundle/execution.json" "$bundle/execution.prev.$(date +%s).json"
fi
rm -f "$bundle/result.json" "$bundle/worker.pid"
cd "$bundle"
nohup setsid bash "$bundle/submit.sh" >> "$bundle/worker.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$bundle/worker.pid"
echo "$pid"
"""
        completed = self.transport.run_script(launch_script, remote_bundle, check=True)
        pid_text = completed.stdout.strip().splitlines()[-1].strip()
        pid = int(pid_text) if pid_text.isdigit() else None
        return TaskHandle(
            task_id=local_bundle.name,
            executor="process",
            target_name=self.target.name,
            local_bundle=str(local_bundle),
            remote_bundle=remote_bundle,
            pid=pid,
            host=self.target.host,
            memory_tier=memory_tier,
        )

    def reconcile_bundle(
        self,
        bundle_dir: Path,
        *,
        remote_bundle: str | None = None,
        memory_tier: int = 0,
    ) -> TaskHandle | None:
        """Probe whether an interrupted launch actually started or completed on the target.

        Returns an adopted ``TaskHandle`` if a live worker PID, ``execution.json``,
        or ``result.json`` is found for the bundle; returns ``None`` only when the
        target is reachable and confirmed to have no running or completed worker.
        Raises ``ExecutionError`` on transient SSH/transport failures so callers
        never double-launch a still-running remote process.
        """
        local_bundle = bundle_dir.expanduser().resolve()
        if not self.target.is_remote:
            pid: int | None = None
            pid_file = local_bundle / "worker.pid"
            if pid_file.is_file():
                text = pid_file.read_text(encoding="utf-8").strip()
                if text.isdigit():
                    pid = int(text)
            found = False
            exec_file = local_bundle / "execution.json"
            if exec_file.is_file():
                try:
                    data = json.loads(exec_file.read_text(encoding="utf-8"))
                    st = str(data.get("state", "")).upper()
                    if st in {"COMPLETED", "FAILED"}:
                        found = True
                    if pid is None and isinstance(data.get("pid"), int):
                        pid = int(data["pid"])
                except (OSError, json.JSONDecodeError):
                    found = True
            if not found and (local_bundle / "result.json").is_file():
                found = True
            if not found and pid is not None and _pid_matches_bundle(pid, str(local_bundle)):
                found = True
            if not found:
                return None
            return TaskHandle(
                task_id=local_bundle.name,
                executor="process",
                target_name=self.target.name,
                local_bundle=str(local_bundle),
                remote_bundle=str(local_bundle),
                pid=pid,
                memory_tier=memory_tier,
            )

        rb = remote_bundle or self.transport.remote_bundle_path(
            local_bundle, self.workflow_id
        )
        probe_script = """set -eo pipefail
bundle=$1
bundle=${bundle/#\\~/$HOME}
python3 - "$bundle" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

bundle = Path(sys.argv[1])
pid = None
pid_file = bundle / "worker.pid"
if pid_file.is_file():
    raw = pid_file.read_text(encoding="utf-8", errors="replace").strip()
    if raw.isdigit():
        pid = int(raw)

exec_file = bundle / "execution.json"
if exec_file.is_file():
    try:
        data = json.loads(exec_file.read_text(encoding="utf-8"))
        st = str(data.get("state", "")).upper()
        if pid is None and isinstance(data.get("pid"), int):
            pid = int(data["pid"])
        if st in {"COMPLETED", "FAILED"}:
            print(json.dumps({"found": True, "pid": pid, "reason": f"execution.json:{st}"}))
            sys.exit(0)
    except Exception:
        print(json.dumps({"found": True, "pid": pid, "reason": "execution.json:unreadable"}))
        sys.exit(0)

if (bundle / "result.json").is_file():
    print(json.dumps({"found": True, "pid": pid, "reason": "result.json"}))
    sys.exit(0)

if pid is not None:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
    if alive:
        env = os.environ.copy()
        env["COLUMNS"] = "10000"
        ps = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "args="],
            capture_output=True,
            text=True,
            env=env,
        )
        if ps.returncode == 0 and str(bundle) in ps.stdout:
            print(json.dumps({"found": True, "pid": pid, "reason": "live_pid"}))
            sys.exit(0)

print(json.dumps({"found": False, "pid": None, "reason": "absent"}))
PY
"""
        completed = self.transport.run_script(probe_script, rb, check=True)
        try:
            info = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as error:
            raise ExecutionError(
                f"invalid remote process reconcile output: {error}"
            ) from error
        if not info.get("found"):
            return None
        found_pid = info.get("pid")
        return TaskHandle(
            task_id=local_bundle.name,
            executor="process",
            target_name=self.target.name,
            local_bundle=str(local_bundle),
            remote_bundle=rb,
            pid=int(found_pid) if isinstance(found_pid, int) else None,
            host=self.target.host,
            memory_tier=memory_tier,
        )

    def inspect(self, handle: TaskHandle) -> TaskStatus:
        if handle.executor != "process":
            return TaskStatus(
                "unknown",
                f"handle belongs to executor {handle.executor!r}, not 'process'",
            )
        if not self.target.is_remote:
            bundle = Path(handle.local_bundle)
            exec_file = bundle / "execution.json"
            if exec_file.is_file():
                try:
                    data = json.loads(exec_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    return TaskStatus("failed", f"unreadable execution.json: {error}", "execution_failure")
                state = str(data.get("state", "")).upper()
                if state == "COMPLETED":
                    return TaskStatus("completed")
                if state == "FAILED":
                    detail = str(data.get("error") or "worker failed")
                    return TaskStatus("failed", detail, classify_failure_kind(detail))
                # If state == "RUNNING", fall through to OS liveness check!
            pid = handle.pid
            if pid is None and (bundle / "worker.pid").is_file():
                text = (bundle / "worker.pid").read_text(encoding="utf-8").strip()
                if text.isdigit():
                    pid = int(text)
            if pid is not None and _pid_matches_bundle(pid, str(bundle)):
                return TaskStatus("running")
            return TaskStatus("failed", "local worker exited without a result", "execution_failure")

        # Remote SSH inspect: ALWAYS verify PID liveness when execution.json says RUNNING!
        script = """set -eo pipefail
bundle=$1
bundle=${bundle/#\\~/$HOME}
if [ -f "$bundle/execution.json" ]; then
  state=$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1])).get("state","")).upper())' "$bundle/execution.json" 2>/dev/null || echo "")
  if [ "$state" = "COMPLETED" ] || [ "$state" = "FAILED" ]; then
    cat "$bundle/execution.json"
    exit 0
  fi
fi
if [ -f "$bundle/worker.pid" ]; then
  pid=$(cat "$bundle/worker.pid" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && \
     COLUMNS=10000 ps -ww -p "$pid" -o args= | grep -F -- "$bundle" >/dev/null 2>&1; then
    echo '{"state":"RUNNING"}'
    exit 0
  fi
fi
echo '{"state":"FAILED","error":"remote worker exited without a result (SIGKILL/OOM or crash)"}'
"""
        completed = self.transport.run_script(script, str(handle.remote_bundle), check=True)
        try:
            value = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise ExecutionError(f"invalid remote inspect output: {error}") from error
        state = str(value.get("state", "")).upper()
        if state == "COMPLETED":
            return TaskStatus("completed")
        if state == "RUNNING":
            return TaskStatus("running")
        detail = str(value.get("error") or "remote worker failed")
        return TaskStatus("failed", detail, classify_failure_kind(detail))

    def inspect_many(self, handles: Sequence[TaskHandle]) -> dict[str, TaskStatus]:
        return {h.task_id: self.inspect(h) for h in handles}

    def collect(self, handle: TaskHandle) -> Path:
        res = self.collect_many([handle])
        return res[handle.task_id]

    def collect_many(self, handles: Sequence[TaskHandle]) -> dict[str, Path]:
        pairs = [
            (Path(h.local_bundle), str(h.remote_bundle or h.local_bundle))
            for h in handles
        ]
        collected = self.transport.collect_many(pairs)
        return {h.task_id: collected[Path(h.local_bundle)] for h in handles}

    def cancel(self, handle: TaskHandle) -> TaskStatus:
        if handle.executor != "process":
            raise ExecutionError(
                f"cannot cancel handle owned by executor {handle.executor!r} using ProcessExecutor"
            )
        if not self.target.is_remote:
            bundle = Path(handle.local_bundle)
            pid = handle.pid
            if pid is not None and _pid_matches_bundle(pid, str(bundle)):
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            return TaskStatus("cancelled", "cancelled local process", "cancelled")

        script = """set -eo pipefail
bundle=$1
bundle=${bundle/#\\~/$HOME}
if [ -f "$bundle/worker.pid" ]; then
  pid=$(cat "$bundle/worker.pid" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && \
     COLUMNS=10000 ps -ww -p "$pid" -o args= | grep -F -- "$bundle" >/dev/null 2>&1; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  fi
fi
"""
        self.transport.run_script(script, str(handle.remote_bundle), check=False)
        return TaskStatus("cancelled", "cancelled remote process", "cancelled")

    def cancel_many(self, handles: Sequence[TaskHandle]) -> dict[str, TaskStatus]:
        return {h.task_id: self.cancel(h) for h in handles}
