"""Unified Slurm scheduler shared by workflows and manual tasks.

Fixes:
- Proper quoting of SBATCH --output / --job-name (handles spaces in paths).
- Distinguishes int seconds vs Slurm string minutes in normalized_time_limit.
- Expands collapsed sacct array ranges like ``123_[2-5]``.
- Distinguishes permanent QOS/resource errors from transient submit throttling.
- Reads real execution.json JSON (never grep) so failed errors are never lost
  or misclassified as COMPLETED.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
from typing import Any, Mapping, Sequence

from NepTrain.config.schema import ExecutionTarget
from .protocol import (
    ExecutionError,
    PermanentExecutionError,
    SubmissionDeferred,
    TaskStatus,
    classify_failure_kind,
)
from .transport import Transport


_THROTTLE_PATTERNS = (
    "qosmaxjobsperuserlimit",
    "qosmaxsubmitjobperuserlimit",
    "maxjobsperuser",
    "maxsubmitjobs",
    "socket timed out",
    "temporarily unable to accept",
    "slurm temporarily unable",
    "try again",
)

_PERMANENT_QOS_PATTERNS = (
    "qosmaxwalldurationperjoblimit",
    "qosmaxgresperjob",
    "qosmaxcpusperjob",
    "qosmaxmemperjob",
    "invalid partition",
    "invalid account",
    "invalid qos",
    "requested node configuration is not available",
)

_ARRAY_RANGE_RE = re.compile(r"^(\d+)_\[([^\]]+)\]$")


def normalized_time_limit(value: int | str | None) -> str | None:
    """Format Slurm --time; int is seconds, string is passed cleanly as Slurm syntax."""
    if value is None:
        return None
    if type(value) is int:
        if value <= 0:
            raise ValueError("Slurm time limit must be positive")
        hours, rem = divmod(value, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    text = str(value).strip()
    if not text:
        return None
    return text


def render_sbatch_script(
    target: ExecutionTarget,
    *,
    job_name: str,
    log_path: str,
    body: str,
    memory_tier: int = 0,
    array_spec: str | None = None,
    setup_script_override: str | None = None,
    packed: bool = False,
) -> str:
    """Render a safe, properly quoted Slurm submission script."""
    lines = ["#!/bin/bash"]
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_name)[:64] or "neptrain"
    lines.append(f"#SBATCH --job-name={shlex.quote(safe_name)}")
    lines.append(f"#SBATCH --output={shlex.quote(log_path)}")
    if target.partition:
        lines.append(f"#SBATCH --partition={shlex.quote(target.partition)}")
    if target.qos:
        lines.append(f"#SBATCH --qos={shlex.quote(target.qos)}")
    time_limit = normalized_time_limit(target.time)
    if time_limit:
        lines.append(f"#SBATCH --time={shlex.quote(time_limit)}")
    if target.cpus_per_task:
        lines.append(f"#SBATCH --cpus-per-task={int(target.cpus_per_task)}")
    if target.gpus_per_node is not None and target.gpus_per_node > 0:
        lines.append(f"#SBATCH --gpus-per-node={int(target.gpus_per_node)}")
    if target.mpi_ranks and not packed:
        lines.append(f"#SBATCH --ntasks={int(target.mpi_ranks)}")
    if target.memory_ladder:
        tier_idx = min(max(0, int(memory_tier)), len(target.memory_ladder) - 1)
        lines.append(f"#SBATCH --mem={shlex.quote(target.memory_ladder[tier_idx])}")
    if array_spec:
        lines.append(f"#SBATCH --array={shlex.quote(array_spec)}")
    for directive in target.directives:
        text = directive.strip()
        if text:
            lines.append(text if text.startswith("#SBATCH") else f"#SBATCH {text}")

    lines.append("")
    lines.append("set -eo pipefail")
    for key, val in sorted(target.environment.items()):
        lines.append(f"export {key}={shlex.quote(str(val))}")
    effective_setup = (
        setup_script_override
        if setup_script_override is not None
        else target.setup_script
    )
    if effective_setup and effective_setup != "auto":
        lines.append(f"source {shlex.quote(effective_setup)}")
    lines.append(body.rstrip())
    lines.append("")
    return "\n".join(lines)


def classify_sbatch_error(stderr: str) -> Exception:
    """Distinguish transient Slurm throttling from permanent policy/config rejection."""
    lower = stderr.lower()
    if any(pat in lower for pat in _PERMANENT_QOS_PATTERNS):
        return PermanentExecutionError(f"Slurm rejected submission permanently: {stderr.strip()}")
    if any(pat in lower for pat in _THROTTLE_PATTERNS):
        return SubmissionDeferred(f"Slurm throttled submission: {stderr.strip()}")
    return ExecutionError(f"sbatch failed: {stderr.strip()}")


def expand_slurm_job_ids(raw_job_id: str) -> list[str]:
    """Expand collapsed Slurm array IDs like ``123_[2-4,7]`` into individual IDs."""
    text = raw_job_id.strip().split(".", 1)[0]
    match = _ARRAY_RANGE_RE.match(text)
    if not match:
        return [text]
    base, spec = match.group(1), match.group(2)
    expanded: list[str] = []
    for part in spec.split(","):
        part = part.split("%", 1)[0].strip()
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            # Cap sanity expansion for huge synthetic ranges.
            if hi - lo <= 10000:
                expanded.extend(f"{base}_{i}" for i in range(lo, hi + 1))
        elif part.isdigit():
            expanded.append(f"{base}_{int(part)}")
    return expanded or [text]


def _map_slurm_state(raw_state: str, detail: str = "") -> TaskStatus:
    state = raw_state.strip().split()[0].upper() if raw_state else ""
    if state in {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "RESIZING"}:
        return TaskStatus("running", detail or state)
    if state == "COMPLETED":
        return TaskStatus("completed", detail)
    if state.startswith("CANCEL"):
        return TaskStatus("cancelled", detail or state, "cancelled")
    if state == "TIMEOUT":
        return TaskStatus("failed", detail or "Slurm job timed out", "timeout")
    if state == "OUT_OF_MEMORY":
        return TaskStatus("failed", detail or "Slurm job out of memory", "out_of_memory")
    if state in {"FAILED", "BOOT_FAIL", "DEADLINE", "NODE_FAIL", "PREEMPTED"}:
        msg = detail or f"Slurm job ended in state {state}"
        return TaskStatus("failed", msg, classify_failure_kind(msg))
    return TaskStatus("unknown", detail or state)


class SlurmScheduler:
    """Unified batched Slurm submit/inspect/cancel engine for local & SSH targets."""

    def __init__(self, transport: Transport) -> None:
        self.transport = transport

    def submit(self, script_path: str) -> str:
        completed = self.transport.run(
            ["sbatch", "--parsable", script_path],
            check=False,
            timeout=120,
        )
        if completed.returncode != 0:
            raise classify_sbatch_error(completed.stderr or completed.stdout)
        job_id = completed.stdout.strip().splitlines()[-1].split(";", 1)[0].strip()
        if not job_id or not job_id[0].isdigit():
            raise ExecutionError(f"unexpected sbatch --parsable output: {completed.stdout!r}")
        return job_id

    def inspect_many(
        self,
        entries: Sequence[tuple[str, str, str]],  # (task_id, job_id, bundle_path)
    ) -> dict[str, TaskStatus]:
        """Batch-inspect execution.json + squeue + sacct in ONE call (local or remote).

        Never uses grep on execution.json and properly raises ExecutionError if
        both squeue and sacct fail at the scheduler/transport level.
        """
        if not entries:
            return {}
        script = """set -euo pipefail
python3 - "$@" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

items = []
for raw in sys.argv[1:]:
    tid, jid, bpath = raw.split("|", 2)
    items.append((tid, jid, os.path.expanduser(bpath)))

out = {"exec": {}, "squeue": {}, "sacct": {}, "scheduler_error": None}
for tid, jid, bpath in items:
    ef = Path(bpath) / "execution.json"
    try:
        record = json.loads(ef.read_text(encoding="utf-8"))
        if isinstance(record, dict):
            out["exec"][tid] = record
    except FileNotFoundError:
        pass
    except OSError as e:
        sys.exit(f"cannot read execution state: {e}")
    except (UnicodeError, ValueError) as e:
        out["exec"][tid] = {"state": "FAILED", "error": f"unreadable execution.json: {e}"}

jids = sorted({jid for _, jid, _ in items if jid})
if jids:
    sq = subprocess.run(
        ["squeue", "-h", "-r", "-j", ",".join(jids), "-o", "%i|%T|%r"],
        capture_output=True, text=True
    )
    if sq.returncode == 0:
        for line in sq.stdout.splitlines():
            parts = line.split("|", 2)
            if len(parts) >= 2:
                out["squeue"][parts[0].strip()] = {"state": parts[1].strip(), "reason": parts[2].strip() if len(parts) > 2 else ""}
# Accounting is a fallback for jobs absent from both the queue and worker terminal records.
base_ids = sorted({
    jid.split("_", 1)[0] for tid, jid, _ in items if jid and jid not in out["squeue"]
    and str(out["exec"].get(tid, {}).get("state", "")).upper() not in ("COMPLETED", "FAILED")
})
if base_ids:
    sa = subprocess.run(
        ["sacct", "-n", "-P", "-j", ",".join(base_ids), "--format=JobIDRaw,JobID,State,ExitCode"],
        capture_output=True, text=True
    )
    if sa.returncode == 0:
        for line in sa.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 3:
                jid_raw, jid_fmt, st = parts[0].strip(), parts[1].strip(), parts[2].strip()
                if "." in jid_raw or "." in jid_fmt:
                    continue
                if jid_fmt:
                    out["sacct"][jid_fmt] = st
                if jid_raw:
                    out["sacct"][jid_raw] = st
    elif sq.returncode != 0:
        out["scheduler_error"] = (sq.stderr or sa.stderr or "squeue and sacct both failed").strip()

print(json.dumps(out))
PY
"""
        args = [f"{tid}|{jid}|{bpath}" for tid, jid, bpath in entries]
        completed = self.transport.run_script(script, *args, timeout=120, check=True)
        try:
            data = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise ExecutionError(f"invalid Slurm inspection payload: {error}") from error
        if data.get("scheduler_error") and not data.get("exec"):
            raise ExecutionError(f"Slurm scheduler unavailable: {data['scheduler_error']}")

        exec_map: Mapping[str, Any] = data.get("exec") or {}
        raw_squeue: Mapping[str, Any] = data.get("squeue") or {}
        squeue_map: dict[str, Any] = {}
        for k, info in raw_squeue.items():
            for expanded in expand_slurm_job_ids(k):
                squeue_map[expanded] = info
        raw_sacct: Mapping[str, str] = data.get("sacct") or {}
        sacct_map: dict[str, str] = {}
        for k, st in raw_sacct.items():
            for expanded in expand_slurm_job_ids(k):
                sacct_map[expanded] = st

        results: dict[str, TaskStatus] = {}
        for tid, jid, _ in entries:
            # If Slurm explicitly reports the job as PENDING/CONFIGURING, it has not
            # started executing yet (e.g. fresh OOM retry), so any execution.json on
            # disk is strictly stale from a previous attempt and MUST NOT override PENDING.
            if jid in squeue_map:
                info = squeue_map[jid]
                raw_sq_state = str(info.get("state", "")).upper()
                if raw_sq_state.startswith(("PENDING", "PD", "CONFIGURING", "CF")):
                    results[tid] = _map_slurm_state(raw_sq_state, info.get("reason", ""))
                    continue
            rec = exec_map.get(tid)
            if isinstance(rec, Mapping):
                st = str(rec.get("state", "")).upper()
                if st == "COMPLETED":
                    results[tid] = TaskStatus("completed")
                    continue
                if st == "FAILED":
                    detail = str(rec.get("error") or "worker failed")
                    results[tid] = TaskStatus("failed", detail, classify_failure_kind(detail))
                    continue
            if jid in squeue_map:
                info = squeue_map[jid]
                results[tid] = _map_slurm_state(info["state"], info.get("reason", ""))
                continue
            if jid in sacct_map:
                results[tid] = _map_slurm_state(sacct_map[jid])
                continue
            if data.get("scheduler_error"):
                raise ExecutionError(f"Slurm scheduler unavailable: {data['scheduler_error']}")
            results[tid] = TaskStatus("unknown", f"Slurm job {jid} not found in squeue or sacct")
        return results

    def find_job_by_name(
        self,
        job_name: str,
        *,
        array_index: int | None = None,
    ) -> str | None:
        """Reconcile an interrupted sbatch submission by deterministic job name.

        Raises ``ExecutionError`` when BOTH ``squeue`` and ``sacct`` fail so transient
        scheduler/SSH errors are NEVER mistaken for "job not found" (preventing duplicate
        submissions). For Slurm job arrays, resolves the exact ``<base>_<array_index>`` task.
        """
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_name)[:64]
        if not safe:
            return None
        sq = self.transport.run(
            ["squeue", "-h", "-r", "-n", safe, "-o", "%i"],
            check=False,
            timeout=60,
        )
        sa = self.transport.run(
            ["sacct", "-n", "-P", "--name", safe, "--format=JobID,JobIDRaw"],
            check=False,
            timeout=60,
        )
        if sq.returncode != 0 and sa.returncode != 0:
            detail = (sq.stderr or sa.stderr or "squeue and sacct both failed").strip()
            raise ExecutionError(f"cannot reconcile Slurm job {safe!r}: {detail}")

        candidates: list[str] = []
        if sq.returncode == 0:
            for ln in sq.stdout.splitlines():
                token = ln.strip()
                if token:
                    candidates.extend(expand_slurm_job_ids(token))
        if sa.returncode == 0:
            for ln in sa.stdout.splitlines():
                if not ln.strip():
                    continue
                parts = [p.strip() for p in ln.split("|")]
                for token in parts:
                    if token and "." not in token:
                        candidates.extend(expand_slurm_job_ids(token))
        if not candidates:
            if sq.returncode != 0:
                detail = (sq.stderr or "squeue failed and sacct had no matching record").strip()
                raise ExecutionError(
                    f"cannot confirm absence of Slurm job {safe!r} while squeue failed: {detail}"
                )
            return None

        if array_index is not None:
            suffix = f"_{int(array_index)}"
            exact = [c for c in candidates if c.endswith(suffix)]
            if exact:
                return exact[-1]
            # If only base job IDs (no `_`) are present, construct `<base>_<array_index>`.
            bases = [c.split("_", 1)[0] for c in candidates if c]
            if bases:
                return f"{bases[-1]}{suffix}"
            return None
        return candidates[-1]

    def cancel_many(self, job_ids: Sequence[str]) -> None:
        unique = sorted({jid for jid in job_ids if jid})
        if not unique:
            return
        completed = self.transport.run(["scancel", *unique], check=False, timeout=60)
        if completed.returncode != 0:
            msg = (completed.stderr or completed.stdout or "").strip()
            lower = msg.lower()
            benign = (
                "invalid job id",
                "already completed",
                "already completing",
                "job/step already completing or completed",
            )
            if not any(token in lower for token in benign):
                raise ExecutionError(
                    f"scancel failed (exit {completed.returncode}) for {', '.join(unique)}: {msg}"
                )
