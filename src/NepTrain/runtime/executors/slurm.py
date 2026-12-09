"""Unified local and SSH Slurm executor supporting single and array submissions."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shlex
from typing import Sequence

from NepTrain.config.schema import ExecutionTarget
from NepTrain.runtime.protocol import ExecutionError, TaskHandle, TaskStatus
from NepTrain.runtime.slurm import SlurmScheduler, render_sbatch_script
from NepTrain.runtime.transport import Transport


class SlurmExecutor:
    """Submits, inspects, collects, and cancels task bundles on Slurm."""

    def __init__(self, target: ExecutionTarget, *, workflow_id: str = "default") -> None:
        self.target = target
        self.workflow_id = workflow_id
        self.transport = Transport(target)
        self.scheduler = SlurmScheduler(self.transport)

    def _guard_nested_local_slurm(self) -> None:
        # Only guard when submitting to LOCAL Slurm from inside a Slurm job.
        if not self.target.is_remote and os.environ.get("SLURM_JOB_ID"):
            raise ExecutionError(
                "cannot submit local Slurm jobs from inside an active Slurm allocation "
                "(SLURM_JOB_ID is set); run the controller on a login node or use an SSH target"
            )

    def _clear_stale_state_files(self, local_bundles: Sequence[Path], remote_bundles: Sequence[str]) -> None:
        for b in local_bundles:
            for fname in ("execution.json", "result.json"):
                (b / fname).unlink(missing_ok=True)
        if self.target.is_remote and remote_bundles:
            rm_targets = " ".join(
                f"{shlex.quote(rb)}/execution.json {shlex.quote(rb)}/result.json"
                for rb in remote_bundles
            )
            self.transport.run(["bash", "-c", f"rm -f {rm_targets}"], check=False, timeout=60)

    def _stage_remote_setup_script(self, remote_dir: str) -> str | None:
        """Deploy local project setup_script under a content-hashed remote name so concurrent batches never overwrite each other."""
        setup = self.target.setup_script
        if not self.target.is_remote or not setup or setup == "auto":
            return None
        local_setup = Path(setup).expanduser()
        if not local_setup.is_file():
            return None
        content = local_setup.read_text(encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        remote_setup = f"{remote_dir}/.neptrain-setup-{digest}.sh"
        self.transport.upload_text(remote_setup, content, mode="0644")
        return remote_setup

    def launch(
        self,
        bundle_dir: Path,
        *,
        worker_command: str,
        memory_tier: int = 0,
        job_name: str | None = None,
    ) -> TaskHandle:
        self._guard_nested_local_slurm()
        local_bundle = bundle_dir.expanduser().resolve()
        deployed = self.transport.deploy_many([local_bundle], workflow_id=self.workflow_id)
        remote_bundle = deployed[local_bundle]
        self._clear_stale_state_files([local_bundle], [remote_bundle])
        setup_override = self._stage_remote_setup_script(remote_bundle)

        script = render_sbatch_script(
            self.target,
            job_name=job_name or local_bundle.name,
            log_path=f"{remote_bundle}/slurm-%j.out",
            body=f"cd {shlex.quote(remote_bundle)}\nexec {worker_command}",
            memory_tier=memory_tier,
            setup_script_override=setup_override,
        )
        submit_path = f"{remote_bundle}/submit.sh"
        self.transport.upload_text(submit_path, script, mode="0755")
        job_id = self.scheduler.submit(submit_path)
        return TaskHandle(
            task_id=local_bundle.name,
            executor="slurm",
            target_name=self.target.name,
            local_bundle=str(local_bundle),
            remote_bundle=remote_bundle,
            job_id=job_id,
            host=self.target.host,
            memory_tier=memory_tier,
        )

    def launch_array(
        self,
        bundle_dirs: Sequence[Path],
        *,
        worker_commands: Sequence[str],
        max_concurrent: int | None = None,
        memory_tier: int = 0,
        job_name: str = "neptrain-batch",
    ) -> list[TaskHandle]:
        """Submit multiple homogeneous task bundles as one Slurm job array."""
        self._guard_nested_local_slurm()
        if not bundle_dirs:
            return []
        if len(bundle_dirs) == 1:
            return [
                self.launch(
                    bundle_dirs[0],
                    worker_command=worker_commands[0],
                    memory_tier=memory_tier,
                    job_name=job_name,
                )
            ]
        locals_resolved = [p.expanduser().resolve() for p in bundle_dirs]
        deployed = self.transport.deploy_many(locals_resolved, workflow_id=self.workflow_id)
        remote_bundles = [deployed[p] for p in locals_resolved]
        self._clear_stale_state_files(locals_resolved, remote_bundles)

        # Store array dispatch table in the first bundle's parent directory.
        array_dir = str(Path(remote_bundles[0]).parent)
        dispatch_lines = [
            f"{rb}\t{cmd}" for rb, cmd in zip(remote_bundles, worker_commands)
        ]
        batch_tag = f"{locals_resolved[0].name}-n{len(locals_resolved)}"
        manifest_path = f"{array_dir}/.array-{batch_tag}.tsv"
        self.transport.upload_text(manifest_path, "\n".join(dispatch_lines) + "\n")

        count = len(locals_resolved)
        width = max(1, int(self.target.tasks_per_job or 1))
        num_groups = (count + width - 1) // width
        packed = width > 1
        if packed and num_groups == 1:
            array_spec = None
            log_path = f"{array_dir}/slurm-%j.out"
        else:
            array_spec = (
                f"1-{num_groups}%{int(max_concurrent)}"
                if max_concurrent and max_concurrent > 0
                else f"1-{num_groups}"
            )
            log_path = f"{array_dir}/slurm-%A_%a.out"

        if not packed:
            body = f"""line=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {shlex.quote(manifest_path)})
bundle=${{line%%$'\\t'*}}
cmd=${{line#*$'\\t'}}
cd "$bundle"
exec bash -c "$cmd"
"""
        else:
            ranks = max(1, int(self.target.mpi_ranks or 1))
            body = f"""task_idx=${{SLURM_ARRAY_TASK_ID:-1}}
start_line=$(( (task_idx - 1) * {width} + 1 ))
end_line=$(( task_idx * {width} ))
entries=()
while IFS= read -r line; do
  if [[ -n "$line" ]]; then
    entries+=("$line")
  fi
done < <(sed -n "${{start_line}},${{end_line}}p" {shlex.quote(manifest_path)})
if (( ${{#entries[@]}} == 0 )); then
  echo "No task entries found for array index $task_idx" >&2
  exit 2
fi
ranks={ranks}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export I_MPI_HYDRA_BOOTSTRAP=fork I_MPI_HYDRA_RMK=user I_MPI_PIN_RESPECT_CPUSET=1
unset I_MPI_PIN_DOMAIN
use_pin=0
if [[ -n "${{SLURM_CPUS_ON_NODE:-}}" ]]; then
  required=$(( ${{#entries[@]}} * ranks ))
  if (( ${{SLURM_JOB_NUM_NODES:-1}} != 1 || SLURM_CPUS_ON_NODE < required )); then
    echo "Packed job needs one node and $required allocated CPUs for ${{#entries[@]}} task(s)" >&2
    exit 2
  fi
  allowed=$(python3 -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0)))))' 2>/dev/null || true)
  if [[ -n "$allowed" ]]; then
    IFS=, read -r -a cpus <<< "$allowed"
    if (( ${{#cpus[@]}} < required || ${{#cpus[@]}} > SLURM_CPUS_ON_NODE )); then
      echo "Cannot partition CPU affinity ($allowed) within $SLURM_CPUS_ON_NODE allocated CPUs" >&2
      exit 2
    fi
    use_pin=1
  fi
fi
pids=()
offset=0
for line in "${{entries[@]}}"; do
  bundle=${{line%%$'\\t'*}}
  cmd=${{line#*$'\\t'}}
  if (( use_pin == 1 )); then
    slot=$(IFS=,; echo "${{cpus[*]:offset:ranks}}")
    (
      cd "$bundle"
      export I_MPI_PIN=1 I_MPI_PIN_PROCESSOR_LIST="$slot"
      exec taskset -c "$slot" bash -c "$cmd"
    ) > "$bundle/worker.log" 2>&1 &
    offset=$(( offset + ranks ))
  else
    (
      cd "$bundle"
      exec bash -c "$cmd"
    ) > "$bundle/worker.log" 2>&1 &
  fi
  pids+=("$!")
done
status=0
for pid in "${{pids[@]}}"; do
  wait "$pid" || status=1
done
exit "$status"
"""
        setup_override = self._stage_remote_setup_script(array_dir)
        script = render_sbatch_script(
            self.target,
            job_name=job_name,
            log_path=log_path,
            body=body,
            memory_tier=memory_tier,
            array_spec=array_spec,
            setup_script_override=setup_override,
            packed=packed,
        )
        submit_path = f"{array_dir}/.array-{batch_tag}.submit.sh"
        self.transport.upload_text(submit_path, script, mode="0755")
        base_job_id = self.scheduler.submit(submit_path)
        return self.array_handles(locals_resolved, remote_bundles, base_job_id, memory_tier=memory_tier)

    def array_handles(
        self,
        local_bundles: Sequence[Path],
        remote_bundles: Sequence[str],
        base_job_id: str,
        *,
        memory_tier: int = 0,
    ) -> list[TaskHandle]:
        """Map a submitted or recovered array job to its ordered worker bundles."""
        width = max(1, int(self.target.tasks_per_job or 1))
        num_groups = (len(local_bundles) + width - 1) // width
        handles: list[TaskHandle] = []
        for idx, (local_b, remote_b) in enumerate(
            zip(local_bundles, remote_bundles)
        ):
            group_idx = (idx // width) + 1
            job_id = (
                f"{base_job_id}_{group_idx}" if num_groups > 1 else base_job_id
            )
            handles.append(
                TaskHandle(
                    task_id=local_b.name,
                    executor="slurm",
                    target_name=self.target.name,
                    local_bundle=str(local_b),
                    remote_bundle=remote_b,
                    job_id=job_id,
                    host=self.target.host,
                    memory_tier=memory_tier,
                    metadata={
                        "array_base_job_id": base_job_id,
                        "array_index": group_idx if num_groups > 1 else None,
                        "tasks_per_job": width,
                        "group_index": group_idx,
                        "group_count": num_groups,
                    },
                )
            )
        return handles

    def inspect(self, handle: TaskHandle) -> TaskStatus:
        return self.inspect_many([handle])[handle.task_id]

    def inspect_many(self, handles: Sequence[TaskHandle]) -> dict[str, TaskStatus]:
        entries = [
            (h.task_id, str(h.job_id or ""), str(h.remote_bundle or h.local_bundle))
            for h in handles
        ]
        return self.scheduler.inspect_many(entries)

    def collect(self, handle: TaskHandle) -> Path:
        return self.collect_many([handle])[handle.task_id]

    def collect_many(self, handles: Sequence[TaskHandle]) -> dict[str, Path]:
        pairs = [
            (Path(h.local_bundle), str(h.remote_bundle or h.local_bundle))
            for h in handles
        ]
        collected = self.transport.collect_many(pairs)
        return {h.task_id: collected[Path(h.local_bundle)] for h in handles}

    def find_job_by_name(
        self, job_name: str, *, array_index: int | None = None
    ) -> str | None:
        return self.scheduler.find_job_by_name(job_name, array_index=array_index)

    def cancel(self, handle: TaskHandle) -> TaskStatus:
        return self.cancel_many([handle])[handle.task_id]

    def cancel_many(self, handles: Sequence[TaskHandle]) -> dict[str, TaskStatus]:
        unique_job_ids = list(dict.fromkeys(str(h.job_id) for h in handles if h.job_id))
        self.scheduler.cancel_many(unique_job_ids)
        return {
            h.task_id: TaskStatus("cancelling", "scancel issued")
            for h in handles
        }
