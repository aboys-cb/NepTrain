"""Clean standalone execution for train, md, label, and task lifecycle commands.

Design improvements over legacy manual.py (1590 LOC) + manual_bundle.py (796 LOC):
- Local synchronous ``process`` runs execute cleanly and write directly to ``-o <output>``
  without dropping hidden ``.neptrain-owner`` dotfiles or creating ``runs/`` in CWD.
- Async / Slurm / remote runs reuse ``NepTrain.runtime`` (bundles, transport, SlurmExecutor)
  100% under ``.neptrain-tasks/<op_id>/`` (or ``--workdir``) with proper ``.control.lock``.
- Detects dangling symlinks at prepare time, validates poll_interval uniformly, and
  returns non-zero exit signals when waiting on failed/cancelled Slurm tasks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence
import uuid

from NepTrain import NepTrainError
from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.backends.registry import registry
from NepTrain.config.schema import ExecutionTarget, validated_poll_interval
from NepTrain.runtime.bundle import (
    build_task_bundle,
    load_task_result,
    verify_task_bundle,
    write_execution_state,
    write_task_result,
)
from NepTrain.runtime.executors import build_executor
from NepTrain.runtime.persistence import atomic_copy_file, atomic_write_json, file_lock
from NepTrain.runtime.protocol import ExecutionError, PermanentExecutionError, TaskHandle
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz


class ManualTaskError(RuntimeError, NepTrainError):
    """Raised when a standalone task fails or cannot be prepared."""


@dataclass(frozen=True)
class ManualTaskResult:
    operation_id: str
    kind: str
    state: str
    output_path: str | None = None
    workdir: str | None = None
    metrics: dict[str, Any] | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check_output_writable(output_path: Path, *, force: bool) -> None:
    """Check output target including dangling symlinks at prepare time."""
    exists = output_path.exists() or output_path.is_symlink()
    if exists and not force:
        raise ManualTaskError(
            f"output path already exists: {output_path} (pass --force to overwrite)"
        )
    if exists and output_path.is_dir():
        raise ManualTaskError(f"output path is a directory, not a file: {output_path}")


def _default_task_workdir(kind: str, workdir: str | Path | None) -> Path:
    if workdir is not None:
        return Path(workdir).expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return (Path.cwd() / ".neptrain-tasks" / f"{kind}-{stamp}-{os.getpid()}").resolve()


def _submit_async_operation(
    *,
    kind: str,
    target: ExecutionTarget,
    output_path: Path,
    payload: Mapping[str, Any],
    input_files: Mapping[str, str | Path],
    force: bool = False,
    workdir: str | Path | None = None,
    wait: bool = False,
    poll_interval: float = 5.0,
) -> ManualTaskResult:
    poll = validated_poll_interval(poll_interval)
    op_dir = _default_task_workdir(kind, workdir)
    op_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(op_dir / ".control.lock"):
        op_file = op_dir / "operation.json"
        if op_file.is_file():
            existing = json.loads(op_file.read_text(encoding="utf-8"))
            raise ManualTaskError(
                f"manual task workdir already contains operation {existing.get('operation_id')!r} "
                f"(state={existing.get('state')!r}): {op_dir}; choose a fresh --workdir"
            )
        bundle = build_task_bundle(
            op_dir / "tasks",
            kind=kind,
            payload=payload,
            input_files=input_files,
        )
        executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
        neptrain_cmd = target.command or "neptrain"
        remote_bundle: str | None = None
        worker_cmd = f"{neptrain_cmd} manual-worker {shlex.quote(str(bundle.bundle_dir))}"
        if target.is_remote:
            remote_bundle = executor.transport.remote_bundle_path(
                bundle.bundle_dir, f"manual-{op_dir.name}"
            )
            worker_cmd = f"{neptrain_cmd} manual-worker {shlex.quote(remote_bundle)}"
        submission_tag = f"ntm-{kind[:6]}-{op_dir.name[-12:]}-{uuid.uuid4().hex[:6]}"
        # Claim the workdir atomically BEFORE launching so receipt loss never allows duplicate submits!
        submitting_state: dict[str, Any] = {
            "operation_id": op_dir.name,
            "kind": kind,
            "state": "submitting",
            "created_at": _utc_now(),
            "output_path": str(output_path),
            "force": bool(force),
            "target": {"name": target.name, **target.to_dict()},
            "bundle_dir": str(bundle.bundle_dir),
            "remote_bundle": remote_bundle,
            "submission_tag": submission_tag,
            "handle": None,
            "detail": "",
        }
        atomic_write_json(op_file, submitting_state)
        try:
            handle = executor.launch(
                bundle.bundle_dir,
                worker_command=worker_cmd,
                job_name=submission_tag,
            )
            op_state = {
                **submitting_state,
                "state": "running",
                "handle": handle.to_dict(),
                "detail": "",
            }
            atomic_write_json(op_file, op_state)
        except PermanentExecutionError:
            # Scheduler explicitly rejected the job -> safe to release workdir!
            op_file.unlink(missing_ok=True)
            raise
        except ExecutionError as error:
            # Uncertain submission (e.g. SSH drop after sbatch accepted): KEEP operation.json in
            # `submitting` state so retrying cannot double-submit and `task status/cancel` can reconcile!
            submitting_state["detail"] = f"uncertain submission (awaiting reconciliation): {error}"
            atomic_write_json(op_file, submitting_state)
            raise
        except Exception:
            op_file.unlink(missing_ok=True)
            raise

    if wait:
        return wait_manual_operation(op_dir, poll_interval=poll)
    return ManualTaskResult(
        operation_id=op_dir.name,
        kind=kind,
        state="running",
        output_path=str(output_path),
        workdir=str(op_dir),
    )


def run_manual_train(
    train_file: str | Path,
    *,
    config_file: str | Path,
    output_path: str | Path,
    backend: str = "torchnep",
    device: str = "cuda",
    torch_backend: str = "bmm",
    precision: str = "float32",
    use_compile: bool = False,
    test_file: str | Path | None = None,
    response_file: str | Path | None = None,
    restart_file: str | Path | None = None,
    finetune_file: str | Path | None = None,
    seed: int = 20260721,
    force: bool = False,
    target: ExecutionTarget | None = None,
    workdir: str | Path | None = None,
    wait: bool = False,
    poll_interval: float = 5.0,
) -> ManualTaskResult:
    out = Path(output_path).expanduser().resolve()
    _check_output_writable(out, force=force)
    spec = registry.training(backend)
    effective_test = test_file if spec.supports_test_file else None

    if target is not None and (target.executor == "slurm" or target.is_remote):
        inputs: dict[str, str | Path] = {
            "train.xyz": train_file,
            "nep.in": config_file,
        }
        if effective_test:
            inputs["test.xyz"] = effective_test
        if response_file:
            inputs["response.xyz"] = response_file
        if restart_file:
            inputs["restart.pt"] = restart_file
        if finetune_file:
            inputs["finetune.pt"] = finetune_file
        return _submit_async_operation(
            kind="train",
            target=target,
            output_path=out,
            payload={
                "backend": backend,
                "device": device,
                "torch_backend": torch_backend,
                "precision": precision,
                "use_compile": use_compile,
                "seed": int(seed),
            },
            input_files=inputs,
            force=force,
            workdir=workdir,
            wait=wait,
            poll_interval=poll_interval,
        )

    # Clean synchronous local execution (zero stray dotfiles in user folder).
    run_dir = (
        Path(workdir).expanduser().resolve()
        if workdir
        else Path(tempfile.mkdtemp(prefix="neptrain-train-"))
    )
    cleanup_temp = workdir is None
    try:
        res = dispatch_train(
            backend=backend,
            train_file=Path(train_file).expanduser().resolve(),
            config_file=Path(config_file).expanduser().resolve(),
            work_dir=run_dir,
            output_model=out,
            test_file=Path(effective_test).expanduser().resolve() if effective_test else None,
            response_file=Path(response_file).expanduser().resolve() if response_file else None,
            restart_file=Path(restart_file).expanduser().resolve() if restart_file else None,
            finetune_file=Path(finetune_file).expanduser().resolve() if finetune_file else None,
            device=device,
            torch_backend=torch_backend,
            precision=precision,
            use_compile=use_compile,
            seed=seed,
        )
        return ManualTaskResult(
            operation_id="local-train",
            kind="train",
            state="completed",
            output_path=str(res.model_file),
            workdir=str(run_dir) if not cleanup_temp else None,
            metrics=dict(res.metrics),
        )
    finally:
        if cleanup_temp:
            shutil.rmtree(run_dir, ignore_errors=True)


def run_manual_md(
    structures_source: str | Path,
    *,
    model_file: str | Path,
    output_path: str | Path,
    backend: str = "lammps",
    temperatures: Sequence[float] = (300.0,),
    pressure_gpa: float = 0.0,
    ensemble: str | None = None,
    steps: int = 10000,
    timestep: float = 0.001,
    spin: bool = False,
    spin_temperature: float | None = None,
    template_path: str | Path | None = None,
    inference_backend: str = "auto",
    mpi_ranks: int | None = None,
    lmp_command: str | None = None,
    mpiexec: str | None = None,
    seed: int = 20260721,
    force: bool = False,
    target: ExecutionTarget | None = None,
    workdir: str | Path | None = None,
    wait: bool = False,
    poll_interval: float = 5.0,
) -> ManualTaskResult:
    out = Path(output_path).expanduser().resolve()
    _check_output_writable(out, force=force)
    registry.md(backend)
    p_gpa = float(pressure_gpa)
    effective_ensemble = (
        str(ensemble)
        if ensemble is not None
        else ("npt" if abs(p_gpa) > 0.0 else "nvt")
    )
    if abs(p_gpa) > 0.0:
        if template_path is None:
            if effective_ensemble != "npt":
                raise ManualTaskError(
                    f"Non-zero pressure ({p_gpa:g} GPa) cannot be applied with ensemble={effective_ensemble!r}; "
                    "pass --ensemble npt or supply a custom barostat --template."
                )
        else:
            tmpl_p = Path(template_path).expanduser().resolve()
            if tmpl_p.is_file():
                tmpl_text = tmpl_p.read_text(encoding="utf-8")
                low = tmpl_text.lower()
                if backend == "lammps" and (
                    "{{ pressure" not in tmpl_text
                    and "npt" not in low
                    and "press/berendsen" not in low
                ):
                    raise ManualTaskError(
                        f"Non-zero pressure ({p_gpa:g} GPa) requested, but template {tmpl_p} "
                        "does not appear to apply a barostat or {{ pressure }} variable."
                    )
    effective_mpi_ranks = max(
        1,
        int(
            mpi_ranks
            if mpi_ranks is not None
            else ((target.mpi_ranks if target is not None else None) or 1)
        ),
    )
    frames = read_structures(structures_source, exclude_output=out)

    if target is not None and (target.executor == "slurm" or target.is_remote):
        tmp_input = Path(tempfile.mkdtemp(prefix="neptrain-md-in-"))
        try:
            staged_structs = tmp_input / "structures.xyz"
            write_extxyz(staged_structs, frames)
            inputs: dict[str, str | Path] = {
                "structures.xyz": staged_structs,
                "nep.txt": model_file,
            }
            if template_path:
                inputs["template.in"] = template_path
            return _submit_async_operation(
                kind="md",
                target=target,
                output_path=out,
                payload={
                    "backend": backend,
                    "temperatures": [float(t) for t in temperatures],
                    "pressure_gpa": p_gpa,
                    "ensemble": effective_ensemble,
                    "steps": int(steps),
                    "timestep": float(timestep),
                    "spin": bool(spin),
                    "spin_temperature": spin_temperature,
                    "inference_backend": inference_backend,
                    "mpi_ranks": effective_mpi_ranks,
                    "lmp_command": lmp_command,
                    "mpiexec": mpiexec,
                    "seed": int(seed),
                },
                input_files=inputs,
                force=force,
                workdir=workdir,
                wait=wait,
                poll_interval=poll_interval,
            )
        finally:
            shutil.rmtree(tmp_input, ignore_errors=True)

    run_dir = (
        Path(workdir).expanduser().resolve()
        if workdir
        else Path(tempfile.mkdtemp(prefix="neptrain-md-"))
    )
    cleanup_temp = workdir is None
    try:
        all_frames = []
        failed_cases: list[str] = []
        idx = 0
        for s_idx, atoms in enumerate(frames):
            for temp in temperatures:
                idx += 1
                temp_tag = f"{float(temp):g}"
                case_dir = run_dir / f"s{s_idx:03d}_T{temp_tag}"
                res = dispatch_md(
                    backend=backend,
                    atoms=atoms,
                    model_file=Path(model_file).expanduser().resolve(),
                    work_dir=case_dir,
                    output_file=case_dir / "trajectory.xyz",
                    temperature=float(temp),
                    spin_temperature=spin_temperature,
                    ensemble=effective_ensemble,
                    pressure_gpa=p_gpa,
                    steps=int(steps),
                    timestep=float(timestep),
                    seed=int(seed) + idx,
                    spin=bool(spin),
                    template_path=Path(template_path).expanduser().resolve() if template_path else None,
                    inference_backend=inference_backend,
                    mpi_ranks=effective_mpi_ranks,
                    lmp_command=lmp_command,
                    mpiexec=mpiexec,
                )
                if res.trajectory.is_file():
                    all_frames.extend(read_structures(res.trajectory, allow_empty=True))
                if not res.completed:
                    reason = res.failure_reason or res.failure_code or "MD did not complete"
                    failed_cases.append(f"s{s_idx:03d}_T{temp_tag}: {reason}")
        write_extxyz(out, all_frames)
        all_ok = len(failed_cases) == 0
        return ManualTaskResult(
            operation_id="local-md",
            kind="md",
            state="completed" if all_ok else "failed",
            output_path=str(out),
            workdir=str(run_dir) if not cleanup_temp else None,
            metrics={
                "frame_count": len(all_frames),
                "trajectories": idx,
                "completed_trajectories": idx - len(failed_cases),
                "failed_trajectories": len(failed_cases),
                "completed": all_ok,
            },
            detail="; ".join(failed_cases),
        )
    finally:
        if cleanup_temp:
            shutil.rmtree(run_dir, ignore_errors=True)


def run_manual_label(
    structures_source: str | Path,
    *,
    output_path: str | Path,
    backend: str = "vasp",
    input_file: str | Path | None = None,
    resource_dir: str | Path | None = None,
    manifest_file: str | Path | None = None,
    kpoint_mode: str = "auto",
    kpoints: tuple[int, int, int] | None = None,
    kspacing: float | None = None,
    gamma_centered: bool = True,
    constrained_elements: Sequence[str] = (),
    hubbard: Mapping[str, Mapping[str, float]] | None = None,
    model_path: str | Path | None = None,
    model_name: str | None = None,
    runner: str | None = None,
    device: str = "auto",
    precision: str = "float32",
    n_cpu: int = 1,
    force: bool = False,
    target: ExecutionTarget | None = None,
    workdir: str | Path | None = None,
    wait: bool = False,
    poll_interval: float = 5.0,
) -> ManualTaskResult:
    out = Path(output_path).expanduser().resolve()
    _check_output_writable(out, force=force)
    spec = registry.labeling(backend)
    frames = read_structures(structures_source, exclude_output=out)

    effective_backend = "model" if spec.kind == "teacher" else backend
    effective_runner = runner or (
        f"neptrain model-worker {backend}" if backend in {"mace", "deepmd", "tace"} else None
    )

    if target is not None and (target.executor == "slurm" or target.is_remote):
        tmp_input = Path(tempfile.mkdtemp(prefix="neptrain-label-in-"))
        try:
            staged = tmp_input / "structures.xyz"
            write_extxyz(staged, frames)
            inputs: dict[str, str | Path] = {"structures.xyz": staged}
            if input_file:
                inputs["input_file"] = input_file
            if manifest_file:
                inputs["manifest.json"] = manifest_file
            if model_path:
                inputs["teacher_model"] = model_path
            return _submit_async_operation(
                kind="label",
                target=target,
                output_path=out,
                payload={
                    "backend": backend,
                    "resource_dir": str(resource_dir) if resource_dir else None,
                    "kpoint_mode": kpoint_mode,
                    "kpoints": list(kpoints) if kpoints else None,
                    "kspacing": kspacing,
                    "gamma_centered": gamma_centered,
                    "constrained_elements": list(constrained_elements),
                    "hubbard": dict(hubbard) if hubbard else None,
                    "model_name": model_name,
                    "runner": effective_runner,
                    "device": device,
                    "precision": precision,
                    "n_cpu": max(1, int(target.cpus_per_task or n_cpu)),
                },
                input_files=inputs,
                force=force,
                workdir=workdir,
                wait=wait,
                poll_interval=poll_interval,
            )
        finally:
            shutil.rmtree(tmp_input, ignore_errors=True)

    run_dir = (
        Path(workdir).expanduser().resolve()
        if workdir
        else Path(tempfile.mkdtemp(prefix="neptrain-label-"))
    )
    cleanup_temp = workdir is None
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        # Stage the already-filtered frames (which excluded `out`) so directory inputs
        # with `--force` never re-read an existing output file inside the same folder.
        staged_src = run_dir / ".neptrain-input-structures.xyz"
        write_extxyz(staged_src, frames)
        effective_n_cpu = max(
            1, int((target.cpus_per_task if target is not None else None) or n_cpu)
        )
        res = dispatch_label(
            backend=backend,
            structures_file=staged_src,
            work_dir=run_dir,
            output_file=out,
            input_file=Path(input_file).expanduser().resolve() if input_file else None,
            resource_dir=Path(resource_dir).expanduser().resolve() if resource_dir else None,
            manifest_file=Path(manifest_file).expanduser().resolve() if manifest_file else None,
            kpoint_mode=kpoint_mode,
            kpoints=kpoints,
            kspacing=kspacing,
            gamma_centered=gamma_centered,
            constrained_elements=constrained_elements,
            hubbard=hubbard,
            model_path=Path(model_path).expanduser().resolve() if model_path else None,
            model_name=model_name,
            runner=effective_runner,
            device=device,
            precision=precision,
            n_cpu=effective_n_cpu,
        )
        return ManualTaskResult(
            operation_id="local-label",
            kind="label",
            state="completed",
            output_path=str(res.output_file),
            workdir=str(run_dir) if not cleanup_temp else None,
            metrics={"labeled_count": len(res.frames)},
        )
    finally:
        if cleanup_temp:
            shutil.rmtree(run_dir, ignore_errors=True)


def run_manual_worker(bundle_dir: str | Path) -> int:
    """Execute one standalone task bundle on a local or remote worker."""
    root = Path(bundle_dir).expanduser().resolve()
    write_execution_state(root, "RUNNING", pid=os.getpid())
    try:
        descriptor = verify_task_bundle(root)
        kind = str(descriptor["kind"])
        payload = descriptor["payload"]
        inputs = {
            name: root / str(meta["path"])
            for name, meta in (descriptor.get("inputs") or {}).items()
        }
        out_dir = root / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        if kind == "train":
            out_model = out_dir / "nep.txt"
            res = run_manual_train(
                inputs["train.xyz"],
                config_file=inputs["nep.in"],
                output_path=out_model,
                backend=payload["backend"],
                device=payload.get("device", "cuda"),
                torch_backend=payload.get("torch_backend", "bmm"),
                precision=payload.get("precision", "float32"),
                use_compile=bool(payload.get("use_compile", False)),
                test_file=inputs.get("test.xyz"),
                response_file=inputs.get("response.xyz"),
                restart_file=inputs.get("restart.pt"),
                finetune_file=inputs.get("finetune.pt"),
                seed=int(payload.get("seed", 20260721)),
                force=True,
                workdir=out_dir / "work",
            )
            write_task_result(
                root,
                task_id=descriptor["task_id"],
                artifacts={"output": out_model},
                metrics=res.metrics or {},
            )
        elif kind == "md":
            out_traj = out_dir / "trajectories.xyz"
            res = run_manual_md(
                inputs["structures.xyz"],
                model_file=inputs["nep.txt"],
                output_path=out_traj,
                backend=payload["backend"],
                temperatures=payload["temperatures"],
                pressure_gpa=float(payload.get("pressure_gpa", 0.0)),
                ensemble=payload.get("ensemble"),
                steps=int(payload["steps"]),
                timestep=float(payload.get("timestep", 0.001)),
                spin=bool(payload.get("spin", False)),
                spin_temperature=payload.get("spin_temperature"),
                template_path=inputs.get("template.in"),
                inference_backend=payload.get("inference_backend", "auto"),
                mpi_ranks=payload.get("mpi_ranks"),
                lmp_command=payload.get("lmp_command"),
                mpiexec=payload.get("mpiexec"),
                seed=int(payload.get("seed", 20260721)),
                force=True,
                workdir=out_dir / "work",
            )
            if res.state != "completed":
                raise ManualTaskError(res.detail or "manual MD did not complete")
            write_task_result(
                root,
                task_id=descriptor["task_id"],
                artifacts={"output": out_traj},
                metrics=res.metrics or {},
            )
        elif kind == "label":
            out_labeled = out_dir / "labeled.xyz"
            res = run_manual_label(
                inputs["structures.xyz"],
                output_path=out_labeled,
                backend=payload["backend"],
                input_file=inputs.get("input_file"),
                resource_dir=payload.get("resource_dir"),
                manifest_file=inputs.get("manifest.json"),
                kpoint_mode=payload.get("kpoint_mode", "auto"),
                kpoints=tuple(payload["kpoints"]) if payload.get("kpoints") else None,
                kspacing=payload.get("kspacing"),
                gamma_centered=bool(payload.get("gamma_centered", True)),
                constrained_elements=payload.get("constrained_elements") or (),
                hubbard=payload.get("hubbard"),
                model_path=inputs.get("teacher_model"),
                model_name=payload.get("model_name"),
                runner=payload.get("runner"),
                device=payload.get("device", "auto"),
                precision=payload.get("precision", "float32"),
                n_cpu=max(1, int(payload.get("n_cpu", 1))),
                force=True,
                workdir=out_dir / "work",
            )
            write_task_result(
                root,
                task_id=descriptor["task_id"],
                artifacts={"output": out_labeled},
                metrics=res.metrics or {},
            )
        else:
            raise ManualTaskError(f"unsupported manual task kind: {kind!r}")
        write_execution_state(root, "COMPLETED", pid=os.getpid())
        return 0
    except Exception as error:
        write_execution_state(root, "FAILED", error=str(error), pid=os.getpid())
        return 1


def _load_operation(op_dir: Path) -> dict[str, Any]:
    op_file = op_dir / "operation.json"
    if not op_file.is_file():
        raise ManualTaskError(f"manual task operation not found: {op_dir}")
    return json.loads(op_file.read_text(encoding="utf-8"))


def _reconcile_manual_submitting(
    op_dir: Path, data: dict[str, Any], target: ExecutionTarget, executor: Any
) -> TaskHandle | None:
    """Reconcile an interrupted manual submission via scheduler job_name lookup."""
    if data.get("handle"):
        return TaskHandle.from_mapping(data["handle"])
    tag = str(data.get("submission_tag") or "")
    reconciled_id = None
    if tag and hasattr(executor, "find_job_by_name"):
        reconciled_id = executor.find_job_by_name(tag)
    if reconciled_id:
        bpath = Path(str(data.get("bundle_dir") or op_dir))
        handle = TaskHandle(
            task_id=bpath.name,
            executor=target.executor,
            target_name=target.name,
            local_bundle=str(bpath),
            remote_bundle=data.get("remote_bundle"),
            job_id=str(reconciled_id),
            host=target.host,
        )
        data["handle"] = handle.to_dict()
        data["state"] = "running"
        data["detail"] = f"reconciled interrupted submission (job {reconciled_id})"
        atomic_write_json(op_dir / "operation.json", data)
        return handle
    # Confirmed absent from scheduler -> mark failed cleanly
    data["state"] = "failed"
    data["detail"] = "interrupted submission was not found in scheduler"
    atomic_write_json(op_dir / "operation.json", data)
    return None


def inspect_manual_operation(workdir: str | Path) -> ManualTaskResult:
    op_dir = Path(workdir).expanduser().resolve()
    with file_lock(op_dir / ".control.lock"):
        data = _load_operation(op_dir)
        if data["state"] in {"completed", "failed", "cancelled"}:
            return ManualTaskResult(
                operation_id=data["operation_id"],
                kind=data["kind"],
                state=data["state"],
                output_path=data.get("output_path"),
                workdir=str(op_dir),
                metrics=data.get("metrics"),
                detail=data.get("detail", ""),
            )
        target_raw = dict(data["target"])
        tname = target_raw.pop("name", "target")
        target = ExecutionTarget.from_mapping(tname, target_raw)
        executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
        handle = _reconcile_manual_submitting(op_dir, data, target, executor)
        if handle is None:
            return ManualTaskResult(
                operation_id=data["operation_id"],
                kind=data["kind"],
                state=data["state"],
                output_path=data.get("output_path"),
                workdir=str(op_dir),
                metrics=data.get("metrics"),
                detail=data.get("detail", ""),
            )
        status = executor.inspect(handle)
        if status.state == "completed":
            collected = executor.collect(handle)
            res_meta, artifacts = load_task_result(collected)
            out_path = Path(data["output_path"])
            # Re-verify overwrite authorization at publication time so user files created
            # after submission are never silently overwritten without --force!
            _check_output_writable(out_path, force=bool(data.get("force", False)))
            atomic_copy_file(artifacts["output"], out_path)
            data["state"] = "completed"
            data["metrics"] = res_meta.get("metrics", {})
            data["detail"] = ""
        elif status.state in {"failed", "cancelled"}:
            data["state"] = status.state
            data["detail"] = status.detail
        atomic_write_json(op_dir / "operation.json", data)
        return ManualTaskResult(
            operation_id=data["operation_id"],
            kind=data["kind"],
            state=data["state"],
            output_path=data.get("output_path"),
            workdir=str(op_dir),
            metrics=data.get("metrics"),
            detail=data.get("detail", ""),
        )


def wait_manual_operation(
    workdir: str | Path, *, poll_interval: float = 5.0
) -> ManualTaskResult:
    poll = validated_poll_interval(poll_interval)
    while True:
        res = inspect_manual_operation(workdir)
        if res.state == "completed":
            return res
        if res.state in {"failed", "cancelled"}:
            raise ManualTaskError(
                f"manual task {res.operation_id} ended in state {res.state}: {res.detail}"
            )
        time.sleep(poll)


def cancel_manual_operation(workdir: str | Path) -> ManualTaskResult:
    op_dir = Path(workdir).expanduser().resolve()
    with file_lock(op_dir / ".control.lock"):
        data = _load_operation(op_dir)
        target_raw = dict(data["target"])
        tname = target_raw.pop("name", "target")
        target = ExecutionTarget.from_mapping(tname, target_raw)
        executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
        handle = _reconcile_manual_submitting(op_dir, data, target, executor)
        if handle is not None:
            executor.cancel(handle)
        data["state"] = "cancelled"
        data["detail"] = "cancelled by user"
        atomic_write_json(op_dir / "operation.json", data)
        return ManualTaskResult(
            operation_id=data["operation_id"],
            kind=data["kind"],
            state="cancelled",
            output_path=data.get("output_path"),
            workdir=str(op_dir),
            detail="cancelled by user",
        )


def manual_operation_logs(workdir: str | Path) -> list[str]:
    op_dir = Path(workdir).expanduser().resolve()
    return sorted(
        str(p)
        for p in op_dir.rglob("*")
        if p.is_file() and (p.name.endswith(".log") or p.name.startswith("slurm-"))
    )
