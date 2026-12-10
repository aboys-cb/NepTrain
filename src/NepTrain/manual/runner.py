"""Standalone training, sampling, labeling, and recoverable task operations."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import uuid

from NepTrain import NepTrainError
from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.backends.registry import registry
from NepTrain.config.schema import (
    DEFAULT_MAX_CONCURRENT,
    DEFAULT_STRUCTURES_PER_LABEL_JOB,
    DEFAULT_STRUCTURES_PER_MODEL_JOB,
    ExecutionTarget,
    validated_poll_interval,
)
from NepTrain.runtime.bundle import (
    SharedBundleInput,
    build_task_bundle,
    load_task_result,
    verify_task_bundle,
    write_execution_state,
    write_task_result,
)
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.executors import build_executor
from NepTrain.runtime.persistence import atomic_write_json, file_lock, staged_output
from NepTrain.runtime.protocol import ExecutionError, PermanentExecutionError, TaskExecutor, TaskHandle, TaskStatus
from NepTrain.scientific.data import structure_id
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
    jobs: list[dict[str, Any]] | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        result = {k: v for k, v in asdict(self).items() if v is not None}
        if self.jobs is not None:
            result.update(run_directory=self.workdir, total=len(self.jobs),
                          completed=sum(j["state"] == "completed" for j in self.jobs),
                          failed=sum(j["state"] == "failed" for j in self.jobs),
                          result=self.output_path if self.state == "completed" else None)
        return result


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


@contextmanager
def _local_output(out, *, force):
    from NepTrain.core.manual_bundle import _locked_file

    out.parent.mkdir(parents=True, exist_ok=True)
    marker = out.with_name(f".{out.name}.neptrain-owner")
    owners = marker.read_text().splitlines() if marker.is_file() else []
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as scratch:
        result = Path(scratch) / out.name
        yield result
        with _locked_file(marker) as owner:
            owner.seek(0)
            if owner.read().splitlines() != owners:
                raise ManualTaskError(f"output {out} is now owned by another operation")
            _check_output_writable(out, force=force)
            owner.write(uuid.uuid4().hex + "\n")
            owner.flush()
            os.fsync(owner.fileno())
            result.replace(out)


def _default_task_workdir(kind: str, workdir: str | Path | None) -> Path:
    if workdir is not None:
        return Path(workdir).expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return (Path.cwd() / ".neptrain-tasks" / f"{kind}-{stamp}-{uuid.uuid4().hex[:10]}").resolve()


def _submit_async_operation(
    *,
    kind: str,
    target: ExecutionTarget,
    output_path: Path,
    payload: Mapping[str, Any],
    input_files: Mapping[str, str | Path],
    structure_batches: Sequence[tuple[Path, Mapping[str, Any]]] = (),
    max_concurrent: int | None = DEFAULT_MAX_CONCURRENT,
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
        if structure_batches:
            with tempfile.TemporaryDirectory(dir=op_dir) as scratch:
                shared = {
                    name: SharedBundleInput.snapshot(path, Path(scratch) / name)
                    for name, path in input_files.items()
                } if len(structure_batches) > 1 else input_files
                bundles = [
                    build_task_bundle(
                        op_dir / "tasks", kind=kind, payload={**payload, **overrides},
                        input_files={**shared, "structures.xyz": structures},
                    ).bundle_dir
                    for structures, overrides in structure_batches
                ]
        else:
            bundle = build_task_bundle(op_dir / "tasks", kind=kind, payload=payload, input_files=input_files)
            bundles = [bundle.bundle_dir]
        executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
        destinations = [
            executor.transport.remote_bundle_path(bundle, f"manual-{op_dir.name}")
            if target.is_remote else str(bundle)
            for bundle in bundles
        ]
        commands = [
            f"{target.command or 'neptrain'} manual-worker {shlex.quote(path)}"
            for path in destinations
        ]
        submission_tag = f"ntm-{kind[:6]}-{op_dir.name[-12:]}-{uuid.uuid4().hex[:6]}"
        # Claim the workdir atomically BEFORE launching so receipt loss never allows duplicate submits!
        submitting_state: dict[str, Any] = {
            "operation_id": op_dir.name,
            "kind": kind,
            "state": "submitting",
            "created_at": _utc_now(),
            "output_path": str(output_path),
            "force": bool(force),
            "max_concurrent": max_concurrent,
            "target": {"name": target.name, **target.to_dict()},
            "submission_tag": submission_tag,
            "handle": None,
            "detail": "",
        }
        if len(bundles) > 1:
            submitting_state["bundle_dirs"] = [str(bundle) for bundle in bundles]
            submitting_state["remote_bundles"] = destinations
        else:
            submitting_state["bundle_dir"] = str(bundles[0])
            submitting_state["remote_bundle"] = destinations[0] if target.is_remote else None
        owner = output_path.with_name(f".{output_path.name}.neptrain-owner")
        owners = owner.read_text().splitlines() if owner.is_file() else []
        submitting_state["previous_owner"] = owners[-1] if owners else ""
        submitting_state["owner_id"] = str(op_dir)
        atomic_write_json(op_file, submitting_state)
        try:
            if len(bundles) > 1:
                handles = executor.launch_array(
                    bundles, worker_commands=commands, max_concurrent=max_concurrent,
                    job_name=submission_tag,
                )
                receipt = {"handles": [h.to_dict() for h in handles]}
            else:
                handle = executor.launch(bundles[0], worker_command=commands[0], job_name=submission_tag)
                receipt = {"handle": handle.to_dict()}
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
        atomic_write_json(op_file, {**submitting_state, **receipt, "state": "running"})
        if target.executor == "slurm":
            submitted = handles if len(bundles) > 1 else [handle]
            first = submitted[0]
            job = first.metadata.get("array_base_job_id") or first.job_id
            size = len({h.job_id for h in submitted})
            print(f"Submitted Slurm job {job} ({size} scheduler task(s)). Work directory: {op_dir}\n"
                  f"  neptrain task status {shlex.quote(str(op_dir))}", file=sys.stderr, flush=True)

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
    config_file: str | Path | None,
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
    out = Path(output_path).expanduser().absolute()
    _check_output_writable(out, force=force)
    spec = registry.training(backend)
    effective_test = test_file if spec.supports_test_file else None

    if config_file is None:
        config_file = Path("nep.in")
        if not config_file.exists():
            from NepTrain.workflow.material import generate_manual_nep
            generate_manual_nep(config_file, backend, train_file, effective_test, response_file, restart_file)

    if target is not None and (target.executor == "slurm" or target.is_remote or target.command
                               or target.setup_script or target.environment):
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
            wait=wait or (target.executor == "process" and not target.is_remote),
            poll_interval=poll_interval,
        )

    # Clean synchronous local execution (zero stray dotfiles in user folder).
    run_dir = _default_task_workdir("train", workdir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with _local_output(out, force=force) as destination:
        res = dispatch_train(
            backend=backend,
            train_file=Path(train_file).expanduser().resolve(),
            config_file=Path(config_file).expanduser().resolve(),
            work_dir=run_dir,
            output_model=destination,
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
    from NepTrain.workflow.stages.train import publish_training_plots
    publish_training_plots(run_dir / "jobs" / "000000" / "calculation", res.raw.outputs)
    return ManualTaskResult(
        operation_id="local-train",
        kind="train",
        state="completed",
        output_path=str(out),
        workdir=str(run_dir),
        metrics=dict(res.metrics),
    )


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
    timestep: float | None = None,
    spin: bool = False,
    spin_temperature: float | None = None,
    template_path: str | Path | None = None,
    pre_failure_frames: int = 8,
    bad_tail_frames: int = 2,
    health: Mapping[str, Any] | None = None,
    inference_backend: str = "auto",
    mpi_ranks: int | None = None,
    lmp_command: str | None = None,
    mpiexec: str | None = None,
    seed: int = 20260721,
    max_concurrent: int | None = DEFAULT_MAX_CONCURRENT,
    force: bool = False,
    target: ExecutionTarget | None = None,
    workdir: str | Path | None = None,
    wait: bool = False,
    poll_interval: float = 5.0,
) -> ManualTaskResult:
    out = Path(output_path).expanduser().absolute()
    _check_output_writable(out, force=force)
    registry.md(backend)
    if timestep is None:
        from NepTrain.backends.md.gpumd_io import DEFAULT_TSPIN_TIMESTEP_FS
        timestep = DEFAULT_TSPIN_TIMESTEP_FS / 1000 if spin and backend == "gpumd" and template_path is None else 0.001
    if max_concurrent is not None and max_concurrent < 1:
        raise ManualTaskError("--max-concurrent must be positive")
    if len(temperatures) == 0:
        raise ManualTaskError("at least one temperature is required")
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
    if not Path(structures_source).expanduser().exists():
        raise ManualTaskError(f"Missing MD structures: {structures_source}. Supply an XYZ, POSCAR, or structure directory.")
    if not Path(model_file).expanduser().is_file():
        raise ManualTaskError(f"Missing MD model: {model_file}. Run 'neptrain train train.xyz' or pass --model PATH.")
    if template_path and not Path(template_path).expanduser().is_file():
        raise ManualTaskError(f"Missing MD template: {template_path}. Supply --template PATH or omit it for ordinary MD.")
    frames = read_structures(structures_source, exclude_output=out, require_spin=spin)

    if target is not None and (target.executor == "slurm" or target.is_remote or target.command
                               or target.setup_script or target.environment):
        tmp_input = Path(tempfile.mkdtemp(prefix="neptrain-md-in-"))
        try:
            inputs: dict[str, str | Path] = {"nep.txt": model_file}
            if template_path:
                inputs["template.in"] = template_path
            batches = []
            if target.executor == "slurm":
                for index, atoms in enumerate(frames):
                    structures = write_extxyz(tmp_input / f"structure-{index}.xyz", atoms)
                    for temperature in temperatures:
                        # The local worker adds one to the base seed for its first trajectory.
                        overrides = {"temperatures": [float(temperature)], "seed": int(seed) + len(batches)}
                        batches.append((structures, overrides))
            else:
                inputs["structures.xyz"] = write_extxyz(tmp_input / "structures.xyz", frames)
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
                    "health": dict(health or {}),
                    "pre_failure_frames": pre_failure_frames,
                    "bad_tail_frames": bad_tail_frames,
                    "spin_temperature": spin_temperature,
                    "inference_backend": inference_backend,
                    "mpi_ranks": effective_mpi_ranks,
                    "lmp_command": lmp_command,
                    "mpiexec": mpiexec,
                    "seed": int(seed),
                },
                input_files=inputs,
                structure_batches=batches,
                max_concurrent=max_concurrent,
                force=force,
                workdir=workdir,
                wait=wait or (target.executor == "process" and not target.is_remote),
                poll_interval=poll_interval,
            )
        finally:
            shutil.rmtree(tmp_input, ignore_errors=True)

    run_dir = _default_task_workdir("md", workdir)
    run_dir.mkdir(parents=True, exist_ok=True)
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
                health=health, pre_failure_frames=pre_failure_frames, bad_tail_frames=bad_tail_frames,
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
    with _local_output(out, force=force) as destination:
        write_extxyz(destination, all_frames)
    all_ok = len(failed_cases) == 0
    return ManualTaskResult(
        operation_id="local-md",
        kind="md",
        state="completed" if all_ok else "failed",
        output_path=str(out),
        workdir=str(run_dir),
        metrics={
            "frame_count": len(all_frames),
            "trajectories": idx,
            "completed_trajectories": idx - len(failed_cases),
            "failed_trajectories": len(failed_cases),
            "completed": all_ok,
        },
        detail="; ".join(failed_cases),
    )


def run_manual_label(
    structures_source: str | Path,
    *,
    output_path: str | Path,
    backend: str = "vasp",
    input_file: str | Path | None = None,
    resource_dir: str | Path | None = None,
    manifest_file: str | Path | None = None,
    resources: dict | None = None,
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
    n_cpu: int | None = None,
    teacher_profile: str = "ordinary",
    structures_per_job: int | None = None,
    max_concurrent: int | None = DEFAULT_MAX_CONCURRENT,
    force: bool = False,
    target: ExecutionTarget | None = None,
    workdir: str | Path | None = None,
    wait: bool = False,
    poll_interval: float = 5.0,
) -> ManualTaskResult:
    out = Path(output_path).expanduser().absolute()
    _check_output_writable(out, force=force)
    spec = registry.labeling(backend)
    n_cpu = n_cpu if n_cpu is not None else ((target.cpus_per_task if target else None) or 1)
    if n_cpu < 1:
        raise ManualTaskError("--cpus must be positive")
    if structures_per_job is None:
        structures_per_job = (
            DEFAULT_STRUCTURES_PER_MODEL_JOB if spec.kind == "teacher" else DEFAULT_STRUCTURES_PER_LABEL_JOB
        )
    if structures_per_job < 1 or (max_concurrent is not None and max_concurrent < 1):
        raise ManualTaskError("--structures-per-job and --max-concurrent must both be positive")
    frames = read_structures(structures_source, exclude_output=out)

    if backend in {"vasp", "abacus"} and manifest_file is None:
        from NepTrain.backends.labeling.resource_selection import resolve_manifest

        elements = sorted({symbol for frame in frames for symbol in frame.get_chemical_symbols()})
        if target is None and resources:
            unused = sorted(set(resources).difference(elements))
            if unused:
                raise ManualTaskError(f"--resource selects elements absent from the input: {', '.join(unused)}")
        manifest_file = resolve_manifest(backend, resource_dir, elements, resources, target,
                                         out.parent / ".neptrain/resources", input_file,
                                         spin=any("spin" in frame.arrays for frame in frames))

    from NepTrain.core.manual_bundle import validate_label_inputs
    validate_label_inputs(frames, backend=backend, resource_manifest=manifest_file,
                          input_file=input_file, effective_resource=resource_dir,
                          hubbard=hubbard, remote=bool(target and target.is_remote))

    effective_runner = runner or (
        f"neptrain model-worker {backend}" if backend in {"mace", "deepmd", "tace"} else None
    )

    if target is not None and (target.executor == "slurm" or target.is_remote or target.command
                               or target.setup_script or target.environment):
        tmp_input = Path(tempfile.mkdtemp(prefix="neptrain-label-in-"))
        try:
            size = structures_per_job if target.executor == "slurm" else len(frames)
            if len(frames) > size and len({structure_id(frame) for frame in frames}) != len(frames):
                raise ManualTaskError("label source contains duplicate physical structures")
            batches = [
                write_extxyz(tmp_input / f"batch-{start}.xyz", frames[start:start + size])
                for start in range(0, len(frames), size)
            ]
            inputs: dict[str, str | Path] = {}
            if input_file:
                inputs["input_file"] = input_file
            if manifest_file:
                inputs["manifest.json"] = manifest_file
            if model_path:
                inputs["teacher_model"] = model_path
            if target.executor == "slurm":
                print(f"Submitting {len(frames)} structures in {len(batches)} labeling batches.",
                      file=sys.stderr, flush=True)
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
                    "teacher_profile": teacher_profile,
                    "n_cpu": n_cpu,
                },
                input_files=inputs,
                structure_batches=[(path, {}) for path in batches],
                max_concurrent=max_concurrent,
                force=force,
                workdir=workdir,
                wait=wait or (target.executor == "process" and not target.is_remote),
                poll_interval=poll_interval,
            )
        finally:
            shutil.rmtree(tmp_input, ignore_errors=True)

    run_dir = _default_task_workdir("label", workdir)
    run_dir.mkdir(parents=True, exist_ok=True)
    labeled_count = 0
    with _local_output(out, force=force) as tmp, tmp.open("wb") as writer:
        for start in range(0, len(frames), structures_per_job):
            batch_dir = run_dir / f"batch_{start // structures_per_job + 1:04d}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            write_extxyz(batch_dir / "input.xyz", frames[start:start + structures_per_job])
            res = dispatch_label(
                backend=backend,
                structures_file=batch_dir / "input.xyz",
                work_dir=batch_dir,
                output_file=batch_dir / "labeled.xyz",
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
                n_cpu=n_cpu, teacher_profile=teacher_profile,
            )
            with Path(res.output_file).open("rb") as reader:
                shutil.copyfileobj(reader, writer)
            labeled_count += len(res.frames)
    return ManualTaskResult(
        operation_id="local-label",
        kind="label",
        state="completed",
        output_path=str(out),
        workdir=str(run_dir),
        metrics={"labeled_count": labeled_count},
    )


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
                health=payload.get("health"), pre_failure_frames=payload.get("pre_failure_frames", 8),
                bad_tail_frames=payload.get("bad_tail_frames", 2),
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
                n_cpu=max(1, int(payload.get("n_cpu", 1))), teacher_profile=payload.get("teacher_profile", "ordinary"),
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
        # Only a worker sharing the operation directory can publish the user output.
        op_dir = root.parent.parent
        op_file = op_dir / "operation.json"
        if op_file.is_file():
            with file_lock(op_dir / ".control.lock"):
                data = _load_operation(op_dir)
                if data["state"] == "running" and not data["target"].get("host"):
                    raw = dict(data["target"])
                    target = ExecutionTarget.from_mapping(raw.pop("name", "target"), raw)
                    executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
                    handles = _reconcile_manual_submitting(op_dir, data, target, executor)
                    if handles and all(_worker_completed(Path(h.local_bundle)) for h in handles):
                        try:
                            _publish_manual_results(executor, handles, data, op_dir)
                        except (OSError, NepTrainError) as error:
                            data["detail"] = str(error)
                        atomic_write_json(op_file, data)
        return 0
    except Exception as error:
        write_execution_state(root, "FAILED", error=str(error), pid=os.getpid())
        return 1


def _worker_completed(bundle: Path) -> bool:
    state = bundle / "execution.json"
    return (state.is_file() and json.loads(state.read_text()).get("state") == "COMPLETED"
            and (bundle / "result.json").is_file())


def _load_operation(op_dir: Path) -> dict[str, Any]:
    op_file = op_dir / "operation.json"
    if not op_file.is_file():
        raise ManualTaskError(f"manual task operation not found: {op_dir}")
    return json.loads(op_file.read_text(encoding="utf-8"))


def _reconcile_manual_submitting(
    op_dir: Path, data: dict[str, Any], target: ExecutionTarget, executor: Any
) -> list[TaskHandle]:
    """Recover a missing submission receipt without resubmitting the job."""
    def ordered(current):
        merged = {h.task_id: h for h in [*(TaskHandle.from_mapping(h) for h in data.get("retained", [])), *current]}
        return [merged[k] for k in data["order"]] if data.get("order") else current

    if data.get("handles"):
        return ordered([TaskHandle.from_mapping(h) for h in data["handles"]])
    if data.get("handle"):
        return ordered([TaskHandle.from_mapping(data["handle"])])
    tag = data.get("submission_tag")
    bundles = [Path(path) for path in data.get("bundle_dirs", [])]
    job_id = None
    if tag and hasattr(executor, "find_job_by_name"):
        if len(bundles) > (target.tasks_per_job or 1):
            job_id = executor.find_job_by_name(tag, array_index=1)
        else:
            job_id = executor.find_job_by_name(tag)
    elif hasattr(executor, "reconcile_bundle") and not bundles:
        adopted = executor.reconcile_bundle(Path(data["bundle_dir"]), remote_bundle=data.get("remote_bundle"))
        if adopted:
            data.update(handle=adopted.to_dict(), state="running")
            atomic_write_json(op_dir / "operation.json", data)
            return ordered([adopted])
    if not job_id:
        data["state"] = "failed"
        data["detail"] = "interrupted submission was not found in scheduler"
        atomic_write_json(op_dir / "operation.json", data)
        return []
    if bundles:
        handles = executor.array_handles(bundles, data["remote_bundles"], job_id.split("_", 1)[0])
        data["handles"] = [h.to_dict() for h in handles]
    else:
        bundle = Path(data.get("bundle_dir") or op_dir)
        handle = TaskHandle(
            task_id=bundle.name, executor=target.executor, target_name=target.name,
            local_bundle=str(bundle), remote_bundle=data.get("remote_bundle"),
            job_id=job_id, host=target.host,
        )
        handles = [handle]
        data["handle"] = handle.to_dict()
    data["state"] = "running"
    data["detail"] = f"reconciled interrupted submission (job {job_id})"
    atomic_write_json(op_dir / "operation.json", data)
    return ordered(handles)


def _manual_result(handle):
    meta, artifacts = load_task_result(handle.local_bundle)
    if meta["task_id"] != handle.task_id or "output" not in artifacts:
        raise PermanentExecutionError(f"unexpected result for {handle.task_id}")
    return meta, artifacts["output"]


def _publish_manual_results(executor, handles, data, op_dir):
    from NepTrain.core.manual_bundle import _locked_file

    missing = []
    for handle in handles:
        try:
            _manual_result(handle)
        except PermanentExecutionError:
            missing.append(handle)
    if len(missing) == 1:
        executor.collect(missing[0])
    elif missing:
        executor.collect_many(missing)

    out = Path(data["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with _locked_file(out.with_name(f".{out.name}.neptrain-owner")) as owner:
        owner.seek(0)
        owners = owner.read().splitlines()
        previous = owners[-1] if owners else ""
        current = data.get("owner_id", data["operation_id"])
        if previous and previous not in (data.get("previous_owner"), current):
            raise ManualTaskError(f"output {out} is now owned by another operation")
        if not (previous == current and data.get("published_sha256") and out.is_file()
                and file_sha256(out) == data["published_sha256"]):
            _check_output_writable(out, force=data.get("force", False))
            metrics = {}
            with staged_output(out) as tmp:
                with tmp.open("wb") as writer:
                    for handle in handles:
                        meta, artifact = _manual_result(handle)
                        with artifact.open("rb") as reader:
                            shutil.copyfileobj(reader, writer)
                        if len(handles) == 1:
                            metrics = meta["metrics"]
                        else:
                            fields = ("labeled_count",) if data["kind"] == "label" else (
                                "frame_count", "trajectories", "completed_trajectories", "failed_trajectories")
                            for field in fields:
                                metrics[field] = metrics.get(field, 0) + meta["metrics"][field]
                if len(handles) > 1 and data["kind"] == "md":
                    metrics["completed"] = True
                digest = file_sha256(tmp)
                if data.get("published_sha256") and data["published_sha256"] != digest:
                    raise ManualTaskError("collected results differ from the published operation")
                data.update(metrics=metrics, published_sha256=digest)
                atomic_write_json(op_dir / "operation.json", data)
                if previous != current:
                    owner.write(current + "\n")
                    owner.flush()
                    os.fsync(owner.fileno())
        data.update(state="completed", detail="")
        data["jobs"] = [{"index": i, "task_id": h.task_id, "job_id": h.job_id, "state": "completed"}
                        for i, h in enumerate(handles)]


def _operation_result(data: dict[str, Any], op_dir: Path) -> ManualTaskResult:
    return ManualTaskResult(
        operation_id=data["operation_id"], kind=data["kind"], state=data["state"],
        output_path=data.get("output_path"), workdir=str(op_dir),
        metrics=data.get("metrics"), jobs=data.get("jobs"), detail=data.get("detail", ""),
    )


def inspect_manual_operation(workdir: str | Path) -> ManualTaskResult:
    op_dir = Path(workdir).expanduser().resolve()
    with file_lock(op_dir / ".control.lock"):
        data = _load_operation(op_dir)
        if data["state"] == "completed":
            out = Path(data["output_path"])
            if out.is_file():
                if data.get("published_sha256") and file_sha256(out) != data["published_sha256"]:
                    raise ManualTaskError(f"output already exists with different content: {out}")
                return _operation_result(data, op_dir)
            # Repair from verified local artifacts even after Slurm drops accounting.
            raw = dict(data["target"])
            target = ExecutionTarget.from_mapping(raw.pop("name", "target"), raw)
            executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
            handles = _reconcile_manual_submitting(op_dir, data, target, executor)
            if handles:
                _publish_manual_results(executor, handles, data, op_dir)
                atomic_write_json(op_dir / "operation.json", data)
                return _operation_result(data, op_dir)
        if data["state"] in {"failed", "cancelled"}:
            return _operation_result(data, op_dir)
        target_raw = dict(data["target"])
        tname = target_raw.pop("name", "target")
        target = ExecutionTarget.from_mapping(tname, target_raw)
        executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
        handles = _reconcile_manual_submitting(op_dir, data, target, executor)
        if handles:
            statuses = (
                executor.inspect_many(handles) if len(handles) > 1
                else {handles[0].task_id: executor.inspect(handles[0])}
            )
            missing = data.setdefault("unknown_since", {})
            for h in handles:
                if statuses[h.task_id].state == "unknown":
                    since = missing.setdefault(h.task_id, time.time())
                    if time.time() - since >= 300:
                        statuses[h.task_id] = TaskStatus("failed", "scheduler lost the job for 300 seconds")
                else:
                    missing.pop(h.task_id, None)
            data["jobs"] = [{"index": i, "task_id": h.task_id, "job_id": h.job_id,
                             "state": statuses[h.task_id].state} for i, h in enumerate(handles)]
            if all(statuses[h.task_id].is_terminal for h in handles):
                errors = [(h, statuses[h.task_id]) for h in handles if statuses[h.task_id].state != "completed"]
                if errors:
                    handle, status = next((e for e in errors if e[1].state == "failed"), errors[0])
                    data.update(state=status.state, detail=f"{handle.task_id}: {status.detail}")
                else:
                    try:
                        _publish_manual_results(executor, handles, data, op_dir)
                    except PermanentExecutionError:
                        invalid = []
                        for handle in handles:
                            try:
                                executor.collect(handle)
                                _manual_result(handle)
                            except PermanentExecutionError:
                                invalid.append(handle.task_id)
                        if not invalid:
                            raise
                        data.update(state="failed", invalid_results=invalid, detail="missing or damaged task results")
                        for job in data["jobs"]:
                            if job["task_id"] in invalid:
                                job["state"] = "failed"
            atomic_write_json(op_dir / "operation.json", data)
        return _operation_result(data, op_dir)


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


def retry_manual_operation(workdir: str | Path) -> ManualTaskResult:
    op_dir = Path(workdir).expanduser().resolve()
    with file_lock(op_dir / ".control.lock"):
        data = _load_operation(op_dir)
        target_raw = dict(data["target"])
        target = ExecutionTarget.from_mapping(target_raw.pop("name", "target"), target_raw)
        executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
        handles = _reconcile_manual_submitting(op_dir, data, target, executor)
        absent = not handles
        if absent:
            paths = data.get("bundle_dirs") or [data["bundle_dir"]]
            destinations = data.get("remote_bundles") or [data.get("remote_bundle")]
            fresh = [TaskHandle(task_id=Path(p).name, executor=target.executor, target_name=target.name,
                                local_bundle=p, remote_bundle=d, host=target.host) for p, d in zip(paths, destinations)]
            pending_ids = {h.task_id for h in fresh}
            by_id = {h.task_id: h for h in [*(TaskHandle.from_mapping(h) for h in data.get("retained", [])), *fresh]}
            handles = [by_id[k] for k in data.get("order", list(by_id))]
        else:
            statuses = executor.inspect_many(handles)
        retry = ([h for h in handles if h.task_id in pending_ids] if absent else
                 [h for h in handles if h.task_id in data.get("invalid_results", ()) or statuses[h.task_id].state in {"failed", "cancelled"} or
                 (statuses[h.task_id].state == "unknown" and
                  time.time() - data.get("unknown_since", {}).get(h.task_id, time.time()) >= 300)])
        if not retry:
            return _operation_result(data, op_dir)
        bundles = [Path(h.local_bundle) for h in retry]
        destinations = [h.remote_bundle or h.local_bundle for h in retry]
        tag = f"nep-retry-{uuid.uuid4().hex[:12]}"
        data.update(state="submitting", handle=None, handles=[], order=[h.task_id for h in handles],
                    retained=[h.to_dict() for h in handles if h not in retry], submission_tag=tag,
                    bundle_dirs=[str(p) for p in bundles] if len(retry) > 1 else [],
                    remote_bundles=destinations, bundle_dir=str(bundles[0]), remote_bundle=destinations[0],
                    unknown_since={}, detail="retrying failed tasks")
        atomic_write_json(op_dir / "operation.json", data)
        commands = [f"{target.command or 'neptrain'} manual-worker {shlex.quote(d)}" for d in destinations]
        if len(retry) > 1:
            launched = executor.launch_array(bundles, worker_commands=commands, job_name=tag,
                                             max_concurrent=data.get("max_concurrent", DEFAULT_MAX_CONCURRENT))
            data["handles"] = [h.to_dict() for h in launched]
        else:
            data["handle"] = executor.launch(bundles[0], worker_command=commands[0], job_name=tag).to_dict()
        data["state"] = "running"
        data.pop("jobs", None)
        data.pop("invalid_results", None)
        atomic_write_json(op_dir / "operation.json", data)
        return _operation_result(data, op_dir)


def cancel_manual_operation(workdir: str | Path) -> ManualTaskResult:
    op_dir = Path(workdir).expanduser().resolve()
    with file_lock(op_dir / ".control.lock"):
        data = _load_operation(op_dir)
        if data["state"] in {"completed", "failed", "cancelled"}:
            return _operation_result(data, op_dir)
        target_raw = dict(data["target"])
        tname = target_raw.pop("name", "target")
        target = ExecutionTarget.from_mapping(tname, target_raw)
        executor = build_executor(target, workflow_id=f"manual-{op_dir.name}")
        handles = _reconcile_manual_submitting(op_dir, data, target, executor)
        if handles:
            if len(handles) > 1:
                executor.cancel_many(handles)
            else:
                executor.cancel(handles[0])
            data.update(state="cancelled", detail="cancelled by user")
            atomic_write_json(op_dir / "operation.json", data)
        return _operation_result(data, op_dir)


def manual_operation_logs(workdir: str | Path) -> list[str]:
    op_dir = Path(workdir).expanduser().resolve()
    data = _load_operation(op_dir)
    raw = dict(data["target"])
    target = ExecutionTarget.from_mapping(raw.pop("name", "target"), raw)
    if target.is_remote:
        from NepTrain.runtime.transport import Transport
        transport = Transport(target)
        handles = [TaskHandle.from_mapping(h) for h in (
            list(data.get("retained", [])) + (data.get("handles") or ([data["handle"]] if data.get("handle") else []))
        )]
        pairs = []
        for h in handles:
            if h.remote_bundle:
                bundle = Path(h.remote_bundle)
                pairs.append((bundle / "worker.log", Path(h.local_bundle) / "worker.log"))
                if h.job_id:
                    name = f"slurm-{h.job_id}.out"
                    pairs.extend([(bundle / name, Path(h.local_bundle) / name),
                                  (bundle.parent / name, op_dir / name)])
        import tarfile
        by_remote = dict(pairs)
        if by_remote:
            remote_archive = f"/tmp/neptrain-logs-{uuid.uuid4().hex}.tar.gz"
            script = """python3 - "$@" <<'PYLOG'
import sys, tarfile
from pathlib import Path
with tarfile.open(sys.argv[1], "w:gz", dereference=True) as archive:
    for index, raw in enumerate(sys.argv[2:]):
        p = Path(raw).expanduser()
        if p.is_file() and not p.is_symlink():
            archive.add(p, arcname=str(index), recursive=False)
PYLOG"""
            try:
                transport.run_script(script, remote_archive, *map(str, by_remote), check=True)
                with tempfile.TemporaryDirectory() as scratch:
                    local = Path(scratch) / "logs.tar.gz"
                    transport.copy(f"{target.host}:{remote_archive}", str(local))
                    with tarfile.open(local) as archive:
                        for i, dest in enumerate(by_remote.values()):
                            try:
                                member = archive.getmember(str(i))
                            except KeyError:
                                continue
                            if member.isfile():
                                with staged_output(dest) as tmp, tmp.open("wb") as writer:
                                    shutil.copyfileobj(archive.extractfile(member), writer)
            finally:
                transport.run(["rm", "-f", remote_archive], check=False)
    return sorted(
        str(p)
        for p in op_dir.rglob("*")
        if p.is_file() and (p.name.endswith(".log") or p.name.startswith("slurm-"))
    )
