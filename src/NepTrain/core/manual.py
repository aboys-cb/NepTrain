"""Submit, monitor and collect prepared standalone operations."""

from __future__ import annotations

from datetime import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import time
import traceback
import uuid
from typing import Any, Mapping, Sequence, TextIO

from ase.io.extxyz import XYZError

from .xyz import read_atoms, write_extxyz
from .content_addressing import canonical_sha256, file_sha256, is_regular_file
from .execution import ExecutionError, ExecutionTarget, ExecutionTransport, process_worker_script
from .persistence import atomic_write_json
from .scientific_data import ScientificDataError, labeled_input_structure_ids, validate_labeled_frames
from .slurm import (
    ACTIVE_STATES as _SLURM_ACTIVE,
    FAILURE_STATES as _SLURM_FAILURE,
    SlurmScript,
    parse_submission_job_id,
    query_job,
    render_script,
    setup_line,
)
from .spin import write_spin_extxyz
from .manual_bundle import (
    ManualOperation,
    ManualTaskError,
    _locked_file,
    _now,
    _progress,
    _read_json,
    _verify_operation_bundle,
    load_operation,
    prepare_labeling,
    prepare_md,
    prepare_training,
)


_SCHEDULER_MISSING_GRACE_SECONDS = 300.0
_TERMINAL_SCHEDULER_STATES = _SLURM_FAILURE | {"COMPLETED", "LOST"}


def load_manual_project(project: str | Path | None) -> tuple[dict[str, Any], Path]:
    """Read manual-command defaults and their base directory together."""
    if project is None:
        return {}, Path.cwd()
    from .config import load_config

    path = Path(project).expanduser().resolve()
    config, _ = load_config(path)
    return config, path.parent


def target_from_project(
    project: str | Path | None,
    target_name: str | None,
    *,
    route: str,
    sampling_route_id: str | None = None,
) -> ExecutionTarget:
    """Resolve the manual target from a project file or use a local process."""
    config, base = load_manual_project(project)
    return target_from_config(
        config, base, target_name, route=route, sampling_route_id=sampling_route_id
    )


def target_from_config(
    config: Mapping[str, Any],
    base: Path,
    target_name: str | None,
    *,
    route: str,
    sampling_route_id: str | None = None,
) -> ExecutionTarget:
    """Resolve a target from the same settings used to prepare the operation.

    Parameters
    ----------
    config : mapping
        Loaded project settings, or an empty mapping for a standalone run.
    base : Path
        Project directory used to resolve local setup scripts.
    target_name : str or None
        Explicit target, taking precedence over the route and stage defaults.
    route : str
        Stage role in the execution configuration.
    sampling_route_id : str or None, optional
        Sampling route whose target overrides the stage default.

    Returns
    -------
    ExecutionTarget
        Target used for both preparation and submission.
    """
    if not config:
        if target_name not in {None, "local"}:
            raise ManualTaskError("--target requires --project")
        return ExecutionTarget("local", "process")
    execution = config["execution"]
    route_target = None
    if route == "sampling" and sampling_route_id is not None:
        route_target = dict(execution.get("sampling_route_targets") or {}).get(
            sampling_route_id
        )
    name = target_name or route_target or execution["stage_targets"][route]
    try:
        raw = dict(execution["targets"][name])
    except KeyError as error:
        raise ManualTaskError(f"unknown execution target: {name}") from error
    setup = raw.get("setup_script")
    if setup and not Path(str(setup)).expanduser().is_absolute():
        candidate = (base / str(setup)).resolve()
        if candidate.is_file():
            raw["setup_script"] = str(candidate)
    return ExecutionTarget.from_mapping(name, raw)


def _resolve(root: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _archive_worker_state(job: Path, result_file: Path) -> None:
    existing = [
        path
        for path in (
            job / "execution.json",
            job / "result.json",
            result_file,
            job / "calculation",
        )
        if path.exists()
    ]
    if not existing:
        return
    archive = (
        job
        / "attempts"
        / datetime.now().strftime("worker-%Y%m%d-%H%M%S-%f")
    )
    archive.mkdir(parents=True)
    for path in existing:
        shutil.move(str(path), archive / path.name)


def run_manual_worker(root_path: str | Path, index: int) -> int:
    operation = load_operation(root_path)
    descriptor = _verify_operation_bundle(operation.root)
    jobs = descriptor["jobs"]
    if index < 0 or index >= len(jobs):
        raise ManualTaskError(f"job index out of range: {index}")
    job_meta = jobs[index]
    job = operation.jobs_root / f"{index:06d}"
    request = _read_json(operation.root / job_meta["request"])
    execution = job / "execution.json"
    lock_path = job / ".worker.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        descriptor = _verify_operation_bundle(operation.root)
        if _completed_job_is_collectable(operation, job, descriptor):
            if operation.target.host is None:
                _publish_if_ready(operation)
            return 0
        try:
            result_file = _expected_job_result(operation, job)
            _archive_worker_state(job, result_file)
            atomic_write_json(
                execution,
                {
                    "state": "RUNNING",
                    "operation_id": operation.operation_id,
                    "operation_spec_sha256": descriptor["spec_sha256"],
                    "job_index": index,
                    "pid": os.getpid(),
                    "started_at": _now(),
                },
            )
            calculation_dir = job / "calculation"
            calculation_dir.mkdir()
            if operation.kind == "train":
                from .training import TrainingRequest, train

                result = train(
                    TrainingRequest(
                        config_file=_resolve(operation.root, request["config_file"]),
                        train_file=_resolve(operation.root, request["train_file"]),
                        output_dir=calculation_dir,
                        test_file=_resolve(operation.root, request.get("test_file")),
                        restart_file=_resolve(
                            operation.root, request.get("restart_file")
                        ),
                        device=request["device"],
                        torch_backend=request["torch_backend"],
                        precision=request["precision"],
                        use_compile=bool(request["use_compile"]),
                        seed=int(request["seed"]),
                    ),
                    request["backend"],
                )
                shutil.copy2(result.best_model, result_file)
                metrics = {"backend": result.backend}
            elif operation.kind == "label":
                from NepTrain.backends.labeling.interface import LabelRequest, label

                result = label(
                    LabelRequest(
                        source=_resolve(operation.root, request["source"]),
                        output_file=result_file,
                        work_dir=calculation_dir,
                        settings={
                            "input_file": _resolve(
                                operation.root,
                                request.get("input_file"),
                            ),
                            "resource_dir": _resolve(
                                operation.root,
                                request.get("resource_dir"),
                            ),
                            "resource_manifest": _resolve(
                                operation.root,
                                request.get("resource_manifest"),
                            ),
                            "n_cpu": int(request["n_cpu"]),
                            "use_gamma": bool(request["use_gamma"]),
                            "kpoint_mode": request["kpoint_mode"],
                            "constrained_elements": request.get("constrained_elements"),
                            "hubbard": request.get("hubbard"),
                            "kspacing": request.get("kspacing"),
                            "ka": tuple(request["ka"]),
                            "profile": request["teacher_profile"],
                            "model_file": _resolve(
                                operation.root,
                                request.get("model_file"),
                            ),
                            "model_name": request.get("model_name"),
                            "runner": request.get("runner"),
                            "device": request.get("device", "cuda"),
                            "precision": request.get(
                                "precision",
                                "float32",
                            ),
                        },
                    ),
                    request["backend"],
                )
                written = read_atoms(result_file, index=":")
                written_frames = (
                    written if isinstance(written, list) else [written]
                )
                try:
                    validate_labeled_frames(written_frames)
                    frame_ids = labeled_input_structure_ids(written_frames)
                except ScientificDataError as error:
                    raise ManualTaskError(
                        f"label job {index} produced invalid labels: {error}"
                    ) from error
                expected_ids = [str(value) for value in job_meta["frame_ids"]]
                if frame_ids != expected_ids:
                    raise ManualTaskError(
                        f"label job {index} result structures do not match its "
                        "input frame identities and order"
                    )
                metrics = {
                    "backend": result.backend,
                    "origin": result.provenance.get("origin"),
                    "provenance": dict(result.provenance),
                    "frames": len(written_frames),
                }
            elif operation.kind == "md":
                from .md import MdRequest, run_md

                atoms = read_atoms(
                    _resolve(operation.root, request["source"]), index=0
                )
                result = run_md(
                    MdRequest(
                        atoms=atoms,
                        model_file=_resolve(
                            operation.root, request["model_file"]
                        ),
                        output_dir=calculation_dir,
                        output_file=result_file,
                        temperature=float(request["temperature"]),
                        steps=int(request["steps"]),
                        seed=int(request.get("seed", 12345)),
                        pressure=float(request["pressure"]),
                        ensemble=request["ensemble"],
                        template_path=_resolve(
                            operation.root, request.get("template_path")
                        ),
                        spin=bool(request["spin"]),
                        spin_temperature=request.get("spin_temperature"),
                        inference_backend=request["inference_backend"],
                        lmp_command=request["lmp"],
                        mpiexec=request["mpiexec"],
                        mpi_ranks=int(request["mpi_ranks"]),
                        pre_failure_frames=int(request["pre_failure_frames"]),
                        bad_tail_frames=int(request["bad_tail_frames"]),
                        health=dict(request.get("health") or {}),
                    ),
                    request["backend"],
                )
                metrics = {
                    "backend": result.backend,
                    "temperature": request["temperature"],
                    "completed": result.completed,
                    "last_step": result.last_step,
                    "failure_code": result.failure_code,
                }
            else:
                raise ManualTaskError(f"unsupported manual task: {operation.kind}")
            artifact = {
                "path": str(result_file.relative_to(job)),
                "sha256": file_sha256(result_file),
                "size": result_file.stat().st_size,
            }
            result_descriptor = {
                "protocol": "neptrain.manual-job-result.v1",
                "operation_id": operation.operation_id,
                "operation_spec_sha256": descriptor["spec_sha256"],
                "job_index": index,
                "kind": operation.kind,
                "completed_at": _now(),
                "artifact": artifact,
                "metrics": metrics,
            }
            if operation.kind == "label":
                result_descriptor["frame_ids"] = frame_ids
                result_descriptor["frame_count"] = len(frame_ids)
            elif operation.kind == "md":
                trajectory = read_atoms(result_file, index=":")
                trajectory_frames = (
                    trajectory if isinstance(trajectory, list) else [trajectory]
                )
                if not trajectory_frames:
                    raise ManualTaskError(
                        f"MD job {index} produced an empty trajectory"
                    )
                result_descriptor["frame_count"] = len(trajectory_frames)
            atomic_write_json(job / "result.json", result_descriptor)
            atomic_write_json(
                execution,
                {
                    "state": "COMPLETED",
                    "operation_id": operation.operation_id,
                    "operation_spec_sha256": descriptor["spec_sha256"],
                    "job_index": index,
                    "pid": os.getpid(),
                    "completed_at": _now(),
                },
            )
            if operation.target.host is None:
                try:
                    _publish_if_ready(operation)
                except Exception as error:
                    descriptor = _read_json(operation.descriptor)
                    descriptor["collection_error"] = str(error)
                    atomic_write_json(operation.descriptor, descriptor)
            return 0
        except Exception as error:
            atomic_write_json(
                execution,
                {
                    "state": "FAILED",
                    "operation_id": operation.operation_id,
                    "operation_spec_sha256": descriptor.get("spec_sha256"),
                    "job_index": index,
                    "pid": os.getpid(),
                    "failed_at": _now(),
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
            return 1


def _remote_root(operation: ManualOperation) -> str:
    assert operation.target.work_root
    return (
        operation.target.work_root.rstrip("/")
        + "/manual/"
        + operation.operation_id
    )


def _deploy_remote(operation: ManualOperation) -> str:
    target = operation.target
    transport = ExecutionTransport(target)
    remote = _remote_root(operation)
    descriptor = _verify_operation_bundle(operation.root)
    token = f"{os.getpid()}-{time.time_ns()}"
    archive = operation.root.parent / (
        f".{operation.operation_id}-{token}.tar.gz"
    )
    try:
        if remote.startswith("~/"):
            _progress(f"{operation.kind}: resolving remote home on {target.name}")
            remote = transport.resolve_remote_path(remote)
        _progress(f"{operation.kind}: packing portable task inputs")
        with tarfile.open(archive, "w:gz") as handle:
            handle.add(operation.root, arcname=operation.operation_id)
        remote_parent = remote.rsplit("/", 1)[0]
        remote_archive = f"{remote_parent}/.incoming/{archive.name}"
        descriptor_sha256 = file_sha256(operation.descriptor)
        _progress(f"{operation.kind}: creating remote run directory on {target.name}")
        prepared = transport.run_script(
            """set -eo pipefail
parent=$1
destination=$2
expected=$3
mkdir -p -- "$parent/.incoming"
if [ -e "$destination" ]; then
  if [ ! -f "$destination/operation.json" ]; then
    printf '%s\\n' INCOMPLETE
    exit 0
  fi
  actual=$(sha256sum "$destination/operation.json" | cut -d' ' -f1)
  if [ "$actual" != "$expected" ]; then
    echo "remote manual task conflicts with local operation identity: $destination" >&2
    exit 17
  fi
  if (cd "$destination" && sha256sum -c input-manifest.sha256 >/dev/null); then
    printf '%s\\n' READY
  else
    printf '%s\\n' INCOMPLETE
  fi
  exit 0
fi
printf '%s\\n' MISSING
""",
            remote_parent,
            remote,
            descriptor_sha256,
        )
        if prepared.returncode != 0:
            raise ManualTaskError(
                (prepared.stderr or prepared.stdout).strip()
            )
        if prepared.stdout.strip().splitlines()[-1:] == ["READY"]:
            _progress(f"{operation.kind}: remote task already verified at {remote}")
            return remote
        _progress(
            f"{operation.kind}: uploading {archive.stat().st_size} bytes to {target.name}"
        )
        transport.copy(
            archive,
            f"{target.host}:{remote_archive}",
            check=True,
        )
        _progress(f"{operation.kind}: extracting remote task bundle")
        published = transport.run_script(
            """set -eo pipefail
parent=$1
destination=$2
archive=$3
expected_archive=$4
expected_descriptor=$5
token=$6
name=$7
lock="$parent/.$name.deploy.lock"
if ! mkdir "$lock" 2>/dev/null; then
  if [ -f "$destination/operation.json" ]; then
    actual=$(sha256sum "$destination/operation.json" | cut -d' ' -f1)
    if [ "$actual" = "$expected_descriptor" ] && \
       (cd "$destination" && sha256sum -c input-manifest.sha256 >/dev/null); then
      exit 0
    fi
  fi
  echo "another deployment owns $destination; retry later" >&2
  exit 75
fi
temporary="$parent/.$name.extracting-$token"
cleanup() {
  rm -f -- "$archive"
  rm -rf -- "$temporary"
  rmdir "$lock" 2>/dev/null || true
}
trap cleanup EXIT
actual=$(sha256sum "$archive" | cut -d' ' -f1)
[ "$actual" = "$expected_archive" ]
mkdir -p "$temporary"
tar -xzf "$archive" -C "$temporary" --strip-components=1
[ -f "$temporary/operation.json" ]
actual=$(sha256sum "$temporary/operation.json" | cut -d' ' -f1)
[ "$actual" = "$expected_descriptor" ]
(cd "$temporary" && sha256sum -c input-manifest.sha256 >/dev/null)
if [ -e "$destination" ]; then
  if [ -f "$destination/operation.json" ]; then
    actual=$(sha256sum "$destination/operation.json" | cut -d' ' -f1)
    if [ "$actual" != "$expected_descriptor" ]; then
      echo "remote manual task conflicts with local operation identity: $destination" >&2
      exit 17
    fi
  fi
  quarantine="$destination.incomplete.$(date +%Y%m%d-%H%M%S).$$"
  mv -- "$destination" "$quarantine"
fi
mv -- "$temporary" "$destination"
(cd "$destination" && sha256sum -c input-manifest.sha256 >/dev/null)
""",
            remote_parent,
            remote,
            remote_archive,
            file_sha256(archive),
            descriptor_sha256,
            token,
            operation.operation_id,
        )
        if published.returncode != 0:
            raise ManualTaskError(
                (published.stderr or published.stdout).strip()
            )
    finally:
        archive.unlink(missing_ok=True)
    _progress(f"{operation.kind}: remote task ready at {remote}")
    return remote


def _slurm_script(
    operation: ManualOperation, root: str, indices: Sequence[int]
) -> str:
    target = operation.target
    if not indices:
        raise ManualTaskError("no jobs selected for submission")
    array = ",".join(str(value) for value in indices)
    if len(indices) > 1:
        array += f"%{_read_json(operation.descriptor)['max_concurrent']}"
    setup = setup_line(
        target.setup_script,
        local=target.host is None,
    )
    worker = shlex.join(
        [
            *shlex.split(target.command),
            "manual-worker",
            root,
            "${SLURM_ARRAY_TASK_ID}",
        ]
    ).replace("'${SLURM_ARRAY_TASK_ID}'", '"${SLURM_ARRAY_TASK_ID}"')
    return render_script(
        SlurmScript(
            job_name=f"nt-{operation.operation_id}",
            output_path=f"{root}/logs/scheduler-%A_%a.out",
            workdir=root,
            command=worker,
            partition=str(target.partition),
            time_limit=target.time,
            qos=target.qos,
            cpus_per_task=target.cpus_per_task,
            gpus_per_node=target.gpus_per_node,
            directives=target.directives,
            environment=target.environment,
            setup_line=setup,
            array=array,
        )
    )


def _run_local_worker(operation: ManualOperation, index: int) -> int:
    target = operation.target
    # Source-only Python callers may not have an installed console script.
    if (
        target.command == "neptrain" and not target.setup_script
        and not target.environment and shutil.which("neptrain") is None
    ):
        return run_manual_worker(operation.root, index)
    root = str(operation.root)
    script = process_worker_script(
        target, root, ["manual-worker", root, str(index)],
        setup=setup_line(target.setup_script, local=True),
    )
    # Leave the CLI's stdout available for the final JSON response.
    code = subprocess.run(["bash", "-c", script], cwd=root, stdout=2, check=False).returncode
    if code and code != 75:
        job = operation.jobs_root / f"{index:06d}"
        with _locked_file(job / ".worker.lock"):
            execution = job / "execution.json"
            if not is_regular_file(execution):
                atomic_write_json(execution, {
                    "state": "FAILED", "operation_id": operation.operation_id,
                    "operation_spec_sha256": _read_json(operation.descriptor)["spec_sha256"],
                    "job_index": index, "failed_at": _now(),
                    "error": f"local worker exited with code {code} before recording execution",
                })
    return code


def submit_operation(
    operation: ManualOperation,
    *,
    wait: bool = False,
    poll_interval: float = 10.0,
) -> dict[str, Any]:
    if operation.target.executor == "process":
        operation = load_operation(operation.root)
        if operation.target.host:
            raise ManualTaskError(
                "remote process targets are not supported for manual steps; "
                "use a Slurm target or run the command on that platform"
            )
        _progress(
            f"{operation.kind}: running {operation.shard_count} local job(s)"
        )
        for index in range(operation.shard_count):
            _progress(
                f"{operation.kind}: local job {index + 1}/{operation.shard_count}"
            )
            code = _run_local_worker(operation, index)
            if code:
                status = refresh_operation(operation)
                raise ManualTaskError(f"local worker {index} exited with code {code}: {status['reason']}")
        status = refresh_operation(operation)
        if status["state"] != "complete":
            raise ManualTaskError(status["reason"])
        return status
    if os.environ.get("SLURM_JOB_ID") and operation.target.host is None:
        raise ManualTaskError("submit manual Slurm tasks from a login node")
    with _locked_file(operation.root / ".control.lock"):
        descriptor = _verify_operation_bundle(operation.root)
        if not descriptor.get("job_id"):
            if not descriptor.get("pending_submission"):
                _prepare_initial_submission(operation, descriptor)
            _reconcile_manual_submission(operation, descriptor, mode="submit")
    if wait:
        return wait_operation(operation, poll_interval=poll_interval)
    _progress(f"{operation.kind}: checking initial scheduler state")
    return refresh_operation(operation)


def _result_filename(kind: str) -> str:
    return {
        "train": "nep.txt",
        "label": "labeled.xyz",
        "md": "trajectory.xyz",
    }[kind]


def _expected_job_result(operation: ManualOperation, job: Path) -> Path:
    return job / _result_filename(operation.kind)


def _validate_job_result(
    operation: ManualOperation,
    index: int,
    descriptor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    descriptor = (
        dict(descriptor)
        if descriptor is not None
        else _verify_operation_bundle(operation.root)
    )
    job_meta = descriptor["jobs"][index]
    job = operation.jobs_root / f"{index:06d}"
    execution = _read_json(job / "execution.json")
    if (
        execution.get("state") != "COMPLETED"
        or execution.get("operation_id") != operation.operation_id
        or execution.get("operation_spec_sha256")
        != descriptor["spec_sha256"]
        or int(execution.get("job_index", -1)) != index
    ):
        raise ManualTaskError(f"job {index} execution is not a matching completion")
    result = _read_json(job / "result.json")
    if (
        result.get("protocol") != "neptrain.manual-job-result.v1"
        or result.get("operation_id") != operation.operation_id
        or result.get("operation_spec_sha256") != descriptor["spec_sha256"]
        or int(result.get("job_index", -1)) != index
        or result.get("kind") != operation.kind
    ):
        raise ManualTaskError(f"job {index} result metadata does not match its task")
    record = result.get("artifact")
    if not isinstance(record, Mapping):
        raise ManualTaskError(f"job {index} result has no artifact manifest")
    relative = Path(str(record.get("path", "")))
    if relative.is_absolute() or ".." in relative.parts:
        raise ManualTaskError(f"job {index} result path escapes its job directory")
    artifact = (job / relative).resolve()
    if (
        not is_regular_file(artifact)
        or artifact != _expected_job_result(operation, job).resolve()
        or artifact.stat().st_size != int(record.get("size", -1))
        or file_sha256(artifact) != record.get("sha256")
    ):
        raise ManualTaskError(f"job {index} result artifact drifted or is missing")
    if operation.kind == "label":
        try:
            loaded = read_atoms(artifact, index=":", format="extxyz")
            frames = loaded if isinstance(loaded, list) else [loaded]
            validate_labeled_frames(frames)
            actual_ids = labeled_input_structure_ids(frames)
        except (ScientificDataError, XYZError, ValueError, IndexError, KeyError) as error:
            raise ManualTaskError(f"job {index} labels are invalid: {error}") from error
        expected_ids = [str(value) for value in job_meta.get("frame_ids", [])]
        if (
            int(result.get("frame_count", -1)) != len(expected_ids)
            or list(result.get("frame_ids", [])) != expected_ids
            or actual_ids != expected_ids
        ):
            raise ManualTaskError(
                f"job {index} has missing, duplicate, or reordered label frames"
            )
    return result


def _completed_job_is_collectable(
    operation: ManualOperation,
    job: Path,
    descriptor: Mapping[str, Any] | None = None,
) -> bool:
    try:
        index = int(job.name)
        _validate_job_result(operation, index, descriptor)
    except (ManualTaskError, FileNotFoundError, NotADirectoryError, ValueError):
        return False
    return True


def _sync_remote_results(operation: ManualOperation) -> None:
    descriptor = _read_json(operation.descriptor)
    remote = descriptor.get("remote_root")
    if not remote:
        return
    lock_path = operation.root / ".remote-sync.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        members = []
        incomplete = []
        for index in range(operation.shard_count):
            relative = f"{index:06d}"
            job = operation.jobs_root / relative
            execution = job / "execution.json"
            try:
                state = (
                    _read_json(execution).get("state")
                    if is_regular_file(execution)
                    else None
                )
            except ManualTaskError:
                state = None
            synchronized = state == "FAILED" or (
                state == "COMPLETED"
                and _completed_job_is_collectable(operation, job, descriptor)
            )
            if synchronized:
                continue
            incomplete.append(index)
            members.extend(
                (
                    f"{relative}/execution.json",
                    f"{relative}/result.json",
                    f"{relative}/{_result_filename(operation.kind)}",
                )
            )
        if not incomplete:
            return
        _progress(
            f"{operation.kind}: synchronizing {len(incomplete)} incomplete "
            "remote job(s) in one archive"
        )
        transport = ExecutionTransport(operation.target)
        archived = transport.fetch_paths(
            f"{remote.rstrip('/')}/jobs",
            members,
            operation.jobs_root,
        )
        _progress(
            f"{operation.kind}: received {len(archived)} remote result "
            "path(s)"
        )


def _all_jobs_completed(operation: ManualOperation) -> bool:
    descriptor = _verify_operation_bundle(operation.root)
    for index in range(operation.shard_count):
        job = operation.jobs_root / f"{index:06d}"
        if not _completed_job_is_collectable(operation, job, descriptor):
            return False
    return True


def _ensure_visible_result(
    operation: ManualOperation, output: Path
) -> None:
    visible_result = operation.root / _result_filename(operation.kind)
    if visible_result.resolve() == output.resolve():
        return
    temporary_link = visible_result.with_name(f".{visible_result.name}.link")
    temporary_link.unlink(missing_ok=True)
    temporary_link.symlink_to(os.path.relpath(output, operation.root))
    temporary_link.replace(visible_result)


def _ensure_remote_pointer(
    operation: ManualOperation, remote: str | None
) -> None:
    if not operation.target.host or not remote:
        return
    pointer = operation.root / "remote.txt"
    value = f"host: {operation.target.host}\npath: {remote}\n"
    if not pointer.is_file() or pointer.read_text(encoding="utf-8") != value:
        pointer.write_text(value, encoding="utf-8")


def _final_result_error(
    operation: ManualOperation,
    descriptor: Mapping[str, Any],
) -> str | None:
    record = descriptor.get("result")
    if not isinstance(record, Mapping):
        return "completed operation has no final result manifest"
    output = Path(str(record.get("path", "")))
    if (
        not is_regular_file(output)
        or output.stat().st_size != int(record.get("size", -1))
        or file_sha256(output) != record.get("sha256")
    ):
        return f"final result drifted or is missing: {output}"
    if operation.kind == "label":
        try:
            loaded = read_atoms(output, index=":")
            frames = loaded if isinstance(loaded, list) else [loaded]
            validate_labeled_frames(frames)
            actual_ids = labeled_input_structure_ids(frames)
        except (FileNotFoundError, XYZError, ScientificDataError, ValueError) as error:
            return f"final labeling result is invalid: {error}"
        expected_ids = list(
            descriptor.get("scientific_input", {}).get("frame_ids", [])
        )
        if (
            actual_ids != expected_ids
            or list(record.get("frame_ids", [])) != expected_ids
            or int(record.get("frame_count", -1)) != len(expected_ids)
        ):
            return (
                "final labeling result has missing, duplicate, or reordered "
                "frames"
            )
    return None


def _collect_unlocked(
    operation: ManualOperation, descriptor: dict[str, Any], owner_file: TextIO, owner: str | None
) -> Path:
    _ensure_remote_pointer(operation, descriptor.get("remote_root"))
    output = Path(descriptor["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    if operation.kind == "train":
        _validate_job_result(operation, 0, descriptor)
        shutil.copy2(
            _expected_job_result(
                operation,
                operation.jobs_root / "000000",
            ),
            temporary,
        )
    else:
        frames = []
        for index in range(operation.shard_count):
            _validate_job_result(operation, index, descriptor)
            path = _expected_job_result(
                operation,
                operation.jobs_root / f"{index:06d}",
            )
            loaded = read_atoms(path, index=":")
            frames.extend(loaded if isinstance(loaded, list) else [loaded])
        if operation.kind == "label":
            try:
                validate_labeled_frames(frames)
                actual_ids = labeled_input_structure_ids(frames)
            except ScientificDataError as error:
                raise ManualTaskError(
                    f"cannot merge invalid labels: {error}"
                ) from error
            expected_ids = list(
                descriptor.get("scientific_input", {}).get("frame_ids", [])
            )
            if actual_ids != expected_ids:
                raise ManualTaskError(
                    "label merge detected missing, duplicate, or reordered frames"
                )
        elif not frames:
            raise ManualTaskError("cannot merge an empty MD trajectory")
        if operation.kind == "label":
            write_spin_extxyz(temporary, frames)
            restored = read_atoms(temporary, index=":", format="extxyz")
            restored_frames = (
                restored if isinstance(restored, list) else [restored]
            )
            validate_labeled_frames(restored_frames)
            restored_ids = labeled_input_structure_ids(restored_frames)
            if restored_ids != expected_ids:
                raise ManualTaskError(
                    "label merge did not survive the final extxyz round trip"
                )
        else:
            write_extxyz(temporary, frames)
    # Claim the path before replacing its contents so an interrupted publication
    # cannot be mistaken for a missing output belonging to an earlier run.
    if owner != operation.operation_id:
        owner_file.write(operation.operation_id + "\n")
        owner_file.flush()
        os.fsync(owner_file.fileno())
    if output.exists() or output.is_symlink():
        archive = (
            operation.root
            / "repairs"
            / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        )
        archive.mkdir(parents=True)
        shutil.move(str(output), archive / output.name)
    temporary.replace(output)
    _ensure_visible_result(operation, output)
    descriptor["state"] = "complete"
    descriptor["completed_at"] = _now()
    descriptor["result"] = {
        "path": str(output),
        "sha256": file_sha256(output),
        "size": output.stat().st_size,
    }
    if operation.kind == "label":
        descriptor["result"]["frame_count"] = len(expected_ids)
        descriptor["result"]["frame_ids"] = expected_ids
    descriptor.pop("collection_error", None)
    atomic_write_json(operation.descriptor, descriptor)
    return output


def _collect(operation: ManualOperation) -> Path:
    descriptor = _verify_operation_bundle(operation.root)
    output = Path(descriptor["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with _locked_file(output.with_name(f".{output.name}.neptrain-owner")) as owner_file:
        descriptor = _verify_operation_bundle(operation.root)
        owner_file.seek(0)
        owners = owner_file.read().splitlines()
        owner = owners[-1] if owners else None
        exists = output.exists() or output.is_symlink()
        if descriptor.get("result"):
            if owner and owner != operation.operation_id:
                raise ManualTaskError(f"output {output} is now owned by {owner}")
            if _final_result_error(operation, descriptor) is None:
                return output
            if exists:
                raise ManualTaskError(f"the published output was replaced or changed: {output}")
        elif owner and owner not in {descriptor.get("previous_output_owner"), operation.operation_id}:
            raise ManualTaskError(f"output {output} is now owned by {owner}")
        elif exists and not descriptor.get("replace_output") and owner != operation.operation_id:
            raise ManualTaskError(f"output already exists: {output}; keeping the existing file")
        if not _all_jobs_completed(operation):
            raise ManualTaskError(
                "cannot publish or repair an incomplete manual operation"
            )
        return _collect_unlocked(operation, descriptor, owner_file, owner)


def _publish_if_ready(operation: ManualOperation) -> None:
    with _locked_file(operation.root / ".control.lock"):
        if _all_jobs_completed(operation):
            _collect(operation)


def _run_on_target(
    operation: ManualOperation, command: Sequence[str]
) -> subprocess.CompletedProcess:
    if operation.target.host:
        try:
            return ExecutionTransport(operation.target).run_script(
                'exec "$@"',
                *command,
                timeout=20,
            )
        except ExecutionError as error:
            return subprocess.CompletedProcess(
                list(command),
                124,
                stdout="",
                stderr=str(error),
            )
    try:
        return subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            list(command),
            124,
            stdout="",
            stderr="scheduler command timed out after 20s",
        )


def _slurm_job_state(
    operation: ManualOperation, job_id: str | None
) -> tuple[str | None, str | None]:
    query_errors = []

    def run(command):
        result = _run_on_target(operation, command)
        detail = (result.stderr or result.stdout or "").strip()
        if result.returncode and "invalid job id" not in detail.lower():
            query_errors.append(detail or f"{command[0]} exited {result.returncode}")
        return result

    observation = query_job(run, job_id)
    if query_errors and observation.state not in _SLURM_ACTIVE:
        return None, "; ".join(query_errors)
    return observation.state, None


def refresh_operation(operation: ManualOperation) -> dict[str, Any]:
    with _locked_file(operation.root / ".control.lock"):
        return _refresh_operation(operation)


def _refresh_operation(operation: ManualOperation) -> dict[str, Any]:
    descriptor = _verify_operation_bundle(operation.root)
    if (operation.target.executor == "slurm" and descriptor.get("state") == "prepared" and not descriptor.get("job_id")
            and not descriptor.get("pending_submission") and is_regular_file(operation.root / "job.sbatch")):
        _prepare_initial_submission(operation, descriptor)
    pending_submission = descriptor.get("pending_submission") or descriptor.get("pending_retry")
    if pending_submission:
        pending_submission = not _reconcile_manual_submission(operation, descriptor, mode="recover")
    _sync_remote_results(operation)
    _ensure_remote_pointer(operation, descriptor.get("remote_root"))
    repair_error = None
    if descriptor.get("state") == "complete" and descriptor.get("result"):
        try:
            output = _collect(operation)
            _ensure_visible_result(operation, output)
            descriptor = _verify_operation_bundle(operation.root)
        except (ManualTaskError, FileNotFoundError, NotADirectoryError, ValueError) as error:
            repair_error = str(error)
    scheduler_state = None if pending_submission else descriptor.get("terminal_scheduler_state")
    scheduler_error = None
    if (
        operation.target.executor == "slurm"
        and descriptor.get("job_id")
        and not pending_submission and scheduler_state is None
        and (descriptor.get("state") != "complete" or repair_error)
    ):
        scheduler_state, scheduler_error = _slurm_job_state(
            operation, descriptor.get("job_id")
        )
    changed = False
    if (
        operation.target.executor == "slurm"
        and descriptor.get("job_id")
        and descriptor.get("state") in {"submitted", "cancelling", "failed"}
        and not pending_submission and scheduler_state is None
        and scheduler_error is None
    ):
        missing_since = descriptor.get("scheduler_missing_since")
        if missing_since is None:
            missing_since = time.time()
            descriptor["scheduler_missing_since"] = missing_since
            descriptor["scheduler_missing_observations"] = 1
            changed = True
        else:
            descriptor["scheduler_missing_observations"] = int(
                descriptor.get("scheduler_missing_observations", 0)
            ) + 1
            changed = True
        if time.time() - float(missing_since) >= _SCHEDULER_MISSING_GRACE_SECONDS:
            scheduler_state = "LOST"
            scheduler_error = (
                scheduler_error
                or "job remained absent from squeue and sacct beyond the "
                "scheduler accounting grace period"
            )
    else:
        if descriptor.pop("scheduler_missing_since", None) is not None:
            changed = True
        if descriptor.pop("scheduler_missing_observations", None) is not None:
            changed = True

    if (
        scheduler_state in _TERMINAL_SCHEDULER_STATES
        and not descriptor.get("terminal_scheduler_state")
    ):
        descriptor["terminal_scheduler_state"] = scheduler_state
        changed = True

    states = []
    errors = []
    if repair_error:
        errors.append({"index": None, "error": repair_error})
    for index in range(operation.shard_count):
        path = operation.jobs_root / f"{index:06d}" / "execution.json"
        if not is_regular_file(path):
            states.append("PENDING")
            continue
        try:
            value = _read_json(path)
        except ManualTaskError as error:
            states.append("INVALID")
            errors.append({"index": index, "error": str(error)})
            continue
        state = str(value.get("state", "UNKNOWN"))
        if state == "COMPLETED":
            try:
                _validate_job_result(operation, index, descriptor)
            except (ManualTaskError, FileNotFoundError, NotADirectoryError, ValueError) as error:
                state = "INVALID"
                errors.append({"index": index, "error": str(error)})
        states.append(state)
        if state == "FAILED":
            errors.append({"index": index, "error": value.get("error", "")})
    terminal_scheduler_failure = (
        (
            scheduler_state in _SLURM_FAILURE
            and scheduler_state != "CANCELLED"
        )
        or scheduler_state == "LOST"
    )
    if terminal_scheduler_failure:
        failed_indices = {item["index"] for item in errors}
        for index, shard_state in enumerate(states):
            if shard_state != "COMPLETED" and index not in failed_indices:
                errors.append(
                    {
                        "index": index,
                        "error": (
                            f"Slurm job ended in {scheduler_state}"
                            if scheduler_state != "LOST"
                            else "Slurm job disappeared from queue and accounting"
                        ),
                    }
                )
    cancellation_requested = descriptor.get("state") == "cancelling"
    if scheduler_state == "CANCELLED":
        failed_indices = {item["index"] for item in errors}
        for index, shard_state in enumerate(states):
            if shard_state != "COMPLETED" and index not in failed_indices:
                errors.append(
                    {
                        "index": index,
                        "error": "job was cancelled before producing a valid result",
                    }
                )
        descriptor["state"] = "cancelled"
        descriptor["cancelled_at"] = _now()
        changed = True
    elif descriptor.get("state") == "cancelled":
        failed_indices = {item["index"] for item in errors}
        for index, shard_state in enumerate(states):
            if shard_state != "COMPLETED" and index not in failed_indices:
                errors.append(
                    {
                        "index": index,
                        "error": "job was cancelled before producing a valid result",
                    }
                )
    if pending_submission:
        state = "submitting"
        reason = "Submission receipt is unconfirmed; task retry reconciles the same submission."
    elif descriptor.get("submission_rejection"):
        state = "failed"
        reason = descriptor["submission_rejection"]
    elif descriptor.get("state") == "cancelled":
        state = "cancelled"
        reason = f"{states.count('COMPLETED')}/{operation.shard_count} jobs completed before cancellation"
    elif cancellation_requested:
        state = "cancelling"
        reason = (
            f"cancellation requested; {states.count('COMPLETED')}/"
            f"{operation.shard_count} jobs completed"
        )
    elif repair_error:
        state = "damaged"
        reason = repair_error
    elif (
        errors and operation.target.executor == "slurm" and descriptor.get("job_id")
        and scheduler_state not in _TERMINAL_SCHEDULER_STATES
    ):
        state = "running" if scheduler_state == "RUNNING" else "submitted"
        reason = "some shards failed; waiting for the current Slurm attempt to end"
    elif errors:
        state = "failed"
        reason = f"{len(errors)} of {operation.shard_count} jobs failed"
    elif states and all(value == "COMPLETED" for value in states):
        if descriptor.get("state") != "complete":
            try:
                _collect(operation)
                descriptor = _verify_operation_bundle(operation.root)
            except OSError:
                raise
            except Exception as error:
                descriptor["collection_error"] = str(error)
                descriptor["state"] = "failed"
                changed = True
                errors.append({"index": None, "error": str(error)})
        if errors:
            state = "failed"
            reason = "all jobs completed but the final result could not be published"
        else:
            state = "complete"
            reason = "all jobs completed and the final result was published"
    elif any(value == "RUNNING" for value in states) or scheduler_state == "RUNNING":
        state = "running"
        reason = f"{states.count('COMPLETED')}/{operation.shard_count} jobs completed"
    elif scheduler_state == "COMPLETED":
        missing = [
            index for index, shard_state in enumerate(states)
            if shard_state != "COMPLETED"
        ]
        errors.extend(
            {
                "index": index,
                "error": "Slurm completed without a job result",
            }
            for index in missing
        )
        state = "failed"
        reason = f"{len(missing)} jobs produced no result"
    else:
        state = descriptor.get("state", "prepared")
        reason = f"{states.count('COMPLETED')}/{operation.shard_count} jobs completed"
    if state in {"failed", "cancelled"} and descriptor.get("state") != state:
        descriptor["state"] = state
        changed = True
    if changed:
        atomic_write_json(operation.descriptor, descriptor)
    next_action = None
    if pending_submission:
        next_action = f"neptrain task retry {shlex.quote(str(operation.root))}"
    elif state in {"prepared", "submitted", "running", "cancelling"}:
        next_action = f"neptrain task wait {shlex.quote(str(operation.root))}"
    elif state in {"failed", "cancelled", "damaged"} and states.count("COMPLETED") != operation.shard_count:
        next_action = f"neptrain task retry {shlex.quote(str(operation.root))}"
    return {
        "protocol": "neptrain.manual-status.v1",
        "operation_id": operation.operation_id,
        "kind": operation.kind,
        "state": state,
        "reason": reason,
        "job_id": None if pending_submission else descriptor.get("job_id"),
        "scheduler_state": None if pending_submission else scheduler_state,
        "scheduler_error": scheduler_error,
        "completed": states.count("COMPLETED"),
        "failed": len(errors),
        "total": operation.shard_count,
        "result": (
            descriptor.get("result", {}).get("path")
            if state == "complete" and isinstance(descriptor.get("result"), Mapping)
            else None
        ),
        "remote_directory": descriptor.get("remote_root"),
        "run_directory": str(operation.root),
        "next_action": next_action,
        "jobs": [
            {"index": index, "state": shard_state}
            for index, shard_state in enumerate(states)
        ],
        "errors": errors,
    }


def wait_operation(
    operation: ManualOperation, *, poll_interval: float = 10.0
) -> dict[str, Any]:
    previous: tuple[Any, ...] | None = None
    while True:
        status = refresh_operation(operation)
        snapshot = (
            status["state"],
            status["scheduler_state"],
            status["completed"],
            status["failed"],
        )
        if snapshot != previous:
            scheduler = status["scheduler_state"] or "UNKNOWN"
            _progress(
                f"{operation.kind}: state={status['state']}, "
                f"scheduler={scheduler}, "
                f"completed={status['completed']}/{status['total']}, "
                f"failed={status['failed']}"
            )
            previous = snapshot
        if status["state"] in {
            "complete",
            "failed",
            "cancelled",
            "damaged",
        }:
            return status
        time.sleep(max(0.2, poll_interval))


def cancel_operation(operation: ManualOperation) -> dict[str, Any]:
    with _locked_file(operation.root / ".control.lock"):
        return _cancel_operation(operation)


def _cancel_operation(operation: ManualOperation) -> dict[str, Any]:
    status = _refresh_operation(operation)
    if status["state"] == "complete":
        raise ManualTaskError("operation is already complete")
    if status["state"] == "cancelled":
        return status
    if (
        status["state"] == "failed"
        and status.get("scheduler_state") not in _SLURM_ACTIVE
    ):
        raise ManualTaskError("operation has already failed; use task retry")
    descriptor = _read_json(operation.descriptor)
    if status["state"] == "submitting":
        _reconcile_manual_submission(operation, descriptor, mode="close")
        status = _refresh_operation(operation)
        if status["state"] in {"cancelled", "complete", "failed"}:
            return status
    job_id = status["job_id"]
    if not job_id:
        raise ManualTaskError("operation has no submitted Slurm job")
    _progress(f"{operation.kind}: cancelling Slurm job {job_id}")
    completed = _run_on_target(operation, ["scancel", str(job_id)])
    if completed.returncode != 0:
        refreshed = _refresh_operation(operation)
        if refreshed["state"] in {"complete", "failed", "cancelled"}:
            return refreshed
        if refreshed.get("scheduler_state") is not None:
            raise ManualTaskError((completed.stderr or completed.stdout).strip())
    descriptor["state"] = "cancelling"
    cancellation = {
        "requested_at": _now(),
        "job_id": str(job_id),
        "completed_jobs": status["completed"],
    }
    if completed.returncode != 0:
        cancellation["scheduler_response"] = (
            completed.stderr or completed.stdout
        ).strip()
    descriptor.setdefault("cancellations", []).append(cancellation)
    atomic_write_json(operation.descriptor, descriptor)
    return _refresh_operation(operation)


def retry_failed(operation: ManualOperation) -> dict[str, Any]:
    with _locked_file(operation.root / ".control.lock"):
        return _retry_failed(operation)


def _retry_failed(operation: ManualOperation) -> dict[str, Any]:
    if operation.target.executor != "slurm":
        raise ManualTaskError("retry is only needed for submitted Slurm operations")
    descriptor = _verify_operation_bundle(operation.root)
    if (not descriptor.get("job_id") and not descriptor.get("pending_submission")
            and (descriptor.get("submission_rejection") or descriptor.get("cancelled_at")
                 or (descriptor.get("state") == "prepared" and is_regular_file(operation.root / "job.sbatch")))):
        _prepare_initial_submission(operation, descriptor)
    if descriptor.get("pending_retry") or descriptor.get("pending_submission"):
        _reconcile_manual_submission(operation, descriptor, mode="submit")
        return _refresh_operation(operation)
    status = _refresh_operation(operation)
    if status["state"] == "cancelling":
        raise ManualTaskError(
            "cancellation is not terminal yet; wait for task status to report "
            "cancelled before retrying"
        )
    if not status["job_id"] or status["scheduler_state"] not in _TERMINAL_SCHEDULER_STATES:
        raise ManualTaskError("cannot retry until the current Slurm attempt is confirmed terminal")
    descriptor = _verify_operation_bundle(operation.root)
    failed = [
        index
        for index in range(operation.shard_count)
        if not _completed_job_is_collectable(
            operation,
            operation.jobs_root / f"{index:06d}",
            descriptor,
        )
    ]
    if not failed:
        raise ManualTaskError(
            "operation has no failed jobs; fix the reported collection error "
            "and run task status again"
        )
    remote = descriptor.get("remote_root") or str(operation.root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result_entry = _result_filename(operation.kind)
    retry_entries = ["execution.json", "result.json", result_entry]
    retry_entries.append("calculation")
    if operation.target.host:
        transport = ExecutionTransport(operation.target)
        _progress(
            f"{operation.kind}: archiving {len(failed)} failed remote job(s)"
        )
        commands = ["set -eo pipefail"]
        for index in failed:
            job = f"{remote}/jobs/{index:06d}"
            attempt = f"{job}/attempts/{stamp}"
            commands.append(f"mkdir -p {shlex.quote(attempt)}")
            for name in retry_entries:
                source = f"{job}/{name}"
                commands.append(
                    f"if test -e {shlex.quote(source)}; then "
                    f"mv {shlex.quote(source)} {shlex.quote(attempt + '/' + name)}; fi"
                )
        archived = transport.run_script(
            "\n".join(commands),
        )
        if archived.returncode != 0:
            raise ManualTaskError(
                (archived.stderr or archived.stdout or "remote retry archival failed").strip()
            )
    for index in failed:
        job = operation.jobs_root / f"{index:06d}"
        attempt = job / "attempts" / stamp
        attempt.mkdir(parents=True)
        for name in retry_entries:
            path = job / name
            if path.exists():
                shutil.move(str(path), attempt / name)
    script = operation.root / "retry.sbatch"
    script.write_text(_slurm_script(operation, remote, failed), encoding="utf-8")
    descriptor["pending_retry"] = {
        "name": "nt-retry-" + canonical_sha256([operation.operation_id, stamp])[:20],
        "indices": failed,
        "script_sha256": file_sha256(script),
    }
    atomic_write_json(operation.descriptor, descriptor)
    _reconcile_manual_submission(operation, descriptor, mode="submit")
    return _refresh_operation(operation)


def _prepare_initial_submission(operation: ManualOperation, descriptor: dict) -> None:
    legacy = descriptor.get("state") == "prepared" and is_regular_file(operation.root / "job.sbatch")
    descriptor.pop("submission_rejection", None)
    remote = str(operation.root)
    if operation.target.host:
        if legacy:
            remote = ExecutionTransport(operation.target).resolve_remote_path(_remote_root(operation))
        else:
            remote = descriptor.get("remote_root") or _deploy_remote(operation)
        descriptor["remote_root"] = remote
    indices = list(range(operation.shard_count))
    script = _slurm_script(operation, remote, indices)
    descriptor["pending_submission"] = {
        "name": f"nt-{operation.operation_id}" if legacy else f"nt-{uuid.uuid4().hex}",
        "legacy": legacy,
        "indices": indices,
        "script_sha256": hashlib.sha256(script.encode()).hexdigest(),
    }
    atomic_write_json(operation.descriptor, descriptor)


def _reconcile_manual_submission(operation: ManualOperation, descriptor: dict, *, mode: str) -> bool:
    initial = "pending_submission" in descriptor
    key = "pending_submission" if initial else "pending_retry"
    intent = descriptor[key]
    name = intent["name"]
    root = descriptor.get("remote_root") or str(operation.root)
    journal = f"{root}/.{name}"
    script = ""
    if mode == "submit" and not intent.get("legacy"):
        if initial:
            script = _slurm_script(operation, root, intent["indices"])
            (operation.root / "job.sbatch").write_text(script, encoding="utf-8")
        else:
            script = (operation.root / "retry.sbatch").read_text(encoding="utf-8")
        if hashlib.sha256(script.encode()).hexdigest() != intent["script_sha256"]:
            raise ManualTaskError("Slurm script changed after preparation")
    receipt = ExecutionTransport(operation.target).slurm_submission_receipt(
        journal, name, "adopt" if intent.get("legacy") else mode, script,
    )
    kind, _, value = receipt.partition(" ")
    if kind == "CLOSED" or (kind == "ERROR" and mode == "close"):
        descriptor.pop(key)
        descriptor.update(state="cancelled", cancelled_at=_now())
        atomic_write_json(operation.descriptor, descriptor)
        return True
    if kind == "ERROR":
        descriptor.pop(key)
        if initial:
            descriptor.update(state="failed", submission_rejection=value)
        atomic_write_json(operation.descriptor, descriptor)
        if mode == "submit":
            raise ManualTaskError(f"Slurm rejected submission: {value}")
        return True
    job_id = parse_submission_job_id(value) if kind == "JOB" else None
    if job_id is None:
        if mode != "recover":
            raise ManualTaskError(f"Slurm receipt is unconfirmed; check {journal} or repeat task retry.")
        return False
    descriptor.pop(key)
    _progress(f"{operation.kind}: submitted Slurm job {job_id}")
    descriptor["state"] = "submitted"
    descriptor["job_id"] = job_id
    descriptor.pop("terminal_scheduler_state", None)
    descriptor.pop("cancelled_at", None)
    descriptor.pop("scheduler_missing_since", None)
    descriptor.pop("scheduler_missing_observations", None)
    descriptor.pop("collection_error", None)
    descriptor["attempts"].append(
        {"submitted_at": _now(), "job_id": job_id, "indices": intent["indices"]}
    )
    atomic_write_json(operation.descriptor, descriptor)
    return True


def operation_logs(operation: ManualOperation) -> list[str]:
    descriptor = _read_json(operation.descriptor)
    logs_root = operation.root / "logs"
    local_logs = sorted(logs_root.glob("scheduler-*.out"))
    if descriptor.get("state") == "complete":
        expected_logs = {
            f"scheduler-{attempt['job_id']}_{index}.out"
            for attempt in descriptor.get("attempts", [])
            if str(attempt.get("job_id", "")).isdigit()
            for index in attempt.get("indices", [])
        }
        if expected_logs and expected_logs.issubset(
            {path.name for path in local_logs}
        ):
            return [str(path) for path in local_logs]
    remote = descriptor.get("remote_root")
    if operation.target.host and remote:
        transport = ExecutionTransport(operation.target)
        _progress(f"{operation.kind}: listing remote scheduler logs")
        remote_logs = f"{remote.rstrip('/')}/logs"
        listed = transport.run_script(
            """find "$1" -maxdepth 1 -type f \
-name 'scheduler-*.out' -print
""",
            remote_logs,
        )
        if listed.returncode != 0:
            raise ManualTaskError(
                (listed.stderr or listed.stdout or "cannot list remote logs").strip()
            )
        names = []
        for value in listed.stdout.splitlines():
            name = Path(value).name
            if not re.fullmatch(r"scheduler-[A-Za-z0-9_.-]+\.out", name):
                continue
            names.append(name)
        if names:
            _progress(
                f"{operation.kind}: synchronizing {len(names)} scheduler "
                "log(s) in one archive"
            )
            transport.fetch_paths(remote_logs, names, logs_root)
    return [
        str(path)
        for path in sorted(logs_root.glob("scheduler-*.out"))
    ]


__all__ = [
    "ManualOperation",
    "ManualTaskError",
    "cancel_operation",
    "load_manual_project",
    "load_operation",
    "operation_logs",
    "prepare_labeling",
    "prepare_md",
    "prepare_training",
    "refresh_operation",
    "retry_failed",
    "run_manual_worker",
    "submit_operation",
    "target_from_config",
    "target_from_project",
    "wait_operation",
]
