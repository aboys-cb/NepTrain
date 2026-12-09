"""Prepare standalone operations and verify their persisted inputs and identity."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sys
from typing import Any, Mapping, Sequence

from NepTrain import NepTrainError
from .xyz import write_extxyz
from .structures import StructureReadError, read_structures
from .content_addressing import canonical_sha256, file_sha256, is_regular_file
from .execution_protocol import ExecutionTarget
from .persistence import atomic_write_json
from .config import DEFAULT_MAX_CONCURRENT, DEFAULT_STRUCTURES_PER_LABEL_JOB
from .scientific_data import STRUCTURE_ID_VERSION, structure_id
from .spin import SpinDataError, validate_spin_dataset


class ManualTaskError(RuntimeError, NepTrainError):
    """Raised when a manual step cannot be prepared, run, or collected."""


@dataclass(frozen=True)
class ManualOperation:
    root: Path
    operation_id: str
    kind: str
    target: ExecutionTarget
    shard_count: int

    @property
    def descriptor(self) -> Path:
        return self.root / "operation.json"

    @property
    def jobs_root(self) -> Path:
        return self.root / "jobs"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _progress(message: str) -> None:
    print(f"[NepTrain] {message}", file=sys.stderr, flush=True)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError) as error:
        raise ManualTaskError(
            f"cannot read task metadata {path}: {error}"
        ) from error
    if not isinstance(value, Mapping):
        raise ManualTaskError(f"task metadata {path} must contain an object")
    return dict(value)


def _manual_spec(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    spec = {
        key: descriptor.get(key)
        for key in (
            "operation_id",
            "kind",
            "structure_id_version",
            "target",
            "output",
            "max_concurrent",
            "jobs",
            "scientific_input",
            "files",
            "input_manifest",
        )
    }
    if "replace_output" in descriptor:
        spec["replace_output"] = descriptor["replace_output"]
        spec["previous_output_owner"] = descriptor.get("previous_output_owner")
    return spec


@contextmanager
def _locked_file(path: Path):
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield handle


def _checksum_manifest(records: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(f"{record['sha256']}  {record['path']}\n" for record in records).encode("utf-8")


def _verify_operation_bundle(root: Path) -> dict[str, Any]:
    descriptor = _read_json(root / "operation.json")
    protocol = descriptor.get("protocol")
    if protocol != "neptrain.manual-operation.v4":
        if protocol in {
            "neptrain.manual-operation.v1",
            "neptrain.manual-operation.v2",
            "neptrain.manual-operation.v3",
        }:
            raise ManualTaskError(
                "manual run uses an unsafe legacy protocol and cannot be "
                "collected or retried automatically; keep its raw job outputs "
                "and prepare a new v4 run"
            )
        raise ManualTaskError(f"not a NepTrain manual run: {root}")
    if descriptor.get("structure_id_version") != STRUCTURE_ID_VERSION:
        raise ManualTaskError(
            "manual run uses an unsupported structure identity version"
        )
    records = descriptor.get("files", [])
    covered = set()
    for record in records:
        relative = Path(str(record.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ManualTaskError("manual input manifest escapes the run directory")
        path = root / relative
        if (
            not is_regular_file(path)
            or path.stat().st_size != int(record.get("size", -1))
            or file_sha256(path) != record.get("sha256")
        ):
            raise ManualTaskError(f"manual task input drifted: {path}")
        covered.add(relative)
    input_keys = {
        "train": ("train_file", "config_file", "test_file", "restart_file"),
        "label": ("source", "input_file", "resource_manifest", "model_file"),
        "md": ("source", "model_file", "template_path"),
    }
    if descriptor.get("kind") not in input_keys or not descriptor.get("jobs"):
        raise ManualTaskError("manual task requires a supported operation and at least one job")
    required = set()
    setup = descriptor.get("target", {}).get("setup_script")
    if setup and Path(setup) in {Path("inputs/setup.sh"), root / "inputs/setup.sh"}:
        required.add(Path("inputs/setup.sh"))
    for job in descriptor["jobs"]:
        request_path = Path(job["request"])
        if request_path not in covered:
            raise ManualTaskError(f"manual input manifest omits {request_path}; prepare a new run")
        request = _read_json(root / request_path)
        required.update(Path(request[key]) for key in input_keys[descriptor["kind"]] if request.get(key))
    if missing := required - covered:
        raise ManualTaskError(f"manual input manifest omits {min(missing)}; prepare a new run")
    input_manifest = descriptor.get("input_manifest", {})
    manifest_path = root / "input-manifest.sha256"
    manifest = _checksum_manifest(records)
    if (
        input_manifest.get("path") != manifest_path.name
        or hashlib.sha256(manifest).hexdigest() != input_manifest.get("sha256")
        or not is_regular_file(manifest_path)
        or manifest_path.read_bytes() != manifest
    ):
        raise ManualTaskError("manual input checksum manifest drifted or is missing")
    expected = canonical_sha256(_manual_spec(descriptor))
    if descriptor.get("spec_sha256") != expected:
        raise ManualTaskError("manual operation content identity is invalid")
    return descriptor


def _copy(source: Path, destination: Path) -> str:
    source = source.expanduser().resolve()
    if not source.is_file():
        raise ManualTaskError(f"input file does not exist: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return str(destination)


def _frames(source: Path) -> list:
    try:
        return read_structures(source)
    except StructureReadError as error:
        raise ManualTaskError(str(error)) from error


def _operation_id(kind: str, payload: Mapping[str, Any]) -> str:
    digest = canonical_sha256(payload)[:12]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return f"{kind}-{stamp}-{digest}"


def _prepare_root(
    kind: str,
    workdir: str | Path | None,
    payload: Mapping[str, Any],
) -> tuple[Path, str]:
    operation_id = _operation_id(kind, payload)
    root = (
        Path(workdir).expanduser().resolve()
        if workdir
        else (Path.cwd() / "runs" / operation_id).resolve()
    )
    if root.exists():
        raise ManualTaskError(f"run directory already exists: {root}")
    (root / "jobs").mkdir(parents=True)
    (root / "logs").mkdir()
    return root, operation_id


def _output_path(value: str | Path, *, force: bool) -> Path:
    output = Path(value).expanduser().resolve()
    if output.exists() and not force:
        raise ManualTaskError(
            f"output already exists: {output}; pass --force to replace it"
        )
    if output.is_dir():
        raise ManualTaskError(f"output must be a file path: {output}")
    return output


def _write_operation(
    root: Path,
    *,
    operation_id: str,
    kind: str,
    target: ExecutionTarget,
    output: Path,
    replace_output: bool,
    jobs: Sequence[Mapping[str, Any]],
    max_concurrent: int,
    scientific_input: Mapping[str, Any] | None = None,
) -> ManualOperation:
    if max_concurrent < 1:
        raise ManualTaskError("max_concurrent must be at least 1")
    setup = Path(target.setup_script).expanduser() if target.setup_script else None
    if setup and setup.is_file():
        packaged = root / "inputs" / "setup.sh"
        _copy(setup, packaged)
        target = replace(target, setup_script="./inputs/setup.sh" if target.host else str(packaged.resolve()))
    marker = output.with_name(f".{output.name}.neptrain-owner")
    previous_owner = None
    if marker.exists():
        with _locked_file(marker) as handle:
            handle.seek(0)
            owners = handle.read().splitlines()
            previous_owner = owners[-1] if owners else None
    value = {
        "protocol": "neptrain.manual-operation.v4",
        "operation_id": operation_id,
        "kind": kind,
        "structure_id_version": STRUCTURE_ID_VERSION,
        "created_at": _now(),
        "state": "prepared",
        "target": target.to_mapping(),
        "output": str(output.expanduser().resolve()),
        "replace_output": replace_output,
        "previous_output_owner": previous_owner,
        "max_concurrent": int(max_concurrent),
        "jobs": [dict(item) for item in jobs],
        "scientific_input": dict(scientific_input or {}),
        "attempts": [],
    }
    value["files"] = [
        {
            "path": str(path.relative_to(root)),
            "sha256": file_sha256(path),
            "size": path.stat().st_size,
        }
        for directory in (root / "inputs", root / "jobs")
        for path in sorted(directory.rglob("*"))
        if is_regular_file(path)
    ]
    checksum_manifest = root / "input-manifest.sha256"
    checksum_manifest.write_bytes(_checksum_manifest(value["files"]))
    value["input_manifest"] = {
        "path": checksum_manifest.name,
        "sha256": file_sha256(checksum_manifest),
    }
    value["spec_sha256"] = canonical_sha256(_manual_spec(value))
    atomic_write_json(root / "operation.json", value)
    _progress(
        f"{kind}: prepared {len(jobs)} job(s) in {root}"
    )
    return ManualOperation(root, operation_id, kind, target, len(jobs))


def prepare_training(
    train_file: str | Path,
    *,
    backend: str,
    config_file: str | Path,
    output: str | Path,
    workdir: str | Path | None,
    target: ExecutionTarget,
    test_file: str | Path | None = None,
    restart_file: str | Path | None = None,
    device: str = "cuda",
    torch_backend: str = "auto",
    precision: str = "float32",
    use_compile: bool = False,
    seed: int = 20260723,
    force: bool = False,
) -> ManualOperation:
    _progress(f"train: reading inputs from {Path(train_file).expanduser()}")
    payload = {
        "backend": backend,
        "train": str(Path(train_file).expanduser().resolve()),
        "config": str(Path(config_file).expanduser().resolve()),
        "target": target.name,
    }
    output_path = _output_path(output, force=force)
    root, operation_id = _prepare_root("train", workdir, payload)
    job = root / "jobs" / "000000"
    job.mkdir()
    request = {
        "backend": backend,
        "train_file": str(Path(_copy(Path(train_file), job / "train.xyz")).relative_to(root)),
        "config_file": str(Path(_copy(Path(config_file), job / "nep.in")).relative_to(root)),
        "test_file": None,
        "restart_file": None,
        "device": device,
        "torch_backend": torch_backend,
        "precision": precision,
        "use_compile": bool(use_compile),
        "seed": int(seed),
    }
    if test_file:
        request["test_file"] = str(
            Path(_copy(Path(test_file), job / "test.xyz")).relative_to(root)
        )
    if restart_file:
        request["restart_file"] = str(
            Path(_copy(Path(restart_file), job / "restart")).relative_to(root)
        )
    atomic_write_json(job / "request.json", request)
    return _write_operation(
        root,
        operation_id=operation_id,
        kind="train",
        target=target,
        output=output_path,
        replace_output=force,
        jobs=[{"index": 0, "request": "jobs/000000/request.json"}],
        max_concurrent=1,
    )


def validate_label_inputs(frames, *, backend, resource_manifest, input_file,
                          effective_resource, hubbard, remote):
    try:
        _, spin_frames = validate_spin_dataset(
            frames,
            require_mforce=False,
        )
    except SpinDataError as error:
        raise ManualTaskError(
            f"labeling input spin contract is invalid: {error}"
        ) from error
    frame_ids = [structure_id(frame) for frame in frames]
    resource_provenance = None
    resource_manifest_source = None
    if backend == "vasp":
        from NepTrain.backends.labeling.vasp.native import (
            NativeVaspError,
            validate_vasp_input_file,
            validate_vasp_structure,
        )
        from NepTrain.backends.labeling.vasp.resources import (
            VaspResourceError,
            validate_vasp_manifest_elements,
            validate_vasp_resources,
            vasp_element_order,
        )

        if resource_manifest is None:
            raise ManualTaskError(
                "VASP labeling requires --potcar-manifest or "
                "labeling.potcar_manifest_path"
            )
        resource_manifest_source = Path(resource_manifest).expanduser().resolve()
        orders = sorted({vasp_element_order(frame) for frame in frames})
        try:
            electronic_mode = (
                validate_vasp_input_file(input_file, hubbard=hubbard, symbols={s for frame in frames for s in frame.get_chemical_symbols()})
                if input_file is not None
                else "non_spin_polarized"
            )
            for frame in frames:
                validate_vasp_structure(
                    frame,
                    electronic_mode=electronic_mode,
                )
            resource_provenance = validate_vasp_manifest_elements(
                resource_manifest_source,
                orders,
            )
            if not remote:
                resource_provenance["validated_orders"] = [
                    validate_vasp_resources(
                        str(effective_resource),
                        resource_manifest_source,
                        next(
                            frame
                            for frame in frames
                            if vasp_element_order(frame) == order
                        ),
                    )
                    for order in orders
                ]
        except (NativeVaspError, VaspResourceError) as error:
            raise ManualTaskError(str(error)) from error
    elif backend == "abacus":
        from NepTrain.backends.labeling.abacus.io import read_input_file
        from NepTrain.backends.labeling.abacus.native import (
            NativeAbacusError,
            validate_abacus_spin_contract,
        )
        from NepTrain.backends.labeling.abacus.resources import (
            AbacusResourceError,
            validate_abacus_manifest_elements,
            validate_abacus_resources,
        )

        if resource_manifest is None:
            raise ManualTaskError(
                "ABACUS labeling requires --resource-manifest or "
                "labeling.resource_manifest_path"
            )
        resource_manifest_source = Path(resource_manifest).expanduser().resolve()
        orders = sorted(
            {tuple(dict.fromkeys(frame.get_chemical_symbols())) for frame in frames}
        )
        parameters = (
            read_input_file(str(input_file))
            if input_file is not None
            else {}
        )
        require_orbitals = (
            str(parameters.get("basis_type", "pw")).strip().lower() == "lcao"
        )
        try:
            validate_abacus_spin_contract(
                dict(parameters),
                spin_frame=bool(spin_frames),
            )
            resource_provenance = validate_abacus_manifest_elements(
                resource_manifest_source,
                orders,
            )
            if not remote:
                resource_provenance["validated_orders"] = [
                    validate_abacus_resources(
                        str(effective_resource),
                        resource_manifest_source,
                        next(
                            frame
                            for frame in frames
                            if tuple(
                                dict.fromkeys(frame.get_chemical_symbols())
                            )
                            == order
                        ),
                        require_orbitals=require_orbitals,
                    )[0]
                    for order in orders
                ]
        except (AbacusResourceError, NativeAbacusError) as error:
            raise ManualTaskError(str(error)) from error
    return frame_ids, resource_manifest_source, resource_provenance


def prepare_labeling(
    source: str | Path,
    *,
    backend: str,
    output: str | Path,
    workdir: str | Path | None,
    target: ExecutionTarget,
    input_file: str | Path | None = None,
    resource_dir: str | Path | None = None,
    resource_manifest: str | Path | None = None,
    n_cpu: int | None = None,
    use_gamma: bool = False,
    kpoint_mode: str = "auto",
    constrained_elements: list[str] | None = None,
    hubbard: dict | None = None,
    kspacing: float | None = None,
    ka: Sequence[int] = (1, 1, 1),
    structures_per_job: int = DEFAULT_STRUCTURES_PER_LABEL_JOB,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    teacher_profile: str = "ordinary",
    model_file: str | Path | None = None,
    model_name: str | None = None,
    runner: str | None = None,
    device: str = "cuda",
    precision: str = "float32",
    force: bool = False,
) -> ManualOperation:
    from NepTrain.backends.labeling.vasp.hubbard import validate_hubbard
    validate_hubbard(hubbard)
    if hubbard is not None and backend != "vasp":
        raise ManualTaskError("hubbard currently requires backend=vasp")
    if structures_per_job < 1:
        raise ManualTaskError("structures_per_job must be at least 1")
    selected_resource = (
        resource_dir
        if resource_dir is not None
        else target.labeling_resource_path
    )
    effective_resource = None
    if selected_resource is not None:
        resource_path = Path(selected_resource).expanduser()
        if target.host:
            if not resource_path.is_absolute():
                raise ManualTaskError(
                    "remote labeling resource paths must be absolute on the target"
                )
            effective_resource = str(resource_path)
        else:
            effective_resource = str(resource_path.resolve())
    if backend in {"vasp", "abacus"} and not effective_resource:
        raise ManualTaskError(
            f"{backend} labeling requires --resources, "
            "labeling.resource_path, "
            "or execution.targets.<name>.labeling_resource_path"
        )
    if (
        backend in {"vasp", "abacus"}
        and target.host is None
        and not Path(str(effective_resource)).expanduser().is_dir()
    ):
        raise ManualTaskError(
            f"{backend} resource directory does not exist: {effective_resource}"
        )
    effective_n_cpu = int(
        n_cpu
        if n_cpu is not None
        else target.cpus_per_task or 1
    )
    if backend == "model":
        if model_file is None or not Path(model_file).expanduser().is_file():
            raise ManualTaskError(
                "model labeling requires an existing --model"
            )
        if not model_name or not str(model_name).strip():
            raise ManualTaskError("model labeling requires --model-name")
        if not runner or not shlex.split(str(runner)):
            raise ManualTaskError("model labeling requires --runner")
    _progress(f"label: reading structures from {Path(source).expanduser()}")
    output_path = _output_path(output, force=force)
    frames = _frames(Path(source))
    frame_ids, resource_manifest_source, resource_provenance = validate_label_inputs(
        frames, backend=backend, resource_manifest=resource_manifest, input_file=input_file,
        effective_resource=effective_resource, hubbard=hubbard, remote=bool(target.host),
    )
    first_by_id: dict[str, int] = {}
    duplicates = []
    for index, identifier in enumerate(frame_ids):
        if identifier in first_by_id:
            duplicates.append((first_by_id[identifier], index))
        else:
            first_by_id[identifier] = index
    if duplicates:
        first, duplicate = duplicates[0]
        raise ManualTaskError(
            "labeling input contains duplicate physical structures at indices "
            f"{first} and {duplicate}; deduplicate before submission"
        )
    _progress(
        f"label: read {len(frames)} structure(s); "
        f"{structures_per_job} structure(s) per Slurm task"
    )
    payload = {
        "backend": backend,
        "source": str(Path(source).expanduser().resolve()),
        "frames": len(frames),
        "target": target.name,
    }
    root, operation_id = _prepare_root("label", workdir, payload)
    common = root / "inputs"
    copied_input = (
        str(Path(_copy(Path(input_file), common / Path(input_file).name)).relative_to(root))
        if input_file
        else None
    )
    copied_resource_manifest = (
        str(
            Path(
                _copy(
                    resource_manifest_source,
                    common / f"{backend}-resources.json",
                )
            ).relative_to(root)
        )
        if resource_manifest_source is not None
        else None
    )
    copied_model = (
        str(
            Path(
                _copy(
                    Path(model_file),
                    common / Path(model_file).name,
                )
            ).relative_to(root)
        )
        if model_file is not None
        else None
    )
    jobs = []
    for index, start in enumerate(range(0, len(frames), structures_per_job)):
        job = root / "jobs" / f"{index:06d}"
        job.mkdir()
        write_extxyz(
            job / "input.xyz",
            frames[start : start + structures_per_job],
        )
        request = {
            "backend": backend,
            "source": str((job / "input.xyz").relative_to(root)),
            "input_file": copied_input,
            "resource_dir": effective_resource,
            "resource_manifest": copied_resource_manifest,
            "n_cpu": effective_n_cpu,
            "use_gamma": bool(use_gamma),
            "kpoint_mode": kpoint_mode,
            "constrained_elements": constrained_elements,
            "hubbard": hubbard,
            "kspacing": kspacing,
            "ka": [int(value) for value in ka],
            "teacher_profile": teacher_profile,
            "model_file": copied_model,
            "model_name": model_name,
            "runner": runner,
            "device": device,
            "precision": precision,
        }
        atomic_write_json(job / "request.json", request)
        jobs.append(
            {
                "index": index,
                "first_frame": start,
                "frame_count": min(structures_per_job, len(frames) - start),
                "frame_ids": frame_ids[
                    start : start + structures_per_job
                ],
                "request": str((job / "request.json").relative_to(root)),
            }
        )
    return _write_operation(
        root,
        operation_id=operation_id,
        kind="label",
        target=target,
        output=output_path,
        replace_output=force,
        jobs=jobs,
        max_concurrent=max_concurrent,
        scientific_input={
            "structure_id_version": STRUCTURE_ID_VERSION,
            "frame_count": len(frame_ids),
            "frame_ids": frame_ids,
            "labeling_resources": resource_provenance,
        },
    )


def prepare_md(
    source: str | Path,
    *,
    backend: str,
    model_file: str | Path,
    temperatures: Sequence[float],
    output: str | Path,
    workdir: str | Path | None,
    target: ExecutionTarget,
    steps: int,
    seed: int = 12345,
    pressure: float = 0.0,
    ensemble: str = "nvt",
    template_path: str | Path | None = None,
    spin: bool = False,
    spin_temperature: float | None = None,
    inference_backend: str = "auto",
    lmp: str = "lmp",
    mpiexec: str = "mpirun",
    mpi_ranks: int = 1,
    pre_failure_frames: int = 2,
    bad_tail_frames: int = 1,
    health: Mapping[str, Any] | None = None,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    force: bool = False,
) -> ManualOperation:
    _progress(f"md: reading structures from {Path(source).expanduser()}")
    output_path = _output_path(output, force=force)
    frames = _frames(Path(source))
    _progress(
        f"md: read {len(frames)} structure(s) across "
        f"{len(temperatures)} temperature(s)"
    )
    if not temperatures:
        raise ManualTaskError("at least one temperature is required")
    if seed < 1:
        raise ManualTaskError("MD seed must be positive")
    payload = {
        "backend": backend,
        "source": str(Path(source).expanduser().resolve()),
        "frames": len(frames),
        "temperatures": [float(value) for value in temperatures],
        "target": target.name,
    }
    root, operation_id = _prepare_root("md", workdir, payload)
    common = root / "inputs"
    model = str(
        Path(_copy(Path(model_file), common / "nep.txt")).relative_to(root)
    )
    template = (
        str(
            Path(
                _copy(Path(template_path), common / Path(template_path).name)
            ).relative_to(root)
        )
        if template_path
        else None
    )
    jobs = []
    index = 0
    for frame_index, frame in enumerate(frames):
        for temperature in temperatures:
            job = root / "jobs" / f"{index:06d}"
            job.mkdir()
            write_extxyz(job / "input.xyz", frame)
            request = {
                "backend": backend,
                "source": str((job / "input.xyz").relative_to(root)),
                "model_file": model,
                "temperature": float(temperature),
                "steps": int(steps),
                "seed": int(seed) + index,
                "pressure": float(pressure),
                "ensemble": ensemble,
                "template_path": template,
                "spin": bool(spin),
                "spin_temperature": spin_temperature,
                "inference_backend": inference_backend,
                "lmp": lmp,
                "mpiexec": mpiexec,
                "mpi_ranks": int(mpi_ranks),
                "pre_failure_frames": int(pre_failure_frames),
                "bad_tail_frames": int(bad_tail_frames),
                "health": dict(health or {}),
            }
            atomic_write_json(job / "request.json", request)
            jobs.append(
                {
                    "index": index,
                    "frame": frame_index,
                    "input_structure_id": structure_id(frame),
                    "temperature": float(temperature),
                    "request": str((job / "request.json").relative_to(root)),
                }
            )
            index += 1
    return _write_operation(
        root,
        operation_id=operation_id,
        kind="md",
        target=target,
        output=output_path,
        replace_output=force,
        jobs=jobs,
        max_concurrent=max_concurrent,
    )


def load_operation(path: str | Path) -> ManualOperation:
    """Open an operation after verifying its version, identity and input files.

    Parameters
    ----------
    path : str or Path
        Operation directory created by a standalone train, MD or label command.

    Returns
    -------
    ManualOperation
        Persisted operation identity, target and shard count.

    Raises
    ------
    ManualTaskError
        If the bundle has an unsupported protocol or its inputs have changed.
    """
    root = Path(path).expanduser().resolve()
    descriptor = _verify_operation_bundle(root)
    jobs = descriptor.get("jobs", [])
    return ManualOperation(
        root=root,
        operation_id=str(descriptor["operation_id"]),
        kind=str(descriptor["kind"]),
        target=ExecutionTarget.from_mapping(
            str(descriptor["target"]["name"]), descriptor["target"]
        ),
        shard_count=len(jobs),
    )
