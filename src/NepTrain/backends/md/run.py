"""Small molecular-dynamics Interface shared by both MD Adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Mapping

import numpy as np
from ase import Atoms
from NepTrain import NepTrainError
from NepTrain.scientific.xyz import iread_extxyz, write_extxyz

from NepTrain.runtime.persistence import atomic_write_json
from NepTrain.scientific.spin import MFORCE_KEY, SPIN_KEY, validate_spin_structure
from .dump import adaptive_dump_interval
from .lammps import LammpsError, run_lammps
from .health import (
    TrajectoryHealthError,
    TrajectoryHealthPolicy,
    classify_trajectory,
)


class MdError(RuntimeError, NepTrainError):
    pass


@dataclass(frozen=True)
class MdRequest:
    atoms: Atoms
    model_file: Path
    output_dir: Path
    output_file: Path
    temperature: float
    steps: int
    seed: int = 12345
    replica: int = 1
    timestep: float = 0.001
    ensemble: str = "nvt"
    pressure: float = 0.0
    spin: bool = False
    spin_temperature: float | None = None
    template_path: Path | None = None
    inference_backend: str = "auto"
    lmp_command: str = "lmp"
    mpiexec: str = "mpirun"
    mpi_ranks: int = 1
    pre_failure_frames: int = 2
    bad_tail_frames: int = 1
    health: Mapping[str, object] = field(default_factory=dict)
    route_id: str = ""
    route_fingerprint: str = ""


@dataclass(frozen=True)
class MdResult:
    backend: str
    trajectory: Path
    run_directory: Path
    inference_backend: str | None = None
    pair_style: str | None = None
    completed: bool = True
    last_step: int | None = None
    failure_code: str | None = None
    failure_reason: str | None = None
    health_report: Path | None = None

    def diagnostic_timing(self, template):
        from .template import route_timestep_ps
        import json

        if not self.health_report:
            return {}
        health = json.loads(self.health_report.read_text())
        halt = health.get("halt") or {}
        codes = health.get("hard_reason_codes") or health.get("reason_codes") or []
        if "max_spin_magnitude_above_limit" in codes:
            codes = [*codes, *(f"spin:{v['element']}:{v['bound']}" for v in health["first_bad_spin_violations"])]
        return dict(signature=halt.get("reason_code") or ",".join(sorted(codes)),
                    bad_step=next((s for s in (halt.get("step"), health.get("first_hard_bad_step"),
                                              health.get("first_bad_step")) if s is not None), None),
                    dump_interval=health.get("dump_interval"),
                    timestep_ps=route_timestep_ps({"template_path": template}, backend=self.backend,
                                                  base_dir=Path.cwd()))


def _template(request: MdRequest) -> str:
    if request.template_path is not None:
        return request.template_path.read_text(encoding="utf-8")
    mode = "spin-" if request.spin else ""
    resource = files("NepTrain.backends.md").joinpath(
        f"templates/{mode}{request.ensemble}.in"
    )
    return resource.read_text(encoding="utf-8")


def _gpumd_failure_reason(returncode: int, stderr: Path, stdout: Path) -> str:
    lines: list[str] = []
    for path in (stderr, stdout):
        if path.is_file():
            lines.extend(
                line.strip()
                for line in path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                if line.strip()
            )
    detail = lines[-1] if lines else "no output detail"
    return f"exit code {returncode}: {detail}"


def _read_gpumd_frames(
    dump: Path,
    *,
    timestep_fs: float,
    dump_interval: int,
    allow_incomplete_tail: bool,
    spin_reference: Atoms | None,
) -> list[Atoms]:
    frames: list[Atoms] = []
    try:
        for index, frame in enumerate(
            iread_extxyz(dump, index=":")
        ):
            time_value = frame.info.get("Time")
            if isinstance(time_value, int | float | np.number):
                step = int(round(float(time_value) / timestep_fs))
            else:
                step = (index + 1) * dump_interval
            frame.info.update(
                Config_type=f"gpumd-step-{step}",
                gpumd_step=step,
                md_step=step,
            )
            if "nep_force" not in frame.arrays:
                if frame.calc is not None and "forces" in frame.calc.results:
                    frame.set_array(
                        "nep_force",
                        np.asarray(frame.calc.results["forces"], dtype=np.float64),
                    )
                elif "force" in frame.arrays:
                    frame.set_array(
                        "nep_force",
                        np.asarray(frame.arrays["force"], dtype=np.float64),
                    )
            if spin_reference is not None:
                for key in (SPIN_KEY, MFORCE_KEY):
                    values = frame.arrays.get(key)
                    if values is None and key == MFORCE_KEY:
                        continue
                    if (
                        values is None
                        or values.shape != (len(frame), 3)
                        or not np.issubdtype(values.dtype, np.floating)
                    ):
                        raise MdError(
                            f"GPUMD dump.xyz frame {index + 1} requires {key}:R:3"
                        )
                if MFORCE_KEY in frame.arrays:
                    frame.set_array("nep_mforce", frame.arrays.pop(MFORCE_KEY))
                active = spin_reference.arrays.get("spin_active")
                if active is not None:
                    if not np.array_equal(frame.numbers, spin_reference.numbers):
                        raise MdError("cannot restore spin_active: GPUMD dump elements changed")
                    frame.set_array("spin_active", active.copy())
            frames.append(frame)
    except (EOFError, OSError, ValueError):
        if not allow_incomplete_tail or not frames:
            raise
    return frames


def _run_gpumd(
    request: MdRequest,
    health_policy: TrajectoryHealthPolicy,
) -> MdResult:
    from .gpumd_io import GpumdInputError, RunInput

    timestep_fs = request.timestep * 1000.0
    atoms = request.atoms
    try:
        if request.spin:
            if request.template_path is None and request.spin_temperature not in (None, request.temperature):
                raise MdError("TSPIN uses one temperature for spins and lattice. Use --temperature or supply a custom --template.")
            if not validate_spin_structure(atoms, require_mforce=False):
                raise MdError("GPUMD spin MD requires spin:R:3 in the input structure")
            if not np.issubdtype(atoms.arrays[SPIN_KEY].dtype, np.floating):
                atoms = atoms.copy()
                atoms.arrays[SPIN_KEY] = atoms.arrays[SPIN_KEY].astype(np.float64)
        run = RunInput(request.model_file)
        if request.template_path is None:
            run.use_default(
                ensemble=request.ensemble,
                temperature=request.temperature,
                pressure=request.pressure,
                steps=request.steps,
                timestep_fs=timestep_fs,
                seed=request.seed,
                spin=request.spin,
            )
        else:
            run.read_run(request.template_path)
            run.configure(
                temperature=request.temperature,
                pressure=request.pressure,
                steps=request.steps,
                timestep_fs=timestep_fs,
                seed=request.seed,
                replica=request.replica,
                route_id=request.route_id,
                route_fingerprint=request.route_fingerprint,
                spin_temperature=request.spin_temperature,
            )
        dump_interval = run.dump_interval(require_spin=request.spin)
        effective_timestep_fs = run.timestep_fs()
        process = run.calculate(atoms, request.output_dir)
    except (GpumdInputError, OSError, ValueError) as error:
        raise MdError(str(error)) from error

    process_completed = process.returncode == 0
    process_failure = (
        None
        if process_completed
        else _gpumd_failure_reason(
            process.returncode, process.stderr, process.stdout
        )
    )
    dump = request.output_dir / "dump.xyz"
    if not dump.is_file():
        if process_failure is None:
            raise MdError("GPUMD completed without dump.xyz")
        raise MdError(
            f"GPUMD failed ({process_failure}) and produced no recoverable trajectory"
        )
    try:
        frames = _read_gpumd_frames(
            dump,
            timestep_fs=effective_timestep_fs,
            dump_interval=dump_interval,
            allow_incomplete_tail=not process_completed,
            spin_reference=atoms if request.spin else None,
        )
    except (EOFError, OSError, ValueError) as error:
        if process_failure is None:
            raise MdError(f"GPUMD produced an unreadable dump.xyz: {error}") from error
        raise MdError(
            f"GPUMD failed ({process_failure}) and produced no recoverable "
            f"trajectory: {error}"
        ) from error
    if not frames:
        raise MdError("GPUMD produced no readable frames in dump.xyz")

    try:
        health = classify_trajectory(
            frames,
            request.atoms,
            process_completed=process_completed,
            policy=health_policy,
            pre_failure_frames=request.pre_failure_frames,
            bad_tail_frames=request.bad_tail_frames,
        )
    except TrajectoryHealthError as error:
        raise MdError(str(error)) from error
    for frame, window in zip(frames, health.windows):
        for drop_key in ("nep_force", "nep_mforce", "force", "forces"):
            frame.arrays.pop(drop_key, None)
        frame.calc = None
        frame.info.update(
            md_window=window,
            md_completed=health.trajectory_completed,
            md_process_completed=health.process_completed,
            md_frame_usable=window not in {"bad_tail", "spin_filtered"},
        )
    health_payload = health.to_dict()
    sample_steps = [f.info.get("md_step", f.info.get("lammps_step")) for f in frames]
    intervals = [b - a for a, b in zip(sample_steps, sample_steps[1:]) if a is not None and b is not None and b > a]
    health_payload["dump_interval"] = int(np.median(intervals)) if intervals else None
    health_payload["process_failure_reason"] = process_failure
    health_path = request.output_dir / "trajectory-health.json"
    atomic_write_json(health_path, health_payload)
    failure_code = None
    failure_reason = None
    if health.first_bad_frame is not None:
        failure_code = "trajectory_health"
        failure_reason = (
            f"trajectory health failed at step {health.first_bad_step}: "
            + health.failure_description()
        )
        if process_failure is not None:
            failure_reason += f"; GPUMD also failed ({process_failure})"
    elif not process_completed:
        failure_code = "gpumd_nonzero_exit"
        failure_reason = process_failure
    request.output_file.parent.mkdir(parents=True, exist_ok=True)
    write_extxyz(request.output_file, frames)
    # Remove redundant raw GPUMD dump.xyz once canonical trajectory.xyz is persisted.
    if dump.resolve() != request.output_file.resolve():
        dump.unlink(missing_ok=True)
    return MdResult(
        backend="gpumd",
        trajectory=request.output_file,
        run_directory=request.output_dir,
        completed=health.trajectory_completed,
        last_step=int(frames[-1].info["md_step"]),
        failure_code=failure_code,
        failure_reason=failure_reason,
        health_report=health_path,
    )


def run_md(request: MdRequest, backend: str) -> MdResult:
    allowed_ensembles = {"nvt", "npt"}
    if backend == "gpumd":
        allowed_ensembles.add("nve")
    if (
        request.template_path is None
        and request.ensemble not in allowed_ensembles
    ):
        choices = ", ".join(sorted(allowed_ensembles))
        raise MdError(f"ensemble must be one of: {choices}")
    if (
        request.steps <= 0
        or request.timestep <= 0
        or request.seed < 1
        or request.replica < 1
    ):
        raise MdError("steps, timestep, seed, and replica must be positive")
    if request.mpi_ranks < 1:
        raise MdError("mpi_ranks must be at least 1")
    if request.pre_failure_frames < 0 or request.bad_tail_frames < 1:
        raise MdError(
            "pre_failure_frames must be non-negative and bad_tail_frames at least 1"
        )
    if backend == "lammps" and request.spin and request.spin_temperature is None:
        raise MdError("spin MD requires spin_temperature")
    try:
        health_policy = TrajectoryHealthPolicy.from_mapping(request.health)
    except TrajectoryHealthError as error:
        raise MdError(str(error)) from error
    if backend == "gpumd":
        return _run_gpumd(request, health_policy)
    if backend != "lammps":
        raise MdError("MD backend must be gpumd or lammps")
    from NepTrain.backends.registry import registry

    lammps_pressure = registry.md("lammps").convert_pressure_from_gpa(request.pressure)
    variables = {
        "temperature": request.temperature,
        "spin_temperature": request.spin_temperature,
        "pressure": lammps_pressure,
        "pressure_gpa": request.pressure,
        "timestep_ps": request.timestep,
        "timestep_fs": request.timestep * 1000.0,
        "steps": request.steps,
        "seed": request.seed,
        "replica": request.replica,
        "route_id": request.route_id,
        "route_fingerprint": request.route_fingerprint,
        "dump_interval": adaptive_dump_interval(request.steps),
    }
    try:
        result = run_lammps(
            atoms=request.atoms,
            model_file=request.model_file,
            output_dir=request.output_dir,
            output_file=request.output_file,
            template=_template(request),
            variables=variables,
            inference_backend=request.inference_backend,
            lmp_command=request.lmp_command,
            mpiexec=request.mpiexec,
            mpi_ranks=request.mpi_ranks,
            spin=request.spin,
            pre_failure_frames=request.pre_failure_frames,
            bad_tail_frames=request.bad_tail_frames,
            health_policy=health_policy,
        )
    except (LammpsError, TrajectoryHealthError) as error:
        raise MdError(str(error)) from error
    return MdResult(
        backend="lammps",
        trajectory=result.trajectory,
        run_directory=request.output_dir,
        inference_backend=result.backend,
        pair_style=result.pair_style,
        completed=result.completed,
        last_step=result.last_step,
        failure_code=result.failure_code,
        failure_reason=result.failure_reason,
        health_report=result.health_report,
    )
