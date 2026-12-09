"""Single canonical adapter dispatch shared by manual CLI, local workflows, and distributed workers.

Guarantees all three call sites construct exact backend ``TrainingRequest``,
``MdRequest``, and ``LabelRequest`` contracts and read exact result attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ase import Atoms

from NepTrain.backends.labeling.interface import LabelRequest, LabelResult, label
from NepTrain.backends.md.run import MdRequest, MdResult, run_md
from NepTrain.backends.registry import registry
from NepTrain.backends.training.runner import (
    TrainingError,
    TrainingRequest,
    TrainingResult,
    train,
)
from NepTrain.runtime.persistence import atomic_copy_file
from NepTrain.scientific.data import optional_dataset_issue

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DispatchedTrainResult:
    model_file: Path
    checkpoint_file: Path | None
    loss_file: Path | None
    metrics: dict[str, Any]
    raw: TrainingResult


def dispatch_train(
    *,
    backend: str,
    train_file: Path,
    config_file: Path,
    work_dir: Path,
    output_model: Path,
    test_file: Path | None = None,
    response_file: Path | None = None,
    restart_file: Path | None = None,
    finetune_file: Path | None = None,
    continue_steps: int = 10000,
    device: str = "cuda",
    torch_backend: str = "bmm",
    precision: str = "float32",
    use_compile: bool = False,
    seed: int = 20260721,
) -> DispatchedTrainResult:
    spec = registry.training(backend)

    def _resolve_optional_existing(path: Path | None, role: str) -> Path | None:
        if path is None:
            return None
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise TrainingError(f"explicit training {role} does not exist: {resolved}")
        return resolved

    resolved_test_file: Path | None = None
    if spec.supports_test_file and test_file is not None:
        candidate_test = test_file.expanduser().resolve()
        issue = optional_dataset_issue(candidate_test, role="training.test_path")
        if issue is not None:
            logger.warning("%s", issue)
        else:
            resolved_test_file = candidate_test

    req = TrainingRequest(
        config_file=config_file.expanduser().resolve(),
        train_file=train_file.expanduser().resolve(),
        output_dir=work_dir.expanduser().resolve(),
        test_file=resolved_test_file,
        restart_file=_resolve_optional_existing(restart_file, "restart_file"),
        finetune_file=_resolve_optional_existing(finetune_file, "finetune_file"),
        continue_steps=int(continue_steps),
        device=device,
        torch_backend=torch_backend,
        precision=precision,
        use_compile=bool(use_compile),
        seed=int(seed),
        response_file=_resolve_optional_existing(response_file, "response_file"),
    )
    res: TrainingResult = train(req, backend)
    dest = output_model.expanduser().resolve()
    atomic_copy_file(res.best_model, dest)
    loss_path = res.outputs.get("loss.out") or res.outputs.get("loss")
    if loss_path is None:
        candidate_loss = res.best_model.parent / "loss.out"
        if candidate_loss.is_file():
            loss_path = candidate_loss
    return DispatchedTrainResult(
        model_file=dest,
        checkpoint_file=res.checkpoint if (res.checkpoint and res.checkpoint.is_file()) else None,
        loss_file=loss_path if (loss_path and Path(loss_path).is_file()) else None,
        metrics={"backend": res.backend},
        raw=res,
    )


def dispatch_md(
    *,
    backend: str,
    atoms: Atoms,
    model_file: Path,
    work_dir: Path,
    output_file: Path,
    temperature: float,
    steps: int,
    seed: int = 12345,
    replica: int = 1,
    timestep: float = 0.001,
    ensemble: str = "nvt",
    pressure_gpa: float = 0.0,
    spin: bool = False,
    spin_temperature: float | None = None,
    template_path: Path | None = None,
    inference_backend: str = "auto",
    lmp_command: str | None = None,
    mpiexec: str | None = None,
    mpi_ranks: int = 1,
    pre_failure_frames: int = 8,
    bad_tail_frames: int = 2,
    health: Mapping[str, Any] | None = None,
    route_id: str = "",
    route_fingerprint: str = "",
) -> MdResult:
    registry.md(backend)
    resolved_lmp = lmp_command or os.environ.get("NEPTRAIN_LMP_COMMAND") or "lmp"
    resolved_mpiexec = mpiexec or os.environ.get("NEPTRAIN_MPIEXEC") or "mpirun"
    req = MdRequest(
        atoms=atoms,
        model_file=model_file.expanduser().resolve(),
        output_dir=work_dir.expanduser().resolve(),
        output_file=output_file.expanduser().resolve(),
        temperature=float(temperature),
        steps=int(steps),
        seed=int(seed),
        replica=int(replica),
        timestep=float(timestep),
        ensemble=ensemble,
        pressure=float(pressure_gpa),
        spin=bool(spin),
        spin_temperature=(
            float(spin_temperature if spin_temperature is not None else temperature)
            if spin
            else None
        ),
        template_path=template_path.expanduser().resolve() if template_path else None,
        inference_backend=inference_backend,
        lmp_command=resolved_lmp,
        mpiexec=resolved_mpiexec,
        mpi_ranks=max(1, int(mpi_ranks)),
        pre_failure_frames=max(0, int(pre_failure_frames)),
        bad_tail_frames=max(1, int(bad_tail_frames)),
        health=dict(health or {}),
        route_id=route_id,
        route_fingerprint=route_fingerprint,
    )
    return run_md(req, backend)


def dispatch_label(
    *,
    backend: str,
    structures_file: Path,
    work_dir: Path,
    output_file: Path,
    input_file: Path | None = None,
    resource_dir: Path | None = None,
    manifest_file: Path | None = None,
    kpoint_mode: str = "auto",
    kpoints: Sequence[int] | None = None,
    kspacing: float | None = None,
    gamma_centered: bool = True,
    constrained_elements: Sequence[str] = (),
    hubbard: Mapping[str, Mapping[str, Any]] | None = None,
    model_path: Path | None = None,
    model_name: str | None = None,
    runner: str | None = None,
    device: str = "auto",
    precision: str = "float32",
    n_cpu: int = 1,
    teacher_profile: str = "ordinary",
    flat_single_case: bool = False,
) -> LabelResult:
    spec = registry.labeling(backend)
    effective_backend = "model" if spec.kind == "teacher" else backend
    settings: dict[str, Any] = {
        "n_cpu": max(1, int(n_cpu)),
        "profile": teacher_profile,
        "use_gamma": bool(gamma_centered),
        "kpoint_mode": str(kpoint_mode),
        "flat_single_case": bool(flat_single_case),
    }
    if input_file is not None:
        settings["input_file"] = str(input_file.expanduser().resolve())
    if resource_dir is not None:
        settings["resource_dir"] = str(resource_dir)
    if manifest_file is not None:
        settings["resource_manifest"] = str(manifest_file.expanduser().resolve())
    if kpoints is not None:
        settings["ka"] = [int(x) for x in kpoints]
    if kspacing is not None:
        settings["kspacing"] = float(kspacing)
    if constrained_elements:
        settings["constrained_elements"] = list(constrained_elements)
    if hubbard is not None:
        settings["hubbard"] = dict(hubbard)
    if effective_backend == "model":
        if model_path is not None:
            settings["model_file"] = str(model_path.expanduser().resolve())
        settings["model_name"] = model_name or backend
        settings["runner"] = runner or (
            f"neptrain model-worker {backend}" if backend in {"mace", "deepmd", "tace"} else ""
        )
        settings["device"] = "cpu" if device == "auto" else device
        settings["precision"] = precision
    req = LabelRequest(
        source=structures_file.expanduser().resolve(),
        output_file=output_file.expanduser().resolve(),
        work_dir=work_dir.expanduser().resolve(),
        settings=settings,
    )
    return label(req, effective_backend)
