"""Distributed worker entry point (``neptrain stage-worker <bundle_dir>``).

Uses ``NepTrain.backends.dispatch`` (the exact same backend gateway as manual CLI
and local workflows) so request/result contracts never drift.
"""

from __future__ import annotations

from functools import partial
import os
from pathlib import Path
from typing import Any

from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.runtime.bundle import (
    verify_task_bundle,
    write_execution_state,
    write_task_result,
)
from NepTrain.scientific.data import structure_id
from NepTrain.scientific.select import compute_structure_descriptors
from NepTrain.scientific.structures import read_structures
from .stages.select import select_files
from .stages.train import TRAINING_PLOT_FILES


def _run_stage_train(root: Path, payload: dict[str, Any], inputs: dict[str, Path]) -> tuple[dict[str, Path], dict[str, Any]]:
    out_dir = root / "output"
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    backend = str(payload["backend"])
    use_parent = bool(payload.get("restart")) and "checkpoint.pt" in inputs
    # Cross-generation TorchNEP training loads weights via finetune_from (new LR/schedule/epochs),
    # while GPUMD continues via restart_file + continue_steps.
    restart_file = inputs.get("checkpoint.pt") if (use_parent and backend != "torchnep") else None
    finetune_file = (
        inputs.get("checkpoint.pt")
        if (use_parent and backend == "torchnep")
        else inputs.get("finetune.pt")
    )
    res = dispatch_train(
        backend=backend,
        train_file=inputs["train.xyz"],
        config_file=inputs["nep.in"],
        work_dir=work_dir,
        output_model=out_dir / "nep.txt",
        test_file=inputs.get("test.xyz"),
        response_file=inputs.get("response.xyz"),
        restart_file=restart_file,
        finetune_file=finetune_file,
        continue_steps=int(payload.get("continue_steps", 10000)),
        device=str(payload.get("device", "cuda")),
        torch_backend=str(payload.get("torch_backend", "bmm")),
        precision=str(payload.get("precision", "float32")),
        use_compile=bool(payload.get("use_compile", False)),
        seed=int(payload.get("seed", 20260721)),
    )
    artifacts: dict[str, Path] = {"model": res.model_file}
    if res.checkpoint_file:
        artifacts["checkpoint"] = res.checkpoint_file
    if res.loss_file:
        artifacts["loss"] = res.loss_file
    artifacts.update({name: res.raw.outputs[name] for name in TRAINING_PLOT_FILES if name in res.raw.outputs})
    return artifacts, dict(res.metrics)


def _run_stage_explore(root: Path, payload: dict[str, Any], inputs: dict[str, Path]) -> tuple[dict[str, Path], dict[str, Any]]:
    out_dir = root / "output"
    work_dir = out_dir / "md"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_traj = out_dir / "trajectory.xyz"
    atoms = read_structures(inputs["structure.xyz"])[0]
    res = dispatch_md(
        backend=str(payload["backend"]),
        atoms=atoms,
        model_file=inputs["nep.txt"],
        work_dir=work_dir,
        output_file=out_traj,
        temperature=float(payload["temperature"]),
        pressure_gpa=float(payload.get("pressure_gpa", 0.0)),
        steps=int(payload["steps"]),
        seed=int(payload["seed"]),
        replica=int(payload.get("replica", 1)),
        spin=bool(payload.get("spin", False)),
        template_path=inputs.get("template.in"),
        inference_backend=str(payload.get("inference_backend", "auto")),
        lmp_command=payload.get("lmp_command"),
        mpiexec=payload.get("mpiexec"),
        mpi_ranks=max(1, int(payload.get("mpi_ranks", 1))),
        pre_failure_frames=int(payload.get("pre_failure_frames", 8)),
        bad_tail_frames=max(1, int(payload.get("bad_tail_frames", 2))),
        health=payload.get("health") or {},
        route_id=str(payload.get("route_id", "")),
        route_fingerprint=str(payload.get("route_fingerprint", "")),
    )
    artifacts: dict[str, Path] = {}
    if res.trajectory.is_file():
        artifacts["trajectory"] = res.trajectory
    return artifacts, {
        "completed": bool(res.completed),
        "failure_reason": str(res.failure_reason or ""),
        "requested_steps": int(payload["steps"]),
        "diagnostic": res.diagnostic_timing(inputs.get("template.in")) if getattr(res, "health_report", None) else {},
    }


def _run_stage_select(root: Path, payload: dict[str, Any], inputs: dict[str, Path]) -> tuple[dict[str, Path], dict[str, Any]]:
    seeds: dict[tuple[str, str], Any] = {}
    seeds_file = inputs.get("seeds.xyz")
    if seeds_file and seeds_file.is_file():
        seed_frames = read_structures(seeds_file, allow_empty=True)
        seed_keys = payload.get("seed_keys") or []
        for idx, sframe in enumerate(seed_frames):
            if idx < len(seed_keys) and isinstance(seed_keys[idx], (list, tuple)) and len(seed_keys[idx]) == 2:
                rfp, ssid = str(seed_keys[idx][0]), str(seed_keys[idx][1])
            else:
                rfp = str(sframe.info.get("_neptrain_seed_route_fp") or "")
                ssid = str(sframe.info.get("_neptrain_seed_struct_id") or structure_id(sframe))
            seeds[(rfp, ssid)] = sframe
    describe = partial(compute_structure_descriptors, nep_model=inputs["nep.txt"])
    return select_files(root / "output", payload, inputs, describe, seeds)


def _run_stage_label(root: Path, payload: dict[str, Any], inputs: dict[str, Path]) -> tuple[dict[str, Path], dict[str, Any]]:
    out_dir = root / "output"
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    res = dispatch_label(
        backend=str(payload["backend"]),
        structures_file=inputs["structures.xyz"],
        work_dir=work_dir,
        output_file=out_dir / "labeled.xyz",
        input_file=inputs.get("input_file"),
        resource_dir=Path(payload["resource_dir"]) if payload.get("resource_dir") else None,
        manifest_file=inputs.get("manifest.json"),
        kpoint_mode=str(payload.get("kpoint_mode", "auto")),
        kpoints=payload.get("kpoints"),
        kspacing=payload.get("kspacing"),
        gamma_centered=bool(payload.get("gamma_centered", True)),
        constrained_elements=payload.get("constrained_elements") or (),
        hubbard=payload.get("hubbard"),
        model_path=inputs.get("teacher_model"),
        model_name=payload.get("model_name"),
        runner=payload.get("runner"),
        device=str(payload.get("device", "auto")),
        precision=str(payload.get("precision", "float32")),
        n_cpu=max(1, int(payload.get("n_cpu", 1))),
    )
    return {"labeled": Path(res.output_file)}, {"labeled_count": len(res.frames)}


def _run_stage_evaluate(root: Path, payload: dict[str, Any], inputs: dict[str, Path]) -> tuple[dict[str, Path], dict[str, Any]]:
    from NepTrain.workflow.stages.evaluate import save_predictions_npz
    from NepTrain.workflow.stages.runtime_adapters import ProductionRuntime

    out_dir = root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = read_structures(inputs["labeled.xyz"], allow_empty=True)
    pred_path = out_dir / "predictions.npz"
    if not frames:
        save_predictions_npz(pred_path, {"energy": [], "forces": []})
        return {"predictions": pred_path}, {"evaluated_count": 0}
    pred = ProductionRuntime().predict(
        inputs["nep.txt"],
        frames,
        str(payload.get("inference_backend", "auto")),
    )
    save_predictions_npz(pred_path, pred)
    return {"predictions": pred_path}, {"evaluated_count": len(frames)}


def run_stage_worker(bundle_dir: str | Path) -> int:
    """Execute one workflow stage task bundle cleanly on any local/remote compute node."""
    root = Path(bundle_dir).expanduser().resolve()
    write_execution_state(root, "RUNNING", pid=os.getpid())
    try:
        descriptor = verify_task_bundle(root)
        kind = str(descriptor["kind"])
        payload = dict(descriptor["payload"])
        inputs = {
            name: root / str(meta["path"])
            for name, meta in (descriptor.get("inputs") or {}).items()
        }
        if kind == "stage_train":
            artifacts, metrics = _run_stage_train(root, payload, inputs)
        elif kind == "stage_explore":
            artifacts, metrics = _run_stage_explore(root, payload, inputs)
        elif kind == "stage_select":
            artifacts, metrics = _run_stage_select(root, payload, inputs)
        elif kind == "stage_label":
            artifacts, metrics = _run_stage_label(root, payload, inputs)
        elif kind == "stage_evaluate":
            artifacts, metrics = _run_stage_evaluate(root, payload, inputs)
        else:
            raise ValueError(f"unsupported stage worker task kind: {kind!r}")

        write_task_result(
            root,
            task_id=str(descriptor["task_id"]),
            artifacts=artifacts,
            metrics=metrics,
        )
        write_execution_state(root, "COMPLETED", pid=os.getpid())
        return 0
    except Exception as error:
        write_execution_state(root, "FAILED", error=str(error), pid=os.getpid())
        return 1
