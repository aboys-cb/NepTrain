"""Production and deterministic Toy runtimes for the 6-stage workflow engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np

from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.backends.registry import registry
from NepTrain.config.schema import ProjectConfig
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.scientific.descriptors import (
    ELEMENTWISE_MEAN_STD,
    GLOBAL_MEAN,
    Nep3Calculator,
    reduce_atomic_descriptors,
)
from NepTrain.scientific.select import compute_structure_descriptors
from NepTrain.scientific.structures import read_structures
from NepTrain.scientific.xyz import write_extxyz
from .train import publish_training_plots


class ProductionRuntime:
    """Real HPC scientific runtime delegating to NepTrain.backends and NepTrain.scientific."""

    def train(
        self,
        *,
        config: ProjectConfig,
        train_file: Path,
        work_dir: Path,
        output_model: Path,
        parent_checkpoint: Path | None,
        generation: int,
    ) -> tuple[Path, Path | None, dict[str, Any]]:
        t = config.training
        use_parent = bool(t.restart and parent_checkpoint is not None)
        res = dispatch_train(
            backend=t.backend,
            train_file=train_file,
            config_file=Path(t.config_path),
            work_dir=work_dir,
            output_model=output_model,
            test_file=Path(t.test_path) if t.test_path else None,
            response_file=Path(t.response_path) if t.response_path else None,
            restart_file=parent_checkpoint if (use_parent and t.backend != "torchnep") else None,
            finetune_file=parent_checkpoint if (use_parent and t.backend == "torchnep") else None,
            continue_steps=int(t.restart_steps or 10000),
            device=t.device,
            torch_backend=t.torch_backend,
            precision=t.precision,
            use_compile=t.use_compile,
            seed=int(config.workflow.seed) + generation,
        )
        publish_training_plots(output_model.parent / "plots", res.raw.outputs)
        return res.model_file, res.checkpoint_file, dict(res.metrics)

    def run_md_attempt(
        self,
        *,
        config: ProjectConfig,
        atoms: Atoms,
        model_file: Path,
        work_dir: Path,
        temperature: float,
        pressure_gpa: float,
        steps: int,
        seed: int,
        template_path: Path,
        route_id: str = "",
        replica: int = 1,
    ) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_traj = work_dir / "trajectory.xyz"
        md_target = config.execution.target_for_stage("sampling", route_id=route_id or None)
        res = dispatch_md(
            backend=config.md.backend,
            atoms=atoms,
            model_file=model_file,
            work_dir=work_dir,
            output_file=out_traj,
            temperature=temperature,
            pressure_gpa=pressure_gpa,
            steps=steps,
            seed=seed,
            replica=replica,
            spin=config.md.spin,
            template_path=template_path,
            inference_backend=config.md.inference_backend,
            mpi_ranks=max(1, int(md_target.mpi_ranks or 1)),
            pre_failure_frames=config.sampling.candidate_pool.pre_failure_frames,
            bad_tail_frames=max(1, config.sampling.candidate_pool.bad_tail_frames),
            health=config.sampling.candidate_pool.health.__dict__,
            route_id=route_id,
        )
        return {
            "completed": bool(res.completed),
            "trajectory_file": str(res.trajectory) if res.trajectory.is_file() else None,
            "failure_reason": str(res.failure_reason or ""),
            "requested_steps": steps,
            "diagnostic": res.diagnostic_timing(template_path) if getattr(res, "health_report", None) else {},
        }

    def label_batch(
        self,
        *,
        config: ProjectConfig,
        structures_file: Path,
        work_dir: Path,
        output_file: Path,
    ) -> tuple[Path, int]:
        lb = config.labeling
        label_target = config.execution.target_for_stage("labeling")
        res_dir = label_target.labeling_resource_path or lb.resource_path
        manifest = lb.potcar_manifest_path or lb.resource_manifest_path
        res = dispatch_label(
            backend=lb.backend,
            structures_file=structures_file,
            work_dir=work_dir,
            output_file=output_file,
            input_file=Path(lb.input_path) if lb.input_path else None,
            resource_dir=Path(res_dir) if res_dir else None,
            manifest_file=Path(manifest) if manifest else None,
            kpoint_mode=lb.kpoint_mode,
            kpoints=lb.kpoints,
            kspacing=lb.kspacing,
            gamma_centered=lb.gamma_centered,
            constrained_elements=lb.constrained_elements,
            hubbard=lb.hubbard,
            model_path=Path(lb.model_path) if lb.model_path else None,
            model_name=lb.model_name,
            runner=lb.runner,
            device=lb.device,
            precision=lb.precision,
            n_cpu=int(label_target.cpus_per_task or 1),
        )
        return Path(res.output_file), len(res.frames)

    def predict(
        self,
        model_file: Path,
        frames: Sequence[Atoms],
        inference_backend: str = "auto",
    ) -> Mapping[str, Any]:
        with Nep3Calculator(model_file, backend=inference_backend) as calc:
            if calc.model_info.supports("spin"):
                e, f, v, mf = calc.calculate_spin(frames)
                return {"energy": e, "forces": f, "virial": v, "mforces": mf}
            e, f, v = calc.calculate(frames)
            return {"energy": e, "forces": f, "virial": v}

    def descriptors(
        self,
        model_file: Path,
        frames: Sequence[Atoms],
        *,
        reduction: str,
        elements: Sequence[str],
        inference_backend: str = "auto",
    ) -> np.ndarray:
        return compute_structure_descriptors(
            frames,
            nep_model=model_file,
            inference_backend=inference_backend,
            reduction=reduction,
            elements=elements,
        )


class ToyRuntime:
    """Deterministic zero-dependency runtime for ``neptrain smoke`` & e2e verification.

    Runs the EXACT same Layout v5 workflow engine, activation guard, scenario
    progression, FPS selection, and convergence logic without needing GPUs/DFT.
    """

    def __init__(self, *, force_regression_generation: int | None = None) -> None:
        self.force_regression_generation = force_regression_generation

    @staticmethod
    def _true_energy_and_forces(frame: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
        pos = np.asarray(frame.positions, dtype=float)
        center = pos.mean(axis=0)
        disp = pos - center
        energy = float(-3.5 * len(frame) + 0.05 * np.sum(disp**2))
        forces = -0.10 * disp
        virial = np.eye(3, dtype=float) * (-0.2 * len(frame))
        return energy, forces, virial

    def train(
        self,
        *,
        config: ProjectConfig,
        train_file: Path,
        work_dir: Path,
        output_model: Path,
        parent_checkpoint: Path | None,
        generation: int,
    ) -> tuple[Path, Path | None, dict[str, Any]]:
        work_dir.mkdir(parents=True, exist_ok=True)
        frames = read_structures(train_file)
        # Error shrinks smoothly with dataset size unless a synthetic regression is injected.
        noise = 0.002 if self.force_regression_generation != generation else 2.5
        payload = {
            "kind": "toy_nep",
            "generation": generation,
            "train_count": len(frames),
            "train_sha256": file_sha256(train_file),
            "noise_scale": noise / max(1.0, np.sqrt(len(frames) / 4.0)),
            "restart_used": bool(config.training.restart and parent_checkpoint is not None),
        }
        output_model.parent.mkdir(parents=True, exist_ok=True)
        output_model.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ckpt = work_dir / "checkpoint.pt"
        ckpt.write_text(json.dumps({"gen": generation, "train_count": len(frames)}), encoding="utf-8")
        return output_model, ckpt, {"train_count": len(frames), "noise_scale": payload["noise_scale"]}

    def run_md_attempt(
        self,
        *,
        config: ProjectConfig,
        atoms: Atoms,
        model_file: Path,
        work_dir: Path,
        temperature: float,
        pressure_gpa: float,
        steps: int,
        seed: int,
        template_path: Path,
        route_id: str = "",
        replica: int = 1,
    ) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        amp = 0.015 * np.sqrt(max(1.0, temperature) / 300.0)
        traj: list[Atoms] = []
        n_frames = max(4, min(12, steps // max(1, steps // 6)))
        for idx in range(n_frames):
            frame = atoms.copy()
            frame.positions = frame.positions + rng.normal(0.0, amp, size=frame.positions.shape)
            frame.info["md_step"] = (idx + 1) * max(1, steps // n_frames)
            frame.info["temperature"] = temperature
            frame.info["pressure_gpa"] = pressure_gpa
            traj.append(frame)
        traj_file = work_dir / "trajectory.xyz"
        write_extxyz(traj_file, traj)
        return {
            "completed": True,
            "trajectory_file": str(traj_file),
            "failure_reason": "",
            "requested_steps": steps,
        }

    def label_batch(
        self,
        *,
        config: ProjectConfig,
        structures_file: Path,
        work_dir: Path,
        output_file: Path,
    ) -> tuple[Path, int]:
        work_dir.mkdir(parents=True, exist_ok=True)
        frames = read_structures(structures_file, allow_empty=True)
        labeled: list[Atoms] = []
        for frame in frames:
            copy = frame.copy()
            energy, forces, virial = self._true_energy_and_forces(copy)
            copy.calc = SinglePointCalculator(copy, energy=energy, forces=forces)
            copy.info["virial"] = virial
            labeled.append(copy)
        write_extxyz(output_file, labeled)
        return output_file, len(labeled)

    def predict(
        self,
        model_file: Path,
        frames: Sequence[Atoms],
        inference_backend: str = "auto",
    ) -> Mapping[str, Any]:
        spec = json.loads(model_file.read_text(encoding="utf-8"))
        noise = float(spec.get("noise_scale", 0.001))
        energies: list[float] = []
        forces_list: list[np.ndarray] = []
        virials: list[np.ndarray] = []
        for idx, frame in enumerate(frames):
            e, f, v = self._true_energy_and_forces(frame)
            rng = np.random.default_rng(1000 + idx)
            energies.append(e + float(rng.normal(0.0, noise)) * len(frame))
            forces_list.append(f + rng.normal(0.0, noise, size=f.shape))
            virials.append(v / len(frame))
        return {"energy": np.asarray(energies), "forces": forces_list, "virial": virials}

    def descriptors(
        self,
        model_file: Path,
        frames: Sequence[Atoms],
        *,
        reduction: str,
        elements: Sequence[str],
        inference_backend: str = "auto",
    ) -> np.ndarray:
        dim = 6
        if not frames:
            width = dim if reduction == GLOBAL_MEAN else max(1, len(elements)) * 2 * dim
            return np.empty((0, width), dtype=np.float64)
        atomic_rows: list[np.ndarray] = []
        for frame in frames:
            pos = np.asarray(frame.positions, dtype=float)
            center = pos.mean(axis=0)
            rel = pos - center
            r = np.linalg.norm(rel, axis=1, keepdims=True)
            z = np.asarray(frame.numbers, dtype=float)[:, None] / 100.0
            feats = np.hstack([rel, r, r**2, z])
            atomic_rows.append(feats)
        atomic = np.vstack(atomic_rows)
        return reduce_atomic_descriptors(
            frames,
            atomic,
            reduction=reduction,
            elements=elements,
        )
