"""Distributed worker entry point (``neptrain stage-worker <bundle_dir>``).

Uses ``NepTrain.backends.dispatch`` (the exact same backend gateway as manual CLI
and local workflows) so request/result contracts never drift.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from NepTrain.backends.dispatch import dispatch_label, dispatch_md, dispatch_train
from NepTrain.runtime.bundle import (
    verify_task_bundle,
    write_execution_state,
    write_task_result,
)
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.scientific.coverage import CoverageSummary, build_coverage
from NepTrain.scientific.data import structure_id
from NepTrain.scientific.descriptors import descriptor_elements
from NepTrain.scientific.select import (
    compute_structure_descriptors,
    resolve_selection_threshold,
    select_structures,
)
from NepTrain.scientific.structures import read_structures
from .stages.select import match_route_seeds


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
    }


def _run_stage_select(root: Path, payload: dict[str, Any], inputs: dict[str, Path]) -> tuple[dict[str, Path], dict[str, Any]]:
    out_dir = root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = read_structures(inputs["candidates.xyz"], allow_empty=True)
    references = read_structures(inputs["train.xyz"], allow_empty=True)
    model_file = inputs["nep.txt"]
    reduction = str(payload.get("descriptor_reduction", "global_mean"))
    inf_backend = str(payload.get("inference_backend", "auto"))
    elements = descriptor_elements([*references, *candidates])

    cand_desc = compute_structure_descriptors(
        candidates,
        nep_model=model_file,
        inference_backend=inf_backend,
        reduction=reduction,
        elements=elements,
    )
    ref_desc = compute_structure_descriptors(
        references,
        nep_model=model_file,
        inference_backend=inf_backend,
        reduction=reduction,
        elements=elements,
    )
    selected_path = out_dir / "selected.xyz"
    report_path = out_dir / "report.json"
    plots_dir = out_dir / "plots"

    dft_backend = payload.get("compatible_dft_backend")
    dft_protocols = tuple(payload.get("compatible_dft_protocols") or ())
    novelty = payload.get("novelty", "auto")
    c_ids = [structure_id(f) for f in candidates]
    threshold = resolve_selection_threshold(
        candidates,
        cand_desc,
        references,
        ref_desc,
        novelty=novelty,
        compatible_dft_backend=dft_backend,
        compatible_dft_protocols=dft_protocols,
        _candidate_ids=c_ids,
    )

    coverage_mask: list[bool] | None = None
    coverage_summary: dict[str, Any] = {}
    coverage_path: Path | None = None
    if (
        candidates
        and references
        and len(cand_desc) == len(candidates)
        and (dft_backend is not None or (threshold > 0.0 and int(payload.get("max_extra_selected", 0)) > 0))
    ):
        coverage_path = out_dir / "coverage.npz"
        features_by_id = {sid: cand_desc[i] for i, sid in enumerate(c_ids)}
        model_sig = file_sha256(model_file)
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
        if "seed_route_ids" in payload:
            match_route_seeds(seeds, payload["seed_route_ids"], candidates, references)
        build_coverage(
            coverage_path,
            candidates,
            c_ids,
            features_by_id,
            references,
            ref_desc,
            seeds=seeds,
            model=model_sig,
            threshold=threshold,
            backend=str(dft_backend or payload.get("labeling_backend") or "default"),
            protocol=dft_protocols[0] if dft_protocols else "default",
            reference_protocols=dft_protocols,
            require_dft_protocol=(dft_backend is not None),
        )
        cov = CoverageSummary(coverage_path, model=model_sig)
        summaries = {aid: cov.summary(rows) for aid, rows in cov.attempts.items()}
        uncovered = {aid for aid, info in summaries.items() if not info.get("covered", False)}
        coverage_mask = [str(f.info.get("attempt_id") or "") in uncovered for f in candidates]
        coverage_summary = {
            "covered_trajectories": sum(1 for info in summaries.values() if info.get("covered")),
            "total_trajectories": len(summaries),
            "uncovered_attempts": sorted(uncovered),
            "attempt_coverage": {aid: bool(info.get("covered")) for aid, info in summaries.items()},
        }

    res = select_structures(
        candidates,
        references=references,
        candidate_descriptors=cand_desc,
        reference_descriptors=ref_desc,
        max_selected=int(payload["max_selected"]),
        max_extra_selected=int(payload.get("max_extra_selected", 0)),
        novelty=threshold,
        reduction=reduction,
        element_count_quotas=payload.get("element_count_quotas") or None,
        extra_missing=coverage_mask if int(payload.get("max_extra_selected", 0)) > 0 else None,
        compatible_dft_backend=dft_backend,
        compatible_dft_protocols=dft_protocols,
        _candidate_ids=c_ids,
        seed=int(payload.get("seed", 0)),
        output_path=selected_path,
        report_path=report_path,
        plots_dir=plots_dir,
    )
    artifacts: dict[str, Path] = {"selected": selected_path, "report": report_path}
    if coverage_path and coverage_path.is_file():
        artifacts["coverage"] = coverage_path
    if res.pca_chart_path and res.pca_chart_path.is_file():
        artifacts["pca_chart"] = res.pca_chart_path
    metrics = dict(res.report)
    metrics["novelty_threshold"] = float(res.novelty_threshold)
    metrics["coverage"] = coverage_summary
    return artifacts, metrics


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
