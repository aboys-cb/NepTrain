"""Stage 03_select: element-set hierarchical FPS, real TrajectoryCoverage gaps, and protocol-aware DFT dedup."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
import os
import shutil
from itertools import chain
from tempfile import TemporaryDirectory, gettempdir
from pathlib import Path
from typing import Any, Sequence


from NepTrain.backends.registry import registry
from NepTrain.runtime.content_addressing import file_sha256
from NepTrain.runtime.persistence import staged_output
from NepTrain.scientific.coverage import (
    CoverageSummary,
    _branch,
    build_coverage,
    save_selected_anchors,
)
from NepTrain.scientific.data import INPUT_STRUCTURE_ID_KEY, dft_protocol_ids, matching_structure_id, structure_id
from NepTrain.scientific.descriptors import descriptor_elements
from NepTrain.scientific.select import resolve_selection_threshold, select_structures
from NepTrain.scientific.structures import iter_structure_file, read_structures
from NepTrain.scientific.fps import element_set
from NepTrain.scientific.row_store import CandidateRecord, DiskRows, batches
from NepTrain.scientific.xyz import extxyz_offsets, read_extxyz_at
from NepTrain.workflow.state import StageName
from . import StageContext, StageOutcome


def _dft_protocol_context(ctx: StageContext) -> tuple[str | None, tuple[str, ...]]:
    lb = ctx.config.labeling
    spec = registry.labeling(lb.backend)
    if spec.kind != "dft":
        return None, ()
    opts = {
        "backend": lb.backend,
        "input_path": lb.input_path,
        "resource_path": lb.resource_path,
        "potcar_manifest_path": lb.potcar_manifest_path,
        "resource_manifest_path": lb.resource_manifest_path,
        "kpoint_mode": lb.kpoint_mode,
        "kpoints": list(lb.kpoints) if lb.kpoints else None,
        "kspacing": lb.kspacing,
        "gamma_centered": lb.gamma_centered,
        "hubbard": lb.hubbard,
        "constrained_elements": list(lb.constrained_elements),
    }
    pids = dft_protocol_ids(opts, ctx.workspace.root)
    return lb.backend, tuple(pids)


def _template_deforms(template: Path) -> bool:
    if template.is_file():
        for line in template.read_text().splitlines():
            words = line.partition("#")[0].split()
            if words[:1] == ["deform"] or (
                len(words) >= 4 and words[0] == "fix" and words[3] in {"deform", "deform/pressure"}
            ):
                return True
    return False


def build_route_seeds(
    ctx: StageContext,
    candidates: Sequence[Any] = (),
    references: Sequence[Any] = (),
) -> dict[tuple[str, str], Any]:
    """Map (route_fingerprint, scenario_structure_id) -> seed Atoms for strain/branch coverage."""
    from NepTrain.workflow.scenario import load_route_structures, route_fingerprint

    seeds: dict[tuple[str, str], Any] = {}
    route_ids: dict[str, str] = {}
    for route in ctx.config.sampling.routes:
        rfp = route_fingerprint(route)
        route_ids[rfp] = route.id
        deforms = _template_deforms(Path(route.template_path))
        for _name, seed_atoms in load_route_structures(route):
            if deforms:
                seed_atoms.info["_neptrain_deformation_route"] = route.id
            ssid = structure_id(seed_atoms)
            seeds[(rfp, ssid)] = seed_atoms
    match_route_seeds(seeds, route_ids, candidates, references)
    return seeds


def match_route_seeds(
    seeds: dict[tuple[str, str], Any],
    route_ids: dict[str, str],
    candidates: Sequence[Any],
    references: Sequence[Any],
) -> None:
    """Resolve historical route fingerprints against the original route or structure."""
    by_route_and_sid = {
        (route_ids[rfp], sid): a for (rfp, sid), a in seeds.items() if rfp in route_ids
    }
    by_sid = {}
    for (_, sid), atoms in by_route_and_sid.items():
        # Identical physical seeds may carry different phase/order/loading
        # metadata across routes. Never guess which one a retired route used.
        by_sid[sid] = None if sid in by_sid else atoms
    for frame in chain(candidates, references):
        info = getattr(frame, "info", {}) or {}
        rid = str(info.get("route_id") or "")
        rfp = str(info.get("route_fingerprint") or rid)
        ssid = str(info.get("scenario_structure_id") or "")
        if not ssid or (rfp, ssid) in seeds:
            continue
        seed_atoms = by_route_and_sid.get((rid, ssid), by_sid.get(ssid))
        if seed_atoms is not None:
            seeds[(rfp, ssid)] = seed_atoms


def select_files(out_dir, payload, inputs, describe, seeds):
    with ExitStack() as cleanup:
        return _select_files(out_dir, payload, inputs, describe, seeds, cleanup)


def _select_files(out_dir, payload, inputs, describe, seeds, cleanup):
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_file = inputs["candidates.xyz"]
    references = read_structures(inputs["train.xyz"], allow_empty=True)
    model_file = inputs["nep.txt"]
    reduction = str(payload.get("descriptor_reduction", "global_mean"))
    metadata = {}
    groups = {}
    branches = {}
    candidates = []
    c_ids = []
    fields = (
        "route_id",
        "scenario_id",
        "attempt_id",
        "scenario_attempt_id",
        "md_window",
        "loading_branch",
    )
    route_ids = payload.get("seed_route_ids")
    needs_branches = bool(references) and (
        payload.get("compatible_dft_backend") is not None
        or (
            int(payload.get("max_extra_selected", 0)) > 0
            and payload.get("novelty") != 0
        )
    )
    offsets = extxyz_offsets(candidate_file)
    stream = batches(iter_structure_file(candidate_file, allow_empty=True), 1024)
    first = next(stream, [])
    elements = sorted(
        set(descriptor_elements(references)) | set(descriptor_elements(first))
    )
    options = dict(
        reduction=reduction,
        inference_backend=str(payload.get("inference_backend", "auto")),
    )
    ref_desc = describe(references, elements=elements, **options)
    scratch_root = os.environ.get("SLURM_TMPDIR") or gettempdir()
    required = len(offsets) * ref_desc.shape[1] * max(4, ref_desc.dtype.itemsize) * 2
    if shutil.disk_usage(scratch_root).free < required:
        scratch_root = out_dir
    scratch = cleanup.enter_context(
        TemporaryDirectory(dir=scratch_root, prefix="neptrain-select-")
    )

    persisted_ids = {f.info[INPUT_STRUCTURE_ID_KEY] for f in references if INPUT_STRUCTURE_ID_KEY in f.info}

    def descriptor_blocks():
        for batch in chain([first], stream):
            if route_ids is not None:
                match_route_seeds(seeds, route_ids, batch, ())
            for frame in batch:
                key = element_set(frame)
                group = groups.setdefault(key, key)
                values = tuple(str(frame.info.get(k) or "") for k in fields)
                if values not in metadata:
                    metadata[values] = dict(zip(fields, values))
                branch = _branch(frame, seeds) if needs_branches else ("", False, False)
                step = int(frame.info.get("frame_step", frame.info.get("md_step", 0)))
                candidates.append(
                    CandidateRecord(
                        group,
                        metadata[values],
                        branches.setdefault(branch, branch),
                        step,
                    )
                )
                c_ids.append(matching_structure_id(frame, persisted_ids))
            # A species introduced late may change the runtime's descriptor basis.
            # In that case finish indexing, then recompute in the final common basis.
            if all(set(key).issubset(elements) for key in groups):
                yield describe(batch, elements=elements, **options)

    cand_desc = DiskRows.write(scratch, descriptor_blocks()) if first else ref_desc[:0]
    if route_ids is not None:
        match_route_seeds(seeds, route_ids, (), references)
    if len(offsets) != len(candidates):
        raise ValueError("candidate EXTXYZ offsets do not match parsed frames")
    if len(cand_desc) != len(candidates):
        cand_desc.path.unlink()
        elements = sorted(set(elements).union(*groups))
        ref_desc = describe(references, elements=elements, **options)
        cand_desc = DiskRows.write(
            scratch,
            (
                describe(batch, elements=elements, **options)
                for batch in batches(
                    iter_structure_file(candidate_file, allow_empty=True), 1024
                )
            ),
        )
    if len(cand_desc) != len(candidates):
        raise ValueError(
            "candidate descriptor count changed while reading the trajectory"
        )
    selected_path = out_dir / "selected.xyz"
    report_path = out_dir / "report.json"
    plots_dir = out_dir / "plots"

    dft_backend = payload.get("compatible_dft_backend")
    dft_protocols = tuple(payload.get("compatible_dft_protocols") or ())
    novelty = payload.get("novelty", "auto")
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
        and (
            dft_backend is not None
            or (threshold > 0.0 and int(payload.get("max_extra_selected", 0)) > 0)
        )
    ):
        coverage_path = out_dir / "coverage.npz"
        pending = cleanup.enter_context(staged_output(coverage_path, create_mode=0o666))
        scales = {}
        model_sig = file_sha256(model_file)
        build_coverage(
            pending,
            candidates,
            c_ids,
            cand_desc,
            references,
            ref_desc,
            seeds=seeds,
            model=model_sig,
            threshold=threshold,
            backend=str(dft_backend or payload.get("labeling_backend") or "default"),
            protocol=dft_protocols[0] if dft_protocols else "default",
            reference_protocols=dft_protocols,
            offsets=offsets,
            _scales=scales,
            require_dft_protocol=(dft_backend is not None),
        )
        cov = CoverageSummary(pending, model=model_sig)
        summaries = {
            aid: cov.summary(rows)["covered"] for aid, rows in cov.attempts.items()
        }
        del cov
        uncovered = {aid for aid, info in summaries.items() if not info}
        coverage_mask = [
            str(f.info.get("scenario_attempt_id") or f.info.get("attempt_id") or "") in uncovered
            for f in candidates
        ]
        coverage_summary = {
            "covered_trajectories": sum(1 for info in summaries.values() if info),
            "total_trajectories": len(summaries),
            "uncovered_attempts": sorted(uncovered),
            "attempt_coverage": summaries,
        }

    res = select_structures(
        candidates,
        _read_selected=lambda rows: read_extxyz_at(
            candidate_file, (offsets[i] for i in rows)
        ),
        references=references,
        candidate_descriptors=cand_desc,
        reference_descriptors=ref_desc,
        inference_backend=options["inference_backend"],
        max_selected=int(payload["max_selected"]),
        max_extra_selected=int(payload.get("max_extra_selected", 0)),
        novelty=threshold,
        reduction=reduction,
        element_count_quotas=payload.get("element_count_quotas") or None,
        extra_missing=coverage_mask
        if int(payload.get("max_extra_selected", 0)) > 0
        else None,
        compatible_dft_backend=dft_backend,
        compatible_dft_protocols=dft_protocols,
        _candidate_ids=c_ids,
        seed=int(payload.get("seed", 0)),
        output_path=selected_path,
        report_path=report_path,
        plots_dir=plots_dir,
    )
    artifacts: dict[str, Path] = {"selected": selected_path, "report": report_path}
    if coverage_path is not None:
        save_selected_anchors(
            pending, res.selected_ids, c_ids, candidates, cand_desc, scales
        )
        artifacts["coverage"] = coverage_path
    if res.pca_chart_path and res.pca_chart_path.is_file():
        artifacts["pca_chart"] = res.pca_chart_path
    metrics = dict(res.report)
    metrics["novelty_threshold"] = float(res.novelty_threshold)
    metrics["coverage"] = coverage_summary
    return artifacts, metrics


def run_select_stage(ctx: StageContext) -> StageOutcome:
    from NepTrain.workflow.scenario import route_fingerprint

    sel = ctx.config.sampling.selection
    backend, protocols = _dft_protocol_context(ctx)
    payload = dict(
        max_selected=sel.max_selected,
        max_extra_selected=sel.max_extra_selected,
        descriptor_reduction=sel.descriptor_reduction,
        novelty=sel.novelty,
        element_count_quotas=sel.element_count_quotas,
        compatible_dft_backend=backend,
        compatible_dft_protocols=protocols,
        labeling_backend=ctx.config.labeling.backend,
        inference_backend=sel.inference_backend or ctx.config.evaluation.inference_backend,
        seed_route_ids={route_fingerprint(r): r.id for r in ctx.config.sampling.routes},
    )
    model = ctx.current_artifacts["active_model"]
    inputs = {
        "candidates.xyz": ctx.current_artifacts["candidates"],
        "train.xyz": ctx.current_artifacts["train_xyz"],
        "nep.txt": model,
    }
    artifacts, metrics = select_files(
        ctx.workspace.stage_dir(ctx.generation, StageName.SELECT),
        payload,
        inputs,
        partial(ctx.runtime.descriptors, model),
        build_route_seeds(ctx),
    )
    artifacts["select_report"] = artifacts.pop("report")
    keys = (
        "candidate_count",
        "selected_count",
        "novelty_threshold",
        "max_novelty",
        "remaining_novelty",
        "novelty_converged",
    )
    return StageOutcome(
        artifacts=artifacts,
        metrics={**{k: metrics[k] for k in keys}, **metrics["coverage"]},
    )
