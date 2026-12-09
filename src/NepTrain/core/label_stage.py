"""Run workflow labeling batches and validate the evidence used to merge them."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ase import Atoms
from ase.io.extxyz import XYZError

from .config import DEFAULT_STRUCTURES_PER_LABEL_JOB
from .content_addressing import canonical_sha256, file_sha256
from .iteration import StageContext, StageOutcome, WorkflowIterationError
from NepTrain.backends.labeling.interface import LabelRequest, LabelResult
from .persistence import atomic_write_json, staged_output
from .scientific_data import (
    ScientificDataError,
    compatible_dft_reference,
    dft_protocol_ids,
    labeled_input_structure_ids,
    structure_id,
    validate_labeled_frames,
)
from .spin import write_spin_extxyz
from .workflow_inputs import read_workflow_frames, resolve_optional_input
from .xyz import read_atoms, write_extxyz


def _labeling_kpoints(
    options: Mapping[str, Any],
) -> tuple[int, int, int]:
    if options.get("kpoint_mode", "auto") != "kpoints":
        return (1, 1, 1)
    raw = options.get("kpoints", (1, 1, 1))
    values = [int(raw)] if isinstance(raw, int | float | str) else [int(value) for value in raw]
    if len(values) == 1:
        values *= 3
    if len(values) != 3 or any(value < 1 for value in values):
        raise WorkflowIterationError(
            "labeling.kpoints must contain one or three positive integers"
        )
    return tuple(values)

def dft_receipt(
    artifacts: Mapping[str, Path], *, backend: str, protocol: str | None = None,
) -> dict[str, str]:
    """Verify label ownership and content before crediting trajectory coverage."""
    receipt = json.loads(artifacts["label_provenance"].read_text())
    path = artifacts["labeled"]
    if not isinstance(receipt, dict):
        raise WorkflowIterationError("DFT coverage receipt must contain a JSON object")
    if receipt.get("origin") == "no_novel_structures" and not path.stat().st_size:
        return {}
    received_protocol = receipt.get("dft_protocol_sha256")
    expected_protocol = protocol or received_protocol
    if protocol and protocol == receipt.get("project_dft_protocol_sha256") and received_protocol:
        # Selections frozen before adapter fingerprints used the exact project identity.
        expected_protocol = received_protocol
    if (
        receipt.get("origin") != "dft"
        or receipt.get("backend") != backend
        or (received_protocol is not None and received_protocol != expected_protocol)
        or file_sha256(path) != receipt.get("labels_sha256")
    ):
        raise WorkflowIterationError(
            "DFT coverage receipt does not match successful labels"
        )
    try:
        frames = read_atoms(path, index=":")
    except Exception as error:
        # ASE's malformed EXTXYZ exception also inherits from OSError.
        if isinstance(error, OSError) and not isinstance(error, XYZError):
            raise
        raise WorkflowIterationError(f"invalid DFT labels at {path}: {error}") from error
    validate_labeled_frames(frames)
    if not expected_protocol and frames:
        expected_protocol = frames[0].info.get("neptrain_dft_protocol_sha256")
    if any(
        not compatible_dft_reference(
            f,
            backend,
            expected_protocol,
            receipt=receipt,
        )
        for f in frames
    ):
        raise WorkflowIterationError(
            "DFT label failed protocol or magnetic convergence checks"
        )
    ids = labeled_input_structure_ids(frames)
    if len(set(ids)) != len(ids) or ids != receipt.get("input_structure_ids"):
        raise WorkflowIterationError(
            "DFT coverage input IDs disagree with the label receipt"
        )
    return {
        key: str(f.info.get("scenario_attempt_id", ""))
        for key, f in zip(ids, frames)
    }

def merge_label_batches(
    context: StageContext,
    outcomes: Sequence[StageOutcome],
    *,
    default_backend: str,
    base_count: int | None = None,
    successful_frame_indices: Sequence[int] | None = None,
    failures: Sequence[Mapping[str, Any]] = (),
) -> StageOutcome:
    """Validate and merge completed batches in the original selection order.

    Parameters
    ----------
    context : StageContext
        Stage directory and the full selected input.
    outcomes : sequence of StageOutcome
        Completed batches in input order, each with labels and provenance.
    default_backend : str
        Backend name for older outcomes without a backend metric.
    base_count : int, optional
        Size of the regular selection before extra coverage requests.
    successful_frame_indices : sequence of int, optional
        Indices in the full selection. Defaults to all selected frames.
    failures : sequence of mappings, optional
        Failed batch indices and their diagnostics.

    Returns
    -------
    StageOutcome
        Combined labels, receipt and counts for successful and failed frames.

    Raises
    ------
    WorkflowIterationError
        If the returned frames, ownership, order or provenance disagree.
    """

    if not outcomes:
        raise WorkflowIterationError("label stage produced no batch results")
    requested = read_workflow_frames(context.artifacts["selected_input"])
    if successful_frame_indices is None:
        successful_frame_indices = tuple(range(len(requested)))
    indices = [int(index) for index in successful_frame_indices]
    if (
        indices != sorted(set(indices))
        or any(index < 0 or index >= len(requested) for index in indices)
    ):
        raise WorkflowIterationError(
            "successful label frame indices must be unique, ordered, and in range"
        )
    expected = [requested[index] for index in indices]
    frames: list[Atoms] = []
    backends = set()
    provenances = []
    for outcome in outcomes:
        path = outcome.artifacts.get("labeled")
        if path is None:
            raise WorkflowIterationError(
                "label batch result is missing the labeled artifact"
            )
        frames.extend(read_workflow_frames(path))
        backend = outcome.metrics.get("backend")
        if backend:
            backends.add(str(backend))
        provenance_path = outcome.artifacts.get("label_provenance")
        if provenance_path is None:
            raise WorkflowIterationError(
                "label batch result is missing label provenance"
            )
        provenances.append(
            json.loads(provenance_path.read_text(encoding="utf-8"))
        )
    if len(frames) != len(expected):
        raise WorkflowIterationError(
            f"label batches returned {len(frames)} structures for "
            f"{len(expected)} selected structures"
        )
    expected_ids = [structure_id(frame) for frame in expected]
    try:
        validate_labeled_frames(frames)
        actual_ids = labeled_input_structure_ids(frames)
    except ScientificDataError as error:
        raise WorkflowIterationError(
            f"label batch result violates the scientific data contract: {error}"
        ) from error
    if actual_ids != expected_ids:
        raise WorkflowIterationError(
            "label batch results do not match the selected structure order"
        )
    if len(backends) > 1:
        raise WorkflowIterationError(
            "label batches reported inconsistent labeling backends"
        )
    output = context.work_dir / "selected-labels.xyz"
    backend = next(
        iter(backends),
        default_backend,
    )
    provenance_keys = {
        (
            value.get("backend"),
            value.get("origin"),
            value.get("engine"),
            value.get("model_sha256"),
            value.get("dft_protocol_sha256"),
        )
        for value in provenances
    }
    if len(provenance_keys) != 1:
        raise WorkflowIterationError(
            "label batches reported inconsistent provenance"
        )
    with staged_output(output) as pending:
        write_spin_extxyz(pending, frames)
    combined_provenance = {
        **{
            key: value
            for key, value in provenances[0].items()
            if key
            not in {
                "input_structure_ids",
                "labeled_count",
                "labels_sha256",
            }
        },
        "input_structure_ids": actual_ids,
        "labeled_count": len(frames),
        "labels_sha256": file_sha256(output),
    }
    provenance_output = context.work_dir / "label-provenance.json"
    atomic_write_json(provenance_output, combined_provenance)
    artifacts = {
        "labeled": output,
        "label_provenance": provenance_output,
    }
    if base_count is not None:
        artifacts["label_requests"] = atomic_write_json(context.work_dir / "label-requests.json", {
            "base_count": base_count, "extra_count": len(requested) - base_count,
            "input_ids": [structure_id(f) for f in requested],
            "attempt_ids": [str(f.info.get("scenario_attempt_id", "")) for f in requested],
        })
    failed_frame_indices = sorted(
        {
            int(index)
            for failure in failures
            for index in failure.get("frame_indices", ())
        }
    )
    if failures:
        failure_output = context.work_dir / "label-failures.json"
        atomic_write_json(
            failure_output,
            {
                "version": 1,
                "requested_count": len(requested),
                "labeled_count": len(frames),
                "failures": list(failures),
            },
        )
        artifacts["label_failures"] = failure_output
    return StageOutcome(
        artifacts=artifacts,
        metrics={
            "backend": backend,
            "requested_count": len(requested),
            "labeled_count": len(frames),
            "batch_count": len(outcomes),
            **({"regular_requested": base_count, "extra_requested": len(requested) - base_count}
               if base_count is not None else {}),
            "failed_batch_count": len(failures),
            "failed_frame_count": len(failed_frame_indices),
            "failed_frame_indices": failed_frame_indices,
            "partial": bool(failures),
        },
    )

@dataclass(frozen=True)
class LabelStage:
    """Run a single labeling backend on complete selections or immutable batches."""

    settings: Mapping[str, Any]
    base_dir: Path
    spin: bool
    label: Callable[[LabelRequest, str], LabelResult]

    def run(self, context: StageContext) -> StageOutcome:
        """Label the selection, reusing verified batches on a coverage restart."""
        if (
            not context.plan.max_extra_selected
            or "coverage_features" not in context.artifacts
        ):
            return self._label_batch(context)
        # Portable DFT array workers receive only their immutable input slice.
        requested = read_workflow_frames(context.artifacts["selected_input"], allow_empty=True)
        selection = json.loads(context.artifacts["selection_result"].read_text())
        base_count = selection.get("base_count", len(requested))
        outcomes, successes, failures = [], [], []
        options = self.settings
        size = options.get("structures_per_job", DEFAULT_STRUCTURES_PER_LABEL_JOB)
        protocol = selection.get("dft_protocol_sha256") or dft_protocol_ids(options, self.base_dir)[1]
        for offset in range(0, len(requested), size):
            indices = list(range(offset, min(offset + size, len(requested))))
            frames = [requested[i] for i in indices]
            ids = [structure_id(f) for f in frames]
            key = canonical_sha256([protocol, ids])
            directory = context.work_dir / f"batch-{offset:06d}-{key[:12]}"
            directory.mkdir(exist_ok=True)
            artifacts = {
                "labeled": directory / "selected-labels.xyz",
                "label_provenance": directory / "label-provenance.json",
            }
            try:
                if any(path in artifacts.values() for path in directory.iterdir()):
                    # Either output can survive an interrupted publication.
                    try:
                        previous = dft_receipt(artifacts, backend=options["backend"], protocol=protocol)
                    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError) as error:
                        raise WorkflowIterationError(
                            f"incomplete or unreadable cached DFT batch: {error}"
                        ) from error
                    if list(previous) != ids:
                        raise WorkflowIterationError(
                            "previous label batch has different requested inputs"
                        )
                    outcome = StageOutcome(
                        artifacts, {"backend": options["backend"]}
                    )
                else:
                    source = directory / "selected-input.xyz"
                    write_extxyz(source, frames)
                    batch = replace(
                        context,
                        stage_dir=directory,
                        artifacts={**context.artifacts, "selected_input": source},
                    )
                    outcome = self._label_batch(batch)
                    dft_receipt(
                        outcome.artifacts,
                        backend=options["backend"],
                        protocol=protocol,
                    )
            except (RuntimeError, ScientificDataError) as error:
                failures.append({"frame_indices": indices, "detail": str(error)})
                continue
            outcomes.append(outcome)
            successes.extend(indices)
        if not requested:
            return self._label_batch(context)
        if not outcomes:
            atomic_write_json(
                context.work_dir / "label-failures.json", {"failures": failures}
            )
            raise WorkflowIterationError("all DFT label requests failed")
        return merge_label_batches(
            context,
            outcomes,
            default_backend=str(options.get("backend", "toy")),
            base_count=base_count,
            successful_frame_indices=successes,
            failures=failures,
        )

    def _label_batch(self, context: StageContext) -> StageOutcome:
        options = self.settings
        backend = str(options.get("backend", "toy"))
        selected = read_workflow_frames(
            context.artifacts["selected_input"], allow_empty=True
        )
        if not selected:
            output = context.work_dir / "selected-labels.xyz"
            with staged_output(output) as pending:
                pending.touch()
            provenance_path = atomic_write_json(
                context.work_dir / "label-provenance.json",
                {
                    "backend": backend,
                    "origin": "no_novel_structures",
                    "input_structure_ids": [],
                    "labeled_count": 0,
                    "labels_sha256": file_sha256(output),
                },
            )
            return StageOutcome(
                artifacts={
                    "labeled": output,
                    "label_provenance": provenance_path,
                },
                metrics={
                    "backend": backend,
                    "origin": "no_novel_structures",
                    "labeled_count": 0,
                    "skipped": True,
                },
            )
        frame_indices = context.stage_input.get("frame_indices", ())
        flat_single_case = (
            context.flat_output
            and isinstance(frame_indices, Sequence)
            and not isinstance(frame_indices, str)
            and len(frame_indices) == 1
        )
        output = context.work_dir / "selected-labels.xyz"
        result = self.label(
            LabelRequest(
                source=context.artifacts["selected_input"],
                output_file=output,
                work_dir=(
                    context.work_dir
                    if flat_single_case
                    else context.work_dir / "calculation"
                ),
                settings=self._request_settings(backend, flat_single_case),
            ),
            backend,
        )
        expected_ids = [structure_id(frame) for frame in selected]
        try:
            validate_labeled_frames(result.frames)
            actual_ids = labeled_input_structure_ids(result.frames)
        except ScientificDataError as error:
            raise WorkflowIterationError(
                f"labeling backend produced invalid scientific labels: {error}"
            ) from error
        if actual_ids != expected_ids:
            raise WorkflowIterationError(
                "labeling backend changed or reordered selected structures"
            )
        provenance_path = context.work_dir / "label-provenance.json"
        atomic_write_json(
            provenance_path,
            {
                **dict(result.provenance),
                "input_structure_ids": expected_ids,
                "labeled_count": len(result.frames),
                "labels_sha256": file_sha256(result.output_file),
            },
        )
        return StageOutcome(
            artifacts={
                "labeled": result.output_file,
                "label_provenance": provenance_path,
            },
            metrics={
                "backend": result.backend,
                "origin": result.provenance.get("origin"),
                "labeled_count": len(result.frames),
            },
        )

    def _request_settings(self, backend: str, flat_single_case: bool) -> dict[str, Any]:
        options = self.settings
        kpoint_mode = str(options.get("kpoint_mode", "auto"))

        def input_path(value):
            return resolve_optional_input(value, self.base_dir)

        fingerprints = {}
        if backend in {"vasp", "abacus"}:
            project, effective = dft_protocol_ids(options, self.base_dir)
            fingerprints = {"project_dft_protocol_sha256": project, "dft_protocol_sha256": effective}
        return {
            "input_file": input_path(options.get("input_path")),
            "resource_dir": input_path(options.get("resource_path")),
            "resource_manifest": input_path(
                options.get("potcar_manifest_path")
                or options.get("resource_manifest_path")
            ),
            "n_cpu": int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
            "use_gamma": bool(options.get("gamma_centered", False)),
            "kpoint_mode": kpoint_mode,
            "kspacing": (
                float(options["kspacing"])
                if kpoint_mode == "kspacing"
                else None
            ),
            "ka": _labeling_kpoints(options),
            "constrained_elements": options.get("constrained_elements"),
            "hubbard": options.get("hubbard"),
            "model_file": input_path(options.get("model_path")),
            "model_name": options.get("model_name"),
            "runner": options.get("runner"),
            "device": options.get("device", "cuda"),
            "precision": options.get("precision", "float32"),
            "profile": "spin" if self.spin else "ordinary",
            "flat_single_case": flat_single_case,
            **fingerprints,
        }
